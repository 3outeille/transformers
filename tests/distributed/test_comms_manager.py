# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import contextlib
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from tests.distributed_testing_utils import run_distributed
from tests.models.deepseek_v2.test_modeling_deepseek_v2 import DeepseekV2ModelTester
from transformers import DeepseekV2ForCausalLM
from transformers.distributed import DistributedConfig
from transformers.distributed.comms import (
    ALL_REDUCE_KERNELS,
    AllReduceKernelInterface,
    CommsManager,
    SymmMemAllReduce,
    comms_manager,
)
from transformers.distributed.tensor_parallel import RowwiseParallel
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe
from transformers.testing_utils import TestCasePlus, require_torch_multi_gpu
from transformers.utils.import_utils import is_torch_distributed_available


@contextlib.contextmanager
def _count_all_reduces(mgr: CommsManager = comms_manager):
    calls = [0]

    def spy(_tensor, _group):
        calls[0] += 1
        return None

    mgr.destroy()
    mgr.register("all_reduce_forward", spy)
    try:
        yield calls
    finally:
        mgr.destroy()


def _collectives_eager_and_compile(rank):
    pg, ws = dist.group.WORLD, dist.get_world_size()
    total = float(sum(range(1, ws + 1)))
    mgr = CommsManager()

    # Eager inference: all_reduce_forward, all_gather, all_to_all
    with torch.no_grad():
        val = torch.full((2, 4), float(rank + 1))
        expected_rows = torch.arange(1, ws + 1, dtype=torch.float32).repeat_interleave(2).unsqueeze(1).expand(-1, 4)
        torch.testing.assert_close(mgr.all_reduce_forward(val.clone(), pg), torch.full_like(val, total))
        torch.testing.assert_close(mgr.all_gather(val, pg), expected_rows)
        torch.testing.assert_close(mgr.all_to_all(val.repeat(ws, 1), [2] * ws, [2] * ws, pg), expected_rows)

    # Eager + torch.compile(fullgraph=True) training (forward AR + backward AR)
    def fn(t):
        return mgr.all_reduce_forward(mgr.all_reduce_backward(t, pg) * float(rank + 1), pg)

    for runner in (fn, torch.compile(fn, fullgraph=True)):
        with torch.no_grad():
            torch.testing.assert_close(runner(torch.ones((2, 4))), torch.full((2, 4), total))
        x = torch.ones((2, 4), requires_grad=True)
        y = runner(x)
        y.sum().backward()
        torch.testing.assert_close(y, torch.full_like(y, total))
        torch.testing.assert_close(x.grad, torch.full_like(x, total))


def _overrides_and_teardown(rank):
    pg, ws = dist.group.WORLD, float(dist.get_world_size())
    mgr = CommsManager()
    hits, torn_down = [0], [False]

    def small_only(tensor, group):
        if tensor.numel() > 16:
            return None
        hits[0] += 1
        out = tensor.clone()
        dist.all_reduce(out, group=group)
        return out + 100.0

    mgr.register("all_reduce_forward", small_only, teardown=lambda: torn_down.__setitem__(0, True))
    with torch.no_grad():
        torch.testing.assert_close(mgr.all_reduce_forward(torch.ones((2, 4)), pg), torch.full((2, 4), ws + 100.0))
        torch.testing.assert_close(mgr.all_reduce_forward(torch.ones((8, 8)), pg), torch.full((8, 8), ws))
    assert hits[0] == 1

    mgr.destroy()
    assert torn_down[0] and not mgr._fast_kernels


def _moe_coalescing_eager_and_compile(rank):
    ws, hidden = dist.get_world_size(), 16
    chunk = hidden // ws
    tp_mesh = init_device_mesh("cpu", (ws,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh("cpu", (ws,), mesh_dim_names=("ep",))

    torch.manual_seed(0)
    x = torch.randn(3, hidden)
    ref_shared = nn.Linear(hidden, hidden, bias=True)
    gate = nn.Linear(hidden, 1, bias=False)
    routed_weights = [torch.randn(hidden, hidden) for _ in range(ws)]
    with torch.no_grad():
        ref_out = sum(x @ w for w in routed_weights) + F.sigmoid(gate(x)) * ref_shared(x)

    # Rowwise-sharded biased down_proj + EP routed branch + replicated sigmoid gate
    down_proj = nn.Linear(hidden, hidden, bias=True)
    style = RowwiseParallel()
    for p in ("weight", "bias"):
        style.shard_param(down_proj, p, tp_mesh)
    with torch.no_grad():
        down_proj.weight.to_local().copy_(ref_shared.weight[:, rank * chunk : (rank + 1) * chunk])
        down_proj.bias.to_local().copy_(ref_shared.bias)
    style.install_forward(down_proj, tp_mesh)
    down_proj._is_hooked = True

    moe = nn.Module()
    moe.gate, moe.experts, moe.shared_experts = gate, nn.Module(), nn.Module()
    moe.experts._is_hooked = True
    moe.shared_experts.down_proj = down_proj
    moe.forward = lambda h: (
        comms_manager.all_reduce_forward(h @ routed_weights[rank], ep_mesh.get_group())
        + F.sigmoid(gate(h)) * down_proj(h[:, rank * chunk : (rank + 1) * chunk])
    )

    with _count_all_reduces() as calls:
        with torch.no_grad():
            torch.testing.assert_close(moe(x), ref_out, atol=1e-5, rtol=1e-5)
        assert calls[0] == 2

        calls[0] = 0
        comms_manager._install_moe_coalescing(moe, tp_mesh.get_group(), ep_mesh.get_group())
        with torch.no_grad():
            torch.testing.assert_close(moe(x), ref_out, atol=1e-5, rtol=1e-5)
        assert calls[0] == 1

    ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
    ar_nodes = []
    compiled = torch.compile(
        moe,
        backend=lambda gm, _: (ar_nodes.append(sum(n.target in ar_targets for n in gm.graph.nodes)), gm)[1],
        fullgraph=True,
    )
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), ref_out, atol=1e-5, rtol=1e-5)
    assert ar_nodes == [1]


def _symm_mem_and_cuda_graph(rank):
    torch.cuda.set_device(rank)
    pg, dev = dist.group.WORLD, torch.device(f"cuda:{rank}")
    total = float(sum(range(1, dist.get_world_size() + 1)))

    comms_manager.destroy()
    symm = SymmMemAllReduce(pg, max_bytes=64 * 1024, device=dev)
    comms_manager.register("all_reduce_forward", symm, teardown=symm.destroy)
    try:
        # Eager + torch.compile(fullgraph=True): small -> SymmMem, oversized (> 64 KiB) -> NCCL fallback
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            for runner in (lambda t: comms_manager.all_reduce_forward(t, pg), compiled):
                for shape in ((4, 1024), (64, 1024)):
                    x = torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev)
                    torch.testing.assert_close(runner(x), torch.full_like(x, total))

        # Training bypasses SymmMem and preserves autograd
        trn = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev, requires_grad=True)
        out = comms_manager.all_reduce_forward(trn, pg)
        out.sum().backward()
        torch.testing.assert_close(out, torch.full_like(trn, total))
        torch.testing.assert_close(trn.grad, torch.ones_like(trn))

        # CUDA graph capture + replay
        static_in = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev)
        static_out = torch.empty_like(static_in)
        with torch.no_grad():
            for _ in range(3):
                static_out.copy_(comms_manager.all_reduce_forward(static_in, pg))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(comms_manager.all_reduce_forward(static_in, pg))
            static_in.fill_(float((rank + 1) * 3))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(static_out, torch.full_like(static_out, total * 3.0))
    finally:
        comms_manager.destroy()


def _deepseek_v2_e2e(rank, model_dir):
    torch.cuda.set_device(rank)
    ws, dev = dist.get_world_size(), torch.device(f"cuda:{rank}")
    input_ids = torch.arange(8, device=dev).unsqueeze(0)

    with torch.no_grad():
        ref_fp32 = DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(dev)(input_ids).logits
        ref_bf16 = (
            DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager")
            .to(dev)(input_ids)
            .logits
        )

    # 1. Default TP=EP=2: MoE coalescing drops 6 -> 4 ARs with exact logits
    with _count_all_reduces() as calls:
        model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir, distributed_config=DistributedConfig(tp_size=ws, ep_size=ws), dtype=torch.float32
        )
        assert model._comms_manager is comms_manager
        assert all(layer.mlp.forward.__name__ == "wrapped_forward" for layer in model.model.layers)
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)
        assert calls[0] == 4

    # 2. ep_implementation="all_to_all": skips coalescing and preserves exact logits
    model = DeepseekV2ForCausalLM.from_pretrained(
        model_dir,
        distributed_config=DistributedConfig(tp_size=ws, ep_size=ws, ep_implementation="all_to_all"),
        dtype=torch.float32,
    )
    assert all(layer.mlp.forward.__name__ != "wrapped_forward" for layer in model.model.layers)
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)

    # 3. tp_all_reduce_implementation="symm_mem": auto-registers SymmMemAllReduce in configure()
    comms_manager.destroy()
    try:
        model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(tp_size=ws, ep_size=ws, tp_all_reduce_implementation="symm_mem"),
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        assert any(isinstance(fn, SymmMemAllReduce) for fn in comms_manager._fast_kernels["all_reduce_forward"])
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids).logits, ref_bf16, atol=5e-2, rtol=5e-2)
    finally:
        comms_manager.destroy()


class TestCommsManager(TestCasePlus):
    def test_moe_coalescing_guards(self):
        mgr = CommsManager()
        tiny_cfg = DeepseekV2ModelTester(None).get_config()

        def hooked_moe():
            moe = DeepseekV2Moe(tiny_cfg)
            moe.experts._is_hooked = moe.shared_experts.down_proj._is_hooked = True
            return moe

        moe = hooked_moe()
        self.assertTrue(mgr._is_coalescable_moe(moe))
        moe.post_mlp_layernorm = nn.RMSNorm(tiny_cfg.hidden_size)
        self.assertFalse(mgr._is_coalescable_moe(moe))

        group = object()
        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: group))
        cases = (
            ("auto", None, True),
            ("auto", "grouped_mm", True),
            ("all_reduce", None, True),
            ("all_to_all", None, False),
            ("auto", "deepgemm_megamoe", False),
        )
        for ep_impl, experts_impl, expected in cases:
            moe = hooked_moe()
            if experts_impl is not None:
                moe.get_experts_implementation = lambda impl=experts_impl: {"": impl}
            cfg = DistributedConfig(tp_size=2, ep_size=2, ep_implementation=ep_impl)
            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
            ):
                mgr.configure(moe, mesh_mgr, cfg)
            self.assertEqual("forward" in moe.__dict__, expected)

    def test_all_reduce_kernel_registry_and_validation(self):
        if is_torch_distributed_available():
            self.assertIs(ALL_REDUCE_KERNELS["symm_mem"], SymmMemAllReduce)

        custom = type("_CustomKernel", (), {})
        try:
            ALL_REDUCE_KERNELS.register("_test_custom_kernel", custom)
            self.assertIs(ALL_REDUCE_KERNELS["_test_custom_kernel"], custom)
        finally:
            AllReduceKernelInterface._global_mapping.pop("_test_custom_kernel", None)

        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: None))
        cfg = DistributedConfig(tp_size=2, tp_all_reduce_implementation="invalid")
        with patch("torch.distributed.is_initialized", return_value=True):
            with self.assertRaises(ValueError):
                comms_manager.configure(nn.Linear(4, 4), mesh_mgr, cfg)

    def test_collectives_eager_and_compile(self):
        run_distributed(world_size=2, backend="gloo")(_collectives_eager_and_compile)()

    def test_overrides_and_teardown(self):
        run_distributed(world_size=2, backend="gloo")(_overrides_and_teardown)()

    def test_moe_coalescing_eager_and_compile(self):
        run_distributed(world_size=2, backend="gloo")(_moe_coalescing_eager_and_compile)()

    @require_torch_multi_gpu
    def test_symm_mem_and_cuda_graph(self):
        run_distributed(world_size=2, backend="nccl")(_symm_mem_and_cuda_graph)()

    @require_torch_multi_gpu
    def test_deepseek_v2_end_to_end(self):
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(DeepseekV2ModelTester(None).get_config()).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_deepseek_v2_e2e)(tmpdir)
