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
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from tests.distributed_testing_utils import run_distributed
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM
from transformers.distributed import DistributedConfig
from transformers.distributed.comms import (
    ALL_REDUCE_KERNELS,
    AllReduceKernelInterface,
    CommsManager,
    SymmMemAllReduce,
    comms_manager,
)
from transformers.distributed.tensor_parallel import RowwiseParallel
from transformers.testing_utils import TestCasePlus, require_torch_multi_gpu
from transformers.utils.import_utils import is_torch_distributed_available


def _tiny_deepseek_v2_config() -> DeepseekV2Config:
    return DeepseekV2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        first_k_dense_replace=0,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=None,
    )


def _make_moe(*, nonlinear: bool = False, experts_impl: str | None = None) -> nn.Module:
    moe = nn.Module()
    moe.gate = nn.Linear(8, 2)
    moe.experts = nn.Module()
    moe.experts._is_hooked = True
    moe.shared_experts = nn.Module()
    moe.shared_experts.down_proj = nn.Linear(8, 8)
    moe.shared_experts.down_proj._is_hooked = True
    if nonlinear:
        moe.post_mlp_layernorm = nn.RMSNorm(8)
    if experts_impl is not None:
        moe.get_experts_implementation = lambda: {"": experts_impl}
    return moe


class _DummyMeshManager:
    def __init__(self, group=None):
        self._group = group

    def get_mesh(self, _name):
        return self

    def get_group(self):
        return self._group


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


# ---------------------------------------------------------------------------
# Distributed workers
# ---------------------------------------------------------------------------


def _collectives_eager_and_compile(rank):
    pg, world_size = dist.group.WORLD, dist.get_world_size()
    total = float(sum(range(1, world_size + 1)))
    mgr = CommsManager()

    # Eager inference: all_reduce_forward, all_gather, all_to_all
    with torch.no_grad():
        reduced = mgr.all_reduce_forward(torch.full((4, 8), float(rank + 1)), pg)
        torch.testing.assert_close(reduced, torch.full_like(reduced, total))

        gathered = mgr.all_gather(torch.full((2, 8), float(rank + 1)), pg)
        for r in range(world_size):
            torch.testing.assert_close(gathered[2 * r : 2 * (r + 1)], torch.full((2, 8), float(r + 1)))

        splits = [2] * world_size
        recvd = mgr.all_to_all(torch.full((2 * world_size, 4), float(rank + 1)), splits, splits, pg)
        for r in range(world_size):
            torch.testing.assert_close(recvd[2 * r : 2 * (r + 1)], torch.full((2, 4), float(r + 1)))

    # Eager training: forward AR (identity bwd) + backward-only AR (identity fwd)
    x_fwd = torch.full((4, 8), float(rank + 1), requires_grad=True)
    y_fwd = mgr.all_reduce_forward(x_fwd, pg)
    torch.testing.assert_close(y_fwd, torch.full_like(y_fwd, total))
    y_fwd.sum().backward()
    torch.testing.assert_close(x_fwd.grad, torch.ones_like(x_fwd))

    x_bwd = torch.full((4, 8), 2.0, requires_grad=True)
    y_bwd = mgr.all_reduce_backward(x_bwd, pg)
    torch.testing.assert_close(y_bwd, x_bwd)
    (y_bwd * float(rank + 1)).sum().backward()
    torch.testing.assert_close(x_bwd.grad, torch.full_like(x_bwd, total))

    # torch.compile(fullgraph=True) for both inference and training
    compiled = torch.compile(
        lambda t: mgr.all_reduce_forward(mgr.all_reduce_backward(t, pg) * float(rank + 1), pg),
        fullgraph=True,
    )
    with torch.no_grad():
        torch.testing.assert_close(compiled(torch.ones((4, 8))), torch.full((4, 8), total))

    x_trn = torch.ones((4, 8), requires_grad=True)
    y_trn = compiled(x_trn)
    torch.testing.assert_close(y_trn, torch.full_like(y_trn, total))
    y_trn.sum().backward()
    torch.testing.assert_close(x_trn.grad, torch.full_like(x_trn, total))


def _overrides_and_teardown(rank):
    pg, world_size = dist.group.WORLD, float(dist.get_world_size())
    mgr = CommsManager()
    hits, torn_down = 0, False

    def small_only(tensor, group):
        nonlocal hits
        if tensor.numel() > 16:
            return None
        hits += 1
        out = tensor.clone()
        dist.all_reduce(out, group=group)
        return out + 100.0

    def teardown():
        nonlocal torn_down
        torn_down = True

    mgr.register("all_reduce_forward", small_only, teardown=teardown)
    with torch.no_grad():
        small = mgr.all_reduce_forward(torch.ones((2, 4)), pg)
        large = mgr.all_reduce_forward(torch.ones((8, 8)), pg)

    assert hits == 1
    torch.testing.assert_close(small, torch.full_like(small, world_size + 100.0))
    torch.testing.assert_close(large, torch.full_like(large, world_size))

    mgr.destroy()
    assert torn_down and not mgr._fast_kernels


def _moe_coalescing_eager_and_compile(rank):
    world_size, hidden = dist.get_world_size(), 16
    chunk = hidden // world_size
    tp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))

    torch.manual_seed(0)
    x = torch.randn(3, hidden)
    ref_shared = nn.Linear(hidden, hidden, bias=True)
    gate = nn.Linear(hidden, 1, bias=False)
    routed_weights = [torch.randn(hidden, hidden) for _ in range(world_size)]
    with torch.no_grad():
        ref_out = sum(x @ w for w in routed_weights) + F.sigmoid(gate(x)) * ref_shared(x)

    # Rowwise-sharded biased down_proj + EP routed branch + replicated sigmoid gate
    down_proj = nn.Linear(hidden, hidden, bias=True)
    style = RowwiseParallel()
    style.shard_param(down_proj, "weight", tp_mesh)
    style.shard_param(down_proj, "bias", tp_mesh)
    with torch.no_grad():
        down_proj.weight.to_local().copy_(ref_shared.weight[:, rank * chunk : (rank + 1) * chunk])
        down_proj.bias.to_local().copy_(ref_shared.bias)
    style.install_forward(down_proj, tp_mesh)
    down_proj._is_hooked = True

    class MoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = gate
            self.experts = nn.Module()
            self.experts._is_hooked = True
            self.shared_experts = nn.Module()
            self.shared_experts.down_proj = down_proj

        def forward(self, h):
            routed = comms_manager.all_reduce_forward(h @ routed_weights[rank], ep_mesh.get_group())
            shared = F.sigmoid(gate(h)) * down_proj(h[:, rank * chunk : (rank + 1) * chunk])
            return routed + shared

    moe = MoE()
    with _count_all_reduces() as calls:
        with torch.no_grad():
            unfused = moe(x)
        assert calls[0] == 2
        torch.testing.assert_close(unfused, ref_out, atol=1e-5, rtol=1e-5)

        calls[0] = 0
        comms_manager._install_moe_coalescing(moe, tp_mesh.get_group(), ep_mesh.get_group())
        with torch.no_grad():
            coalesced = moe(x)
        assert calls[0] == 1
        torch.testing.assert_close(coalesced, ref_out, atol=1e-5, rtol=1e-5)

    # Under torch.compile(fullgraph=True), coalescing emits a single functional all_reduce node
    ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
    ar_nodes = []

    def count_nodes(gm, _example_inputs):
        ar_nodes.append(sum(1 for n in gm.graph.nodes if n.target in ar_targets))
        return gm

    compiled = torch.compile(moe, backend=count_nodes, fullgraph=True)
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
        # Small -> SymmMem; oversized (> 64 KiB) -> NCCL fallback
        with torch.no_grad():
            for shape in ((4, 1024), (64, 1024)):
                t = torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev)
                torch.testing.assert_close(comms_manager.all_reduce_forward(t, pg), torch.full_like(t, total))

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

        # torch.compile(fullgraph=True) via transformers::fast_all_reduce (fast path + large fallback)
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            for shape in ((4, 1024), (64, 1024)):
                x = torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev)
                torch.testing.assert_close(compiled(x), torch.full_like(x, total))
    finally:
        comms_manager.destroy()


def _deepseek_v2_e2e(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size = dist.get_world_size()
    dev = torch.device(f"cuda:{rank}")
    input_ids = torch.arange(8, device=dev).unsqueeze(0)

    ref_fp32 = DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(dev)
    ref_bf16 = DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager").to(
        dev
    )
    with torch.no_grad():
        ref_logits_fp32 = ref_fp32(input_ids).logits
        ref_logits_bf16 = ref_bf16(input_ids).logits

    # 1. Default TP=EP=2: MoE coalescing drops 6 -> 4 all-reduces with exact logits
    with _count_all_reduces() as calls:
        model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size),
            dtype=torch.float32,
        )
        assert model._comms_manager is comms_manager
        assert all(layer.mlp.forward.__name__ == "wrapped_forward" for layer in model.model.layers)
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids).logits, ref_logits_fp32, atol=1e-4, rtol=1e-4)
        assert calls[0] == 4

    # 2. ep_implementation="all_to_all": skips coalescing and preserves exact logits
    model = DeepseekV2ForCausalLM.from_pretrained(
        model_dir,
        distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size, ep_implementation="all_to_all"),
        dtype=torch.float32,
    )
    assert all(layer.mlp.forward.__name__ != "wrapped_forward" for layer in model.model.layers)
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids).logits, ref_logits_fp32, atol=1e-4, rtol=1e-4)

    # 3. tp_all_reduce_implementation="symm_mem": auto-registers SymmMemAllReduce in configure()
    comms_manager.destroy()
    try:
        model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(
                tp_size=world_size, ep_size=world_size, tp_all_reduce_implementation="symm_mem"
            ),
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        assert any(isinstance(fn, SymmMemAllReduce) for fn in comms_manager._fast_kernels["all_reduce_forward"])
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids).logits, ref_logits_bf16, atol=5e-2, rtol=5e-2)
    finally:
        comms_manager.destroy()


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestCommsManager(TestCasePlus):
    def test_moe_coalescing_guards(self):
        """Coalescing requires linear MoE blocks and all-reduce EP (skips norms, all_to_all, MegaMoE)."""
        mgr = CommsManager()
        linear_moe, nonlinear_moe = _make_moe(), _make_moe(nonlinear=True)
        self.assertTrue(mgr._is_coalescable_moe(linear_moe))
        self.assertFalse(mgr._is_coalescable_moe(nonlinear_moe))

        cases = (
            ("auto", None, True),
            ("auto", "grouped_mm", True),
            ("all_reduce", None, True),
            ("all_to_all", None, False),
            ("auto", "deepgemm_megamoe", False),
        )
        for ep_impl, experts_impl, should_coalesce in cases:
            moe = _make_moe(experts_impl=experts_impl)
            cfg = DistributedConfig(tp_size=2, ep_size=2, ep_implementation=ep_impl)
            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
            ):
                mgr.configure(moe, _DummyMeshManager(object()), cfg)
            self.assertEqual("forward" in moe.__dict__, should_coalesce)

    def test_all_reduce_kernel_registry_and_validation(self):
        """ALL_REDUCE_KERNELS exposes symm_mem, accepts custom registrations, and configure() rejects unknown names."""
        if is_torch_distributed_available():
            self.assertIs(ALL_REDUCE_KERNELS["symm_mem"], SymmMemAllReduce)

        class _CustomKernel:
            def __init__(self, group, *, model=None, **_kwargs):
                self.group, self.model = group, model

        try:
            ALL_REDUCE_KERNELS.register("_test_custom_kernel", _CustomKernel)
            self.assertIs(ALL_REDUCE_KERNELS["_test_custom_kernel"], _CustomKernel)
        finally:
            AllReduceKernelInterface._global_mapping.pop("_test_custom_kernel", None)

        cfg = DistributedConfig(tp_size=2, tp_all_reduce_implementation="invalid")
        with patch("torch.distributed.is_initialized", return_value=True):
            with self.assertRaises(ValueError):
                comms_manager.configure(nn.Linear(4, 4), _DummyMeshManager(), cfg)

    def test_collectives_eager_and_compile(self):
        """Baseline collectives match single-rank math in eager and torch.compile(fullgraph=True) for inference & training."""
        run_distributed(world_size=2, backend="gloo")(_collectives_eager_and_compile)()

    def test_overrides_and_teardown(self):
        """Registered fast kernels intercept eligible calls, return None to fall back, and clean up on destroy()."""
        run_distributed(world_size=2, backend="gloo")(_overrides_and_teardown)()

    def test_moe_coalescing_eager_and_compile(self):
        """MoE coalescing collapses TP + EP all-reduces to 1 in eager & compile while preserving rank-0 bias and gating."""
        run_distributed(world_size=2, backend="gloo")(_moe_coalescing_eager_and_compile)()

    @require_torch_multi_gpu
    def test_symm_mem_and_cuda_graph(self):
        """SymmMemAllReduce handles decode tensors, falls back on large/training, captures in CUDA graphs, and compiles."""
        run_distributed(world_size=2, backend="nccl")(_symm_mem_and_cuda_graph)()

    @require_torch_multi_gpu
    def test_deepseek_v2_end_to_end(self):
        """DeepSeek-V2 TP=EP=2: default coalescing (6 -> 4 ARs), all_to_all skip, and symm_mem auto-registration."""
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(_tiny_deepseek_v2_config()).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_deepseek_v2_e2e)(tmpdir)
