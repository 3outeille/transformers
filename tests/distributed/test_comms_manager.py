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
"""Executable specification for CommsManager:

1. Collectives & overrides: traceable forward/backward collectives under torch.compile(fullgraph=True),
   optional fast-kernel registration, None fallback to torch.distributed, and teardown on destroy().
2. MoE coalescing: collapses sibling EP + TP all-reduces into one per linear MoE block (eager & compile),
   preserving 1x rank-0 bias and gating, while skipping non-linear blocks, all_to_all, and MegaMoE.
3. Fast inference kernels: ALL_REDUCE_KERNELS registry + SymmMemAllReduce (decode fast path, large-prefill
   and training fallback, CUDA graph capture, and torch.compile via transformers::fast_all_reduce).
4. End-to-end wiring: DeepseekV2ForCausalLM(TP=EP=2) via DistributedConfig matching single-GPU logits.
"""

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


@contextlib.contextmanager
def _count_all_reduces(mgr: CommsManager = comms_manager):
    """Count all_reduce_forward calls via a pass-through override (returns None -> runs baseline)."""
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
# Distributed workers (top-level functions required by multiprocessing.spawn)
# ---------------------------------------------------------------------------


def _worker_collectives_and_overrides(rank):
    pg, world_size = dist.group.WORLD, dist.get_world_size()
    expected_sum = float(sum(range(1, world_size + 1)))
    mgr = CommsManager()

    # 1. Forward + backward collectives trace cleanly under torch.compile(fullgraph=True)
    #    for both inference (no_grad) and training (autograd).
    def collective_step(x):
        x = mgr.all_reduce_backward(x, pg)
        return mgr.all_reduce_forward(x * float(rank + 1), pg)

    compiled = torch.compile(collective_step, fullgraph=True)

    with torch.no_grad():
        torch.testing.assert_close(compiled(torch.ones((2, 4))), torch.full((2, 4), expected_sum))

    x_train = torch.ones((2, 4), requires_grad=True)
    y_train = compiled(x_train)
    y_train.sum().backward()
    torch.testing.assert_close(y_train, torch.full_like(y_train, expected_sum))
    torch.testing.assert_close(x_train.grad, torch.full_like(x_train, expected_sum))

    # 2. Fast-kernel overrides intercept eligible tensors, return None to fall back to
    #    torch.distributed, and release resources on destroy().
    hits = 0
    torn_down = False

    def small_only_kernel(tensor, group):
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

    mgr.register("all_reduce_forward", small_only_kernel, teardown=teardown)
    with torch.no_grad():
        small = mgr.all_reduce_forward(torch.ones((2, 4)), pg)
        large = mgr.all_reduce_forward(torch.ones((8, 8)), pg)

    assert hits == 1
    torch.testing.assert_close(small, torch.full_like(small, float(world_size) + 100.0))
    torch.testing.assert_close(large, torch.full_like(large, float(world_size)))

    mgr.destroy()
    assert torn_down and not mgr._fast_kernels


def _worker_moe_coalescing_bias_and_compile(rank):
    world_size, hidden = dist.get_world_size(), 16
    chunk = hidden // world_size
    tp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))

    # Build a single-GPU reference MoE: routed(x) + sigmoid(gate(x)) * shared_with_bias(x)
    torch.manual_seed(0)
    x = torch.randn(3, hidden)
    ref_shared = nn.Linear(hidden, hidden, bias=True)
    gate = nn.Linear(hidden, 1, bias=False)
    routed_weights = [torch.randn(hidden, hidden) for _ in range(world_size)]
    with torch.no_grad():
        ref_out = sum(x @ w for w in routed_weights) + F.sigmoid(gate(x)) * ref_shared(x)

    # Shard shared_experts.down_proj with RowwiseParallel (rank 0 adds 1x bias before reducing)
    down_proj = nn.Linear(hidden, hidden, bias=True)
    rowwise = RowwiseParallel()
    rowwise.shard_param(down_proj, "weight", tp_mesh)
    rowwise.shard_param(down_proj, "bias", tp_mesh)
    with torch.no_grad():
        down_proj.weight.to_local().copy_(ref_shared.weight[:, rank * chunk : (rank + 1) * chunk])
        down_proj.bias.to_local().copy_(ref_shared.bias)
    rowwise.install_forward(down_proj, tp_mesh)
    down_proj._is_hooked = True

    moe = nn.Module()
    moe.gate, moe.experts, moe.shared_experts = gate, nn.Module(), nn.Module()
    moe.experts._is_hooked = True
    moe.shared_experts.down_proj = down_proj
    moe.forward = lambda h: (
        comms_manager.all_reduce_forward(h @ routed_weights[rank], ep_mesh.get_group())
        + F.sigmoid(gate(h)) * down_proj(h[:, rank * chunk : (rank + 1) * chunk])
    )

    # Before coalescing: 2 all-reduces (EP routed + TP shared); after coalescing: 1 all-reduce
    with _count_all_reduces() as calls:
        with torch.no_grad():
            torch.testing.assert_close(moe(x), ref_out, atol=1e-5, rtol=1e-5)
        assert calls[0] == 2

        calls[0] = 0
        comms_manager._install_moe_coalescing(moe, tp_mesh.get_group(), ep_mesh.get_group())
        with torch.no_grad():
            torch.testing.assert_close(moe(x), ref_out, atol=1e-5, rtol=1e-5)
        assert calls[0] == 1

    # Under torch.compile(fullgraph=True), the traced graph contains exactly 1 all_reduce node
    ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
    ar_node_counts = []

    def count_ar_nodes(gm, _example_inputs):
        ar_node_counts.append(sum(n.target in ar_targets for n in gm.graph.nodes))
        return gm

    compiled = torch.compile(moe, backend=count_ar_nodes, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), ref_out, atol=1e-5, rtol=1e-5)
    assert ar_node_counts == [1]


def _worker_symm_mem_kernel(rank):
    torch.cuda.set_device(rank)
    pg, dev = dist.group.WORLD, torch.device(f"cuda:{rank}")
    expected_sum = float(sum(range(1, dist.get_world_size() + 1)))

    comms_manager.destroy()
    symm = SymmMemAllReduce(pg, max_bytes=64 * 1024, device=dev)
    comms_manager.register("all_reduce_forward", symm, teardown=symm.destroy)
    try:
        # 1. Both eager and torch.compile(fullgraph=True) handle small decode tensors via SymmMem
        #    and fall back to NCCL for large prefills (> max_bytes).
        eager = lambda t: comms_manager.all_reduce_forward(t, pg)  # noqa: E731
        compiled = torch.compile(eager, fullgraph=True)
        with torch.no_grad():
            for runner in (eager, compiled):
                for shape in ((4, 1024), (64, 1024)):
                    x = torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev)
                    torch.testing.assert_close(runner(x), torch.full_like(x, expected_sum))

        # 2. Training tensors bypass SymmMem so autograd stays exact.
        x_train = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev, requires_grad=True)
        y_train = comms_manager.all_reduce_forward(x_train, pg)
        y_train.sum().backward()
        torch.testing.assert_close(y_train, torch.full_like(y_train, expected_sum))
        torch.testing.assert_close(x_train.grad, torch.ones_like(x_train))

        # 3. SymmMem captures and replays cleanly inside a CUDA graph.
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
            torch.testing.assert_close(static_out, torch.full_like(static_out, expected_sum * 3.0))
    finally:
        comms_manager.destroy()


def _worker_deepseek_v2_end_to_end(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size, dev = dist.get_world_size(), torch.device(f"cuda:{rank}")
    input_ids = torch.arange(8, device=dev).unsqueeze(0)

    with torch.no_grad():
        ref_model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager"
        ).to(dev)
        ref_fp32 = ref_model(input_ids).logits
        ref_bf16 = ref_model.to(torch.bfloat16)(input_ids).logits

    # 1. Default TP=EP=2: MoE coalescing reduces 2 layers from 6 -> 4 all-reduces with exact logits.
    with _count_all_reduces() as calls:
        model = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size),
            dtype=torch.float32,
            attn_implementation="eager",
        )
        assert all(layer.mlp.forward.__name__ == "wrapped_forward" for layer in model.model.layers)
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)
        assert calls[0] == 4

    # 2. ep_implementation="all_to_all": routed output is already full, so coalescing is skipped.
    model = DeepseekV2ForCausalLM.from_pretrained(
        model_dir,
        distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size, ep_implementation="all_to_all"),
        dtype=torch.float32,
        attn_implementation="eager",
    )
    assert all(layer.mlp.forward.__name__ != "wrapped_forward" for layer in model.model.layers)
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids).logits, ref_fp32, atol=1e-4, rtol=1e-4)

    # 3. tp_all_reduce_implementation="symm_mem": configure() wires SymmMemAllReduce automatically.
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
            torch.testing.assert_close(model(input_ids).logits, ref_bf16, atol=5e-2, rtol=5e-2)
    finally:
        comms_manager.destroy()


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestCommsManager(TestCasePlus):
    def test_collectives_and_overrides(self):
        """Collectives trace under torch.compile(fullgraph=True); overrides intercept, fall back, and tear down."""
        run_distributed(world_size=2, backend="gloo")(_worker_collectives_and_overrides)()

    def test_moe_coalescing_guards(self):
        """Coalescing applies only to linear MoE blocks running all-reduce EP (skips norms, all_to_all, MegaMoE)."""
        mgr = CommsManager()
        tiny_cfg = DeepseekV2ModelTester(None).get_config()

        def hooked_moe():
            moe = DeepseekV2Moe(tiny_cfg)
            moe.experts._is_hooked = moe.shared_experts.down_proj._is_hooked = True
            return moe

        # Linear MoE block passes; adding a post-combine norm disqualifies it
        moe = hooked_moe()
        self.assertTrue(mgr._is_coalescable_moe(moe))
        moe.post_mlp_layernorm = nn.RMSNorm(tiny_cfg.hidden_size)
        self.assertFalse(mgr._is_coalescable_moe(moe))

        # configure() only installs coalescing when EP finishes with all_reduce_forward
        group = object()
        mesh_mgr = SimpleNamespace(get_mesh=lambda _name: SimpleNamespace(get_group=lambda: group))
        cases = (
            ("auto", None, True),  # default EP uses AllReduceEP at inference -> coalescable
            ("all_reduce", None, True),  # explicit AllReduceEP -> coalescable
            ("all_to_all", None, False),  # AllToAllEP returns full output -> skip
            ("auto", "deepgemm_megamoe", False),  # MegaMoE uses all_gather (full output) -> skip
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

    def test_moe_coalescing_bias_and_compile(self):
        """Coalescing collapses 2 sibling all-reduces to 1 (eager & compile) while keeping 1x rank-0 bias and gating."""
        run_distributed(world_size=2, backend="gloo")(_worker_moe_coalescing_bias_and_compile)()

    def test_all_reduce_kernel_registry(self):
        """ALL_REDUCE_KERNELS ships symm_mem, accepts custom registrations, and configure() rejects unknown names."""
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

    @require_torch_multi_gpu
    def test_symm_mem_kernel(self):
        """SymmMemAllReduce accelerates decode, falls back on prefill/training, captures CUDA graphs, and compiles."""
        run_distributed(world_size=2, backend="nccl")(_worker_symm_mem_kernel)()

    @require_torch_multi_gpu
    def test_deepseek_v2_end_to_end(self):
        """DeepseekV2ForCausalLM(TP=EP=2): coalescing (6 -> 4 ARs), all_to_all skip, and symm_mem wiring."""
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(DeepseekV2ModelTester(None).get_config()).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_worker_deepseek_v2_end_to_end)(tmpdir)
