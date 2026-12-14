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


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _device(rank: int) -> torch.device:
    return torch.device(f"cuda:{rank}") if dist.get_backend() == "nccl" else torch.device("cpu")


def _rank_sum() -> float:
    return float(sum(range(1, dist.get_world_size() + 1)))


def _same_rank_tp_ep_meshes():
    """Create two distinct ProcessGroups over the exact same ranks (simulating TP == EP)."""
    device_type = "cuda" if dist.get_backend() == "nccl" else "cpu"
    world_size = dist.get_world_size()
    tp_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("ep",))
    assert tp_mesh.get_group() is not ep_mesh.get_group()
    return tp_mesh, ep_mesh


@contextlib.contextmanager
def _count_all_reduces(mgr: CommsManager = comms_manager):
    """Spy on underlying `all_reduce_forward` invocations without altering their execution."""
    counter = [0]

    def spy(_tensor, _group):
        counter[0] += 1
        return None

    mgr.destroy()
    mgr.register("all_reduce_forward", spy)
    try:
        yield counter
    finally:
        mgr.destroy()


# ---------------------------------------------------------------------------
# Distributed worker functions (each tests one focused contract)
# ---------------------------------------------------------------------------


def _collectives_train_and_inference(rank):
    pg, world_size, dev, total = dist.group.WORLD, dist.get_world_size(), _device(rank), _rank_sum()
    mgr = CommsManager()

    # Inference: all_reduce_forward, all_gather, all_to_all
    with torch.no_grad():
        reduced = mgr.all_reduce_forward(torch.full((4, 8), float(rank + 1), device=dev), pg)
        torch.testing.assert_close(reduced, torch.full_like(reduced, total))

        gathered = mgr.all_gather(torch.full((2, 8), float(rank + 1), device=dev), pg)
        for r in range(world_size):
            torch.testing.assert_close(gathered[2 * r : 2 * (r + 1)], torch.full((2, 8), float(r + 1), device=dev))

        splits = [2] * world_size
        recvd = mgr.all_to_all(torch.full((2 * world_size, 4), float(rank + 1), device=dev), splits, splits, pg)
        for r in range(world_size):
            torch.testing.assert_close(recvd[2 * r : 2 * (r + 1)], torch.full((2, 4), float(r + 1), device=dev))

    # Training: forward all_reduce_forward (identity backward) + backward-only all_reduce_backward (identity forward)
    x_fwd = torch.full((4, 8), float(rank + 1), device=dev, requires_grad=True)
    y_fwd = mgr.all_reduce_forward(x_fwd, pg)
    torch.testing.assert_close(y_fwd, torch.full_like(y_fwd, total))
    y_fwd.sum().backward()
    torch.testing.assert_close(x_fwd.grad, torch.ones_like(x_fwd))

    x_bwd = torch.full((4, 8), 2.0, device=dev, requires_grad=True)
    y_bwd = mgr.all_reduce_backward(x_bwd, pg)
    torch.testing.assert_close(y_bwd, x_bwd)
    (y_bwd * float(rank + 1)).sum().backward()
    torch.testing.assert_close(x_bwd.grad, torch.full_like(x_bwd, total))


def _compile_fullgraph(rank):
    pg, dev, total = dist.group.WORLD, _device(rank), _rank_sum()
    mgr = CommsManager()

    def fn(t):
        t = mgr.all_reduce_backward(t, pg)
        return mgr.all_reduce_forward(t * float(rank + 1), pg)

    compiled = torch.compile(fn, fullgraph=True)

    with torch.no_grad():
        y_inf = compiled(torch.ones((4, 8), device=dev))
        torch.testing.assert_close(y_inf, torch.full_like(y_inf, total))

    x_trn = torch.ones((4, 8), device=dev, requires_grad=True)
    y_trn = compiled(x_trn)
    torch.testing.assert_close(y_trn, torch.full_like(y_trn, total))
    y_trn.sum().backward()
    torch.testing.assert_close(x_trn.grad, torch.full_like(x_trn, total))


def _overrides_and_teardown(rank):
    pg, dev, world_size = dist.group.WORLD, _device(rank), float(dist.get_world_size())
    mgr = CommsManager()
    hits, torn_down = 0, False

    def small_only(tensor, group):
        nonlocal hits
        if tensor.numel() > 16:
            return None  # decline -> fall through to baseline
        hits += 1
        out = tensor.clone()
        dist.all_reduce(out, group=group)
        return out + 100.0

    def teardown():
        nonlocal torn_down
        torn_down = True

    mgr.register("all_reduce_forward", small_only, teardown=teardown)
    with torch.no_grad():
        small = mgr.all_reduce_forward(torch.ones((2, 4), device=dev), pg)
        large = mgr.all_reduce_forward(torch.ones((8, 8), device=dev), pg)

    assert hits == 1
    torch.testing.assert_close(small, torch.full_like(small, world_size + 100.0))
    torch.testing.assert_close(large, torch.full_like(large, world_size))

    mgr.destroy()
    assert torn_down and not mgr._fast_kernels


def _moe_coalescing_with_bias_and_gate(rank):
    dev, world_size, hidden = _device(rank), dist.get_world_size(), 16
    chunk = hidden // world_size
    tp_mesh, ep_mesh = _same_rank_tp_ep_meshes()

    torch.manual_seed(0)
    x = torch.randn(3, hidden, device=dev)
    ref_shared = nn.Linear(hidden, hidden, bias=True, device=dev)
    gate = nn.Linear(hidden, 1, bias=False, device=dev)
    routed_weights = [torch.randn(hidden, hidden, device=dev) for _ in range(world_size)]

    with torch.no_grad():
        ref_out = sum(x @ w for w in routed_weights) + F.sigmoid(gate(x)) * ref_shared(x)

    # Rowwise-sharded biased linear + EP routed branch + replicated sigmoid gate
    down_proj = nn.Linear(hidden, hidden, bias=True, device=dev)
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
            self.experts._is_hooked = True  # routed experts all-reduce on EP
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
        assert calls[0] == 1  # ep_group + tp_group collapsed to 1 AR, preserving 1x bias
        torch.testing.assert_close(coalesced, ref_out, atol=1e-5, rtol=1e-5)


def _reduce_once_under_compile(rank):
    dev = _device(rank)
    tp_mesh, ep_mesh = _same_rank_tp_ep_meshes()

    class SiblingARBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Module()
            self.experts._is_hooked = True  # routed experts all-reduce on EP
            self.shared_experts = nn.Module()
            self.shared_experts.down_proj = nn.Identity()
            self.shared_experts.down_proj._is_hooked = True

        def forward(self, a, b):
            return comms_manager.all_reduce_forward(a, ep_mesh.get_group()).view(
                2, 4, 8
            ) + comms_manager.all_reduce_forward(b, tp_mesh.get_group())

    block = SiblingARBlock()
    a = torch.full((8, 8), float(rank + 1), device=dev)
    b = torch.full((2, 4, 8), float(rank + 10), device=dev)
    with torch.no_grad():
        ref = block(a.clone(), b.clone())

    comms_manager._install_moe_coalescing(block, tp_mesh.get_group(), ep_mesh.get_group())

    ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
    ar_nodes = []

    def count_nodes(gm, _example_inputs):
        ar_nodes.append(sum(1 for n in gm.graph.nodes if n.target in ar_targets))
        return gm

    compiled = torch.compile(block, backend=count_nodes, fullgraph=True)
    with torch.no_grad():
        out = compiled(a, b)
    assert ar_nodes == [1], f"Expected 1 compiled all_reduce node, got {ar_nodes}"
    torch.testing.assert_close(out, ref)


def _symm_mem_and_cuda_graph(rank):
    torch.cuda.set_device(rank)
    pg, dev, total = dist.group.WORLD, torch.device(f"cuda:{rank}"), _rank_sum()
    comms_manager.destroy()
    symm = SymmMemAllReduce(pg, max_bytes=64 * 1024, device=dev)
    comms_manager.register("all_reduce_forward", symm, teardown=symm.destroy)

    try:
        # Small tensor -> SymmMem; large tensor (> 64 KiB) -> NCCL fallback
        with torch.no_grad():
            for shape in ((4, 1024), (64, 1024)):
                t = torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev)
                torch.testing.assert_close(comms_manager.all_reduce_forward(t, pg), torch.full_like(t, total))

        # Training -> declines SymmMem, preserves autograd
        trn = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev, requires_grad=True)
        out = comms_manager.all_reduce_forward(trn, pg)
        torch.testing.assert_close(out, torch.full_like(trn, total))
        out.sum().backward()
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

        # torch.compile(fullgraph=True) via `transformers::fast_all_reduce` (both fast path and large fallback)
        compiled = torch.compile(lambda t: comms_manager.all_reduce_forward(t, pg), fullgraph=True)
        with torch.no_grad():
            for shape in ((4, 1024), (64, 1024)):
                x = torch.full(shape, float(rank + 1), dtype=torch.bfloat16, device=dev)
                torch.testing.assert_close(compiled(x), torch.full_like(x, total))
    finally:
        comms_manager.destroy()


def _deepseek_v2_end_to_end(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size = dist.get_world_size()

    with _count_all_reduces() as calls:
        model_dist = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size),
            dtype=torch.float32,
        )
        model_ref = DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(model_dist.device)

        assert model_dist._comms_manager is comms_manager
        assert all(layer.mlp.forward.__name__ == "wrapped_forward" for layer in model_dist.model.layers)

        input_ids = torch.arange(8, device=model_dist.device).unsqueeze(0)
        with torch.no_grad():
            dist_logits = model_dist(input_ids).logits
            ref_logits = model_ref(input_ids).logits

        # 2 layers x (1 attention o_proj + 1 coalesced MoE) = 4 all_reduces instead of 6
        assert calls[0] == 4, f"Expected 4 all_reduces, got {calls[0]}"
        torch.testing.assert_close(dist_logits, ref_logits, atol=1e-4, rtol=1e-4)


def _deepseek_v2_all_to_all_skips_coalescing(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size = dist.get_world_size()

    model_dist = DeepseekV2ForCausalLM.from_pretrained(
        model_dir,
        distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size, ep_implementation="all_to_all"),
        dtype=torch.float32,
    )
    model_ref = DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(model_dist.device)

    input_ids = torch.arange(8, device=model_dist.device).unsqueeze(0)
    with torch.no_grad():
        dist_logits = model_dist(input_ids).logits
        ref_logits = model_ref(input_ids).logits

    torch.testing.assert_close(dist_logits, ref_logits, atol=1e-4, rtol=1e-4)
    assert all(layer.mlp.forward.__name__ != "wrapped_forward" for layer in model_dist.model.layers)


def _distributed_config_symm_mem_e2e(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size = dist.get_world_size()

    comms_manager.destroy()
    try:
        model_dist = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(
                tp_size=world_size,
                ep_size=world_size,
                tp_all_reduce_implementation="symm_mem",
            ),
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        model_ref = DeepseekV2ForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="eager"
        ).to(model_dist.device)

        assert any(isinstance(fn, SymmMemAllReduce) for fn in comms_manager._fast_kernels["all_reduce_forward"])

        input_ids = torch.arange(8, device=model_dist.device).unsqueeze(0)
        with torch.no_grad():
            dist_logits = model_dist(input_ids).logits
            ref_logits = model_ref(input_ids).logits
        torch.testing.assert_close(dist_logits, ref_logits, atol=5e-2, rtol=5e-2)
    finally:
        comms_manager.destroy()


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------


class TestCommsManager(TestCasePlus):
    def test_find_coalescable_moe_blocks_skips_nonlinear(self):
        """Only MoE blocks without post-combine non-linearities (e.g. `post_mlp_layernorm`) are coalesced."""
        linear_moe, nonlinear_moe = nn.Module(), nn.Module()
        for moe in (linear_moe, nonlinear_moe):
            moe.gate = nn.Linear(8, 2)
            moe.experts = nn.Module()
            moe.experts._is_hooked = True
            moe.shared_experts = nn.Module()
            moe.shared_experts.down_proj = nn.Linear(8, 8)
            moe.shared_experts.down_proj._is_hooked = True
        nonlinear_moe.post_mlp_layernorm = nn.RMSNorm(8)

        mgr = CommsManager()
        self.assertTrue(mgr._is_coalescable_moe(linear_moe))
        self.assertFalse(mgr._is_coalescable_moe(nonlinear_moe))

        orig_linear_fwd, orig_nonlinear_fwd = linear_moe.forward, nonlinear_moe.forward
        root = nn.ModuleDict({"linear": linear_moe, "nonlinear": nonlinear_moe})
        mgr._install_moe_coalescing(root, object(), object())
        # The wrapper is installed as an instance attribute on the linear block only
        self.assertIn("forward", linear_moe.__dict__)
        self.assertNotEqual(linear_moe.forward, orig_linear_fwd)
        self.assertNotIn("forward", nonlinear_moe.__dict__)
        self.assertEqual(nonlinear_moe.forward, orig_nonlinear_fwd)

    def test_find_coalescable_moe_blocks_checks_ep_implementation(self):
        """Coalescing skips MegaMoE experts and non-all-reduce `ep_implementation` configs."""

        def make_moe(experts_impl=None):
            moe = nn.Module()
            moe.gate = nn.Linear(8, 2)
            moe.experts = nn.Module()
            moe.experts._is_hooked = True
            moe.shared_experts = nn.Module()
            moe.shared_experts.down_proj = nn.Linear(8, 8)
            moe.shared_experts.down_proj._is_hooked = True
            if experts_impl is not None:
                moe.get_experts_implementation = lambda: {"": experts_impl}
            return moe

        mgr = CommsManager()
        group = object()
        dummy_mesh = type("Mesh", (), {"get_group": lambda self: group})()
        dummy_mesh_manager = type("MeshMgr", (), {"get_mesh": lambda self, _name: dummy_mesh})()
        cases = (
            ("auto", None, True),
            ("auto", "grouped_mm", True),
            ("all_reduce", None, True),
            ("all_to_all", None, False),
            ("auto", "deepgemm_megamoe", False),
        )
        for ep_impl, experts_impl, should_coalesce in cases:
            moe = make_moe(experts_impl)
            cfg = DistributedConfig(tp_size=2, ep_size=2, ep_implementation=ep_impl)
            with (
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
            ):
                mgr.configure(moe, dummy_mesh_manager, cfg)
            self.assertEqual("forward" in moe.__dict__, should_coalesce)

    def test_all_reduce_kernel_registry(self):
        """`ALL_REDUCE_KERNELS` exposes the built-in `symm_mem` kernel and accepts custom registrations."""
        if is_torch_distributed_available():
            self.assertIn("symm_mem", ALL_REDUCE_KERNELS)
            self.assertIs(ALL_REDUCE_KERNELS["symm_mem"], SymmMemAllReduce)

        class _CustomKernel:
            # Same uniform factory signature as every registered kernel.
            def __init__(self, group, *, hidden_size=None, dtype=None, device=None, **_kwargs):
                self.group, self.hidden_size, self.dtype, self.device = group, hidden_size, dtype, device

        group = object()
        try:
            ALL_REDUCE_KERNELS.register("_test_custom_kernel", _CustomKernel)
            self.assertIn("_test_custom_kernel", ALL_REDUCE_KERNELS)
            self.assertIs(ALL_REDUCE_KERNELS["_test_custom_kernel"], _CustomKernel)

            kernel = ALL_REDUCE_KERNELS["_test_custom_kernel"](group, hidden_size=8, dtype=torch.float32, device=None)
            self.assertIs(kernel.group, group)
            self.assertEqual(kernel.hidden_size, 8)
            self.assertIs(kernel.dtype, torch.float32)
        finally:
            AllReduceKernelInterface._global_mapping.pop("_test_custom_kernel", None)
        self.assertNotIn("_test_custom_kernel", ALL_REDUCE_KERNELS)

    def test_collectives_train_and_inference(self):
        """Baseline all_reduce_forward, all_reduce_backward, all_to_all, and all_gather match single-rank math."""
        run_distributed(world_size=2, backend="gloo")(_collectives_train_and_inference)()

    def test_compile_fullgraph_train_and_inference(self):
        """Forward and backward collectives trace through `torch.compile(fullgraph=True)` with zero graph breaks."""
        run_distributed(world_size=2, backend="gloo")(_compile_fullgraph)()

    def test_overrides_and_teardown(self):
        """Registered overrides intercept eligible calls, return `None` to fall back, and clean up on `destroy()`."""
        run_distributed(world_size=2, backend="gloo")(_overrides_and_teardown)()

    def test_moe_coalescing_with_bias_and_gate(self):
        """`_install_moe_coalescing` collapses TP + EP sibling all-reduces to 1 while preserving rank-0 bias and sigmoid gating."""
        run_distributed(world_size=2, backend="gloo")(_moe_coalescing_with_bias_and_gate)()

    def test_reduce_once_under_compile(self):
        """Dynamo traces MoE coalescing directly and emits a single `_c10d_functional.all_reduce` node."""
        run_distributed(world_size=2, backend="gloo")(_reduce_once_under_compile)()

    @require_torch_multi_gpu
    def test_symm_mem_and_cuda_graph(self):
        """`SymmMemAllReduce` handles small inference tensors, falls back on large/training, captures in CUDA graphs, and compiles."""
        run_distributed(world_size=2, backend="nccl")(_symm_mem_and_cuda_graph)()

    @require_torch_multi_gpu
    def test_deepseek_v2_end_to_end(self):
        """`from_pretrained(tp_size=2, ep_size=2)` auto-coalesces MoE layers (6 -> 4 ARs) with exact logits."""
        cfg = DeepseekV2Config(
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
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(cfg).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_deepseek_v2_end_to_end)(tmpdir)

    @require_torch_multi_gpu
    def test_deepseek_v2_all_to_all_skips_coalescing(self):
        """`ep_implementation="all_to_all"` returns full routed outputs, so coalescing must be skipped to preserve logits."""
        cfg = DeepseekV2Config(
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
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(cfg).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_deepseek_v2_all_to_all_skips_coalescing)(tmpdir)

    def test_distributed_config_validates_tp_all_reduce_implementation(self):
        """Unknown names are accepted at config time (like `ep_implementation`, so custom kernels can be
        registered afterwards) and rejected by `configure()`."""
        cfg = DistributedConfig(tp_size=2, tp_all_reduce_implementation="invalid")
        self.assertEqual(cfg.tp_all_reduce_implementation, "invalid")

        class _DummyMeshManager:
            def get_mesh(self, _name):
                return self

            def get_group(self):
                return None

        with patch("torch.distributed.is_initialized", return_value=True):
            with self.assertRaises(ValueError):
                comms_manager.configure(nn.Linear(4, 4), _DummyMeshManager(), cfg)

    @require_torch_multi_gpu
    def test_distributed_config_symm_mem_auto_registration(self):
        """`DistributedConfig(tp_all_reduce_implementation="symm_mem")` wires `SymmMemAllReduce` in `configure()`."""
        cfg = DeepseekV2Config(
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
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            DeepseekV2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_distributed_config_symm_mem_e2e)(tmpdir)
