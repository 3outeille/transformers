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
import tempfile

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from tests.distributed_testing_utils import run_distributed
from transformers import DeepseekV2Config, DeepseekV2ForCausalLM
from transformers.distributed import DistributedConfig
from transformers.distributed.comms import (
    CommsManager,
    SymmMemAllReduce,
    _find_coalescable_moe_blocks,
    coalesce_sibling_all_reduces,
    comms_fx_pass,
    comms_manager,
)
from transformers.distributed.tensor_parallel import RowwiseParallel
from transformers.testing_utils import TestCasePlus, require_torch_multi_gpu


# ---------------------------------------------------------------------------
# Distributed worker implementations (spawned by `run_distributed`)
# ---------------------------------------------------------------------------


def _test_collectives_train_and_inference_impl(rank):
    pg = dist.group.WORLD
    world_size = dist.get_world_size(pg)
    dev = torch.device(f"cuda:{rank}") if dist.get_backend() == "nccl" else torch.device("cpu")
    mgr = CommsManager()

    # 1. Inference all_reduce + all_gather + all_to_all
    with torch.no_grad():
        x = torch.full((4, 8), float(rank + 1), device=dev)
        out = mgr.all_reduce(x.clone(), pg)
        expected_sum = sum(range(1, world_size + 1))
        torch.testing.assert_close(out, torch.full_like(out, float(expected_sum)))

        gathered = mgr.all_gather(torch.full((2, 8), float(rank + 1), device=dev), pg)
        assert gathered.shape == (2 * world_size, 8)
        for r in range(world_size):
            torch.testing.assert_close(gathered[2 * r : 2 * (r + 1)], torch.full((2, 8), float(r + 1), device=dev))

        splits = [2] * world_size
        sent = torch.full((2 * world_size, 4), float(rank + 1), device=dev)
        recvd = mgr.all_to_all(sent, splits, splits, pg)
        for r in range(world_size):
            torch.testing.assert_close(recvd[2 * r : 2 * (r + 1)], torch.full((2, 4), float(r + 1), device=dev))

    # 2. Training all_reduce (identity backward) and all_reduce_backward (summed backward)
    x_fwd = torch.full((4, 8), float(rank + 1), device=dev, requires_grad=True)
    y_fwd = mgr.all_reduce(x_fwd, pg)
    torch.testing.assert_close(y_fwd, torch.full_like(y_fwd, float(expected_sum)))
    y_fwd.sum().backward()
    torch.testing.assert_close(x_fwd.grad, torch.ones_like(x_fwd))

    x_bwd = torch.full((4, 8), 2.0, device=dev, requires_grad=True)
    y_bwd = mgr.all_reduce_backward(x_bwd, pg)
    torch.testing.assert_close(y_bwd, x_bwd)
    (y_bwd * float(rank + 1)).sum().backward()
    torch.testing.assert_close(x_bwd.grad, torch.full_like(x_bwd, float(expected_sum)))


def _test_compile_fullgraph_train_and_inference_impl(rank):
    pg = dist.group.WORLD
    world_size = dist.get_world_size(pg)
    dev = torch.device(f"cuda:{rank}") if dist.get_backend() == "nccl" else torch.device("cpu")
    mgr = CommsManager()
    expected_sum = float(sum(range(1, world_size + 1)))

    def fn(t):
        t = mgr.all_reduce_backward(t, pg)
        return mgr.all_reduce(t * float(rank + 1), pg)

    compiled = torch.compile(fn, fullgraph=True)

    # Inference (fullgraph=True, zero graph breaks)
    with torch.no_grad():
        x_inf = torch.ones((4, 8), device=dev)
        y_inf = compiled(x_inf)
        torch.testing.assert_close(y_inf, torch.full_like(y_inf, expected_sum))

    # Training (fullgraph=True forward + backward)
    x_trn = torch.ones((4, 8), device=dev, requires_grad=True)
    y_trn = compiled(x_trn)
    torch.testing.assert_close(y_trn, torch.full_like(y_trn, expected_sum))
    y_trn.sum().backward()
    # Backward multiplies upstream grad (1) by (rank+1), then all_reduce_backward sums across ranks.
    torch.testing.assert_close(x_trn.grad, torch.full_like(x_trn, expected_sum))


def _test_eager_moe_coalescing_with_bias_and_gate_impl(rank):
    world_size = dist.get_world_size()
    dev = torch.device(f"cuda:{rank}") if dist.get_backend() == "nccl" else torch.device("cpu")
    device_type = "cuda" if dev.type == "cuda" else "cpu"

    # Two distinct ProcessGroup objects covering the exact same ranks (simulating TP + EP over same GPUs).
    tp_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("ep",))
    tp_group = tp_mesh.get_group()
    ep_group = ep_mesh.get_group()
    assert tp_group is not ep_group

    torch.manual_seed(0)
    hidden = 16
    x = torch.randn(3, hidden, device=dev)

    # Build a biased RowwiseParallel shared projection + a routed expert branch + replicated sigmoid gate.
    ref_linear = nn.Linear(hidden, hidden, bias=True, device=dev)
    gate_linear = nn.Linear(hidden, 1, bias=False, device=dev)
    routed_weights = [torch.randn(hidden, hidden, device=dev) for _ in range(world_size)]

    # Single-process reference: routed + sigmoid(gate(x)) * (x @ W_shared^T + b_shared)
    with torch.no_grad():
        ref_routed = sum(x @ w for w in routed_weights)
        ref_shared = F.sigmoid(gate_linear(x)) * ref_linear(x)
        ref_out = ref_routed + ref_shared

    # Sharded module using RowwiseParallel (rank-0 bias) + routed all_reduce on ep_group.
    class SharedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Linear(hidden, hidden, bias=True, device=dev)
            with torch.no_grad():
                self.down_proj.weight.copy_(ref_linear.weight)
                self.down_proj.bias.copy_(ref_linear.bias)

        def forward(self, h):
            # Input slice for this rank's shard of `down_proj` (in_features // world_size)
            chunk = hidden // world_size
            return self.down_proj(h[:, rank * chunk : (rank + 1) * chunk])

    class MoEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.Module()
            self.shared_expert = SharedLinear()
            self.shared_expert_gate = gate_linear
            self._ep_weight = routed_weights[rank]

        def forward(self, h):
            routed = comms_manager.all_reduce(h @ self._ep_weight, ep_group)
            shared = F.sigmoid(self.shared_expert_gate(h)) * self.shared_expert(h)
            return routed + shared

    moe = MoEBlock()
    style = RowwiseParallel()
    style.shard_param(moe.shared_expert.down_proj, "weight", tp_mesh)
    style.shard_param(moe.shared_expert.down_proj, "bias", tp_mesh)
    # Materialize sharded weights from ref_linear onto this rank.
    chunk = hidden // world_size
    with torch.no_grad():
        moe.shared_expert.down_proj.weight.to_local().copy_(ref_linear.weight[:, rank * chunk : (rank + 1) * chunk])
        moe.shared_expert.down_proj.bias.to_local().copy_(ref_linear.bias)
    style.install_forward(moe.shared_expert.down_proj, tp_mesh)

    # Count actual underlying all_reduces via a spy override that returns None (falls through to baseline).
    ar_calls = 0

    def spy_override(tensor, group):
        nonlocal ar_calls
        ar_calls += 1
        return None

    comms_manager.destroy()
    comms_manager.register("all_reduce", spy_override)
    try:
        # Unfused: 2 all_reduces (one on ep_group, one on tp_group).
        with torch.no_grad():
            unfused_out = moe(x)
        assert ar_calls == 2, f"Expected 2 unfused all_reduces, got {ar_calls}"
        torch.testing.assert_close(unfused_out, ref_out, atol=1e-5, rtol=1e-5)

        # Coalesced via `reduce_once`: 1 all_reduce total, identical numerical result (including 1x bias!).
        ar_calls = 0
        comms_manager.reduce_once(moe, tp_group, only_when=lambda: not torch.is_grad_enabled())
        with torch.no_grad():
            coalesced_out = moe(x)
        assert ar_calls == 1, f"Expected 1 coalesced all_reduce, got {ar_calls}"
        torch.testing.assert_close(coalesced_out, ref_out, atol=1e-5, rtol=1e-5)
    finally:
        comms_manager.destroy()


def _test_overrides_and_teardown_impl(rank):
    pg = dist.group.WORLD
    dev = torch.device(f"cuda:{rank}") if dist.get_backend() == "nccl" else torch.device("cpu")
    mgr = CommsManager()

    intercepted = 0
    cleaned_up = False

    def fast_override(tensor, group):
        nonlocal intercepted
        if tensor.numel() > 16:
            return None  # decline large tensors -> fall through to baseline
        intercepted += 1
        out = tensor.clone()
        dist.all_reduce(out, group=group)
        return out + 100.0  # sentinel proving override ran

    def teardown():
        nonlocal cleaned_up
        cleaned_up = True

    mgr.register("all_reduce", fast_override, teardown=teardown)
    assert mgr.has_override("all_reduce")

    with torch.no_grad():
        small = torch.ones((2, 4), device=dev)
        out_small = mgr.all_reduce(small, pg)
        assert intercepted == 1
        torch.testing.assert_close(out_small, torch.full_like(small, float(dist.get_world_size()) + 100.0))

        large = torch.ones((8, 8), device=dev)
        out_large = mgr.all_reduce(large, pg)
        assert intercepted == 1  # declined -> fell through to baseline
        torch.testing.assert_close(out_large, torch.full_like(large, float(dist.get_world_size())))

    mgr.destroy()
    assert cleaned_up
    assert not mgr.has_override("all_reduce")


def _test_fx_coalesce_and_fuse_passes_impl(rank):
    pg = dist.group.WORLD
    world_size = dist.get_world_size(pg)
    dev = torch.device(f"cuda:{rank}") if dist.get_backend() == "nccl" else torch.device("cpu")
    device_type = "cuda" if dev.type == "cuda" else "cpu"

    tp_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("tp",))
    ep_mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("ep",))
    tp_group = tp_mesh.get_group()
    ep_group = ep_mesh.get_group()

    # 1. `coalesce_sibling_all_reduces`: 2D routed reshaped to 3D + 3D shared -> 1 all_reduce
    def linear_moe(a, b):
        routed = comms_manager.all_reduce(a, ep_group).view(2, 4, 8)
        shared = comms_manager.all_reduce(b, tp_group)
        return routed + shared

    a = torch.full((8, 8), float(rank + 1), device=dev)
    b = torch.full((2, 4, 8), float(rank + 10), device=dev)
    with torch.no_grad():
        ref = linear_moe(a.clone(), b.clone())

    captured_counts = []

    ar_targets = (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)

    def backend_coalesce(gm, example_inputs):
        before = sum(1 for n in gm.graph.nodes if n.target in ar_targets)
        gm = coalesce_sibling_all_reduces(gm)
        after = sum(1 for n in gm.graph.nodes if n.target in ar_targets)
        captured_counts.append((before, after))
        return gm

    compiled_linear = torch.compile(linear_moe, backend=backend_coalesce, fullgraph=True)
    with torch.no_grad():
        out = compiled_linear(a, b)
    assert captured_counts == [(2, 1)], f"Expected 2 -> 1 all_reduces, got {captured_counts}"
    torch.testing.assert_close(out, ref)

    # 2. Negative control: non-linear RMSNorm between all_reduce and add must NOT coalesce
    weight = torch.ones(8, device=dev)

    def nonlinear_moe(a, b):
        routed = F.rms_norm(comms_manager.all_reduce(a, ep_group).view(2, 4, 8), (8,), weight, 1e-6)
        shared = comms_manager.all_reduce(b, tp_group)
        return routed + shared

    captured_counts.clear()
    compiled_nonlin = torch.compile(nonlinear_moe, backend=backend_coalesce, fullgraph=True)
    with torch.no_grad():
        out_nonlin = compiled_nonlin(a, b)
        ref_nonlin = nonlinear_moe(a.clone(), b.clone())
    assert captured_counts == [(2, 2)], f"Non-linear block should stay 2 -> 2, got {captured_counts}"
    torch.testing.assert_close(out_nonlin, ref_nonlin)

    # 3. `fuse_all_reduce_add_rms_norm`: fuses add(residual, ar(partial)) + rms_norm when override registered
    fused_calls = 0

    def fused_override(partial, residual, w, eps, group):
        nonlocal fused_calls
        fused_calls += 1
        reduced = partial.clone()
        dist.all_reduce(reduced, group=group)
        new_res = residual + reduced
        normed = F.rms_norm(new_res, (new_res.shape[-1],), w, eps)
        return new_res, normed

    def ar_res_norm(partial, residual, w):
        new_res = residual + comms_manager.all_reduce(partial, tp_group)
        normed = F.rms_norm(new_res, (8,), w, 1e-6)
        return new_res, normed

    fused_ops_seen = []

    def backend_fuse(gm, example_inputs):
        gm = comms_fx_pass(gm)
        fused_ops_seen.append(
            sum(1 for n in gm.graph.nodes if n.target is torch.ops.transformers.all_reduce_add_rms_norm.default)
        )
        return gm

    comms_manager.destroy()
    comms_manager.register("all_reduce_add_rms_norm", fused_override)
    try:
        residual = torch.randn(2, 4, 8, device=dev)
        with torch.no_grad():
            ref_res, ref_norm = ar_res_norm(b.clone(), residual, weight)
        compiled_fused = torch.compile(ar_res_norm, backend=backend_fuse, fullgraph=True)
        with torch.no_grad():
            got_res, got_norm = compiled_fused(b, residual, weight)
        assert fused_ops_seen == [1], f"Expected 1 fused op in FX graph, got {fused_ops_seen}"
        assert fused_calls == 1, f"Expected fused override to be called once, got {fused_calls}"
        torch.testing.assert_close(got_res, ref_res, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got_norm, ref_norm, atol=1e-5, rtol=1e-5)
    finally:
        comms_manager.destroy()


def _test_symm_mem_override_and_cuda_graph_impl(rank):
    torch.cuda.set_device(rank)
    pg = dist.group.WORLD
    world_size = dist.get_world_size(pg)
    dev = torch.device(f"cuda:{rank}")
    expected_sum = float(sum(range(1, world_size + 1)))

    mgr = CommsManager()
    symm = SymmMemAllReduce(pg, max_bytes=64 * 1024, device=dev)
    mgr.register("all_reduce", symm, teardown=symm.destroy)
    try:
        # 1. Small inference tensor hits SymmMem
        with torch.no_grad():
            small = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev)
            out_small = mgr.all_reduce(small, pg)
            torch.testing.assert_close(out_small, torch.full_like(small, expected_sum))

            # 2. Large tensor (> 64 KiB) returns None from SymmMem and falls back to NCCL cleanly
            large = torch.full((64, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev)
            out_large = mgr.all_reduce(large, pg)
            torch.testing.assert_close(out_large, torch.full_like(large, expected_sum))

        # 3. Training tensor declines SymmMem and uses differentiable baseline
        trn = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev, requires_grad=True)
        out_trn = mgr.all_reduce(trn, pg)
        torch.testing.assert_close(out_trn, torch.full_like(trn, expected_sum))
        out_trn.sum().backward()
        torch.testing.assert_close(trn.grad, torch.ones_like(trn))

        # 4. CUDA graph capture + replay on SymmMem path
        static_in = torch.full((4, 1024), float(rank + 1), dtype=torch.bfloat16, device=dev)
        static_out = torch.empty_like(static_in)
        with torch.no_grad():
            for _ in range(3):
                static_out.copy_(mgr.all_reduce(static_in, pg))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out.copy_(mgr.all_reduce(static_in, pg))
            static_in.fill_(float((rank + 1) * 3))
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(static_out, torch.full_like(static_out, expected_sum * 3.0))
    finally:
        mgr.destroy()


def _test_end_to_end_deepseek_v2_tp_ep_coalescing_impl(rank, model_dir):
    torch.cuda.set_device(rank)
    world_size = dist.get_world_size()

    comms_manager.destroy()
    try:
        model_dist = DeepseekV2ForCausalLM.from_pretrained(
            model_dir,
            distributed_config=DistributedConfig(tp_size=world_size, ep_size=world_size),
            dtype=torch.float32,
        )
        model_ref = DeepseekV2ForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(model_dist.device)
        assert model_dist._comms_manager is comms_manager

        # Both MoE layers must have eager coalescing installed automatically by `comms_manager.configure(...)`.
        for layer in model_dist.model.layers:
            assert getattr(layer.mlp, "_comms_reduce_once_installed", False)

        # Spy on underlying all_reduce calls: 2 layers x (1 attention o_proj + 1 coalesced MoE) = 4 (not 6).
        ar_calls = 0

        def count_ar(tensor, group):
            nonlocal ar_calls
            ar_calls += 1
            return None

        comms_manager.register("all_reduce", count_ar)
        input_ids = torch.arange(8, device=model_dist.device).unsqueeze(0)
        with torch.no_grad():
            dist_logits = model_dist(input_ids).logits
            ref_logits = model_ref(input_ids).logits

        assert ar_calls == 4, f"Expected 4 all_reduces (2 attn + 2 coalesced MoE), got {ar_calls}"
        torch.testing.assert_close(dist_logits, ref_logits, atol=1e-4, rtol=1e-4)
    finally:
        comms_manager.destroy()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestCommsManager(TestCasePlus):
    def test_find_coalescable_moe_blocks_skips_nonlinear(self):
        class LinearMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(8, 2)
                self.experts = nn.Module()
                self.experts._is_hooked = True
                self.shared_experts = nn.Module()
                self.shared_experts.down_proj = nn.Linear(8, 8)
                self.shared_experts.down_proj._is_hooked = True

        class NonLinearMoE(LinearMoE):
            def __init__(self):
                super().__init__()
                self.post_mlp_layernorm = nn.RMSNorm(8)

        class Root(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear_moe = LinearMoE()
                self.nonlinear_moe = NonLinearMoE()

        root = Root()
        found = _find_coalescable_moe_blocks(root)
        self.assertEqual(found, [root.linear_moe])

    def test_collectives_train_and_inference(self):
        run_distributed(world_size=2, backend="gloo")(_test_collectives_train_and_inference_impl)()

    def test_compile_fullgraph_train_and_inference(self):
        run_distributed(world_size=2, backend="gloo")(_test_compile_fullgraph_train_and_inference_impl)()

    def test_eager_moe_coalescing_with_bias_and_gate(self):
        run_distributed(world_size=2, backend="gloo")(_test_eager_moe_coalescing_with_bias_and_gate_impl)()

    def test_overrides_and_teardown(self):
        run_distributed(world_size=2, backend="gloo")(_test_overrides_and_teardown_impl)()

    def test_fx_coalesce_and_fuse_passes(self):
        run_distributed(world_size=2, backend="gloo")(_test_fx_coalesce_and_fuse_passes_impl)()

    @require_torch_multi_gpu
    def test_symm_mem_override_and_cuda_graph(self):
        run_distributed(world_size=2, backend="nccl")(_test_symm_mem_override_and_cuda_graph_impl)()

    @require_torch_multi_gpu
    def test_end_to_end_deepseek_v2_tp_ep_coalescing(self):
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
        model = DeepseekV2ForCausalLM(cfg)
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            run_distributed(world_size=2, backend="nccl")(_test_end_to_end_deepseek_v2_tp_ep_coalescing_impl)(tmpdir)
