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
"""Unified collective dispatch, eager coalescing, fast-path overrides, and compiler FX passes."""

from __future__ import annotations

import contextlib
import operator
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..utils import is_torch_greater_or_equal
from ..utils.import_utils import is_torch_available, is_torch_distributed_available


if TYPE_CHECKING:
    from torch import nn

    from .configuration_utils import DistributedConfig
    from .utils import TransformersDeviceMesh

if is_torch_available():
    import torch
    import torch.nn.functional as F

if is_torch_distributed_available():
    import torch.distributed as dist
    from torch.distributed import _functional_collectives as funcol


# MoE blocks whose children are strictly linear between routed and shared branches.
# Any extra child (e.g. `post_mlp_layernorm` inside the block) skips eager coalescing automatically.
_COALESCABLE_MOE_CHILDREN = frozenset(
    {"experts", "gate", "router", "shared_expert", "shared_experts", "shared_expert_gate"}
)


# ---------------------------------------------------------------------------
# 1. Traceable autograd collectives (training + torch.compile compatible)
# ---------------------------------------------------------------------------

if is_torch_distributed_available():

    class _AllReduceForward(torch.autograd.Function):
        """All-reduce sum in forward, identity in backward (traceable via `_c10d_functional`)."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group_name: str) -> torch.Tensor:
            if not isinstance(group_name, str):
                group_name = group_name.group_name
            out = torch.ops._c10d_functional.all_reduce(tensor, "sum", group_name)
            return torch.ops._c10d_functional.wait_tensor(out)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad, None

    class _AllReduceBackward(torch.autograd.Function):
        """Identity in forward, all-reduce sum in backward (traceable via `_c10d_functional`)."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group_name: str) -> torch.Tensor:
            ctx.group_name = group_name if isinstance(group_name, str) else group_name.group_name
            return tensor

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            out = torch.ops._c10d_functional.all_reduce(grad.contiguous(), "sum", ctx.group_name)
            return torch.ops._c10d_functional.wait_tensor(out), None

    class _WaitTensor(torch.autograd.Function):
        """Wait on an async functional collective while preserving autograd on PyTorch < 2.11."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
            return funcol.wait_tensor(tensor)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad


def _group_ranks(group) -> frozenset[int]:
    """Return the global rank set of a process group (used to match TP and EP groups over the same GPUs)."""
    return frozenset(dist.get_process_group_ranks(group))


def _resolve_group(group_or_name):
    if isinstance(group_or_name, str):
        return dist.distributed_c10d._resolve_process_group(group_or_name)
    return group_or_name


def _reduce_output(output, reduce_fn: Callable[[torch.Tensor], torch.Tensor]):
    """Apply `reduce_fn` to a tensor output, or to the first element of a `(hidden_states, ...)` tuple."""
    if isinstance(output, torch.Tensor):
        return reduce_fn(output)
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return (reduce_fn(output[0]), *output[1:])
    return output


def _find_coalescable_moe_blocks(model: nn.Module) -> list[nn.Module]:
    """Find MoE blocks that have both EP routed experts and TP rowwise shared experts with no non-linear post-op."""
    blocks = []
    for module in model.modules():
        children = dict(module.named_children())
        if not children or not children.keys() <= _COALESCABLE_MOE_CHILDREN:
            continue
        experts = children.get("experts")
        shared = children.get("shared_experts") or children.get("shared_expert")
        if experts is None or shared is None:
            continue
        # Only coalesce when routed experts use EP dispatch and shared experts use TP rowwise down_proj.
        if not getattr(experts, "_is_hooked", False):
            continue
        down_proj = getattr(shared, "down_proj", None)
        if down_proj is None or not getattr(down_proj, "_is_hooked", False):
            continue
        # Skip blocks where the shared container itself is hooked (e.g. a dedicated `all_reduce` style).
        if getattr(shared, "_is_hooked", False):
            continue
        blocks.append(module)
    return blocks


# ---------------------------------------------------------------------------
# 2. CommsManager — single owner for dispatch, deferral, overrides, and setup
# ---------------------------------------------------------------------------


class CommsManager:
    """Central manager for distributed collectives across TP, EP, and compiled FX graphs.

    Parallel styles declare *what* to communicate (`all_reduce`, `all_reduce_backward`, `all_to_all`, `all_gather`).
    `CommsManager` decides *when* and *how*:
      - Eager coalescing (`reduce_once` / `defer_all_reduce`) merges sibling all-reduces over identical ranks.
      - Per-op overrides (`register`) let optional fast kernels (SymmMem, MNNVL, DeepEP) intercept eligible calls
        and return `None` to fall back cleanly to the `torch.distributed` baseline.
      - Baseline collectives use `_c10d_functional.*` under training and `torch.compile` (full Inductor overlap and
        bucketing), and in-place `dist.*` during eager inference for minimal CPU dispatch overhead.
    """

    def __init__(self):
        self._overrides: dict[str, list[Callable]] = defaultdict(list)
        self._teardowns: list[Callable[[], None]] = []
        self._deferred = threading.local()
        self._rank_cache: dict[str, frozenset[int]] = {}
        self._use_eager_inplace: bool = True

    def register(self, op_name: str, fn: Callable, *, teardown: Callable[[], None] | None = None) -> None:
        """Register a fast-path kernel override for `op_name`. Returning `None` falls through to the next handler."""
        self._overrides[op_name].append(fn)
        if teardown is not None and teardown not in self._teardowns:
            self._teardowns.append(teardown)

    def has_override(self, op_name: str) -> bool:
        return bool(self._overrides.get(op_name))

    def destroy(self) -> None:
        """Run all registered teardown callbacks and clear overrides and cached state."""
        for teardown in self._teardowns:
            teardown()
        self._overrides.clear()
        self._teardowns.clear()
        self._rank_cache.clear()

    def configure(
        self,
        model: nn.Module,
        mesh_manager: TransformersDeviceMesh,
        distributed_config: DistributedConfig,
    ) -> None:
        """Configure communication optimizations once after model distribution and before weight loading."""
        if not is_torch_distributed_available() or not dist.is_initialized():
            return

        # Coalesce routed + shared MoE all-reduces in eager inference whenever TP and EP share the exact same ranks.
        if distributed_config.tp_size > 1 and distributed_config.ep_size > 1:
            tp_group = mesh_manager.get_mesh("tp").get_group()
            ep_group = mesh_manager.get_mesh("ep").get_group()
            if self._ranks_of(tp_group) == self._ranks_of(ep_group):
                for moe_block in _find_coalescable_moe_blocks(model):
                    self.reduce_once(moe_block, tp_group, only_when=lambda: not torch.is_grad_enabled())

    # -- Eager all-reduce deferral ------------------------------------------

    def _ranks_of(self, group) -> frozenset[int]:
        name = getattr(group, "group_name", None)
        if name is not None:
            ranks = self._rank_cache.get(name)
            if ranks is None:
                ranks = _group_ranks(group)
                self._rank_cache[name] = ranks
            return ranks
        return _group_ranks(group)

    def _deferred_stack(self) -> list[frozenset[int]]:
        stack = getattr(self._deferred, "stack", None)
        if stack is None:
            stack = []
            self._deferred.stack = stack
        return stack

    def _is_deferred(self, group) -> bool:
        stack = getattr(self._deferred, "stack", None)
        return bool(stack) and self._ranks_of(group) in stack

    @contextlib.contextmanager
    def defer_all_reduce(self, group):
        """Defer `all_reduce` calls on `group` (or any group with the same member ranks) until context exit."""
        stack = self._deferred_stack()
        stack.append(self._ranks_of(group))
        try:
            yield
        finally:
            stack.pop()

    def reduce_once(
        self,
        module: nn.Module,
        group,
        *,
        only_when: Callable[[], bool] | None = None,
    ) -> nn.Module:
        """Wrap `module.forward` so inner sibling all-reduces on `group` collapse into a single reduce on exit."""
        if getattr(module, "_comms_reduce_once_installed", False):
            return module

        original_forward = module.forward

        def wrapped_forward(*args, **kwargs):
            # Under torch.compile, skip eager deferral and let `coalesce_sibling_all_reduces` rewrite the FX graph.
            if torch.compiler.is_compiling() or (only_when is not None and not only_when()):
                return original_forward(*args, **kwargs)
            with self.defer_all_reduce(group):
                output = original_forward(*args, **kwargs)
            return _reduce_output(output, lambda t: self.all_reduce(t, group))

        module.forward = wrapped_forward
        module._comms_reduce_once_installed = True
        return module

    # -- Core collectives ---------------------------------------------------

    def all_reduce(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """All-reduce sum across `group` (identity backward in training)."""
        if dist.get_world_size(group) <= 1:
            return tensor

        compiling = torch.compiler.is_compiling()
        if not compiling and self._is_deferred(group):
            return tensor

        for fn in self._overrides["all_reduce"]:
            if (out := fn(tensor, group)) is not None:
                return out

        if torch.is_grad_enabled() and tensor.requires_grad:
            return _AllReduceForward.apply(tensor, group.group_name)

        if not compiling and self._use_eager_inplace:
            dist.all_reduce(tensor, group=group)
            return tensor

        out = torch.ops._c10d_functional.all_reduce(tensor, "sum", group.group_name)
        return torch.ops._c10d_functional.wait_tensor(out)

    def all_reduce_backward(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """Identity in forward, all-reduce sum on gradients in backward (zero overhead at inference)."""
        if dist.get_world_size(group) <= 1 or not (torch.is_grad_enabled() and tensor.requires_grad):
            return tensor

        for fn in self._overrides["all_reduce_backward"]:
            if (out := fn(tensor, group)) is not None:
                return out

        return _AllReduceBackward.apply(tensor, group.group_name)

    def all_to_all(
        self,
        tensor: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        group,
    ) -> torch.Tensor:
        """Variable-split all-to-all across `group`, returning a materialized tensor ready for custom kernels."""
        if dist.get_world_size(group) <= 1:
            return tensor

        for fn in self._overrides["all_to_all"]:
            if (out := fn(tensor, output_splits, input_splits, group)) is not None:
                return out

        if torch.is_grad_enabled() and tensor.requires_grad:
            out = funcol.all_to_all_single_autograd(tensor, output_splits, input_splits, group)
            if is_torch_greater_or_equal("2.11"):
                return torch.ops._c10d_functional.wait_tensor(out)
            return _WaitTensor.apply(out)

        if torch.compiler.is_compiling():
            out = torch.ops._c10d_functional.all_to_all_single(tensor, output_splits, input_splits, group.group_name)
            return torch.ops._c10d_functional.wait_tensor(out)

        out = tensor.new_empty(sum(output_splits), *tensor.shape[1:])
        dist.all_to_all_single(out, tensor.contiguous(), output_splits, input_splits, group=group)
        return out

    def all_gather(self, tensor: torch.Tensor, group, *, dim: int = 0) -> torch.Tensor:
        """Gather equal-sized slices from all ranks in `group` along `dim`."""
        world_size = dist.get_world_size(group)
        if world_size <= 1:
            return tensor

        for fn in self._overrides["all_gather"]:
            if (out := fn(tensor, group, dim=dim)) is not None:
                return out

        contiguous = tensor.contiguous()
        if torch.compiler.is_compiling() or (torch.is_grad_enabled() and tensor.requires_grad):
            out = torch.ops._c10d_functional.all_gather_into_tensor(contiguous, world_size, group.group_name)
            out = torch.ops._c10d_functional.wait_tensor(out)
            out = out.reshape(world_size, *contiguous.shape)
            return (
                torch.cat(out.unbind(0), dim=dim)
                if dim != 0
                else out.reshape(world_size * contiguous.shape[0], *contiguous.shape[1:])
            )

        out = contiguous.new_empty(world_size * contiguous.shape[0], *contiguous.shape[1:])
        dist.all_gather_into_tensor(out, contiguous, group=group)
        if dim != 0:
            out = out.reshape(world_size, *contiguous.shape)
            return torch.cat(out.unbind(0), dim=dim)
        return out

    def all_reduce_add_rms_norm(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        group,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused `all_reduce(partial) + residual` followed by `rms_norm`, with unfused fallback."""
        group = _resolve_group(group)
        for fn in self._overrides["all_reduce_add_rms_norm"]:
            if (out := fn(partial, residual, weight, eps, group)) is not None:
                return out

        reduced = self.all_reduce(partial, group)
        new_residual = residual + reduced
        normed = F.rms_norm(new_residual, (new_residual.shape[-1],), weight, eps)
        return new_residual, normed


comms_manager = CommsManager()


# ---------------------------------------------------------------------------
# 3. Built-in NVLink fast-path override: PyTorch Symmetric Memory all-reduce
# ---------------------------------------------------------------------------

_SYMM_MEM_DTYPES = (torch.bfloat16, torch.float16, torch.float32) if is_torch_available() else ()
_ACTIVE_SYMM_MEM: dict[str, SymmMemAllReduce] = {}


class SymmMemAllReduce:
    """Fast-path inference all-reduce over NVLink using `torch.distributed._symmetric_memory`.

    Allocates one shared symmetric workspace buffer up to `max_bytes` (before CUDA graph capture) and handles
    eligible inference CUDA tensors directly via `multimem_all_reduce_` (when NVLS multicast is ready) or
    `two_shot_all_reduce_`. Under `torch.compile`, dispatches through `transformers::symm_mem_all_reduce` so
    dynamic shapes trace without graph breaks. Ineligible calls fall back cleanly to `CommsManager`'s baseline.
    """

    def __init__(self, group, *, max_bytes: int | None = None, device: torch.device | None = None):
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.group_name = group.group_name
        self._ranks = _group_ranks(group)
        if max_bytes is None:
            max_bytes = 512 * 1024 if len(self._ranks) > 4 else 2 * 1024 * 1024
        self.max_bytes = max_bytes
        self.device = device or torch.device("cuda", torch.cuda.current_device())

        self._buffer = symm_mem.empty((max_bytes,), dtype=torch.uint8, device=self.device)
        handle = symm_mem.rendezvous(self._buffer, self.group_name)
        self._use_multimem = handle.multicast_ptr != 0
        _ACTIVE_SYMM_MEM[self.group_name] = self

    def _run_kernel(self, tensor: torch.Tensor, *, inplace: bool) -> torch.Tensor:
        buf_view = self._buffer[: tensor.nbytes].view(tensor.dtype).view(tensor.shape)
        buf_view.copy_(tensor)
        if self._use_multimem:
            torch.ops.symm_mem.multimem_all_reduce_(buf_view, "sum", self.group_name)
        else:
            torch.ops.symm_mem.two_shot_all_reduce_(buf_view, "sum", self.group_name)
        if inplace:
            tensor.copy_(buf_view)
            return tensor
        return buf_view.clone()

    def __call__(self, tensor: torch.Tensor, group) -> torch.Tensor | None:
        if (
            self._buffer is None
            or torch.is_grad_enabled()
            or not tensor.is_cuda
            or tensor.dtype not in _SYMM_MEM_DTYPES
            or (group is not self.group and _group_ranks(group) != self._ranks)
        ):
            return None

        # Under torch.compile, route through the traceable custom op so symbolic shapes never touch `.nbytes`.
        if torch.compiler.is_compiling():
            return torch.ops.transformers.symm_mem_all_reduce(tensor, self.group_name)

        if tensor.nbytes == 0 or tensor.nbytes > self.max_bytes:
            return None
        return self._run_kernel(tensor, inplace=True)

    def destroy(self) -> None:
        _ACTIVE_SYMM_MEM.pop(self.group_name, None)
        self._buffer = None


# ---------------------------------------------------------------------------
# 4. Traceable custom ops & FX compiler passes (coalescing + AR+Res+RMSNorm)
# ---------------------------------------------------------------------------

if is_torch_available():

    @torch.library.custom_op("transformers::symm_mem_all_reduce", mutates_args=())
    def _symm_mem_all_reduce_op(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
        handler = _ACTIVE_SYMM_MEM.get(group_name)
        if handler is not None and handler._buffer is not None and 0 < tensor.nbytes <= handler.max_bytes:
            return handler._run_kernel(tensor, inplace=False)
        out = tensor.clone()
        dist.all_reduce(out, group=_resolve_group(group_name))
        return out

    @_symm_mem_all_reduce_op.register_fake
    def _(tensor, group_name):
        return torch.empty_like(tensor)

    @torch.library.custom_op("transformers::all_reduce_add_rms_norm", mutates_args=())
    def _all_reduce_add_rms_norm_op(
        partial: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        group_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return comms_manager.all_reduce_add_rms_norm(partial, residual, weight, eps, group_name)

    @_all_reduce_add_rms_norm_op.register_fake
    def _(partial, residual, weight, eps, group_name):
        return torch.empty_like(residual), torch.empty_like(residual)


_SYMM_AR_TARGETS = (
    (torch.ops.transformers.symm_mem_all_reduce, torch.ops.transformers.symm_mem_all_reduce.default)
    if is_torch_available()
    else ()
)
_ALL_REDUCE_TARGETS = (
    (torch.ops._c10d_functional.all_reduce, torch.ops._c10d_functional.all_reduce.default)
    if is_torch_available()
    else ()
)
_WAIT_TENSOR_TARGETS = (
    (torch.ops._c10d_functional.wait_tensor, torch.ops._c10d_functional.wait_tensor.default)
    if is_torch_available()
    else ()
)
_ADD_TARGETS = (operator.add, torch.add, torch.ops.aten.add.Tensor) if is_torch_available() else ()
_RMS_NORM_TARGETS = (F.rms_norm, torch.rms_norm, torch.ops.aten.rms_norm.default) if is_torch_available() else ()
_SHAPE_ONLY_TARGETS = (
    (torch.ops.aten.view.default, torch.ops.aten.reshape.default, torch.ops.aten._unsafe_view.default)
    if is_torch_available()
    else ()
)
_SHAPE_ONLY_METHODS = ("view", "reshape")


def _is_shape_only_node(node: torch.fx.Node) -> bool:
    if node.op == "call_function" and node.target in _SHAPE_ONLY_TARGETS:
        return True
    return node.op == "call_method" and node.target in _SHAPE_ONLY_METHODS


def _match_all_reduce_chain(node: torch.fx.Node):
    """Unwrap optional single-user shape ops + optional `wait_tensor` around an all-reduce node.

    Matches `_c10d_functional.all_reduce` (pre-AOT or post-AOT) and `transformers::symm_mem_all_reduce`.
    Returns `(ar_node, wait_node_or_none, group_name, shape_ops)` or `None`.
    """
    shape_ops = []
    cur = node
    while _is_shape_only_node(cur):
        if len(cur.users) != 1:
            return None
        shape_ops.append(cur)
        cur = cur.args[0]

    # Case 1: direct custom op `transformers::symm_mem_all_reduce(tensor, group_name)`
    if cur.op == "call_function" and cur.target in _SYMM_AR_TARGETS:
        if len(cur.users) != 1:
            return None
        return cur, None, cur.args[1], list(reversed(shape_ops))

    # Case 2: functional collective `wait_tensor(_c10d_functional.all_reduce(tensor, "sum", group_name))`
    if cur.op != "call_function" or cur.target not in _WAIT_TENSOR_TARGETS:
        return None
    if len(cur.users) != 1:
        return None
    wait_node = cur

    ar_node = wait_node.args[0]
    if ar_node.op != "call_function" or ar_node.target not in _ALL_REDUCE_TARGETS:
        return None
    if len(ar_node.users) != 1 or ar_node.args[1] != "sum":
        return None

    return ar_node, wait_node, ar_node.args[2], list(reversed(shape_ops))


def _replay_shape_ops(graph: torch.fx.Graph, value: torch.fx.Node, shape_ops: list[torch.fx.Node]) -> torch.fx.Node:
    for op in shape_ops:
        if op.op == "call_method":
            value = graph.call_method(op.target, (value, *op.args[1:]), op.kwargs)
        else:
            value = graph.call_function(op.target, (value, *op.args[1:]), op.kwargs)
    return value


def _same_group_ranks(group_name_a: str, group_name_b: str) -> bool:
    if group_name_a == group_name_b:
        return True
    if not is_torch_distributed_available() or not dist.is_initialized():
        return False
    return _group_ranks(_resolve_group(group_name_a)) == _group_ranks(_resolve_group(group_name_b))


def coalesce_sibling_all_reduces(graph_or_gm: torch.fx.Graph | torch.fx.GraphModule):
    """FX pass: rewrite `add(ar(a, g1), ar(b, g2))` -> `ar(add(a, b), g1)` when `g1` and `g2` share ranks.

    Accepts either an `fx.Graph` (Inductor `post_grad_custom_post_pass`) or an `fx.GraphModule`.
    Handles shape-only `view`/`reshape` ops between `wait_tensor` and `add` (e.g. 2D routed experts reshaped to 3D
    before adding 3D shared experts), and automatically skips non-linear ops such as `rms_norm` or `layernorm`.
    """
    is_gm = isinstance(graph_or_gm, torch.fx.GraphModule)
    graph = graph_or_gm.graph if is_gm else graph_or_gm
    changed = False

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in _ADD_TARGETS:
            continue
        if (
            len(node.args) < 2
            or not isinstance(node.args[0], torch.fx.Node)
            or not isinstance(node.args[1], torch.fx.Node)
        ):
            continue

        lhs_match = _match_all_reduce_chain(node.args[0])
        rhs_match = _match_all_reduce_chain(node.args[1])
        if lhs_match is None or rhs_match is None:
            continue

        lhs_ar, lhs_wait, lhs_group, lhs_shapes = lhs_match
        rhs_ar, rhs_wait, rhs_group, rhs_shapes = rhs_match
        if not _same_group_ranks(lhs_group, rhs_group):
            continue

        with graph.inserting_before(node):
            lhs_val = _replay_shape_ops(graph, lhs_ar.args[0], lhs_shapes)
            rhs_val = _replay_shape_ops(graph, rhs_ar.args[0], rhs_shapes)
            summed = graph.call_function(node.target, (lhs_val, rhs_val), node.kwargs)
            if lhs_wait is not None:
                reduced = graph.call_function(lhs_ar.target, (summed, "sum", lhs_group))
                result = graph.call_function(lhs_wait.target, (reduced,))
            else:
                result = graph.call_function(lhs_ar.target, (summed, lhs_group))

        node.replace_all_uses_with(result)
        graph.erase_node(node)
        dead_nodes = [*reversed(lhs_shapes), lhs_wait, lhs_ar, *reversed(rhs_shapes), rhs_wait, rhs_ar]
        for dead in dead_nodes:
            if dead is not None and len(dead.users) == 0:
                graph.erase_node(dead)
        changed = True

    if changed:
        graph.lint()
        if is_gm:
            graph_or_gm.recompile()
    return graph_or_gm


def fuse_all_reduce_add_rms_norm(graph_or_gm: torch.fx.Graph | torch.fx.GraphModule):
    """FX pass: fuse `new_res = add(residual, all_reduce(partial, g))` + `rms_norm(new_res, weight, eps)`."""
    if not comms_manager.has_override("all_reduce_add_rms_norm"):
        return graph_or_gm

    is_gm = isinstance(graph_or_gm, torch.fx.GraphModule)
    graph = graph_or_gm.graph if is_gm else graph_or_gm
    changed = False

    for norm_node in list(graph.nodes):
        if norm_node.op != "call_function" or norm_node.target not in _RMS_NORM_TARGETS:
            continue
        if len(norm_node.args) < 3:
            continue

        add_node = norm_node.args[0]
        weight = norm_node.args[2]
        eps = norm_node.args[3] if len(norm_node.args) > 3 and norm_node.args[3] is not None else 1e-6
        if not isinstance(add_node, torch.fx.Node) or add_node.op != "call_function":
            continue
        if add_node.target not in _ADD_TARGETS or weight is None:
            continue

        # Either `add(residual, all_reduce(partial))` or `add(all_reduce(partial), residual)`.
        ar_match = _match_all_reduce_chain(add_node.args[1])
        if ar_match is not None:
            residual = add_node.args[0]
        else:
            ar_match = _match_all_reduce_chain(add_node.args[0])
            if ar_match is None:
                continue
            residual = add_node.args[1]

        ar_node, wait_node, group_name, shape_ops = ar_match

        with graph.inserting_before(norm_node):
            partial = _replay_shape_ops(graph, ar_node.args[0], shape_ops)
            fused = graph.call_function(
                torch.ops.transformers.all_reduce_add_rms_norm.default,
                (partial, residual, weight, float(eps), group_name),
            )
            new_res = graph.call_function(operator.getitem, (fused, 0))
            normed = graph.call_function(operator.getitem, (fused, 1))

        norm_node.replace_all_uses_with(normed)
        # Replace remaining users of `add_node` (the residual stream) with `new_res`.
        for user in list(add_node.users):
            if user is not norm_node:
                user.replace_input_with(add_node, new_res)

        graph.erase_node(norm_node)
        if len(add_node.users) == 0:
            graph.erase_node(add_node)
        for dead in (*reversed(shape_ops), wait_node, ar_node):
            if dead is not None and len(dead.users) == 0:
                graph.erase_node(dead)
        changed = True

    if changed:
        graph.lint()
        if is_gm:
            graph_or_gm.recompile()
    return graph_or_gm


def comms_fx_pass(graph_or_gm: torch.fx.Graph | torch.fx.GraphModule):
    """Combined FX pass suitable for `torch._inductor.config.post_grad_custom_post_pass` or `fx.GraphModule`."""
    graph_or_gm = coalesce_sibling_all_reduces(graph_or_gm)
    graph_or_gm = fuse_all_reduce_add_rms_norm(graph_or_gm)
    return graph_or_gm
