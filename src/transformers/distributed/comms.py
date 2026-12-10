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
"""Unified collective dispatch, MoE all-reduce coalescing, and fast-path kernel overrides."""

from __future__ import annotations

import contextlib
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

if is_torch_distributed_available():
    import torch.distributed as dist
    from torch.distributed import _functional_collectives as funcol


# Linear-only MoE children: any extra child (e.g. `post_mlp_layernorm`) skips coalescing automatically.
_COALESCABLE_MOE_CHILDREN = frozenset(
    {"experts", "gate", "router", "shared_expert", "shared_experts", "shared_expert_gate"}
)


# ---------------------------------------------------------------------------
# 1. Traceable autograd collectives (training + torch.compile fullgraph)
# ---------------------------------------------------------------------------

if is_torch_distributed_available():

    class _AllReduceForward(torch.autograd.Function):
        """All-reduce sum in forward, identity in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group_name: str) -> torch.Tensor:
            if torch.compiler.is_compiling():
                name = group_name if isinstance(group_name, str) else group_name.group_name
                out = torch.ops._c10d_functional.all_reduce(tensor, "sum", name)
                return torch.ops._c10d_functional.wait_tensor(out)
            group = (
                dist.distributed_c10d._resolve_process_group(group_name) if isinstance(group_name, str) else group_name
            )
            dist.all_reduce(tensor, group=group)
            return tensor

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad, None

    class _AllReduceBackward(torch.autograd.Function):
        """Identity in forward, all-reduce sum in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group_name: str) -> torch.Tensor:
            ctx.group_name = group_name if isinstance(group_name, str) else group_name.group_name
            return tensor

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            grad = grad.contiguous()
            if torch.compiler.is_compiling():
                out = torch.ops._c10d_functional.all_reduce(grad, "sum", ctx.group_name)
                return torch.ops._c10d_functional.wait_tensor(out), None
            dist.all_reduce(grad, group=dist.distributed_c10d._resolve_process_group(ctx.group_name))
            return grad, None

    class _WaitTensor(torch.autograd.Function):
        """Wait on an async functional collective while preserving autograd on PyTorch < 2.11."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
            return funcol.wait_tensor(tensor)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad


def _group_ranks(group) -> frozenset[int]:
    return frozenset(dist.get_process_group_ranks(group))


def _reduce_output(output, reduce_fn: Callable[[torch.Tensor], torch.Tensor]):
    if isinstance(output, torch.Tensor):
        return reduce_fn(output)
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return (reduce_fn(output[0]), *output[1:])
    return output


def _find_coalescable_moe_blocks(model: nn.Module) -> list[nn.Module]:
    """Find MoE blocks with both EP routed experts and TP rowwise shared experts and no non-linear post-op."""
    blocks = []
    for module in model.modules():
        children = dict(module.named_children())
        if not children or not children.keys() <= _COALESCABLE_MOE_CHILDREN:
            continue
        experts = children.get("experts")
        shared = children.get("shared_experts") or children.get("shared_expert")
        if experts is None or shared is None or not getattr(experts, "_is_hooked", False):
            continue
        down_proj = getattr(shared, "down_proj", None)
        if down_proj is None or not getattr(down_proj, "_is_hooked", False) or getattr(shared, "_is_hooked", False):
            continue
        blocks.append(module)
    return blocks


# ---------------------------------------------------------------------------
# 2. CommsManager — one owner for dispatch, coalescing, and fast-path kernels
# ---------------------------------------------------------------------------


class CommsManager:
    """Single owner for distributed collectives across TP, EP, eager mode, CUDA graphs, and `torch.compile`.

    - Parallel styles declare *what* to communicate (`all_reduce`, `all_reduce_backward`, `all_to_all`, `all_gather`).
    - `configure()` wires MoE sibling all-reduce coalescing once after model sharding (`reduce_once`).
    - `register()` plugs in optional fast-path kernels (e.g. `SymmMemAllReduce`); returning `None` falls through
      cleanly to the `torch.distributed` baseline (`_c10d_functional` for training/compile, in-place `dist.*` eager).
    """

    def __init__(self):
        self._overrides: dict[str, list[Callable]] = defaultdict(list)
        self._teardowns: list[Callable[[], None]] = []
        self._deferred_ranks: list[frozenset[int]] = []
        self._rank_cache: dict[str, frozenset[int]] = {}

    def register(self, op_name: str, fn: Callable, *, teardown: Callable[[], None] | None = None) -> None:
        self._overrides[op_name].append(fn)
        if teardown is not None and teardown not in self._teardowns:
            self._teardowns.append(teardown)

    def destroy(self) -> None:
        for teardown in self._teardowns:
            teardown()
        self._overrides.clear()
        self._teardowns.clear()
        self._deferred_ranks.clear()
        self._rank_cache.clear()

    def configure(
        self,
        model: nn.Module,
        mesh_manager: TransformersDeviceMesh,
        distributed_config: DistributedConfig,
    ) -> None:
        """Install communication optimizations once after model distribution and before weight loading."""
        if not is_torch_distributed_available() or not dist.is_initialized():
            return

        if distributed_config.tp_size > 1 and distributed_config.ep_size > 1:
            tp_group = mesh_manager.get_mesh("tp").get_group()
            ep_group = mesh_manager.get_mesh("ep").get_group()
            if self._ranks_of(tp_group) == self._ranks_of(ep_group):
                for moe_block in _find_coalescable_moe_blocks(model):
                    self.reduce_once(moe_block, tp_group, only_when=lambda: not torch.is_grad_enabled())

    def _ranks_of(self, group) -> frozenset[int]:
        name = getattr(group, "group_name", None)
        if name is not None:
            ranks = self._rank_cache.get(name)
            if ranks is None:
                ranks = _group_ranks(group)
                self._rank_cache[name] = ranks
            return ranks
        return _group_ranks(group)

    @contextlib.contextmanager
    def defer_all_reduce(self, group):
        """Defer `all_reduce` calls on `group` (or any group with identical member ranks) until context exit."""
        self._deferred_ranks.append(self._ranks_of(group))
        try:
            yield
        finally:
            self._deferred_ranks.pop()

    def reduce_once(
        self,
        module: nn.Module,
        group,
        *,
        only_when: Callable[[], bool] | None = None,
    ) -> nn.Module:
        """Collapse inner sibling all-reduces on `group` into one reduce on exit (works in eager and `torch.compile`)."""
        if getattr(module, "_comms_reduce_once_installed", False):
            return module

        original_forward = module.forward

        def wrapped_forward(*args, **kwargs):
            if only_when is not None and not only_when():
                return original_forward(*args, **kwargs)
            with self.defer_all_reduce(group):
                output = original_forward(*args, **kwargs)
            return _reduce_output(output, lambda t: self.all_reduce(t, group))

        module.forward = wrapped_forward
        module._comms_reduce_once_installed = True
        return module

    def all_reduce(self, tensor: torch.Tensor, group) -> torch.Tensor:
        if dist.get_world_size(group) <= 1:
            return tensor
        if self._deferred_ranks and self._ranks_of(group) in self._deferred_ranks:
            return tensor

        for fn in self._overrides["all_reduce"]:
            if (out := fn(tensor, group)) is not None:
                return out

        if torch.is_grad_enabled() and tensor.requires_grad:
            return _AllReduceForward.apply(tensor, group.group_name)
        if not torch.compiler.is_compiling():
            dist.all_reduce(tensor, group=group)
            return tensor

        out = torch.ops._c10d_functional.all_reduce(tensor, "sum", group.group_name)
        return torch.ops._c10d_functional.wait_tensor(out)

    def all_reduce_backward(self, tensor: torch.Tensor, group) -> torch.Tensor:
        if dist.get_world_size(group) <= 1 or not (torch.is_grad_enabled() and tensor.requires_grad):
            return tensor
        return _AllReduceBackward.apply(tensor, group.group_name)

    def all_to_all(
        self,
        tensor: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        group,
    ) -> torch.Tensor:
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

    def all_gather(self, tensor: torch.Tensor, group) -> torch.Tensor:
        world_size = dist.get_world_size(group)
        if world_size <= 1:
            return tensor

        for fn in self._overrides["all_gather"]:
            if (out := fn(tensor, group)) is not None:
                return out

        contiguous = tensor.contiguous()
        if torch.compiler.is_compiling() or (torch.is_grad_enabled() and tensor.requires_grad):
            out = torch.ops._c10d_functional.all_gather_into_tensor(contiguous, world_size, group.group_name)
            return torch.ops._c10d_functional.wait_tensor(out).reshape(
                world_size * contiguous.shape[0], *contiguous.shape[1:]
            )

        out = contiguous.new_empty(world_size * contiguous.shape[0], *contiguous.shape[1:])
        dist.all_gather_into_tensor(out, contiguous, group=group)
        return out


comms_manager = CommsManager()


# ---------------------------------------------------------------------------
# 3. Built-in NVLink fast-path override: PyTorch Symmetric Memory all-reduce
# ---------------------------------------------------------------------------

_SYMM_MEM_DTYPES = (torch.bfloat16, torch.float16, torch.float32) if is_torch_available() else ()
_ACTIVE_SYMM_MEM: dict[str, SymmMemAllReduce] = {}


class SymmMemAllReduce:
    """Fast-path inference all-reduce over NVLink (`multimem_all_reduce_` when NVLS is ready, else `two_shot`)."""

    def __init__(self, group, *, max_bytes: int | None = None, device: torch.device | None = None):
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.group_name = group.group_name
        self._ranks = _group_ranks(group)
        self.max_bytes = (
            max_bytes if max_bytes is not None else (512 * 1024 if len(self._ranks) > 4 else 2 * 1024 * 1024)
        )
        self.device = device or torch.device("cuda", torch.cuda.current_device())

        self._buffer = symm_mem.empty((self.max_bytes,), dtype=torch.uint8, device=self.device)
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

        if torch.compiler.is_compiling():
            return torch.ops.transformers.symm_mem_all_reduce(tensor, self.group_name)

        if tensor.nbytes == 0 or tensor.nbytes > self.max_bytes:
            return None
        return self._run_kernel(tensor, inplace=True)

    def destroy(self) -> None:
        _ACTIVE_SYMM_MEM.pop(self.group_name, None)
        self._buffer = None


if is_torch_available():

    @torch.library.custom_op("transformers::symm_mem_all_reduce", mutates_args=())
    def _symm_mem_all_reduce_op(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
        handler = _ACTIVE_SYMM_MEM.get(group_name)
        if handler is not None and handler._buffer is not None and 0 < tensor.nbytes <= handler.max_bytes:
            return handler._run_kernel(tensor, inplace=False)
        out = tensor.clone()
        dist.all_reduce(out, group=dist.distributed_c10d._resolve_process_group(group_name))
        return out

    @_symm_mem_all_reduce_op.register_fake
    def _(tensor, group_name):
        return torch.empty_like(tensor)
