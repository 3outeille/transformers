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

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..utils import is_torch_greater_or_equal, logging
from ..utils.generic import GeneralInterface
from ..utils.import_utils import is_torch_available, is_torch_distributed_available


logger = logging.get_logger(__name__)


if TYPE_CHECKING:
    from torch import nn

    from .configuration_utils import DistributedConfig
    from .utils import TransformersDeviceMesh

if is_torch_available():
    import torch

if is_torch_distributed_available():
    import torch.distributed as dist
    from torch.distributed import _functional_collectives as funcol


# ---------------------------------------------------------------------------
# 1. Traceable autograd collectives (training + torch.compile fullgraph)
# ---------------------------------------------------------------------------

if is_torch_distributed_available():

    def _all_reduce_op(tensor: torch.Tensor, group) -> torch.Tensor:
        """Sum tensor across group, in place, accepting either a ProcessGroup or a group name."""
        if isinstance(group, str):
            return funcol.wait_tensor(funcol.all_reduce(tensor, "sum", group))
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        dist.all_reduce(tensor, group=group)
        return tensor

    class _AllReduceForward(torch.autograd.Function):
        """All-reduce sum in forward, identity in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
            return _all_reduce_op(tensor, group)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad, None

    class _AllReduceBackward(torch.autograd.Function):
        """Identity in forward, all-reduce sum in backward."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor, group) -> torch.Tensor:
            ctx.group = group
            return tensor

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return _all_reduce_op(grad, ctx.group), None

    class _WaitTensor(torch.autograd.Function):
        """Wait on an async functional collective while preserving autograd on PyTorch < 2.11."""

        @staticmethod
        def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
            return funcol.wait_tensor(tensor)

        @staticmethod
        def backward(ctx, grad: torch.Tensor):
            return grad


# ---------------------------------------------------------------------------
# 2. CommsManager — one owner for dispatch, coalescing, and fast-path kernels
# ---------------------------------------------------------------------------


class CommsManager:
    """Single owner for distributed collectives across TP, EP, eager mode, CUDA graphs, and torch.compile.

    - Parallel styles declare *what* to communicate (all_reduce_forward, all_reduce_backward, all_to_all, all_gather).
    - configure() wires MoE sibling all-reduce coalescing once after model sharding.
    - register() plugs in optional fast-path kernels (e.g. SymmMemAllReduce); returning None falls through
      cleanly to the torch.distributed baseline (_c10d_functional for training/compile, in-place dist.* eager).
    """

    def __init__(self):
        self._fast_kernels: dict[str, list[Callable]] = defaultdict(list)
        self._teardowns: list[Callable[[], None]] = []
        self._deferred_groups: list[tuple] = []

    def register(self, op_name: str, fn: Callable, *, teardown: Callable[[], None] | None = None) -> None:
        """Register an optional fast kernel for op_name; returning None from it means "not eligible, so fall back
        to torch.distributed". teardown runs once from destroy() to release the kernel's resources."""
        self._fast_kernels[op_name].append(fn)
        if teardown is not None and teardown not in self._teardowns:
            self._teardowns.append(teardown)

    def destroy(self) -> None:
        for teardown in self._teardowns:
            teardown()
        self._fast_kernels.clear()
        self._teardowns.clear()
        self._deferred_groups.clear()

    def _configure_tp_all_reduce(self, model: nn.Module, tp_group, implementation: str) -> None:
        """Register the inference all-reduce fast kernel selected by tp_all_reduce_implementation.

        Only inference kernels are wired here: the nccl baseline needs nothing, CPU-only runs and the symm_mem or
        custom kernels all fall back to torch.distributed when they do not apply. With "auto", the kernels registered
        in ALL_REDUCE_KERNELS are tried in registration order and the first one that instantiates wins.
        """
        if implementation == "nccl":
            return
        if implementation != "auto" and implementation not in ALL_REDUCE_KERNELS:
            raise ValueError(
                f"Unknown tp_all_reduce_implementation {implementation!r}; "
                f"available: {sorted({'auto', 'nccl'} | set(ALL_REDUCE_KERNELS))}."
            )
        if not torch.cuda.is_available():
            return

        device = torch.device("cuda", torch.cuda.current_device())
        text_config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        hidden_size = getattr(text_config, "hidden_size", None)
        dtype = getattr(model, "dtype", None) or torch.bfloat16

        if implementation != "auto":
            kernel = ALL_REDUCE_KERNELS[implementation](tp_group, hidden_size=hidden_size, dtype=dtype, device=device)
            self.register("all_reduce_forward", kernel, teardown=kernel.destroy)
            return

        for name in ALL_REDUCE_KERNELS:
            try:
                kernel = ALL_REDUCE_KERNELS[name](tp_group, hidden_size=hidden_size, dtype=dtype, device=device)
            except Exception as exc:
                logger.debug(f"{name} unavailable under tp_all_reduce_implementation auto: {exc}")
                continue
            self.register("all_reduce_forward", kernel, teardown=kernel.destroy)
            return

    def configure(
        self,
        model: nn.Module,
        mesh_manager: TransformersDeviceMesh,
        distributed_config: DistributedConfig,
    ) -> None:
        """Install communication optimizations once after model distribution and before weight loading."""
        if not is_torch_distributed_available() or not dist.is_initialized():
            return

        if distributed_config.tp_size > 1:
            tp_group = mesh_manager.get_mesh("tp").get_group()
            if distributed_config.ep_size > 1:
                ep_group = mesh_manager.get_mesh("ep").get_group()
                if dist.get_process_group_ranks(tp_group) == dist.get_process_group_ranks(ep_group):
                    self._install_moe_coalescing(model, tp_group, ep_group)

            self._configure_tp_all_reduce(
                model, tp_group, getattr(distributed_config, "tp_all_reduce_implementation", "nccl")
            )

    def _is_coalescable_moe(self, module: nn.Module) -> bool:
        """True when module linearly sums EP-sharded experts and TP-sharded shared_experts.

        Each check guards against a silent wrong-output bug:
        - is_linear_moe: requires no post-combine non-linearity inside the block (e.g. AXK1MoE.post_mlp_layernorm).
        - is_both_sharded: both branches must output partial sums; models with replicated shared_experts (e.g.
          deepseek_v4, afmoe) would otherwise be scaled by world_size.
        - has_no_outer_hook: skips blocks or shared_experts containers that already have their own parallel style
          (e.g. inkling hooking shared_experts directly, or a custom tp_plan on mlp).
        - routed_is_partial: routed experts must output a partial sum reduced by a deferrable all-reduce;
          implementations that return full outputs (e.g. all-to-all or all-gather) would otherwise be scaled by
          world_size.
        """
        children = module._modules
        experts = children.get("experts")
        shared = children.get("shared_experts") or children.get("shared_expert")
        # Strict allowlist of children known to be linear between routed and shared branches;
        # any extra child (e.g. post_mlp_layernorm) skips coalescing so outputs cannot silently corrupt.
        allowed_children = {"experts", "gate", "router", "shared_expert", "shared_experts", "shared_expert_gate"}
        is_linear_moe = experts is not None and shared is not None and children.keys() <= allowed_children
        is_both_sharded = getattr(experts, "_is_hooked", False) and getattr(
            getattr(shared, "down_proj", None), "_is_hooked", False
        )
        has_no_outer_hook = not getattr(module, "_is_hooked", False) and not getattr(shared, "_is_hooked", False)
        ep_implementation = getattr(experts, "_ep_implementation", None)
        routed_is_partial = ep_implementation is None or ep_implementation.ends_with_all_reduce
        return is_linear_moe and is_both_sharded and has_no_outer_hook and routed_is_partial

    def _install_moe_coalescing(self, model: nn.Module, tp_group, ep_group) -> None:
        """Coalesce sibling all-reduces in MoE blocks whose routed experts (EP) and shared MLP (TP) are both sharded.

        Under tp_size == ep_size > 1, addition is linear so two inner all-reduces collapse into one on block exit:

            Before (2 all-reduces):                      After (1 all-reduce):
              experts ──► AR(ep) ─┐                        experts ──────────┐
                                  ├──► (+) ──► out                           ├──► (+) ──► AR ──► out
              shared  ──► AR(tp) ─┘                        shared  ──────────┘

        Skipped when a non-linear op lives inside the block (e.g. AXK1MoE.post_mlp_layernorm):

              experts ──┐
                        ├──► (+) ──► RMSNorm ──► AR      WRONG: AR(RMSNorm(a + b)) != RMSNorm(AR(a + b))
              shared  ──┘
        """
        groups = (tp_group, ep_group)
        for module in model.modules():
            if self._is_coalescable_moe(module):

                def wrapped_forward(*args, original_forward=module.forward, **kwargs):
                    # Training keeps per-op collectives so autograd/recompute stay exact.
                    if torch.is_grad_enabled():
                        return original_forward(*args, **kwargs)
                    self._deferred_groups.append(groups)
                    try:
                        output = original_forward(*args, **kwargs)
                    finally:
                        self._deferred_groups.pop()
                    # Some MoE blocks return (hidden_states, router_logits): only hidden_states is partial; router_logits is replicated.
                    if isinstance(output, tuple):
                        return (self.all_reduce_forward(output[0], tp_group), *output[1:])
                    return self.all_reduce_forward(output, tp_group)

                module.forward = wrapped_forward

    def _try_fast_kernel(self, op_name: str, *args) -> torch.Tensor | None:
        """Run the first registered fast kernel that can handle this call; return None to fall back to torch.distributed.

        Each kernel returns None when it does not apply (e.g. training).
        """
        for fn in self._fast_kernels[op_name]:
            out = fn(*args)
            if out is not None:
                return out
        return None

    def all_reduce_forward(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """Sum partial activations across group (identity backward in training; supports MoE coalescing and fast kernels at inference)."""
        if dist.get_world_size(group) <= 1 or any(group in g for g in self._deferred_groups):
            return tensor

        out = self._try_fast_kernel("all_reduce_forward", tensor, group)
        if out is not None:
            return out

        target = group.group_name if torch.compiler.is_compiling() else group
        if torch.is_grad_enabled() and tensor.requires_grad:
            return _AllReduceForward.apply(tensor, target)
        return _all_reduce_op(tensor, target)

    def all_reduce_backward(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """No-op in forward and at inference; sums partial input gradients across group during backward."""
        if dist.get_world_size(group) <= 1 or not (torch.is_grad_enabled() and tensor.requires_grad):
            return tensor
        target = group.group_name if torch.compiler.is_compiling() else group
        return _AllReduceBackward.apply(tensor, target)

    def all_to_all(
        self,
        tensor: torch.Tensor,
        output_splits: list[int],
        input_splits: list[int],
        group,
    ) -> torch.Tensor:
        """Exchange variable-sized token splits across group, always returning a waited tensor safe for custom kernels."""
        if dist.get_world_size(group) <= 1:
            return tensor

        out = self._try_fast_kernel("all_to_all", tensor, output_splits, input_splits, group)
        if out is not None:
            return out

        if torch.is_grad_enabled() and tensor.requires_grad:
            out = funcol.all_to_all_single_autograd(tensor, output_splits, input_splits, group)
            return funcol.wait_tensor(out) if is_torch_greater_or_equal("2.11") else _WaitTensor.apply(out)
        if torch.compiler.is_compiling():
            return funcol.wait_tensor(funcol.all_to_all_single(tensor, output_splits, input_splits, group))

        out = tensor.new_empty(sum(output_splits), *tensor.shape[1:])
        dist.all_to_all_single(out, tensor.contiguous(), output_splits, input_splits, group=group)
        return out

    def all_gather(self, tensor: torch.Tensor, group) -> torch.Tensor:
        """Gather equal-sized slices from every rank in group along dim 0."""
        world_size = dist.get_world_size(group)
        if world_size <= 1:
            return tensor

        out = self._try_fast_kernel("all_gather", tensor, group)
        if out is not None:
            return out

        contiguous = tensor.contiguous()
        if torch.compiler.is_compiling():
            return funcol.wait_tensor(funcol.all_gather_tensor(contiguous, gather_dim=0, group=group))

        out = contiguous.new_empty(world_size * contiguous.shape[0], *contiguous.shape[1:])
        dist.all_gather_into_tensor(out, contiguous, group=group)
        return out


comms_manager = CommsManager()


# ---------------------------------------------------------------------------
# 3. Built-in NVLink fast kernel: PyTorch Symmetric Memory all-reduce
# ---------------------------------------------------------------------------

_SYMM_MEM_DTYPES = (torch.bfloat16, torch.float16, torch.float32) if is_torch_available() else ()
_ACTIVE_SYMM_MEM: dict[str, SymmMemAllReduce] = {}


class SymmMemAllReduce:
    """Fast-path inference all-reduce over NVLink (multicast when NVLS is available, else two-shot P2P)."""

    def __init__(self, group, *, max_bytes: int | None = None, device: torch.device | None = None, **_kwargs):
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.group_name = group.group_name
        self.max_bytes = (
            max_bytes if max_bytes is not None else (512 * 1024 if dist.get_world_size(group) > 4 else 2 * 1024 * 1024)
        )
        device = device or torch.device("cuda", torch.cuda.current_device())

        if not is_torch_greater_or_equal("2.11") and hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(self.group_name)
        self._buffer = symm_mem.empty((self.max_bytes,), dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(self._buffer, self.group_name)
        self._op = (
            torch.ops.symm_mem.multimem_all_reduce_
            if handle.multicast_ptr
            else torch.ops.symm_mem.two_shot_all_reduce_
        )
        _ACTIVE_SYMM_MEM[self.group_name] = self

    def _fits(self, tensor: torch.Tensor) -> bool:
        return self._buffer is not None and 0 < tensor.nbytes <= self.max_bytes

    def _run_kernel(self, tensor: torch.Tensor) -> torch.Tensor:
        buf = self._buffer[: tensor.nbytes].view(tensor.dtype).view(tensor.shape)
        buf.copy_(tensor)
        self._op(buf, "sum", self.group_name)
        return buf.clone()

    def __call__(self, tensor: torch.Tensor, group) -> torch.Tensor | None:
        if (
            self._buffer is None
            or torch.is_grad_enabled()
            or not tensor.is_cuda
            or tensor.dtype not in _SYMM_MEM_DTYPES
            # Workspace is bound to self.group_name, so it cannot serve a different group instance.
            or group is not self.group
        ):
            return None

        if torch.compiler.is_compiling():
            # Route through a custom op so Dynamo never inspects .nbytes on symbolic FakeTensors.
            return torch.ops.transformers.symm_mem_all_reduce(tensor, self.group_name)

        return self._run_kernel(tensor) if self._fits(tensor) else None

    def destroy(self) -> None:
        _ACTIVE_SYMM_MEM.pop(self.group_name, None)
        self._buffer = None


if is_torch_available():

    @torch.library.custom_op("transformers::symm_mem_all_reduce", mutates_args=())
    def _symm_mem_all_reduce_op(tensor: torch.Tensor, group_name: str) -> torch.Tensor:
        kernel = _ACTIVE_SYMM_MEM.get(group_name)
        if kernel is not None and kernel._fits(tensor):
            return kernel._run_kernel(tensor)
        return _all_reduce_op(tensor.clone(), kernel.group if kernel is not None else group_name)

    @_symm_mem_all_reduce_op.register_fake
    def _(tensor, group_name):
        return torch.empty_like(tensor)


class AllReduceKernelInterface(GeneralInterface):
    """Registry of optional fast-path inference all-reduce kernels (register via ALL_REDUCE_KERNELS.register)."""

    _global_mapping = {}


ALL_REDUCE_KERNELS: AllReduceKernelInterface = AllReduceKernelInterface()

if is_torch_distributed_available():
    ALL_REDUCE_KERNELS.register("symm_mem", SymmMemAllReduce)
