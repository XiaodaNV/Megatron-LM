# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Capture one MFSDP training step (forward + backward) as an FX graph with ``make_fx``.

The FSDP hooks run during tracing in graph-capture mode (see ``graph_ops``). The
captured graph takes MFSDP's persistent buffers as explicit inputs, returns the loss
and each sharded parameter's local gradient, and accumulates into ``main_grad``.
Replaying the graph does not run any hook, so MFSDP's Python state stays at rest.

Supported configuration: 1-D data-parallel mesh, PADDED layout, regular (non-MXFP8)
weights, no symmetric memory, one backward per step. Activation recomputation must use
non-reentrant checkpointing: reentrant checkpointing is incompatible with autograd.grad.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx

from .dbuffer import DBuffer
from .graph_ops import graph_capture_mode
from .module import FsdpModule

# Buffers a training step reads or writes; everything else is touched only by the optimizer.
_STEP_BUFFERS = ("model_weight", "_unsharded_model_weight", "main_grad")


def fsdp_modules(root: nn.Module) -> list[FsdpModule]:
    """FSDP modules under ``root`` (inclusive) in module order."""
    return [module for module in root.modules() if isinstance(module, FsdpModule)]


def _step_dbuffers(root: nn.Module) -> dict[str, DBuffer]:
    """Name each distinct persistent DBuffer used by a training step."""
    named: dict[str, DBuffer] = {}
    seen: set[int] = set()
    for module in fsdp_modules(root):
        module_name = module.context.module_name(module) or "root"
        for group_index, group in enumerate(module.parameter_groups):
            for attr in _STEP_BUFFERS:
                dbuffer = getattr(group, attr)
                if dbuffer is None or id(dbuffer) in seen:
                    continue
                seen.add(id(dbuffer))
                named[f"{module_name}.groups.{group_index}.{attr}"] = dbuffer
    return named


def graph_state(root: nn.Module) -> dict[str, torch.Tensor]:
    """Persistent buffers passed to the captured graph as inputs, by name."""
    return {name: dbuffer.local_buffer for name, dbuffer in _step_dbuffers(root).items()}


@contextmanager
def bind_graph_state(root: nn.Module, state: dict[str, torch.Tensor]) -> Iterator[None]:
    """Temporarily back each persistent DBuffer with the matching tensor in ``state``."""
    dbuffers = _step_dbuffers(root)
    if dbuffers.keys() != state.keys():
        raise ValueError(f"Graph state names {sorted(state)} do not match {sorted(dbuffers)}.")
    saved = {name: dbuffer.local_buffer for name, dbuffer in dbuffers.items()}
    try:
        for name, dbuffer in dbuffers.items():
            dbuffer.local_buffer = state[name]
        yield
    finally:
        for name, dbuffer in dbuffers.items():
            dbuffer.local_buffer = saved[name]


@contextmanager
def _restore_fsdp_state(root: nn.Module) -> Iterator[None]:
    """Undo the Python-state side effects of running the FSDP hooks once during tracing.

    Tracing runs the hooks for real, so they leave trace-time values (often fake
    tensors) on long-lived objects. Replays do not run hooks, so the resting state
    from before the trace is the correct state afterwards.
    """
    modules = fsdp_modules(root)
    contexts = {id(module.context): module.context for module in modules}.values()
    groups = [group for module in modules for group in module.parameter_groups]
    dbuffers = list(_step_dbuffers(root).values())
    saved_modules = [(module, module.phase) for module in modules]
    saved_groups = [
        (
            group,
            dict(group._unshard_events),
            group._main_grad_is_stale,
            group._model_weight_is_stale,
        )
        for group in groups
    ]
    saved_contexts = [
        (
            context,
            context.execution_order._position,
            context._post_backward_hook_registered,
            context._recording_execution_order,
            list(context._delayed_post_backward_callbacks),
        )
        for context in contexts
    ]
    for dbuffer in dbuffers:
        dbuffer._capture_allocated = dbuffer.is_allocated
    try:
        yield
    finally:
        for module, phase in saved_modules:
            module._phase = phase
            module.bind_sharded_parameters()
            for attr in ("_captured_release_deps", "_captured_saved_tensors_hooks"):
                if hasattr(module, attr):
                    delattr(module, attr)
        for group, events, main_grad_is_stale, model_weight_is_stale in saved_groups:
            group._unshard_events = events
            group._main_grad_is_stale = main_grad_is_stale
            group._model_weight_is_stale = model_weight_is_stale
        for context, position, registered, recording, callbacks in saved_contexts:
            context.execution_order._position = position
            context._post_backward_hook_registered = registered
            context._recording_execution_order = recording
            context._delayed_post_backward_callbacks[:] = callbacks
            context._captured_gradients.clear()
        for dbuffer in dbuffers:
            for attr in ("_capture_allocated", "_capture_storage_token"):
                if hasattr(dbuffer, attr):
                    delattr(dbuffer, attr)


@dataclass
class CapturedTrainStep:
    """A captured forward + backward step and the buffers it runs against."""

    graph: torch.fx.GraphModule
    state: dict[str, torch.Tensor]
    parameters: tuple[nn.Parameter, ...]

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the graph; return the loss and each parameter's local sharded gradient."""
        with torch.no_grad():
            loss, grads = self.graph(self.state, *inputs)
        return loss, grads


def capture_train_step(
    root: nn.Module, loss_fn: Callable[..., torch.Tensor], *example_inputs: torch.Tensor
) -> CapturedTrainStep:
    """Trace ``loss_fn(*inputs)`` plus the gradients of ``root``'s sharded parameters.

    ``loss_fn`` must run ``root``'s forward. Gradients are returned instead of being
    installed on ``.grad``; call ``install_main_grads`` to bind ``.grad`` to main_grad.
    """
    modules = fsdp_modules(root)
    if not modules:
        raise ValueError("capture_train_step requires an FSDP module.")
    parameters = tuple(
        fsdp_parameter.sharded
        for module in modules
        for group in module.parameter_groups
        if group.requires_grad
        for fsdp_parameter in group.fsdp_parameters
    )
    state = graph_state(root)

    def step(
        state: dict[str, torch.Tensor], *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        with bind_graph_state(root, state):
            loss = loss_fn(*inputs)
            grads = torch.autograd.grad(loss, parameters)
        return loss, [grad.to_local() for grad in grads]

    with (
        _restore_fsdp_state(root),
        graph_capture_mode(),
        torch.autograd.set_multithreading_enabled(False),
    ):
        graph = make_fx(step, tracing_mode="fake")(state, *example_inputs)
    return CapturedTrainStep(graph=graph, state=state, parameters=parameters)


def install_main_grads(root: nn.Module) -> None:
    """Bind each sharded parameter's ``.grad`` to its view of main_grad, as eager does."""
    for module in fsdp_modules(root):
        for group in module.parameter_groups:
            if group.requires_grad:
                group.install_main_grads()


def sharded_local_gradients(parameters: Sequence[nn.Parameter]) -> list[torch.Tensor | None]:
    """Each parameter's ``.grad`` as a local tensor, or None."""
    return [None if p.grad is None else p.grad.to_local() for p in parameters]
