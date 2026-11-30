# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Graph capture tests for Megatron-FSDP.

Tests here trace a training step that runs through MFSDP's hooks with ``make_fx``
and check the replayed graph against eager execution.
"""

import collections
import dataclasses
import random

import pytest
import torch
import torch.fx as fx
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard
from torch.utils.checkpoint import checkpoint

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.graph_capture import (
    CapturedTrainStep,
    capture_train_step,
    install_main_grads,
    sharded_local_gradients,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.graph_ops import (
    alloc_storage_,
    free_storage_,
    pack_into_,
)

DIM = 256
BATCH = 32
NUM_BLOCKS = 2
NUM_STEPS = 3
NUM_FSDP_MODULES = NUM_BLOCKS + 1
NUM_RANDOM_ORDERS = 10
GATHER = torch.ops._c10d_functional.all_gather_into_tensor_out.default
REDUCE_SCATTER = torch.ops._c10d_functional.reduce_scatter_tensor_out.default
MATMULS = (torch.ops.aten.mm.default, torch.ops.aten.addmm.default)


class Block(nn.Module):
    """MLP block whose parameter group holds weights and a bias of different shapes."""

    def __init__(self, checkpoint_inside: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(DIM, 2 * DIM)
        self.fc2 = nn.Linear(2 * DIM, DIM, bias=False)
        self.checkpoint_inside = checkpoint_inside

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a residual-free two-layer MLP."""
        if self.checkpoint_inside:
            # Recomputation stays inside this FSDP module and does not re-enter its hooks.
            return checkpoint(self._mlp, x, use_reentrant=False)
        return self._mlp(x)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class Model(nn.Module):
    """Residual MLP blocks followed by a root-owned head.

    ``checkpointing`` is None, "outer" (checkpoint each FSDP block, so recomputation
    re-enters its hooks), or "inner" (each block checkpoints its own MLP).
    """

    def __init__(self, checkpointing: str | None = None) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [Block(checkpoint_inside=checkpointing == "inner") for _ in range(NUM_BLOCKS)]
        )
        self.head = nn.Linear(DIM, DIM, bias=False)
        self.checkpointing = checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run residual blocks and the head."""
        for block in self.blocks:
            if self.checkpointing == "outer":
                x = x + checkpoint(block, x, use_reentrant=False)
            else:
                x = x + block(x)
        return self.head(x)


def _build_model(
    device: torch.device, world_size: int, checkpointing: str | None = None
) -> nn.Module:
    torch.manual_seed(0)
    model = Model(checkpointing).to(device)
    mesh = init_device_mesh("cuda", (world_size,))
    placements = Placements(
        dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
    )
    with fully_shard_context(FsdpContext(device=device)):
        for block in model.blocks:
            fully_shard(block, mesh=mesh, placements=placements)
        fully_shard(model, mesh=mesh, placements=placements)
    return model


def _input(step: int, rank: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1000 * step + rank)
    return torch.randn(BATCH, DIM, generator=generator).to(device)


def _loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x).sum()


def _eager_step(
    model: nn.Module, x: torch.Tensor, names: list[str]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run an eager step; return the loss and the local sharded gradients in ``names`` order."""
    for parameter in model.parameters():
        parameter.grad = None
    loss = _loss(model, x)
    loss.backward()
    parameters = dict(model.named_parameters())
    grads = sharded_local_gradients([parameters[name] for name in names])
    return loss.detach(), [g.clone() for g in grads]


def _max_abs_diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    return max((x - y).abs().max().item() if x.numel() else 0.0 for x, y in zip(a, b, strict=True))


def _capture(
    distributed_setup, checkpointing: str | None = None
) -> tuple[CapturedTrainStep, nn.Module, nn.Module, list[str]]:
    device = distributed_setup.device
    captured_model = _build_model(device, distributed_setup.world_size, checkpointing)
    eager_model = _build_model(device, distributed_setup.world_size, checkpointing)
    captured = capture_train_step(
        captured_model,
        lambda x: _loss(captured_model, x),
        _input(0, distributed_setup.rank, device),
    )
    name_of = {id(p): name for name, p in captured_model.named_parameters()}
    names = [name_of[id(p)] for p in captured.parameters]
    return captured, captured_model, eager_model, names


def _ancestors(node: fx.Node) -> set[fx.Node]:
    seen, stack = set(), list(node.all_input_nodes)
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(current.all_input_nodes)
    return seen


def _random_topological_order(gm: fx.GraphModule, rng: random.Random) -> fx.GraphModule:
    """Copy ``gm`` with its nodes in a random order that respects every graph edge.

    Collectives also keep their original relative order: graphs differ across ranks
    (e.g. a rank that owns no rows of a tensor gets an empty view instead of a slice),
    so independent random orders could issue collectives in different orders and hang.
    """
    nodes = list(gm.graph.nodes)
    head = [n for n in nodes if n.op in ("placeholder", "get_attr")]
    tail = [n for n in nodes if n.op == "output"]
    body = [n for n in nodes if n not in head and n not in tail]
    in_body = set(body)
    collectives = [n for n in body if n.target in (GATHER, REDUCE_SCATTER)]
    successors: dict[fx.Node, list[fx.Node]] = {n: [u for u in n.users] for n in body}
    indegree = {n: sum(a in in_body for a in n.all_input_nodes) for n in body}
    for earlier, later in zip(collectives, collectives[1:]):
        successors[earlier].append(later)
        indegree[later] += 1
    ready = [n for n in body if indegree[n] == 0]
    order = []
    while ready:
        node = ready.pop(rng.randrange(len(ready)))
        order.append(node)
        for user in successors[node]:
            if user in indegree:
                indegree[user] -= 1
                if indegree[user] == 0:
                    ready.append(user)
    graph = fx.Graph()
    graph._codegen = gm.graph._codegen
    env: dict[fx.Node, fx.Node] = {}
    for node in head + order + tail:
        env[node] = graph.node_copy(node, lambda a: env[a])
    return fx.GraphModule(gm, graph)


def _poison_free_storage(buf: torch.Tensor, deps: list[torch.Tensor]) -> torch.Tensor:
    """Keep the storage but overwrite it, so a read after release shows up as NaN."""
    buf.fill_(float("nan"))
    return buf.new_empty(0)


def test_captured_graph_structure(distributed_setup):
    """The graph has no baked-in constants and explicit edges around storage and comm."""
    captured, _, _, _ = _capture(distributed_setup)
    graph = captured.graph.graph
    ops = collections.Counter(n.target for n in graph.nodes if n.op == "call_function")
    assert not [n for n in graph.nodes if n.op == "get_attr"]
    assert sum(n.op == "placeholder" for n in graph.nodes) == len(captured.state) + 1
    # One all-gather per module in forward and again in backward; one reduce-scatter per
    # trainable group, fed by one packing op.
    assert ops[GATHER] == ops[alloc_storage_] == 2 * NUM_FSDP_MODULES, ops
    assert ops[REDUCE_SCATTER] == ops[pack_into_] == NUM_FSDP_MODULES, ops
    for node in graph.nodes:
        if node.target == REDUCE_SCATTER:
            assert node.args[0].target == pack_into_
        if node.target == free_storage_:
            assert node.args[1], "every release is ordered after its readers"


def _num_matmuls(captured: CapturedTrainStep) -> int:
    return sum(n.target in MATMULS for n in captured.graph.graph.nodes)


def _check_reordered_graphs_match_eager(
    distributed_setup, captured: CapturedTrainStep, eager_model: nn.Module, names: list[str]
) -> None:
    """Replay random edge-respecting node orders, with releases poisoned, against eager."""
    poisoned = captured.graph
    for node in poisoned.graph.nodes:
        if node.target == free_storage_:
            node.target = _poison_free_storage
    poisoned.recompile()
    rng = random.Random(0)  # Same order on every rank keeps collectives matched.
    for trial in range(NUM_RANDOM_ORDERS):
        reordered = dataclasses.replace(
            captured, graph=_random_topological_order(poisoned, rng)
        )
        x = _input(100 + trial, distributed_setup.rank, distributed_setup.device)
        eager_loss, eager_grads = _eager_step(eager_model, x, names)
        loss, grads = reordered(x)
        assert torch.equal(loss, eager_loss), trial
        assert all(torch.equal(g, e) for g, e in zip(grads, eager_grads, strict=True)), trial


def test_reordered_graph_matches_eager(distributed_setup):
    """Any node order that respects the graph's edges computes the eager gradients."""
    captured, _, eager_model, names = _capture(distributed_setup)
    _check_reordered_graphs_match_eager(distributed_setup, captured, eager_model, names)


@pytest.mark.parametrize("checkpointing", ["outer", "inner"])
def test_activation_recompute_matches_eager(distributed_setup, checkpointing):
    """Non-reentrant recomputation is captured and reads the backward all-gather."""
    baseline, _, _, _ = _capture(distributed_setup)
    captured, _, eager_model, names = _capture(distributed_setup, checkpointing)
    assert _num_matmuls(captured) > _num_matmuls(baseline), "recomputation was not captured"
    _check_reordered_graphs_match_eager(distributed_setup, captured, eager_model, names)


def test_cuda_graph_replay_matches_eager(distributed_setup):
    """The captured step can itself be captured into a CUDA graph and replayed."""
    captured, _, eager_model, names = _capture(distributed_setup)
    device = distributed_setup.device
    static_x = _input(200, distributed_setup.rank, device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        captured(static_x)  # Warm up NCCL and the allocator outside capture.
    torch.cuda.current_stream().wait_stream(stream)
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        static_loss, static_grads = captured(static_x)
    for step in range(NUM_STEPS):
        x = _input(201 + step, distributed_setup.rank, device)
        static_x.copy_(x)
        cuda_graph.replay()
        eager_loss, eager_grads = _eager_step(eager_model, x, names)
        assert torch.equal(static_loss, eager_loss), step
        assert all(
            torch.equal(g, e) for g, e in zip(static_grads, eager_grads, strict=True)
        ), step
    del cuda_graph


def test_captured_step_matches_eager(distributed_setup):
    """Replays of a captured step match eager losses and sharded gradients bitwise."""
    device = distributed_setup.device
    rank = distributed_setup.rank
    captured, captured_model, eager_model, names = _capture(distributed_setup)

    for step in range(NUM_STEPS):
        x = _input(step + 1, rank, device)
        eager_loss, eager_grads = _eager_step(eager_model, x, names)
        loss, grads = captured(x)
        assert torch.equal(loss, eager_loss), (step, loss.item(), eager_loss.item())
        assert all(torch.equal(g, e) for g, e in zip(grads, eager_grads, strict=True)), (
            step,
            _max_abs_diff(grads, eager_grads),
        )

    # Capture left no trace-time state behind: eager steps on the captured model still match.
    install_main_grads(captured_model)
    x = _input(NUM_STEPS + 1, rank, device)
    eager_loss, eager_grads = _eager_step(eager_model, x, names)
    loss, grads = _eager_step(captured_model, x, names)
    assert torch.equal(loss, eager_loss)
    assert all(torch.equal(g, e) for g, e in zip(grads, eager_grads, strict=True)), _max_abs_diff(
        grads, eager_grads
    )


def test_captured_step_with_optimizer_matches_eager(distributed_setup):
    """Optimizer steps outside the graph update the weights that later replays read."""
    device = distributed_setup.device
    rank = distributed_setup.rank
    captured, captured_model, eager_model, _ = _capture(distributed_setup)
    optimizers = []
    for model in (captured_model, eager_model):
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, foreach=False)
        fully_shard_optimizer(optimizer)
        optimizers.append(optimizer)
    captured_optimizer, eager_optimizer = optimizers
    # Replays overwrite main_grad in place, so .grad stays bound to it across steps.
    install_main_grads(captured_model)

    for step in range(NUM_STEPS):
        x = _input(300 + step, rank, device)
        eager_optimizer.zero_grad(set_to_none=True)
        eager_loss = _loss(eager_model, x)
        eager_loss.backward()
        eager_optimizer.step()
        loss, _ = captured(x)
        captured_optimizer.step()
        assert torch.equal(loss, eager_loss.detach()), (step, loss.item(), eager_loss.item())

    for (name, p), e in zip(
        captured_model.named_parameters(), eager_model.parameters(), strict=True
    ):
        assert torch.equal(p.to_local(), e.to_local()), name
