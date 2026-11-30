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

"""Graph-capturable forms of MFSDP's storage and communication operations.

``make_fx`` records only tensor operators, and an edge exists only where an
operator reads a tensor produced by another operator. MFSDP's eager path expresses
part of its semantics outside operators: storage is allocated and released with
``untyped_storage().resize_()``, and collectives complete through c10d ``Work``
objects. While graph capture is active, MFSDP routes those steps through the
operators below instead:

- ``alloc_storage_`` / ``free_storage_`` resize a buffer's storage. ``free_storage_``
  takes the buffer's last readers as inputs and returns a token that the next
  ``alloc_storage_`` of the same buffer consumes, so "release after the last use"
  and "reallocate after the release" are graph edges.
- ``pack_into_`` writes tensors into a buffer at element offsets and returns the
  buffer, so the reader of the packed buffer depends on the writes.
- Collectives use ``_c10d_functional`` ``out=`` variants followed by ``wait_tensor``,
  so completion is an operator and the result keeps writing into MFSDP's buffer.

The eager path is unchanged when capture is not active.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.distributed as dist

_capturing_graph = False


def is_capturing_graph() -> bool:
    """Whether MFSDP hooks are running under ``graph_capture_mode()``."""
    return _capturing_graph


@contextmanager
def graph_capture_mode() -> Iterator[None]:
    """Route MFSDP storage and communication through graph-capturable operators."""
    global _capturing_graph  # pylint: disable=global-statement
    if _capturing_graph:
        raise RuntimeError("Nested MFSDP graph capture is not supported.")
    _capturing_graph = True
    try:
        yield
    finally:
        _capturing_graph = False


_lib = torch.library.Library("megatron_fsdp", "DEF")
_lib.define("alloc_storage_(Tensor(a!) buf, SymInt nbytes, Tensor? token=None) -> Tensor(a!)")
_lib.define("free_storage_(Tensor(a!) buf, Tensor[] deps) -> Tensor")
_lib.define("pack_into_(Tensor(a!) buf, Tensor[] tensors, SymInt[] offsets) -> Tensor(a!)")


def _alloc_storage(
    buf: torch.Tensor, nbytes: int, token: torch.Tensor | None = None
) -> torch.Tensor:
    if buf.untyped_storage().nbytes() < nbytes:
        buf.untyped_storage().resize_(nbytes)
    return buf


def _free_storage(buf: torch.Tensor, deps: Sequence[torch.Tensor]) -> torch.Tensor:
    buf.untyped_storage().resize_(0)
    return buf.new_empty(0)


def _pack_into(
    buf: torch.Tensor, tensors: Sequence[torch.Tensor], offsets: Sequence[int]
) -> torch.Tensor:
    for tensor, offset in zip(tensors, offsets, strict=True):
        buf.narrow(0, offset, tensor.numel()).copy_(tensor.reshape(-1))
    return buf


_lib.impl("alloc_storage_", _alloc_storage, "CompositeExplicitAutograd")
_lib.impl("free_storage_", _free_storage, "CompositeExplicitAutograd")
_lib.impl("pack_into_", _pack_into, "CompositeExplicitAutograd")
_lib.impl("alloc_storage_", lambda buf, nbytes, token=None: buf, "Meta")
_lib.impl("free_storage_", lambda buf, deps: buf.new_empty(0), "Meta")
_lib.impl("pack_into_", lambda buf, tensors, offsets: buf, "Meta")

alloc_storage_ = torch.ops.megatron_fsdp.alloc_storage_.default
free_storage_ = torch.ops.megatron_fsdp.free_storage_.default
pack_into_ = torch.ops.megatron_fsdp.pack_into_.default


def all_gather_into(
    output: torch.Tensor, input: torch.Tensor, group: dist.ProcessGroup
) -> torch.Tensor:
    """All-gather ``input`` into ``output`` and return ``output`` after the wait."""
    gathered = torch.ops._c10d_functional.all_gather_into_tensor_out.default(
        input, group.size(), group.group_name, out=output
    )
    return torch.ops._c10d_functional.wait_tensor.default(gathered)


def reduce_scatter_into(
    output: torch.Tensor, input: torch.Tensor, reduce_op: str, group: dist.ProcessGroup
) -> torch.Tensor:
    """Reduce-scatter ``input`` into ``output`` and return ``output`` after the wait."""
    scattered = torch.ops._c10d_functional.reduce_scatter_tensor_out.default(
        input, reduce_op, group.size(), group.group_name, out=output
    )
    return torch.ops._c10d_functional.wait_tensor.default(scattered)
