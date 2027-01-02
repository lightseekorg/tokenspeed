# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The Iris heap is created with what its users reserved before it existed
on top of the size its creator planned."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

# The Iris heap ships only with AMD's communication stack.
pytest.importorskip("iris")

from iris.host.memory.allocators import (  # noqa: E402
    TorchAllocator,
    VMemChunkedAllocator,
)
from tokenspeed_kernel.ops.communication import _iris  # noqa: E402
from tokenspeed_kernel.platform import current_platform  # noqa: E402

MiB = 1 << 20


@pytest.fixture(autouse=True)
def created_sizes(monkeypatch) -> list[int]:
    """A world of one rank whose heap records the size it is created at
    (creating a real heap needs a GPU)."""
    sizes: list[int] = []

    def create(heap_size, device, **options):
        sizes.append(heap_size)
        return object()

    monkeypatch.setattr(_iris, "_reserved", {})
    monkeypatch.setattr(_iris, "_leading", None)
    monkeypatch.setattr(_iris, "_leading_buffer", None)
    monkeypatch.setattr(_iris, "_context", None)
    monkeypatch.setattr(_iris, "_heap_size", None)
    monkeypatch.setattr(_iris, "_spans_hosts", False)
    monkeypatch.setattr(_iris, "_unmapped_reason", None)
    monkeypatch.setattr(_iris.iris, "iris", create)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return sizes


def test_reservations_add_to_the_planned_size(created_sizes) -> None:
    _iris.reserve_heap("a", 40 * MiB)
    _iris.reserve_heap("b", 22 * MiB)
    _iris.get_or_create_context(heap_size=300 * MiB)
    _iris.get_or_create_context(heap_size=500 * MiB)
    assert created_sizes == [362 * MiB]


def test_an_owner_reserving_again_replaces_its_reservation(created_sizes) -> None:
    _iris.reserve_heap("a", 60 * MiB)
    _iris.reserve_heap("a", 50 * MiB)
    _iris.get_or_create_context(heap_size=300 * MiB)
    assert created_sizes == [350 * MiB]


def test_a_configured_heap_is_the_total(created_sizes) -> None:
    _iris.configure_iris(heap_size=1024 * MiB, allocator_type=None)
    _iris.reserve_heap("a", 40 * MiB)
    _iris.get_or_create_context(heap_size=300 * MiB)
    assert created_sizes == [1024 * MiB]


def test_a_live_heap_takes_no_reservation() -> None:
    _iris.get_or_create_context(heap_size=300 * MiB)
    with pytest.raises(RuntimeError, match="late_owner reserved 1048576 bytes"):
        _iris.reserve_heap("late_owner", 1 * MiB)


class _Heap:
    """Records the heap's size and the bytes of each allocation in it. The
    heap of rank ``r`` begins at ``bases[r]``; this process is rank 1."""

    bases: list[int]
    heap = SimpleNamespace(allocator=Mock(spec=TorchAllocator))

    def __init__(self, heap_size, device, **options):
        self.size = heap_size
        self.allocated: list[int] = []

    def get_rank(self) -> int:
        return 1

    def get_num_ranks(self) -> int:
        return len(self.bases)

    def get_heap_bases(self) -> torch.Tensor:
        return torch.tensor(self.bases)

    def empty(self, shape, dtype) -> torch.Tensor:
        self.allocated.append(_iris.allocation_bytes(tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device="meta")

    def zeros(self, shape, dtype) -> torch.Tensor:
        self.allocated.append(_iris.allocation_bytes(tuple(shape), dtype))
        return torch.zeros(shape, dtype=dtype)


def _world_of_two(monkeypatch, bases: list[int]) -> dist.Store:
    """Make this process rank 1 of two, whose heaps begin at ``bases``, with
    rank 0's gap already in the returned store."""
    store = dist.HashStore()
    gap = -bases[0] % _iris.LEADING_BOUNDARY
    store.set("tokenspeed_iris_leading_gap/0", str(gap))
    monkeypatch.setattr(dist.distributed_c10d, "_get_default_store", lambda: store)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(_Heap, "bases", bases, raising=False)
    monkeypatch.setattr(_iris.iris, "iris", _Heap)
    return store


@pytest.mark.parametrize(
    ("bases", "gap"),
    [
        ([64 * MiB, 64 * MiB], 0),
        ([(64 + 10) * MiB, (640 + 10) * MiB], 54 * MiB),
        ([(64 + 10) * MiB, (64 + 12) * MiB], 0),
        ([(64 + 10) * MiB, 64 * MiB], 0),
    ],
    ids=["at-the-boundary", "equal-starts", "unequal-starts", "one-at-the-boundary"],
)
def test_the_leading_buffer_lies_at_a_boundary_on_every_rank(
    monkeypatch, bases, gap
) -> None:
    """Creating the heap allocates the leading buffer before its creator can,
    behind one gap for all ranks: peers use equal heap offsets, so ranks whose
    heaps begin at different places leave none. The reservation covers both."""
    store = _world_of_two(monkeypatch, bases)
    _iris.reserve_leading_buffer("scratch", (130,), torch.int64)
    _iris.reserve_heap("collectives", 40 * MiB)
    heap = _iris.get_or_create_context(heap_size=300 * MiB)
    own = -bases[1] % _iris.LEADING_BOUNDARY
    assert int(store.get("tokenspeed_iris_leading_gap/1")) == own
    assert heap.allocated == ([gap] if gap else []) + [2048]
    assert heap.size == (340 + 64) * MiB + 2048
    # A later caller of the live heap allocates neither again.
    before = list(heap.allocated)
    assert _iris.get_or_create_context(heap_size=300 * MiB) is heap
    assert heap.allocated == before


def test_a_leading_buffer_is_taken_once(monkeypatch) -> None:
    _world_of_two(monkeypatch, [0, 0])
    _iris.reserve_leading_buffer("scratch", (130,), torch.int64)
    with pytest.raises(RuntimeError, match="no leading buffer for scratch"):
        _iris.take_leading_buffer("scratch")
    _iris.get_or_create_context(heap_size=300 * MiB)
    assert _iris.take_leading_buffer("scratch").shape == (130,)
    with pytest.raises(RuntimeError, match="no leading buffer for scratch"):
        _iris.take_leading_buffer("scratch")
    with pytest.raises(RuntimeError, match="after it was created"):
        _iris.reserve_leading_buffer("scratch", (1,), torch.int64)


@pytest.mark.parametrize("why", ["configured-size", "chunked-allocator"])
def test_a_heap_that_cannot_hold_the_gap_has_none(monkeypatch, why) -> None:
    """A configured size plans no room for the gap, and the chunked allocator
    rounds it up to a power of two. The leading buffer is still the first."""
    store = _world_of_two(monkeypatch, [10 * MiB, 10 * MiB])
    store.set("tokenspeed_iris_leading_gap/0", "0")
    if why == "configured-size":
        _iris.configure_iris(heap_size=64 * MiB, allocator_type=None)
    else:
        chunked = SimpleNamespace(allocator=Mock(spec=VMemChunkedAllocator))
        monkeypatch.setattr(_Heap, "heap", chunked)
    _iris.reserve_leading_buffer("scratch", (130,), torch.int64)
    heap = _iris.get_or_create_context(heap_size=300 * MiB)
    assert int(store.get("tokenspeed_iris_leading_gap/1")) == 0
    assert heap.allocated == [2048]


def test_one_owner_has_the_leading_buffer(monkeypatch) -> None:
    """A second leading buffer would move with the size of the first."""
    _world_of_two(monkeypatch, [10 * MiB, 10 * MiB])
    _iris.reserve_leading_buffer("scratch", (130,), torch.int64)
    with pytest.raises(RuntimeError, match="other reserved .* scratch has"):
        _iris.reserve_leading_buffer("other", (1,), torch.int64)
    _iris.reserve_leading_buffer("scratch", (300,), torch.int64)
    heap = _iris.get_or_create_context(heap_size=300 * MiB)
    assert heap.allocated == [54 * MiB, 3072]
    assert heap.size == (300 + 64) * MiB + 3072


def test_a_plain_reservation_replaces_the_leading_buffer(monkeypatch) -> None:
    _world_of_two(monkeypatch, [10 * MiB, 10 * MiB])
    _iris.reserve_leading_buffer("scratch", (130,), torch.int64)
    _iris.reserve_heap("scratch", 40 * MiB)
    heap = _iris.get_or_create_context(heap_size=300 * MiB)
    assert heap.allocated == []
    assert heap.size == 340 * MiB


def test_a_heap_without_a_leading_buffer_has_no_gap(monkeypatch) -> None:
    _world_of_two(monkeypatch, [10 * MiB, 10 * MiB])
    _iris.reserve_heap("collectives", 40 * MiB)
    heap = _iris.get_or_create_context(heap_size=300 * MiB)
    assert heap.allocated == []
    assert heap.size == 340 * MiB


def test_only_the_preparation_creates_the_heap(created_sizes) -> None:
    with pytest.raises(RuntimeError, match="does not exist yet"):
        _iris.existing_context()
    context = _iris.get_or_create_context(heap_size=300 * MiB)
    assert _iris.existing_context() is context
    assert created_sizes == [300 * MiB]


@pytest.mark.parametrize(
    ("world_size", "max_numel", "owned_rows", "column_rows"),
    [
        (8, 171 * 8192, 64, 42),
        (8, 172 * 8192, 64, 64),
        (8, 172 * 8192, 51, 51),
        (4, 172 * 8192, 64, 0),
    ],
)
def test_muse_column_route_capacity_and_heap(
    world_size, max_numel, owned_rows, column_rows
) -> None:
    from tokenspeed_kernel.ops.communication._iris.muse_spark import MuseIrisState

    assert (
        MuseIrisState._column_routes_max_rows(
            max_numel,
            world_size=world_size,
            enable_lamport=True,
            owned_route_max_rows=owned_rows,
        )
        == column_rows
    )

    def heap(rows):
        return MuseIrisState.heap_bytes(
            max_numel,
            world_size=world_size,
            enable_lamport=True,
            owned_route_max_rows=rows,
            intermediate_gather_max_rows=0,
            int8_payloads=False,
        )

    # With one row already reserved, only route staging and mailboxes grow.
    # Each TP8 mailbox stage holds 15 packed slices and 8 x 8 x 8 square sums.
    staging = (owned_rows - 1) * 8 * 4096 * 2
    mailbox = max(0, column_rows - 1) * 3 * (15 * 2048 + 8 * 8 * 8) * 4
    assert heap(owned_rows) - heap(1) == staging + mailbox


@pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the routed two-shot is gfx950-only"
)
def test_muse_routed_twoshot_reserved_for_whole_local_experts_only() -> None:
    """Sharded experts (nonzero owned route rows) finish their routes in the
    owned-row sum, so the heap holds no routed two-shot mailbox for them."""
    from tokenspeed_kernel.ops.communication._iris.muse_spark import MuseIrisState

    def heap(owned_rows: int) -> int:
        return MuseIrisState.heap_bytes(
            172 * 8192,
            world_size=8,
            enable_lamport=True,
            owned_route_max_rows=owned_rows,
            intermediate_gather_max_rows=0,
            int8_payloads=False,
        )

    # One owned row adds its route staging, the scatter counters (768 bytes,
    # allocated as 1024) and a column mailbox; it takes away the routed
    # mailbox: 3 stages of 2 shots from 8 ranks, 64 / 8 rows of 4096 BF16.
    staging = 8 * 4096 * 2
    column_mailbox = 3 * (15 * 2048 + 8 * 8 * 8) * 4
    routed_mailbox = 3 * 2 * 8 * (64 // 8) * 4096 * 2
    assert heap(1) - heap(0) == staging + 1024 + column_mailbox - routed_mailbox
