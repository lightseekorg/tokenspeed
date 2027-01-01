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

import pytest
import torch

# The Iris heap ships only with AMD's communication stack.
pytest.importorskip("iris")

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
