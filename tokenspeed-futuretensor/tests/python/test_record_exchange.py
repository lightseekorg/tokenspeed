"""Exchange of byte records across ranks through one all-reduce of int32 words."""

from unittest import mock

import pytest
import torch
import torch.distributed as dist

from futuretensor._runtime import budget_plan as resources
from futuretensor._runtime import hccl

from support import rank_of_group
from support import run_ranks

# Shorter than, equal to and longer than the int32 words that carry the records, and not only whole words.
LENGTHS = [1, 2, 3, 4, 5, 7, 8, 9, 127, 256]


def record_of(rank, length):
    """Bytes that differ by rank and position; those from 0x80 set the sign bit of the word they end."""
    return bytes((0xFF - 37 * rank - 3 * index) % 256 for index in range(length))


def summed(records):
    """What ReduceOp.SUM leaves on every rank, and how many ranks are nonzero in the busiest word."""
    contributions = torch.stack([hccl.place_record(record, rank, len(records)) for rank, record in enumerate(records)])
    return contributions.sum(dim=0, dtype=torch.int32), int((contributions != 0).sum(dim=0).max())


@pytest.mark.parametrize("world_size", [1, 2, 3, 8, 64])
@pytest.mark.parametrize("length", LENGTHS)
def test_sum_of_contributions_holds_every_record(world_size, length):
    records = [record_of(rank, length) for rank in range(world_size)]
    total, ranks_per_word = summed(records)
    assert hccl.split_records(total, length, world_size) == records
    # No two ranks add into one word, so no sum can overflow.
    assert ranks_per_word == 1


@pytest.mark.parametrize("fill", [0x00, 0x7F, 0x80, 0xFF])
@pytest.mark.parametrize("length", [1, 3, 4, 6])
def test_extreme_bytes_survive_the_sum(fill, length):
    records = [bytes([fill]) * length] * 8
    total, ranks_per_word = summed(records)
    assert hccl.split_records(total, length, 8) == records
    assert ranks_per_word <= 1


def test_ranks_collect_every_record_in_rank_order():
    run_ranks(collect, ranks=3)


def collect():
    with rank_of_group("gloo") as (rank, device):
        world = dist.group.WORLD
        for length in LENGTHS:
            expected = [record_of(other, length) for other in range(3)]
            assert hccl.collect_records(expected[rank], world, device) == expected

        # A group numbers its ranks from zero, whatever their ranks in the world are.
        pair, alone = dist.new_group(ranks=[0, 2]), dist.new_group(ranks=[1])
        record = record_of(rank, 5)
        if rank == 1:
            assert hccl.collect_records(record, alone, device) == [record]
        else:
            assert hccl.collect_records(record, pair, device) == [record_of(0, 5), record_of(2, 5)]


def test_failed_rank_fails_every_rank_after_the_exchange():
    run_ranks(settle_with_failure, ranks=3)


def settle_with_failure():
    with (rank_of_group("gloo") as (rank, device), mock.patch.object(resources, "collect_records",
                                                                     hccl.collect_records),
          mock.patch.object(torch.cuda, "mem_get_info", return_value=(64 << 20, 64 << 20))):
        world = dist.group.WORLD
        budget = resources.settle_resources(world, device=device, memory_fraction=0.5)
        assert (budget.allow_gpu, budget.local_ranks) == (32 << 20, 3)

        failure = OSError("no boot ID") if rank == 1 else None
        with pytest.raises(
                OSError if rank == 1 else RuntimeError,
                match="^no boot ID$" if rank == 1 else "^Fail to open on rank=1, see the error of that rank$"):
            resources.settle_resources(world, device=device, memory_fraction=0.5, local_error=failure)

        # Every rank made the same collectives, failed or not: the next exchange still pairs up.
        assert hccl.collect_records(bytes([rank]), world, device) == [b"\0", b"\1", b"\2"]
