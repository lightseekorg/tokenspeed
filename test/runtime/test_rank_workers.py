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

"""Rank processes kept across cases, on two CPU ranks over gloo."""

import os
import pickle
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

_TEST_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_TEST_DIR))  # ``ci_system``
sys.path.insert(0, str(_TEST_DIR.parent))  # ``test.runtime.*``
from test.runtime.rank_workers_test_utils import RankWorkers  # noqa: E402

from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu", exclusive_group="process-groups")


def _setup(rank: int, world_size: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )


def _record(rank: int, out: str, value: int) -> None:
    total = torch.tensor([value + rank])
    dist.all_reduce(total)
    Path(out, f"rank{rank}").write_text(f"{os.getpid()} {int(total)}")


def _fail_on_rank_one(rank: int) -> None:
    if rank == 1:
        raise ValueError("rank one rejects this case")
    # Rank 0 waits in a collective its peer never joins.
    dist.barrier()


def _exit_on_rank_one(rank: int) -> None:
    # Rank 1 dies without reporting; rank 0 finishes the case normally.
    if rank == 1:
        os._exit(3)


def _sleep(rank: int, seconds: float) -> None:
    time.sleep(seconds)


def _recorded(out: Path) -> dict[int, tuple[int, int]]:
    return {
        int(path.name.removeprefix("rank")): tuple(map(int, path.read_text().split()))
        for path in out.iterdir()
    }


@pytest.fixture
def workers(tmp_path):
    workers = RankWorkers(_setup, tmp_path, timeout_s=60)
    yield workers
    workers.close()


def test_cases_run_on_every_rank_and_reuse_the_ranks(workers, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    workers.run(2, _record, str(first), 10)
    workers.run(2, _record, str(second), 20)

    before, after = _recorded(first), _recorded(second)
    # The all-reduce sums value + rank over both ranks.
    assert [total for _, total in before.values()] == [21, 21]
    assert [total for _, total in after.values()] == [41, 41]
    assert {rank: pid for rank, (pid, _) in before.items()} == {
        rank: pid for rank, (pid, _) in after.items()
    }
    assert workers.starts == 1


def test_an_unpicklable_case_argument_fails_before_reaching_the_ranks(
    workers, tmp_path
):
    workers.run(2, _sleep, 0)

    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises((pickle.PicklingError, AttributeError)):
        workers.run(2, _sleep, lambda: 0)
    workers.run(2, _record, str(out), 0)

    assert workers.starts == 1
    assert [total for _, total in _recorded(out).values()] == [1, 1]


def test_another_world_size_starts_new_ranks(workers, tmp_path):
    two, three = tmp_path / "two", tmp_path / "three"
    two.mkdir()
    three.mkdir()

    workers.run(2, _record, str(two), 0)
    workers.run(3, _record, str(three), 0)

    assert workers.starts == 2
    assert [total for _, total in _recorded(three).values()] == [3, 3, 3]
    old_pids = {pid for pid, _ in _recorded(two).values()}
    assert old_pids.isdisjoint(pid for pid, _ in _recorded(three).values())


@pytest.mark.parametrize(
    ("case", "reason"),
    [(_fail_on_rank_one, "rank one rejects this case"), (_exit_on_rank_one, "code 3")],
)
def test_a_failed_case_reports_the_rank_and_the_next_case_gets_new_ranks(
    workers, tmp_path, case, reason
):
    before, after = tmp_path / "before", tmp_path / "after"
    before.mkdir()
    after.mkdir()
    workers.run(2, _record, str(before), 0)

    with pytest.raises(
        AssertionError, match=f"(?s)rank 1 failed in {case.__name__}.*{reason}"
    ):
        workers.run(2, case)
    workers.run(2, _record, str(after), 0)

    assert workers.starts == 2
    old_pids = {pid for pid, _ in _recorded(before).values()}
    new_pids = {pid for pid, _ in _recorded(after).values()}
    assert old_pids.isdisjoint(new_pids)
    assert [total for _, total in _recorded(after).values()] == [1, 1]


def test_a_case_past_the_timeout_fails_every_waiting_rank(workers):
    workers.run(2, _sleep, 0)
    workers.timeout_s = 2

    started = time.monotonic()
    with pytest.raises(
        AssertionError, match="(?s)rank 0 failed in _sleep:\ntimed out.*rank 1"
    ):
        workers.run(2, _sleep, 60)

    assert time.monotonic() - started < 30
    assert workers.processes == []
