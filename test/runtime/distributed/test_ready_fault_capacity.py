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

"""Behavior of the fault run's native allocator evidence checks."""

from copy import deepcopy
from test.runtime.distributed.test_ready_transport_fault import (
    assert_quarantine_retained,
    quarantine_capacity,
)

import pytest


def evidence(role):
    rows, admissions = [], {}
    for rank, owner in enumerate((True, False)):
        rows.append(
            {
                "instance_id": f"rank{rank}",
                "dp_rank": rank,
                "num_active_pages": 2 if role == "source" else 0,
                "num_used_pages": 3,
                "ready_unretired_transfers": int(owner),
                "ready_landing_cleanup": int(owner and role == "source"),
                "ready_import_preparing": int(owner and role == "target"),
                "ready_write_tasks_reserved": int(owner and role == "source"),
                "ready_executor_owned": 0,
                "num_running_reqs": 0,
                "num_waiting_reqs": 0,
            }
        )
        admissions[rank] = {
            "success": True,
            "total_slots": 16,
            "free_slots": 15 if owner else 16,
            "total_blocks": 128,
            "available_blocks": 126 if owner else 128,
            "waiting": 0,
            "retracted": 0,
        }
    return rows, admissions


@pytest.mark.parametrize("role", ["source", "target"])
def test_quarantine_tracks_non_reclaimable_blocks_despite_load_gauge_changes(role):
    rows, admissions = evidence(role)
    before = quarantine_capacity(rows, admissions, instance="rank0", role=role)
    assert before["rank0"]["non_reclaimable_blocks"] == 2
    assert before["rank1"]["non_reclaimable_blocks"] == 0
    changed = deepcopy(rows)
    changed[0]["num_active_pages"] = 0
    changed[0]["num_used_pages"] = 2
    after = quarantine_capacity(changed, admissions, instance="rank0", role=role)
    assert_quarantine_retained({"ownership": before}, {"ownership": after})


@pytest.mark.parametrize("role", ["source", "target"])
@pytest.mark.parametrize("lost", ["pages", "slot", "retirement", "owner"])
def test_lost_quarantine_resources_are_immediate_failures(role, lost):
    rows, admissions = evidence(role)
    if lost == "pages":
        admissions[0]["available_blocks"] = 128
    elif lost == "slot":
        admissions[0]["free_slots"] = 16
    elif lost == "retirement":
        rows[0]["ready_unretired_transfers"] = 0
    else:
        rows[0][
            "ready_landing_cleanup" if role == "source" else "ready_import_preparing"
        ] = 0
    with pytest.raises(AssertionError):
        quarantine_capacity(rows, admissions, instance="rank0", role=role)


@pytest.mark.parametrize("role", ["source", "target"])
def test_partial_page_loss_is_rejected_even_if_one_block_and_the_slot_survive(role):
    rows, admissions = evidence(role)
    before = quarantine_capacity(rows, admissions, instance="rank0", role=role)
    admissions[0]["available_blocks"] += 1
    after = quarantine_capacity(rows, admissions, instance="rank0", role=role)
    with pytest.raises(AssertionError):
        assert_quarantine_retained({"ownership": before}, {"ownership": after})


@pytest.mark.parametrize("rank", [0, 1])
def test_unrelated_residents_must_finish_before_page_attribution(rank):
    rows, admissions = evidence("source")
    admissions[rank]["free_slots"] -= 1
    admissions[rank]["available_blocks"] -= 1
    assert (
        quarantine_capacity(rows, admissions, instance="rank0", role="source") is None
    )
    admissions[rank]["free_slots"] += 1
    admissions[rank]["available_blocks"] += 1
    assert quarantine_capacity(rows, admissions, instance="rank0", role="source")


def test_unexplained_healthy_rank_pin_is_not_attributed_to_the_failed_claim():
    rows, admissions = evidence("target")
    admissions[1]["available_blocks"] -= 1
    assert (
        quarantine_capacity(rows, admissions, instance="rank0", role="target") is None
    )
