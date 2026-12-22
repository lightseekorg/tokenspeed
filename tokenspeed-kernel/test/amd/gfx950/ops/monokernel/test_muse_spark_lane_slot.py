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

"""Muse Spark ex2's slots by lane from 5 to 8 rows (moe_experts._lane_slot)
on the host: every slot on one lane, and in a sliding launch of 8 rows (XQ_GIVES)
one slot moved off the lane of xq's CTAs (host-only)."""

from __future__ import annotations

import json

import pytest

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    layer,
    moe_experts,
)

LANES = int(moe_experts.LANES)
LONE_MIN, LONE_MAX = int(moe_experts.LONE_MIN), int(moe_experts.LONE_MAX)
XQ_LANE = int(moe_experts.XQ_LANE)
EX2_GATHER = int(moe_experts.EX2_GATHER)
# Slot indices k past a lane's EX2_GATHER, so that a slot there would show.
K_SPAN = 2 * EX2_GATHER
# Up to 8 rows: at most 64 slots.
COUNTS = range(1, 65)


def lane_slot(lane: int, k: int, count: int, xq_gives: bool) -> int:
    """moe_experts._lane_slot on the host, statement by statement: lane
    ``lane``'s ``k``-th slot, or a value of ``count`` or more past its last."""
    on = LONE_MIN <= count <= LONE_MAX
    a = (count - 31) // 2 if on else 0
    b = LANES - a
    lone = lane < a
    start = 8 * b - 2 * a + lane if lone else lane - a
    step = a if lone else b
    cap = 32 if lone else (min(8 * b, 32) if on else 1 << 30)
    s = start + k * step
    out = 32 + 2 * lane + k if lone and k < 2 else (s if s < cap else count)
    if xq_gives and on and b >= 5:
        r = 4 if b == 7 else 2
        last = XQ_LANE + 24 - r
        if lane == XQ_LANE and s == last:
            out = count
        if lane == a + r and s == 32:
            out = last
    return out


def _deal(count: int, xq_gives: bool) -> dict[tuple[int, int], int]:
    """``(lane, k)`` -> slot for every slot a lane has (below ``count``)."""
    deal = {}
    for lane in range(LANES):
        for k in range(K_SPAN):
            slot = lane_slot(lane, k, count, xq_gives)
            if slot < count:
                deal[lane, k] = slot
    return deal


def _slots_a_lane(deal: dict[tuple[int, int], int]) -> list[int]:
    return [sum(1 for lane, _ in deal if lane == want) for want in range(LANES)]


# Each slot below the count is on one lane, as one of its first EX2_GATHER
# (ex2_finish gathers that many). A lane's slots need not be its first k:
# at 41 slots lane 4's k = 1 is past the count and its k = 2 is slot 28.
@pytest.mark.parametrize("xq_gives", [False, True])
def test_every_slot_on_one_lane(xq_gives: bool):
    for count in COUNTS:
        deal = _deal(count, xq_gives)
        assert sorted(deal.values()) == list(range(count)), count
        assert all(k < EX2_GATHER for _, k in deal), count


# The kernel's callers of a k below 3 (_two_slots, _two_slot_prep,
# _ex2_two_slots, ex1_route_slots, and ex2_finish's unrolled slots 0 .. 2)
# pass XQ_GIVES False: XQ_GIVES must not change those slots, nor any of a lone lane.
def test_ls1_keeps_lone_lanes_and_first_slots():
    for count in COUNTS:
        a = (count - 31) // 2 if LONE_MIN <= count <= LONE_MAX else 0
        for lane in range(LANES):
            for k in range(K_SPAN):
                if lane < a or k < 3:
                    assert lane_slot(lane, k, count, True) == lane_slot(
                        lane, k, count, False
                    ), (count, lane, k)


# From LONE_MIN to 38 slots (5 to 7 lanes deal slots 0 .. 31) XQ_GIVES moves one
# slot: lane XQ_LANE runs one slot fewer and lane a + 32 % b one more.
# Closed form, with a = (count - 31) // 2 (1 .. 3): XQ_LANE's k = a + 2 moves
# to lane 4 + (a & 1) as its k = a + 3; the slot is 26 if a is 1, else 28.
# Every other value, past-the-last values included, stays; other counts
# keep the whole map.
def test_ls1_moves_one_slot_off_the_xq_lane():
    moved = 0
    for count in COUNTS:
        old, new = _deal(count, False), _deal(count, True)
        changed = {
            (lane, k)
            for lane in range(LANES)
            for k in range(K_SPAN)
            if lane_slot(lane, k, count, True) != lane_slot(lane, k, count, False)
        }
        if not LONE_MIN <= count <= 38:
            assert not changed, count
            continue
        a = (count - 31) // 2
        b = LANES - a
        receiver = a + 32 % b
        assert receiver != XQ_LANE and min(receiver, XQ_LANE) >= a, count
        before, after = _slots_a_lane(old), _slots_a_lane(new)
        expect = list(before)
        expect[XQ_LANE] -= 1
        expect[receiver] += 1
        assert after == expect, count
        slot = 26 if a == 1 else 28
        assert receiver == 4 + (a & 1), count
        assert changed == {(XQ_LANE, a + 2), (receiver, a + 3)}, count
        assert old[XQ_LANE, a + 2] == slot and (XQ_LANE, a + 2) not in new, count
        assert new[receiver, a + 3] == slot and (receiver, a + 3) not in old, count
        moved += 1
    assert moved == 38 - LONE_MIN + 1


# The plan names XQ_SLOT, which turns XQ_GIVES on (moe_experts._xq_slot_rows), in
# a sliding launch of 8 rows only. A full launch of 8 rows keeps the deal,
# and the plans of every other launch keep their keys.
def test_only_sliding_launches_of_8_rows_name_the_xq_slot():
    named = 0
    for full in (False, True):
        for rows in range(1, layer.MAX_ROWS + 1):
            for chain in (c for c in range(1, rows + 1) if rows % c == 0):
                try:
                    plan = layer.layer_plan(
                        full=full,
                        rows=rows,
                        chain=chain,
                        warm_next=False,
                        own_qkvg=rows == 1,
                        next_qkvg=rows > 1,
                        check_parity=True,
                    )
                except ValueError:
                    continue
                on = rows == 8 and not full
                assert plan.options == ((moe_experts.XQ_SLOT,) if on else ())
                assert ("options" in json.loads(plan.key)) == on
                named += on
    assert named == 4  # the sliding plans of chains 1, 2, 4 and 8
