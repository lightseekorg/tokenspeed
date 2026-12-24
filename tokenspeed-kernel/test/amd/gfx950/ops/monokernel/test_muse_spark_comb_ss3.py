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

"""Muse Spark comb1's ss3 put at 8 rows (moe_tail.comb_stages) on the host:
the one store a wave over comb's layout puts the pairs of the 8 puts a wave
it replaces (_put_all), every one from 8 lanes with one payload (host-only)."""

from __future__ import annotations

from collections import defaultdict

import pytest

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd._triton import gl, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    moe_tail,
)

WORLD = int(moe_tail.WORLD)
TOP_K = int(moe_tail.TOP_K)
COMB_TASKS = int(moe_tail.COMB_TASKS)
ROWS = 8
WAVES = 8  # comb_stages' num_warps
# The columns of comb_stages' [route, 64] tensor of the ss3 store.
COLS = 64


def _threads(layout, shape) -> list[tuple[int, ...]]:
    """The element of ``layout`` over ``shape`` that each thread of the CTA
    holds (thread ``64 w + l`` at index ``64 w + l``), from the layout's
    linear form. The layout must hold one element a thread at most."""
    ir = triton._C.libtriton.ir
    ctx = ir.context()
    ir.load_dialects(ctx)
    builder = triton._C.libtriton.gluon_ir.GluonOpBuilder(ctx)
    linear = builder.to_linear_layout(layout._to_ir(builder), list(shape))
    regs, lanes, waves = (
        [list(b) for b in bases]
        for bases in (linear.reg_bases, linear.lane_bases, linear.warp_bases)
    )
    del linear, builder, ctx
    assert not regs, "one element a thread"
    out = []
    for t in range(64 * WAVES):
        at = [0] * len(shape)
        for bit, base in enumerate(lanes + waves):
            if (t >> bit) & 1:
                at = [a ^ b for a, b in zip(at, base)]
        out.append(tuple(at))
    return out


def _l2():
    return gl.SliceLayout(0, moe_tail.comb_layout())


def _peer(col: int) -> int:
    return col // (COLS // WORLD)


def _index(rank: int, task: int, route: int) -> int:
    return (rank * COMB_TASKS + task) * TOP_K + route


def _one_store(peer=_peer, index=_index) -> dict[tuple[int, int, int], list]:
    """``(row, peer, pair)`` -> the payloads that the comb1 tasks of 8 rows
    on every rank put there with comb_stages' one store a wave: the thread
    of element ``(route, col)`` of the ``[TOP_K, COLS]`` tensor puts
    ``ssq[route]`` at pair ``index(rank, task, route)`` of rank
    ``peer(col)``. A payload is named by its rank, row, task and route."""
    threads = _threads(_l2(), [TOP_K, COLS])
    puts = defaultdict(list)
    for rank in range(WORLD):
        for cta in range(ROWS * COMB_TASKS):
            row, task = divmod(cta, COMB_TASKS)
            for route, col in threads:
                payload = (rank, row, task, route)
                puts[row, peer(col), index(rank, task, route)].append(payload)
    return puts


def _put_all() -> dict[tuple[int, int, int], tuple[int, int, int, int]]:
    """``(row, peer, pair)`` -> payload of _put_all: every task puts
    ``ssq[k]`` at pair ``(RANK COMB_TASKS + task) TOP_K + k`` of every rank."""
    return {
        (row, p, _index(rank, task, k)): (rank, row, task, k)
        for rank in range(WORLD)
        for row in range(ROWS)
        for task in range(COMB_TASKS)
        for p in range(WORLD)
        for k in range(TOP_K)
    }


def _differences(puts, want) -> list[str]:
    """How ``puts`` differs from ``want``: a missing or extra target, or a
    target with another payload than ``want``'s, or with two payloads."""
    out = [f"missing {t}" for t in sorted(set(want) - set(puts))[:4]]
    out += [f"extra {t}" for t in sorted(set(puts) - set(want))[:4]]
    for target, payloads in puts.items():
        if target in want and set(payloads) != {want[target]}:
            out.append(f"{target}: {sorted(set(payloads))} for {want[target]}")
    return out


# The one store puts the pairs of _put_all exactly: the same 32768 (row,
# rank, pair) targets, each from 8 lanes with the same payload, the one that
# _put_all puts there.
def test_one_store_puts_the_pairs_of_put_all():
    puts, want = _one_store(), _put_all()
    assert len(want) == ROWS * WORLD * WORLD * COMB_TASKS * TOP_K == 32768
    assert not _differences(puts, want)
    assert {len(payloads) for payloads in puts.values()} == {COLS // WORLD}


# The store's [TOP_K, COLS] tensor holds one element a thread, and each
# thread's ssq (its slice layout over the routes) is the ssq of the route of
# its element: the payload's broadcast moves no data.
def test_each_thread_holds_the_ssq_of_its_route():
    elements = _threads(_l2(), [TOP_K, COLS])
    assert len(set(elements)) == TOP_K * COLS
    routes = _threads(gl.SliceLayout(1, _l2()), [TOP_K])
    assert [route for route, _ in elements] == [route for (route,) in routes]


# The check above fails when a rank gets no put or a pair moves.
@pytest.mark.parametrize(
    "peer,index",
    [
        (lambda col: min(_peer(col), WORLD - 2), _index),
        (_peer, lambda rank, task, route: _index(rank, task, route) + (route == 3)),
    ],
    ids=["rank_7_dropped", "route_3_shifted"],
)
def test_the_check_fails_on_a_dropped_rank_or_a_shifted_pair(peer, index):
    assert _differences(_one_store(peer, index), _put_all())
