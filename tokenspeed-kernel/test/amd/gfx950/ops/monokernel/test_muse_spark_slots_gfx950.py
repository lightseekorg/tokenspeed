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

"""The slot table by wave ballots (a pick a lane, or two past 64 picks, or
at 8 rows by id-bit ballots) matches :func:`moe_experts.slots`, and the
8-row slot experts by ballot match :func:`moe_experts._slot_expert`; ex2's
slots by lane match the host's."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from test_muse_spark_lane_slot import lane_slot  # noqa: E402
from tokenspeed_kernel_amd._extern import extern_compile_options  # noqa: E402
from tokenspeed_kernel_amd._triton import gl, gluon, triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    moe_experts,
)


@gluon.jit
def _store_slots(base, owner, slot, count, table, NP: gl.constexpr, RP: gl.constexpr):
    q = gl.arange(0, NP, owner.type.layout)
    gl.store(base + q, owner)
    gl.store(base + NP + q, slot)
    gl.store(base + 2 * NP + q * 0, q * 0 + count, mask=q == 0)
    tl: gl.constexpr = table.type.layout
    tp = gl.arange(0, NP, gl.SliceLayout(1, tl))[:, None]
    tr = gl.arange(0, RP, gl.SliceLayout(0, tl))[None, :]
    gl.store(base + 3 * NP + tp * RP + tr, table)


@gluon.jit
def _slots_kernel(ids_ptr, out_ptr, RP: gl.constexpr):
    """Stores slots() then the ballot slots, each as owner, slot, count, table."""
    NP: gl.constexpr = RP * 8
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    ids = gl.load(ids_ptr + gl.arange(0, NP, lanes))
    _, owner, slot, count, table = moe_experts.slots(ids)
    _store_slots(out_ptr, owner, slot, count, table, NP, RP)
    if NP <= 64:
        _, owner, slot, count, table = moe_experts._ballot_slots(ids, RP)
    else:
        # Two picks a lane past 64 picks, as the slot table stage loads them.
        two: gl.constexpr = gl.BlockedLayout([2], [64], [gl.num_warps()], [0])
        ids2 = gl.load(ids_ptr + gl.arange(0, NP, two))
        _, owner, slot, count, table = moe_experts._ballot_slots2(ids2, RP)
    _store_slots(out_ptr + (3 * NP + NP * RP + 1), owner, slot, count, table, NP, RP)


# Each power-of-two row count, and the most padded rows of the 4, 8 and 16
# row tables (the slot table stage repeats the last row up to them).
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8, 9, 16])
def test_ballot_slots_match_slots(rows: int):
    rp = triton.next_power_of_2(rows)
    g = torch.Generator().manual_seed(rows)
    for trial in range(24):
        # Each row's 8 distinct picks, from a small pool so rows share
        # experts (the last trials from all 256, up to 128 slots); the slot
        # table stage repeats the last row up to rp.
        pool = 256 if trial >= 20 else 8 + trial * (2 if rows > 8 else 1)
        picks = [torch.randperm(pool, generator=g)[:8] for _ in range(rows)]
        picks += [picks[-1]] * (rp - rows)
        ids = torch.stack(picks).flatten().to(torch.int32).cuda()
        size = 3 * rp * 8 + rp * 8 * rp + 1
        out = torch.full((2 * size,), -7, dtype=torch.int32, device="cuda")
        _slots_kernel[(1,)](ids, out, rp, num_warps=8, **extern_compile_options())
        torch.cuda.synchronize()
        assert torch.equal(out[:size].cpu(), out[size:].cpu()), (rows, trial)


@gluon.jit
def _slots_bits_kernel(ids_ptr, out_ptr):
    """At 8 rows: stores slots() then :func:`moe_experts._ballot_slots_bits`,
    each as owner, slot, count, table, then the expert of slots -1 .. 70 by
    :func:`moe_experts._slot_expert` of slots() and by
    :func:`moe_experts._slot_expert_ballot` of the bit ballots."""
    RP: gl.constexpr = 8
    NP: gl.constexpr = RP * 8
    SIZE: gl.constexpr = 3 * NP + NP * RP + 1
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    ids = gl.load(ids_ptr + gl.arange(0, NP, lanes))
    ref = moe_experts.slots(ids)
    _, owner, slot, count, table = ref
    _store_slots(out_ptr, owner, slot, count, table, NP, RP)
    bits = moe_experts._ballot_slots_bits(ids)
    _, owner, slot, count, table = bits
    _store_slots(out_ptr + SIZE, owner, slot, count, table, NP, RP)
    q = gl.arange(0, NP, lanes)
    for i in range(-1, 71):
        e = moe_experts._slot_expert(ref, i)
        gl.store(out_ptr + 2 * SIZE + (i + 1) + q * 0, q * 0 + e, mask=q == 0)
        e = moe_experts._slot_expert_ballot(bits, i)
        gl.store(out_ptr + 2 * SIZE + 72 + (i + 1) + q * 0, q * 0 + e, mask=q == 0)


def _slot_experts_reference(ids: torch.Tensor) -> torch.Tensor:
    """Slot ``i``'s expert for ``i`` -1 .. 70: the ``i``-th distinct expert
    in row-major pick order, or -1."""
    experts = list(dict.fromkeys(ids.tolist()))
    return torch.tensor(
        [experts[i] if 0 <= i < len(experts) else -1 for i in range(-1, 71)],
        dtype=torch.int32,
    )


def _bits_cases() -> list[torch.Tensor]:
    """8-row picks ``[8, 8]``, 8 distinct experts a row: from pools of 8 to
    51 experts (rows share most of them) and of all 256; every row the same
    8, and rotated, with ids 0, 255 and 127 / 128; rows whose ids differ in
    one bit (each bit); 64 distinct."""
    g = torch.Generator().manual_seed(88)
    cases = []
    for trial in range(48):
        pool = 256 if trial >= 44 else 8 + trial
        experts = torch.randperm(256, generator=g)[:pool]
        rows = [experts[torch.randperm(pool, generator=g)[:8]] for _ in range(8)]
        cases.append(torch.stack(rows))
    row = torch.tensor([255, 0, 127, 128, 1, 254, 63, 192])
    cases.append(row.repeat(8, 1))
    cases.append(torch.stack([row.roll(r) for r in range(8)]))
    base = torch.tensor([3, 17, 42, 99, 128, 200, 250, 77])
    for b in range(8):
        flip = base ^ (1 << b)
        cases.append(
            torch.stack([(base if r % 2 == 0 else flip).roll(r) for r in range(8)])
        )
    cases.append(torch.arange(192, 256).view(8, 8))
    return cases


# At 8 rows (ex1_route_slots): the slots by id-bit ballots
# (moe_experts._ballot_slots_bits) match slots(), and the slot experts by
# ballot (moe_experts._slot_expert_ballot) match _slot_expert's and the
# host's for slots -1 .. 70 (-1 past the count), with heavy duplicates.
def test_ballot_slots_bits_match_slots():
    size = 3 * 64 + 64 * 8 + 1
    for n, picks in enumerate(_bits_cases()):
        ids = picks.flatten().to(torch.int32)
        out = torch.full((2 * size + 2 * 72,), -7, dtype=torch.int32, device="cuda")
        _slots_bits_kernel[(1,)](
            ids.cuda(), out, num_warps=8, **extern_compile_options()
        )
        torch.cuda.synchronize()
        out = out.cpu()
        ref = _slot_experts_reference(ids)
        assert torch.equal(out[:size], out[size : 2 * size]), n
        assert torch.equal(out[2 * size : 2 * size + 72], ref), n
        assert torch.equal(out[2 * size + 72 :], ref), n


@gluon.jit
def _store_ex1_rows(out_ptr, union, slot_rows, s, h: gl.constexpr, pl: gl.constexpr):
    """For each of CTA ``s``'s four ex1 slots ``s + j EX1_SLOTS``, in layout
    ``pl``: the picks :func:`moe_experts._ex1_picks` loads from the LDS row
    (``slot_rows``), then the ones it builds from
    :func:`moe_experts._row_picks` of the slot's expert."""
    M_DUP: gl.constexpr = moe_experts.M_DUP
    NS: gl.constexpr = 4 * moe_experts.EX1_SLOTS
    m = gl.arange(0, M_DUP, pl)
    for j in gl.static_range(4):
        slot = s + j * moe_experts.EX1_SLOTS
        lds = moe_experts._ex1_picks((slot_rows.index(j),), 0, 8, pl, True)
        row = moe_experts._row_picks(union, moe_experts._slot_expert(union, slot), 8)
        built = moe_experts._ex1_picks(row, 0, 8, pl, False)
        base = out_ptr + ((h * NS + slot) * 2) * M_DUP
        gl.store(base + m, lds)
        gl.store(base + M_DUP + m, built)


@gluon.jit
def _ex1_rows_kernel(ids_ptr, out_ptr):
    """CTA ``s`` (0 .. EX1_SLOTS - 1) at 8 rows: :func:`_store_ex1_rows` of
    :func:`moe_experts._ex1_pick_rows`'s LDS rows, in two layouts of the
    MFMA rows (a ``[16, 8]`` words-like one and the epilogue's scales')."""
    RP: gl.constexpr = 8
    NP: gl.constexpr = RP * 8
    nw: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [nw], [0])
    ids = gl.load(ids_ptr + gl.arange(0, NP, lanes))
    # The slots of the 8-row launches: ex1_route_slots's id-bit ballots.
    union = moe_experts._ballot_slots_bits(ids)
    s = gl.program_id(0)
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    rows_smem = gl.allocate_shared_memory(gl.int32, [4, moe_experts.M_DUP], plain)
    moe_experts._ex1_pick_rows(union, s, rows_smem, RP)
    gl.barrier()
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    slot_rows = rows_smem.reinterpret(gl.int32, [4, moe_experts.M_DUP], flat)
    wl: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [nw, 1], [1, 0])
    s2: gl.constexpr = gl.BlockedLayout([1, 2], [64, 1], [nw, 1], [1, 0])
    _store_ex1_rows(out_ptr, union, slot_rows, s, 0, gl.SliceLayout(1, wl))
    _store_ex1_rows(out_ptr, union, slot_rows, s, 1, gl.SliceLayout(1, s2))


def _ex1_rows_reference(ids: torch.Tensor) -> torch.Tensor:
    """``[64, 16]``: slot ``i``'s pick of each MFMA row, or -1. Slot ``i``
    is the ``i``-th distinct expert in row-major pick order."""
    picks = ids.view(8, 8).tolist()
    experts = []
    for e in ids.tolist():
        if e not in experts:
            experts.append(e)
    ref = torch.full((64, 16), -1, dtype=torch.int32)
    for i, e in enumerate(experts):
        for r in range(8):
            if e in picks[r]:
                ref[i, r] = picks[r].index(e)
    return ref


# At 8 rows (moe_experts._two_slot_rows) every count of distinct experts, 8
# to 64, and every slot, 0 to 63 (those past the count give -1): the LDS
# rows of _ex1_pick_rows are the picks _row_picks gives the epilogues.
def test_ex1_lds_pick_rows_match_row_picks_at_8_rows():
    g = torch.Generator().manual_seed(8)
    for count in range(8, 65):
        for trial in range(2):
            # Row r picks experts (8 r + k) % count of a random set: 8
            # distinct a row, all count of them over the 8 rows, each row's
            # picks in a random order.
            experts = torch.randperm(256, generator=g)[:count]
            rows = []
            for r in range(8):
                row = experts[[(8 * r + k) % count for k in range(8)]]
                rows.append(row[torch.randperm(8, generator=g)])
            ids = torch.stack(rows).flatten().to(torch.int32)
            ref = _ex1_rows_reference(ids)
            out = torch.full((2, 64, 2, 16), -7, dtype=torch.int32, device="cuda")
            _ex1_rows_kernel[(int(moe_experts.EX1_SLOTS),)](
                ids.cuda(), out, num_warps=8, **extern_compile_options()
            )
            torch.cuda.synchronize()
            out = out.cpu()
            for h in range(2):
                assert torch.equal(out[h, :, 0], out[h, :, 1]), (count, trial, h)
                assert torch.equal(out[h, :, 0], ref), (count, trial, h)


@gluon.jit
def _lane_slot_kernel(out_ptr, XQ_GIVES: gl.constexpr):
    """``out[count - 1, lane, k]``: :func:`moe_experts._lane_slot` for counts
    1 .. 64, lanes 0 .. 7 and k 0 .. 15."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    i = gl.arange(0, 64 * 8 * 16, layout)
    count = i // 128 + 1
    lane = i // 16 % 8
    gl.store(out_ptr + i, moe_experts._lane_slot(lane, i % 16, count, XQ_GIVES))


# Ex2's slots by lane (moe_experts._lane_slot) are the host's
# (test_muse_spark_lane_slot), with and without XQ_GIVES, for every count of up
# to 8 rows (1 to 64) and slot indices past a lane's EX2_GATHER.
@pytest.mark.parametrize("xq_gives", [False, True])
def test_lane_slot_matches_host(xq_gives: bool):
    ref = torch.tensor(
        [
            [
                [lane_slot(lane, k, count, xq_gives) for k in range(16)]
                for lane in range(8)
            ]
            for count in range(1, 65)
        ],
        dtype=torch.int32,
    )
    out = torch.full((64, 8, 16), -7, dtype=torch.int32, device="cuda")
    _lane_slot_kernel[(1,)](out, xq_gives, num_warps=4, **extern_compile_options())
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)
