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

"""Union-tile sparse MLA prefill for AMD GFX950 (native FP8, 64 RoPE dims).

Adjacent prefill rows of a request select mostly the same keys: on GLM-5.3
the union of two consecutive rows' top-2048 selections is about 1.09 times
one row, of four about 1.18 times. One program here takes ``ROWS``
consecutive rows, as many as fill the 32 query-head rows of a 32x32 MFMA
block (two rows of 16 heads, four of 8), and walks the union of their
selections:

* each union key is gathered from the KV pool and staged in LDS once for all
  ``ROWS`` rows, and every staged byte feeds 32 MFMA rows instead of 16;
* a per-key membership bit masks, for each row, the keys it did not select,
  so a row's softmax covers exactly its own selection.

``gluon_dsa_prefill_union_build_gfx950`` builds the unions: per group of
rows, the distinct selected slots in first-selection order with their
membership bits, or, where the rows share few slots, the rows' own entries
one after another. A row's keys then meet in an order, and in softmax
tiles, that its neighbours shape, so the result depends on the neighbouring
rows at FP8-probability rounding level: the kernel serves
``--dsa-slot-order selection`` only. It is deterministic. The ops README
describes the design.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    shared_compare_swap_i32_masked,
    shared_load_i32_masked,
    shared_or_i32_masked,
)
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd
from tokenspeed_kernel_amd.ops.gfx950.attention._common import (
    FP8_PROBABILITY_LOG2_SCALE,
    _mfma_unscaled_fp8,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.attention import (
    _check_inputs,
    _flatten_dense_kv_cache,
    _flatten_query,
    _shares_storage,
)

__all__ = ["launch_gluon_dsa_prefill_union_gfx950"]

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_D_V = 512
_D_ROPE = 64
_GFX950_XCDS = 8
_LOG2E = 1.4426950408889634
_LN2 = tl.constexpr(0.6931471805599453)
# Query-head rows of one program: the M of the 32x32 MFMA block.
_BLOCK_M = 32
# Union keys a program stages per step: 32 per wave of the four.
_TILE_K = 128
# Two programs a CU: their LDS fits, and 256 VGPRs hold a wave's loop.
_KERNEL_LAUNCH = dict(num_warps=4, waves_per_eu=2)


def union_rows(num_heads: int) -> tuple[int, int]:
    """``(rows, block_h)``: a program's prefill rows and the heads each of
    them fills of the 32 MFMA rows. Heads pad to a power of two, at least 8
    (at most four rows share a program); more than 32 heads take several
    head groups of one row each."""
    block_h = min(max(triton.next_power_of_2(int(num_heads)), 8), _BLOCK_M)
    return _BLOCK_M // block_h, block_h


def union_capacity(rows: int, topk: int) -> int:
    """Slots one union row holds: every selected slot of ``rows`` rows,
    rounded up to whole key tiles."""
    return triton.cdiv(rows * int(topk), _TILE_K) * _TILE_K


def _union_build_launch_metadata(grid, kernel, args):
    """Each row's selection read once; each group's union written once at
    its capacity."""
    rows, topk, cap = args["num_rows"], args["TOPK"], args["UNION_CAP"]
    groups = grid[0]
    return {
        "name": kernel.name,
        "bytes": rows * (topk + 1) * 4 + groups * (cap + 1) * 4,
    }


@gluon.jit
def _lds_address(descriptor):
    # asm: an empty template (no instruction), the type bridge of
    # kimi_k3/moe_tail/_stages/lds.py's shared_address: Gluon has no op that
    # exposes a shared-memory allocation's LDS address, which the extern
    # library's LDS atomics take. The allocation stays an operand at every
    # use, which keeps it alive.
    return gl.inline_asm("", "=s,0", (descriptor,), gl.int32, is_pure=False)


# Words of the union build's hash table at most (64 KB of LDS).
_UNION_TABLE_WORDS = 16384
# Words of the union build's overlap sketch (8 KB of LDS; with the 64 KB
# table, two programs still share a CU).
_UNION_SKETCH_WORDS = 2048
# One slot in this many, by hash, joins the overlap sketch: a sample large
# enough to measure the overlap, small enough to leave the sketch's bits at
# most 1/64 set (false repeats).
_UNION_SKETCH_SAMPLING = 8
# A group deduplicates its union when more than one sampled entry in this
# many repeats a slot. Deduplicating costs the build 3-8 ps an entry, a
# repeated union key costs the core about 80 ps, so the break-even is 4-9%.
_UNION_DEDUP_RATIO = 16
# Waves of a union build program: a few entries a lane, few registers.
_UNION_BUILD_NUM_WARPS = 16
# Two 16-wave programs share a CU only at 8 waves a SIMD: without the bound,
# the 4-row build's registers left room for one (1.4-2x slower).
_UNION_BUILD_WAVES_PER_EU = 8
# Hash-table probes of the union build before it tests for pending entries.
_UNION_UNCHECKED_PROBES = 3


@gluon.jit
def _probe(table, index, pending, word, slot, bit):
    """One probe of the pending entries at ``index``: claim an empty word, or
    OR the entry's bit into its slot's word. Returns the entries still
    pending."""
    EMPTY: gl.constexpr = -1
    old = shared_compare_swap_i32_masked(
        _lds_address(table), index, EMPTY, word, pending.to(gl.int32)
    )
    same = pending & (old != EMPTY) & ((old >> 4) == slot)
    shared_or_i32_masked(_lds_address(table), index, bit, same.to(gl.int32))
    return pending & (old != EMPTY) & ~same


@gluon.jit
def _mix(x):
    """murmur3's 32-bit finalizer of ``x``: a bijection of 32 bits."""
    x = x.to(tl.uint32)
    x = (x ^ (x >> 16)) * 0x85EBCA6B
    x = (x ^ (x >> 13)) * 0xC2B2AE35
    return x ^ (x >> 16)


@gluon.jit
def _rehash(slot, probe, TABLE_BITS: gl.constexpr):
    """The word of a slot's probe ``probe`` (1 and on): the high bits of
    murmur3's 32-bit finalizer of the slot plus ``probe`` golden-ratio
    steps. Each probe is a fresh word, not a fixed stride on from the last,
    so the probes of a strided slot set do not line up with the words such
    a set fills first."""
    mixed = _mix(slot.to(tl.uint32) + probe.to(tl.uint32) * 0x9E3779B9)
    return (mixed >> (32 - TABLE_BITS)).to(tl.int32)


@gluon.jit(
    launch_metadata=_union_build_launch_metadata,
    do_not_specialize=("num_rows",),
)
def gluon_dsa_prefill_union_build_gfx950(
    topk_slots,
    topk_lens,
    union_entries,
    union_lens,
    stride_topk_t,
    num_rows,
    TOPK: gl.constexpr,
    ROWS: gl.constexpr,
    UNION_CAP: gl.constexpr,
    TABLE_BITS: gl.constexpr,
    SKETCH_BITS: gl.constexpr,
    SKETCH_SAMPLING: gl.constexpr,
    DEDUP_RATIO: gl.constexpr,
    UNCHECKED_PROBES: gl.constexpr,
):
    """The union of ``ROWS`` consecutive rows' selections, one program per
    group, as ``union_entries[group, :union_lens[group]]`` of ``slot << ROWS
    | bits``: bit ``r`` of ``bits`` is set where row ``r`` of the group
    selected ``slot`` among its live entries (column below its
    ``topk_lens``, slot not -1; a row's live slots are distinct). Each live
    (slot, row) pair is in exactly one entry.

    A group whose rows share slots gets each slot once, in order of first
    selection: row 0's live slots in its order, then row 1's not in row 0,
    and so on. Each live entry joins an LDS hash table of ``slot << 4 |
    bits`` words: it claims an empty word or ORs its bit into its slot's
    word. All entries of a slot probe the same words in the same steps, so
    they meet. The table has a word for every entry, and a slot's probes
    reach every word (the finalizer is a bijection), so probing ends; at the
    table's load of at most about a half, each probe finds a free word at
    least half the time. An entry then lists its slot when no lower row
    selected it.

    A group whose rows share few slots skips that: its entries are the rows'
    live entries in row order, one bit each, and a slot two rows share
    appears twice (one gather more in the core). To choose, the entries
    whose slot hashes into a sample of one in ``SKETCH_SAMPLING`` first set
    the slot's bit in a sketch of ``2**SKETCH_BITS`` bits; those that find
    it set (repeated slots, plus false repeats on bits at most 1/64 set)
    decide: more than one sampled entry in ``DEDUP_RATIO`` deduplicates. The
    count does not depend on the order of the updates, so the choice, and a
    launch's output, are deterministic."""
    EMPTY: gl.constexpr = -1
    TABLE: gl.constexpr = 1 << TABLE_BITS
    SKETCH_WORDS: gl.constexpr = 1 << (SKETCH_BITS - 5)
    W: gl.constexpr = gl.num_warps()
    LANES: gl.constexpr = 64 * W
    ENTRIES: gl.constexpr = ROWS * TOPK
    SPAN: gl.constexpr = max(triton.next_power_of_2(ENTRIES), LANES)
    PER_LANE: gl.constexpr = SPAN // LANES
    gl.static_assert(ROWS <= 4)
    gl.static_assert(TABLE % LANES == 0)
    gl.static_assert(TABLE >= ENTRIES)
    gl.static_assert(SKETCH_WORDS % LANES == 0)
    # The counts below pack into one int32 sum.
    gl.static_assert(ENTRIES < 1 << 15)
    layout: gl.constexpr = gl.BlockedLayout([PER_LANE], [64], [W], [0])
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    table = gl.allocate_shared_memory(gl.int32, [TABLE], shared)
    sketch = gl.allocate_shared_memory(gl.int32, [SKETCH_WORDS], shared)
    sketch.store(
        gl.zeros(
            [SKETCH_WORDS],
            gl.int32,
            gl.BlockedLayout([SKETCH_WORDS // LANES], [64], [W], [0]),
        )
    )
    group = gl.program_id(0)

    offs = gl.arange(0, SPAN, layout=layout)
    rank = offs // TOPK
    col = offs % TOPK
    row = group * ROWS + rank
    in_group = (offs < ENTRIES) & (row < num_rows)
    # Buffer accesses: masked lanes neither fault nor branch. The launcher
    # bounds the selection and the union below 2**31 bytes. The slots load
    # for whole rows, so the mask is uniform over a lane's run of columns
    # and the load vectorizes; the row length applies after.
    lens = gl.amd.cdna4.buffer_load(ptr=topk_lens, offsets=row, mask=in_group, other=0)
    slot = gl.amd.cdna4.buffer_load(
        ptr=topk_slots, offsets=row * stride_topk_t + col, mask=in_group, other=-1
    )
    live = in_group & (col < lens) & (slot >= 0)
    bit = gl.where(live, 1 << rank, 0)
    # The launcher bounds the pool to 2**27 slots, so the word stays positive.
    word = (slot << 4) | bit
    # The first probe takes the slot's Fibonacci hash, which spreads a run
    # of consecutive slots evenly over the table. Later probes take fresh
    # mixed words (_rehash): with a fixed stride from that first word, a
    # strided slot set (an arithmetic progression, every 64th slot) collides
    # on a lattice of words that its strides keep landing on, and such a
    # group took hundreds of probes instead of about ten.
    index = ((slot.to(tl.uint32) * 2654435769) >> (32 - TABLE_BITS)).to(tl.int32)
    # The sketch samples slots by the low bits of an independent hash and
    # takes their bit from its high bits.
    mixed = _mix(slot)
    sampled = live & ((mixed & (SKETCH_SAMPLING - 1)) == 0)
    sketch_bit = (mixed >> (32 - SKETCH_BITS)).to(tl.int32)
    sketch_mask = 1 << (sketch_bit & 31)
    # Gluon's barrier analysis does not see the extern library's raw-address
    # LDS accesses: the barriers here order them after the initialization,
    # across the waves, and before scratch that the scan below may place
    # over the table.
    gl.barrier()
    seen = shared_or_i32_masked(
        _lds_address(sketch), sketch_bit >> 5, sketch_mask, sampled.to(gl.int32)
    )
    repeated = sampled & ((seen & sketch_mask) != 0)
    # The counts of sampled and repeated entries, in one reduction.
    counts = gl.sum((repeated.to(gl.int32) << 15) | sampled.to(gl.int32), 0)
    # A use of the sketch after the reduction: its scratch stays off the
    # sketch, which other waves may still be updating.
    _lds_address(sketch)
    if (counts >> 15) * DEDUP_RATIO > (counts & ((1 << 15) - 1)):
        table.store(
            gl.full(
                [TABLE],
                EMPTY,
                gl.int32,
                gl.BlockedLayout([TABLE // LANES], [64], [W], [0]),
            )
        )
        gl.barrier()
        pending = _probe(table, index, live, word, slot, bit)
        probe = gl.to_tensor(1)
        # A few probes settle nearly every entry (the table is mostly
        # empty); the loop, whose test is a workgroup reduction, finishes
        # the rest.
        for _ in gl.static_range(UNCHECKED_PROBES - 1):
            index = gl.where(pending, _rehash(slot, probe, TABLE_BITS), index)
            pending = _probe(table, index, pending, word, slot, bit)
            probe += 1
        while gl.max(pending.to(gl.int32), axis=0) > 0:
            index = gl.where(pending, _rehash(slot, probe, TABLE_BITS), index)
            pending = _probe(table, index, pending, word, slot, bit)
            probe += 1
        gl.barrier()
        bits = (
            shared_load_i32_masked(_lds_address(table), index, live.to(gl.int32)) & 15
        )
        gl.barrier()
        first = live & ((bits & (bit - 1)) == 0)
        first_i = first.to(gl.int32)
        gl.amd.cdna4.buffer_store(
            stored_value=(slot << ROWS) | bits,
            ptr=union_entries,
            offsets=group * UNION_CAP + gl.cumsum(first_i, 0) - first_i,
            mask=first,
        )
        gl.store(union_lens + group, gl.sum(first_i, 0))
    else:
        live_i = live.to(gl.int32)
        num_live = gl.sum(live_i, 0)
        if num_live == ENTRIES:
            # Every entry live: each takes its own position, a coalesced
            # store.
            gl.amd.cdna4.buffer_store(
                stored_value=(slot << ROWS) | bit,
                ptr=union_entries,
                offsets=group * UNION_CAP + offs,
                mask=offs < ENTRIES,
            )
        else:
            gl.amd.cdna4.buffer_store(
                stored_value=(slot << ROWS) | bit,
                ptr=union_entries,
                offsets=group * UNION_CAP + gl.cumsum(live_i, 0) - live_i,
                mask=live,
            )
        gl.store(union_lens + group, num_live)


def _union_prefill_launch_metadata(grid, kernel, args):
    """Nominal work: every row's full selection width. The KV bytes count
    one 576-byte row per union capacity slot (an upper bound of the union
    keys the programs gather)."""
    rows = args["num_rows"]
    heads = args["num_heads"]
    topk = args["TOPK"]
    d_v, d_rope = args["D_V"], args["D_ROPE"]
    groups = grid[0]
    q_bytes = rows * heads * (d_v + d_rope)
    out_bytes = rows * heads * d_v * args["out"].element_size()
    kv_bytes = groups * args["UNION_CAP"] * (d_v + d_rope + 4)
    return {
        "name": kernel.name,
        "flops": 2 * rows * heads * topk * (2 * d_v + d_rope),
        "bytes": q_bytes + out_bytes + kv_bytes,
    }


@gluon.constexpr_function
def _klora_shared_layout(D_V, TILE_K):
    """The staged keys' 512 latent bytes in rows, a 16-byte pad after every
    two rows, and keys c and c + 16 of each 32 in adjacent rows.

    One gather instruction fills two adjacent rows (1 KB) from 64 lanes.
    The score product reads 16 bytes of 16 consecutive keys at a time and
    the value product 8 bytes of 8 consecutive keys: 1040 bytes apart, they
    fall in distinct banks (plain rows 512 bytes apart share banks)."""
    assert D_V == 512 and TILE_K % 32 == 0
    key_bases = [[0, 16], [0, 1], [0, 2], [0, 4], [0, 8]]
    key_bases += [[0, 1 << b] for b in range(5, TILE_K.bit_length() - 1)]
    dim_bases = [[1 << b, 0] for b in range(D_V.bit_length() - 1)]
    return gl.PaddedSharedLayout(
        [[2 * D_V, 16]], dim_bases + key_bases, [], [D_V, TILE_K]
    )


@gluon.constexpr_function
def _klora_gather_layout(D_V, TILE_K):
    """Registers of the latent gather matching ``_klora_shared_layout``: 16
    bytes a lane, 32 lanes a key, lanes 32-63 key c + 16, the four waves
    keys c + 1..3, the other key bits in registers."""
    assert D_V == 512 and TILE_K % 32 == 0
    return gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]]
        + [[0, 1 << b] for b in range(5, TILE_K.bit_length() - 1)],
        lane_bases=[[16, 0], [32, 0], [64, 0], [128, 0], [256, 0], [0, 16]],
        warp_bases=[[0, 1], [0, 2]],
        block_bases=[],
        shape=[D_V, TILE_K],
    )


@gluon.constexpr_function
def _krope_shared_layout(D_ROPE, TILE_K):
    """The staged keys' 64 RoPE bytes in rows, a 16-byte pad after every 16
    rows, rows ordered so 16 consecutive keys (one score-product read of 16
    bytes each) fall in four rows of four padded 1 KB chunks: distinct
    banks. Row bits 0-1 hold key bits 0-1, row bits 2-3 key bits 4-5, row
    bits 4-5 key bits 2-3."""
    assert D_ROPE == 64 and TILE_K % 64 == 0
    dim_bases = [[1 << b, 0] for b in range(6)]
    key_bases = [[0, 1], [0, 2], [0, 16], [0, 32], [0, 4], [0, 8]]
    key_bases += [[0, 1 << b] for b in range(6, TILE_K.bit_length() - 1)]
    return gl.PaddedSharedLayout(
        [[1024, 16]], dim_bases + key_bases, [], [D_ROPE, TILE_K]
    )


@gluon.constexpr_function
def _krope_gather_layout(D_ROPE, TILE_K):
    """Registers of the RoPE gather matching ``_krope_shared_layout``: 16
    bytes a lane, four lanes a key, each wave instruction one padded 1 KB
    chunk."""
    assert D_ROPE == 64 and TILE_K % 64 == 0
    return gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0]]
        + [[0, 1 << b] for b in range(6, TILE_K.bit_length() - 1)],
        lane_bases=[[16, 0], [32, 0], [0, 1], [0, 2], [0, 16], [0, 32]],
        warp_bases=[[0, 4], [0, 8]],
        block_bases=[],
        shape=[D_ROPE, TILE_K],
    )


@gluon.jit
def _gather_kv_tile(
    dest, kv, kv_bytes, slots, stride_kv_t, dims, KV_INT64: gl.constexpr
):
    """Copy columns ``dims`` of the KV rows ``slots`` (all in the pool) into
    ``dest`` (``[dims, slots]``).

    A pool under 2**32 bytes takes buffer copies through a descriptor of the
    pool's ``kv_bytes`` with unsigned 32-bit offsets, computed in 32 bits:
    they stay below the pool's size. A larger pool takes 64-bit global
    copies with 64-bit offsets."""
    if KV_INT64:
        offs = slots[None, :].to(tl.int64) * stride_kv_t + dims[:, None].to(tl.int64)
        gl.amd.cdna4.async_copy.global_load_to_shared(dest, kv + offs)
    else:
        offs = slots[None, :].to(tl.uint32) * stride_kv_t.to(tl.uint32) + dims[
            :, None
        ].to(tl.uint32)
        gl.amd.cdna4.buffer.load_to_shared(
            dest, gl.amd.cdna4.buffer.make_buffer_descriptor(kv, kv_bytes), offs
        )


@gluon.jit
def _wave_row_sums(x):
    """Row sums of ``x`` (``[M, N]``, its columns split evenly over the
    waves) within each wave: ``[M, waves]``."""
    W: gl.constexpr = gl.num_warps()
    return gl.sum(gl.reshape(x, [x.shape[0], W, x.shape[1] // W]), axis=2)


@gluon.jit
def _q_operand(q, q_row_offs, mask_m, dim0, layout: gl.constexpr, WIDTH: gl.constexpr):
    offs_d = dim0 + gl.arange(0, WIDTH, layout=gl.SliceLayout(0, layout))
    return gl.amd.cdna4.buffer_load(
        ptr=q,
        offsets=(q_row_offs[:, None] + offs_d[None, :].to(tl.int64)).to(tl.int32),
        mask=mask_m[:, None],
        other=0.0,
    )


@gluon.jit(
    launch_metadata=_union_prefill_launch_metadata,
    do_not_specialize=("num_rows", "stride_lse_t", "stride_lse_h"),
)
def gluon_dsa_prefill_union_gfx950(
    q,
    kv,
    union_entries,
    union_lens,
    out,
    lse,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_kv_t: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_lse_t,
    stride_lse_h,
    scale_log2: tl.float32,
    num_rows: tl.int32,
    num_heads: tl.int32,
    # Bytes of the KV pool the gather's buffer descriptor admits, as the bits
    # of an unsigned 32-bit value (0 with KV_INT64).
    kv_bytes: tl.int32,
    TOPK: gl.constexpr,
    UNION_CAP: gl.constexpr,
    ROWS: gl.constexpr,
    BLOCK_H: gl.constexpr,
    TILE_K: gl.constexpr,
    D_V: gl.constexpr,
    D_ROPE: gl.constexpr,
    NATIVE_E5M2: gl.constexpr,
    STORE_LSE: gl.constexpr,
    KV_INT64: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Native-FP8 sparse MLA over the union of ``ROWS`` rows' selections.

    MFMA row ``m`` of a program is head ``hg * BLOCK_H + m % BLOCK_H`` of row
    ``group * ROWS + m // BLOCK_H``. Each step stages ``TILE_K`` union keys
    in LDS; the four waves split the keys for the score product and the
    value columns for the value product, so every staged byte is read once
    per product by the program. The probabilities pass between the two
    through LDS, and so do each wave's row maxima (one barrier); the row
    sums stay per wave until the end.
    """
    BLOCK_M: gl.constexpr = ROWS * BLOCK_H
    QK_K_WIDTH: gl.constexpr = 16
    PV_K_WIDTH: gl.constexpr = 8
    PHASE: gl.constexpr = 128
    gl.static_assert(BLOCK_M == 32)
    gl.static_assert(D_V == 4 * PHASE)
    mfma: gl.constexpr = gl.amd.cdna4.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[1, 4]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    key_layout: gl.constexpr = gl.SliceLayout(0, mfma)
    dot_q: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=QK_K_WIDTH
    )
    dot_k: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma, k_width=QK_K_WIDTH
    )
    dot_p: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma, k_width=PV_K_WIDTH
    )
    dot_v: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma, k_width=PV_K_WIDTH
    )
    blk_klora: gl.constexpr = _klora_gather_layout(D_V, TILE_K)
    blk_krope: gl.constexpr = _krope_gather_layout(D_ROPE, TILE_K)
    sh_klora: gl.constexpr = _klora_shared_layout(D_V, TILE_K)
    sh_krope: gl.constexpr = _krope_shared_layout(D_ROPE, TILE_K)
    # 8 bytes after each 128-byte row: the value product reads 8 bytes of
    # 16 rows at a time, which then fall in distinct banks.
    sh_probs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[TILE_K, 8]], [BLOCK_M, TILE_K], [1, 0]
    )
    smem_dtype: gl.constexpr = gl.float8e5 if NATIVE_E5M2 else gl.float8e4nv

    num_groups = gl.num_programs(axis=0)
    num_head_groups = gl.num_programs(axis=1)
    program = _remap_xcd(
        gl.program_id(axis=0) + num_groups * gl.program_id(axis=1),
        num_groups * num_head_groups,
        NUM_XCDS,
    )
    group = program % num_groups
    hg_offset = program // num_groups * BLOCK_H
    union_len = gl.load(union_lens + group)
    union_base = group * UNION_CAP
    first_row = group * ROWS

    # The query block in registers: row m // BLOCK_H, head m % BLOCK_H.
    offs_m_q = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, dot_q))
    head_q = hg_offset + offs_m_q % BLOCK_H
    row_q = first_row + offs_m_q // BLOCK_H
    mask_m_q = (row_q < num_rows) & (head_q < num_heads)
    q_row_offs = row_q.to(tl.int64) * stride_q_t + head_q.to(tl.int64) * stride_q_h
    q0 = _q_operand(q, q_row_offs, mask_m_q, 0, dot_q, PHASE)
    q1 = _q_operand(q, q_row_offs, mask_m_q, PHASE, dot_q, PHASE)
    q2 = _q_operand(q, q_row_offs, mask_m_q, 2 * PHASE, dot_q, PHASE)
    q3 = _q_operand(q, q_row_offs, mask_m_q, 3 * PHASE, dot_q, PHASE)
    q_rope = _q_operand(q, q_row_offs, mask_m_q, D_V, dot_q, D_ROPE)
    offs_m = gl.arange(0, BLOCK_M, layout=row_layout)
    rank_m = offs_m // BLOCK_H
    offs_v_klora = gl.arange(0, D_V, layout=gl.SliceLayout(1, blk_klora))
    offs_r_krope = gl.arange(0, D_ROPE, layout=gl.SliceLayout(1, blk_krope))
    smem_klora = gl.allocate_shared_memory(smem_dtype, [D_V, TILE_K], layout=sh_klora)
    smem_krope = gl.allocate_shared_memory(
        smem_dtype, [D_ROPE, TILE_K], layout=sh_krope
    )
    smem_probs = gl.allocate_shared_memory(
        smem_dtype, [BLOCK_M, TILE_K], layout=sh_probs
    )
    smem_max = gl.allocate_shared_memory(
        gl.float32, [BLOCK_M, 4], layout=gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    )
    # A row's four wave maxima in one lane, rows over lanes as row_layout.
    rows_all_waves: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]],
        warp_bases=[[0, 0], [0, 0]],
        block_bases=[],
        shape=[BLOCK_M, 4],
    )
    # A tile's union entries: one load a lane, prefetched a tile ahead, then
    # shared with every layout that needs them through LDS. Positions past
    # the union read the union's first slot without membership bits: a row
    # the group selected, so finite KV, whose exact-zero probabilities add
    # exactly nothing. The gather needs no mask, and no unselected pool row
    # (a free or stale page may hold NaN) ever reaches the products.
    pad_entry = (
        gl.load(union_entries + union_base, mask=union_len > 0, other=0) >> ROWS
    ) << ROWS
    entry_layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    sh_entries: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    smem_entries = gl.allocate_shared_memory(gl.int32, [TILE_K], layout=sh_entries)
    local_entry = gl.arange(0, TILE_K, layout=entry_layout)
    entries = gl.amd.cdna4.buffer_load(
        ptr=union_entries,
        offsets=union_base + local_entry,
        mask=local_entry < union_len,
        other=pad_entry,
    )

    m_i = gl.full([BLOCK_M], float("-inf"), dtype=gl.float32, layout=row_layout)
    # Row sums stay per wave until the end: no cross-wave sum a step.
    l_part = _wave_row_sums(gl.zeros([BLOCK_M, TILE_K], dtype=gl.float32, layout=mfma))
    acc0 = gl.zeros([BLOCK_M, PHASE], dtype=gl.float32, layout=mfma)
    acc1 = gl.zeros([BLOCK_M, PHASE], dtype=gl.float32, layout=mfma)
    acc2 = gl.zeros([BLOCK_M, PHASE], dtype=gl.float32, layout=mfma)
    acc3 = gl.zeros([BLOCK_M, PHASE], dtype=gl.float32, layout=mfma)
    num_tiles = gl.cdiv(union_len, TILE_K)
    for tile in range(num_tiles):
        smem_entries.store(entries)
        next_pos = (tile + 1) * TILE_K + local_entry
        entries = gl.amd.cdna4.buffer_load(
            ptr=union_entries,
            offsets=union_base + next_pos,
            mask=next_pos < union_len,
            other=pad_entry,
        )
        slot_k = smem_entries.load(gl.SliceLayout(0, blk_klora)) >> ROWS
        slot_r = smem_entries.load(gl.SliceLayout(0, blk_krope)) >> ROWS
        bits = smem_entries.load(key_layout) & ((1 << ROWS) - 1)
        _gather_kv_tile(
            smem_klora, kv, kv_bytes, slot_k, stride_kv_t, offs_v_klora, KV_INT64
        )
        _gather_kv_tile(
            smem_krope, kv, kv_bytes, slot_r, stride_kv_t, D_V + offs_r_krope, KV_INT64
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(0)

        # Operands load a step ahead of their MFMA, and the first value
        # operand during the softmax.
        k0 = smem_klora.slice(0, PHASE, 0).load(dot_k)
        k1 = smem_klora.slice(PHASE, PHASE, 0).load(dot_k)
        gl.amd.hint.sched_barrier()
        scores = _mfma_unscaled_fp8(
            q0, k0, gl.zeros([BLOCK_M, TILE_K], dtype=gl.float32, layout=mfma)
        )
        k2 = smem_klora.slice(2 * PHASE, PHASE, 0).load(dot_k)
        gl.amd.hint.sched_barrier()
        scores = _mfma_unscaled_fp8(q1, k1, scores)
        k3 = smem_klora.slice(3 * PHASE, PHASE, 0).load(dot_k)
        gl.amd.hint.sched_barrier()
        scores = _mfma_unscaled_fp8(q2, k2, scores)
        k_rope = smem_krope.load(dot_k)
        gl.amd.hint.sched_barrier()
        scores = _mfma_unscaled_fp8(q3, k3, scores)
        v0 = smem_klora.slice(0, PHASE, 0).permute([1, 0]).load(dot_v)
        gl.amd.hint.sched_barrier()
        scores = _mfma_unscaled_fp8(q_rope, k_rope, scores)

        # Row m keeps the keys of its rank's membership bit.
        member = ((bits[None, :] >> rank_m[:, None]) & 1) != 0
        scores = gl.where(member, scores * scale_log2, float("-inf"))
        # The row maxima across the waves: each wave's maxima through LDS,
        # one barrier.
        smem_max.store(gl.max(gl.reshape(scores, [BLOCK_M, 4, TILE_K // 4]), axis=2))
        m_new = gl.maximum(
            m_i,
            gl.convert_layout(
                gl.max(smem_max.load(rows_all_waves), axis=1),
                row_layout,
                assert_trivial=True,
            ),
        )
        # Probabilities come out 2^8 larger for the FP8 value product; the
        # row sum carries the same factor.
        shift = gl.where(m_new > float("-inf"), m_new, 0.0) - FP8_PROBABILITY_LOG2_SCALE
        alpha = gl.exp2(m_i - FP8_PROBABILITY_LOG2_SCALE - shift)
        probs = gl.exp2(scores - shift[:, None])
        l_part = l_part * gl.convert_layout(
            alpha, gl.SliceLayout(1, l_part.type.layout), assert_trivial=True
        )[:, None] + _wave_row_sums(probs)
        m_i = m_new
        smem_probs.store(probs.to(smem_dtype))
        probs_dot = smem_probs.load(dot_p)

        v1 = smem_klora.slice(PHASE, PHASE, 0).permute([1, 0]).load(dot_v)
        gl.amd.hint.sched_barrier()
        acc0 = _mfma_unscaled_fp8(probs_dot, v0, acc0 * alpha[:, None])
        v2 = smem_klora.slice(2 * PHASE, PHASE, 0).permute([1, 0]).load(dot_v)
        gl.amd.hint.sched_barrier()
        acc1 = _mfma_unscaled_fp8(probs_dot, v1, acc1 * alpha[:, None])
        v3 = smem_klora.slice(3 * PHASE, PHASE, 0).permute([1, 0]).load(dot_v)
        gl.amd.hint.sched_barrier()
        acc2 = _mfma_unscaled_fp8(probs_dot, v2, acc2 * alpha[:, None])
        acc3 = _mfma_unscaled_fp8(probs_dot, v3, acc3 * alpha[:, None])

    # Rows without a live key keep l_i == 0 and store zeros (LSE -inf).
    l_i = gl.convert_layout(gl.sum(l_part, axis=1), row_layout)
    head_m = hg_offset + offs_m % BLOCK_H
    row_m = first_row + rank_m
    mask_m = (row_m < num_rows) & (head_m < num_heads)
    has_keys = l_i > 0.0
    inv_l = gl.where(has_keys, 1.0 / gl.where(has_keys, l_i, 1.0), 0.0)
    o_row = row_m.to(tl.int64) * stride_o_t + head_m.to(tl.int64) * stride_o_h
    offs_c = gl.arange(0, PHASE, layout=key_layout)
    o_offs = o_row[:, None] + offs_c[None, :].to(tl.int64)
    gl.amd.cdna4.buffer_store(
        stored_value=(acc0 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=o_offs.to(tl.int32),
        mask=mask_m[:, None],
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc1 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_offs + PHASE).to(tl.int32),
        mask=mask_m[:, None],
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc2 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_offs + 2 * PHASE).to(tl.int32),
        mask=mask_m[:, None],
    )
    gl.amd.cdna4.buffer_store(
        stored_value=(acc3 * inv_l[:, None]).to(out.dtype.element_ty),
        ptr=out,
        offsets=(o_offs + 3 * PHASE).to(tl.int32),
        mask=mask_m[:, None],
    )
    if STORE_LSE:
        # Natural-log LSE of the scaled scores: log2(sum 2^s) = m + log2(l) - 8.
        lse_value = gl.where(
            has_keys,
            (m_i + gl.log2(gl.where(has_keys, l_i, 1.0)) - FP8_PROBABILITY_LOG2_SCALE)
            * _LN2,
            float("-inf"),
        )
        lse_offs = (
            row_m.to(tl.int64) * stride_lse_t + head_m.to(tl.int64) * stride_lse_h
        )
        gl.amd.cdna4.buffer_store(
            stored_value=lse_value,
            ptr=lse,
            offsets=lse_offs.to(tl.int32),
            mask=mask_m,
        )


def _union_table_bits(entries: int) -> int:
    """log2 of the union build's hash-table words: four per entry up to
    16384 words (64 KB of LDS), at least one (a full table still ends every
    probe sequence: the strides are odd)."""
    words = min(4 * triton.next_power_of_2(entries), _UNION_TABLE_WORDS)
    words = max(words, triton.next_power_of_2(entries))
    return words.bit_length() - 1


def _union_build_config(rows: int, topk: int) -> tuple[dict, dict]:
    """``(constexprs, launch options)`` of the union build of ``rows``-row
    groups over top-``topk`` selections."""
    constexprs = dict(
        TOPK=topk,
        ROWS=rows,
        UNION_CAP=union_capacity(rows, topk),
        TABLE_BITS=_union_table_bits(rows * topk),
        SKETCH_BITS=(_UNION_SKETCH_WORDS * 32).bit_length() - 1,
        SKETCH_SAMPLING=_UNION_SKETCH_SAMPLING,
        DEDUP_RATIO=_UNION_DEDUP_RATIO,
        UNCHECKED_PROBES=_UNION_UNCHECKED_PROBES,
    )
    options = dict(
        num_warps=_UNION_BUILD_NUM_WARPS,
        waves_per_eu=_UNION_BUILD_WAVES_PER_EU,
        **extern_compile_options(),
    )
    return constexprs, options


def build_union_selection(
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(union_entries, union_lens)`` of each group of ``rows`` consecutive
    rows (see ``gluon_dsa_prefill_union_build_gfx950``). Entries past a
    group's length are unspecified."""
    num_rows, topk = topk_slots.shape
    groups = triton.cdiv(num_rows, rows)
    cap = union_capacity(rows, topk)
    union_entries = torch.empty(
        (groups, cap), dtype=torch.int32, device=topk_slots.device
    )
    union_lens = torch.empty((groups,), dtype=torch.int32, device=topk_slots.device)
    if groups == 0:
        return union_entries, union_lens
    constexprs, options = _union_build_config(rows, topk)
    gluon_dsa_prefill_union_build_gfx950[(groups,)](
        topk_slots,
        topk_lens,
        union_entries,
        union_lens,
        topk_slots.stride(0),
        num_rows,
        **constexprs,
        **options,
    )
    return union_entries, union_lens


def _launch_union(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    *,
    softmax_scale: float,
    out: torch.Tensor,
    lse: torch.Tensor | None,
) -> None:
    """Build the row groups' unions and run the union core: ``q`` ``[tokens,
    heads, 576]`` and ``kv_cache`` ``[slots, 576]`` native FP8, ``out``
    ``[tokens, heads, 512]``, ``lse`` ``[tokens, heads]`` or None."""
    tokens, heads = q.shape[0], q.shape[1]
    rows, block_h = union_rows(heads)
    topk = topk_slots.shape[1]
    num_slots = kv_cache.shape[0]
    # The union build packs a slot and four membership bits into a positive
    # int32 word.
    if num_slots > 2**27:
        raise ValueError(
            f"the union DSA prefill packs slots below 2**27 into int32, got {num_slots}"
        )
    # Query, selection, union, output and LSE offsets stay 32-bit: they
    # scale with the rows and heads of one launch, far below 2**31 bytes at
    # any supported size; fail loudly rather than wrap. The KV gather scales
    # with the pool and follows its byte span (see _gather_kv_tile).
    union_bytes = triton.cdiv(tokens, rows) * union_capacity(rows, topk) * 4
    for name, size in (
        ("q", q.numel() * q.element_size()),
        ("topk_slots", topk_slots.numel() * topk_slots.element_size()),
        ("union", union_bytes),
        ("output", out.numel() * out.element_size()),
        ("lse", 0 if lse is None else lse.numel() * lse.element_size()),
    ):
        if size >= 2**31:
            raise ValueError(f"DSA {name} spans {size} bytes; its offsets are 32-bit")
    if tokens == 0:
        return
    union_entries, union_lens = build_union_selection(topk_slots, topk_lens, rows=rows)
    kv_bytes = kv_cache.numel() * kv_cache.element_size()
    kv_int64 = kv_bytes >= 2**32
    # The descriptor reads its record count as unsigned 32 bits; pass them as
    # an int32 argument.
    kv_bytes = 0 if kv_int64 else kv_bytes - (2**32 if kv_bytes >= 2**31 else 0)
    grid = (union_entries.shape[0], triton.cdiv(heads, block_h))
    gluon_dsa_prefill_union_gfx950[grid](
        q,
        kv_cache,
        union_entries,
        union_lens,
        out,
        out if lse is None else lse,
        q.stride(0),
        q.stride(1),
        kv_cache.stride(0),
        out.stride(0),
        out.stride(1),
        0 if lse is None else lse.stride(0),
        0 if lse is None else lse.stride(1),
        float(softmax_scale) * _LOG2E,
        tokens,
        heads,
        kv_bytes,
        TOPK=topk,
        UNION_CAP=union_entries.shape[1],
        ROWS=rows,
        BLOCK_H=block_h,
        TILE_K=_TILE_K,
        D_V=_D_V,
        D_ROPE=_D_ROPE,
        NATIVE_E5M2=q.dtype == torch.float8_e5m2,
        STORE_LSE=lse is not None,
        KV_INT64=kv_int64,
        NUM_XCDS=_GFX950_XCDS,
        **_KERNEL_LAUNCH,
    )


def launch_gluon_dsa_prefill_union_gfx950(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    sparse_kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    page_size: int,
    *,
    q_len_per_req: int,
    logit_cap: float,
    k_scale: float,
    return_lse: bool,
    out: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA prefill over selected global KV slots, ``dsa_prefill``'s
    contract for native FP8 (query and latent cache of one FP8 dtype) with
    512 latent and 64 RoPE dims.

    Args:
        q: ``[tokens, heads, 576]`` or ``[batch, q_len, heads, 576]`` FP8
            absorbed queries; consecutive tokens share programs.
        kv_cache: Dense FP8 latent cache, flat ``[slots, 576]`` or paged.
        sparse_kv_cache: Must be None (no packed sparse cache).
        topk_slots: ``[tokens, topk]`` int32 global slots, -1 where empty;
            a row's live slots (its first ``topk_lens`` columns, not -1)
            must be distinct, as a top-k's are.
        topk_lens: ``[tokens]`` int32 live columns per row.
        max_seqlen_k: Unused (the core reads every row's live columns).
        qk_nope_head_dim: The model's non-RoPE head dim (validated only).
        kv_lora_rank: Must be 512.
        qk_rope_head_dim: Must be 64.
        softmax_scale: Logit scale, multiplied by ``k_scale``.
        page_size: Must be 64 (validated only).
        q_len_per_req: Unused (rows are independent tokens).
        logit_cap: Must be 0.
        k_scale: KV scale folded into ``softmax_scale``.
        return_lse: Also return the natural-log LSE of the scaled scores
            ``[tokens, heads]`` (FP32, -inf for a row without live keys).
        out: Optional output; written when it is a contiguous BF16 buffer of
            ``tokens * heads * 512`` elements apart from the inputs, else
            filled by a copy.

    Returns:
        ``[tokens, heads, 512]`` BF16 (or ``out``), and the LSE with
        ``return_lse``. A row without live keys gets zeros.
    """
    del max_seqlen_k, q_len_per_req
    if logit_cap != 0.0:
        raise ValueError("the union DSA prefill does not support logit_cap")
    if sparse_kv_cache is not None or kv_cache is None:
        raise ValueError("the union DSA prefill takes a dense latent cache")
    _check_inputs(
        q,
        topk_slots,
        topk_lens,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        page_size=page_size,
    )
    if q.dtype not in _FP8_DTYPES or kv_cache.dtype != q.dtype:
        raise ValueError(
            f"the union DSA prefill takes native FP8 query and cache, got "
            f"{q.dtype} and {kv_cache.dtype}"
        )
    if int(kv_lora_rank) != _D_V or int(qk_rope_head_dim) != _D_ROPE:
        raise ValueError(
            f"the union DSA prefill takes {_D_V} latent and {_D_ROPE} RoPE dims"
        )
    q = _flatten_query(q).contiguous()
    kv = _flatten_dense_kv_cache(kv_cache).contiguous()
    topk_slots = topk_slots.contiguous()
    topk_lens = topk_lens.contiguous()
    tokens, heads = q.shape[0], q.shape[1]
    result = None
    if (
        out is not None
        and out.is_contiguous()
        and out.device == q.device
        and out.dtype == torch.bfloat16
        and out.numel() == tokens * heads * _D_V
        and not _shares_storage(out, q, kv, topk_slots, topk_lens)
    ):
        result = out.view(tokens, heads, _D_V)
    if result is None:
        result = torch.empty(
            (tokens, heads, _D_V), dtype=torch.bfloat16, device=q.device
        )
    lse = (
        torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    _launch_union(
        q,
        kv,
        topk_slots,
        topk_lens,
        softmax_scale=float(softmax_scale) * float(k_scale),
        out=result,
        lse=lse,
    )
    if out is not None:
        if result.data_ptr() != out.data_ptr():
            out.copy_(result.reshape_as(out))
        result = out
    return (result, lse) if return_lse else result
