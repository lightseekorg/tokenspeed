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

"""The attention core of a DeepSeek V4.1 decode FFN launch.

The attention core of a DeepSeek V4.1 decode layer at the head of its
FFN launch: from the rotated query (the front launch's output) to the
attention output, as TokenSpeed's gfx950 decode path computes it
(``gluon_dsv41_selected_attention_gfx950`` and its reduce, with the inverse
RoPE), split over 64-key tiles (one task each), as the regular kernel splits a
row at small batches.

* att, ``rows x tiles`` tasks: one 64-key tile of a row's keys (the SWA
  window's tiles, then the top-k global rows' tiles), every head of the
  rank, 16 heads at a time: the tile's softmax from an empty state (its max,
  sum and unnormalized ``P V``). Stores them as words under one flag a task
  (``atp``, ``atf``).
* atc, ``rows x heads / 16 x 8`` tasks: 16 heads and 64 dims of a row: the
  tiles' states merged with the sink, normalized, rounded to BF16 and, in
  dims 448.., rotated back (the inverse RoPE). Stores the BF16 output as
  words under one flag a task (``xo``, ``xof``), wo_a's input.

The tiles' partial softmax states merge as the regular reduce merges its
splits. The output matches the regular one within the selected attention
test's tolerance (the regular kernel stores BF16 split partials, and the
splits and the sums' order differ).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41 import selected
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HEAD_DIM = gl.constexpr(512)
ROPE_DIM = gl.constexpr(64)
TILE = gl.constexpr(64)  # keys of an att task
BLOCK_H = gl.constexpr(16)  # heads of an MFMA tile
DIM_BLOCK = gl.constexpr(64)  # dims of an atc task
DIM_BLOCKS = gl.constexpr(8)  # HEAD_DIM / DIM_BLOCK
# Key tiles a row at most: the 128-row window and the 512 top-k rows.
MAX_TILES = 10


def local_heads(world: int) -> int:
    return 64 // world


def tiles(swa_width: int, global_width: int) -> int:
    """att tasks a row: the SWA window's 128-key tiles, then the global rows'."""
    return triton.cdiv(swa_width, int(TILE)) + triton.cdiv(global_width, int(TILE))


def unit_words(world: int) -> int:
    """Return the words of one att task's state.

    Words of one att task's state: FP32 ``P V`` [heads, 512], then (max,
    sum) a head.
    """
    heads = local_heads(world)
    return heads * int(HEAD_DIM) + 2 * heads


def regions(world: int, nt: int) -> tuple[tuple[str, int], ...]:
    heads = local_heads(world)
    return (
        ("atp", nt * unit_words(world) // 2),  # words: the tiles' states
        ("atf", nt),  # a flag a tile
        ("xo", heads * int(HEAD_DIM) // 2),  # words: BF16 [heads, 512]
        ("xof", heads // int(BLOCK_H) * int(DIM_BLOCKS)),  # a flag an atc task
    )


def stages(bases: dict[str, int], rows: int, world: int, nt: int) -> tuple[Stage, ...]:
    att, atc = placement(bases, ("att", "atc"))
    heads = local_heads(world)
    return (
        Stage("att", rows * nt, att, writes=("atp", "atf")),
        Stage(
            "atc",
            rows * heads // int(BLOCK_H) * int(DIM_BLOCKS),
            atc,
            reads=("atp", "atf"),
            writes=("xo", "xof"),
        ),
    )


@aggregate
class CoreOps:
    q: gl.tensor  # BF16 [R, heads, 512] the rotated query
    swa: gl.tensor  # uint8 [pages, 64, 528] the layer's SWA cache
    swa_page_stride: gl.tensor | gl.constexpr
    swa_capacity: gl.tensor | gl.constexpr  # SWA rows (pages x 64)
    swa_slots: gl.tensor  # int32 [R, SWA_W] the window's slots
    swa_lens: gl.tensor  # int32 [R]
    glb: gl.tensor  # uint8 [pages, 64, 288] the source layer's global cache
    glb_page_stride: gl.tensor | gl.constexpr
    glb_capacity: gl.tensor | gl.constexpr
    glb_slots: gl.tensor  # int32 [R, GLB_W] the top-k rows' slots
    glb_lens: gl.tensor  # int32 [R]
    sink: gl.tensor  # FP32 [heads]
    positions: gl.tensor  # int [R]
    rope: gl.tensor  # FP32 [positions, 64] the inverse RoPE table
    SWA_W: gl.constexpr
    GLB_W: gl.constexpr
    SCALE: gl.constexpr  # the softmax scale


@gluon.constexpr_function
def _mfma(num_warps):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, num_warps],
    )


@gluon.jit
def _tile_slots(slots, slot_row, tile_idx, length, width, capacity, TILE_K, LAYOUT):
    """Return (clamped slot, valid) for one tile of a query row's selections."""
    positions = tile_idx * TILE_K + gl.arange(0, TILE_K, layout=LAYOUT)
    in_range = (positions < length) & (positions < width)
    slot = gl.amd.cdna4.buffer_load(
        slots + slot_row, positions, mask=in_range, other=-1
    )
    valid = in_range & (slot >= 0) & (slot < capacity)
    return gl.where(valid, slot, 0), valid


@gluon.jit
def _load_swa_rows(cache, slot, valid, page_stride, RAW_LAYOUT: gl.constexpr):
    """Load SWA rows: E4M3 bytes [TILE_K, 32, 16] and E8M0 scales [TILE_K, 32].

    A lane owns 16 contiguous value bytes of a row (one dwordx4). Chunk ``c``
    covers dims ``16c..16c+15``, whose E8M0 scale is byte ``c // 2``. Invalid
    rows (clamped to slot 0) load zero values.
    """
    scale_layout: gl.constexpr = gl.SliceLayout(2, RAW_LAYOUT)
    page_base = (slot // 64).to(tl.int64) * page_stride
    row = slot % 64
    chunks = gl.arange(0, 32, layout=gl.SliceLayout(0, scale_layout))
    lanes = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, RAW_LAYOUT)))
    value_offsets = (
        (page_base + row * 512)[:, None, None]
        + (chunks * 16)[None, :, None]
        + lanes[None, None, :]
    )
    scale_offsets = (page_base + 64 * 512 + row * 16)[:, None] + (chunks // 2)[None, :]
    values = gl.load(cache + value_offsets, mask=valid[:, None, None], other=0)
    return values, gl.load(cache + scale_offsets)


@gluon.jit
def _dequant_swa_rows(values, scales):
    """E4M3 times E8M0 scale into BF16 [TILE_K, 512]."""
    scales, values = gl.broadcast(scales[:, :, None], values)
    kv = gl.amd.cdna4.scaled_upcast(
        values.to(gl.float8e4nv, bitcast=True), scales, gl.bfloat16
    )
    return kv.reshape([kv.shape[0], 512])


@gluon.jit
def _load_global_rows(cache, slot, valid, page_stride, RAW_LAYOUT: gl.constexpr):
    """Load global rows: E2M1 words [TILE_K, 16, 2, 2], E4M3 scales [TILE_K, 16, 2].

    A lane owns 16 contiguous packed bytes (32 dims) of a row: chunk ``c``,
    scale group ``g`` of 16 dims (scale byte ``2c + g``), and word ``w``.
    Invalid rows (clamped to slot 0) get zero words and zero scales.
    """
    scale_layout: gl.constexpr = gl.SliceLayout(3, RAW_LAYOUT)
    chunk_layout: gl.constexpr = gl.SliceLayout(0, scale_layout)
    page_base = (slot // 64).to(tl.int64) * page_stride
    row = slot % 64
    chunks = gl.arange(0, 16, layout=gl.SliceLayout(1, chunk_layout))
    groups = gl.arange(0, 2, layout=gl.SliceLayout(0, chunk_layout))
    scale_idx = chunks[:, None] * 2 + groups[None, :]
    words = gl.arange(
        0,
        2,
        layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, RAW_LAYOUT))),
    )
    word_offsets = (
        ((page_base + row * 256) // 4)[:, None, None, None]
        + (scale_idx * 2)[None, :, :, None]
        + words[None, None, None, :]
    )
    scale_offsets = (page_base + 64 * 256 + row * 32)[:, None, None] + scale_idx[
        None, :, :
    ]
    keep = gl.where(valid, -1, 0)
    values = gl.load(cache.to(gl.pointer_type(gl.int32)) + word_offsets)
    scales = gl.load(cache + scale_offsets).to(gl.int32)
    return values & keep[:, None, None, None], (scales & keep[:, None, None]).to(
        gl.uint8
    )


@gluon.jit
def _e2m1_pair_scaled(pair, scale):
    """Scale one byte's two E2M1 values (FP32 pair in an int64) into BF16."""
    low = (pair & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True) * scale
    high = (pair >> 32).to(gl.int32).to(gl.float32, bitcast=True) * scale
    return low.to(gl.bfloat16), high.to(gl.bfloat16)


@gluon.jit
def _dequant_global_rows(values, scales):
    """E2M1 (even dim in the low nibble) times E4M3 into BF16 [TILE_K, 512].

    Both factors convert exactly to FP32, so their product is exact before the
    single BF16 rounding.
    """
    scale = scales.to(tl.float8e4nv, bitcast=True).to(gl.float32)
    values, scale = gl.broadcast(values, scale[:, :, :, None])
    # Each v_cvt_scalef32_pk_f32_fp4 turns one byte (op_sel picks it from the
    # word) into an FP32 pair, returned as an int64, at unit scale. Inline asm
    # because Gluon has no FP4 dtype and its scaled upcast yields only
    # BF16/FP16, which would need unpacking to FP32 for the E4M3 multiply.
    byte0, byte1, byte2, byte3 = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $4, 1.0\n"
        "v_cvt_scalef32_pk_f32_fp4 $1, $4, 1.0 op_sel:[1,0,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $2, $4, 1.0 op_sel:[0,1,0]\n"
        "v_cvt_scalef32_pk_f32_fp4 $3, $4, 1.0 op_sel:[1,1,0]",
        "=&v,=&v,=&v,=&v,v",
        [values],
        dtype=(gl.int64, gl.int64, gl.int64, gl.int64),
        is_pure=True,
        pack=1,
    )
    low0, high0 = _e2m1_pair_scaled(byte0, scale)
    low1, high1 = _e2m1_pair_scaled(byte1, scale)
    low2, high2 = _e2m1_pair_scaled(byte2, scale)
    low3, high3 = _e2m1_pair_scaled(byte3, scale)
    low = gl.join(gl.join(low0, low2), gl.join(low1, low3))
    high = gl.join(gl.join(high0, high2), gl.join(high1, high3))
    kv = gl.join(low, high)
    return kv.reshape([kv.shape[0], 512])


@gluon.jit
def _swa_tile(ops, row, tile, kv_shared, RAW: gl.constexpr, SCORE: gl.constexpr):
    """Load a tile of a row's SWA window into LDS.

    Tile ``tile`` of row ``row``'s SWA window, dequantized into
    ``kv_shared``; returns the keys' validity in the score layout.
    """
    length = gl.minimum(gl.maximum(gl.load(ops.swa_lens + row), 0), ops.SWA_W)
    slot_row = row.to(tl.int64) * ops.SWA_W
    rows_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, RAW))
    slot, valid = _tile_slots(
        ops.swa_slots,
        slot_row,
        tile,
        length,
        ops.SWA_W,
        ops.swa_capacity,
        TILE,
        rows_layout,
    )
    _, score_valid = _tile_slots(
        ops.swa_slots,
        slot_row,
        tile,
        length,
        ops.SWA_W,
        ops.swa_capacity,
        TILE,
        SCORE,
    )
    values, scales = _load_swa_rows(ops.swa, slot, valid, ops.swa_page_stride, RAW)
    kv_shared.store(_dequant_swa_rows(values, scales))
    return score_valid


@gluon.jit
def _glb_tile(ops, row, tile, kv_shared, RAW: gl.constexpr, SCORE: gl.constexpr):
    """Load a tile of a row's top-k global rows into LDS.

    Tile ``tile`` of row ``row``'s top-k global rows, dequantized into
    ``kv_shared``; returns the keys' validity in the score layout.
    """
    length = gl.minimum(gl.maximum(gl.load(ops.glb_lens + row), 0), ops.GLB_W)
    slot_row = row.to(tl.int64) * ops.GLB_W
    rows_layout: gl.constexpr = gl.SliceLayout(
        1, gl.SliceLayout(2, gl.SliceLayout(3, RAW))
    )
    slot, valid = _tile_slots(
        ops.glb_slots,
        slot_row,
        tile,
        length,
        ops.GLB_W,
        ops.glb_capacity,
        TILE,
        rows_layout,
    )
    _, score_valid = _tile_slots(
        ops.glb_slots,
        slot_row,
        tile,
        length,
        ops.GLB_W,
        ops.glb_capacity,
        TILE,
        SCORE,
    )
    values, scales = _load_global_rows(ops.glb, slot, valid, ops.glb_page_stride, RAW)
    kv_shared.store(_dequant_global_rows(values, scales))
    return score_valid


@gluon.jit
def att_stage(mb, task, ops, STAGE: gl.constexpr):
    """Task ``task`` of att: tile ``task % tiles`` of row ``task // tiles``."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    NT: gl.constexpr = schedule.stage_tasks(mb.plan, "att") // R
    ST: gl.constexpr = (ops.SWA_W + TILE - 1) // TILE
    HEADS: gl.constexpr = 64 // schedule.world(mb.plan)
    UW: gl.constexpr = HEADS * HEAD_DIM + 2 * HEADS
    row = task // NT
    tile = task % NT
    mfma: gl.constexpr = _mfma(NW)
    q_dot: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    k_dot: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    score_rows: gl.constexpr = gl.SliceLayout(0, mfma)
    head_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    swa_raw: gl.constexpr = gl.BlockedLayout(
        [1, 1, 16], [2, 32, 1], [NW, 1, 1], [2, 1, 0]
    )
    glb_raw: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2, 2], [4, 16, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [TILE, HEAD_DIM], [1, 0]
    )
    kv_shared = gl.allocate_shared_memory(
        gl.bfloat16, [TILE, HEAD_DIM], layout=shared_layout
    )
    # The query does not depend on the keys: its loads go first.
    qd = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, q_dot))
    qs = ()
    for hb in gl.static_range(HEADS // BLOCK_H):
        qh = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(1, q_dot))
        qs = qs + (
            gl.load(
                ops.q
                + row.to(tl.int64) * (HEADS * HEAD_DIM)
                + (qh * HEAD_DIM)[:, None]
                + qd[None, :]
            ),
        )
    if ops.GLB_W == 0:
        # A window-only layer: every tile is the window's.
        valid = _swa_tile(ops, row, tile, kv_shared, swa_raw, score_rows)
    elif tile < ST:
        valid = _swa_tile(ops, row, tile, kv_shared, swa_raw, score_rows)
    else:
        valid = _glb_tile(ops, row, tile - ST, kv_shared, glb_raw, score_rows)
    v_dot = kv_shared.load(k_dot)
    k_tile = kv_shared.permute([1, 0]).load(k_dot)
    out_layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [NW, 1], [1, 0])
    oh = gl.arange(0, BLOCK_H, gl.SliceLayout(1, out_layout))
    od = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, out_layout))
    base = 2 * mb.row_offset(row) + tile * UW
    for hb in gl.static_range(HEADS // BLOCK_H):
        scores = cdna4.mfma(qs[hb], k_tile, gl.zeros([BLOCK_H, TILE], gl.float32, mfma))
        scores = gl.where(valid[None, :], scores * ops.SCALE, -float("inf"))
        m = gl.max(scores, axis=1)
        safe = gl.where(m > -float("inf"), m, 0.0)
        p = gl.exp(scores - safe[:, None])
        total = gl.sum(p, axis=1)
        p_dot = gl.convert_layout(p.to(gl.bfloat16), q_dot)
        acc = cdna4.mfma(p_dot, v_dot, gl.zeros([BLOCK_H, HEAD_DIM], gl.float32, mfma))
        acc = gl.convert_layout(acc, out_layout)
        mb.store_words(
            "atp",
            base + ((hb * BLOCK_H + oh) * HEAD_DIM)[:, None] + od[None, :],
            acc,
        )
        sh = hb * BLOCK_H + gl.arange(0, BLOCK_H, head_layout)
        stat = base + HEADS * HEAD_DIM + 2 * sh
        mb.store_words("atp", stat, m)
        mb.store_words("atp", stat + 1, total)
    mb.raise_flag("atf", mb.row_offset(row) + tile)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def atc_stage(mb, task, ops, STAGE: gl.constexpr):
    """Run task ``task`` of atc.

    Task ``task`` of atc: dims ``64 (task % 8) ..`` of heads ``16 (task
    // 8 % (heads / 16)) ..`` of row ``task // (heads / 2)``.
    """
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    NT: gl.constexpr = schedule.stage_tasks(mb.plan, "att") // R
    NTP: gl.constexpr = 8 if NT <= 8 else 16
    HEADS: gl.constexpr = 64 // schedule.world(mb.plan)
    HB: gl.constexpr = HEADS // BLOCK_H
    UW: gl.constexpr = HEADS * HEAD_DIM + 2 * HEADS
    row = task // (HB * DIM_BLOCKS)
    hb = task // DIM_BLOCKS % HB
    db = task % DIM_BLOCKS
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    flags = gl.minimum(gl.arange(0, 64 * NW, lanes), NT - 1)
    mb.poll_flags("atf", mb.row_offset(row) + flags)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 4, 16], [2, NW // 2, 1], [2, 1, 0]
    )
    stat_layout: gl.constexpr = gl.SliceLayout(2, layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, layout)
    splits = gl.arange(0, NTP, gl.SliceLayout(1, stat_layout))
    heads = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, stat_layout))
    smask = (splits < NT)[:, None] & (heads < HEADS)[None, :]
    base = 2 * mb.row_offset(row)
    stat = base + splits[:, None] * UW + HEADS * HEAD_DIM + 2 * heads[None, :]
    words = mb._words("atp")
    smax = cdna4.buffer_load(
        words.to(gl.pointer_type(gl.float32), bitcast=True),
        stat,
        mask=smask,
        other=-float("inf"),
        cache=".cv",
    )
    ssum = cdna4.buffer_load(
        words.to(gl.pointer_type(gl.float32), bitcast=True),
        stat + 1,
        mask=smask,
        other=0.0,
        cache=".cv",
    )
    sink = gl.load(ops.sink + heads)
    frame = gl.maximum(gl.max(smax, axis=0), sink)
    frame = gl.where(frame > -float("inf"), frame, 0.0)
    weight = gl.exp(smax - frame[None, :])
    total = gl.exp(sink - frame) + gl.sum(ssum * weight, axis=0)
    dims3 = db * DIM_BLOCK + gl.arange(
        0, DIM_BLOCK, gl.SliceLayout(0, gl.SliceLayout(1, layout))
    )
    values = cdna4.buffer_load(
        words.to(gl.pointer_type(gl.float32), bitcast=True),
        (base + splits[:, None] * UW + heads[None, :] * HEAD_DIM)[:, :, None]
        + dims3[None, None, :],
        mask=smask[:, :, None] & (dims3 < HEAD_DIM)[None, None, :],
        other=0.0,
        cache=".cv",
    )
    merged = gl.sum(values * weight[:, :, None], axis=0)
    scale = gl.convert_layout(
        gl.where(total > 0.0, 1.0 / total, 0.0), gl.SliceLayout(1, out_layout)
    )
    result = (merged * scale[:, None]).to(gl.bfloat16)
    out_heads = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(1, out_layout))
    dims = db * DIM_BLOCK + gl.arange(0, DIM_BLOCK, gl.SliceLayout(0, out_layout))
    if db == DIM_BLOCKS - 1:
        rope_row = (
            ops.rope
            + gl.maximum(gl.load(ops.positions + row), 0).to(tl.int64) * ROPE_DIM
        )
        cosine, sine = selected._rope_tables(rope_row, dims, ROPE_DIM)
        result = selected._inverse_rope(
            result, dims, out_heads, cosine, sine, db * DIM_BLOCK, ROPE_DIM
        )
    xo = mb._words("xo").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    cdna4.buffer_store(
        result,
        xo,
        4 * mb.row_offset(row) + (out_heads * HEAD_DIM)[:, None] + dims[None, :],
        cache=".wt",
    )
    mb.raise_flag("xof", mb.row_offset(row) + hb * DIM_BLOCKS + db)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def wait_output(mb, R: gl.constexpr, HEADS: gl.constexpr):
    """Wait until every atc task of every row has published (wo_a's input)."""
    NW: gl.constexpr = gl.num_warps()
    PER: gl.constexpr = HEADS // BLOCK_H * DIM_BLOCKS
    RP: gl.constexpr = triton.next_power_of_2(R)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [64 // PER, PER], [NW, 1], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, layout))
    j = gl.arange(0, PER, gl.SliceLayout(0, layout))
    mb.poll_flags("xof", mb.row_offset(r)[:, None] + j[None, :])
    gl.barrier()
