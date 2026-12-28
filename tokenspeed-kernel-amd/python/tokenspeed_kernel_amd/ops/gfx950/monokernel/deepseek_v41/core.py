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
  (``atp``, ``atf``). Past one round of tasks (:func:`paired`) a task runs
  two tiles, the second's state folded into the first's.
* atc, ``rows x heads / 16 x 8`` tasks (``x 4`` paired): 16 heads and 64
  dims (128 paired) of a row: the tiles' states merged with the sink,
  normalized, rounded to BF16 and, in dims 448.., rotated back (the inverse
  RoPE). Stores the BF16 output as
  words (``xo``) and, as the reference rounds the output before wo_a, its
  group-32 E4M3 codes and UE8M0 exponents (``xo8``, wo_a's input), under
  one flag a task (``xof``).

The tiles' partial softmax states merge as the regular reduce merges its
splits. The output matches the regular one within the selected attention
test's tolerance (the regular kernel stores BF16 split partials, and the
splits and the sums' order differ).
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, tl, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.deepseek_v41 import index, moe_input
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage, placement

cdna4 = gl.amd.cdna4

HEAD_DIM = gl.constexpr(512)
ROPE_DIM = gl.constexpr(64)
TILE = gl.constexpr(64)  # keys of an att task
BLOCK_H = gl.constexpr(16)  # heads of an MFMA tile
DIM_BLOCK = gl.constexpr(64)  # dims of an atc task
DIM_BLOCKS = gl.constexpr(8)  # HEAD_DIM / DIM_BLOCK
# Pairs of a wo_a group (8 heads) in ``xo8p``: code words, then exponents.
XO8P_GROUP = gl.constexpr(8 * 512 // 4 + 8 * 512 // 32)
# Key tiles a row at most: the 128-row window and the 512 top-k rows.
MAX_TILES = 10
# Rows of att's zero-sentinel states (att_zs).
ZS_ROWS = gl.constexpr(8)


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


def xo8_bytes(world: int) -> int:
    """Bytes of a row's ``xo8``: the codes, then an exponent a 32-group."""
    width = local_heads(world) * int(HEAD_DIM)
    return width + width // 32


def regions(world: int, nt: int) -> tuple[tuple[str, int], ...]:
    heads = local_heads(world)
    return (
        ("atp", nt * unit_words(world) // 2),  # words: the tiles' states
        ("atf", nt),  # a flag a tile
        ("xo", heads * int(HEAD_DIM) // 2),  # words: BF16 [heads, 512]
        # E4M3 [heads, 512], then a UE8M0 byte a 32-group [heads, 16]
        ("xo8", xo8_bytes(world) // 8),
        ("xof", heads // int(BLOCK_H) * int(DIM_BLOCKS)),  # a flag an atc task
        # Up to 8 rows ``xo8`` as tagged pairs, a wo_a group (8 heads) after
        # another: its code words, then an exponent a word (wo_a polls them).
        ("xo8p", heads // 8 * int(XO8P_GROUP)),
    )


@gluon.constexpr_function
def zs_tile_words(world):
    """Words of one att task's zero-sentinel state (:func:`att_zs`): its
    ``P V`` as BF16 pairs [heads, 256], then for each atc dim block its own
    copy of (max, sum) a head."""
    heads = 64 // world
    return heads * int(HEAD_DIM) // 2 + int(DIM_BLOCKS) * 2 * heads


def fixed(world: int) -> tuple[tuple[str, int], ...]:
    """The fixed regions of the zero-sentinel hand-offs (:func:`att_zs`):
    att's states, ``ZS_ROWS`` rows of ``MAX_TILES`` tiles, and the rotated
    query of ``ZS_ROWS`` rows (BF16 pairs)."""
    return (
        ("atz", int(ZS_ROWS) * MAX_TILES * zs_tile_words(world) // 2),
        ("qz", int(ZS_ROWS) * local_heads(world) * int(HEAD_DIM) // 4),
        ("xoz", int(ZS_ROWS) * xo_zs_row(world) // 2),
    )


@gluon.constexpr_function
def xo_zs_row(world):
    """Words of a row in ``xoz``: ``xo8p``'s layout, a wo_a group (8 heads)
    after another, as zero-sentinel words."""
    return 64 // world // 8 * int(XO8P_GROUP)


@gluon.constexpr_function
def xo_zs(plan):
    """Whether atc stores wo_a's input as zero-sentinel words (``xoz``,
    zeroed by wob) rather than tagged pairs (``xo8p``)."""
    p = plan.plan
    return p.has_stage("atc") and "xoz" in p.stage("atc").writes


@gluon.constexpr_function
def _qw_cleared(plan):
    """Whether att zeroes wqb's zero-sentinel input (``qwz``)."""
    p = plan.plan
    return p.has_stage("att") and "qwz" in p.stage("att").clears


@gluon.constexpr_function
def _qw_row_words(plan):
    """Words of a row in ``qwz`` (``ZS_ROWS`` rows, ``front.zs_fixed``)."""
    return dict(plan.plan.fixed)["qwz"] * 2 // int(ZS_ROWS)


@gluon.constexpr_function
def _q_zs(plan):
    """Whether att polls the rotated query as zero-sentinel words (``qz``,
    zeroed by atc) rather than tagged pairs (``qp``)."""
    p = plan.plan
    return p.has_stage("att") and "qz" in p.stage("att").reads


@gluon.constexpr_function
def zs_groups(nt):
    """att's tiles as atc polls their zero-sentinel states: a power of two,
    then the rest (a power of two or none), each split over two wave rows as
    atc's merge splits its tiles; None when they do not split so."""
    first = 1 << (nt.bit_length() - 1)
    rest = nt - first
    if first < 2 or (rest and (rest < 2 or rest & (rest - 1))):
        return None
    return first, rest


@gluon.constexpr_function
def att_zs(plan):
    """Whether att stores its tiles' states as zero-sentinel words in
    ``atz`` (each its own flag: no store wait, no barrier, no flag) and atc
    polls them with its data (``layer.layer_plan``'s knob)."""
    p = plan.plan
    return p.has_stage("att") and "atz" in p.stage("att").writes


def paired(rows: int, nt: int) -> bool:
    """Whether an att task runs two key tiles and an atc task 128 dims: when
    a tile a task would take more than one round of 256 tasks."""
    return rows * nt > 256 and nt % 2 == 0


@gluon.constexpr_function
def bf16_parts(plan):
    """Whether att stores its tiles' ``P V`` as BF16 (atc reads half the
    bytes; the regular kernel's split partials are BF16 too): with the plain
    front's spread wq_b (``front.wqb_spread``, up to 8 rows), else FP32."""
    p = plan.plan
    if not p.has_stage("wqb"):
        return False
    return p.stage("wqb").tasks * 16 == 64 // p.dims.world * 512


def stages(bases: dict[str, int], rows: int, world: int, nt: int) -> tuple[Stage, ...]:
    att, atc = placement(bases, ("att", "atc"))
    heads = local_heads(world)
    pair = paired(rows, nt)
    return (
        Stage("att", rows * (nt // 2 if pair else nt), att, writes=("atp", "atf")),
        Stage(
            "atc",
            rows * heads // int(BLOCK_H) * (4 if pair else int(DIM_BLOCKS)),
            atc,
            reads=("atp", "atf"),
            writes=("xo", "xo8", "xof", "xo8p"),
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
def _tile_slots(
    slots,
    slot_row,
    tile_idx,
    length,
    width,
    capacity,
    TILE_K,
    LAYOUT,
    CACHE: gl.constexpr = "",
):
    """Return (clamped slot, valid) for one tile of a query row's selections.

    With ``CACHE`` (``.cv``) the slots load past the caches: a producer in
    the same launch wrote them through.
    """
    positions = tile_idx * TILE_K + gl.arange(0, TILE_K, layout=LAYOUT)
    in_range = (positions < length) & (positions < width)
    if CACHE == "":
        slot = gl.amd.cdna4.buffer_load(
            slots + slot_row, positions, mask=in_range, other=-1
        )
    else:
        slot = gl.amd.cdna4.buffer_load(
            slots + slot_row, positions, mask=in_range, other=-1, cache=CACHE
        )
    valid = in_range & (slot >= 0) & (slot < capacity)
    return gl.where(valid, slot, 0), valid


@gluon.jit
def _lane_slots(
    slots, slot_row, tile_idx, length, width, capacity, CACHE: gl.constexpr = ""
):
    """A tile's slots for :func:`_page_span`.

    The tile's (clamped slot, valid) as :func:`_tile_slots` returns them,
    in the lane layout (every wave holds them whole); rows loaded through
    the caches (int64 offsets) leave them unread.
    """
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    return _tile_slots(
        slots, slot_row, tile_idx, length, width, capacity, TILE, lanes, CACHE
    )


@gluon.jit
def _page_span(lane_slot, lane_valid, page_stride):
    """Return the int64 byte bases of a tile's lowest and highest pages.

    From the tile's slots in a layout every wave holds whole (its
    reductions stay in the wave); both wave uniform. A buffer load reaches
    2 GiB past its base, and a cache field spans the whole arena (a page
    can sit past it).
    """
    lane_base = (lane_slot // 64).to(tl.int64) * page_stride
    hi = gl.max(gl.where(lane_valid, lane_base, 0), axis=0)
    lo = gl.min(gl.where(lane_valid, lane_base, hi), axis=0)
    return (
        gl.multiple_of(index.uniform64(lo), 16),
        gl.multiple_of(index.uniform64(hi), 16),
    )


@gluon.jit
def _swa_round(cache, lo, page_base, row, near, chunks, lanes, CACHE: gl.constexpr):
    """Load the SWA rows of ``near`` (within 2 GiB past base ``lo``; others 0)."""
    at = gl.multiple_of((page_base - lo).to(gl.int32), 16)
    value_offsets = (
        (at + row * 512)[:, None, None]
        + (chunks * 16)[None, :, None]
        + lanes[None, None, :]
    )
    scale_offsets = (at + 64 * 512 + row * 16)[:, None] + (chunks // 2)[None, :]
    values = gl.amd.cdna4.buffer_load(
        cache + lo, value_offsets, mask=near[:, None, None], other=0, cache=CACHE
    )
    scales = gl.amd.cdna4.buffer_load(
        cache + lo, scale_offsets, mask=near[:, None], other=0, cache=CACHE
    )
    return values, scales


@gluon.jit
def _load_swa_rows(
    cache,
    slot,
    valid,
    page_stride,
    RAW_LAYOUT: gl.constexpr,
    CACHE: gl.constexpr = "",
    lane_slot=None,
    lane_valid=None,
):
    """Load SWA rows: E4M3 bytes [TILE_K, 32, 16] and E8M0 scales [TILE_K, 32].

    A lane owns 16 contiguous value bytes of a row (one dwordx4). Chunk ``c``
    covers dims ``16c..16c+15``, whose E8M0 scale is byte ``c // 2``. Invalid
    rows (clamped to slot 0) load zero values. With ``CACHE`` (``.cv``: rows
    written in the same launch) they are vector buffer loads past the caches
    (a ``.cv`` pointer load is volatile, one element at a time) from a page's
    base, the tile's lowest then (a tile's 64 positions span at most two
    pages) its highest (:func:`_page_span`; ``lane_slot`` and ``lane_valid``:
    the tile's slots in the lane layout).
    """
    scale_layout: gl.constexpr = gl.SliceLayout(2, RAW_LAYOUT)
    page_base = (slot // 64).to(tl.int64) * page_stride
    row = slot % 64
    chunks = gl.arange(0, 32, layout=gl.SliceLayout(0, scale_layout))
    lanes = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, RAW_LAYOUT)))
    if CACHE == "":
        value_offsets = (
            (page_base + row * 512)[:, None, None]
            + (chunks * 16)[None, :, None]
            + lanes[None, None, :]
        )
        scale_offsets = (page_base + 64 * 512 + row * 16)[:, None] + (chunks // 2)[
            None, :
        ]
        values = gl.load(cache + value_offsets, mask=valid[:, None, None], other=0)
        return values, gl.load(cache + scale_offsets)
    lo, hi = _page_span(lane_slot, lane_valid, page_stride)
    near = page_base - lo <= 2**30
    # Both page rounds issue unconditionally (a near tile's second masked
    # off): a round past a branch on the first's data waited for it.
    values, scales = _swa_round(
        cache, lo, page_base, row, valid & near, chunks, lanes, CACHE
    )
    far, far_scales = _swa_round(
        cache, hi, page_base, row, valid & ~near, chunks, lanes, CACHE
    )
    return values | far, scales | far_scales


@gluon.jit
def _dequant_swa_rows(values, scales):
    """E4M3 times E8M0 scale into BF16 [TILE_K, 512]."""
    scales, values = gl.broadcast(scales[:, :, None], values)
    kv = gl.amd.cdna4.scaled_upcast(
        values.to(gl.float8e4nv, bitcast=True), scales, gl.bfloat16
    )
    return kv.reshape([kv.shape[0], 512])


@gluon.jit
def _load_global_rows(
    cache,
    slot,
    valid,
    page_stride,
    RAW_LAYOUT: gl.constexpr,
    CACHE: gl.constexpr = "",
    lane_slot=None,
    lane_valid=None,
    fresh=None,
    lane_fresh=None,
):
    """Load global rows: E2M1 words [TILE_K, 16, 2, 2], E4M3 scales [TILE_K, 16, 2].

    A lane owns 16 contiguous packed bytes (32 dims) of a row: chunk ``c``,
    scale group ``g`` of 16 dims (scale byte ``2c + g``), and word ``w``.
    Invalid rows (clamped to slot 0) get zero words and zero scales. With
    ``CACHE`` (``.cv``: rows written in the same launch) and ``fresh`` (the
    rows the launch wrote, among a request's newest 64: at most two pages;
    ``lane_fresh`` in the lane layout) the other rows load as without, and
    the fresh ones past the caches, vector buffer loads from their lowest
    page base then (only if far) their highest (:func:`_page_span`). With
    ``CACHE`` alone every row loads past the caches: from the tile's lowest
    page base when its pages span less than 2 GiB, else with volatile
    global loads, element by element.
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
    if CACHE == "":
        values = gl.load(cache.to(gl.pointer_type(gl.int32)) + word_offsets)
        scales = gl.load(cache + scale_offsets).to(gl.int32)
    elif fresh is not None:
        values = gl.load(cache.to(gl.pointer_type(gl.int32)) + word_offsets)
        scales = gl.load(cache + scale_offsets).to(gl.int32)
        lo, hi = _page_span(lane_slot, lane_fresh, page_stride)
        if gl.max(lane_fresh.to(gl.int32), axis=0) > 0:
            near = page_base - lo <= 2**30
            new, new_scales = _global_round(
                cache, lo, page_base, row, fresh & near, scale_idx, words, CACHE
            )
            if hi - lo > 2**30:
                far, far_scales = _global_round(
                    cache, hi, page_base, row, fresh & ~near, scale_idx, words, CACHE
                )
                new = new | far
                new_scales = new_scales | far_scales
            values = gl.where(fresh[:, None, None, None], new, values)
            scales = gl.where(fresh[:, None, None], new_scales, scales)
    else:
        lo, hi = _page_span(lane_slot, lane_valid, page_stride)
        if hi - lo <= 2**31 - 2**16:
            values, scales = _global_round(
                cache, lo, page_base, row, valid, scale_idx, words, CACHE
            )
        else:
            values = gl.load(
                cache.to(gl.pointer_type(gl.int32)) + word_offsets, volatile=True
            )
            scales = gl.load(cache + scale_offsets, volatile=True).to(gl.int32)
    return values & keep[:, None, None, None], (scales & keep[:, None, None]).to(
        gl.uint8
    )


@gluon.jit
def _global_round(
    cache, lo, page_base, row, near, scale_idx, words, CACHE: gl.constexpr
):
    """Load the global rows of ``near`` (within 2 GiB past base ``lo``; others 0)."""
    at = gl.multiple_of((page_base - lo).to(gl.int32), 16)
    word_offsets = (
        ((at + row * 256) // 4)[:, None, None, None]
        + (scale_idx * 2)[None, :, :, None]
        + words[None, None, None, :]
    )
    scale_offsets = (at + 64 * 256 + row * 32)[:, None, None] + scale_idx[None, :, :]
    values = gl.amd.cdna4.buffer_load(
        (cache + lo).to(gl.pointer_type(gl.int32)),
        word_offsets,
        mask=near[:, None, None, None],
        other=0,
        cache=CACHE,
    )
    scales = gl.amd.cdna4.buffer_load(
        cache + lo, scale_offsets, mask=near[:, None, None], other=0, cache=CACHE
    ).to(gl.int32)
    return values, scales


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
def _swa_tile(
    ops,
    row,
    tile,
    kv_shared,
    RAW: gl.constexpr,
    SCORE: gl.constexpr,
    CACHE: gl.constexpr,
):
    """Load a tile of a row's SWA window into LDS.

    Tile ``tile`` of row ``row``'s SWA window, dequantized into
    ``kv_shared``; returns the keys' validity in the score layout. ``CACHE``
    is the rows' cache modifier (``.cv`` past the launch's own SWA writes).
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
    lane_slot, lane_valid = _lane_slots(
        ops.swa_slots, slot_row, tile, length, ops.SWA_W, ops.swa_capacity
    )
    values, scales = _load_swa_rows(
        ops.swa, slot, valid, ops.swa_page_stride, RAW, CACHE, lane_slot, lane_valid
    )
    kv_shared.store(_dequant_swa_rows(values, scales))
    return score_valid


@gluon.jit
def _swa_tile_front(
    mb,
    ops,
    row,
    tile,
    kv_shared,
    RAW: gl.constexpr,
    SCORE: gl.constexpr,
    CACHE: gl.constexpr,
):
    """:func:`_swa_tile` in a launch whose front writes the step's SWA rows
    (kv): the tile's rows load at once. The window runs oldest to newest, so
    the step's rows are among its last ``R`` positions: only a tile that
    holds one of those waits for every row's kv flag, then loads them
    again."""
    raw = _swa_front_raw(ops, row, tile, RAW, SCORE, CACHE)
    return _swa_front_finish(mb, ops, tile, kv_shared, raw, RAW, CACHE)


@gluon.jit
def _swa_front_raw(
    ops, row, tile, RAW: gl.constexpr, SCORE: gl.constexpr, CACHE: gl.constexpr
):
    """:func:`_swa_tile_front`'s loads: the tile's rows as loaded, the keys'
    validity in the score layout, and what :func:`_swa_front_finish` needs
    to load the step's rows again. A tile past the window loads nothing."""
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
    lane_slot, lane_valid = _lane_slots(
        ops.swa_slots, slot_row, tile, length, ops.SWA_W, ops.swa_capacity
    )
    values, scales = _load_swa_rows(
        ops.swa, slot, valid, ops.swa_page_stride, RAW, CACHE, lane_slot, lane_valid
    )
    return values, scales, slot, valid, score_valid, lane_slot, lane_valid, length


@gluon.jit
def _swa_front_finish(
    mb, ops, tile, kv_shared, raw, RAW: gl.constexpr, CACHE: gl.constexpr
):
    """:func:`_swa_tile_front` past its loads (``raw``, from
    :func:`_swa_front_raw`): the step's rows again past kv's flags if the
    tile holds one, then the rows dequantized into ``kv_shared``. Returns
    the keys' validity in the score layout."""
    values, scales, slot, valid, score_valid, lane_slot, lane_valid, length = raw
    R: gl.constexpr = schedule.rows(mb.plan)
    rows_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, RAW))
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    first = length - R
    if (tile + 1) * TILE > first:
        RP: gl.constexpr = triton.next_power_of_2(R)
        mb.poll_flags("kvf", mb.row_offset(gl.minimum(gl.arange(0, RP, lanes), R - 1)))
        gl.barrier()
        fresh = valid & (tile * TILE + gl.arange(0, TILE, rows_layout) >= first)
        lane_fresh = lane_valid & (tile * TILE + gl.arange(0, TILE, lanes) >= first)
        new, new_scales = _load_swa_rows(
            ops.swa,
            slot,
            fresh,
            ops.swa_page_stride,
            RAW,
            CACHE,
            lane_slot,
            lane_fresh,
        )
        values = gl.where(fresh[:, None, None], new, values)
        scales = gl.where(fresh[:, None], new_scales, scales)
    kv_shared.store(_dequant_swa_rows(values, scales))
    return score_valid


@gluon.constexpr_function
def _att_raw_layouts(num_warps):
    """The layouts of an att task's key rows as loaded: the window's and the
    global rows' (:func:`_att_one_stage`'s)."""
    nw = int(num_warps)
    return (
        gl.BlockedLayout([1, 1, 16], [2, 32, 1], [nw, 1, 1], [2, 1, 0]),
        gl.BlockedLayout([1, 1, 2, 2], [4, 16, 1, 1], [nw, 1, 1, 1], [3, 2, 1, 0]),
    )


@gluon.jit
def _mask_slots(loaded, tile, length, LAYOUT: gl.constexpr):
    """A tile's slots that :func:`_tile_slots` loaded over the table's whole
    width (``loaded``), masked to the first ``length`` positions."""
    slot, ok = loaded
    valid = ok & (tile * TILE + gl.arange(0, TILE, LAYOUT) < length)
    return gl.where(valid, slot, 0), valid


@gluon.jit
def att_keys_index(mb, task, ops):
    """The first loads of :func:`att_keys` (att task ``task``, one tile, in a
    launch with the front and no selection or compressor): the rows'
    lengths and the tile's slots, each slot table over its whole width, so
    none waits for another. A window tile's global loads and a global
    tile's window loads are masked off (positions past their width)."""
    gl.static_assert(
        not schedule.has_stage(mb.plan, "imr")
        and not schedule.has_stage(mb.plan, "cwr"),
        "the keys load early without a selection or compressor in the launch",
    )
    R: gl.constexpr = schedule.rows(mb.plan)
    NT: gl.constexpr = schedule.stage_tasks(mb.plan, "att") // R
    ST: gl.constexpr = (ops.SWA_W + TILE - 1) // TILE
    NW: gl.constexpr = gl.num_warps()
    s_rows: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, _att_raw_layouts(NW)[0]))
    g_rows: gl.constexpr = gl.SliceLayout(
        1, gl.SliceLayout(2, gl.SliceLayout(3, _att_raw_layouts(NW)[1]))
    )
    score_rows: gl.constexpr = gl.SliceLayout(0, _mfma(NW))
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    row = task // NT
    tile = task % NT
    srow = row.to(tl.int64) * ops.SWA_W
    W: gl.constexpr = ops.SWA_W
    swa = (
        gl.load(ops.swa_lens + row),
        _tile_slots(ops.swa_slots, srow, tile, W, W, ops.swa_capacity, TILE, s_rows),
        _tile_slots(
            ops.swa_slots, srow, tile, W, W, ops.swa_capacity, TILE, score_rows
        ),
        _tile_slots(ops.swa_slots, srow, tile, W, W, ops.swa_capacity, TILE, lanes),
    )
    if ops.GLB_W == 0:
        return (swa,)
    GW: gl.constexpr = ops.GLB_W
    GT: gl.constexpr = (GW + TILE - 1) // TILE
    gt = gl.maximum(tile - ST, 0) + (tile < ST).to(gl.int32) * GT
    grow = row.to(tl.int64) * GW
    glb = (
        gl.load(ops.glb_lens + row),
        _tile_slots(ops.glb_slots, grow, gt, GW, GW, ops.glb_capacity, TILE, g_rows),
        _tile_slots(
            ops.glb_slots, grow, gt, GW, GW, ops.glb_capacity, TILE, score_rows
        ),
        _tile_slots(ops.glb_slots, grow, gt, GW, GW, ops.glb_capacity, TILE, lanes),
    )
    return swa, glb


@gluon.jit
def att_keys(mb, task, ops, index):
    """The key loads of att task ``task`` (one tile: :func:`_att_one_stage`'s)
    from its lengths and slots (``index``, :func:`att_keys_index`), issued
    now for :func:`att_stage`'s ``keys``: a CTA of the attention core with a
    spread wqb task (``front.wqb_spread_runs``) issues them before that
    task's poll, so that they land before the query."""
    R: gl.constexpr = schedule.rows(mb.plan)
    NT: gl.constexpr = schedule.stage_tasks(mb.plan, "att") // R
    ST: gl.constexpr = (ops.SWA_W + TILE - 1) // TILE
    NW: gl.constexpr = gl.num_warps()
    swa_raw: gl.constexpr = _att_raw_layouts(NW)[0]
    glb_raw: gl.constexpr = _att_raw_layouts(NW)[1]
    s_rows: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, swa_raw))
    g_rows: gl.constexpr = gl.SliceLayout(
        1, gl.SliceLayout(2, gl.SliceLayout(3, glb_raw))
    )
    score_rows: gl.constexpr = gl.SliceLayout(0, _mfma(NW))
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    tile = task % NT
    s_len, s_r, s_s, s_l = index[0]
    length = gl.minimum(gl.maximum(s_len, 0), ops.SWA_W)
    slot, valid = _mask_slots(s_r, tile, length, s_rows)
    _, score_valid = _mask_slots(s_s, tile, length, score_rows)
    lane_slot, lane_valid = _mask_slots(s_l, tile, length, lanes)
    values, scales = _load_swa_rows(
        ops.swa, slot, valid, ops.swa_page_stride, swa_raw, ".cv", lane_slot, lane_valid
    )
    swa = (values, scales, slot, valid, score_valid, lane_slot, lane_valid, length)
    if ops.GLB_W == 0:
        return (swa,)
    GT: gl.constexpr = (ops.GLB_W + TILE - 1) // TILE
    gt = gl.maximum(tile - ST, 0) + (tile < ST).to(gl.int32) * GT
    g_len, g_r, g_s, g_l = index[1]
    glen = gl.minimum(gl.maximum(g_len, 0), ops.GLB_W)
    gslot, gvalid = _mask_slots(g_r, gt, glen, g_rows)
    _, gscore = _mask_slots(g_s, gt, glen, score_rows)
    glane_slot, glane_valid = _mask_slots(g_l, gt, glen, lanes)
    gvalues, gscales = _load_global_rows(
        ops.glb,
        gslot,
        gvalid,
        ops.glb_page_stride,
        glb_raw,
        "",
        glane_slot,
        glane_valid,
    )
    return swa, (gvalues, gscales, gscore)


@gluon.jit
def _swa_raw(
    ops, row, tile, RAW: gl.constexpr, SCORE: gl.constexpr, CACHE: gl.constexpr
):
    """:func:`_swa_tile`'s loads: the tile's rows as loaded and the keys'
    validity in the score layout (nothing in LDS yet)."""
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
    lane_slot, lane_valid = _lane_slots(
        ops.swa_slots, slot_row, tile, length, ops.SWA_W, ops.swa_capacity
    )
    values, scales = _load_swa_rows(
        ops.swa, slot, valid, ops.swa_page_stride, RAW, CACHE, lane_slot, lane_valid
    )
    return values, scales, score_valid


@gluon.jit
def _fresh_rows(
    ops,
    rows,
    row,
    slot_row,
    tile,
    length,
    valid,
    lane_valid,
    ROWS_LAYOUT: gl.constexpr,
    SLOTS: gl.constexpr,
    RATIO: gl.constexpr,
):
    """Which of a tile's top-k rows a KV source's launch may have written.

    Its compressor writes rows among a request's newest 64 (``rows``: the
    selection's logical rows; ``RATIO``: raw tokens a row): returns them in
    the rows' layout and in the lane layout.
    """
    newest = (gl.load(ops.positions + row).to(tl.int64) + 1) // RATIO - 64
    logical, _ = _tile_slots(
        rows, slot_row, tile, length, ops.GLB_W, 2**31 - 1, TILE, ROWS_LAYOUT, SLOTS
    )
    lane_logical, _ = _lane_slots(
        rows, slot_row, tile, length, ops.GLB_W, 2**31 - 1, SLOTS
    )
    return valid & (logical >= newest), lane_valid & (lane_logical >= newest)


@gluon.jit
def _glb_raw(
    ops,
    row,
    tile,
    RAW: gl.constexpr,
    SCORE: gl.constexpr,
    SLOTS: gl.constexpr,
    ROWS: gl.constexpr,
    rows=None,
    RATIO: gl.constexpr = 0,
):
    """:func:`_glb_tile`'s loads: the tile's rows as loaded and the keys'
    validity in the score layout (nothing in LDS yet)."""
    length = gl.load(ops.glb_lens + row, cache_modifier=SLOTS)
    length = gl.minimum(gl.maximum(length, 0), ops.GLB_W)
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
        SLOTS,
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
        SLOTS,
    )
    lane_slot, lane_valid = _lane_slots(
        ops.glb_slots, slot_row, tile, length, ops.GLB_W, ops.glb_capacity, SLOTS
    )
    if RATIO > 0:
        fresh, lane_fresh = _fresh_rows(
            ops,
            rows,
            row,
            slot_row,
            tile,
            length,
            valid,
            lane_valid,
            rows_layout,
            SLOTS,
            RATIO,
        )
        values, scales = _load_global_rows(
            ops.glb,
            slot,
            valid,
            ops.glb_page_stride,
            RAW,
            ROWS,
            lane_slot,
            lane_valid,
            fresh,
            lane_fresh,
        )
    else:
        values, scales = _load_global_rows(
            ops.glb, slot, valid, ops.glb_page_stride, RAW, ROWS, lane_slot, lane_valid
        )
    return values, scales, score_valid


@gluon.jit
def _att_two(
    mb, ops, row, slot, kv_shared, qs, va, sa, oka, vb, sb, okb, SWA: gl.constexpr
):
    """Two key tiles' softmax state of row ``row`` (rows as loaded: ``va``,
    ``vb``): the first's in LDS and scored while the second's land, the
    second's folded into it (online), stored as att task ``slot``'s."""
    NW: gl.constexpr = gl.num_warps()
    HEADS: gl.constexpr = 64 // schedule.world(mb.plan)
    UW: gl.constexpr = HEADS * HEAD_DIM + 2 * HEADS
    mfma: gl.constexpr = _mfma(NW)
    q_dot: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    k_dot: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    head_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    if SWA:
        kv_shared.store(_dequant_swa_rows(va, sa))
    else:
        kv_shared.store(_dequant_global_rows(va, sa))
    v_dot = kv_shared.load(k_dot)
    k_tile = kv_shared.permute([1, 0]).load(k_dot)
    ms = ()
    totals = ()
    accs = ()
    for hb in gl.static_range(HEADS // BLOCK_H):
        scores = cdna4.mfma(qs[hb], k_tile, gl.zeros([BLOCK_H, TILE], gl.float32, mfma))
        scores = gl.where(oka[None, :], scores * ops.SCALE, -float("inf"))
        m = gl.max(scores, axis=1)
        safe = gl.where(m > -float("inf"), m, 0.0)
        p = gl.exp(scores - safe[:, None])
        totals += (gl.sum(p, axis=1),)
        ms += (m,)
        p_dot = gl.convert_layout(p.to(gl.bfloat16), q_dot)
        accs += (
            cdna4.mfma(p_dot, v_dot, gl.zeros([BLOCK_H, HEAD_DIM], gl.float32, mfma)),
        )
    if SWA:
        kv_shared.store(_dequant_swa_rows(vb, sb))
    else:
        kv_shared.store(_dequant_global_rows(vb, sb))
    v_dot = kv_shared.load(k_dot)
    k_tile = kv_shared.permute([1, 0]).load(k_dot)
    out_layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 32], [NW, 1], [1, 0])
    oh = gl.arange(0, BLOCK_H, gl.SliceLayout(1, out_layout))
    od = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, out_layout))
    base = 2 * mb.row_offset(row) + slot * UW
    for hb in gl.static_range(HEADS // BLOCK_H):
        scores = cdna4.mfma(qs[hb], k_tile, gl.zeros([BLOCK_H, TILE], gl.float32, mfma))
        scores = gl.where(okb[None, :], scores * ops.SCALE, -float("inf"))
        m = gl.maximum(ms[hb], gl.max(scores, axis=1))
        safe = gl.where(m > -float("inf"), m, 0.0)
        alpha = gl.where(ms[hb] > -float("inf"), gl.exp(ms[hb] - safe), 0.0)
        p = gl.exp(scores - safe[:, None])
        total = totals[hb] * alpha + gl.sum(p, axis=1)
        p_dot = gl.convert_layout(p.to(gl.bfloat16), q_dot)
        acc = cdna4.mfma(p_dot, v_dot, accs[hb] * alpha[:, None])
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


@gluon.jit
def _att_pair_stage(mb, task, ops, STAGE: gl.constexpr, rows, RATIO: gl.constexpr):
    """Task ``task`` of att, two key tiles a task (:func:`paired`): tiles
    ``2 (task % N)`` and the next of row ``task // N`` (``N`` tasks a row),
    both tiles' rows issued at once."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    NT: gl.constexpr = schedule.stage_tasks(mb.plan, "att") // R
    ST: gl.constexpr = (ops.SWA_W + TILE - 1) // TILE
    gl.static_assert(ST % 2 == 0, "a pair of tiles is the window's or the global rows'")
    HEADS: gl.constexpr = 64 // schedule.world(mb.plan)
    row = task // NT
    slot = task % NT
    t0 = 2 * slot
    mfma: gl.constexpr = _mfma(NW)
    q_dot: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    score_rows: gl.constexpr = gl.SliceLayout(0, mfma)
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
    FRONT: gl.constexpr = schedule.has_stage(mb.plan, "wqb")
    SELECT: gl.constexpr = schedule.has_stage(mb.plan, "imr")
    COMPRESS: gl.constexpr = schedule.has_stage(mb.plan, "cwr")
    Q_CACHE: gl.constexpr = ".cv" if FRONT else ""
    SLOTS: gl.constexpr = ".cv" if SELECT or index.may_split(mb.plan) else ""
    ROWS: gl.constexpr = ".cv" if COMPRESS else ""
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    # Up to 24 rows the key rows issue before the query's poll (past that
    # their registers would spill).
    EARLY_KV: gl.constexpr = R <= 24
    if ops.GLB_W == 0 or t0 < ST:
        if FRONT:
            RP: gl.constexpr = triton.next_power_of_2(R)
            mb.poll_flags(
                "kvf", mb.row_offset(gl.minimum(gl.arange(0, RP, lanes), R - 1))
            )
            gl.barrier()
        if EARLY_KV:
            # The window's rows load while the query's poll waits for wqb.
            va, sa, oka = _swa_raw(ops, row, t0, swa_raw, score_rows, Q_CACHE)
            vb, sb, okb = _swa_raw(ops, row, t0 + 1, swa_raw, score_rows, Q_CACHE)
            if FRONT:
                qs = _query_pairs(mb, row, HEADS, q_dot)
            else:
                qs = _query(ops, row, HEADS, q_dot, Q_CACHE)
        else:
            if FRONT:
                qs = _query_pairs(mb, row, HEADS, q_dot)
            else:
                qs = _query(ops, row, HEADS, q_dot, Q_CACHE)
            va, sa, oka = _swa_raw(ops, row, t0, swa_raw, score_rows, Q_CACHE)
            vb, sb, okb = _swa_raw(ops, row, t0 + 1, swa_raw, score_rows, Q_CACHE)
        mb.stamp(STAGE, trace.READY)
        _att_two(mb, ops, row, slot, kv_shared, qs, va, sa, oka, vb, sb, okb, True)
    else:
        if SELECT:
            mb.poll_flags("imf", mb.row_offset(row + gl.arange(0, 1, lanes)))
            gl.barrier()
        # (Names apart from the window's: their layouts differ.)
        if EARLY_KV:
            # The rows load while the query's poll waits for wqb.
            ga, gsa, goka = _glb_raw(
                ops, row, t0 - ST, glb_raw, score_rows, SLOTS, ROWS, rows, RATIO
            )
            gb, gsb, gokb = _glb_raw(
                ops, row, t0 + 1 - ST, glb_raw, score_rows, SLOTS, ROWS, rows, RATIO
            )
            if FRONT:
                qs = _query_pairs(mb, row, HEADS, q_dot)
            else:
                qs = _query(ops, row, HEADS, q_dot, Q_CACHE)
        else:
            if FRONT:
                qs = _query_pairs(mb, row, HEADS, q_dot)
            else:
                qs = _query(ops, row, HEADS, q_dot, Q_CACHE)
            ga, gsa, goka = _glb_raw(
                ops, row, t0 - ST, glb_raw, score_rows, SLOTS, ROWS, rows, RATIO
            )
            gb, gsb, gokb = _glb_raw(
                ops, row, t0 + 1 - ST, glb_raw, score_rows, SLOTS, ROWS, rows, RATIO
            )
        mb.stamp(STAGE, trace.READY)
        _att_two(mb, ops, row, slot, kv_shared, qs, ga, gsa, goka, gb, gsb, gokb, False)
    mb.raise_flag("atf", mb.row_offset(row) + slot)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _glb_tile(
    ops,
    row,
    tile,
    kv_shared,
    RAW: gl.constexpr,
    SCORE: gl.constexpr,
    SLOTS: gl.constexpr,
    ROWS: gl.constexpr,
    rows=None,
    RATIO: gl.constexpr = 0,
):
    """Load a tile of a row's top-k global rows into LDS.

    Tile ``tile`` of row ``row``'s top-k global rows, dequantized into
    ``kv_shared``; returns the keys' validity in the score layout.
    ``SLOTS`` is the selection's cache modifier (``.cv``: the launch's own
    selection), ``ROWS`` the global rows' (``.cv``: the launch also
    compresses rows into the cache), ``rows`` and ``RATIO`` a KV source's
    selection's logical rows and raw tokens a row (:func:`_fresh_rows`).
    """
    length = gl.load(ops.glb_lens + row, cache_modifier=SLOTS)
    length = gl.minimum(gl.maximum(length, 0), ops.GLB_W)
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
        SLOTS,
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
        SLOTS,
    )
    lane_slot, lane_valid = _lane_slots(
        ops.glb_slots, slot_row, tile, length, ops.GLB_W, ops.glb_capacity, SLOTS
    )
    if RATIO > 0:
        fresh, lane_fresh = _fresh_rows(
            ops,
            rows,
            row,
            slot_row,
            tile,
            length,
            valid,
            lane_valid,
            rows_layout,
            SLOTS,
            RATIO,
        )
        values, scales = _load_global_rows(
            ops.glb,
            slot,
            valid,
            ops.glb_page_stride,
            RAW,
            ROWS,
            lane_slot,
            lane_valid,
            fresh,
            lane_fresh,
        )
    else:
        values, scales = _load_global_rows(
            ops.glb, slot, valid, ops.glb_page_stride, RAW, ROWS, lane_slot, lane_valid
        )
    kv_shared.store(_dequant_global_rows(values, scales))
    return score_valid


@gluon.jit
def _query(ops, row, HEADS: gl.constexpr, q_dot: gl.constexpr, CACHE: gl.constexpr):
    """Row ``row``'s query, every head, as MFMA operands of 16 heads each."""
    qd = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, q_dot))
    qs = ()
    for hb in gl.static_range(HEADS // BLOCK_H):
        qh = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(1, q_dot))
        at = (qh * HEAD_DIM)[:, None] + qd[None, :]
        q_row = ops.q + row.to(tl.int64) * (HEADS * HEAD_DIM)
        if CACHE == "":
            qs = qs + (gl.load(q_row + at),)
        else:
            # Vector buffer loads past the caches (a .cv pointer load is
            # volatile, one element at a time).
            qs = qs + (gl.amd.cdna4.buffer_load(q_row, at, cache=CACHE),)
    return qs


@gluon.jit
def _query_pairs(mb, row, HEADS: gl.constexpr, q_dot: gl.constexpr):
    """:func:`_query` from wqb's tagged pairs (``qp``): one poll, no load.
    A pair's payload is two BF16 dims (the even one low): the payloads go to
    LDS as words once and come back as BF16 in ``q_dot`` (one LDS pass; a
    row 16 bytes past a power of two)."""
    NW: gl.constexpr = gl.num_warps()
    HALF: gl.constexpr = HEAD_DIM // 4  # pairs a half head
    # The poll a pair a lane, 64 consecutive pairs a load (coalesced).
    pc: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    qh0 = gl.arange(0, BLOCK_H, gl.SliceLayout(1, pc))[:, None]
    qp = gl.arange(0, HALF, gl.SliceLayout(0, pc))[None, :]
    wl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM // 2, 4]], [BLOCK_H, HEAD_DIM // 2], [1, 0]
    )
    bl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 8]], [BLOCK_H, HEAD_DIM], [1, 0]
    )
    q_words = gl.allocate_shared_memory(gl.int32, [BLOCK_H, HEAD_DIM // 2], wl)
    qs = ()
    for hb in gl.static_range(HEADS // BLOCK_H):
        if hb > 0:
            gl.barrier()
        if _q_zs(mb.plan):
            at = (
                row * (HEADS * HEAD_DIM // 2)
                + (hb * BLOCK_H + qh0) * (HEAD_DIM // 2)
                + qp
            )
            parts = mb.poll_mixed(("qz", "qz"), (at, at + HALF))
        else:
            at = mb.row_offset(row) + (hb * BLOCK_H + qh0) * (HEAD_DIM // 2) + qp
            parts = mb.poll_many(("qp", "qp"), (at, at + HALF))
        q_words.slice(0, HALF, 1).store(parts[0])
        q_words.slice(HALF, HALF, 1).store(parts[1])
        gl.barrier()
        q = q_words.reinterpret(gl.bfloat16, [BLOCK_H, HEAD_DIM], bl).load(q_dot)
        qs = qs + (q,)
    return qs


@gluon.jit
def att_stage(
    mb, task, ops, STAGE: gl.constexpr, rows=None, RATIO: gl.constexpr = 0, keys=None
):
    """Task ``task`` of att: a key tile a task, or two (:func:`paired`).

    In a KV source's launch ``rows`` and ``RATIO`` are its selection's
    logical rows and raw tokens a row (:func:`_fresh_rows`). ``keys``: the
    task's keys as :func:`att_keys` loaded them, or None.
    """
    TILES: gl.constexpr = (ops.SWA_W + TILE - 1) // TILE + (
        ops.GLB_W + TILE - 1
    ) // TILE
    if schedule.stage_tasks(mb.plan, "att") // schedule.rows(mb.plan) < TILES:
        gl.static_assert(keys is None, "att_keys loads a tile a task")
        _att_pair_stage(mb, task, ops, STAGE, rows, RATIO)
    else:
        _att_one_stage(mb, task, ops, STAGE, rows, RATIO, keys)


@gluon.jit
def _att_one_stage(
    mb, task, ops, STAGE: gl.constexpr, rows, RATIO: gl.constexpr, keys=None
):
    """Task ``task`` of att: tile ``task % tiles`` of row ``task // tiles``
    (its keys as :func:`att_keys` loaded them, or None)."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    R: gl.constexpr = schedule.rows(mb.plan)
    NT: gl.constexpr = schedule.stage_tasks(mb.plan, "att") // R
    ST: gl.constexpr = (ops.SWA_W + TILE - 1) // TILE
    HEADS: gl.constexpr = 64 // schedule.world(mb.plan)
    UW: gl.constexpr = HEADS * HEAD_DIM + 2 * HEADS
    BF16P: gl.constexpr = bf16_parts(mb.plan)
    ZS: gl.constexpr = att_zs(mb.plan)
    row = task // NT
    tile = task % NT
    mfma: gl.constexpr = _mfma(NW)
    q_dot: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    k_dot: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    score_rows: gl.constexpr = gl.SliceLayout(0, mfma)
    head_layout: gl.constexpr = gl.SliceLayout(1, mfma)
    swa_raw: gl.constexpr = _att_raw_layouts(NW)[0]
    glb_raw: gl.constexpr = _att_raw_layouts(NW)[1]
    shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [TILE, HEAD_DIM], [1, 0]
    )
    kv_shared = gl.allocate_shared_memory(
        gl.bfloat16, [TILE, HEAD_DIM], layout=shared_layout
    )
    # In a layer's launch the front produces the query, this step's SWA
    # records and (an index source) the selection: the core polls their
    # flags and loads them past the caches. The key tile goes first there
    # (a global tile of a layer without the selection waits on nothing),
    # the query after its wait; otherwise the query, which does not depend
    # on the keys, goes first.
    FRONT: gl.constexpr = schedule.has_stage(mb.plan, "wqb")
    SELECT: gl.constexpr = schedule.has_stage(mb.plan, "imr")
    COMPRESS: gl.constexpr = schedule.has_stage(mb.plan, "cwr")
    Q_CACHE: gl.constexpr = ".cv" if FRONT else ""
    # A selection peer ranks may have written (index.split_owners) loads
    # past the caches too.
    SLOTS: gl.constexpr = ".cv" if SELECT or index.may_split(mb.plan) else ""
    ROWS: gl.constexpr = ".cv" if COMPRESS else ""
    lanes: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    if not FRONT:
        qs = _query(ops, row, HEADS, q_dot, Q_CACHE)
    if ops.GLB_W == 0 or tile < ST:
        if keys is not None:
            valid = _swa_front_finish(mb, ops, tile, kv_shared, keys[0], swa_raw, ".cv")
        elif FRONT:
            # kv's flags gate only the step's rows (_swa_tile_front).
            valid = _swa_tile_front(
                mb, ops, row, tile, kv_shared, swa_raw, score_rows, Q_CACHE
            )
        else:
            valid = _swa_tile(ops, row, tile, kv_shared, swa_raw, score_rows, Q_CACHE)
    elif keys is not None:
        values, scales, valid = keys[1]
        kv_shared.store(_dequant_global_rows(values, scales))
    else:
        if SELECT:
            mb.poll_flags("imf", mb.row_offset(row + gl.arange(0, 1, lanes)))
            gl.barrier()
        valid = _glb_tile(
            ops,
            row,
            tile - ST,
            kv_shared,
            glb_raw,
            score_rows,
            SLOTS,
            ROWS,
            rows,
            RATIO,
        )
    if FRONT:
        qs = _query_pairs(mb, row, HEADS, q_dot)
    mb.stamp(STAGE, trace.READY)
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
        sh = hb * BLOCK_H + gl.arange(0, BLOCK_H, head_layout)
        if ZS:
            _att_zs_put(mb, row, tile, hb, acc, m, total, sh, HEADS)
        else:
            if BF16P:
                # BF16 at the words' first half (atc's bf16_parts read).
                cdna4.buffer_store(
                    acc.to(gl.bfloat16),
                    mb._words("atp").to(gl.pointer_type(gl.bfloat16), bitcast=True),
                    2 * base + ((hb * BLOCK_H + oh) * HEAD_DIM)[:, None] + od[None, :],
                    cache=".wt",
                )
            else:
                mb.store_words(
                    "atp",
                    base + ((hb * BLOCK_H + oh) * HEAD_DIM)[:, None] + od[None, :],
                    acc,
                )
            stat = base + HEADS * HEAD_DIM + 2 * sh
            mb.store_words("atp", stat, m)
            mb.store_words("atp", stat + 1, total)
    if not ZS:
        mb.raise_flag("atf", mb.row_offset(row) + tile)
    if _qw_cleared(mb.plan):
        # wqb's zero-sentinel input (qwz), a slice a task: this task's query
        # poll saw every wqb task's output, which each put past its poll of
        # qwz.
        QW: gl.constexpr = R * _qw_row_words(mb.plan)
        CH: gl.constexpr = (QW + R * NT - 1) // (R * NT)
        zl: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
        zi = gl.arange(0, triton.next_power_of_2(CH), zl)
        mb.rearm_zs("qwz", task * CH + zi, mask=(zi < CH) & (task * CH + zi < QW))
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _inverse_rope_apply(values, dims, rows, cosine, sine, rope, dim_base):
    """``selected._inverse_rope`` with its table (``cosine``, ``sine`` where
    ``rope``) loaded."""
    value = values.to(gl.float32)
    partner = gl.gather(
        value, ((dims - dim_base) ^ 1)[None, :] + rows[:, None] * 0, axis=1
    )
    first = value * cosine[None, :]
    second = partner * sine[None, :]
    rotated = gl.where(((dims & 1) != 0)[None, :], first + second, first - second)
    return gl.where(rope[None, :], rotated, value).to(gl.bfloat16)


@gluon.constexpr_function
def _zs_dims(plan):
    """(words of a tile's state, tiles a row, att's first tile group, the
    rest) of ``atz`` (:func:`att_zs`, :func:`zs_groups`)."""
    p = plan.plan
    words = zs_tile_words(p.dims.world)
    first, rest = zs_groups(p.stage("att").tasks // p.rows)
    return (words, dict(p.fixed)["atz"] * 2 // (int(ZS_ROWS) * words), first, rest)


@gluon.constexpr_function
def _zs_layout(num_warps, last):
    """atc's view of att's zero-sentinel states, [i, w, head, ``last``] for
    tile ``2 i + w``: the tiles over two wave rows and a thread's registers
    as atc's merge splits them, ``last`` words or dims a head over 16 lanes
    (2 or 4 a lane)."""
    return gl.BlockedLayout(
        [1, 1, 1, 4 if last == 64 else 2],
        [1, 1, 4, 16],
        [1, 2, num_warps // 2, 1],
        [3, 2, 1, 0],
    )


@gluon.jit
def _att_zs_put(mb, row, tile, hb, acc, m, total, sh, HEADS: gl.constexpr):
    """Store att tile ``tile``'s state of heads ``16 hb ..`` (``acc``, a lane
    4 consecutive dims) as zero-sentinel words in ``atz``: its ``P V`` as
    BF16 pairs (the even dim low), then (max, sum) a head once for each atc
    dim block."""
    ZD: gl.constexpr = _zs_dims(mb.plan)
    base = (row * ZD[1] + tile) * ZD[0]
    even, odd = gl.split(gl.reshape(acc, [BLOCK_H, HEAD_DIM // 2, 2]))
    word = (even.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF) | (
        odd.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    )
    wl: gl.constexpr = word.type.layout
    wh = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(1, wl))
    ww = gl.arange(0, HEAD_DIM // 2, gl.SliceLayout(0, wl))
    mb.store_zs("atz", base + (wh * (HEAD_DIM // 2))[:, None] + ww[None, :], word)
    stat = base + HEADS * (HEAD_DIM // 2) + 2 * sh
    for db in gl.static_range(DIM_BLOCKS):
        mb.store_zs("atz", stat + db * (2 * HEADS), m)
        mb.store_zs("atz", stat + db * (2 * HEADS) + 1, total)


@gluon.jit
def _zs_index(row, hb, db, N: gl.constexpr, LO: gl.constexpr, LAST: gl.constexpr, plan):
    """Word indices in ``atz`` of tiles ``LO .. LO + N - 1`` of row ``row``
    (:func:`_zs_layout`): with ``LAST`` 32 the ``P V`` words of heads ``16
    hb ..`` and dims ``64 db ..``; with 2 atc dim block ``db``'s (max, sum)
    a head."""
    ZD: gl.constexpr = _zs_dims(plan)
    HEADS: gl.constexpr = 64 // schedule.world(plan)
    layout: gl.constexpr = _zs_layout(gl.num_warps(), LAST)
    tl3: gl.constexpr = gl.SliceLayout(3, layout)
    i = gl.arange(0, N // 2, gl.SliceLayout(1, gl.SliceLayout(2, tl3)))
    w = gl.arange(0, 2, gl.SliceLayout(0, gl.SliceLayout(2, tl3)))
    h = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, gl.SliceLayout(1, tl3)))
    k = gl.arange(
        0, LAST, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    )
    tile = (row * ZD[1] + LO + 2 * i[:, None] + w[None, :]) * ZD[0]
    if LAST == 2:
        at = HEADS * (HEAD_DIM // 2) + db * (2 * HEADS) + 2 * h
    else:
        at = h * (HEAD_DIM // 2) + db * (DIM_BLOCK // 2)
    return tile[:, :, None, None] + at[None, None, :, None] + k[None, None, None, :]


@gluon.jit
def _zs_values(words, N: gl.constexpr):
    """FP32 [N / 2, 2, 16, 64] of polled BF16 pair words [N / 2, 2, 16, 32]."""
    lo = (words << 16).to(gl.float32, bitcast=True)
    hi = (words & -65536).to(gl.float32, bitcast=True)
    return gl.convert_layout(
        gl.reshape(gl.join(lo, hi), [N // 2, 2, BLOCK_H, DIM_BLOCK]),
        _zs_layout(gl.num_warps(), 64),
    )


@gluon.jit
def _zs_split(stats):
    """(max, sum) [N / 2, 2, 16] of polled stat words [N / 2, 2, 16, 2]."""
    sl: gl.constexpr = gl.SliceLayout(3, _zs_layout(gl.num_warps(), 64))
    m, t = gl.split(stats)
    return (
        gl.convert_layout(m.to(gl.float32, bitcast=True), sl),
        gl.convert_layout(t.to(gl.float32, bitcast=True), sl),
    )


@gluon.jit
def _atc_zs_states(
    mb, row, hb, db, sink, out_layout: gl.constexpr, STAGE: gl.constexpr
):
    """atc task (row, hb, db)'s tiles from att's zero-sentinel words (one
    poll, :func:`att_zs`), merged as the flag path merges them and in its
    order: a lane's tiles of a wave row in turn, then the two rows.
    Returns the unnormalized merge [16, 64] in ``out_layout``, the total and
    the polled words' indices, which atc zeroes past their last use."""
    ZD: gl.constexpr = _zs_dims(mb.plan)
    NA: gl.constexpr = ZD[2]
    NB: gl.constexpr = ZD[3]
    sl: gl.constexpr = gl.SliceLayout(3, _zs_layout(gl.num_warps(), 64))
    hl: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, sl))
    va = _zs_index(row, hb, db, NA, 0, 32, mb.plan)
    sa = _zs_index(row, hb, db, NA, 0, 2, mb.plan)
    if NB > 0:
        vb = _zs_index(row, hb, db, NB, NA, 32, mb.plan)
        sb = _zs_index(row, hb, db, NB, NA, 2, mb.plan)
        got = mb.poll_mixed(("atz", "atz", "atz", "atz"), (va, sa, vb, sb))
        idx = (va, sa, vb, sb)
    else:
        got = mb.poll_mixed(("atz", "atz"), (va, sa))
        idx = (va, sa)
    mb.stamp(STAGE, trace.READY)
    ma, ta = _zs_split(got[1])
    frame = gl.max(gl.max(ma, axis=1), axis=0)
    if NB > 0:
        mx_b, tb = _zs_split(got[3])
        frame = gl.maximum(frame, gl.max(gl.max(mx_b, axis=1), axis=0))
    sink = gl.convert_layout(sink, hl)
    frame = gl.maximum(frame, sink)
    frame = gl.where(frame > -float("inf"), frame, 0.0)
    wa = gl.exp(ma - frame[None, None, :])
    tot = gl.sum(ta * wa, axis=0)
    acc = gl.sum(_zs_values(got[0], NA) * wa[:, :, :, None], axis=0)
    if NB > 0:
        wb = gl.exp(mx_b - frame[None, None, :])
        tot = tot + gl.sum(tb * wb, axis=0)
        acc = acc + gl.sum(_zs_values(got[2], NB) * wb[:, :, :, None], axis=0)
    total = gl.exp(sink - frame) + gl.convert_layout(gl.sum(tot, axis=0), hl)
    merged = gl.convert_layout(gl.sum(acc, axis=0), out_layout)
    return merged, total, idx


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
    # Dim blocks a head block: DIM_BLOCKS, or 4 (paired).
    DB: gl.constexpr = schedule.stage_tasks(mb.plan, "atc") // (R * HB)
    DIM_B: gl.constexpr = HEAD_DIM // DB
    row = task // (HB * DB)
    hb = task // DB % HB
    db = task % DB
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 4, 16], [2, NW // 2, 1], [2, 1, 0]
    )
    stat_layout: gl.constexpr = gl.SliceLayout(2, layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, layout)
    layout2: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NW, 1], [1, 0])
    splits = gl.arange(0, NTP, gl.SliceLayout(1, stat_layout))
    heads = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(0, stat_layout))
    # Loads that do not wait for the poll issue before it: the sinks and the
    # inverse RoPE table of the last dim block.
    sink = gl.load(ops.sink + heads)
    dims = db * DIM_B + gl.arange(0, DIM_B, gl.SliceLayout(0, out_layout))
    rope_row = (
        ops.rope + gl.maximum(gl.load(ops.positions + row), 0).to(tl.int64) * ROPE_DIM
    )
    rope = (dims >= HEAD_DIM - ROPE_DIM) & (db == DB - 1)
    pair = gl.where(rope, (dims - (HEAD_DIM - ROPE_DIM)) // 2, 0)
    cosine = gl.load(rope_row + pair, mask=rope, other=1.0)
    sine = gl.load(rope_row + ROPE_DIM // 2 + pair, mask=rope, other=0.0)
    ZS: gl.constexpr = att_zs(mb.plan)
    if ZS:
        merged, total, zs = _atc_zs_states(mb, row, hb, db, sink, out_layout, STAGE)
    else:
        merged, total = _atc_flag_states(
            mb, row, hb, db, sink, splits, heads, layout, NT, HEADS, DIM_B, STAGE
        )
    scale = gl.convert_layout(
        gl.where(total > 0.0, 1.0 / total, 0.0), gl.SliceLayout(1, out_layout)
    )
    result = (merged * scale[:, None]).to(gl.bfloat16)
    out_heads = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(1, out_layout))
    if db == DB - 1:
        result = _inverse_rope_apply(
            result, dims, out_heads, cosine, sine, rope, db * DIM_B
        )
    _atc_outputs(mb, row, hb, db, result, dims, out_heads, layout2, R, HEADS, DB, DIM_B)
    if ZS:
        for k in gl.static_range(len(zs)):
            mb.rearm_zs("atz", zs[k])
    if _q_zs(mb.plan):
        # The row's query words of these heads and dims: att's tasks of the
        # row polled them before their states (or flags).
        ql: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [NW, 1], [1, 0])
        qh = hb * BLOCK_H + gl.arange(0, BLOCK_H, gl.SliceLayout(1, ql))
        qw = gl.arange(0, DIM_B // 2, gl.SliceLayout(0, ql))
        mb.rearm_zs(
            "qz",
            row * (HEADS * HEAD_DIM // 2)
            + (qh * (HEAD_DIM // 2) + db * (DIM_B // 2))[:, None]
            + qw[None, :],
        )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _atc_flag_states(
    mb,
    row,
    hb,
    db,
    sink,
    splits,
    heads,
    layout: gl.constexpr,
    NT: gl.constexpr,
    HEADS: gl.constexpr,
    DIM_B: gl.constexpr,
    STAGE: gl.constexpr,
):
    """atc task (row, hb, db)'s tiles after att's flags (``atp``, ``atf``),
    merged: the unnormalized merge and the total."""
    NW: gl.constexpr = gl.num_warps()
    UW: gl.constexpr = HEADS * HEAD_DIM + 2 * HEADS
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    flags = gl.minimum(gl.arange(0, 64 * NW, lanes), NT - 1)
    mb.poll_flags("atf", mb.row_offset(row) + flags)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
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
    # The tiles' P V issue with their statistics, before the weights' reductions
    # (their barriers would hold the loads back a round trip).
    dims3 = db * DIM_B + gl.arange(
        0, DIM_B, gl.SliceLayout(0, gl.SliceLayout(1, layout))
    )
    if bf16_parts(mb.plan):
        values = cdna4.buffer_load(
            words.to(gl.pointer_type(gl.bfloat16), bitcast=True),
            (2 * (base + splits[:, None] * UW) + heads[None, :] * HEAD_DIM)[:, :, None]
            + dims3[None, None, :],
            mask=smask[:, :, None] & (dims3 < HEAD_DIM)[None, None, :],
            other=0.0,
            cache=".cv",
        )
    else:
        values = cdna4.buffer_load(
            words.to(gl.pointer_type(gl.float32), bitcast=True),
            (base + splits[:, None] * UW + heads[None, :] * HEAD_DIM)[:, :, None]
            + dims3[None, None, :],
            mask=smask[:, :, None] & (dims3 < HEAD_DIM)[None, None, :],
            other=0.0,
            cache=".cv",
        )
    frame = gl.maximum(gl.max(smax, axis=0), sink)
    frame = gl.where(frame > -float("inf"), frame, 0.0)
    weight = gl.exp(smax - frame[None, :])
    total = gl.exp(sink - frame) + gl.sum(ssum * weight, axis=0)
    merged = gl.sum(values.to(gl.float32) * weight[:, :, None], axis=0)
    return merged, total


@gluon.jit
def _atc_outputs(
    mb,
    row,
    hb,
    db,
    result,
    dims,
    out_heads,
    layout2: gl.constexpr,
    R: gl.constexpr,
    HEADS: gl.constexpr,
    DB: gl.constexpr,
    DIM_B: gl.constexpr,
):
    """Publish atc task (row, hb, db)'s BF16 output ``result``: ``xo``, then
    wo_a's input (``xo8p``'s tagged pairs up to 8 rows, else ``xo8`` under
    the ``xof`` flag)."""
    NW: gl.constexpr = gl.num_warps()
    lanes: gl.constexpr = mailbox.lane_layout(NW)
    xo = mb._words("xo").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    cdna4.buffer_store(
        result,
        xo,
        4 * mb.row_offset(row) + (out_heads * HEAD_DIM)[:, None] + dims[None, :],
        cache=".wt",
    )
    # wo_a's input: each head's two 32-groups of these dims as E4M3 codes
    # and UE8M0 exponents (head h's group j at byte width + 16 h + j).
    gq: gl.constexpr = moe_input._group_layout(NW)
    G: gl.constexpr = DIM_B // 32
    q = gl.convert_layout(
        gl.reshape(gl.convert_layout(result, layout2), [G * BLOCK_H, 32]), gq
    )
    codes, e = moe_input._quantize_e4m3(q.to(gl.float32))
    gr = gl.arange(0, G * BLOCK_H, gl.SliceLayout(1, gq))
    gk = gl.arange(0, 32, gl.SliceLayout(0, gq))
    q_head = hb * BLOCK_H + gr // G
    q_dim = db * DIM_B + (gr % G) * 32
    if R <= 8:
        # Tagged pairs (wo_a polls them): no wait for the stores; the flag
        # only throttles wo_a's poll.
        words = mx.pack_bytes(codes)  # [G BLOCK_H, 8]
        wl: gl.constexpr = words.type.layout
        wg = gl.arange(0, G * BLOCK_H, gl.SliceLayout(1, wl))
        wj = gl.arange(0, 8, gl.SliceLayout(0, wl))
        wh = hb * BLOCK_H + wg // G
        wd = db * DIM_B + (wg % G) * 32
        slot = (wh // 8) * XO8P_GROUP + ((wh % 8) * HEAD_DIM + wd) // 4
        # With xo_zs zero-sentinel words (att_zs): wo_a polls them, wob
        # zeroes them.
        ZR: gl.constexpr = xo_zs_row(schedule.world(mb.plan))
        if xo_zs(mb.plan):
            mb.store_zs("xoz", (row * ZR + slot)[:, None] + wj[None, :], words)
        else:
            mb.put("xo8p", (mb.row_offset(row) + slot)[:, None] + wj[None, :], words)
        el: gl.constexpr = e.type.layout
        eg = gl.arange(0, G * BLOCK_H, el)
        eh = hb * BLOCK_H + eg // G
        ed = db * DIM_B + (eg % G) * 32
        eslot = (
            (eh // 8) * XO8P_GROUP
            + 8 * HEAD_DIM // 4
            + (eh % 8) * (HEAD_DIM // 32)
            + ed // 32
        )
        if xo_zs(mb.plan):
            mb.store_zs("xoz", row * ZR + eslot, e)
        else:
            mb.put("xo8p", mb.row_offset(row) + eslot, e)
        fl = gl.arange(0, 64 * NW, lanes)
        mb.put(
            "xof",
            mb.row_offset(row) + hb * DB + db + fl * 0,
            gl.full(fl.shape, 1, gl.int32, lanes),
            mask=fl == 0,
        )
    else:
        x8 = mb._words("xo8").to(gl.pointer_type(gl.uint8), bitcast=True)
        row_byte = 8 * mb.row_offset(row)
        cdna4.buffer_store(
            codes.to(gl.uint8, bitcast=True),
            x8,
            row_byte + (q_head * HEAD_DIM + q_dim)[:, None] + gk[None, :],
            cache=".wt",
        )
        cdna4.buffer_store(
            e.to(gl.uint8),
            x8,
            row_byte + HEADS * HEAD_DIM + q_head * (HEAD_DIM // 32) + q_dim // 32,
            cache=".wt",
        )
        mb.raise_flag("xof", mb.row_offset(row) + hb * DB + db)


@gluon.jit
def wait_output(mb, R: gl.constexpr, HEADS: gl.constexpr):
    """Wait until every atc task of every row has published (wo_a's input)."""
    NW: gl.constexpr = gl.num_warps()
    PER: gl.constexpr = schedule.stage_tasks(mb.plan, "atc") // R
    RP: gl.constexpr = triton.next_power_of_2(R)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [64 // PER, PER], [NW, 1], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, layout))
    j = gl.arange(0, PER, gl.SliceLayout(0, layout))
    mb.poll_flags("xof", mb.row_offset(r)[:, None] + j[None, :])
    gl.barrier()
