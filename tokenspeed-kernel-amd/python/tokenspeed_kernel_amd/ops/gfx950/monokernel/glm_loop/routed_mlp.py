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


"""Routed gate/up, weighted SwiGLU and down projections."""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.moe import block_scaled as mm
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims, routed_up
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop.dims import (
    _BK,
    _BM,
    _BN,
    _H,
    _I,
    _TOP,
)

_COLUMNS = gl.constexpr(dims.HIDDEN // 64)
_UP_TILES = gl.constexpr(2 * dims.ROUTED_INTER // 64)


@aggregate
class _Down:
    w2: gl.tensor
    w2_scale: gl.tensor
    down: gl.tensor
    fold: gl.tensor


@gluon.jit
def _chunk(task, total, grid: gl.constexpr, single_pass: gl.constexpr):
    """Return a CTA's expert ordinal, its rank there, and its down columns.

    A CTA serves one expert in the down stage. With single_pass it serves the
    same expert in the up stage, and ranks below _UP_TILES have an up tile.
    """
    if single_pass:
        rank = task // total
        u = task - rank * total
        full = grid // total
        owners = full + (u < grid - full * total)
    else:
        # Low CTAs can have a second up tile. Give them the last experts.
        group = task * total // grid
        first = (group * grid + total - 1) // total
        limit = ((group + 1) * grid + total - 1) // total
        rank = task - first
        owners = limit - first
        u = total - 1 - group
    start = rank * _COLUMNS // owners
    stop = (rank + 1) * _COLUMNS // owners
    return u, rank, start, stop


@gluon.jit
def _expert(end, u):
    return gl.sum((end <= u).to(gl.int32), 0)


@gluon.jit
def _rings():
    # Up needs two X slots. Down keeps X in slot zero and uses the
    # remaining LDS for a third weight tile with its own scales.
    waves: gl.constexpr = gl.num_warps()
    layouts: gl.constexpr = mm._ring_layouts(_BN, _BK, waves, False)
    scale_rows: gl.constexpr = mm._scale_copy_rows(_BN, _BK, waves, False)
    w = gl.allocate_shared_memory(gl.float8e4nv, [3, _BN, _BK], layouts[3])
    s = gl.allocate_shared_memory(gl.uint8, [3, scale_rows, _BK // 32], layouts[4])
    x = gl.allocate_shared_memory(gl.bfloat16, [2, _BM, _BK], layouts[5])
    return w, s, x


@gluon.jit
def _copy_view(rings):
    """The rings without their bank swizzle, for copies from _banked addresses.

    A copy into a swizzled ring shuffles its addresses across lanes each time
    (two ds_bpermute and a wait). Swizzled source addresses put the same bytes
    in the same place and are computed once per tile.
    """
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    w = rings[0].reinterpret(gl.float8e4nv, rings[0].shape, plain)
    x = rings[2].reinterpret(gl.bfloat16, rings[2].shape, plain)
    return w, rings[1], x


@gluon.jit
def _banked(row, col, VEC: gl.constexpr):
    """Source column of ring column col: SwizzledSharedLayout(VEC, 1, 16)."""
    return ((col // VEC)[None, :] ^ (row % 16)[:, None]) * VEC + (col % VEC)[None, :]


@gluon.jit
def _block_addresses(w, scale, start):
    """_copy_view addresses of a 64 x 256 weight block, stored as contiguous
    rows from 256-byte row start."""
    layouts: gl.constexpr = mm._ring_layouts(_BN, _BK, gl.num_warps(), False)
    gl.static_assert(layouts[3] == gl.SwizzledSharedLayout(16, 1, 16, [1, 0]))
    row = gl.arange(0, _BN, gl.SliceLayout(1, layouts[0]))
    col = gl.arange(0, _BK, gl.SliceLayout(0, layouts[0]))
    # One scale copy fills more rows than the block has. They repeat it.
    ROWS: gl.constexpr = mm._scale_copy_rows(_BN, _BK, gl.num_warps(), False)
    srow = gl.arange(0, ROWS, gl.SliceLayout(1, layouts[1])) % _BN
    scol = gl.arange(0, _BK // 32, gl.SliceLayout(0, layouts[1]))
    # Adding start per lane keeps the tile address out of scalar registers.
    w_at = w + ((start + row)[:, None] * _BK + _banked(row, col, 16))
    return w_at, scale + ((start + srow)[:, None] * (_BK // 32) + scol[None, :])


@gluon.jit
def _row_addresses(x, route, R: gl.constexpr):
    """Addresses and mask of the hidden rows of an expert's routes for _copy_view."""
    layouts: gl.constexpr = mm._ring_layouts(_BN, _BK, gl.num_warps(), False)
    layout: gl.constexpr = layouts[2]
    gl.static_assert(layouts[5] == gl.SwizzledSharedLayout(8, 1, 16, [1, 0]))
    # _routes puts live rows first, and one 16-byte copy per lane covers eight
    # rows. The other rows of the ring keep old data. They feed only MFMA rows
    # that the epilogue masks.
    COPY: gl.constexpr = gl.num_warps() * 64 * 8 // _BK
    ROWS: gl.constexpr = COPY if R <= COPY else _BM
    row = gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    if ROWS < _BM:
        route = gl.gather(route, row, axis=0)
    else:
        route = gl.convert_layout(route, gl.SliceLayout(1, layout))
    starts = gl.maximum(route, 0) // _TOP * _H
    col = gl.arange(0, _BK, gl.SliceLayout(0, layout))
    mask = (route >= 0)[:, None] & (col < _BK)[None, :]
    return x + starts[:, None] + _banked(row, col, 8), mask


@gluon.jit
def _issue_rows(rings, slot, block, x_at, x_mask):
    """mm.ring_issue_activations for the rows of _row_addresses."""
    ring = rings[2].index(slot)
    if x_at.shape[0] < _BM:
        ring = ring.slice(0, x_at.shape[0])
    gl.amd.cdna4.async_copy.global_load_to_shared(
        ring, x_at + block * _BK, mask=x_mask, cache_modifier=""
    )


@gluon.jit
def _issue_up(rings, ops, expert, block):
    """Issue the first of the 24 column blocks that tile_w13 stores in a row."""
    row = expert.to(gl.int64) * (2 * _I) + block * _BN
    w_at, s_at = _block_addresses(ops.w13, ops.w13_scale, row * (_H // _BK))
    mm.ring_issue_weights(_copy_view(rings), 0, 0, w_at, s_at, _BK, False, False)
    gl.amd.cdna4.async_copy.commit_group()
    return w_at, s_at


@gluon.jit
def _issue_down(rings, ops, slot, expert, column):
    gl.static_assert(_I == _BK)
    row = expert.to(gl.int64) * _H + column * _BN
    w_at, s_at = _block_addresses(ops.w2, ops.w2_scale, row)
    mm.ring_issue_weights(_copy_view(rings), slot, 0, w_at, s_at, _BK, False, False)


@gluon.jit
def _project(acc, weights, a):
    """mm.ring_block with one scaled conversion per pair of weights."""
    mfma: gl.constexpr = acc.type.layout
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    words, scale = weights
    layouts: gl.constexpr = mm._mxfp8_weight_layouts(_BN, _BK, gl.num_warps())
    value: gl.constexpr = layouts[0]
    grouped: gl.constexpr = layouts[1]
    scale = gl.convert_layout(scale, gl.SliceLayout(2, grouped))
    zero = gl.zeros([_BN, _BK // 32, 32], gl.uint8, grouped)
    scale = gl.reshape(scale[:, :, None] + zero, [_BN, _BK])
    w = gl.amd.cdna4.scaled_upcast(words, gl.convert_layout(scale, value), gl.bfloat16)
    return gl.amd.cdna4.mfma(a, gl.convert_layout(gl.permute(w, (1, 0)), dot_b), acc)


@gluon.jit
def _quantize_rows(part, x):
    _, _, decoded = routed_up._quantize(gl.reshape(x, [4 * _BK // 32, 32]))
    part.store(gl.reshape(decoded, [4, _BK]))


@gluon.jit
def _up_block(acc, rings, rows, count, i, slot):
    """Quantize input block i in its ring slot and add its products."""
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [4, 1], [1, 0])
    base = i % 2 * 4
    first = rows.index(base)
    # Every expert has a first group of rows. Read the weights beside it, so
    # that both reads overlap the quantization.
    x = first.load(layout)
    weights = mm._ring_load_weights(rings, slot, _BN, _BK, False)
    _quantize_rows(first, x)
    # Only the last strip may include padding. Padded rows never store.
    for j in range(4, count, 4):
        part = rows.index(base + j // 4)
        _quantize_rows(part, part.load(layout))
    gl.barrier()
    dot_a: gl.constexpr = gl.DotOperandLayout(0, acc.type.layout, 8)
    return _project(acc, weights, rings[2].index(i % 2).load(dot_a))


@gluon.jit
def _dot(
    rings,
    w_at,
    s_at,
    x_at,
    x_mask,
    count,
    last,
    down,
    first_expert,
    first_column,
    R: gl.constexpr,
):
    """Regular ring, with hidden quantized at the LDS read."""
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    # View the activation slots four rows at a time. The two high
    # row bits of the regular XOR swizzle only permute whole groups of
    # 32. Quantizing in place needs just the low two bits to recover
    # columns within each group, and preserves the full MFMA swizzle.
    gl.static_assert(rings[2].layout == gl.SwizzledSharedLayout(8, 1, 16, [1, 0]))
    rows = rings[2].reinterpret(
        gl.bfloat16, [8, 4, _BK], gl.SwizzledSharedLayout(8, 1, 4, [1, 0])
    )
    copies = _copy_view(rings)
    acc = gl.zeros((_BM, _BN), gl.float32, mfma)
    blocks: gl.constexpr = _H // _BK
    _issue_rows(copies, 0, 0, x_at, x_mask)
    gl.amd.cdna4.async_copy.commit_group()
    # Up to four rows the third weight slot keeps one more block in flight. At
    # eight rows that was slower.
    if R <= 4:
        gl.static_assert(rings[0].shape[0] == 3 and blocks % 3 == 0)
        mm.ring_issue_weights(copies, 1, _BN, w_at, s_at, _BK, False, False)
        gl.amd.cdna4.async_copy.commit_group()
        for i in range(blocks - 2):
            # Only weights i + 1 may still be in flight. The barrier retires
            # the reads of block i - 1 before both of its slots are refilled.
            gl.amd.cdna4.async_copy.wait_group(1)
            gl.barrier()
            _issue_rows(copies, (i + 1) % 2, i + 1, x_at, x_mask)
            gl.amd.cdna4.async_copy.commit_group()
            mm.ring_issue_weights(
                copies, (i + 2) % 3, (i + 2) * _BN, w_at, s_at, _BK, False, False
            )
            gl.amd.cdna4.async_copy.commit_group()
            acc = _up_block(acc, rings, rows, count, i, i % 3)
        # The last block reads slot two. Its refill can start down in slot zero.
        for i in gl.static_range(blocks - 2, blocks):
            gl.amd.cdna4.async_copy.wait_group(blocks - 1 - i)
            gl.barrier()
            if i + 1 < blocks:
                _issue_rows(copies, (i + 1) % 2, i + 1, x_at, x_mask)
            elif last:
                _issue_down(rings, down, 0, first_expert, first_column)
            gl.amd.cdna4.async_copy.commit_group()
            acc = _up_block(acc, rings, rows, count, i, i % 3)
    else:
        # Block 23 consumes slot one. Its refill can start down in slot zero.
        for i in range(blocks):
            gl.amd.cdna4.async_copy.wait_group(0)
            gl.barrier()
            if i + 1 < blocks:
                slot = (i + 1) % 2
                mm.ring_issue_weights(
                    copies, slot, (i + 1) * _BN, w_at, s_at, _BK, False, False
                )
                _issue_rows(copies, slot, i + 1, x_at, x_mask)
            elif last:
                _issue_down(rings, down, 0, first_expert, first_column)
            gl.amd.cdna4.async_copy.commit_group()
            acc = _up_block(acc, rings, rows, count, i, i % 2)
    return acc


@gluon.jit
def _epilogue(mb, out, route, gamma, acc, tile):
    SAVE: gl.constexpr = schedule.has_stage(mb.plan, "act")
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    pair = gl.convert_layout(acc, layout).to(gl.bfloat16)
    if SAVE:
        block = tile % _UP_TILES
        col = gl.arange(0, _BN, gl.SliceLayout(0, layout))
        r = gl.convert_layout(route, gl.SliceLayout(1, layout))
        at = r[:, None] * (2 * _I) + block * _BN + col[None, :]
        gl.store(out.gate_up + at, pair, (r >= 0)[:, None])
    gate, up = gl.split(gl.reshape(pair, [_BM, 32, 2]))
    rows: gl.constexpr = gl.SliceLayout(1, gate.type.layout)
    inter = routed_up.weighted_swiglu(gate, up, gl.convert_layout(gamma, rows))
    _, _, decoded = routed_up._quantize(inter)
    # The payloads carry their own tags, so the down stage needs no flag. Every
    # tile of an expert has the compact row order of _routes.
    width: gl.constexpr = _BN // 4
    words = mx.pack_bf16_pairs(gl.reshape(decoded, [_BM, width, 2]))
    slots: gl.constexpr = gl.SliceLayout(1, words.type.layout)
    slot = gl.arange(0, _BM, slots)
    word = gl.arange(0, width, gl.SliceLayout(0, words.type.layout))
    index = mb.row_offset(slot)[:, None] + tile * width + word[None, :]
    live = (gl.convert_layout(route, slots) >= 0)[:, None]
    mb.put("mid_pairs", index, words, live)


@gluon.jit
def _up_tile(
    mb,
    rings,
    ops,
    out,
    local,
    choices,
    expert,
    tile,
    last,
    down,
    down_expert,
    start,
    R: gl.constexpr,
):
    """Run one up tile, publish its products and return the expert's routes."""
    block = tile % _UP_TILES
    w_at, s_at = _issue_up(rings, ops, expert, block)
    route = routed_up._routes(local, expert).to(gl.int64)
    # Negative routes are padding. The epilogue masks their stores.
    gamma = choices.gather(2 * gl.maximum(route, 0).to(gl.int32) + 1, 0).to(
        gl.float32, bitcast=True
    )
    x_at, x_mask = _row_addresses(ops.hidden, route, R)
    count = gl.sum((route >= 0).to(gl.int32), 0)
    acc = _dot(
        rings, w_at, s_at, x_at, x_mask, count, last, down, down_expert, start, R
    )
    if schedule.has_stage(mb.plan, "act"):
        if block == 0:
            slot = gl.arange(0, _BM, route.type.layout)
            gl.store(
                out.routes + expert.to(gl.int64) * (R * _TOP) + slot, route, route >= 0
            )
    _epilogue(mb, out, route, gamma, acc, tile)
    gl.barrier()
    return route


@gluon.jit
def _poll_mid(mb, x, route, u, R: gl.constexpr):
    """Poll expert ordinal u's middle values into activation slot zero."""
    words: gl.constexpr = _I // 2
    waves: gl.constexpr = gl.num_warps()
    # With more than two token rows, a wave polls a whole row of its own.
    batch: gl.constexpr = 2 if R <= 2 else waves
    per_row: gl.constexpr = waves // batch
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [batch, per_row], [1, 0])
    gl.static_assert(x.layout == gl.SwizzledSharedLayout(8, 1, 16, [1, 0]))
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    pairs = x.reinterpret(gl.int32, [2 * _BM // batch, batch, words], plain)
    lane = gl.arange(0, 64 * waves, mailbox.lane_layout(waves))
    slot = gl.arange(0, batch, gl.SliceLayout(1, layout))
    word = gl.arange(0, words, gl.SliceLayout(0, layout))
    count = gl.sum((route >= 0).to(gl.int32), 0)
    for i in range(0, count, batch):
        row = i + slot
        # Poll in LDS order. The bank swizzle of eight BF16 spans four words.
        col = word[None, :] ^ (row * 4)[:, None]
        index = mb.row_offset(row)[:, None] + u * words + col
        live = i + lane // (64 * per_row) < count
        bits = mb.poll_waves("mid_pairs", index, live.to(gl.int32))
        gl.barrier()
        pairs.index(i // batch).store(gl.where((row < count)[:, None], bits, 0))


@gluon.jit
def _down_chunk(mb, rings, ops, route, u, start, stop, expert, R: gl.constexpr):
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    # The store uses the MFMA layout: each lane owns four adjacent columns.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    col = gl.arange(0, _BN, gl.SliceLayout(0, mfma))
    mb.stamp("down", trace.START)
    r = gl.convert_layout(route, gl.SliceLayout(1, mfma))
    # The first weights arrived during up. Fill the other two slots while
    # other CTAs still run the up stage.
    for ahead in gl.static_range(1, 3):
        if start + ahead < stop:
            _issue_down(rings, ops, ahead, expert, start + ahead)
            gl.amd.cdna4.async_copy.commit_group()
    _poll_mid(mb, rings[2], route, u, R)
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    mb.stamp("down", trace.READY)
    # Every column tile uses the same activation.
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    a = rings[2].index(0).load(dot_a)
    for n in range(start, stop):
        slot = (n - start) % 3
        # Leave the following tile in flight. On the last iteration
        # there is no newer copy, so wait for the final tile itself.
        if n + 1 < stop:
            # wait_group(1) lowers to vmcnt(2) here. Each younger
            # tile issues at least four 16-byte copies per lane and
            # one scale copy, even for a single live route. Count
            # only those loads, never the masked output store.
            gl.static_assert(_BN * _BK == 4 * 16 * 64 * gl.num_warps())
            gl.inline_asm(
                "s_waitcnt vmcnt(5)\ns_mov_b32 $0, 0",
                "=s",
                [],
                gl.int32,
                is_pure=False,
            )
        else:
            gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        if (n > start) & (n + 2 < stop):
            _issue_down(rings, ops, (slot + 2) % 3, expert, n + 2)
            gl.amd.cdna4.async_copy.commit_group()
        # Only weights rotate here.
        weights = mm._ring_load_weights(rings, slot, _BN, _BK, False)
        acc = _project(gl.zeros((_BM, _BN), gl.float32, mfma), weights, a)
        # The entire 16 x 8 route tile fits in 1.5 MiB. A global .wt
        # would insert a vmcnt(0) after every store on gfx950.
        gl.static_assert(_BM * _TOP * _H * 2 < 2**31)
        at = r[:, None] * _H + n * _BN + col[None, :]
        gl.amd.cdna4.buffer_store(
            acc.to(gl.bfloat16),
            ops.down,
            at.to(gl.int32),
            mask=(r >= 0)[:, None],
            cache=".wt",
        )
    # One release publishes every column of this CTA.
    offset = gl.arange(0, 64 * gl.num_warps(), lanes)
    flag = (start + offset) * (R * _TOP) + u
    mb.raise_flags_at("down_ready", flag, offset < stop - start)
    mb.stamp("down", trace.END)
