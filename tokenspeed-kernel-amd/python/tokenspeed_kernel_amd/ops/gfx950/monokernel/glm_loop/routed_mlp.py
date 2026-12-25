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
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, trace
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


@aggregate
class _Down:
    w2: gl.tensor
    w2_scale: gl.tensor
    down: gl.tensor
    fold: gl.tensor


@gluon.jit
def _chunk(task, tiles, grid):
    # The first tiles % grid CTAs take one extra tile. Number chunks in
    # reverse so the CTAs with two up tiles get the last experts.
    size = tiles // grid
    extra = tiles % grid
    # Subtract min(task, extra) for the longer preceding chunks.
    stop = tiles - task * size - extra + (task < extra) * (extra - task)
    return stop - size - (task < extra), stop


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
def _row_addresses(x, starts, valid):
    """mm.ring_activations for _copy_view."""
    layouts: gl.constexpr = mm._ring_layouts(_BN, _BK, gl.num_warps(), False)
    layout: gl.constexpr = layouts[2]
    gl.static_assert(layouts[5] == gl.SwizzledSharedLayout(8, 1, 16, [1, 0]))
    starts = gl.convert_layout(starts, gl.SliceLayout(1, layout))
    valid = gl.convert_layout(valid, gl.SliceLayout(1, layout))
    row = gl.arange(0, _BM, gl.SliceLayout(1, layout))
    col = gl.arange(0, _BK, gl.SliceLayout(0, layout))
    mask = valid[:, None] & (col < _BK)[None, :]
    return x + starts[:, None] + _banked(row, col, 8), mask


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
def _project(acc, rings, slot, x_slot):
    """mm.ring_block with one scaled conversion per pair of weights."""
    mfma: gl.constexpr = acc.type.layout
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    words, scale = mm._ring_load_weights(rings, slot, _BN, _BK, False)
    layouts: gl.constexpr = mm._mxfp8_weight_layouts(_BN, _BK, gl.num_warps())
    value: gl.constexpr = layouts[0]
    grouped: gl.constexpr = layouts[1]
    scale = gl.convert_layout(scale, gl.SliceLayout(2, grouped))
    zero = gl.zeros([_BN, _BK // 32, 32], gl.uint8, grouped)
    scale = gl.reshape(scale[:, :, None] + zero, [_BN, _BK])
    w = gl.amd.cdna4.scaled_upcast(words, gl.convert_layout(scale, value), gl.bfloat16)
    a = rings[2].index(x_slot).load(dot_a)
    return gl.amd.cdna4.mfma(a, gl.convert_layout(gl.permute(w, (1, 0)), dot_b), acc)


@gluon.jit
def _dot(
    rings, w_at, s_at, x_at, x_mask, count, last, down, first_expert, first_column
):
    """Regular depth-two ring, with hidden quantized at the LDS read."""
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
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [4, 1], [1, 0])
    copies = _copy_view(rings)
    acc = gl.zeros((_BM, _BN), gl.float32, mfma)
    mm.ring_issue_activations(copies, 0, 0, x_at, x_mask, _BK, "")
    gl.amd.cdna4.async_copy.commit_group()
    # Block 23 consumes slot one. Its refill can start down in slot zero.
    for i in range(_H // _BK):
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        if i + 1 < _H // _BK:
            slot = (i + 1) % 2
            mm.ring_issue_weights(
                copies, slot, (i + 1) * _BN, w_at, s_at, _BK, False, False
            )
            mm.ring_issue_activations(copies, slot, i + 1, x_at, x_mask, _BK, "")
        elif last:
            _issue_down(rings, down, 0, first_expert, first_column)
        gl.amd.cdna4.async_copy.commit_group()
        # Only the last strip may include padding. Padded rows never store.
        for j in range(0, count, 4):
            part = rows.index((i % 2) * 4 + j // 4)
            x = part.load(layout)
            _, _, decoded = routed_up._quantize(gl.reshape(x, [4 * _BK // 32, 32]))
            part.store(gl.reshape(decoded, [4, _BK]))
        gl.barrier()
        acc = _project(acc, rings, i % 2, i % 2)
    # The mid flag release drains the final refill before this ring is reused.
    return acc


@gluon.jit
def _epilogue(out, route, gamma, acc, block):
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    col = gl.arange(0, _BN, gl.SliceLayout(0, layout))
    pair = gl.convert_layout(acc, layout).to(gl.bfloat16)
    route = gl.convert_layout(route, gl.SliceLayout(1, layout))
    at = route[:, None] * (2 * _I) + block * _BN + col[None, :]
    gl.store(out.gate_up + at, pair, (route >= 0)[:, None])
    gate, up = gl.split(gl.reshape(pair, [_BM, 32, 2]))
    rows: gl.constexpr = gl.SliceLayout(1, gate.type.layout)
    inter = routed_up.weighted_swiglu(gate, up, gl.convert_layout(gamma, rows))
    codes, scales, decoded = routed_up._quantize(inter)
    r = gl.convert_layout(route, rows)
    group = r * (_I // 32) + block
    n = gl.arange(0, 32, gl.SliceLayout(0, gate.type.layout))
    dest = group[:, None] * 32 + n[None, :]
    gl.store(out.mid_codes + dest, codes, (r >= 0)[:, None])
    gl.store(out.mid_scales + group, scales, r >= 0)
    gl.store(out.mid + dest, decoded, (r >= 0)[:, None], cache_modifier=".wt")


@gluon.jit
def _down_block(rings, slot):
    # Same operands and instruction order as ring_block. Only weights
    # rotate here, so every tile reads the same activation slot.
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    return _project(gl.zeros((_BM, _BN), gl.float32, mfma), rings, slot, 0)


@gluon.jit
def _down_chunk(mb, rings, ops, mid, local, end, start, stop, expert, R: gl.constexpr):
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    col = gl.arange(0, _BN, gl.SliceLayout(0, layout))
    mb.stamp("down", trace.START)
    tile = start
    while tile < stop:
        u = tile // _COLUMNS
        limit = gl.minimum(stop, (u + 1) * _COLUMNS)
        route = routed_up._routes(local, expert).to(gl.int64)
        x_at, x_mask = _row_addresses(mid, route * _I, route >= 0)
        r = gl.convert_layout(route, gl.SliceLayout(1, layout))
        # The first weights arrived during up or the previous segment. Fill
        # the other two slots while the up stage still runs.
        for ahead in gl.static_range(1, 3):
            if tile + ahead < limit:
                slot = (tile + ahead - start) % 3
                _issue_down(rings, ops, slot, expert, tile % _COLUMNS + ahead)
                gl.amd.cdna4.async_copy.commit_group()
        mb.poll_flags("mid_ready", u * 8 + gl.arange(0, 8, lanes))
        gl.barrier()
        mm.ring_issue_activations(_copy_view(rings), 0, 0, x_at, x_mask, _BK, ".cv")
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
        mb.stamp("down", trace.READY)
        for current in range(tile, limit):
            slot = (current - start) % 3
            n = current % _COLUMNS
            # Leave the following tile in flight. On the last iteration
            # there is no newer copy, so wait for the final tile itself.
            if current + 1 < limit:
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
            if (current > tile) & (current + 2 < limit):
                _issue_down(rings, ops, (slot + 2) % 3, expert, n + 2)
                gl.amd.cdna4.async_copy.commit_group()
            elif current + 1 == limit and limit < stop:
                expert = _expert(end, u + 1)
                _issue_down(rings, ops, (slot + 1) % 3, expert, 0)
                gl.amd.cdna4.async_copy.commit_group()
            acc = _down_block(rings, slot)
            # The entire 16 x 8 route tile fits in 1.5 MiB. A global .wt
            # would insert a vmcnt(0) after every store on gfx950.
            gl.static_assert(_BM * _TOP * _H * 2 < 2**31)
            at = r[:, None] * _H + n * _BN + col[None, :]
            gl.amd.cdna4.buffer_store(
                gl.convert_layout(acc, layout).to(gl.bfloat16),
                ops.down,
                at.to(gl.int32),
                mask=(r >= 0)[:, None],
                cache=".wt",
            )
        # One release publishes every column in this expert segment.
        offset = gl.arange(0, 64 * gl.num_warps(), lanes)
        flag = (tile % _COLUMNS + offset) * (R * _TOP) + u
        mb.raise_flags_at("down_ready", flag, offset < limit - tile)
        tile = limit
    mb.stamp("down", trace.END)
