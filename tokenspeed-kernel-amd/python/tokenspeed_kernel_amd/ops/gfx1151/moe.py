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


"""RDNA 3.5 expert projections on linear checkpoint weights."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


def _metadata(grid, kernel, args):
    return {"name": kernel.name}


def _projection_metadata(grid, kernel, args):
    # Logical work for all routed rows. The distinct weight footprint is
    # an upper bound because reading the actual counts would synchronize.
    rows = args["num_routes"]
    n, k = args["N"], args["K"]
    experts = min(rows, args["E"])
    packed = args["W"].dtype == torch.uint8
    weights = n * k // 2 + n * (k // 32) if packed else n * k
    if args.get("SPLIT", False):
        output = rows * n * (k // 128) * 4
    else:
        output = rows * (n // 2 if args.get("GATED", False) else n) * 2
        if not packed:
            weights += 4 * (n // 128) * (k // 128)
    return {
        "name": kernel.name,
        "flops16": 2 * rows * n * k,
        "bytes": args["X"].nbytes + experts * weights + output,
    }


@gluon.jit(launch_metadata=_metadata, do_not_specialize=["num_routes"])
def _group_routes(ids, counts, routes, num_routes, EXPERTS: gl.constexpr):
    # Row order within an expert is immaterial. Both projections scatter
    # by original slot, so the combine always sums in top-k order.
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [2], [0])
    r = gl.program_id(0) * 64 + gl.arange(0, 64, layout=layout)
    expert = gl.load(ids + r, mask=r < num_routes, other=-1)
    valid = (expert >= 0) & (expert < EXPERTS)
    expert = gl.where(valid, expert, 0).to(gl.int32)
    pos = gl.atomic_add(counts + expert, 1, mask=valid, sem="relaxed")
    gl.store(routes + expert * num_routes + pos, r, mask=valid)


@gluon.jit(launch_metadata=_metadata)
def _allocate_tiles(counts, tiles, EXPERTS: gl.constexpr):
    # Reserve consecutive work for each expert so adjacent waves can
    # share the same weight columns through cache across different rows.
    expert = gl.program_id(0)
    n = gl.cdiv(gl.load(counts + expert), 16)
    if n == 0:
        return
    first = gl.atomic_add(counts + EXPERTS, n, sem="relaxed")
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    for i in range(0, n, 32):
        group = i + gl.arange(0, 32, layout=layout)
        gl.store(tiles + first + group, ((expert + 1) << 16) | group, mask=group < n)


@gluon.jit
def _group(
    IDs, Counts, Tiles, num_routes, tile, col, width: gl.constexpr, XL: gl.constexpr
):
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, XL))
    if Tiles is None:
        expert = gl.load(IDs + tile)
        # A wave already computes 16 rows. Let the first occurrence of
        # an expert in this window project all its rows with one weight load.
        routes = (tile // 16) * 16 + row
        match = gl.load(IDs + routes, mask=routes < num_routes, other=-1) == expert
        earlier = gl.max(((routes < tile) & match).to(gl.int32), 0)
        expert = gl.where(earlier != 0, -1, expert)
        valid = match
    else:
        work = gl.load(Tiles + tile)
        expert = (work >> 16) - 1
        count = gl.load(Counts + expert, mask=work != 0, other=0)
        groups = gl.maximum(1, gl.cdiv(count, 16))
        local = (work & 65535) * width + col
        col = local // groups
        pos = (local - col * groups) * 16 + row
        valid = pos < count
        routes = gl.load(IDs + expert * num_routes + pos, mask=valid, other=0)
    return expert, routes, valid, col


@gluon.jit(launch_metadata=_metadata)
def _combine_routes(
    values, weights, out, TOP: gl.constexpr, H: gl.constexpr, ids, E: gl.constexpr
):
    L: gl.constexpr = gl.BlockedLayout([4], [32], [1], [0])
    row = gl.program_id(1).to(gl.int64)
    cols = gl.program_id(0) * 128 + gl.arange(0, 128, layout=L)
    acc = gl.full((128,), 0.0, gl.float32, L)
    for j in range(TOP):
        slot = row * TOP + j
        if ids is None:
            x = gl.load(values + slot * H + cols)
        else:
            # FP8 skips writes for dropped routes, including on graph replay.
            expert = gl.load(ids + slot)
            valid = (expert >= 0) & (expert < E)
            x = gl.load(values + slot * H + cols, valid, 0.0)
        w = gl.load(weights + slot)
        acc += x.to(gl.float32) * w
    gl.store(out + row * H + cols, acc)


def route_limit(experts: int, width: int, hidden: int) -> int:
    """Bound 32-bit offsets and cap route, gate/up and output scratch in bytes."""
    if not 32 <= experts <= 512 or min(width, hidden) <= 0 or width * hidden >= 2**31:
        return 0
    return min(64 * experts, 16384, 2**24 // width, 2**25 // hidden)


def _check_inputs(x, w13, s13, w2, s2, weights, ids, *, packed: bool):
    rows, hidden = x.shape
    experts, width, k = w13.shape
    intermediate = width // 2
    # The standalone entry points also accept calls without a registry plan.
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or any(t.device != x.device for t in (w13, s13, w2, s2, weights, ids))
        or not all(t.is_contiguous() for t in (x, w13, s13, w2, s2))
        or ids.ndim != 2
        or ids.shape[0] != rows
        or ids.dtype not in (torch.int32, torch.int64)
        or weights.shape != ids.shape
        or not weights.is_floating_point()
        or not 0 < ids.numel() <= route_limit(experts, width, hidden)
        or hidden % 128
        or width % (128 if packed else 256)
    ):
        raise ValueError("Unsupported gfx1151 MoE operands or route count")

    pack, block_n, block_k = (2, 1, 32) if packed else (1, 128, 128)
    if (
        w13.dtype != (torch.uint8 if packed else torch.float8_e4m3fn)
        or s13.dtype != (torch.uint8 if packed else torch.float32)
        or w2.dtype != w13.dtype
        or s2.dtype != s13.dtype
        or k != hidden // pack
        or w2.shape != (experts, hidden, intermediate // pack)
        or s13.shape != (experts, width // block_n, hidden // block_k)
        or s2.shape != (experts, hidden // block_n, intermediate // block_k)
    ):
        raise ValueError("Incompatible gfx1151 MoE weights or scales")


def _direct_rows(experts: int, top: int) -> int:
    return min(4, experts // (8 * top))


def _plan(ids: torch.Tensor, experts: int, *, force_grouped: bool):
    ids = ids.contiguous()
    n = ids.numel()
    if not force_grouped and ids.shape[0] <= _direct_rows(experts, ids.shape[1]):
        return ids, None, None, n
    # Each active expert gets one tile. Every additional tile needs at
    # least 16 more routes. The caller caps experts * n at 512 * 16384.
    capacity = min(n, experts + (n - 1) // 16)
    meta = ids.new_zeros(experts + 1 + capacity, dtype=torch.int32)
    counts = meta[: experts + 1]
    tiles = meta[experts + 1 :]
    routes = ids.new_empty((experts, n), dtype=torch.int32)
    _group_routes[(triton.cdiv(n, 64),)](ids, counts, routes, n, experts, num_warps=2)
    _allocate_tiles[(experts,)](counts, tiles, experts, num_warps=1)
    return routes, counts, tiles, capacity


def _finish(
    x: torch.Tensor,
    routes: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor | None,
    experts: int,
) -> torch.Tensor:
    out = torch.empty_like(x)
    _combine_routes[(x.shape[1] // 128, x.shape[0])](
        routes,
        weights.contiguous(),
        out,
        weights.shape[1],
        x.shape[1],
        ids,
        experts,
        num_warps=1,
    )
    return out


@gluon.jit
def _silu(x):
    return x * (1.0 / (1.0 + gl.exp(-x)))


@gluon.jit(launch_metadata=_metadata)
def gluon_mxfp4_moe_quantize_gfx1151(
    x,
    y,
    K: gl.constexpr,
    GATED: gl.constexpr,
    BLOCK: gl.constexpr,
    IDs,
    Out,
    E: gl.constexpr,
    H: gl.constexpr,
):
    L: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    row = gl.program_id(1).to(gl.int64)
    group = gl.arange(0, BLOCK // 32, layout=gl.SliceLayout(1, L))
    i = gl.arange(0, 32, layout=gl.SliceLayout(0, L))
    cols = gl.program_id(0) * BLOCK + 32 * group[:, None] + i[None, :]
    if GATED:
        if IDs is not None:
            # Each route owns one row of Out. Invalid routes have no gate/up
            # values and no down projection. Clear their output here instead
            # of zeroing both projections for every route.
            expert = gl.load(IDs + row)
            if (expert < 0) | (expert >= E):
                for j in range(0, H, K):
                    gl.store(Out + row * H + j + cols, 0.0, mask=j + cols < H)
                return
        g = gl.load(x + row * (2 * K) + cols).to(gl.float32)
        u = gl.load(x + row * (2 * K) + K + cols)
        xval = (_silu(g).to(gl.bfloat16) * u).to(gl.bfloat16)
    else:
        xval = gl.load(x + row * K + cols)
    # Nearest-even E2M1 on a shared Quark scale, expanded once for
    # all column tiles. The scale-zero group maps to signed zero.
    xf = xval.to(gl.float32)
    peak = gl.max(gl.abs(xf), 1)
    e = ((peak.to(gl.uint32, bitcast=True) + 0x200000) >> 23).to(gl.int32) - 2
    s = (gl.clamp(e, 0, 254) << 23).to(gl.float32, bitcast=True)
    z = xf * gl.where(s > 0, 1.0 / s, 0.0)[:, None]
    bits = z.to(gl.int32, bitcast=True)
    exp = (bits >> 23) & 255
    frac = bits & 0x7FFFFF
    # AMD masks variable shifts to five bits. Saturate the shift so tiny
    # activations round to zero instead of wrapping back to a nonzero code.
    shift = gl.clamp(126 - exp, 0, 31)
    denorm = (0x400000 | (frac >> 1)) >> shift
    mant = gl.where(exp < 127, denorm, frac)
    raw = ((gl.maximum(exp, 126) - 126) << 2) | (mant >> 21)
    inc = (raw & 1) & (((raw >> 1) & 1) | ((mant & 0x1FFFFF) != 0))
    code = gl.minimum((raw + inc) >> 1, 7)
    value = gl.where(
        code < 2, code * 0.5, ((code + 252) << 22).to(gl.float32, bitcast=True)
    )
    signed = gl.where(bits < 0, -value, value)
    gl.store(y + row * K + cols, signed * s[:, None])


@gluon.jit
def _unpack_mxfp4(packed, scale):
    # E2M1 and IEEE half have the same low-end spacing after rescaling.
    # Shift each nibble into the bottom exponent and top fraction bit.
    raw = packed.to(gl.uint16)
    lo = ((raw & 7) << 9) | ((raw & 8) << 12)
    hi = ((raw & 112) << 5) | ((raw & 128) << 8)
    u = lo.to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32) * 16384.0
    v = hi.to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32) * 16384.0
    f = gl.maximum(scale.to(gl.int32) << 23, 0x400000).to(gl.float32, bitcast=True)
    f = gl.where(scale == 255, float("nan"), f)
    a0 = (
        ((u * f).to(gl.uint32, bitcast=True) >> 16)
        .to(gl.uint16)
        .to(gl.bfloat16, bitcast=True)
    )
    a1 = (
        ((v * f).to(gl.uint32, bitcast=True) >> 16)
        .to(gl.uint16)
        .to(gl.bfloat16, bitcast=True)
    )
    return gl.join(a0, a1)


@gluon.jit(launch_metadata=_projection_metadata, do_not_specialize=["num_routes"])
def gluon_mxfp4_moe_apply_gfx1151(
    X,
    W,
    S,
    IDs,
    Counts,
    Tiles,
    Out,
    num_routes,
    E: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    TOP: gl.constexpr,
    BK: gl.constexpr,
):
    BLOCK_N: gl.constexpr = 16 if Tiles is None else 32
    WAVES: gl.constexpr = BLOCK_N // 16
    # Put the expanded weights on the left of WMMA. This keeps the
    # short-batch projection in registers without transposing the checkpoint.
    WM: gl.constexpr = gl.amd.AMDWMMALayout(1, False, [] if Tiles is None else [[1, 0]])
    WA: gl.constexpr = gl.DotOperandLayout(0, WM, 16)
    XB: gl.constexpr = gl.DotOperandLayout(1, WM, 16)
    # The gate/up input is shared by TOP routes. Read its 256-channel
    # block across a wave. Down consumes a distinct row for each route.
    XT: gl.constexpr = (32 if TOP > 1 and BK == 256 else 16) if Tiles is None else 8
    XL: gl.constexpr = gl.BlockedLayout([1, 8], [32 // XT, XT], [WAVES, 1], [1, 0])
    VEC: gl.constexpr = 16 if Tiles is None else 8
    WL: gl.constexpr = gl.BlockedLayout([1, VEC], [8, 4], [WAVES, 1], [1, 0])
    expert, routes, valid, pid = _group(
        IDs,
        Counts,
        Tiles,
        num_routes,
        gl.program_id(0 if Tiles is None else 1),
        gl.program_id(1 if Tiles is None else 0),
        N // BLOCK_N,
        XL,
    )
    if (expert < 0) | (expert >= E):
        return
    first = pid * BLOCK_N
    wn = first + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, WL))
    wk = gl.arange(0, BK // 2, layout=gl.SliceLayout(0, WL))
    xk = gl.arange(0, BK, layout=gl.SliceLayout(0, XL))
    W += expert.to(gl.int64) * N * (K // 2)
    S += expert.to(gl.int64) * N * (K // 32)
    src = (routes // TOP).to(gl.int64)
    acc = gl.full((BLOCK_N, 16), 0.0, gl.float32, WM)
    for k in range(0, K, BK):
        # Only grouped experts revisit a weight tile across row groups.
        packed = gl.load(
            W + wn[:, None] * (K // 2) + k // 2 + wk[None, :],
            cache_modifier=".cg" if Tiles is None else "",
        )
        scale = gl.load(S + wn[:, None] * (K // 32) + k // 32 + wk[None, :] // 16)
        vals = gl.load(
            X + src[:, None] * K + k + xk[None, :], mask=valid[:, None], other=0.0
        )
        w = gl.reshape(_unpack_mxfp4(packed, scale), (BLOCK_N, BK))
        a = gl.convert_layout(w, WA)
        b = gl.convert_layout(gl.permute(vals, (1, 0)), XB)
        acc = gl.amd.rdna3.wmma(a, b, acc)
    col = first + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, WM))
    row = gl.convert_layout(routes, gl.SliceLayout(0, WM))
    mask = gl.convert_layout(valid, gl.SliceLayout(0, WM))
    gl.store(
        Out + row[None, :].to(gl.int64) * N + col[:, None], acc, mask=mask[None, :]
    )


def launch_gluon_mxfp4_moe_apply_gfx1151(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    """Project BF16 rows with linear MXFP4 experts and return the weighted BF16 sum."""
    _check_inputs(x, w13, s13, w2, s2, weights, ids, packed=True)
    e, n, _ = w13.shape
    ids = ids.contiguous()
    routes, counts, tiles, rows = _plan(ids, e, force_grouped=False)
    gate = x.new_empty((ids.numel(), n))
    out = x.new_empty((ids.numel(), x.shape[1]))
    for a, w, s, y, r, gated in (
        (x, w13, s13, gate, ids.shape[1], False),
        (gate, w2, s2, out, 1, True),
    ):
        _, n, half = w.shape
        k = half * 2
        rounded = x.new_empty((a.shape[0], k))
        block = 256 if k % 256 == 0 else 128 if k % 128 == 0 else 64
        quant_block = min(128, block)
        gluon_mxfp4_moe_quantize_gfx1151[(k // quant_block, a.shape[0])](
            a,
            rounded,
            k,
            gated,
            quant_block,
            IDs=ids if gated else None,
            Out=out if gated else None,
            E=e,
            H=x.shape[1],
            num_warps=1,
        )
        waves = 1 if tiles is None else 2
        cols = n // (16 * waves)
        # Interleave skipped duplicate routes with active work in short batches.
        grid = (rows, cols) if tiles is None else (cols, rows)
        gluon_mxfp4_moe_apply_gfx1151[grid](
            rounded,
            w,
            s,
            routes,
            counts,
            tiles,
            y,
            ids.numel(),
            e,
            n,
            k,
            r,
            block,
            num_warps=waves,
            num_stages=1,
        )
    return _finish(x, out, weights, ids=None, experts=0)


@gluon.jit
def _gate(acc, up, ALPHA: gl.constexpr, LIMIT: gl.constexpr, BETA: gl.constexpr):
    if LIMIT is not None:
        acc = gl.minimum(acc, LIMIT)
        up = gl.clamp(up, -LIMIT, LIMIT)
    return acc * (1.0 / (1.0 + gl.exp(-ALPHA * acc))) * (up + BETA)


@gluon.jit(launch_metadata=_projection_metadata, do_not_specialize=["num_routes"])
def gluon_fp8_moe_apply_gfx1151(
    X,
    W,
    S,
    IDs,
    Counts,
    Tiles,
    Out,
    num_routes,
    E: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    TOP: gl.constexpr,
    GATED: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    BETA: gl.constexpr,
    SPLIT: gl.constexpr,
):
    WM: gl.constexpr = gl.amd.AMDWMMALayout(1, False, [])
    XA: gl.constexpr = gl.DotOperandLayout(0, WM, 16)
    WB: gl.constexpr = gl.DotOperandLayout(1, WM, 16)
    XT: gl.constexpr = 16 if Tiles is None else 8
    XL: gl.constexpr = gl.BlockedLayout([1, 8], [32 // XT, XT], [1, 1], [1, 0])
    WL: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [1, 1], [1, 0])
    first_task = gl.program_id(0)
    if SPLIT:
        width: gl.constexpr = (N // 16) * (K // 128)
        end = first_task + 1
    else:
        width: gl.constexpr = N // 32 if GATED else N // 16
        end = gl.load(Counts + E) * width
    for task in range(first_task, end, gl.num_programs(0)):
        expert, routes, valid, pid = _group(
            IDs, Counts, Tiles, num_routes, task // width, task % width, width, XL
        )
        if (expert >= 0) & (expert < E):
            if SPLIT:
                first = pid // (K // 128) * 16
                start = pid % (K // 128)
                stop = start + 1
            else:
                first = pid * 16
                start = 0
                stop = K // 128
            wn = first + gl.arange(0, 16, layout=gl.SliceLayout(1, WL))
            wk = gl.arange(0, 128, layout=gl.SliceLayout(0, WL))
            xk = gl.arange(0, 128, layout=gl.SliceLayout(0, XL))
            weight = W + expert.to(gl.int64) * N * K
            scales = S + (expert.to(gl.int64) * (N // 128) + first // 128) * (K // 128)
            src = (routes // TOP).to(gl.int64)
            acc = gl.full((16, 16), 0.0, gl.float32, WM)
            up = gl.full((16, 16), 0.0, gl.float32, WM)
            for j in range(start, stop):
                w_ptr = weight + wn[:, None] * K + j * 128 + wk[None, :]
                w = gl.load(w_ptr, cache_modifier=".cg" if SPLIT else "").to(
                    gl.bfloat16
                )
                x = gl.load(
                    X + src[:, None] * K + j * 128 + xk[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                a = gl.convert_layout(x, XA)
                b = gl.convert_layout(gl.permute(w, (1, 0)), WB)
                zero = gl.full((16, 16), 0.0, gl.float32, WM)
                partial = gl.amd.rdna3.wmma(a, b, zero)
                if SPLIT:
                    acc = partial
                else:
                    acc += partial * gl.load(scales + j)
                    if GATED:
                        w_up = gl.load(w_ptr + (N // 2) * K).to(gl.bfloat16)
                        bu = gl.convert_layout(gl.permute(w_up, (1, 0)), WB)
                        up += gl.amd.rdna3.wmma(a, bu, zero) * gl.load(
                            scales + (N // 256) * (K // 128) + j
                        )
            col = first + gl.arange(0, 16, layout=gl.SliceLayout(0, WM))
            row = gl.convert_layout(routes, gl.SliceLayout(1, WM)).to(gl.int64)
            mask = gl.convert_layout(valid, gl.SliceLayout(1, WM))
            if SPLIT:
                gl.store(
                    Out + (row[:, None] * (K // 128) + start) * N + col[None, :],
                    acc,
                    mask=mask[:, None],
                )
            else:
                if GATED:
                    acc = _gate(acc, up, ALPHA, LIMIT, BETA)
                WIDTH: gl.constexpr = N // 2 if GATED else N
                gl.store(
                    Out + row[:, None] * WIDTH + col[None, :], acc, mask=mask[:, None]
                )


@gluon.jit(launch_metadata=_metadata)
def gluon_fp8_moe_reduce_gfx1151(
    P,
    S,
    IDs,
    Out,
    E: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    GATED: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    BETA: gl.constexpr,
):
    L: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    row = gl.program_id(1).to(gl.int64)
    expert = gl.load(IDs + row)
    if (expert < 0) | (expert >= E):
        return
    tile = gl.program_id(0)
    col = tile * 128 + gl.arange(0, 128, layout=L)
    S += (expert.to(gl.int64) * (N // 128) + tile) * (K // 128)
    acc = gl.full((128,), 0.0, gl.float32, L)
    up = gl.full((128,), 0.0, gl.float32, L)
    for j in gl.static_range(K // 128):
        p = P + (row * (K // 128) + j) * N + col
        acc += gl.load(p) * gl.load(S + j)
        if GATED:
            up += gl.load(p + N // 2) * gl.load(S + (N // 256) * (K // 128) + j)
    if GATED:
        acc = _gate(acc, up, ALPHA, LIMIT, BETA)
    WIDTH: gl.constexpr = N // 2 if GATED else N
    gl.store(Out + row * WIDTH + col, acc)


def launch_gluon_fp8_moe_apply_gfx1151(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    alpha: float,
    limit: float | None,
    beta: float,
    *,
    warm_variants: bool,
) -> torch.Tensor:
    """Project BF16 rows with linear FP8 experts and return the weighted BF16 sum."""
    _check_inputs(x, w13, s13, w2, s2, weights, ids, packed=False)
    e, n, h = w13.shape
    ids = ids.contiguous()
    # Split K on 128-channel scale boundaries with at most 8 MiB of
    # FP32 workspace. The down projection needs half as many partials.
    split_limit = min(128, 2**21 // ((h // 128) * n)) if max(h, n // 2) <= 4096 else 0
    split = ids.numel() <= split_limit
    # Split-K repeats a weight load in every 16-route window. Group
    # across windows once, before projecting either matrix.
    top = ids.shape[1]
    direct_rows = min(_direct_rows(e, top), 16 // top)
    if warm_variants and not split:
        # Warm the first grouped split-K batch, if it fits.
        grouped = direct_rows + 1
        if grouped * top <= split_limit:
            launch_gluon_fp8_moe_apply_gfx1151(
                x[:grouped],
                w13,
                s13,
                w2,
                s2,
                weights[:grouped],
                ids[:grouped],
                alpha,
                limit,
                beta,
                warm_variants=False,
            )
    inter = x.new_empty((ids.numel(), n // 2))
    out = x.new_empty((ids.numel(), h))
    routes, counts, tiles, rows = _plan(
        ids, e, force_grouped=not split or ids.shape[0] > direct_rows
    )
    if split:
        scratch = x.new_empty((ids.numel(), h // 128, n), dtype=torch.float32)
    for a, w, s, y, r, gated in (
        (x, w13, s13, inter, ids.shape[1], True),
        (inter, w2, s2, out, 1, False),
    ):
        _, n, k = w.shape
        # Keep the grouped grid resident across expert boundaries. The
        # number of useful tiles is produced on device by _allocate_tiles.
        grid = (
            rows * (n // 16) * (k // 128)
            if split
            else (240 if ids.numel() <= 1024 else 320)
        )
        gluon_fp8_moe_apply_gfx1151[(grid,)](
            a,
            w,
            s,
            routes,
            counts,
            tiles,
            scratch if split else y,
            ids.numel(),
            e,
            n,
            k,
            r,
            gated,
            alpha,
            limit,
            beta,
            split,
            num_warps=1,
            num_stages=1,
        )
        if split:
            gluon_fp8_moe_reduce_gfx1151[(y.shape[1] // 128, ids.numel())](
                scratch, s, ids, y, e, n, k, gated, alpha, limit, beta, num_warps=4
            )
    return _finish(x, out, weights, ids, e)
