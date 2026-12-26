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

"""Route-direct dynamic MXFP4 experts on RDNA4, using the dense E2M1 dot."""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import (
    _accumulate,
    _quantize,
    _unpack,
    gluon_mm_mxfp4_decode_quantize_gfx120x,
)

# A wave reduces two groups per lane for gate/up, or splits into two, four or
# eight independent rows for down. Neither projection needs a masked K tail.
HIDDEN = 2048
INTERMEDIATE_SIZES = frozenset({128, 256, 512})

# A launch of exactly 2048 waves, as many as the R9700 holds, takes about 10 us
# longer than a slightly larger one. Both projections of one token at I=128
# would launch that many, so every route adds two idle programs.
_IDLE_PROGRAMS = 2


def _gemv_metadata(grid, kernel, args):
    routes, n, k = grid[1], args["N"], args["K"]
    return {
        "name": kernel.name,
        "flops4": 2 * routes * n * k,
        "bytes": routes * (n * k // 2 + n * k // 32 + k + k // 32 + 2 * n),
    }


@gluon.jit(launch_metadata=_gemv_metadata, do_not_specialize=("EXPERTS",))
def gluon_mxfp4_moe_decode_gfx120x(
    A,
    AS,
    W,
    WS,
    Ids,
    Y,
    EXPERTS,
    N: gl.constexpr,
    K: gl.constexpr,
    ROUTES_PER_INPUT: gl.constexpr,
    LANES: gl.constexpr,
    ROWS: gl.constexpr,
):
    """A wave or subwave per output channel, one expert per program.

    ``N`` is a multiple of ``ROWS``, ``K // 32`` a multiple of ``LANES``, and
    ``ROWS == num_warps * (32 // LANES)``: a wave holds ``32 // LANES`` rows.
    Programs past row ``N`` are idle.
    """
    if gl.program_id(0) * ROWS >= N:
        return
    L: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [32 // LANES, LANES, 1], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    GL: gl.constexpr = gl.SliceLayout(2, L)
    WL: gl.constexpr = gl.SliceLayout(0, L)
    route = gl.program_id(1).to(gl.int64)
    expert = gl.load(Ids + route)
    valid = (expert >= 0) & (expert < EXPERTS)
    # Validate the ID at its own width before it becomes an offset. Mask the
    # result instead of multiplying by zero: a NaN read through the
    # substitute expert must not escape.
    expert = gl.where(valid, expert, 0).to(gl.int64)
    w = W + expert * (N * (K // 8))
    ws = WS + expert * (N * (K // 32))
    token = route // ROUTES_PER_INPUT
    a = A + token * (K // 4)
    a_scale = AS + token * (K // 32)
    rows = gl.program_id(0) * ROWS + gl.arange(0, ROWS, gl.SliceLayout(1, GL))
    groups = gl.arange(0, K // 32, gl.SliceLayout(0, GL))
    word_groups = gl.convert_layout(groups, gl.SliceLayout(1, WL))
    words = word_groups[:, None] * 4 + gl.arange(0, 4, gl.SliceLayout(0, WL))[None, :]
    packed = gl.load(w + rows[:, None, None] * (K // 8) + words[None, :, :])
    scales = gl.load(ws + rows[:, None] * (K // 32) + groups[None, :])
    lo, hi = _unpack(packed.to(gl.uint32))
    acc = gl.full((ROWS, K // 32), 0, gl.float32, GL)
    acc = _accumulate(
        a,
        a_scale,
        0,
        words,
        groups,
        lo,
        hi,
        scales.to(gl.int32),
        acc,
        K,
        K // 4,
        K // 32,
    )
    gl.store(Y + route * N + rows, gl.where(valid, gl.sum(acc, 1), 0.0))


def _swiglu_metadata(grid, kernel, args):
    values = grid[0] * args["WIDTH"]
    return {"name": kernel.name, "bytes": 5 * values + values // 32}


@gluon.jit(launch_metadata=_swiglu_metadata)
def gluon_mxfp4_moe_decode_swiglu_quantize_gfx120x(GateUp, A, AS, WIDTH: gl.constexpr):
    """Requantize a route immediately after the two BF16 SwiGLU roundings."""
    L: gl.constexpr = gl.BlockedLayout([1, 1, 8], [8, 4, 1], [1, 1, 1], [2, 1, 0])
    WL: gl.constexpr = gl.SliceLayout(2, L)
    route = gl.program_id(0).to(gl.int64)
    groups = gl.arange(0, WIDTH // 32, gl.SliceLayout(1, WL))
    words = groups[:, None] * 4 + gl.arange(0, 4, gl.SliceLayout(0, WL))[None, :]
    lanes = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, L)))
    offsets = words[:, :, None] * 8 + lanes[None, None, :]
    row = GateUp + route * (2 * WIDTH)
    gate = gl.load(row + offsets).to(gl.float32)
    up = gl.load(row + WIDTH + offsets)
    silu = (gate * (1.0 / (1.0 + gl.exp(-gate)))).to(gl.bfloat16)
    act = (silu * up).to(gl.bfloat16)
    packed, scales = _quantize(act.to(gl.float32))
    lo, hi = _unpack(packed)
    out = A + route * (WIDTH // 4)
    gl.store(out + words, lo)
    gl.store(out + WIDTH // 8 + words, hi)
    gl.store(AS + route * (WIDTH // 32) + groups, scales.to(gl.uint8))


def launch_gluon_mxfp4_moe_decode_gfx120x(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    """Run validated linear MXFP4 banks without sorting the selected routes.

    Args:
        x: BF16 input [tokens, hidden] with unit inner stride.
        w13: Contiguous packed E2M1 [experts, 2 * intermediate, hidden / 2],
            gate rows first.
        w13_scale: Contiguous E8M0 [experts, 2 * intermediate, hidden / 32].
        w2: Contiguous packed E2M1 [experts, hidden, intermediate / 2].
        w2_scale: Contiguous E8M0 [experts, hidden, intermediate / 32].
        topk_ids: Local int32 or int64 expert IDs [tokens, top_k].

    Returns:
        Unweighted BF16 [tokens * top_k, hidden] in token/slot order.
        Invalid IDs produce zero rows.
    """
    tokens, hidden = x.shape
    experts, twice_i, _ = w13.shape
    intermediate = twice_i // 2
    if hidden != HIDDEN or intermediate not in INTERMEDIATE_SIZES:
        raise ValueError(f"Unsupported MXFP4 decode widths: {hidden}, {intermediate}")
    # The kernels load without masks, so every operand must have its full shape.
    if (
        x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or topk_ids.ndim != 2
        or topk_ids.shape[0] != tokens
        or w13.shape != (experts, 2 * intermediate, hidden // 2)
        or w13_scale.shape != (experts, 2 * intermediate, hidden // 32)
        or w2.shape != (experts, hidden, intermediate // 2)
        or w2_scale.shape != (experts, hidden, intermediate // 32)
    ):
        raise ValueError("MXFP4 decode operands have inconsistent shapes")
    if topk_ids.dtype not in (torch.int32, torch.int64) or any(
        t.dtype != torch.uint8 or not t.is_contiguous()
        for t in (w13, w13_scale, w2, w2_scale)
    ):
        raise TypeError(
            "MXFP4 decode expects int32 or int64 IDs and contiguous uint8 banks"
        )
    # The shared quantize kernel offsets its output rows in int32.
    if tokens * (hidden // 4) >= 2**31:
        raise ValueError("Too many rows for the MXFP4 decode quantizer")
    ids = topk_ids.contiguous()
    routes = ids.numel()

    def project(a, a_scale, weight, scale, routes_per_input):
        n, k = weight.shape[1], weight.shape[2] * 2
        # A wave reduces 32 // lanes output rows: one at the gate/up width,
        # two, four or eight at the down widths.
        lanes = min(32, k // 32)
        warps = 4
        rows = warps * (32 // lanes)
        y = x.new_empty((routes, n))
        gluon_mxfp4_moe_decode_gfx120x[(n // rows + _IDLE_PROGRAMS, routes)](
            a,
            a_scale,
            weight.view(torch.int32),
            scale,
            ids,
            y,
            experts,
            n,
            k,
            routes_per_input,
            lanes,
            rows,
            num_warps=warps,
        )
        return y

    # Each token's routes share the same expanded input; after SwiGLU
    # each route has its own input to the down projection.
    a = x.new_empty((tokens, hidden // 4), dtype=torch.int32)
    a_scale = x.new_empty((tokens, hidden // 32), dtype=torch.uint8)
    groups = 16
    gluon_mm_mxfp4_decode_quantize_gfx120x[(hidden // (32 * groups), tokens)](
        x,
        a,
        a_scale,
        x.stride(0),
        hidden,
        hidden // 4,
        hidden // 32,
        groups,
        num_warps=2,
    )
    gate_up = project(a, a_scale, w13, w13_scale, ids.shape[1])
    act = x.new_empty((routes, intermediate // 4), dtype=torch.int32)
    act_scale = x.new_empty((routes, intermediate // 32), dtype=torch.uint8)
    gluon_mxfp4_moe_decode_swiglu_quantize_gfx120x[(routes,)](
        gate_up, act, act_scale, intermediate, num_warps=1
    )
    return project(act, act_scale, w2, w2_scale, 1)
