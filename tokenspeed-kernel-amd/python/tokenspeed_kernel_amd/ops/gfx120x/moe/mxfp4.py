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

"""Dynamic MXFP4 experts on RDNA4, one program per block of an expert's routes.

A program multiplies up to 32 routes with the expert's gate and up rows, applies
SiLU, requantizes in shared memory and multiplies with the down rows, so it
reads the expert's weights once. Terms used below: a *group* is the 32 values
that share an E8M0 scale; a *line* is eight groups of packed weights, 128 bytes.
"""

import torch
from tokenspeed_kernel_amd._extern import arithmetic_fence, extern_compile_options
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import (
    _perm,
    _quantize,
    _unpack,
    gluon_mm_mxfp4_decode_quantize_gfx120x,
)

# A wave computes 32 columns, one group of the intermediate values, so I // 32
# waves compute an expert's gate and up rows together.
INTERMEDIATE_SIZES = frozenset({128, 256, 512})
# The quantizer takes 512 values per program, and the down projection runs in
# steps of I columns. The sizes are listed because only a list keeps a plan that
# leaves its hidden size open on the portable experts.
HIDDEN_SIZES = frozenset(range(512, 8193, 512))
# The most routes that a program computes.
BLOCK_ROUTES = 32
# HIP limits the second grid dimension, which counts the quantizer's rows.
_MAX_GRID_ROWS = 65535


def _launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and tensor traffic to Proton."""
    routes, experts = args["num_routes"], args["EXPERTS"]
    hidden, width = args["H"], args["I"]
    weights = 3 * hidden * width
    return {
        "name": kernel.name,
        "flops4": 2 * routes * weights,
        "bytes": min(experts, routes) * weights * 17 // 32 + routes * hidden * 97 // 32,
    }


@gluon.constexpr_function
def _count_slots(experts):
    return max(32, 1 << (experts - 1).bit_length())


@gluon.constexpr_function
def _staged_lines(hidden, rows, warps):
    """Lines of the activations in shared memory at a time.

    Up to 32 KiB, or 16 KiB for four waves, of which more programs run at once.
    """
    lines = hidden // 256
    return min(min(16 * warps, 128) // rows, lines & -lines)


@gluon.constexpr_function
def _result_layout(rows, warps):
    """``[rows, 32 * warps]``: a wave holds all rows of 32 adjacent columns."""
    return gl.amd.AMDWMMALayout(
        version=2,
        transposed=False,
        warp_bases=[(0, 2 << i) for i in range(warps.bit_length() - 1)],
        reg_bases=[(0, 1), (1, 0)] if rows == 32 else [(0, 1)],
        instr_shape=[16, 16, 16],
    )


@gluon.constexpr_function
def _weight_layout(warps):
    """``[word, byte, column]`` of a group's 16 packed bytes per column.

    A lane holds two words of one column, each once. With the bytes folded into
    the words, this is the layout of the WMMA's right operand.
    """
    return gl.DistributedLinearLayout(
        reg_bases=[[0, 1, 0], [0, 2, 0], [1, 0, 0], [0, 0, 16]],
        lane_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [2, 0, 0]],
        warp_bases=[[0, 0, 32 << i] for i in range(warps.bit_length() - 1)],
        block_bases=[],
        shape=[4, 4, 32 * warps],
    )


@gluon.constexpr_function
def _word_layout(words, warps):
    """``[words, 4]`` bytes, one word per lane and register."""
    return gl.BlockedLayout(
        [max(1, words // (32 * warps)), 4], [32, 1], [warps, 1], [1, 0]
    )


@gluon.constexpr_function
def _value_layout(rows, columns):
    """Shared int8 rows with 8 bytes in between: 16 rows use different banks."""
    return gl.PaddedSharedLayout.with_identity_for(
        [[columns, 8]], [rows, columns], [1, 0]
    )


@gluon.constexpr_function
def _scale_layout(rows, columns):
    """Shared FP32 scales, contiguous over the rows and not padded."""
    return gl.PaddedSharedLayout.with_identity_for(
        [[1 << 16, 1]], [rows, columns], [0, 1]
    )


@gluon.jit
def _pow2(exponent):
    """The FP32 value of an E8M0 scale; its exponent field is the byte."""
    return (exponent.to(gl.uint32) << 23).to(gl.float32, bitcast=True)


@gluon.jit
def _signed_e2m1_x2(codes):
    """The E2M1 code in each byte (upper half zero) as int8, times two.

    ``v_perm_b32`` looks up the selectors 0 to 7 in a table and returns a
    constant for 8 to 15. The first table serves the codes without a sign, the
    second those with one, whose sign bit is flipped. Each table is stored XORed
    with the constants that the other one returns, so the XOR of both lookups is
    the value.
    """
    positive = _perm(0xF3F7F904, 0x030201FF, codes)
    negative = _perm(0x0B0705FC, 0x0201FF00, codes ^ 0x08080808)
    return positive ^ negative


@gluon.jit
def _block_routes(
    RouteCounts, block, EXPERTS: gl.constexpr, BLOCK_ROUTES: gl.constexpr
):
    """Expert, first route and route count of the ``block``-th block of routes.

    Blocks hold up to ``BLOCK_ROUTES`` routes of one expert and are numbered
    expert by expert. Past the last block, the expert is not below ``EXPERTS``.
    """
    SLOTS: gl.constexpr = _count_slots(EXPERTS)
    # Every wave reads all counts.
    L: gl.constexpr = gl.SliceLayout(
        0,
        gl.BlockedLayout([1, SLOTS // 32], [1, 32], [gl.num_warps(), 1], [1, 0]),
    )
    index = gl.arange(0, SLOTS, L)
    counts = gl.load(RouteCounts + index, mask=index < EXPERTS, other=0)
    ends = gl.cumsum((counts + BLOCK_ROUTES - 1) // BLOCK_ROUTES, 0)
    before = ends <= block
    expert = gl.sum(before.to(gl.int32), 0)
    first = (block - gl.max(gl.where(before, ends, 0), 0)) * BLOCK_ROUTES
    count = gl.sum(gl.where(index == expert, counts, 0), 0) - first
    return expert, first, gl.minimum(count, BLOCK_ROUTES)


@gluon.jit
def _load_line(
    words,
    scales,
    index,
    INNER: gl.constexpr,
    INNER_WORDS: gl.constexpr,
    OUTER_WORDS: gl.constexpr,
    GROUPS: gl.constexpr,
):
    """``GROUPS`` groups of packed weights, then their scales, four to a word.

    ``index`` counts the lines of two nested loops: ``INNER`` of them lie
    ``INNER_WORDS`` apart, and every round starts ``OUTER_WORDS`` after the one
    before. Four words of weights share one scale byte, so the scales advance
    by a sixteenth of the weights' offset.

    Eight groups fill a cache line. Loading them at once reads the line from
    memory once: other programs evict it before a later load of the same line.
    """
    offset = index % INNER * INNER_WORDS + index // INNER * OUTER_WORDS
    words = words + offset
    scales = scales + offset // 16
    if GROUPS == 8:
        line = (
            gl.load(words),
            gl.load(words + 4),
            gl.load(words + 8),
            gl.load(words + 12),
            gl.load(words + 16),
            gl.load(words + 20),
            gl.load(words + 24),
            gl.load(words + 28),
            gl.load(scales),
            gl.load(scales + 1),
        )
    else:
        line = (
            gl.load(words),
            gl.load(words + 4),
            gl.load(words + 8),
            gl.load(words + 12),
            gl.load(scales),
        )
    # Issue these loads before anything waits for the line loaded before.
    gl.amd.hint.sched_barrier()
    return line


@gluon.jit
def _add_groups(acc, weights, values, scales, ROWS: gl.constexpr, GROUPS: gl.constexpr):
    """Add ``GROUPS`` groups of the product to the FP32 ``acc``.

    ``values`` and ``scales`` are the shared rows: the values that the low weight
    codes multiply (even ones), then those of the high codes, and one scale per
    group. Both operands are int8 at twice their value, so a group's sum is
    exact in int32.
    """
    WARPS: gl.constexpr = gl.num_warps()
    COLUMNS: gl.constexpr = 32 * WARPS
    L: gl.constexpr = _result_layout(ROWS, WARPS)
    AL: gl.constexpr = gl.DotOperandLayout(0, L, 8)
    BL: gl.constexpr = gl.DotOperandLayout(1, L, 8)
    WL: gl.constexpr = _weight_layout(WARPS)
    shift = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, WL))) * 8
    for group in gl.static_range(GROUPS):
        dot = gl.zeros([ROWS, COLUMNS], gl.int32, L)
        for high in gl.static_range(2):
            a = values.slice((high * GROUPS + group) * 16, 16, 1).load(AL)
            codes = (weights[group] >> (4 * high)) & 0x0F0F0F0F
            b = _signed_e2m1_x2(codes)[:, None, :] >> shift[None, :, None]
            b = gl.reshape(b.to(gl.int8), [16, COLUMNS])
            b = gl.convert_layout(b, BL, assert_trivial=True)
            dot = gl.amd.rdna4.wmma(a, b, dot)
        # Load the row scales only once the products are done with their inputs,
        # so that both use the same registers.
        gl.amd.hint.sched_barrier()
        w_scale = _pow2((weights[GROUPS + group // 4] >> (8 * (group % 4))) & 0xFF)
        a_scale = scales.slice(group, 1, 1).load(L)
        acc += dot.to(gl.float32) * w_scale[None, :] * a_scale
        # LLVM would otherwise move the sums of all groups below the last
        # product, by packing them into vectors (stopped by the fence) and by
        # scheduling (stopped by the barrier), and spill hundreds of registers.
        acc = arithmetic_fence(acc)
        gl.amd.hint.sched_barrier()
    return acc


@gluon.jit
def _run_block(
    X,
    XScales,
    W13,
    W13Scales,
    W2,
    W2Scales,
    Out,
    routes,
    count,
    expert,
    H: gl.constexpr,
    I: gl.constexpr,
    TOP_K: gl.constexpr,
    ROWS: gl.constexpr,
    AHEAD: gl.constexpr,
):
    """Compute the outputs of the ``count <= ROWS`` routes of ``expert``.

    Rows past ``count`` repeat the last route and store its output again.
    ``AHEAD`` loads the next line of weights while the current one is multiplied,
    which takes 32 more registers.
    """
    WARPS: gl.constexpr = gl.num_warps()
    L: gl.constexpr = _result_layout(ROWS, WARPS)
    WL: gl.constexpr = _weight_layout(WARPS)
    word = gl.arange(0, 4, gl.SliceLayout(1, gl.SliceLayout(1, WL)))[:, None]
    weight_column = gl.arange(0, I, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    column = gl.arange(0, I, gl.SliceLayout(0, L))

    # Weights and scales are addressed in 4-byte words. The gate rows come
    # first, then the up rows.
    w13 = W13 + expert * (2 * I * (H // 8)) + weight_column[None, :] * (H // 8) + word
    w13_scale = W13Scales + expert * (2 * I * (H // 128)) + column * (H // 128)
    UP: gl.constexpr = I * (H // 8)
    if AHEAD:
        following = _load_line(w13, w13_scale, 0, 2, UP, 32, 8)

    LINES: gl.constexpr = _staged_lines(H, ROWS, WARPS)
    x_values = gl.allocate_shared_memory(
        gl.int8, [LINES, ROWS, 256], _value_layout(ROWS, 256)
    )
    x_scales = gl.allocate_shared_memory(
        gl.float32, [LINES, ROWS, 8], _scale_layout(ROWS, 8)
    )
    # The same memory without the line index, to store all lines at once.
    staged_values = x_values.reinterpret(
        gl.int8, [LINES * ROWS, 256], _value_layout(LINES * ROWS, 256)
    ).reshape([LINES * ROWS * 64, 4])
    staged_scales = x_scales.reinterpret(
        gl.float32, [ROWS, LINES * 8], _scale_layout(ROWS, LINES * 8)
    ).reshape([ROWS * LINES * 2, 4])
    VL: gl.constexpr = _word_layout(LINES * ROWS * 64, WARPS)
    SL: gl.constexpr = _word_layout(ROWS * LINES * 2, WARPS)
    # A line's row holds 32 words of even values, then 32 of odd ones, which
    # the quantizer stores half a row apart.
    v = gl.arange(0, LINES * ROWS * 64, gl.SliceLayout(1, VL))
    route = gl.load(routes + gl.minimum(v // 64 % ROWS, count - 1))
    x_words = (route // TOP_K).to(gl.int64) * (H // 4)
    x_words += v // (ROWS * 64) * 32 + v % 32 + v % 64 // 32 * (H // 8)
    s = gl.arange(0, ROWS * LINES * 2, gl.SliceLayout(1, SL))
    route = gl.load(routes + gl.minimum(s // (LINES * 2), count - 1))
    x_scale_words = (route // TOP_K).to(gl.int64) * (H // 128) + s % (LINES * 2)
    v_shift = gl.arange(0, 4, gl.SliceLayout(0, VL)) * 8
    s_shift = gl.arange(0, 4, gl.SliceLayout(0, SL)) * 8

    gate = gl.zeros([ROWS, I], gl.float32, L)
    up = gl.zeros([ROWS, I], gl.float32, L)
    for first in range(0, H // 256, LINES):
        words = gl.load(X + x_words + first * 32)
        staged_values.store((words[:, None] >> v_shift[None, :]).to(gl.int8))
        words = gl.load(XScales + x_scale_words + first * 2)
        # Divide by the 2x of both operands here.
        scales = _pow2((words[:, None] >> s_shift[None, :]) & 0xFF) * 0.25
        staged_scales.store(scales)
        for staged in range(0, LINES):
            a, a_scale = x_values.index(staged), x_scales.index(staged)
            for is_up in gl.static_range(2):
                index = (first + staged) * 2 + is_up
                if AHEAD:
                    line = following
                    index = gl.minimum(index + 1, H // 128 - 1)
                    following = _load_line(w13, w13_scale, index, 2, UP, 32, 8)
                else:
                    line = _load_line(w13, w13_scale, index, 2, UP, 32, 8)
                if is_up == 0:
                    gate = _add_groups(gate, line, a, a_scale, ROWS, 8)
                else:
                    up = _add_groups(up, line, a, a_scale, ROWS, 8)

    # A down row is one or two lines long, or half a line at I = 128.
    GROUPS: gl.constexpr = 8 if I >= 256 else 4
    PARTS: gl.constexpr = I // (32 * GROUPS)
    NEXT_ROWS: gl.constexpr = I * (I // 8)
    w2 = W2 + expert * (H * (I // 8)) + weight_column[None, :] * (I // 8) + word
    w2_scale = W2Scales + expert * (H * (I // 128)) + column * (I // 128)
    if AHEAD:
        following = _load_line(w2, w2_scale, 0, PARTS, GROUPS * 4, NEXT_ROWS, GROUPS)

    # The barriers from here on keep the steps apart: interleaved, they take more
    # registers than the products do.
    gl.amd.hint.sched_barrier()
    # The portable experts round to BF16 at the same four places.
    gate = gate.to(gl.bfloat16).to(gl.float32)
    silu = (gate * (1.0 / (1.0 + gl.exp(-gate)))).to(gl.bfloat16)
    act = (silu * up.to(gl.bfloat16)).to(gl.bfloat16).to(gl.float32)
    gl.amd.hint.sched_barrier()
    words, exponent = _quantize(gl.reshape(act, [ROWS * (I // 32), 4, 8]))
    gl.amd.hint.sched_barrier()

    # Store it in the form of the staged rows: even values, then odd ones.
    y_values = gl.allocate_shared_memory(
        gl.int8, [PARTS, ROWS, GROUPS * 32], _value_layout(ROWS, GROUPS * 32)
    )
    y_scales = gl.allocate_shared_memory(
        gl.float32, [PARTS, ROWS, GROUPS], _scale_layout(ROWS, GROUPS)
    )
    even, odd = _unpack(words)
    b = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, words.type.layout.parent)))
    y = gl.where(b[None, None, :] < 4, even[:, :, None], odd[:, :, None])
    y = (y >> (b % 4 * 8)[None, None, :]).to(gl.int8)
    gl.amd.hint.sched_barrier()
    view = y_values.reinterpret(
        gl.int8, [PARTS * ROWS, GROUPS * 32], _value_layout(PARTS * ROWS, GROUPS * 32)
    )
    view = view.reshape([PARTS, ROWS, 2, GROUPS, 4, 4]).permute((1, 0, 3, 4, 2, 5))
    view.reshape([ROWS * (I // 32), 4, 8]).store(y)
    gl.amd.hint.sched_barrier()
    view = y_scales.reinterpret(
        gl.float32, [ROWS, I // 32], _scale_layout(ROWS, I // 32)
    )
    view.store(gl.reshape(_pow2(exponent) * 0.25, [ROWS, I // 32]))

    row = gl.arange(0, ROWS, gl.SliceLayout(1, L))
    route = gl.load(routes + gl.minimum(row, count - 1)).to(gl.int64)
    out = Out + route[:, None] * H + column[None, :]
    for block in range(0, H // I):
        acc = gl.zeros([ROWS, I], gl.float32, L)
        for part in range(0, PARTS):
            a, a_scale = y_values.index(part), y_scales.index(part)
            index = block * PARTS + part
            if AHEAD:
                line = following
                index = gl.minimum(index + 1, H // I * PARTS - 1)
                following = _load_line(
                    w2, w2_scale, index, PARTS, GROUPS * 4, NEXT_ROWS, GROUPS
                )
            else:
                line = _load_line(
                    w2, w2_scale, index, PARTS, GROUPS * 4, NEXT_ROWS, GROUPS
                )
            acc = _add_groups(acc, line, a, a_scale, ROWS, GROUPS)
        gl.store(out + block * I, acc.to(gl.bfloat16))


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("num_routes",))
def gluon_mxfp4_moe_gfx120x(
    X,
    XScales,
    W13,
    W13Scales,
    W2,
    W2Scales,
    Out,
    RouteIds,
    RouteCounts,
    num_routes,
    EXPERTS: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_ROUTES: gl.constexpr,
):
    """Compute the outputs of one block of routes of one expert."""
    expert, first, count = _block_routes(
        RouteCounts, gl.program_id(0), EXPERTS, BLOCK_ROUTES
    )
    if expert >= EXPERTS:
        return
    expert = expert.to(gl.int64)
    routes = RouteIds + expert * num_routes + first
    # For few rows, reading the weights takes longer than multiplying them.
    if count > BLOCK_ROUTES // 2:
        _run_block(
            X, XScales, W13, W13Scales, W2, W2Scales, Out, routes, count, expert,
            H, I, TOP_K, BLOCK_ROUTES, False,
        )  # fmt: skip
    else:
        _run_block(
            X, XScales, W13, W13Scales, W2, W2Scales, Out, routes, count, expert,
            H, I, TOP_K, BLOCK_ROUTES // 2, True,
        )  # fmt: skip


def launch_gluon_mxfp4_moe_gfx120x(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    expert_route_ids: torch.Tensor,
    expert_counts: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Run linear MXFP4 expert banks on routes grouped by expert.

    Args:
        x: BF16 input ``[tokens, hidden]`` with unit inner stride.
        w13: Contiguous packed E2M1 ``[experts, 2 * intermediate, hidden / 2]``,
            gate rows first.
        w13_scale: Contiguous E8M0 ``[experts, 2 * intermediate, hidden / 32]``.
        w2: Contiguous packed E2M1 ``[experts, hidden, intermediate / 2]``.
        w2_scale: Contiguous E8M0 ``[experts, hidden, intermediate / 32]``.
        expert_route_ids: Contiguous int32 ``[experts, tokens * top_k]``: the
            routes ``token * top_k + slot`` of each expert, from the start of its row.
        expert_counts: Contiguous int32 ``[experts]``: each expert's route count.
        top_k: Routes per token.

    Returns:
        Unweighted BF16 ``[tokens * top_k, hidden]`` in token/slot order. Rows of
        routes that are in no expert's list are not written.
    """
    tokens, hidden = x.shape
    experts, twice_i, _ = w13.shape
    intermediate = twice_i // 2
    routes = tokens * top_k
    if hidden not in HIDDEN_SIZES or intermediate not in INTERMEDIATE_SIZES:
        raise ValueError(f"Unsupported MXFP4 expert widths: {hidden}, {intermediate}")
    # The kernels load without masks, so every operand must have its full shape.
    if (
        x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or w13.shape != (experts, 2 * intermediate, hidden // 2)
        or w13_scale.shape != (experts, 2 * intermediate, hidden // 32)
        or w2.shape != (experts, hidden, intermediate // 2)
        or w2_scale.shape != (experts, hidden, intermediate // 32)
        or expert_route_ids.shape != (experts, routes)
        or expert_counts.shape != (experts,)
    ):
        raise ValueError("MXFP4 expert operands have inconsistent shapes")
    banks = (w13, w13_scale, w2, w2_scale)
    route_lists = (expert_route_ids, expert_counts)
    if any(t.dtype != torch.uint8 or not t.is_contiguous() for t in banks) or any(
        t.dtype != torch.int32 or not t.is_contiguous() for t in route_lists
    ):
        raise TypeError("MXFP4 experts expect contiguous uint8 banks and int32 routes")
    a = x.new_empty((tokens, hidden // 4), dtype=torch.uint32)
    a_scale = x.new_empty((tokens, hidden // 32), dtype=torch.uint8)
    groups = 16
    for first in range(0, tokens, _MAX_GRID_ROWS):
        rows = min(tokens - first, _MAX_GRID_ROWS)
        gluon_mm_mxfp4_decode_quantize_gfx120x[(hidden // (32 * groups), rows)](
            x[first:],
            a[first:],
            a_scale[first:],
            x.stride(0),
            hidden,
            hidden // 4,
            hidden // 32,
            groups,
            num_warps=2,
        )
    out = x.new_empty((routes, hidden))
    # Full blocks and at most one partial block per expert; the programs past
    # the last block return.
    blocks = min(routes, routes // BLOCK_ROUTES + experts)
    gluon_mxfp4_moe_gfx120x[(blocks,)](
        a,
        a_scale.view(torch.uint32),
        w13.view(torch.uint32),
        w13_scale.view(torch.uint32),
        w2.view(torch.uint32),
        w2_scale.view(torch.uint32),
        out,
        expert_route_ids,
        expert_counts,
        routes,
        EXPERTS=experts,
        H=hidden,
        I=intermediate,
        TOP_K=top_k,
        BLOCK_ROUTES=BLOCK_ROUTES,
        num_warps=intermediate // 32,
        **extern_compile_options(),
    )
    return out
