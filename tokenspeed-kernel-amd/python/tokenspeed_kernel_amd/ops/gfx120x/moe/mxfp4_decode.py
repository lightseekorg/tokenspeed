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

"""Dynamic-MXFP4 MoE for a few decode tokens on RDNA3 and RDNA4.

Each route streams only its expert's rows, so a decode step reads the
selected experts once instead of tiling every expert. The GEMMs reuse the
MXFP4 decode GEMM's arithmetic: activations quantized as ``mxfp4_quantize``
and expanded exactly to int8, weights expanded the same way, 32-value groups
reduced with ``v_dot4_i32_iu8`` and scaled with ``v_ldexp_f32``.
"""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import (
    _dot8,
    _unpack,
    gluon_mm_mxfp4_decode_quantize_gfx120x,
)

# Each route streams its own expert's rows, so a token count's traffic grows
# with the routes, while the portable MoE reads every expert once. On a
# Radeon PRO W7900D with Qwen4-35B-A3B shapes the route-streaming kernels are
# 15x faster at 4 tokens, 1.24x at 512 and 0.63x at 1024.
MAX_TOKENS = 512
_ROWS = 4
_WORDS = 128


def _launch_metadata(grid, kernel, args):
    """Expose algorithmic FLOPs and routed-expert traffic to Proton."""
    routes, rows = grid[1], grid[0] * args["ROWS"]
    if "TW" in args:  # down: grid is (H / ROWS, tokens), K is I
        routes, k = grid[1] * args["TOP_K"], args["I"]
        weight_rows = rows
    else:  # gate/up: grid is (I / ROWS, routes), K is H, two weight rows each
        k = args["H"]
        weight_rows = 2 * rows
    return {
        "name": kernel.name,
        "flops4": 2 * routes * weight_rows * k,
        "bytes": routes * weight_rows * (k // 2 + k // 32),
    }


@gluon.jit
def _group_values(a0, a1, scale, w0, w1, ws):
    dot32 = gl.sum(_dot8(a0[None, :, :], a1[None, :, :], w0, w1), 2).to(gl.float32)
    # The 2x of both operands is removed with the -2 in the bias (127 + 127 + 2).
    value = gl.inline_asm_elementwise(
        "v_ldexp_f32 $0, $1, $2;",
        constraints="=v,v,v",
        args=[dot32, scale[None, :] + ws - 256],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    return gl.where((scale[None, :] == 255) | (ws == 255), float("nan"), value)


@gluon.jit
def _rows_dot(
    A,
    AS,
    W,
    WS,
    rows,
    K: gl.constexpr,
    WN: gl.constexpr,
    WSN: gl.constexpr,
    WORDS: gl.constexpr,
    layout: gl.constexpr,
):
    """FP32 dot products of one expanded activation row with weight ``rows``."""
    group_layout: gl.constexpr = gl.SliceLayout(2, layout)
    word_layout: gl.constexpr = gl.SliceLayout(0, layout)
    group_index = gl.arange(0, WORDS // 4, layout=gl.SliceLayout(0, group_layout))
    local_words = gl.arange(0, 4, layout=gl.SliceLayout(0, word_layout))
    acc = gl.full((rows.shape[0], WORDS // 4), 0, gl.float32, group_layout)
    for base in range(0, K // 32, WORDS // 4):
        groups = base + group_index
        word_groups = gl.convert_layout(groups, gl.SliceLayout(1, word_layout))
        words = word_groups[:, None] * 4 + local_words[None, :]
        a0 = gl.load(A + words, words < K // 8, 0).to(gl.uint32)
        a1 = gl.load(A + K // 8 + words, words < K // 8, 0).to(gl.uint32)
        scale = gl.load(AS + groups, groups < K // 32, 127).to(gl.int32)
        packed = gl.load(
            W + rows[:, None, None] * WN + words[None, :, :],
            (rows[:, None, None] >= 0) & (words[None, :, :] < K // 8),
            0,
        ).to(gl.uint32)
        ws = gl.load(
            WS + rows[:, None] * WSN + groups[None, :],
            (rows[:, None] >= 0) & (groups[None, :] < K // 32),
            127,
        ).to(gl.int32)
        w0, w1 = _unpack(packed)
        acc += _group_values(a0, a1, scale, w0, w1, ws)
    return gl.sum(acc, 1)


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_mxfp4_precomputed_moe_apply_gate_up_gfx120x(
    A,
    AS,
    W,
    WS,
    IDS,
    Inter,
    E: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    TOP_K: gl.constexpr,
    AM: gl.constexpr,
    ASM: gl.constexpr,
    WE: gl.constexpr,
    WN: gl.constexpr,
    WSE: gl.constexpr,
    WSN: gl.constexpr,
    ROWS: gl.constexpr,
    WORDS: gl.constexpr,
):
    """``silu(gate) * up`` for ``ROWS`` intermediate columns of one route.

    Gate and up round to BF16 before the activation, and the product rounds
    to BF16, as the portable MXFP4 MoE does before requantizing it.
    """
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 32, 1], [4, 1, 1], [2, 1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, layout))
    route = gl.program_id(1)
    token = route // TOP_K
    # A dropped route (id outside [0, E)) reads expert 0; the down GEMM
    # gives it zero weight.
    expert = gl.load(IDS + route)
    expert = gl.where((expert >= 0) & (expert < E), expert, 0).to(gl.int64)
    rows = gl.program_id(0) * ROWS + gl.arange(0, ROWS, layout=row_layout)
    a = A + token * AM
    a_scale = AS + token * ASM
    w = W + expert * WE
    w_scale = WS + expert * WSE
    gate = _rows_dot(a, a_scale, w, w_scale, rows, H, WN, WSN, WORDS, layout)
    up = _rows_dot(a, a_scale, w, w_scale, I + rows, H, WN, WSN, WORDS, layout)
    gate = gate.to(gl.bfloat16).to(gl.float32)
    silu = (gate * (1.0 / (1.0 + gl.exp(-gate)))).to(gl.bfloat16)
    gl.store(Inter + route * I + rows, (silu * up.to(gl.bfloat16)).to(gl.bfloat16))


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_mxfp4_precomputed_moe_apply_down_gfx120x(
    A,
    AS,
    W,
    WS,
    IDS,
    TW,
    Out,
    E: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    TOP_K: gl.constexpr,
    AM: gl.constexpr,
    ASM: gl.constexpr,
    WE: gl.constexpr,
    WN: gl.constexpr,
    WSE: gl.constexpr,
    WSN: gl.constexpr,
    OM: gl.constexpr,
    ROWS: gl.constexpr,
    WORDS: gl.constexpr,
):
    """``ROWS`` hidden columns of one token: each route's down projection
    rounds to BF16, then the routes are weighted in FP32 in slot order.
    Routes with expert ids outside ``[0, E)`` contribute zero."""
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 32, 1], [4, 1, 1], [2, 1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, layout))
    token = gl.program_id(1)
    rows = gl.program_id(0) * ROWS + gl.arange(0, ROWS, layout=row_layout)
    out = gl.full((ROWS,), 0, gl.float32, row_layout)
    for slot in range(TOP_K):
        route = token * TOP_K + slot
        expert = gl.load(IDS + route)
        valid = (expert >= 0) & (expert < E)
        weight = gl.load(TW + route).to(gl.float32)
        expert = gl.where(valid, expert, 0).to(gl.int64)
        value = _rows_dot(
            A + route * AM,
            AS + route * ASM,
            W + expert * WE,
            WS + expert * WSE,
            rows,
            I,
            WN,
            WSN,
            WORDS,
            layout,
        )
        # Select, not multiply: a dropped route's stand-in expert may hold a
        # NaN scale, and NaN * 0 is NaN.
        out += gl.where(valid, value.to(gl.bfloat16).to(gl.float32) * weight, 0.0)
    gl.store(Out + token * OM + rows, out.to(gl.bfloat16))


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    words = torch.empty((m, k // 4), dtype=torch.int32, device=x.device)
    scales = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    groups = 16
    gluon_mm_mxfp4_decode_quantize_gfx120x[(triton.cdiv(k // 32, groups), m)](
        x,
        words,
        scales,
        x.stride(0),
        k,
        words.stride(0),
        scales.stride(0),
        groups,
        num_warps=2,
    )
    return words, scales


def launch_gluon_mxfp4_precomputed_moe_apply_gfx120x(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """SiLU MoE with dynamic MXFP4 activations for 1 to ``MAX_TOKENS`` BF16 tokens.

    Args:
        x: BF16 hidden states ``[T, H]``, contiguous, ``1 <= T <= MAX_TOKENS``.
        w13: Packed E2M1 ``[E, 2I, H/2]`` uint8, gate rows over up rows.
        w13_scale: UE8M0 ``[E, 2I, H/32]`` uint8.
        w2: Packed E2M1 ``[E, H, I/2]`` uint8.
        w2_scale: UE8M0 ``[E, H, I/32]`` uint8.
        topk_ids: Expert ids ``[T, top_k]``; ids outside ``[0, E)`` contribute
            zero.
        topk_weights: Route weights ``[T, top_k]``.

    Returns:
        ``[T, H]`` BF16, the weighted sum of the routes.
    """
    t, h = x.shape
    i = w13.shape[1] // 2
    top_k = topk_ids.shape[1]
    if not 1 <= t <= MAX_TOKENS or h % 32 or i % 32:
        raise ValueError(
            f"MXFP4 decode MoE takes 1-{MAX_TOKENS} tokens and 32-aligned sizes"
        )
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    x_words, x_scales = _quantize_rows(x)
    inter = torch.empty((t * top_k, i), dtype=torch.bfloat16, device=x.device)
    w13_words = w13.view(torch.int32)
    gluon_mxfp4_precomputed_moe_apply_gate_up_gfx120x[(i // _ROWS, t * top_k)](
        x_words,
        x_scales,
        w13_words,
        w13_scale,
        ids,
        inter,
        w13.shape[0],
        h,
        i,
        top_k,
        x_words.stride(0),
        x_scales.stride(0),
        w13_words.stride(0),
        w13_words.stride(1),
        w13_scale.stride(0),
        w13_scale.stride(1),
        ROWS=_ROWS,
        WORDS=_WORDS,
        num_warps=4,
    )
    inter_words, inter_scales = _quantize_rows(inter)
    w2_words = w2.view(torch.int32)
    out = torch.empty((t, h), dtype=x.dtype, device=x.device)
    gluon_mxfp4_precomputed_moe_apply_down_gfx120x[(h // _ROWS, t)](
        inter_words,
        inter_scales,
        w2_words,
        w2_scale,
        ids,
        weights,
        out,
        w2.shape[0],
        h,
        i,
        top_k,
        inter_words.stride(0),
        inter_scales.stride(0),
        w2_words.stride(0),
        w2_words.stride(1),
        w2_scale.stride(0),
        w2_scale.stride(1),
        out.stride(0),
        ROWS=_ROWS,
        WORDS=_WORDS,
        num_warps=4,
    )
    return out
