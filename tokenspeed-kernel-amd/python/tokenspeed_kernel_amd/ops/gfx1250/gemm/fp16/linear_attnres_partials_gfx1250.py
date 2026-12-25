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

"""Linear projection and dual-AttnRes partials for gfx1250 (M=1)."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx1250.gemm.fp16.mm import (
    _WARP_BASES_4,
    _wmma_tdm_dense_tile,
)

_INPUT_SIZE = gl.constexpr(7168)
_INPUT_PAIRS = gl.constexpr(3584)
_PARTIAL_PAIRS = gl.constexpr(4096)
_WORDS_PER_LANE = gl.constexpr(4)
_BLOCK_M_SIZE = 32
_BLOCK_N_SIZE = 32
_BLOCK_K_SIZE = 256
_NUM_BUFFERS = 8
_NUM_WARPS = 4
_NUM_XCDS = 8
_KIMI3_MLA_OUTPUT_SIZE = 3648
_KIMI3_KDA_OUTPUT_SIZE = 6288


@gluon.jit
def _add_pair(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@gluon.jit
def _unpack_bf16_pairs(words):
    even = (words << 16).to(gl.float32, bitcast=True)
    odd = (words & -65536).to(gl.float32, bitcast=True)
    return even, odd


@gluon.jit
def _attnres_online_single(
    blocks_ptr,
    score_weight_ptr,
    max_ptr,
    sum_ptr,
    accumulator_ptr,
    num_blocks,
    block_stride,
    eps,
    NUM_WARPS: gl.constexpr,
):
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [_WORDS_PER_LANE], [32], [NUM_WARPS], [0]
    )
    out_layout: gl.constexpr = gl.BlockedLayout(
        [_WORDS_PER_LANE * 2], [32], [NUM_WARPS], [0]
    )
    pairs = gl.arange(0, _PARTIAL_PAIRS, layout=pair_layout)
    pair_mask = pairs < _INPUT_PAIRS
    blocks_i32 = blocks_ptr.to(gl.pointer_type(gl.int32))
    stride_pairs = block_stride.to(gl.int64) // 2

    score_words = gl.amd.cdna5.buffer_load(
        score_weight_ptr.to(gl.pointer_type(gl.int32)),
        pairs.to(gl.int32),
        mask=pair_mask,
        other=0,
    )
    score_even, score_odd = _unpack_bf16_pairs(score_words)

    acc_even = gl.zeros([_PARTIAL_PAIRS], gl.float32, pair_layout)
    acc_odd = gl.zeros([_PARTIAL_PAIRS], gl.float32, pair_layout)
    running_max = gl.full((), -float("inf"), gl.float32)
    running_sum = gl.full((), 0.0, gl.float32)
    block = 0
    while block < num_blocks:
        val_words = gl.amd.cdna5.buffer_load(
            blocks_i32 + block.to(gl.int64) * stride_pairs,
            pairs.to(gl.int32),
            mask=pair_mask,
            other=0,
        )
        val_even, val_odd = _unpack_bf16_pairs(val_words)
        sq, dot = gl.reduce(
            (
                val_even * val_even + val_odd * val_odd,
                val_even * score_even + val_odd * score_odd,
            ),
            0,
            _add_pair,
        )
        logit = dot * gl.rsqrt(sq * (1.0 / _INPUT_SIZE) + eps)
        next_max = gl.maximum(running_max, logit)
        correction = gl.exp(running_max - next_max)
        weight = gl.exp(logit - next_max)
        acc_even = acc_even * correction + val_even * weight
        acc_odd = acc_odd * correction + val_odd * weight
        running_sum = running_sum * correction + weight
        running_max = next_max
        block += 1

    out_offsets = gl.arange(0, _PARTIAL_PAIRS * 2, layout=out_layout)
    out_mask = out_offsets < _INPUT_SIZE
    interleaved = gl.join(acc_even, acc_odd)
    flat = gl.convert_layout(
        gl.reshape(interleaved, [_PARTIAL_PAIRS * 2]),
        out_layout,
        assert_trivial=True,
    )
    gl.amd.cdna5.buffer_store(
        flat, accumulator_ptr, out_offsets.to(gl.int32), mask=out_mask
    )
    gl.store(max_ptr, running_max)
    gl.store(sum_ptr, running_sum)


@gluon.jit
def gluon_linear_attnres_partials_gfx1250(
    hidden_ptr,
    weight_ptr,
    output_ptr,
    blocks_ptr,
    score_weight_a_ptr,
    score_weight_b_ptr,
    max_a_ptr,
    sum_a_ptr,
    accumulator_a_ptr,
    max_b_ptr,
    sum_b_ptr,
    accumulator_b_ptr,
    num_blocks,
    block_stride,
    eps,
    N: gl.constexpr,
    PROJECTION_PROGRAMS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Run TDM projection CTAs and two split AttnRes partial CTAs for M=1."""
    pid = gl.program_id(0)
    if pid < PROJECTION_PROGRAMS:
        _wmma_tdm_dense_tile(
            pid,
            pid - pid,
            pid - pid,
            PROJECTION_PROGRAMS,
            1,
            hidden_ptr,
            weight_ptr,
            output_ptr,
            _INPUT_SIZE,
            1,
            _INPUT_SIZE,
            1,
            N,
            1,
            output_ptr,
            N,
            1,
            None,
            None,
            None,
            None,
            0,
            0,
            0,
            None,
            0,
            None,
            0,
            0,
            0,
            ACTUAL_M=1,
            N=N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_BUFFERS=NUM_BUFFERS,
            K=7168,
            SPLIT_K=1,
            WARP_BASES=WARP_BASES,
            EVEN_N=(N % BLOCK_N == 0),
            ADD3=False,
            GROUPS=1,
            GATE=False,
            NUM_XCDS=NUM_XCDS,
            PARTITIONED=False,
            SIGMOID_COLUMNS=False,
            B_CACHE_MODIFIER=".cs",
            ROLLED_K=False,
        )
    elif pid == PROJECTION_PROGRAMS:
        _attnres_online_single(
            blocks_ptr,
            score_weight_a_ptr,
            max_a_ptr,
            sum_a_ptr,
            accumulator_a_ptr,
            num_blocks,
            block_stride,
            eps,
            NUM_WARPS,
        )
    else:
        _attnres_online_single(
            blocks_ptr,
            score_weight_b_ptr,
            max_b_ptr,
            sum_b_ptr,
            accumulator_b_ptr,
            num_blocks,
            block_stride,
            eps,
            NUM_WARPS,
        )


def launch_gluon_linear_attnres_partials_gfx1250(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    blocks: torch.Tensor,
    score_weight_a: torch.Tensor,
    score_weight_b: torch.Tensor,
    scratch_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scratch_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    eps: float,
    out: torch.Tensor,
) -> torch.Tensor:
    """Run a decode projection and two AttnRes block reductions."""
    num_tokens = hidden_states.shape[0]
    if num_tokens != 1:
        raise ValueError("tokens must be 1")
    output_size = weight.shape[0]
    if output_size not in (_KIMI3_MLA_OUTPUT_SIZE, _KIMI3_KDA_OUTPUT_SIZE):
        raise ValueError(
            f"output size must be one of {_KIMI3_MLA_OUTPUT_SIZE, _KIMI3_KDA_OUTPUT_SIZE}"
        )
    expected = (
        (hidden_states, (num_tokens, 7168), "hidden states"),
        (weight, (output_size, 7168), "weight"),
        (score_weight_a, (7168,), "first score weight"),
        (score_weight_b, (7168,), "second score weight"),
        (out, (num_tokens, output_size), "output"),
    )
    for tensor, shape, name in expected:
        if tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be contiguous BF16 {shape}")
        if (
            not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != hidden_states.device
        ):
            raise ValueError(f"{name} must be contiguous and colocated")
    if (
        blocks.ndim != 3
        or not 1 <= blocks.shape[0] <= 11
        or tuple(blocks.shape[1:]) != (num_tokens, 7168)
        or blocks.dtype != torch.bfloat16
        or not blocks.is_cuda
        or not blocks.is_contiguous()
        or blocks.device != hidden_states.device
    ):
        raise ValueError("residual blocks must be contiguous BF16 [KB,tokens,7168]")
    expected_scratch = (
        (num_tokens,),
        (num_tokens,),
        (num_tokens, 7168),
    )
    for scratch in (scratch_a, scratch_b):
        if len(scratch) != 3:
            raise ValueError("scratch must be an (max, sum, accumulator) tuple")
        for tensor, shape in zip(scratch, expected_scratch, strict=True):
            if (
                tuple(tensor.shape) != shape
                or tensor.dtype != torch.float32
                or not tensor.is_cuda
                or not tensor.is_contiguous()
                or tensor.device != hidden_states.device
            ):
                raise ValueError(
                    f"scratch must contain contiguous FP32 {expected_scratch}"
                )
    if eps <= 0.0:
        raise ValueError("AttnRes epsilon must be positive")

    projection_programs = triton.cdiv(output_size, _BLOCK_N_SIZE)
    gluon_linear_attnres_partials_gfx1250[(projection_programs + 2,)](
        hidden_states,
        weight,
        out,
        blocks,
        score_weight_a,
        score_weight_b,
        scratch_a[0],
        scratch_a[1],
        scratch_a[2],
        scratch_b[0],
        scratch_b[1],
        scratch_b[2],
        blocks.shape[0],
        blocks.stride(0),
        float(eps),
        N=output_size,
        PROJECTION_PROGRAMS=projection_programs,
        BLOCK_M=_BLOCK_M_SIZE,
        BLOCK_N=_BLOCK_N_SIZE,
        BLOCK_K=_BLOCK_K_SIZE,
        NUM_BUFFERS=_NUM_BUFFERS,
        WARP_BASES=_WARP_BASES_4,
        NUM_XCDS=_NUM_XCDS,
        NUM_WARPS=_NUM_WARPS,
        num_warps=_NUM_WARPS,
        num_stages=1,
        waves_per_eu=1,
    )
    return out


__all__ = ["launch_gluon_linear_attnres_partials_gfx1250"]
