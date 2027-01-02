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

"""BF16 QSA over physical KV slots on RDNA 3.5."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon


def _attention_metadata(grid, kernel, args):
    # Count the full budget without reading device slots on the host.
    rows, heads, dim = args["q"].shape
    width = args["width"]
    slot_bytes = args["selected_slots"].element_size() * width
    splits = grid[2]
    kv_heads = grid[1]
    output_bytes = heads * (2 * dim if splits == 1 else 4 * splits * (dim + 1))
    return {
        "name": kernel.name,
        "flops16": 4 * rows * heads * width * dim,
        "bytes": rows
        * (slot_bytes + 4 * kv_heads * width * dim + 2 * heads * dim + output_bytes),
    }


@gluon.jit(launch_metadata=_attention_metadata, do_not_specialize=["num_splits"])
def gluon_qsa_sparse_attention_gfx1151(
    q,
    k_cache,
    v_cache,
    selected_slots,
    output,
    partial_out,
    partial_lse,
    scale,
    k_scale,
    v_scale,
    width,
    split_len,
    num_splits,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_s_n,
    stride_o_n,
    stride_o_h,
    GROUP: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    SPLIT: gl.constexpr,
):
    K_TILE: gl.constexpr = 128
    # Keep the portable WMMA accumulator layouts and reduction sequence.
    QK: gl.constexpr = gl.amd.AMDWMMALayout(1, True, [[0, 1], [1, 0]])
    SCORES: gl.constexpr = gl.amd.AMDWMMALayout(1, True, [[1, 0], [2, 0]])
    PV: gl.constexpr = gl.amd.AMDWMMALayout(1, True, [[0, 1], [0, 2]])
    SCORE_ROWS: gl.constexpr = gl.SliceLayout(1, SCORES)
    OUT_ROWS: gl.constexpr = gl.SliceLayout(1, PV)
    K_LAYOUT: gl.constexpr = gl.BlockedLayout(
        [1, 8], [HEAD_DIM // K_TILE, K_TILE // 8], [4, 1], [1, 0]
    )
    Q_LAYOUT: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    V_LAYOUT: gl.constexpr = gl.BlockedLayout([4, 8], [1, 32], [4, 1], [1, 0])
    SLOT_LAYOUT: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    row = gl.program_id(0).to(gl.int64)
    head = gl.program_id(1).to(gl.int64)
    split = gl.program_id(2)
    start = split.to(gl.int64) * split_len
    end = gl.minimum(start + split_len, width)
    d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_LAYOUT))
    heads = gl.arange(0, 16, layout=gl.SliceLayout(1, Q_LAYOUT))
    qvals = gl.load(
        q
        + row * stride_q_n
        + (head * GROUP + heads[:, None]) * stride_q_h
        + d[None, :],
        mask=heads[:, None] < GROUP,
        other=0.0,
    )
    q_l: gl.constexpr = gl.DotOperandLayout(0, QK, 16)
    k_l: gl.constexpr = gl.DotOperandLayout(1, QK, 16)
    # Hold Q in LDS, loading one half at a time to avoid spilling its WMMA registers.
    q_shared = gl.allocate_shared_memory(
        gl.bfloat16, [16, HEAD_DIM], gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
    )
    q_shared.store(qvals)
    acc = gl.full((16, HEAD_DIM), 0.0, gl.float32, PV)
    maximum = gl.full((16,), -float("inf"), gl.float32, SCORE_ROWS)
    normalizer = gl.full((16,), 0.0, gl.float32, SCORE_ROWS)
    for i in range(start, end, 32):
        cols = i + gl.arange(0, 32, layout=SLOT_LAYOUT)
        index = gl.load(
            selected_slots + row * stride_s_n + cols, mask=cols < end, other=0
        )
        live = index > 0
        # A row can have valid slots on either side of an empty tile.
        if gl.max(live.to(gl.int32), 0) > 0:
            rows = gl.where(live, index, 1).to(gl.int64)
            k_slots = gl.convert_layout(rows, gl.SliceLayout(1, K_LAYOUT))
            dots = gl.full((16, 32), 0.0, gl.float32, QK)
            for t in gl.static_range(0, HEAD_DIM, K_TILE):
                keys = gl.load(
                    k_cache
                    + k_slots[:, None] * stride_k_n
                    + head * stride_k_h
                    + t
                    + gl.arange(0, K_TILE, layout=gl.SliceLayout(0, K_LAYOUT))[None, :]
                )
                kvec = gl.convert_layout(gl.permute(keys, (1, 0)), k_l)
                qvec = q_shared.slice(t, K_TILE, 1).load(q_l)
                dots = gl.amd.rdna3.wmma(qvec, kvec, dots)
            # Redistribute the two halves of the scores before the reductions.
            # This preserves the portable kernel's summation order.
            dots = gl.convert_layout(dots, SCORES)
            valid = gl.convert_layout(live, gl.SliceLayout(0, SCORES))
            scores = gl.where(valid[None, :], dots * (scale * k_scale), -float("inf"))
            peak = gl.maximum(maximum, gl.max(scores, 1))
            safe = gl.where(peak == -float("inf"), 0.0, peak)
            alpha = gl.exp2(maximum - safe)
            p = gl.exp2(scores - safe[:, None])
            normalizer = normalizer * alpha + gl.sum(p, 1)
            maximum = peak
            v_slots = gl.convert_layout(rows, gl.SliceLayout(1, V_LAYOUT))
            values = gl.load(
                v_cache
                + v_slots[:, None] * stride_v_n
                + head * stride_v_h
                + gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, V_LAYOUT))[None, :]
            )
            vop = gl.convert_layout(values, gl.DotOperandLayout(1, PV, 16))
            pop = gl.convert_layout(p.to(gl.bfloat16), gl.DotOperandLayout(0, PV, 16))
            acc = gl.amd.rdna3.wmma(
                pop, vop, acc * gl.convert_layout(alpha, OUT_ROWS)[:, None]
            )
    out = (
        acc
        * gl.convert_layout(
            v_scale / gl.where(normalizer > 0, normalizer, 1.0), OUT_ROWS
        )[:, None]
    )
    hs = gl.arange(0, 16, layout=OUT_ROWS)
    dv = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, PV))
    if SPLIT:
        base = (row * gl.num_programs(1) + head) * GROUP * num_splits + split
        gl.store(
            partial_out + (base + hs[:, None] * num_splits) * HEAD_DIM + dv[None, :],
            out,
            mask=hs[:, None] < GROUP,
        )
        log = gl.where(normalizer > 0, maximum + gl.log2(normalizer), -float("inf"))
        gl.store(
            partial_lse + base + hs * num_splits,
            gl.convert_layout(log, OUT_ROWS),
            mask=hs < GROUP,
        )
    else:
        gl.store(
            output
            + row * stride_o_n
            + (head * GROUP + hs[:, None]) * stride_o_h
            + dv[None, :],
            out,
            mask=hs[:, None] < GROUP,
        )


def _merge_metadata(grid, kernel, args):
    return {
        "name": kernel.name,
        "bytes": sum(args[k].nbytes for k in ("partial_out", "partial_lse", "output")),
    }


@gluon.jit(launch_metadata=_merge_metadata, do_not_specialize=["num_splits"])
def gluon_qsa_sparse_attention_merge_gfx1151(
    partial_out, partial_lse, output, num_splits, MAX_SPLITS: gl.constexpr
):
    # One wave owns a contiguous 256-channel output. Reduce the maximum
    # in parallel, but accumulate the normalized partials in split order.
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [1], [0])
    head = gl.program_id(0).to(gl.int64)
    base = head * num_splits
    splits = gl.arange(0, MAX_SPLITS, layout=layout)
    lse = gl.load(
        partial_lse + base + splits, mask=splits < num_splits, other=-float("inf")
    )
    peak = gl.max(lse, 0)
    peak = gl.where(peak == -float("inf"), 0.0, peak)
    cols = gl.arange(0, 256, layout=layout)
    acc = gl.full((256,), 0.0, gl.float32, layout)
    total = 0.0
    for i in range(num_splits):
        weight = gl.exp2(gl.load(partial_lse + base + i) - peak)
        total += weight
        acc += weight * gl.load(partial_out + (base + i) * 256 + cols)
    gl.store(output + head * 256 + cols, acc / gl.where(total > 0, total, 1.0))


def validate_qsa_inputs(q, k_cache, v_cache, selected_slots) -> None:
    """Check BF16 sparse attention inputs, including zero-width slot lists."""
    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.ndim != 3:
        raise ValueError("gfx1151 QSA requires rank-three queries and caches")
    rows, heads, _ = q.shape
    kv_heads = k_cache.shape[1]
    if (
        any(
            t.dtype != torch.bfloat16 or t.shape[-1] != 256 or t.stride(-1) != 1
            for t in (q, k_cache, v_cache)
        )
        or not q.is_cuda
        or any(t.device != q.device for t in (k_cache, v_cache, selected_slots))
        or min(k_cache.shape[0], v_cache.shape[0]) < 2
        or k_cache.shape[1:] != v_cache.shape[1:]
        or kv_heads < 1
        or heads % kv_heads
        or not 1 <= heads // kv_heads <= 16
        or selected_slots.ndim != 2
        or selected_slots.shape[0] != rows
        or selected_slots.stride(-1) != 1
        or selected_slots.is_floating_point()
        or selected_slots.is_complex()
    ):
        raise ValueError(
            "gfx1151 QSA requires BF16 D256, contiguous head dimensions and slot rows, and at most 16 query heads per KV head"
        )


def launch_gluon_qsa_sparse_attention_gfx1151(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    output: torch.Tensor,
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    *,
    scale_log2: float,
    k_scale: float,
    v_scale: float,
    num_splits: int,
    max_splits: int,
    split_len: int,
) -> None:
    """Write a contiguous BF16 result, merging normalized partials for split rows."""
    validate_qsa_inputs(q, k_cache, v_cache, selected_slots)
    rows, heads, dim = q.shape
    kv_heads = k_cache.shape[1]
    if (
        output.shape != q.shape
        or output.dtype != torch.bfloat16
        or output.device != q.device
        or not output.is_contiguous()
    ):
        raise ValueError("gfx1151 QSA requires a contiguous BF16 output matching q")
    if (
        not 1 <= num_splits <= max_splits
        or max_splits & (max_splits - 1)
        or num_splits * split_len < selected_slots.shape[1]
        or split_len <= 0
    ):
        raise ValueError("gfx1151 QSA splits must cover the selected slots")
    if num_splits > 1 and (
        partial_out.shape != (rows, heads, num_splits, dim)
        or partial_lse.shape != (rows, heads, num_splits)
        or any(
            t.device != q.device or t.dtype != torch.float32 or not t.is_contiguous()
            for t in (partial_out, partial_lse)
        )
    ):
        raise ValueError("gfx1151 QSA requires contiguous FP32 split outputs")
    gluon_qsa_sparse_attention_gfx1151[(rows, kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        selected_slots,
        output,
        partial_out,
        partial_lse,
        scale_log2,
        k_scale,
        v_scale,
        selected_slots.shape[1],
        split_len,
        num_splits,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        selected_slots.stride(0),
        output.stride(0),
        output.stride(1),
        GROUP=heads // kv_heads,
        HEAD_DIM=dim,
        SPLIT=num_splits > 1,
        num_warps=4,
        num_stages=1,
    )
    if num_splits > 1:
        gluon_qsa_sparse_attention_merge_gfx1151[(rows * heads,)](
            partial_out,
            partial_lse,
            output,
            num_splits,
            MAX_SPLITS=max_splits,
            num_warps=1,
            num_stages=1,
        )
