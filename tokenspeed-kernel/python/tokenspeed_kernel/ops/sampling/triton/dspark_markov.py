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

"""Fused Triton kernels for sampled DSpark Markov proposal walks.

Each DSpark block step adds a rank-reduced bigram bias ``embedding[prev] @
projection.T`` to precomputed base logits, normalizes per-request temperature /
greedy probabilities into static workspace storage, and (after optional
in-place Top-K/Top-P renormalization) scatters normalized probabilities directly
into the verifier's slot pool, reducing per-block draw statistics. The step
draw then samples the step token with ``Philox4x32-10`` from those statistics
and prefetches the next bigram embedding row. When the renorm skips greedy rows
and rows that cut nothing, the normalization writes those rows straight into
the slot pool together with their draw statistics, and the scatter skips them.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling._constants import FUSED_TOPK_TOPP_MAX_K
from tokenspeed_kernel.ops.sampling._dspark_markov import (
    DsparkMarkovSampleWorkspace,
    dspark_markov_sample_workspace,
)
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)
from tokenspeed_kernel.thirdparty.deepgemm import (
    cublaslt_gemm_nt_add_inplace,
    has_cublaslt_gemm_nt,
)
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

__all__ = [
    "DsparkMarkovSampleWorkspace",
    "dspark_markov_sample_workspace",
    "triton_dspark_markov_softmax",
    "triton_dspark_markov_softmax_inplace",
    "triton_dspark_probs_sample_direct",
    "triton_dspark_probs_scatter_and_sample",
    "triton_dspark_probs_scatter_filtered",
]

_LOG2E: tl.constexpr = tl.constexpr(1.4426950408889634)
_BLOCK_M: int = 16
_BLOCK_K: int = 32
_SUB_V: int = 64
_COPY_K: int = 128

_PHILOX_M0: tl.constexpr = tl.constexpr(0xD2511F53)
_PHILOX_M1: tl.constexpr = tl.constexpr(0xCD9E8D57)
_PHILOX_W0: tl.constexpr = tl.constexpr(0x9E3779B9)
_PHILOX_W1: tl.constexpr = tl.constexpr(0xBB67AE85)


def _validate_draft_probs(
    draft_probs: torch.Tensor, step: int, vocab_size: int
) -> None:
    """Check that the proposal table covers ``step`` and the vocabulary.

    Args:
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column the caller records.
        vocab_size: Columns the caller records per row.
    """
    if draft_probs.ndim != 3 or draft_probs.dtype != torch.float32:
        raise ValueError("draft_probs must be a 3D FP32 tensor")
    if draft_probs.stride(2) != 1 or draft_probs.shape[2] < vocab_size:
        raise ValueError("draft_probs vocabulary axis must be contiguous and >= vocab")
    if not 0 <= step < draft_probs.shape[1]:
        raise ValueError(
            f"step {step} is outside draft_probs width {draft_probs.shape[1]}"
        )


@triton.jit
def _philox4x32_10_uniform(seed, position, rng_tag):
    """Philox4x32-10 matching CuTe ``packed_verify.uniform``."""
    bits = seed.to(tl.uint64)
    pos = position.to(tl.uint64)
    k0 = (bits & 0xFFFFFFFF).to(tl.uint32)
    k1 = (bits >> 32).to(tl.uint32)
    x0 = (pos & 0xFFFFFFFF).to(tl.uint32)
    x1 = (pos >> 32).to(tl.uint32)
    x2 = (tl.zeros((), dtype=tl.uint32) + rng_tag).to(tl.uint32)
    x3 = tl.zeros((), dtype=tl.uint32)
    m0 = tl.full((), _PHILOX_M0, tl.uint64)
    m1 = tl.full((), _PHILOX_M1, tl.uint64)
    w0 = tl.full((), _PHILOX_W0, tl.uint64).to(tl.uint32)
    w1 = tl.full((), _PHILOX_W1, tl.uint64).to(tl.uint32)
    for _ in tl.static_range(10):
        p0 = x0.to(tl.uint64) * m0
        p1 = x2.to(tl.uint64) * m1
        x0 = ((p1 >> 32).to(tl.uint32) ^ x1) ^ k0
        x1 = (p1 & 0xFFFFFFFF).to(tl.uint32)
        x2 = ((p0 >> 32).to(tl.uint32) ^ x3) ^ k1
        x3 = (p0 & 0xFFFFFFFF).to(tl.uint32)
        k0 = k0 + w0
        k1 = k1 + w1
    return (x0 >> 8).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _record_direct(top_k, top_p, max_top_k: tl.constexpr):
    # Keep this predicate in sync with fused_topk_topp::isSkippedRow.
    return (top_k == 1) | ((top_k > max_top_k) & (top_p >= 1.0))


@triton.jit
def _store_block_mass(
    probs, offs, n_mask, vocab_size, mass_sum_ptr, mass_max_ptr, mass_idx_ptr, off
):
    """Record the block mass, maximum and lowest winning token ID."""
    blk_mass = tl.sum(tl.where(n_mask, probs, 0.0), axis=0)
    blk_max = tl.max(tl.where(n_mask, probs, -1.0), axis=0)
    blk_idx = tl.min(tl.where(n_mask & (probs == blk_max), offs, vocab_size), axis=0)
    tl.store(mass_sum_ptr + off, blk_mass)
    tl.store(mass_max_ptr + off, blk_max)
    tl.store(mass_idx_ptr + off, blk_idx)


@triton.jit(
    do_not_specialize=[
        "rows",
        "embed_vocab",
        "rank",
        "anchor_stride",
        "slots_stride",
        "embed_row_stride",
        "out_embed_row_stride",
    ],
    do_not_specialize_on_alignment=[
        "anchor_ptr",
        "slots_ptr",
        "embedding_ptr",
        "any_filtered_ptr",
    ],
)
def _dspark_markov_init_kernel(
    anchor_ptr,
    slots_ptr,
    temperature_pool_ptr,
    top_k_pool_ptr,
    top_p_pool_ptr,
    seed_pool_ptr,
    embedding_ptr,
    out_embed_ptr,
    out_temp_ptr,
    out_top_k_ptr,
    out_top_p_ptr,
    out_seed_ptr,
    any_filtered_ptr,
    rows,
    embed_vocab,
    rank,
    anchor_stride,
    slots_stride,
    embed_row_stride,
    out_embed_row_stride,
    COPY_K: tl.constexpr,
    max_top_k: tl.constexpr,
    track_any_filtered: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    zero64 = tl.zeros((), dtype=tl.int64)
    slot = tl.load(slots_ptr + row * (zero64 + slots_stride)).to(tl.int64)
    top_k = tl.load(top_k_pool_ptr + slot)
    top_p = tl.load(top_p_pool_ptr + slot)
    tl.store(out_temp_ptr + row, tl.load(temperature_pool_ptr + slot))
    tl.store(out_top_k_ptr + row, top_k)
    tl.store(out_top_p_ptr + row, top_p)
    tl.store(out_seed_ptr + row, tl.load(seed_pool_ptr + slot))
    if track_any_filtered:
        needs_filter = ~_record_direct(top_k, top_p, max_top_k)
        if needs_filter:
            tl.store(any_filtered_ptr, needs_filter)

    anchor = tl.load(anchor_ptr + row * (zero64 + anchor_stride)).to(tl.int32)
    # Graph padding rows may carry out-of-range anchors; clamp before indexing.
    clamped = tl.minimum(tl.maximum(anchor, 0), embed_vocab - 1).to(tl.int64)
    src_base = embedding_ptr + clamped * (zero64 + embed_row_stride)
    dst_base = out_embed_ptr + row * (zero64 + out_embed_row_stride)
    for k_start in range(0, rank, COPY_K):
        k_offs = k_start + tl.arange(0, COPY_K)
        k_mask = k_offs < rank
        vals = tl.load(src_base + k_offs, mask=k_mask, other=0.0)
        tl.store(dst_base + k_offs, vals, mask=k_mask)


register_triton_warmup(
    _dspark_markov_init_kernel,
    variants=lambda bound: (
        ({"track_any_filtered": (False, True)},)
        if bound["any_filtered_ptr"].dtype == torch.bool
        else ()
    ),
)


@triton.jit(
    do_not_specialize=[
        "rows",
        "step",
        "vocab_size",
        "base_row_stride",
        "base_step_stride",
        "probs_row_stride",
        "partial_stride",
    ],
    do_not_specialize_on_alignment=[
        "base_ptr",
        "probs_ptr",
    ],
)
def _dspark_markov_stage1_kernel(
    base_ptr,
    probs_ptr,
    temps_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_idx_ptr,
    rows,
    step,
    vocab_size,
    base_row_stride,
    base_step_stride,
    probs_row_stride,
    partial_stride,
    BLOCK_V: tl.constexpr,
):
    """Add base logits to bigram bias and compute block softmax statistics.

    Reads the precomputed bigram bias from ``probs_ptr``, adds
    ``base_ptr[:, step]``, and overwrites ``probs_ptr`` in place with the
    unnormalized FP32 logits. Overwrites ``partial_max_ptr``,
    ``partial_sum_ptr``, and ``partial_idx_ptr`` in place with the per-block
    reduction outputs: maximum logit, temperature-scaled ``exp2`` sum, and
    lowest-index argmax.
    """
    block_id = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    if row >= rows:
        return
    zero64 = tl.zeros((), dtype=tl.int64)

    temp = tl.maximum(tl.load(temps_ptr + row).to(tl.float32), 1.0e-20)
    inv_temp_log2e = _LOG2E / temp

    offs = block_id * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab_size
    base_row_ptr = (
        base_ptr
        + (zero64 + step) * (zero64 + base_step_stride)
        + row * (zero64 + base_row_stride)
    )
    probs_row_ptr = probs_ptr + row * (zero64 + probs_row_stride)

    # Stream read-once base logits with evict_first and keep workspace.probs
    # hot in L2 (evict_last) for the immediately following stage2_norm pass.
    base = tl.load(
        base_row_ptr + offs,
        mask=mask,
        other=float("-inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    bias = tl.load(
        probs_row_ptr + offs,
        mask=mask,
        other=0.0,
        eviction_policy="evict_last",
    ).to(tl.float32)
    logits = base + bias
    tl.store(probs_row_ptr + offs, logits, mask=mask, eviction_policy="evict_last")

    valid_logits = tl.where(mask, logits, float("-inf"))
    blk_max = tl.max(valid_logits, axis=0)
    blk_exp = tl.where(
        mask & (valid_logits != float("-inf")) & (blk_max != float("-inf")),
        tl.exp2((valid_logits - blk_max) * inv_temp_log2e),
        0.0,
    )
    blk_sum = tl.sum(blk_exp, axis=0)
    blk_idx = tl.min(
        tl.where(mask & (valid_logits == blk_max), offs, vocab_size), axis=0
    )

    out_off = row * (zero64 + partial_stride) + block_id
    tl.store(partial_max_ptr + out_off, blk_max)
    tl.store(partial_sum_ptr + out_off, blk_sum)
    tl.store(partial_idx_ptr + out_off, blk_idx)


@triton.jit(
    do_not_specialize=[
        "rows",
        "step",
        "partial_stride",
    ],
)
def _dspark_markov_stage1_vector_kernel(
    base_ptr,
    probs_ptr,
    temps_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_idx_ptr,
    rows,
    step,
    vocab_size,
    base_row_stride,
    base_step_stride,
    probs_row_stride,
    partial_stride,
    BLOCK_V: tl.constexpr,
):
    """Specialize on storage and tail-mask alignment for direct recording."""
    _dspark_markov_stage1_kernel(
        base_ptr,
        probs_ptr,
        temps_ptr,
        partial_max_ptr,
        partial_sum_ptr,
        partial_idx_ptr,
        rows,
        step,
        vocab_size,
        base_row_stride,
        base_step_stride,
        probs_row_stride,
        partial_stride,
        BLOCK_V,
    )


@triton.jit(
    do_not_specialize=[
        "rows",
        "step",
        "vocab_size",
        "rank",
        "base_row_stride",
        "base_step_stride",
        "embed_row_stride",
        "proj_row_stride",
        "probs_row_stride",
        "partial_stride",
    ],
    do_not_specialize_on_alignment=[
        "base_ptr",
        "embed_ptr",
        "proj_ptr",
        "probs_ptr",
    ],
)
def _dspark_markov_stage1_triton_dot_kernel(
    base_ptr,
    embed_ptr,
    proj_ptr,
    temps_ptr,
    probs_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_idx_ptr,
    rows,
    step,
    vocab_size,
    rank,
    base_row_stride,
    base_step_stride,
    embed_row_stride,
    proj_row_stride,
    probs_row_stride,
    partial_stride,
    ROWS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SUB_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    block_id = tl.program_id(0)
    row_offs = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    row_mask = row_offs < rows
    zero64 = tl.zeros((), dtype=tl.int64)

    temp = tl.load(temps_ptr + row_offs, mask=row_mask, other=1.0).to(tl.float32)
    safe_temp = tl.maximum(temp, 1.0e-20)
    inv_temp_log2e = _LOG2E / safe_temp

    block_start = block_id * BLOCK_V
    base_step_ptr = base_ptr + (zero64 + step) * (zero64 + base_step_stride)
    embed_base = embed_ptr + row_offs[:, None].to(tl.int64) * (
        zero64 + embed_row_stride
    )
    probs_base = probs_ptr + row_offs[:, None].to(tl.int64) * (
        zero64 + probs_row_stride
    )
    row_base_ptr = base_step_ptr + row_offs[:, None].to(tl.int64) * (
        zero64 + base_row_stride
    )

    blk_max = tl.full((ROWS,), float("-inf"), dtype=tl.float32)
    blk_sum = tl.full((ROWS,), 0.0, dtype=tl.float32)
    blk_idx = tl.full((ROWS,), vocab_size, dtype=tl.int32)

    for sub in range(0, BLOCK_V, SUB_V):
        if block_start + sub < vocab_size:
            col_offs = block_start + sub + tl.arange(0, SUB_V)
            col_mask = col_offs < vocab_size
            proj_base = proj_ptr + col_offs[:, None].to(tl.int64) * (
                zero64 + proj_row_stride
            )

            acc = tl.zeros((ROWS, SUB_V), dtype=tl.float32)
            for k_start in range(0, rank, BLOCK_K):
                k_offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = k_offs < rank
                a = tl.load(
                    embed_base + k_offs[None, :],
                    mask=row_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                b = tl.load(
                    proj_base + k_offs[None, :],
                    mask=col_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                if USE_IEEE_DOT:
                    acc = tl.dot(a, tl.trans(b), acc=acc, input_precision="ieee")
                else:
                    acc = tl.dot(a, tl.trans(b), acc=acc)

            base = tl.load(
                row_base_ptr + col_offs[None, :],
                mask=row_mask[:, None] & col_mask[None, :],
                other=float("-inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            logits = base + acc
            tl.store(
                probs_base + col_offs[None, :],
                logits,
                mask=row_mask[:, None] & col_mask[None, :],
                eviction_policy="evict_last",
            )

            sub_logits = tl.where(col_mask[None, :], logits, float("-inf"))
            sub_max = tl.max(sub_logits, axis=1)
            new_max = tl.maximum(blk_max, sub_max)
            rescale = tl.where(
                blk_max == float("-inf"),
                0.0,
                tl.exp2((blk_max - new_max) * inv_temp_log2e),
            )
            sub_exp = tl.where(
                col_mask[None, :]
                & (sub_logits != float("-inf"))
                & (new_max[:, None] != float("-inf")),
                tl.exp2((sub_logits - new_max[:, None]) * inv_temp_log2e[:, None]),
                0.0,
            )
            sub_sum = tl.sum(sub_exp, axis=1)
            blk_sum = blk_sum * rescale + sub_sum

            # Track exact lowest-index argmax per block for top_k == 1 rows.
            is_best = col_mask[None, :] & (sub_logits == sub_max[:, None])
            sub_idx = tl.min(tl.where(is_best, col_offs[None, :], vocab_size), axis=1)
            take_sub = (sub_max > blk_max) | (
                (sub_max == blk_max) & (sub_idx < blk_idx)
            )
            blk_idx = tl.where(take_sub, sub_idx, blk_idx)
            blk_max = new_max

    out_offs = row_offs.to(tl.int64) * (zero64 + partial_stride) + block_id
    tl.store(partial_max_ptr + out_offs, blk_max, mask=row_mask)
    tl.store(partial_sum_ptr + out_offs, blk_sum, mask=row_mask)
    tl.store(partial_idx_ptr + out_offs, blk_idx, mask=row_mask)


# Keep ``base_row_stride``, ``base_step_stride``, ``vocab_size``, and
# ``base_ptr`` alignment-specialized so Triton emits 128-bit vectorized loads
# for BF16/FP32 base logits (aligned by the readonly-path precondition).
@triton.jit(
    do_not_specialize=[
        "rows",
        "step",
        "partial_stride",
    ],
)
def _dspark_markov_stage1_readonly_kernel(
    base_ptr,
    temps_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_idx_ptr,
    rows,
    step,
    vocab_size,
    base_row_stride,
    base_step_stride,
    partial_stride,
    block_v: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Reduce in-place biased FP32 or BF16 logits without workspace probs."""
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    block_id = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    if row >= rows:
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return
    zero64 = tl.zeros((), dtype=tl.int64)
    temp = tl.maximum(tl.load(temps_ptr + row).to(tl.float32), 1.0e-20)
    inv_temp_log2e = _LOG2E / temp
    offs = block_id * block_v + tl.arange(0, block_v)
    mask = offs < vocab_size
    base_row_ptr = (
        base_ptr
        + (zero64 + step) * (zero64 + base_step_stride)
        + row * (zero64 + base_row_stride)
    )
    logits = tl.load(
        base_row_ptr + offs,
        mask=mask,
        other=float("-inf"),
        eviction_policy="evict_first",
    ).to(tl.float32)
    valid_logits = tl.where(mask, logits, float("-inf"))
    blk_max = tl.max(valid_logits, axis=0)
    blk_exp = tl.where(
        mask & (valid_logits != float("-inf")) & (blk_max != float("-inf")),
        tl.exp2((valid_logits - blk_max) * inv_temp_log2e),
        0.0,
    )
    blk_sum = tl.sum(blk_exp, axis=0)
    blk_idx = tl.min(
        tl.where(mask & (valid_logits == blk_max), offs, vocab_size), axis=0
    )
    out_off = row * (zero64 + partial_stride) + block_id
    tl.store(partial_max_ptr + out_off, blk_max)
    tl.store(partial_sum_ptr + out_off, blk_sum)
    tl.store(partial_idx_ptr + out_off, blk_idx)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


# The vocabulary bound controls the tail mask. Let Triton specialize on
# its alignment as well as that of the pointers and strides for vector I/O.
# Keep the two destinations separate so both stores retain that alignment.
@triton.jit(
    do_not_specialize=[
        "step",
        "num_blocks",
        "partial_stride",
        "write_slots_stride",
    ],
    do_not_specialize_on_alignment=[
        "write_slots_ptr",
    ],
)
def _dspark_markov_stage2_norm_kernel(
    src_ptr,
    probs_ptr,
    temps_ptr,
    top_ks_ptr,
    top_ps_ptr,
    write_slots_ptr,
    draft_probs_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_idx_ptr,
    mass_sum_ptr,
    mass_max_ptr,
    mass_idx_ptr,
    step,
    vocab_size,
    num_blocks,
    src_row_stride,
    src_step_stride,
    probs_row_stride,
    partial_stride,
    write_slots_stride,
    draft_probs_slot_stride,
    draft_probs_step_stride,
    BLOCK_V: tl.constexpr,
    BLOCK_P: tl.constexpr,
    max_top_k: tl.constexpr,
    record_uncut: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Normalize one block of a step's logits into probabilities.

    Reads logits from ``src_ptr`` (either ``probs_ptr`` or in-place biased
    ``base_logits``). With ``record_uncut``, a row the renorm will skip
    writes its probabilities straight into ``draft_probs_ptr[write_slot,
    step]`` and its block's draw statistics into ``mass_*``; every other row
    writes probabilities into ``probs_ptr``.
    """
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    block_id = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)

    p = tl.arange(0, BLOCK_P)
    p_mask = p < num_blocks
    p_base = row * (zero64 + partial_stride) + p
    p_max = tl.load(partial_max_ptr + p_base, mask=p_mask, other=float("-inf"))
    global_max = tl.max(p_max, axis=0)

    top_k = tl.load(top_ks_ptr + row)
    offs = block_id * BLOCK_V + tl.arange(0, BLOCK_V)
    n_mask = offs < vocab_size
    src = (
        src_ptr
        + (zero64 + step) * (zero64 + src_step_stride)
        + row * (zero64 + src_row_stride)
        + offs
    )
    dst = probs_ptr + row * (zero64 + probs_row_stride) + offs

    if top_k == 1:
        p_idx = tl.load(partial_idx_ptr + p_base, mask=p_mask, other=vocab_size)
        win_idx = tl.min(
            tl.where(p_mask & (p_max == global_max), p_idx, vocab_size), axis=0
        )
        p_out = tl.where(n_mask & (offs == win_idx), 1.0, 0.0).to(tl.float32)
    else:
        temp = tl.maximum(tl.load(temps_ptr + row).to(tl.float32), 1.0e-20)
        inv_temp_log2e = _LOG2E / temp
        p_sum = tl.load(partial_sum_ptr + p_base, mask=p_mask, other=0.0)
        exp_diff = tl.where(
            p_mask & (p_max != float("-inf")) & (p_sum > 0.0),
            tl.exp2((p_max - global_max) * inv_temp_log2e),
            0.0,
        )
        total_sum = tl.sum(p_sum * exp_diff, axis=0)
        logits = tl.load(
            src, mask=n_mask, other=float("-inf"), eviction_policy="evict_first"
        ).to(tl.float32)
        valid = (
            n_mask
            & (logits != float("-inf"))
            & (global_max != float("-inf"))
            & (total_sum > 0.0)
        )
        if record_uncut:
            inv_total = tl.where(total_sum > 0.0, 1.0 / total_sum, 0.0)
            p_out = tl.where(
                valid,
                tl.exp2((logits - global_max) * inv_temp_log2e) * inv_total,
                0.0,
            )
        else:
            p_out = tl.where(
                valid,
                tl.exp2((logits - global_max) * inv_temp_log2e) / total_sum,
                0.0,
            )

    if record_uncut:
        top_p = tl.load(top_ps_ptr + row)
        if _record_direct(top_k, top_p, max_top_k):
            write_slot = tl.load(
                write_slots_ptr + row * (zero64 + write_slots_stride)
            ).to(tl.int64)
            draft_dst = (
                draft_probs_ptr
                + write_slot * (zero64 + draft_probs_slot_stride)
                + (zero64 + step) * (zero64 + draft_probs_step_stride)
                + offs
            )
            tl.store(draft_dst, p_out, mask=n_mask, eviction_policy="evict_first")
            _store_block_mass(
                p_out,
                offs,
                n_mask,
                vocab_size,
                mass_sum_ptr,
                mass_max_ptr,
                mass_idx_ptr,
                row * (zero64 + partial_stride) + block_id,
            )
        else:
            tl.store(dst, p_out, mask=n_mask, eviction_policy="evict_first")
    else:
        tl.store(dst, p_out, mask=n_mask, eviction_policy="evict_last")
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "step",
        "vocab_size",
        "probs_row_stride",
        "draft_probs_slot_stride",
        "draft_probs_step_stride",
        "write_slots_stride",
        "mass_stride",
    ],
    do_not_specialize_on_alignment=[
        "probs_ptr",
        "write_slots_ptr",
        "draft_probs_ptr",
    ],
)
def _dspark_scatter_and_mass_kernel(
    probs_ptr,
    write_slots_ptr,
    draft_probs_ptr,
    mass_max_ptr,
    mass_sum_ptr,
    mass_idx_ptr,
    step,
    vocab_size,
    probs_row_stride,
    draft_probs_slot_stride,
    draft_probs_step_stride,
    write_slots_stride,
    mass_stride,
    BLOCK_V: tl.constexpr,
):
    block_id = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)

    offs = block_id * BLOCK_V + tl.arange(0, BLOCK_V)
    n_mask = offs < vocab_size
    src = probs_ptr + row * (zero64 + probs_row_stride) + offs
    write_slot = tl.load(write_slots_ptr + row * (zero64 + write_slots_stride)).to(
        tl.int64
    )
    dst = (
        draft_probs_ptr
        + write_slot * (zero64 + draft_probs_slot_stride)
        + (zero64 + step) * (zero64 + draft_probs_step_stride)
        + offs
    )
    p = tl.load(src, mask=n_mask, other=0.0, eviction_policy="evict_last").to(
        tl.float32
    )
    tl.store(dst, p, mask=n_mask, eviction_policy="evict_first")
    _store_block_mass(
        p,
        offs,
        n_mask,
        vocab_size,
        mass_sum_ptr,
        mass_max_ptr,
        mass_idx_ptr,
        row * (zero64 + mass_stride) + block_id,
    )


@triton.jit(
    do_not_specialize=[
        "step",
        "write_slots_stride",
        "mass_stride",
    ],
    do_not_specialize_on_alignment=[
        "write_slots_ptr",
    ],
)
def _dspark_scatter_filtered_kernel(
    probs_ptr,
    write_slots_ptr,
    draft_probs_ptr,
    mass_max_ptr,
    mass_sum_ptr,
    mass_idx_ptr,
    step,
    vocab_size,
    probs_row_stride,
    draft_probs_slot_stride,
    draft_probs_step_stride,
    write_slots_stride,
    mass_stride,
    BLOCK_V: tl.constexpr,
    top_ks_ptr,
    top_ps_ptr,
    max_top_k: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    if _record_direct(tl.load(top_ks_ptr + row), tl.load(top_ps_ptr + row), max_top_k):
        return
    _dspark_scatter_and_mass_kernel(
        probs_ptr,
        write_slots_ptr,
        draft_probs_ptr,
        mass_max_ptr,
        mass_sum_ptr,
        mass_idx_ptr,
        step,
        vocab_size,
        probs_row_stride,
        draft_probs_slot_stride,
        draft_probs_step_stride,
        write_slots_stride,
        mass_stride,
        BLOCK_V,
    )


# Keep ``draft_probs_ptr``, its row/step strides, and ``vocab_size``
# alignment-specialized so winning-tile CDF loads vectorize to 128-bit reads.
@triton.jit(
    do_not_specialize=[
        "step",
        "embed_vocab",
        "rank",
        "num_blocks",
        "write_slots_stride",
        "mass_stride",
        "seeds_stride",
        "pos_stride",
        "position_delta",
        "rng_tag",
        "out_row_stride",
        "out_col_stride",
        "embed_row_stride",
        "out_embed_row_stride",
    ],
    do_not_specialize_on_alignment=[
        "write_slots_ptr",
        "seeds_ptr",
        "positions_ptr",
        "out_tokens_ptr",
        "embedding_ptr",
        "out_embed_ptr",
    ],
)
def _dspark_select_and_embed_kernel(
    draft_probs_ptr,
    write_slots_ptr,
    mass_max_ptr,
    mass_sum_ptr,
    mass_idx_ptr,
    seeds_ptr,
    positions_ptr,
    out_tokens_ptr,
    embedding_ptr,
    out_embed_ptr,
    step,
    vocab_size,
    embed_vocab,
    rank,
    num_blocks,
    draft_probs_slot_stride,
    draft_probs_step_stride,
    write_slots_stride,
    mass_stride,
    seeds_stride,
    pos_stride,
    position_delta,
    rng_tag,
    out_row_stride,
    out_col_stride,
    embed_row_stride,
    out_embed_row_stride,
    BLOCK_V: tl.constexpr,
    BLOCK_P: tl.constexpr,
    COPY_K: tl.constexpr,
    GATHER_EMBED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)

    p = tl.arange(0, BLOCK_P)
    p_mask = p < num_blocks
    p_base = row * (zero64 + mass_stride) + p

    masses = tl.load(mass_sum_ptr + p_base, mask=p_mask, other=0.0)
    total_mass = tl.sum(masses, axis=0)
    cum = tl.cumsum(masses, axis=0)

    seed = tl.load(seeds_ptr + row * (zero64 + seeds_stride)).to(tl.int64)
    position = tl.load(positions_ptr + row * (zero64 + pos_stride)).to(tl.int64) + (
        zero64 + position_delta
    )
    coin = _philox4x32_10_uniform(seed, position, rng_tag)
    threshold = coin * total_mass

    p_max = tl.load(mass_max_ptr + p_base, mask=p_mask, other=-1.0)
    p_idx = tl.load(mass_idx_ptr + p_base, mask=p_mask, other=vocab_size)
    g_max = tl.max(p_max, axis=0)
    fallback_tok = tl.min(
        tl.where(p_mask & (p_max == g_max), p_idx, vocab_size), axis=0
    )

    hit = p_mask & (cum > threshold)
    blk = tl.min(tl.where(hit, p, num_blocks), axis=0)
    sampled = fallback_tok
    if (total_mass > 0.0) & (blk < num_blocks):
        before = tl.sum(tl.where(p == blk, cum - masses, 0.0), axis=0)
        offs = blk * BLOCK_V + tl.arange(0, BLOCK_V)
        in_blk = offs < vocab_size
        if write_slots_ptr is None:
            base = row * (zero64 + draft_probs_slot_stride)
        else:
            slot = tl.load(write_slots_ptr + row * (zero64 + write_slots_stride)).to(
                tl.int64
            )
            base = slot * (zero64 + draft_probs_slot_stride) + (zero64 + step) * (
                zero64 + draft_probs_step_stride
            )
        vals = tl.load(draft_probs_ptr + base + offs, mask=in_blk, other=0.0)
        prefix = before + tl.cumsum(vals, axis=0)
        cand = tl.min(
            tl.where(in_blk & (vals > 0.0) & (prefix > threshold), offs, vocab_size),
            axis=0,
        )
        sampled = tl.where(cand < vocab_size, cand, fallback_tok)

    sampled_i32 = sampled.to(tl.int32)
    tl.store(
        out_tokens_ptr
        + row * (zero64 + out_row_stride)
        + (zero64 + step) * (zero64 + out_col_stride),
        sampled_i32,
    )

    if GATHER_EMBED:
        clamped = tl.minimum(tl.maximum(sampled_i32, 0), embed_vocab - 1).to(tl.int64)
        src_base = embedding_ptr + clamped * (zero64 + embed_row_stride)
        dst_base = out_embed_ptr + row * (zero64 + out_embed_row_stride)
        for k_start in range(0, rank, COPY_K):
            k_offs = k_start + tl.arange(0, COPY_K)
            k_mask = k_offs < rank
            vals = tl.load(src_base + k_offs, mask=k_mask, other=0.0)
            tl.store(dst_base + k_offs, vals, mask=k_mask)


def _has_disjoint_step_slices(
    base_logits: torch.Tensor, rows: int, block: int, vocab_size: int
) -> bool:
    """Return whether step slices in ``base_logits`` are pairwise disjoint.

    Args:
        base_logits: ``[rows, block, local_vocab]`` tensor with unit vocab
            stride.
        rows: Active batch rows written in place.
        block: Total step slices in ``base_logits``.
        vocab_size: Valid vocabulary columns per slice.

    Returns:
        True when every ``(row, step)`` slice of width ``vocab_size`` occupies
        a disjoint memory range and ``stride(0) >= vocab_size``.
    """
    row_stride = base_logits.stride(0)
    step_stride = base_logits.stride(1)
    if row_stride < vocab_size:
        return False
    if block == 1:
        return True
    row_major = step_stride >= vocab_size and (
        rows == 1 or row_stride >= block * step_stride
    )
    step_major = step_stride >= rows * row_stride
    return row_major or step_major


def _validate_dspark_markov_softmax_inputs(
    base_logits: torch.Tensor,
    step: int,
    anchor_ids: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    slots: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    write_slots: torch.Tensor | None,
    draft_probs: torch.Tensor | None,
) -> tuple[int, int, int]:
    """Validate DSpark Markov softmax inputs and return ``(rows, block, rank)``.

    Args:
        base_logits: ``[rows, block, local_vocab]`` precomputed step logits.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices.
        workspace: Static batch-sized workspace.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        write_slots: Optional destination slots for direct recording.
        draft_probs: Optional proposal table for direct recording.

    Returns:
        Tuple ``(rows, block, rank)`` validated against ``workspace``.
    """
    if base_logits.ndim != 3 or base_logits.stride(2) != 1:
        raise ValueError("base_logits must be a 3D tensor with contiguous vocab axis")
    rows, block, local_vocab = base_logits.shape
    if not 0 <= step < block:
        raise ValueError(f"step {step} is outside the block of {block}")
    if vocab_size <= 0 or vocab_size > local_vocab:
        raise ValueError(
            f"vocab_size={vocab_size} must be in (0, local_vocab={local_vocab}]"
        )
    if workspace.draw_stats is not None:
        if write_slots is None or draft_probs is None:
            raise ValueError("direct recording requires write_slots and draft_probs")
        _validate_draft_probs(draft_probs, step, vocab_size)
        if write_slots.shape != (rows,) or write_slots.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("write_slots must be an integer vector of length rows")
        if (
            write_slots.device != base_logits.device
            or draft_probs.device != base_logits.device
        ):
            raise ValueError("direct recording tensors must be on the logits device")
    elif write_slots is not None or draft_probs is not None:
        raise ValueError("direct recording requires a workspace with draw statistics")
    if embedding.ndim != 2 or projection.ndim != 2:
        raise ValueError("embedding and projection must be 2D tensors")
    if embedding.dtype != projection.dtype:
        raise ValueError("embedding and projection must share dtype")
    if embedding.stride(1) != 1 or projection.stride(1) != 1:
        raise ValueError("embedding and projection rank axes must be contiguous")
    rank = embedding.shape[1]
    if projection.shape[1] != rank or projection.shape[0] < vocab_size:
        raise ValueError("projection shape does not match rank and vocab_size")
    if (
        workspace.vocab_size != vocab_size
        or workspace.rank != rank
        or workspace.markov_embed.dtype != embedding.dtype
        or workspace.probs.shape[0] < rows
    ):
        raise ValueError("DsparkMarkovSampleWorkspace does not cover this batch")
    if rows > 0 and (slots.shape != (rows,) or anchor_ids.shape != (rows,)):
        raise ValueError("slots and anchor_ids must have shape (rows,)")
    return rows, block, rank


def _run_dspark_markov_stage1(
    base_logits: torch.Tensor,
    step: int,
    rows: int,
    block: int,
    vocab_size: int,
    rank: int,
    num_blocks: int,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    *,
    mutate_logits: bool,
    use_pdl: bool,
    stage_warps: int,
) -> tuple[torch.Tensor, int, int]:
    """Run stage-1 bias add and block reductions, returning stage-2 source view.

    Populates ``workspace.partial_*`` in place. When ``mutate_logits`` is True
    on eligible disjoint CUDA layouts, accumulates bias into ``base_logits`` in
    place and leaves ``workspace.probs`` untouched; otherwise writes biased
    logits into ``workspace.probs``.

    Args:
        base_logits: ``[rows, block, local_vocab]`` precomputed step logits.
        step: Active block step index.
        rows: Active row count.
        block: Block width of ``base_logits``.
        vocab_size: Valid vocabulary width.
        rank: Markov embedding rank.
        num_blocks: Vocabulary tile count for ``workspace.block_size_v``.
        embedding: Bigram embedding table (used for dtype/device checks).
        projection: ``[>= vocab_size, rank]`` bigram projection weights.
        workspace: Static batch-sized workspace.
        mutate_logits: Allow in-place bias accumulation into ``base_logits``.
        use_pdl: Whether to launch the readonly stage-1 kernel with PDL.
        stage_warps: Warp count for aligned stage-1 launches.

    Returns:
        Tuple ``(src_tensor, src_row_stride, src_step_stride)`` naming the
        biased FP32 or BF16 logit buffer stage 2 should read.
    """
    pdl_kw = {"launch_pdl": True} if use_pdl else {}
    base_step = base_logits[:rows, step, :vocab_size]
    base_row_align = 16 // base_logits.element_size()
    if (
        mutate_logits
        and workspace.draw_stats is not None
        and embedding.dtype == torch.bfloat16
        and base_logits.dtype in (torch.float32, torch.bfloat16)
        and embedding.is_cuda
        and torch.version.hip is None
        and vocab_size % 16 == 0
        and rank % 8 == 0
        and _has_disjoint_step_slices(base_logits, rows, block, vocab_size)
        and base_logits.stride(0) % base_row_align == 0
        and base_logits.data_ptr() % 16 == 0
        and base_step.data_ptr() % 16 == 0
        and workspace.markov_embed.data_ptr() % 16 == 0
        and workspace.markov_embed.stride(0) % 8 == 0
        and projection.data_ptr() % 16 == 0
        and projection.stride(0) % 8 == 0
        and has_cublaslt_gemm_nt()
    ):
        cublaslt_gemm_nt_add_inplace(
            workspace.markov_embed[:rows],
            projection[:vocab_size],
            base_step,
        )
        _dspark_markov_stage1_readonly_kernel[(num_blocks, rows)](
            base_logits,
            workspace.temperatures,
            workspace.partial_max,
            workspace.partial_sum,
            workspace.partial_idx,
            rows,
            step,
            vocab_size,
            base_logits.stride(0),
            base_logits.stride(1),
            workspace.partial_max.stride(0),
            block_v=workspace.block_size_v,
            enable_pdl=use_pdl,
            num_warps=stage_warps,
            **pdl_kw,
        )
        return base_logits, base_logits.stride(0), base_logits.stride(1)
    if (
        embedding.dtype in (torch.bfloat16, torch.float16)
        and embedding.is_cuda
        and torch.version.hip is None
    ):
        torch.mm(
            workspace.markov_embed[:rows],
            projection[:vocab_size].T,
            out_dtype=torch.float32,
            out=workspace.probs[:rows],
        )
        # Vectorization can change the FP32 block-sum reduction order.
        # Preserve the original layout for bitwise and non-fused callers.
        stage1 = (
            _dspark_markov_stage1_vector_kernel
            if workspace.draw_stats is not None
            else _dspark_markov_stage1_kernel
        )
        stage1[(num_blocks, rows)](
            base_logits,
            workspace.probs,
            workspace.temperatures,
            workspace.partial_max,
            workspace.partial_sum,
            workspace.partial_idx,
            rows,
            step,
            vocab_size,
            base_logits.stride(0),
            base_logits.stride(1),
            workspace.probs.stride(0),
            workspace.partial_max.stride(0),
            BLOCK_V=workspace.block_size_v,
            num_warps=stage_warps,
        )
    else:
        use_ieee_dot = embedding.dtype == torch.float32
        _dspark_markov_stage1_triton_dot_kernel[
            (num_blocks, triton.cdiv(rows, _BLOCK_M))
        ](
            base_logits,
            workspace.markov_embed,
            projection,
            workspace.temperatures,
            workspace.probs,
            workspace.partial_max,
            workspace.partial_sum,
            workspace.partial_idx,
            rows,
            step,
            vocab_size,
            rank,
            base_logits.stride(0),
            base_logits.stride(1),
            workspace.markov_embed.stride(0),
            projection.stride(0),
            workspace.probs.stride(0),
            workspace.partial_max.stride(0),
            ROWS=_BLOCK_M,
            BLOCK_V=workspace.block_size_v,
            SUB_V=_SUB_V,
            BLOCK_K=_BLOCK_K,
            USE_IEEE_DOT=use_ieee_dot,
            num_warps=4,
        )
    return workspace.probs, workspace.probs.stride(0), 0


def _dspark_markov_softmax_impl(
    base_logits: torch.Tensor,
    step: int,
    anchor_ids: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    slots: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    mutate_logits: bool,
    write_slots: torch.Tensor | None = None,
    draft_probs: torch.Tensor | None = None,
    track_any_filtered: bool,
) -> torch.Tensor:
    """Normalize Markov logits and optionally record rows that skip filtering.

    Args:
        base_logits: ``[rows, block, local_vocab]`` precomputed step logits.
            When ``mutate_logits`` is True and step slices are disjoint, the
            CUDA direct-recording path accumulates the Markov bias into
            ``base_logits[:rows, step, :vocab_size]`` in place.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            ``dspark_markov_sample_workspace``.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Gather per-row scalars and anchor embeddings
            before running the step (required on ``step == 0``).
        mutate_logits: Allow accumulating the bigram bias into
            ``base_logits[:rows, step, :vocab_size]`` in place to skip writing
            intermediate logits through ``workspace.probs``.
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.
        track_any_filtered: Populate ``workspace.any_filtered`` during step-0
            metadata gather. Pass False on uncut graph variants.

    Returns:
        FP32 ``workspace.probs[:rows]``. With direct recording only rows
        requiring filtering are valid here; greedy and unfiltered rows are
        written directly to ``draft_probs[write_slots, step]``.
    """
    rows, block, rank = _validate_dspark_markov_softmax_inputs(
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        workspace,
        vocab_size,
        write_slots,
        draft_probs,
    )
    if rows == 0:
        return workspace.probs[:0]

    num_blocks = triton.cdiv(vocab_size, workspace.block_size_v)
    should_track_any_filtered = (
        track_any_filtered
        and workspace.draw_stats is not None
        and workspace.any_filtered is not None
    )
    if prepare_step_inputs:
        if should_track_any_filtered:
            assert workspace.any_filtered is not None
            workspace.any_filtered.zero_()
        kernel_launcher(_dspark_markov_init_kernel, (rows,))(
            anchor_ids,
            slots,
            temperature_pool,
            top_k_pool,
            top_p_pool,
            seed_pool,
            embedding,
            workspace.markov_embed,
            workspace.temperatures,
            workspace.top_ks,
            workspace.top_ps,
            workspace.seeds,
            (
                workspace.any_filtered
                if workspace.any_filtered is not None
                else workspace.top_ks
            ),
            rows,
            embedding.shape[0],
            rank,
            anchor_ids.stride(0),
            slots.stride(0),
            embedding.stride(0),
            workspace.markov_embed.stride(0),
            COPY_K=_COPY_K,
            max_top_k=FUSED_TOPK_TOPP_MAX_K,
            track_any_filtered=should_track_any_filtered,
        )

    use_pdl = (
        workspace.draw_stats is not None
        and embedding.is_cuda
        and torch.version.hip is None
        and pdl_enabled()
    )
    pdl_kw = {"launch_pdl": True} if use_pdl else {}
    stage_warps = 8 if workspace.block_size_v >= 4096 else 4
    src_ptr, src_row_stride, src_step_stride = _run_dspark_markov_stage1(
        base_logits,
        step,
        rows,
        block,
        vocab_size,
        rank,
        num_blocks,
        embedding,
        projection,
        workspace,
        mutate_logits=mutate_logits,
        use_pdl=use_pdl,
        stage_warps=stage_warps,
    )

    mass_max, mass_sum, mass_idx = workspace.draw_stats or (None, None, None)
    _dspark_markov_stage2_norm_kernel[(num_blocks, rows)](
        src_ptr,
        workspace.probs,
        workspace.temperatures,
        workspace.top_ks,
        workspace.top_ps,
        write_slots,
        draft_probs,
        workspace.partial_max,
        workspace.partial_sum,
        workspace.partial_idx,
        mass_sum,
        mass_max,
        mass_idx,
        step,
        vocab_size,
        num_blocks,
        src_row_stride,
        src_step_stride,
        workspace.probs.stride(0),
        workspace.partial_max.stride(0),
        write_slots.stride(0) if write_slots is not None else 0,
        draft_probs.stride(0) if draft_probs is not None else 0,
        draft_probs.stride(1) if draft_probs is not None else 0,
        BLOCK_V=workspace.block_size_v,
        BLOCK_P=workspace.block_p,
        max_top_k=FUSED_TOPK_TOPP_MAX_K,
        record_uncut=workspace.draw_stats is not None,
        enable_pdl=use_pdl,
        num_warps=stage_warps,
        **pdl_kw,
    )
    return workspace.probs[:rows]


@register_kernel(
    "sampling",
    "dspark_markov_softmax",
    name="triton_dspark_markov_softmax",
    solution="triton",
    signatures=format_signatures(
        "base_logits", "dense", {torch.float32, torch.bfloat16, torch.float16}
    ),
    priority=Priority.PORTABLE,
)
def triton_dspark_markov_softmax(
    base_logits: torch.Tensor,
    step: int,
    anchor_ids: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    slots: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: torch.Tensor | None = None,
    draft_probs: torch.Tensor | None = None,
    track_any_filtered: bool,
) -> torch.Tensor:
    """Normalize Markov logits without mutating ``base_logits``.

    Args:
        base_logits: ``[rows, block, local_vocab]`` read-only step logits.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            ``dspark_markov_sample_workspace``.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Gather per-row scalars and anchor embeddings
            before running the step (required on ``step == 0``).
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.
        track_any_filtered: Populate ``workspace.any_filtered`` during step-0
            metadata gather. Pass False on uncut graph variants.

    Returns:
        FP32 ``workspace.probs[:rows]`` populated with normalized probabilities
        for rows requiring filtering.
    """
    return _dspark_markov_softmax_impl(
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        mutate_logits=False,
        write_slots=write_slots,
        draft_probs=draft_probs,
        track_any_filtered=track_any_filtered,
    )


@register_kernel(
    "sampling",
    "dspark_markov_softmax_inplace",
    name="triton_dspark_markov_softmax_inplace",
    solution="triton",
    signatures=format_signatures(
        "base_logits", "dense", {torch.float32, torch.bfloat16, torch.float16}
    ),
    priority=Priority.PORTABLE,
)
def triton_dspark_markov_softmax_inplace(
    base_logits: torch.Tensor,
    step: int,
    anchor_ids: torch.Tensor,
    embedding: torch.Tensor,
    projection: torch.Tensor,
    slots: torch.Tensor,
    temperature_pool: torch.Tensor,
    top_k_pool: torch.Tensor,
    top_p_pool: torch.Tensor,
    seed_pool: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    prepare_step_inputs: bool,
    write_slots: torch.Tensor | None = None,
    draft_probs: torch.Tensor | None = None,
    track_any_filtered: bool,
) -> torch.Tensor:
    """Normalize Markov logits, accumulating bias into ``base_logits`` in place.

    When direct recording is enabled and step slices in ``base_logits`` are
    disjoint and aligned, accumulates the bigram bias into
    ``base_logits[:rows, step, :vocab_size]`` in place to skip writing logits
    through ``workspace.probs``. Falls back to ``workspace.probs`` otherwise.

    Args:
        base_logits: ``[rows, block, local_vocab]`` step logits; step slice may
            be overwritten in place.
        step: Block step in ``[0, block)``.
        anchor_ids: ``[rows]`` anchor tokens preceding ``step == 0``.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        projection: ``[proj_vocab, rank]`` bigram projection weights.
        slots: ``[rows]`` request pool indices selecting sampling metadata.
        temperature_pool: Pool-indexed FP32 sampling temperatures.
        top_k_pool: Pool-indexed int32 Top-K cutoffs (``1`` denotes greedy).
        top_p_pool: Pool-indexed FP32 Top-P cutoffs.
        seed_pool: Pool-indexed int64 Philox seeds.
        workspace: Static batch-sized workspace from
            ``dspark_markov_sample_workspace``.
        vocab_size: Valid vocabulary width (``<= local_vocab``).
        prepare_step_inputs: Gather per-row scalars and anchor embeddings
            before running the step (required on ``step == 0``).
        write_slots: Destination slot per row for direct recording.
        draft_probs: FP32 proposal table for direct recording.
        track_any_filtered: Populate ``workspace.any_filtered`` during step-0
            metadata gather. Pass False on uncut graph variants.

    Returns:
        FP32 ``workspace.probs[:rows]`` populated with normalized probabilities
        for rows requiring filtering.
    """
    return _dspark_markov_softmax_impl(
        base_logits,
        step,
        anchor_ids,
        embedding,
        projection,
        slots,
        temperature_pool,
        top_k_pool,
        top_p_pool,
        seed_pool,
        workspace,
        vocab_size,
        prepare_step_inputs=prepare_step_inputs,
        mutate_logits=True,
        write_slots=write_slots,
        draft_probs=draft_probs,
        track_any_filtered=track_any_filtered,
    )


def _launch_dspark_probs_scatter(
    probs: torch.Tensor,
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
    step: int,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    rows: int,
    num_blocks: int,
    direct: bool,
) -> None:
    """Launch the probability scatter and block-mass reduction kernel.

    Writes normalized probabilities from ``probs`` into
    ``draft_probs[write_slots, step, :vocab_size]`` and updates per-block draw
    statistics in ``workspace.draw_stats`` (when ``direct`` is True) or
    ``workspace.partial_*`` (otherwise).

    Args:
        probs: ``[rows, vocab_size]`` contiguous FP32 probabilities.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column written in ``draft_probs``.
        workspace: Static batch-sized workspace holding draw statistics.
        vocab_size: Normalized vocabulary width.
        rows: Active batch row count.
        num_blocks: Vocabulary tile count for ``workspace.block_size_v``.
        direct: Skip greedy and unfiltered rows already written by stage 2.
    """
    mass_max, mass_sum, mass_idx = workspace.draw_stats or (
        workspace.partial_max,
        workspace.partial_sum,
        workspace.partial_idx,
    )
    # The ordinary kernel keeps its original scalar reduction layout.
    # The filtered-only wrapper can vectorize aligned loads and stores.
    scatter = _dspark_scatter_and_mass_kernel
    filters = {}
    if direct:
        scatter = _dspark_scatter_filtered_kernel
        filters = {
            "top_ks_ptr": workspace.top_ks,
            "top_ps_ptr": workspace.top_ps,
            "max_top_k": FUSED_TOPK_TOPP_MAX_K,
        }
    scatter[(num_blocks, rows)](
        probs,
        write_slots,
        draft_probs,
        mass_max,
        mass_sum,
        mass_idx,
        step,
        vocab_size,
        probs.stride(0),
        draft_probs.stride(0),
        draft_probs.stride(1),
        write_slots.stride(0),
        mass_sum.stride(0),
        BLOCK_V=workspace.block_size_v,
        num_warps=8 if workspace.block_size_v >= 4096 else 4,
        **filters,
    )


def _launch_dspark_select_and_embed(
    probs: torch.Tensor,
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
    step: int,
    seeds: torch.Tensor,
    base_positions: torch.Tensor,
    position_delta: int,
    rng_tag: int,
    embedding: torch.Tensor,
    next_tokens_out: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    rows: int,
    num_blocks: int,
    rank: int,
    direct: bool,
    gather_next_embed: bool,
) -> None:
    """Draw step tokens from recorded block statistics and prefetch embeddings.

    Reads per-block masses and maxima from ``workspace.draw_stats`` (when
    ``direct`` is True) or ``workspace.partial_*`` (otherwise), samples one
    token per row into ``next_tokens_out[:, step]``, and optionally prefetches
    the sampled tokens' bigram embeddings into ``workspace.markov_embed``.

    Args:
        probs: ``[rows, vocab_size]`` FP32 probabilities (used when ``direct``
            is False).
        write_slots: ``[rows]`` pool rows in ``draft_probs`` (used when
            ``direct`` is True).
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column in ``draft_probs`` and ``next_tokens_out``.
        seeds: ``[rows]`` int64 Philox seeds.
        base_positions: ``[rows]`` int64 base positions.
        position_delta: Additive step offset applied modulo ``2**64``.
        rng_tag: Philox counter namespace tag.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        next_tokens_out: ``[rows, > step]`` int32 destination token table.
        workspace: Static batch-sized workspace.
        vocab_size: Normalized vocabulary width.
        rows: Active batch row count.
        num_blocks: Vocabulary tile count for ``workspace.block_size_v``.
        rank: Markov bigram embedding rank.
        direct: Sample from ``draft_probs[write_slots, step]`` and
            ``workspace.draw_stats`` instead of ``probs``.
        gather_next_embed: Prefetch sampled tokens' embeddings for step + 1.
    """
    mass_max, mass_sum, mass_idx = workspace.draw_stats or (
        workspace.partial_max,
        workspace.partial_sum,
        workspace.partial_idx,
    )
    # Only the slot table holds all final rows when softmax writes directly.
    _dspark_select_and_embed_kernel[(rows,)](
        draft_probs if direct else probs,
        write_slots if direct else None,
        mass_max,
        mass_sum,
        mass_idx,
        seeds,
        base_positions,
        next_tokens_out,
        embedding,
        workspace.markov_embed,
        step,
        vocab_size,
        embedding.shape[0],
        rank,
        num_blocks,
        draft_probs.stride(0) if direct else probs.stride(0),
        draft_probs.stride(1) if direct else 0,
        write_slots.stride(0) if direct else 0,
        mass_sum.stride(0),
        seeds.stride(0),
        base_positions.stride(0),
        position_delta,
        rng_tag,
        next_tokens_out.stride(0),
        next_tokens_out.stride(1),
        embedding.stride(0),
        workspace.markov_embed.stride(0),
        BLOCK_V=workspace.block_size_v,
        BLOCK_P=workspace.block_p,
        COPY_K=_COPY_K,
        GATHER_EMBED=gather_next_embed,
        num_warps=8 if workspace.block_size_v >= 4096 else 4,
    )


@register_kernel(
    "sampling",
    "dspark_probs_scatter_filtered",
    name="triton_dspark_probs_scatter_filtered",
    solution="triton",
    signatures=frozenset({format_signature(probs=dense_tensor_format(torch.float32))}),
    priority=Priority.PORTABLE,
)
def triton_dspark_probs_scatter_filtered(
    probs: torch.Tensor,
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
    step: int,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
) -> None:
    """Scatter filtered proposal rows and draw statistics into ``draft_probs``.

    Paired with :func:`triton_dspark_probs_sample_direct` so a CUDA graph
    conditional node can wrap filtering plus scatter while keeping final token
    selection unconditional.

    Args:
        probs: ``[rows, vocab_size]`` contiguous FP32 filtered probabilities.
        write_slots: ``[rows]`` destination pool rows in ``draft_probs``.
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column written in ``draft_probs``.
        workspace: Direct-recording workspace with allocated ``draw_stats``.
        vocab_size: Normalized vocabulary width matching ``workspace``.
    """
    if workspace.draw_stats is None:
        raise ValueError("dspark_probs_scatter_filtered requires direct recording")
    if probs.ndim != 2 or probs.dtype != torch.float32 or probs.stride(1) != 1:
        raise ValueError("probs must be 2D FP32 with contiguous vocabulary axis")
    rows, width = probs.shape
    if width != vocab_size:
        raise ValueError(f"probs width {width} must equal vocab_size {vocab_size}")
    _validate_draft_probs(draft_probs, step, vocab_size)
    if rows == 0:
        return
    if write_slots.shape != (rows,):
        raise ValueError("write_slots must have shape (rows,)")
    num_blocks = triton.cdiv(vocab_size, workspace.block_size_v)
    if (
        workspace.probs.shape[0] < rows
        or not 0 < num_blocks <= workspace.block_p
        or workspace.vocab_size != vocab_size
    ):
        raise ValueError("DsparkMarkovSampleWorkspace does not cover this batch")
    _launch_dspark_probs_scatter(
        probs,
        write_slots,
        draft_probs,
        step,
        workspace,
        vocab_size,
        rows=rows,
        num_blocks=num_blocks,
        direct=True,
    )


@register_kernel(
    "sampling",
    "dspark_probs_sample_direct",
    name="triton_dspark_probs_sample_direct",
    solution="triton",
    signatures=frozenset(
        {format_signature(draft_probs=dense_tensor_format(torch.float32))}
    ),
    priority=Priority.PORTABLE,
)
def triton_dspark_probs_sample_direct(
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
    step: int,
    seeds: torch.Tensor,
    base_positions: torch.Tensor,
    position_delta: int,
    rng_tag: int,
    embedding: torch.Tensor,
    next_tokens_out: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    gather_next_embed: bool,
) -> None:
    """Sample one DSpark Markov token from direct-recorded ``draft_probs``.

    Args:
        write_slots: ``[rows]`` pool rows holding recorded step distributions.
        draft_probs: ``[pool_rows, width, >= vocab_size]`` FP32 proposal table.
        step: Block step column read from ``draft_probs`` and written in
            ``next_tokens_out``.
        seeds: ``[rows]`` int64 Philox seeds.
        base_positions: ``[rows]`` int64 per-row base positions.
        position_delta: Additive step offset applied modulo ``2**64``.
        rng_tag: Philox counter namespace tag.
        embedding: ``[embed_vocab, rank]`` bigram embedding weights.
        next_tokens_out: ``[rows, > step]`` int32 destination token table.
        workspace: Direct-recording workspace populated with ``draw_stats``.
        vocab_size: Normalized vocabulary width matching ``workspace``.
        gather_next_embed: Prefetch sampled tokens' embeddings for step + 1.
    """
    if workspace.draw_stats is None:
        raise ValueError("dspark_probs_sample_direct requires direct recording")
    _validate_draft_probs(draft_probs, step, vocab_size)
    rows = write_slots.shape[0]
    if rows == 0:
        return
    if (
        write_slots.ndim != 1
        or seeds.shape != (rows,)
        or base_positions.shape != (rows,)
    ):
        raise ValueError(
            "write_slots, seeds, and base_positions must have shape (rows,)"
        )
    if (
        next_tokens_out.ndim != 2
        or next_tokens_out.shape[0] != rows
        or next_tokens_out.shape[1] <= step
    ):
        raise ValueError("next_tokens_out shape does not cover (rows, step)")
    if embedding.ndim != 2 or embedding.stride(1) != 1:
        raise ValueError("embedding must be 2D with contiguous rank axis")
    rank = embedding.shape[1]
    if workspace.rank != rank or workspace.markov_embed.dtype != embedding.dtype:
        raise ValueError("workspace embedding shape/dtype mismatch")
    num_blocks = triton.cdiv(vocab_size, workspace.block_size_v)
    if (
        workspace.probs.shape[0] < rows
        or not 0 < num_blocks <= workspace.block_p
        or workspace.vocab_size != vocab_size
    ):
        raise ValueError("DsparkMarkovSampleWorkspace does not cover this batch")
    _launch_dspark_select_and_embed(
        draft_probs,
        write_slots,
        draft_probs,
        step,
        seeds,
        base_positions,
        position_delta,
        rng_tag,
        embedding,
        next_tokens_out,
        workspace,
        vocab_size,
        rows=rows,
        num_blocks=num_blocks,
        rank=rank,
        direct=True,
        gather_next_embed=gather_next_embed,
    )


@register_kernel(
    "sampling",
    "dspark_probs_scatter_and_sample",
    name="triton_dspark_probs_scatter_and_sample",
    solution="triton",
    signatures=frozenset({format_signature(probs=dense_tensor_format(torch.float32))}),
    priority=Priority.PORTABLE,
)
def triton_dspark_probs_scatter_and_sample(
    probs: torch.Tensor,
    write_slots: torch.Tensor,
    draft_probs: torch.Tensor,
    step: int,
    seeds: torch.Tensor,
    base_positions: torch.Tensor,
    position_delta: int,
    rng_tag: int,
    embedding: torch.Tensor,
    next_tokens_out: torch.Tensor,
    workspace: DsparkMarkovSampleWorkspace,
    vocab_size: int,
    *,
    gather_next_embed: bool,
) -> None:
    """Finish recording the filtered rows and sample from the complete law."""
    if probs.ndim != 2 or probs.dtype != torch.float32 or probs.stride(1) != 1:
        raise ValueError("probs must be 2D FP32 with contiguous vocabulary axis")
    rows, width = probs.shape
    if width != vocab_size:
        raise ValueError(f"probs width {width} must equal vocab_size {vocab_size}")
    _validate_draft_probs(draft_probs, step, vocab_size)
    if rows == 0:
        return
    if (
        write_slots.shape != (rows,)
        or seeds.shape != (rows,)
        or base_positions.shape != (rows,)
    ):
        raise ValueError(
            "write_slots, seeds, and base_positions must have shape (rows,)"
        )
    if (
        next_tokens_out.ndim != 2
        or next_tokens_out.shape[0] != rows
        or next_tokens_out.shape[1] <= step
    ):
        raise ValueError("next_tokens_out shape does not cover (rows, step)")
    if embedding.ndim != 2 or embedding.stride(1) != 1:
        raise ValueError("embedding must be 2D with contiguous rank axis")
    rank = embedding.shape[1]
    if workspace.rank != rank or workspace.markov_embed.dtype != embedding.dtype:
        raise ValueError("workspace embedding shape/dtype mismatch")

    num_blocks = triton.cdiv(vocab_size, workspace.block_size_v)
    direct = workspace.draw_stats is not None
    # Standalone scatter uses only the partials and embedding storage.
    # Direct recording also consumes the preceding softmax's row statistics.
    if (
        workspace.probs.shape[0] < rows
        or not 0 < num_blocks <= workspace.block_p
        or (direct and workspace.vocab_size != vocab_size)
    ):
        raise ValueError("DsparkMarkovSampleWorkspace does not cover this batch")
    _launch_dspark_probs_scatter(
        probs,
        write_slots,
        draft_probs,
        step,
        workspace,
        vocab_size,
        rows=rows,
        num_blocks=num_blocks,
        direct=direct,
    )
    _launch_dspark_select_and_embed(
        probs,
        write_slots,
        draft_probs,
        step,
        seeds,
        base_positions,
        position_delta,
        rng_tag,
        embedding,
        next_tokens_out,
        workspace,
        vocab_size,
        rows=rows,
        num_blocks=num_blocks,
        rank=rank,
        direct=direct,
        gather_next_embed=gather_next_embed,
    )
