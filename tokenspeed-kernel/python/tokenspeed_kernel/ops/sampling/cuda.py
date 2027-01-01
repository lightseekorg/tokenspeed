# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""CUDA sampling kernels."""

import os as _os
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_UNCUT,
    DeferredTargetProbs,
    validate_deferred_target,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    resolve_enable_pdl,
)
from tokenspeed_kernel.registry import Priority, error_fn, register_kernel
from tokenspeed_kernel.signature import format_signatures

block_speculative_sampling_sparse_q = error_fn
chain_speculative_sampling_sparse_q = error_fn
chain_speculative_sampling_target_only = error_fn
deferred_chain_verify_supports = lambda *_args, **_kwargs: False  # noqa: E731
# Prepare is a side-stream registration helper. On non-NVIDIA the fused
# kernel doesn't exist, so callers should never reach the renorm path —
# but prepare gets called unconditionally from FlashInfer backends'
# __init__, so we keep it as a silent no-op rather than error_fn.
fused_topk_topp_prepare = lambda *_args, **_kwargs: None  # noqa: E731
fused_topk_topp_renorm = error_fn
fused_topk_topp_workspace_size = error_fn


@contextmanager
def _noop_single_stream_fused_topk_topp() -> Iterator[None]:
    """No-op fallback when the CUDA ``fused_topk_topp`` extension is absent."""
    yield


def _noop_capturing_cuda_graph_for_if_node(
    device: torch.device,
) -> torch.cuda.CUDAGraph | None:
    """Return ``None`` when the CUDA ``fused_topk_topp`` extension is absent."""
    del device
    return None


capturing_cuda_graph_for_if_node = _noop_capturing_cuda_graph_for_if_node
single_stream_fused_topk_topp = _noop_single_stream_fused_topk_topp
verify_chain_greedy = error_fn

# One availability decision for every sampler backend. The 2026-07-14
# misaligned-address quarantine was lifted after
# upstream #683 fixed the kernel's graph-capture addressing without losing
# float4 throughput.
fused_topk_topp_available = False
sparse_speculative_sampling_available = False

# Tiled Triton chain verification splits large vocabularies across CTAs to
# raise SM occupancy while keeping fixed-tile reductions batch-invariant.
_CHAIN_VERIFY_BLOCK_V = 2048
_CHAIN_VERIFY_MIN_VOCAB = 32768
_CHAIN_VERIFY_MAX_DRAFT = 8

if current_platform().is_nvidia:
    try:
        from tokenspeed_kernel._triton import tl, triton
        from tokenspeed_kernel.ops.sampling.triton.draft_prob_verify import (
            _chain_bin,
            _chain_cut,
            _chain_mass,
            _draw_chain_row,
            _empty_residual_target_mode,
            _use_fixed_chain_mass,
        )
        from tokenspeed_kernel.thirdparty.cuda.sampling_chain import (
            block_speculative_sampling_sparse_q,
            chain_speculative_sampling_sparse_q,
        )
        from tokenspeed_kernel.thirdparty.cuda.sampling_chain import (
            chain_speculative_sampling_target_only as _flashinfer_chain_speculative_sampling_target_only,
        )
        from tokenspeed_kernel.thirdparty.cuda.sampling_chain import (
            verify_chain_greedy,
        )

        sparse_speculative_sampling_available = True
    except ImportError:
        pass
    else:
        _DEFERRED_UNCUT = tl.constexpr(DEFERRED_TARGET_UNCUT)

        @triton.jit(
            do_not_specialize=[
                "vocab_size",
                "tp_row_stride",
                "tp_step_stride",
                "dp_slot_stride",
                "dp_step_stride",
                "logits_row_stride",
                "reject_thresh",
            ],
            do_not_specialize_on_alignment=[
                "predicts_ptr",
                "accept_index_ptr",
                "accept_num_ptr",
                "candidates_ptr",
                "coins_ptr",
                "target_probs_ptr",
                "draft_probs_ptr",
                "pool_idx_ptr",
                "logits_ptr",
                "row_state_ptr",
                "row_stats_ptr",
            ],
        )
        def _triton_chain_verify_accept(
            predicts_ptr,
            accept_index_ptr,
            accept_num_ptr,
            candidates_ptr,
            coins_ptr,
            target_probs_ptr,
            draft_probs_ptr,
            pool_idx_ptr,
            logits_ptr,
            row_state_ptr,
            row_stats_ptr,
            vocab_size,
            tp_row_stride,
            tp_step_stride,
            dp_slot_stride,
            dp_step_stride,
            logits_row_stride,
            reject_thresh,
            num_draft: tl.constexpr,
            has_pool_idx: tl.constexpr,
            has_deferred: tl.constexpr,
            enable_pdl: tl.constexpr,
        ):
            """Evaluate per-row chain acceptance and record accepted prefix."""
            if enable_pdl:
                tl.extra.cuda.gdc_wait()
            row = tl.program_id(0).to(tl.int64)
            zero64 = tl.zeros((), dtype=tl.int64)
            base_idx = row * num_draft
            tl.store(accept_index_ptr + base_idx, base_idx.to(tl.int32))
            if has_pool_idx:
                slot = tl.load(pool_idx_ptr + row).to(tl.int64)
            else:
                slot = row
            acc = tl.zeros((), dtype=tl.int32)
            rejected = tl.zeros((), dtype=tl.int32)
            for i in tl.static_range(1, num_draft):
                if rejected == 0:
                    step = i - 1
                    draft_id = tl.load(candidates_ptr + base_idx + i).to(tl.int64)
                    coin = tl.load(coins_ptr + base_idx + step).to(tl.float32)
                    if has_deferred:
                        flat_row = base_idx + step
                        state = tl.load(row_state_ptr + flat_row)
                        if state >= 0:
                            t_prob = (
                                (draft_id >= 0)
                                & (draft_id < vocab_size)
                                & (draft_id == state.to(tl.int64))
                            ).to(tl.float32)
                        elif state == _DEFERRED_UNCUT:
                            stats_base = flat_row * 3
                            gshift = tl.load(row_stats_ptr + stats_base)
                            inv_t = tl.load(row_stats_ptr + stats_base + 1)
                            inv_sum = tl.load(row_stats_ptr + stats_base + 2)
                            x = tl.load(
                                logits_ptr + flat_row * logits_row_stride + draft_id
                            ).to(tl.float32)
                            has_mass = inv_sum == inv_sum
                            t_prob = tl.where(
                                has_mass,
                                tl.where(
                                    x != -float("inf"),
                                    tl.exp2((x - gshift) * inv_t) * inv_sum,
                                    0.0,
                                ),
                                float("nan"),
                            ).to(tl.float32)
                        else:
                            t_prob = tl.load(
                                target_probs_ptr
                                + row * tp_row_stride
                                + (zero64 + step) * tp_step_stride
                                + draft_id
                            ).to(tl.float32)
                    else:
                        t_prob = tl.load(
                            target_probs_ptr
                            + row * tp_row_stride
                            + (zero64 + step) * tp_step_stride
                            + draft_id
                        ).to(tl.float32)
                    d_prob = tl.load(
                        draft_probs_ptr
                        + slot * dp_slot_stride
                        + (zero64 + step) * dp_step_stride
                        + draft_id
                    ).to(tl.float32)
                    if (d_prob <= reject_thresh) & (coin * d_prob < t_prob):
                        tl.store(predicts_ptr + base_idx + step, draft_id.to(tl.int32))
                        acc = acc + 1
                        tl.store(
                            accept_index_ptr + base_idx + i,
                            (base_idx + i).to(tl.int32),
                        )
                    else:
                        rejected = rejected + 1
            tl.store(accept_num_ptr + row, acc)
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()

        # Keep the FP64 reduction and scan order independent of input alignment.
        # Vectorized loads can round a near-boundary tile mass down to the draw.
        @triton.jit(
            do_not_specialize=[
                "tiles",
                "reject_thresh",
            ],
            do_not_specialize_on_alignment=[
                "target_probs_ptr",
                "draft_probs_ptr",
                "logits_ptr",
                "pool_idx_ptr",
                "accept_num_ptr",
                "tile_mass_ptr",
                "target_peak_ptr",
                "row_state_ptr",
                "row_stats_ptr",
                "tiles",
            ],
        )
        def _triton_chain_verify_tile_mass(
            target_probs_ptr,
            draft_probs_ptr,
            pool_idx_ptr,
            accept_num_ptr,
            tile_mass_ptr,
            target_peak_ptr,
            logits_ptr,
            row_state_ptr,
            row_stats_ptr,
            vocab_size,
            tiles,
            tp_row_stride,
            tp_step_stride,
            dp_slot_stride,
            dp_step_stride,
            logits_row_stride,
            reject_thresh,
            num_draft: tl.constexpr,
            has_pool_idx: tl.constexpr,
            has_deferred: tl.constexpr,
            block_v: tl.constexpr,
            enable_pdl: tl.constexpr,
        ):
            """Reduce per-tile residual or bonus mass across the vocabulary."""
            if enable_pdl:
                tl.extra.cuda.gdc_wait()
            row = tl.program_id(0).to(tl.int64)
            tile = tl.program_id(1)
            acc = tl.load(accept_num_ptr + row).to(tl.int64)
            tile_start = tile * block_v
            cols = tile_start + tl.arange(0, block_v)
            mask = cols < vocab_size
            if has_deferred:
                flat_row = row * num_draft + acc
                state = tl.load(row_state_ptr + flat_row)
                if state >= 0:
                    # One-hot greedy target: only the tile holding ``state``
                    # can contribute positive residual or bonus mass.
                    in_tile = (
                        (state < vocab_size)
                        & (state >= tile_start)
                        & (state < tile_start + block_v)
                    )
                    target_sum = tl.where(in_tile, 1.0, 0.0).to(tl.float32)
                    if in_tile:
                        if acc < num_draft - 1:
                            if has_pool_idx:
                                slot = tl.load(pool_idx_ptr + row).to(tl.int64)
                            else:
                                slot = row
                            draft_base = (
                                draft_probs_ptr
                                + slot * dp_slot_stride
                                + acc * dp_step_stride
                            )
                            p_w = tl.load(draft_base + state.to(tl.int64)).to(
                                tl.float32
                            )
                            p_w = tl.where(p_w > reject_thresh, 0.0, p_w)
                            tile_sum = tl.maximum(1.0 - p_w, 0.0).to(tl.float32)
                        else:
                            tile_sum = target_sum
                    else:
                        tile_sum = target_sum
                    tl.store(tile_mass_ptr + row * tiles + tile, tile_sum)
                    if acc < num_draft - 1:
                        tl.store(target_peak_ptr + row * tiles + tile, target_sum)
                    if enable_pdl:
                        tl.extra.cuda.gdc_launch_dependents()
                    return
                if state == _DEFERRED_UNCUT:
                    stats_base = flat_row * 3
                    gshift = tl.load(row_stats_ptr + stats_base)
                    inv_t = tl.load(row_stats_ptr + stats_base + 1)
                    inv_sum = tl.load(row_stats_ptr + stats_base + 2)
                    logits_base = logits_ptr + flat_row * logits_row_stride
                    x = tl.load(
                        logits_base + cols,
                        mask=mask,
                        other=-float("inf"),
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    has_mass = inv_sum == inv_sum
                    q = tl.where(
                        mask,
                        tl.where(
                            has_mass,
                            tl.where(
                                x != -float("inf"),
                                tl.exp2((x - gshift) * inv_t) * inv_sum,
                                0.0,
                            ),
                            float("nan"),
                        ),
                        0.0,
                    ).to(tl.float32)
                else:
                    target_base = (
                        target_probs_ptr + row * tp_row_stride + acc * tp_step_stride
                    )
                    q = tl.load(
                        target_base + cols,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
            else:
                target_base = (
                    target_probs_ptr + row * tp_row_stride + acc * tp_step_stride
                )
                q = tl.load(
                    target_base + cols,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            if acc < num_draft - 1:
                if has_pool_idx:
                    slot = tl.load(pool_idx_ptr + row).to(tl.int64)
                else:
                    slot = row
                draft_base = (
                    draft_probs_ptr + slot * dp_slot_stride + acc * dp_step_stride
                )
                p = tl.load(
                    draft_base + cols,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                p = tl.where(p > reject_thresh, 0.0, p)
                diff = tl.maximum(q - p, 0.0)
                if has_deferred:
                    tl.store(target_peak_ptr + row * tiles + tile, tl.max(q, axis=0))
            else:
                diff = q
            fixed: tl.constexpr = tile_mass_ptr.dtype.element_ty == tl.int64
            tl.store(
                tile_mass_ptr + row * tiles + tile,
                tl.sum(_chain_mass(diff, fixed), axis=0),
            )
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()

        @triton.jit(
            do_not_specialize=[
                "tiles",
                "reject_thresh",
            ],
            do_not_specialize_on_alignment=[
                "predicts_ptr",
                "candidates_ptr",
                "target_probs_ptr",
                "draft_probs_ptr",
                "logits_ptr",
                "pool_idx_ptr",
                "accept_num_ptr",
                "final_coins_ptr",
                "tile_mass_ptr",
                "target_peak_ptr",
                "row_state_ptr",
                "row_stats_ptr",
                "tiles",
            ],
        )
        def _triton_chain_verify_sample(
            predicts_ptr,
            candidates_ptr,
            target_probs_ptr,
            draft_probs_ptr,
            pool_idx_ptr,
            accept_num_ptr,
            final_coins_ptr,
            tile_mass_ptr,
            target_peak_ptr,
            logits_ptr,
            row_state_ptr,
            row_stats_ptr,
            vocab_size,
            tiles,
            tp_row_stride,
            tp_step_stride,
            dp_slot_stride,
            dp_step_stride,
            logits_row_stride,
            reject_thresh,
            num_draft: tl.constexpr,
            has_pool_idx: tl.constexpr,
            has_deferred: tl.constexpr,
            block_v: tl.constexpr,
            pad_tiles: tl.constexpr,
            enable_pdl: tl.constexpr,
        ):
            """Draw the final residual or bonus token from the winning tile."""
            if enable_pdl:
                tl.extra.cuda.gdc_wait()
            row = tl.program_id(0).to(tl.int64)
            acc = tl.load(accept_num_ptr + row).to(tl.int64)
            t_offs = tl.arange(0, pad_tiles)
            t_mask = t_offs < tiles
            masses = tl.load(
                tile_mass_ptr + row * tiles + t_offs, mask=t_mask, other=0.0
            )
            total = tl.sum(masses, axis=0)
            cum = tl.cumsum(masses, axis=0)
            fixed: tl.constexpr = tile_mass_ptr.dtype.element_ty == tl.int64
            coin = tl.load(final_coins_ptr + row)
            u = _chain_cut(coin, total, fixed)
            tile_hit = t_mask & (masses > 0) & (cum > u)
            blk = tl.min(tl.where(tile_hit, t_offs, tiles), axis=0)
            last_tile = tl.max(tl.where(t_mask & (masses > 0), t_offs, -1), axis=0)
            blk = tl.where(blk < tiles, blk, last_tile)
            target_base = target_probs_ptr + row * tp_row_stride + acc * tp_step_stride
            slot = row
            if has_pool_idx:
                slot = tl.load(pool_idx_ptr + row).to(tl.int64)
            draft_base = draft_probs_ptr + slot * dp_slot_stride + acc * dp_step_stride
            sampled = tl.full((), -1, tl.int32)
            if has_deferred:
                # Unmaterialized rows cannot be rescanned through target_probs.
                # Find the first tile containing the mode, then its first maximum.
                use_mode = (acc < num_draft - 1) & (total == 0.0)
                if use_mode:
                    draft_id = tl.load(candidates_ptr + row * num_draft + acc + 1)
                    proposal = tl.load(draft_base + draft_id)
                    peaks = tl.load(
                        target_peak_ptr + row * tiles + t_offs, mask=t_mask, other=0.0
                    )
                    valid = (proposal > 0.0) & (proposal <= reject_thresh)
                    best = tl.max(peaks, axis=0)
                    first = tl.min(tl.where(peaks == best, t_offs, tiles), axis=0)
                    blk = tl.where(valid & (best > 0.0), first, -1)
            else:
                use_mode = False
            if (blk >= 0) & ((total > 0) | use_mode):
                flat_row = row * num_draft + acc
                if has_deferred:
                    state = tl.load(row_state_ptr + flat_row)
                    is_greedy = state >= 0
                    is_uncut = state == _DEFERRED_UNCUT
                else:
                    is_greedy = False
                    is_uncut = False
                    state = tl.zeros((), dtype=tl.int32)
                if is_greedy:
                    sampled = state
                else:
                    cols = blk * block_v + tl.arange(0, block_v)
                    mask = cols < vocab_size
                    if is_uncut:
                        stats_base = flat_row * 3
                        gshift = tl.load(row_stats_ptr + stats_base)
                        inv_t = tl.load(row_stats_ptr + stats_base + 1)
                        inv_sum = tl.load(row_stats_ptr + stats_base + 2)
                        logits_base = logits_ptr + flat_row * logits_row_stride
                        x = tl.load(
                            logits_base + cols,
                            mask=mask,
                            other=-float("inf"),
                        ).to(tl.float32)
                        has_mass = inv_sum == inv_sum
                        q = tl.where(
                            mask,
                            tl.where(
                                has_mass,
                                tl.where(
                                    x != -float("inf"),
                                    tl.exp2((x - gshift) * inv_t) * inv_sum,
                                    0.0,
                                ),
                                float("nan"),
                            ),
                            0.0,
                        ).to(tl.float32)
                    else:
                        q = tl.load(target_base + cols, mask=mask, other=0.0).to(
                            tl.float32
                        )
                    if use_mode:
                        best = tl.max(q, axis=0)
                        sampled = tl.min(
                            tl.where(mask & (q == best), cols, vocab_size), axis=0
                        )
                    else:
                        before = tl.sum(tl.where(t_offs == blk - 1, cum, 0), axis=0)
                        if acc < num_draft - 1:
                            p = tl.load(
                                draft_base + cols,
                                mask=mask,
                                other=0.0,
                            ).to(tl.float32)
                            p = tl.where(p > reject_thresh, 0.0, p)
                            diff = tl.maximum(q - p, 0.0)
                        else:
                            diff = q
                        weights = _chain_mass(diff, fixed)
                        prefix = before + tl.cumsum(weights, axis=0)
                        last_tok = tl.full((), -1, tl.int32)
                        if fixed:
                            hit = mask & _chain_bin(
                                prefix, weights, u, vocab_size, True
                            )
                        else:
                            # Reuse the FP32 validity mask for the scan and recovery.
                            positive = mask & (diff > 0.0)
                            hit = positive & (prefix > u)
                            last_tok = tl.max(tl.where(positive, cols, -1), axis=0)
                        cand = tl.min(tl.where(hit, cols, vocab_size), axis=0)
                        sampled = tl.where(cand < vocab_size, cand, last_tok)
            if fixed:
                if sampled < 0:
                    q_cols = tl.where(acc < num_draft - 1, vocab_size, 0)
                    sampled = _draw_chain_row(
                        target_base,
                        draft_base,
                        q_cols,
                        vocab_size,
                        reject_thresh,
                        coin,
                        block_v,
                        False,
                    )
            if not has_deferred:
                if (sampled < 0) & (acc < num_draft - 1):
                    # Only a recorded proposal can lose its residual to FP32 rounding.
                    # Keep the sentinel for padding and absent proposals.
                    draft_id = tl.load(candidates_ptr + row * num_draft + acc + 1)
                    proposal = tl.load(draft_base + draft_id)
                    if (proposal > 0.0) & (proposal <= reject_thresh):
                        best, token = _empty_residual_target_mode(
                            target_base, vocab_size, block_v
                        )
                        sampled = tl.where(best > 0.0, token, sampled)
            sampled = tl.where(sampled >= 0, sampled, vocab_size - 1)
            tl.store(predicts_ptr + row * num_draft + acc, sampled.to(tl.int32))
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()

        def _can_use_triton_chain_verify_common(
            predicts: torch.Tensor,
            accept_index: torch.Tensor,
            accept_token_num: torch.Tensor,
            candidates: torch.Tensor,
            uniform_samples: torch.Tensor,
            uniform_samples_for_final_sampling: torch.Tensor,
            draft_probs: torch.Tensor | None,
            *,
            vocab_size: int,
            device: torch.device,
            threshold_single: float,
            threshold_acc: float,
            use_draft_prob: bool,
            reject_draft_prob_threshold: float,
            draft_pool_indices: torch.Tensor | None,
        ) -> bool:
            """Check shared bounds for tiled Triton chain verification.

            Args:
                predicts: ``[bs * N]`` int32 output tokens buffer.
                accept_index: ``[bs, N]`` int32 accepted index buffer.
                accept_token_num: ``[bs]`` int32 accepted count buffer.
                candidates: ``[bs, N]`` int32 candidate chain ids.
                uniform_samples: ``[bs, N]`` FP32 accept coins.
                uniform_samples_for_final_sampling: ``[bs]`` FP32 draw coins.
                draft_probs: Optional ``[bs_or_pool, N, V]`` FP32 draft table.
                vocab_size: Vocabulary width shared by target and draft tables.
                device: Target CUDA device.
                threshold_single: Target-only direct threshold in ``[0, 1]``.
                threshold_acc: Target-only divisor threshold in ``[0, 1]``.
                use_draft_prob: Whether draft-probability rejection is enabled.
                reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``).
                draft_pool_indices: Optional ``[bs]`` int32 draft slot indices.

            Returns:
                Whether all non-target inputs satisfy the tiled Triton verify
                contract.
            """
            if not use_draft_prob or draft_probs is None:
                return False
            if (
                not (0.0 <= threshold_single <= 1.0)
                or not (0.0 <= threshold_acc <= 1.0)
                or not (reject_draft_prob_threshold >= 1.0)
            ):
                return False
            if candidates.ndim != 2 or draft_probs.ndim != 3 or predicts.ndim != 1:
                return False
            batch_size, num_draft = candidates.shape
            if (
                batch_size <= 0
                or not 2 <= num_draft <= _CHAIN_VERIFY_MAX_DRAFT
                or vocab_size < _CHAIN_VERIFY_MIN_VOCAB
                # One CTA per vocabulary tile on CUDA's 16-bit grid.y axis.
                or vocab_size > 65535 * _CHAIN_VERIFY_BLOCK_V
            ):
                return False
            if device.type != "cuda":
                return False
            if (
                predicts.shape[0] < batch_size * num_draft
                or accept_index.shape != (batch_size, num_draft)
                or accept_token_num.shape != (batch_size,)
                or uniform_samples.shape != (batch_size, num_draft)
                or uniform_samples_for_final_sampling.shape != (batch_size,)
                or draft_probs.shape[1:] != (num_draft, vocab_size)
            ):
                return False
            if draft_pool_indices is None:
                if draft_probs.shape[0] != batch_size:
                    return False
            elif (
                draft_pool_indices.shape != (batch_size,)
                or draft_pool_indices.dtype != torch.int32
                or draft_pool_indices.device != device
                or not draft_pool_indices.is_contiguous()
            ):
                return False
            tensors = (
                predicts,
                accept_index,
                accept_token_num,
                candidates,
                uniform_samples,
                uniform_samples_for_final_sampling,
                draft_probs,
            )
            if any(t.device != device or not t.is_contiguous() for t in tensors):
                return False
            return (
                predicts.dtype == torch.int32
                and accept_index.dtype == torch.int32
                and accept_token_num.dtype == torch.int32
                and candidates.dtype == torch.int32
                and uniform_samples.dtype == torch.float32
                and uniform_samples_for_final_sampling.dtype == torch.float32
                and draft_probs.dtype == torch.float32
            )

        def _can_use_triton_chain_verify(
            predicts: torch.Tensor,
            accept_index: torch.Tensor,
            accept_token_num: torch.Tensor,
            candidates: torch.Tensor,
            uniform_samples: torch.Tensor,
            uniform_samples_for_final_sampling: torch.Tensor,
            target_probs: torch.Tensor,
            draft_probs: torch.Tensor | None,
            threshold_single: float,
            threshold_acc: float,
            use_draft_prob: bool,
            reject_draft_prob_threshold: float,
            draft_pool_indices: torch.Tensor | None,
        ) -> bool:
            """Check contract and geometry bounds for tiled Triton verify.

            Any rejected case falls through to the C++ FlashInfer binding
            (when ``deferred_target`` is omitted), which owns argument error
            diagnostics and small-vocab execution.

            Args:
                predicts: ``[bs * N]`` int32 output tokens buffer.
                accept_index: ``[bs, N]`` int32 accepted index buffer.
                accept_token_num: ``[bs]`` int32 accepted count buffer.
                candidates: ``[bs, N]`` int32 candidate chain ids.
                uniform_samples: ``[bs, N]`` FP32 accept coins.
                uniform_samples_for_final_sampling: ``[bs]`` FP32 draw coins.
                target_probs: ``[bs, N, V]`` FP32 target distributions.
                draft_probs: Optional ``[bs_or_pool, N, V]`` FP32 draft table.
                threshold_single: Target-only direct threshold in ``[0, 1]``.
                threshold_acc: Target-only divisor threshold in ``[0, 1]``.
                use_draft_prob: Whether draft-probability rejection is enabled.
                reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``).
                draft_pool_indices: Optional ``[bs]`` int32 draft slot indices.

            Returns:
                Whether the inputs satisfy the tiled Triton verify contract.
            """
            if (
                candidates.ndim != 2
                or target_probs.ndim != 3
                or not target_probs.is_cuda
                or not target_probs.is_contiguous()
                or target_probs.dtype != torch.float32
            ):
                return False
            batch_size, num_draft = candidates.shape
            vocab_size = target_probs.shape[2]
            if target_probs.shape != (batch_size, num_draft, vocab_size):
                return False
            return _can_use_triton_chain_verify_common(
                predicts,
                accept_index,
                accept_token_num,
                candidates,
                uniform_samples,
                uniform_samples_for_final_sampling,
                draft_probs,
                vocab_size=vocab_size,
                device=target_probs.device,
                threshold_single=threshold_single,
                threshold_acc=threshold_acc,
                use_draft_prob=use_draft_prob,
                reject_draft_prob_threshold=reject_draft_prob_threshold,
                draft_pool_indices=draft_pool_indices,
            )

        def deferred_chain_verify_supports(
            *,
            predicts: torch.Tensor,
            accept_index: torch.Tensor,
            accept_token_num: torch.Tensor,
            candidates: torch.Tensor,
            uniform_samples: torch.Tensor,
            uniform_samples_for_final_sampling: torch.Tensor,
            logits: torch.Tensor,
            draft_probs: torch.Tensor | None,
            threshold_single: float,
            threshold_acc: float,
            use_draft_prob: bool,
            reject_draft_prob_threshold: float,
            draft_pool_indices: torch.Tensor | None,
        ) -> bool:
            """Check whether deferred tiled Triton chain verify accepts inputs.

            Shares the exact validation predicate with
            ``chain_speculative_sampling_target_only`` so callers only skip
            softmax materialization when the tiled Triton verifier is
            guaranteed to execute.

            Args:
                predicts: ``[bs * N]`` int32 output tokens buffer.
                accept_index: ``[bs, N]`` int32 accepted index buffer.
                accept_token_num: ``[bs]`` int32 accepted count buffer.
                candidates: ``[bs, N]`` int32 candidate chain ids.
                uniform_samples: ``[bs, N]`` FP32 accept coins.
                uniform_samples_for_final_sampling: ``[bs]`` FP32 draw coins.
                logits: ``[bs * N, V]`` FP16/BF16/FP32 target logits.
                draft_probs: Optional ``[bs_or_pool, N, V]`` FP32 draft table.
                threshold_single: Target-only direct threshold in ``[0, 1]``.
                threshold_acc: Target-only divisor threshold in ``[0, 1]``.
                use_draft_prob: Whether draft-probability rejection is enabled.
                reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``).
                draft_pool_indices: Optional ``[bs]`` int32 draft slot indices.

            Returns:
                Whether ``chain_speculative_sampling_target_only`` can verify
                these inputs with a ``DeferredTargetProbs`` descriptor.
            """
            if (
                candidates.ndim != 2
                or logits.ndim != 2
                or not logits.is_cuda
                or not logits.is_contiguous()
                or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            ):
                return False
            batch_size, num_draft = candidates.shape
            vocab_size = logits.shape[1]
            if logits.shape != (batch_size * num_draft, vocab_size):
                return False
            return _can_use_triton_chain_verify_common(
                predicts,
                accept_index,
                accept_token_num,
                candidates,
                uniform_samples,
                uniform_samples_for_final_sampling,
                draft_probs,
                vocab_size=vocab_size,
                device=logits.device,
                threshold_single=threshold_single,
                threshold_acc=threshold_acc,
                use_draft_prob=use_draft_prob,
                reject_draft_prob_threshold=reject_draft_prob_threshold,
                draft_pool_indices=draft_pool_indices,
            )

        def _launch_triton_chain_verify(
            predicts: torch.Tensor,
            accept_index: torch.Tensor,
            accept_token_num: torch.Tensor,
            candidates: torch.Tensor,
            uniform_samples: torch.Tensor,
            uniform_samples_for_final_sampling: torch.Tensor,
            target_probs: torch.Tensor,
            draft_probs: torch.Tensor,
            reject_draft_prob_threshold: float,
            enable_pdl: bool | None,
            draft_pool_indices: torch.Tensor | None,
            deferred_target: DeferredTargetProbs | None,
        ) -> None:
            """Run the three tiled Triton chain-verification launches.

            Writes ``predicts``, ``accept_index``, and ``accept_token_num`` in
            place. ``tile_mass`` is freshly allocated per call (graph-owned
            under capture) so no device scratch persists after memory release.

            Args:
                predicts: Contiguous ``[>= bs * N]`` int32 output tokens,
                    updated in place for the accepted prefix and final token.
                accept_index: Contiguous ``[bs, N]`` int32 output positions,
                    updated in place for accepted entries.
                accept_token_num: Contiguous ``[bs]`` int32 accepted draft
                    counts, overwritten in place.
                candidates: Contiguous ``[bs, N]`` int32 candidate chains.
                uniform_samples: Contiguous ``[bs, N]`` FP32 accept coins.
                uniform_samples_for_final_sampling: Contiguous ``[bs]`` FP32
                    residual/bonus sampling coins.
                target_probs: Contiguous ``[bs, N, V]`` FP32 target table
                    (filtered rows only when ``deferred_target`` is given).
                draft_probs: Contiguous ``[bs_or_pool, N, V]`` FP32 draft
                    table (read-only).
                reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``).
                enable_pdl: PDL override, or ``None`` for ``pdl_enabled()``.
                draft_pool_indices: Optional contiguous ``[bs]`` int32 slot
                    indices into ``draft_probs``.
                deferred_target: Optional deferred target descriptors for
                    uncut and greedy rows.
            """
            batch_size, num_draft = candidates.shape
            vocab_size = target_probs.shape[2]
            use_pdl = resolve_enable_pdl(enable_pdl)
            pdl_kw = {"launch_pdl": True} if use_pdl else {}
            tiles = triton.cdiv(vocab_size, _CHAIN_VERIFY_BLOCK_V)
            pad_tiles = triton.next_power_of_2(tiles)
            has_pool = draft_pool_indices is not None
            pool_ptr = draft_pool_indices if has_pool else accept_token_num
            has_deferred = deferred_target is not None
            if has_deferred:
                logits_ptr = deferred_target.logits
                row_state_ptr = deferred_target.row_state
                row_stats_ptr = deferred_target.row_stats
                logits_row_stride = deferred_target.logits.stride(0)
            else:
                logits_ptr = target_probs
                row_state_ptr = accept_token_num
                row_stats_ptr = uniform_samples
                logits_row_stride = 0
            thresh = float(reject_draft_prob_threshold)
            with torch.cuda.device(target_probs.device):
                # The fixed-point boundary rescan needs a materialized target row.
                fixed = not has_deferred and _use_fixed_chain_mass()
                tile_mass = torch.empty(
                    (batch_size, tiles),
                    dtype=torch.int64 if fixed else torch.float64,
                    device=target_probs.device,
                )
                target_peak = (
                    torch.empty(
                        (batch_size, tiles),
                        dtype=torch.float32,
                        device=target_probs.device,
                    )
                    if has_deferred
                    else tile_mass
                )
                _triton_chain_verify_accept[(batch_size,)](
                    predicts,
                    accept_index,
                    accept_token_num,
                    candidates,
                    uniform_samples,
                    target_probs,
                    draft_probs,
                    pool_ptr,
                    logits_ptr,
                    row_state_ptr,
                    row_stats_ptr,
                    vocab_size,
                    target_probs.stride(0),
                    target_probs.stride(1),
                    draft_probs.stride(0),
                    draft_probs.stride(1),
                    logits_row_stride,
                    thresh,
                    num_draft=num_draft,
                    has_pool_idx=has_pool,
                    has_deferred=has_deferred,
                    enable_pdl=use_pdl,
                    num_warps=1,
                    **pdl_kw,
                )
                _triton_chain_verify_tile_mass[(batch_size, tiles)](
                    target_probs,
                    draft_probs,
                    pool_ptr,
                    accept_token_num,
                    tile_mass,
                    target_peak,
                    logits_ptr,
                    row_state_ptr,
                    row_stats_ptr,
                    vocab_size,
                    tiles,
                    target_probs.stride(0),
                    target_probs.stride(1),
                    draft_probs.stride(0),
                    draft_probs.stride(1),
                    logits_row_stride,
                    thresh,
                    num_draft=num_draft,
                    has_pool_idx=has_pool,
                    has_deferred=has_deferred,
                    block_v=_CHAIN_VERIFY_BLOCK_V,
                    enable_pdl=use_pdl,
                    num_warps=4,
                    **pdl_kw,
                )
                _triton_chain_verify_sample[(batch_size,)](
                    predicts,
                    candidates,
                    target_probs,
                    draft_probs,
                    pool_ptr,
                    accept_token_num,
                    uniform_samples_for_final_sampling,
                    tile_mass,
                    target_peak,
                    logits_ptr,
                    row_state_ptr,
                    row_stats_ptr,
                    vocab_size,
                    tiles,
                    target_probs.stride(0),
                    target_probs.stride(1),
                    draft_probs.stride(0),
                    draft_probs.stride(1),
                    logits_row_stride,
                    thresh,
                    num_draft=num_draft,
                    has_pool_idx=has_pool,
                    has_deferred=has_deferred,
                    block_v=_CHAIN_VERIFY_BLOCK_V,
                    pad_tiles=pad_tiles,
                    enable_pdl=use_pdl,
                    num_warps=4,
                    **pdl_kw,
                )

        def chain_speculative_sampling_target_only(
            predicts: torch.Tensor,
            accept_index: torch.Tensor,
            accept_token_num: torch.Tensor,
            candidates: torch.Tensor,
            uniform_samples: torch.Tensor,
            uniform_samples_for_final_sampling: torch.Tensor,
            target_probs: torch.Tensor,
            draft_probs: torch.Tensor | None = None,
            threshold_single: float = 1.0,
            threshold_acc: float = 1.0,
            deterministic: bool = True,
            enable_pdl: bool | None = None,
            *,
            use_draft_prob: bool,
            reject_draft_prob_threshold: float,
            draft_pool_indices: torch.Tensor | None = None,
            deferred_target: DeferredTargetProbs | None = None,
        ) -> None:
            """Verify speculative chains via tiled Triton or FlashInfer CUDA.

            Large-vocabulary draft-probability verification
            (``vocab_size >= 32768`` and ``2 <= num_draft <= 8``) runs a
            three-launch tiled Triton reduction when the tiles fit grid.y.
            It is batch-invariant across all row counts. Other geometries and
            target-only verification use the FlashInfer CUDA kernel.

            Args:
                predicts: ``[bs * N]`` int32 output tokens written in place for
                    the accepted prefix and final sampled token.
                accept_index: ``[bs, N]`` int32 output positions written in
                    place (caller initializes unused entries to ``-1``).
                accept_token_num: ``[bs]`` int32 accepted draft counts written
                    in place (bonus token excluded).
                candidates: ``[bs, N]`` int32 chains; column 0 is the verified
                    anchor and columns ``1..N-1`` are drafted tokens.
                uniform_samples: ``[bs, N]`` FP32 acceptance coins.
                uniform_samples_for_final_sampling: ``[bs]`` FP32 residual
                    sampling coins.
                target_probs: ``[bs, N, V]`` FP32 target distributions
                    (filtered rows only when ``deferred_target`` is provided).
                draft_probs: ``[bs_or_pool, N, V]`` FP32 draft distributions
                    (required when ``use_draft_prob`` is True).
                threshold_single: Target-only direct acceptance threshold.
                threshold_acc: Target-only probabilistic acceptance divisor.
                deterministic: Fixed-order residual scan flag for FlashInfer.
                enable_pdl: Programmatic dependent launch; ``None`` uses
                    ``pdl_enabled()``.
                use_draft_prob: Use standard rejection sampling against
                    ``draft_probs`` instead of the target-only rule.
                reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``);
                    draft probabilities above this reject the proposal and
                    sample the full target distribution.
                draft_pool_indices: Optional ``[bs]`` int32 slot indices into
                    ``draft_probs`` when ``use_draft_prob`` is True.
                deferred_target: Optional per-row deferred softmax descriptors
                    for uncut and greedy rows. Requires the tiled Triton
                    verify contract; raises ``ValueError`` instead of falling
                    back when inputs do not satisfy it.
            """
            can_triton = _can_use_triton_chain_verify(
                predicts,
                accept_index,
                accept_token_num,
                candidates,
                uniform_samples,
                uniform_samples_for_final_sampling,
                target_probs,
                draft_probs,
                threshold_single,
                threshold_acc,
                use_draft_prob,
                reject_draft_prob_threshold,
                draft_pool_indices,
            )
            if deferred_target is not None:
                if not can_triton:
                    raise ValueError(
                        "deferred_target requires large-vocabulary tiled "
                        "Triton chain verification (vocab_size >= 32768, "
                        "2 <= num_draft <= 8, use_draft_prob=True, "
                        "reject_draft_prob_threshold >= 1.0, contiguous CUDA "
                        "tensors)"
                    )
                batch_size, num_draft = candidates.shape
                validate_deferred_target(
                    deferred_target,
                    rows=batch_size * num_draft,
                    vocab_size=target_probs.shape[2],
                    device=target_probs.device,
                )
            if can_triton:
                assert draft_probs is not None
                _launch_triton_chain_verify(
                    predicts,
                    accept_index,
                    accept_token_num,
                    candidates,
                    uniform_samples,
                    uniform_samples_for_final_sampling,
                    target_probs,
                    draft_probs,
                    reject_draft_prob_threshold,
                    enable_pdl,
                    draft_pool_indices,
                    deferred_target,
                )
                return
            _flashinfer_chain_speculative_sampling_target_only(
                predicts=predicts,
                accept_index=accept_index,
                accept_token_num=accept_token_num,
                candidates=candidates,
                uniform_samples=uniform_samples,
                uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
                target_probs=target_probs,
                draft_probs=draft_probs,
                threshold_single=threshold_single,
                threshold_acc=threshold_acc,
                deterministic=deterministic,
                enable_pdl=enable_pdl,
                use_draft_prob=use_draft_prob,
                reject_draft_prob_threshold=reject_draft_prob_threshold,
                draft_pool_indices=draft_pool_indices,
            )

    try:
        from tokenspeed_kernel.thirdparty.cuda.fused_topk_topp import (
            capturing_cuda_graph_for_if_node,
            fused_topk_topp_renorm,
            fused_topk_topp_workspace_size,
        )
        from tokenspeed_kernel.thirdparty.cuda.fused_topk_topp import (
            prepare_for_device as fused_topk_topp_prepare,
        )
        from tokenspeed_kernel.thirdparty.cuda.fused_topk_topp import (
            single_stream_fused_topk_topp,
        )

        fused_topk_topp_available = (
            _os.environ.get("TS_DISABLE_FUSED_TOPK_TOPP", "0") != "1"
        )
    except ImportError:
        pass

    # Its tvm-ffi library loads on the first launch, not on import.
    from tokenspeed_kernel.thirdparty.cuda.eagle4_candidate import (
        eagle4_candidate_tail as _eagle4_candidate_tail_impl,
    )
    from tokenspeed_kernel.thirdparty.cuda.eagle4_candidate import (
        eagle4_shard_topk as _eagle4_shard_topk_impl,
    )

    # Thread-block clusters: SM90 onward.
    _EAGLE4_CAPABILITY = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0), vendors=frozenset({"nvidia"})
    )

    @register_kernel(
        "sampling",
        "eagle4_shard_topk",
        name="cuda_eagle4_shard_topk",
        solution="cuda",
        capability=_EAGLE4_CAPABILITY,
        signatures=format_signatures("scores", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
    )
    def cuda_eagle4_shard_topk(
        scores: torch.Tensor, k: int, vocab_start: int, global_ids: torch.Tensor
    ) -> None:
        _eagle4_shard_topk_impl(scores, k, vocab_start, global_ids)

    @register_kernel(
        "sampling",
        "eagle4_candidate_tail",
        name="cuda_eagle4_candidate_tail",
        solution="cuda",
        capability=_EAGLE4_CAPABILITY,
        signatures=format_signatures("cand_logits", "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
    )
    def cuda_eagle4_candidate_tail(
        cand_logits: torch.Tensor,
        cand_tokens: torch.Tensor,
        top_k: int,
        logits_out: torch.Tensor,
        tokens_out: torch.Tensor,
        topk_probs: torch.Tensor | None,
        topk_tokens: torch.Tensor | None,
    ) -> None:
        _eagle4_candidate_tail_impl(
            cand_logits,
            cand_tokens,
            top_k,
            logits_out,
            tokens_out,
            topk_probs,
            topk_tokens,
        )


__all__ = [
    "block_speculative_sampling_sparse_q",
    "capturing_cuda_graph_for_if_node",
    "chain_speculative_sampling_sparse_q",
    "chain_speculative_sampling_target_only",
    "deferred_chain_verify_supports",
    "fused_topk_topp_available",
    "fused_topk_topp_prepare",
    "fused_topk_topp_renorm",
    "fused_topk_topp_workspace_size",
    "single_stream_fused_topk_topp",
    "sparse_speculative_sampling_available",
    "verify_chain_greedy",
]
