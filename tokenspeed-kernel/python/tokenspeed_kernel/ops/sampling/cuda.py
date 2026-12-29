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

import torch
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
# Prepare is a side-stream registration helper. On non-NVIDIA the fused
# kernel doesn't exist, so callers should never reach the renorm path —
# but prepare gets called unconditionally from FlashInfer backends'
# __init__, so we keep it as a silent no-op rather than error_fn.
fused_topk_topp_prepare = lambda *_args, **_kwargs: None  # noqa: E731
fused_topk_topp_renorm = error_fn
fused_topk_topp_workspace_size = error_fn
verify_chain_greedy = error_fn

# One availability decision for every sampler backend. The 2026-07-14
# misaligned-address quarantine was lifted after
# upstream #683 fixed the kernel's graph-capture addressing without losing
# float4 throughput.
fused_topk_topp_available = False
sparse_speculative_sampling_available = False

# Tiled Triton chain verification splits large vocabularies across CTAs to
# raise SM occupancy while keeping fixed-tile FP32 reductions batch-invariant.
_CHAIN_VERIFY_BLOCK_V = 8192
_CHAIN_VERIFY_MIN_VOCAB = 32768
_CHAIN_VERIFY_MAX_DRAFT = 8

if current_platform().is_nvidia:
    try:
        from tokenspeed_kernel._triton import tl, triton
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

        @triton.jit(
            do_not_specialize=[
                "tp_row_stride",
                "tp_step_stride",
                "dp_slot_stride",
                "dp_step_stride",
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
            tp_row_stride,
            tp_step_stride,
            dp_slot_stride,
            dp_step_stride,
            reject_thresh,
            num_draft: tl.constexpr,
            has_pool_idx: tl.constexpr,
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

        @triton.jit(
            do_not_specialize=[
                "vocab_size",
                "tiles",
                "tp_row_stride",
                "tp_step_stride",
                "dp_slot_stride",
                "dp_step_stride",
                "reject_thresh",
            ],
            do_not_specialize_on_alignment=[
                "target_probs_ptr",
                "draft_probs_ptr",
                "pool_idx_ptr",
                "accept_num_ptr",
                "tile_mass_ptr",
            ],
        )
        def _triton_chain_verify_tile_mass(
            target_probs_ptr,
            draft_probs_ptr,
            pool_idx_ptr,
            accept_num_ptr,
            tile_mass_ptr,
            vocab_size,
            tiles,
            tp_row_stride,
            tp_step_stride,
            dp_slot_stride,
            dp_step_stride,
            reject_thresh,
            num_draft: tl.constexpr,
            has_pool_idx: tl.constexpr,
            block_v: tl.constexpr,
            enable_pdl: tl.constexpr,
        ):
            """Reduce per-tile residual or bonus mass across the vocabulary."""
            if enable_pdl:
                tl.extra.cuda.gdc_wait()
            row = tl.program_id(0).to(tl.int64)
            tile = tl.program_id(1)
            acc = tl.load(accept_num_ptr + row).to(tl.int64)
            cols = tile * block_v + tl.arange(0, block_v)
            mask = cols < vocab_size
            target_base = target_probs_ptr + row * tp_row_stride + acc * tp_step_stride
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
            else:
                diff = q
            tl.store(tile_mass_ptr + row * tiles + tile, tl.sum(diff, axis=0))
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()

        @triton.jit(
            do_not_specialize=[
                "vocab_size",
                "tiles",
                "tp_row_stride",
                "tp_step_stride",
                "dp_slot_stride",
                "dp_step_stride",
                "reject_thresh",
            ],
            do_not_specialize_on_alignment=[
                "predicts_ptr",
                "target_probs_ptr",
                "draft_probs_ptr",
                "pool_idx_ptr",
                "accept_num_ptr",
                "final_coins_ptr",
                "tile_mass_ptr",
            ],
        )
        def _triton_chain_verify_sample(
            predicts_ptr,
            target_probs_ptr,
            draft_probs_ptr,
            pool_idx_ptr,
            accept_num_ptr,
            final_coins_ptr,
            tile_mass_ptr,
            vocab_size,
            tiles,
            tp_row_stride,
            tp_step_stride,
            dp_slot_stride,
            dp_step_stride,
            reject_thresh,
            num_draft: tl.constexpr,
            has_pool_idx: tl.constexpr,
            block_v: tl.constexpr,
            pad_tiles: tl.constexpr,
            enable_pdl: tl.constexpr,
        ):
            """Draw the final residual or bonus token from the winning tile."""
            if enable_pdl:
                tl.extra.cuda.gdc_wait()
            row = tl.program_id(0).to(tl.int64)
            t_offs = tl.arange(0, pad_tiles)
            t_mask = t_offs < tiles
            masses = tl.load(
                tile_mass_ptr + row * tiles + t_offs, mask=t_mask, other=0.0
            )
            total = tl.sum(masses, axis=0)
            cum = tl.cumsum(masses, axis=0)
            u = tl.load(final_coins_ptr + row).to(tl.float32) * total
            hit = t_mask & (masses > 0.0) & (cum > u)
            blk = tl.min(tl.where(hit, t_offs, tiles), axis=0)
            last_tile = tl.max(tl.where(t_mask & (masses > 0.0), t_offs, -1), axis=0)
            blk = tl.where(blk < tiles, blk, last_tile)
            acc = tl.load(accept_num_ptr + row).to(tl.int64)
            sampled = vocab_size - 1
            if (total > 0.0) & (blk >= 0):
                before = tl.sum(tl.where(t_offs == blk - 1, cum, 0.0), axis=0)
                cols = blk * block_v + tl.arange(0, block_v)
                mask = cols < vocab_size
                target_base = (
                    target_probs_ptr + row * tp_row_stride + acc * tp_step_stride
                )
                q = tl.load(
                    target_base + cols,
                    mask=mask,
                    other=0.0,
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
                    ).to(tl.float32)
                    p = tl.where(p > reject_thresh, 0.0, p)
                    diff = tl.maximum(q - p, 0.0)
                else:
                    diff = q
                prefix = before + tl.cumsum(diff, axis=0)
                cand = tl.min(
                    tl.where(mask & (diff > 0.0) & (prefix > u), cols, vocab_size),
                    axis=0,
                )
                last_tok = tl.max(tl.where(mask & (diff > 0.0), cols, -1), axis=0)
                sampled = tl.where(
                    cand < vocab_size,
                    cand,
                    tl.where(last_tok >= 0, last_tok, vocab_size - 1),
                )
            tl.store(predicts_ptr + row * num_draft + acc, sampled.to(tl.int32))
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()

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

            Any rejected case falls through to the C++ FlashInfer binding,
            which owns argument error diagnostics and small-vocab execution.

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
            if not use_draft_prob or draft_probs is None:
                return False
            if (
                not (0.0 <= threshold_single <= 1.0)
                or not (0.0 <= threshold_acc <= 1.0)
                or not (reject_draft_prob_threshold >= 1.0)
            ):
                return False
            if (
                candidates.ndim != 2
                or target_probs.ndim != 3
                or draft_probs.ndim != 3
                or predicts.ndim != 1
            ):
                return False
            batch_size, num_draft = candidates.shape
            vocab_size = target_probs.shape[2]
            if (
                batch_size <= 0
                or not 2 <= num_draft <= _CHAIN_VERIFY_MAX_DRAFT
                or vocab_size < _CHAIN_VERIFY_MIN_VOCAB
            ):
                return False
            device = target_probs.device
            if not target_probs.is_cuda:
                return False
            if (
                predicts.shape[0] < batch_size * num_draft
                or accept_index.shape != (batch_size, num_draft)
                or accept_token_num.shape != (batch_size,)
                or uniform_samples.shape != (batch_size, num_draft)
                or uniform_samples_for_final_sampling.shape != (batch_size,)
                or target_probs.shape != (batch_size, num_draft, vocab_size)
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
                target_probs,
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
                and target_probs.dtype == torch.float32
                and draft_probs.dtype == torch.float32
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
                target_probs: Contiguous ``[bs, N, V]`` FP32 target table.
                draft_probs: Contiguous ``[bs_or_pool, N, V]`` FP32 draft
                    table (read-only).
                reject_draft_prob_threshold: Sentinel cutoff (``>= 1.0``).
                enable_pdl: PDL override, or ``None`` for ``pdl_enabled()``.
                draft_pool_indices: Optional contiguous ``[bs]`` int32 slot
                    indices into ``draft_probs``.
            """
            batch_size, num_draft = candidates.shape
            vocab_size = target_probs.shape[2]
            use_pdl = resolve_enable_pdl(enable_pdl)
            pdl_kw = {"launch_pdl": True} if use_pdl else {}
            tiles = triton.cdiv(vocab_size, _CHAIN_VERIFY_BLOCK_V)
            pad_tiles = triton.next_power_of_2(tiles)
            has_pool = draft_pool_indices is not None
            pool_ptr = draft_pool_indices if has_pool else accept_token_num
            thresh = float(reject_draft_prob_threshold)
            with torch.cuda.device(target_probs.device):
                tile_mass = torch.empty(
                    (batch_size, tiles),
                    dtype=torch.float32,
                    device=target_probs.device,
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
                    target_probs.stride(0),
                    target_probs.stride(1),
                    draft_probs.stride(0),
                    draft_probs.stride(1),
                    thresh,
                    num_draft=num_draft,
                    has_pool_idx=has_pool,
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
                    vocab_size,
                    tiles,
                    target_probs.stride(0),
                    target_probs.stride(1),
                    draft_probs.stride(0),
                    draft_probs.stride(1),
                    thresh,
                    num_draft=num_draft,
                    has_pool_idx=has_pool,
                    block_v=_CHAIN_VERIFY_BLOCK_V,
                    enable_pdl=use_pdl,
                    num_warps=8,
                    **pdl_kw,
                )
                _triton_chain_verify_sample[(batch_size,)](
                    predicts,
                    target_probs,
                    draft_probs,
                    pool_ptr,
                    accept_token_num,
                    uniform_samples_for_final_sampling,
                    tile_mass,
                    vocab_size,
                    tiles,
                    target_probs.stride(0),
                    target_probs.stride(1),
                    draft_probs.stride(0),
                    draft_probs.stride(1),
                    thresh,
                    num_draft=num_draft,
                    has_pool_idx=has_pool,
                    block_v=_CHAIN_VERIFY_BLOCK_V,
                    pad_tiles=pad_tiles,
                    enable_pdl=use_pdl,
                    num_warps=8,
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
        ) -> None:
            """Verify speculative chains via tiled Triton or FlashInfer CUDA.

            Large-vocabulary draft-probability verification
            (``vocab_size >= 32768`` and ``2 <= num_draft <= 8``) runs a
            three-launch tiled Triton reduction that is batch-invariant across
            all row counts. Smaller vocabularies and target-only verification
            use the FlashInfer CUDA kernel.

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
                target_probs: ``[bs, N, V]`` FP32 target distributions.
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
            """
            if _can_use_triton_chain_verify(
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
            ):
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
            fused_topk_topp_renorm,
            fused_topk_topp_workspace_size,
        )
        from tokenspeed_kernel.thirdparty.cuda.fused_topk_topp import (
            prepare_for_device as fused_topk_topp_prepare,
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
    "chain_speculative_sampling_sparse_q",
    "chain_speculative_sampling_target_only",
    "fused_topk_topp_available",
    "fused_topk_topp_prepare",
    "fused_topk_topp_renorm",
    "fused_topk_topp_workspace_size",
    "sparse_speculative_sampling_available",
    "verify_chain_greedy",
]
