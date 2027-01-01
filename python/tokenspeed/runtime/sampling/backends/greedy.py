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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import argmax as sampling_argmax
from tokenspeed_kernel.ops.sampling.cuda import (
    verify_chain_greedy as _verify_chain_greedy_cuda,
)
from tokenspeed_kernel.ops.sampling.triton import (
    verify_chain_greedy_finish,
    verify_chain_target_sampled,
    verify_tree,
)
from tokenspeed_kernel.registry import error_fn

from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackend,
    SamplingBackendConfig,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.sampling.tree_verify import (
    accepted_path_rows,
)
from tokenspeed.runtime.sampling.utils import (
    gather_packed_token_logprobs,
    gather_token_logprobs,
)
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ, TreeVerifyBatch


def _verify_chain_greedy_torch(
    predicts: torch.Tensor,  # [bs * N] int32, in/out
    accept_index: torch.Tensor,  # [bs, N] int32, out
    accept_token_num: torch.Tensor,  # [bs] int32, out
    candidates: torch.Tensor,  # [bs, N] int32
    target_predict: torch.Tensor,  # [bs, N] int64 (argmax output)
    batch_size: int,
    num_draft_tokens: int,
    active_mask: torch.Tensor | None = None,
) -> None:
    """Pure-torch equivalent of tokenspeed_kernel.verify_chain_greedy.

    Used on non-CUDA devices; CUDA/ROCm fallbacks share the fused verifier.
    """

    bs = batch_size
    n = num_draft_tokens
    if candidates.device.type == "npu" and 1 <= n <= 1024 and bs > 0:
        # Bypass the sampling-chain CUDA extension on NPU and avoid AICPU
        # cumprod/argmax kernels in the PyTorch fallback.
        from tokenspeed_kernel.ops.sampling.triton import verify_chain_greedy_triton

        verify_chain_greedy_triton(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            target_predict,
            bs,
            n,
            active_mask=active_mask,
        )
        return

    # For i in 1..n-1: candidates[b, i] accepted iff it equals target_predict[b, i-1].
    # Accepted prefix length per row = longest-leading-1s of the match array.
    match = candidates[:, 1:] == target_predict[:, :-1].to(
        candidates.dtype
    )  # [bs, n-1]
    leading = torch.cumprod(match.to(torch.int32), dim=1)  # [bs, n-1]
    num_accepted = leading.sum(dim=1).to(torch.int32)  # [bs]

    # Fill all of `predicts` with target_predict; slots outside the accepted
    # prefix are harmless because accept_index keeps them at -1 and callers
    # mask on that. The CUDA kernel writes only the accepted prefix and the
    # bonus slot, leaving the rest as the caller passed them in.
    targets = target_predict.reshape(-1).to(torch.int32)
    if active_mask is not None:
        targets = torch.where(active_mask.repeat_interleave(n), targets, predicts)
    predicts.copy_(targets)

    device = candidates.device
    pos = torch.arange(n, device=device).unsqueeze(0)  # [1, n]
    batch_off = torch.arange(bs, device=device).unsqueeze(1) * n  # [bs, 1]
    flat_idx = (batch_off + pos).to(torch.int32)  # [bs, n]
    valid = pos <= num_accepted.unsqueeze(1)  # [bs, n]
    indices = torch.where(valid, flat_idx, torch.full_like(accept_index, -1))
    if active_mask is not None:
        indices = torch.where(active_mask[:, None], indices, accept_index)
        num_accepted = torch.where(active_mask, num_accepted, accept_token_num)
    accept_index.copy_(indices)
    accept_token_num.copy_(num_accepted)


def _verify_chain_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    batch_size: int,
    num_draft_tokens: int,
    active_mask: torch.Tensor | None = None,
) -> None:
    if active_mask is not None and (
        active_mask.shape != (batch_size,)
        or active_mask.dtype != torch.bool
        or active_mask.device != candidates.device
    ):
        raise ValueError("active_mask must be bool [batch] on the candidates device")
    if candidates.is_cuda and active_mask is not None:
        if (
            candidates.shape != (batch_size, num_draft_tokens)
            or target_predict.shape != candidates.shape
        ):
            raise ValueError(
                "Masked greedy verification requires matching [batch, width] inputs"
            )
        # The chain verifier has no registry family; its shared GPU kernel owns
        # masked writes, so random rows retain the stochastic verifier's outputs.
        verify_chain_target_sampled(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            target_sampled=target_predict,
            write_rejected_targets=True,
            active_mask=active_mask,
        )
        return
    # Prefer the CUDA kernel when available AND the tensors are on CUDA.
    if _verify_chain_greedy_cuda is not error_fn and candidates.is_cuda:
        # The CUDA kernel writes only accepted indices; other implementations
        # write their complete output window, including the rejected suffix.
        accept_index.fill_(-1)
        _verify_chain_greedy_cuda(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            target_predict=target_predict,
            batch_size=batch_size,
            num_draft_tokens=num_draft_tokens,
        )
        return

    if candidates.is_cuda:
        if (
            candidates.shape != (batch_size, num_draft_tokens)
            or target_predict.shape != candidates.shape
        ):
            raise ValueError(
                f"Greedy verification expects candidates and target_predict shapes "
                f"{(batch_size, num_draft_tokens)}, got candidates "
                f"{tuple(candidates.shape)} and target_predict {tuple(target_predict.shape)}"
            )
        verify_chain_target_sampled(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            target_sampled=target_predict,
            write_rejected_targets=True,
        )
        return

    _verify_chain_greedy_torch(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        target_predict=target_predict,
        batch_size=batch_size,
        num_draft_tokens=num_draft_tokens,
        active_mask=active_mask,
    )


def verify_packed_chain_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Verify packed target predictions into ordinary fixed-width output buffers.

    ``candidates`` and ``accept_index`` are [requests, proposal_width],
    ``predicts`` is flat storage of the same size, and ``accept_length`` is
    [requests]. ``target_predict`` contains packed argmax IDs (possibly with
    trailing graph padding); ``query_start_loc`` is their [requests + 1] CSR.
    Live intervals contain 1..proposal_width rows; an empty interval is an
    inactive request. Returned lengths include the target bonus token.

    Reuses the ordinary chain verifier. Only the small token-ID matrix is
    expanded, never the logits or target activations. Acceptance is capped at
    the number of computed query rows; a match at the last computed prediction
    is emitted as the bonus and must not advance beyond its input KV row.
    The caller retains ownership of TP output agreement and stop conditions.
    """
    if candidates.ndim != 2:
        raise ValueError("packed greedy candidates must be a matrix")
    bs, width = candidates.shape
    if (
        width < 1
        or target_predict.ndim != 1
        or query_start_loc.shape != (bs + 1,)
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or predicts.shape != (bs * width,)
        or accept_index.shape != (bs, width)
        or accept_length.shape != (bs,)
    ):
        raise ValueError("packed greedy verification buffers disagree")
    tensors = (predicts, accept_index, accept_length, target_predict, query_start_loc)
    if any(t.device != candidates.device for t in tensors):
        raise ValueError("packed verification tensors must share a device")
    lengths = query_start_loc.diff()
    if not candidates.is_cuda and (
        query_start_loc[0] != 0
        or query_start_loc[-1] > target_predict.numel()
        or (lengths < 0).any()
        or (lengths > width).any()
    ):
        raise ValueError("packed target intervals must fit proposal storage")
    if bs == 0 or target_predict.numel() == 0:
        predicts.zero_()
        accept_index.fill_(-1)
        accept_length.zero_()
        return
    columns = torch.arange(width, device=candidates.device)[None, :]
    rows = query_start_loc[:-1, None].to(torch.int64) + columns
    expanded = target_predict[rows.clamp(0, target_predict.numel() - 1)]
    expanded = torch.where(columns < lengths[:, None], expanded, -1)
    _verify_chain_greedy(
        predicts,
        accept_index,
        accept_length,
        candidates,
        expanded,
        bs,
        width,
    )
    accept_length.copy_(torch.minimum(accept_length + 1, lengths))
    unused = columns >= accept_length[:, None]
    accept_index.masked_fill_(unused, -1)
    # The fused verifier leaves the rejected suffix of a reused buffer unwritten.
    predicts.view(bs, width).masked_fill_(unused, 0)


class GreedySamplingBackend(SamplingBackend):
    """Greedy-only backend: argmax for single-step, chain-greedy verify for
    multi-step verification. No min_p or penalty machinery, no
    coin buffers. Verify uses the fused CUDA kernel when available; falls
    back to the shared Triton target-token verifier on CUDA/ROCm and a
    pure-torch implementation on other devices.

    Under TP the target tokens come from the vocabulary shards when no reader
    needs whole rows (``_init_vocab_shard_buffers``).

    Single-step reads only the grammar mask of sampling_info. verify() also
    treats every request as greedy — stochastic verification is not
    supported. Select this backend explicitly for argmax-only serving."""

    _SUPPORTS_SYNTHETIC_ACCEPTANCE = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True
    supports_tree_verify = True
    supports_packed_verify = True
    verify_reads_slots = False

    def __init__(self, config: SamplingBackendConfig) -> None:
        super().__init__(config)

        self._ones_buf = torch.ones(
            (config.max_bs,), dtype=torch.int32, device=config.device
        )
        # Pre-allocated int32 buffer for ``sample``'s argmax output: lets the
        # cute_dsl kernel write int32 token ids directly, skipping the
        # ``.to(torch.int32)`` cast and its elementwise launch in the
        # CUDA-graph-captured hot path.
        self._sample_token_buf = torch.empty(
            (config.max_bs,), dtype=torch.int32, device=config.device
        )

        self._init_vocab_shard_buffers(config)

    def _init_vocab_shard_buffers(self, config: SamplingBackendConfig) -> None:
        """Scratch of the argmax over vocabulary shards.

        Under TP each rank selects its shard's best logit of a row and only
        those are gathered (``SampledVocabShard.top_k`` at one candidate).
        Every reader of whole rows must then be off: logprobs and cumulative
        probabilities read them, and NaN detection checks them. An NPU also
        gathers whole rows, since the selection has no kernel for it.
        """
        self._vocab_shard_staged: torch.Tensor | None = None
        self._vocab_shard_landing: torch.Tensor | None = None
        self._vocab_shard_ids: torch.Tensor | None = None
        self._vocab_shard_values: torch.Tensor | None = None
        tp_size = 1 if config.tp_group is None else len(config.tp_group)
        self._reads_vocab_shard: bool = (
            tp_size > 1
            and torch.device(config.device).type != "npu"
            and not config.enable_output_logprobs
            and not config.enable_output_cumulative_probs
            and not config.enable_nan_detection
        )
        if not self._reads_vocab_shard:
            return
        rows = max(config.max_bs * config.max_draft_tokens_per_req, config.max_bs, 1)
        self._vocab_shard_staged = torch.empty(
            (rows, 2), dtype=torch.float32, device=config.device
        )
        self._vocab_shard_landing = torch.empty(
            (tp_size * rows, 2), dtype=torch.float32, device=config.device
        )
        # ``verify``'s target ids, in the dtype the CUDA chain verifier takes;
        # ``sample`` writes its int32 tokens to ``_sample_token_buf``.
        self._vocab_shard_ids = torch.empty(
            (rows,), dtype=torch.int64, device=config.device
        )
        self._vocab_shard_values = torch.empty(
            (rows, 1), dtype=torch.float32, device=config.device
        )

    def speculative_sampling_pools(self) -> SpeculativeSamplingPools:
        """Force one-hot draft draws even when the target head emits IDs only.

        The drafter owns these immutable scalars in the runtime_states region.
        No per-admission state or random stream is needed for a point mass.
        """
        rows = self.config.max_req_pool_size + 1
        device = self._predict_buf.device
        return SpeculativeSamplingPools(
            temperature=torch.ones(rows, dtype=torch.float32, device=device),
            top_k=torch.ones(rows, dtype=torch.int32, device=device),
            top_p=torch.ones(rows, dtype=torch.float32, device=device),
            seed=torch.zeros(rows, dtype=torch.int64, device=device),
        )

    def reads_only_argmax(self) -> bool:
        # Logprobs read the full distribution.
        return not self.config.enable_output_logprobs

    def vocab_shard_top_k(self) -> int | None:
        return 1 if self._reads_vocab_shard else None

    def warmup_vocab_shard_sampling(
        self,
        shard: SampledVocabShard,
        candidates: torch.Tensor,
        *,
        draft_q: DraftTreeQ | None,
        with_vocab_mask: bool,
        draft_probs: torch.Tensor | None,
    ) -> None:
        # The selection reads no draft distribution.
        del draft_q, draft_probs
        assert self._vocab_shard_ids is not None
        # A prefill server verifies nothing: its buffers hold ``max_bs`` rows,
        # which may be fewer than the verify window.
        rows = min(candidates.shape[1], self._vocab_shard_ids.shape[0])
        shard = shard.rows(slice(0, rows))
        masks: list[torch.Tensor | None] = [None]
        if with_vocab_mask:
            # Every token allowed, in the int32 bitmask layout of the grammar.
            words = (self.config.vocab_size + 31) // 32
            masks.append(
                torch.full(
                    (rows, words), -1, dtype=torch.int32, device=shard.logits.device
                )
            )
        sampled = shard.rows(slice(0, min(rows, self.config.max_bs)))
        for mask in masks:
            # ``verify`` writes int64 ids and ``sample`` int32 ones.
            self._vocab_shard_argmax(shard, mask, self._vocab_shard_ids[:rows])
            self._vocab_shard_argmax(
                sampled, mask, self._sample_token_buf[: sampled.logits.shape[0]]
            )

    def _vocab_shard_argmax(
        self,
        shard: SampledVocabShard,
        vocab_mask: torch.Tensor | None,
        ids: torch.Tensor,
    ) -> torch.Tensor:
        """Each row's best token over the whole vocabulary: the argmax of the
        gathered, softcapped and masked rows, the lowest id among equal
        logits. As ``argmax`` documents, NaNs are skipped and a row of only
        NaNs gets -1. Written to and returned as ``ids``, contiguous
        int32 or int64 ``[rows]``."""
        assert self._vocab_shard_staged is not None
        assert self._vocab_shard_landing is not None
        assert self._vocab_shard_values is not None
        rows = shard.logits.shape[0]
        shard.top_k(
            1,
            None if vocab_mask is None else vocab_mask[:rows],
            self._vocab_shard_staged[:rows],
            self._vocab_shard_landing[: shard.tp_size * rows],
            ids.view(rows, 1),
            self._vocab_shard_values[:rows],
            None,
            skip_nan=True,
        )
        return ids

    @nvtx_range("sampling:sample", color="yellow")
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = logits_output.next_token_logits
        shard = logits_output.vocab_shard
        # Grammar bitmask apply — captured inside the CUDA graph. Buffer is
        # pre-bound by bind_grammar_mask_buf; non-grammar rows stay all-ones
        # so apply is a no-op. A vocabulary shard applies it while it selects.
        if shard is None and sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits, vocab_mask=sampling_info.vocab_mask
            )
        if shard is not None:
            bs = shard.logits.shape[0]
            tokens = self._vocab_shard_argmax(
                shard, sampling_info.vocab_mask, self._sample_token_buf[:bs]
            )
        elif logits_output.next_token_ids is not None:
            bs = logits_output.next_token_ids.shape[0]
            tokens = self._sample_token_buf[:bs].copy_(logits_output.next_token_ids)
        else:
            bs = logits.shape[0]
            tokens = sampling_argmax(logits, out=self._sample_token_buf[:bs])

        # TP-rank sync (rank 0 wins).
        # All-gathered logits are not bit-identical across ranks, so per-rank
        # argmax can diverge; an unsynced token id desyncs batch composition and
        # deadlocks a downstream model all-reduce.
        self.maybe_broadcast(tokens)

        if self.config.enable_output_logprobs:
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits, tokens, logprob_order=self.config.logprob_order
            )

        return tokens, self._ones_buf[:bs]

    @nvtx_range("sampling:verify", color="yellow")
    def verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query_start_loc is not None and (
            tree is not None
            or self.config.synthetic_acceptance_length is not None
            or self.config.enable_output_cumulative_probs
        ):
            raise ValueError("packed greedy verification requires plain chain sampling")
        bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]
        self.force_applied = False
        if tree is None:
            # Both laws are point masses. Once the producer and its selected
            # mass have been validated by the executor, RS accepts exactly
            # the argmax matches and emits the target ID on rejection.
            point_ids = sampling_info.point_proposal_ids
            if point_ids is None:
                self._validate_draft_probs(
                    sampling_info.draft_probs, num_tokens_per_req
                )
            elif (
                point_ids.shape
                != (self.config.max_req_pool_size + 1, num_tokens_per_req - 1)
                or point_ids.dtype != torch.int32
                or point_ids.device != self._predict_buf.device
                or num_tokens_per_req > self.config.max_draft_tokens_per_req
                or sampling_info.draft_probs is not None
            ):
                raise RuntimeError(
                    "Greedy point proposals require matching request slots and steps"
                )

        predict = self._predict_buf[: bs * num_tokens_per_req]
        accept_index = self._accept_index_buf[: bs * num_tokens_per_req].view(
            bs, num_tokens_per_req
        )
        accept_length = self._accept_length_buf[:bs]

        logits = logits_output.next_token_logits
        shard = logits_output.vocab_shard

        # Per-draft-position grammar bitmask. Full-width masks are request-major;
        # the executor has already gathered packed masks into target-logit order.
        # A vocabulary shard applies the mask while it selects.
        if logits_output.deferred_argmax is not None:
            target_predict = logits_output.deferred_argmax(sampling_info.vocab_mask)
        elif shard is not None:
            assert self._vocab_shard_ids is not None
            target_predict = self._vocab_shard_argmax(
                shard,
                sampling_info.vocab_mask,
                self._vocab_shard_ids[: shard.logits.shape[0]],
            )
        elif logits_output.next_token_ids is not None:
            if sampling_info.vocab_mask is not None:
                raise ValueError(
                    "precomputed greedy IDs cannot apply a vocabulary mask"
                )
            target_predict = logits_output.next_token_ids
        else:
            if sampling_info.vocab_mask is not None:
                sampling_info.apply_vocab_mask(
                    logits=logits,
                    vocab_mask=sampling_info.vocab_mask,
                )
            target_predict = sampling_argmax(logits)
        if query_start_loc is None:
            target_predict = target_predict.reshape(bs, num_tokens_per_req)

        if query_start_loc is not None:
            verify_packed_chain_greedy(
                predict,
                accept_index,
                accept_length,
                candidates.to(torch.int32),
                target_predict,
                query_start_loc,
            )
        elif tree is not None:
            # The accepted path rides in accept_index so the TP broadcast below carries it.
            verify_tree(
                predict,
                accept_length,
                accept_index,
                candidates.to(torch.int32),
                tree.parents,
                target_predict.view(-1),
            )
        else:
            if self.config.enable_output_logprobs and num_tokens_per_req > 1:
                predict.copy_(target_predict.reshape(-1))
            synthetic = None
            if self.config.synthetic_acceptance_length is not None:
                row_offset = sampling_info.batch_row_offset
                synthetic = self._synthetic_lengths[row_offset : row_offset + bs]
            if (
                candidates.is_cuda
                and _verify_chain_greedy_cuda is error_fn
                and synthetic is None
            ):
                # The verify, the forced single-token rows and the bonus in one
                # launch. Synthetic acceptance keeps the full verify below.
                force = sampling_info.force_single_token
                if force is not None:
                    row_offset = sampling_info.batch_row_offset
                    force = force[row_offset : row_offset + bs]
                verify_chain_greedy_finish(
                    predict,
                    accept_index,
                    accept_length,
                    candidates.to(torch.int32),
                    target_predict,
                    force,
                )
                self.force_applied = force is not None
            else:
                _verify_chain_greedy(
                    predicts=predict,
                    accept_index=accept_index,
                    accept_token_num=accept_length,
                    candidates=candidates.to(torch.int32),
                    target_predict=target_predict,
                    batch_size=bs,
                    num_draft_tokens=num_tokens_per_req,
                )
                # Retain normal verification cost before forcing benchmark acceptance.
                if synthetic is not None:
                    self.write_synthetic_outputs(
                        candidates,
                        target_predict,
                        synthetic,
                        predict,
                        accept_index,
                        accept_length,
                    )

                accept_length += 1

        # TP-rank sync on the full verify-output triple. Per-rank argmax / accept-length
        # divergence (logits not bit-identical across ranks) desyncs batch
        # composition and deadlocks the model all-reduce.
        self.broadcast_verify_outputs()

        if self.config.enable_output_logprobs:
            if query_start_loc is not None:
                logits_output.next_token_logprobs = gather_packed_token_logprobs(
                    logits,
                    predict,
                    accept_index,
                    query_start_loc,
                    logprob_order=self.config.logprob_order,
                )
            else:
                if tree is not None:
                    logits = logits.index_select(0, accepted_path_rows(accept_index))
                logits_output.next_token_logprobs = gather_token_logprobs(
                    logits, predict, logprob_order=self.config.logprob_order
                )

        return predict, accept_length
