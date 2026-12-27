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

"""DFlash2 proposal path on top of TokenSpeed's native DFlash block runtime.

The candidate selector scores, for every draft step, ``K`` candidate tokens
against each of the previous step's ``K`` candidates; the walk then picks one
candidate per step. Greedy requests take the best edge (lowest index on ties).
Under ``--enable-speculative-sampling`` a sampling request instead draws each
step's candidate from ``q = softmax(scores / T)`` over the ``K`` edges out of
the previously drawn one. When the verifier reads sparse tables (token-wise
``triton`` and standard CUDA ``flashinfer`` / ``flashinfer_full``), the walk
records ``q`` per step in ``RuntimeStates.future_draft_q`` (a sparse q: ``K``
entries per step, not the vocabulary). On ``flashinfer`` / ``flashinfer_full``
the canonical sparse walk preserves the exact dense ``softmax_batch_invariant``
and Philox Gumbel-max reduction order while keeping proposals sparse, including
for top-p-only requests. When paired with a dense-only verifier (``sonic``,
non-NVIDIA ``flashinfer``) or under block verification, each step's draw goes
through the shared proposal sampler over a vocabulary row holding the edges'
scores at their candidates and ``-inf`` elsewhere, recording ``q`` as a
whole-vocabulary row (zero off the candidates) in ``RuntimeStates.draft_probs``.
``flashinfer``, ``flashinfer_full``, and block verification check ``q`` against
the exact filtered target law; ``sonic`` applies the draft-probability rule
over its top-128 target candidates (with ``top_p`` over those candidates' mass).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.gemm import mv_fp8_weight
from tokenspeed_kernel.ops.sampling import (
    vocab_shard_topk,
    vocab_shard_topk_supports,
    vocab_topk_merge,
    vocab_topk_merge_supports,
)
from tokenspeed_kernel.ops.sampling.triton import (
    DRAFT_SAMPLE_OFFSET_SALT,
    dflash2_sample_path,
    dflash2_sample_path_canonical,
)
from typing_extensions import override

from tokenspeed.runtime.distributed.comm_manager import dp_group_row_counts
from tokenspeed.runtime.distributed.comm_ops import (
    all_to_all_single,
    token_all_gather_rows,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_topk import (
    _MAX_EXACT_ID,
    VocabParallelTopK,
)
from tokenspeed.runtime.models.muse_spark_dflash2_monokernel import takes_head
from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools
from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend


class DFlash2(DFlash):
    """DFlash block runtime with the DFlash2 top-k transition selector."""

    #: Built in wire_target from the wired head's shard geometry.
    candidate_topk: VocabParallelTopK | None = None
    _shares_dp_head: bool = False
    _use_dp_shared_topk: bool = False
    _canonical_sparse_q: bool = False
    _round_offsets: torch.Tensor | None = None
    # The walk samples each step from the selector's q and records it.
    supports_speculative_sampling = True

    # The walk records a sparse q whenever the verifier reads sparse tables;
    # otherwise the executor allocates dense draft_probs.
    records_sparse_draft_q = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.candidate_selector = getattr(self.model, "candidate_selector", None)
        if self.candidate_selector is None:
            raise ValueError(
                "DFlash2 requires a draft model with candidate_selector weights."
            )
        if self.draft_query_width != self.spec_num_tokens:
            raise ValueError("DFlash2 requires the anchor-plus-mask DFlash layout.")
        self.model.set_block_size(self.verify_width)

        config = self.model.config
        nested = getattr(config, "dflash_config", {}) or {}
        self.selector_top_k = int(nested.get("selector_top_k"))
        self.draft_vocab_size = int(config.vocab_size)
        # The draft model's, which the head monokernel bakes in.
        self.output_multiplier = self.model.output_multiplier
        self.final_logit_softcapping = self.model.final_logit_softcapping
        self.candidate_logits_processor: LogitsProcessor | None = None
        self.candidate_topk: VocabParallelTopK | None = None
        self._use_dp_shared_topk = False

        # The walk's per-request sampling parameters. Until the flag binds the
        # verifier's pools (bind_sampling_backend), every row reads row 0 of
        # one greedy pool (top_k 1), so the walk is the plain best-edge walk.
        device = self.device
        self._walk_pools = SpeculativeSamplingPools(
            temperature=torch.ones((1,), dtype=torch.float32, device=device),
            top_k=torch.ones((1,), dtype=torch.int32, device=device),
            top_p=torch.ones((1,), dtype=torch.float32, device=device),
            seed=torch.zeros((1,), dtype=torch.int64, device=device),
        )
        # Where the walk records q for verify; None while drafting greedily.
        self._draft_q: DraftTreeQ | None = None
        max_bs = self.input_buffers.max_bs
        num_steps = self.spec_num_tokens - 1
        top_k = self.selector_top_k
        # While greedy, every row reads the greedy pool's row 0 and writes its
        # chain to a scratch table row of its own; the chain is not published.
        self._greedy_pool_indices = torch.zeros(
            (max_bs,), dtype=torch.int64, device=device
        )
        self._greedy_table_rows = torch.arange(max_bs, dtype=torch.int64, device=device)
        self._greedy_q = DraftTreeQ.zeros(
            max_bs, num_steps, top_k, num_steps + 1, device
        )
        # Each dense draw's logits over the whole vocabulary, -inf off the
        # step's candidates; allocated by bind_sampling_backend for dense
        # verifiers.
        self._pick_logits: torch.Tensor | None = None
        # Canonical sparse-q scratch, allocated when paired with FlashInfer.
        self._canonical_sparse_q = False
        self._round_offsets: torch.Tensor | None = None
        self._canonical_stage_scores: torch.Tensor | None = None
        self._canonical_stage_probs: torch.Tensor | None = None
        self._canonical_stage_ids: torch.Tensor | None = None
        self._canonical_stage_temps: torch.Tensor | None = None
        self._canonical_stage_valid: torch.Tensor | None = None
        self._canonical_stage_greedy: torch.Tensor | None = None
        self._canonical_stage_lane: torch.Tensor | None = None

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        """Arm the sampled walk under --enable-speculative-sampling.

        The walk reads the verifier's per-request temperature / top-k / top-p
        / seed and records each step's q over the selector's candidates in
        ``RuntimeStates.future_draft_q`` (allocated here) when the verifier
        reads sparse tables. When the executor allocates dense ``draft_probs``
        (block verification or a dense verifier such as FlashInfer), each step
        draws through the shared proposal sampler instead.

        Args:
            sampling_backend: The executor's verifier, owner of the
                pool-indexed sampling scalars.

        Raises:
            ValueError: The verifier reads dense rows but no dense table was
                allocated, or the dense q would hold this rank's vocabulary
                columns instead of whole rows, or rows too narrow for the
                draft's candidates.
        """
        super().bind_sampling_backend(sampling_backend)
        if not sampling_backend.config.enable_speculative_sampling:
            return
        if self.runtime_states.draft_probs is not None:
            width = self.runtime_states.draft_probs.shape[2]
            if width != self.runtime_states.vocab_size or width < self.draft_vocab_size:
                raise ValueError(
                    "DFlash2 records a dense q over whole vocabulary rows that "
                    "hold every draft token"
                )
            self._pick_logits = torch.empty(
                (self.input_buffers.max_bs, width),
                dtype=torch.float32,
                device=self.device,
            )
            return
        if not sampling_backend.reads_sparse_draft_q():
            raise ValueError(
                "DFlash2 requires a dense proposal table for this verifier"
            )
        self._walk_pools = sampling_backend.speculative_sampling_pools()
        self.runtime_states.init_draft_tree_q(
            num_nodes=self.spec_num_tokens,
            num_slots=self.spec_num_tokens - 1,
            num_candidates=self.selector_top_k,
        )
        self._draft_q = self.runtime_states.future_draft_q
        self._canonical_sparse_q = sampling_backend.uses_canonical_sparse_draft_q()
        if self._canonical_sparse_q:
            if self.draft_vocab_size > self.runtime_states.vocab_size:
                raise ValueError(
                    f"DFlash2 canonical sparse sampling requires draft_vocab_size "
                    f"({self.draft_vocab_size}) <= target vocab_size "
                    f"({self.runtime_states.vocab_size})"
                )
            input_buffers = getattr(self, "input_buffers", None)
            max_bs = (
                input_buffers.max_bs
                if input_buffers is not None
                else sampling_backend.config.max_bs
            )
            max_rows = max_bs * max(self.spec_num_tokens - 1, 1)
            top_k = self.selector_top_k
            device = getattr(self, "device", None) or self.runtime_states.device
            self._canonical_stage_scores = torch.empty(
                (max_rows, top_k), dtype=torch.float32, device=device
            )
            self._canonical_stage_probs = torch.empty(
                (max_rows, top_k), dtype=torch.float32, device=device
            )
            self._canonical_stage_ids = torch.empty(
                (max_rows, top_k), dtype=torch.int32, device=device
            )
            self._canonical_stage_temps = torch.empty(
                (max_rows,), dtype=torch.float32, device=device
            )
            self._canonical_stage_valid = torch.empty(
                (max_rows,), dtype=torch.int32, device=device
            )
            self._canonical_stage_greedy = torch.empty(
                (max_rows,), dtype=torch.int32, device=device
            )
            self._canonical_stage_lane = torch.empty(
                (max_rows,), dtype=torch.int32, device=device
            )
            if sampling_backend.config.sampling_stream == "per-request":
                self._round_offsets = torch.zeros(
                    max_bs, dtype=torch.int64, device=device
                )

    @override
    def _prepare_proposal_sampling(
        self, accept_lengths: torch.Tensor, *, num_extends: int
    ) -> None:
        if self.draft_sampler is not None:
            super()._prepare_proposal_sampling(accept_lengths, num_extends=num_extends)
            return
        round_offsets = self._round_offsets
        if round_offsets is None:
            return
        bs = accept_lengths.numel()
        offsets = round_offsets[:bs]
        offsets[:num_extends].copy_(self.input_buffers.seq_lens_buf[:num_extends])
        if num_extends < bs:
            decode_slots = self.input_buffers.req_pool_indices_buf[num_extends:bs]
            offsets[num_extends:].copy_(
                self.runtime_states.valid_cache_lengths[decode_slots]
            )
            offsets[num_extends:].add_(accept_lengths[num_extends:])
        offsets.mul_(self.spec_num_tokens).add_(DRAFT_SAMPLE_OFFSET_SALT)

    @override
    def prepare_communication(self) -> None:
        """The walk exchanges its own candidates; no distributed argmax runs."""

    @override
    def _configure_target_head(self) -> None:
        """Share a cross-DP target head unless monokernels need a local replica."""
        if self.model.monokernel_state is not None:
            self._shares_dp_head = False
            self._head_max_bs = int(self.input_buffers.max_bs)
            self._replicate_head_over_attention_dp()
            return
        super()._configure_target_head()
        if self._shares_dp_head:
            head = self.lm_head
            if int(head.num_added_embeddings) != 0:
                raise ValueError(
                    "DFlash2 does not support an added-vocabulary LM head under "
                    "--lm-head-tp-size > 1 with attention DP"
                )
            draft_vocab = int(self.model.config.vocab_size)
            target_vocab = int(head.org_vocab_size)
            if draft_vocab > target_vocab:
                raise ValueError(
                    f"DFlash2 draft vocabulary ({draft_vocab}) exceeds the "
                    f"shared target LM head ({target_vocab})"
                )

    @override
    def on_target_weights_updated(self) -> None:
        super().on_target_weights_updated()
        self.model.copy_target_head_fp8(self.target_model)

    @override
    def wire_target(self, target_model) -> None:
        super().wire_target(target_model)
        # The target's LM-head layout, so a vocab-sharded head under attention
        # DP (--lm-head-tp-size) transposes its logits back the same way.
        self.candidate_logits_processor = LogitsProcessor(
            self.model.config,
            skip_all_gather=self.logits_processor.skip_all_gather,
            logit_scale=self.output_multiplier,
            tp_rank=self.logits_processor.tp_rank,
            tp_size=self.logits_processor.tp_size,
            tp_group=self.logits_processor.tp_group,
            attn_tp_size=self.logits_processor.attn_tp_size,
            dp_lm_head_tp=self.logits_processor.dp_lm_head_tp,
        )
        self.candidate_logits_processor.final_logit_softcapping = (
            self.final_logit_softcapping if self.final_logit_softcapping > 0 else None
        )
        processor = self.candidate_logits_processor
        self.candidate_topk = VocabParallelTopK(
            self.lm_head,
            tp_size=processor.tp_size,
            tp_rank=processor.tp_rank,
            tp_group=processor.tp_group,
            vocab_size=self.model.config.vocab_size,
            top_k=self.selector_top_k,
            max_rows=self.input_buffers.max_bs * max(self.spec_num_tokens - 1, 1),
            logit_scale=processor.logit_scale,
            softcapping=processor.final_logit_softcapping,
            skip_all_gather=processor.skip_all_gather,
            dp_sampling_enabled=processor.dp_sampling_enabled,
            fp8_weight=self.model.fp8_head,
        )
        self._use_dp_shared_topk = self._plan_dp_shared_topk()
        monokernels = self.model.monokernel_state
        if monokernels is not None:
            # --decode-monokernel: the top 16 and the selector of the blocks
            # of up to MAX_REQUESTS requests as one launch. The draft's
            # configure_target packed the head before the KV-cache budget was
            # profiled; this makes it a launch, or fails startup.
            monokernels.enable_head(
                top_k_exact=self.candidate_topk.enabled,
                scale=self.output_multiplier,
                softcap=self.final_logit_softcapping,
            )

    @override
    def _write_native_cache(
        self,
        target_hidden: torch.Tensor,
        target_positions: torch.Tensor,
        target_cache_locs: torch.Tensor,
        decode_only: bool = False,
    ) -> None:
        """The context write, as one launch for the verify rows of up to
        MAX_REQUESTS requests under --decode-monokernel."""
        monokernels = self.model.monokernel_state
        if (
            monokernels is not None
            and decode_only
            and monokernels.serves_context(int(target_hidden.shape[0]))
        ):
            monokernels.write_context(
                target_hidden,
                target_positions,
                target_cache_locs,
                self.token_to_kv_pool,
            )
            return
        super()._write_native_cache(
            target_hidden, target_positions, target_cache_locs, decode_only=decode_only
        )

    def _plan_dp_shared_topk(self) -> bool:
        """Whether cross-DP shared drafting can select top-k per vocab shard.

        Decided once at wiring from group-wide head totals so every rank in
        ``tp_group`` always takes the same collective path.
        """
        processor = self.candidate_logits_processor
        head = self.lm_head
        if (
            not self._shares_dp_head
            or processor is None
            or processor._row_replicas != 1
            or processor.tp_size <= 1
            or processor.tp_group is None
            or not hasattr(head, "weight")
        ):
            return False
        vocab_size = int(processor.config.vocab_size)
        if not vocab_topk_merge_supports(processor.tp_size, self.selector_top_k):
            return False
        if vocab_size > _MAX_EXACT_ID:
            return False
        per_partition = int(head.num_embeddings_per_partition)
        return (
            int(head.num_added_embeddings) == 0
            and int(head.org_vocab_size) == vocab_size
            and int(head.num_embeddings) == vocab_size
            and int(head.num_embeddings_padded) == vocab_size
            and per_partition >= self.selector_top_k
            and per_partition * processor.tp_size == vocab_size
        )

    def _project_shared_shard_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project gathered draft rows onto this rank's LM-head shard."""
        fp8_head = self.model.fp8_head
        if fp8_head is not None:
            weight, scale = fp8_head
            return mv_fp8_weight(hidden_states, weight, scale)
        return self.candidate_logits_processor._project_logits(
            hidden_states, self.lm_head, None
        )

    def _dp_shared_candidates(
        self,
        proposal_hidden: torch.Tensor,
        counts: list[int],
        global_bs: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute this rank's top-k candidates over a cross-DP sharded head.

        Every rank in the head's TP group (including idle ranks with 0 rows)
        must enter this method together so the collectives complete.
        """
        processor = self.candidate_logits_processor
        if processor is None:
            raise RuntimeError("DFlash2 must be wired to the target before drafting.")
        rows, num_steps, hidden = proposal_hidden.shape
        own_tokens = rows * num_steps
        flat_hidden = proposal_hidden.reshape(own_tokens, hidden)
        top_k = self.selector_top_k

        if self._use_dp_shared_topk and flat_hidden.is_cuda:
            token_counts = [count * num_steps for count in counts]
            total_tokens = sum(token_counts)
            group = processor.tp_group
            tp_size = processor.tp_size
            shard = self.lm_head.shard_indices
            num_org = int(shard.num_org_elements)
            vocab_start = int(shard.org_vocab_start_index)

            gathered_hidden = token_all_gather_rows(flat_hidden, group, token_counts)
            logits = self._project_shared_shard_logits(gathered_hidden)[:, :num_org]
            staged = torch.empty(
                (total_tokens, 2 * top_k), dtype=torch.float32, device=logits.device
            )
            logit_scale = (
                None if processor.logit_scale == 1.0 else processor.logit_scale
            )
            if vocab_shard_topk_supports(logits.dtype, num_org, top_k):
                vocab_shard_topk(
                    logits,
                    top_k,
                    logit_scale,
                    vocab_start,
                    staged,
                    softcap=None,
                    softcap_form=None,
                    vocab_mask=None,
                    values_out=None,
                    halo_out=None,
                )
            else:
                scaled = logits if logit_scale is None else logits * logit_scale
                values, ids = torch.topk(scaled, top_k, dim=-1, sorted=False)
                staged[:, :top_k].copy_(values)
                torch.add(ids, float(vocab_start), out=staged[:, top_k:])

            received = staged.new_empty((tp_size * own_tokens, 2 * top_k))
            even = all(count == own_tokens for count in token_counts)
            all_to_all_single(
                received,
                staged,
                group,
                output_split_sizes=None if even else [own_tokens] * tp_size,
                input_split_sizes=None if even else token_counts,
            )
            if own_tokens == 0:
                return (
                    torch.empty((0, top_k), dtype=torch.int64, device=logits.device),
                    torch.empty((0, top_k), dtype=torch.float32, device=logits.device),
                )
            pairs = received.view(tp_size, own_tokens, 2 * top_k)
            candidate_ids = torch.empty(
                (own_tokens, top_k), dtype=torch.int64, device=logits.device
            )
            values = torch.empty(
                (own_tokens, top_k), dtype=torch.float32, device=logits.device
            )
            vocab_topk_merge(
                pairs, top_k, processor.final_logit_softcapping, candidate_ids, values
            )
            return candidate_ids, values

        metadata = LogitsMetadata(
            forward_mode=ForwardMode.DECODE,
            query_shard=None,
            all_decode_or_idle=True,
            global_num_tokens=[count * num_steps for count in global_bs],
        )
        logits = processor._get_logits(
            flat_hidden,
            self.lm_head,
            metadata,
            require_full_vocab=True,
        )
        if own_tokens == 0:
            return (
                torch.empty((0, top_k), dtype=torch.int64, device=logits.device),
                torch.empty((0, top_k), dtype=torch.float32, device=logits.device),
            )
        unary_logits, candidate_ids = torch.topk(logits, top_k, dim=-1, sorted=False)
        return candidate_ids, unary_logits.float()

    @override
    def _sample_native_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        *,
        base_ctx: ForwardContext | None,
    ) -> torch.Tensor:
        if not self._shares_dp_head:
            return self._sample_block(draft_hidden, block_ids, next_tokens)
        if base_ctx is None:
            raise ValueError(
                "Shared drafting requires the target forward's batch counts"
            )
        processor = self.candidate_logits_processor
        if processor is None:
            raise RuntimeError("DFlash2 must be wired to the target before drafting.")
        group = processor.tp_group
        rows = draft_hidden.shape[0]
        counts = dp_group_row_counts(
            base_ctx.global_bs, group, group[processor.tp_rank], rows
        )
        if sum(counts) == 0:
            return next_tokens
        proposal_hidden = draft_hidden[:, 1:, :].contiguous()
        block_candidates = self._dp_shared_candidates(
            proposal_hidden, counts, base_ctx.global_bs
        )
        if rows == 0:
            return next_tokens
        return self._sample_block(
            draft_hidden,
            block_ids,
            next_tokens,
            block_candidates=block_candidates,
        )

    def _compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.candidate_logits_processor is None:
            raise RuntimeError("DFlash2 must be wired to the target before drafting.")
        if self.candidate_topk.enabled:
            return self.candidate_topk(hidden_states)
        # Replicated draft rows: no query shard.
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
        logits = self.candidate_logits_processor._get_logits(
            hidden_states, self.lm_head, metadata, require_full_vocab=False
        )
        unary_logits, candidate_ids = torch.topk(
            logits, self.selector_top_k, dim=-1, sorted=False
        )
        # Match DFlash2's selector contract: unary scores are accumulated in
        # FP32 even when the vocabulary-parallel head emits BF16 logits.
        return candidate_ids, unary_logits.float()

    def _block_candidates(
        self,
        hidden_states: torch.Tensor,
        block_ids: torch.Tensor,
        *,
        block_candidates: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the candidate IDs, unary scores and anchor for each block."""
        batch_size, num_steps, _ = hidden_states.shape
        anchors = block_ids[:, 0].to(torch.int64).clamp(0, self.draft_vocab_size - 1)
        if block_candidates is None:
            ids, unary = self._compute_candidates(
                hidden_states.reshape(-1, self.hidden_size)
            )
        else:
            ids, unary = block_candidates
        ids = ids.view(batch_size, num_steps, self.selector_top_k)
        return ids, unary.view_as(ids), anchors

    @nvtx_range("dflash2_sample_block", color="purple")
    def _sample_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        *,
        block_candidates: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        hidden_states = draft_hidden[:, 1:, :]
        batch_size, num_steps, _ = hidden_states.shape
        top_k = self.selector_top_k
        monokernels = self.model.monokernel_state
        # A wired drafter has the head launch whenever the draft has
        # monokernels (wire_target enables it or fails startup).
        if monokernels is not None and takes_head(batch_size * num_steps):
            # The launch also clamps each request's anchor token for the walk.
            # One request's first token is contiguous already: no copy.
            candidate_ids, scores, anchor_token_ids = monokernels.run_head(
                hidden_states.reshape(-1, self.hidden_size),
                block_ids[:, 0].contiguous(),
            )
            candidate_ids = candidate_ids.view(batch_size, num_steps, top_k)
            scores = scores.view(batch_size, num_steps, top_k, top_k)
        else:
            candidate_ids, unary_logits, anchor_token_ids = self._block_candidates(
                hidden_states, block_ids, block_candidates=block_candidates
            )
            scores = self.candidate_selector(
                candidate_ids,
                unary_logits,
                hidden_states,
                anchor_token_ids,
            )
        if self.draft_sampler is None:
            self._walk(candidate_ids, scores, anchor_token_ids, next_tokens)
        else:
            self._sample_dense(candidate_ids, scores, anchor_token_ids, next_tokens)
        return next_tokens

    def _sample_dense(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Walk the lattice into ``out``, drawing each step through the shared
        proposal sampler, which records q as whole-vocabulary rows.

        Step ``l`` draws from the edges out of the previous step's lane (lane 0
        for step 0), as the walk does; greedy rows take the best edge.
        """
        bs, num_steps, _ = candidate_ids.shape
        rows = torch.arange(bs, device=candidate_ids.device)
        lanes = torch.zeros(bs, dtype=torch.int64, device=candidate_ids.device)
        ids = candidate_ids.to(torch.int64)
        for step in range(num_steps):
            tokens = self._sample_candidate_step(
                ids, scores[rows, step, lanes], anchor_token_ids, out, step=step
            )
            # Candidate ids are distinct within a step, so the token's lane is.
            lanes = (ids[:, step] == tokens.view(-1, 1)).to(torch.int32).argmax(dim=1)

    def _sample_candidate_step(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        out: torch.Tensor,
        *,
        step: int,
    ) -> torch.Tensor:
        """Draw and record one [batch, K] row conditioned on the actual prefix.

        Pass the same [batch, steps, K] ID table and output for successive
        steps. Only the completed block can be consumed by verification.
        """
        if self.draft_sampler is None:
            self._walk(candidate_ids, scores, anchor_token_ids, out, step=step)
        else:
            if step == 0:
                out[:, 0].copy_(anchor_token_ids)
            logits = self._pick_logits[: candidate_ids.shape[0]]
            logits.fill_(float("-inf"))
            logits.scatter_(1, candidate_ids[:, step].long(), scores.float())
            tokens = self.draft_sampler.propose(logits, step=step)
            out[:, step + 1].copy_(tokens)
        return out[:, step + 1]

    def _walk(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        out: torch.Tensor,
        *,
        step: int | None = None,
    ) -> None:
        """Walk the lattice into ``out`` (clamped to the vocabulary) and,
        when sampling, record its q for the next round's verify.

        One kernel for every row: greedy rows (and every row while the flag
        is off) take the best edge; sampling rows draw from q, with noise
        keyed by the request's seed, this round's position and the drawn
        token id, so every TP rank draws the same token from the same
        replicated scores. With the flag on, the kernel writes each request's
        chain straight into ``RuntimeStates.future_draft_q`` (a request that
        proposes nothing gets slot -1 on every node); with it off, into a
        private scratch table nothing reads. Tensor-only, so it records into
        the draft graph.
        """
        bs = candidate_ids.shape[0]
        draft_q = self._draft_q
        if draft_q is None:
            pool_indices = self._greedy_pool_indices[:bs]
            table_rows = self._greedy_table_rows[:bs]
            tables = self._greedy_q
        else:
            # Parameters are read at the request's pool slot; the chain is
            # recorded at its state-write slot, which graph padding rows point
            # at the reserved slot verify never reads.
            pool_indices = self.input_buffers.req_pool_indices_buf[:bs]
            table_rows = self.input_buffers.state_write_req_pool_indices_buf[:bs]
            tables = draft_q
        pools = self._walk_pools
        if self._canonical_sparse_q and draft_q is not None:
            dflash2_sample_path_canonical(
                candidate_ids,
                scores,
                anchor_token_ids,
                pool_indices,
                pools.temperature,
                pools.top_k,
                pools.seed,
                self.runtime_states.valid_cache_lengths,
                self._round_offsets,
                self.spec_num_tokens,
                self.runtime_states.vocab_size,
                out,
                table_rows,
                tables.q,
                tables.q_ids,
                tables.pos,
                tables.slot,
                self._canonical_stage_scores,
                self._canonical_stage_ids,
                self._canonical_stage_temps,
                self._canonical_stage_valid,
                self._canonical_stage_greedy,
                self._canonical_stage_lane,
                stage_probs=self._canonical_stage_probs,
                draft_vocab_size=self.draft_vocab_size,
                step=step,
            )
            return
        # The sparse walk keys its noise by the pre-round valid cache length
        # times the draft width, plus DRAFT_SAMPLE_OFFSET_SALT + step. The step
        # sampler uses this base for the batch stream and the post-round
        # committed frontier for the per-request stream.
        dflash2_sample_path(
            candidate_ids,
            scores,
            anchor_token_ids,
            pool_indices,
            pools.temperature,
            pools.top_k,
            pools.top_p,
            pools.seed,
            self.runtime_states.valid_cache_lengths,
            self.spec_num_tokens,
            self.draft_vocab_size,
            out,
            table_rows,
            tables.q,
            tables.q_ids,
            tables.pos,
            tables.slot,
            step=step,
        )
