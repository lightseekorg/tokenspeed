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
the previously drawn one, and the walk records ``q`` per step in
``RuntimeStates.future_draft_q`` (a sparse q: ``K`` entries per step, not the
vocabulary) so the next round's verify can run rejection sampling against it.
Under block verification the verifier reads a dense q instead: each step's
draw goes through the shared proposal sampler, over a vocabulary row holding
the edges' scores at their candidates and -inf elsewhere, which records q as
a whole-vocabulary row, zero off the candidates. Block verification checks it
against the exact top-k / top-p target law, so requests served by top-p alone
sample too, where the sparse verify falls back to exact match.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.gemm import (
    MV_FP8_WEIGHT_MAX_M,
    mv_fp8_weight,
    mv_fp8_weight_supported,
)
from tokenspeed_kernel.ops.sampling.triton import dflash2_sample_path
from typing_extensions import override

from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_topk import VocabParallelTopK
from tokenspeed.runtime.models.muse_spark_dflash2_monokernel import takes_head
from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools
from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend

logger = get_colorful_logger(__name__)


class DFlash2(DFlash):
    """DFlash block runtime with the DFlash2 top-k transition selector."""

    #: Built in wire_target from the wired head's shard geometry.
    candidate_topk: VocabParallelTopK | None = None
    # The walk samples each step from the selector's q and records it.
    supports_speculative_sampling = True

    @property
    def records_sparse_draft_q(self) -> bool:
        """The walk's sparse q, unless block verification reads a dense one."""
        return global_server_args_dict["speculative_rejection_sample_method"] != "block"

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
        # Whether the candidates the vocabulary-parallel top-k does not score
        # project through the draft's FP8 head copy; set by wire_target.
        self.candidates_use_fp8_head = False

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
        # step's candidates; allocated by bind_sampling_backend under block
        # verification.
        self._pick_logits: torch.Tensor | None = None

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        """Arm the sampled walk under --enable-speculative-sampling.

        The walk reads the verifier's per-request temperature / top-k / top-p
        / seed and records each step's q over the selector's candidates in
        ``RuntimeStates.future_draft_q`` (allocated here). No dense per-vocab
        ``draft_probs``: the selector only reads its top-K head, so the draft
        head keeps its shard-local top-K and needs no full-vocab logits.
        Under block verification the executor allocated ``draft_probs``
        instead, and the steps draw through the shared proposal sampler.

        Args:
            sampling_backend: The executor's verifier, owner of the
                pool-indexed sampling scalars.

        Raises:
            ValueError: The dense q would hold this rank's vocabulary columns
                instead of whole rows, or rows too narrow for the draft's
                candidates.
        """
        super().bind_sampling_backend(sampling_backend)
        if not sampling_backend.config.enable_speculative_sampling:
            return
        if not self.records_sparse_draft_q:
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
        self._walk_pools = sampling_backend.speculative_sampling_pools()
        self.runtime_states.init_draft_tree_q(
            num_nodes=self.spec_num_tokens,
            num_slots=self.spec_num_tokens - 1,
            num_candidates=self.selector_top_k,
        )
        self._draft_q = self.runtime_states.future_draft_q

    @override
    def prepare_communication(self) -> None:
        """The walk exchanges its own candidates; no distributed argmax runs."""

    @override
    def _configure_target_head(self) -> None:
        """The candidate selector consumes local full-vocabulary rows."""
        self._shares_dp_head = False
        self._head_max_bs = int(self.input_buffers.max_bs)
        self._replicate_head_over_attention_dp()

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
        # The FP8 copy holds the target head shard's real rows. It stands in
        # for that head only: a whole-vocabulary head replicated under
        # attention DP or a head with added-token rows keeps the 16-bit
        # projection, as the vocabulary-parallel top-k does. The head identity
        # is the attention-DP test: _replicate_head_over_attention_dp, inside
        # super().wire_target(), swaps in the replicated head together with a
        # processor whose dp_lm_head_tp is False, so that flag no longer tells.
        self.candidates_use_fp8_head = (
            self.model.fp8_head is not None
            and self.lm_head is target_model.lm_head
            and int(self.lm_head.num_embeddings) == int(self.lm_head.org_vocab_size)
        )
        if self.candidates_use_fp8_head and not self.candidate_topk.enabled:
            weight = self.model.fp8_head[0]
            row = weight.new_empty(
                (1, weight.shape[1]), dtype=self.lm_head.weight.dtype
            )
            if mv_fp8_weight_supported(row, weight):
                logger.info(
                    f"DFlash2 scores up to {MV_FP8_WEIGHT_MAX_M} draft rows "
                    "through the FP8 head copy; more rows keep the 16-bit head"
                )
            else:
                logger.info(
                    "DFlash2 keeps the 16-bit head for its candidates: no "
                    "dedicated FP8 GEMV serves the head's shape here"
                )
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

    def _compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.candidate_logits_processor is None:
            raise RuntimeError("DFlash2 must be wired to the target before drafting.")
        if self.candidate_topk.enabled:
            return self.candidate_topk(hidden_states)
        processor = self.candidate_logits_processor
        if self.candidates_use_fp8_head and mv_fp8_weight_supported(
            hidden_states, self.model.fp8_head[0]
        ):
            # --speculative-draft-model-quantization fp8_weight_only: project
            # through the draft's FP8 copy of the head rows, as the
            # vocabulary-parallel top-k does when it applies; the processor
            # then gathers, slices, scales and softcaps as for the 16-bit head.
            # Rows no dedicated FP8 GEMV serves in one launch keep the 16-bit
            # head: past one launch the FP8 projection re-reads the weight per
            # chunk and measured slower. A captured graph has fixed rows, so
            # it records one of the two.
            logits = processor._finish_logits(
                self._fp8_head_logits(hidden_states),
                self.lm_head,
                plan=None,
                lm_head_tp_row_counts=None,
                local_dp_rows=None,
                require_full_vocab=False,
            )
        else:
            # Replicated draft rows: no query shard.
            metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
            logits = processor._get_logits(
                hidden_states, self.lm_head, metadata, require_full_vocab=False
            )
        unary_logits, candidate_ids = torch.topk(
            logits, self.selector_top_k, dim=-1, sorted=False
        )
        # Match DFlash2's selector contract: unary scores are accumulated in
        # FP32 even when the vocabulary-parallel head emits BF16 logits.
        return candidate_ids, unary_logits.float()

    def _fp8_head_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's raw ``[rows, shard]`` head logits through the draft's FP8
        head copy, laid out like the 16-bit head's projection."""
        weight, scale = self.model.fp8_head
        real, width = int(weight.shape[0]), int(self.lm_head.weight.shape[0])
        if real == width:
            return mv_fp8_weight(hidden_states, weight, scale)
        # The copy holds the shard's real rows only. The 16-bit head loads its
        # padding rows as zeros, so zero logits keep its projection's layout;
        # the GEMV writes the real columns in place.
        logits = hidden_states.new_empty((hidden_states.shape[0], width))
        logits[:, real:].zero_()
        mv_fp8_weight(hidden_states, weight, scale, out=logits[:, :real])
        return logits

    @nvtx_range("dflash2_sample_block", color="purple")
    def _sample_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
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
            anchor_token_ids = (
                block_ids[:, 0].to(torch.int64).clamp(0, self.draft_vocab_size - 1)
            )
            candidate_ids, unary_logits = self._compute_candidates(
                hidden_states.reshape(-1, self.hidden_size)
            )
            candidate_ids = candidate_ids.view(batch_size, num_steps, top_k)
            unary_logits = unary_logits.view_as(candidate_ids)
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
        logits = self._pick_logits[:bs]
        out[:, 0].copy_(anchor_token_ids)
        for step in range(num_steps):
            logits.fill_(float("-inf"))
            logits.scatter_(1, ids[:, step], scores[rows, step, lanes].float())
            tokens = self.draft_sampler.propose(logits, step=step)
            out[:, step + 1].copy_(tokens)
            # Candidate ids are distinct within a step, so the token's lane is.
            lanes = (ids[:, step] == tokens.view(-1, 1)).to(torch.int32).argmax(dim=1)

    def _walk(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        out: torch.Tensor,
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
        )
