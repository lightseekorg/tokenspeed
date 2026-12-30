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
candidate per step. Greedy requests take the best edge. An exact tie goes to
the lowest lane in the sparse walk, and to the lowest token id on the greedy
backend and on dense rows. A stochastic row draws from the conditional softmax
over those edges. Triton can verify the sparse walk directly. The greedy
backend needs only the walk's token ids. Dense verifiers use the shared
proposal sampler with -inf outside the candidate set, recording a full row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.gemm import (
    MV_FP8_WEIGHT_MAX_M,
    mv_fp8_weight,
    mv_fp8_weight_supported,
)
from tokenspeed_kernel.ops.sampling import (
    vocab_shard_topk,
    vocab_shard_topk_supports,
    vocab_topk_merge,
    vocab_topk_merge_supports,
)
from tokenspeed_kernel.ops.sampling.triton import (
    CanonicalSparseWalkWorkspace,
    canonical_sparse_walk_workspace,
    dflash2_sample_path,
    dflash2_sample_path_canonical,
    dflash2_sample_step,
)
from typing_extensions import override

from tokenspeed.runtime.distributed.comm_manager import dp_group_row_counts
from tokenspeed.runtime.distributed.comm_ops import (
    all_to_all_single,
    token_all_gather_rows,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.drafter.speculative_sampling import (
    fill_proposal_round_offsets,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_topk import (
    _MAX_EXACT_ID,
    VocabParallelTopK,
)
from tokenspeed.runtime.models.muse_spark_dflash2_monokernel import takes_head
from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools
from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend

logger = get_colorful_logger(__name__)


class _Fp8ShardHeadMethod:
    """Project hidden rows through a draft's FP8 head shard for ``LogitsProcessor``."""

    def apply(
        self,
        layer: _Fp8ShardHeadView,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flat_x = x.reshape(-1, x.shape[-1])
        weight, scale = layer.fp8_head
        rows, real = flat_x.shape[0], int(weight.shape[0])
        cols = int(layer.num_embeddings_per_partition)
        # The copy holds the shard's real rows only: the GEMV writes their
        # columns in place, and the padding columns are zero.
        out = flat_x.new_empty((rows, cols))
        out[:, real:].zero_()
        if rows > 0 and real > 0:
            mv_fp8_weight(flat_x, weight, scale, out=out[:, :real])
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], cols)


class _Fp8ShardHeadView:
    """Read-only head adapter exposing ``model.fp8_head`` to ``LogitsProcessor``."""

    def __init__(
        self,
        head,
        fp8_head: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        self.fp8_head = fp8_head
        self.weight = fp8_head[0]
        self.quant_method = _Fp8ShardHeadMethod()
        self.shard_indices = head.shard_indices
        self.num_embeddings_per_partition = head.num_embeddings_per_partition
        self.org_vocab_size = head.org_vocab_size
        self.num_added_embeddings = head.num_added_embeddings


class DFlash2(DFlash):
    """DFlash block runtime with the DFlash2 top-k transition selector."""

    #: Built in wire_target from the wired head's shard geometry.
    candidate_topk: VocabParallelTopK | None = None
    _shares_dp_head: bool = False
    _use_dp_shared_topk: bool = False
    _canonical_sparse_q: bool = False
    _round_offsets: torch.Tensor | None = None
    _canonical_workspace: CanonicalSparseWalkWorkspace | None = None
    # The walk samples each step from the selector's q and records it.
    supports_speculative_sampling = True

    supports_sparse_draft_q = True
    # Recomputed from each live batch before the walk, including after a restore.
    token_derived_slot_state = ("_walk_positions",)
    # The selector always uses the full support of its candidate set.
    constant_slot_state = ("_walk_pools.top_p",)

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
        # Whether the candidates the vocabulary-parallel top-k does not score
        # project through the draft's FP8 head copy; set by wire_target.
        self.candidates_use_fp8_head = False

        self._walk_pools: SpeculativeSamplingPools | None = None
        self._walk_positions: torch.Tensor | None = None
        self._draft_q: DraftTreeQ | None = None
        # The point-proposal walk's row indices, all 0: every batch row reads
        # the one greedy pool row and names the one placeholder table row.
        self._point_rows: torch.Tensor | None = None
        # Each dense draw's logits over the whole vocabulary, -inf off the
        # step's candidates. Dense verifiers get this scratch at binding.
        self._pick_logits: torch.Tensor | None = None
        # Canonical sparse-q scratch, allocated when paired with FlashInfer.
        self._canonical_sparse_q = False
        self._round_offsets: torch.Tensor | None = None
        self._canonical_workspace: CanonicalSparseWalkWorkspace | None = None

    @override
    def supports_point_proposals(self) -> bool:
        # The best-edge walk is deterministic, so its token ids are the whole
        # proposal. Adaptive verify reads each proposal's probability row.
        return not self._adaptive_enabled

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        """Arm the sampled walk for rejection sampling.

        The executor allocates dense rows for verifiers that require them. With
        point proposals the walk takes the best edges and publishes ids only.
        Otherwise the selector records its K conditional probabilities and
        global token IDs per step in the request slot.

        Args:
            sampling_backend: The executor's verifier, owner of the
                pool-indexed sampling scalars.

        Raises:
            ValueError: The dense q would hold this rank's vocabulary columns
                instead of whole rows, or rows too narrow for the draft's
                candidates.
        """
        super().bind_sampling_backend(sampling_backend)
        self._walk_positions = None
        self._point_rows = None
        self._canonical_sparse_q = False
        self._round_offsets = None
        self._canonical_workspace = None
        if self.runtime_states.point_proposals:
            self._bind_point_walk()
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
        if not 0 < self.selector_top_k <= self.runtime_states.vocab_size:
            raise ValueError("DFlash2 selector width must fit the target vocabulary")
        self._canonical_sparse_q = sampling_backend.uses_canonical_sparse_draft_q()
        if self._canonical_sparse_q:
            if self.draft_vocab_size > self.runtime_states.vocab_size:
                raise ValueError(
                    f"DFlash2 canonical sparse sampling requires draft_vocab_size "
                    f"({self.draft_vocab_size}) <= target vocab_size "
                    f"({self.runtime_states.vocab_size})"
                )
            max_bs = self.input_buffers.max_bs
            max_rows = max_bs * max(self.spec_num_tokens - 1, 1)
            self._canonical_workspace = canonical_sparse_walk_workspace(
                max_rows, self.selector_top_k, self.device
            )
            if sampling_backend.config.sampling_stream == "per-request":
                self._round_offsets = torch.zeros(
                    max_bs, dtype=torch.int64, device=self.device
                )
        elif sampling_backend.config.sampling_stream == "per-request":
            self._walk_positions = torch.zeros_like(
                self.runtime_states.valid_cache_lengths
            )
        pools = sampling_backend.speculative_sampling_pools()
        # Only the target is nucleus-filtered. Passing its top-p here would
        # make the selector take the best lane on top-p-only requests.
        self._walk_pools = SpeculativeSamplingPools(
            temperature=pools.temperature,
            top_k=pools.top_k,
            top_p=torch.ones_like(pools.top_p),
            seed=pools.seed,
        )
        self.runtime_states.init_draft_tree_q(
            num_nodes=self.spec_num_tokens,
            num_slots=self.spec_num_tokens - 1,
            num_candidates=self.selector_top_k,
        )
        self._draft_q = self.runtime_states.future_draft_q
        self.runtime_states.init_draft_sample_ids(self.spec_num_tokens)

    def _bind_point_walk(self) -> None:
        """Best-edge walk for the greedy backend, whose q nothing reads.

        The walk kernel takes chain tables but neither reads nor writes them
        here, so one placeholder row satisfies its shape checks.
        ``publish_draft_window`` records the drawn ids.
        """
        self._walk_pools = SpeculativeSamplingPools(
            temperature=torch.ones(1, dtype=torch.float32, device=self.device),
            top_k=torch.ones(1, dtype=torch.int32, device=self.device),
            top_p=torch.ones(1, dtype=torch.float32, device=self.device),
            seed=torch.zeros(1, dtype=torch.int64, device=self.device),
        )
        self._draft_q = DraftTreeQ.zeros(
            1,
            self.spec_num_tokens - 1,
            self.selector_top_k,
            self.spec_num_tokens,
            self.device,
        )
        self._point_rows = torch.zeros(
            self.input_buffers.max_bs, dtype=torch.int64, device=self.device
        )

    @override
    def _prepare_proposal_sampling(
        self, accept_lengths: torch.Tensor, *, num_extends: int
    ) -> None:
        round_offsets = self._round_offsets
        if round_offsets is not None:
            fill_proposal_round_offsets(
                round_offsets,
                accept_lengths,
                num_extends=num_extends,
                seq_lens_buf=self.input_buffers.seq_lens_buf,
                req_pool_indices_buf=self.input_buffers.req_pool_indices_buf,
                valid_cache_lengths=self.runtime_states.valid_cache_lengths,
                spec_num_tokens=self.spec_num_tokens,
            )
            return
        positions = self._walk_positions
        if positions is None:
            super()._prepare_proposal_sampling(accept_lengths, num_extends=num_extends)
            return
        # The walk reads positions by request slot. Stage the committed frontier
        # before replay without changing the cache lengths used by attention.
        bs = accept_lengths.numel()
        buffers = self.input_buffers
        write = buffers.state_write_req_pool_indices_buf[:bs]
        if num_extends:
            positions.index_copy_(
                0, write[:num_extends], buffers.seq_lens_buf[:num_extends]
            )
        if num_extends < bs:
            slots = buffers.req_pool_indices_buf[num_extends:bs]
            frontier = self.runtime_states.valid_cache_lengths.index_select(0, slots)
            frontier.add_(accept_lengths[num_extends:])
            positions.index_copy_(0, write[num_extends:], frontier)

    @override
    def _configure_target_head(self) -> None:
        """Share a cross-DP target head unless monokernels need a local replica."""
        if self.model.monokernel_state is not None:
            self._shares_dp_head = False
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
        # The FP8 copy holds the target head shard's real rows. It stands in
        # for that head only: a whole-vocabulary head replicated under
        # attention DP or a head with added-token rows keeps the 16-bit
        # projection, as the vocabulary-parallel top-k does. The head identity
        # tells the replicated head: _replicate_head_over_attention_dp, inside
        # super().wire_target(), swaps it in together with a processor whose
        # dp_lm_head_tp is False, so that flag does not. A head shared across
        # attention DP scores in _dp_shared_candidates instead.
        self.candidates_use_fp8_head = (
            self.model.fp8_head is not None
            and not self._shares_dp_head
            and self.lm_head is target_model.lm_head
            and int(self.lm_head.num_embeddings) == int(self.lm_head.org_vocab_size)
        )
        if self.candidates_use_fp8_head and not self.candidate_topk.enabled:
            logger.info(
                f"DFlash2 scores up to {MV_FP8_WEIGHT_MAX_M} draft rows through "
                "the FP8 head copy; more rows keep the 16-bit head"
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
        fp8_head = self.model.fp8_head
        head = (
            self.lm_head
            if fp8_head is None
            else _Fp8ShardHeadView(self.lm_head, fp8_head)
        )
        logits = processor._get_logits(
            flat_hidden,
            head,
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
        head = self.lm_head
        if self.candidates_use_fp8_head and mv_fp8_weight_supported(
            hidden_states, self.model.fp8_head[0]
        ):
            # --speculative-draft-model-quantization fp8_weight_only: project
            # through the draft's FP8 copy of the head rows, as the
            # vocabulary-parallel top-k does when it applies. Rows no dedicated
            # FP8 GEMV serves in one launch keep the 16-bit head: past one
            # launch the FP8 projection re-reads the weight per chunk and
            # measured slower. A captured graph has fixed rows, so it records
            # one of the two.
            head = _Fp8ShardHeadView(head, self.model.fp8_head)
        # Replicated draft rows: no query shard.
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
        logits = self.candidate_logits_processor._get_logits(
            hidden_states, head, metadata, require_full_vocab=False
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
            self._walk(candidate_ids, scores, anchor_token_ids, next_tokens, step=None)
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
            if self._point_rows is not None:
                # A point step stores -1 for a non-finite score row. Keep it
                # in out so the round is rejected, but return an ID the head
                # can look up, as load_round_inputs does.
                return out[:, step + 1].clamp_min(0)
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
        step: int | None,
    ) -> None:
        """Sample conditional edges and publish probabilities at the write slots.

        With point proposals every row takes its best edges, exact ties going to
        the lowest token id as in the dense walk, and only ``out`` is published
        (``publish_draft_window`` also records its ids). A step without finite
        scores stores id -1. Only a PD handoff or restore checks the recorded
        ids, and there it fails the request, as an invalid probability row does.
        A local round does not check them: ``load_round_inputs`` clamps the id
        to token 0 and the target verifies that token like any other proposal.
        """
        bs = candidate_ids.shape[0]
        tables, pools = self._draft_q, self._walk_pools
        if tables is None or pools is None:
            raise RuntimeError("The DFlash2 selector requires bound proposal tables")
        point_rows = self._point_rows
        if point_rows is not None:
            pool_indices = table_rows = point_rows[:bs]
        else:
            pool_indices = self.input_buffers.req_pool_indices_buf[:bs]
            table_rows = self.input_buffers.state_write_req_pool_indices_buf[:bs]
        if point_rows is None and self._canonical_sparse_q:
            assert self._canonical_workspace is not None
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
                self._canonical_workspace,
                draft_vocab_size=self.draft_vocab_size,
                step=step,
            )
            if step is None or step == self.spec_num_tokens - 2:
                self.runtime_states.record_draft_samples(table_rows, out[:, 1:], step=0)
            return
        # The batch stream retains its pre-round position. Per-request draws
        # use the same frontier as DraftProposalSampler.prepare_round.
        walk_args = (
            candidate_ids,
            scores,
            anchor_token_ids,
            pool_indices,
            pools.temperature,
            pools.top_k,
            pools.top_p,
            pools.seed,
            (
                self.runtime_states.valid_cache_lengths
                if self._walk_positions is None
                else self._walk_positions
            ),
            self.spec_num_tokens,
            self.draft_vocab_size,
            out,
            table_rows,
            tables.q,
            tables.q_ids,
            tables.pos,
            tables.slot,
        )
        if step is None:
            dflash2_sample_path(*walk_args, point_ids=point_rows is not None)
        else:
            dflash2_sample_step(*walk_args, step=step, point_ids=point_rows is not None)
        if point_rows is not None:
            return
        if step is not None and step != self.spec_num_tokens - 2:
            return
        # A greedy selector reports -1 slots but does write one-hot q.
        # Preserve -1 for stochastic rows with non-finite proposal scores.
        steps = torch.arange(
            self.spec_num_tokens - 1, device=out.device, dtype=torch.int32
        )
        greedy = pools.top_k.index_select(0, pool_indices) == 1
        tables.slot[table_rows, 1:] = torch.where(
            greedy[:, None], steps, tables.slot[table_rows, 1:]
        )
        self.runtime_states.record_draft_samples(table_rows, out[:, 1:], step=0)
