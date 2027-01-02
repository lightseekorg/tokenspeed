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

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from tokenspeed_kernel.ops.sampling import argmax as sampling_argmax
from typing_extensions import override

from tokenspeed.runtime.execution.drafter.speculative_sampling import (
    DraftProposalSampler,
)
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.execution.slot_state import (
    pack_slot_rows,
    slot_state_image_bytes,
    unpack_slot_rows,
)
from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed.runtime.execution._draft_overlap import DecodeGraphOverlap
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.cudagraph_memory import CapturedLadder
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.memory_delta import MemoryDeltaObserver
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.tree_spec import TreeSpec
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.server_args import ServerArgs
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )


# Extend-round graph series: the decode steps after step 0.
EXTEND_DECODE_SERIES = "prefill:drafter-decode"
# A split extend round's draft K/V writer, one graph over a fixed tile of rows.
EXTEND_KV_SERIES = "prefill:drafter-kv"
EXTEND_KV_TILE_ROWS = 2048
# Rounds admit a few requests each; one with more runs its decode steps eager.
EXTEND_DECODE_MAX_REQUESTS = 16


@dataclass(frozen=True)
class DrafterExtendCapture:
    """What a drafter's extend-graph capture borrows from the executor."""

    # The drafter's own extend_graph_plan for this boot.
    plan: Mapping[str, Sequence[tuple[int, int]]]
    # Per series, the plan positions this capture records (a memory probe
    # samples a few, a serving capture takes all).
    ladders: Mapping[str, CapturedLadder]
    # The capture stream the target's graphs used.
    stream: torch.cuda.Stream
    memory_saver_adapter: TorchMemorySaverAdapter
    # Eager runs before each capture.
    num_warmup: int
    # Per-row width and dtype of the target's FULL hidden capture, the rows
    # the draft's extend step reads.
    target_hidden_width: int
    target_hidden_dtype: torch.dtype
    # Lays out a dummy pure extend of (tokens, requests) in the input buffers
    # and prepares the target's and the draft's metadata for it, as a live
    # extend's metadata prep does.
    prepare_batch: Callable[[int, int], None]


class BaseDrafter:
    #: Slot-sized tensors a retraction image leaves out (``SlotStateExporter``):
    #: none by default; a drafter that keeps some names them.
    token_derived_slot_state: tuple[str, ...] = ()
    constant_slot_state: tuple[str, ...] = ()

    # Whether the draft model reuses the target's embedding and LM head
    # weights (set via set_embed_and_head right after both models load, in
    # create_model_runner, so the draft's own copies are dropped before the
    # KV-cache budget is profiled).
    shares_target_embed_head = False

    # True only when ``run`` returns after every cache-writing draft pass has
    # been enqueued on the caller's CUDA stream. CachePD uses that guarantee to
    # publish one final readiness event for the complete speculative chain.
    supports_pd_layerwise_finalization = False

    # Opt in only if run() is independent of the target's recurrent state
    # and the scratch used to publish it.
    supports_concurrent_state_commit = False

    # Whether this drafter threads a request-token-history view into every
    # draft forward. A draft model whose config requires the history must be
    # served by a drafter that declares this, or fail at startup instead of
    # forwarding without it.
    supports_request_token_history = False

    # Whether the draft model reads three-axis MRoPE positions.
    draft_uses_mrope = False

    # A completed prompt normally produces a candidate window beside the anchor.
    proposes_on_prefill = True
    # Sampled proposals must record the distribution used for each draw.
    supports_speculative_sampling = False
    supports_dp_local_graph: bool = False
    # One verify and one draft projection per graph, with separate logits processors.
    supports_block_vocab_projection = False
    # run() bounds each decode request's accepted length below by 1 itself, so
    # the executor need not (drafter_accept_lengths).
    clamps_accept_lengths: bool = False

    @property
    def reads_mean_context_len(self) -> bool:
        """Whether the drafter reads the batch's mean context length on the
        host (``InputBuffers.mean_context_len``), which the input buffers
        compute only for a drafter that does (EAGLE-Harness verify caps).
        ``ModelExecutor._check_mean_context_reader`` states where it may."""
        return False

    # Whether the recorded q is DFlash2's sparse ``RuntimeStates.future_draft_q``
    # instead of the dense ``RuntimeStates.draft_probs`` rows.
    supports_sparse_draft_q = False

    def supports_point_proposals(self) -> bool:
        """Whether the drafter can emit deterministic IDs without a dense sampler."""
        return False

    # Whether every sampled proposal comes from ``sample_draft_step`` over the
    # draft model's own head, which can then hand it this rank's vocabulary
    # shard (``keep_draft_logits_vocab_sharded``).
    drafts_from_vocab_shard = False

    def __init__(
        self,
        spec_num_tokens: int,
        spec_num_steps: int | None = None,
        draft_model_runner: ModelRunner | None = None,
        runtime_states: RuntimeStates | None = None,
        input_buffers: InputBuffers | None = None,
        attn_backend: AttentionBackend | None = None,
        token_to_kv_pool: CachePool | None = None,
        vocab_size: int | None = None,
    ):
        self.spec_num_tokens = spec_num_tokens
        self.dp_local_graph = False
        self.spec_num_steps = spec_num_steps
        self.draft_model_runner = draft_model_runner
        self.runtime_states = runtime_states
        self.input_buffers = input_buffers
        # This round's per-group scheduler tables, published by the runner's
        # metadata prep; block drafters re-run the unified refresh with them
        # inside their step loop (write locations themselves come from the
        # draft router: publish_draft_step_locations serves the step window,
        # draft_write_locations_uniform resolves side-write scratch).
        self.round_block_tables = None
        self.attn_backend = attn_backend
        self.token_to_kv_pool = token_to_kv_pool
        self.vocab_size = vocab_size
        # Dense chains bind the sampler before the first forward.
        self.draft_sampler: DraftProposalSampler | None = None
        self.decode_overlap: DecodeGraphOverlap | None = None
        self.memory_saver_adapter: TorchMemorySaverAdapter = (
            TorchMemorySaverAdapter.create(enable=False, device="cpu")
        )

    def bind_memory_saver_adapter(
        self, memory_saver_adapter: TorchMemorySaverAdapter
    ) -> None:
        """Bind the memory-saver adapter for persistent drafter buffers."""
        self.memory_saver_adapter = memory_saver_adapter

    def set_cache_pool(self, token_to_kv_pool: CachePool | None) -> None:
        """Take a replacement pool; a drafter that caches views rebuilds them."""
        self.token_to_kv_pool = token_to_kv_pool

    def warmup_extend(self, num_tokens: int) -> None:
        """Compile the draft's work for an extend of ``num_tokens`` tokens.

        The startup's dummy extends drive the target model only, so a drafter
        whose extend runs draft kernels runs them here, on every rank alike,
        inside ``kernel_warmup``. The default has none.
        """

    @property
    def warms_prompt_rounds(self) -> bool:
        """Whether the startup also drafts after dummy prompts. The decode
        warmups draft after a verify, which is enough for a drafter that runs
        the same steps after a prompt."""
        return False

    @classmethod
    def decode_projection_capacities(cls, args: ServerArgs) -> tuple[int, int] | None:
        """Return target and draft graph row capacities, zero for an unused head."""
        if (
            not cls.supports_block_vocab_projection
            or not args.mapping.lm_head.has_tp
            or args.mapping.attn.tp_size != 1
            or args.enforce_eager
            or args.enable_dp_local_cuda_graph
            or args.disaggregation_mode == "prefill"
            or args.emulate_rank_zero
            or args.batch_invariant_collectives
        ):
            return None
        from tokenspeed.runtime.execution.forward_step import (
            DecodeLadderArgs,
            get_batch_sizes_to_capture,
        )
        from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
        from tokenspeed.runtime.sampling.registry import get_sampling_backend_class

        sizes = get_batch_sizes_to_capture(
            DecodeLadderArgs(
                cudagraph_capture_sizes=args.cudagraph_capture_sizes,
                max_num_seqs=args.max_num_seqs,
                data_parallel_size=args.mapping.attn.dp_size,
                disable_cuda_graph_padding=args.disable_cuda_graph_padding,
                max_cudagraph_capture_size=args.max_cudagraph_capture_size,
            )
        )
        if not sizes:
            return None
        max_bs = sizes[-1]
        # ModelExecutor fuses target argmax after KV sizing. Only the draft
        # needs full rows for the Markov walk in this case.
        target_argmax = (
            args.grammar_backend == "none"
            and not args.full_vocab_top_k
            and not args.enable_output_logprobs
            and issubclass(get_sampling_backend_class(args), GreedySamplingBackend)
        )
        return (
            0 if target_argmax else max_bs * args.speculative_num_draft_tokens,
            max_bs * args.speculative_num_steps,
        )

    @classmethod
    def prepare_decode_projections(
        cls, target: ModelRunner, draft: ModelRunner
    ) -> None:
        """Reserve independent TP workspaces before sizing the KV cache."""
        capacities = cls.decode_projection_capacities(target.server_args)
        if capacities is None:
            return
        if target.model.logits_processor is draft.model.logits_processor:
            raise ValueError(
                "Block projection requires separate target and draft logits processors"
            )
        for runner, max_rows in zip((target, draft), capacities, strict=True):
            if max_rows == 0:
                continue
            runner.model.logits_processor.prepare_decode_projection(
                runner.model.lm_head, max_rows
            )

    def prepare_communication(self) -> None:
        """Resolve communication state on every sampling rank, after the heads
        and sampling configuration are wired and before any forward. The
        default has none."""

    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        """Take the verifier's per-request sampling pools for sampled drafting.

        Called once by ``ModelExecutor`` after construction. A no-op unless
        the executor allocated ``RuntimeStates.draft_probs``
        for a dense chain. The drafter must record the
        conditional law of each proposal in the shared pool. Chain drafters
        use ``sample_draft_step``; DSpark records its sequential Markov-head
        draws through the same sampler. Sampling needs the whole
        distribution, so the draft model's logits processor is switched off
        its fused (TP-sharded) argmax here, before the first draft forward.

        Args:
            sampling_backend: The executor's verifier, owner of the
                pool-indexed temperature / top-k / seed scalars.

        Raises:
            ValueError: The drafter cannot produce a recorded proposal.
        """
        if self.runtime_states is None or self.runtime_states.draft_probs is None:
            return
        if not self.supports_speculative_sampling:
            raise ValueError(
                "Dense rejection sampling requires a chain drafter that samples "
                f"one token per step from its own distribution; "
                f"{type(self).__name__} proposes a whole block greedily"
            )
        self.draft_sampler = sampling_backend.create_draft_sampler(
            runtime_states=self.runtime_states,
            input_buffers=self.input_buffers,
            spec_num_tokens=self.spec_num_tokens,
            vocab_map=self.draft_vocab_map(),
        )
        self.require_full_draft_logits()

    def require_full_draft_logits(self) -> None:
        """Disable a proposal head argmax shortcut before stochastic drafting."""
        self.draft_model_runner.model.logits_processor.require_full_vocab_logits()

    def keep_draft_logits_vocab_sharded(
        self,
        supports: Callable[[torch.dtype, int, int], bool],
        vocab_start: int,
    ) -> bool:
        """Leave each draft step's logits as this rank's vocabulary shard, for sampled drafting.

        ``sample_draft_step`` then samples the shard where it lies
        (``DraftProposalSampler.propose_vocab_shard``) and records q over its
        columns only. Called by the executor once, before
        ``bind_sampling_backend`` and the first draft forward, when the
        target's sampled rows stay sharded and the verifier reads q per shard.

        Args:
            supports: The verifier's ``supports_vocab_shard``.
            vocab_start: Global token id of the target head's shard column 0
                on this rank; the draft head's shard must start there too.

        Returns:
            Whether it is on: a drafter sampling every proposal through
            ``sample_draft_step`` over a head spanning the target vocabulary,
            whose shard the processor can hand over.
        """
        # First, before the draft model is read at all: a block drafter has no
        # per-step shard to keep, and a DFLASH draft has no ``lm_head`` of its
        # own to inspect (it projects through the target's).
        if not self.drafts_from_vocab_shard:
            return False
        model = self.draft_model_runner.model
        lm_head = model.lm_head
        if (
            self.draft_vocab_map() is not None
            or not isinstance(lm_head, VocabParallelEmbedding)
            or int(lm_head.shard_indices.org_vocab_start_index) != vocab_start
        ):
            return False
        self.require_full_draft_logits()
        return model.logits_processor.keep_sampled_logits_vocab_sharded(
            lm_head, supports
        )

    def draft_vocab_map(self) -> torch.Tensor | None:
        """``[V_draft]`` int64 full-vocab id per draft logit column, or None
        when the draft head spans the target vocabulary. Eagle3 hot-token
        heads override this; ``sample_draft_step`` returns ids in the draft
        vocab either way and the caller maps them."""
        return None

    def sample_draft_step(
        self,
        logits_output: LogitsProcessorOutput,
        *,
        step: int,
    ) -> torch.Tensor:
        """One draft step's proposed token ids, ``[bs]`` in the draft vocab.

        Without draft-prob sampling this is the logits processor's fused
        argmax when it ran, else the canonical argmax of the logits. With
        it, the token is sampled from ``q`` at the request's temperature
        (greedy rows keep the argmax) and ``q`` is recorded for verify. The
        row count is the logits' (the padded graph batch under replay).

        Args:
            logits_output: The step's draft forward output, one row per
                request.
            step: Draft step index (verify candidate column ``step + 1``).
        """
        sampler = self.draft_sampler
        if sampler is None:
            if (
                self.runtime_states is not None
                and self.runtime_states.draft_probs is not None
            ):
                raise RuntimeError(
                    f"{type(self).__name__} records no draft distributions: "
                    "bind_sampling_backend was not called"
                )
            if logits_output.next_token_ids is not None:
                return logits_output.next_token_ids
            return sampling_argmax(logits_output.next_token_logits)
        if logits_output.vocab_shard is not None:
            return sampler.propose_vocab_shard(logits_output.vocab_shard, step=step)
        return sampler.propose(logits_output.next_token_logits, step=step)

    def wire_target(self, target_model: torch.nn.Module) -> None:
        """Wire this drafter to the loaded target model.

        Called once by ``ModelExecutor`` right after the drafter is
        constructed. Subclasses bind execution resources such as target weights
        and output heads here. Capture configuration belongs to model setup
        before drafter construction; this method must not change it. The
        default drafter needs nothing from the target.

        Args:
            target_model: The target ``torch.nn.Module`` the drafter
                speculates for.
        """

    def prepare_target_forward(self, ctx: ForwardContext) -> None:
        """Hook before the round's target forward.

        Called by ``ModelExecutor`` with the context the target is about to
        run under. A drafter that wants work done while the target runs
        attaches it to ``ctx`` here (DFLASH attaches its capture sink,
        ``ctx.target_capture_sink``); the context is per forward, so
        nothing attached outlives the round. The default needs nothing.

        Args:
            ctx: The target forward's context.
        """

    def reset_verify_step_inputs(self, input_buffers) -> None:
        """Clear optional per-step verification flags before loading round inputs."""

    def prepare_verify_context_bounds(self, stop_criteria) -> None:
        """Record safe host context bounds when partial-feedback verify is enabled."""

    def prepare_request_state(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: Sequence[int],
        num_extends: int,
    ) -> None:
        """Prepare slot-owned draft state for this round's request admissions."""

    def profile_startup(self, executor: ModelExecutor) -> None:
        """Calibrate final decode graphs before live requests are admitted."""

    def decode_step_runner_type(self, base_cls: type) -> type:
        """Return the decode graph runner class for this drafter; base_cls by default."""
        return base_cls

    def configure_decode_graph_scope(self, *, local: bool) -> None:
        """Select local DP graph shapes only for a drafter declaring support."""
        if local and not self.supports_dp_local_graph:
            raise ValueError(
                "this drafter does not support --enable-dp-local-cuda-graph"
            )
        self.dp_local_graph = local

    def bind_target_verify_backend(
        self, backend, sampling_backend: SamplingBackend
    ) -> None:
        """Bind target attention for drafters that select packed layouts."""

    def pack_grammar_vocab_mask(self, mask, *, num_tokens):
        raise ValueError("packed verification does not support grammar")

    @property
    def requires_full_target_logits(self) -> bool:
        return False

    @property
    def select_layout_before_metadata(self) -> bool:
        return False

    def decode_verify_layout(self, *, batch_size: int, query_capacity: int):
        """Borrow selected CSR storage for host metadata refresh, or native None."""
        return None

    def decode_graph_query_capacities(self, bs: int) -> tuple[int, ...]:
        """Physical target row capacities for one request-capacity bucket."""
        return (bs * self.spec_num_tokens,)

    def decode_graph_query_variant_supported(self, variant: str) -> bool:
        """Whether reduced query capacities support this sampler replay variant."""
        return True

    def overlap_decode_graph_token_layout(
        self, ctx: ForwardContext, *, actual_bs: int, padded_bs: int
    ) -> AbstractContextManager:
        """Optionally overlap CPU capacity selection with input staging."""
        return nullcontext(None)

    def prepare_decode_graph_token_layout(
        self, ctx: ForwardContext, *, actual_bs: int, padded_bs: int
    ) -> int:
        """Retain the native fixed-width layout unless the drafter packs queries."""
        return padded_bs * self.spec_num_tokens

    def prepare_decode_graph_token_capture_layout(
        self, *, bs: int, query_tokens: int
    ) -> None:
        """Validate the native target extent before graph warmup/capture."""
        if query_tokens != bs * self.spec_num_tokens:
            raise ValueError("native verification requires the full query capacity")

    def set_decode_graph_query_extent(self, num_tokens: int | None) -> None:
        """Select physical target extent for capture; None restores eager policy."""

    publishes_verify_rows_in_graph = False

    def mark_packed_verify_rows(self, mask: torch.Tensor, *, bs: int) -> None:
        """Mark live target rows for ``bs`` requests in the packed graph."""
        raise ValueError(f"{type(self).__name__} does not support packed verification")

    def target_forward_context(self, ctx: ForwardContext) -> AbstractContextManager:
        """Lend temporary input storage; restore it before sampling and commit.

        Packed target output geometry remains on ``ctx`` for the sampler.
        ``verify_candidates_for_context`` supplies the original fixed-width inputs.
        """
        return nullcontext()

    def target_forward_outputs(
        self, ctx: ForwardContext, logits_output: LogitsProcessorOutput
    ) -> LogitsProcessorOutput:
        """The target forward's outputs as sampling reads them, after
        ``target_forward_context`` restored ``ctx``. Default: unchanged."""
        return logits_output

    def verify_candidates_for_context(self, ctx: ForwardContext) -> torch.Tensor:
        """Read candidates belonging to this capture; legacy drafters use their hook."""
        return self.verify_candidates()

    def verify_candidates(self) -> torch.Tensor:
        """Return the live ``[num_decodes, spec_num_tokens]`` packed-verify inputs.

        A drafter that packs target queries must retain the original fixed-width
        candidate window for sampling, independently of the target output rows.
        The default drafter does not support packed verification.
        """
        raise ValueError(f"{type(self).__name__} does not support packed verification")

    def on_target_weights_updated(self) -> None:
        """Refresh draft-side state derived from shared target weights.

        Called after an in-place target weight update completes and before the
        device thread accepts another forward. Most drafters do not cache
        derived target weights and therefore need no action.
        """

    def idle_forward_global_num_tokens(
        self,
        global_num_tokens: list[int],
        global_bs: list[int],
        *,
        global_num_decodes: list[int],
    ) -> list[list[int]]:
        """The IDLE draft forwards an idle attention-DP rank runs per round,
        as the per-rank token counts each one reports: entry ``i`` sizes the
        forward with ``spec_step_idx=i``, and the list length is the number
        of draft forwards the active ranks run.

        The idle rank runs no rows of its own; it mirrors the collective
        sizing of the ranks that do, so the list follows the drafter's step
        loop. The default is the Eagle chain: step 0 runs the target's rows
        (its verify window per decode request), steps 1+ one row per request
        (``global_bs``). Drafters with another loop override this — block
        drafters run one forward, multi-depth MTP the target's rows at every
        depth.

        Args:
            global_num_tokens: The round's per-rank target token counts.
            global_bs: The round's per-rank total request counts.
            global_num_decodes: The round's per-rank decode request counts.

        Returns:
            One ``global_num_tokens`` per IDLE draft forward, in step order.
        """
        steps = int(self.spec_num_steps or 0)
        if steps == 0:
            return []
        return [global_num_tokens] + [global_bs] * (steps - 1)

    @property
    def captures_prefill_graph(self) -> bool:
        """Whether ``capture_prefill_graph`` records one, for the projection."""
        return False

    def release_prefill_graph(self) -> None:
        """Drop a captured draft prefill graph. Drafters without one need no action."""

    def capture_prefill_graph(
        self, stream: torch.cuda.Stream, observer: AbstractContextManager[None]
    ) -> None:
        """Capture draft prefill work after target capture, when prefill graphs
        are enabled. Drafters without a separate prefill graph need no action.
        """

    def extend_graph_plan(
        self, token_buckets: Sequence[int]
    ) -> dict[str, list[tuple[int, int]]]:
        """Each entry ``capture_extend_graphs`` can measure, per projection series.

        The one channel between that capture and the CUDA-graph memory
        projection, which prices exactly these entries: a series lists its
        entries widest first as ``(width, requests)``.

        Args:
            token_buckets: The target's prefill token buckets.

        Returns:
            Series name -> entries; empty for a drafter without extend graphs
            or in a configuration they cannot bake.
        """
        del token_buckets
        return {}

    def release_extend_graphs(self) -> None:
        """Drop captured extend graphs. Drafters without them need no action."""

    def capture_extend_graphs(
        self, capture: DrafterExtendCapture, *, observer: MemoryDeltaObserver
    ) -> None:
        """Capture the drafter's work inside an extend forward as graphs, after
        the target's prefill graphs: the entries of ``capture.plan`` at
        ``capture.ladders``' sampled positions, each measured by ``observer``
        under its series. Drafters without extend graphs need no action."""

    def bind_tree(self, tree_spec: TreeSpec) -> None:
        """Draft trees (--speculative-eagle-topk > 1); only EAGLE-style drafters expand lanes."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot draft trees (--speculative-eagle-topk > 1); "
            "tree drafting needs an EAGLE-style drafter (EAGLE3, or MTP served by Eagle)"
        )

    # ------------------------------------------------------------------
    # Slot-state image (SlotStateExporter)
    # ------------------------------------------------------------------

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        """The drafter-owned per-slot rows a retraction snapshot images.

        Cross-round state keyed by ``req_pool_index`` that a forward alone
        regenerates -- a stash of target hiddens, a request-persistent
        context window, a write frontier -- belongs here, in a fixed order.
        A drafter whose state lives entirely in cache groups or batch rows
        keeps the empty default. Draft KV pages are cache groups and travel
        with the pages, not here.
        """
        del slot
        return []

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(
        self, slot: int, out: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        # The default exporter copies slot rows without a prepared marker.
        del admission_id
        pack_slot_rows(self.slot_state_rows(slot), out, stream)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        del admission_id
        unpack_slot_rows(self.slot_state_rows(slot), src, stream)

    def on_slots_reset(self, slots: Sequence[int] | None) -> None:
        """Called on the forward thread when ``ModelExecutor`` (re)starts
        request slots' histories: a forward's extends (``execute_forward_op``,
        before its own round), a PD decode landing with or without remote
        candidates (``reset_remote_prefill_cache_lengths``), or every slot
        (None, ``forget_served_inputs``) before a recapture. Most drafters
        need no action."""
        del slots

    @abstractmethod
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def rewrite_verify_outputs(
        self,
        ctx: ForwardContext,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> None:
        """Rewrite the verify's outputs in place before anything reads them."""

    def prepare_round_sampling(
        self, sampling_params_list: list[SamplingParams]
    ) -> None:
        """Take the forward's sampling parameters before it runs (host-side).
        Default: ignored."""

    def replay_decode_graph(
        self, graph: torch.cuda.CUDAGraph, *, bs: int, graph_bs: int
    ) -> None:
        """Replay the target's decode graph for ``bs`` live requests padded to
        ``graph_bs``, the forward's stream ordered after it; a drafter may
        start its round behind it on another stream. Default: replays it on
        the current stream."""
        del graph_bs
        if self.decode_overlap is None:
            graph.replay()
        else:
            self.decode_overlap.replay(graph, live_rows=bs)

    def observe_round_outcomes(
        self,
        ctx: ForwardContext,
        *,
        output_lengths: torch.Tensor,
        request_ends: torch.Tensor,
    ) -> None:
        """Observe final device outputs on the execution stream before host copies."""

    def finish_round(self, ctx: ForwardContext, graph_bs: int | None) -> None:
        """Draft after the forward at its decode graph's padded batch (None: eager)."""

    def finish_idle_forward(self, ctx: ForwardContext) -> None:
        """Participate in draft collectives after an eager idle model forward."""

    def complete_round(self) -> None:
        """Finish a round left pending after replay or ``finish_round``."""
        if self.decode_overlap is not None:
            self.decode_overlap.settle()

    def capture_round_graphs(
        self, graph_bs: int, *, stream: torch.cuda.Stream, pool: tuple[int, int]
    ) -> None:
        """Capture ``finish_round``'s graphs at a decode graph's padded batch."""

    def release_round_graphs(self) -> None:
        """Drop the graphs ``capture_round_graphs`` recorded (they name the cache pool)."""

    @abstractmethod
    def draft(self, *args, **kwargs) -> torch.Tensor | None:
        raise NotImplementedError


DsaTopKState = tuple[Any | None, Any | None]


@dataclass
class HiddenDraftInput:
    """The target round a hidden-state drafter drafts from."""

    input_num_tokens: int
    num_extends: int
    forward_mode: ForwardMode
    base_model_output: torch.Tensor  # [bs] (extend) / [bs * k] (decode verify outputs)
    accept_lengths: torch.Tensor  # [bs]
    # The target's full hidden rows: the whole span, or this rank's shard of it.
    base_out_hidden_states: torch.Tensor
    global_num_tokens: list[int] | None = None
    global_bs: list[int] | None = None
    all_decode_or_idle: bool = False
    # The target's DSA top-k selection, for a draft head that shares it.
    dsa_topk: DsaTopKState = (None, None)
    # The target forward's query shard, which the draft's extend rows follow.
    query_shard: QueryShardPlan | None = None


class HiddenStateDrafter(BaseDrafter):
    """A drafter that drafts from the target round's accepted tokens and hidden
    states, with the target's embedding and LM head."""

    shares_target_embed_head = True
    supports_pd_layerwise_finalization = True
    supports_speculative_sampling = True
    drafts_from_vocab_shard = True
    # All ones: the draft top-k of ``--speculative-greedy-drafts``.
    constant_slot_state = ("draft_sampler._draft_top_k",)

    def supports_point_proposals(self) -> bool:
        return True

    @override
    def on_target_weights_updated(self) -> None:
        """Re-quantize the draft's FP8 copy of the shared head
        (``--speculative-draft-lm-head-quantization``) in place."""
        super().on_target_weights_updated()
        lm_head = self.draft_model_runner.model.lm_head
        if isinstance(lm_head, Fp8WeightOnlyLMHead):
            lm_head.requantize()

    def __init__(
        self,
        spec_num_tokens: int,
        spec_num_steps: int,
        draft_model_runner: ModelRunner,
        attn_backend: AttentionBackend | None = None,
        token_to_kv_pool: CachePool | None = None,
        runtime_states: RuntimeStates | None = None,
        input_buffers: InputBuffers | None = None,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__(
            spec_num_tokens,
            spec_num_steps,
            draft_model_runner,
            runtime_states=runtime_states,
            input_buffers=input_buffers,
            attn_backend=attn_backend,
            token_to_kv_pool=token_to_kv_pool,
            vocab_size=vocab_size,
        )
        self.device = draft_model_runner.device
        # Drafter-owned seq_lens the draft metadata aliases; draft steps advance it.
        self.draft_seq_lens_buf = torch.zeros_like(self.input_buffers.seq_lens_buf)
        # gather_ids = these offsets + accept_lengths: each request's last accepted row.
        self.padded_gather_ids_offsets_buf = (
            torch.arange(
                self.input_buffers.max_bs, dtype=torch.int64, device=self.device
            )
            * spec_num_tokens
            - 1
        )

    def _target_dsa_topk(self, base_ctx: ForwardContext) -> DsaTopKState:
        """The target's DSA top-k selection the draft shares; none by default."""
        return (None, None)

    @override
    @nvtx_range("drafter", color="purple")
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.draft_sampler is not None:
            self.draft_sampler.prepare_round(
                accept_lengths, num_extends=base_ctx.num_extends
            )
        draft_input = HiddenDraftInput(
            input_num_tokens=base_ctx.input_num_tokens,
            num_extends=base_ctx.num_extends,
            forward_mode=base_ctx.forward_mode,
            base_model_output=output_tokens,
            accept_lengths=accept_lengths,
            base_out_hidden_states=logits_output.hidden_states,
            global_num_tokens=base_ctx.global_num_tokens,
            global_bs=base_ctx.global_bs,
            all_decode_or_idle=base_ctx.all_decode_or_idle,
            dsa_topk=self._target_dsa_topk(base_ctx),
            query_shard=base_ctx.query_shard,
        )
        return self.draft(draft_input)
