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

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.kvcache.triton import (
    LatentPlanes,
    check_mla_latent_geometry,
    mla_latent_norm_rope_scatter,
)
from typing_extensions import override

from tokenspeed.runtime.distributed.comm_manager import dp_group_row_counts
from tokenspeed.runtime.distributed.comm_ops import all_gather
from tokenspeed.runtime.execution.adaptive_verify_layout import accepted_verify_rows
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    HandoffSlot,
    active_forward,
)
from tokenspeed.runtime.execution.cache_loc_kernel import (
    dflash_prepare_decode,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter._dflash_fused_kv import (
    _fused_norm_rope_stacked_scatter,
    _get_kv_buffer_ptrs,
    forget_kv_buffer_ptrs,
)
from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    AdaptiveVerifyController,
)
from tokenspeed.runtime.execution.drafter.ascend_dflash_verify import (
    DefaultDFlashVerifyProvider,
    DFlashAdaptiveVerify,
    is_ascend_verify_native_only,
    should_collect_ascend_draft_confidence,
)
from tokenspeed.runtime.execution.drafter.base import (
    EXTEND_DECODE_MAX_REQUESTS,
    EXTEND_DECODE_SERIES,
    BaseDrafter,
    DrafterExtendCapture,
    VerifyObservation,
)
from tokenspeed.runtime.execution.drafter.dflash_controller import (
    AdaptiveVerifyController as AscendVerifyController,
)
from tokenspeed.runtime.execution.drafter.dflash_verify import (
    DFlashVerifyState,
    dense_draft_confidence,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention.packed_verify import (
    packed_verify_layer_supported,
)
from tokenspeed.runtime.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.model_loader.weight_utils import bind_or_copy
from tokenspeed.runtime.sampling.packed_verify import packed_sampling_supported
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.common import maybe_inference_mode
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import (
    dflash_batch_invariant,
    envs,
    global_server_args_dict,
)
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.spec_block_geometry import (
    read_checkpoint_block_size,
    validate_block_widths,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.memory_delta import MemoryDeltaObserver
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

from tokenspeed_kernel.ops.dflash import ascend as _npu_dflash_ops

logger = get_colorful_logger(__name__)


@dataclass(frozen=True)
class _BlockGraph:
    """A prefill round's captured block draft and the context it replays under."""

    capture: BreakableCapture
    # The block forward's own context, which its attention breaks read.
    ctx: ForwardContext


@dataclass(frozen=True)
class _VerifyInputCapture:
    candidate_ids: torch.Tensor
    frontier: torch.Tensor
    seq_lens: torch.Tensor
    slot_id: torch.Tensor
    slot_generation: torch.Tensor
    forced_single: torch.Tensor | None


def _resolve_block_geometry(
    cfg, spec_num_tokens: int, spec_algorithm: str
) -> tuple[int, int]:
    """Resolve (verify_width, draft_block_size) for a block drafter.

    Args:
        cfg: The draft model's config.
        spec_num_tokens: The verify width, one anchor row plus one row per
            drafted token, so ``draft_block_size = spec_num_tokens - 1``.
        spec_algorithm: ``"DFLASH"`` or ``"DSPARK"``; selects which
            ``block_size`` convention the checkpoint is held to.

    Returns:
        ``(verify_width, draft_block_size)``.

    Raises:
        ValueError: The verify width leaves no room for a draft, or a DSpark
            one drafts more than the checkpoint's block.
    """
    verify_width = int(spec_num_tokens)
    if verify_width < 2:
        raise ValueError(
            "Block drafting requires speculative_num_draft_tokens >= 2 "
            f"(one anchor plus at least one draft); got {verify_width}."
        )
    draft_block_size = verify_width - 1

    ckpt_block_size = read_checkpoint_block_size(cfg)
    if ckpt_block_size is not None:
        validate_block_widths(
            spec_algorithm,
            ckpt_block_size,
            draft_block_size,
            verify_width,
            allow_shorter=True,
        )
    return verify_width, draft_block_size


def _resolve_draft_query_width(verify_width: int, sample_from_anchor: bool) -> int:
    """Resolve rows consumed by one native draft forward."""
    return verify_width - 1 if sample_from_anchor else verify_width


# A short context projection that warmup_extend also compiles: the column
# all-gather picks its subgroup layout by the rank-local payload size, so a
# short chunk (here one 8-row draft block's verify rows) takes another
# layout than a long extend's.
_SHORT_CONTEXT_PROJECTION_ROWS = 8

# Dtypes a replicated draft head can carry over from the target's shards.
# A whitelist, not a blacklist: the draft matmuls the gathered rows directly,
# so a dtype belongs here only once its raw bytes ARE the vocabulary's values.
# That excludes packed and scaled weights (fp8, int4/int8 quantized), whose
# rows need their scales applied first. Adding a dtype means verifying that
# much, not just that the cast succeeds.
_REPLICABLE_HEAD_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32})


def _gqa_fused_kv_rows(layers) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Each GQA draft layer's K|V projection rows and k_norm weight."""
    attns = [layer.self_attn for layer in layers]
    return (
        [
            # Non-DFlashAttention layers (e.g. lightweight test stubs in
            # test_dflash2._GqaAttention) do not define kv_proj_weight().
            (
                attn.kv_proj_weight()
                if hasattr(attn, "kv_proj_weight")
                else attn.qkv_proj.weight[attn.q_size : attn.q_size + 2 * attn.kv_size]
            )
            for attn in attns
        ],
        [attn.k_norm.weight for attn in attns],
    )


def _mla_fused_kv_rows(
    layers, kv_width: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Each MLA draft layer's latent KV down-projection rows and
    kv_a_layernorm weight."""
    attns = [layer.self_attn for layer in layers]
    return (
        [
            attn.fused_qkv_a_proj_with_mqa.weight[
                int(attn.q_lora_rank) : int(attn.q_lora_rank) + kv_width
            ]
            for attn in attns
        ],
        [attn.kv_a_layernorm.weight for attn in attns],
    )


class DFlash(BaseDrafter):
    """DFlash block drafter backed by a native TokenSpeed draft model."""

    supports_pd_layerwise_finalization = True
    uses_shared_context_projection = True
    sample_from_anchor = False
    publishes_verify_rows_in_graph = True
    spec_algorithm = "DFLASH"
    supports_speculative_sampling = True
    _adaptive_verify: AdaptiveVerifyController | AscendVerifyController | None = None
    _adaptive_npu: DFlashAdaptiveVerify | None = None
    _adaptive_layout = None
    _adaptive_target_backend = None
    _adaptive_sampling_supported = True
    _adaptive_supports_filters = False
    _adaptive_sampler = None
    _adaptive_state: DFlashVerifyState | None = None
    _adaptive_query_extent: int | None = None
    _adaptive_enabled = False
    _native_bs1 = False
    _adaptive_partial_feedback = False
    _raw_verify_accept_len: torch.Tensor | None = None
    _confidence_recorder = None
    _next_draft_confidence: torch.Tensor | None = None
    _pending_confidence_out: torch.Tensor | None = None
    _point_confidence_scratch: torch.Tensor | None = None
    _observed_confidence: torch.Tensor | None = None
    _verify_inputs: _VerifyInputCapture | None = None
    _verify_request_ids: tuple[int, ...] = ()
    _verify_slot_owners: dict[int, tuple[int, int]] | None = None
    _verify_dump_dir: str | None = None
    _verify_checkpoint_path: str | None = None
    _verify_external_request_ids: tuple[str, ...] = ()
    _verify_temperatures: tuple[float | None, ...] = ()
    _verify_seeds: tuple[int | None, ...] = ()
    _verify_prompt_sha256: tuple[str | None, ...] = ()
    _verify_prompts: dict[tuple[int, int], list[int] | str] | None = None

    def __init__(
        self,
        spec_num_tokens: int,
        spec_num_steps: int,
        draft_model_runner: ModelRunner | None = None,
        attn_backend=None,
        token_to_kv_pool=None,
        runtime_states: RuntimeStates | None = None,
        input_buffers: InputBuffers | None = None,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__(
            spec_num_tokens=spec_num_tokens,
            spec_num_steps=spec_num_steps,
            draft_model_runner=draft_model_runner,
            runtime_states=runtime_states,
            input_buffers=input_buffers,
            attn_backend=attn_backend,
            token_to_kv_pool=token_to_kv_pool,
            vocab_size=vocab_size,
        )
        if draft_model_runner is None:
            raise ValueError("Native DFLASH requires a draft model runner.")
        server_args = draft_model_runner.server_args
        if not server_args.speculative_draft_model_path:
            raise ValueError("DFLASH requires --speculative-draft-model-path.")

        self._adaptive_verify: (
            AdaptiveVerifyController | AscendVerifyController | None
        ) = None
        self._adaptive_npu: DFlashAdaptiveVerify | None = None
        self._adaptive_layout = None
        self._adaptive_target_backend = None
        self._adaptive_sampling_supported = True
        self._adaptive_supports_filters = False
        self._adaptive_sampler = None
        self._adaptive_state: DFlashVerifyState | None = None
        self._adaptive_query_extent: int | None = None
        self._adaptive_enabled = server_args.enable_adaptive_verify
        self.device = torch.device(draft_model_runner.device)
        self._native_bs1 = (
            self._adaptive_enabled
            and self.device.type == "npu"
            and spec_num_tokens == 8
            and os.environ.get("TOKENSPEED_VERIFY_DIAG_T4") != "1"
        )
        self._adaptive_partial_feedback = (
            self._adaptive_enabled
            and self.device.type == "npu"
            and os.environ.get("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK", "0") == "1"
        )
        self.model = draft_model_runner.model
        # Bound by wire_target.
        self.target_model: torch.nn.Module | None = None
        self.target_language_model: torch.nn.Module | None = None
        self.embed_tokens: torch.nn.Module | None = None
        self.lm_head: torch.nn.Module | None = None
        self.logits_processor: torch.nn.Module | None = None
        self.attention_kind = getattr(self.model, "attention_kind", "qwen_mha")

        cfg = self.model.config
        dflash_cfg = getattr(cfg, "dflash_config", {}) or {}
        # The draft model resolved its checkpoint's taps once, for setup.
        self.target_layer_ids = list(self.model.target_layer_ids)
        mask_token_id = dflash_cfg.get("mask_token_id")
        if mask_token_id is None:
            mask_token_id = getattr(cfg, "mask_token_id", None)
        if mask_token_id is None:
            raise ValueError(
                "DFLASH draft config must define dflash_config.mask_token_id."
            )
        self.mask_token_id = int(mask_token_id)
        self.verify_width, self.draft_block_size = _resolve_block_geometry(
            cfg, int(spec_num_tokens), self.spec_algorithm
        )
        self.draft_query_width = _resolve_draft_query_width(
            self.verify_width, self.sample_from_anchor
        )
        # Legacy alias: callers that predate the verify/draft split.
        self.block_size = self.verify_width
        self.hidden_size = int(getattr(cfg, "hidden_size"))
        # A draft-owned mask row replaces the target's; wire_target binds it.
        self.mask_embedding_partial: torch.Tensor | None = None
        self._init_native_buffers()
        self._validate_draft_attention_window()
        self._validate_draft_window_sink()
        self._validate_draft_forward_batch_invariance()
        # Set by wire_target, which binds the embedding.
        self._first_layer_input = "full"
        self._shares_dp_head = False
        self._confidence_recorder = None
        self._next_draft_confidence: torch.Tensor | None = None
        self._pending_confidence_out: torch.Tensor | None = None
        self._point_confidence_scratch: torch.Tensor | None = None
        self._observed_confidence: torch.Tensor | None = None
        self._verify_inputs: _VerifyInputCapture | None = None
        self._verify_request_ids: tuple[int, ...] = ()
        self._verify_slot_owners: dict[int, tuple[int, int]] = {}
        self._verify_checkpoint_path = None
        self._verify_external_request_ids = ()
        self._verify_temperatures = ()
        self._verify_seeds = ()
        self._verify_prompt_sha256 = ()
        self._verify_prompts = None
        self._verify_dump_dir = envs.TOKENSPEED_VERIFY_DUMP_DIR.get()
        self._init_fused_kv_helper()
        self._init_context_taps()
        # Prefill rounds' block drafts, one graph per request count.
        self._block_graphs: dict[int, _BlockGraph] = {}
        self._block_graph_pool: Any | None = None
        self._block_graph_handoffs: dict[HandoffSlot, torch.Tensor] = {}
        self._block_graph_engaged = False

    @override
    def bind_target_verify_backend(
        self, backend, sampling_backend: SamplingBackend
    ) -> None:
        """Validate the proposal storage selected by the bound drafter."""
        self._adaptive_target_backend = backend
        if self._adaptive_enabled:
            self._adaptive_sampler = sampling_backend
            self._adaptive_supports_filters = (
                sampling_backend.supports_packed_verify_filters
            )
            if not self._adaptive_target_backend.supports_packed_verify:
                raise ValueError(
                    "target attention does not support packed verification"
                )
            if any(
                not packed_verify_layer_supported(
                    fp8_kv_scales=layer.fp8_kv_scales,
                    sliding_window_sink=layer.sliding_window_sink,
                )
                for layer in self.target_model.modules()
                if isinstance(layer, PagedAttention)
            ):
                raise ValueError(
                    "adaptive verification does not support scaled FP8 KV or window sinks"
                )
            self._bind_adaptive_verify(sampling_backend)

    def _bind_adaptive_verify(self, sampling_backend: SamplingBackend) -> None:
        states = self.runtime_states
        if self.device.type == "npu":
            if self._adaptive_npu is None:
                self._adaptive_npu = DefaultDFlashVerifyProvider.create(self)
                self._adaptive_verify = self._adaptive_npu.controller
            provider = self._adaptive_npu.provider
            kind = (
                "sparse"
                if states.future_draft_q is not None
                else "dense" if states.draft_probs is not None else "target_only"
            )
            self._adaptive_npu.validate(
                participants=(
                    self._adaptive_target_backend.supports_packed_verify,
                    self.target_model.supports_packed_verify,
                    provider.supports_packed_verify,
                    sampling_backend.supports_packed_verify,
                ),
                speculative=kind != "target_only",
                sampler_kinds=sampling_backend.packed_verify_kinds(),
                proposal_kind=kind,
            )
            return

        if self._adaptive_verify is None:
            self._adaptive_verify, self._adaptive_state = DFlashVerifyState.create(
                width=self.spec_num_tokens,
                max_bs=self.input_buffers.max_bs,
                device=self.device,
                mapping=self.target_model.mapping,
                variants=sampling_backend.cuda_graph_capture_variants(
                    self.spec_num_tokens
                ),
            )
        state = self._adaptive_state
        state.validate(
            participants=(
                self._adaptive_target_backend.supports_packed_verify,
                self.target_model.supports_packed_verify,
                state.supports_packed_verify,
                sampling_backend.supports_packed_verify,
            ),
            sampler_kinds=sampling_backend.packed_verify_kinds(),
            proposal_kind="sparse" if states.future_draft_q is not None else "dense",
        )

    @override
    def initialize_verify_capture(self) -> None:
        capture = self._verify_observer is not None or bool(self._verify_dump_dir)
        max_bs = self.input_buffers.max_bs
        steps = self.spec_num_tokens - 1
        states = self.runtime_states
        if capture and self._verify_observer is None and self._verify_dump_dir:
            try:
                from tokenspeed.runtime.execution.drafter.verify_observer import (
                    VerifyObserver,
                )
            except ImportError:
                VerifyObserver = None
            if VerifyObserver is not None:
                mapping = getattr(getattr(self, "target_model", None), "mapping", None)
                if mapping is not None:
                    rank = int(mapping.rank)
                else:
                    args = getattr(
                        getattr(self, "draft_model_runner", None), "server_args", None
                    )
                    rank = int(
                        getattr(args, "rank", 0) or os.environ.get("RANK", "0") or 0
                    )
                replica_id = int(
                    os.environ.get("TOKENSPEED_VERIFY_REPLICA_ID", "0") or 0
                )
                ep_group_id = int(
                    os.environ.get("TOKENSPEED_VERIFY_EP_GROUP_ID", str(replica_id))
                    or replica_id
                )
                observer = VerifyObserver.from_env(
                    max_bs=max_bs,
                    device=self.device,
                    spec_num_tokens=self.spec_num_tokens,
                    replica_id=replica_id,
                    ep_group_id=ep_group_id,
                    rank=rank,
                )
                if observer is not None:
                    self.register_verify_observer(observer)
        if capture:
            self._raw_verify_accept_len = torch.empty(
                max_bs, dtype=torch.int32, device=self.device
            )
            self._verify_inputs = _VerifyInputCapture(
                candidate_ids=torch.empty(
                    (max_bs, steps), dtype=torch.int32, device=self.device
                ),
                frontier=torch.empty(max_bs, dtype=torch.int32, device=self.device),
                seq_lens=torch.empty(max_bs, dtype=torch.int32, device=self.device),
                slot_id=torch.empty(max_bs, dtype=torch.int64, device=self.device),
                slot_generation=torch.empty(
                    max_bs, dtype=torch.int64, device=self.device
                ),
                forced_single=(
                    torch.empty(max_bs, dtype=torch.bool, device=self.device)
                    if getattr(
                        self.input_buffers, "force_single_token_verify_buf", None
                    )
                    is not None
                    else None
                ),
            )
        self._verify_capture_initialized = True
        if (
            should_collect_ascend_draft_confidence(
                adaptive_enabled=self._adaptive_enabled,
                observing=capture,
                device_type=self.device.type,
            )
            and steps > 0
            and states.future_draft_q is None
        ):
            if states.draft_confidence is None:
                states.init_draft_confidence(self.spec_num_tokens)
            if self._native_bs1:
                states.init_draft_confidence_observer_mask()
            if self._next_draft_confidence is None and (
                states.point_proposals or states.draft_probs is not None
            ):
                self._next_draft_confidence = torch.empty(
                    (max_bs, steps, 3), device=self.device, dtype=torch.float32
                )
            if states.point_proposals:
                from tokenspeed.runtime.execution.drafter._npu_draft_confidence import (
                    NpuDraftConfidence,
                )

                if self._confidence_recorder is None:
                    self._confidence_recorder = NpuDraftConfidence(
                        max_bs * steps, states.vocab_size, self.device
                    )
                self._point_confidence_scratch = torch.empty(
                    (max_bs * steps, 3), device=self.device, dtype=torch.float32
                )
        if capture and states is not None and states.draft_confidence is not None:
            self._observed_confidence = torch.empty(
                (max_bs, steps, 3), device=self.device, dtype=torch.float32
            )

    def _capture_point_draft_logits(
        self, logits: torch.Tensor, *, confidence_out: torch.Tensor
    ) -> None:
        steps = self.spec_num_tokens - 1
        if not logits.shape[0]:
            return
        peaks, ids = logits.max(dim=-1)
        mass = self._confidence_recorder.local_excluded(logits, peaks, ids, 0)
        # The draft head projects step-major rows. Publish per-request rows.
        confidence = self._point_confidence_scratch[: logits.shape[0]]
        self._confidence_recorder.normalize(mass, confidence)
        bs = logits.shape[0] // steps
        confidence_out.copy_(confidence.view(steps, bs, 3).transpose(0, 1))

    def _skips_native_bs1_confidence(self, bs: int) -> bool:
        return (
            self._native_bs1
            and self._adaptive_query_extent == self.spec_num_tokens
            and bs == 1
        )

    @override
    def publish_draft_confidence(self, indices, requests):
        states = self.runtime_states
        if states.draft_confidence is None:
            return
        if self._raw_verify_accept_len is None and self._skips_native_bs1_confidence(
            indices.numel()
        ):
            states.draft_confidence.index_fill_(0, indices, 0.0)
            return
        if states.draft_probs is not None:
            # Both Host and plugin samplers publish q and its sampled IDs before
            # the draft window becomes visible. Reduce the recorded law as-is.
            tokens = states.draft_sample_ids.index_select(0, indices)
            stats = dense_draft_confidence(states.draft_probs, indices, tokens)
        elif self._confidence_recorder is not None:
            stats = self._next_draft_confidence[requests]
        else:
            return
        padding = indices == states.future_input_map.shape[0] - 1
        states.draft_confidence[indices] = stats.masked_fill(padding[:, None, None], 0)

    @override
    def prepare_verify_context_bounds(self, stop_criteria) -> None:
        if self._adaptive_partial_feedback and self._adaptive_npu is not None:
            self._adaptive_npu.controller.safe_context_uppers = tuple(
                c.token_limit + self.spec_num_tokens for c in stop_criteria
            )

    def _emit_verify_observation(self, observation: VerifyObservation) -> None:
        if self._verify_observer is not None:
            self._verify_observer(observation)
        elif self._verify_dump_dir:
            directory = Path(self._verify_dump_dir)
            directory.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    name: (
                        value.detach().to("cpu", copy=True)
                        if isinstance(value, torch.Tensor)
                        else value
                    )
                    for name, value in vars(observation).items()
                },
                directory / f"verify-{os.getpid()}-{uuid4().hex}.pt",
            )

    @override
    def observe_round_outcomes(
        self,
        ctx: ForwardContext,
        *,
        output_lengths: torch.Tensor,
        request_ends: torch.Tensor,
        graph_bs: int | None = None,
        replay_variant: str = "native",
        step_id: int | None = None,
    ) -> None:
        raw = self._raw_verify_accept_len
        if raw is not None:
            graph_replay = bool(
                graph_bs is not None
                and str(replay_variant).lower() not in ("eager", "none", "disabled")
            )
            checkpoint = global_server_args_dict.get(
                "model_path"
            ) or global_server_args_dict.get("model")
            self._verify_checkpoint_path = str(checkpoint) if checkpoint else None
        feedback_available_step = step_id + 2 if step_id is not None else None
        if ctx.num_extends != 0:
            has_global_decode = bool(
                ctx.global_num_decodes and any(ctx.global_num_decodes)
            )
            if raw is None or not has_global_decode:
                return
            resolved_graph_bs = max(1, ctx.bs) if graph_bs is None else graph_bs
            query_capacity = resolved_graph_bs * self.spec_num_tokens
            proposal_kind = (
                "sparse"
                if self.runtime_states.future_draft_q is not None
                else (
                    "dense" if self.runtime_states.draft_probs is not None else "point"
                )
            )
            empty_i32 = output_lengths.new_empty(0)
            observation = VerifyObservation(
                raw_verify_accept_len=raw[:0],
                committed_len=output_lengths[:0],
                request_ends=request_ends[:0],
                query_lengths=empty_i32,
                draft_confidence=None,
                seq_lens=empty_i32,
                frontier=empty_i32,
                candidate_ids=empty_i32.view(0, max(0, self.spec_num_tokens - 1)),
                request_id=(),
                slot_id=raw.new_empty(0, dtype=torch.int64),
                slot_generation=raw.new_empty(0, dtype=torch.int64),
                forced_single=None,
                actual_bs=0,
                graph_bs=resolved_graph_bs,
                query_capacity=query_capacity,
                padded=True,
                replay_variant=replay_variant,
                proposal_kind=proposal_kind,
                step_id=step_id,
                proposal_step_id=step_id,
                feedback_available_step=feedback_available_step,
                graph_replay=graph_replay,
                checkpoint_path=self._verify_checkpoint_path,
            )
            self._emit_verify_observation(observation)
            return
        native_bs1 = self._native_bs1 and ctx.bs == 1
        native_only = self._adaptive_npu is not None and is_ascend_verify_native_only()
        if raw is None and (self._adaptive_verify is None or native_bs1 or native_only):
            return
        layout = ctx.adaptive_verify_layout
        qlens = (
            layout.query_start_loc.diff()[: ctx.bs]
            if layout is not None
            else torch.full_like(output_lengths, self.spec_num_tokens)
        )
        if raw is not None:
            bs = ctx.bs
            resolved_graph_bs = max(1, bs) if graph_bs is None else graph_bs
            query_capacity = (
                layout.query_capacity
                if layout is not None
                else resolved_graph_bs * self.spec_num_tokens
            )
            proposal_kind = (
                "sparse"
                if self.runtime_states.future_draft_q is not None
                else (
                    "dense" if self.runtime_states.draft_probs is not None else "point"
                )
            )
            if bs == 0:
                empty_i32 = output_lengths.new_empty(0)
                observation = VerifyObservation(
                    raw_verify_accept_len=raw[:0],
                    committed_len=output_lengths[:0],
                    request_ends=request_ends[:0],
                    query_lengths=empty_i32,
                    draft_confidence=None,
                    seq_lens=empty_i32,
                    frontier=empty_i32,
                    candidate_ids=empty_i32.view(0, max(0, self.spec_num_tokens - 1)),
                    request_id=(),
                    slot_id=raw.new_empty(0, dtype=torch.int64),
                    slot_generation=raw.new_empty(0, dtype=torch.int64),
                    forced_single=None,
                    actual_bs=0,
                    graph_bs=resolved_graph_bs,
                    query_capacity=query_capacity,
                    padded=True,
                    replay_variant=replay_variant,
                    proposal_kind=proposal_kind,
                    step_id=step_id,
                    proposal_step_id=step_id,
                    feedback_available_step=feedback_available_step,
                    graph_replay=graph_replay,
                    checkpoint_path=self._verify_checkpoint_path,
                )
            else:
                observed = self._observed_confidence
                inputs = self._verify_inputs
                observation = VerifyObservation(
                    raw_verify_accept_len=raw[:bs],
                    committed_len=(
                        output_lengths
                        if output_lengths.shape[0] == bs
                        else output_lengths[:bs]
                    ),
                    request_ends=(
                        request_ends
                        if request_ends.shape[0] == bs
                        else request_ends[:bs]
                    ),
                    query_lengths=qlens,
                    draft_confidence=observed[:bs] if observed is not None else None,
                    seq_lens=inputs.seq_lens[:bs],
                    frontier=inputs.frontier[:bs],
                    candidate_ids=inputs.candidate_ids[:bs],
                    request_id=self._verify_external_request_ids
                    or self._verify_request_ids,
                    slot_id=inputs.slot_id[:bs],
                    slot_generation=inputs.slot_generation[:bs],
                    forced_single=(
                        inputs.forced_single[:bs]
                        if inputs.forced_single is not None
                        else None
                    ),
                    actual_bs=bs,
                    graph_bs=resolved_graph_bs,
                    query_capacity=query_capacity,
                    padded=bs != resolved_graph_bs,
                    replay_variant=replay_variant,
                    proposal_kind=proposal_kind,
                    step_id=step_id,
                    proposal_step_id=step_id,
                    feedback_available_step=feedback_available_step,
                    graph_replay=graph_replay,
                    checkpoint_path=self._verify_checkpoint_path,
                    temperature=self._verify_temperatures or None,
                    seed=self._verify_seeds or None,
                    prompt_sha256=self._verify_prompt_sha256 or None,
                )
            self._emit_verify_observation(observation)
        if ctx.bs == 0 or self._adaptive_verify is None or native_bs1 or native_only:
            return
        state = (
            self._adaptive_state
            if self._adaptive_npu is None
            else self._adaptive_npu.provider
        )
        state.finish_round(
            self._adaptive_verify,
            self.runtime_states,
            self.input_buffers,
            actual_bs=len(self._adaptive_verify.feedback.active),
            outcomes=(output_lengths, request_ends),
            qlens=qlens,
        )

    def profile_startup(self, executor):
        if self._adaptive_npu is not None:
            self._adaptive_npu.provider.profile_startup(self, executor)
        elif self._adaptive_verify is not None:
            self._adaptive_state.profile_startup(self._adaptive_verify, executor)

    def _invalidate_verify_calibration(self, *, release_graphs: bool):
        if self._adaptive_npu is not None:
            provider = self._adaptive_npu.provider
            if provider.cache_force_mask:
                provider.reset_force_mask()
            if release_graphs:
                provider.release_feedback_graph()
        if self._adaptive_verify is not None:
            self._adaptive_verify.invalidate()
            # Weight refresh invalidates history while the retained ACL graphs
            # still use their measured replay costs.
            if release_graphs or self._adaptive_npu is None:
                self._adaptive_verify.costs.clear()

    def release_round_graphs(self):
        self._invalidate_verify_calibration(release_graphs=True)
        self._adaptive_layout = None

    @property
    def requires_full_target_logits(self) -> bool:
        return self._adaptive_enabled

    @property
    def select_layout_before_metadata(self):
        return self._adaptive_verify is not None

    @override
    def prepare_request_state(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: Sequence[int],
        num_extends: int,
    ) -> None:
        if self._raw_verify_accept_len is not None:
            request_ids = tuple(admission_ids)
            owners = self._verify_slot_owners
            if owners is None:
                owners = {}
                self._verify_slot_owners = owners
            generations = []
            for request_id, slot in zip(request_ids, request_pool_indices, strict=True):
                owner, generation = owners.get(slot, (None, -1))
                if owner != request_id:
                    if owner is not None and self._verify_prompts is not None:
                        self._verify_prompts.pop((slot, owner), None)
                    generation += 1
                    owners[slot] = (request_id, generation)
                generations.append(generation)
            self._verify_request_ids = request_ids
            if num_extends == 0 and generations:
                # Fresh pinned staging stays valid while the H2D copy is in flight.
                staging = torch.tensor(
                    generations,
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=self.device.type != "cpu",
                )
                self._verify_inputs.slot_generation[: len(generations)].copy_(
                    staging, non_blocking=True
                )
        if self._adaptive_verify is not None and not (
            self._adaptive_npu is not None and is_ascend_verify_native_only()
        ):
            if self._adaptive_state is not None:
                self._adaptive_state.prepare_requests(len(request_pool_indices))
            self._adaptive_verify.prepare_requests(
                admission_ids, request_pool_indices, num_extends=num_extends
            )

    @override
    def prepare_verify_request_metadata(
        self,
        *,
        admission_ids: Sequence[int],
        request_pool_indices: Sequence[int],
        request_ids: Sequence[str],
        input_ids: Sequence[int],
        input_lengths: Sequence[int],
        extend_prefix_lens: Sequence[int],
        prefill_lengths: Sequence[int],
    ) -> None:
        self._verify_external_request_ids = tuple(
            str(rid).removeprefix("cmpl-") for rid in request_ids
        )
        owners = tuple(zip(request_pool_indices, admission_ids, strict=True))
        if self._verify_prompts is None:
            self._verify_prompts = {}
        prompts = self._verify_prompts
        offset = 0
        for row, prefix_len in enumerate(extend_prefix_lens):
            owner = owners[row]
            length = input_lengths[row]
            prompt_len = prefill_lengths[row]
            prompt = prompts.get(owner, [])
            # Replay can overlap tokens already seen. A prefix cache hit can
            # leave a gap, so only hash a complete prompt observed from token zero.
            if isinstance(prompt, list) and prefix_len <= len(prompt):
                seen = len(prompt) - prefix_len
                end = min(length, prompt_len - prefix_len)
                if seen < end:
                    prompt.extend(
                        int(token) for token in input_ids[offset + seen : offset + end]
                    )
                prompts[owner] = (
                    hashlib.sha256(
                        json.dumps(prompt, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()
                    if len(prompt) == prompt_len
                    else prompt
                )
            offset += length
        self._verify_prompt_sha256 = tuple(
            digest if isinstance(digest, str) else None
            for digest in (prompts.get(owner) for owner in owners)
        )

    def import_slot_state(self, slot, src, stream, *, admission_id: int) -> None:
        super().import_slot_state(slot, src, stream, admission_id=admission_id)
        if (
            self._adaptive_npu is not None
            and self._adaptive_npu.provider.cache_force_mask
        ):
            self._adaptive_npu.provider.reset_force_mask()
        if self._adaptive_verify is not None:
            self._adaptive_verify.invalidate()

    def decode_verify_layout(self, *, batch_size, query_capacity):
        if self._adaptive_npu is not None:
            if query_capacity == batch_size * self.spec_num_tokens and (
                self._adaptive_layout is None
                or self._adaptive_layout.replay_variant != "packed_full"
            ):
                return None
            return self._adaptive_layout
        if query_capacity == batch_size * self.spec_num_tokens:
            return None
        layout = self._adaptive_layout
        if (
            layout is None
            or layout.query_capacity != query_capacity
            or layout.query_start_loc.numel() != batch_size + 1
        ):
            layout = self._adaptive_state.allocate(
                graph_bs=batch_size, query_capacity=query_capacity
            )
        return layout

    def decode_graph_query_capacities(self, bs):
        if self._adaptive_npu is not None:
            return self._adaptive_npu.provider.query_capacities(bs)
        if self._adaptive_verify is None:
            return super().decode_graph_query_capacities(bs)
        return self._adaptive_state.query_capacities(bs)

    def decode_graph_query_variant_supported(self, variant: str) -> bool:
        return variant in self._adaptive_sampler.packed_profile_variants(
            self.spec_num_tokens
        )

    def prepare_decode_graph_token_capture_layout(
        self, *, bs, query_tokens, replay_variant="default"
    ):
        if self._adaptive_npu is not None:
            if (
                query_tokens == bs * self.spec_num_tokens
                and replay_variant != "packed_full"
            ):
                self._adaptive_layout = None
                return super().prepare_decode_graph_token_capture_layout(
                    bs=bs, query_tokens=query_tokens
                )
            self._adaptive_layout = self._adaptive_npu.provider.capture_layout(
                batch_size=bs,
                query_capacity=query_tokens,
                replay_variant=replay_variant,
            )
            return
        if self._adaptive_verify is None or query_tokens == bs * self.spec_num_tokens:
            self._adaptive_layout = None
            return super().prepare_decode_graph_token_capture_layout(
                bs=bs, query_tokens=query_tokens
            )
        self._adaptive_layout = self._adaptive_state.capture_layout(
            batch_size=bs, query_capacity=query_tokens
        )

    def prepare_round_sampling(self, sampling_params_list):
        if self._raw_verify_accept_len is not None:
            self._verify_temperatures = tuple(
                (
                    float(temp)
                    if (temp := getattr(sp, "temperature", None)) is not None
                    else None
                )
                for sp in sampling_params_list
            )
            self._verify_seeds = tuple(
                int(seed) if (seed := getattr(sp, "seed", None)) is not None else None
                for sp in sampling_params_list
            )
        if not self._adaptive_enabled:
            return
        if self._adaptive_npu is not None and is_ascend_verify_native_only():
            self._adaptive_layout = None
            return
        self._adaptive_sampling_supported = all(
            packed_sampling_supported(sp, allow_filters=self._adaptive_supports_filters)
            for sp in sampling_params_list
        )

    @contextmanager
    def overlap_decode_graph_token_layout(self, ctx, *, actual_bs, padded_bs):
        adaptive = self._adaptive_npu
        if adaptive is not None and is_ascend_verify_native_only():
            self._adaptive_layout = None
            yield lambda: padded_bs * self.spec_num_tokens
            return
        if (
            adaptive is None
            or ctx.num_extends
            or not isinstance(adaptive.provider, DefaultDFlashVerifyProvider)
            or adaptive.provider.selection_executor is None
        ):
            yield None
            return
        self._adaptive_layout = None
        replay_variant = self._adaptive_sampler.cuda_graph_replay_variant(
            self.spec_num_tokens
        )
        native_required = ctx.adaptive_verify_native_required or (
            actual_bs > 0
            and (
                not self.decode_graph_query_variant_supported(replay_variant)
                or not self._adaptive_sampling_supported
            )
        )
        adaptive.controller.poll()
        with adaptive.provider.overlap_selection(
            adaptive.controller,
            actual_bs=actual_bs,
            graph_bs=padded_bs,
            native_required=native_required,
            replay_variant=replay_variant,
            graph_bs_is_global=adaptive.global_graph_batch(ctx, padded_bs),
        ) as finish:
            if finish is None:
                yield None
                return

            def install():
                self._adaptive_layout = finish()
                if native_required and self._adaptive_layout is not None:
                    raise ValueError(
                        "topology provider must agree native sampling for this round"
                    )
                if self._adaptive_layout is not None:
                    return self._adaptive_layout.query_capacity
                return padded_bs * self.spec_num_tokens

            yield install

    def prepare_decode_graph_token_layout(self, ctx, *, actual_bs, padded_bs):
        self._adaptive_layout = None
        if self._adaptive_verify is None or ctx.num_extends:
            return padded_bs * self.spec_num_tokens
        if self._adaptive_npu is not None and is_ascend_verify_native_only():
            return padded_bs * self.spec_num_tokens
        replay_variant = self._adaptive_sampler.cuda_graph_replay_variant(
            self.spec_num_tokens
        )
        native_required = ctx.adaptive_verify_native_required or (
            actual_bs > 0
            and (
                not self.decode_graph_query_variant_supported(replay_variant)
                or not self._adaptive_sampling_supported
            )
        )
        if self._adaptive_npu is not None:
            self._adaptive_layout = self._adaptive_npu.select_layout(
                actual_bs=actual_bs,
                graph_bs=padded_bs,
                graph_bs_is_global=self._adaptive_npu.global_graph_batch(
                    ctx, padded_bs
                ),
                native_required=native_required,
                replay_variant=replay_variant,
            )
        else:
            self._adaptive_state.prepare_requests(actual_bs)
            # All replicas agree on the physical capacity before replay.
            self._adaptive_layout = self._adaptive_state.select(
                self._adaptive_verify,
                actual_bs=actual_bs,
                graph_bs=padded_bs,
                # An idle DP peer also needs a captured graph at the agreed tier.
                native_required=native_required,
                replay_variant=replay_variant,
            )
        return (
            padded_bs * self.spec_num_tokens
            if self._adaptive_layout is None
            else self._adaptive_layout.query_capacity
        )

    def set_decode_graph_query_extent(self, num_tokens):
        self._adaptive_query_extent = num_tokens

    def verify_candidates_for_context(self, ctx):
        if ctx.adaptive_verify_candidates is None:
            raise ValueError("packed DFlash has no original candidates")
        return ctx.adaptive_verify_candidates

    @contextmanager
    def target_forward_context(self, ctx):
        ctx.adaptive_verify_layout = None
        if self._raw_verify_accept_len is not None and ctx.num_extends == 0:
            self._capture_verify_inputs(ctx.bs)
        if self._adaptive_npu is not None and (
            is_ascend_verify_native_only() or (ctx.bs == 1 and self._native_bs1)
        ):
            yield
            return
        extent = self._adaptive_query_extent
        if self._adaptive_npu is not None and ctx.num_extends == 0:
            self._adaptive_npu.provider.prepare_step(
                self.runtime_states,
                self.input_buffers,
                self._adaptive_sampler.speculative_sampling_pools(),
                bs=ctx.bs,
                layout=self._adaptive_layout if extent is not None else None,
            )
        elif self._adaptive_verify is not None and ctx.num_extends == 0:
            self._adaptive_state.prepare_step(
                self.runtime_states,
                self.input_buffers,
                self._adaptive_sampler.speculative_sampling_pools(),
                bs=ctx.bs,
                layout=(
                    self._adaptive_layout
                    if self._adaptive_query_extent is not None
                    and self._adaptive_query_extent != ctx.bs * self.spec_num_tokens
                    else None
                ),
            )
        packed_full = (
            self._adaptive_layout is not None
            and self._adaptive_layout.replay_variant == "packed_full"
        )
        if (
            extent is None
            or (extent == ctx.bs * self.spec_num_tokens and not packed_full)
            or ctx.num_extends
        ):
            yield
            return
        layout = self._adaptive_layout
        if layout is None or layout.query_capacity != extent:
            raise ValueError("DFlash capture extent has no matching CSR layout")
        ctx.adaptive_verify_layout = layout
        ctx.decode_query_indptr = layout.query_start_loc
        snapshots = []
        original_global_tokens = ctx.global_num_tokens
        ib = self.input_buffers
        original = ctx.bs * self.spec_num_tokens
        try:
            for view in (
                ib.input_ids_buf[:original],
                ib.positions_buf[:original],
                ib.mrope_positions_buf[:, :original].transpose(0, 1),
                *ib.ngram_model_kwargs(original).values(),
            ):
                saved = view.clone()
                snapshots.append((view, saved))
                view[:extent].copy_(saved.index_select(0, layout.source_rows))
            ctx.adaptive_verify_candidates = snapshots[0][1].view(
                ctx.bs, self.spec_num_tokens
            )
            ctx.adaptive_verify_positions = ib.positions_buf[:extent].clone()
            offsets = ib.input_start_offsets_buf[: ctx.bs + 1]
            snapshots.append((offsets, offsets.clone()))
            offsets.copy_(layout.query_start_loc)

            ctx.input_num_tokens = extent
            if ctx.global_num_tokens is not None:
                ctx.global_num_tokens = [extent] * len(ctx.global_num_tokens)
            yield
        finally:
            ctx.global_num_tokens = original_global_tokens
            for view, saved in snapshots:
                view.copy_(saved)

    def _capture_verify_inputs(self, bs: int) -> None:
        inputs = self._verify_inputs
        ib = self.input_buffers
        states = self.runtime_states
        width = self.spec_num_tokens
        slots = ib.req_pool_indices_buf[:bs]
        inputs.candidate_ids[:bs].copy_(
            ib.input_ids_buf[: bs * width].view(bs, width)[:, 1:]
        )
        inputs.frontier[:bs].copy_(states.valid_cache_lengths.index_select(0, slots))
        inputs.seq_lens[:bs].copy_(ib.seq_lens_buf[:bs])
        inputs.slot_id[:bs].copy_(slots)
        if inputs.forced_single is not None:
            inputs.forced_single[:bs].copy_(ib.force_single_token_verify_buf[:bs])
        if self._observed_confidence is not None:
            self._observed_confidence[:bs].copy_(
                states.draft_confidence.index_select(0, slots)
            )

    @override
    def require_full_draft_logits(self) -> None:
        """DFLASH samples the target's shared head, not a draft-owned processor.

        The base method reads ``draft_model_runner.model.logits_processor``,
        which a DFLASH draft model does not have: ``wire_target`` binds the
        target's head and processor here instead.
        DP-shared heads request full logits per call, preserving the target's policy.
        """
        if not self._shares_dp_head:
            self.logits_processor.require_full_vocab_logits()

    @override
    def idle_forward_global_num_tokens(
        self,
        global_num_tokens: list[int],
        global_bs: list[int],
        *,
        global_num_decodes: list[int],
    ) -> list[list[int]]:
        # Block drafter: one draft forward proposes the whole block.
        del global_bs
        return [global_num_tokens]

    def _validate_draft_attention_window(self) -> None:
        """Reject a drafter backend that would drop the draft's window.

        A backend that ignores a layer's ``sliding_window_size`` answers with
        full-history attention instead, which raises nothing and shows up only
        as wrong draft hidden states. Ask the built layers, not the config:
        only the layers know whether this draft family applies the window.

        Raises:
            ValueError: The draft declares a window the backend cannot apply.
        """
        if self.attn_backend.supports_layer_sliding_window:
            return
        windows = {
            int(module.sliding_window_size)
            for module in self.model.modules()
            if isinstance(module, PagedAttention) and module.sliding_window_size >= 0
        }
        if not windows:
            return
        backend_name = (
            self.draft_model_runner.server_args.drafter_attention_backend
            or type(self.attn_backend).__name__
        )
        raise ValueError(
            "The draft's attention layers declare a sliding window "
            f"(window_left={sorted(windows)}), but the {backend_name!r} drafter "
            "attention backend ignores per-layer sliding windows and would "
            "silently give those layers full-history attention. Launch with "
            "--drafter-attention-backend mla or tokenspeed_mla ('gluon' on "
            "AMD) for MLA drafts, or one of "
            "mha/fa3/fa4/triton/flashinfer/trtllm_mha for GQA drafts."
        )

    def _validate_draft_window_sink(self) -> None:
        """Reject a drafter backend that would drop the draft's window sink.

        A token sink keeps the first N tokens visible outside the sliding
        window. A backend without it answers with plain sliding-window
        attention, which raises nothing and costs acceptance quality only, so
        the mismatch has to be refused here. Ask the built layers, as
        :meth:`_validate_draft_attention_window` does.

        Raises:
            ValueError: The draft declares a sink the backend cannot apply.
        """
        sinks = {
            int(module.sliding_window_sink)
            for module in self.model.modules()
            if isinstance(module, PagedAttention) and module.sliding_window_sink > 0
        }
        if not sinks:
            return
        if self.attn_backend.supports_layer_window_sink:
            return
        backend_name = (
            self.draft_model_runner.server_args.drafter_attention_backend
            or type(self.attn_backend).__name__
        )
        raise ValueError(
            "The draft's attention layers declare a window sink "
            f"(sink={sorted(sinks)}), but the {backend_name!r} drafter "
            "attention backend cannot keep those leading tokens visible and "
            "would silently serve plain sliding-window attention. Launch with "
            "--drafter-attention-backend triton, or export the draft without "
            "sliding_window_sink."
        )

    def _validate_draft_forward_batch_invariance(self) -> None:
        """Bitwise DFLASH needs invariant attention as well as the KV projection."""
        if not dflash_batch_invariant():
            return
        if self.attn_backend.supports_draft_forward_batch_invariance:
            return
        backend_name = (
            self.draft_model_runner.server_args.drafter_attention_backend
            or type(self.attn_backend).__name__
        )
        raise ValueError(
            f"The {backend_name!r} backend cannot provide batch-invariant "
            "DFLASH draft decode under bitwise numerics. Select "
            "--drafter-attention-backend mha or triton. If unset, the drafter "
            "inherits --attention-backend."
        )

    def _init_native_buffers(self) -> None:
        if self.input_buffers is None:
            raise ValueError("Native DFLASH requires input buffers.")
        if self.attn_backend is None or self.token_to_kv_pool is None:
            raise ValueError("Native DFLASH requires draft attention components.")

        max_bs = self.input_buffers.max_bs
        self.draft_seq_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        # Block-end lengths: each request's prefix plus the draft query width.
        self.draft_block_end_lens_buf = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        self.draft_input_lengths_buf = torch.full(
            (max_bs,),
            self.draft_query_width,
            dtype=torch.int32,
            device=self.device,
        )
        self.draft_extend_seq_lens_cpu = torch.full(
            (max_bs,),
            self.draft_query_width,
            dtype=torch.int32,
            pin_memory=self.device.type in ("cuda", "npu"),
        )
        self.block_offsets = torch.arange(
            self.draft_query_width, dtype=torch.int64, device=self.device
        )
        self.block_ids_buf = torch.full(
            (max_bs, self.draft_query_width),
            self.mask_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.block_positions_buf = torch.empty(
            (max_bs, self.draft_query_width), dtype=torch.int64, device=self.device
        )
        self.next_tokens_buf = torch.empty(
            (max_bs, self.spec_num_tokens), dtype=torch.int32, device=self.device
        )
        self.current_tokens_buf = torch.empty(
            (max_bs,), dtype=torch.int32, device=self.device
        )
        self.decode_offsets_buf = (
            torch.arange(max_bs, dtype=torch.int64, device=self.device)
            * self.spec_num_tokens
            - 1
        )
        self.gather_indices_buf = torch.empty(
            (max_bs,), dtype=torch.int64, device=self.device
        )
        # Context writes' verify starts; zeros keep stale extend rows non-negative.
        self.context_starts_buf = torch.zeros(
            (max_bs,), dtype=torch.int64, device=self.device
        )
        # Context writes' verify-row slots.
        self.context_locs_buf = torch.zeros(
            (max_bs * self.spec_num_tokens,), dtype=torch.int64, device=self.device
        )

    def wire_target(self, target_model) -> None:
        """Bind execution resources without changing model capture configuration."""
        language_model = getattr(target_model, "language_model", target_model)
        self.target_model = target_model
        self.target_language_model = language_model
        # Setup may provide a local draft embedding when the target's embedding
        # lives on another stage. Resource availability determines the binding.
        self.embed_tokens = target_model.get_input_embeddings()
        if self.embed_tokens is None:
            self.embed_tokens = self.model.embed_tokens
        self._first_layer_input = self._first_layer_input_mode()
        # Drafts without their own embedding table use the target's mask row.
        own_mask_embedding = getattr(self.model, "own_mask_embedding", None)
        own_row = own_mask_embedding() if own_mask_embedding is not None else None
        self.mask_embedding_partial = None
        if own_row is not None:
            logger.info(
                "Block draft uses its own embedding for mask token "
                f"{self.mask_token_id}."
            )
            # The row joins the first layer's input as _first_layer_embeds
            # hands it in: whole on every rank ("full"), else whole on the
            # dense group's first rank and zeros on the others.
            whole = (
                self._first_layer_input == "full"
                or self.model.mapping.dense.tp_rank == 0
            )
            self.mask_embedding_partial = (
                own_row if whole else torch.zeros_like(own_row)
            )
        self.lm_head = target_model.lm_head
        self.logits_processor = language_model.logits_processor
        self._configure_target_head()

    def _first_layer_embeds(self, flat_ids: torch.Tensor) -> torch.Tensor:
        """This rank's embedding input to the draft's first layer.

        The target's embedding may be vocab-sharded over the attention TP
        group (for example 8 shards of 36864 rows). ``_partial_lookup`` then
        answers with this rank's rows and ZERO rows for every id outside its
        shard, so the sum over the group is the embedding and one rank's view
        is not. Exactly one place may sum it: the lookup, or, when the draft's
        dense group spans several ranks, the first layer's reduce + norm (see
        :meth:`_first_layer_input_mode`). Adding zero rows is exact, so every
        mode hands the first layer the same embedding.
        """
        input_embeds = self.embed_tokens(
            flat_ids, reduce_results=self._first_layer_input == "full"
        )
        if (
            self._first_layer_input == "first_rank"
            and self.model.mapping.dense.tp_rank != 0
        ):
            input_embeds.zero_()
        return input_embeds

    def _first_layer_input_mode(self) -> str:
        """How the drafter hands the embedding to the draft's first layer.

        A draft whose dense group holds several ranks (attention DP 1) reduces
        its first layer's input over that group, so each rank must hand in a
        partial whose sum is the embedding: the lookup's own shard partial
        when the embedding is vocab-sharded over that group ("partial"), or
        the whole rows on the group's first rank and zeros on the others when
        the embedding is not sharded ("first_rank"). A replicated draft (dense
        TP 1) reduces nothing, so the lookup sums its shards itself ("full").

        Raises:
            ValueError: The embedding is sharded over another group than the
                draft's dense group.
        """
        dense = self.model.mapping.dense
        if dense.tp_size == 1:
            return "full"
        if self.embed_tokens.tp_size == 1:
            return "first_rank"
        if tuple(self.embed_tokens.tp_group) != tuple(dense.tp_group):
            raise ValueError(
                "the draft's dense group "
                f"{tuple(dense.tp_group)} is not the embedding's shard group "
                f"{tuple(self.embed_tokens.tp_group)}"
            )
        return "partial"

    def _configure_target_head(self) -> None:
        """Validate the shared vocabulary projection before drafting."""
        processor = self.logits_processor
        self._shares_dp_head = processor.dp_lm_head_tp
        if not self._shares_dp_head:
            return
        if not isinstance(self.lm_head, VocabParallelEmbedding):
            raise ValueError(
                "Shared drafting requires a vocabulary-sharded target head"
            )
        if self.lm_head.weight.dtype not in _REPLICABLE_HEAD_DTYPES:
            raise ValueError("Shared drafting requires an unquantized target head")
        logger.info(
            f"Block draft shares the target's {processor.tp_size}-way LM-head shards"
        )

    def _replicate_head_over_attention_dp(self) -> None:
        """Replicate a DP-sharded head for candidate-selection runtimes.

        DFlash2's selector consumes rank-local full-vocabulary rows. Its head
        setup calls this before cache profiling, while every rank is running.
        """
        processor = self.logits_processor
        if not processor.dp_lm_head_tp:
            return
        head = self.lm_head
        if not isinstance(head, VocabParallelEmbedding):
            raise ValueError(
                "a vocab-sharded LM head under attention DP must be a "
                f"VocabParallelEmbedding to replicate; got {type(head).__name__}"
            )
        weight = head.weight
        shard = head.shard_indices
        if weight.dtype not in _REPLICABLE_HEAD_DTYPES:
            # The draft matmuls the gathered rows directly: a packed or scaled
            # weight's bytes are not the vocabulary's values.
            raise ValueError(
                "DFLASH replicates only an unquantized LM head for drafting; "
                f"the target's head holds {weight.dtype} rows"
            )
        if shard.num_added_elements:
            # An added-vocabulary block sits after this rank's padded org block,
            # so the gathered rows are not one contiguous vocabulary.
            raise ValueError(
                "DFLASH does not support an added-vocabulary LM head under "
                "--lm-head-tp-size > 1 with attention DP"
            )
        vocab_size = int(head.num_embeddings)
        gathered = all_gather(weight.detach(), processor.tp_group, dim=0)
        if gathered.shape[0] < vocab_size:
            raise ValueError(
                f"the gathered LM head holds {gathered.shape[0]} rows for a "
                f"vocabulary of {vocab_size}"
            )
        # Built with the SOURCE head's vocabulary and padding so both hold the
        # same row geometry: the gather returns the padded row count, not
        # vocab_size, and a head padded differently would place the vocabulary
        # at different indices than the shards it came from.
        replicated = ParallelLMHead(
            vocab_size,
            int(gathered.shape[1]),
            bias=False,
            params_dtype=gathered.dtype,
            org_num_embeddings=int(head.org_vocab_size),
            padding_size=int(head.padding_size),
            prefix="dflash_replicated_lm_head",
        ).to(gathered.device)
        rows = int(replicated.weight.shape[0])
        if rows != gathered.shape[0]:
            raise ValueError(
                f"the replicated LM head holds {rows} rows while the gathered "
                f"shards hold {gathered.shape[0]}"
            )
        with torch.no_grad():
            replicated.weight.copy_(gathered)
        self.lm_head = replicated
        # The selector needs full logits, sliced to the target vocabulary.
        # Replication removes both the vocabulary gather and the row exchange.
        self.logits_processor = LogitsProcessor(
            processor.config,
            skip_all_gather=processor.skip_all_gather,
            logit_scale=processor.logit_scale,
            attn_tp_size=1,
            dp_lm_head_tp=False,
        )
        logger.info(
            "DFLASH replicated the LM head for drafting: the target's "
            f"{processor.tp_size}-way vocab shard spans attention-DP ranks, "
            "whose collectives a single drafting rank cannot complete"
        )

    @nvtx_range("dflash_update_native_cache", color="purple")
    def _update_native_cache_from_target(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        accept_lengths: torch.Tensor,
    ) -> None:
        """Advance accepted history and write context only when the drafter owns it."""
        self._update_draft_prefix_lengths(base_ctx, accept_lengths)
        if base_ctx.dspark_context_producer is not None:
            # The configured producer writes during target forward, before this
            # call on the same stream. Missing production is not a fallback mode.
            return

        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError("DFLASH requires target hidden states.")
        if hidden.shape[0] != base_ctx.input_num_tokens:
            # The width separates "taps collected but rows narrowed" from "no
            # taps, so the plain final hidden came through": a FULL capture
            # carries num_taps * hidden_size columns, and they need different fixes.
            raise RuntimeError(
                "DFLASH hidden-state/token mismatch: "
                f"hidden_tokens={hidden.shape[0]}, "
                f"input_tokens={base_ctx.input_num_tokens}, "
                f"hidden_width={hidden.shape[-1]}, "
                f"expected_width={self.model.num_context_features * self.hidden_size} "
                f"({self.model.num_context_features} taps x {self.hidden_size}), "
                f"bs={base_ctx.bs}, num_extends={base_ctx.num_extends}."
            )
        if base_ctx.input_num_tokens == 0:
            return

        self._prepare_proposal_features(base_ctx, hidden, accept_lengths)
        positions = self._target_positions(base_ctx)
        cache_locs = self._context_cache_locations(base_ctx)
        self._write_native_cache(
            hidden,
            positions,
            cache_locs[: base_ctx.input_num_tokens],
            decode_only=base_ctx.num_extends == 0,
        )

    def _target_positions(self, ctx):
        if ctx.adaptive_verify_layout is not None:
            return ctx.adaptive_verify_positions
        return self.input_buffers.positions_buf[: ctx.input_num_tokens]

    def _context_cache_locations(self, ctx: ForwardContext) -> torch.Tensor:
        """Return the slots of the round's target rows in the draft's own pages.

        Rows keep the target's packed order: extend rows, then verify rows.
        Each decode request writes the target's verify width from its first
        verify position. The draft's decode window has the draft's query
        width instead, which DSpark narrows by the anchor row. This runs
        before the draft publishes its next proposal window, over the table
        the runner refreshed for this round.

        Args:
            ctx: The target forward's context.

        Returns:
            ``[ctx.input_num_tokens]`` int64 cache slots.
        """
        backend = self.attn_backend
        layout = ctx.adaptive_verify_layout
        if layout is not None:
            starts = layout.query_start_loc[:-1].clamp_max(layout.query_capacity - 1)
            self.context_starts_buf[: ctx.bs].copy_(
                self._target_positions(ctx).index_select(0, starts)
            )
            backend.draft_write_locations_uniform(
                self.context_locs_buf,
                self.context_starts_buf[: ctx.bs],
                layout.candidate_width,
            )
            locations = self.context_locs_buf.index_select(0, layout.source_rows)
            rows = torch.arange(layout.query_capacity, device=locations.device)
            return torch.where(rows < layout.query_start_loc[-1], locations, 0)
        if ctx.num_extends == ctx.bs:
            # A PD prefill worker may never publish a decode window.
            return backend.extend_span_locations()
        width = self.spec_num_tokens
        first = ctx.input_num_tokens - (ctx.bs - ctx.num_extends) * width
        # Extend requests resolve stale non-negative starts; their slots are dropped.
        starts = self.context_starts_buf[: ctx.bs]
        starts[ctx.num_extends :].copy_(
            self.input_buffers.positions_buf[first : ctx.input_num_tokens : width]
        )
        backend.draft_write_locations_uniform(self.context_locs_buf, starts, width)
        verify = self.context_locs_buf[ctx.num_extends * width : ctx.bs * width]
        if ctx.num_extends == 0:
            return verify
        return torch.cat((backend.extend_span_locations(), verify))

    def _update_draft_prefix_lengths(
        self, base_ctx: ForwardContext, accept_lengths: torch.Tensor
    ) -> None:
        """Publish valid draft history independently of who produces cache bytes."""
        bs = base_ctx.bs
        req_pool_indices = self.input_buffers.req_pool_indices_buf[:bs]
        if base_ctx.num_extends == 0 and is_current_stream_capturing(
            accept_lengths.device
        ):
            old_lens = self.runtime_states.valid_cache_lengths.index_select(
                0, req_pool_indices
            )
            torch.add(
                old_lens.to(torch.int32),
                accept_lengths[:bs].to(torch.int32),
                out=self.draft_seq_lens_buf[:bs],
            )
            return

        if base_ctx.input_num_tokens == 0:
            return

        takes, last_row = self._accepted_target_rows(base_ctx, accept_lengths)
        positions = self._target_positions(base_ctx)
        old_lens = self.runtime_states.valid_cache_lengths.index_select(
            0, req_pool_indices
        ).to(torch.int32)
        # Writers may materialize rejected rows too; only this accepted prefix
        # is visible to the next draft, and later rounds overwrite the rest.
        self.draft_seq_lens_buf[:bs].copy_(
            torch.where(
                takes > 0,
                (positions[last_row.clamp_min(0)] + 1).to(torch.int32),
                old_lens,
            )
        )

    def _accepted_target_rows(
        self, base_ctx: ForwardContext, accept_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return accepted counts and final packed row per request."""
        bs = base_ctx.bs
        if base_ctx.adaptive_verify_layout is not None:
            rows = accepted_verify_rows(
                base_ctx.adaptive_verify_layout, accept_lengths[:bs]
            )
            return rows.counts, rows.last_rows
        # Target verification produces spec_num_tokens rows per decode request;
        # prefill rows retain their actual chunk lengths.
        lengths = self.input_buffers.input_lengths_buf[:bs].to(torch.int64).clone()
        lengths[base_ctx.num_extends :] = self.spec_num_tokens
        starts = torch.cumsum(lengths, 0) - lengths
        takes = lengths.clone()
        if bs > base_ctx.num_extends:
            takes[base_ctx.num_extends : bs] = (
                accept_lengths[base_ctx.num_extends : bs]
                .to(torch.int64)
                .clamp(min=0, max=self.spec_num_tokens)
            )
        last_row = (starts + takes - 1).clamp(min=0, max=base_ctx.input_num_tokens - 1)
        return takes, last_row

    def _prepare_proposal_features(
        self, _ctx: ForwardContext, _hidden: torch.Tensor, _accept_lengths: torch.Tensor
    ) -> None:
        """Prepare round-local features before the shared block forward."""

    def _write_native_cache(
        self,
        target_hidden: torch.Tensor,
        target_positions: torch.Tensor,
        target_cache_locs: torch.Tensor,
        decode_only: bool = False,
    ) -> None:
        model = self.draft_model_runner.model
        target_hidden = target_hidden.to(device=self.device, dtype=model.context_dtype)
        expected_width = model.context_in_features
        actual_width = int(target_hidden.shape[-1])
        if actual_width != expected_width:
            raise RuntimeError(
                "DFLASH captured hidden width mismatch: "
                f"expected {expected_width}, got {actual_width}. "
                "Check dflash_config.target_layer_ids against the target model."
            )
        with torch.inference_mode():
            ctx_hidden = model.project_target_hidden(target_hidden)
            self._write_context(
                ctx_hidden, target_positions, target_cache_locs, decode_only
            )

    def _write_context(
        self,
        ctx_hidden: torch.Tensor,
        target_positions: torch.Tensor,
        target_cache_locs: torch.Tensor,
        decode_only: bool,
    ) -> None:
        """Write projected context rows to the draft's KV cache."""
        if decode_only and self._fused_kv_enabled:
            self._write_native_cache_fused(
                ctx_hidden, target_positions, target_cache_locs
            )
            return
        # The draft model owns its KV layout (GQA k/v vs MLA latent).
        self.draft_model_runner.model.write_context_kv(
            ctx_hidden,
            target_positions,
            target_cache_locs,
            self.token_to_kv_pool,
            attn_backend=self.attn_backend,
        )

    def warmup_extend(self, num_tokens: int) -> None:
        """Write the context of ``num_tokens`` rows of zero taps, as an extend
        does (``_write_native_cache``), all into slot 0, the dummy slot padded
        rows write to. The projection ends in a column all-gather over the
        attention TP group, and the per-layer K/V write runs kernels such as
        the K norm at head width; a decode warmup whose context write takes
        the draft monokernels or the fused write reaches neither. Warm both
        long and short chunks because the gather chooses its subgroup count
        by the rank-local payload size."""
        model = self.draft_model_runner.model
        taps = torch.zeros(
            (num_tokens, model.context_in_features),
            dtype=model.context_dtype,
            device=self.device,
        )
        positions = torch.zeros(num_tokens, dtype=torch.int64, device=self.device)
        slots = torch.zeros(num_tokens, dtype=torch.int64, device=self.device)
        self._write_native_cache(taps, positions, slots)
        if num_tokens > _SHORT_CONTEXT_PROJECTION_ROWS:
            rows = _SHORT_CONTEXT_PROJECTION_ROWS
            self._write_native_cache(taps[:rows], positions[:rows], slots[:rows])

    def set_cache_pool(self, token_to_kv_pool: CachePool | None) -> None:
        """The stacked KV views and their raw pointers name the old arena."""
        super().set_cache_pool(token_to_kv_pool)
        # Keyed on layer 0, which the replacement arena may be handed again.
        forget_kv_buffer_ptrs()
        self._init_fused_kv_helper()
        # Same order as __init__.
        self._init_context_taps()

    def _draft_cache_page_sharded(self) -> bool:
        """Whether any draft layer's cache group is page-sharded (KVP).

        Asks the pool's plan, not the layers: this runs at construction,
        before bind_cache_groups stamps the layers' groups.
        """
        if self.draft_model_runner.mapping.attn.kvp_size == 1:
            return False
        pool = self.token_to_kv_pool
        shard_counts = {
            str(spec.group_id): spec.shard_count
            for spec in pool.arena.cache_group_specs
        }
        return any(
            shard_counts[group_id] > 1
            for group_id in pool.history_group_by_layer().values()
        )

    @override
    def on_target_weights_updated(self) -> None:
        """Re-stack the fused context write's copies of the draft's K|V
        weights: a ``--model-update-draft-weights refresh`` rewrites them."""
        super().on_target_weights_updated()
        self._restack_fused_kv_weights()
        self._invalidate_verify_calibration(release_graphs=False)

    def _prepare_fused_kv_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Prepare the stacked GQA K|V projection weight (hook for packed layouts)."""
        return weight.contiguous()

    def _restack_fused_kv_weights(self) -> None:
        """Rewrite the stacked K|V projection rows and norm weights from the
        draft's current weights, in place: captured graphs read them."""
        if not self._fused_kv_enabled:
            return
        layers = self.draft_model_runner.model.layers
        if self._fused_kv_is_mla:
            weight_rows, norm_rows = _mla_fused_kv_rows(
                layers, self._fused_kv_layer_out_dim
            )
            self._fused_kv_flat_weight_t = bind_or_copy(
                self._fused_kv_flat_weight_t, torch.cat(weight_rows, dim=0).t()
            )
        else:
            weight_rows, norm_rows = _gqa_fused_kv_rows(layers)
            self._fused_kv_flat_weight = bind_or_copy(
                self._fused_kv_flat_weight,
                self._prepare_fused_kv_weight(torch.cat(weight_rows, dim=0)),
            )
        self._fused_kv_k_norm_weight = bind_or_copy(
            self._fused_kv_k_norm_weight, torch.stack(norm_rows, dim=0)
        )

    def _init_fused_kv_helper(self) -> None:
        """Pre-stack KV weights, k_norm, eps, and cos_sin_cache for the bound pool."""
        self._fused_kv_enabled = False
        self._fused_kv_is_mla = False
        self._fused_kv_workspace_capacity = 0
        self._fused_kv_workspace_dtype = None
        self._fused_kv_proj_workspace = None
        self._fused_kv_latent_planes: LatentPlanes | None = None
        # The projection writes into a workspace pre-allocated at warmup.
        self._fused_kv_k_buffers = []
        self._fused_kv_v_buffers = []
        if not self.uses_shared_context_projection:
            return
        if dflash_batch_invariant():
            # A round takes the stacked write only when no prefill shares it
            # (decode_only), and that write rounds K once where the per-layer write
            # rounds it after the norm and again after the rotation. Left on, a
            # request's cache rows would follow whether another request prefills in
            # its round. Every round takes the per-layer write instead, whose K|V
            # projection DFlashAttention planned at construction.
            logger.info(
                "Bitwise DFLASH disables fused KV materialization to keep "
                "context writes consistent across rounds."
            )
            return
        if self._draft_cache_page_sharded():
            # The fused scatter takes physical slots and has no ownership
            # mask; the per-layer writer translates through the placement.
            logger.info(
                "DFLASH fused KV materialization disabled: the draft cache is "
                "page-sharded (--kv-parallel-size > 1)."
            )
            return
        try:
            layers = self.draft_model_runner.model.layers
            if not layers:
                return
            if getattr(self.draft_model_runner.model, "_uses_mla", False):
                self._init_fused_kv_helper_mla(layers)
                return
            first_attn = layers[0].self_attn
            is_neox = bool(getattr(first_attn.rotary_emb, "is_neox_style", True))
            if not is_neox:
                logger.info(
                    "DFLASH fused KV materialization disabled: this draft's RoPE "
                    "is interleaved (is_neox_style=False), which the stacked "
                    "GQA kernel does not implement."
                )
                return

            from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod

            for layer in layers:
                attn = layer.self_attn
                if not isinstance(
                    getattr(attn.qkv_proj, "quant_method", None),
                    UnquantizedLinearMethod,
                ):
                    logger.info(
                        "DFLASH fused KV materialization disabled: the draft's "
                        "QKV projection is quantized."
                    )
                    return
                if not hasattr(attn.qkv_proj, "weight"):
                    logger.info(
                        "DFLASH fused KV materialization disabled: the draft's "
                        "QKV projection exposes no dense weight to stack."
                    )
                    return

            num_kv_heads = int(first_attn.num_kv_heads)
            head_dim = int(first_attn.head_dim)
            kv_size = int(first_attn.kv_size)
            rotary_dim = int(getattr(first_attn.rotary_emb, "rotary_dim", head_dim))
            n_layers = len(layers)

            self._fused_kv_num_kv_heads = num_kv_heads
            self._fused_kv_head_dim = head_dim
            self._fused_kv_kv_size = kv_size
            self._fused_kv_rotary_dim = rotary_dim
            self._fused_kv_n_layers = n_layers
            self._fused_kv_layer_out_dim = 2 * kv_size

            k_buffers = [
                self.token_to_kv_pool.get_key_buffer(layer.self_attn.attn.layer_id)
                for layer in layers
            ]
            v_buffers = [
                self.token_to_kv_pool.get_value_buffer(layer.self_attn.attn.layer_id)
                for layer in layers
            ]
            if self.device.type == "npu":
                ws_dtype = self.draft_model_runner.model.fc.weight.dtype
                if not _npu_dflash_ops.supports_dflash_kv_scatter_npu(
                    kv_dtype=ws_dtype,
                    cache_dtype=k_buffers[0].dtype,
                    head_dim=head_dim,
                    rotary_dim=rotary_dim,
                    require_op=True,
                ):
                    logger.info(
                        "DFLASH fused KV materialization disabled: AscendC KV scatter "
                        "op is unavailable or does not support this geometry."
                    )
                    return

            kv_weight_rows, k_norm_rows = _gqa_fused_kv_rows(layers)
            eps_values = [
                float(layer.self_attn.k_norm.variance_epsilon) for layer in layers
            ]

            self._fused_kv_flat_weight = self._prepare_fused_kv_weight(
                torch.cat(kv_weight_rows, dim=0)
            )
            self._fused_kv_k_norm_weight = torch.stack(k_norm_rows, dim=0).contiguous()
            self._fused_kv_eps = torch.tensor(
                eps_values, dtype=torch.float32, device=self.device
            )

            cos_sin_cache = first_attn.rotary_emb.cos_sin_cache
            if cos_sin_cache.device != self.device:
                cos_sin_cache = cos_sin_cache.to(self.device)
            self._fused_kv_cos_sin_cache = cos_sin_cache

            self._fused_kv_k_buffers = k_buffers
            self._fused_kv_v_buffers = v_buffers

            _get_kv_buffer_ptrs(self._fused_kv_k_buffers, self._fused_kv_v_buffers)

            self._fused_kv_enabled = True

            max_total_ctx = self.input_buffers.max_bs * self.spec_num_tokens
            ws_dtype = self.draft_model_runner.model.fc.weight.dtype
            self._fused_kv_proj_workspace = torch.empty(
                (max_total_ctx, n_layers * self._fused_kv_layer_out_dim),
                dtype=ws_dtype,
                device=self.device,
            )
            self._fused_kv_workspace_capacity = max_total_ctx
            self._fused_kv_workspace_dtype = ws_dtype

            logger.info(
                "DFLASH fused KV materialization enabled. "
                f"n_layers={n_layers:d}, num_kv_heads={num_kv_heads:d}, head_dim="
                f"{head_dim:d}",
            )
        except Exception as e:
            logger.warning(
                "DFLASH fused KV initialization failed, falling back to sequential: "
                f"{e!s}",
            )
            self._fused_kv_enabled = False
            self._fused_kv_is_mla = False

    def _init_fused_kv_helper_mla(self, layers) -> None:
        """Stack the MLA draft's latent KV projection and cache planes.

        Every layer's ``fused_qkv_a_proj_with_mqa`` weight contributes its KV
        half to one ``[hidden, n_layers * (kv_lora + rope)]`` buffer, so
        context injection becomes one GEMM plus one Triton launch instead of a
        per-layer chain of slices, norms, RoPE and scatters.
        """
        from tokenspeed.runtime.layers.attention.kv_cache.mla import MLATokenToKVPool
        from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod

        def decline(reason: str) -> None:
            logger.info(f"DFLASH fused MLA KV write disabled: {reason!s}")

        pool = self.token_to_kv_pool
        if not isinstance(pool, MLATokenToKVPool):
            return decline("the draft KV pool is not an MLA latent pool")
        if getattr(pool, "quant_method", "none") == "per_token_head":
            return decline("the latent cache is per-token-head quantized")

        first_attn = layers[0].self_attn
        rotary = getattr(first_attn, "rotary_emb", None)
        if rotary is None:
            return decline("the draft's latent RoPE tables are missing")
        kv_lora_rank = int(first_attn.kv_lora_rank)
        rope_dim = int(first_attn.qk_rope_head_dim)
        kv_width = kv_lora_rank + rope_dim
        if int(rotary.cos_sin_cache.shape[-1]) != rope_dim:
            return decline("the RoPE table does not cover the whole latent tail")

        ws_dtype = self.draft_model_runner.model.fc.weight.dtype
        eps_values, latent_buffers = [], []
        for layer in layers:
            attn = layer.self_attn
            fused = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
            weight = getattr(fused, "weight", None)
            if weight is None or weight.dtype != ws_dtype:
                return decline("the latent down-projection is quantized")
            if not isinstance(
                getattr(fused, "quant_method", None), UnquantizedLinearMethod
            ):
                return decline("the latent down-projection is quantized")
            if getattr(attn, "rotary_emb", None) is not rotary:
                return decline("the draft's layers do not share one RoPE table")
            if attn.kv_lora_scale is not None:
                # The fused write norms the latent but applies no runtime
                # scale (--mla-lora-scale runtime); the per-layer path does.
                return decline("the latent carries a runtime LoRA norm scale")
            eps_values.append(float(attn.kv_a_layernorm.variance_epsilon))
            latent_buffers.append(pool.get_key_buffer(attn.attn_mqa.layer_id))

        if ws_dtype != torch.bfloat16:
            # The fused write rounds as the bf16 per-layer chain does.
            return decline(f"the latent projection is {ws_dtype}, not bf16")
        try:
            check_mla_latent_geometry(kv_lora_rank, rope_dim)
            planes = LatentPlanes.from_buffers(latent_buffers)
        except ValueError as error:
            return decline(str(error))
        if planes.width != kv_width:
            return decline(f"latent cache rows are {planes.width} wide, not {kv_width}")

        n_layers = len(layers)
        self._fused_kv_n_layers = n_layers
        self._fused_kv_layer_out_dim = kv_width
        weight_rows, norm_rows = _mla_fused_kv_rows(layers, kv_width)
        self._fused_kv_flat_weight_t = torch.cat(weight_rows, dim=0).t().contiguous()
        self._fused_kv_k_norm_weight = torch.stack(norm_rows, dim=0).contiguous()
        self._fused_kv_eps = torch.tensor(
            eps_values, dtype=torch.float32, device=self.device
        )
        self._fused_kv_cos_sin_cache = rotary.cos_sin_cache.to(self.device)
        self._fused_kv_is_neox = bool(getattr(rotary, "is_neox_style", True))
        self._fused_kv_sanitize = bool(pool.latent_write_sanitizes)
        self._fused_kv_latent_planes = planes

        max_total_ctx = self.input_buffers.max_bs * self.spec_num_tokens
        self._fused_kv_proj_workspace = torch.empty(
            (max_total_ctx, n_layers * kv_width), dtype=ws_dtype, device=self.device
        )
        self._fused_kv_workspace_capacity = max_total_ctx
        self._fused_kv_workspace_dtype = ws_dtype
        self._fused_kv_is_mla = True
        self._fused_kv_enabled = True
        logger.info(
            "DFLASH fused MLA KV write enabled. "
            f"n_layers={n_layers:d}, kv_lora_rank={kv_lora_rank:d}, rope_dim="
            f"{rope_dim:d}, cache_dtype={planes.dtype!s}",
        )

    def _write_native_cache_fused_mla(
        self,
        ctx_hidden: torch.Tensor,
        target_positions: torch.Tensor,
        target_cache_locs: torch.Tensor,
    ) -> None:
        """One stacked GEMM plus one norm+RoPE+scatter launch for all layers."""
        total_ctx = int(ctx_hidden.shape[0])
        self._ensure_fused_workspace(total_ctx, ctx_hidden.dtype)
        proj_out = self._fused_kv_proj_workspace[:total_ctx]
        torch.mm(ctx_hidden, self._fused_kv_flat_weight_t, out=proj_out)
        mla_latent_norm_rope_scatter(
            proj_out.view(
                total_ctx, self._fused_kv_n_layers, self._fused_kv_layer_out_dim
            ),
            self._fused_kv_k_norm_weight,
            self._fused_kv_eps,
            self._fused_kv_cos_sin_cache,
            target_positions,
            target_cache_locs,
            self._fused_kv_latent_planes,
            write_mask=None,
            is_neox=self._fused_kv_is_neox,
            sanitize=self._fused_kv_sanitize,
        )

    def _init_context_taps(self) -> None:
        """Size the buffer the target's taps land in as the target produces them.

        A decode round's taps are copied (and rounded to the projection's
        dtype) into one ``[tokens, taps * hidden]`` row block as each capture
        layer runs; the last tap projects the block once and writes the
        draft's context KV, all in stream order with the target. Drafts that
        normalize each tap before projecting (``fc_norm``) keep the
        concatenated hidden states the target returns instead.
        """
        self._tap_rows: torch.Tensor | None = None
        self._tap_count = 0
        self._sink_tokens = 0
        self._sink_positions: torch.Tensor | None = None
        self._sink_cache_locs: torch.Tensor | None = None
        # Whether this round's last tap already wrote the draft's context KV.
        self._context_written = False
        if not self.uses_shared_context_projection:
            return
        model = self.draft_model_runner.model
        if getattr(model, "fc_norm", None) is not None:
            logger.info(
                "DFLASH capture sink disabled: this draft normalizes each "
                "target tap (fc_norm) before projecting."
            )
            return
        tap_count = len(self.target_layer_ids)
        if model.context_in_features != tap_count * self.hidden_size:
            logger.warning(
                "DFLASH capture sink disabled: the draft projects "
                f"{model.context_in_features:d} features, not "
                f"{tap_count:d} taps x {self.hidden_size:d}."
            )
            return
        max_tokens = self.input_buffers.max_bs * (self.spec_num_tokens + 1)
        self._tap_count = tap_count
        self._tap_rows = torch.empty(
            (max_tokens, tap_count * self.hidden_size),
            dtype=model.context_dtype,
            device=self.device,
        )

    def _sink_allowed(self, ctx: ForwardContext) -> bool:
        """Whether this round's taps go straight to the context projection.

        Decode-only rounds with rows (the target's verify window is the
        round's whole write vector) whose context the drafter writes itself.
        An idle forward may skip the final-norm tap, so it is never armed.
        """
        return (
            self._tap_rows is not None
            and self.target_model is not None
            # The target's decode monokernels store the taps themselves.
            and not self.target_model.stores_capture_taps(ctx)
            and ctx.dspark_context_producer is None
            and ctx.num_extends == 0
            and ctx.input_num_tokens > 0
            and not ctx.forward_mode.is_idle()
        )

    @override
    def prepare_target_forward(self, ctx: ForwardContext) -> None:
        """Attach the capture sink to a decode round's target forward.

        The target hands each captured tap to :meth:`on_target_capture` as
        it is produced; the last one writes the draft's context KV, so
        ``run`` finds it done. Everything the sink needs is fixed here, for
        this forward only.
        """
        self._context_written = False
        if not self._sink_allowed(ctx):
            return
        num_tokens = ctx.input_num_tokens
        self._sink_tokens = num_tokens
        self._sink_positions = self.input_buffers.positions_buf[:num_tokens]
        self._sink_cache_locs = self._context_cache_locations(ctx)
        ctx.target_capture_sink = self

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        """Copy tap ``capture_idx`` into its columns of the round's tap block.

        The copy rounds a wider target residual (FP32) to the projection's
        dtype and owns the rows the target goes on to rewrite. The last tap
        projects the whole block once (``fc`` over the concatenated taps)
        and writes the draft's context KV, in stream order with the
        target's own work and collectives.
        """
        num_tokens = hidden.shape[0]
        if num_tokens != self._sink_tokens:
            raise RuntimeError(
                f"DFLASH target capture {capture_idx} carries {num_tokens} rows, "
                f"but this forward was armed for {self._sink_tokens}"
            )
        hidden_size = self.hidden_size
        rows = self._tap_rows[:num_tokens]
        rows[:, capture_idx * hidden_size : (capture_idx + 1) * hidden_size].copy_(
            hidden
        )
        if capture_idx != self._tap_count - 1:
            return
        self._write_native_cache(
            rows, self._sink_positions, self._sink_cache_locs, decode_only=True
        )
        self._context_written = True

    def _ensure_fused_workspace(self, total_ctx: int, dtype: torch.dtype) -> None:
        """Ensure the projection workspace is large enough.

        The workspace is pre-allocated at init to max_bs * spec_num_tokens,
        so this should always be a no-op.
        """
        if (
            self._fused_kv_workspace_capacity >= total_ctx
            and self._fused_kv_workspace_dtype == dtype
            and self._fused_kv_proj_workspace is not None
        ):
            return
        raise RuntimeError(
            f"DFLASH fused KV workspace too small: need {total_ctx}, "
            f"have {self._fused_kv_workspace_capacity}. "
            "This should not happen — workspace is pre-allocated at init."
        )

    def _write_native_cache_fused(
        self,
        ctx_hidden: torch.Tensor,
        target_positions: torch.Tensor,
        target_cache_locs: torch.Tensor,
    ) -> None:
        """Fused KV materialization for decode-only batches.

        One stacked GEMM for every layer's K|V projection, then one Triton
        kernel for fused RMSNorm + RoPE + direct scatter into KV pool.
        Total: 1 GEMM + 1 Triton launch, in either the GQA or MLA layout.
        """
        if self._fused_kv_is_mla:
            self._write_native_cache_fused_mla(
                ctx_hidden, target_positions, target_cache_locs
            )
            return

        layers = self.draft_model_runner.model.layers
        if not self._fused_kv_enabled:
            for layer in layers:
                attn = layer.self_attn
                k, v = attn.kv_proj_only(ctx_hidden)
                k = attn.apply_k_norm(k)
                k = attn.apply_k_rope(target_positions, k)
                k = k.view(-1, attn.num_kv_heads, attn.head_dim)
                v = v.view(-1, attn.num_kv_heads, attn.head_dim)
                self.token_to_kv_pool.set_kv_buffer(attn.attn, target_cache_locs, k, v)
            return

        total_ctx = int(ctx_hidden.shape[0])
        self._ensure_fused_workspace(total_ctx, ctx_hidden.dtype)

        proj_out_2d = self._fused_kv_proj_workspace[:total_ctx]
        kernel_mm(ctx_hidden, self._fused_kv_flat_weight, out=proj_out_2d)

        proj_out = proj_out_2d.view(
            total_ctx, self._fused_kv_n_layers, self._fused_kv_layer_out_dim
        )

        _fused_norm_rope_stacked_scatter(
            proj_out,
            self._fused_kv_k_norm_weight,
            self._fused_kv_eps,
            self._fused_kv_cos_sin_cache,
            target_positions,
            target_cache_locs,
            self._fused_kv_k_buffers,
            self._fused_kv_v_buffers,
            self._fused_kv_num_kv_heads,
            self._fused_kv_head_dim,
            self._fused_kv_rotary_dim,
        )

    @staticmethod
    def _current_tokens_from_output(
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
        num_extends: int,
        spec_num_tokens: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs = accept_lengths.shape[0]
        current = (
            out
            if out is not None
            else torch.empty((bs,), dtype=torch.int32, device=output_tokens.device)
        )
        if num_extends > 0:
            current[:num_extends] = output_tokens[:num_extends]
        num_decodes = bs - num_extends
        if num_decodes > 0:
            offsets = (
                torch.arange(
                    num_decodes, dtype=torch.int64, device=output_tokens.device
                )
                * spec_num_tokens
                - 1
                + num_extends
            )
            current[num_extends:] = output_tokens[
                offsets + accept_lengths[num_extends:]
            ]
        return current

    def draft(
        self, current_tokens: torch.Tensor, *, base_ctx: ForwardContext | None = None
    ) -> torch.Tensor:
        return self._draft_native(current_tokens, base_ctx=base_ctx)

    def _prepare_first_layer_inputs(
        self, block_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Build first-layer embeddings and optional pre-zeroed residual."""
        bs = int(block_ids.shape[0])
        input_embeds = self._first_layer_embeds(block_ids.reshape(-1))
        if self.mask_embedding_partial is not None:
            # Row 0 is the anchor; every later row is the mask token.
            input_embeds.view(bs, self.draft_query_width, -1)[:, 1:].copy_(
                self.mask_embedding_partial
            )
        return input_embeds, None

    @nvtx_range("dflash_native_draft", color="purple")
    def _draft_native(
        self,
        current_tokens: torch.Tensor,
        prepared: bool = False,
        *,
        base_ctx: ForwardContext | None = None,
    ) -> torch.Tensor:
        bs = current_tokens.shape[0]
        req_pool_indices = self.input_buffers.req_pool_indices_buf[:bs]
        prefix_lens = self.draft_seq_lens_buf[:bs]
        seq_lens_after = self.draft_block_end_lens_buf[:bs]
        if not prepared:
            torch.add(prefix_lens, self.draft_query_width, out=seq_lens_after)

        block_ids = self.block_ids_buf[:bs]
        # NOTE: callers (run) write current_tokens directly into
        # block_ids_buf[:bs, 0] before invoking _draft_native
        block_positions = self.block_positions_buf[:bs]
        if not prepared:
            torch.add(
                prefix_lens.unsqueeze(1),
                self.block_offsets,
                out=block_positions,
            )

        is_capturing = is_current_stream_capturing(block_positions.device)
        metadata_num_extends = self._block_num_extends(bs)
        if not is_capturing:
            # Same unified refresh the wrapper's decode path uses; a captured
            # graph instead re-derives the block-end seq_lens in-graph.
            self.attn_backend.refresh_decode_metadata(
                bs,
                bs,
                req_pool_indices,
                seq_lens_after,
                forward_mode=ForwardMode.DECODE,
                block_tables=self.round_block_tables,
                num_extends=metadata_num_extends,
            )
        else:
            self.attn_backend.fill_block_decode_seq_lens(bs, seq_lens_after)
        # The block's write window (draft_query_width slots per request at
        # prefix..prefix+width-1). Published AFTER the refresh: the refresh
        # republishes the verify-shaped window, and the draft model's
        # write_locations fetch must see the block window instead. In-graph:
        # one fused launch over the router's address-stable location stack.
        self.attn_backend.publish_draft_step_locations(
            cache_start=prefix_lens,
            num_tokens=self.draft_query_width,
        )

        ctx = self._block_context(bs, metadata_num_extends)

        flat_ids = block_ids.reshape(-1)
        input_embeds, residual = self._prepare_first_layer_inputs(block_ids)

        forward_kwargs: dict[str, Any] = {
            "ctx": ctx,
            "input_ids": flat_ids,
            "positions": block_positions.reshape(-1),
            "captured_hidden_states": None,
            "input_embeds": input_embeds,
        }
        if residual is not None:
            forward_kwargs["residual"] = residual

        with torch.inference_mode():
            logits_output = self.draft_model_runner.forward(**forward_kwargs)

        draft_hidden = logits_output.hidden_states
        if draft_hidden is None:
            raise RuntimeError(
                "Native DFLASH draft model did not return hidden states."
            )
        draft_hidden = draft_hidden.view(bs, self.draft_query_width, self.hidden_size)

        next_tokens = self.next_tokens_buf[:bs]
        next_tokens = self._sample_native_block(
            draft_hidden, block_ids, next_tokens, base_ctx=base_ctx
        )
        observer_only = self.runtime_states.draft_confidence_for_observer_only
        if observer_only is not None:
            slots = self.input_buffers.state_write_req_pool_indices_buf[:bs]
            observer_only.index_fill_(0, slots, self._skips_native_bs1_confidence(bs))
        return next_tokens

    def _sample_native_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        *,
        base_ctx: ForwardContext | None,
    ) -> torch.Tensor:
        capture_confidence = self._next_draft_confidence is not None and (
            self._raw_verify_accept_len is not None
            or not self._skips_native_bs1_confidence(draft_hidden.shape[0])
        )
        if not self._shares_dp_head:
            if not capture_confidence:
                return self._sample_block(draft_hidden, block_ids, next_tokens)
            return self._sample_block_with_confidence(
                draft_hidden,
                block_ids,
                next_tokens,
                confidence_out=self._next_draft_confidence[: draft_hidden.shape[0]],
            )
        if base_ctx is None:
            raise ValueError(
                "Shared drafting requires the target forward's batch counts"
            )
        processor = self.logits_processor
        group = processor.tp_group
        rows, _, hidden = draft_hidden.shape
        counts = dp_group_row_counts(
            base_ctx.global_bs, group, group[processor.tp_rank], rows
        )
        total = sum(counts)
        if total == 0:
            return next_tokens
        if self.draft_sampler is None and not self.runtime_states.point_proposals:
            self._require_draft_sampler()
        first_query = 0 if self.sample_from_anchor else 1
        proposal_hidden = draft_hidden[:, first_query:, :]
        proposal_positions = proposal_hidden.shape[1]
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.DECODE,
            query_shard=None,
            all_decode_or_idle=True,
            global_num_tokens=[
                count * proposal_positions for count in base_ctx.global_bs
            ],
        )
        logits = self.logits_processor._get_logits(
            proposal_hidden.transpose(0, 1).reshape(rows * proposal_positions, hidden),
            self.lm_head,
            metadata,
            require_full_vocab=True,
        )
        if rows == 0:
            return next_tokens
        block_logits = logits.view(proposal_positions, rows, -1)
        if capture_confidence:
            return self._sample_block_with_confidence(
                draft_hidden,
                block_ids,
                next_tokens,
                block_logits=block_logits,
                confidence_out=self._next_draft_confidence[:rows],
            )
        return self._sample_block(
            draft_hidden,
            block_ids,
            next_tokens,
            block_logits=block_logits,
        )

    @override
    def finish_idle_forward(self, ctx: ForwardContext) -> None:
        if self._shares_dp_head:
            hidden = self.lm_head.weight.new_empty(
                (0, self.draft_query_width, self.hidden_size)
            )
            self._sample_native_block(
                hidden, self.block_ids_buf[:0], self.next_tokens_buf[:0], base_ctx=ctx
            )

    def _block_num_extends(self, bs: int) -> int:
        """The block forward's extend count, the same in every round."""
        # MLA block rows are all decode rows. Treating them as extends makes
        # MLA backends slice the entire block out of their decode metadata.
        return 0 if self.attention_kind == "kimi_mla" else bs

    def _block_context(self, bs: int, num_extends: int) -> ForwardContext:
        """The block forward's context: ``bs`` requests of the draft query width."""
        return ForwardContext(
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            bs=bs,
            num_extends=num_extends,
            output_layout=ForwardOutputLayout(
                num_extends,
                num_extends,
                bs - num_extends,
                self.draft_query_width,
            ),
            input_num_tokens=bs * self.draft_query_width,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )

    def _require_draft_sampler(self) -> DraftProposalSampler:
        """Dense blocks record q for every candidate, including greedy draws."""
        if self.draft_sampler is None:
            raise RuntimeError(
                f"{type(self).__name__} requires a bound proposal sampler"
            )
        return self.draft_sampler

    def _sample_block_with_confidence(
        self, *args, confidence_out: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        # Keep the virtual sampler signature used by the derived drafters.
        previous = self._pending_confidence_out
        self._pending_confidence_out = confidence_out
        try:
            return self._sample_block(*args, **kwargs)
        finally:
            self._pending_confidence_out = previous

    def _sample_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        *,
        block_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample the block draft tokens from the draft hidden states."""
        next_tokens[:, 0] = block_ids[:, 0]
        if (
            self.draft_sampler is None
            and self.runtime_states is not None
            and self.runtime_states.point_proposals
        ):
            logits = (
                self._draft_block_logits(draft_hidden)
                if block_logits is None
                else block_logits
            )
            candidates = next_tokens[:, 1:]
            candidates.copy_(logits.argmax(dim=-1).transpose(0, 1))
            slots = self.input_buffers.state_write_req_pool_indices_buf[
                : draft_hidden.shape[0]
            ]
            self.runtime_states.record_draft_samples(slots, candidates, step=0)
            if (
                self._pending_confidence_out is not None
                and self._confidence_recorder is not None
            ):
                self._capture_point_draft_logits(
                    logits.flatten(0, 1), confidence_out=self._pending_confidence_out
                )
        else:
            self._sample_block_from_q(
                draft_hidden,
                self._require_draft_sampler(),
                next_tokens,
                block_logits=block_logits,
            )
        next_tokens.clamp_(min=0)
        return next_tokens

    def _sample_block_from_q(
        self,
        draft_hidden: torch.Tensor,
        sampler: DraftProposalSampler,
        next_tokens: torch.Tensor,
        *,
        block_logits: torch.Tensor | None = None,
    ) -> None:
        """Sample each block row from ``softmax(logits / T)`` and record its q.

        Rows do not depend on each other's tokens, so one GEMM projects them
        all. Row ``k`` is verify column ``k``, which ``propose`` calls step
        ``k - 1`` (each step draws its own noise).

        The target head's processor applies its logit scale and softcap before
        the sampler records q. DFlash2 uses its own candidate projection.
        """
        if block_logits is None:
            block_logits = self._draft_block_logits(draft_hidden)
        sampler.propose(block_logits, step=0, out=next_tokens[:, 1:])

    def _draft_block_logits(self, draft_hidden: torch.Tensor) -> torch.Tensor:
        # Step-major, so each step's logits are one contiguous [bs, V] block.
        bs = draft_hidden.shape[0]
        rows = draft_hidden[:, 1:, :].transpose(0, 1).reshape(-1, self.hidden_size)
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
        logits = self.logits_processor._get_logits(
            rows,
            self.lm_head,
            metadata,
            embedding_bias=None,
            plan=None,
            require_full_vocab=True,
        )
        return logits.view(self.spec_num_tokens - 1, bs, logits.shape[-1])

    # ------------------------------------------------------------------
    # Prefill-round block graphs
    # ------------------------------------------------------------------

    def _block_graphs_supported(self) -> bool:
        """Whether a pure extend round can replay its block draft as a graph.

        The block forward reads the draft's decode metadata whatever the round
        (``_draft_native``), so one graph per request count serves every
        prefill round of that count. Every rank running the drafter's
        collectives must reach the same replay decision: attention DP decides
        per rank, and pipeline stages are not validated.
        """
        mapping = self.draft_model_runner.mapping
        return mapping.attn.dp_size == 1 and mapping.pp_size == 1

    @override
    def extend_graph_plan(
        self, token_buckets: Sequence[int]
    ) -> dict[str, list[tuple[int, int]]]:
        del token_buckets
        if not self._block_graphs_supported():
            return {}
        # The block forward bakes its request count exactly.
        most = min(self.input_buffers.max_bs, EXTEND_DECODE_MAX_REQUESTS)
        return {EXTEND_DECODE_SERIES: [(bs, bs) for bs in range(most, 0, -1)]}

    @override
    def release_extend_graphs(self) -> None:
        """Drop the block graphs and their pool; the drafter's buffers stay."""
        self._block_graphs.clear()
        self._block_graph_pool = None
        self._block_graph_handoffs = {}

    @override
    def capture_extend_graphs(
        self, capture: DrafterExtendCapture, *, observer: MemoryDeltaObserver
    ) -> None:
        """Capture the block draft for each sampled request count of the plan.

        Each capture follows the same dummy pure extend a live prefill round
        prepares, warms the draft up eagerly on the capture stream (lazily
        resolved kernel state lands outside the pool), and records into one
        private pool apart from the target's prefill and decode pools.
        """
        if capture.num_warmup < 1:
            raise ValueError("the block graphs need at least one warmup")
        plan = capture.plan.get(EXTEND_DECODE_SERIES, ())
        counts = (
            [plan[i][1] for i in capture.ladders[EXTEND_DECODE_SERIES].sampled]
            if plan
            else []
        )
        self.release_extend_graphs()
        with maybe_inference_mode():
            for bs in counts:
                capture.prepare_batch(bs, bs)
                self._block_graphs[bs] = self._capture_block(
                    bs, capture, observer.measure(EXTEND_DECODE_SERIES)
                )
        if self._block_graphs:
            logger.info(
                "drafter prefill graph: captured the block draft at requests "
                f"{sorted(self._block_graphs)} (eager attention breaks)"
            )

    def _capture_block(
        self,
        bs: int,
        capture: DrafterExtendCapture,
        observer: AbstractContextManager[None],
    ) -> _BlockGraph:
        """Warm up and capture the block draft for ``bs`` requests."""
        ctx = self._block_context(bs, self._block_num_extends(bs))
        current_tokens = self.block_ids_buf[:bs, 0]
        cap = BreakableCapture(
            pool=self._block_graph_pool,
            stream=capture.stream,
            handoff_storage=self._block_graph_handoffs,
            memory_saver_adapter=capture.memory_saver_adapter,
            run_segments_while_capturing=True,
        )
        cap.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap.stream):
            for _ in range(capture.num_warmup):
                with active_forward(ctx):
                    self._draft_native(current_tokens)
            self._stage_block(bs)
        torch.cuda.synchronize()
        with observer, active_forward(ctx), cap:
            self._draft_native(current_tokens, prepared=True)
        if self._block_graph_pool is None:
            self._block_graph_pool = cap.pool
        with active_forward(ctx):
            cap.replay()
        return _BlockGraph(cap, ctx)

    def _stage_block(self, bs: int) -> None:
        """The block's lengths, positions and draft metadata, ahead of a replay.

        What the eager block draft derives before its forward, except the
        block-end lengths the leaves read, which the graph fills in place.
        """
        prefix_lens = self.draft_seq_lens_buf[:bs]
        seq_lens_after = self.draft_block_end_lens_buf[:bs]
        torch.add(prefix_lens, self.draft_query_width, out=seq_lens_after)
        torch.add(
            prefix_lens.unsqueeze(1),
            self.block_offsets,
            out=self.block_positions_buf[:bs],
        )
        self.attn_backend.refresh_decode_metadata(
            bs,
            bs,
            self.input_buffers.req_pool_indices_buf[:bs],
            seq_lens_after,
            forward_mode=ForwardMode.DECODE,
            block_tables=self.round_block_tables,
            num_extends=self._block_num_extends(bs),
            for_graph_replay=True,
        )

    def _replays_block(self, base_ctx: ForwardContext) -> bool:
        """Whether this round replays its block draft rather than running it."""
        bs = base_ctx.bs
        if bs not in self._block_graphs or base_ctx.num_extends != bs:
            return False
        if base_ctx.global_num_tokens is not None:
            return False
        shard = base_ctx.query_shard
        if shard is not None and shard.size > 1:
            return False
        if not self._block_graph_engaged:
            self._block_graph_engaged = True
            logger.info(
                "drafter prefill graph ENGAGED: block draft at "
                f"{base_ctx.input_num_tokens} tokens, {bs} requests"
            )
        return True

    def _prepare_proposal_sampling(
        self, accept_lengths: torch.Tensor, *, num_extends: int
    ) -> None:
        if self.draft_sampler is not None:
            self.draft_sampler.prepare_round(accept_lengths, num_extends=num_extends)

    @nvtx_range("drafter:dflash", color="purple")
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if self.target_model is None:
            raise RuntimeError("DFLASH drafter is not bound to a target model.")

        self._prepare_proposal_sampling(
            accept_lengths, num_extends=base_ctx.num_extends
        )
        if base_ctx.target_capture_sink is self and not self._context_written:
            raise RuntimeError(
                "DFLASH armed the capture sink, but the target never handed "
                "over its last tap."
            )
        if not self._context_written:
            self._update_native_cache_from_target(
                base_ctx, logits_output, accept_lengths
            )
        bs = base_ctx.bs
        current_tokens = self.block_ids_buf[:bs, 0]
        if base_ctx.num_extends == 0:
            history = self.attn_backend.draft_history_view()
            max_draft_prefix = history.max_tokens - self.draft_query_width
            dflash_prepare_decode(
                output_tokens=output_tokens,
                accept_lengths=accept_lengths[:bs],
                req_pool_indices=self.input_buffers.req_pool_indices_buf[:bs],
                valid_cache_lengths=self.runtime_states.valid_cache_lengths,
                draft_seq_lens=self.draft_seq_lens_buf[:bs],
                block_end_lens=self.draft_block_end_lens_buf[:bs],
                block_ids=self.block_ids_buf[:bs],
                block_positions=self.block_positions_buf[:bs],
                verify_width=self.spec_num_tokens,
                draft_query_width=self.draft_query_width,
                max_draft_prefix=max_draft_prefix,
            )
            return self._draft_native(current_tokens, prepared=True, base_ctx=base_ctx)

        self._current_tokens_from_output(
            output_tokens,
            accept_lengths,
            base_ctx.num_extends,
            self.spec_num_tokens,
            out=current_tokens,
        )
        if self._replays_block(base_ctx):
            self._stage_block(bs)
            graph = self._block_graphs[bs]
            with active_forward(graph.ctx):
                graph.capture.replay()
            return self.next_tokens_buf[:bs]
        return self.draft(current_tokens, base_ctx=base_ctx)
