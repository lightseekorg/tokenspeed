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

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.kvcache.triton import (
    LatentPlanes,
    check_mla_latent_geometry,
    mla_latent_norm_rope_scatter,
)
from tokenspeed_kernel.ops.sampling.cute_dsl import (
    DistArgmaxState,
)
from tokenspeed_kernel.ops.sampling.cute_dsl import distributed_argmax as _dist_argmax
from tokenspeed_kernel.ops.sampling.cute_dsl import (
    supports_dist_argmax_shape as _supports_dist_argmax_shape,
)
from typing_extensions import override

from tokenspeed.runtime.distributed.comm_backend.registry import get_global_backend
from tokenspeed.runtime.distributed.comm_manager import dp_group_row_counts
from tokenspeed.runtime.distributed.comm_ops import (
    all_gather,
    all_gather_single,
    token_all_gather_rows,
)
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
from tokenspeed.runtime.execution.drafter.base import (
    EXTEND_DECODE_MAX_REQUESTS,
    EXTEND_DECODE_SERIES,
    BaseDrafter,
    DrafterExtendCapture,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    _dist_argmax_vetoed,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.model_loader.weight_utils import bind_or_copy
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.common import maybe_inference_mode
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.spec_block_geometry import (
    read_checkpoint_block_size,
    validate_block_widths,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.memory_delta import MemoryDeltaObserver
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend

logger = get_colorful_logger(__name__)


def _load_npu_draft_ops():
    try:
        from tokenspeed_kernel_npu.ops import dflash

        return dflash
    except ImportError:
        return None


def _load_npu_draft_sampling_ops():
    try:
        from tokenspeed_kernel_npu.ops import draft_sampling

        return draft_sampling
    except ImportError:
        return None


@dataclass(frozen=True)
class _BlockGraph:
    """A prefill round's captured block draft and the context it replays under."""

    capture: BreakableCapture
    # The block forward's own context, which its attention breaks read.
    ctx: ForwardContext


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
    spec_algorithm = "DFLASH"
    supports_speculative_sampling = True
    supports_fused_state_publish = True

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

        self.device = torch.device(draft_model_runner.device)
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
        self._greedy_gathered_max: torch.Tensor | None = None
        # Set by wire_target, which binds the embedding.
        self._first_layer_input = "full"
        self._greedy_gathered_ids: torch.Tensor | None = None
        self._greedy_gather_cap = 0
        self._packed_argmax_local_buf: torch.Tensor | None = None
        self._packed_argmax_gather_buf: torch.Tensor | None = None
        self._packed_argmax_cap = 0
        self._proposal_hidden_buf: torch.Tensor | None = None
        self._proposal_hidden_cap = 0
        self._draft_embeds_buf: torch.Tensor | None = None
        self._draft_embeds_cap = 0
        self._pending_publish_indices: torch.Tensor | None = None
        self._published_in_draft: bool = False
        self._draft_tokens_finalized: bool = False
        self._active_publish_ctx: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fused_embed_ctx: tuple[torch.Tensor, int, torch.Tensor | None] | None = (
            None
        )
        self._fused_embed_done: bool = False
        self._shares_dp_head = False
        self._head_max_bs = int(self.input_buffers.max_bs)
        self._init_fused_kv_helper()
        self._init_context_taps()
        # Prefill rounds' block drafts, one graph per request count.
        self._block_graphs: dict[int, _BlockGraph] = {}
        self._block_graph_pool: Any | None = None
        self._block_graph_handoffs: dict[HandoffSlot, torch.Tensor] = {}
        self._block_graph_engaged = False

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        """Arm sampled block drafting under --enable-speculative-sampling.

        Base DFLASH then samples each block row from ``softmax(logits / T)``
        and records the dense q, as the step drafters do; DFlash2 samples its
        walk (sparse q, see its override) and DSpark its Markov steps.

        Args:
            sampling_backend: The executor's verifier.

        Raises:
            ValueError: The flag is on and this drafter proposes greedily, or
                a DFLASH drafter's verifier does not read the q it records.
        """
        if sampling_backend.config.enable_speculative_sampling:
            if not self.supports_speculative_sampling:
                raise ValueError(
                    "--enable-speculative-sampling is not supported by "
                    f"{type(self).__name__}: it proposes a whole block greedily"
                )
            # ServerArgs admits both DFLASH pairings: it validates flags, and
            # which draft this is follows from the loaded checkpoint. The
            # pairing is therefore checked here, against the drafter built for
            # it, rather than guessed from the draft's config.
            if (
                self.spec_algorithm == "DFLASH"
                and sampling_backend.reads_sparse_draft_q()
                != self.records_sparse_draft_q
            ):
                kind = "sparse" if self.records_sparse_draft_q else "dense"
                raise ValueError(
                    f"{type(self).__name__} records a {kind} draft q that "
                    f"{type(sampling_backend).__name__} does not read: a "
                    "DFlash2 draft needs --sampling-backend triton, and a base "
                    "DFLASH draft or a Domino corrector flashinfer, "
                    "flashinfer_full or sonic, unless "
                    "--speculative-rejection-sample-method block, under which "
                    "every DFLASH draft records a dense q"
                )
        # A no-op unless the executor allocated draft_probs (base DFLASH, DSpark).
        super().bind_sampling_backend(sampling_backend)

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
        """Reject a drafter backend that never reads the batch-invariance flag.

        ``--enable-draft-forward-batch-invariant`` is read by the MHA leaf, which
        then selects the batch-invariant decode kernel. A backend that does not
        read it (for example ``trtllm``) launches without error and keeps a
        batch-dependent decode, while the K|V GEMM plan and the per-layer write
        already follow the flag, so the launch would look right.

        Raises:
            ValueError: The flag is on and the backend cannot honour it.
        """
        if not global_server_args_dict["enable_draft_forward_batch_invariant"]:
            return
        if self.attn_backend.supports_draft_forward_batch_invariance:
            return
        backend_name = (
            self.draft_model_runner.server_args.drafter_attention_backend
            or type(self.attn_backend).__name__
        )
        raise ValueError(
            "--enable-draft-forward-batch-invariant needs a drafter attention "
            f"backend that decodes batch-invariantly, but the {backend_name!r} "
            "backend cannot: it either does not read the flag or is pinned to a "
            "kernel solution with no batch-invariant decode leaf (only Triton "
            "has one). Launch with --drafter-attention-backend mha or triton; "
            "the target's --attention-backend sets the drafter's only when the "
            "drafter's is unset."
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
        # Set by prepare_communication; None gathers the shard maxima.
        self._dist_argmax_state: DistArgmaxState | None = None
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
            pin_memory=self.device.type == "cuda",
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
        if (
            self.mask_embedding_partial is not None
            and self.device.type == "npu"
            and _load_npu_draft_ops() is not None
        ):
            self._ensure_draft_embeds_buf(
                self.mask_embedding_partial.dtype, self.device
            )
            if hasattr(self.model, "ensure_residual_buffer"):
                self.model.ensure_residual_buffer(
                    self.input_buffers.max_bs * self.draft_query_width,
                    self.hidden_size,
                    self.mask_embedding_partial.dtype,
                    self.device,
                )

    def arm_state_publish(self, indices: torch.Tensor) -> None:
        """Arm single-kernel state publish inside draft reduction for decode rounds."""
        self._pending_publish_indices = indices
        self._published_in_draft = False

    def consume_published_in_draft(self) -> bool:
        """Return and reset whether draft reduction already published runtime state."""
        published = getattr(self, "_published_in_draft", False)
        self._published_in_draft = False
        return published

    def _alloc_workspace_tensor(
        self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        runner = getattr(self, "draft_model_runner", None)
        saver = getattr(runner, "memory_saver_adapter", None)
        if saver is not None:
            with saver.named_region("workspace"):
                return torch.empty(shape, dtype=dtype, device=device)
        return torch.empty(shape, dtype=dtype, device=device)

    def _ensure_draft_embeds_buf(
        self, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        cap = self.input_buffers.max_bs * self.draft_query_width
        buf = getattr(self, "_draft_embeds_buf", None)
        if (
            buf is None
            or getattr(self, "_draft_embeds_cap", 0) < cap
            or buf.dtype != dtype
            or buf.device != device
        ):
            buf = self._alloc_workspace_tensor((cap, self.hidden_size), dtype, device)
            self._draft_embeds_buf = buf
            self._draft_embeds_cap = cap
        return buf

    def _ensure_proposal_hidden_buf(
        self, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        head_max_bs = getattr(self, "_head_max_bs", self.input_buffers.max_bs)
        cap = head_max_bs * max(self.spec_num_tokens - 1, 1)
        buf = getattr(self, "_proposal_hidden_buf", None)
        if (
            buf is None
            or getattr(self, "_proposal_hidden_cap", 0) < cap
            or buf.dtype != dtype
            or buf.device != device
        ):
            buf = self._alloc_workspace_tensor((cap, self.hidden_size), dtype, device)
            self._proposal_hidden_buf = buf
            self._proposal_hidden_cap = cap
        return buf

    def _ensure_packed_argmax_buffers(
        self, tp_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head_max_bs = getattr(self, "_head_max_bs", self.input_buffers.max_bs)
        max_rows = head_max_bs * max(self.spec_num_tokens - 1, 1)
        cap = tp_size * max_rows
        local_buf = getattr(self, "_packed_argmax_local_buf", None)
        gather_buf = getattr(self, "_packed_argmax_gather_buf", None)
        if (
            local_buf is None
            or gather_buf is None
            or getattr(self, "_packed_argmax_cap", 0) < cap
            or local_buf.device != device
        ):
            local_buf = self._alloc_workspace_tensor((max_rows,), torch.int64, device)
            gather_buf = self._alloc_workspace_tensor((cap,), torch.int64, device)
            self._packed_argmax_local_buf = local_buf
            self._packed_argmax_gather_buf = gather_buf
            self._packed_argmax_cap = cap
        return local_buf, gather_buf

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
        fused_ctx = getattr(self, "_fused_embed_ctx", None)
        if fused_ctx is not None:
            self._fused_embed_ctx = None
            anchor_ids, bs, residual = fused_ctx
            ops = _load_npu_draft_ops()
            if ops is not None:
                embeds_out = self._ensure_draft_embeds_buf(
                    self.mask_embedding_partial.dtype, flat_ids.device
                )[: bs * self.draft_query_width]
                if (
                    self._first_layer_input == "first_rank"
                    and self.model.mapping.dense.tp_rank != 0
                ):
                    ops.dflash_embed_and_init_residual_npu(
                        anchor_ids,
                        self.mask_embedding_partial.unsqueeze(0),
                        self.mask_embedding_partial,
                        embeds_out,
                        residual,
                        0,
                        self.draft_query_width,
                        zero_anchor=True,
                    )
                    self._fused_embed_done = True
                    return embeds_out
                embed = self.embed_tokens
                quant_method = getattr(embed, "quant_method", None)
                if (
                    getattr(embed, "tp_size", 1) == 1
                    and hasattr(embed, "weight")
                    and hasattr(embed, "num_embeddings")
                    and getattr(embed, "num_added_embeddings", 0) == 0
                    and (
                        quant_method is None
                        or type(quant_method).__name__ == "UnquantizedEmbeddingMethod"
                    )
                ):
                    ops.dflash_embed_and_init_residual_npu(
                        anchor_ids,
                        embed.weight,
                        self.mask_embedding_partial,
                        embeds_out,
                        residual,
                        int(embed.num_embeddings),
                        self.draft_query_width,
                        zero_anchor=False,
                    )
                    self._fused_embed_done = True
                    return embeds_out
                anchor_embeds = embed(
                    anchor_ids, reduce_results=self._first_layer_input == "full"
                )
                if (
                    self._first_layer_input == "first_rank"
                    and self.model.mapping.dense.tp_rank != 0
                ):
                    anchor_embeds.zero_()
                ops.dflash_scatter_anchor_embed_and_init_residual_npu(
                    anchor_embeds,
                    self.mask_embedding_partial,
                    embeds_out,
                    residual,
                    self.draft_query_width,
                )
                self._fused_embed_done = True
                return embeds_out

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
        """Keep the target's head layout and size the draft's collective rows."""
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
        self._head_max_bs = int(self.input_buffers.max_bs) * processor.tp_size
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
        # One rank, so no vocabulary gather or row exchange; do_argmax stays
        # off (the draft takes a local argmax over full-vocabulary logits). The
        # config is the replaced processor's: the head is the TARGET's, and the
        # processor slices logits to config.vocab_size.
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

    @override
    def prepare_communication(self) -> None:
        """Prepare the greedy head's distributed argmax; sampling never runs it."""
        if self.draft_sampler is None:
            self._dist_argmax_state = self._probe_dist_argmax_state()

    def _probe_dist_argmax_state(self) -> DistArgmaxState | None:
        """Ask for a drafting state, once the head's shard is a fit for one."""
        head = self.lm_head
        if not isinstance(head, VocabParallelEmbedding):
            return None  # no vocab shard to reduce over
        dtype = head.weight.dtype
        shard = int(head.shard_indices.num_org_elements)
        tp_size = int(self.logits_processor.tp_size)
        if (
            _dist_argmax_vetoed()
            or not 2 <= tp_size <= 32
            or int(head.num_embeddings) != int(head.org_vocab_size)
            or shard * tp_size != int(head.org_vocab_size)
            or not _supports_dist_argmax_shape(shard, dtype, tp_size)
        ):
            return None
        return self.logits_processor.acquire_dist_argmax_state(
            head,
            max_M=self._head_max_bs * max(self.spec_num_tokens - 1, 1),
            # Back-to-back walk rounds carry no cross-rank sync between them,
            # which skip_ping_pong would require.
            skip_ping_pong=False,
            dtype=dtype,
        )

    def _greedy_gather_capacity(self) -> int:
        """Max element count for the greedy head's tensor-parallel all-gather
        scratch: a full ``max_bs`` decode block.

        The greedy head samples the last ``spec_num_tokens - 1`` block
        positions per request and all-gathers them across the TP group, so the
        worst case is ``tp_size * max_bs * (spec_num_tokens - 1)``.
        """
        tp_size = int(self.logits_processor.tp_size)
        return tp_size * self._head_max_bs * max(self.spec_num_tokens - 1, 1)

    def _ensure_greedy_gather_buffers(
        self,
        max_dtype: torch.dtype,
        ids_dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lazily create the greedy all-gather scratch ONCE at its maximum
        capacity, then reuse it in place for every batch size.

        Sizing to the max ``max_bs`` block (rather than growing per batch size)
        is required for CUDA-graph correctness. Graphs are captured for
        increasing batch sizes (``[1, 2, ..., max_bs]``); a buffer grown lazily
        would be freed and reallocated when a larger bs needs more room, leaving
        every smaller-bs graph captured earlier with an
        ``all_gather_single`` recorded against freed memory. On replay
        those small-bs decode steps read garbage (out-of-vocab) draft token ids,
        which flow into the next verify forward's embedding lookup and trigger a
        CUDA illegal memory access. A fixed max-capacity buffer is allocated
        during warmup (before capture) and shared by every captured graph.

        Returns the (max, id) scratch tensors; callers slice ``[:needed]``.
        """
        cap = self._greedy_gather_capacity()
        if (
            self._greedy_gathered_max is None
            or self._greedy_gathered_ids is None
            or self._greedy_gather_cap < cap
            or self._greedy_gathered_max.dtype != max_dtype
            or self._greedy_gathered_max.device != device
            or self._greedy_gathered_ids.dtype != ids_dtype
        ):
            self._greedy_gathered_max, self._greedy_gathered_ids = (
                self._allocate_greedy_gather_buffers(cap, max_dtype, ids_dtype, device)
            )
            self._greedy_gather_cap = cap
        return self._greedy_gathered_max, self._greedy_gathered_ids

    def _allocate_greedy_gather_buffers(
        self,
        capacity: int,
        max_dtype: torch.dtype,
        ids_dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self.draft_model_runner.memory_saver_adapter.named_region("workspace"):
            return (
                torch.empty(capacity, dtype=max_dtype, device=device),
                torch.empty(capacity, dtype=ids_dtype, device=device),
            )

    def _greedy_sample_from_vocab_parallel_head(
        self,
        hidden_states: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        base_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._greedy_argmax_vocab_parallel(
            hidden_states, out=out, base_logits=base_logits
        )

    def _greedy_argmax_vocab_parallel(
        self,
        hidden_states: torch.Tensor,
        out: torch.Tensor | None = None,
        bias_fn: "Callable[[int, int], torch.Tensor] | None" = None,
        base_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shared vocab-parallel greedy argmax primitive.

        ``base_logits`` lets a caller that walks several positions supply the
        org-vocab projection it already computed for all of them at once; only
        the bias and the argmax have to follow the previous token.
        """
        if not hasattr(self.lm_head, "weight") or not hasattr(
            self.lm_head, "shard_indices"
        ):
            # Replicated draft rows: no query shard.
            if base_logits is None:
                metadata = LogitsMetadata(
                    forward_mode=ForwardMode.DECODE, query_shard=None
                )
                base_logits = self.logits_processor._get_logits(
                    hidden_states, self.lm_head, metadata, require_full_vocab=False
                )
            logits = base_logits
            if bias_fn is not None:
                logits = logits + bias_fn(0, int(logits.shape[-1])).to(logits.dtype)
            argmax = torch.argmax(logits, dim=-1)
            if out is not None:
                out.copy_(argmax.view_as(out))
                return out
            return argmax.to(torch.int32)

        shard = self.lm_head.shard_indices
        weight = self.lm_head.weight
        hidden_states = hidden_states.to(weight.dtype)

        num_org = int(shard.num_org_elements)
        num_org_padded = int(shard.num_org_elements_padded)
        num_added = int(shard.num_added_elements)
        org_vocab_start = int(shard.org_vocab_start_index)
        added_vocab_start = int(shard.added_vocab_start_index)

        chunk_len = int(hidden_states.shape[0])
        dist_state = self._dist_argmax_state
        tp_size = int(self.logits_processor.tp_size)
        if (
            num_org > 0
            and num_added == 0
            and bias_fn is None
            and dist_state is None
            and hidden_states.device.type == "npu"
            and (base_logits is None or base_logits.ndim == 2)
            and (ops := _load_npu_draft_sampling_ops()) is not None
        ):
            if base_logits is None:
                if num_org == weight.shape[0]:
                    base_logits = kernel_mm(hidden_states, weight)
                else:
                    base_logits = torch.matmul(hidden_states, weight[:num_org].T)
            local_buf, gathered_buf = self._ensure_packed_argmax_buffers(
                tp_size, hidden_states.device
            )
            local_packed = local_buf[:chunk_len]
            ops.draft_local_argmax_pack_npu(
                base_logits, org_vocab_start, out=local_packed
            )
            if tp_size == 1:
                gathered_view = local_packed.unsqueeze(0)
            else:
                gathered_packed = gathered_buf[: tp_size * chunk_len]
                all_gather_single(
                    gathered_packed,
                    local_packed,
                    self.logits_processor.tp_group,
                )
                gathered_view = gathered_packed.view(tp_size, chunk_len)

            publish_ctx = getattr(self, "_active_publish_ctx", None)
            if publish_ctx is not None:
                block_ids, next_tokens = publish_ctx
                publish_indices = getattr(self, "_pending_publish_indices", None)
                runtime_states = getattr(self, "runtime_states", None)
                can_publish = (
                    publish_indices is not None
                    and runtime_states is not None
                    and not getattr(self, "_shares_dp_head", False)
                    and getattr(self, "draft_sampler", None) is None
                    and int(block_ids.shape[0]) == int(publish_indices.shape[0])
                )
                ops.draft_reduce_and_publish_npu(
                    gathered_view,
                    block_ids,
                    next_tokens,
                    indices=publish_indices if can_publish else None,
                    future_input_map=(
                        runtime_states.future_input_map if can_publish else None
                    ),
                    spec_candidates_ready=(
                        runtime_states.spec_candidates_ready if can_publish else None
                    ),
                )
                self._published_in_draft = can_publish
                self._draft_tokens_finalized = True
                return out if out is not None else next_tokens[:, 1:]

            best_words = gathered_view.max(dim=0).values
            result = (0xFFFFFFFF - (best_words & 0xFFFFFFFF)).to(torch.int32)
            if out is not None:
                out.copy_(result.view_as(out))
                return out
            return result

        if num_org > 0:
            if base_logits is None:
                base_logits = torch.matmul(hidden_states, weight[:num_org].T)
            if bias_fn is not None:
                base_logits = base_logits + bias_fn(org_vocab_start, num_org).to(
                    base_logits.dtype
                )
            if dist_state is not None:
                # Without padding the rank-major index IS the global id.
                _, idx = _dist_argmax(dist_state, base_logits)
                if out is not None:
                    out.copy_(idx.view_as(out))
                    return out
                return idx.to(torch.int32)
            local_max, local_arg = torch.max(base_logits, dim=-1)
        else:
            local_max = torch.full(
                (chunk_len,),
                torch.finfo(weight.dtype).min,
                dtype=weight.dtype,
                device=hidden_states.device,
            )
            local_arg = torch.zeros(
                (chunk_len,), dtype=torch.int64, device=hidden_states.device
            )

        if num_added > 0:
            added_start = num_org_padded
            added_end = num_org_padded + num_added
            added_weight = weight[added_start:added_end]
            added_logits = torch.matmul(hidden_states, added_weight.T)
            if bias_fn is not None:
                added_logits = added_logits + bias_fn(added_vocab_start, num_added).to(
                    added_logits.dtype
                )
            added_max, added_arg = torch.max(added_logits, dim=-1)
            use_added = added_max > local_max
            local_max = torch.where(use_added, added_max, local_max)
            local_arg = torch.where(
                use_added,
                added_arg.to(local_arg.dtype) + num_org_padded,
                local_arg,
            )

        if num_added == 0:
            global_ids = local_arg + org_vocab_start
        else:
            global_ids = torch.empty(
                (chunk_len,), dtype=torch.int64, device=hidden_states.device
            )
            is_base = local_arg < num_org
            global_ids[is_base] = org_vocab_start + local_arg[is_base]
            global_ids[~is_base] = added_vocab_start + (
                local_arg[~is_base] - num_org_padded
            )

        tp_size = int(self.logits_processor.tp_size)
        if tp_size == 1:
            if out is not None:
                out.copy_(global_ids.view_as(out))
                return out
            return global_ids.to(torch.int32)

        needed = tp_size * chunk_len
        gathered_max, gathered_ids = self._ensure_greedy_gather_buffers(
            local_max.dtype, global_ids.dtype, hidden_states.device
        )
        gathered_max = gathered_max[:needed]
        gathered_ids = gathered_ids[:needed]
        all_gather_single(
            gathered_max,
            local_max.contiguous(),
            self.logits_processor.tp_group,
        )
        all_gather_single(
            gathered_ids,
            global_ids.contiguous(),
            self.logits_processor.tp_group,
        )

        gathered_max = gathered_max.view(tp_size, chunk_len)
        gathered_ids = gathered_ids.view(tp_size, chunk_len)
        best_rank = torch.argmax(gathered_max, dim=0).unsqueeze(0)
        result = torch.gather(gathered_ids, 0, best_rank).view(-1)
        if out is not None:
            out.copy_(result.view_as(out))
            return out
        return result.to(torch.int32)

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
        positions = self.input_buffers.positions_buf[: base_ctx.input_num_tokens]
        cache_locs = self._context_cache_locations(base_ctx)
        self._write_native_cache(
            hidden,
            positions,
            cache_locs[: base_ctx.input_num_tokens],
            decode_only=base_ctx.num_extends == 0,
        )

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
        positions = self.input_buffers.positions_buf[: base_ctx.input_num_tokens]
        old_lens = self.runtime_states.valid_cache_lengths.index_select(
            0, req_pool_indices
        ).to(torch.int32)
        # Writers may materialize rejected rows too; only this accepted prefix
        # is visible to the next draft, and later rounds overwrite the rest.
        self.draft_seq_lens_buf[:bs].copy_(
            torch.where(takes > 0, (positions[last_row] + 1).to(torch.int32), old_lens)
        )

    def _accepted_target_rows(
        self, base_ctx: ForwardContext, accept_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return accepted counts and final packed row per request."""
        bs = base_ctx.bs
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

    def _prepare_fused_kv_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Prepare the stacked GQA projection weight for its GEMM."""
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
        if global_server_args_dict["enable_draft_forward_batch_invariant"]:
            # A round takes the stacked write only when no prefill shares it
            # (decode_only), and that write rounds K once where the per-layer write
            # rounds it after the norm and again after the rotation. Left on, a
            # request's cache rows would follow whether another request prefills in
            # its round. Every round takes the per-layer write instead, whose K|V
            # projection DFlashAttention planned at construction.
            logger.info(
                "DFLASH fused KV materialization disabled: "
                "--enable-draft-forward-batch-invariant writes every round's context "
                "through the per-layer path."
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

            self._fused_kv_k_buffers = [
                self.token_to_kv_pool.get_key_buffer(layer.self_attn.attn.layer_id)
                for layer in layers
            ]
            self._fused_kv_v_buffers = [
                self.token_to_kv_pool.get_value_buffer(layer.self_attn.attn.layer_id)
                for layer in layers
            ]

            if self.device.type == "npu":
                kv_buf_dtype = self._fused_kv_k_buffers[0].dtype
                ws_dtype_check = self.draft_model_runner.model.fc.weight.dtype
                if (
                    kv_buf_dtype != ws_dtype_check
                    or ws_dtype_check not in (torch.bfloat16, torch.float16)
                    or head_dim > 512
                    or rotary_dim % 2 != 0
                ):
                    logger.info(
                        "DFLASH fused KV materialization disabled on NPU: "
                        f"cache_dtype={kv_buf_dtype}, weight_dtype={ws_dtype_check}, "
                        f"head_dim={head_dim}, rotary_dim={rotary_dim}."
                    )
                    return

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
        self._tap_planes: torch.Tensor | None = None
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
        if tap_count > 1 and self.device.type == "npu" and _load_npu_draft_ops() is not None:
            self._tap_planes = torch.empty(
                (tap_count, max_tokens, self.hidden_size),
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
        tap_planes = getattr(self, "_tap_planes", None)
        if tap_planes is not None:
            tap_planes[capture_idx, :num_tokens].copy_(hidden)
            if capture_idx != self._tap_count - 1:
                return
            rows = self._tap_rows[:num_tokens]
            ops = _load_npu_draft_ops()
            if ops is not None:
                ops.pack_context_taps_npu(tap_planes, rows, num_tokens)
            else:
                rows.copy_(tap_planes[:, :num_tokens, :].permute(1, 0, 2).reshape(num_tokens, -1))
            self._write_native_cache(
                rows, self._sink_positions, self._sink_cache_locs, decode_only=True
            )
            self._context_written = True
            return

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
        residual = None
        self._fused_embed_done = False
        self._fused_embed_ctx = None
        if (
            self.mask_embedding_partial is not None
            and self.draft_query_width > 1
            and block_ids.device.type == "npu"
            and _load_npu_draft_ops() is not None
        ):
            if hasattr(self.model, "ensure_residual_buffer"):
                residual = self.model.ensure_residual_buffer(
                    bs * self.draft_query_width,
                    self.hidden_size,
                    self.mask_embedding_partial.dtype,
                    block_ids.device,
                )
            self._fused_embed_ctx = (block_ids[:, 0], bs, residual)
        try:
            input_embeds = self._first_layer_embeds(flat_ids)
        finally:
            self._fused_embed_ctx = None
        if self.mask_embedding_partial is not None and not self._fused_embed_done:
            # Row 0 is the anchor; every later row is the mask token.
            input_embeds.view(bs, self.draft_query_width, -1)[:, 1:].copy_(
                self.mask_embedding_partial
            )
            residual = None
        elif not self._fused_embed_done:
            residual = None

        with torch.inference_mode():
            fwd_kwargs = {}
            if residual is not None:
                fwd_kwargs["residual"] = residual
            logits_output = self.draft_model_runner.forward(
                ctx=ctx,
                input_ids=flat_ids,
                positions=block_positions.reshape(-1),
                captured_hidden_states=None,
                input_embeds=input_embeds,
                **fwd_kwargs,
            )

        draft_hidden = logits_output.hidden_states
        if draft_hidden is None:
            raise RuntimeError(
                "Native DFLASH draft model did not return hidden states."
            )
        draft_hidden = draft_hidden.view(bs, self.draft_query_width, self.hidden_size)

        next_tokens = self.next_tokens_buf[:bs]
        return self._sample_native_block(
            draft_hidden, block_ids, next_tokens, base_ctx=base_ctx
        )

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
        processor = self.logits_processor
        group = processor.tp_group
        rows, positions, hidden = draft_hidden.shape
        counts = dp_group_row_counts(
            base_ctx.global_bs, group, group[processor.tp_rank], rows
        )
        total = sum(counts)
        if total == 0:
            return next_tokens
        if self.draft_sampler is not None:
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
                proposal_hidden.transpose(0, 1).reshape(
                    rows * proposal_positions, hidden
                ),
                self.lm_head,
                metadata,
                require_full_vocab=True,
            )
            if rows == 0:
                return next_tokens
            return self._sample_block(
                draft_hidden,
                block_ids,
                next_tokens,
                block_logits=logits.view(proposal_positions, rows, -1),
            )
        backend = get_global_backend()
        gathered_hidden = token_all_gather_rows(
            draft_hidden.view(rows * positions, hidden),
            group,
            [count * positions for count in counts],
            backend=backend,
        )
        gathered_ids = token_all_gather_rows(block_ids, group, counts, backend=backend)
        gathered_tokens = next_tokens.new_empty((total, self.spec_num_tokens))
        self._sample_block(
            gathered_hidden.view(total, positions, hidden),
            gathered_ids,
            gathered_tokens,
        )
        start = sum(counts[: processor.tp_rank])
        next_tokens.copy_(gathered_tokens[start : start + rows])
        return next_tokens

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

    def _sample_block(
        self,
        draft_hidden: torch.Tensor,
        block_ids: torch.Tensor,
        next_tokens: torch.Tensor,
        *,
        block_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample the block draft tokens from the draft hidden states."""
        if self.draft_sampler is None:
            projected = (
                None
                if block_logits is None
                else block_logits.transpose(0, 1).reshape(-1, block_logits.shape[-1])
            )
            if (
                projected is None
                and draft_hidden.device.type == "npu"
                and (ops := _load_npu_draft_ops()) is not None
            ):
                bs = int(draft_hidden.shape[0])
                num_steps = int(draft_hidden.shape[1]) - 1
                if bs > 1 and num_steps > 0:
                    prop_buf = self._ensure_proposal_hidden_buf(
                        draft_hidden.dtype, draft_hidden.device
                    )[: bs * num_steps]
                    proposal_hidden = ops.extract_draft_proposal_hidden_npu(
                        draft_hidden, out=prop_buf
                    )
                else:
                    proposal_hidden = draft_hidden[:, 1:, :].reshape(
                        -1, self.hidden_size
                    )
            else:
                proposal_hidden = draft_hidden[:, 1:, :].reshape(-1, self.hidden_size)
            self._draft_tokens_finalized = False
            self._active_publish_ctx = (block_ids, next_tokens)
            try:
                self._greedy_sample_from_vocab_parallel_head(
                    proposal_hidden,
                    out=next_tokens[:, 1:],
                    base_logits=projected,
                )
            finally:
                self._active_publish_ctx = None
            if not getattr(self, "_draft_tokens_finalized", False):
                next_tokens[:, 0] = block_ids[:, 0]
                next_tokens.clamp_(min=0)
            self._draft_tokens_finalized = False
            return next_tokens
        next_tokens[:, 0] = block_ids[:, 0]
        self._sample_block_from_q(
            draft_hidden, self.draft_sampler, next_tokens, block_logits=block_logits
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

        The rows go through the processor rather than a bare matmul, unlike the
        greedy block: these logits ARE the target head's (``wire_target`` binds
        the target's head and processor; a DFLASH draft has neither of its
        own), so the scale and the softcap that standardize them are the
        target's. The greedy block can skip both because a positive scale and
        the monotone softcap leave the argmax where it is, but they move a
        softmax, and a Muse Spark target's scale is 0.18. (DFlash2 instead
        takes the scale and softcap of its candidate selector's own
        projection, which the head monokernel bakes in.)
        """
        bs = draft_hidden.shape[0]
        num_steps = self.spec_num_tokens - 1
        # Step-major, so each step's logits are one contiguous [bs, V] block.
        if block_logits is None:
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
            block_logits = logits.view(num_steps, bs, logits.shape[-1])
        for step in range(num_steps):
            next_tokens[:, step + 1].copy_(
                sampler.propose(block_logits[step], step=step)
            )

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

    @nvtx_range("drafter:dflash", color="purple")
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        try:
            if self.target_model is None:
                raise RuntimeError("DFLASH drafter is not bound to a target model.")

            if self.draft_sampler is not None:
                self.draft_sampler.prepare_round(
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
                return self._draft_native(
                    current_tokens, prepared=True, base_ctx=base_ctx
                )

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
        finally:
            self._pending_publish_indices = None
