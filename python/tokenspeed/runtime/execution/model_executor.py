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

import contextlib
import gc
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.dsa import dsa_prefill_workspaces
from tokenspeed_kernel.ops.gemm.cublaslt import gdn_projection_warmup
from tokenspeed_kernel.ops.gemm.hipblaslt import (
    hipblaslt_autotune_enabled,
    hipblaslt_online_tuning,
    load_hipblaslt_tuned_solutions,
)
from tokenspeed_kernel.ops.metadata import (
    FrontierNextInputs,
    advance_accepted_frontier,
    expand_block_table_rows,
    fuses_admission_rows,
    publish_point_window,
    stages_packed_prefill_inputs,
)
from tokenspeed_kernel.ops.metadata.ngram import NGramNextInputs, commit_ngram_inputs
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.tuning import (
    autotune,
    autotune_cache_path,
    extra_warmup_forward_rows,
    kernel_warmup,
    load_autotune_cache,
    save_autotune_cache,
    set_autotune_max_num_tokens,
    set_autotune_process_group,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.workspace import (
    register_workspace_region as register_kernel_workspace_region,
)
from tokenspeed_kernel.workspace import (
    set_zeroed_state_region,
)

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.configs.utils import get_rope_parameters
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.engine.gc_hooks import freeze_gc
from tokenspeed.runtime.engine.scheduler_utils import engram_context_len
from tokenspeed.runtime.execution.accept_simulation import (
    ACCEPT_LENGTH_SCALE,
    parse_simulated_accept_length,
    simulated_accept_lengths,
    simulated_output_tokens,
)
from tokenspeed.runtime.execution.breakable_cuda_graph import active_forward
from tokenspeed.runtime.execution.cache_loc_kernel import (
    fused_decode_input_prep_padded,
    gather_decode_input_ids,
)
from tokenspeed.runtime.execution.context import ForwardContext, InputLogprobRows
from tokenspeed.runtime.execution.cudagraph_memory import (
    CapturedLadder,
    ladder_from_plan,
)
from tokenspeed.runtime.execution.drafter import get_drafter_impl
from tokenspeed.runtime.execution.drafter.base import (
    DrafterExtendCapture,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    EagleHarnessConfig,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.execution.input_buffer import (
    InputBuffers,
    has_decode_override,
    is_uniform_decode,
)
from tokenspeed.runtime.execution.memory_delta import MemoryDeltaObserver
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.execution.multimodal_runtime import MultimodalRuntime
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.prefill_graph import (
    PrefillGraph,
    dummy_batch_size,
    get_prefill_token_buckets,
    narrowing_prefill_model,
)
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.slot_state import SlotStateExporter
from tokenspeed.runtime.execution.tree_spec import TreeSpec, TreeSpecConfig
from tokenspeed.runtime.execution.types import (
    DpForwardMetadata,
    ForwardLogprobs,
    InputLogprobPlan,
    ModelExecutionResult,
    NGramInputs,
    RequestHistorySeeds,
    StopCriteria,
)
from tokenspeed.runtime.execution.workspace import workspace_pool
from tokenspeed.runtime.grammar.capturable_grammar import (
    create_grammar_runtime,
    setup_grammar_step,
)
from tokenspeed.runtime.layers.attention.backends.base import (
    resolve_cuda_graph_support,
)
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
    CacheBatchMetadata,
    build_managed_cache_metadata,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (
    TreeVerifyInputs,
)
from tokenspeed.runtime.layers.attention.backends.remote_cache import (
    RemoteCacheAdmission,
)
from tokenspeed.runtime.layers.attention.backends.support import resolve_tree_support
from tokenspeed.runtime.layers.attention.configs.base import is_block_drafter
from tokenspeed.runtime.layers.attention.dsa_recovery import observe_forward_requests
from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    cache_field_layer_id,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    validate_scheduler_config,
    validate_state_checkpoint_in_forward,
)
from tokenspeed.runtime.layers.attention.kv_cache.virtual_blocks import (
    local_page_pairs_by_group,
    local_pages_by_group,
)
from tokenspeed.runtime.layers.hyperconnection import (
    register_workspace_region as register_hc_workspace_region,
)
from tokenspeed.runtime.layers.logits_processor import (
    LogitsProcessorOutput,
    prepare_logits_communication,
)
from tokenspeed.runtime.layers.logits_processor_output import DeferredLogitsOutput
from tokenspeed.runtime.layers.paged_attention import (
    bind_cache_groups,
    check_block_drafter_storage,
)
from tokenspeed.runtime.sampling.backends.base import SamplingBackend
from tokenspeed.runtime.sampling.diagnostics import sample_with_diagnostics
from tokenspeed.runtime.sampling.dp_sampling_config import (
    DpSamplingRuntimeLimits,
    setup_dp_sampling,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (
    DRAFT_REJECT_THRESHOLD,
    SamplingBatchInfo,
    request_vocab_mask,
)
from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch, accepted_path_rows
from tokenspeed.runtime.sampling.utils import (
    gather_token_logprobs_torch,
    top_token_logprobs,
)
from tokenspeed.runtime.utils import get_colorful_logger, is_pin_memory_available
from tokenspeed.runtime.utils.common import maybe_inference_mode
from tokenspeed.runtime.utils.env import envs, global_server_args_dict
from tokenspeed.runtime.utils.hf_transformers_utils import get_context_length
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.server_args import ServerArgs
from tokenspeed.runtime.utils.startup_timing import startup_phase
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed_engine import scheduler
    from tokenspeed_kernel.graph_archive import GraphArchive

    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.moe.source_rows import MoESourceRows
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

logger = get_colorful_logger(__name__)

LOG_MM_TIMING = envs.TOKENSPEED_LOG_MM_TIMING.get()
LOG_SPEC_ACCEPT_LENGTHS = envs.TOKENSPEED_LOG_SPEC_ACCEPT_LENGTHS.get()


def _extra_eager_extend_warmup_tokens(
    config: ModelExecutorConfig, max_num_tokens: int
) -> tuple[int, ...]:
    """Extra kernel row classes that this engine can reach through eager extend."""
    if get_prefill_token_buckets(config) or config.query_shard_size > 1:
        return ()
    return extra_warmup_forward_rows(max_num_tokens)


def _last_packed_token_rows(input_lengths: torch.Tensor) -> torch.Tensor:
    """Locate each request's last row within the scheduler's int32 token budget."""
    return torch.cumsum(input_lengths, dim=0, dtype=torch.int32).sub_(1)


def _record_stream_if_device(tensor: torch.Tensor | None, stream) -> None:
    """Keep a non-slab device tensor alive until ``stream`` finishes reading it."""
    if tensor is not None and tensor.device.type != "cpu":
        tensor.record_stream(stream)


def _sampling_info_for_requests(
    sampling_info: SamplingBatchInfo,
    requests: slice,
    *,
    mask_width: int | None,
    prefill: bool,
) -> SamplingBatchInfo:
    """Select original request parameters and their token-indexed masks."""
    info = sampling_info[requests]
    if mask_width is not None and sampling_info.vocab_mask is not None:
        mask = request_vocab_mask(
            sampling_info.vocab_mask, requests, mask_width=mask_width, prefill=prefill
        )
        info.vocab_mask = mask.contiguous() if prefill else mask
    return info


def _materialize_deferred_logits(logits_output: LogitsProcessorOutput) -> None:
    if (
        isinstance(logits_output, DeferredLogitsOutput)
        and logits_output.next_token_logits is None
    ):
        logits_output.materialize()
        pending_audit = NanGuard.consume_deferred_logits_audit(logits_output)
        if pending_audit is not None:
            pending_audit[0]._audit_logits_eager(logits_output, pending_audit[1])


def _set_sampled_top_logprobs(
    logits_output: LogitsProcessorOutput,
    sampled_rows: LogitsProcessorOutput,
    sampled: torch.Tensor,
    top_k: int,
) -> None:
    """Report each prefill row's ``top_k`` most likely tokens beside its sample.

    ``sampled_rows`` is what the sampler drew from: its ``next_token_logits``
    (any grammar mask already applied in place) and the ``sampled`` tokens'
    ``next_token_logprobs`` the backend wrote. The alternatives are
    ``top_token_logprobs`` of those rows, the prompt rows' top-k arithmetic
    too, most likely first; they go to ``logits_output``. Only eager prefills
    ask (``ForwardContext.sampled_top_k`` is 0 in every captured graph), so no
    graph records this.

    The sampled tokens' logprobs are then replaced in place by the same fp32
    log-softmax gathered at the sampled ids (``gather_token_logprobs_torch``),
    so a position reports one logprob per token from one source: the sampled
    value is its top-k entry bit for bit, exact ties stay ties, and a greedy
    token is the top-k maximum. A backend's own gather (the triton fused
    kernel) can round the last bits differently, which under an exact tie
    put the sampled token below its tied alternative. Rows of a forward
    without a top-k keep the backend's value: no log-softmax is computed for
    them.
    """
    logits = sampled_rows.next_token_logits
    if top_k <= 0 or logits.shape[0] == 0:
        return
    # A grammar can remove every candidate. A forced terminal token on
    # that row has no model mass, as do all its reported alternatives.
    logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    logprobs.masked_fill_(torch.isneginf(logits.amax(dim=-1, keepdim=True)), -torch.inf)
    values, ids = top_token_logprobs(logits, top_k, logprobs=logprobs)
    logits_output.sampled_top_logprobs_val = values
    logits_output.sampled_top_logprobs_idx = ids
    if sampled_rows.next_token_logprobs is not None:
        sampled_rows.next_token_logprobs.copy_(
            gather_token_logprobs_torch(logits, sampled.long(), logprobs=logprobs)
        )


PREFILL_GRAPH_DEFAULT_MAX_TOKENS = 8192


def _resolve_prefill_graph_max_tokens(server_args) -> int:
    """Largest prefill-graph bucket: explicit value, or min(8192, chunk, kv budget).

    Returns 0 on a disaggregated Decode worker, which never executes Prefill,
    or when the MoE all-to-all backend is DeepEP: an extend-shaped forward
    takes DeepEP's normal dispatch, whose per-expert receive counts come back
    to the host, and a host sync cannot be captured.
    """
    if (
        server_args.disaggregation_mode == "decode"
        or server_args.all2all_backend == "deepep"
    ):
        return 0
    if server_args.prefill_graph_max_tokens is not None:
        return int(server_args.prefill_graph_max_tokens)
    cap = PREFILL_GRAPH_DEFAULT_MAX_TOKENS
    if server_args.chunked_prefill_size:
        cap = min(cap, int(server_args.chunked_prefill_size))
    if server_args.max_total_tokens:
        cap = min(cap, int(server_args.max_total_tokens))
    return cap


def _cache_arena_attr(pool, name: str, default):
    """Read one arena attribute off a cache view, tolerating fakes.

    Every production pool is a view onto an arena; test doubles need not be.
    """
    return getattr(getattr(pool, "arena", None), name, default)


def _cache_pool_group_ids(
    pool,
    published_group_ids: tuple[str, ...],
) -> frozenset[str]:
    """Published cache group IDs whose planned fields belong to ``pool``."""
    if not isinstance(pool, CachePool):
        return frozenset(published_group_ids)
    published = set(published_group_ids)
    layers = pool.field_layer_range
    groups = {
        str(field.group_id)
        for field in pool.arena.plan.fields
        if field.group_id in published
        and cache_field_layer_id(field.field_id) in layers
    }
    return frozenset(groups) if groups else frozenset(published_group_ids)


def _autotune_cache_key(
    server_args: ServerArgs,
    model_config: ModelConfig,
) -> dict[str, object] | None:
    """Rank-independent identity for tactics that may safely share a cache.

    Returns None under deterministic numerics, which keep heuristic tactics
    and so must not read a cache that tuned runs wrote.
    """
    if server_args.numerics != "auto":
        return None
    mapping = server_args.mapping
    return {
        "model": model_config.model_path,
        "role": server_args.disaggregation_mode,
        "revision": model_config.revision,
        "architectures": getattr(model_config.hf_config, "architectures", None),
        "quantization": model_config.quantization,
        "dtype": server_args.dtype,
        "moe_backend": str(server_args.moe_backend),
        "attention_backend": str(server_args.attention_backend),
        "attention": (mapping.attn.tp_size, mapping.attn.dp_size),
        "dense": (mapping.dense.tp_size, mapping.dense.dp_size),
        "moe": (mapping.moe.tp_size, mapping.moe.ep_size, mapping.moe.dp_size),
        "linear_attention_tp": mapping.linear_attn.tp_size,
        # Pipeline stages can reuse shape-keyed tactics from a full-model run.
        "speculative_algorithm": server_args.speculative_algorithm,
        "speculative_num_draft_tokens": server_args.speculative_num_draft_tokens,
    }


def select_dspark_context_producer(
    *,
    spec_algo: str | None,
    pp_size: int,
    draft_model: torch.nn.Module | None,
    draft_token_to_kv_pool,
    draft_attn_backend,
):
    """Return the stage's DSpark context producer, or None when nothing is produced.

    A DSpark draft reads target taps that live on several pipeline stages, so
    each stage projects its own during the target forward and the final stage
    writes the draft context; off the pipeline the drafter keeps projecting
    and writing context itself. An MTP (NextN) draft consumes only the last
    stage's captured hidden states, so no stage produces anything for it: the
    executor then captures FULL hidden states for its drafter. EAGLE3 is
    refused here as well as in ``ServerArgs``: its aux taps live on several
    stages and nothing carries them through the stage boundary.

    Args:
        spec_algo: The speculative algorithm, or None without speculation.
        pp_size: Pipeline stage count; a single stage never produces.
        draft_model: The loaded draft model, or None when this stage builds
            none (``pipeline_stage_builds_draft``).
        draft_token_to_kv_pool: The draft cache pool this stage owns, or None.

    Returns:
        A ``DSparkContextProducer`` for a pipeline DSpark draft, else None.

    Raises:
        ValueError: EAGLE3 on the pipeline.
        TypeError: A block drafter (DFLASH/DSPARK) on the pipeline whose model
            cannot produce context across stages; it would draft from one
            stage's taps alone.
    """
    if spec_algo is None or pp_size <= 1:
        return None
    if spec_algo == "EAGLE3":
        raise ValueError(
            "EAGLE3 cannot run on a pipeline: its aux taps live on several "
            "stages and nothing carries them through the stage boundary."
        )
    from tokenspeed.runtime.execution.dspark_context import (
        DSparkContextModel,
        DSparkContextProducer,
    )

    if isinstance(draft_model, DSparkContextModel):
        return DSparkContextProducer(
            draft_model, draft_token_to_kv_pool, attn_backend=draft_attn_backend
        )
    if is_block_drafter(spec_algo, is_draft=True):
        raise TypeError(
            f"{type(draft_model).__name__} cannot produce DSpark context across "
            "pipeline stages."
        )
    return None


@runtime_checkable
class ExtendWarmupModel(Protocol):
    """Additional extend shapes whose kernels the full budget can miss."""

    def extra_extend_warmup_rows(
        self, max_rows: int, kv_dtype: torch.dtype
    ) -> tuple[int, ...]: ...


@runtime_checkable
class MoESourceRowsModel(Protocol):
    @property
    def moe_source_rows(self) -> MoESourceRows | None: ...


@runtime_checkable
class EagerPrefillRowsModel(Protocol):
    """A model that names the eager extend row counts startup must warm."""

    def eager_prefill_warmup_rows(
        self, max_num_tokens: int, max_graph_rows: int
    ) -> tuple[int, ...]: ...


@runtime_checkable
class RopeTableModel(Protocol):
    """A model that sizes its RoPE table itself (Beam's covers the
    speculative pad past the context)."""

    # Positions its precomputed cos/sin table covers; None without one.
    rope_positions: int | None


def warn_past_rope_table(
    model: torch.nn.Module,
    model_config: ModelConfig,
    context_len: int,
    physical_context_len: int,
) -> None:
    """Warn when spec verify can index past the model's RoPE table.

    Spec verify commits positions up to physical_context_len - 1 for a
    finished request lingering one overlap step, and the RoPE kernels read
    the precomputed cos/sin table at those positions. A RopeTableModel
    reports the table it built; any other model's tables are precomputed for
    its derived context length. The values only feed a dead request's garbage
    KV, but the read itself is out of table bounds — warn so the operator can
    lower --max-model-len by the difference.
    """
    if isinstance(model, RopeTableModel):
        table_len = model.rope_positions
        if table_len is None:
            return
    else:
        table_len = get_context_length(model_config.hf_text_config)
    if physical_context_len > table_len:
        role = "draft" if model_config.is_draft_worker else "target"
        logger.warning(
            f"physical context extent {physical_context_len!s} (context_len "
            f"{context_len!s} + spec overshoot "
            f"pad {physical_context_len - context_len!s}) exceeds the "
            f"{table_len!s} positions of the {role} model's rope tables; "
            "positions in the pad index past the precomputed rope tables. "
            "Lower --max-model-len by at least "
            f"{physical_context_len - table_len!s} to stay in bounds.",
        )


def drafter_accept_lengths(
    accept_lengths: torch.Tensor, decode_requests: slice
) -> torch.Tensor:
    """The accepted lengths the drafter continues from.

    A stopped request keeps no token and its drafts are discarded, but the
    drafter still indexes the last accepted position, so each decode
    request's length is at least 1. ``accept_lengths`` is left unchanged.

    Args:
        accept_lengths: ``[bs]`` accepted tokens per request.
        decode_requests: The decode requests' rows.

    Returns:
        A new ``[bs]`` tensor.
    """
    bs = accept_lengths.shape[0]
    if decode_requests.indices(bs) == (0, bs, 1):
        return accept_lengths.clamp_min(1)
    lengths = accept_lengths.clone()
    lengths[decode_requests].clamp_(min=1)
    return lengths


@dataclass
class ModelExecutorConfig:
    """
    Scalar configuration for ModelExecutor.
    Contains only primitive values — no heavy objects.
    Created once via from_server_args() and injected into ModelExecutor.
    """

    # Rank-local graph-padding req-pool index. The C++ scheduler owns real rows
    # 1..max_resident_requests and row 0 is reserved, so this must sit after the
    # scheduler-owned range.
    max_req_pool_size: int
    output_length: int
    enforce_eager: bool
    acl_graph_memory_policy: str
    enable_dp_local_cuda_graph: bool
    prefix_granularity: int
    max_num_seqs: int
    chunked_prefill_size: int
    vocab_size: int
    input_vocab_size: int
    # Logical context limit (user semantics: input validation, max_new_tokens
    # folding, stop checks all key off this).
    context_len: int
    # Physical KV extent: context_len + ServerArgs.spec_context_pad. Spec
    # verify on the overlap scheduler commits up to that pad past context_len
    # for a request that already finished (see _SPEC_OVERSHOOT_SPANS in
    # server_args.py); every buffer/table sized per request must use this.
    physical_context_len: int
    device: str
    gpu_id: int
    global_rank: int
    cudagraph_capture_sizes: list[int] | None
    disable_cuda_graph_padding: bool
    # Children per draft node per step; above 1 the draft is a tree (tree_spec.py).
    spec_topk: int
    max_cudagraph_capture_size: int
    model_is_mrope: bool
    autotune_cache_key: dict[str, object] | None
    # The prefill role of a disaggregated deployment computes prompts only:
    # it never runs a decode/verify step of its own, so the decode graph is
    # never captured there while the prefill graph keeps its ordinary gating.
    prefill_only: bool
    # The mirror image: a disaggregated Decode worker, including ordinary
    # TP and attention DP, never executes Prefill. Startup warms Decode.
    decode_only_attention: bool
    # Explicit None selects the minimum request count for each token bucket.
    prefill_graph_capture_batch_sizes: list[int] | None
    # Prompt-logprob gather: how many prompt rows go through the LM head at
    # once (``--input-logprob-chunk-tokens``). Bounds the transient
    # ``[rows, vocab]`` logits; log-softmax is row-local so the value never
    # changes a result.
    input_logprob_chunk_tokens: int
    # --full-vocab-top-k width; the registry selects the normalizer.
    full_vocab_top_k: int
    enable_adaptive_verify: bool
    # Query context parallelism (mapping.attn.qcp_size / qcp_rank): an extend
    # forward's rows are split over the attention TP group and this executor
    # computes shard ``query_shard_rank``; size 1 means every rank computes
    # every row.
    query_shard_size: int
    query_shard_rank: int
    # Sleep/wake (--enable-memory-saver): decode CUDA graphs are captured into
    # the memory saver's ``cuda_graph`` region so a release can free them.
    enable_memory_saver: bool
    enable_nan_detection: bool = False
    disable_autotune: bool = False
    enable_cudagraph_gc: bool = False

    # ====== DP =========
    data_parallel_size: int = 1
    attention_tp_size: int = 1
    # MoE TP x EP group size; with attention_tp_size it tells whether each
    # rank's MegaMoE input is its attention-DP group's whole batch
    # (mega_moe_stages_whole_batches).
    moe_tp_ep_size: int = 1
    world_size: int = 1
    world_group: list[int] | None = None

    # ====== PP (prefill chunk pipeline) =========
    pp_size: int = 1
    pp_rank: int = 0
    pp_group: tuple[int, ...] | None = None

    # ====== SPEC =========
    spec_algo: str | None = None
    # EAGLE-Harness drafting (EAGLE4 with --speculative-exec-mode >= 0), else None.
    eagle_harness: EagleHarnessConfig | None = None
    spec_num_steps: int | None = None
    # Verify window width: spec_num_steps + 1 for a chain, the tree's node budget otherwise.
    spec_num_tokens: int | None = None
    overlap_schedule_depth: int = 0
    dp_sampling: bool = False
    dp_sampling_min_bs: int | None = None

    # ====== GRAMMAR =========
    # "none" disables all grammar handling; otherwise the backend name
    # (currently only "xgrammar" is implemented).
    grammar_backend: str = "xgrammar"
    # Force the synchronous eager grammar fallback even on CUDA. For
    # parity-testing the captured-grammar path.
    disable_capturable_grammar: bool = False

    # ====== PREFILL CUDA GRAPH (breakable) =========
    disable_prefill_graph: bool = False
    # Opt-in: > 0 enables the prefill graph and caps the largest token bucket.
    prefill_graph_max_tokens: int = 0
    # Explicit bucket list overriding the ladder (see get_prefill_token_buckets).
    prefill_graph_capture_sizes: list[int] | None = None
    prefill_graph_decoder_capture_token_sizes: list[int] | None = None
    # Opt-in: eager pure extends pad to the inner model's row tile
    # (PrefillGraph.eager_padded_rows).
    enable_eager_prefill_padding: bool = False
    # --enable-layerwise-prefill-graph on a role streaming KV layerwise: the
    # transfer's step counter keeps every replay on the ordinary route, so no
    # inline variant is captured (PrefillGraph.capture_plan).
    prefill_graph_ordinary_only: bool = False
    # The scheduler may give extend rows in-forward State checkpoints
    # (--enable-state-checkpoint-in-forward).
    state_checkpoint_in_forward: bool = False

    @property
    def spec_draft_tree(self) -> bool:
        """Drafts go through the draft-tree path: topk > 1, or EAGLE-Harness chains."""
        return self.spec_topk > 1 or self.eagle_harness is not None

    @staticmethod
    def from_server_args(
        server_args: ServerArgs,
        model_config: ModelConfig,
        model: torch.nn.Module,
        max_req_pool_size: int,
        gpu_id: int,
        global_rank: int,
        prefix_granularity: int,
        overlap_schedule_depth: int = 0,
    ) -> ModelExecutorConfig:
        output_length = (
            server_args.speculative_num_draft_tokens
            if server_args.speculative_algorithm
            else 1
        )
        rope_parameters = get_rope_parameters(model_config.hf_text_config)
        model_is_mrope = bool(rope_parameters and "mrope_section" in rope_parameters)

        warn_past_rope_table(
            model,
            model_config,
            model_config.context_len,
            model_config.context_len + server_args.spec_context_pad,
        )

        # User intent only; backend-imposed graph restrictions are declared on
        # the backend classes (cuda_graph_support) and resolved in
        # ModelExecutor.__init__ once the backend instances exist.
        disable_prefill_graph = bool(server_args.disable_prefill_graph)
        decoder_sizes = server_args.prefill_graph_decoder_capture_token_sizes
        if decoder_sizes and narrowing_prefill_model(model) is None:
            raise ValueError(
                "--prefill-graph-decoder-capture-token-sizes requires a narrowing prefill model"
            )

        return ModelExecutorConfig(
            max_req_pool_size=max_req_pool_size,
            output_length=output_length,
            enforce_eager=server_args.enforce_eager,
            enable_dp_local_cuda_graph=server_args.enable_dp_local_cuda_graph,
            prefix_granularity=prefix_granularity,
            max_num_seqs=server_args.max_num_seqs,
            chunked_prefill_size=server_args.chunked_prefill_size,
            vocab_size=model_config.vocab_size,
            input_vocab_size=model_config.input_vocab_size,
            context_len=model_config.context_len,
            physical_context_len=(
                model_config.context_len + server_args.spec_context_pad
            ),
            device=server_args.device,
            gpu_id=gpu_id,
            global_rank=global_rank,
            cudagraph_capture_sizes=server_args.cudagraph_capture_sizes,
            disable_cuda_graph_padding=server_args.disable_cuda_graph_padding,
            disable_autotune=server_args.disable_autotune,
            autotune_cache_key=_autotune_cache_key(server_args, model_config),
            enable_cudagraph_gc=server_args.enable_cudagraph_gc,
            max_cudagraph_capture_size=server_args.max_cudagraph_capture_size,
            disable_prefill_graph=disable_prefill_graph,
            prefill_graph_max_tokens=_resolve_prefill_graph_max_tokens(server_args),
            prefill_graph_capture_sizes=server_args.prefill_graph_capture_sizes,
            prefill_graph_decoder_capture_token_sizes=decoder_sizes,
            prefill_graph_capture_batch_sizes=server_args.prefill_graph_capture_batch_sizes,
            enable_eager_prefill_padding=server_args.enable_eager_prefill_padding,
            prefill_graph_ordinary_only=server_args.replays_layerwise_prefill_graphs,
            state_checkpoint_in_forward=server_args.writes_state_checkpoints_in_forward,
            model_is_mrope=model_is_mrope,
            prefill_only=server_args.disaggregation_mode == "prefill",
            full_vocab_top_k=server_args.full_vocab_top_k,
            input_logprob_chunk_tokens=server_args.input_logprob_chunk_tokens,
            decode_only_attention=server_args.disaggregation_mode == "decode",
            query_shard_size=server_args.mapping.attn.qcp_size,
            query_shard_rank=server_args.mapping.attn.qcp_rank,
            enable_memory_saver=server_args.enable_memory_saver,
            acl_graph_memory_policy=server_args.acl_graph_memory_policy,
            data_parallel_size=server_args.mapping.attn.dp_size,
            attention_tp_size=server_args.mapping.attn.tp_size,
            moe_tp_ep_size=server_args.mapping.moe.tp_ep_size,
            world_size=server_args.mapping.world_size,
            world_group=server_args.mapping.world_group,
            pp_size=server_args.mapping.pp_size,
            pp_rank=(server_args.mapping.pp_rank if server_args.mapping.has_pp else 0),
            pp_group=(
                server_args.mapping.pp_group if server_args.mapping.has_pp else None
            ),
            spec_algo=server_args.speculative_algorithm,
            eagle_harness=EagleHarnessConfig.from_server_args(
                server_args, model_config
            ),
            spec_num_steps=server_args.speculative_num_steps,
            spec_num_tokens=server_args.speculative_num_draft_tokens,
            enable_adaptive_verify=server_args.enable_adaptive_verify,
            spec_topk=(
                server_args.speculative_eagle_topk
                if server_args.speculative_algorithm
                else 1
            ),
            overlap_schedule_depth=overlap_schedule_depth,
            dp_sampling=server_args.dp_sampling,
            dp_sampling_min_bs=server_args.dp_sampling_min_bs,
            enable_nan_detection=server_args.enable_nan_detection,
            grammar_backend=server_args.grammar_backend,
            disable_capturable_grammar=server_args.disable_capturable_grammar,
        )


def _create_decode_inputs(
    saver: TorchMemorySaverAdapter,
    buffers: InputBuffers,
    *,
    model_is_mrope: bool,
    draft_uses_mrope: bool,
) -> tuple[torch.Tensor, MultimodalRuntime]:
    with saver.named_region("executor_inputs"):
        sentinel = torch.tensor(-1, device=buffers.device, dtype=torch.int64)
        runtime = MultimodalRuntime(
            model_is_mrope=model_is_mrope,
            input_buffers=buffers,
            device=buffers.device,
            draft_uses_mrope=draft_uses_mrope,
        )
    return sentinel, runtime


class ModelExecutor:
    """
    Orchestrates model forward execution.
    """

    # Class-level defaults for __new__-constructed unit-test stubs; __init__
    # declares and initializes every instance field explicitly.
    _in_graph_decode_refresh_enabled: bool = False
    _steady_decode_key: tuple | None = None
    _published_group_ids: tuple[str, ...] = ()
    _state_group_ids_cached: tuple[str, ...] = ()
    _target_group_ids: frozenset[str] = frozenset()
    _draft_group_ids: frozenset[str] = frozenset()
    _cached_slot_tables_src: Mapping[str, object] | None = None
    _cached_slot_block_tables: BatchBlockTables | None = None
    _cached_merged_target_slots_src: Mapping[str, object] | None = None
    _cached_merged_draft_slots_src: Mapping[str, object] | None = None
    _cached_merged_slot_tables: Mapping[str, object] | None = None

    def __init__(
        self,
        config: ModelExecutorConfig,
        model_runner: ModelRunner,
        attn_backend: AttentionBackend,
        token_to_kv_pool: CachePool,
        sampling_backend: SamplingBackend,
        draft_model_runner: ModelRunner | None = None,
        draft_attn_backend: AttentionBackend | None = None,
        draft_token_to_kv_pool: CachePool | None = None,
    ):
        self.device = config.device
        self.config = config
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=config.enable_memory_saver, device=config.device
        )
        register_kernel_workspace_region(
            partial(self.memory_saver_adapter.named_region, "kernel_state")
        )
        register_hc_workspace_region(self.memory_saver_adapter)
        # Split-K and arrival counters (eager buffers and capture arenas) keep
        # their zeros and addresses across a release.
        set_zeroed_state_region(
            partial(self.memory_saver_adapter.named_region, "kernel_state")
        )
        self.model_runner = model_runner
        self.sampling_backend = sampling_backend
        from tokenspeed_kernel.ops.sampling import FullVocabTopK

        from tokenspeed.runtime.configs.numerics import BLOCKWISE_LOGPROB_ORDERS

        self.full_vocab_topk: FullVocabTopK | None = None
        if config.full_vocab_top_k:
            vocab_block, form = BLOCKWISE_LOGPROB_ORDERS[
                sampling_backend.config.logprob_order
            ]
            self.full_vocab_topk = FullVocabTopK(
                k=config.full_vocab_top_k,
                vocab_block=vocab_block,
                form=form,
                solution=None,
            )
        self.attn_backend = attn_backend
        self.token_to_kv_pool = token_to_kv_pool
        # Every pool runs on the shared cache arena and publishes a runtime
        # contract; the per-group tables travel as CacheBatchMetadata. Fail
        # fast here rather than at the first forward or, worse, a CUDA-graph
        # capture-path assert: an uncovered contract family means a backend
        # that never reads that group's tables.
        validate_scheduler_config(
            attn_backend=attn_backend,
            kv_pool=token_to_kv_pool,
        )
        if config.state_checkpoint_in_forward:
            validate_state_checkpoint_in_forward(
                attn_backend=attn_backend, kv_pool=token_to_kv_pool
            )
        self._cache_runtime_contract = token_to_kv_pool.arena.runtime_contract
        # Read once: scanning every page ID of every forward is a diagnostic.
        self._validate_page_ids: bool = envs.TOKENSPEED_VALIDATE_PAGE_IDS.get()
        self.draft_attn_backend = draft_attn_backend
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self._draft_model_runner = draft_model_runner
        if draft_model_runner is not None and isinstance(
            draft_model_runner.model, RopeTableModel
        ):
            warn_past_rope_table(
                draft_model_runner.model,
                draft_model_runner.model_config,
                config.context_len,
                config.physical_context_len,
            )
        self._draft_final_step_counter = None
        self._pp_wire_logged = False

        max_bs = config.max_num_seqs // max(config.data_parallel_size, 1)

        spec_num_tokens = config.spec_num_tokens if config.spec_algo is not None else 1
        with self.memory_saver_adapter.named_region("executor_inputs"):
            self.input_buffers = InputBuffers(
                max_bs=max_bs,
                max_num_tokens=max(
                    config.chunked_prefill_size, max_bs * config.output_length
                ),
                state_write_padding_pool_index=config.max_req_pool_size,
                device=self.device,
                reads_state_checkpoints=config.state_checkpoint_in_forward,
            )
            # Group-keyed zeroing requests carry scheduler (virtual) block IDs; this
            # rank's position in the KVP group selects the pages it owns.
            self._cache_kvp_rank = model_runner.mapping.attn.kvp_rank
            ngram_context = engram_context_len(model_runner.model_config.hf_text_config)
            if ngram_context and (
                config.pp_size != 1 or config.overlap_schedule_depth > 1
            ):
                raise NotImplementedError(
                    "Engram input history requires PP=1 and in-flight depth <= 1"
                )
            self.input_buffers.init_ngram_buffers(
                ngram_context,
                (
                    model_runner.model.get_ngram_hash_parameters()
                    if ngram_context
                    else None
                ),
                config.input_vocab_size,
            )
        with self.memory_saver_adapter.named_region("runtime_states"):
            self.runtime_states = RuntimeStates(
                req_pool_size=config.max_req_pool_size,
                input_vocab_size=config.input_vocab_size,
                vocab_size=config.vocab_size,
                device=self.device,
                output_length=config.output_length,
            )
            self.runtime_states.init_ngram_state(ngram_context)
            self.runtime_states.init_request_token_history(
                config.physical_context_len
                if model_runner.model_config.requires_request_token_history
                else 0
            )
            # Per row of a forward (sized like InputBuffers.max_bs), whether
            # the device ended its request, and with a complete decode state:
            # the control plane's word for publishing a request's state.
            # Carved from the sampler's packed int32 slab (already inside
            # named_region("runtime_states")) alongside predict, accept_length,
            # and nan_flags so all four ship in one contiguous D2H.
            if isinstance(self.sampling_backend, SamplingBackend):
                self.request_ends = self.sampling_backend.request_ends_view(max_bs)
                nan_flags = self.sampling_backend.nan_flags_view(max_bs)
            elif self.sampling_backend is not None:
                self.request_ends = self.sampling_backend.request_ends_buf[:max_bs]
                nan_flags = None
            else:
                self.request_ends = torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                )
                nan_flags = None
            # Sized like InputBuffers.max_bs so the padded graph-bucket bs fits.
            self.nan_guard = NanGuard.create(
                config.enable_nan_detection,
                max_bs,
                self.device,
                flags=nan_flags,
            )
        self.dspark_context_producer = select_dspark_context_producer(
            spec_algo=config.spec_algo,
            pp_size=config.pp_size,
            draft_model=(
                draft_model_runner.model if draft_model_runner is not None else None
            ),
            draft_token_to_kv_pool=draft_token_to_kv_pool,
            draft_attn_backend=draft_attn_backend,
        )
        if self.config.spec_algo is not None and self._pp_is_last_stage:
            # Model-to-model wiring (shared embed/head, eagle3 capture ids)
            # already happened in create_model_runner, right after both
            # models loaded. Here only the drafter instance is built and
            # wired to the target.
            if config.spec_algo != "DUMMY" and draft_model_runner is None:
                raise ValueError(
                    f"{config.spec_algo} speculative decoding requires a draft model"
                )
            DrafterImpl = (
                get_drafter_impl(config.spec_algo, None)
                if draft_model_runner is None
                else draft_model_runner.drafter_impl
            )
            if DrafterImpl is None:
                raise RuntimeError(f"Unconfigured {config.spec_algo} draft model")
            if config.eagle_harness is not None:
                from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (
                    EagleHarness,
                )

                DrafterImpl = partial(EagleHarness, harness=config.eagle_harness)
            with self.memory_saver_adapter.named_region("runtime_states"):
                self.drafter = DrafterImpl(
                    spec_num_tokens=config.spec_num_tokens,
                    spec_num_steps=config.spec_num_steps,
                    draft_model_runner=draft_model_runner,
                    runtime_states=self.runtime_states,
                    input_buffers=self.input_buffers,
                    attn_backend=draft_attn_backend,
                    token_to_kv_pool=draft_token_to_kv_pool,
                    vocab_size=config.vocab_size,
                )
                self.drafter.bind_memory_saver_adapter(self.memory_saver_adapter)
            self.drafter.wire_target(self.model_runner.model)
            MultimodalRuntime.wire_drafter(
                self.input_buffers, self.model_runner.model_config
            )
        else:
            self.drafter = None
        if (
            self._pp_is_last_stage
            and self.full_vocab_topk is None
            and self.sampling_backend.reads_only_argmax()
            and config.grammar_backend == "none"
        ):
            # The sampler reads only each row's argmax, so the target head can
            # reduce it across vocabulary shards instead of gathering logits.
            self.model_runner.model.logits_processor.fuse_argmax()
        shard_top_k = self.sampling_backend.vocab_shard_top_k()
        self._samples_from_vocab_shard: bool = (
            self._pp_is_last_stage
            and self.full_vocab_topk is None
            and shard_top_k is not None
            and (self.drafter is None or not self.drafter.requires_full_target_logits)
            and self.model_runner.model.logits_processor.keep_sampled_logits_vocab_sharded(
                self.model_runner.model.lm_head,
                self.sampling_backend.supports_vocab_shard,
            )
        )
        self._sampled_logits_dtype: torch.dtype | None = None
        if self._samples_from_vocab_shard:
            logger.info(
                f"Sampled rows stay vocab-sharded: the sampler selects "
                f"{shard_top_k} candidates per shard instead of gathering logits"
            )
        if (
            self._pp_is_last_stage
            and self.drafter is not None
            and self.full_vocab_topk is None
            and not self._samples_from_vocab_shard
            and not self.sampling_backend.config.enable_output_logprobs
            and not self.sampling_backend.config.enable_output_cumulative_probs
        ):
            if self.sampling_backend.supports_deferred_nan_audit:
                self.nan_guard.enable_deferred_logits_audit()
            if self.sampling_backend.supports_untransposed_logits:
                self.model_runner.model.logits_processor.allow_untransposed_decode_logits()
        # After the target's shard decision: a drafter sharded alike records q over its shard.
        self._init_sampled_drafting(config, spec_num_tokens)
        self._simulated_accept_length = parse_simulated_accept_length(
            envs.TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN.get(),
            spec_algorithm=config.spec_algo,
            verify_width=config.output_length,
            draft_tree=config.spec_draft_tree,
        )
        if self._simulated_accept_length is not None:
            logger.info(
                "Simulating speculative acceptance: every verify step keeps "
                f"{self._simulated_accept_length / ACCEPT_LENGTH_SCALE:g} tokens "
                f"per request on average, of up to {config.output_length:d}"
            )

        self.tree_spec: TreeSpec | None = None
        if config.spec_draft_tree:
            self._init_tree_spec(max_bs)

        self.grammar_runtime = create_grammar_runtime(
            grammar_backend=config.grammar_backend,
            disable_capturable=config.disable_capturable_grammar,
            is_nvidia=current_platform().is_nvidia,
            max_bs=max_bs,
            vocab_size=config.vocab_size,
            max_tokens_per_req=spec_num_tokens,
            device=self.device,
        )

        # A backend that defers dense state writes completes them in the
        # decode commit of the forward that ends a request.
        self.attn_backend.bind_request_stop_flags(self.runtime_states.stopped)
        # Each forward row's execution slot; padding rows hold max_bs + 1.
        self.attn_backend.bind_execution_slots(self.input_buffers.execution_slots_buf)
        self._configure_for_pools()

        # Backend-declared CUDA-graph support, AND-composed over the target
        # and draft trees (the decode graph records the whole step, drafter
        # loop included). Startup-time and class-attribute-driven, so every
        # DP rank resolves the same answer.
        graph_support = resolve_cuda_graph_support(attn_backend, draft_attn_backend)

        self.dp_sampling_runtime_config = setup_dp_sampling(
            model=self.model_runner.model,
            sampling_backend=self.sampling_backend,
            requested=self.config.dp_sampling,
            drafter_available=self.drafter is not None,
            limits=DpSamplingRuntimeLimits(
                runtime_vocab_size=self.config.vocab_size,
                max_num_seqs=config.max_num_seqs,
                data_parallel_size=config.data_parallel_size,
                num_tokens_per_req=spec_num_tokens,
                configured_min_bs=self.config.dp_sampling_min_bs,
                device=self.device,
            ),
        )
        self._last_dp_sampling_route_log: (
            tuple[str, int, bool, int, int, bool, int] | None
        ) = None

        self._active_multimodal_context = None
        self._active_positions_override = None
        self._gather_decode_ids_in_forward: bool = torch.device(
            self.device
        ).type == "cuda" and self.input_buffers.can_gather_decode_ids(
            config.grammar_backend, self.capturable_grammar
        )
        self._update_runtime_state_in_forward: bool = False
        self._in_graph_decode_refresh_enabled: bool = False
        self._steady_decode_key: tuple | None = None
        self._published_group_ids: tuple[str, ...] = tuple(
            spec.group_id for spec in self._cache_runtime_contract.group_specs
        )
        self._state_group_ids_cached: tuple[str, ...] = tuple(
            spec.group_id
            for spec in self._cache_runtime_contract.group_specs
            if spec.attn_kind == "state"
        )
        self._target_group_ids: frozenset[str] = _cache_pool_group_ids(
            self.token_to_kv_pool, self._published_group_ids
        )
        self._draft_group_ids: frozenset[str] = (
            _cache_pool_group_ids(
                self.draft_token_to_kv_pool, self._published_group_ids
            )
            if self.draft_attn_backend not in (None, self.attn_backend)
            else frozenset()
        )
        self._cached_slot_tables_src: Mapping[str, object] | None = None
        self._cached_slot_block_tables: BatchBlockTables | None = None
        self._cached_merged_target_slots_src: Mapping[str, object] | None = None
        self._cached_merged_draft_slots_src: Mapping[str, object] | None = None
        self._cached_merged_slot_tables: Mapping[str, object] | None = None

        self._graph_support = graph_support
        self.device_module = torch.get_device_module(self.device)
        if self._pp_is_last_stage:
            prepare_logits_communication(
                self.model_runner.model, max_tokens=max_bs * config.output_length
            )
            if self._draft_model_runner is not None:
                prepare_logits_communication(
                    self._draft_model_runner.model,
                    max_tokens=max_bs * config.output_length,
                )
            if self.drafter is not None:
                self.drafter.prepare_communication()
        # Encoder graphs are installed before KV-cache sizing and retained by
        # the model runner; preserve the executor-level handle for callers.
        self.encoder_graph_wrappers = getattr(
            self.model_runner, "encoder_graph_wrappers", {}
        )

        # Two streams, named once. `default_stream` is the forward thread's
        # own: the cache ops take it by name for their fences and start
        # events, and page zeroing runs here in a plan that has such work.
        # `execution_stream` carries the model launches, the runtime-state
        # writes and every other plan's page zeroing. Dependencies between
        # them are placed by the consumer: each forward waits on the default
        # stream's pending work in its prologue; zeroing and write-back wait
        # on the other stream themselves.
        self.default_stream = self.device_module.default_stream(self.device)
        self.execution_stream = self.device_module.Stream()
        # Dedicated D2H stream on NVIDIA CUDA so output copies run off
        # execution_stream overlapped with the next step's target forward.
        # _d2h_done_event is waited in-graph right before nan_guard.clear_flags
        # and sampling to prevent WAR races on the shared output slab without
        # stalling between steps. Initialized before _build_graph_owners() so
        # enforce_eager's warmup_decode_path() finds all executor streams,
        # events, and multimodal runtime state ready.
        self._d2h_stream: torch.Stream | None = None
        self._outputs_ready_event: object | None = None
        self._d2h_done_event: object | None = None
        if torch.device(self.device).type == "cuda" and current_platform().is_nvidia:
            self._d2h_stream = self.device_module.Stream()
            self._outputs_ready_event = self.device_module.Event()
            self._d2h_done_event = self.device_module.Event(external=True)
            # Materialize the lazy CUDA event handle in the completed state so
            # graph capture records an ExternalEventWait node and the first
            # replay (or startup profiling) never blocks.
            self._d2h_done_event.record(self._d2h_stream)
        # Throttles the mm_timing line inside execute_forward_op; the
        # per-round batch lines have their own counter on the control plane.
        self.log_step = 0
        self._prev_decode_bs: int = 0
        self._sentinel_neg1, self.mm_runtime = _create_decode_inputs(
            self.memory_saver_adapter,
            self.input_buffers,
            model_is_mrope=config.model_is_mrope,
            draft_uses_mrope=self.drafter is not None and self.drafter.draft_uses_mrope,
        )

        # Decode and prefill share this stream across graph rebuilds. Kernels
        # cache scratch by stream, so a new one per rebind retains old buffers.
        self._capture_stream = self.device_module.Stream()
        self._build_graph_owners()

        logger.info("ModelExecutor initialized")

    def _init_tree_spec(self, max_bs: int) -> None:
        """Arm draft-tree speculation: shared tree state, verify leaves, drafter."""
        if (
            self.runtime_states.has_request_token_history
            or self.runtime_states.ngram_accepted_tokens is not None
        ):
            raise NotImplementedError(
                "draft trees write verify-window tokens in node order; a target that "
                "reads request token or n-gram history needs them along the accepted path"
            )
        if not self.sampling_backend.supports_tree_verify:
            raise NotImplementedError(
                f"{type(self.sampling_backend).__name__} cannot verify draft trees; "
                "use --sampling-backend greedy, triton or flashinfer"
            )
        if self.draft_attn_backend is self.attn_backend:
            raise NotImplementedError(
                "draft trees bind verify and lanes on distinct target and draft backends"
            )
        resolve_tree_support(self.attn_backend, self.draft_attn_backend)
        config = self.config
        # Tree state and the drafter's tree buffers (bind_tree) persist
        # across memory saver releases, as the drafter itself does.
        with self.memory_saver_adapter.named_region("runtime_states"):
            self.tree_spec = TreeSpec(
                TreeSpecConfig(
                    topk=config.spec_topk,
                    num_steps=config.spec_num_steps,
                    num_nodes=config.spec_num_tokens,
                ),
                max_bs=max_bs,
                device=torch.device(self.device),
            )
            self.runtime_states.init_draft_trees(config.spec_num_tokens)
            self.attn_backend.bind_tree_verify(
                TreeVerifyInputs(
                    self.tree_spec.mask_buf,
                    config.spec_num_tokens,
                    parent=self.tree_spec.parent_buf,
                )
            )
            self.drafter.bind_tree(self.tree_spec)

    def _compact_accepted_tree(
        self, bs: int, logits_output: LogitsProcessorOutput
    ) -> None:
        """Pack each request's accepted path to the front of its verify window:
        target hidden rows, target KV, and the window positions back to ``vc + i``."""
        tree = self.tree_spec
        path = self.sampling_backend.accepted_path(bs, tree.num_nodes)
        self.attn_backend.compact_verify_window(path)
        tree.compact_rows(
            path,
            logits_output.hidden_states,
            self.input_buffers.positions_buf[: bs * tree.num_nodes],
        )

    def _configure_for_pools(self) -> None:
        """Publish the bound pools to the backends and the model's layers."""
        with self.memory_saver_adapter.named_region("attention_state"):
            self.attn_backend.configure_runtime(
                request_slot_capacity=self.config.max_req_pool_size + 1,
                cache_group_specs=tuple(self.token_to_kv_pool.arena.cache_group_specs),
                cache_group_page_counts=_cache_arena_attr(
                    self.token_to_kv_pool, "cache_group_page_counts", None
                ),
            )
            if self.draft_attn_backend is not None:
                self.draft_attn_backend.configure_runtime(
                    request_slot_capacity=self.config.max_req_pool_size + 1,
                    cache_group_specs=tuple(
                        _cache_arena_attr(
                            self.draft_token_to_kv_pool, "cache_group_specs", ()
                        )
                    ),
                    cache_group_page_counts=_cache_arena_attr(
                        self.draft_token_to_kv_pool, "cache_group_page_counts", None
                    ),
                )

        # Storage is the plan's decision: stamp each attention layer's cache
        # group from the pool and check the group retains what the layer's
        # mask can see. A block drafter additionally borrows the target's
        # full-history group -- it writes at the target's cache locations.
        bind_cache_groups(self.model_runner.model, self.token_to_kv_pool)
        draft_runner = self._draft_model_runner
        if draft_runner is not None and self.draft_token_to_kv_pool is not None:
            bind_cache_groups(draft_runner.model, self.draft_token_to_kv_pool)
            if is_block_drafter(self.config.spec_algo, is_draft=True):
                check_block_drafter_storage(draft_runner.model, self.token_to_kv_pool)

    def _invalidate_steady_decode_state(
        self, *, drop_slot_table_cache: bool = False
    ) -> None:
        """Invalidate batch identity and optionally the pool-bound table views."""
        self._steady_decode_key = None
        if drop_slot_table_cache:
            self._cached_slot_tables_src = None
            self._cached_slot_block_tables = None
            self._cached_merged_target_slots_src = None
            self._cached_merged_draft_slots_src = None
            self._cached_merged_slot_tables = None

    def forget_served_inputs(self) -> None:
        """Return what dummy forwards read to its startup state; call only while no request holds a slot."""
        # Dummy batches index real slots, whose served lengths would place rows past the rope tables.
        self._active_multimodal_context = None
        self._active_positions_override = None
        if isinstance(self, ModelExecutor):
            self._invalidate_steady_decode_state(drop_slot_table_cache=True)
        # A batch that ended mid-prefill leaves it set, and EAGLE captures would skip their later draft steps.
        self.input_buffers.all_extends_mid_chunk = False
        if self.tree_spec is not None:
            # The last step's trees would make every warmup compact shift the positions again.
            self.tree_spec.reset_to_chain()
        self.runtime_states.reset_all_slots()
        if self.drafter is not None:
            self.drafter.on_slots_reset(None)
        if isinstance(self, ModelExecutor) and self.forward_step is not None:
            self.forward_step.reset_decode_step_ctrl()
        # Reset execution slots after the last fill so capture dummy forwards
        # never read served slots.
        self.device_module.current_stream(self.device).wait_stream(
            self.execution_stream
        )
        self.input_buffers.reset_row_slots()
        self.input_buffers.reset_mrope_position_deltas()
        self.input_buffers.mark_tails_dirty()

    def release_graphs(self) -> None:
        """Drop the captured graphs and unfreeze the workspace they pinned.

        A caller that measured a capture releases here before it allocates the
        replacement arena: a captured graph's private pool is not returned by
        empty_cache, so it would still hold memory the new arena and the
        serving capture need. The graphs sit in reference cycles, so the
        collection is what actually drops them; without it empty_cache returns
        0.34 GB less on Qwen3-8B.
        """
        self._invalidate_steady_decode_state(drop_slot_table_cache=True)
        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
        self.forward_step.release_graphs()
        self.prefill_graph.release_graphs()
        if self.drafter is not None:
            self.drafter.release_prefill_graph()
            self.drafter.release_extend_graphs()
            self.drafter.release_round_graphs()
        workspace_pool(self.device).unfreeze()
        gc.collect()

    def set_cache_pool(
        self,
        token_to_kv_pool: CachePool,
        draft_token_to_kv_pool: CachePool | None,
    ) -> None:
        """Take a replacement cache pool the backends are already bound to.

        A construction-time operation, after release_graphs: the backends took
        the pool when it was built, and this republishes what the executor
        holds itself and rebuilds the graph owners for the new arena.
        """
        self.token_to_kv_pool = token_to_kv_pool
        # A rebind publishes a second pool; it gets the same fail-fast check.
        validate_scheduler_config(
            attn_backend=self.attn_backend,
            kv_pool=token_to_kv_pool,
        )
        if self.config.state_checkpoint_in_forward:
            validate_state_checkpoint_in_forward(
                attn_backend=self.attn_backend, kv_pool=token_to_kv_pool
            )
        self._cache_runtime_contract = token_to_kv_pool.arena.runtime_contract
        self._published_group_ids = tuple(
            spec.group_id for spec in self._cache_runtime_contract.group_specs
        )
        self._state_group_ids_cached = tuple(
            spec.group_id
            for spec in self._cache_runtime_contract.group_specs
            if spec.attn_kind == "state"
        )
        self._target_group_ids = _cache_pool_group_ids(
            token_to_kv_pool, self._published_group_ids
        )
        self._draft_group_ids = (
            _cache_pool_group_ids(draft_token_to_kv_pool, self._published_group_ids)
            if self.draft_attn_backend not in (None, self.attn_backend)
            else frozenset()
        )
        self._invalidate_steady_decode_state(drop_slot_table_cache=True)
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        if self.drafter is not None:
            self.drafter.set_cache_pool(draft_token_to_kv_pool)
        if self.dspark_context_producer is not None:
            self.dspark_context_producer.set_cache_pool(draft_token_to_kv_pool)

        self._configure_for_pools()
        self._build_graph_owners()

    def _build_graph_owners(self) -> None:
        """Build the decode and prefill graph owners for the bound pools.

        A graph owner is built for one pool: a rebind releases its graphs and
        replaces it rather than re-pointing it at a new arena.
        """
        runner_cls = (
            self.drafter.decode_step_runner_type(ForwardStepRunner)
            if self.drafter is not None and not self.config.prefill_only
            else ForwardStepRunner
        )
        self.forward_step = runner_cls(
            forward_func=self._forward_step,
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            input_buffers=self.input_buffers,
            config=self.config,
            drafter=self.drafter,
            draft_attn_backend=self.draft_attn_backend,
            draft_token_to_kv_pool=self.draft_token_to_kv_pool,
            capturable_grammar=self.capturable_grammar,
            eager_grammar_buffers=self.eager_grammar_buffers,
            sampling_backend=self.sampling_backend,
            runtime_states=self.runtime_states,
            decode_graph_supported=self._graph_support.decode_graph,
            capture_stream=self._capture_stream,
            moe_source_rows=tuple(
                rows
                for runner in (self.model_runner, self._draft_model_runner)
                if runner is not None
                and isinstance(runner.model, MoESourceRowsModel)
                and (rows := runner.model.moe_source_rows) is not None
            ),
        )
        # Keep _update_runtime_state inside _forward_step (and therefore inside
        # the decode CUDA graph) whenever nothing after graph replay needs the
        # pre-step frontier: GdnPendingState's accept_facts reads pre-step
        # valid_cache_lengths after replay, and DecodeGraphOverlap overlaps the
        # frontier update on execution_stream with the draft tail on round_stream.
        self._update_runtime_state_in_forward = (
            not self.attn_backend.replay_retirement_enabled()
            and self.forward_step.draft_overlap is None
        )
        # Run uniform decode input prep (including M-RoPE decode positions) and
        # slot-indexed metadata refresh inside _forward_step (and therefore
        # inside captured decode graphs) whenever the backend and configuration
        # support it. Evaluated after ForwardStepRunner.__init__ completes
        # attn_backend.init_cuda_graph_state(...) (on both startup and
        # set_cache_pool rebinds) so paged and recurrent state tables are ready.
        self._in_graph_decode_refresh_enabled = (
            self._gather_decode_ids_in_forward
            and not self.config.prefill_only
            and self.forward_step.draft_overlap is None
            and not self._compact_decode_group_ids()
            and self.forward_step.supports_in_graph_decode_refresh(
                validate_page_ids=self._validate_page_ids,
                draft_tree=self.tree_spec is not None,
            )
        )
        self.forward_step.in_graph_decode_refresh_enabled = (
            self._in_graph_decode_refresh_enabled
        )
        # Breakable prefill (extend) CUDA graphs, the extend-mode analogue of
        # the decode wrapper above; borrows the decode capture stream so all
        # graphs share one mempool-reuse domain. Built before the eager warmup
        # below: warmup runs _forward_step, which selects prefill buckets
        # through this owner on every target forward.
        self.prefill_graph = PrefillGraph(
            model_runner=self.model_runner,
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            input_buffers=self.input_buffers,
            config=self.config,
            memory_saver_adapter=self.memory_saver_adapter,
            drafter=self.drafter,
            graph_supported=self._graph_support.prefill_graph,
        )

        # Eager warmup can be DP-asymmetric; prewarm RSAG under uniform dummy inputs.
        # The prefill role never decodes: a DECODE-shaped dummy would need the
        # verify scratch it does not allocate, and its ranks initialize lazy
        # collectives together on their first prefill round instead.
        if self.config.enforce_eager and not self.config.prefill_only:
            logger.info("Prewarming Triton RSAG communication states")
            self.forward_step.warmup_decode_path(batch_sizes=(1,), graph_phase=True)
            logger.info("Finished prewarming Triton RSAG communication states")

        # Prompt (input) logprobs need the LM head to score every prompt row:
        # one activation row per input token, which a model that narrows its
        # prefill rows (NarrowingPrefillModel) does not keep. The last pipeline
        # stage scores them and the commit path broadcasts the result to the
        # other stages with the sampled tokens. Decided here, once, so the
        # ingress refuses such requests instead of the data plane finding out.
        self.supports_prompt_logprobs: bool = (
            narrowing_prefill_model(self.model_runner.model) is None
        )

    def capture_graphs(
        self,
        *,
        entries: int | None,
        observer: MemoryDeltaObserver,
        prefill_archive: GraphArchive | None = None,
    ) -> None:
        """Pin the workspace, then capture the graphs.

        A step of its own, so the caller decides when the graph owners start
        recording the pools' buffers. Construction has already read the pools
        (validation, configure_runtime, bind_cache_groups and the runners'
        init_cuda_graph_state), so a rebind between the two re-publishes them
        through ``set_cache_pool``. Tuning is a separate step, run once per boot:
        a captured graph keeps the tactic chosen when it was captured, and
        set_autotune_max_num_tokens must be called once per process.
        ``entries`` samples each ladder at the probe's positions; ``None``
        captures every graph.
        """
        if prefill_archive is not None and self.prefill_graph.disable:
            raise ValueError("Graph archives require enabled target prefill graphs")
        workspace_pool(self.device).freeze()
        # Eager and prefill-only boots still validate their managed weights and KV.
        with (
            contextlib.nullcontext()
            if self.forward_step.disable and self.prefill_graph.disable
            else freeze_gc(self.config.enable_cudagraph_gc)
        ):
            if not self.forward_step.disable:
                with startup_phase("graph.capture.decode"):
                    self.forward_step.capture(entries=entries, observer=observer)
            if not self.prefill_graph.disable:
                with startup_phase("graph.capture.prefill"):
                    self.prefill_graph.capture(
                        self.forward_step,
                        entries=entries,
                        observer=observer,
                        prefill_archive=prefill_archive,
                    )
                # Only a drafter that declared the ladder gets a window to fill.
                if self.captures_drafter_prefill_graph:
                    self.drafter.capture_prefill_graph(
                        self.forward_step.stream, observer.measure("prefill:drafter")
                    )
                # The drafter's extend graphs: the entries the projection prices.
                plan = self._drafter_extend_plan()
                if plan:
                    width, dtype = self.prefill_graph.captured_hidden_spec()
                    self.drafter.capture_extend_graphs(
                        DrafterExtendCapture(
                            plan=plan,
                            ladders=self.drafter_extend_ladders(entries),
                            stream=self.forward_step.stream,
                            memory_saver_adapter=self.memory_saver_adapter,
                            num_warmup=self.prefill_graph.num_warmup,
                            target_hidden_width=width,
                            target_hidden_dtype=dtype,
                            prepare_batch=self._prepare_drafter_capture_batch,
                        ),
                        observer=observer,
                    )

        if self.device == "npu" and self.config.enable_memory_saver:
            from tokenspeed.runtime.layers.moe.peer_weights import (
                peer_weights_controller_for,
            )

            models = [("target", self.model_runner.model)]
            if self._draft_model_runner is not None:
                models.append(("draft", self._draft_model_runner.model))
            peer_storages: set[tuple[int, int]] = set()
            for _, model in models:
                controller = peer_weights_controller_for(model)
                if controller is not None:
                    peer_storages.update(controller.vmm_managed_storages())
            self.model_runner.memory_saver_adapter.validate_startup(
                models=models,
                kv_regions=self.token_to_kv_pool.arena.regions,
                graphs=[entry.graph for entry in self.forward_step.graphs.values()],
                peer_storages=frozenset(peer_storages),
            )

    @property
    def captures_drafter_prefill_graph(self) -> bool:
        """Whether this boot records a drafter prefill graph beside the ladders.

        One property because the capture and the projection's entry count have
        to reach the same verdict: declaring a window the capture never fills,
        or filling one that was never declared, both kill the boot inside
        ``_estimate_series``.
        """
        return (
            not self.prefill_graph.disable
            and self.drafter is not None
            and self.drafter.captures_prefill_graph
        )

    def _drafter_extend_plan(self) -> dict[str, list[tuple[int, int]]]:
        """The drafter's extend graphs this boot records, per series.

        Only with the target's prefill graph on and a drafter that can capture
        them in this configuration: the decode steps at each request count from
        1 to ``EXTEND_DECODE_MAX_REQUESTS`` (at most the batch), and a split
        draft's K/V writer over one tile no wider than the largest token
        bucket. The capture and the projection read this one plan, so they
        reach the same verdict.
        """
        if self.prefill_graph.disable or self.drafter is None:
            return {}
        plan = self.drafter.extend_graph_plan(self.prefill_graph.capture_buckets)
        return {series: entries for series, entries in plan.items() if entries}

    @property
    def captures_drafter_extend_graphs(self) -> bool:
        """Whether this boot records drafter extend graphs beside the ladders."""
        return bool(self._drafter_extend_plan())

    def drafter_extend_ladders(self, entries: int | None) -> dict[str, CapturedLadder]:
        """The drafter's extend-graph ladders and the positions ``entries`` samples."""
        return {
            series: ladder_from_plan(graphs, entries)
            for series, graphs in self._drafter_extend_plan().items()
        }

    def _prepare_drafter_capture_batch(self, num_tokens: int, bs: int) -> None:
        """A dummy pure extend for the drafter's capture, its target and draft
        metadata prepared as for a live extend."""
        self.prefill_graph.make_dummy_draft_batch(
            num_tokens, bs, self.draft_attn_backend
        )

    def autotune(self, *, keep_loaded_tactics: bool) -> None:
        """Warm kernels and optionally tune missing tactics.

        A forward reload keeps the tactics already loaded by this process.
        """
        self._warm_kernels(keep_loaded_tactics=keep_loaded_tactics, tune=True)

    def warm_kernels(self) -> None:
        """Warm kernels on the serving stream with the loaded tactics, tuning none.

        For a warm-up after the pools are rebound: it compiles the kernel
        variants the new pools select, but profiles no tactic, since tuning
        workspaces would land outside the memory the rebind reserved.
        """
        self._warm_kernels(keep_loaded_tactics=True, tune=False)

    def _warm_kernels(self, *, keep_loaded_tactics: bool, tune: bool) -> None:
        per_rank_max_batch = max(
            1,
            int(self.config.max_num_seqs)
            // max(int(self.config.data_parallel_size), 1),
        )
        if self.model_runner is None:
            return
        # ROCm: replay this GPU's in-repo tuned BLAS solutions, if any. A
        # process-wide BLAS setting rather than a kernel choice: GEMMs that
        # dispatch to torch.mm replay the listed solutions from here on, in
        # warmup and in graph capture alike. No-op elsewhere.
        load_hipblaslt_tuned_solutions()
        ib = self.input_buffers
        # The one traversal that discovers each operator is shaped like the
        # forwards this engine runs: an extend over the prefill budget, or,
        # on a disaggregated Decode worker, a decode step at the largest batch
        # -- the shape capture records later.
        decode_only = self.config.decode_only_attention
        if decode_only:
            num_tokens = (
                self.forward_step.max_decode_bs * self.forward_step.max_tokens_per_req
            )
        else:
            num_tokens = min(
                ib.input_ids_buf.numel(),
                int(self.config.context_len) * per_rank_max_batch,
            )
            if self.config.chunked_prefill_size > 0:
                num_tokens = min(num_tokens, int(self.config.chunked_prefill_size))
        set_autotune_max_num_tokens(num_tokens)
        cpu_group = None
        if self.config.world_size > 1:
            cpu_group = pg_manager.get_process_group("gloo", self.config.world_group)
        owner_rank = (
            self.config.world_group[0]
            if self.config.world_group
            else self.config.global_rank
        )

        cache_path = (
            autotune_cache_path(self.config.autotune_cache_key)
            if self.config.autotune_cache_key is not None
            else None
        )
        if not keep_loaded_tactics:
            load_autotune_cache(cache_path, cpu_group, owner_rank)

        if self.config.pp_size > 1:
            # These dummy forwards do not perform pipeline stage transfers, so
            # warm sampling kernels on the last pipeline stage with scratch
            # logits instead of waiting for the first served batch.
            if torch.device(self.device).type != "cpu" and self._pp_is_last_stage:
                self._warmup_sampling_with_scratch(
                    warm_prefill=True,
                    warm_verify=self.forward_step.disable
                    and not self.config.prefill_only,
                )
            logger.info("Kernel warmup and tuning skipped under pipeline parallelism")
            return
        tune_mode = tune and not self.config.disable_autotune
        if not self.config.disable_autotune and not tune:
            logger.info("Kernel warmup with the loaded tactics, profiling none")
        elif not tune_mode:
            logger.info("Kernel tactic profiling disabled (--disable-autotune)")

        # One traversal discovers each operator. Its dispatch warms finite
        # compile variants independently of FI, which may also profile tactics.
        # Prefill stays inside the actual buffer/request limits.
        logger.info(
            f"Kernel startup warmup with {num_tokens} "
            f"{'decode' if decode_only else 'prefill'} tokens"
        )

        tic = time.time()
        # Ascend prefill binds workspace state to the stream of its first use,
        # so there the dummy batch runs on the serving stream after the
        # caller's device writes. Elsewhere it stays on the current stream:
        # warming on the serving stream made Kimi-K3.1's 8K prefill chunks
        # about 30% slower on MI350.
        warm_on_serving_stream = current_platform().is_npu
        if warm_on_serving_stream:
            self.execution_stream.wait_stream(
                self.device_module.current_stream(self.device)
            )
        set_autotune_process_group(cpu_group)
        try:
            # Capture later refreshes the metadata created here in place.
            with (
                (
                    self.device_module.stream(self.execution_stream)
                    if warm_on_serving_stream
                    else contextlib.nullcontext()
                ),
                torch.no_grad(),
                kernel_warmup(
                    enabled=True,
                    decode_bounds=(
                        self.forward_step.max_decode_bs,
                        self.config.physical_context_len,
                    ),
                ),
                gdn_projection_warmup(
                    self.forward_step.capture_query_sizes() if tune_mode else ()
                ),
                autotune(tune_mode=tune_mode, tuning_buckets=None, round_up=None),
            ):
                # Dummy forwards must not borrow live Engram history or masks.
                ib.fill_dummy_decode_buffers(
                    batch_size=ib.max_bs, total_tokens=ib.max_num_tokens
                )
                if decode_only:
                    # This role never runs an extend forward; the decode step
                    # reaches the target and, through the speculative forward,
                    # the draft.
                    if self.drafter is not None:
                        self._autotune_draft_experts(num_tokens)
                    self.forward_step.warmup_decode_path(
                        batch_sizes=(self.forward_step.max_decode_bs,),
                        graph_phase=False,
                    )
                else:
                    self._warm_extend(num_tokens)
                    model = self.model_runner.model
                    if isinstance(model, ExtendWarmupModel):
                        for rows in model.extra_extend_warmup_rows(
                            num_tokens, self.token_to_kv_pool.dtype
                        ):
                            self._warm_extend(rows)
                    if self.drafter is not None:
                        self._autotune_draft_experts(num_tokens)
                    # Elsewhere a missing prefill graph mostly means DeepEP,
                    # whose normal dispatch times out on these extends.
                    eager_rows = _extra_eager_extend_warmup_tokens(
                        self.config, num_tokens
                    )
                    model = self.model_runner.model
                    if isinstance(model, EagerPrefillRowsModel) and not eager_rows:
                        max_graph_rows = (
                            0
                            if self.prefill_graph.disable
                            else self.prefill_graph.capture_buckets[-1]
                        )
                        eager_rows = model.eager_prefill_warmup_rows(
                            num_tokens, max_graph_rows
                        )
                    for short in eager_rows:
                        self._warm_extend(short)
                    if self.drafter is not None and not self.config.prefill_only:
                        # Prefill-only roles do not allocate decode/verify scratch.
                        # The draft model is reached through the shared speculative
                        # forward, not model_runner.forward above. One request
                        # per attention TP rank keeps sequence-parallel router
                        # GEMMs nonempty on every peer for FlashInfer's lockstep
                        # distributed tuning; on NVIDIA, server-argument
                        # validation keeps the request cap at least that large.
                        # Other platforms tune no cross-rank collectives, so a
                        # smaller cap bounds the warmup to the decode state.
                        self.forward_step.warmup_decode_path(
                            batch_sizes=(
                                min(
                                    self.config.attention_tp_size,
                                    self.forward_step.max_decode_bs,
                                ),
                            ),
                            graph_phase=False,
                        )
                        if self.drafter.warms_prompt_rounds:
                            self._warm_prompt_rounds()
                    elif not self.config.prefill_only:
                        # Without a drafter, no other step warms decode before
                        # serving. Under kernel warmup, a decode at the maximum
                        # batch also compiles the variants that smaller batches
                        # select. Lookup only: an attention TP peer can receive
                        # no rows, so no peer may enter lockstep tuning here.
                        with autotune(
                            tune_mode=False, tuning_buckets=None, round_up=None
                        ):
                            self.forward_step.warmup_decode_path(
                                batch_sizes=(self.forward_step.max_decode_bs,),
                                graph_phase=False,
                            )
                if (
                    tune
                    and hipblaslt_autotune_enabled()
                    and not self.config.prefill_only
                ):
                    # TOKENSPEED_HIPBLASLT_AUTOTUNE=1: one eager decode step per
                    # captured batch size tunes the dense GEMMs the tuned file
                    # does not list, so capture records the picks. Tuning ends
                    # with the block, before any graph is captured.
                    with hipblaslt_online_tuning():
                        self.forward_step.warmup_decode_path(
                            batch_sizes=tuple(self.forward_step.capture_bs),
                            graph_phase=False,
                        )
                self._warmup_runtime_and_scheduler_kernels()
                if self._samples_from_vocab_shard:
                    self._warmup_vocab_shard_sampling()
        finally:
            set_autotune_process_group(None)

        torch.get_device_module(self.device).synchronize()
        if tune_mode:
            save_autotune_cache(cache_path, cpu_group, owner_rank)

        logger.info(f"Kernel startup warmup finished in {time.time() - tic:.1f}s")

    def _warm_extend(self, num_tokens: int) -> None:
        """One dummy extend of ``num_tokens`` through the target and draft."""
        bs = dummy_batch_size(num_tokens, self.config.context_len)
        ctx = self.prefill_graph.make_dummy_batch(num_tokens, bs)
        logits_output = self._forward_dummy_extend(ctx, num_tokens)
        # Extend warmup never samples live requests, including on
        # prefill-only workers; compile eager prefill sampling kernels on a
        # scratch row so the first live prefill incurs no JIT stall.
        if self.full_vocab_topk is not None:
            with active_forward(ctx):
                _materialize_deferred_logits(logits_output)
                self.full_vocab_topk.prepare(logits_output.next_token_logits)
        if logits_output.next_token_logits is not None:
            self._sampled_logits_dtype = logits_output.next_token_logits.dtype
        self.sampling_backend.warmup_prefill_sampling(logits_output.next_token_logits)
        del logits_output
        if self.drafter is not None:
            self.drafter.warmup_extend(num_tokens)

    def _warm_prompt_rounds(self) -> None:
        """Draft after dummy prompts of one token, at each request count of the
        decode graphs and at one request more. A served round has as many
        requests as prompts end. Kernels compile for ranges of that count, and a
        range can lie between two graph sizes, such as 5 to 7. The bound cache
        limits the counts: a probe arena, or a pool under a small token limit,
        can hold fewer requests than the largest graph.
        """
        most = self.prefill_graph.max_dummy_requests()
        counts = {
            min(count, most)
            for bs in self.forward_step.capture_bs
            for count in (bs, bs + 1)
        }
        hidden = None
        # Lookup only: with fewer requests than ranks an attention TP peer can
        # receive no rows, so no peer may enter lockstep tuning here.
        with autotune(tune_mode=False, tuning_buckets=None, round_up=None):
            for bs in sorted(counts, reverse=True):
                ctx = self.prefill_graph.make_dummy_draft_batch(
                    bs, bs, self.draft_attn_backend
                )
                # The dummy batch leaves the draft's ids unset.
                self.input_buffers.shifted_prefill_ids_buf[:bs].fill_(1)
                if hidden is None:
                    # The largest count's rows serve the others too.
                    hidden = self._forward_dummy_extend(ctx, bs).hidden_states
                shard = ctx.query_shard
                rows = bs if shard is None else shard.local_row_ids.numel()
                ones = torch.ones(bs, dtype=torch.int32, device=self.device)
                with active_forward(ctx):
                    self.drafter.run(
                        base_ctx=ctx,
                        logits_output=LogitsProcessorOutput(
                            next_token_logits=None, hidden_states=hidden[:rows]
                        ),
                        output_tokens=ones,
                        accept_lengths=ones,
                    )

    def _forward_dummy_extend(
        self, ctx: ForwardContext, num_tokens: int
    ) -> LogitsProcessorOutput:
        """The target's forward over the dummy extend that ``ctx`` describes."""
        ib = self.input_buffers
        # The model's rows: the span, or this rank's query shard of
        # it, as on a real extend (_run_target_forward).
        rows = (
            slice(0, num_tokens)
            if ctx.query_shard is None
            else ctx.query_shard.local_row_ids
        )
        positions = (
            ib.mrope_positions_buf[:, rows]
            if self.config.model_is_mrope
            else ib.positions_buf[rows]
        )
        with active_forward(ctx):
            return self.model_runner.forward(
                ctx=ctx,
                input_ids=ib.input_ids_buf[rows],
                positions=positions,
                **self._model_input_kwargs(num_tokens, ctx.bs, rows),
            )

    def _warmup_draft_publish(self, padding_slots: torch.Tensor) -> None:
        """Warm the draft publish of a prefill-only worker.

        Its first completed prompt publishes a proposal outside the prefill
        graph, and no decode warmup reaches that launch.
        """
        if not (self.config.prefill_only and self.runtime_states.point_proposals):
            return
        windows = self.runtime_states.future_input_map
        publish_point_window(
            torch.zeros_like(padding_slots),
            torch.zeros_like(windows[:1]),
            torch.zeros_like(windows[:1]),
            torch.zeros_like(windows[:1, 1:]),
            torch.zeros((1,), dtype=torch.bool, device=windows.device),
            self.runtime_states.vocab_size,
        )

    def _warmup_runtime_and_scheduler_kernels(self) -> None:
        """Warm the kernels the dummy forwards never reach.

        They call the model directly, so input preparation, cache-block
        copies, stop conditions, sampling offsets and n-gram commits first
        run on a served batch; so do the prefill cache reads and selections
        the backend's dummy extends skip. Every launch addresses padding rows,
        the null page or scratch, leaving request and cache state as they are.
        """
        if torch.device(self.device).type == "cpu":
            return
        if not self.config.decode_only_attention:
            # A decode-only role never runs an extend.
            self.attn_backend.warmup_prefill_kernels()
            if self.draft_attn_backend not in (None, self.attn_backend):
                self.draft_attn_backend.warmup_prefill_kernels()
            self._warmup_prefill_index_topk()
        if not self.config.prefill_only:
            # Prefill-only roles never run a decode round.
            self.attn_backend.warmup_decode_kernels()
            if self.draft_attn_backend not in (None, self.attn_backend):
                self.draft_attn_backend.warmup_decode_kernels()

        seen_arenas: set[int] = set()
        for pool in (self.token_to_kv_pool, self.draft_token_to_kv_pool):
            if pool is None:
                continue
            arena = pool.arena
            if id(arena) in seen_arenas:
                continue
            seen_arenas.add(id(arena))
            page_counts = _cache_arena_attr(pool, "cache_group_page_counts", None)
            if not page_counts:
                continue
            # Local page 0 is every group's null page and never holds a live
            # block: copy page 1 onto it, then zero it again.
            copy_pairs = {
                spec.group_id: np.array([[1, 0]], dtype=np.int32)
                for spec in arena.cache_group_specs
                if page_counts.get(spec.group_id, 0) >= 2
            }
            if copy_pairs:
                arena.copy_blocks(copy_pairs)
            zero_pages = {
                spec.group_id: np.array([0], dtype=np.int32)
                for spec in arena.cache_group_specs
                if page_counts.get(spec.group_id, 0) >= 1
            }
            if zero_pages:
                arena.zero_blocks(zero_pages)

        ib = self.input_buffers
        device = torch.device(self.device)
        self.runtime_states.warmup_admission_kernels(ib.state_write_padding_pool_index)
        if not self.config.decode_only_attention and stages_packed_prefill_inputs(
            self.device
        ):
            # Before warmup_kernels, whose padding scrub clears the staged row.
            ib.warmup_packed_prefill(self.runtime_states)
        ib.warmup_kernels(
            self.runtime_states.valid_cache_lengths,
            future_input_map=self.runtime_states.future_input_map,
        )
        expand_block_table_rows(
            torch.tensor([[0, 1, 0, 1, 0]], dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )

        padding_index = ib.state_write_padding_pool_index
        padding_slots = torch.full(
            (1,), padding_index, dtype=torch.int64, device=device
        )
        self._warmup_draft_publish(padding_slots)
        decode_widths = {1}
        if self.drafter is not None:
            decode_widths.add(self.drafter.spec_num_tokens)
        ones_i32 = torch.ones((1,), dtype=torch.int32, device=device)
        ends_scratch = torch.zeros((1,), dtype=torch.int32, device=device)
        for decode_width in sorted(decode_widths):
            # A padding row leaves every slot's stop state and frontier alone.
            self.runtime_states.apply_stop_conditions(
                padding_slots,
                torch.zeros((decode_width,), dtype=torch.int32, device=device),
                ones_i32.clone(),
                ones_i32,
                ones_i32,
                ends_scratch,
                num_extends=0,
                num_prefill_outputs=0,
                decode_width=decode_width,
                padding_index=padding_index,
            )

        self.sampling_backend.warmup_sampling_offsets(
            self.runtime_states.valid_cache_lengths
        )
        if self._pp_is_last_stage:
            self._warmup_sampling_with_scratch(
                warm_prefill=self.config.decode_only_attention,
                warm_verify=self.forward_step.disable and not self.config.prefill_only,
            )

        # The accepted-input commit of _update_runtime_state.
        tail = self.runtime_states.ngram_accepted_tokens
        if tail is not None:
            ngram_next = (
                NGramNextInputs(
                    ones_i32,
                    self.runtime_states.future_input_map,
                    0,
                    1,
                    1,
                )
                if self.drafter is None and self._pp_is_last_stage
                else None
            )
            commit_ngram_inputs(
                padding_slots,
                ones_i32,
                ones_i32,
                ib.input_ids_buf,
                ib.ngram_previous_tokens_buf,
                ib.ngram_token_mask_buf,
                ib.ngram_prefix_buf[:1],
                tail,
                self.runtime_states.ngram_needs_seed,
                self.runtime_states.valid_cache_lengths,
                0,
                padding_index,
                next_inputs=ngram_next,
            )
        else:
            frontier_next = (
                FrontierNextInputs(
                    ones_i32,
                    self.runtime_states.future_input_map,
                    0,
                    1,
                    1,
                )
                if self.drafter is None and self._pp_is_last_stage
                else None
            )
            advance_accepted_frontier(
                padding_slots,
                ib.input_lengths_buf[:1],
                ones_i32,
                self.runtime_states.valid_cache_lengths,
                0,
                padding_index,
                next_inputs=frontier_next,
            )

    def _sampling_warmup_logits_dtype(self) -> torch.dtype:
        """Resolve the actual sampled logits dtype emitted by the target head."""
        if self._sampled_logits_dtype is not None:
            return self._sampled_logits_dtype
        model = self.model_runner.model
        dtype = model.logits_processor.sampled_shard_dtype(model.lm_head)
        if dtype in (torch.bfloat16, torch.float16, torch.float32):
            return dtype
        return self.model_runner.model_config.dtype

    def _warmup_sampling_with_scratch(
        self, *, warm_prefill: bool, warm_verify: bool
    ) -> None:
        """Warm sampling kernels from scratch logits without running a full forward.

        Used on the PP last stage (where model dummy forwards are skipped), on
        decode-only workers that skip ``_warm_extend``, and on eager-only runs
        (``--enforce-eager``) where CUDA graph capture will not compile
        non-default verify variants.
        """
        if (not warm_prefill and not warm_verify) or torch.device(
            self.device
        ).type == "cpu":
            return
        if warm_prefill:
            self.sampling_backend.warmup_sampling_offsets(
                self.runtime_states.valid_cache_lengths
            )
        rows = max(1, self.forward_step.max_tokens_per_req if warm_verify else 1)
        dtype = self._sampling_warmup_logits_dtype()
        vocab_size = self.sampling_backend.config.vocab_size
        scratch_logits = torch.zeros(
            (rows, vocab_size), dtype=dtype, device=self.device
        )
        if warm_prefill:
            self.sampling_backend.warmup_prefill_sampling(scratch_logits)
        if warm_verify:
            self.forward_step.warmup_eager_sampling_variants(scratch_logits)

    def _warmup_prefill_index_topk(self) -> None:
        """Warm the target's sparse prefill index top-k once, on its first
        indexer layer: its DSA layers share the indexer geometry, the index-K
        format and the cache placement."""
        from tokenspeed.runtime.models.glm5 import GlmDsaSparseAttentionMixin

        layer = next(
            (
                module
                for module in self.model_runner.model.modules()
                if isinstance(module, GlmDsaSparseAttentionMixin)
                and module.indexer is not None
            ),
            None,
        )
        if layer is None:
            return
        layer.warmup_prefill_index_topk(
            self.token_to_kv_pool,
            activation_dtype=self.model_runner.model_config.dtype,
            placement=self.attn_backend.cache_placement(layer.attn_mqa),
        )

    def _warmup_vocab_shard_sampling(self) -> None:
        """Compile the sampler's selection from vocabulary shards before serving.

        The dummy forwards sample through no top-k route, and graph capture
        records only one candidate count. The sampler warms each count that
        it can pick on an eager step, for this server's verify window, draft
        q and grammar masks.
        """
        processor = self.model_runner.model.logits_processor
        lm_head = self.model_runner.model.lm_head
        num_tokens_per_req = self.config.output_length
        logits = torch.zeros(
            (num_tokens_per_req, lm_head.num_embeddings_per_partition),
            dtype=processor.sampled_shard_dtype(lm_head),
            device=self.device,
        )
        candidates = torch.zeros(
            (1, num_tokens_per_req),
            dtype=self.input_buffers.input_ids_buf.dtype,
            device=self.device,
        )
        self.sampling_backend.warmup_vocab_shard_sampling(
            processor.sampled_vocab_shard(logits, lm_head),
            candidates,
            draft_q=self.runtime_states.future_draft_q,
            with_vocab_mask=self.config.grammar_backend != "none",
            draft_probs=self.runtime_states.draft_probs,
        )

    def _autotune_draft_experts(self, num_tokens: int) -> None:
        """Warm the draft model's routed-expert kernels inside the startup window.

        The dummy prefill drives the target model only. A draft with its own
        expert geometry (DSpark's 128-expert MoE) is keyed separately by the
        tuner and would otherwise fall back to untuned tactics on every draft
        step. One apply per distinct expert geometry at the prefill token
        count lets the tuner enumerate every smaller bucket, exactly as the
        target's prefill does for the target experts.
        """
        if self.drafter.draft_model_runner is None:
            return
        from tokenspeed.runtime.layers.moe.expert import MoELayer

        tuned: set[tuple] = set()
        for layer in self.drafter.draft_model_runner.model.modules():
            if not isinstance(layer, MoELayer):
                continue
            # All-to-all and MegaMoE plans own collectives sized by the real
            # batch geometry; they have no FlashInfer tactics to tune either.
            if (
                layer.plan["a2a_backend"] == "deepep"
                or layer.plan["solution"] == "mega_moe"
            ):
                continue
            key = (
                layer.plan["apply_kernel_name"],
                layer.hidden_size,
                layer.intermediate_size,
                layer.num_experts,
                layer.top_k,
            )
            if key in tuned:
                continue
            tuned.add(key)
            hidden_states = torch.zeros(
                num_tokens,
                layer.hidden_size,
                dtype=layer.input_dtype,
                device=self.device,
            )
            # Distinct expert ids per token: kernels may reject repeats.
            scores = torch.rand(num_tokens, layer.num_experts, device=self.device)
            topk_weights, topk_ids = torch.topk(scores, layer.top_k, dim=-1)
            topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
            if layer.supports_precomputed_topk:
                kernel_moe_apply(
                    layer.plan,
                    hidden_states,
                    layer,
                    None,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids.to(torch.int32),
                    num_tokens_global=num_tokens,
                    routing_staged=False,
                )
            else:
                kernel_moe_apply(
                    layer.plan,
                    hidden_states,
                    layer,
                    scores.to(torch.float32),
                    num_tokens_global=num_tokens,
                    routing_staged=False,
                )
            logger.info(
                f"Kernel warmup covered draft experts {layer.prefix!s} "
                f"({layer.plan['apply_kernel_name']!s}, {layer.num_experts:d} experts)"
            )

    @property
    def capturable_grammar(self):
        """Captured-graph grammar handle, or None on the eager-fallback path.

        Used by ``_forward_step`` to fence the side-stream grammar fill
        against the captured forward — those calls only make sense for
        the captured flavor of grammar runtime.
        """
        from tokenspeed.runtime.grammar.capturable_grammar import (
            CapturableGrammarExecutor,
        )

        return (
            self.grammar_runtime
            if isinstance(self.grammar_runtime, CapturableGrammarExecutor)
            else None
        )

    @property
    def eager_grammar_buffers(self):
        """Eager-fallback grammar buffer handle, or None on the captured path."""
        from tokenspeed.runtime.grammar.capturable_grammar import (
            EagerGrammarBuffers,
        )

        return (
            self.grammar_runtime
            if isinstance(self.grammar_runtime, EagerGrammarBuffers)
            else None
        )

    def _pp_recv_stage_state(self, num_tokens: int):
        """Receive the upstream stage's boundary bundle (mid-pipeline ranks).

        Geometry comes from the model's wire spec — both sides derive it from
        config + token count, so no metadata crosses the wire. Runs on the
        current (execution) stream; NCCL P2P ops on one communicator match in
        issue order against the upstream sends.
        """
        from tokenspeed.runtime.distributed.comm_ops import pp_recv
        from tokenspeed.runtime.distributed.pp_stage import PPStageState

        spec = self.model_runner.model.model.pp_stage_state_spec(
            num_tokens, torch.device(self.device)
        )
        if not self._pp_wire_logged:
            self._pp_wire_logged = True
            logger.info(
                f"PP stage {self.config.pp_rank:d} recv wire: "
                f"{[(tuple(shape), str(dtype)) for _, shape, dtype in spec]!s}",
            )
        tensors = [
            pp_recv(
                shape,
                dtype,
                torch.device(self.device),
                self.config.pp_rank - 1,
                self.config.pp_group,
            )
            for _, shape, dtype in spec
        ]
        return PPStageState.from_tensors(tensors, [name for name, _, _ in spec])

    def _pp_send_stage_state(self, state) -> None:
        """Send this stage's boundary bundle downstream (non-last ranks)."""
        from tokenspeed.runtime.distributed.comm_ops import pp_send

        tensors = state.tensors()
        if not self._pp_wire_logged:
            self._pp_wire_logged = True
            logger.info(
                f"PP stage {self.config.pp_rank:d} send wire: "
                f"{[(tuple(t.shape), str(t.dtype)) for t in tensors]!s}",
            )
        for tensor in tensors:
            pp_send(tensor, self.config.pp_rank + 1, self.config.pp_group)

    @property
    def draft_model_runner(self) -> ModelRunner | None:
        """The speculative draft's runner, or None without speculation.

        Present on every pipeline stage that loaded draft weights, including
        stages whose ``drafter`` is None (the draft only proposes on the last
        stage). Live weight updates read it to refresh the draft in place.
        """
        return self._draft_model_runner

    @property
    def _pp_is_last_stage(self) -> bool:
        return self.config.pp_rank == self.config.pp_size - 1

    @property
    def _pp_is_first_stage(self) -> bool:
        return self.config.pp_rank == 0

    def run_target_forward(self, ctx: ForwardContext):
        """Execute the target model forward pass for a prepared decode/capture context."""
        return self._run_target_forward(ctx)

    @nvtx_range("target_forward", color="red")
    def _run_target_forward(self, ctx: ForwardContext):
        # The model's rows: the whole packed span, or this rank's shard of it
        # under query context parallelism (its span rows, an index tensor).
        # Every buffer below is the full span on every rank; the model sees
        # its rows.
        rows = (
            slice(0, ctx.input_num_tokens)
            if ctx.query_shard is None
            else ctx.query_shard.local_row_ids
        )
        positions = self._active_positions_override
        if positions is None:
            if self.config.model_is_mrope:
                positions = self.input_buffers.mrope_positions_buf[:, rows]
            else:
                positions = self.input_buffers.positions_buf[rows]
        elif ctx.query_shard is not None:
            positions = positions[..., rows]
        input_ids = self.input_buffers.input_ids_buf[rows]
        model_kwargs = self._model_input_kwargs(ctx.input_num_tokens, ctx.bs, rows)
        # PP mid-pipeline: receive the upstream boundary state and thread it
        # through the model's pp_inbound channel. Pipeline parallelism forces
        # eager (ServerArgs.resolve_disaggregation), so neither graph path
        # below can be active alongside PP.
        if self.config.pp_size > 1 and not self._pp_is_first_stage:
            # The boundary bundle carries the rows this stage computes.
            pp_inbound = self._pp_recv_stage_state(
                ctx.input_num_tokens
                if ctx.query_shard is None
                else ctx.query_shard.local_rows
            )
            output = self.model_runner.forward(
                ctx,
                input_ids,
                positions,
                pp_inbound=pp_inbound,
                **model_kwargs,
            )
            return output
        # Prefill-graph replay when captured for this forward (the decode graph
        # replays one level up: it captures the whole _forward_step).
        mode = ctx.forward_mode
        buckets = self.prefill_graph.select_buckets(
            ctx, self._active_multimodal_context
        )
        if buckets is not None:
            if ctx.query_shard is not None:
                raise RuntimeError(
                    "a sharded extend cannot replay a prefill graph; query context "
                    "parallelism requires --disable-prefill-graph"
                )
            return self.prefill_graph.replay(
                ctx,
                input_ids,
                self._active_multimodal_context,
                buckets=buckets,
                model_kwargs=model_kwargs,
            )
        if (
            mode is not None
            and mode.is_extend()
            and self.config.data_parallel_size == 1
        ):
            padded_rows = self.prefill_graph.eager_padded_rows(
                ctx, self._active_multimodal_context, model_kwargs
            )
            if padded_rows is not None:
                return self.prefill_graph.run_eager_padded(
                    ctx, input_ids, positions, padded_rows
                )
            # The same execution metadata as replay, sized to eager's physical
            # input extent. This neither pads requests nor captures new graphs.
            self.attn_backend.prepare_prefill_metadata(
                ctx.input_num_tokens, ctx.bs, mode, capture=False
            )
        return self.model_runner.forward(
            ctx,
            input_ids,
            positions,
            multimodal_context=self._active_multimodal_context,
            **model_kwargs,
        )

    def _model_input_kwargs(
        self, num_tokens: int, bs: int, rows: slice | torch.Tensor
    ) -> dict[str, object]:
        """Model inputs beyond ids and positions, as views of persistent buffers.

        Every forward call site passes these, so eager, captured and replayed
        forwards read the same storage. ``rows`` are the rows of the packed
        span the model computes (the whole span as a slice, or a query
        shard's span rows): per-row inputs are indexed by them, per-request
        inputs keep the whole batch (a sharded model reads the shard from
        ``ctx.query_shard``).
        """
        # The n-gram history views are per row: hand the model its rows.
        kwargs: dict[str, object] = {
            name: view[rows]
            for name, view in self.input_buffers.ngram_model_kwargs(num_tokens).items()
        }
        if self.runtime_states.has_request_token_history:
            ib = self.input_buffers
            kwargs["request_token_history"] = (
                self.runtime_states.request_token_history_view(
                    req_pool_indices=ib.req_pool_indices_buf[:bs],
                    input_start_offsets=ib.input_start_offsets_buf[: bs + 1],
                    active_request_mask=ib.active_request_mask_buf[:bs],
                )
            )
        return kwargs

    def _finish_decode_verify(
        self,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
        candidates: torch.Tensor,
        row_offset: int,
    ) -> torch.Tensor:
        """Settle the widths decode rows keep, and under simulated acceptance
        the tokens that match them.

        Simulated widths and tokens are written in place, which keeps the
        packed output D2H path. Rows forced to a single-token verify keep
        one token either way.
        """
        rows = accept_lengths.shape[0]
        scaled_length = self._simulated_accept_length
        if scaled_length is None and getattr(
            self.sampling_backend, "force_applied", False
        ):
            return accept_lengths
        if scaled_length is None or rows == 0:
            return self._apply_force_single_token_verify(
                accept_lengths, row_offset, rows
            )
        pool_indices = self.input_buffers.req_pool_indices_buf[
            row_offset : row_offset + rows
        ]
        cache_lengths = self.runtime_states.valid_cache_lengths.index_select(
            0, pool_indices
        )
        kept = self._apply_force_single_token_verify(
            simulated_accept_lengths(cache_lengths, scaled_length),
            row_offset,
            rows,
        )
        tokens = output_tokens.view(rows, -1)
        tokens.copy_(simulated_output_tokens(tokens, candidates, accept_lengths, kept))
        accept_lengths.copy_(kept)
        return accept_lengths

    def _apply_force_single_token_verify(
        self,
        accept_lengths: torch.Tensor,
        row_offset: int,
        row_count: int,
    ) -> torch.Tensor:
        # Capture has no explicit IDs. Every replay reads the live mask.
        if row_count <= 0:
            return accept_lengths
        force_mask = self.input_buffers.force_single_token_verify_buf[
            row_offset : row_offset + row_count
        ]
        return accept_lengths.masked_fill_(force_mask, 1)

    def _decode_candidates(self, ctx: ForwardContext) -> torch.Tensor | None:
        """This step's decode-row candidate window: ``[num_decodes, N]``.

        Decode rows' input ids sit at the tail of ``input_ids_buf`` (prefill
        tokens first), N tokens per request: column 0 the last verified
        token, columns 1.. the draft candidates. Packed target queries retain
        that original window through the drafter's ``verify_candidates`` hook.
        Non-speculative serving is the N == 1 case — a one-column window
        with nothing to accept, which
        verify() resolves to exactly one sampled token (equivalence pinned
        by test_decode_verify_n1_equivalence.py). A persistent-buffer view,
        so the captured sampler reads live ids on every replay.
        """
        num_decodes = ctx.bs - ctx.num_extends
        if num_decodes == 0:
            return None
        if ctx.decode_query_indptr is not None:
            if self.drafter is None:
                raise ValueError("packed verification requires a drafter")
            return self.drafter.verify_candidates_for_context(ctx)
        n = self.config.output_length
        num_prefill_tokens = ctx.input_num_tokens - num_decodes * n
        return self.input_buffers.input_ids_buf[
            num_prefill_tokens : ctx.input_num_tokens
        ].reshape(num_decodes, n)

    def _state_group_ids(self) -> tuple[str, ...]:
        if self._state_group_ids_cached or self._published_group_ids:
            return self._state_group_ids_cached
        return tuple(
            spec.group_id
            for spec in self._cache_runtime_contract.group_specs
            if spec.attn_kind == "state"
        )

    def _compact_decode_group_ids(self) -> frozenset[str]:
        target = self.attn_backend.compact_decode_block_table_groups()
        if not target:
            return frozenset()
        if self.draft_attn_backend not in (None, self.attn_backend):
            target = (
                target & self.draft_attn_backend.compact_decode_block_table_groups()
            )
        # State groups are masked in place on the dense upload; never compact.
        return target - frozenset(self._state_group_ids())

    def _incremental_decode_slot_tables(
        self, forward_op, admission_ids: tuple[int, ...] | None
    ):
        if self.draft_attn_backend in (None, self.attn_backend):
            return (
                self.attn_backend.prepare_incremental_decode_tables(
                    forward_op, admission_ids
                )
                or None
            )
        draft_slots = self.draft_attn_backend.prepare_incremental_decode_tables(
            forward_op, admission_ids
        )
        if (
            self._cached_merged_slot_tables is not None
            and draft_slots is self._cached_merged_draft_slots_src
        ):
            target_slots = self.attn_backend.prepare_incremental_decode_tables(
                forward_op, admission_ids
            )
            if target_slots is self._cached_merged_target_slots_src:
                return self._cached_merged_slot_tables
            target_prepared = True
        else:
            target_slots = None
            target_prepared = False
        has_group_sets = bool(self._target_group_ids or self._draft_group_ids)
        target_groups = (
            self._target_group_ids
            if has_group_sets
            else frozenset(self._published_group_ids)
        )
        draft_groups = (
            self._draft_group_ids
            if has_group_sets
            else frozenset(self._published_group_ids)
        )
        if not target_prepared:
            # Skip target incremental prep (avoiding host-mirror mutation and
            # wasted delta H2D) when no target group can survive the merge:
            # every target group is also owned by the draft backend and draft
            # produced none of them.
            target_can_contribute = bool(target_groups - draft_groups) or (
                bool(draft_slots) and any(gid in draft_slots for gid in target_groups)
            )
            if not target_can_contribute:
                if not draft_slots:
                    return None
            else:
                target_slots = self.attn_backend.prepare_incremental_decode_tables(
                    forward_op, admission_ids
                )
        if not target_slots and not draft_slots:
            return None
        merged: dict[str, object] = {}
        for gid in self._published_group_ids:
            need_target = gid in target_groups
            need_draft = gid in draft_groups
            if not need_target and not need_draft:
                continue
            in_target = target_slots is not None and gid in target_slots
            in_draft = draft_slots is not None and gid in draft_slots
            if need_target and not in_target:
                continue
            if need_draft and not in_draft:
                continue
            merged[gid] = target_slots[gid] if in_target else draft_slots[gid]
        # Removing a shared group can make another owner's set incomplete.
        atomic_groups = (
            *self.attn_backend.atomic_incremental_table_groups(),
            *self.draft_attn_backend.atomic_incremental_table_groups(),
        )
        while atomic_groups:
            before = len(merged)
            for groups in atomic_groups:
                if not groups.issubset(merged):
                    for gid in groups:
                        merged.pop(gid, None)
            if len(merged) == before:
                break
        if not merged:
            return None
        if (
            isinstance(target_slots, MappingProxyType)
            and isinstance(draft_slots, MappingProxyType)
            and all(
                st.row_slots is None and st.row_pages is None for st in merged.values()
            )
        ):
            proxy = MappingProxyType(merged)
            self._cached_merged_target_slots_src = target_slots
            self._cached_merged_draft_slots_src = draft_slots
            self._cached_merged_slot_tables = proxy
            return proxy
        return merged

    @nvtx_range("sampling", color="yellow")
    def _run_sampling(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        ctx: ForwardContext,
        candidates: torch.Tensor | None = None,
    ):
        """Sample and verify, then end each request where the control plane
        ends it: an accepted width is cut at the request's stop token or
        token limit before anything reads it (the state commit, the accepted
        frontier, the drafter, the reported tokens)."""
        drafter = self.drafter
        full_scores = None
        if (
            self.full_vocab_topk is not None
            or self.sampling_backend.config.enable_output_cumulative_probs
        ):
            _materialize_deferred_logits(logits_output)
        if self.full_vocab_topk is not None:
            if (
                logits_output.vocab_shard is not None
                or logits_output.logits_layout_plan is not None
            ):
                raise ValueError(
                    "full-vocabulary top-k requires gathered target logits"
                )
            if (
                logits_output.next_token_logits.shape[0]
                != ctx.output_layout.num_output_tokens
            ):
                raise ValueError(
                    "full-vocabulary logits must match the forward output layout"
                )
            full_scores = self.full_vocab_topk.begin(
                logits_output.next_token_logits,
                defer_head=(
                    ctx.output_layout.num_decodes > 0
                    and ctx.output_layout.decode_width > 1
                ),
            )
            if sampling_info.vocab_mask is None:
                logits_output.logprob_scores = full_scores
        output_tokens, accept_lengths = sample_with_diagnostics(
            logits_output,
            sampling_info,
            ctx.output_layout,
            lambda: self._sample_and_verify(
                logits_output, sampling_info, ctx, candidates
            ),
            enabled=self.sampling_backend.config.enable_output_cumulative_probs,
            # The drafter rewrites its verify outputs before anything reads
            # them, the diagnostic included; the stop conditions below cut
            # what the drafter has the round commit.
            finalize=(
                None
                if drafter is None
                else lambda tokens, lengths: drafter.rewrite_verify_outputs(
                    ctx, tokens, lengths
                )
            ),
        )
        ib = self.input_buffers
        self.runtime_states.apply_stop_conditions(
            ib.state_write_req_pool_indices_buf[: ctx.bs],
            output_tokens,
            accept_lengths,
            ib.input_lengths_buf[: ctx.bs],
            ib.extend_prompt_lens_buf[: ctx.num_extends],
            self.request_ends[: ctx.bs],
            num_extends=ctx.num_extends,
            num_prefill_outputs=ctx.output_layout.num_prefill_outputs,
            decode_width=ctx.output_layout.decode_width,
            padding_index=ib.state_write_padding_pool_index,
        )
        if full_scores is not None:
            prediction_rows = None
            if self.tree_spec is not None and ctx.num_extends == 0:
                prediction_rows = accepted_path_rows(
                    self.sampling_backend.accepted_path(
                        ctx.bs, self.tree_spec.num_nodes
                    )
                )
            full_scores = full_scores.complete_accepted(
                accept_lengths,
                ib.state_write_req_pool_indices_buf[: ctx.bs],
                num_prefill_outputs=ctx.output_layout.num_prefill_outputs,
                num_extends=ctx.num_extends,
                decode_width=ctx.output_layout.decode_width,
                padding_index=ib.state_write_padding_pool_index,
                prediction_rows=prediction_rows,
            )
            packed, sampled = full_scores.pack(
                output_tokens, prediction_rows=prediction_rows
            )
            logits_output.full_vocab_topk = packed
            logits_output.full_vocab_logprobs = sampled
        return output_tokens, accept_lengths

    def _sample_and_verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        ctx: ForwardContext,
        candidates: torch.Tensor | None,
    ):
        """One sampling rule for every batch: prefill rows sample, decode
        rows verify.

        Non-speculative decode is verify's N == 1 case: the one-column
        candidate window accepts nothing and resolves to exactly one sampled
        token through the same pool kernels sample() uses (equivalence
        pinned by test_decode_verify_n1_equivalence.py)."""
        num_extends = ctx.num_extends
        num_decodes = ctx.bs - num_extends
        layout = ctx.output_layout
        num_prefill_outputs = layout.num_prefill_outputs
        # Eager prefills only: 0 in every captured graph.
        sampled_top_k = ctx.sampled_top_k
        if sampled_top_k and logits_output.vocab_shard is not None:
            # The top logprobs read the masked whole rows the sampler draws
            # from, so this eager forward samples from gathered rows.
            logits_output.next_token_logits = logits_output.vocab_shard.full_logits()
            logits_output.vocab_shard = None

        if num_decodes == 0 and num_prefill_outputs == num_extends:
            sampled = self.sampling_backend.sample(logits_output, sampling_info)
            if sampled_top_k:
                _set_sampled_top_logprobs(
                    logits_output, logits_output, sampled[0], sampled_top_k
                )
            return sampled
        if num_extends == 0:
            packed_kwargs = {}
            if ctx.decode_query_indptr is not None:
                if not self.sampling_backend.supports_packed_verify:
                    raise ValueError("sampling backend does not support packed decode")
                packed_kwargs["query_start_loc"] = ctx.decode_query_indptr
            output_tokens, accept_lengths = self.sampling_backend.verify(
                logits_output,
                sampling_info,
                candidates,
                tree=(
                    None
                    if self.tree_spec is None
                    else TreeVerifyBatch(
                        parents=self.tree_spec.parent_buf[:num_decodes],
                        depths=self.tree_spec.depth_buf[:num_decodes],
                        draft_q=self.runtime_states.future_draft_q,
                    )
                ),
                **packed_kwargs,
            )
            accept_lengths = self._finish_decode_verify(
                output_tokens, accept_lengths, candidates, 0
            )
            return output_tokens, accept_lengths

        # Parameters remain request-indexed; logits may omit open prefills.
        _materialize_deferred_logits(logits_output)
        prefill = layout.prefill_slice
        decode_requests = layout.decode_request_slice
        decode_outputs = layout.decode_output_slice
        mask_width = (
            sampling_info.vocab_mask.shape[0] // ctx.bs
            if sampling_info.vocab_mask is not None
            else None
        )
        logits = logits_output.next_token_logits
        shard = logits_output.vocab_shard
        token_ids = logits_output.next_token_ids
        token_parts, length_parts, logprob_parts = [], [], []

        if num_prefill_outputs:
            prefill_out = LogitsProcessorOutput(
                next_token_logits=None if logits is None else logits[prefill],
                next_token_ids=None if token_ids is None else token_ids[prefill],
                vocab_shard=None if shard is None else shard.rows(prefill),
                logprob_scores=(
                    None
                    if logits_output.logprob_scores is None
                    else logits_output.logprob_scores.rows(prefill)
                ),
            )
            tokens, lengths = self.sampling_backend.sample(
                prefill_out,
                _sampling_info_for_requests(
                    sampling_info, prefill, mask_width=mask_width, prefill=True
                ),
            )
            if sampled_top_k:
                _set_sampled_top_logprobs(
                    logits_output, prefill_out, tokens, sampled_top_k
                )
            # verify writes the same backend buffers; snapshot the prefix.
            token_parts.append(tokens.clone() if num_decodes else tokens)
            length_parts.append(lengths.clone() if num_decodes else lengths)
            if prefill_out.next_token_logprobs is not None:
                logprob_parts.append(
                    prefill_out.next_token_logprobs.clone()
                    if num_decodes
                    else prefill_out.next_token_logprobs
                )
        # Empty prefills contribute request lengths, not token storage.
        if num_prefill_outputs < num_extends:
            length_parts.append(
                torch.zeros(
                    num_extends - num_prefill_outputs,
                    dtype=torch.int32,
                    device=(logits if shard is None else shard.logits).device,
                )
            )
        if num_decodes:
            decode_out = LogitsProcessorOutput(
                next_token_logits=None if logits is None else logits[decode_outputs],
                next_token_ids=(
                    None if token_ids is None else token_ids[decode_outputs]
                ),
                vocab_shard=None if shard is None else shard.rows(decode_outputs),
                logprob_scores=(
                    None
                    if logits_output.logprob_scores is None
                    else logits_output.logprob_scores.rows(decode_outputs)
                ),
            )
            tokens, lengths = self.sampling_backend.verify(
                decode_out,
                _sampling_info_for_requests(
                    sampling_info, decode_requests, mask_width=mask_width, prefill=False
                ),
                candidates,
                tree=None,
            )
            lengths = self._finish_decode_verify(
                tokens, lengths, candidates, num_extends
            )
            token_parts.append(tokens)
            length_parts.append(lengths)
            if decode_out.next_token_logprobs is not None:
                logprob_parts.append(decode_out.next_token_logprobs)
        if logprob_parts:
            logits_output.next_token_logprobs = (
                logprob_parts[0]
                if len(logprob_parts) == 1
                else torch.cat(logprob_parts)
            )
        if not token_parts:
            token_parts.append(
                torch.empty(
                    0,
                    dtype=torch.int32,
                    device=(logits if shard is None else shard.logits).device,
                )
            )
        tokens = token_parts[0] if len(token_parts) == 1 else torch.cat(token_parts)
        lengths = length_parts[0] if len(length_parts) == 1 else torch.cat(length_parts)
        return tokens, lengths

    def _log_dp_sampling_route(self, bs: int, ctx: ForwardContext) -> None:
        runtime = self.dp_sampling_runtime_config
        if (
            self.config.global_rank != 0
            or not runtime.enabled
            or runtime.min_bs is None
            or runtime.topology is None
            or ctx.forward_mode is None
            or not ctx.forward_mode.is_decode()
        ):
            return

        use_graph = self.forward_step.can_run(bs=bs, ctx=ctx)
        effective_bs = self.forward_step.padded_bs(bs=bs, ctx=ctx) if use_graph else bs
        tp_size = runtime.topology.tp_size
        bucket_bs = ((effective_bs + tp_size - 1) // tp_size) * tp_size
        dp_sampling = effective_bs >= runtime.min_bs
        route_key = (
            ctx.forward_mode.name,
            bs,
            use_graph,
            effective_bs,
            bucket_bs,
            dp_sampling,
            runtime.min_bs,
        )
        if route_key == self._last_dp_sampling_route_log:
            return
        self._last_dp_sampling_route_log = route_key
        logger.debug(
            f"Batch-DP route: forward_mode={ctx.forward_mode.name.lower()!s} bs={bs:d} "
            f"effective_bs={effective_bs:d} "
            f"use_graph={use_graph!s} bucket_bs={bucket_bs:d} dp_sampling="
            f"{dp_sampling!s} min_bs={runtime.min_bs:d}",
        )

    def _wait_d2h_done(self) -> None:
        """Fence output-slab writes behind the prior step's side-stream D2H."""
        if self._d2h_done_event is not None:
            self.device_module.current_stream(self.device).wait_event(
                self._d2h_done_event
            )

    def _prepare_and_run_target(
        self,
        bs: int,
        ctx: ForwardContext,
    ):
        # Pure-decode in-graph prologue: input prep + metadata refresh +
        # decode input-id gather share one unified path across graph capture,
        # graph replay, and eager decode.
        if (
            self._in_graph_decode_refresh_enabled
            and self.forward_step.in_graph_decode_refresh_active
            and ctx.forward_mode.is_decode()
            and ctx.num_extends == 0
            and ctx.bs > 0
        ):
            ctx.in_graph_decode_refresh = True
            ib = self.input_buffers
            width = self.runtime_states.future_input_map.shape[1]
            padded_tokens = ctx.bs * width
            actual_bs_dev = self.forward_step.decode_actual_bs_dev
            fused_decode_input_prep_padded(
                req_pool_indices=ib.req_pool_indices_buf,
                valid_cache_lengths=self.runtime_states.valid_cache_lengths,
                positions=ib.positions_buf,
                seq_lens=ib.seq_lens_buf,
                state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
                input_lengths=ib.input_lengths_buf,
                input_ids=ib.input_ids_buf,
                mrope_positions=ib.mrope_positions_buf,
                mrope_position_deltas=(
                    ib.mrope_position_deltas_buf if self.config.model_is_mrope else None
                ),
                actual_bs=0,
                actual_bs_dev=actual_bs_dev,
                padded_bs=ctx.bs,
                clear_bs=ib.max_bs,
                clear_tokens=ib.max_num_tokens,
                clear_input_lengths=ib.max_num_tokens,
                clear_mrope_tokens=0,
                input_ids_clear_start=padded_tokens,
                uniform_input_length=width,
                req_pool_padding_slot=self.forward_step.decode_padding_slot,
                state_write_padding_slot=ib.state_write_padding_pool_index,
            )
            self.attn_backend.arm_async_decode_prep()
            self.attn_backend.refresh_decode_metadata_in_graph(
                padded_bs=ctx.bs,
                actual_bs_dev=actual_bs_dev,
                req_pool_indices=ib.req_pool_indices_buf[: ctx.bs],
                seq_lens=ib.seq_lens_buf[: ctx.bs],
                stopped=self.runtime_states.stopped,
            )
            if self.draft_attn_backend not in (None, self.attn_backend):
                self.draft_attn_backend.refresh_decode_metadata_in_graph(
                    padded_bs=ctx.bs,
                    actual_bs_dev=actual_bs_dev,
                    req_pool_indices=ib.req_pool_indices_buf[: ctx.bs],
                    seq_lens=ib.seq_lens_buf[: ctx.bs],
                    stopped=self.runtime_states.stopped,
                )

        # Gather and clamp pure-decode inputs inside the forward (shared by
        # eager and captured decode) ahead of capturable grammar and embedding.
        # Padding rows carry state_write_padding_pool_index and receive pad id 1.
        if (
            self._gather_decode_ids_in_forward
            and ctx.forward_mode.is_decode()
            and ctx.num_extends == 0
            and ctx.bs > 0
        ):
            width = self.runtime_states.future_input_map.shape[1]
            gather_decode_input_ids(
                self.runtime_states.future_input_map,
                self.input_buffers.state_write_req_pool_indices_buf[: ctx.bs],
                self.input_buffers.input_ids_buf[: ctx.bs * width],
                input_vocab_size=self.runtime_states.input_vocab_size,
                vocab_size=self.runtime_states.vocab_size,
                padding_index=self.input_buffers.state_write_padding_pool_index,
            )

        # Fork grammar onto its side stream so fill + H2D overlap with
        # attention/MoE. Rejoined at wait_bitmask() before apply_mask.
        if self.capturable_grammar is not None:
            n = self.capturable_grammar.max_tokens_per_req
            slice_ = None
            if n > 1 and ctx.output_layout.num_decodes:
                # Verify candidates: the decode rows' tokens at the tail of
                # the live input buffer, after every prefill token.
                count = ctx.output_layout.num_decodes * n
                slice_ = self.input_buffers.input_ids_buf[
                    ctx.input_num_tokens - count : ctx.input_num_tokens
                ]
            self.capturable_grammar.schedule_fill(
                input_ids_buf_slice=slice_, candidate_start=ctx.num_extends
            )

        self.attn_backend.prepare_pending_recurrent_state(
            self.input_buffers.req_pool_indices_buf[:bs],
            self.runtime_states.valid_cache_lengths,
            allow_defer=(
                ctx.forward_mode.is_decode()
                and ctx.num_extends == 0
                and ctx.output_layout.decode_width == self.config.spec_num_tokens
            ),
        )

        # KV offloading uses scheduler request slots to bind hot partitions;
        # ordinary backends keep their existing path through a no-op hook.
        self.attn_backend.prepare_cache_batch(
            self.input_buffers.req_pool_indices_buf[:bs],
            num_extends=ctx.num_extends,
            stream=self.device_module.current_stream(),
        )
        ctx.dspark_context_producer = self.dspark_context_producer
        if self.drafter is None:
            logits_output = self._run_target_forward(ctx)
        else:
            with self.drafter.target_forward_context(ctx):
                if ctx.adaptive_verify_layout is not None:
                    self.forward_step.mark_packed_expert_rows(
                        ctx.adaptive_verify_layout
                    )
                self.drafter.prepare_target_forward(ctx)
                logits_output = self._run_target_forward(ctx)
            logits_output = self.drafter.target_forward_outputs(ctx, logits_output)
        return logits_output

    @maybe_inference_mode()
    def _forward_step(
        self,
        bs: int,
        ctx: ForwardContext,
        sampling_info: SamplingBatchInfo,
    ):
        try:
            logits_output = self._prepare_and_run_target(bs, ctx)
        finally:
            # Layer 0 normally joins the retained fold. Also close the fork
            # when a model skips that layer or the forward raises.
            if ctx.in_graph_decode_refresh:
                self.attn_backend.wait_pending_decode_prep()

        if self.config.pp_size > 1 and not self._pp_is_last_stage:
            # Mid-pipeline stage: the model returned the boundary bundle, not
            # logits. Ship it downstream and return placeholder outputs — the
            # commit path recognizes a PP placeholder and emits no tokens.
            self._pp_send_stage_state(logits_output)
            output_tokens = torch.zeros(bs, dtype=torch.int32, device=self.device)
            accept_lengths = torch.ones(bs, dtype=torch.int32, device=self.device)
            if self._update_runtime_state_in_forward:
                self._update_runtime_state(
                    req_pool_indices=self.input_buffers.state_write_req_pool_indices_buf[
                        : ctx.bs
                    ],
                    output_tokens=output_tokens,
                    accept_lengths=accept_lengths,
                    input_lengths=self.input_buffers.input_lengths_buf[: ctx.bs],
                    num_extends=ctx.num_extends,
                    output_layout=ctx.output_layout,
                )
            return output_tokens, accept_lengths, None, None

        # Wait for the previous step's side-stream D2H to finish reading the
        # packed output slab before clearing nan_flags or writing new outputs.
        # On prompt-logprob prefills (ctx.input_logprob_rows is not None),
        # execute_forward_op already waited and cleared flags before
        # audit_input_logprob_targets so target audit bits are preserved.
        if ctx.input_logprob_rows is None:
            self._wait_d2h_done()
            self.nan_guard.clear_flags()

        # Flag NaN per request and sanitize in place, before any sampling kernel.
        self.nan_guard.audit_logits(logits_output, ctx)
        if logits_output.input_token_logprobs is not None:
            # The prompt rows ship their logprobs as values, so audit those.
            self.nan_guard.audit_input_logprobs(
                logits_output.input_token_logprobs,
                ctx.input_logprob_rows.slots,
                ctx.num_extends,
            )
        if logits_output.input_token_ids_logprobs_val is not None:
            rows = ctx.input_logprob_rows
            self.nan_guard.audit_input_logprobs(
                logits_output.input_token_ids_logprobs_val,
                rows.slots,
                ctx.num_extends,
                rows.token_id_rows,
            )

        candidates = self._decode_candidates(ctx)
        if candidates is not None and self.runtime_states.draft_sample_ids is not None:
            # Only the verifier sees the reserved slot. Keep scheduling,
            # cache ownership and all healthy rows on their original slots.
            sampling_info = replace(
                sampling_info,
                req_pool_indices=(
                    self.input_buffers.verify_slots(sampling_info.req_pool_indices)
                    if getattr(self.sampling_backend, "verify_reads_slots", True)
                    else sampling_info.req_pool_indices
                ),
                point_proposal_ids=(
                    self.runtime_states.draft_sample_ids
                    if self.runtime_states.point_proposals
                    else None
                ),
                force_single_token=self.input_buffers.force_single_token_verify_buf,
            )

        if self.capturable_grammar is not None:
            self.capturable_grammar.wait_bitmask()

        if ctx.decode_query_indptr is not None and sampling_info.vocab_mask is not None:
            if self.drafter is None:
                raise ValueError("packed grammar masks require a drafter")
            _materialize_deferred_logits(logits_output)
            sampling_info = replace(
                sampling_info,
                vocab_mask=self.drafter.pack_grammar_vocab_mask(
                    sampling_info.vocab_mask,
                    num_tokens=logits_output.num_rows,
                ),
            )

        output_tokens, accept_lengths = self._run_sampling(
            logits_output, sampling_info, ctx, candidates
        )

        # Offloading must persist accepted target-input KV before completion
        # can publish prefixes or allow a scheduler request slot to be reused.
        self.attn_backend.writeback_accepted_kv(accept_lengths)

        # Backstop: flag any request whose sampled id falls outside [0, vocab)
        # so the output processor can terminate it. Covers sampler/verify kernel
        # corruption and DP-sharded steps that audit_logits cannot attribute.
        self.nan_guard.merge_oov(output_tokens, ctx, self.runtime_states.vocab_size)

        # Defensive clamp into the valid vocab range right after merge_oov has
        # audited raw sampled ids, and ahead of grammar/drafter so
        # DecodeGraphOverlap's record_prefix() releases finalized tokens.
        # In-place so output_tokens keeps aliasing _output_slab_buf for the
        # single-D2H fast path.
        output_tokens.clamp_(0, self.runtime_states.vocab_size - 1)

        # Fork sampler-output D2H onto the grammar side stream so the
        # next step's host node can advance the matcher.
        if self.capturable_grammar is not None:
            self.capturable_grammar.schedule_post_sampler(output_tokens, accept_lengths)

        if self.tree_spec is not None and ctx.num_extends == 0:
            self._compact_accepted_tree(ctx.bs, logits_output)

        if self.drafter is not None:
            # Next-round preparation may refill the live row indices while the
            # captured tail still publishes this round's candidates.
            indices = self.input_buffers.state_write_req_pool_indices_buf[: ctx.bs]
            if self.forward_step.draft_overlap is not None:
                indices = self.forward_step.draft_overlap.snapshot(indices)
            draft_accept_lengths = accept_lengths
            preserve_zero_commits = ctx.adaptive_verify_layout is not None
            if (
                ctx.output_layout.num_decodes
                and not preserve_zero_commits
                and not self.drafter.clamps_accept_lengths
            ):
                draft_accept_lengths = drafter_accept_lengths(
                    accept_lengths, ctx.output_layout.decode_request_slice
                )
            # Publication consumes the stopped counts. Only draft indexing
            # needs a valid row when a request accepted zero tokens.
            with (
                ctx.graph_state_commit.during_draft(accept_lengths)
                if ctx.graph_state_commit is not None
                else contextlib.nullcontext()
            ):
                next_round_input_ids = self.drafter.run(
                    base_ctx=ctx,
                    logits_output=logits_output,
                    output_tokens=output_tokens,
                    accept_lengths=draft_accept_lengths,
                )
            # _update_runtime_state skips future_input_map when drafter is
            # active — drafter writes the next-round inputs directly, and the
            # row's candidate columns are real from here on.
            for requests in (
                ctx.output_layout.prefill_slice,
                ctx.output_layout.decode_request_slice,
            ):
                if requests.start == requests.stop:
                    continue
                self.runtime_states.publish_draft_window(
                    indices[requests],
                    next_round_input_ids[requests],
                    proposed=requests.start >= ctx.num_extends
                    or self.drafter.proposes_on_prefill,
                )
                if self.tree_spec is not None:
                    self.runtime_states.future_parent_map[indices[requests]] = (
                        self.tree_spec.draft_parent_buf[requests]
                    )
            self._record_draft_final_cache_step(ctx.num_extends)

        if self.capturable_grammar is not None:
            self.capturable_grammar.join_post_sampler()

        if self._update_runtime_state_in_forward:
            self._update_runtime_state(
                req_pool_indices=self.input_buffers.state_write_req_pool_indices_buf[
                    : ctx.bs
                ],
                output_tokens=output_tokens,
                accept_lengths=accept_lengths,
                input_lengths=self.input_buffers.input_lengths_buf[: ctx.bs],
                num_extends=ctx.num_extends,
                output_layout=ctx.output_layout,
            )

        return (
            output_tokens,
            accept_lengths,
            logits_output.next_token_logprobs,
            logits_output.next_token_cumulative_probs,
            ForwardLogprobs.of(logits_output),
        )

    @nvtx_range("update_runtime_state", color="orange")
    def _update_runtime_state(
        self,
        req_pool_indices: torch.Tensor,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
        num_extends: int,
        *,
        output_layout: ForwardOutputLayout,
    ):
        """Advance accepted inputs and cache lengths together on execution_stream.

        Serving calls this inside ``_forward_step`` (recorded in decode CUDA
        graphs) except when post-replay deferred state acceptance or draft-tail
        overlap requires running it after ``forward_step``. All writes are
        tensor-only, including padding masks, so recording this update has the
        same semantics. Callers must pass the state-write pool indices.
        """
        tail = self.runtime_states.ngram_accepted_tokens
        bs = req_pool_indices.shape[0]
        ib = self.input_buffers
        publish_next_inputs = self.drafter is None and self._pp_is_last_stage
        if tail is not None:
            next_inputs = (
                NGramNextInputs(
                    output_tokens,
                    self.runtime_states.future_input_map,
                    output_layout.num_prefill_outputs,
                    output_layout.num_decodes,
                    output_layout.decode_width,
                )
                if publish_next_inputs
                else None
            )
            commit_ngram_inputs(
                req_pool_indices,
                input_lengths,
                accept_lengths,
                ib.input_ids_buf,
                ib.ngram_previous_tokens_buf,
                ib.ngram_token_mask_buf,
                ib.ngram_prefix_buf[:bs],
                tail,
                self.runtime_states.ngram_needs_seed,
                self.runtime_states.valid_cache_lengths,
                num_extends,
                ib.state_write_padding_pool_index,
                next_inputs=next_inputs,
            )
            return
        frontier_next = (
            FrontierNextInputs(
                output_tokens,
                self.runtime_states.future_input_map,
                output_layout.num_prefill_outputs,
                output_layout.num_decodes,
                output_layout.decode_width,
            )
            if publish_next_inputs
            else None
        )
        advance_accepted_frontier(
            req_pool_indices,
            input_lengths,
            accept_lengths,
            self.runtime_states.valid_cache_lengths,
            num_extends,
            ib.state_write_padding_pool_index,
            next_inputs=frontier_next,
        )

    def _init_sampled_drafting(
        self, config: ModelExecutorConfig, spec_num_tokens: int
    ) -> None:
        """Keep proposal rows and sampling scratch alive across graph replays and resume."""
        with self.memory_saver_adapter.named_region("runtime_states"):
            self._init_draft_probs(config, spec_num_tokens)
            if self.drafter is not None:
                self.drafter.bind_sampling_backend(self.sampling_backend)
                if config.enable_adaptive_verify:
                    self.drafter.bind_target_verify_backend(
                        self.attn_backend, self.sampling_backend
                    )

    def _init_draft_probs(
        self, config: ModelExecutorConfig, spec_num_tokens: int
    ) -> None:
        """Allocate dense chain proposals. Trees and sparse walks own their tables."""
        if (
            self.drafter is None
            or spec_num_tokens <= 1
            or (config.prefill_only and not self.drafter.proposes_on_prefill)
            or config.spec_draft_tree
            or (
                self.drafter.supports_sparse_draft_q
                and self.sampling_backend.reads_sparse_draft_q()
            )
        ):
            return
        # Prefill sends full rows even when the target samples sharded logits.
        self.runtime_states.context_only_prefill = not self.drafter.proposes_on_prefill
        from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend

        if (
            isinstance(self.sampling_backend, GreedySamplingBackend)
            and self.drafter.supports_point_proposals()
        ):
            self.runtime_states.init_point_proposals(spec_num_tokens)
            return
        if (
            self.runtime_states.context_only_prefill
            and self.sampling_backend.local_draft_mass is not None
        ):
            self.runtime_states.local_draft_mass = (
                self.sampling_backend.local_draft_mass
            )
            self.runtime_states.init_draft_sample_ids(spec_num_tokens)
            return
        shard = None
        if self._samples_from_vocab_shard and not config.prefill_only:
            shard = self._draft_probs_shard()
        self.runtime_states.validate_remote_draft = (
            self.sampling_backend.validate_remote_draft
        )
        self.runtime_states.validate_local_drafts = (
            self.sampling_backend.validates_local_drafts
        )
        self.runtime_states.init_draft_probs(
            spec_num_tokens=spec_num_tokens,
            reject_threshold=DRAFT_REJECT_THRESHOLD,
            shard=shard,
        )

    def _draft_probs_shard(self) -> tuple[int, int] | None:
        """This rank's ``(first token, columns)`` when the drafter records q over its shard, else None for whole rows.

        It does when the target's sampled rows stay vocab-sharded and the
        verifier reads q per shard. A drafter sampling each step from a head
        sharded alike then never gathers its logits; a hot-token head
        (Eagle3 ``d2t``), whose columns do not line up with the target's
        shards, gathers them and records only the columns of its tokens that
        fall in this rank's shard.
        """
        if (
            self.drafter is None
            or not self.sampling_backend.verifies_vocab_shard_draft_probs()
        ):
            return None
        shard = self.model_runner.model.lm_head.shard_indices
        vocab_start = int(shard.org_vocab_start_index)
        if self.drafter.keep_draft_logits_vocab_sharded(
            self.sampling_backend.supports_vocab_shard, vocab_start
        ):
            logger.info(
                "Draft steps stay vocab-sharded: each rank samples its shard and "
                "records q over its own columns"
            )
        elif self.drafter.draft_vocab_map() is not None:
            logger.info(
                "Draft steps gather the hot-token head's logits and each rank "
                "records q over its own columns"
            )
        else:
            return None
        return vocab_start, int(shard.num_org_elements)

    def _build_sampling_info(self, bs: int, num_extends: int) -> SamplingBatchInfo:
        return SamplingBatchInfo(
            req_pool_indices=self.input_buffers.req_pool_indices_buf[:bs],
            valid_cache_lengths=self.runtime_states.valid_cache_lengths,
            extend_lengths=(
                self.input_buffers.input_lengths_buf[:num_extends]
                if num_extends
                else None
            ),
            draft_probs=self.runtime_states.draft_probs,
            draft_q=self.runtime_states.future_draft_q,
            vocab_size=self.runtime_states.vocab_size,
            device=self.device,
        )

    @maybe_inference_mode()
    def execute_idle_forward(self, dp_metadata: DpForwardMetadata):
        """Run a zero-token forward so this rank participates in NCCL collectives.

        Called by the control plane when this DP rank has no work but other
        ranks do. The MoE all-to-all is a collective that requires ALL
        ranks to participate.
        """
        self._invalidate_steady_decode_state()
        self.execution_stream.wait_stream(self.default_stream)
        with self.device_module.stream(self.execution_stream):
            graph_forward_mode = ForwardMode.DECODE
            ctx = ForwardContext(
                attn_backend=self.attn_backend,
                token_to_kv_pool=self.token_to_kv_pool,
                bs=0,
                num_extends=0,
                output_layout=ForwardOutputLayout(0, 0, 0, 1),
                input_num_tokens=0,
                forward_mode=graph_forward_mode,
                global_num_tokens=dp_metadata.global_num_tokens,
                global_bs=dp_metadata.global_batch_size,
                global_num_decodes=dp_metadata.global_num_decodes,
                prompt_logprob_ranks=dp_metadata.prompt_logprob_ranks,
                all_decode_or_idle=dp_metadata.all_decode_or_idle,
            )
            sampling_info = SamplingBatchInfo(
                req_pool_indices=self.input_buffers.req_pool_indices_buf[:0],
                valid_cache_lengths=self.runtime_states.valid_cache_lengths,
                vocab_size=self.runtime_states.vocab_size,
                device=self.device,
            )
            if self.forward_step.can_run(bs=0, ctx=ctx):
                padded_bs = self.forward_step.padded_bs(bs=0, ctx=ctx)
                self.input_buffers.fill_dummy_decode_buffers(
                    batch_size=padded_bs,
                    total_tokens=padded_bs * self.config.output_length,
                )
                # The captured host node pops one grammar batch per replay;
                # add a dummy for this idle replay, same as run_once.
                if self.capturable_grammar is not None:
                    self.capturable_grammar.add_batch(
                        grammars=[None] * padded_bs,
                        bs=padded_bs,
                        has_candidates=False,
                        output_layout=ForwardOutputLayout(
                            0, 0, padded_bs, self.config.output_length
                        ),
                    )
                # Replay includes the captured sampler and drafter collectives.
                # Dummy rows participate without publishing output tokens.
                # The draft router's idle refresh zeroes its history stack rows,
                # so the captured drafter steps' KV writes land on the dummy
                # page (#955's aliasing hazard is handled at the table source).
                ib = self.input_buffers
                with nvtx_range("forward_step idle", color="blue"):
                    self.forward_step(
                        bs=0,
                        ctx=ctx,
                        sampling_info=sampling_info,
                        extend_with_prefix=False,
                        extend_prefix_lens=ib.extend_prefix_lens_buf[:0],
                        extend_prefix_lens_cpu=ib.extend_prefix_lens_cpu[:0],
                        extend_seq_lens=ib.extend_seq_lens_buf[:0],
                        extend_seq_lens_cpu=ib.extend_seq_lens_cpu[:0],
                        extend_replay_lens_cpu=ib.extend_replay_lens_cpu[:0],
                        extend_prompt_lens_cpu=ib.extend_prompt_lens_cpu[:0],
                        # No request, so no group tables on either side.
                        block_tables_cpu={},
                        # A task, not a forward: the thread settled any pending round.
                        settle=lambda: None,
                        in_graph_decode_refresh=self._in_graph_decode_refresh_enabled,
                    )
                return

            ctx.forward_mode = ForwardMode.IDLE
            self.forward_step.reset_mega_moe_live_requests()
            buckets = (
                None
                if ctx.all_decode_or_idle
                else self.prefill_graph.select_buckets(ctx)
            )
            empty = torch.empty(0, dtype=torch.int32, device=self.device)
            kwargs = self._model_input_kwargs(0, 0, slice(0, 0))
            if buckets is not None:
                ib = self.input_buffers
                # Use this round's empty view at attention breaks. Reusing the
                # previous batch's metadata could read or overwrite its cache.
                encoder, _ = buckets
                ib.fill_dummy_decode_buffers(batch_size=0, total_tokens=encoder or 0)
                self.attn_backend.refresh_decode_metadata(
                    0,
                    0,
                    ib.req_pool_indices_buf[:0],
                    ib.seq_lens_buf[:0],
                    forward_mode=ForwardMode.IDLE,
                    block_tables=self.forward_step.placeholder_block_tables(0),
                    for_graph_replay=True,
                )
                self.prefill_graph.replay(
                    ctx,
                    empty,
                    buckets=buckets,
                    model_kwargs=kwargs,
                )
            else:
                self.model_runner.forward(
                    ctx,
                    input_ids=empty,
                    positions=empty,
                    **kwargs,
                )

            # If a drafter is active, its model also has MoE layers that issue
            # NCCL collectives. Idle ranks must match those collectives: the
            # drafter lists the draft forwards the active ranks run per round,
            # each as the per-rank token counts sizing its collectives
            # (idle_forward_global_num_tokens); every step runs the IDLE forward
            # over an empty window with its own spec_step_idx.
            if self.drafter is not None and self.drafter.draft_model_runner is not None:
                # A draft model that reads request-token history takes the view
                # on every forward; the idle rank hands it an empty one, as the
                # target's idle forward above does.
                draft_kwargs: dict[str, object] = {}
                if (
                    self.drafter.draft_model_runner.model_config.requires_request_token_history
                ):
                    ib = self.input_buffers
                    draft_kwargs["request_token_history"] = (
                        self.runtime_states.draft_request_token_history_view(
                            req_pool_indices=ib.req_pool_indices_buf[:0],
                            input_start_offsets=ib.input_start_offsets_buf[:1],
                            active_request_mask=ib.active_request_mask_buf[:0],
                            committed_lengths=self.runtime_states.valid_cache_lengths,
                        )
                    )
                step_global_num_tokens = self.drafter.idle_forward_global_num_tokens(
                    dp_metadata.global_num_tokens,
                    dp_metadata.global_batch_size,
                    global_num_decodes=dp_metadata.global_num_decodes,
                )
                for step_idx, draft_global_num_tokens in enumerate(
                    step_global_num_tokens
                ):
                    draft_ctx = ForwardContext(
                        attn_backend=self.drafter.attn_backend,
                        token_to_kv_pool=self.drafter.token_to_kv_pool,
                        bs=0,
                        num_extends=0,
                        output_layout=ForwardOutputLayout(0, 0, 0, 1),
                        input_num_tokens=0,
                        forward_mode=ForwardMode.IDLE,
                        global_num_tokens=draft_global_num_tokens,
                        global_bs=dp_metadata.global_batch_size,
                        global_num_decodes=dp_metadata.global_num_decodes,
                        all_decode_or_idle=dp_metadata.all_decode_or_idle,
                    )
                    self.drafter.draft_model_runner.forward(
                        draft_ctx,
                        input_ids=empty,
                        positions=empty,
                        spec_step_idx=step_idx,
                        **draft_kwargs,
                    )
                self.drafter.finish_idle_forward(ctx)

    # ------------------------------------------------------------------
    # Slot-state image (SlotStateExporter): the retraction snapshot's blob
    # ------------------------------------------------------------------

    def slot_state_exporters(self) -> tuple[SlotStateExporter, ...]:
        """The owners of per-slot state outside the cache groups, in blob order.

        The runtime states, every node of the target attention tree, the
        nodes of the draft tree not already listed (a draft Inkling wrapper
        owns its own ring; a shared node is listed once), the drafter and the
        sampling backend (its per-request scalars, penalty history and coin
        generator). The Host cache executor lays these out once
        (``SlotStateLayout``):
        each contributes a fixed-size segment, exported on a retraction
        store from the exporters' tensors on ``execution_stream`` (the caller
        orders the transfer stream behind it) and imported on a restore
        after the plan's zeroing, before the request's first forward.
        """
        exporters: list[SlotStateExporter] = [self.runtime_states]
        exporters.extend(self.attn_backend.slot_state_exporters())
        draft_backend = self.draft_attn_backend
        if draft_backend is not None:
            listed = {id(exporter) for exporter in exporters}
            exporters.extend(
                exporter
                for exporter in draft_backend.slot_state_exporters()
                if id(exporter) not in listed
            )
        if self.drafter is not None:
            exporters.append(self.drafter)
        exporters.append(self.sampling_backend)
        return tuple(exporters)

    def copy_cache_pages(self, pairs: Mapping[str, Sequence[Sequence[int]]]) -> None:
        """Copy cached blocks whole onto newly granted blocks of the same group.

        A prefix hit that ends inside a block takes a private copy of that
        block (copy-on-write); a request that keeps writing past its prompt
        end moves to a copy so the block it published stays immutable. Runs
        on ``default_stream`` behind the forwards in flight on
        ``execution_stream`` -- the source may have been written by the
        previous forward -- and ahead of this plan's zeroing: a source may be
        re-granted and zeroed in the same plan, and the next forward's prologue
        waits on the default stream. The execution stream waits for the
        copies too: a later plan's stream-ordered stores order behind it, and
        a plan whose only Device work is its copies (a lone request's
        compaction whose retry failed) runs no forward that would.

        Args:
            pairs: Scheduler (virtual) ``(source, destination)`` block ids per
                cache group id. Under KVP a rank copies only the pairs it owns
                (both ends share one owner by construction); a replicated
                group copies every pair.
        """
        local_pairs = {
            group_id: local
            for group_id, local in local_page_pairs_by_group(
                pairs, contract=self._cache_runtime_contract, rank=self._cache_kvp_rank
            ).items()
            if len(local)
        }
        if not local_pairs:
            return
        self.default_stream.wait_stream(self.execution_stream)
        with nvtx_range("copy_cache_pages", color="purple"):
            self.token_to_kv_pool.arena.copy_blocks(local_pairs)
        self.execution_stream.wait_stream(self.default_stream)

    def _wait_for_default_stream(self) -> None:
        """Order the execution stream behind the default stream's pending work.

        Skipped when nothing is pending there: a wait costs both queues a
        barrier. The query sees work that any code put on the stream, a wait
        for another stream's event included. Ascend is not known to report
        such a wait as pending, so it always waits.
        """
        if self.device == "npu" or not self.default_stream.query():
            self.execution_stream.wait_stream(self.default_stream)

    def zero_cache_pages(
        self, pages: Mapping[str, Sequence[int]] | Sequence[int], *, stream
    ):
        """Clear newly owned pages and return a CUDA completion event when needed.

        Ordered behind the forwards in flight on ``execution_stream`` (the
        pages' previous owner may still be writing them) and behind the default
        stream's pending work (a store may still be reading them). The next
        forward runs after the zeroing.

        Args:
            pages: Scheduler (virtual) block ids per cache group id.
            stream: ``default_stream`` when the plan has other work there
                (block copies, cache ops, a remote prefill's fence), which
                then inherits the order; else ``execution_stream``, so that no
                second queue has work pending while a forward runs.

        Raises:
            ValueError: ``stream`` is neither of the two.
        """
        if not pages:
            return None
        if stream == self.execution_stream:
            self._wait_for_default_stream()
        elif stream == self.default_stream:
            stream.wait_stream(self.execution_stream)
        else:
            raise ValueError(
                "pages are zeroed on the default or the execution stream, "
                f"got {stream}"
            )

        if isinstance(pages, Mapping):
            # Group-keyed requests carry scheduler (virtual) IDs; pools and the
            # arena only ever see this rank's local pages.
            pages = local_pages_by_group(
                pages,
                contract=self._cache_runtime_contract,
                rank=self._cache_kvp_rank,
            )

        def sanitize(pool, pool_pages) -> str | None:
            """Zero ``pool_pages`` and return the pool method that did it."""
            zero_new_blocks = getattr(pool, "zero_new_blocks", None)
            zero_pages = getattr(pool, "zero_pages", None)
            if isinstance(pool_pages, Mapping) and callable(zero_new_blocks):
                zero_new_blocks(pool_pages)
                return "zero_new_blocks"
            if callable(zero_pages):
                page_ids = (
                    sorted(
                        {
                            int(page_id)
                            for group_pages in pool_pages.values()
                            for page_id in group_pages
                        }
                    )
                    if isinstance(pool_pages, Mapping)
                    else pool_pages
                )
                zero_pages(page_ids)
                return "zero_pages"
            if getattr(pool, "requires_page_zeroing", False):
                raise RuntimeError(
                    "scheduler emitted pages to zero but an active KV "
                    "pool does not implement physical-page sanitization"
                )
            return None

        with (
            nvtx_range("zero_cache_pages", color="purple"),
            self.device_module.stream(stream),
        ):
            target_pool = self.token_to_kv_pool
            target_method = sanitize(target_pool, pages)
            sanitized = target_method is not None
            draft_pool = self.draft_token_to_kv_pool
            # zero_new_blocks clears every field of the given pages in the
            # pool's arena, so a draft view over the target's arena has
            # nothing left to clear.
            draft_shares_cleared_arena = (
                target_method == "zero_new_blocks"
                and draft_pool is not None
                and draft_pool.arena is target_pool.arena
            )
            if (
                draft_pool is not None
                and not draft_shares_cleared_arena
                and getattr(draft_pool, "requires_page_zeroing", False)
            ):
                draft_pages = pages
                if isinstance(pages, Mapping):
                    draft_group_ids = {
                        str(spec.group_id)
                        for spec in _cache_arena_attr(
                            draft_pool, "cache_group_specs", ()
                        )
                    }
                    draft_pages = {
                        group_id: page_ids
                        for group_id, page_ids in pages.items()
                        if group_id in draft_group_ids
                    }
                if draft_pages and sanitize(draft_pool, draft_pages) is not None:
                    sanitized = True
        if not sanitized:
            return None
        if torch.device(self.device).type not in {"cuda", "npu"}:
            return None
        done = self.device_module.Event()
        done.record(stream)
        return done

    def complete_pending_drafting(self) -> None:
        """Finish a draft round the last forward left pending."""
        if self.drafter is not None:
            self.drafter.complete_round()

    @nvtx_range("reset_valid_cache_length", color="orange")
    def _reset_valid_cache_length(self, forward_op) -> None:
        """Rewind the prefill rows' valid cache lengths before a forward.

        A forward's prologue, not a caller step: ``execute_forward_op`` runs
        it on the forward thread so the state writes land on the execution
        stream ahead of the model launches.
        """
        num_extends = forward_op.num_extends()
        if num_extends == 0:
            return
        self._write_valid_cache_lengths(
            forward_op.request_pool_indices[:num_extends],
            forward_op.extend_prefix_lens,
        )

    @nvtx_range("reset_remote_prefill_cache_lengths", color="orange")
    def reset_remote_prefill_cache_lengths(self, forward_op) -> None:
        """Seed rows whose prompt was computed on another node.

        A PD decode destination never executes the prompt locally, so no
        forward of its own can establish these lengths — they come from the
        complete remotely-computed prompt instead, before the first local
        decode. The transferred recurrent state needs no length: it lands in
        the live slot of the request's state row, which the first decode reads
        and evolves in place.

        Each landed slot also starts a new owner's history: the backends clear
        the working state its previous owner left (``reset_request_workspace``)
        here, since a retraction may fold the slot before its first forward.
        """
        num_extends = forward_op.num_extends()
        if num_extends <= 0:
            return
        if isinstance(self, ModelExecutor):
            self._invalidate_steady_decode_state()
        slots = forward_op.request_pool_indices[:num_extends]
        rows = self._write_valid_cache_lengths(
            slots, forward_op.prefill_lengths[:num_extends]
        )
        if self.drafter is not None:
            self.drafter.on_slots_reset(slots)
        self.attn_backend.reset_request_workspace(rows, stream=self.execution_stream)

    def _write_valid_cache_lengths(self, pool_indices, lengths) -> torch.Tensor:
        """Publish per-row valid cache lengths on the execution stream.

        Returns:
            The rows' request slots, an int64 device tensor.
        """
        self.execution_stream.wait_stream(self.default_stream)
        with self.device_module.stream(self.execution_stream):
            if fuses_admission_rows(self.device):
                # The reset and any downstream workspace invalidation share
                # the same contiguous slot vector from this step's packet.
                rows, values = (
                    torch.tensor(
                        [pool_indices, lengths],
                        dtype=torch.int64,
                        device="cpu",
                        pin_memory=True,
                    )
                    .to(self.device, non_blocking=True)
                    .unbind()
                )
            else:
                rows = torch.tensor(
                    pool_indices,
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=True,
                ).to(self.device, non_blocking=True)
                values = torch.tensor(
                    lengths,
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=True,
                ).to(self.device, non_blocking=True)
            self.runtime_states.reset_states(rows, values)
            # KV offloading tags may still describe a previous owner or a
            # replaced history view; invalidate them without erasing history.
            self.attn_backend.invalidate_cache_residency(
                rows, stream=self.execution_stream
            )
        return rows

    @observe_forward_requests
    def execute_forward_op(
        self,
        forward_op,
        sampling_params_list: list[SamplingParams],
        dp_metadata: DpForwardMetadata | None = None,
        grammar_inputs=None,
        multimodal_context=None,
        capture_next_input_ids: bool = False,
        *,
        ngram_inputs: NGramInputs | None,
        request_history_seeds: RequestHistorySeeds | None,
        input_logprob_plan: InputLogprobPlan | None,
        sampled_top_k: int,
        stop_criteria: Sequence[StopCriteria],
        admission_ids: Sequence[int],
    ) -> ModelExecutionResult:
        """Execute one scheduled forward operation."""
        req_pool_indices = forward_op.request_pool_indices
        if self.forward_step.draft_overlap is not None:
            self.forward_step.draft_overlap.prepare_batch(
                tuple(zip(admission_ids, req_pool_indices, strict=True)),
                reset_state=(
                    forward_op.num_extends() > 0
                    or (
                        request_history_seeds is not None
                        and bool(request_history_seeds.slots)
                    )
                ),
            )
        num_extends = forward_op.num_extends()
        if num_extends > 0 and self.drafter is not None:
            self.drafter.on_slots_reset(req_pool_indices[:num_extends])
        packed_extend = num_extends > 0 and stages_packed_prefill_inputs(self.device)
        if not packed_extend:
            self._reset_valid_cache_length(forward_op)
        self.log_step += 1
        input_lengths = forward_op.input_lengths
        total_tokens = sum(input_lengths)
        if num_extends > 0 or total_tokens == 0 or request_history_seeds is not None:
            self._invalidate_steady_decode_state()
        self._active_multimodal_context = multimodal_context
        self._active_positions_override = None
        timing_enabled = LOG_MM_TIMING
        timing_start = time.perf_counter() if timing_enabled else 0.0
        input_fill_ms = 0.0
        mrope_ms = 0.0
        sampling_prep_ms = 0.0
        forward_step_ms = 0.0
        output_d2h_ms = 0.0
        graph_capable = False
        graph_padded_bs = 0

        with nvtx_range("pre_fill_setup", color="orange"):
            # Behind the default-stream work the plan enqueued ahead of this
            # forward: the block copies and their zeroing, the retraction
            # write-back's fence, the multimodal features. The runtime-state
            # reads below need no cross-stream wait -- their writers ran on
            # execution_stream too.
            self._wait_for_default_stream()
        with self.device_module.stream(self.execution_stream):
            bs = len(forward_op.request_ids)
            if bs == 0:
                self._invalidate_steady_decode_state()
            # Pin the live batch size on host; clear_flags() runs in-graph
            # right before audit_logits (or ahead of _input_logprob_rows on
            # prompt-logprob prefills).
            self.nan_guard.set_batch_size(bs)
            if packed_extend:
                slots = req_pool_indices
                changed = self.runtime_states.changed_stop_rows(
                    admission_ids, slots, stop_criteria
                )
                admission = self.runtime_states.prefill_admission(
                    changed, slots, stop_criteria
                )
            else:
                rebound_slots = self.runtime_states.bind_stop_criteria(
                    admission_ids, req_pool_indices, stop_criteria
                )
                if rebound_slots is not None and rebound_slots.numel():
                    # A slot's new owner starts without its previous owner's
                    # backend working state or KV offload residency tags.
                    self.attn_backend.reset_request_workspace(
                        rebound_slots, stream=self.execution_stream
                    )
                    self.attn_backend.invalidate_cache_residency(
                        rebound_slots, stream=self.execution_stream
                    )
            cache_metadata = None
            block_tables = {}
            block_tables_cpu = {}
            all_slot_tables = False
            if bs > 0:
                compact_group_ids = (
                    self._compact_decode_group_ids()
                    if num_extends == 0
                    else frozenset()
                )
                slot_tables = (
                    self._incremental_decode_slot_tables(forward_op, admission_ids)
                    if num_extends == 0 and not self._validate_page_ids
                    else None
                )
                if (
                    self._in_graph_decode_refresh_enabled
                    and num_extends == 0
                    and not compact_group_ids
                    and slot_tables is not None
                    and self._published_group_ids
                    and len(slot_tables) == len(self._published_group_ids)
                    and all(gid in slot_tables for gid in self._published_group_ids)
                ):
                    all_slot_tables = True
                    if slot_tables is self._cached_slot_tables_src:
                        block_tables = self._cached_slot_block_tables
                    else:
                        block_tables = CacheBatchMetadata.validated_slot_block_tables(
                            group_ids=self._published_group_ids,
                            slot_tables=slot_tables,
                            num_requests=bs,
                        )
                        if isinstance(slot_tables, MappingProxyType) and all(
                            st.row_slots is None and st.row_pages is None
                            for st in slot_tables.values()
                        ):
                            self._cached_slot_tables_src = slot_tables
                            self._cached_slot_block_tables = block_tables
                else:
                    # Check the per-group tables' structure and pack them once for
                    # this batch; the page IDs only under the diagnostic.
                    cache_metadata = build_managed_cache_metadata(
                        forward_op,
                        memory_saver_adapter=self.memory_saver_adapter,
                        device=self.device,
                        contract=self._cache_runtime_contract,
                        num_requests=bs,
                        validate_page_ids=self._validate_page_ids,
                        # Only an extend plans from host tables.
                        host_tables=num_extends > 0,
                        compact_group_ids=compact_group_ids,
                        slot_tables=slot_tables,
                    )
                    block_tables = cache_metadata.tables(active_forward_op=forward_op)
                    if num_extends > 0:
                        block_tables_cpu = dict(
                            cache_metadata.tables_cpu(active_forward_op=forward_op)
                        )
            # What the batch fixes on its own is staged while a pending round still drafts.
            # The packed descriptor already contains every exclusive token end.
            # Produce the logits gather indices alongside positions on that path.
            raw_ids = None
            last_token_rows = None
            in_graph_decode_refresh = False
            if packed_extend:
                if self.input_buffers.ngram_previous_tokens_buf is not None:
                    # Neighbouring hash tiles still need the raw IDs. Keep them
                    # separate from the stable, bounded model input destination.
                    raw_ids = torch.empty_like(
                        self.input_buffers.input_ids_buf[:total_tokens]
                    )
                last_token_rows = torch.empty(bs, dtype=torch.int32, device=self.device)
                decode_input_ids, rebound_slots = (
                    self.input_buffers.stage_input_buffers(
                        forward_op,
                        self.runtime_states,
                        total_tokens,
                        last_token_rows=last_token_rows,
                        admission=admission,
                        raw_ids=raw_ids,
                    )
                )
                extend_slots = self.input_buffers.req_pool_indices_buf[:num_extends]
                self.runtime_states.reset_draft_candidates(extend_slots)
                self.attn_backend.invalidate_cache_residency(
                    extend_slots, stream=self.execution_stream
                )
                self.runtime_states.record_stop_owners(changed, slots, admission_ids)
                if rebound_slots is not None and rebound_slots.numel():
                    self.attn_backend.reset_request_workspace(
                        rebound_slots, stream=self.execution_stream
                    )
                    self.attn_backend.invalidate_cache_residency(
                        rebound_slots, stream=self.execution_stream
                    )
            else:
                decode_padded_bs = None
                decode_padding_slot = 0
                if num_extends == 0 and bs > 0:
                    decode_padded_bs = self.forward_step.decode_padded_bs(
                        bs, dp_metadata
                    )
                    decode_padding_slot = self.forward_step.decode_padding_slot

                uniform_decode = (
                    request_history_seeds is None
                    and total_tokens > 0
                    and is_uniform_decode(bs, num_extends, input_lengths, total_tokens)
                )
                # Explicit tokens need handoff staging but can still use graph refresh.
                in_graph_decode_refresh = (
                    uniform_decode
                    and all_slot_tables
                    and input_lengths[0] == self.config.output_length
                )
                in_graph_mrope = in_graph_decode_refresh and self.config.model_is_mrope
                reuse_rows = False
                # Both staging paths recheck row residency before skipping an upload.
                if (
                    uniform_decode
                    and ngram_inputs is None
                    and not has_decode_override(forward_op.decode_input_ids)
                ):
                    req_slots = tuple(req_pool_indices)
                    exec_slots = tuple(forward_op.execution_slots)
                    key = (
                        tuple(admission_ids),
                        req_slots,
                        exec_slots,
                        decode_padded_bs,
                        decode_padding_slot,
                        input_lengths[0],
                    )
                    reuse_rows = key == self._steady_decode_key and not any(
                        forward_op.execution_slot_fresh
                    )
                    self._steady_decode_key = key
                else:
                    self._steady_decode_key = None

                decode_input_ids = None
                if not (
                    reuse_rows
                    and in_graph_decode_refresh
                    and self.input_buffers.stage_steady_decode_noop(
                        req_pool_indices_host=req_slots,
                        execution_slots_host=exec_slots,
                        in_graph_mrope=in_graph_mrope,
                    )
                ):
                    decode_input_ids = self.input_buffers.fill_input_buffers(
                        forward_op,
                        self.runtime_states,
                        total_tokens,
                        padded_bs=decode_padded_bs,
                        req_pool_padding_slot=decode_padding_slot,
                        defer_decode_input_gather=self._gather_decode_ids_in_forward,
                        defer_decode_input_prep=in_graph_decode_refresh,
                        skip_row_slots_upload=reuse_rows,
                        in_graph_mrope=in_graph_mrope,
                        ngram_inputs=ngram_inputs,
                    )
            fresh_execution_slots = self.input_buffers.fresh_execution_slots()
            if fresh_execution_slots.numel():
                # Runs on execution_stream after any fold_deferred_state in this
                # plan; clear workspace left behind by each slot's prior owner.
                self.attn_backend.reset_execution_workspace(
                    fresh_execution_slots, stream=self.execution_stream
                )
            state_group_ids = self._state_group_ids()
            if (
                self.config.overlap_schedule_depth > 0
                and bs > num_extends
                and state_group_ids
            ):
                # Skip state groups already carried in block_tables.slot_tables;
                # their in-graph decode refresh masks stopped rows on device.
                dense_state_group_ids = tuple(
                    gid for gid in state_group_ids if gid in block_tables
                )
                if dense_state_group_ids:
                    # A decode dispatched before the round that ended its request
                    # landed runs as a padding row for the recurrent state.
                    block_tables = self.runtime_states.masked_state_tables(
                        block_tables,
                        self.input_buffers.req_pool_indices_buf[:bs],
                        dense_state_group_ids,
                    )

            invalid_drafts = None

            def settle() -> None:
                """What reads the pending round's outputs (see ForwardStepRunner)."""
                nonlocal grammar_completion, mrope_ms, invalid_drafts
                # The previous round's drafts are this forward's inputs.
                self.complete_pending_drafting()
                if self.config.enable_adaptive_verify and self.drafter is not None:
                    self.drafter.reset_verify_step_inputs(self.input_buffers)
                invalid_drafts = self.input_buffers.load_round_inputs(
                    forward_op,
                    self.runtime_states,
                    total_tokens,
                    decode_input_ids,
                    ngram_inputs=ngram_inputs,
                    raw_ids=raw_ids,
                    defer_decode_input_gather=self._gather_decode_ids_in_forward,
                )
                if invalid_drafts is not None:
                    group = self.sampling_backend.config.tp_group
                    if group is not None and len(group) > 1:
                        from tokenspeed.runtime.distributed.comm_ops import all_reduce

                        invalid_drafts = all_reduce(invalid_drafts.int(), group) != 0
                    self.input_buffers.isolate_invalid_drafts(
                        invalid_drafts, num_extends
                    )
                if (
                    self.sampling_backend.config.synthetic_acceptance_length is not None
                    and decode_input_ids is not None
                ):
                    self.sampling_backend.limit_synthetic_acceptance(
                        self.input_buffers.force_single_token_verify_buf[
                            num_extends:bs
                        ],
                        num_extends,
                    )
                if self.tree_spec is not None and num_extends == 0 and bs > 0:
                    self.tree_spec.load_step(
                        bs,
                        self.input_buffers.req_pool_indices_buf[:bs],
                        self.runtime_states.future_parent_map,
                        self.input_buffers.positions_buf[:total_tokens],
                    )
                # M-RoPE positions copy the tree's depth positions loaded above.
                mrope_start = time.perf_counter() if timing_enabled else 0.0
                if in_graph_decode_refresh and self.config.model_is_mrope:
                    self._active_positions_override = (
                        self.mm_runtime.stage_decode_positions_in_graph(
                            batch_size=bs,
                            multimodal_context=multimodal_context,
                            total_tokens=total_tokens,
                        )
                    )
                else:
                    self._active_positions_override = (
                        self.mm_runtime.build_positions_override(
                            forward_op=forward_op,
                            multimodal_context=multimodal_context,
                            total_tokens=total_tokens,
                        )
                    )
                if self._active_positions_override is not None:
                    self.input_buffers.mark_mrope_dirty(total_tokens)
                if timing_enabled:
                    mrope_ms = (time.perf_counter() - mrope_start) * 1000.0
                if total_tokens > 0:
                    # An eager grammar fill reads the decode rows' input ids.
                    grammar_completion = setup_grammar_step(
                        sampling_info=sampling_info,
                        bs=bs,
                        is_spec_decode=self.drafter is not None and num_extends < bs,
                        grammar_inputs=grammar_inputs,
                        grammar_runtime=self.grammar_runtime,
                        input_ids_buf=self.input_buffers.input_ids_buf[:total_tokens],
                        grammar_backend=self.config.grammar_backend,
                        output_layout=output_layout,
                    )

            if request_history_seeds is not None:
                self.runtime_states.seed_request_token_history(request_history_seeds)
            if self.drafter is not None:
                self.drafter.prepare_request_state(
                    admission_ids,
                    req_pool_indices,
                    num_extends,
                )
                if self.config.enable_adaptive_verify:
                    self.drafter.prepare_verify_context_bounds(stop_criteria)
            if timing_enabled:
                input_fill_done = time.perf_counter()
                input_fill_ms = (input_fill_done - timing_start) * 1000.0

            forward_mode = ForwardMode.from_num_extends(num_extends, bs)

            if num_extends <= 0:
                self._prev_decode_bs = bs

            grammar_completion = None

            forward_logprobs = None
            if total_tokens == 0:
                settle()
                # Fully prefix-cached prefill: no tokens to process.
                self._wait_d2h_done()
                self.nan_guard.clear_flags()
                if bs > 0:
                    self.request_ends[:bs].zero_()
                output_tokens = torch.zeros(0, dtype=torch.int32, device=self.device)
                output_lengths = torch.zeros(bs, dtype=torch.int32, device=self.device)
                output_logprobs = None
                output_cumulative_probs = None
                if input_logprob_plan is not None:
                    raise RuntimeError(
                        "prompt logprobs planned for a forward without input rows"
                    )
            else:
                gather_ids = None
                if num_extends > 0:
                    num_decodes = bs - num_extends
                    if self.drafter is not None and num_decodes > 0:
                        # MIXED + spec: prefill rows pruned to last token,
                        # decode block kept full at verify width.
                        num_decode_tokens = num_decodes * self.config.spec_num_tokens
                        num_prefill_tokens = total_tokens - num_decode_tokens
                        gather_ids = torch.empty(
                            num_extends + num_decode_tokens,
                            dtype=torch.int32,
                            device=self.device,
                        )
                        gather_ids[:num_extends] = (
                            last_token_rows[:num_extends]
                            if last_token_rows is not None
                            else _last_packed_token_rows(
                                self.input_buffers.input_lengths_buf[:num_extends]
                            )
                        )
                        gather_ids[num_extends:] = torch.arange(
                            num_prefill_tokens,
                            total_tokens,
                            device=self.device,
                            dtype=torch.int32,
                        )
                    else:
                        # EXTEND, MIXED non-spec, or EXTEND + spec: last token
                        # per request.
                        gather_ids = (
                            last_token_rows
                            if last_token_rows is not None
                            else _last_packed_token_rows(
                                self.input_buffers.input_lengths_buf[:bs]
                            )
                        )

                output_layout = ForwardOutputLayout(
                    num_extends=num_extends,
                    num_prefill_outputs=num_extends,
                    num_decodes=bs - num_extends,
                    decode_width=self.config.output_length,
                )
                if num_extends and self.attn_backend.skips_incomplete_prefill_outputs:
                    output_layout = ForwardOutputLayout.from_prefill(
                        prefix_lengths=forward_op.extend_prefix_lens,
                        input_lengths=forward_op.input_lengths[:num_extends],
                        prompt_lengths=forward_op.prefill_lengths[:num_extends],
                        num_decodes=bs - num_extends,
                        decode_width=self.config.output_length,
                    )
                query_shard = None
                if self.config.query_shard_size > 1:
                    # The shard splits the packed extend span; host integers
                    # from the same lengths gather_ids come from. The prefill
                    # role never carries decode rows, so num_extends == bs.
                    if num_extends != bs:
                        raise RuntimeError(
                            "query context parallelism shards pure extend "
                            f"forwards; got {bs - num_extends} decode requests"
                        )
                    query_shard = QueryShardPlan.from_forward(
                        total_tokens=total_tokens,
                        input_lengths=forward_op.input_lengths[:bs],
                        size=self.config.query_shard_size,
                        rank=self.config.query_shard_rank,
                        device=self.device,
                    )
                if input_logprob_plan is not None:
                    # Prompt-logprob target auditing writes nan_guard.flags
                    # ahead of _forward_step, so fence and clear before staging.
                    self._wait_d2h_done()
                    self.nan_guard.clear_flags()
                input_logprob_rows = self._input_logprob_rows(
                    input_logprob_plan, num_extends, total_tokens, query_shard
                )
                ctx = ForwardContext(
                    attn_backend=self.attn_backend,
                    token_to_kv_pool=self.token_to_kv_pool,
                    bs=bs,
                    num_extends=num_extends,
                    input_num_tokens=total_tokens,
                    forward_mode=forward_mode,
                    capture_hidden_mode=(
                        CaptureHiddenMode.FULL
                        if self.drafter is not None
                        and self.dspark_context_producer is None
                        else CaptureHiddenMode.NULL
                    ),
                    gather_ids=gather_ids,
                    input_logprob_rows=input_logprob_rows,
                    sampled_top_k=sampled_top_k if num_extends > 0 else 0,
                    decode_input_ids=decode_input_ids,
                    output_layout=output_layout,
                    query_shard=query_shard,
                    adaptive_verify_native_required=(
                        grammar_inputs is not None and grammar_inputs.has_matchers
                    ),
                )
                ctx.apply_dp_metadata(
                    dp_metadata,
                    required=self.model_runner.mapping.requires_forward_coordination,
                )
                with nvtx_range("sampling_prep", color="yellow"):
                    sampling_start = time.perf_counter() if timing_enabled else 0.0
                    sampling_info = self._build_sampling_info(bs, num_extends)
                    extend_with_prefix = num_extends > 0 and any(
                        forward_op.extend_prefix_lens
                    )
                    # Flip detection + per-slot scalar scatter + backend-owned
                    # RNG state refill. Runs OUTSIDE the CUDA graph. Generators
                    # are now backend-internal (pool-indexed, seeded on flip
                    # from sp.seed), so the event loop no longer threads them
                    # through.
                    if num_extends:
                        self.sampling_backend.set_prefill_chunks(
                            forward_op.extend_prefix_lens,
                            forward_op.input_lengths[:num_extends],
                            forward_op.prefill_lengths[:num_extends],
                        )
                    self.sampling_backend.prepare_step(
                        admission_ids=admission_ids,
                        request_pool_indices=req_pool_indices,
                        sampling_params_list=sampling_params_list,
                        num_tokens_per_req=self.config.output_length,
                    )
                    if self.drafter is not None:
                        self.drafter.prepare_round_sampling(sampling_params_list)
                    if timing_enabled:
                        sampling_prep_ms = (
                            time.perf_counter() - sampling_start
                        ) * 1000.0

                use_throwaway = (
                    num_extends > 0
                    and global_server_args_dict["enable_prefill_throwaway"]
                )
                with nvtx_range(
                    f"forward_step ext={num_extends} dec={bs - num_extends}",
                    color="blue",
                ), dsa_prefill_workspaces(
                    enabled=use_throwaway,
                    scratch=(
                        (workspace_pool(self.device), self.execution_stream)
                        if use_throwaway
                        else None
                    ),
                ):
                    self._log_dp_sampling_route(bs, ctx)
                    forward_step_start = 0.0
                    if timing_enabled:
                        graph_capable = self.forward_step.can_run(bs, ctx)
                        graph_padded_bs = (
                            self.forward_step.padded_bs(bs, ctx)
                            if graph_capable
                            else bs
                        )
                        forward_step_start = time.perf_counter()
                    (
                        output_tokens,
                        output_lengths,
                        output_logprobs,
                        output_cumulative_probs,
                        forward_logprobs,
                    ) = self.forward_step(
                        bs=bs,
                        ctx=ctx,
                        sampling_info=sampling_info,
                        extend_with_prefix=extend_with_prefix,
                        extend_prefix_lens=self.input_buffers.extend_prefix_lens_buf[
                            :num_extends
                        ],
                        extend_prefix_lens_cpu=self.input_buffers.extend_prefix_lens_cpu[
                            :num_extends
                        ],
                        extend_seq_lens=self.input_buffers.extend_seq_lens_buf[
                            :num_extends
                        ],
                        extend_seq_lens_cpu=self.input_buffers.extend_seq_lens_cpu[
                            :num_extends
                        ],
                        extend_replay_lens_cpu=self.input_buffers.extend_replay_lens_cpu[
                            :num_extends
                        ],
                        extend_prompt_lens_cpu=self.input_buffers.extend_prompt_lens_cpu[
                            :num_extends
                        ],
                        extend_state_checkpoint_lens_cpu=self.input_buffers.extend_state_checkpoint_lens_cpu[
                            :num_extends
                        ],
                        block_tables=block_tables,
                        block_tables_cpu=block_tables_cpu,
                        settle=settle,
                        **(
                            {"in_graph_decode_refresh": True}
                            if in_graph_decode_refresh
                            else {}
                        ),
                    )
                    if timing_enabled:
                        forward_step_ms = (
                            time.perf_counter() - forward_step_start
                        ) * 1000.0

                if not self._update_runtime_state_in_forward:
                    self._update_runtime_state(
                        req_pool_indices=self.input_buffers.state_write_req_pool_indices_buf[
                            :bs
                        ],
                        output_tokens=output_tokens,
                        accept_lengths=output_lengths,
                        input_lengths=self.input_buffers.input_lengths_buf[:bs],
                        num_extends=num_extends,
                        output_layout=ctx.output_layout,
                    )
            if self.drafter is not None and total_tokens > 0:
                self.drafter.observe_round_outcomes(
                    ctx,
                    output_lengths=output_lengths,
                    request_ends=self.request_ends[:bs],
                )
            with nvtx_range("output_d2h", color="green"):
                output_d2h_start = time.perf_counter() if timing_enabled else 0.0
                next_input_ids = None
                bootstrap_draft_probs = None
                spec_candidate_tokens = None

                # The candidate-vs-target compare reads input_ids_buf, which
                # the next step overwrites ahead of _wait_d2h_done(); keep this
                # diagnostic copy on execution_stream before outputs_ready.
                if (
                    LOG_SPEC_ACCEPT_LENGTHS
                    and self.config.spec_algo is not None
                    and num_extends == 0
                    and self.tree_spec is None
                ):
                    spec_candidate_tokens = self.input_buffers.input_ids_buf[
                        : bs * self.config.spec_num_tokens
                    ].to("cpu", non_blocking=True)

                # Merge invalid-draft bits on execution_stream before the packed
                # D2H so enabled guards ship them inside the single slab copy.
                if invalid_drafts is not None:
                    self.nan_guard.merge_invalid_drafts(invalid_drafts, num_extends)

                request_ends_dev = self.request_ends[:bs]
                nan_flags_dev = self.nan_guard.flags_device_view(bs)
                copy_event = self.device_module.Event()
                d2h_stream = self._d2h_stream
                if d2h_stream is not None:
                    self._outputs_ready_event.record(self.execution_stream)
                    d2h_stream.wait_event(self._outputs_ready_event)
                    # Direct stream switch avoids per-step StreamContext /
                    # _get_device_index Python overhead; finally restores execution_stream.
                    self.device_module.set_stream(d2h_stream)
                try:
                    # Output tokens were clamped in-place inside _forward_step
                    # (after merge_oov), preserving _output_slab_buf aliasing
                    # for the single-D2H fast path.
                    ring_event = (
                        copy_event if torch.device(self.device).type != "cpu" else None
                    )
                    packed = self.sampling_backend.copy_packed_step_outputs_d2h(
                        output_tokens,
                        output_lengths,
                        request_ends_dev,
                        nan_flags_dev,
                        done_event=ring_event,
                    )
                    if packed is not None:
                        (
                            output_tokens,
                            output_lengths,
                            output_request_ends,
                            output_nan_flags,
                        ) = packed
                    else:
                        if d2h_stream is not None:
                            _record_stream_if_device(output_tokens, d2h_stream)
                            _record_stream_if_device(output_lengths, d2h_stream)
                            _record_stream_if_device(request_ends_dev, d2h_stream)
                            _record_stream_if_device(nan_flags_dev, d2h_stream)
                        output_tokens = output_tokens.to("cpu", non_blocking=True)
                        output_lengths = output_lengths.to("cpu", non_blocking=True)
                        output_request_ends = request_ends_dev.to(
                            "cpu", non_blocking=True
                        )
                        output_nan_flags = (
                            nan_flags_dev.to("cpu", non_blocking=True)
                            if nan_flags_dev is not None
                            else None
                        )

                    if invalid_drafts is not None and nan_flags_dev is None:
                        if d2h_stream is not None:
                            _record_stream_if_device(invalid_drafts, d2h_stream)
                        output_nan_flags = self.nan_guard.flags_with_invalid_drafts(
                            invalid_drafts, num_extends
                        )

                    if output_logprobs is not None:
                        if d2h_stream is not None:
                            _record_stream_if_device(output_logprobs, d2h_stream)
                        output_logprobs = output_logprobs.to("cpu", non_blocking=True)
                    if output_cumulative_probs is not None:
                        if d2h_stream is not None:
                            _record_stream_if_device(
                                output_cumulative_probs, d2h_stream
                            )
                        output_cumulative_probs = output_cumulative_probs.to(
                            "cpu", non_blocking=True
                        )
                    if forward_logprobs is not None:
                        if d2h_stream is not None:
                            for tensor in vars(forward_logprobs).values():
                                _record_stream_if_device(tensor, d2h_stream)
                        forward_logprobs = forward_logprobs.to_host()
                    else:
                        forward_logprobs = ForwardLogprobs()
                finally:
                    if d2h_stream is not None:
                        self.device_module.set_stream(self.execution_stream)
                        copy_event.record(d2h_stream)
                        self._d2h_done_event.record(d2h_stream)
                    else:
                        copy_event.record()
                if timing_enabled:
                    output_d2h_ms = (time.perf_counter() - output_d2h_start) * 1000.0

            # Enqueued behind the output copies; the next forward or task completes the rest.
            if self.drafter is not None and total_tokens > 0:
                self.drafter.finish_round(ctx, self.forward_step.last_graph_bs)
            if capture_next_input_ids and num_extends > 0 and self.drafter is not None:
                # Prefill bootstrap completion covers the drafter's KV and
                # candidates (e.g. EAGLE-Harness writes future_input_map in
                # complete_round).
                if total_tokens > 0:
                    self.drafter.complete_round()
                if self.drafter.proposes_on_prefill:
                    next_input_ids = self.runtime_states.future_input_map.index_select(
                        0, self.input_buffers.req_pool_indices_buf[:num_extends]
                    ).to("cpu", non_blocking=True)
                if self.drafter.proposes_on_prefill and self.config.spec_num_tokens > 1:
                    final_rows = [
                        row
                        for row in range(num_extends)
                        if forward_op.extend_prefix_lens[row]
                        + forward_op.input_lengths[row]
                        == forward_op.prefill_lengths[row]
                    ]
                    if final_rows:
                        slots = torch.tensor(
                            [
                                forward_op.request_pool_indices[row]
                                for row in final_rows
                            ],
                            dtype=torch.int64,
                            device="cpu",
                            pin_memory=True,
                        ).to(self.device, non_blocking=True)
                        bootstrap_draft_probs = (
                            final_rows,
                            self.runtime_states.bootstrap_draft_probs(slots).to(
                                "cpu", non_blocking=True
                            ),
                        )
                if d2h_stream is not None:
                    # Keep the ring slot's own d2h completion event intact and
                    # return one copy_event covering both streams.
                    self.execution_stream.wait_event(self._d2h_done_event)
                    copy_event = self.device_module.Event()
                    copy_event.record(self.execution_stream)
                else:
                    copy_event.record()
            if self.forward_step.draft_overlap is not None:
                copy_event = self.forward_step.draft_overlap.fence_outputs(copy_event)

            if timing_enabled and (
                num_extends > 0 or self.log_step < 64 or self.log_step % 100 == 0
            ):
                has_mm, mm_count, mm_delta_count = MultimodalRuntime.timing_counts(
                    multimodal_context
                )
                logger.info(
                    "mm_timing forward_execute_ms total="
                    f"{(time.perf_counter() - timing_start) * 1000.0:.3f} input_fill="
                    f"{input_fill_ms:.3f} "
                    f"mrope={mrope_ms:.3f} sampling={sampling_prep_ms:.3f} "
                    f"forward_step={forward_step_ms:.3f} output_d2h={output_d2h_ms:.3f}"
                    " "
                    f"mode={forward_mode.name!s} bs={bs!s} total_tokens="
                    f"{total_tokens!s} graph={graph_capable!s} padded_bs="
                    f"{graph_padded_bs!s} "
                    f"has_mm={has_mm!s} mm_count={mm_count!s} mm_delta_count="
                    f"{mm_delta_count!s}",
                )

        return ModelExecutionResult(
            output_tokens=output_tokens,
            output_lengths=output_lengths,
            output_logprobs=output_logprobs,
            copy_event=copy_event,
            grammar_completion=grammar_completion,
            next_input_ids=next_input_ids,
            bootstrap_draft_probs=bootstrap_draft_probs,
            output_nan_flags=output_nan_flags,
            output_request_ends=output_request_ends,
            output_token_bound=self.runtime_states.vocab_size,
            spec_candidate_tokens=spec_candidate_tokens,
            input_token_logprobs=forward_logprobs.input_token_logprobs,
            # The plan rides along whether or not this rank scored the rows: a
            # pipeline stage without logits adopts the last stage's logprobs on
            # the commit path and pairs them with its own (mirrored) plan.
            input_logprob_plan=input_logprob_plan,
            input_top_logprobs_val=forward_logprobs.input_top_logprobs_val,
            input_top_logprobs_idx=forward_logprobs.input_top_logprobs_idx,
            input_token_ids_logprobs=forward_logprobs.input_token_ids_logprobs,
            output_top_logprobs_val=forward_logprobs.output_top_logprobs_val,
            output_top_logprobs_idx=forward_logprobs.output_top_logprobs_idx,
            full_vocab_topk=forward_logprobs.full_vocab_topk,
            full_vocab_logprobs=forward_logprobs.full_vocab_logprobs,
            output_token_cumulative_probs=output_cumulative_probs,
        )

    def _input_logprob_rows(
        self,
        plan: InputLogprobPlan | None,
        num_extends: int,
        total_tokens: int,
        query_shard: QueryShardPlan | None,
    ) -> InputLogprobRows | None:
        """Expand the plan into device rows, targets and slots for the logits processor.

        The per-slot triples become the flat row index (an ``arange`` per
        slot) and the slot of every row on the host, staged pinned and copied
        non-blocking like the other per-forward inputs: the forward thread
        never synchronizes on its per-round path. Each row's target is the next
        prompt token, read from the scheduler's shifted input ids that
        ``fill_input_buffers`` landed for this prefill (they cover the chunk
        boundary). A target outside the vocabulary flags its request through
        the NaN guard, which terminates it; the clamp only keeps the gather
        from faulting on a flagged row.

        Under a query shard every rank stages the whole plan's targets and
        slots (the shifted ids are the whole span on every rank; every rank
        scores every row once the planned activations are gathered, and the
        target audit flags the same requests everywhere) and keeps as its
        ``rows`` the ones inside its shard, as indices into it, with the
        per-rank counts of their gather and the index that puts the gathered
        rows back in plan order: host arithmetic over the shard's row tables
        (``QueryShardPlan.split_rows``).

        With the plan's token ids (the requests' ``token_ids_logprob_rows``)
        the same copy also lands, for every id, the result row it is scored
        at and the id itself, in plan order on every rank; the per-row
        offsets stay on the host. An id outside the vocabulary is handled
        like such a target.
        """
        if plan is None:
            return None
        if max(map(sum, zip(plan.row_starts, plan.counts))) > total_tokens:
            raise RuntimeError("input logprob plan names rows past the forward's input")
        counts = torch.tensor(plan.counts, dtype=torch.int64)
        slots_cpu = torch.repeat_interleave(torch.arange(len(plan.counts)), counts)
        first_row = torch.tensor(plan.row_starts, dtype=torch.int64) - (
            torch.cumsum(counts, dim=0) - counts
        )
        rows_cpu = torch.arange(plan.num_rows, dtype=torch.int64) + first_row[slots_cpu]
        split = None
        host = [rows_cpu, slots_cpu]
        if query_shard is not None and query_shard.size > 1:
            split = query_shard.split_rows(rows_cpu)
            host += [split.local_ids, split.to_rows_order]
        token_id_offsets: tuple[int, ...] = ()
        # Staged only when some planned row names an id: a forward whose
        # lists are all empty carries counts and no ids, and runs as one
        # without lists.
        if plan.token_ids:
            id_counts = torch.tensor(plan.token_id_counts, dtype=torch.int64)
            token_id_offsets = (0, *torch.cumsum(id_counts, dim=0).tolist())
            host += [
                torch.repeat_interleave(torch.arange(plan.num_rows), id_counts),
                torch.from_numpy(
                    np.frombuffer(plan.token_ids, dtype="<i4").astype(np.int64)
                ),
            ]
        staged = torch.cat(host)
        if is_pin_memory_available():
            staged = staged.pin_memory()
        staged = staged.to(self.device, non_blocking=True)
        rows, slots, *shard_rows = torch.split(staged, [t.shape[0] for t in host])
        targets = self.input_buffers.shifted_prefill_ids_buf[rows].to(torch.int64)
        self.nan_guard.audit_input_logprob_targets(
            targets, slots, num_extends, self.runtime_states.vocab_size
        )
        targets.clamp_(0, self.runtime_states.vocab_size - 1)
        token_id_rows = token_ids = None
        if plan.token_ids:
            # Peeled off the end, so ``shard_rows`` keeps what the shard staged.
            *shard_rows, token_id_rows, token_ids = shard_rows
            self.nan_guard.audit_input_logprob_targets(
                token_ids,
                slots,
                num_extends,
                self.runtime_states.vocab_size,
                token_id_rows,
            )
            token_ids.clamp_(0, self.runtime_states.vocab_size - 1)
        rows_per_rank = gathered_to_rows = None
        num_input_rows = total_tokens
        if split is not None:
            rows, gathered_to_rows = shard_rows
            rows_per_rank = split.rows_per_rank
            num_input_rows = query_shard.local_rows
        return InputLogprobRows(
            rows=rows,
            targets=targets,
            slots=slots,
            num_input_rows=num_input_rows,
            chunk_tokens=self.config.input_logprob_chunk_tokens,
            rows_per_rank=rows_per_rank,
            gathered_to_rows=gathered_to_rows,
            top_k=plan.top_k,
            token_id_rows=token_id_rows,
            token_ids=token_ids,
            token_id_offsets=token_id_offsets,
        )

    def write_remote_spec_candidate_ids(
        self, req_pool_idx: int, candidate_ids: list[int], draft_probs: bytes | None
    ) -> None:
        if isinstance(self, ModelExecutor):
            self._invalidate_steady_decode_state()
        # Remote spec candidates are CPU materialized; enqueue the H2D copy and
        # future_input_map update on execution_stream. The next forward's input
        # prep already waits on execution_stream before reading runtime state.
        with self.device_module.stream(self.execution_stream):
            # Earlier pipeline stages do not own the drafter or verifier.
            self.runtime_states.write_remote_spec_candidate_ids(
                req_pool_idx,
                candidate_ids,
                draft_probs if self.drafter is not None else None,
            )

    @property
    def draft_field_writer(self):
        """Whoever writes this rank's draft cache fields, or None.

        The context producer when configured (pipeline DSpark), else the
        drafter. Its ``supports_pd_layerwise_finalization`` says whether the
        rank can finalize layerwise CachePD writes with speculation on; this
        is the one place that choice is made.
        """
        if self.dspark_context_producer is not None:
            return self.dspark_context_producer
        return self.drafter

    def register_draft_final_step_counter(self, step_counter) -> None:
        """Publish one CachePD step after a supported drafter's complete run."""
        writer = self.draft_field_writer
        if writer is None or not writer.supports_pd_layerwise_finalization:
            raise RuntimeError(
                "the speculative drafter cannot finalize layerwise CachePD writes"
            )
        if self.draft_attn_backend is None:
            raise RuntimeError("draft-final CachePD readiness requires a draft backend")
        if self.draft_attn_backend is self.attn_backend:
            raise RuntimeError(
                "draft-final CachePD readiness requires distinct target and draft backends"
            )
        self._draft_final_step_counter = step_counter

    def _record_draft_final_cache_step(self, num_extends: int) -> None:
        step_counter = self._draft_final_step_counter
        if step_counter is not None and num_extends > 0:
            step_counter.record_cache()

    def prepare_remote_cache_slots(
        self,
        req_pool_indices: list[int],
        *,
        remote_prefill: scheduler.Forward.Batch,
    ) -> None:
        """Clear backend restore state before publishing RDMA destinations.

        A slot granted to a remote admission may be a victim's the same
        plan retracted: the snapshot store reads the victim's slot state on
        the write stream and fences the default stream, so this write
        orders behind the default stream like ``_write_valid_cache_lengths``
        does -- or it could race the export.
        """
        self._invalidate_steady_decode_state()
        slots = [int(slot) for slot in req_pool_indices]
        self.execution_stream.wait_stream(self.default_stream)
        with self.device_module.stream(self.execution_stream):
            if self.attn_backend.needs_remote_cache_admissions:
                admissions = RemoteCacheAdmission.from_prefill(remote_prefill, slots)
                self.attn_backend.prepare_remote_cache_admissions(admissions)
            else:
                self.attn_backend.prepare_remote_cache_slots(slots)

    def mark_remote_cache_ready(self, req_pool_idx: int) -> None:
        """Arm backend first-decode hydration after remote transfer success."""
        with self.device_module.stream(self.execution_stream):
            self.attn_backend.mark_remote_cache_ready(int(req_pool_idx))
