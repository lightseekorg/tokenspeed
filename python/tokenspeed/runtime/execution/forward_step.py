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

import bisect
import dataclasses
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import tqdm
from tokenspeed_kernel.workspace import capture_session

from tokenspeed.runtime.engine.gc_hooks import freeze_gc as freeze_gc
from tokenspeed.runtime.execution._draft_overlap import (
    DRAFT_GRAPH_OVERLAP_ENV,
    DecodeGraphOverlap,
    draft_overlap_ineligibility,
    resolve_draft_overlap,
)
from tokenspeed.runtime.execution.adaptive_verify_layout import (
    layout_owns_recurrent_state_commit,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.cudagraph_memory import (
    CapturedLadder,
    probe_positions,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.graph_ptr_guard import (
    graph_debug_enabled,
    snapshot_graph_metadata,
    verify_graph_metadata,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.memory_delta import (
    MemoryDeltaObserver,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.types import ForwardLogprobs
from tokenspeed.runtime.layers.attention.backends.base import (
    AttentionBackend,
    tree_verify_query_width,
)
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    compute_max_logical_pages_for_capture,
)
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask
from tokenspeed.runtime.moe.expert_location import (
    get_global_expert_location_metadata,
)
from tokenspeed.runtime.sampling.backends.base import CUDA_GRAPH_VARIANT_DEFAULT
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.utils import (
    get_available_gpu_memory,
    get_colorful_logger,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.backends.base import (
        GraphStateCommit,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.moe.source_rows import MoESourceRows
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend

logger = get_colorful_logger(__name__)


_is_capture_mode = False
_is_cuda_graph_phase = False


def get_is_capture_mode() -> bool:
    return _is_capture_mode


def get_is_cuda_graph_phase() -> bool:
    return _is_cuda_graph_phase


@dataclasses.dataclass(frozen=True)
class DecodeLadderArgs:
    """The executor config fields the decode graph ladder is built from
    (``get_batch_sizes_to_capture``), as ``ModelExecutorConfig.from_server_args``
    takes them."""

    cudagraph_capture_sizes: list[int] | None
    max_num_seqs: int
    data_parallel_size: int
    disable_cuda_graph_padding: bool
    max_cudagraph_capture_size: int


@dataclasses.dataclass(frozen=True)
class DecodeGraphCapturePlan:
    """One physical target graph and the existing sampler route it reuses."""

    bs: int
    graph_variant: str
    sampler_variant: str
    query_tokens: int

    @property
    def graph_key(self) -> tuple[str, int]:
        return self.graph_variant, self.bs


def get_batch_sizes_to_capture(
    config: ModelExecutorConfig | DecodeLadderArgs,
) -> list[int]:
    """Compute the sorted, unique decode CUDA-graph batch sizes to capture.

    Args:
        config: Executor or ladder configuration supplying explicit
            ``cudagraph_capture_sizes`` (if set), padding mode, and batch caps.

    Returns:
        Ascending list of positive batch sizes up to the effective capture cap.
    """
    capture_bs = config.cudagraph_capture_sizes
    max_bs = config.max_num_seqs // max(config.data_parallel_size, 1)
    effective_max = min(config.max_cudagraph_capture_size, max_bs)

    if capture_bs is None:
        if config.disable_cuda_graph_padding:
            capture_bs = list(range(1, 33)) + [64, 96, 128, 160]
            stride = 32
        else:
            capture_bs = [1, 2, 4] + [i * 8 for i in range(1, 21)]
            # Keep stride 8 across common high-concurrency buckets up to 448,
            # then step by 16 above that bound.
            dense_cap = min(effective_max, 448)
            if dense_cap > capture_bs[-1]:
                capture_bs += list(range(capture_bs[-1] + 8, dense_cap, 8))
                capture_bs.append(dense_cap)
            stride = 16
        # The default ladder ends at 160 (448 when padded); extend to cap.
        if effective_max > capture_bs[-1]:
            capture_bs += list(range(capture_bs[-1] + stride, effective_max, stride))
            capture_bs.append(effective_max)

    if max(capture_bs) > max_bs:
        capture_bs = list(sorted(set(capture_bs + [max_bs - 1] + [max_bs])))

    # Ascending and unique: padding bisects the ladder for a batch's graph.
    return sorted({bs for bs in capture_bs if 0 < bs <= effective_max})


global_graph_memory_pool = None


def prepare_capture_metadata(
    attn_backend: AttentionBackend,
    draft_attn_backend: AttentionBackend | None,
    *,
    memory_saver_adapter: TorchMemorySaverAdapter,
    batch_size: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: dict[str, torch.Tensor],
    num_tokens: int,
    cuda_graph_variant: str,
    verify_layout=None,
) -> None:
    """Initialize target and draft capture state in the restorable metadata pool."""
    backends = [attn_backend]
    if draft_attn_backend is not None:
        backends.append(draft_attn_backend)
    with memory_saver_adapter.named_region("attention_state"):
        for backend in backends:
            backend.init_forward_metadata_capture_cuda_graph(
                batch_size,
                req_pool_indices,
                seq_lens,
                ForwardMode.DECODE,
                block_tables=block_tables,
                num_tokens=(
                    num_tokens
                    if backend is attn_backend
                    else (
                        batch_size * verify_layout.candidate_width
                        if verify_layout is not None
                        else num_tokens
                    )
                ),
                cuda_graph_variant=cuda_graph_variant,
                **(
                    {
                        "verify_layout": verify_layout,
                        "decode_query_indptr": verify_layout.query_start_loc,
                    }
                    if backend is attn_backend and verify_layout is not None
                    else {}
                ),
            )


def prepare_draft_extend_metadata(
    draft_attn_backend: AttentionBackend,
    drafter: BaseDrafter,
    *,
    padded_bs: int,
    num_extends: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    forward_mode: ForwardMode,
    **kwargs,
) -> None:
    """The draft backend's metadata for an extend or mixed forward.

    One draft metadata contract for every backend family, the same two steps
    as the pure-decode path: the prefill init reads the accepted-prefix
    seq_lens view, then the unified refresh prepares the draft's step-1+
    decode metadata. Drafters republish their in-loop seq_lens edits through
    advance_draft_forward_metadata / update_draft_forward_metadata. Called by
    the forward step for every extend and by the drafter prefill graph's
    capture for its dummy extends, so both prepare the same state.

    Args:
        draft_attn_backend: The draft model's attention backend.
        drafter: The drafter; its ``draft_seq_lens_buf`` is seeded for the
            round (the DFLASH drafter reads it directly; Eagle advances it per
            step), and it takes the round's ``block_tables``.
        padded_bs: Requests in the forward.
        num_extends: Leading extend requests.
        req_pool_indices: ``[padded_bs]`` request-pool slots.
        seq_lens: ``[>= padded_bs]`` cache lengths after this forward.
        forward_mode: EXTEND or MIXED.
        **kwargs: The target's extend metadata arguments, passed on unchanged
            (the extend lengths, ``block_tables`` and the rest).
    """
    draft_seq_lens = drafter.draft_seq_lens_buf[:padded_bs]
    draft_seq_lens.copy_(seq_lens[:padded_bs])
    if not draft_attn_backend.query_sharded:
        # A sharded target may have an unsharded draft (``draft_unsharded`` in
        # ``model_wide_kwargs``): passing the target's plan on would claim a
        # sharding the draft never sees, and a backend that cannot attend one
        # refuses it (``reject_query_shard``).
        kwargs = {**kwargs, "query_shard": None}
    draft_attn_backend.init_forward_metadata(
        bs=padded_bs,
        num_extends=num_extends,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        forward_mode=forward_mode,
        **kwargs,
    )
    # Step two: the draft's step-1+ decode metadata for this round, via the
    # same refresh the pure-decode path uses. Plain 1-token rows --
    # deliberately NOT the packed verify width: V4's packed-decode arm would
    # clobber forward_prefill_metadata with a DECODE-mode object and break the
    # draft's first-step prefill. Refresh writes decode-slot metadata only, so
    # rounds that run no decode steps (vanilla MTP extend depths, DFLASH block
    # decode) simply leave it unread or overwrite it per step.
    draft_attn_backend.refresh_decode_metadata(
        padded_bs,
        padded_bs,
        req_pool_indices,
        draft_seq_lens,
        forward_mode=ForwardMode.DECODE,
        num_extends=num_extends,
        block_tables=kwargs.get("block_tables"),
    )
    drafter.round_block_tables = kwargs.get("block_tables")


class DeepEPCudaGraphRunnerAdapter:
    """Manages DeepEP dispatch mode consistency across CUDA graph capture/replay.

    During capture the forward pass (including DeepEP low-latency RDMA
    dispatch/combine) is recorded. On replay the Python wrapper code
    that normally sets dispatch mode and manages the RDMA workspace
    never re-executes. This adapter restores both before each replay.

    Follows the same CUDA graph replay contract as the upstream DeepEP runner.
    """

    def __init__(self):
        self._active = False

    @staticmethod
    def _get_buffer_cls():
        try:
            from tokenspeed_kernel.ops.communication.deep_ep import (
                DeepEPBuffer,
            )

            return DeepEPBuffer
        except ImportError:
            return None

    def capture(self):
        """Call before ``torch.cuda.graph()`` capture."""
        cls = self._get_buffer_cls()
        if cls is None or cls._buffer is None:
            return
        self._active = True
        cls.set_dispatch_mode_as_low_latency()

    def replay(self):
        """Call before every ``graph.replay()``; restores the low-latency
        dispatch mode.

        The low-latency workspace is cleaned only on a real normal ->
        low-latency transition (``set_dispatch_mode_as_low_latency``): a
        normal-mode forward reuses the RDMA buffer the low-latency kernels
        signal through. Between consecutive low-latency forwards each
        dispatch / combine already clears the other half of its double
        buffer for the next call, so cleaning before every replay only adds
        a full-workspace kernel to every decode step.
        """
        if not self._active:
            return
        cls = self._get_buffer_cls()
        if cls is None or cls._buffer is None:
            return
        cls.set_dispatch_mode_as_low_latency()


def live_graph_outputs(outputs: tuple, bs: int, max_tokens_per_req: int) -> tuple:
    """A captured decode graph's outputs, sliced to the live batch.

    ``outputs`` is what the captured forward returned: ``(output_tokens,
    output_lengths, output_logprobs, output_cumulative_probs,
    forward_logprobs)`` for the padded batch. The sampled-token columns keep
    ``bs * max_tokens_per_req`` rows and the lengths ``bs``; a decode graph
    never gathers prompt logprobs or JSON top-k alternatives. Its optional binary
    full-vocabulary rows use the same live-token slice as sampled logprobs.
    """
    tokens, lengths, logprobs, cumulative_probs, forward_logprobs = outputs
    rows = bs * max_tokens_per_req
    if forward_logprobs is not None:
        if any(
            value is not None
            for value in (
                forward_logprobs.input_token_logprobs,
                forward_logprobs.input_top_logprobs_val,
                forward_logprobs.input_top_logprobs_idx,
                forward_logprobs.input_token_ids_logprobs,
                forward_logprobs.output_top_logprobs_val,
                forward_logprobs.output_top_logprobs_idx,
            )
        ):
            raise RuntimeError(
                "a decode graph returned eager-only prompt or top-k logprobs"
            )
        forward_logprobs = ForwardLogprobs(
            full_vocab_topk=forward_logprobs.full_vocab_topk[:rows],
            full_vocab_logprobs=forward_logprobs.full_vocab_logprobs[:rows],
        )
    return (
        tokens[:rows],
        lengths[:bs],
        None if logprobs is None else logprobs[:rows],
        None if cumulative_probs is None else cumulative_probs[:rows],
        forward_logprobs,
    )


def mega_moe_stages_whole_batches(
    *, attention_tp_size: int, moe_tp_ep_size: int
) -> bool:
    """Whether each rank's MegaMoE input is its attention-DP group's whole batch.

    MegaMoE dispatches and combines across ranks itself, so a model hands it
    the rows the attention output leaves on the rank. With attention TP 1
    those are the rank's own batch. With attention TP equal to the MoE TP x EP
    size the attention output is all-reduced, so every rank holds its group's
    whole batch. Any other attention TP reduce-scatters the batch into
    contiguous shards (Qwen3.5's DP4/TP2/EP8), and a shard's live rows are not
    the live requests' share of its rows. A padded decode replay therefore
    writes MegaMoE's live-request counts (``mega_moe_live_requests``) only
    under the first two layouts.

    Args:
        attention_tp_size: The attention TP group size.
        moe_tp_ep_size: The MoE TP x EP group size.

    Returns:
        True when every rank stages its group's whole padded batch.
    """
    return attention_tp_size in (1, moe_tp_ep_size)


def _update_npu_graph_lengths(graph: object, seq_lens: torch.Tensor) -> None:
    """Refresh captured NPU graph sequence lengths unless no op registered updates."""
    if getattr(graph, "auto_dispatch_capture", False) is True:
        dispatch = getattr(graph, "graph_dispatch_mode", None)
        records = getattr(dispatch, "graph_dispatch_records", None)
        # Only skip when torch_npu explicitly recorded 0 update callbacks.
        if type(records) is list and not records:
            return
    # Update callbacks write the inference tensors created at capture.
    with torch.inference_mode():
        lengths = seq_lens.to("cpu").tolist()
        graph.update(cpu_update_input=[{"actual_seq_lengths_kv": lengths}])


@dataclasses.dataclass(frozen=True)
class CapturedDecodeGraph:
    """The executable, its output views and its state writer share a lifetime."""

    graph: object
    outputs: tuple
    state_commit: GraphStateCommit | None


class ForwardStepRunner:
    """Owns one forward step end to end: metadata prep, then execution.

    Every decode prepares its metadata through the single refresh path
    (``refresh_decode_metadata``, see docs/design/unified_path.md); extend and
    mixed batches construct theirs via ``init_forward_metadata``. Execution is
    then either replaying a captured CUDA graph (decode at a captured batch
    size) or running the same forward Python the graph recorded.

    Callers always use the same interface::

        output_tokens, output_lengths, output_logprobs = runner(
            bs, ctx, sampling_info,
            extend_with_prefix=..., extend_prefix_lens=..., ...,
            block_tables=block_tables,
        )
    """

    # Class-level defaults for __new__-constructed unit-test stubs; __init__
    # declares and initializes every instance field explicitly.
    in_graph_decode_refresh_enabled: bool = False
    in_graph_decode_refresh_active: bool = False
    _published_group_ids: frozenset[str] = frozenset()
    _last_validated_block_tables: BatchBlockTables | None = None
    _mega_moe_live_requests: torch.Tensor | None = None
    _mega_moe_live_state: tuple[int, int] = (1, 1)

    def __init__(
        self,
        forward_func: Callable,
        attn_backend: AttentionBackend,
        token_to_kv_pool: CachePool,
        input_buffers: InputBuffers,
        config: ModelExecutorConfig,
        draft_attn_backend: AttentionBackend | None = None,
        draft_token_to_kv_pool: CachePool | None = None,
        drafter: BaseDrafter | None = None,
        capturable_grammar=None,
        eager_grammar_buffers=None,
        sampling_backend: SamplingBackend | None = None,
        runtime_states: RuntimeStates | None = None,
        decode_graph_supported: bool = True,
        moe_source_rows: tuple[MoESourceRows, ...] = (),
        *,
        capture_stream: torch.Stream | None = None,
    ):
        self.config = config
        self.moe_source_rows: tuple[MoESourceRows, ...] = moe_source_rows
        self.attn_backend = attn_backend
        self.draft_attn_backend = draft_attn_backend
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.token_to_kv_pool = token_to_kv_pool
        self.drafter = drafter
        self.dp_local_graph = config.enable_dp_local_cuda_graph
        if self.dp_local_graph and moe_source_rows:
            raise ValueError(
                "MoE source rows require globally padded Decode graphs: "
                "--enable-dp-local-cuda-graph does not supply peer graph capacities"
            )
        if self.dp_local_graph and drafter is None:
            raise ValueError(
                "--enable-dp-local-cuda-graph requires a supported drafter"
            )
        if drafter is not None:
            drafter.configure_decode_graph_scope(local=self.dp_local_graph)
        self.sampling_backend = sampling_backend
        self.input_buffers = input_buffers
        self.capturable_grammar = capturable_grammar
        self.eager_grammar_buffers = eager_grammar_buffers
        self.runtime_states = runtime_states
        self.disable_padding = config.disable_cuda_graph_padding
        self.device = config.device
        self.device_module = torch.get_device_module(self.device)
        # The memory saver can release the decode graph's private pool.
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=config.enable_memory_saver, device=self.device
        )
        self.gpu_id = config.gpu_id
        self.global_rank = config.global_rank
        # Physical extent: capture tables must cover the spec-verify overshoot
        # of a finished request lingering one overlap step.
        self.context_len = config.physical_context_len
        self.vocab_size = config.vocab_size
        self.grammar_backend = config.grammar_backend
        self.capture_bs = get_batch_sizes_to_capture(config)
        # Two distinct maxima: graphs exist only for the capture ladder
        # (bounded by max_cudagraph_capture_size), but the persistent decode
        # buffers cover every decode batch this rank can serve, so a decode
        # above the ladder runs the same refresh path with no graph — the
        # ladder is a performance subset, never a capacity limit.
        self.max_capture_bs = max(self.capture_bs)
        self.max_decode_bs = max(
            config.max_num_seqs // max(config.data_parallel_size, 1),
            self.max_capture_bs,
        )
        self.max_tokens_per_req = (
            config.spec_num_tokens if config.spec_algo is not None else 1
        )
        self.overlap_schedule_depth = config.overlap_schedule_depth
        self.dp_size = config.data_parallel_size
        self.world_size = config.world_size
        # User intent (enforce_eager), a backend-declared restriction
        # (resolve_cuda_graph_support in ModelExecutor), or a role with no
        # decode step to capture: the prefill role of a disaggregated
        # deployment runs extend forwards only, and its verify-width-1
        # attention configuration has no verify scratch for a DECODE-shaped
        # dummy anyway. The unified refresh still serves eager decode either
        # way; the prefill graph is gated separately (PrefillGraph.disable).
        self.disable = (
            config.enforce_eager or not decode_graph_supported or config.prefill_only
        )
        # Backends alias their cache_seqlens buffer. Draft backend aliases
        # the drafter-owned draft_seq_lens to keep InputBuffers read-only.
        incremental_slot_count = (
            config.max_req_pool_size + 1 if not config.prefill_only else 0
        )
        with self.memory_saver_adapter.named_region("attention_state"):
            attn_backend.init_cuda_graph_state(
                self.max_decode_bs,
                cache_group_specs=tuple(token_to_kv_pool.arena.cache_group_specs),
                cache_group_page_counts=(
                    token_to_kv_pool.arena.cache_group_page_counts
                ),
                max_tokens_per_req=self.max_tokens_per_req,
                overlap_schedule_depth=self.overlap_schedule_depth,
                max_extend_tokens=config.prefill_graph_max_tokens,
                incremental_slot_count=incremental_slot_count,
            )
            if draft_attn_backend not in (None, attn_backend):
                draft_attn_backend.init_cuda_graph_state(
                    self.max_decode_bs,
                    cache_group_specs=tuple(
                        draft_token_to_kv_pool.arena.cache_group_specs
                    ),
                    cache_group_page_counts=(
                        draft_token_to_kv_pool.arena.cache_group_page_counts
                    ),
                    max_tokens_per_req=self.max_tokens_per_req,
                    overlap_schedule_depth=self.overlap_schedule_depth,
                    max_extend_tokens=config.prefill_graph_max_tokens,
                    incremental_slot_count=incremental_slot_count,
                )

        # One placeholder table set serves capture, the idle replay and any
        # pre-contract warmup: per published group, a zero (null-page) table
        # of the full capture width — always-contract delivery, so no backend
        # carries a "no tables" arm. Allocated once, sliced per call.
        with self.memory_saver_adapter.named_region("attention_state"):
            self._placeholder_tables = {
                str(spec.group_id): torch.zeros(
                    (
                        self.max_decode_bs,
                        compute_max_logical_pages_for_capture(
                            spec,
                            max_context_len=(
                                self.max_tokens_per_req * self.max_decode_bs
                                if self.context_len <= 0
                                else self.context_len
                            ),
                            max_tokens_per_req=self.max_tokens_per_req,
                            overlap_schedule_depth=self.overlap_schedule_depth,
                        ),
                    ),
                    dtype=torch.int32,
                    device=self.device,
                )
                for spec in token_to_kv_pool.arena.cache_group_specs
            }

        self.graphs: dict[tuple[str, int], CapturedDecodeGraph] = {}
        self.last_graph_key: tuple[str, int] | None = None
        self._reported_query_graphs: set[tuple[str, int, int | None]] = set()
        self._decode_query_tokens: int | None = None
        # Persistent device control pair [actual_bs, padded_bs] in CPU-backed
        # runtime_states so in-graph decode refresh serves any actual_bs <= padded_bs
        # with zero H2D in steady state and zero ordinary-pool occupancy on release.
        with self.memory_saver_adapter.named_region("runtime_states"):
            self._decode_step_ctrl = torch.zeros(
                2, dtype=torch.int32, device=self.device
            )
        self._decode_step_ctrl_host: tuple[int, int] = (-1, -1)
        self.in_graph_decode_refresh_enabled: bool = False
        self.in_graph_decode_refresh_active: bool = False
        self._published_group_ids: frozenset[str] = frozenset(
            str(spec.group_id) for spec in token_to_kv_pool.arena.cache_group_specs
        )
        self._last_validated_block_tables: BatchBlockTables | None = None
        # TOKENSPEED_GRAPH_DEBUG=1: capture-time tensor-identity snapshots,
        # re-verified before every replay (graph_ptr_guard). Off by default —
        # replays then pay a single bool check.
        self._graph_debug = graph_debug_enabled()
        self._metadata_snapshots: dict[tuple[str, int], dict[str, dict]] = {}

        self._forward_func: Callable | None = forward_func
        self.deepep_adapter = DeepEPCudaGraphRunnerAdapter()
        # The expert load counters' live-row mask (None without load
        # recording): a padded replay marks its filler rows before the graph
        # runs and clears the mark after, so the router counts real rows only.
        placement = get_global_expert_location_metadata()
        self._expert_load_rows: ExpertLoadRowMask | None = (
            placement.load_rows if placement is not None else None
        )
        if config.enable_adaptive_verify and self._expert_load_rows is not None:
            self._expert_load_rows.validate_packed()
        # MegaMoE stages a padded replay's filler rows with no experts, and
        # Gluon Petit dispatches and combines only the live rows: the replay
        # writes its (live, padded) request counts here and (1, 1) after, so
        # eager and prefill-graph forwards route every row. It stays None, and
        # the MoE routes every row, unless every rank stages its attention-DP
        # group's whole batch.
        self._mega_moe_live_requests: torch.Tensor | None = None
        self._mega_moe_live_state: tuple[int, int] = (1, 1)
        whole_batches = mega_moe_stages_whole_batches(
            attention_tp_size=config.attention_tp_size,
            moe_tp_ep_size=config.moe_tp_ep_size,
        )
        if torch.device(self.device).type == "cuda" and whole_batches:
            # Imported here: layers.moe imports this module (latent.py).
            from tokenspeed.runtime.layers.moe.utils import (
                get_moe_backend,
                moe_live_requests,
            )

            live = moe_live_requests(get_moe_backend(), self.device)
            if live is not None:
                self._mega_moe_live_requests = live.pair
        # Prefill borrows this stream even when decode capture is disabled.
        # Standalone runners without an executor own their capture stream.
        self.stream = (
            capture_stream
            if capture_stream is not None
            else self.device_module.Stream()
        )
        self.draft_overlap: DecodeGraphOverlap | None = None
        overlap_setting = os.environ.get(DRAFT_GRAPH_OVERLAP_ENV)
        if overlap_setting is None and self._can_use_full_in_graph_decode_zero_gap():
            if self.global_rank == 0:
                logger.info(
                    "In-graph decode refresh and state commit cover the decode "
                    "step; decode graphs run without draft graph overlap"
                )
        elif resolve_draft_overlap(
            overlap_setting,
            self._draft_overlap_ineligibility,
            log=self.global_rank == 0,
        ):
            self.draft_overlap = DecodeGraphOverlap()
        if self.drafter is not None:
            self.drafter.decode_overlap = self.draft_overlap

    def supports_in_graph_decode_refresh(
        self, *, validate_page_ids: bool, draft_tree: bool
    ) -> bool:
        """Shared eligibility after target and draft graph state initialization."""
        return (
            not validate_page_ids
            and not draft_tree
            and not self.config.enable_adaptive_verify
            and (
                self.runtime_states is None
                or not self.runtime_states.has_request_token_history
            )
            and (self.drafter is None or self.drafter.supports_in_graph_decode_refresh)
            and self.attn_backend.supports_in_graph_decode_refresh()
            and (
                self.draft_attn_backend in (None, self.attn_backend)
                or self.draft_attn_backend.supports_in_graph_decode_refresh()
            )
        )

    def _can_use_full_in_graph_decode_zero_gap(self) -> bool:
        """Auto-disable draft overlap only when state commit is covered too."""
        return (
            not self.disable
            and self.drafter is not None
            and self.drafter.supports_concurrent_state_commit
            and isinstance(self.attn_backend, AttentionBackend)
            and (
                self.draft_attn_backend in (None, self.attn_backend)
                or isinstance(self.draft_attn_backend, AttentionBackend)
            )
            and isinstance(self.input_buffers, InputBuffers)
            and self.input_buffers.can_gather_decode_ids(
                self.config.grammar_backend, self.capturable_grammar
            )
            and self.supports_in_graph_decode_refresh(
                validate_page_ids=envs.TOKENSPEED_VALIDATE_PAGE_IDS.get(),
                draft_tree=bool(self.config.spec_draft_tree),
            )
            and not self.attn_backend.replay_retirement_enabled()
        )

    @property
    def last_graph_bs(self) -> int | None:
        """Padded batch size of the last decode replay, or None after eager."""
        return self.last_graph_key[1] if self.last_graph_key is not None else None

    def _draft_overlap_ineligibility(self) -> str | None:
        """This runner's first unmet draft-overlap condition (stream and state ownership)."""
        config = self.config

        def cache_layers() -> tuple[set[int], set[int]]:
            draft_pool = self.draft_token_to_kv_pool
            return set(self.token_to_kv_pool.field_layer_range), (
                set(draft_pool.field_layer_range) if draft_pool is not None else set()
            )

        return draft_overlap_ineligibility(
            nvidia_decode_graphs=torch.device(self.device).type == "cuda"
            and torch.version.hip is None
            and not self.disable,
            pp_size=config.pp_size,
            dp_size=self.dp_size,
            spec_algo=config.spec_algo,
            drafter=self.drafter,
            grammar_backend=config.grammar_backend,
            shared_moe_row_masks=self._expert_load_rows is not None
            or self._mega_moe_live_requests is not None,
            cache_layers=cache_layers,
            separate_metadata=self.attn_backend is not self.draft_attn_backend,
        )

    # ------------------------------------------------------------------
    # Graph capture
    # ------------------------------------------------------------------

    def capture(
        self,
        *,
        entries: int | None,
        observer: MemoryDeltaObserver,
    ):
        """
        Capture CUDA graphs for all configured batch sizes.

        Args:
            entries: Capture only the positions a probe of ``entries`` samples,
                for a caller that measures a sample rather than serving from
                it. None captures the whole ladder.
            observer: Measured around each capture, for the same caller.
        """
        rank = self.global_rank
        # Capture backend-declared variants with their original sampler routes.
        capture_plans = self._capture_plans_by_variant()
        ladders = self._capture_ladders(capture_plans, entries)
        capture_items = [
            plans[i]
            for variant, plans in capture_plans.items()
            for i in ladders[f"decode:{variant}"].sampled
        ]
        capture_range = tqdm.tqdm(capture_items) if rank == 0 else capture_items
        if rank == 0:
            batch_sizes = list(dict.fromkeys(plan.bs for plan in capture_items))
            logger.info(f"Capturing batches: {batch_sizes!s}")
        for plan in capture_range:
            bs = plan.bs
            variant = plan.graph_variant
            if rank == 0:
                avail_mem = get_available_gpu_memory(
                    self.device, self.gpu_id, empty_cache=False
                )
                variant_desc = (
                    ""
                    if variant == CUDA_GRAPH_VARIANT_DEFAULT
                    else f" variant={variant}"
                )
                capture_range.set_description(
                    f"Capturing batches ({bs=}{variant_desc} {avail_mem=:.2f} GB)"
                )
            self.graphs[plan.graph_key] = self._capture_one(
                plan, observer=observer.measure(f"decode:{variant}")
            )

    def _capture_plans_by_variant(self) -> dict[str, list[DecodeGraphCapturePlan]]:
        if self.disable:
            return {}
        plans: dict[str, list[DecodeGraphCapturePlan]] = {}
        for bs in sorted(self.capture_bs, reverse=True):
            for plan in self._cuda_graph_capture_plans(bs):
                plans.setdefault(plan.graph_variant, []).append(plan)
        return plans

    def capture_query_sizes(self) -> Iterator[int]:
        """Yield physical target row counts, including packed verify variants."""
        for plans in self._capture_plans_by_variant().values():
            for plan in plans:
                yield plan.query_tokens

    def capture_ladders(self, entries: int | None) -> dict[str, CapturedLadder]:
        """Each variant's batch sizes off the plan, and the positions ``entries`` samples.

        One series each: a variant opens its own captured buffers, so its
        first capture is a one-off that must not be extrapolated across the
        ladder entries the probe did not sample.
        """
        return self._capture_ladders(self._capture_plans_by_variant(), entries)

    @staticmethod
    def _capture_ladders(
        plans: dict[str, list[DecodeGraphCapturePlan]], entries: int | None
    ) -> dict[str, CapturedLadder]:
        return {
            f"decode:{variant}": CapturedLadder(
                [plan.bs for plan in items], probe_positions(len(items), entries)
            )
            for variant, items in plans.items()
        }

    def release_graphs(self) -> None:
        """Drop the captured graphs and the pool they share.

        The buffers the graphs recorded belong to the bound cache pool, so a
        caller that rebinds releases here first. The module-level mempool
        handle goes with them: the next capture starts a fresh one rather
        than reusing blocks these graphs still name.
        """
        global global_graph_memory_pool

        self.reset_mega_moe_live_requests()
        self.reset_decode_step_ctrl()
        self._last_validated_block_tables = None
        if self.draft_overlap is not None:
            self.draft_overlap.release()
        self.graphs.clear()
        self._metadata_snapshots.clear()
        self._reported_query_graphs.clear()
        # The tables name no arena; only the graphs and their pool go.
        global_graph_memory_pool = None

    def sampler_capture_variants(self) -> tuple[str, ...]:
        """Declared decode sampling variants for capture and eager warmup."""
        if self.sampling_backend is None:
            return (CUDA_GRAPH_VARIANT_DEFAULT,)
        return tuple(
            dict.fromkeys(
                (
                    CUDA_GRAPH_VARIANT_DEFAULT,
                    *self.sampling_backend.cuda_graph_capture_variants(
                        self.max_tokens_per_req
                    ),
                )
            )
        )

    def warmup_eager_sampling_variants(self, logits: torch.Tensor | None) -> None:
        """Warm non-default decode sampling variants when CUDA graphs are disabled.

        When CUDA graphs are enabled, ``capture()`` already warms every declared
        variant without duplicate compilation.
        """
        if not self.disable or self.sampling_backend is None:
            return
        draft_probs = (
            self.runtime_states.draft_probs if self.runtime_states is not None else None
        )
        draft_q = (
            self.runtime_states.future_draft_q
            if self.runtime_states is not None
            else None
        )
        self.sampling_backend.warmup_verify_sampling(
            logits,
            num_tokens_per_req=self.max_tokens_per_req,
            draft_probs=draft_probs,
            draft_q=draft_q,
            variants=self.sampler_capture_variants(),
        )

    def _cuda_graph_capture_plans(self, bs: int) -> tuple[DecodeGraphCapturePlan, ...]:
        sampler_variants = self.sampler_capture_variants()
        drafter = self.drafter
        full_query_tokens = bs * self.max_tokens_per_req
        query_capacities = (
            (full_query_tokens,)
            if drafter is None
            else drafter.decode_graph_query_capacities(bs)
        )
        plans: list[DecodeGraphCapturePlan] = []
        for query_tokens in reversed(query_capacities):
            for sampler_variant in sampler_variants:
                if sampler_variant == "packed_full" and (
                    query_tokens != full_query_tokens or bs == 1
                ):
                    continue
                if query_tokens != full_query_tokens and not (
                    drafter.decode_graph_query_variant_supported(sampler_variant)
                ):
                    continue
                attention_variants = self.attn_backend.decode_graph_capture_variants(
                    sampler_variant, bs, query_tokens
                )
                for attention_variant in attention_variants:
                    plans.append(
                        DecodeGraphCapturePlan(
                            bs=bs,
                            graph_variant=self._query_variant(
                                attention_variant, query_tokens, bs
                            ),
                            sampler_variant=sampler_variant,
                            query_tokens=query_tokens,
                        )
                    )
        return tuple(plans)

    def _query_variant(self, variant: str, query_tokens: int, bs: int) -> str:
        return (
            variant
            if query_tokens == bs * self.max_tokens_per_req
            else f"{variant}:query{query_tokens}"
        )

    def _prepare_sampling_capture(self, bs: int, variant: str) -> None:
        if self.sampling_backend is None:
            return
        self.sampling_backend.prepare_capture_variant(
            bs=bs,
            num_tokens_per_req=self.max_tokens_per_req,
            variant=variant,
        )

    def _cuda_graph_replay_variant(self, bs: int, *, verify_layout) -> str:
        variant = CUDA_GRAPH_VARIANT_DEFAULT
        if verify_layout is not None:
            variant = verify_layout.replay_variant
        elif self.sampling_backend is not None:
            variant = self.sampling_backend.cuda_graph_replay_variant(
                self.max_tokens_per_req
            )
        query_tokens = self._decode_query_tokens or bs * self.max_tokens_per_req
        variant = self.attn_backend.decode_graph_replay_variant(
            variant, bs, query_tokens
        )
        return self._query_variant(variant, query_tokens, bs)

    def _cuda_graph_key(self, bs: int, *, verify_layout=None) -> tuple[str, int]:
        variant = self._cuda_graph_replay_variant(bs, verify_layout=verify_layout)
        key = (variant, bs)
        if key in self.graphs:
            return key
        if variant != CUDA_GRAPH_VARIANT_DEFAULT:
            captured_variants = sorted(
                graph_variant
                for graph_variant, graph_bs in self.graphs
                if graph_bs == bs
            )
            raise RuntimeError(
                "Backend requested CUDA graph variant "
                f"{variant!r} for batch size {bs}, but it was not captured. "
                f"Captured variants for this batch size: {captured_variants}."
            )
        return (CUDA_GRAPH_VARIANT_DEFAULT, bs)

    def _has_cuda_graph_for_bs(self, bs: int) -> bool:
        return (CUDA_GRAPH_VARIANT_DEFAULT, bs) in self.graphs

    def _snapshot_graph_metadata(self, graph_key: tuple[str, int]) -> None:
        """Record target and draft tensor identities for a graph variant and batch.

        ACL replay refreshes the views present at capture entry. Later draft
        steps can publish narrower views over the same write-slot storage.
        CUDA and ROCm take the snapshot after capture has finished.
        """
        snapshots = {"target": snapshot_graph_metadata(self.attn_backend)}
        if self.draft_attn_backend is not None:
            snapshots["draft"] = snapshot_graph_metadata(self.draft_attn_backend)
        self._metadata_snapshots[graph_key] = snapshots

    def mark_packed_expert_rows(self, layout):
        """Refresh load counters after the graph's device CSR allocator."""
        if self._expert_load_rows is not None:
            self._expert_load_rows.mark_packed(
                layout.live_rows[: layout.query_capacity]
            )

    def _verify_graph_metadata(self, graph_key: tuple[str, int]) -> None:
        """Assert the refresh rebound the tensors the captured graph reads."""
        snapshots = self._metadata_snapshots.get(graph_key)
        if snapshots is None:
            return
        context = f"variant={graph_key[0]!r}, bs={graph_key[1]}"
        verify_graph_metadata(
            self.attn_backend, snapshots["target"], context=f"target, {context}"
        )
        if self.draft_attn_backend is not None and "draft" in snapshots:
            verify_graph_metadata(
                self.draft_attn_backend, snapshots["draft"], context=f"draft, {context}"
            )

    def _prepare_request_token_history_graph_inputs(
        self, *, active_bs: int, padded_bs: int
    ) -> None:
        """Lay out request-token history for a decode graph batch.

        Capture and warmup pass ``active_bs=0`` so no captured row appends to
        a live history; replay marks the padding rows inactive.
        """
        if self.runtime_states is None or not (
            self.runtime_states.has_request_token_history
        ):
            # Ascend verification consumes the same mask even without a
            # request-token history. Refresh it outside the captured graph.
            if self.device == "npu" and self.config.enable_adaptive_verify:
                self.input_buffers.prepare_active_request_mask(
                    active_bs=active_bs, padded_bs=padded_bs
                )
            return
        self.input_buffers.prepare_request_token_history_graph_inputs(
            active_bs=active_bs,
            padded_bs=padded_bs,
            decode_width=self.max_tokens_per_req,
        )

    @contextmanager
    def graph_capture_scope(self, graph, capture):
        """Enter capture mode and bind TP kernel workspace lifetimes for a custom graph."""
        global _is_capture_mode, _is_cuda_graph_phase
        previous = _is_capture_mode, _is_cuda_graph_phase
        _is_capture_mode = _is_cuda_graph_phase = True
        try:
            with capture_session(graph), capture:
                yield
        finally:
            _is_capture_mode, _is_cuda_graph_phase = previous

    def _set_mega_moe_live_requests(self, state: tuple[int, int]) -> None:
        """Update MegaMoE's (live, padded) count pair only when it changes."""
        live_requests = self._mega_moe_live_requests
        if live_requests is None or self._mega_moe_live_state == state:
            return
        if state == (1, 1):
            live_requests.fill_(1)
        else:
            staged = torch.tensor(
                state, dtype=torch.int32, pin_memory=live_requests.is_cuda
            )
            live_requests.copy_(staged, non_blocking=True)
        self._mega_moe_live_state = state

    def reset_mega_moe_live_requests(self) -> None:
        """Restore MegaMoE's count pair to (1, 1) before non-padded forwards."""
        self._set_mega_moe_live_requests((1, 1))

    @property
    def decode_actual_bs_dev(self) -> torch.Tensor:
        """1-element int32 device view holding live ``actual_bs`` for in-graph refresh."""
        return self._decode_step_ctrl[:1]

    def set_decode_step_ctrl(self, actual_bs: int, padded_bs: int) -> None:
        """Update persistent ``[actual_bs, padded_bs]`` control buffer only on change."""
        if not 0 <= actual_bs <= padded_bs:
            raise ValueError(
                f"Expected 0 <= actual_bs <= padded_bs, got {actual_bs}, {padded_bs}"
            )
        state = (int(actual_bs), int(padded_bs))
        if self._decode_step_ctrl_host == state:
            return
        if state == (0, 0):
            self._decode_step_ctrl.zero_()
        else:
            staged = torch.tensor(
                state,
                dtype=torch.int32,
                pin_memory=self._decode_step_ctrl.is_cuda,
            )
            self._decode_step_ctrl.copy_(staged, non_blocking=True)
        self._decode_step_ctrl_host = state

    def reset_decode_step_ctrl(self) -> None:
        """Invalidate the host shadow so the next decode step re-uploads control state."""
        self._decode_step_ctrl_host = (-1, -1)

    @property
    def decode_padding_slot(self) -> int:
        """Request-pool slot written into padded graph rows."""
        if self.config.spec_algo in ("DFLASH", "DSPARK"):
            return int(self.config.max_req_pool_size)
        return 0

    def decode_padded_bs(self, bs: int, dp_metadata) -> int:
        """Graph-padded batch size for a pure decode step, or ``bs`` if eager."""
        if bs <= 0:
            return bs
        return (
            self._resolve_decode_graph_bs(
                bs,
                all_decode_or_idle=dp_metadata is not None
                and dp_metadata.all_decode_or_idle,
                global_num_tokens=(
                    dp_metadata.global_num_tokens if dp_metadata is not None else None
                ),
                global_bs=(
                    dp_metadata.global_batch_size if dp_metadata is not None else None
                ),
            )
            or bs
        )

    def _capture_forward(
        self, bs: int, ctx: ForwardContext, sampling_info: SamplingBatchInfo
    ):
        """One forward of a capture: a warmup, or the captured one itself.

        Restores the query extent a round starts from first. Packed
        verification narrows ``ctx.input_num_tokens`` for the rest of the
        forward that selected it, while the warmup and the capture share one
        context. The grammar fill slices this round's verify candidates by
        that extent, so a narrowed context would record an empty copy and
        every replay would fill its masks from stale draft tokens.
        """
        ctx.input_num_tokens = bs * self.max_tokens_per_req
        # Dummy add_batch keeps grammar batches 1:1 with replays: the
        # host node pops one batch per forward.
        if self.capturable_grammar is not None:
            self.capturable_grammar.add_batch(
                grammars=[None] * bs,
                bs=bs,
                has_candidates=False,
                output_layout=ctx.output_layout,
            )
        return self._forward_func(bs=bs, ctx=ctx, sampling_info=sampling_info)

    def _capture_barrier(self) -> None:
        """Synchronize the eagerly initialized world group during capture setup."""
        # DistributedInitializer eagerly binds WORLD with device_id before model
        # setup; NVIDIA fabric discovery also runs a WORLD all-gather there.
        # NCCL initialization stays outside this pool; barrier-owned tensors join here.
        with self.memory_saver_adapter.named_region("runtime_states"):
            dist.barrier()

    def _capture_one(
        self,
        plan: DecodeGraphCapturePlan,
        *,
        observer: AbstractContextManager[None],
    ) -> CapturedDecodeGraph:
        global _is_capture_mode, _is_cuda_graph_phase
        try:
            return self._record_decode_graph(plan, observer)
        finally:
            _is_capture_mode = False
            _is_cuda_graph_phase = False
            self.in_graph_decode_refresh_active = False
            self.reset_decode_step_ctrl()
            if isinstance(self.input_buffers, InputBuffers):
                self.input_buffers.invalidate_steady_row_slots()
            if self.drafter is not None:
                self.drafter.set_decode_graph_query_extent(None)
            if self.capturable_grammar is not None:
                # Drop any unconsumed capture batch, including on failure.
                self.capturable_grammar.reset_state()

    def _record_decode_graph(
        self, plan: DecodeGraphCapturePlan, observer: AbstractContextManager[None]
    ) -> CapturedDecodeGraph:
        bs = plan.bs
        variant = plan.graph_variant
        graph_cls = (
            self.device_module.NPUGraph
            if self.device == "npu"
            else self.device_module.CUDAGraph
        )
        graph = graph_cls()
        self._prepare_request_token_history_graph_inputs(active_bs=0, padded_bs=bs)

        capture_forward_mode = ForwardMode.DECODE
        ctx = ForwardContext(
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            bs=bs,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, bs, self.max_tokens_per_req),
            input_num_tokens=bs * self.max_tokens_per_req,
            forward_mode=capture_forward_mode,
            # A decode graph is only ever replayed when every DP rank is
            # decoding or idle (see _can_use_graph), so capture must record that
            # same answer. Leaving the default False would let capture-time code
            # take a different path than replay -- for DeepEP MoE that means
            # recording the normal-mode legs, whose host-side receive counts
            # cannot be captured at all.
            all_decode_or_idle=True,
            capture_hidden_mode=(
                CaptureHiddenMode.FULL
                if self.drafter is not None
                else CaptureHiddenMode.NULL
            ),
        )

        # For DP mode, global_num_tokens must be set so that the MoE
        # all-gather comm layers know token counts for all DP ranks.
        # During capture, use uniform dummy counts across ranks.
        if self.dp_size > 1 and not self.dp_local_graph:
            ctx.global_num_tokens = [bs * self.max_tokens_per_req] * self.world_size
            # global_bs must ALSO be set at capture. The draft first step's
            # collective sizing (reported via report_collective_sizing) reads
            # global_bs; if left None at capture it records a single-rank
            # layout (fallback branch in comm_manager), but at replay global_bs
            # is the live per-rank batch list -> multi-rank layout. The mismatch
            # makes the captured (frozen-offset) gather read uninitialized
            # symm-mem -> NaN draft logits -> accept_rate 0. Set the matching
            # uniform dummy.
            ctx.global_bs = [bs] * self.world_size
            ctx.global_num_decodes = [bs] * self.world_size

        # The sampler has a single pool-indexed route: greedy requests are
        # served by top_k=1 in the pool buffers, so capture and every replay
        # record the same top_k_top_p sampling path.
        ibd = self.input_buffers
        sampling_info = SamplingBatchInfo(
            req_pool_indices=ibd.req_pool_indices_buf[:bs],
            valid_cache_lengths=(
                self.runtime_states.valid_cache_lengths
                if self.runtime_states is not None
                else None
            ),
            draft_probs=(
                self.runtime_states.draft_probs
                if self.runtime_states is not None
                else None
            ),
            draft_q=(
                self.runtime_states.future_draft_q
                if self.runtime_states is not None
                else None
            ),
            vocab_size=self.vocab_size,
            device=self.device,
        )

        from tokenspeed.runtime.grammar.capturable_grammar import (
            bind_grammar_mask_buf,
        )

        query_tokens = plan.query_tokens
        sampler_variant = plan.sampler_variant
        adaptive_layout = (
            self.drafter is not None and query_tokens < bs * self.max_tokens_per_req
        )
        packed_full = (
            self.drafter is not None
            and self.drafter.select_layout_before_metadata
            and sampler_variant == "packed_full"
        )

        # Bind whichever grammar buffer is active so the captured sampler
        # records the apply_vocab_mask call. At replay, runtime fills the
        # bound buffer in place (host node for capturable, sync H2D for
        # eager) — the captured graph reads from the same memory.
        if not (
            packed_full
            or (adaptive_layout and self.drafter.select_layout_before_metadata)
        ):
            bind_grammar_mask_buf(
                sampling_info,
                self.eager_grammar_buffers,
                bs,
                spec=self.drafter is not None,
                capturable=self.capturable_grammar,
                grammar_backend=self.grammar_backend,
            )

        if packed_full:
            with self.memory_saver_adapter.named_region("runtime_states"):
                self.drafter.prepare_decode_graph_token_capture_layout(
                    bs=bs, query_tokens=query_tokens, replay_variant=sampler_variant
                )
        elif adaptive_layout:
            # Select the layout outside the graph. Runtime replay updates the
            # same storage, while every graph records a fixed physical extent.
            with self.memory_saver_adapter.named_region("runtime_states"):
                self.drafter.prepare_decode_graph_token_capture_layout(
                    bs=bs, query_tokens=query_tokens
                )
        if self.drafter is not None:
            # Full capacity explicitly captures the native layout. None means
            # eager policy selection and must not be used during graph capture.
            self.drafter.set_decode_graph_query_extent(query_tokens)

        def run_once():
            return self._capture_forward(bs, ctx, sampling_info)

        global _is_cuda_graph_phase
        _is_cuda_graph_phase = True

        # Warm this exact shape and variant once on the capture stream.
        # Auxiliary branches use the graph phase to warm their own streams.
        self.reset_mega_moe_live_requests()
        with self.device_module.stream(self.stream):
            self.device_module.synchronize()
            self._capture_barrier()
            self._prepare_sampling_capture(bs=bs, variant=sampler_variant)
            # Keep warmup seq_lens >= q_len_per_req so no query row gets an
            # empty causal span; a stale seq_len of 1 overflows to non-finite KV.
            self.input_buffers.seq_lens_buf[:bs].fill_(self.max_tokens_per_req)
            self.input_buffers.state_write_req_pool_indices_buf[:bs].fill_(
                self.input_buffers.state_write_padding_pool_index
            )
            self.input_buffers.mark_tails_dirty(bs=bs)
            self._init_capture_metadata(bs, query_tokens=query_tokens, variant=variant)
            if self.in_graph_decode_refresh_enabled:
                self.reset_decode_step_ctrl()
                self.set_decode_step_ctrl(0, bs)
                self.in_graph_decode_refresh_active = True
            run_once()
            # Finish stateful kernels before resetting the sampler.
            self.device_module.synchronize()

        # Clear any per-pool state that warm-up dirtied at pool row 0,
        # so the graph captures reads against a clean baseline.
        if self.sampling_backend is not None:
            self.sampling_backend.reset_capture_state()

        self.device_module.synchronize()
        self._capture_barrier()

        # Warmup can switch a backend back to eager metadata objects. Restore
        # the graph-backed metadata immediately before capture so replay-time
        # metadata refreshes update the same tensors recorded by the graph.
        self._init_capture_metadata(bs, query_tokens=query_tokens, variant=variant)

        # Fill sampler buffers OUTSIDE the capture so RNG ops aren't recorded.
        self._prepare_sampling_capture(bs=bs, variant=sampler_variant)
        # The warmup can mutate aliased metadata buffers, so refresh
        # them again immediately before graph capture records the final views.
        self._init_capture_metadata(bs, query_tokens=query_tokens, variant=variant)

        if self._graph_debug and self.device == "npu":
            self._snapshot_graph_metadata(plan.graph_key)

        # Only the recorded forward owns publication. The eager warmup
        # uses dummy rows and never establishes a replay contract.
        if (
            self.drafter is not None
            and self.drafter.supports_concurrent_state_commit
            and not adaptive_layout
            and not self.config.spec_draft_tree
            and self.draft_overlap is None
        ):
            ctx.graph_state_commit = self.attn_backend.prepare_graph_state_commit(bs)

        self.deepep_adapter.capture()

        global _is_capture_mode
        _is_capture_mode = True
        global global_graph_memory_pool
        if self.device == "npu" and self.config.enable_memory_saver:
            graph_capture = self.memory_saver_adapter.npu_graph(
                graph,
                pool=global_graph_memory_pool,
                stream=self.stream,
                tag="acl_graph",
                policy=self.config.acl_graph_memory_policy,
                pool_scope="decode",
                auto_dispatch_capture=True,
            )
        elif self.device == "npu":
            graph_capture = self.device_module.graph(
                graph,
                pool=global_graph_memory_pool,
                stream=self.stream,
                auto_dispatch_capture=True,
            )
        else:
            # Only the graph's private pool joins the ``cuda_graph`` region:
            # capture_session's pre-zeroed kernel state is allocated before
            # the capture starts, in the executor's workspace region
            # (set_zeroed_state_region), so it keeps its zeros and addresses
            # across a release.
            graph_capture = self.memory_saver_adapter.cuda_graph(
                graph,
                pool=global_graph_memory_pool,
                stream=self.stream,
                tag="cuda_graph",
            )
        with observer:
            # The kernel state captured launches need lives as long as the graph.
            overlap_capture = (
                self.draft_overlap.capture(graph)
                if self.draft_overlap is not None
                else nullcontext()
            )
            with overlap_capture, capture_session(graph), graph_capture:
                out = run_once()
            # Attention-only variants reuse the sampler and drafter's default graphs.
            if (
                self.drafter is not None
                and variant == sampler_variant == CUDA_GRAPH_VARIANT_DEFAULT
            ):
                self.drafter.capture_round_graphs(
                    bs, stream=self.stream, pool=graph.pool()
                )

        self.device_module.synchronize()
        self._capture_barrier()
        global_graph_memory_pool = graph.pool()

        if self._graph_debug and self.device != "npu":
            self._snapshot_graph_metadata(plan.graph_key)

        return CapturedDecodeGraph(graph, out, state_commit=ctx.graph_state_commit)

    def warmup_decode_path(
        self,
        batch_sizes: tuple[int, ...],
        *,
        graph_phase: bool,
    ) -> None:
        """Run dummy decode with the requested graph/eager phase."""
        if self._forward_func is None:
            return

        self.reset_mega_moe_live_requests()
        global _is_cuda_graph_phase
        old_cuda_graph_phase = _is_cuda_graph_phase
        old_in_graph_refresh = self.in_graph_decode_refresh_active
        _is_cuda_graph_phase = graph_phase
        try:
            for bs in batch_sizes:
                self._prepare_request_token_history_graph_inputs(
                    active_bs=0, padded_bs=bs
                )
                self.input_buffers.state_write_req_pool_indices_buf[:bs].fill_(
                    self.input_buffers.state_write_padding_pool_index
                )
                ctx = ForwardContext(
                    attn_backend=self.attn_backend,
                    token_to_kv_pool=self.token_to_kv_pool,
                    bs=bs,
                    num_extends=0,
                    output_layout=ForwardOutputLayout(
                        0, 0, bs, self.max_tokens_per_req
                    ),
                    input_num_tokens=bs * self.max_tokens_per_req,
                    forward_mode=ForwardMode.DECODE,
                    # Match _capture_one: the lazy state this warms up (DeepEP
                    # buffers among it) must be the state capture will record.
                    all_decode_or_idle=True,
                    capture_hidden_mode=(
                        CaptureHiddenMode.FULL
                        if self.drafter is not None
                        else CaptureHiddenMode.NULL
                    ),
                )
                if self.dp_size > 1 and not self.dp_local_graph:
                    ctx.global_num_tokens = [
                        bs * self.max_tokens_per_req
                    ] * self.world_size
                    ctx.global_bs = [bs] * self.world_size
                    ctx.global_num_decodes = [bs] * self.world_size

                sampling_info = SamplingBatchInfo(
                    req_pool_indices=self.input_buffers.req_pool_indices_buf[:bs],
                    valid_cache_lengths=(
                        self.runtime_states.valid_cache_lengths
                        if self.runtime_states is not None
                        else None
                    ),
                    draft_probs=(
                        self.runtime_states.draft_probs
                        if self.runtime_states is not None
                        else None
                    ),
                    draft_q=(
                        self.runtime_states.future_draft_q
                        if self.runtime_states is not None
                        else None
                    ),
                    vocab_size=self.vocab_size,
                    device=self.device,
                )

                from tokenspeed.runtime.grammar.capturable_grammar import (
                    bind_grammar_mask_buf,
                )

                bind_grammar_mask_buf(
                    sampling_info,
                    self.eager_grammar_buffers,
                    bs,
                    spec=self.drafter is not None,
                    capturable=self.capturable_grammar,
                    grammar_backend=self.grammar_backend,
                )

                self.device_module.synchronize()
                self._capture_barrier()
                self._prepare_sampling_capture(
                    bs=bs,
                    variant=CUDA_GRAPH_VARIANT_DEFAULT,
                )
                self.input_buffers.seq_lens_buf[:bs].fill_(self.max_tokens_per_req)
                self.input_buffers.mark_tails_dirty(bs=bs)
                self._init_capture_metadata(bs, variant=CUDA_GRAPH_VARIANT_DEFAULT)
                if self.in_graph_decode_refresh_enabled:
                    self.reset_decode_step_ctrl()
                    self.set_decode_step_ctrl(0, bs)
                    self.in_graph_decode_refresh_active = True
                self._capture_forward(bs, ctx, sampling_info)
                self.device_module.synchronize()
                self._capture_barrier()

                if self.capturable_grammar is not None:
                    self.capturable_grammar.reset_state()
                if self.sampling_backend is not None:
                    self.sampling_backend.reset_capture_state()
        finally:
            _is_cuda_graph_phase = old_cuda_graph_phase
            self.in_graph_decode_refresh_active = old_in_graph_refresh
            self.reset_decode_step_ctrl()
            self.input_buffers.invalidate_steady_row_slots()

    def placeholder_block_tables(self, bs: int) -> dict[str, torch.Tensor]:
        """Per-group placeholder tables for capture / idle / warmup forwards.

        Every published group gets a full-width zero table (null page 0,
        always safe to dereference): the delivery contract holds on every
        path, so no backend needs a "no tables" arm. Slices of one persistent
        allocation — address-stable across captures and replays.
        """
        return {gid: table[:bs] for gid, table in self._placeholder_tables.items()}

    def update_npu_graph_lengths(self, graph: object, seq_lens: torch.Tensor) -> None:
        """Publish this bucket's KV lengths for serving and timed profile replays."""
        if self.attn_backend.requires_npu_graph_update:
            _update_npu_graph_lengths(graph, seq_lens)

    def decode_graph_for_profile(
        self, *, bs: int, query_tokens: int, variant: str
    ) -> torch.cuda.CUDAGraph | None:
        """Look up a captured startup tier by its logical request/query extents.

        Startup measurement replays the raw graph without preparing a state
        writer. Only lend it tiers that can run without that preparation.
        """
        captured = self.graphs.get((self._query_variant(variant, query_tokens, bs), bs))
        if captured is None or captured.state_commit is not None:
            return None
        return captured.graph

    @contextmanager
    def decode_profile_metadata(
        self, *, bs: int, variant: str, block_tables: dict[str, torch.Tensor]
    ) -> Iterator[Callable[[int], None]]:
        """Lend the normal metadata preparation path to startup measurements.

        Before each replay, the caller fills the input buffers and invokes the
        yielded callback. On exit, join GPU work and restore capture metadata,
        including when measurement fails. Call only before live admission.
        """

        def prepare(query_tokens: int) -> None:
            self.reset_mega_moe_live_requests()
            self._prepare_sampling_capture(bs=bs, variant=variant)
            layout = (
                None
                if self.drafter is None
                else self.drafter.decode_verify_layout(
                    batch_size=bs, query_capacity=query_tokens
                )
            )
            self._prepare_decode_metadata(
                bs,
                bs,
                self.input_buffers.req_pool_indices_buf[:bs],
                self.input_buffers.seq_lens_buf[:bs],
                ForwardMode.DECODE,
                use_graph=True,
                settle=lambda: None,
                block_tables=block_tables,
                verify_layout=layout,
            )
            for rows in self.moe_source_rows:
                rows.upload_scattered(query_tokens, [query_tokens] * self.world_size)
            self.deepep_adapter.replay()

        try:
            yield prepare
        finally:
            self.device_module.synchronize(self.device)
            self._init_capture_metadata(bs, variant=CUDA_GRAPH_VARIANT_DEFAULT)

    def _init_capture_metadata(
        self, bs: int, *, variant: str, query_tokens: int | None = None
    ):
        """Prepare address-stable decode metadata before entering graph capture."""
        tokens = bs * self.max_tokens_per_req
        capacity = tokens if query_tokens is None else query_tokens
        drafter = self.drafter
        layout = (
            None
            if drafter is None
            else drafter.decode_verify_layout(batch_size=bs, query_capacity=capacity)
        )
        for rows in self.moe_source_rows:
            rows.upload_scattered(capacity, [capacity] * self.world_size)
        tables = self.placeholder_block_tables(bs)
        prepare_capture_metadata(
            self.attn_backend,
            self.draft_attn_backend,
            memory_saver_adapter=self.memory_saver_adapter,
            batch_size=bs,
            req_pool_indices=self.input_buffers.req_pool_indices_buf[:bs],
            seq_lens=self.input_buffers.seq_lens_buf[:bs],
            block_tables=tables,
            num_tokens=capacity if layout is not None else tokens,
            cuda_graph_variant=variant,
            verify_layout=layout,
        )
        if self.draft_attn_backend is not None:
            # Draft metadata aliases the same arena tables and input buffers.
            # Block drafters also need them before a live decode publishes tables.
            self.drafter.round_block_tables = tables

    def _prepare_decode_metadata(
        self,
        padded_bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        *,
        use_graph: bool,
        settle: Callable[[], None],
        block_tables: dict | None = None,
        verify_layout=None,
        resolve_verify_layout: Callable[[], object] | None = None,
    ):
        """The single decode metadata path — graph replay AND eager decode.

        Hands the bridge's per-group tables to the target backend and then
        the draft backend (each consumes its own groups; padding is theirs).
        The bs==0 idle replay carries no live tables, so the placeholder set
        stands in — same shape as capture, all rows null pages.
        """
        if actual_bs == 0 and use_graph and not block_tables:
            block_tables = self.placeholder_block_tables(padded_bs)

        def _refresh_draft() -> None:
            settle()
            if self.draft_attn_backend is not None:
                # Seed the drafter-owned buffer for the round: the DFLASH drafter
                # reads it directly, and the refresh below snapshots it into the
                # backend's own seq_lens buffer. Drafters republish their in-loop
                # edits each step through the same refresh (block drafters) or
                # advance_draft_forward_metadata.
                draft_seq_lens = self.drafter.draft_seq_lens_buf[:padded_bs]
                draft_seq_lens.copy_(seq_lens[:padded_bs])
                self.draft_attn_backend.refresh_decode_metadata(
                    padded_bs,
                    actual_bs,
                    req_pool_indices,
                    draft_seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    block_tables=block_tables,
                    for_graph_replay=use_graph,
                    num_tokens=padded_bs * self.max_tokens_per_req,
                )
                # Block drafters re-run the same refresh inside their step loop;
                # hand them this round's tables (dies with the drafter-side
                # refresh once the router owns the draft write locations).
                self.drafter.round_block_tables = block_tables

        if resolve_verify_layout is not None:
            # Overlap draft metadata + page-table prep with background verify
            # budget agreement before joining verify_layout for target refresh.
            _refresh_draft()
            verify_layout = resolve_verify_layout()

        self.attn_backend.arm_async_decode_prep()
        self.attn_backend.refresh_decode_metadata(
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            for_graph_replay=use_graph,
            num_tokens=(
                padded_bs * self.max_tokens_per_req
                if verify_layout is None
                else verify_layout.query_capacity
            ),
            **(
                {
                    "verify_layout": verify_layout,
                    "decode_query_indptr": verify_layout.query_start_loc,
                }
                if verify_layout is not None
                else {}
            ),
        )
        if resolve_verify_layout is None:
            # A pending draft round drafts over the draft backend's metadata.
            _refresh_draft()

    @nvtx_range("attn_meta_prep", color="orange")
    def _init_forward_metadata(
        self,
        padded_bs: int,
        num_extends: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        forward_mode: ForwardMode,
        **kwargs,
    ):
        """Extend/mixed path — construct metadata for the upcoming forward.

        Pure decode goes through ``_prepare_decode_metadata``; this arm keeps
        the dynamic-shape prefill construction.
        """
        with self.memory_saver_adapter.named_region("attention_state"):
            self.attn_backend.init_forward_metadata(
                bs=padded_bs,
                num_extends=num_extends,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                **kwargs,
            )
            if self.draft_attn_backend is not None:
                prepare_draft_extend_metadata(
                    self.draft_attn_backend,
                    self.drafter,
                    padded_bs=padded_bs,
                    num_extends=num_extends,
                    req_pool_indices=req_pool_indices,
                    seq_lens=seq_lens,
                    forward_mode=forward_mode,
                    **kwargs,
                )

    def _resolve_decode_graph_bs(
        self,
        bs: int,
        *,
        all_decode_or_idle: bool,
        global_num_tokens: list[int] | None,
        global_bs: list[int] | None,
    ) -> int | None:
        """Return the local capture bucket if every peer can replay."""
        if self.disable:
            return None
        target_bs = bs
        if self.dp_size > 1:
            if not all_decode_or_idle or not global_num_tokens:
                return None
            width = self.max_tokens_per_req
            if (
                self.in_graph_decode_refresh_enabled
                and global_bs is not None
                and len(global_bs) == len(global_num_tokens)
                and any(
                    n != peer_bs * width
                    for n, peer_bs in zip(global_num_tokens, global_bs, strict=True)
                )
            ):
                return None
            largest = (max(global_num_tokens) + width - 1) // width
            if not largest or largest > self.max_capture_bs:
                return None
            if self.dp_local_graph:
                # An idle peer replays the smallest graph, even without padding.
                if self.disable_padding and any(
                    n and (n % width or not self._has_cuda_graph_for_bs(n // width))
                    for n in global_num_tokens
                ):
                    return None
                return self.capture_bs[bisect.bisect_left(self.capture_bs, bs)]
            target_bs = largest
        if target_bs > self.max_capture_bs or (
            self.disable_padding and not self._has_cuda_graph_for_bs(target_bs)
        ):
            return None
        return self.capture_bs[bisect.bisect_left(self.capture_bs, target_bs)]

    def _decode_graph_bs(self, bs: int, ctx: ForwardContext) -> int | None:
        if not ctx.forward_mode.is_decode():
            return None
        return self._resolve_decode_graph_bs(
            bs,
            all_decode_or_idle=ctx.all_decode_or_idle,
            global_num_tokens=ctx.global_num_tokens,
            global_bs=ctx.global_bs,
        )

    def _can_use_graph(self, bs: int, ctx: ForwardContext) -> bool:
        return self._decode_graph_bs(bs, ctx) is not None

    def can_run(self, bs: int, ctx: ForwardContext) -> bool:
        return self._can_use_graph(bs, ctx)

    def padded_bs(self, bs: int, ctx: ForwardContext) -> int:
        return self._padded_bs(bs, ctx)

    def _padded_bs(self, bs: int, ctx: ForwardContext) -> int:
        return self._decode_graph_bs(bs, ctx) or bs

    def _pad_graph_inputs(self, bs: int, padded_bs: int) -> None:
        """Refresh only the padding rows of the graph's input buffers."""
        self.input_buffers.seq_lens_buf[bs:padded_bs].fill_(1)
        self.input_buffers.req_pool_indices_buf[bs:padded_bs].fill_(
            self.decode_padding_slot
        )

    def __call__(
        self,
        bs: int,
        ctx: ForwardContext,
        sampling_info: SamplingBatchInfo,
        *,
        extend_with_prefix: bool,
        extend_prefix_lens: torch.Tensor,
        extend_prefix_lens_cpu: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_seq_lens_cpu: torch.Tensor,
        extend_replay_lens_cpu: torch.Tensor,
        extend_prompt_lens_cpu: torch.Tensor,
        block_tables_cpu: dict,
        settle: Callable[[], None],
        extend_state_checkpoint_lens_cpu: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        block_tables: dict | None = None,
        in_graph_decode_refresh: bool = False,
    ):
        """
        Unified forward entry point.

        Every decode prepares its metadata through the same
        ``_prepare_decode_metadata`` refresh; a captured graph is replayed when
        one exists for the (padded) batch size, otherwise the same forward
        code the graph recorded runs eagerly. Extend/mixed batches keep the
        eager ``init_forward_metadata`` construction path. The caller does not
        need to know which path was taken.

        The ``extend_*`` lengths are the ``[:num_extends]`` slices of the
        input buffers on every call — empty for a pure decode or the idle
        replay, which never read them. ``block_tables_cpu`` mirrors
        ``block_tables`` on the host (the same group keys) for backends that
        plan an extend from the tables without waiting on the device; a pure
        decode, which plans nothing from them, gets none.

        ``settle`` finishes what the inputs still wait on (a pending draft
        round). Adaptive DFlash calls it before selecting the target layout;
        other decodes call it after preparing target metadata, which the
        pending draft does not read. Other forwards call it first.

        Returns ``(output_tokens, output_lengths, output_logprobs,
        output_cumulative_probs, forward_logprobs)``; the last is an
        extend/mixed forward's ``ForwardLogprobs`` (the prompt-logprob gather
        of ``ctx.input_logprob_rows`` and the top-k alternatives
        ``ctx.sampled_top_k`` asks for) and None otherwise. The sampled
        tokens' logprobs and cumulative probabilities (None when not enabled)
        share the tokens' rows on both paths.
        """
        use_graph = self._can_use_graph(bs, ctx)
        if (
            use_graph
            and self.in_graph_decode_refresh_enabled
            and not in_graph_decode_refresh
        ):
            if self.dp_size > 1:
                raise RuntimeError(
                    "DP graph agreement requires in-graph decode refresh on every rank"
                )
            use_graph = False
        captured = None
        padded_bs = self._padded_bs(bs, ctx) if use_graph else bs

        # DFlash selection reads completed feedback and drafter-owned layouts,
        # not target metadata. Settle its pending draft before selecting, as
        # on the legacy path; leave DSpark and fixed-width ordering unchanged.
        preselect_layout = (
            use_graph
            and self.drafter is not None
            and self.drafter.select_layout_before_metadata
        )
        selection = (
            self.drafter.overlap_decode_graph_token_layout(
                ctx, actual_bs=bs, padded_bs=padded_bs
            )
            if preselect_layout
            else nullcontext(None)
        )
        with selection as finish_selection:
            live_output_layout = ctx.output_layout
            if use_graph and padded_bs != bs:
                ctx.bs = padded_bs
                ctx.output_layout = ForwardOutputLayout(
                    0, 0, padded_bs, self.max_tokens_per_req
                )
                if (
                    not in_graph_decode_refresh
                    and not self.input_buffers.decode_padding_matches(
                        bs, padded_bs, self.decode_padding_slot
                    )
                ):
                    self._pad_graph_inputs(bs, padded_bs)
                # Execution slots take no padding pass: the fill uploads every row
                # past the batch as execution_slot_padding (max_bs + 1, never a
                # request-pool padding row) with the rows themselves, so the eager
                # and graph paths read one buffer and padding costs no launch.
            seq_lens = self.input_buffers.seq_lens_buf[:padded_bs]
            req_pool_indices = self.input_buffers.req_pool_indices_buf[:padded_bs]

            if use_graph:
                self._prepare_request_token_history_graph_inputs(
                    active_bs=bs, padded_bs=padded_bs
                )
            elif (
                self.device == "npu"
                and ctx.forward_mode.is_decode()
                and self.config.enable_adaptive_verify
                and (
                    self.runtime_states is None
                    or not self.runtime_states.has_request_token_history
                )
            ):
                # Eager decode can reuse rows left inactive by a padded replay.
                self.input_buffers.prepare_active_request_mask(
                    active_bs=bs, padded_bs=padded_bs
                )

            # Live delivery guard: a live batch must carry every published
            # group's table — the persistent decode buffers (and the extend
            # metadata) would otherwise serve stale pages. The bs==0 idle replay
            # synthesizes placeholders downstream.
            if bs > 0 and not ctx.forward_mode.is_idle():
                if not (
                    isinstance(block_tables, BatchBlockTables)
                    and block_tables is self._last_validated_block_tables
                ):
                    delivered = set(block_tables or {})
                    if isinstance(block_tables, BatchBlockTables):
                        delivered |= set(block_tables.compact_windows) | set(
                            block_tables.slot_tables
                        )
                    missing = self._published_group_ids - delivered
                    if missing:
                        raise RuntimeError(
                            f"ForwardStepRunner: block_tables at bs={bs} "
                            f"({ctx.forward_mode.name}) is missing published cache "
                            f"groups {sorted(missing)} (delivered: "
                            f"{sorted(delivered)})."
                        )
                    if (
                        in_graph_decode_refresh
                        and isinstance(block_tables, BatchBlockTables)
                        and not block_tables
                        and not block_tables.compact_windows
                    ):
                        self._last_validated_block_tables = block_tables

            verify_layout = None
            metadata_settle = settle
            resolve_verify_layout = None
            if preselect_layout:
                if finish_selection is not None and ctx.forward_mode.is_decode():

                    def _resolve_overlapped_layout():
                        nonlocal verify_layout
                        self._decode_query_tokens = finish_selection()
                        verify_layout = self.drafter.decode_verify_layout(
                            batch_size=padded_bs,
                            query_capacity=self._decode_query_tokens,
                        )
                        ctx.adaptive_verify_layout = verify_layout
                        ctx.decode_query_indptr = (
                            None
                            if verify_layout is None
                            else verify_layout.query_start_loc
                        )
                        return verify_layout

                    self._decode_query_tokens = None
                    resolve_verify_layout = _resolve_overlapped_layout
                else:
                    settle()
                    self._decode_query_tokens = None
                    self._decode_query_tokens = (
                        finish_selection()
                        if finish_selection is not None
                        else self.drafter.prepare_decode_graph_token_layout(
                            ctx, actual_bs=bs, padded_bs=padded_bs
                        )
                    )
                    verify_layout = self.drafter.decode_verify_layout(
                        batch_size=padded_bs, query_capacity=self._decode_query_tokens
                    )
                    ctx.adaptive_verify_layout = verify_layout
                    ctx.decode_query_indptr = (
                        None if verify_layout is None else verify_layout.query_start_loc
                    )
                    metadata_settle = lambda: None

            # _can_use_graph already requires a decode mode, so this branches on
            # the mode alone: decode → unified refresh; extend/mixed → construct.
            # Both stay inside the selection scope so an overlapped agreement is
            # joined after the draft refresh, before the scope drains it.
            if ctx.forward_mode.is_decode():
                if in_graph_decode_refresh:
                    self.set_decode_step_ctrl(bs, padded_bs)
                    metadata_settle()
                else:
                    self._prepare_decode_metadata(
                        padded_bs,
                        bs,
                        req_pool_indices,
                        seq_lens,
                        forward_mode=ctx.forward_mode,
                        use_graph=use_graph,
                        settle=metadata_settle,
                        block_tables=block_tables,
                        verify_layout=verify_layout,
                        resolve_verify_layout=resolve_verify_layout,
                    )
            else:
                settle()
                # Extend/mixed (and the never-in-practice eager idle): dynamic
                # shapes, fresh construction.
                self._init_forward_metadata(
                    padded_bs,
                    ctx.num_extends,
                    req_pool_indices,
                    seq_lens,
                    forward_mode=ctx.forward_mode,
                    extend_with_prefix=extend_with_prefix,
                    extend_prefix_lens=extend_prefix_lens,
                    extend_prefix_lens_cpu=extend_prefix_lens_cpu,
                    extend_seq_lens=extend_seq_lens,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    extend_replay_lens_cpu=extend_replay_lens_cpu,
                    extend_prompt_lens_cpu=extend_prompt_lens_cpu,
                    extend_state_checkpoint_lens_cpu=extend_state_checkpoint_lens_cpu,
                    query_shard=ctx.query_shard,
                    positions=positions,
                    global_num_tokens=ctx.global_num_tokens,
                    all_decode_or_idle=ctx.all_decode_or_idle,
                    capture_hidden_mode=ctx.capture_hidden_mode,
                    num_tokens=ctx.input_num_tokens,
                    block_tables=block_tables,
                    block_tables_cpu=block_tables_cpu,
                )

        if not preselect_layout:
            self._decode_query_tokens = None
        if use_graph and self.drafter is not None and not preselect_layout:
            self._decode_query_tokens = self.drafter.prepare_decode_graph_token_layout(
                ctx, actual_bs=bs, padded_bs=padded_bs
            )

        if use_graph:
            # Runtime prepare() is called by ModelExecutor with per-request rids
            # BEFORE self.forward_step — we don't refill here to avoid clobbering
            # the per-request generators with the capture-stub generator.
            self.deepep_adapter.replay()

            graph_key = self._cuda_graph_key(padded_bs, verify_layout=verify_layout)
            captured = self.graphs[graph_key]
            graph = captured.graph
            report_key = (*graph_key, self._decode_query_tokens)
            if (
                self.drafter is not None
                and report_key not in self._reported_query_graphs
                and (
                    self.dp_local_graph
                    or len(self.drafter.decode_graph_query_capacities(padded_bs)) > 1
                )
            ):
                self._reported_query_graphs.add(report_key)
                rank_info = (
                    f"rank={self.global_rank}, live_requests={bs}, "
                    if self.dp_local_graph
                    else ""
                )
                logger.info(
                    f"{'Local DP' if self.dp_local_graph else 'Adaptive'} "
                    "decode graph replay: "
                    f"{rank_info}request_capacity={padded_bs}, "
                    f"target_query_capacity={(self._decode_query_tokens or padded_bs * self.max_tokens_per_req)}, "
                    f"full_query_capacity={padded_bs * self.max_tokens_per_req}, "
                    f"variant={graph_key[0]}"
                )
            if self._graph_debug and not in_graph_decode_refresh:
                self._verify_graph_metadata(graph_key)
            if self.device == "npu":
                self.update_npu_graph_lengths(graph, seq_lens)
            query_tokens = (
                self._decode_query_tokens or padded_bs * self.max_tokens_per_req
            )
            packed = query_tokens != padded_bs * self.max_tokens_per_req
            if self.config.spec_draft_tree and verify_layout is None and bs > 0:
                # A tree verify's commit reads the verify at the rows per
                # request declared since its metadata refresh
                # (set_verify_query_width; one row is the root verify). A
                # replay runs none of the backend's Python, so these rows are
                # its only host-side signal of the graph's width (an eager
                # forward checks its own against the same rule).
                self.attn_backend.set_verify_query_width(
                    tree_verify_query_width(
                        padded_bs, query_tokens // padded_bs, self.max_tokens_per_req
                    )
                )
            if self._expert_load_rows is not None:
                if packed:
                    self._expert_load_rows.validate_packed()
                    if not self.drafter.publishes_verify_rows_in_graph:
                        self.drafter.mark_packed_verify_rows(
                            self._expert_load_rows.rows(query_tokens), bs=bs
                        )
                    self._expert_load_rows.mark_dirty(query_tokens)
                elif self.dp_local_graph:
                    self._expert_load_rows.mark_local(
                        query_tokens, bs * self.max_tokens_per_req
                    )
                else:
                    self._expert_load_rows.mark_padded(
                        padded_global_num_tokens=[query_tokens] * self.world_size,
                        live_global_num_tokens=(
                            ctx.global_num_tokens
                            if ctx.global_num_tokens is not None
                            else [ctx.input_num_tokens] * self.world_size
                        ),
                    )
            for rows in self.moe_source_rows:
                live = ctx.global_num_tokens
                if packed:
                    # The packed query layout may have several rows per request.
                    live = [query_tokens] * self.world_size
                elif live is None:
                    if rows.mapping.attn.has_dp:
                        raise ValueError(
                            "MoE source rows require the DP scheduler token counts"
                        )
                    live = [ctx.input_num_tokens] * self.world_size
                rows.upload_scattered(query_tokens, live)
            # MegaMoE's count pair assumes a uniform number of rows per
            # request. Packed prefixes vary, so that mask could drop live rows.
            # Consecutive padded decode replays with the same (bs, padded_bs)
            # reuse the pair without re-launching; unpadded/packed/eager/failed
            # paths restore (1, 1).
            target_live_state = (
                (bs, padded_bs) if padded_bs != bs and not packed else (1, 1)
            )
            self._set_mega_moe_live_requests(target_live_state)
            try:
                self.attn_backend.wait_pending_decode_prep()
                if captured.state_commit is not None:
                    captured.state_commit.prepare_replay()
                with (
                    torch.inference_mode() if self.device == "npu" else nullcontext(),
                    nvtx_range("graph_replay", color="red"),
                ):
                    if self.drafter is not None:
                        self.drafter.replay_decode_graph(
                            graph, bs=bs, graph_bs=padded_bs
                        )
                    else:
                        graph.replay()
                # Match the process-wide guard on the enclosing forward range.
                if bs and getattr(
                    torch.autograd.profiler, "_is_profiler_enabled", False
                ):
                    with torch.profiler.record_function(
                        f"tokenspeed.decode_graph.v1:padded_bs={padded_bs},variant={graph_key[0]}"
                    ):
                        pass
            except BaseException:
                self._set_mega_moe_live_requests((1, 1))
                raise
            finally:
                # Even after a failed replay: later eager forwards must not
                # skip live rows in the expert load counters.
                if self._expert_load_rows is not None:
                    self._expert_load_rows.clear()
                if padded_bs != bs:
                    if self.config.spec_draft_tree:
                        # _compact_accepted_tree shifts positions_buf for
                        # padding rows inside the captured graph; force the
                        # next pure-decode step to scrub the padded tail.
                        self.input_buffers.mark_tails_dirty(
                            num_tokens=padded_bs * self.max_tokens_per_req
                        )
                    ctx.bs = bs
                    ctx.output_layout = live_output_layout

            result = live_graph_outputs(captured.outputs, bs, self.max_tokens_per_req)
        else:
            self._set_mega_moe_live_requests((1, 1))
            self.attn_backend.wait_pending_decode_prep()
            if in_graph_decode_refresh:
                prev_active = self.in_graph_decode_refresh_active
                self.in_graph_decode_refresh_active = True
                try:
                    result = self._forward_func(
                        bs=bs, ctx=ctx, sampling_info=sampling_info
                    )
                finally:
                    self.in_graph_decode_refresh_active = prev_active
            else:
                result = self._forward_func(bs=bs, ctx=ctx, sampling_info=sampling_info)

        # Adaptive graphs can commit through their layout even without a
        # graph state writer. Ordinary forwards still publish acceptance here.
        if (
            (captured is None or captured.state_commit is None)
            and (
                verify_layout is None
                or not layout_owns_recurrent_state_commit(verify_layout)
            )
            and (ctx.forward_mode.is_decode() or ctx.forward_mode.is_mixed())
        ):
            if self.runtime_states is not None:
                self.attn_backend.prepare_recurrent_state_acceptance(
                    self.runtime_states.stopped,
                    self.runtime_states.valid_cache_lengths,
                    allow_defer=(
                        ctx.forward_mode.is_decode()
                        and ctx.num_extends == 0
                        and ctx.output_layout.decode_width
                        == self.config.spec_num_tokens
                    ),
                )
            if (
                captured is not None
                and captured.state_commit is None
                and in_graph_decode_refresh
            ):
                self.attn_backend.prepare_host_state_commit_after_graph_replay(
                    bs=bs,
                    padded_bs=padded_bs,
                    req_pool_indices=self.input_buffers.req_pool_indices_buf[:bs],
                    actual_bs_dev=self.decode_actual_bs_dev,
                )
            self.attn_backend.commit_state_after_acceptance(
                result[1],
                num_extends=ctx.num_extends,
                accepted_path=(
                    self.sampling_backend.accepted_path(bs, self.config.spec_num_tokens)
                    if self.config.spec_draft_tree and ctx.num_extends == 0
                    else None
                ),
            )

        self.last_graph_key = graph_key if use_graph else None
        return result
