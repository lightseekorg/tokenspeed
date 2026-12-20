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
import gc
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import tqdm
from tokenspeed_kernel.workspace import capture_session

from tokenspeed.runtime.distributed.comm_manager import scattered_moe_source_rows
from tokenspeed.runtime.execution._draft_overlap import (
    DRAFT_GRAPH_OVERLAP_ENV,
    DecodeGraphOverlap,
    draft_overlap_ineligibility,
    resolve_draft_overlap,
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
from tokenspeed.runtime.execution.memory_delta import (
    MemoryDeltaObserver,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.types import ForwardLogprobs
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
from tokenspeed.runtime.utils.nvtx import nvtx_range
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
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


@contextmanager
def freeze_gc(enable_cudagraph_gc: bool):
    """
    Optimize garbage collection during CUDA graph capture.
    Clean up, then freeze all remaining objects from being included
    in future collections if GC is disabled during capture.
    """
    gc.collect()
    should_freeze = not enable_cudagraph_gc
    if should_freeze:
        gc.freeze()
    try:
        yield
    finally:
        if should_freeze:
            gc.unfreeze()
            gc.collect()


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
                num_tokens=num_tokens,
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
            )
            if draft_attn_backend is not None:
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

        self.graphs: dict[tuple[str, int], object] = {}
        self.output_buffers: dict[tuple[str, int], tuple] = {}
        # The padded batch the last call replayed a decode graph at (None: eager).
        self.last_graph_bs: int | None = None
        self._reported_query_graphs: set[tuple[str, int, int | None]] = set()
        self._decode_query_tokens: int | None = None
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
        # MegaMoE stages a padded replay's filler rows with no experts: the
        # replay writes its (live, padded) request counts here and (1, 1)
        # after, so eager and prefill-graph forwards route every row. It stays
        # None, and MegaMoE routes every row, unless every rank stages its
        # attention-DP group's whole batch.
        self._mega_moe_live_requests: torch.Tensor | None = None
        whole_batches = mega_moe_stages_whole_batches(
            attention_tp_size=config.attention_tp_size,
            moe_tp_ep_size=config.moe_tp_ep_size,
        )
        if torch.device(self.device).type == "cuda" and whole_batches:
            # Imported here: layers.moe imports this module (latent.py). The
            # pair is shared MegaMoE staging state, not a kernel op.
            # Hooks on a registered kernel (plan["warmup"]) are reached through
            # a MoE layer's plan, and the runner holds no MoE layer; the pair
            # is one buffer for every MegaMoE layer, target and drafter alike.
            from tokenspeed_kernel.ops.moe.deep_gemm import mega_moe_live_requests

            from tokenspeed.runtime.layers.moe.utils import get_moe_backend

            if get_moe_backend().is_mega_moe():
                self._mega_moe_live_requests = mega_moe_live_requests(self.device)
        # The capture side stream. Created here, not in capture(): the
        # prefill graph shares it (PrefillGraph._capture_bucket reads
        # decode_wrapper.stream), and a backend may declare
        # decode_graph=False while leaving the prefill graph on — decode
        # capture never runs then, but the attribute must still exist.
        self.stream = self.device_module.Stream()
        self._graph_mega_verify_flags: dict[
            tuple[str, int], tuple[bool, bool, bool, bool]
        ] = {}
        self._last_capture_mega_flags: tuple[bool, bool, bool, bool] = (
            False,
            False,
            False,
            False,
        )
        self._last_mega_verify_flags: tuple[bool, bool, bool, bool] = (
            False,
            False,
            False,
            False,
        )
        self.draft_overlap: DecodeGraphOverlap | None = None
        if resolve_draft_overlap(
            os.environ.get(DRAFT_GRAPH_OVERLAP_ENV),
            self._draft_overlap_ineligibility,
            log=self.global_rank == 0,
        ):
            self.draft_overlap = DecodeGraphOverlap()
        if self.drafter is not None:
            self.drafter.decode_overlap = self.draft_overlap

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
        # Capture backend-declared sampler variants explicitly.
        ladders = self.capture_ladders(entries)
        capture_items = [
            (variant, ladders[f"decode:{variant}"].widths[i])
            for variant in self.capture_plan
            for i in ladders[f"decode:{variant}"].sampled
        ]
        capture_range = tqdm.tqdm(capture_items) if rank == 0 else capture_items
        if rank == 0:
            batch_sizes = list(dict.fromkeys(bs for _variant, bs in capture_items))
            logger.info(f"Capturing batches: {batch_sizes!s}")
        for variant, bs in capture_range:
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
            graph, output_buffers = self._capture_one(
                bs, variant=variant, observer=observer.measure(f"decode:{variant}")
            )
            self.graphs[(variant, bs)] = graph
            self.output_buffers[(variant, bs)] = output_buffers
            self._graph_mega_verify_flags[(variant, bs)] = (
                self._last_capture_mega_flags
            )

    @property
    def capture_plan(self) -> dict[str, list[int]]:
        """Batch sizes a full capture records, per sampler variant, in order.

        The one channel: the capture loop iterates it and the projection counts
        it. Keyed by variant rather than by series name -- the series name is
        how the projection labels a ladder, not something the capture knows.
        """
        if self.disable:
            return {}
        ladder = sorted(self.capture_bs, reverse=True)
        plan: dict[str, list[int]] = {}
        for bs in ladder:
            for variant in self._cuda_graph_capture_variants(bs):
                plan.setdefault(variant, []).append(bs)
        return plan

    def capture_query_sizes(self) -> Iterator[int]:
        """Yield physical target row counts, including packed verify variants."""
        for variant, sizes in self.capture_plan.items():
            for bs in sizes:
                yield self._split_query_variant(variant, bs)[1]

    def capture_ladders(self, entries: int | None) -> dict[str, CapturedLadder]:
        """Each variant's batch sizes off the plan, and the positions ``entries`` samples.

        One series each: a variant opens its own captured buffers, so its
        first capture is a one-off that must not be extrapolated across the
        ladder entries the probe did not sample.
        """
        return {
            f"decode:{variant}": CapturedLadder(
                ladder, probe_positions(len(ladder), entries)
            )
            for variant, ladder in self.capture_plan.items()
        }

    def release_graphs(self) -> None:
        """Drop the captured graphs and the pool they share.

        The buffers the graphs recorded belong to the bound cache pool, so a
        caller that rebinds releases here first. The module-level mempool
        handle goes with them: the next capture starts a fresh one rather
        than reusing blocks these graphs still name.
        """
        global global_graph_memory_pool

        if self.draft_overlap is not None:
            self.draft_overlap.release()
        self.graphs.clear()
        self.output_buffers.clear()
        self._graph_mega_verify_flags.clear()
        self._metadata_snapshots.clear()
        self._reported_query_graphs.clear()
        # The tables name no arena; only the graphs and their pool go.
        global_graph_memory_pool = None

    def _cuda_graph_capture_variants(self, bs: int) -> tuple[str, ...]:
        variants = (CUDA_GRAPH_VARIANT_DEFAULT,)
        if self.sampling_backend is not None:
            variants = tuple(
                dict.fromkeys(
                    (
                        CUDA_GRAPH_VARIANT_DEFAULT,
                        *self.sampling_backend.cuda_graph_capture_variants(
                            self.max_tokens_per_req
                        ),
                    )
                )
            )
        drafter = self.drafter
        capacities = (
            (bs * self.max_tokens_per_req,)
            if drafter is None
            else drafter.decode_graph_query_capacities(bs)
        )
        return tuple(
            self._query_variant(v, capacity, bs)
            for capacity in reversed(capacities)
            for v in variants
        )

    def _query_variant(self, variant: str, query_tokens: int, bs: int) -> str:
        return (
            variant
            if query_tokens == bs * self.max_tokens_per_req
            else f"{variant}:query{query_tokens}"
        )

    def _split_query_variant(self, variant: str, bs: int) -> tuple[str, int]:
        base, sep, tokens = variant.rpartition(":query")
        return (base, int(tokens)) if sep else (variant, bs * self.max_tokens_per_req)

    def _prepare_sampling_capture(self, bs: int, variant: str) -> None:
        if self.sampling_backend is None:
            return
        self.sampling_backend.prepare_capture_variant(
            bs=bs,
            num_tokens_per_req=self.max_tokens_per_req,
            variant=self._split_query_variant(variant, bs)[0],
        )

    def _cuda_graph_replay_variant(self) -> str:
        if self.sampling_backend is None:
            return CUDA_GRAPH_VARIANT_DEFAULT
        return self.sampling_backend.cuda_graph_replay_variant(self.max_tokens_per_req)

    def _cuda_graph_key(self, bs: int) -> tuple[str, int]:
        variant = self._query_variant(
            self._cuda_graph_replay_variant(),
            self._decode_query_tokens or bs * self.max_tokens_per_req,
            bs,
        )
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
                "Sampling backend requested CUDA graph variant "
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
            return
        self.input_buffers.prepare_request_token_history_graph_inputs(
            active_bs=active_bs,
            padded_bs=padded_bs,
            decode_width=self.max_tokens_per_req,
        )

    def _capture_forward(
        self, bs: int, ctx: ForwardContext, sampling_info: SamplingBatchInfo
    ):
        """One forward of a capture: a warmup, or the captured one itself.

        Restores the query extent a round starts from first. Packed
        verification narrows ``ctx.input_num_tokens`` for the rest of the
        forward that selected it, while the warmups and the capture share one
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
        bs: int,
        *,
        observer: AbstractContextManager[None],
        variant: str = CUDA_GRAPH_VARIANT_DEFAULT,
    ):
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

        # Bind whichever grammar buffer is active so the captured sampler
        # records the apply_vocab_mask call. At replay, runtime fills the
        # bound buffer in place (host node for capturable, sync H2D for
        # eager) — the captured graph reads from the same memory.
        bind_grammar_mask_buf(
            sampling_info,
            self.eager_grammar_buffers,
            bs,
            spec=self.drafter is not None,
            capturable=self.capturable_grammar,
            grammar_backend=self.grammar_backend,
        )

        _, query_tokens = self._split_query_variant(variant, bs)
        adaptive_layout = (
            self.drafter is not None and query_tokens < bs * self.max_tokens_per_req
        )
        if adaptive_layout:
            # Select the layout outside the graph. Runtime replay updates the
            # same storage, while every graph records a fixed physical extent.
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

        # Warm the same primary stream used by capture. Capture-only auxiliary
        # branches use this graph phase to warm their own streams serially.
        with self.device_module.stream(self.stream):
            for _ in range(4):
                self.device_module.synchronize()
                self._capture_barrier()
                self._prepare_sampling_capture(bs=bs, variant=variant)
                # Keep warmup seq_lens >= q_len_per_req so no query row gets an
                # empty causal span; a stale seq_len of 1 overflows to non-finite KV.
                self.input_buffers.seq_lens_buf[:bs].fill_(self.max_tokens_per_req)
                self._init_capture_metadata(bs, query_tokens=query_tokens)
                run_once()
            # Order the reset below after the last warmup's stateful kernels.
            self.device_module.synchronize()

        # Clear any per-pool state that warm-up dirtied at pool row 0,
        # so the graph captures reads against a clean baseline.
        if self.sampling_backend is not None:
            self.sampling_backend.reset_capture_state()

        self.device_module.synchronize()
        self._capture_barrier()

        # Warmups can switch a backend back to eager metadata objects. Restore
        # the graph-backed metadata immediately before capture so replay-time
        # metadata refreshes update the same tensors recorded by the graph.
        self._init_capture_metadata(bs, query_tokens=query_tokens)

        # Fill sampler buffers OUTSIDE the capture so RNG ops aren't recorded.
        self._prepare_sampling_capture(bs=bs, variant=variant)
        if getattr(self.input_buffers, "force_single_token_verify_buf", None) is not None:
            self.input_buffers.force_single_token_verify_buf[:bs].zero_()
        # Warmup forwards can mutate aliased metadata buffers, so refresh
        # them again immediately before graph capture records the final views.
        self._init_capture_metadata(bs, query_tokens=query_tokens)

        if self._graph_debug and self.device == "npu":
            self._snapshot_graph_metadata((variant, bs))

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
            if self.sampling_backend is not None and hasattr(
                self.sampling_backend, "reset_last_verify_flags"
            ):
                self.sampling_backend.reset_last_verify_flags()
            overlap_capture = (
                self.draft_overlap.capture(graph)
                if self.draft_overlap is not None
                else nullcontext()
            )
            with overlap_capture, capture_session(graph), graph_capture:
                out = run_once()
            self._last_capture_mega_flags = (
                getattr(
                    self.sampling_backend,
                    "last_verify_flags",
                    (False, False, False, False),
                )
                if self.sampling_backend is not None
                else (False, False, False, False)
            )
            # The drafter's own graphs at this batch share the pool and the measure.
            if self.drafter is not None and variant == CUDA_GRAPH_VARIANT_DEFAULT:
                self.drafter.capture_round_graphs(
                    bs, stream=self.stream, pool=graph.pool()
                )

        self.device_module.synchronize()
        self._capture_barrier()
        _is_capture_mode = False
        _is_cuda_graph_phase = False

        # Drop the capture's unconsumed batch; the first replay would pop it.
        if self.capturable_grammar is not None:
            self.capturable_grammar.reset_state()

        global_graph_memory_pool = graph.pool()

        if self._graph_debug and self.device != "npu":
            self._snapshot_graph_metadata((variant, bs))

        if self.drafter is not None:
            self.drafter.set_decode_graph_query_extent(None)
        return graph, out

    def warmup_decode_path(
        self,
        batch_sizes: tuple[int, ...],
        *,
        graph_phase: bool,
    ) -> None:
        """Run dummy decode with the requested graph/eager phase."""
        if self._forward_func is None:
            return

        global _is_cuda_graph_phase
        old_cuda_graph_phase = _is_cuda_graph_phase
        _is_cuda_graph_phase = graph_phase
        try:
            for bs in batch_sizes:
                self._prepare_request_token_history_graph_inputs(
                    active_bs=0, padded_bs=bs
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
                if getattr(self.input_buffers, "force_single_token_verify_buf", None) is not None:
                    self.input_buffers.force_single_token_verify_buf[:bs].zero_()
                self.input_buffers.seq_lens_buf[:bs].fill_(self.max_tokens_per_req)
                self._init_capture_metadata(bs)
                self._capture_forward(bs, ctx, sampling_info)
                self.device_module.synchronize()
                self._capture_barrier()

                if self.capturable_grammar is not None:
                    self.capturable_grammar.reset_state()
                if self.sampling_backend is not None:
                    self.sampling_backend.reset_capture_state()
        finally:
            _is_cuda_graph_phase = old_cuda_graph_phase

    def placeholder_block_tables(self, bs: int) -> dict[str, torch.Tensor]:
        """Per-group placeholder tables for capture / idle / warmup forwards.

        Every published group gets a full-width zero table (null page 0,
        always safe to dereference): the delivery contract holds on every
        path, so no backend needs a "no tables" arm. Slices of one persistent
        allocation — address-stable across captures and replays.
        """
        return {gid: table[:bs] for gid, table in self._placeholder_tables.items()}

    def decode_graph_for_profile(
        self, *, bs: int, query_tokens: int, variant: str
    ) -> torch.cuda.CUDAGraph | None:
        """Look up a captured startup tier by its logical request/query extents.

        None means the tier was not captured and must not be measured. Graph
        keys and their native full-width encoding stay owned by the runner.
        """
        return self.graphs.get((self._query_variant(variant, query_tokens, bs), bs))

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
            self._prepare_sampling_capture(bs=bs, variant=variant)
            self._prepare_decode_metadata(
                bs,
                bs,
                self.input_buffers.req_pool_indices_buf[:bs],
                self.input_buffers.seq_lens_buf[:bs],
                ForwardMode.DECODE,
                use_graph=True,
                settle=lambda: None,
                block_tables=block_tables,
            )
            for rows in self.moe_source_rows:
                rows.upload_scattered(query_tokens, [query_tokens] * self.world_size)
            self.deepep_adapter.replay()

        try:
            yield prepare
        finally:
            torch.cuda.synchronize(self.device)
            self._init_capture_metadata(bs)

    def _init_capture_metadata(self, bs: int, *, query_tokens: int | None = None):
        """Prepare address-stable decode metadata before entering graph capture."""
        tokens = bs * self.max_tokens_per_req
        for rows in self.moe_source_rows:
            capacity = query_tokens if query_tokens is not None else tokens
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
            num_tokens=bs * self.max_tokens_per_req,
        )
        if self.draft_attn_backend is not None:
            # Draft metadata aliases the same arena tables and input buffers.
            # Block drafters also need them before a live decode publishes tables.
            self.drafter.round_block_tables = tables

    def _padding_slot(self) -> int:
        if self.config.spec_algo in ("DFLASH", "DSPARK"):
            return int(self.config.max_req_pool_size)
        return 0

    def _collect_backend_mega_ops(
        self,
        backend,
        padded_bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        block_tables: dict | None,
        for_graph_replay: bool,
    ):
        collector = getattr(backend, "collect_mega_decode_ops", None)
        if collector is not None:
            return collector(
                padded_bs,
                actual_bs,
                req_pool_indices,
                seq_lens,
                forward_mode=forward_mode,
                block_tables=block_tables or {},
                num_extends=0,
                for_graph_replay=for_graph_replay,
            )
        full_backend = getattr(backend, "full_attn_backend", None)
        linear_backend = getattr(backend, "linear_attn_backend", None)
        if full_backend is None or linear_backend is None:
            return None
        full_res = self._collect_backend_mega_ops(
            full_backend,
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            for_graph_replay=for_graph_replay,
        )
        if full_res is None:
            return None
        lin_res = self._collect_backend_mega_ops(
            linear_backend,
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            for_graph_replay=for_graph_replay,
        )
        if lin_res is None:
            return None
        full_entries = list(full_res.get("table_entries", ()))
        lin_entries = list(lin_res.get("table_entries", ()))
        if full_res.get("kda_op") is not None and lin_res.get("kda_op") is not None:
            return None
        if full_res.get("kda_qsl_op") is not None and lin_res.get("kda_qsl_op") is not None:
            return None
        if full_res.get("tls_op") is not None and lin_res.get("tls_op") is not None:
            return None
        tls_op = full_res.get("tls_op")
        tls_group_idx = int(full_res.get("tls_group_idx", -1))
        if tls_op is None and lin_res.get("tls_op") is not None:
            tls_op = lin_res["tls_op"]
            lin_idx = int(lin_res.get("tls_group_idx", -1))
            tls_group_idx = (len(full_entries) + lin_idx) if lin_idx >= 0 else -1
        full_finalize = full_res["finalize"]
        lin_finalize = lin_res["finalize"]

        def _finalize() -> None:
            full_finalize()
            lin_finalize()

        return {
            "table_entries": full_entries + lin_entries,
            "kda_op": full_res.get("kda_op") or lin_res.get("kda_op"),
            "kda_qsl_op": full_res.get("kda_qsl_op") or lin_res.get("kda_qsl_op"),
            "tls_op": tls_op,
            "tls_group_idx": tls_group_idx,
            "finalize": _finalize,
        }

    @staticmethod
    def _unpack_mega_table_entries(entries):
        sources = []
        tables_dst = []
        slots_dst = []
        lengths_src = []
        rows_list = []
        live_list = []
        widths = []
        ratios = []
        atoms = []
        pages_list = []
        page_sizes = []
        leaf_groups = []
        leaf_lengths = []
        leaf_tables = []
        floors = []
        for idx, entry in enumerate(entries):
            sources.append(entry["source"])
            tables_dst.append(entry["table_dst"])
            slots_dst.append(entry["slots_dst"])
            lengths_src.append(entry["lengths_src"])
            rows_list.append(int(entry["rows"]))
            live_list.append(int(entry["live"]))
            widths.append(int(entry["width"]))
            ratios.append(int(entry["ratio"]))
            atoms.append(int(entry["atoms"]))
            pages_list.append(int(entry["pages"]))
            page_sizes.append(int(entry["page_size"]))
            leaf_target = entry.get("leaf_target")
            if leaf_target is not None:
                leaf_len, leaf_tbl, floor_val = leaf_target
                leaf_groups.append(idx)
                leaf_lengths.append(leaf_len)
                leaf_tables.append(leaf_tbl)
                floors.append(int(floor_val))
        return {
            "sources": sources,
            "tables_dst": tables_dst,
            "slots_dst": slots_dst,
            "lengths_src": lengths_src,
            "rows_list": rows_list,
            "live_list": live_list,
            "widths": widths,
            "ratios": ratios,
            "atoms": atoms,
            "pages_list": pages_list,
            "page_sizes": page_sizes,
            "leaf_groups": leaf_groups,
            "leaf_lengths": leaf_lengths,
            "leaf_tables": leaf_tables,
            "floors": floors,
        }

    def _is_npu_device(self) -> bool:
        dev = getattr(self, "device", None)
        if dev is None:
            return False
        dev_type = getattr(dev, "type", None)
        if isinstance(dev_type, str):
            return dev_type == "npu"
        dev_str = str(dev)
        return dev_str == "npu" or dev_str.startswith("npu:")

    def plan_mega_interstep(self, bs: int, ctx: ForwardContext):
        """Return pre-computed interstep plan for R2 mega fusion, or ``None``."""
        if not self._is_npu_device():
            return None
        from tokenspeed_kernel_npu.ops.metadata import mega_interstep_decode_prep_available

        if not mega_interstep_decode_prep_available():
            return None
        if (
            ctx.num_extends != 0
            or bs <= 0
            or not ctx.forward_mode.is_decode()
            or ctx.input_num_tokens <= 0
            or ctx.input_num_tokens % bs != 0
        ):
            return None
        uniform_input_length = ctx.input_num_tokens // bs
        use_graph = self._can_use_graph(bs, ctx)
        padded_bs = self._padded_bs(bs, ctx) if use_graph else bs
        if len(self.moe_source_rows) > 4:
            return None
        decode_query_tokens = None
        moe_specs: list[tuple] = []
        packed = False
        if use_graph:
            if self.drafter is not None:
                decode_query_tokens = self.drafter.prepare_decode_graph_token_layout(
                    ctx, actual_bs=bs, padded_bs=padded_bs
                )
            query_tokens = decode_query_tokens or padded_bs * self.max_tokens_per_req
            packed = query_tokens != padded_bs * self.max_tokens_per_req
            for rows in self.moe_source_rows:
                live = ctx.global_num_tokens
                if packed:
                    live = [query_tokens] * self.world_size
                elif live is None:
                    if rows.mapping.attn.has_dp:
                        raise ValueError(
                            "MoE source rows require the DP scheduler token counts"
                        )
                    live = [ctx.input_num_tokens] * self.world_size
                segments = scattered_moe_source_rows(
                    rows.mapping,
                    [query_tokens] * self.world_size,
                    live,
                    rows.mapping.moe.tp_ep_group,
                )
                counts = tuple(c for _, c in segments)
                if len(counts) != rows.source_token_counts.numel() or any(
                    c < 0 or c > rows.max_rows_per_rank for c in counts
                ):
                    raise ValueError(
                        f"expected one source count in [0,{rows.max_rows_per_rank}] per EP rank"
                    )
                moe_specs.append((rows, counts))
        mega_moe_live = (
            self._mega_moe_live_requests
            if use_graph and padded_bs != bs and not packed
            else None
        )
        return {
            "use_graph": use_graph,
            "padded_bs": padded_bs,
            "actual_bs": bs,
            "uniform_input_length": uniform_input_length,
            "padding_slot": self._padding_slot(),
            "decode_query_tokens": decode_query_tokens,
            "packed": packed,
            "moe_specs": moe_specs,
            "mega_moe_live_requests": mega_moe_live,
        }

    def collect_mega_decode_ops(
        self,
        padded_bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        block_tables: dict | None,
        use_graph: bool,
        include_draft: bool = True,
    ):
        """Collect target (+ optional draft) decode table/KDA/TLS descriptors."""
        if actual_bs == 0 and use_graph and not block_tables:
            block_tables = self.placeholder_block_tables(padded_bs)
        target_ops = self._collect_backend_mega_ops(
            self.attn_backend,
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            for_graph_replay=use_graph,
        )
        if target_ops is None:
            return None
        table_entries = list(target_ops.get("table_entries", ()))
        kda_op = target_ops.get("kda_op")
        kda_qsl_op = target_ops.get("kda_qsl_op")
        tls_op = target_ops.get("tls_op")
        tls_group_idx = int(target_ops.get("tls_group_idx", -1))
        finalizers = [target_ops["finalize"]]

        if include_draft and self.draft_attn_backend is not None:
            if self.drafter is None or not hasattr(self.drafter, "draft_seq_lens_buf"):
                return None
            draft_seq_lens = self.drafter.draft_seq_lens_buf[:padded_bs]
            draft_ops = self._collect_backend_mega_ops(
                self.draft_attn_backend,
                padded_bs,
                actual_bs,
                req_pool_indices,
                draft_seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables=block_tables,
                for_graph_replay=use_graph,
            )
            if draft_ops is None:
                return None
            if draft_ops.get("kda_op") is not None and kda_op is not None:
                return None
            if draft_ops.get("kda_qsl_op") is not None and kda_qsl_op is not None:
                return None
            if draft_ops.get("tls_op") is not None and tls_op is not None:
                return None
            offset = len(table_entries)
            table_entries.extend(draft_ops.get("table_entries", ()))
            if kda_op is None:
                kda_op = draft_ops.get("kda_op")
            if kda_qsl_op is None:
                kda_qsl_op = draft_ops.get("kda_qsl_op")
            if tls_op is None and draft_ops.get("tls_op") is not None:
                tls_op = draft_ops["tls_op"]
                d_idx = int(draft_ops.get("tls_group_idx", -1))
                tls_group_idx = (offset + d_idx) if d_idx >= 0 else -1
            draft_finalize = draft_ops["finalize"]
            drafter = self.drafter
            captured_tables = block_tables

            def _draft_done() -> None:
                draft_finalize()
                drafter.round_block_tables = captured_tables

            finalizers.append(_draft_done)

        if len(table_entries) > 8:
            return None

        def _finalize_all() -> None:
            for fn in finalizers:
                fn()

        return {
            "table_entries": table_entries,
            "unpacked_tables": self._unpack_mega_table_entries(table_entries),
            "kda_op": kda_op,
            "kda_qsl_op": kda_qsl_op,
            "tls_op": tls_op,
            "tls_group_idx": tls_group_idx,
            "finalize": _finalize_all,
        }

    def _try_mega_prepare_decode_metadata(
        self,
        padded_bs: int,
        actual_bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        forward_mode: ForwardMode,
        use_graph: bool,
        settle: Callable[[], None],
        block_tables: dict | None,
    ) -> bool:
        """Fallback decode-tables fusion when caller did not run mega_interstep."""
        if not self._is_npu_device():
            return False
        from tokenspeed_kernel_npu.ops.metadata import (
            mega_decode_tables_and_state,
            mega_decode_tables_and_state_available,
        )

        if not mega_decode_tables_and_state_available():
            return False
        # When both target and draft backends support mega decode ops, settle
        # first (draining any pending async draft) and fuse target + draft into
        # ONE single mega_decode_tables_and_state launch instead of two.
        if (
            self.draft_attn_backend is not None
            and self.drafter is not None
            and hasattr(self.drafter, "draft_seq_lens_buf")
        ):
            combined_bundle = self.collect_mega_decode_ops(
                padded_bs,
                actual_bs,
                req_pool_indices,
                seq_lens,
                forward_mode=forward_mode,
                block_tables=block_tables,
                use_graph=use_graph,
                include_draft=True,
            )
            if (
                combined_bundle is not None
                and combined_bundle.get("kda_qsl_op") is None
            ):
                settle()
                self.drafter.draft_seq_lens_buf[:padded_bs].copy_(
                    seq_lens[:padded_bs]
                )
                ut = combined_bundle["unpacked_tables"]
                kda_op = combined_bundle.get("kda_op") or {}
                tls_op = combined_bundle.get("tls_op") or {}
                mega_decode_tables_and_state(
                    **ut,
                    **kda_op,
                    **tls_op,
                )
                combined_bundle["finalize"]()
                return True
        target_bundle = self.collect_mega_decode_ops(
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            use_graph=use_graph,
            include_draft=False,
        )
        if target_bundle is None or target_bundle.get("kda_qsl_op") is not None:
            return False
        ut = target_bundle["unpacked_tables"]
        kda_op = target_bundle.get("kda_op") or {}
        tls_op = target_bundle.get("tls_op") or {}
        mega_decode_tables_and_state(
            **ut,
            **kda_op,
            **tls_op,
        )
        target_bundle["finalize"]()
        settle()
        if self.draft_attn_backend is not None:
            draft_seq_lens = self.drafter.draft_seq_lens_buf[:padded_bs]
            draft_seq_lens.copy_(seq_lens[:padded_bs])
            draft_ops = self._collect_backend_mega_ops(
                self.draft_attn_backend,
                padded_bs,
                actual_bs,
                req_pool_indices,
                draft_seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables=block_tables,
                for_graph_replay=use_graph,
            )
            if draft_ops is not None and draft_ops.get("kda_qsl_op") is None and len(
                draft_ops.get("table_entries", ())
            ) <= 8:
                dut = self._unpack_mega_table_entries(draft_ops["table_entries"])
                dkda = draft_ops.get("kda_op") or {}
                dtls = draft_ops.get("tls_op") or {}
                mega_decode_tables_and_state(**dut, **dkda, **dtls)
                draft_ops["finalize"]()
            else:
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
            self.drafter.round_block_tables = block_tables
        return True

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
        **cache_kwargs,
    ):
        """The single decode metadata path — graph replay AND eager decode.

        Hands the bridge's per-group tables to the target backend and then
        the draft backend (each consumes its own groups; padding is theirs).
        The bs==0 idle replay carries no live tables, so the placeholder set
        stands in — same shape as capture, all rows null pages.
        """
        if actual_bs == 0 and use_graph and not block_tables:
            block_tables = self.placeholder_block_tables(padded_bs)
        # Pure decode: ctx.input_num_tokens == bs * max_tokens_per_req
        # (backends that key off their own buffers ignore it).
        cache_kwargs["num_tokens"] = padded_bs * self.max_tokens_per_req
        if not cache_kwargs or (len(cache_kwargs) == 1 and "num_tokens" in cache_kwargs):
            if self._try_mega_prepare_decode_metadata(
                padded_bs,
                actual_bs,
                req_pool_indices,
                seq_lens,
                forward_mode=forward_mode,
                use_graph=use_graph,
                settle=settle,
                block_tables=block_tables,
            ):
                return
        self.attn_backend.refresh_decode_metadata(
            padded_bs,
            actual_bs,
            req_pool_indices,
            seq_lens,
            forward_mode=forward_mode,
            block_tables=block_tables,
            for_graph_replay=use_graph,
            **cache_kwargs,
        )
        # A pending draft round drafts over the draft backend's metadata.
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

    def _global_graph_bs(self, ctx: ForwardContext) -> int | None:
        if self.dp_size <= 1 or ctx.global_num_tokens is None:
            return None
        max_num_tokens = max(ctx.global_num_tokens)
        return (max_num_tokens + self.max_tokens_per_req - 1) // self.max_tokens_per_req

    def _can_use_graph(self, bs: int, ctx: ForwardContext) -> bool:
        if self.disable:
            return False
        if not ctx.forward_mode.is_decode():
            return False
        if self.dp_size > 1:
            if not ctx.all_decode_or_idle:
                return False
            global_bs = self._global_graph_bs(ctx)
            if global_bs is None or global_bs == 0:
                return False
            if self.disable_padding:
                if self.dp_local_graph:
                    # Keep the graph/eager phase agreed even when graph shapes
                    # differ. An idle peer uses the smallest captured graph.
                    return all(
                        n == 0
                        or (
                            n % self.max_tokens_per_req == 0
                            and self._has_cuda_graph_for_bs(
                                n // self.max_tokens_per_req
                            )
                        )
                        for n in ctx.global_num_tokens
                    )
                return self._has_cuda_graph_for_bs(global_bs)
            return global_bs <= self.max_capture_bs
        if self.disable_padding:
            return self._has_cuda_graph_for_bs(bs)
        return bs <= self.max_capture_bs

    def can_run(self, bs: int, ctx: ForwardContext) -> bool:
        return self._can_use_graph(bs, ctx)

    def padded_bs(self, bs: int, ctx: ForwardContext) -> int:
        return self._padded_bs(bs, ctx)

    def _padded_bs(self, bs: int, ctx: ForwardContext) -> int:
        graph_bs = None if self.dp_local_graph else self._global_graph_bs(ctx)
        target_bs = graph_bs if graph_bs is not None else bs
        index = bisect.bisect_left(self.capture_bs, target_bs)
        return self.capture_bs[index]

    def _pad_graph_inputs(self, bs: int, padded_bs: int) -> None:
        """Refresh only the padding rows of the graph's input buffers."""
        self.input_buffers.seq_lens_buf[bs:padded_bs].fill_(1)
        padding_slot = 0
        if self.config.spec_algo in ("DFLASH", "DSPARK"):
            # Route padding rows to the sentinel req-pool slot
            # (max_req_pool_size), not slot 0. The DFLASH draft derives each
            # row's block seq_len from valid_cache_lengths[req_pool], so
            # padding rows pointing at slot 0 would grow unbounded with
            # request 0's context and hang the draft block-decode kernel.
            # The sentinel row stays zero-init (length 0, dummy page 0).
            padding_slot = int(self.config.max_req_pool_size)
        self.input_buffers.req_pool_indices_buf[bs:padded_bs].fill_(padding_slot)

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
        mega_prepared: bool = False,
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
        round): a decode calls it once the target's decode metadata, which
        that round does not read, is prepared; any other forward calls it
        first.

        Returns ``(output_tokens, output_lengths, output_logprobs,
        output_cumulative_probs, forward_logprobs)``; the last is an
        extend/mixed forward's ``ForwardLogprobs`` (the prompt-logprob gather
        of ``ctx.input_logprob_rows`` and the top-k alternatives
        ``ctx.sampled_top_k`` asks for) and None otherwise. The sampled
        tokens' logprobs and cumulative probabilities (None when not enabled)
        share the tokens' rows on both paths.
        """
        use_graph = self._can_use_graph(bs, ctx)
        padded_bs = self._padded_bs(bs, ctx) if use_graph else bs

        live_output_layout = ctx.output_layout
        if use_graph and padded_bs != bs:
            ctx.bs = padded_bs
            ctx.output_layout = ForwardOutputLayout(
                0, 0, padded_bs, self.max_tokens_per_req
            )
            if not mega_prepared:
                self._pad_graph_inputs(bs, padded_bs)
            # Execution slots take no padding pass: the fill uploads every row
            # past the batch as execution_slot_padding (max_bs + 1, never a
            # request-pool padding row) with the rows themselves, so the eager
            # and graph paths read one buffer and padding costs no launch.
        seq_lens = self.input_buffers.seq_lens_buf[:padded_bs]
        req_pool_indices = self.input_buffers.req_pool_indices_buf[:padded_bs]

        if use_graph and not mega_prepared:
            self._prepare_request_token_history_graph_inputs(
                active_bs=bs, padded_bs=padded_bs
            )

        # Live delivery guard: a live batch must carry every published
        # group's table — the persistent decode buffers (and the extend
        # metadata) would otherwise serve stale pages. The bs==0 idle replay
        # synthesizes placeholders downstream.
        if bs > 0 and not ctx.forward_mode.is_idle():
            published = tuple(
                str(spec.group_id)
                for spec in self.token_to_kv_pool.arena.cache_group_specs
            )
            missing = set(published) - set(block_tables or {})
            if missing:
                raise RuntimeError(
                    f"ForwardStepRunner: block_tables at bs={bs} "
                    f"({ctx.forward_mode.name}) is missing published cache "
                    f"groups {sorted(missing)} (delivered: "
                    f"{sorted(block_tables or {})})."
                )

        # _can_use_graph already requires a decode mode, so this branches on
        # the mode alone: decode → unified refresh; extend/mixed → construct.
        if ctx.forward_mode.is_decode():
            if mega_prepared:
                settle()
            else:
                self._prepare_decode_metadata(
                    padded_bs,
                    bs,
                    req_pool_indices,
                    seq_lens,
                    forward_mode=ctx.forward_mode,
                    use_graph=use_graph,
                    settle=settle,
                    block_tables=block_tables,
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

        self._decode_query_tokens = None
        if use_graph and self.drafter is not None:
            self._decode_query_tokens = self.drafter.prepare_decode_graph_token_layout(
                ctx, actual_bs=bs, padded_bs=padded_bs
            )

        if use_graph:
            # Runtime prepare() is called by ModelExecutor with per-request rids
            # BEFORE self.forward_step — we don't refill here to avoid clobbering
            # the per-request generators with the capture-stub generator.
            self.deepep_adapter.replay()

            graph_key = self._cuda_graph_key(padded_bs)
            graph = self.graphs[graph_key]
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
            if self._graph_debug:
                self._verify_graph_metadata(graph_key)
            if self._is_npu_device() and (
                getattr(self.attn_backend, "requires_npu_graph_update", True)
                or (
                    self.draft_attn_backend is not None
                    and getattr(
                        self.draft_attn_backend, "requires_npu_graph_update", True
                    )
                )
            ):
                _update_npu_graph_lengths(graph, seq_lens)
            query_tokens = (
                self._decode_query_tokens or padded_bs * self.max_tokens_per_req
            )
            packed = query_tokens != padded_bs * self.max_tokens_per_req
            if self._expert_load_rows is not None:
                if packed:
                    self.drafter.mark_packed_verify_rows(
                        self._expert_load_rows.rows(query_tokens), bs=bs
                    )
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
            if not mega_prepared:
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
            live_requests = (
                self._mega_moe_live_requests if padded_bs != bs and not packed else None
            )
            if live_requests is not None and not mega_prepared:
                live_requests[0].fill_(bs)
                live_requests[1].fill_(padded_bs)
            try:
                with (
                    torch.inference_mode() if self._is_npu_device() else nullcontext(),
                    nvtx_range("graph_replay", color="red"),
                ):
                    if self.drafter is not None:
                        self.drafter.replay_decode_graph(
                            graph, bs=bs, graph_bs=padded_bs
                        )
                    else:
                        graph.replay()
            finally:
                # Even after a failed replay: later eager forwards must not
                # skip live rows, in MegaMoE or in the expert load counters.
                if live_requests is not None:
                    live_requests.fill_(1)
                if self._expert_load_rows is not None:
                    self._expert_load_rows.clear()

            result = live_graph_outputs(
                self.output_buffers[graph_key], bs, self.max_tokens_per_req
            )
            self._last_mega_verify_flags = getattr(
                self, "_graph_mega_verify_flags", {}
            ).get(graph_key, (False, False, False, False))
        else:
            self._last_mega_verify_flags = (False, False, False, False)
            result = self._forward_func(bs=bs, ctx=ctx, sampling_info=sampling_info)
            sampling_backend = getattr(self, "sampling_backend", None)
            if sampling_backend is not None:
                self._last_mega_verify_flags = getattr(
                    sampling_backend,
                    "last_verify_flags",
                    (False, False, False, False),
                )

        if use_graph and padded_bs != bs:
            ctx.bs = bs
            ctx.output_layout = live_output_layout

        if ctx.forward_mode.is_decode() or ctx.forward_mode.is_mixed():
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
            self.attn_backend.commit_state_after_acceptance(
                result[1],
                num_extends=ctx.num_extends,
                accepted_path=(
                    self.sampling_backend.accepted_path(bs, self.config.spec_num_tokens)
                    if self.config.spec_draft_tree and ctx.num_extends == 0
                    else None
                ),
            )

        self.last_graph_bs = padded_bs if use_graph else None
        return result
