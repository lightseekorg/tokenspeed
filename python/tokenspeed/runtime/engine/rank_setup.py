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

"""What building one engine rank needs before its data plane exists: the
model config, the process groups, the request length limits and the C++
scheduler's config. The native host runs these steps during rank startup."""

import importlib.metadata
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tokenspeed_engine.scheduler import (
    DiskConfig,
    PeerConfig,
    SchedulerConfig,
    SharedL2Config,
    StorageConfig,
)

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.engine.scheduler_utils import make_config
from tokenspeed.runtime.execution.distributed_initializer import (
    DistributedConfig,
    DistributedInitializer,
)
from tokenspeed.runtime.layers.moe.utils import (
    decode_tokens_per_rank,
    gluon_petit_model_capacity,
)
from tokenspeed.runtime.layers.rotary_embedding import yarn_native_positions
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import envs, global_server_args_dict_update
from tokenspeed.runtime.utils.hf_transformers_utils import normalize_ergo_dspark_mask
from tokenspeed.runtime.utils.server_args import (
    PortArgs,
    ServerArgs,
    draft_takes_decode_monokernel,
)
from tokenspeed.runtime.utils.startup_timing import startup_phase

if TYPE_CHECKING:
    from tokenspeed_kernel.graph_archive import GraphArchive

logger = get_colorful_logger(__name__)


_SAMPLED_DSPARK_BACKENDS = frozenset({"flashinfer", "sonic"})
_DSV41_DSPARK_ARCHITECTURE = "DeepseekV41ForCausalLMDSpark"


def _draft_pos_hash_limit() -> int:
    """Return the kernel position span for position-keyed draft/verify RNG."""
    from tokenspeed_kernel.ops.sampling.packed_verify import DRAFT_POS_HASH_MUL

    return int(DRAFT_POS_HASH_MUL)


def uses_draft_position_hash(
    *,
    speculative_algorithm: str | None,
    sampling_backend: str | None,
    enable_adaptive_verify: bool,
    enable_dsv41_adaptive_dspark: bool,
    draft_architecture: str | None = None,
) -> bool:
    """Whether draft steps share the position space separated by DRAFT_POS_HASH_MUL."""
    if speculative_algorithm in (None, "DUMMY"):
        # The model-free drafter generates deterministic point proposals.
        return False
    if sampling_backend == "deepinfer":
        return True
    if (
        sampling_backend == "flashinfer"
        and enable_adaptive_verify
        and speculative_algorithm == "DFLASH"
    ):
        return True
    is_dsv41_dspark = enable_dsv41_adaptive_dspark or (
        speculative_algorithm == "DSPARK"
        and draft_architecture == _DSV41_DSPARK_ARCHITECTURE
    )
    return is_dsv41_dspark and sampling_backend in _SAMPLED_DSPARK_BACKENDS


def rank_process_title(mapping) -> str:
    """The name ``ps`` shows for an engine rank (``docs/serving/parallelism.md``):
    ``tokenspeed::scheduler_tp{rank}``, then the rank in each other parallel
    dimension larger than one."""
    title = f"tokenspeed::scheduler_tp{mapping.attn.tp_rank}"
    if mapping.moe.has_ep:
        title += f"_ep{mapping.moe.ep_rank}"
    if mapping.attn.has_dp:
        title += f"_dp{mapping.attn.dp_rank}"
    if mapping.attn.has_kvp:
        title += f"_kvp{mapping.attn.kvp_rank}"
    if mapping.has_pp:
        title += f"_pp{mapping.pp_rank}"
    return title


def maybe_warm_cupti_for_graph_capture() -> None:
    """Preload CUPTI before any CUDA graph is captured. Opt-in.

    The warm-up guards a hazard reported on older stacks: a profiler that
    first attaches AFTER capture invalidates the captured graphs -- every
    later replay dies with cudaErrorLaunchFailure -- which would forbid
    runtime ``/start_profile`` on graph-mode servers. One empty profiler
    session loads CUPTI ahead of every capture.

    It is off by default because it defeats its own purpose: the empty session
    leaves activity collection dead for the life of the process, so every
    later ``/start_profile`` returns a trace with ``cpu_op`` entries and zero
    ``"cat": "kernel"`` events, on every rank, in eager and graph mode alike.
    That was documented for ROCm's roctracer and is CUPTI's behaviour too --
    on CUDA 13.0 / torch 2.13, 2xGB300 TP8, a profiled decode yields 0 kernel
    events with the warm-up and 933k across 340 graph replays without it. The
    hazard did not reproduce there either: all 340 replays ran after the
    attach with no launch failure.

    ``TOKENSPEED_CUPTI_GRAPH_WARMUP=1`` restores it on a stack that still
    needs it, at the cost of GPU profiling. AMD ignores that request: on
    roctracer the warm-up has the same cost and no upside.
    """
    from tokenspeed_kernel.platform import current_platform

    if not envs.TOKENSPEED_CUPTI_GRAPH_WARMUP.get():
        return
    if not torch.cuda.is_available() or current_platform().is_amd:
        return

    from torch.profiler._utils import _init_for_cuda_graphs

    _init_for_cuda_graphs()


@startup_phase("model.config")
def load_model_config(
    server_args: ServerArgs, model_path: str, *, draft_of: ModelConfig | None
) -> ModelConfig:
    """The config of the target model, or of the draft of ``draft_of``.

    Args:
        server_args: The resolved server arguments.
        model_path: The model's path.
        draft_of: The target's config when loading its draft, else None.
    """
    quantization = server_args.quantization
    dtype = server_args.dtype
    revision = server_args.revision
    model_override_args = server_args.hf_overrides
    context_length = server_args.max_model_len
    dflash = draft_of is not None and server_args.speculative_algorithm == "DFLASH"
    if dflash:
        # Target sets the context; draft capacity is checked against it below.
        context_length = None
    if draft_of is not None:
        quantization = server_args.speculative_draft_model_quantization
        # A revision is a branch, tag, or commit of one repository, so only a
        # draft inside the target checkpoint can use the target's.
        if not server_args.draft_model_path_use_base:
            revision = server_args.speculative_draft_model_revision
            # An independent draft owns its checkpoint's quantization metadata.
            # Target overrides must not replace it or quantize a BF16 draft.
            draft_overrides = json.loads(model_override_args)
            if draft_overrides is not None:
                draft_overrides.pop("quantization_config", None)
                model_override_args = json.dumps(draft_overrides)
        if dtype == "auto":
            # A draft is fed the target's hidden states and borrows its
            # embedding and LM head, so the two dtypes have to agree.
            dtype = draft_of.dtype
    config = ModelConfig(
        model_path,
        trust_remote_code=server_args.trust_remote_code,
        revision=revision,
        context_length=context_length,
        model_override_args=model_override_args,
        dtype=dtype,
        quantization=quantization,
        server_args=server_args,
        is_draft_worker=draft_of is not None,
    )
    if dflash:
        # A YaRN draft covers its native table, whatever it declares.
        hf_config = config.hf_config
        rope_scaling = getattr(hf_config, "rope_parameters", None)
        if rope_scaling is None:
            rope_scaling = getattr(hf_config, "rope_scaling", None)
        capacity = yarn_native_positions(rope_scaling) or config.context_len
        if capacity < draft_of.context_len:
            raise ValueError(
                f"DFlash draft covers {capacity} positions, but the target "
                f"context is {draft_of.context_len} tokens."
            )
        config.context_len = draft_of.context_len
    if draft_of is not None:
        if server_args.speculative_algorithm == "DSPARK":
            normalize_ergo_dspark_mask(draft_of.hf_config, config.hf_config)
        if server_args.speculative_algorithm in ("DFLASH", "DSPARK"):
            config.hf_config.dflash_target_context_len = draft_of.context_len
        # Declared on every draft's config (a draft has no config class that
        # declares it). Only a draft with decode monokernels of a target they
        # serve takes them (DRAFT_MONOKERNEL_TARGETS), and packs every piece
        # or startup fails.
        config.hf_text_config.decode_monokernel = draft_takes_decode_monokernel(
            bool(server_args.decode_monokernel),
            list(getattr(draft_of.hf_config, "architectures", None) or []),
            list(getattr(config.hf_config, "architectures", None) or []),
        )
        # Declared on every draft's config as well; only a draft that
        # ServerArgs admits for it (DRAFT_MOE_QUANTIZATION_ARCHITECTURES) reads it.
        config.hf_text_config.draft_moe_quantization = (
            server_args.speculative_draft_moe_quantization
        )
    return config


def configured_archive(*, rank: int | None = None) -> "GraphArchive | None":
    save = envs.TOKENSPEED_PREFILL_GRAPH_SAVE.get()
    load = envs.TOKENSPEED_PREFILL_GRAPH_LOAD.get()
    if save is None and load is None:
        return None
    if (save is not None and load is not None) or not (save or load):
        raise ValueError("Specify exactly one prefill graph save or load directory")
    try:
        from tokenspeed_kernel.graph_archive import GraphArchive
    except ModuleNotFoundError as exc:
        if exc.name != "tokenspeed_kernel.graph_archive":
            raise
        raise RuntimeError(
            "Prefill graph archives require a matching tokenspeed-kernel[foundry] build"
        ) from exc
    return GraphArchive(
        Path(save or load).resolve(), loading=load is not None, rank=rank
    )


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def initialize_archive(archive: "GraphArchive", args: ServerArgs) -> None:
    if args.enable_memory_saver:
        raise ValueError("Prefill graph archives do not support memory saver")
    mapping = args.mapping
    parallel = {}
    if mapping.world_size > 1:
        if (
            args.emulate_rank_zero
            or mapping.has_pp
            or mapping.attn.tp_size != mapping.world_size
            or mapping.attn.qcp_size != 1
            or mapping.attn.kvp_size != 1
            or mapping.moe.tp_size != mapping.world_size
            or mapping.dense.tp_size != mapping.world_size
            or archive.rank != mapping.rank
        ):
            raise ValueError(
                "Prefill graph archives require a single tensor-parallel group"
            )
        parallel = {
            "rank": mapping.rank,
            "world_size": mapping.world_size,
            "head_tp": mapping.attn.head_tp_size,
            "linear_tp": mapping.linear_attn.tp_size,
            "lm_head_tp": mapping.lm_head.tp_size,
        }
    if args.enforce_eager or args.disable_prefill_graph:
        raise ValueError("Prefill graph archives require prefill graphs")
    if not (
        args.disable_cudagraph_memory_reserve
        and args.disable_autotune
        and args.max_total_tokens is not None
        and args.max_total_tokens > 0
    ):
        raise ValueError(
            "Prefill graph archives require --disable-cudagraph-memory-reserve, "
            "--disable-autotune and an explicit --max-total-tokens"
        )
    archive.initialize(
        {
            "tokenspeed": _package_version("tokenspeed"),
            "model": args.model,
            "revision": args.revision,
            "dtype": args.dtype,
            "quantization": args.quantization,
            "max_model_len": args.max_model_len,
            "kv": args.kv_cache_dtype,
            "backend": args.attention_backend,
            "tokens": args.max_total_tokens,
            "batch": args.max_num_seqs,
            "chunk": args.chunked_prefill_size,
            "draft": args.speculative_algorithm,
            "steps": args.speculative_num_steps,
            "draft_model": args.speculative_draft_model_path,
            "draft_revision": args.speculative_draft_model_revision,
            **parallel,
        }
    )


@startup_phase("distributed.init")
def init_distributed(
    server_args: ServerArgs,
    port_args: PortArgs,
    *,
    gpu_id: int,
    global_rank: int,
    hidden_size: int,
    before_process_group: Callable[[], None] | None = None,
    before_memory_profile: Callable[[], None] | None = None,
) -> float:
    """Initialize this rank's process groups; return the free-memory floor
    the KV budget is sized against."""
    # The communication backend reads the resolved launch (node spans,
    # RS/AG buffer capacity, the collective switches) from this dict, and
    # the distributed init already probes it; publish before probing. The
    # model runner republishes after its own resolution.
    global_server_args_dict_update(server_args)
    max_num_input_tokens = (
        server_args.chunked_prefill_size
        if server_args.chunked_prefill_size > 0
        else server_args.max_prefill_tokens + server_args.max_model_len
    )
    distributed_config = DistributedConfig.from_server_args(
        server_args=server_args,
        port_args=port_args,
        gpu_id=gpu_id,
        global_rank=global_rank,
        hidden_size=hidden_size,
        max_num_tokens=max_num_input_tokens,
    )
    return DistributedInitializer.initialize(
        distributed_config,
        before_process_group=before_process_group,
        before_memory_profile=before_memory_profile,
    )


DEFAULT_CHUNKED_PREFILL_SIZE = 8192


def resolve_chunked_prefill_size(
    server_args: ServerArgs,
    model_config: ModelConfig,
    draft_model_config: ModelConfig | None,
) -> None:
    """Fill an unset --chunked-prefill-size for the served models, then validate it.

    With Gluon Petit the default is capped at its per-rank capacity, and an
    explicit size or a decode batch above that capacity is refused.

    Raises:
        ValueError: With Gluon Petit, an explicit --chunked-prefill-size above
            its per-rank capacity, or a decode batch (--max-num-seqs per
            attention-DP rank times the speculative verify tokens) above it.
    """
    capacity = gluon_petit_model_capacity(server_args, model_config, draft_model_config)
    if server_args.chunked_prefill_size is None:
        server_args.chunked_prefill_size = (
            DEFAULT_CHUNKED_PREFILL_SIZE
            if capacity is None
            else min(DEFAULT_CHUNKED_PREFILL_SIZE, capacity.max_tokens_per_rank)
        )
        # ServerArgs.validate ran before the size was filled in.
        server_args.validate_chunked_prefill_size()
    if capacity is None:
        return
    fits = (
        f"Gluon Petit MegaMoE fits at most {capacity.max_tokens_per_rank} tokens "
        f"per rank for {capacity.profile} at EP{server_args.mapping.moe.ep_size}"
    )
    if server_args.chunked_prefill_size > capacity.max_tokens_per_rank:
        raise ValueError(
            f"--chunked-prefill-size {server_args.chunked_prefill_size}: {fits}"
        )
    decode_tokens = decode_tokens_per_rank(
        server_args.max_num_seqs,
        server_args.mapping.attn.dp_size,
        server_args.speculative_algorithm,
        server_args.speculative_num_draft_tokens,
    )
    if decode_tokens > capacity.max_tokens_per_rank:
        raise ValueError(
            f"{fits}; the decode batch needs {decode_tokens} per rank; "
            "reduce --max-num-seqs or --speculative-num-draft-tokens"
        )


def request_length_limits(
    *,
    context_len: int,
    max_single_request_tokens: int,
    decode_input_tokens: int,
    max_kv_page_num: int,
    prefix_granularity: int,
    use_draft_position_hash: bool = False,
) -> tuple[int, int]:
    """The longest request and the longest prompt this rank admits.

    Args:
        context_len: The model's context length.
        max_single_request_tokens: The most tokens the cache holds for one
            request.
        decode_input_tokens: Verify width per decode step.
        max_kv_page_num: Optional Prefill batch page budget; 0 is unbounded.
        prefix_granularity: Tokens represented by one budgeted KV page.

    Returns:
        ``(max_model_len, max_req_input_len)``.

    Raises:
        RuntimeError: The cache cannot hold one request with its first
            decode window.
        ValueError: The configured Prefill KV capacity does not exceed the
            maximum prompt length. The prompt limit is never reduced to fit it.
    """
    max_model_len = min(context_len, max_single_request_tokens)
    if use_draft_position_hash:
        limit = _draft_pos_hash_limit()
        if max_model_len >= limit:
            raise ValueError(
                "max_model_len must be < DRAFT_POS_HASH_MUL "
                f"({limit}) when position-keyed draft RNG is enabled"
            )
    # Every role reserves the first decode/verify window behind the prompt:
    # a decoding role to verify into it, the prefill role to draft into it.
    input_reserve = max(decode_input_tokens, 1)
    max_req_input_len = max_model_len - input_reserve
    if max_req_input_len < 1:
        raise RuntimeError(
            "The cache cannot admit one request with the configured "
            f"decode reserve: max_single_request_tokens="
            f"{max_single_request_tokens}, reserve={input_reserve}"
        )
    if max_kv_page_num > 0:
        kv_capacity_tokens = max_kv_page_num * prefix_granularity
        if kv_capacity_tokens <= max_req_input_len:
            raise ValueError(
                "--chunk-prefill-kv-size must provide a page-aligned capacity "
                f"greater than max_req_input_len={max_req_input_len}; "
                f"max_kv_page_num={max_kv_page_num} with "
                f"prefix_granularity={prefix_granularity} provides "
                f"{kv_capacity_tokens} tokens"
            )
    logger.info(
        f"Single-request token limit: cache={max_single_request_tokens!s} "
        f"model={context_len!s} effective={max_model_len!s} "
        f"max_input={max_req_input_len!s}",
    )
    return max_model_len, max_req_input_len


def scheduler_config_from_args(
    server_args,
    specs,
    *,
    storage_config: StorageConfig | None,
    num_disk_pages: int,
    disk_config: DiskConfig | None,
    max_scheduled_tokens: int,
    max_batch_size: int,
    max_resident_requests: int,
    decode_input_tokens: int,
    overlap_schedule_depth: int,
    enable_kv_cache_events: bool,
    prefix_replay_tokens: int,
    peer_config: PeerConfig | None,
    shared_l2_config: SharedL2Config | None,
):
    """Build scheduler config from Device facts and separate Host-storage limits.

    Args:
        server_args: The resolved server arguments.
        specs: The ``DeviceSpecs`` of the built device side: the cache
            geometry, the cache groups and the Host tiers' page counts.
        storage_config: Shared storage scheduling limits, or None
            when no storage backend is configured.
        num_disk_pages: The Disk tier's LCM blocks including the null page,
            0 without the tier.
        disk_config: The Disk tier's limits (``cache/disk.py``), or None
            without the tier.
        max_scheduled_tokens: Per-step prefill token budget.
        max_batch_size: Rank-local batch slots.
        max_resident_requests: Rank-local resident request slots.
        decode_input_tokens: Verify width per decode step.
        overlap_schedule_depth: Dispatched-but-uncommitted plans allowed.
        enable_kv_cache_events: Whether KV cache events are published.
        prefix_replay_tokens: DSpark prefix replay tokens, 0 without.
        peer_config: Peer prefix sharing's limits (``cache/peer.py``), or
            None without peer sharing.
        shared_l2_config: With a shared L2 pool as the Host tier, the
            scheduler's ``SharedL2Config``; None without a pool.
    """
    # Both explicit batching policy and allocated device workspace constrain the
    # same summed-page budget. Decode capacity remains the cache arena's limit.
    prefill_limits = [
        limit
        for limit in (
            server_args.chunk_prefill_kv_size,
            specs.cache_storage.get("prefill_kv_capacity", 0),
        )
        if limit
    ]
    prefill_kv_rows = min(prefill_limits) if prefill_limits else 0
    geometry = specs.cache_geometry
    has_l3 = server_args.kvstore_storage_backend is not None
    store_hold_max_plans, store_hold_max_blocks = server_args.store_hold_caps()
    config = make_config(
        num_device_pages=geometry.num_device_pages,
        max_scheduled_tokens=max_scheduled_tokens,
        max_kv_page_num=(
            (prefill_kv_rows + geometry.prefix_granularity - 1)
            // geometry.prefix_granularity
        ),
        max_batch_size=max_batch_size,
        max_resident_requests=max_resident_requests,
        prefix_granularity=geometry.prefix_granularity,
        num_host_pages=specs.num_host_pages,
        # A shared L2 pool is the Host L2: the scheduler keeps its proxy tier.
        disable_l2_cache=not server_args.has_host_tier,
        enable_l3_storage=has_l3,
        role=server_args.disaggregation_mode,
        num_snapshot_pages=specs.num_snapshot_pages,
        host_group_packing=specs.host_group_packing,
        max_retracted_requests=specs.max_retracted_requests,
        storage_config=storage_config,
        num_disk_pages=num_disk_pages,
        disk_config=disk_config,
        host_write_policy=server_args.kvstore_write_policy,
        host_store_hold_max_plans=store_hold_max_plans,
        host_store_hold_max_blocks=store_hold_max_blocks,
        decode_allocation_policy=server_args.disaggregation_decode_allocation_policy,
        debug_force_retraction_interval=server_args.debug_force_retraction_interval,
        debug_force_retraction_max_per_request=server_args.debug_force_retraction_max_per_request,
        enable_kv_cache_events=enable_kv_cache_events,
        decode_input_tokens=decode_input_tokens,
        overlap_schedule_depth=overlap_schedule_depth,
        disable_prefix_cache=not server_args.enable_prefix_caching,
        prefix_replay_tokens=prefix_replay_tokens,
        cache_groups=specs.cache_groups,
        enable_mixed_prefill_decode=server_args.enable_mixed_batch,
        prefill_decode_interval=server_args.prefill_decode_interval,
        prefill_decode_min_interval=server_args.prefill_decode_min_interval,
        max_consecutive_prefill_rounds=server_args.max_consecutive_prefill_rounds,
        prefill_interval_min_decoding=server_args.prefill_interval_min_decoding,
        enable_short_prefill_first=server_args.enable_short_prefill_first,
        prefill_scheduling_policy=server_args.prefill_scheduling_policy,
        state_checkpoint_in_forward=server_args.writes_state_checkpoints_in_forward,
        demote_superseded_state_checkpoints=server_args.checkpoint_config.retention.demote_superseded,
        drop_short_prompt_end_checkpoints=server_args.checkpoint_config.publication.drop_short_prompt_end,
        prefix_cache_evict_policy=server_args.prefix_cache_evict_policy,
        kv_cache_proactive_eviction_watermark=server_args.kv_cache_proactive_eviction_watermark,
        kv_cache_proactive_eviction_fraction=server_args.kv_cache_proactive_eviction_fraction,
        evict_host_tail_checkpoints_first=server_args.kvstore_evict_tail_checkpoints_first,
        prefix_cache_gds_prefill_cost=server_args.prefix_cache_gds_prefill_cost,
        prefix_cache_gds_disk_block_costs=(
            [
                server_args.prefix_cache_gds_disk_read_cost[0]
                + server_args.prefix_cache_gds_disk_read_cost[1] * size
                for size in specs.host_cache_block_bytes
            ]
            if server_args.prefix_cache_gds_disk_read_cost is not None
            else ()
        ),
        checkpoint_retention_requests=server_args.checkpoint_retention_requests,
        checkpoint_retention_leaf_distance=server_args.checkpoint_retention_leaf_distance,
        prefill_chunk_yield_tokens=server_args.scheduler_prefill_chunk_yield_tokens,
        prefill_chunk_yield_max_rounds=(
            None
            if server_args.disaggregation_mode == "decode"
            else server_args.prefill_chunk_yield_max_rounds
        ),
        shared_l2_config=shared_l2_config,
    )
    config.peer_config = peer_config
    if server_args.short_prefill_aging == "wait-rounds":
        config.short_prefill_aging = SchedulerConfig.ShortPrefillAging.WaitRounds
    elif server_args.short_prefill_aging == "wait-time":
        config.short_prefill_aging = SchedulerConfig.ShortPrefillAging.WaitTime
        config.short_prefill_wait_seconds = server_args.short_prefill_wait_seconds
    elif server_args.short_prefill_aging == "none":
        config.short_prefill_aging = SchedulerConfig.ShortPrefillAging.Disabled
    return config
