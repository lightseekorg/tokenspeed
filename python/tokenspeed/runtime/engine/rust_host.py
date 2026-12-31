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

"""The Python half of the Rust engine host (RFC 0002).

``ts-host`` (``tokenspeed-engine/crates/ts-host``) starts one rank by
exec'ing the launcher's interpreter into ``tokenspeed_engine.host``. That
process's main thread enters the host extension and becomes the control
thread, which schedules, admits requests and emits outputs in Rust; its
forward thread runs the data plane. This module is everything that
interpreter runs, plus the launcher's side:

* ``start_rust_host`` starts the binary for one rank; every launch path
  starts its ranks through it.
* ``bootstrap`` builds the rank inside the host: the model config,
  distributed init, ``build_device_side`` and the scheduler. The Rust side
  takes the scheduler and ``HostConfig``.
* ``HostDataPlane`` is what the host runs the data plane through. Its
  forward thread runs each operation the control thread queued (a plan
  becomes the ``PlannedForward`` that ``DeviceHandle`` launches); its control
  thread runs the completion queries itself (a launched forward's landed
  results as metadata and CPU logprob buffers, the cache ops' acknowledgments).
  The L3 tier runs in the host (``ts-l3``), from the ``L3Settings`` bootstrap resolves.

The host covers TP, attention-DP and pipeline ranks and both PD roles (its
own Rust transfer peer, started from ``pd/host_peer.py``'s settings);
``rust_host_refusals`` and the checks in ``bootstrap`` refuse what it does not
serve instead of serving it partially. An EPD encode rank runs the host's
encode mode, whose Python half is ``epd/encode_host.py``.
"""

from __future__ import annotations

import faulthandler
import functools
import os
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
from typing import Any

import msgspec
import torch
import torch.distributed as dist
from tokenspeed_engine.scheduler import (
    AttnKind,
    CacheGroupConfig,
    Scheduler,
    SharedL2Config,
)
from tokenspeed_kernel.compile_monitor import compile_stats
from tokenspeed_kernel.ops.tuning import is_warming_up, kernel_warmup

from tokenspeed.runtime.cache.disk import (
    DiskSettings,
    DiskTierTuning,
    disk_scheduler_config,
    disk_settings,
)
from tokenspeed.runtime.cache.host_storage import host_block_capacity
from tokenspeed.runtime.cache.l3.config import L3Settings
from tokenspeed.runtime.cache.l3.factory import l3_settings
from tokenspeed.runtime.cache.peer import (
    PUSH_TIMEOUT_S,
    QUARANTINE_S,
    RECORD_LIFETIME_S,
    PeerSharingSettings,
    peer_endpoint_name,
    peer_incarnation,
    peer_scheduler_config,
)
from tokenspeed.runtime.cache.transfer.ops import SnapshotOp
from tokenspeed.runtime.configs.model_profile import resolve_history_seed_lookback
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.nccl_suspend import nccl_suspend_supported
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.engine import memory_protocol, zmq_wire
from tokenspeed.runtime.engine.bootstrap_pipe import send_bootstrap
from tokenspeed.runtime.engine.gc_hooks import (
    FULL_COLLECTION_INTERVAL,
    GcHooks,
    freeze_startup_heap,
)
from tokenspeed.runtime.engine.logprobs import LogprobServability
from tokenspeed.runtime.engine.memory_occupation import memory_regions
from tokenspeed.runtime.engine.profiler import Profiler
from tokenspeed.runtime.engine.rank_setup import (
    configured_archive,
    init_distributed,
    initialize_archive,
    load_model_config,
    maybe_warm_cupti_for_graph_capture,
    rank_process_title,
    request_length_limits,
    resolve_chunked_prefill_size,
    scheduler_config_from_args,
    uses_draft_position_hash,
)
from tokenspeed.runtime.engine.result_buffers import (
    completed_result,
    unpack_draft_probs,
)
from tokenspeed.runtime.engine.scheduler_utils import (
    cache_event_to_payload,
    cache_ops_from_plan,
    engram_context_len,
    resolve_dspark_prefix_replay_tokens,
    resolve_in_flight_depth,
    should_use_overlap_schedule,
)
from tokenspeed.runtime.epd.encode_host import EncodeBootstrap
from tokenspeed.runtime.epd.prefill_receive import (
    assert_embeddings_received,
    build_epd_receive,
)
from tokenspeed.runtime.epd.recv_pool import use_http_rvq
from tokenspeed.runtime.execution.device import (
    arm_data_plane_sync_debug,
    build_device_side,
    maybe_control_plane_guard,
    memory_resume_stage,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.types import (
    DpForwardMetadata,
    InputLogprobPlan,
    ModelExecutionResult,
    NGramInputs,
    PlannedForward,
    RequestHistorySeeds,
    StopCriteria,
)
from tokenspeed.runtime.grammar.capturable_grammar import (
    GrammarStepInputs,
    resolve_grammar_completion,
)
from tokenspeed.runtime.grammar.host_grammar import HostGrammar, HostGrammarEntries
from tokenspeed.runtime.grammar.inkling2_json import JsonFraming, inkling2_json_framing
from tokenspeed.runtime.grammar.reasoning_structural_tag import (
    ReasoningGrammar,
    reasoning_grammar,
)
from tokenspeed.runtime.metrics.collector import DecodeGraphMetrics
from tokenspeed.runtime.metrics.config import metrics_enabled, raw_metrics_enabled
from tokenspeed.runtime.metrics.events import MetricEvent, MetricEventSink
from tokenspeed.runtime.metrics.multiprocess import mark_process_dead
from tokenspeed.runtime.metrics.service import metrics_service
from tokenspeed.runtime.moe.expert_rebalance import ExpertRebalanceSpecs, SlotMoves
from tokenspeed.runtime.multimodal.inputs import (
    MultimodalInputs,
    multimodal_context_for_forward,
)
from tokenspeed.runtime.multimodal.shm_transport import prepare_shm_features
from tokenspeed.runtime.pd.host_peer import (
    build_host_peer,
    enable_mooncake_ipv6_for_host,
    kv_bootstrap_address,
    mooncake_library,
    mooncake_protocol,
)
from tokenspeed.runtime.pd.kv_events import KVEventsConfig
from tokenspeed.runtime.plugins.registry import (
    TraceProvider,
    create_host_l2_allocator,
    get_trace_provider,
)
from tokenspeed.runtime.sampling.registry import get_sampling_backend_class
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils import (
    configure_logger,
    get_colorful_logger,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.hf_transformers_utils import (
    get_tokenizer_dir,
    resolve_architecture,
)
from tokenspeed.runtime.utils.host_sync import allow_host_sync
from tokenspeed.runtime.utils.jit_compile_check import (
    install_jit_compile_check,
    mark_jit_compile_serving,
)
from tokenspeed.runtime.utils.launcher import THP_SYSFS_ROOT, pmd_thp_policy
from tokenspeed.runtime.utils.network import (
    get_ip,
    get_local_ip_by_remote,
    join_host_port,
    wildcard_host_for,
)
from tokenspeed.runtime.utils.process import set_parent_death_signal
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs
from tokenspeed.runtime.utils.smg_tokenizer import SmgTokenizer
from tokenspeed.runtime.utils.startup_timing import startup_phase
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = get_colorful_logger(__name__)


def resolve_stop_token_ids(
    sampling_params: SamplingParams, eos_token_ids, tokenizer
) -> frozenset[int]:
    """The tokens that end a request: its own ``stop_token_ids``, the
    model's EOS ids and the tokenizer's EOS and additional stop ids; none
    under ``ignore_eos``.

    The host hands them to the Rust control plane as the model's EOS ids,
    which its finish check and the device's verify cut (``StopCriteria``)
    both read, so the two always end a request on the same token.
    """
    if sampling_params.ignore_eos:
        return frozenset()
    ids = set(sampling_params.stop_token_ids or ())
    ids.update(eos_token_ids or ())
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        ids.add(eos_id)
    ids.update(getattr(tokenizer, "additional_stop_token_ids", None) or ())
    return frozenset(int(token_id) for token_id in ids)


# ----------------------------------------------------------------------
# The launcher's side
# ----------------------------------------------------------------------


def host_binary() -> str:
    """The ``ts-host`` executable a rank runs: ``TOKENSPEED_HOST_BINARY``, or
    the one installed with the tokenspeed-engine wheel."""
    override = envs.TOKENSPEED_HOST_BINARY.get()
    if override is not None:
        return override
    import tokenspeed_engine

    return str(tokenspeed_engine.host_binary())


def _publishing_kv_events_config(config_cli: str | None) -> KVEventsConfig | None:
    """Parse ``--kv-events-config`` and return it when a publishing backend is active.

    Raises:
        ValueError: if an enabled config requests a publisher outside
            ``(None, "null", "zmq")`` (``rust_host_refusals`` also rejects
            unknown publishers before launch).
    """
    if not config_cli:
        return None
    kv_events_config = KVEventsConfig.from_cli(config_cli)
    if not kv_events_config.enable_kv_cache_events:
        return None
    if kv_events_config.publisher == "null":
        return None
    if kv_events_config.publisher not in (None, "zmq"):
        raise ValueError(
            f"Unsupported KV event publisher: {kv_events_config.publisher!r}"
        )
    return kv_events_config


def resolve_rank_kv_events(
    config_cli: str | None,
    *,
    attn_tp_rank: int,
    has_pp: bool,
    pp_rank: int,
) -> tuple[bool, KVEventsConfig | None]:
    """Resolve whether this rank records and publishes KV cache events.

    Only each replica's leader (attention-TP rank 0 on the first pipeline
    stage) publishes KV cache events, and only when the configured publisher
    emits them (``None`` or ``"zmq"``). Non-leader TP/PP ranks mirror the
    same scheduler without recording or draining KV events, and ``"null"``
    disables both publishing and scheduler-side recording.
    """
    kv_events_config = _publishing_kv_events_config(config_cli)
    if kv_events_config is None:
        return False, None
    if attn_tp_rank != 0 or (has_pp and pp_rank != 0):
        return False, None
    return True, kv_events_config


def validate_kv_events_cache_groups(
    config_cli: str | None,
    cache_groups: Sequence[CacheGroupConfig],
) -> None:
    """Reject unsupported cache layouts symmetrically on every rank.

    Non-leader ranks disable ``enable_kv_cache_events``, so they would skip
    ``SchedulerConfig::Validate``'s Full-group check and enter
    ``collective_addresses()`` while the leader throws. Validating here
    ensures every rank fails fast with the same error before any collective.
    """
    if _publishing_kv_events_config(config_cli) is None or not cache_groups:
        return
    if not any(group.attn_kind == AttnKind.Full for group in cache_groups):
        raise ValueError(
            "Scheduler: KV cache events require a continuous Full/history cache group; "
            "State-only, SWA-only, and State + SWA layouts are unsupported. "
            "Disable enable_kv_cache_events to use these layouts without KV event routing."
        )


def rust_host_refusals(server_args: ServerArgs) -> list[str]:
    """What in ``server_args`` the Rust host cannot serve yet, empty when
    it can serve all of it."""
    refusals = []
    # An EPD encode server starts its ranks itself (``_start_encode_ranks``):
    # they run no scheduler.
    if server_args.disaggregation_mode not in ("null", "prefill", "decode"):
        refusals.append(f"--disaggregation-mode {server_args.disaggregation_mode}")
    if server_args.kv_events_config:
        kv_events_config = KVEventsConfig.from_cli(server_args.kv_events_config)
        if (
            kv_events_config.enable_kv_cache_events
            and kv_events_config.publisher not in (None, "null", "zmq")
        ):
            refusals.append(f"the KV event publisher {kv_events_config.publisher!r}")
    return refusals


class HostProcess:
    """A running host, with the ``multiprocessing.Process`` surface the
    headless launcher supervises its ranks through."""

    def __init__(
        self,
        popen: subprocess.Popen,
        sentinel: int,
        *,
        prometheus_dir: str | None = None,
    ) -> None:
        self._popen = popen
        self._prometheus_dir = prometheus_dir
        self._metrics_cleaned = False
        #: Readable once the process exits, which is what
        #: ``multiprocessing.connection.wait`` needs of a sentinel: the read
        #: end of a pipe whose only write end the process holds.
        self.sentinel = sentinel
        self._close_sentinel = weakref.finalize(self, os.close, sentinel)

    @property
    def pid(self) -> int:
        return self._popen.pid

    @property
    def exitcode(self) -> int | None:
        # Negative for a signal, as ``multiprocessing`` reports it.
        code = self._popen.poll()
        if code is not None:
            self._cleanup_metrics()
        return code

    def _cleanup_metrics(self) -> None:
        if self._metrics_cleaned or self._prometheus_dir is None:
            return
        try:
            mark_process_dead(self.pid, path=self._prometheus_dir)
        except OSError as error:
            # Metric cleanup must not interrupt cleanup of the other ranks.
            # Leave the latch unset so the next join/poll can retry.
            logger.warning(f"Failed to clean exited host {self.pid} metrics: {error}")
        else:
            self._metrics_cleaned = True

    def is_alive(self) -> bool:
        # Called by the launcher's signal handler: no metric I/O here.
        return self._popen.poll() is None

    def join(self, timeout: float | None = None) -> None:
        try:
            self._popen.wait(timeout)
        except subprocess.TimeoutExpired:
            pass
        else:
            self._cleanup_metrics()

    def terminate(self) -> None:
        if self.is_alive():
            self._popen.terminate()

    def kill(self) -> None:
        if self.is_alive():
            self._popen.kill()


_THP_ROOT = THP_SYSFS_ROOT


def _large_thp_enabled() -> bool:
    """Whether Linux allows anonymous PMD-sized THP of at least 512 MiB."""
    try:
        pmd_bytes, policy = pmd_thp_policy(_THP_ROOT)
    except (OSError, ValueError):
        # Leave the allocator alone when sysfs is unavailable or unrecognized.
        return False
    return pmd_bytes >= (512 << 20) and policy in ("always", "madvise")


def start_rust_host(
    binary: str,
    server_args: ServerArgs,
    port_args: PortArgs,
    start_context: AbstractContextManager,
    metrics_relay_endpoint: str | None,
    parent_death_signal: bool,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> tuple[HostProcess, Connection]:
    """Start ``binary`` for the rank ``server_args.mapping.rank`` names; the
    caller has checked ``rust_host_refusals``.

    The host reads its arguments from, and reports readiness on, one end of
    a socket pair; the returned end raises ``EOFError`` if the host dies
    first. Its command line starts with the rank's process title
    (``rank_process_title``; ``tokenspeed::encode_tp{rank}`` for an EPD
    encode rank), which ``ps`` and stale-process cleanup match.

    Args:
        binary: The ``ts-host`` executable.
        server_args: The rank's server arguments.
        port_args: The engine's ports.
        start_context: Entered before capturing the child environment and
            starting the process, including allocator preload configuration.
        metrics_relay_endpoint: The node's metrics relay
            (``metrics/relay.py``), which runs the output plugins; None
            when no plugin is selected.
        parent_death_signal: Kill the host with SIGKILL when this process
            dies, even when it is SIGKILLed (Linux only; see
            ``utils.process.set_parent_death_signal``). For a node that is
            the only owner of its ranks.

        stop_requested: Optional launcher shutdown latch, checked while the
            child reads bootstrap arguments. A cancellation kills the partial rank.

    Returns:
        The process and the launcher's end of the pipe.
    """
    timeout_s = server_args.bootstrap_send_timeout_seconds
    if not 0 < timeout_s < float("inf"):
        raise ValueError("--bootstrap-send-timeout-seconds must be finite and positive")
    # Serialization failures must not leave a child waiting for arguments.
    payload = ForkingPickler.dumps((server_args, port_args, metrics_relay_endpoint))
    parent, child = Pipe(duplex=True)
    try:
        sentinel, held_until_exit = os.pipe()
    except BaseException:
        parent.close()
        child.close()
        raise
    preexec_fn = None
    if parent_death_signal:
        preexec_fn = functools.partial(set_parent_death_signal, os.getpid())
    popen = None
    try:
        with start_context:
            # Capture launch-context environment changes (notably allocator LD_PRELOAD).
            # Set each native writer's fallback before the host initializes logging.
            level = server_args.log_level.lower()
            host_env = os.environ.copy()
            # Set the default before PyTorch and the Rust host load mimalloc.
            if (
                not any(k.upper() == "MIMALLOC_ALLOW_THP" for k in host_env)
                and _large_thp_enabled()
            ):
                host_env["MIMALLOC_ALLOW_THP"] = "0"
            if host_env.get("LD_PRELOAD"):
                # Nested allocator contexts can repeat an inherited hook. Preserve
                # library order without changing the parent's environment.
                host_env["LD_PRELOAD"] = ":".join(
                    dict.fromkeys(filter(None, host_env["LD_PRELOAD"].split(":")))
                )
            host_env.setdefault(
                "TS_HOST_LOG",
                {
                    "warning": "warn",
                    "critical": "error",
                    "fatal": "error",
                    "notset": "trace",
                }.get(level, level),
            )
            host_env.setdefault(
                "SPDLOG_LEVEL",
                {
                    "warn": "warning",
                    "fatal": "critical",
                    "notset": "trace",
                }.get(level, level),
            )
            # The native host needs the device before Python startup to select its exit path.
            host_env["TS_HOST_DEVICE"] = server_args.device
            popen = subprocess.Popen(
                [
                    (
                        f"tokenspeed::encode_tp{server_args.mapping.attn.tp_rank}"
                        if server_args.disaggregation_mode == "encode"
                        else rank_process_title(server_args.mapping)
                    ),
                    "--python",
                    sys.executable,
                    "--control-fd",
                    str(child.fileno()),
                    "--enable-async-logging",
                    str(server_args.enable_async_logging).lower(),
                ],
                executable=binary,
                env=host_env,
                pass_fds=[child.fileno(), held_until_exit],
                preexec_fn=preexec_fn,
            )
        # Only the host may hold the receiving end while bootstrap is sent.
        # Otherwise its early exit cannot break a send larger than the buffer.
        child.close()
        send_bootstrap(
            parent, payload, timeout_s=timeout_s, stop_requested=stop_requested
        )
        return (
            HostProcess(
                popen,
                sentinel,
                prometheus_dir=host_env.get("PROMETHEUS_MULTIPROC_DIR"),
            ),
            parent,
        )
    except BaseException:
        if popen is not None:
            popen.kill()
            try:
                popen.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.error(
                    f"Bootstrap process {popen.pid} did not exit after SIGKILL"
                )
            # This spawn failed before a HostProcess could own its cleanup.
            try:
                if directory := host_env.get("PROMETHEUS_MULTIPROC_DIR"):
                    mark_process_dead(popen.pid, path=directory)
            except OSError as error:
                logger.warning(
                    f"Failed to clean exited host {popen.pid} metrics: {error}"
                )
        parent.close()
        os.close(sentinel)
        raise
    finally:
        child.close()
        os.close(held_until_exit)


# ----------------------------------------------------------------------
# The host's side
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class GrammarSettings:
    """Grammar-constrained decoding's settings (``--grammar-backend
    xgrammar``), for the host's grammar manager.

    Attributes:
        tokenizer_info: The vocabulary as xgrammar sees it
            (``TokenizerInfo.serialize_json``).
        any_whitespace: JSON schemas allow any whitespace.
        compile_timeout_s: How long a request may wait for its grammar.
        max_retries: Timeouts a grammar is retried after.
        reasoning: How a JSON schema waits for the reasoning block of the
            ``--reasoning-parser``; None without one, or when xgrammar has
            no template for it.
        json_framing: How the vocabulary frames a JSON answer in protocol
            tokens for ``--reasoning-parser inkling2``; None for any other.
    """

    tokenizer_info: str
    any_whitespace: bool
    compile_timeout_s: float
    max_retries: int
    reasoning: ReasoningGrammar | None
    json_framing: JsonFraming | None


def grammar_tokenizer_info(
    tokenizer: SmgTokenizer, vocab_size: int, eos_token_ids
) -> str:
    """The vocabulary the grammar compiler works over, serialized: as
    xgrammar's Hugging Face integration builds it, ending a grammar on the model's
    EOS ids and the tokenizer's own and extra stop ids."""
    stop_token_ids = None
    if eos_token_ids:
        stop_token_ids = set(eos_token_ids)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            stop_token_ids.add(eos_token_id)
        stop_token_ids.update(
            getattr(tokenizer, "additional_stop_token_ids", None) or ()
        )
        stop_token_ids = sorted(stop_token_ids)
    return tokenizer.grammar_vocabulary(vocab_size, stop_token_ids).serialize_json()


@dataclass(frozen=True)
class EplbSettings:
    """The online expert rebalance's settings (``--enable-eplb``).

    Attributes:
        specs: The placement geometry the device side reports.
        algorithm: ``--eplb-algorithm``.
        rebalance_num_iterations: Forwards between snapshots.
        window_size: Forwards sampled for a periodic snapshot.
        layers_per_chunk: Layers moved per round.
        ep_ranks: This rank's EP group, in EP-rank order.
        draft_specs: The independently balanced draft in the same EP group, if present.
    """

    specs: ExpertRebalanceSpecs
    algorithm: str
    rebalance_num_iterations: int
    window_size: int
    layers_per_chunk: int
    ep_ranks: tuple[int, ...]
    draft_specs: ExpertRebalanceSpecs | None = None


def dp_coordination_ranks(
    mapping: Mapping, *, requires_forward_coordination: bool, shared_l3: bool
) -> tuple[int, ...] | None:
    """The ranks the control plane keeps in step each round, or None.

    Attention-DP workers whose forwards span workers gather per-round DP
    metadata and run idle forwards for peers with work; workers that share a
    Mooncake namespace agree their flushes. Workers that only share immutable
    expert weights do neither: they keep their DP rank for routing and advance
    independently.
    """
    if not mapping.has_attn_dp:
        return None
    if not (requires_forward_coordination or shared_l3):
        return None
    return tuple(mapping.world_group)


@dataclass(frozen=True)
class HostConfig:
    """What the host's control plane is configured from.

    Attributes:
        handshake_address: The frontend's handshake endpoint.
        engine_index: The engine identity this rank registers as.
        ready_response: The msgpack-encoded ``WireEngineCoreReadyResponse``.
        in_flight_depth: Dispatched forwards that may await commit.
        vocab_size: Token ids in the vocabulary.
        eos_token_ids: The model's EOS ids.
        top_k_exclusive_max: The selected sampler's admission bound; None
            when the backend normalizes every positive finite top_k.
        max_model_len: The longest request, prompt and output.
        max_req_input_len: The longest prompt.
        logprob_servability: Which logprobs the engine returns; its
            ingress refuses the others.
        stream_interval: The server's streaming interval.
        spec_num_tokens: The verify width with speculative decoding, else
            None.
        require_remote_draft_probs: Whether this PD rank transfers dense
            proposal probabilities for first verify.
        ngram_context_len: Predecessors Engram reads per token, 0 for a
            model without Engram.
        request_token_history: The model reads each request's committed
            token history (``ModelConfig.requires_request_token_history``).
        request_token_history_lookback: Committed tokens the model reads
            behind the frontier, which bounds the history seeds; None seeds
            the whole prefix.
        physical_context_len: Tokens a request's buffers hold.
        kv_total_pages: Usable cache pages, reported with the load.
        startup_requests: ``--enable-startup-requests``: the engine serves
            requests of its own before it registers, sized from
            ``max_batch_size``, ``chunked_prefill_size``, the cache and the
            context limits (``EventLoop::warm_up``).
        max_batch_size: The most requests a forward runs.
        chunked_prefill_size: The most prompt tokens a forward runs.
        prefix_granularity: Tokens per cache page.
        rank: This rank.
        replica_ranks: The ranks that mirror this rank's scheduler: its
            attention-TP group, across every pipeline stage. The first owns
            the frontend.
        pp_ranks: With pipeline parallelism, this rank's pipeline, in stage
            order; the last stage samples. None without.
        dp_ranks: The ranks whose rounds the control plane keeps in step:
            with attention DP, every rank, when forwards span workers or a
            shared L3 namespace needs agreed flushes (``dp_coordination_ranks``).
            None without.
        collective_bind_host: Where the rank listens for the other ranks'
            collective connections.
        multimodal: The model runs its vision tower: requests may carry
            multimodal inputs.
        memory_saver: ``--enable-memory-saver``: memory can be released.
        memory_regions: The regions this engine can release.
        backup_device_kv: The device preserves prefix pages across KV sleep.
        release_host_cache_on_sleep: Clear local L2 before weight sleep.
        release_snapshot_on_sleep: Check for live snapshots before weight sleep.
        allow_reload_forward: ``--allow-reload-forward``: the reload_forward control call is served.
        metrics_prometheus_dir: ``PROMETHEUS_MULTIPROC_DIR``, where the host
            writes its Prometheus series, when the Prometheus reporter is
            on; else None.
        metrics_relay_endpoint: The node's metrics relay, when an output
            plugin is selected; else None.
        engine_metrics: This rank reports the scheduler loop's metrics
            (the ``EngineMetrics`` set): the attention-TP group's first rank,
            with ``--enable-metrics``.
        transfer_metrics: This rank reports PD transfer metrics (the
            ``KVTransferMetrics`` set): every rank, with ``--enable-metrics``.
        metrics_model_name: The ``model_name`` label.
        metrics_app_key: The ``app_key`` label.
        dp_rank: This rank's attention-DP rank, the ``dp_rank`` label.
        batch_log: This rank writes the batch lines (``BatchLogger``): the
            attention-TP group's first rank, on the first pipeline stage.
        decode_log_interval: Decode rounds between two decode lines.
        spec_num_steps: Draft steps per verify, 0 without speculation.
        cache_state_group_ids: The state-family cache groups.
        log_spec_accept_lengths: ``TOKENSPEED_LOG_SPEC_ACCEPT_LENGTHS``.
        log_request_stats: Include detailed request statistics in the finish
            event when ``--enable-log-request-stats`` is set.
        kv_events: This rank's scheduler records and drains KV cache events:
            the attention-TP group's first rank on the first pipeline stage
            when ``--kv-events-config`` enables a publishing backend (``None``
            or ``"zmq"``); False on non-leader TP/PP ranks and with ``"null"``.
        kv_events_publisher: Where this rank publishes them (the ZMQ
            publisher's fields), on the replica leader when ``kv_events`` is
            True; else None.
        otlp_traces_endpoint: ``--otlp-traces-endpoint``, the OTLP/HTTP
            receiver finished requests trace to.
        trace_provider: Optional registered provider of custom span context.
        trace_sample_ratio: ``--trace-sample-ratio``, the share of requests
            it keeps.
        l3: With the L3 storage tier, what the host starts its executor
            from; else None.
        l3_metrics: This rank reports the L3 tier's metrics: with the tier
            and ``--enable-metrics``.
        disk: With the local Disk tier, what the host starts its executor
            from; else None.
        disk_metrics: This rank reports the Disk tier's metrics: with the
            tier and ``--enable-metrics``.
        attn_tp_rank: This rank's attention-TP rank. Rank zero emits request
            lifecycle logs and sampled request traces for the group.
        engine_role: ``--disaggregation-mode``, an L3 metrics label.
        eplb: With ``--enable-eplb``, the rebalance's settings; else None.
        epd_receive_enabled: An EPD prefill node: requests whose images an encode
            node embeds wait for the embeddings before they are scheduled;
            its first stage receives them (``HostBootstrap.epd_receive``).
        reasoning: The reasoning parser's structural tags and token markers;
            used for grammar deferral and reasoning usage, also when grammar
            constraints are off. None without a supported parser.
        grammar: Grammar-constrained decoding's settings; None with
            ``--grammar-backend none``.
        eager_grammar: The forward fills grammar bitmasks from the
            matchers' committed state (``DeviceSpecs.uses_eager_grammar``).
        prefill_delay: The fused engine's prefill-delay gate,
            (attempt, any) intervals in rounds and whether a window is one
            prefill round; None plans prefill every round
            (``ServerArgs.prefill_delay``).
    """

    handshake_address: str
    engine_index: int
    ready_response: bytes
    in_flight_depth: int
    vocab_size: int
    eos_token_ids: tuple[int, ...]
    top_k_exclusive_max: int | None
    max_model_len: int
    max_req_input_len: int
    logprob_servability: LogprobServability
    stream_interval: int
    spec_num_tokens: int | None
    require_remote_draft_probs: bool
    ngram_context_len: int
    request_token_history: bool
    request_token_history_lookback: int | None
    physical_context_len: int
    kv_total_pages: int
    kv_token_capacity: int
    startup_requests: bool
    max_batch_size: int
    chunked_prefill_size: int
    prefix_granularity: int
    rank: int
    replica_ranks: tuple[int, ...]
    pp_ranks: tuple[int, ...] | None
    dp_ranks: tuple[int, ...] | None
    collective_bind_host: str
    cpu_collective_timeout_seconds: float | None
    multimodal: bool
    memory_saver: bool
    memory_regions: tuple[str, ...]
    backup_device_kv: bool
    release_host_cache_on_sleep: bool
    release_snapshot_on_sleep: bool
    allow_reload_forward: bool
    metrics_prometheus_dir: str | None
    metrics_relay_endpoint: str | None
    engine_metrics: bool
    transfer_metrics: bool
    metrics_model_name: str
    metrics_app_key: str
    dp_rank: int
    batch_log: bool
    decode_log_interval: int
    spec_num_steps: int
    cache_state_group_ids: tuple[str, ...]
    log_spec_accept_lengths: bool
    log_request_stats: bool
    kv_events: bool
    kv_events_publisher: KVEventsConfig | None
    otlp_traces_endpoint: str | None
    trace_sample_ratio: float
    trace_provider: TraceProvider | None
    l3: L3Settings | None
    l3_metrics: bool
    disk: DiskSettings | None
    disk_metrics: bool
    attn_tp_rank: int
    engine_role: str
    eplb: EplbSettings | None
    epd_receive_enabled: bool
    epd_admission_max_waiting: int | None
    epd_admission_timeout_s: float
    reasoning: ReasoningGrammar | None
    grammar: GrammarSettings | None
    eager_grammar: bool
    # The fused engine's prefill-delay gate, (attempt, any) intervals in
    # rounds and single_round; None plans prefill every round. See
    # ``ServerArgs.prefill_delay``.
    prefill_delay: tuple[int, int, bool] | None
    prefill_execution_time_new_tokens_buckets: tuple[int, ...] = ()


def host_in_flight_depth(server_args: ServerArgs) -> int:
    """``HostConfig.in_flight_depth`` of a rank launched with
    ``server_args`` (``resolve_in_flight_depth``)."""
    return resolve_in_flight_depth(
        disable_overlap_schedule=server_args.disable_overlap_schedule,
        disaggregation_mode=server_args.disaggregation_mode,
        pp_size=server_args.mapping.pp_size,
    )


_SAMPLING_PARAMS = msgspec.msgpack.Decoder(SamplingParams)

# The Host pools a native executor (L3, Disk) addresses, kept for the process.
_ADDRESSED_HOST_POOLS: list = []


@dataclass
class _AdmittedRequest:
    """A request as the data plane holds it from admission to release."""

    admission_id: int
    sampling_params: SamplingParams
    stop_criteria: StopCriteria
    # Read by ``multimodal_context_for_forward``; None for a text request.
    multimodal_inputs: MultimodalInputs | None
    # Its grammar's matcher in the host, once compiled; None without one.
    grammar: HostGrammar | None = None
    # The slot whose last decode could have left replay. Retraction ends
    # that ownership even though the request's admission stays alive.
    replay_slot: int | None = None


@dataclass(frozen=True)
class _Dispatched:
    """A launched forward as the host holds it until its commit."""

    results: ModelExecutionResult
    forward_mode: ForwardMode


class HostDataPlane:
    """The data plane as the host drives it.

    Two threads call in. The host's forward thread runs every operation but
    the completion queries, one at a time in the order the control thread
    queued them, so a request is admitted before any plan names it and
    released only after the last forward that does was launched. The control
    thread runs the completion queries -- ``complete`` and
    ``poll_cache_events`` -- under its dispatch guard: they read what landed
    and touch no stream.
    """

    _signal_emitter: Any = None

    def __init__(
        self,
        handle,
        profiler: Profiler,
        regions,
        report_compiles: bool,
        max_encoder_tokens: int | None,
        attn_tp_cpu_group,
        epd_publisher,
        starting: bool,
        record_cache_observations: bool = False,
        draft_layer_offset: int | None = None,
        *,
        defer_recurrent_state: bool,
        replica_memory_transitions: bool,
    ) -> None:
        self._device = handle
        self._defer_recurrent_state = defer_recurrent_state
        self._record_cache_observations = record_cache_observations
        self._draft_layer_offset = draft_layer_offset
        # The engine serves its own startup requests (``HostConfig``'s
        # ``startup_requests``) until ``finish_startup``.
        self._starting = starting
        # The control plane exports the serving-time compilations.
        self._report_compiles = report_compiles
        self._profiler = profiler
        # Tag -> MemoryRegion (``memory_occupation.memory_regions``).
        self._regions = regions
        self._replica_memory_transitions = replica_memory_transitions
        # Per request: what every forward it runs in needs, fixed at
        # admission.
        self._requests: dict[str, _AdmittedRequest] = {}
        # Caps each multimodal encoder call (the forward token bound); None
        # for a model without a vision tower.
        self._max_encoder_tokens = max_encoder_tokens
        # The ranks a request's shared-memory features are exchanged over.
        self._attn_tp_cpu_group = attn_tp_cpu_group
        # EPD, a multimodal prefill node's first stage: copies the embeddings
        # the host's receiver landed onto their items and rebuilds their row
        # shards (``EmbeddingPublisher``); None elsewhere.
        self._epd = epd_publisher
        # The host's matcher entries (``set_grammar_entries``), with grammar
        # on.
        self._grammar_entries: HostGrammarEntries | None = None
        self._gc_hooks = GcHooks(full_collection_interval=FULL_COLLECTION_INTERVAL)
        self._signal_emitter = None
        # Steady-state batch metadata cache keyed on ordered request_ids and
        # cleared whenever admissions change.
        self._cached_batch_rids: list[str] | None = None
        self._cached_batch_requests: list[_AdmittedRequest] | None = None
        self._cached_batch_admission_ids: tuple[int, ...] | None = None
        self._cached_batch_sampling_params: list[SamplingParams] | None = None
        self._cached_batch_stop_criteria: tuple[StopCriteria, ...] | None = None
        self._cached_batch_has_multimodal: bool = False

    def _clear_batch_cache(self) -> None:
        self._cached_batch_rids = None
        self._cached_batch_requests = None
        self._cached_batch_admission_ids = None
        self._cached_batch_sampling_params = None
        self._cached_batch_stop_criteria = None
        self._cached_batch_has_multimodal = False

    def supports_cache_signals(self) -> bool:
        """Keep cache polling in Python when a write has a completion callback."""
        return self._device.supports_cache_signals()

    def set_signal_poller(self, handle: Any) -> None:
        """Bind Rust's zero-GIL pinned host signal poller."""
        emitter = self._device.attach_signal_poller(handle)
        self._signal_emitter = emitter
        if emitter is not None and self._epd is not None:
            self._epd.set_signal_emitter(emitter)

    def check_device_health(self) -> None:
        """Non-blocking device error check invoked on stalled signal polls."""
        if self._signal_emitter is not None:
            self._signal_emitter.check_device_health()

    @staticmethod
    def control_thread_guard() -> AbstractContextManager:
        """What the host's control thread runs under while it serves: device
        work crosses only through the forward thread, and completion sync runs
        on the completion thread under ``enter_completion_thread``
        (``maybe_control_plane_guard``)."""
        return maybe_control_plane_guard()

    def enter_forward_thread(self) -> None:
        """Called once by the host's forward thread, before its first
        operation."""
        threading.current_thread().name = "tokenspeed::forward"
        self._device.bind_device_thread()

    def enter_completion_thread(self) -> AbstractContextManager:
        """Called once by the host's completion thread, before waiting on any
        forward's copy event. Binds this rank's device first so event syncs
        never allocate a spurious context on device 0, then enters the
        control-plane dispatch guard."""
        threading.current_thread().name = "tokenspeed::complete"
        self._device.bind_device_thread()
        guard = maybe_control_plane_guard()
        guard.__enter__()
        return guard

    def finish_startup(self) -> None:
        """End the startup requests: the forwards from here on serve."""
        self._starting = False

    def exit_forward_thread(self) -> None:
        """The forward thread's last call, once nothing more is queued:
        finish a drafter's pending round, then release the expert weights
        this rank shares with other ranks, before the caches close."""
        try:
            self._device.settle()
        finally:
            self._device.shutdown_model()

    def admit(
        self,
        requests: list[tuple[str, int, bytes, list[int], int, list | None]],
    ) -> None:
        """Register requests: ``(rid, admission id, sampling params, stop token ids, token
        limit, multimodal frames)`` each. The control plane already resolved
        the parameters (``is_normalized`` is set), so decoding them changes
        nothing. The multimodal frames are a generate request on the wire
        carrying only the request's multimodal inputs, whose features this
        side owns from here on."""
        # Every non-forward forward-thread task runs behind the pending draft
        # round; the shared-memory exchange below may block in a CPU
        # collective, which must not overlap a draft round whose own
        # collectives a peer blocked there would never launch.
        self._device.settle()
        self._clear_batch_cache()
        carriers = []
        for (
            rid,
            admission_id,
            encoded,
            stop_token_ids,
            token_limit,
            multimodal,
        ) in requests:
            carrier = (
                zmq_wire.decode_request_frames(multimodal)[0]
                if multimodal is not None
                else None
            )
            if carrier is not None:
                carriers.append(carrier)
            self._requests[rid] = _AdmittedRequest(
                admission_id=admission_id,
                sampling_params=_SAMPLING_PARAMS.decode(encoded),
                stop_criteria=StopCriteria(
                    stop_token_ids=tuple(stop_token_ids), token_limit=token_limit
                ),
                multimodal_inputs=(
                    carrier.multimodal_inputs if carrier is not None else None
                ),
            )
        if carriers:
            # Every attention-TP rank admits the same requests in the same
            # order, so the shared-memory reachability exchange pairs up.
            prepare_shm_features(carriers, self._attn_tp_cpu_group)

    def _admission_id(self, rid: str) -> int:
        return self._requests[rid].admission_id

    def _retiring_replay_slots(self, plan, cache_ops) -> list[int]:
        slots = []
        for operation in cache_ops:
            if isinstance(operation, SnapshotOp):
                request = self._requests[operation.request_id]
                if request.replay_slot is not None:
                    slots.append(operation.request_pool_index)
                    request.replay_slot = None
        for abort in plan.aborts:
            request = self._requests.get(abort.request_id)
            if request is not None and request.replay_slot is not None:
                # A retraction can publish a checkpoint before it fails.
                slots.append(request.replay_slot)
                request.replay_slot = None
        return slots

    def execute(
        self,
        plan,
        dp: (
            tuple[list[int], list[int], list[int], list[int], bool]
            | tuple[list[int], list[int], list[int], list[int], bool, bool]
            | None
        ),
        ngram: tuple[list[list[int]], list[int]] | None,
        grammar_advance: list[bool] | None,
        logprobs: (
            tuple[
                tuple[list[int], list[int], list[int], int, list[int], bytes] | None,
                int,
            ]
            | None
        ),
        history: tuple[list[int], list[int], list[list[int]]] | None,
        retirement_id: int | None = None,
    ) -> _Dispatched | None:
        """Run one round's plan; the forward to complete later, if one ran.

        Args:
            plan: The round's plan.
            dp: With attention DP, every rank's batch: tokens, requests and
                prefill rows each, ranks scoring prompts, and whether this rank
                runs an idle forward in place of its batch. The last flag says
                whether any rank has a decode override. None without attention DP.
            ngram: Engram's input windows and positions for the batch, None
                for a model without Engram.
            grammar_advance: With a grammar row in the batch, whether each
                row's sampled token advances its matcher; None without one.
            logprobs: With a batch, the logprobs it computes beyond the
                sampled tokens': the prompt rows (``InputLogprobPlan``'s
                row starts, counts, positions, top-k, per-row token id counts
                and the token ids as int32 bytes), None when no row
                needs one, and the prefill rows' sampled-token top-k.
            history: For a model that reads request token history, the
                committed prefixes the batch seeds (``RequestHistorySeeds``'
                slots, prefix lengths and tokens); None when no row needs
                one.
            retirement_id: The host's fence for snapshots and scheduler aborts.
        """
        dp_metadata = None
        idle_forward = False
        if dp is not None:
            num_tokens, batch_sizes, dp_num_extends, prompt_ranks, idle_forward = dp[:5]
            dp_metadata = DpForwardMetadata.from_ranks(
                global_num_tokens=num_tokens,
                global_batch_size=batch_sizes,
                global_num_extends=dp_num_extends,
                prompt_logprob_ranks=frozenset(prompt_ranks),
                need_idle_forward=idle_forward,
                # Older hosts lack the shared vote. Only graphs with embedded
                # refresh require it.
                has_decode_override=dp[5] if len(dp) == 6 else True,
            )
        forward_ops = plan.forward
        planned = None
        batch_size = 0
        num_extends = 0
        # The control plane commits a forward exactly when this holds.
        if not idle_forward and len(forward_ops) > 0:
            forward_op = forward_ops[0]
            # Materialize the C++ request_ids vector once per round; each
            # attribute access on a nanobind vector copies it into a new list.
            request_ids = forward_op.request_ids
            batch_size = len(request_ids)
            if batch_size > 0:
                num_extends = forward_op.num_extends()
                if request_ids == self._cached_batch_rids:
                    requests = self._cached_batch_requests
                    admission_ids = self._cached_batch_admission_ids
                    sampling_params_list = self._cached_batch_sampling_params
                    stop_criteria = self._cached_batch_stop_criteria
                    has_multimodal = self._cached_batch_has_multimodal
                else:
                    req_map = self._requests
                    requests = [req_map[rid] for rid in request_ids]
                    admission_ids = tuple(request.admission_id for request in requests)
                    sampling_params_list = [
                        request.sampling_params for request in requests
                    ]
                    stop_criteria = tuple(request.stop_criteria for request in requests)
                    has_multimodal = self._max_encoder_tokens is not None and any(
                        request.multimodal_inputs is not None for request in requests
                    )
                    self._cached_batch_rids = request_ids
                    self._cached_batch_requests = requests
                    self._cached_batch_admission_ids = admission_ids
                    self._cached_batch_sampling_params = sampling_params_list
                    self._cached_batch_stop_criteria = stop_criteria
                    self._cached_batch_has_multimodal = has_multimodal

                input_rows, sampled_top_k = logprobs
                multimodal_context = (
                    multimodal_context_for_forward(
                        forward_op, self._requests, self._max_encoder_tokens
                    )
                    if has_multimodal
                    else None
                )
                planned = PlannedForward(
                    forward_op=forward_op,
                    admission_ids=admission_ids,
                    sampling_params_list=sampling_params_list,
                    dp_metadata=dp_metadata,
                    grammar_inputs=(
                        GrammarStepInputs(
                            grammars=[request.grammar for request in requests],
                            advance_mask=grammar_advance,
                        )
                        if grammar_advance is not None
                        else None
                    ),
                    multimodal_context=multimodal_context,
                    ngram_inputs=(
                        NGramInputs(
                            tokens=tuple(tuple(window) for window in ngram[0]),
                            positions=tuple(ngram[1]),
                        )
                        if ngram is not None
                        else None
                    ),
                    request_history_seeds=(
                        RequestHistorySeeds(
                            slots=tuple(history[0]),
                            prefix_lengths=tuple(history[1]),
                            tokens=tuple(tuple(prefix) for prefix in history[2]),
                        )
                        if history is not None
                        else None
                    ),
                    input_logprob_plan=(
                        InputLogprobPlan(
                            row_starts=tuple(input_rows[0]),
                            counts=tuple(input_rows[1]),
                            position_starts=tuple(input_rows[2]),
                            top_k=input_rows[3],
                            token_id_counts=tuple(input_rows[4]),
                            token_ids=input_rows[5],
                        )
                        if input_rows is not None
                        else None
                    ),
                    sampled_top_k=sampled_top_k,
                    stop_criteria=stop_criteria,
                )
                if multimodal_context is not None:
                    # Every handshaked image this forward scatters was received
                    # at admission; one that was not is a bug, not a cue to
                    # encode.
                    if self._epd is not None:
                        multimodal_context.on_embedding_replaced = (
                            self._epd.propagate_rebuild
                        )
                    assert_embeddings_received(self._epd, multimodal_context)
        # Each op once, validated before any owner runs one: the Host copies
        # go to the device; the host's L3 executor took the storage
        # operations.
        if plan.cache:
            device_cache_ops = cache_ops_from_plan(
                plan,
                request_admission=self._admission_id,
                record_observations=self._record_cache_observations,
            ).device
        else:
            device_cache_ops = ()
        retirement_slots = (
            self._retiring_replay_slots(plan, device_cache_ops)
            if retirement_id is not None
            else ()
        )
        if self._defer_recurrent_state and planned is not None:
            if num_extends > 0:
                for request in requests[:num_extends]:
                    request.replay_slot = None
            elif any(request.replay_slot is None for request in requests):
                for request, slot in zip(
                    requests, forward_op.request_pool_indices, strict=True
                ):
                    request.replay_slot = slot
        # The engine's own startup requests let the kernels they reach
        # prepare their compile variants, as model-only warmup does.
        if self._starting or is_warming_up():
            with kernel_warmup(enabled=self._starting):
                results = self._device.execute(
                    plan,
                    planned,
                    cache_ops=device_cache_ops,
                    retirement_slots=retirement_slots,
                    retirement_id=retirement_id,
                )
                if idle_forward:
                    self._device.run_idle_forward(dp_metadata)
        else:
            results = self._device.execute(
                plan,
                planned,
                cache_ops=device_cache_ops,
                retirement_slots=retirement_slots,
                retirement_id=retirement_id,
            )
            if idle_forward:
                self._device.run_idle_forward(dp_metadata)
        self._gc_hooks.note_round(forwarded=results is not None or idle_forward)
        if results is None:
            return None
        if self._signal_emitter is not None:
            self._signal_emitter.emit_forward_done(results.copy_event)
        forward_mode = (
            ForwardMode.DECODE
            if num_extends == 0 and batch_size > 0
            else ForwardMode.from_num_extends(num_extends, batch_size)
        )
        return _Dispatched(results, forward_mode)

    def complete(self, dispatched: _Dispatched) -> tuple:
        """Wait for a forward's host copies to land (the completion thread
        ``tokenspeed::complete``: the event wait releases the interpreter lock),
        and return its sampled tokens, kept lengths, logprobs, NaN flags and, on
        the P role, each row's bootstrap payload (``next_input_ids``), as the
        commit reads them; then, when the host exports metrics, the serving-time
        kernel compilations and their seconds so far; where this side advanced
        the grammar matchers, each row's index of the token that ended its
        grammar; and, when the forward computed any, its planned prompt rows'
        logprobs, their top-k alternatives and the prefill rows' sampled-token
        alternatives (values and ids each), None for those it did not. Numeric
        output and logprob buffers retain CPU storage while Rust copies them
        into owned vectors; no per-element Python list is built."""
        results = dispatched.results
        results.sync()
        compiles = compile_stats() if self._report_compiles else None
        return completed_result(
            results,
            serving_compiles=(
                (compiles.serving_compiles, compiles.serving_seconds)
                if compiles is not None
                else None
            ),
            grammar_terminated_at=(
                resolve_grammar_completion(results)
                if results.grammar_completion is not None
                else None
            ),
        )

    def profiler_active(self) -> bool:
        """Whether the profiler needs ``note_committed`` notifications on the
        forward thread (active trace, pending ``start_step``, or pending
        stage)."""
        profiler = self._profiler
        if profiler.profile_in_progress:
            return True
        if (
            profiler.profiler_start_forward_ct is not None
            and profiler.forward_ct < profiler.profiler_start_forward_ct
        ):
            return True
        if profiler.profile_by_stage:
            prefill_pending = (
                profiler.profiler_prefill_ct is not None
                and profiler.profiler_target_prefill_ct is not None
                and profiler.profiler_prefill_ct <= profiler.profiler_target_prefill_ct
            )
            decode_pending = (
                profiler.profiler_decode_ct is not None
                and profiler.profiler_target_decode_ct is not None
                and profiler.profiler_decode_ct <= profiler.profiler_target_decode_ct
            )
            return prefill_pending or decode_pending
        return False

    def advance_profiler_steps(self, count: int) -> None:
        """Flush committed forwards whose ``note_committed`` wakeup was elided
        while profiling was inactive."""
        self._profiler.forward_ct += count

    def note_committed(self, dispatched: _Dispatched) -> None:
        """A committed forward counts toward a profile's steps. The forward
        thread runs this, after the commit's ``complete``: the profiler
        starts and stops on the thread whose launches it traces."""
        self._profiler.note_forward(dispatched.forward_mode)

    def note_committed_mode(self, num_extends: int, batch_size: int) -> None:
        """Count a committed forward whose ``_Dispatched`` handle was dropped
        on ``ts-complete`` before profiling became active."""
        self._profiler.note_forward(
            ForwardMode.from_num_extends(num_extends, batch_size)
        )

    def poll_cache_events(self) -> list[tuple[str, int]]:
        """The cache ops acknowledged since the last poll, in the order they
        landed: ``(kind, op_id)`` each, as ``cache_event_to_payload`` names
        them."""
        return [
            (payload["kind"], payload["op_id"])
            for payload in map(
                cache_event_to_payload, self._device.poll_cache_results()
            )
        ]

    def poll_cache_observations(self) -> tuple[list[dict], int]:
        """CPU observations completed by the preceding cache ACK poll.

        The Rust host adds trusted engine/rank/instance context and performs
        bounded nonblocking export. This method performs no device queries,
        serialization, I/O, or request-ID lookup.
        """
        return self._device.poll_cache_observations()

    def poll_replay_retirement(self) -> int:
        """Report the last completed replay fence to the host."""
        return self._device.poll_replay_retirement()

    def replay_retirement_enabled(self) -> bool:
        """Whether the host needs to order replay retirement work."""
        return self._defer_recurrent_state

    def release(self, rids: list[str], retirement_id: int | None = None) -> None:
        """Forget requests that ended. Their grammar matchers and
        shared-memory features go behind every forward launched before this,
        the ones that may read them."""
        self._clear_batch_cache()
        requests = [(rid, self._requests.pop(rid)) for rid in rids]
        retirement_slots = []
        if retirement_id is not None:
            retirement_slots = [
                request.replay_slot
                for _, request in requests
                if request.replay_slot is not None
            ]
        if retirement_slots or any(
            request.grammar is not None
            or (
                request.multimodal_inputs is not None
                and request.multimodal_inputs.has_pending_shm_features()
            )
            for _, request in requests
        ):
            # A release is a data-plane task: it runs behind a drafter's
            # pending round.
            self._device.settle()
        if retirement_id is not None:
            self._device.retire_replay(retirement_id, retirement_slots)
        for rid, request in requests:
            if self._epd is not None and request.multimodal_inputs is not None:
                self._epd.retire(
                    request.admission_id, self._device.record_embedding_read_fence
                )
            if request.grammar is not None:
                request.grammar.release()
            features = request.multimodal_inputs
            if features is not None and features.has_pending_shm_features():
                try:
                    features.release_shm_features()
                except Exception:
                    # Nothing waits on the release: log the leak rather than
                    # stop serving.
                    logger.exception(
                        f"releasing the shared-memory features of {rid} failed"
                    )

    def land(
        self,
        spec_candidates: tuple[int, list[int], bytes | None] | None,
        cache_slot: int | None,
    ) -> None:
        """Land the candidates and optional FP32 proposal rows before first decode."""
        if spec_candidates is not None:
            slot, ids, payload = spec_candidates
            spec_candidates = slot, ids, unpack_draft_probs(payload)
        self._device.run_remote_prefill_landing(spec_candidates, cache_slot)

    def idle_forward(
        self,
        dp: (
            tuple[list[int], list[int], list[int], list[int]]
            | tuple[list[int], list[int], list[int], list[int], bool]
        ),
    ) -> None:
        """A frozen round's idle forward: every rank's tokens, requests and
        prefill rows, plus the ranks scoring prompts."""
        num_tokens, batch_sizes, num_extends, prompt_ranks = dp[:4]
        self._device.run_idle_forward(
            DpForwardMetadata.from_ranks(
                global_num_tokens=num_tokens,
                global_batch_size=batch_sizes,
                global_num_extends=num_extends,
                prompt_logprob_ranks=frozenset(prompt_ranks),
                need_idle_forward=True,
                has_decode_override=dp[4] if len(dp) == 5 else True,
            )
        )

    def check_weight_update(self, payload: bytes) -> tuple[bool, str]:
        """Check a weight load's local prerequisites (a msgpack control
        struct) for the replica-wide admission before any rank loads."""
        ok, message = self._device.check_weight_update(
            zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_CONTROL, payload])[0]
        )
        return bool(ok), str(message)

    def update_weights(self, payload: bytes) -> tuple[bool, str]:
        """Apply one weight operation (a msgpack control struct), ordered
        behind the forwards dispatched before it."""
        ok, message = self._device.update_weights(
            zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_CONTROL, payload])[0]
        )
        return bool(ok), str(message)

    def commit_weight_update(self, success: bool) -> None:
        """Publish a weight load only after the Rust rank agreement."""
        self._device.commit_weight_update(success)

    def profile(self, payload: bytes) -> tuple[bool, str]:
        """Start or stop the profiler (a msgpack ``ProfileReq``)."""
        request = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_CONTROL, payload])[
            0
        ]
        output = self._profiler.profile(request)
        return bool(output.success), str(output.message)

    def reload_forward(self, payload: bytes) -> tuple[bool, str]:
        """Reload edited forward code and recapture the graphs (a msgpack ``ReloadForwardReqInput``); the engine drained and flushed."""
        ok, message = self._device.reload_forward(
            zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_CONTROL, payload])[0]
        )
        return bool(ok), str(message)

    def check_memory_transition(
        self, tags: list[str], release: bool
    ) -> tuple[bool, str]:
        """Check an ordered request before any rank changes its memory mappings."""
        return self._device.check_memory_transition(tags, release=release)

    def release_memory(self, tags: list[str]) -> None:
        """Free memory regions, in order; the scheduler has drained."""
        self._transition_memory(tags, release=True)

    def resume_memory(self, tags: list[str]) -> None:
        """Restore memory regions, in order."""
        with memory_resume_stage("apply_regions"):
            self._transition_memory(tags, release=False)

    def _transition_memory(self, tags: list[str], *, release: bool) -> None:
        completion = (
            self._device.complete_memory_transition()
            if self._replica_memory_transitions
            else nullcontext()
        )
        with (
            allow_host_sync(
                "memory transitions drain device work while scheduling is paused"
            ),
            completion,
        ):
            for tag in tags:
                region = self._regions[tag]
                if release:
                    region.release()
                else:
                    with memory_resume_stage(f"region.{tag}"):
                        region.resume()
            if release:
                # Return eager cache before the replica reports release complete.
                self._device.empty_cache()

    def describe_resumed_peer_cache(self, weight_version: str):
        return self._device.describe_resumed_peer_cache(weight_version)

    def finish_memory_resume(self) -> None:
        """Rebuild resources after the scheduler's all-rank wake gate."""
        with memory_resume_stage("finish_memory_resume"):
            self._device.finish_memory_resume()

    def set_grammar_entries(self, entries: list[tuple[str, int]]) -> None:
        """The host's matcher entries, before serving starts."""
        self._grammar_entries = HostGrammarEntries(dict(entries))

    def attach_grammars(self, grammars: list[tuple[str, int, list[int]]]) -> None:
        """Give requests their grammar matchers ``(rid, handle, the tokens
        that end the grammar)``, for the forwards they run in from now on."""
        for rid, handle, stop_token_ids in grammars:
            self._requests[rid].grammar = HostGrammar(
                self._grammar_entries, handle, frozenset(stop_token_ids)
            )

    def _epd_items(self, rid: str, operation: str) -> list:
        """The admitted request's multimodal items. A batch naming a request
        this plane does not hold is a bookkeeping divergence between the
        engine and the data plane, not a cue to skip: fail it with the
        request named instead of a bare lookup error."""
        request = self._requests.get(rid)
        if request is None or request.multimodal_inputs is None:
            raise RuntimeError(
                f"EPD {operation} names request {rid!r}, which this data plane "
                "does not hold with multimodal inputs"
            )
        return request.multimodal_inputs.mm_items

    def epd_reserve(self, admission: int, rows: list[int]) -> bool:
        """Reserve the full reconstructed rows before any rank advertises an address."""
        return self._epd.reserve(admission, rows)

    def epd_rollback(self, admission: int) -> None:
        self._epd.rollback(admission)

    def epd_publish(
        self,
        landed: list[tuple[str, list[tuple[int, int | None, int, int, int]]]],
        rvq_bytes: list[list[bytes | None]] | None = None,
    ) -> None:
        """EPD: copy the rows the host's receiver landed since its previous
        report out of their slots onto their requests' items ``(rid, landed
        items)``, before any forward of theirs. Runs in every round in which
        some receiving rank landed an item (with no items on the ranks that
        did not): like every data-plane task it settles the pending draft
        round first, and that settlement must stay at the same point on every
        receiving rank of the attention-TP group."""
        self._device.settle()
        groups = [(self._epd_items(rid, "publish"), items) for rid, items in landed]
        admissions = [self._admission_id(rid) for rid, _ in landed]
        if rvq_bytes is not None and any(
            payload is not None for row in rvq_bytes for payload in row
        ):
            self._epd.publish(groups, admissions=admissions, rvq_bytes=rvq_bytes)
        else:
            self._epd.publish(groups, admissions=admissions)

    def epd_rebuild(self, requests: list[tuple[str, list[int]]]) -> None:
        """EPD: rebuild each admitted request's received items ``(rid, item
        indices)`` with the other ranks' row shards, the requests in
        admission order and their items in index order, before any forward of
        theirs."""
        self._device.settle_for_epd_rebuild()
        self._epd.rebuild(
            [(self._epd_items(rid, "rebuild"), indices) for rid, indices in requests]
        )

    def epd_released(self) -> list[int]:
        """EPD: the receive slots whose rows ``epd_publish`` finished copying
        out; a completion query, on the control thread."""
        return self._epd.released()

    def set_expert_recording(self, enabled: bool) -> None:
        """Start a fresh expert-load window or stop counting for that window.

        On the forward thread, this runs after the in-flight forward and
        before the next one. Enabling clears the counters for each EPLB runner.
        """
        self._device.set_expert_recording(enabled)

    def snapshot_expert_load(
        self,
    ) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
        """Return each bank's slot counts, slot map and logical load."""
        snapshot = self._device.snapshot_expert_load(draft=False)
        counts = snapshot.physical_count.tolist()
        placement = snapshot.physical_to_logical_map.tolist()
        logical = snapshot.logical_count.tolist()
        if self._draft_layer_offset is not None:
            draft = self._device.snapshot_expert_load(draft=True)
            counts.extend(draft.physical_count.tolist())
            placement.extend(draft.physical_to_logical_map.tolist())
            logical.extend(draft.logical_count.tolist())
        return counts, placement, logical

    def apply_expert_placement(
        self,
        layer_ids: list[int],
        rows: list[list[int]],
        moves: list[tuple[list, list, list, list]],
    ) -> None:
        """Move one chunk of layers' experts: their new placement rows and
        this rank's ``(recv, send, local_copy, free_rider)`` per layer."""
        # The controller schedules one model per chunk, target layers first.
        offset = self._draft_layer_offset
        draft = offset is not None and layer_ids[0] >= offset
        if draft:
            layer_ids = [layer - offset for layer in layer_ids]
        self._device.apply_expert_placement(
            layer_ids,
            torch.tensor(rows, dtype=torch.int32),
            {
                layer_id: SlotMoves(
                    recv=tuple(map(tuple, recv)),
                    send=tuple(map(tuple, send)),
                    local_copy=tuple(map(tuple, local_copy)),
                    free_rider=tuple(map(tuple, free_rider)),
                )
                for layer_id, (recv, send, local_copy, free_rider) in zip(
                    layer_ids, moves
                )
            },
            draft=draft,
        )


# Torch's allocator counters only exist in this rank's process; the Rust host
# sees page counts, not bytes. Sample them here and report through the same
# output plugin the engine's own metrics use.
_MEMORY_METRIC_INTERVAL_SECONDS = 10.0


class MemoryMetricSampler(threading.Thread):
    """Emit allocator and driver memory gauges for one rank."""

    def __init__(
        self,
        *,
        sink: MetricEventSink,
        model_name: str,
        app_key: str,
        dp_rank: int,
        gpu_id: int,
        device: str,
    ) -> None:
        super().__init__(name="ts-memory-metrics", daemon=True)
        self._sink = sink
        self._labels = {
            "model_name": model_name,
            "app_key": app_key,
            "dp_rank": str(dp_rank),
        }
        self._gpu_id = gpu_id
        self._device = device
        self._stopping = threading.Event()

    def stop(self) -> None:
        self._stopping.set()
        self.join(timeout=1.0)

    def run(self) -> None:
        try:
            device_module = torch.get_device_module(torch.device(self._device).type)
        except Exception as exc:
            logger.warning(
                f"Cannot initialize memory metrics for {self._device}: {exc}"
            )
            return
        warned = False
        while not self._stopping.wait(_MEMORY_METRIC_INTERVAL_SECONDS):
            try:
                free_bytes, total_bytes = device_module.mem_get_info(self._gpu_id)
                allocated = device_module.memory_allocated(self._gpu_id)
                reserved = device_module.memory_reserved(self._gpu_id)
            except Exception as exc:
                if not warned:
                    logger.warning(
                        f"Cannot sample memory on {self._device} GPU {self._gpu_id}: {exc}"
                    )
                    warned = True
                continue
            mib = 1024**2
            used = total_bytes - free_bytes
            values = {
                "tokenspeed:mem_alloc_mb": allocated / mib,
                "tokenspeed:mem_reserved_mb": reserved / mib,
                "tokenspeed:mem_phys_used_mb": used / mib,
                "tokenspeed:mem_non_torch_mb": max(0.0, used - reserved) / mib,
            }
            for metric, value in values.items():
                self._sink.emit(
                    MetricEvent(
                        timestamp_ns=time.time_ns(),
                        metric=metric,
                        operation="set",
                        value=float(value),
                        labels=dict(self._labels),
                    )
                )


def _peer_sharing_settings(
    server_args: ServerArgs,
    *,
    deployment_id: str,
    geometry,
) -> PeerSharingSettings:
    """Build the live cache namespace and agree on the TP replica's settings."""
    mapping = server_args.mapping
    protocol = mooncake_protocol()
    incarnation = [peer_incarnation()]
    if mapping.attn.tp_size > 1:
        dist.broadcast_object_list(
            incarnation,
            src=mapping.attn.tp_group[0],
            group=pg_manager.get_process_group("gloo", mapping.attn.tp_group),
        )
    local_ip = get_local_ip_by_remote()
    enable_mooncake_ipv6_for_host(local_ip)
    port = server_args.peer_prefix_port
    # The name a router's hint carries: the advertised host when given.
    host = server_args.peer_prefix_host or local_ip
    return PeerSharingSettings(
        name=peer_endpoint_name(host, port, mapping.attn.dp_rank),
        node_leaders=(
            ((mapping.rank, mapping.attn.dp_rank),)
            if server_args.emulate_rank_zero
            else tuple(
                (rank, dp_rank)
                for dp_rank, rank in enumerate(mapping.attn.dp_group)
                if rank // mapping.nprocs_per_node
                == mapping.rank // mapping.nprocs_per_node
            )
        ),
        bind_host="::" if ":" in local_ip else "0.0.0.0",
        port=port,
        incarnation=incarnation[0],
        deployment_id=deployment_id,
        weight_version=str(server_args.weight_version),
        preconnect=server_args.peer_prefix_preconnect,
        answer_timeout_s=server_args.peer_prefix_answer_timeout_ms / 1000,
        quarantine_s=QUARANTINE_S,
        push_timeout_s=PUSH_TIMEOUT_S,
        record_lifetime_s=RECORD_LIFETIME_S,
        library=mooncake_library(),
        local_ip=local_ip,
        push_host=host,
        protocol=protocol,
        ib_device=server_args.disaggregation_ib_device or "",
        geometry=geometry,
        semantic_id=geometry.semantic_id,
        source_role=server_args.disaggregation_mode,
    )


class HostBootstrap:
    """One rank, built: the scheduler and config for the control thread, and
    the data plane the forward and control threads call."""

    #: Which host mode this rank runs (``EncodeBootstrap`` is an EPD encode
    #: rank's).
    mode = "serve"

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        connection: Connection,
        pd_outbox,
        host_spans,
        metrics_relay_endpoint: str | None,
        peer_outbox,
        shared_l2_handle,
        *,
        replica_memory_transitions: bool,
    ) -> None:
        self._server_args = server_args
        self._connection = connection
        mapping = server_args.mapping
        gpu_id = mapping.gpu_id
        self._gpu_id = gpu_id
        self._port_args = port_args
        self._memory_sampler: MemoryMetricSampler | None = None
        self._hccl_saver = None
        attn_tp_rank = mapping.attn.tp_rank
        dp_rank = mapping.attn.dp_rank
        global_rank = mapping.rank

        faulthandler.enable()
        # NVSHMEM reads its IB traffic class from the process environment at
        # bootstrap; re-assert the launcher's setting in this process.
        if envs.NVSHMEM_IB_TRAFFIC_CLASS.is_set():
            envs.NVSHMEM_IB_TRAFFIC_CLASS.set(envs.NVSHMEM_IB_TRAFFIC_CLASS.get())
            logger.info(
                f"NVSHMEM_IB_TRAFFIC_CLASS={envs.NVSHMEM_IB_TRAFFIC_CLASS.get():d}"
            )
        configure_logger(server_args, prefix=f" ATTN TP RANK {attn_tp_rank}")
        install_jit_compile_check()
        with startup_phase(
            "scheduler.init", rank=global_rank, role=server_args.disaggregation_mode
        ), ExitStack() as on_startup_failure:
            maybe_warm_cupti_for_graph_capture()

            model_config = load_model_config(
                server_args, server_args.model, draft_of=None
            )
            # Refused here, where the model is known, like the layouts
            # ServerArgs refuses: deferred allocation is not validated
            # with multimodal inputs.
            if (
                model_config.is_multimodal_active
                and server_args.disaggregation_decode_allocation_policy == "deferred"
            ):
                raise ValueError(
                    "--disaggregation-decode-allocation-policy deferred does "
                    "not support a multimodal model; serve it with "
                    "--language-model-only"
                )
            if server_args.speculative_draft_model_path is not None:
                draft_model_config = load_model_config(
                    server_args,
                    server_args.speculative_draft_model_path,
                    draft_of=model_config,
                )
            else:
                draft_model_config = None
            tokenizer_kwargs = model_config.tokenizer_kwargs
            ignored_kwargs = sorted(set(tokenizer_kwargs) - {"eos_token"})
            if ignored_kwargs:
                logger.warning(
                    "The engine reads the gateway's tokenizer, which ignores these "
                    f"ModelProfile.tokenizer_kwargs: {', '.join(ignored_kwargs)}"
                )
            # Read source-directory metadata before post-model-init hooks run.
            # The gateway's tokenizer: the ids the engine resolves here are
            # matched against the prompts it sends.
            tokenizer = SmgTokenizer(
                get_tokenizer_dir(
                    server_args.tokenizer,
                    revision=server_args.revision,
                    download_dir=server_args.download_dir,
                ),
                eos_token=tokenizer_kwargs.get("eos_token"),
            )
            resolve_chunked_prefill_size(server_args, model_config, draft_model_config)
            ngram_context_len = engram_context_len(model_config.hf_text_config)
            in_flight_depth = host_in_flight_depth(server_args)
            if ngram_context_len and in_flight_depth > 1:
                raise NotImplementedError(
                    "Engram input history requires PP=1 and in-flight depth <= 1"
                )

            host_l2_allocator = (
                create_host_l2_allocator(server_args)
                if server_args.enable_kvstore and server_args.shared_l2_config is None
                else None
            )
            before_memory_profile = None
            if server_args.device == "npu":

                def prepare_npu_memory() -> None:
                    # Every NPU rank must agree before saver-only HCCL collectives.
                    memory_protocol.check_memory_protocol(
                        pg_manager.get_process_group("gloo", mapping.world_group),
                        replica_memory_transitions=replica_memory_transitions,
                        host_l2_allocator=host_l2_allocator,
                    )
                    if replica_memory_transitions:
                        from tokenspeed.runtime.utils.ascend_memory_saver_adapter import (
                            AscendMemorySaverAdapter,
                        )

                        self._hccl_saver = AscendMemorySaverAdapter.configure_node_hccl(
                            mapping,
                            emulate_rank_zero=server_args.emulate_rank_zero,
                            on_startup_failure=on_startup_failure,
                        )

                before_memory_profile = prepare_npu_memory
            # Only this boot owns the archive. A forward reload records fresh graphs.
            prefill_archive = configured_archive(
                rank=global_rank if mapping.world_size > 1 else None
            )
            min_per_gpu_mem = init_distributed(
                server_args,
                port_args,
                gpu_id=gpu_id,
                global_rank=global_rank,
                hidden_size=model_config.hidden_size,
                before_process_group=(
                    functools.partial(initialize_archive, prefill_archive, server_args)
                    if prefill_archive is not None
                    else None
                ),
                before_memory_profile=before_memory_profile,
            )
            overlap_schedule_depth = int(
                should_use_overlap_schedule(
                    disable_overlap_schedule=server_args.disable_overlap_schedule,
                    disaggregation_mode=server_args.disaggregation_mode,
                )
            )
            spec_algorithm = server_args.speculative_algorithm
            # Verify width per decode step.
            decode_input_tokens = (
                server_args.speculative_num_draft_tokens
                if spec_algorithm is not None
                else 1
            )
            kv_events, kv_events_publisher = resolve_rank_kv_events(
                server_args.kv_events_config,
                attn_tp_rank=attn_tp_rank,
                has_pp=mapping.has_pp,
                pp_rank=mapping.pp_rank,
            )
            # The scheduler's request slots are per attention-DP rank.
            max_batch_size = server_args.max_num_seqs // max(mapping.attn.dp_size, 1)
            max_resident_requests = (
                max_batch_size + server_args.disaggregation_decode_extra_slots
            )
            device = build_device_side(
                server_args=server_args,
                prefill_archive=prefill_archive,
                model_config=model_config,
                draft_model_config=draft_model_config,
                gpu_id=gpu_id,
                global_rank=global_rank,
                attn_tp_rank=attn_tp_rank,
                min_per_gpu_mem=min_per_gpu_mem,
                overlap_schedule_depth=overlap_schedule_depth,
                decode_input_tokens=decode_input_tokens,
                max_batch_size=max_batch_size,
                max_resident_requests=max_resident_requests,
                kv_transfer_builder=functools.partial(
                    build_host_peer, outbox=pd_outbox
                ),
                peer_outbox=(
                    peer_outbox if server_args.peer_prefix_port is not None else None
                ),
                shared_l2_handle=shared_l2_handle,
                host_l2_allocator=host_l2_allocator,
            )
            validate_kv_events_cache_groups(
                server_args.kv_events_config, device.specs.cache_groups
            )
            # The L3 tier the host runs over the shared Host pool; None
            # without a storage backend.
            l3 = l3_settings(
                server_args,
                model_config,
                draft_model_config,
                host_cache=device.host_cache,
                world_cpu_group=(
                    pg_manager.get_process_group("gloo", mapping.world_group)
                    if mapping.world_size > 1
                    else None
                ),
            )
            if l3 is not None:
                # The executor addresses the Host pool by pointer, and native
                # I/O that cannot prove its retirement keeps it past close.
                _ADDRESSED_HOST_POOLS.append(device.host_cache.storage)
            storage_config = l3.runtime.scheduler if l3 is not None else None
            # The local Disk tier under the Host pool; None without
            # --disk-tier-paths (docs/rfcs/0006-disk-tier.md).
            disk = None
            disk_config = None
            if server_args.disk_tier_paths is not None:
                disk_tuning = DiskTierTuning.from_json(server_args.disk_tier_config)
                disk = disk_settings(
                    server_args,
                    tuning=disk_tuning,
                    host_storage=device.host_cache.storage,
                    ownership=device.host_cache.ownership,
                    global_rank=global_rank,
                )
                disk_config = disk_scheduler_config(
                    disk_tuning,
                    num_host_blocks=host_block_capacity(
                        device.host_cache.storage,
                        device.host_cache.ownership.shard_counts,
                    ),
                )
                # The executor addresses the Host pool by pointer as well.
                _ADDRESSED_HOST_POOLS.append(device.host_cache.storage)
            #: With peer prefix sharing, what the host starts this rank's peer
            #: endpoint and reads from (``cache/peer.py``); else None.
            self.peer_sharing = None
            peer_config = None
            if device.peer_geometry is not None:
                assert device.peer_deployment_id is not None
                self.peer_sharing = _peer_sharing_settings(
                    server_args,
                    deployment_id=device.peer_deployment_id,
                    geometry=device.peer_geometry,
                )
                peer_config = peer_scheduler_config(
                    name=self.peer_sharing.name,
                    incarnation=self.peer_sharing.incarnation,
                    answer_timeout_ms=server_args.peer_prefix_answer_timeout_ms,
                    min_fetch_tokens=server_args.peer_prefix_min_fetch_tokens,
                    is_reader=server_args.disaggregation_mode != "decode",
                    max_host_landing_size=server_args.peer_prefix_max_host_landing_size,
                    versioned_shards=bool(self.peer_sharing.semantic_id),
                    host_pool_bytes=(
                        device.host_cache.storage.host_buffer_bytes
                        if device.host_cache is not None
                        else 0
                    ),
                    host_block_bytes=device.specs.host_cache_block_bytes,
                    host_rank_count=server_args.mapping.attn.tp_size,
                )
            specs = device.specs
            geometry = specs.cache_geometry
            # With --shared-l2-config, the config of the pool the device
            # build joined; else None.
            shared_l2_client_config = device.shared_l2_client_config
            scheduler_config = scheduler_config_from_args(
                server_args,
                specs,
                storage_config=storage_config,
                shared_l2_config=(
                    SharedL2Config(
                        max_writes_in_flight=shared_l2_client_config.max_writes_in_flight,
                        max_keys_per_write=shared_l2_client_config.max_keys_per_write,
                    )
                    if shared_l2_client_config is not None
                    else None
                ),
                num_disk_pages=disk.num_disk_lcm_blocks + 1 if disk is not None else 0,
                disk_config=disk_config,
                max_scheduled_tokens=server_args.chunked_prefill_size,
                max_batch_size=max_batch_size,
                max_resident_requests=max_resident_requests,
                decode_input_tokens=decode_input_tokens,
                overlap_schedule_depth=overlap_schedule_depth,
                enable_kv_cache_events=kv_events,
                peer_config=peer_config,
                prefix_replay_tokens=resolve_dspark_prefix_replay_tokens(
                    speculative_algorithm=spec_algorithm,
                    enable_prefix_caching=server_args.enable_prefix_caching,
                    has_host_tier=server_args.has_host_tier,
                    disaggregation_mode=server_args.disaggregation_mode,
                    draft_model_path_use_base=server_args.draft_model_path_use_base,
                    draft_model_config=draft_model_config,
                ),
            )

            # Only CPU geometry and the native tail pool cross the startup
            # boundary. Bind before Rust takes ownership of the scheduler.
            host_tails = (
                device.host_cache.host_tails if device.host_cache is not None else None
            )
            if host_tails is not None:
                host_tails.configure_scheduler(scheduler_config)
            #: Driven by the control thread only, once the host takes it.
            self.scheduler = Scheduler(scheduler_config)
            if host_tails is not None:
                host_tails.bind(self.scheduler.host_tails)
            self._max_single_request_tokens = self.scheduler.max_single_request_tokens()
            max_model_len, max_req_input_len = request_length_limits(
                context_len=model_config.context_len,
                max_single_request_tokens=self._max_single_request_tokens,
                decode_input_tokens=decode_input_tokens,
                use_draft_position_hash=uses_draft_position_hash(
                    speculative_algorithm=spec_algorithm,
                    sampling_backend=server_args.sampling_backend,
                    enable_adaptive_verify=server_args.enable_adaptive_verify,
                    enable_dsv41_adaptive_dspark=server_args.enable_dsv41_adaptive_dspark,
                    draft_architecture=(
                        resolve_architecture(draft_model_config.hf_config)
                        if draft_model_config is not None
                        else None
                    ),
                ),
                max_kv_page_num=scheduler_config.max_kv_page_num,
                prefix_granularity=geometry.prefix_granularity,
            )
            self._max_total_num_tokens = geometry.token_capacity
            self._max_model_len = max_model_len
            self._max_req_input_len = max_req_input_len
            self._multimodal_encoder_dtype = specs.multimodal_encoder_dtype
            self._cache_storage = specs.cache_storage
            self._supports_prompt_logprobs = specs.supports_prompt_logprobs
            ready_response = zmq_wire.engine_ready_response(
                server_args=server_args,
                model_config=model_config,
                geometry=geometry,
                multimodal_encoder_dtype=specs.multimodal_encoder_dtype,
                world_size=server_args.world_size or mapping.world_size,
                dp_size=mapping.attn.dp_size,
                attn_tp_size=server_args.attn_tp_size or mapping.attn.tp_size,
                dp_rank=dp_rank,
                kv_cache_size_tokens=geometry.token_capacity,
                bootstrap=(
                    kv_bootstrap_address(server_args)
                    if server_args.disaggregation_mode == "prefill"
                    else None
                ),
            )
            if (specs.expert_rebalance is None) == server_args.enable_eplb:
                raise RuntimeError(
                    "--enable-eplb and the device side's expert placement updater "
                    "disagree: the server needs both or neither"
                )
            # The tokens that end every request not ignoring EOS: the model's EOS
            # ids and the tokenizer's, as the request handler resolves them.
            eos_token_ids = resolve_stop_token_ids(
                SamplingParams(), model_config.hf_eos_token_id, tokenizer
            )
            regions = memory_regions(
                device.handle,
                TorchMemorySaverAdapter.create(
                    enable=server_args.enable_memory_saver, device=server_args.device
                ),
                graph_tag="acl_graph" if server_args.device == "npu" else "cuda_graph",
                nccl_suspendable=(
                    server_args.device != "npu" and nccl_suspend_supported()
                ),
                synchronize_kv_before_registration=server_args.device == "npu",
            )
            # EPD: a multimodal prefill node's first stage receives image
            # embeddings from encode nodes; None for every other rank.
            epd_receive = build_epd_receive(
                server_args,
                model_config=model_config,
                encoder_model_facts=device.encoder_model_facts,
                mapping=mapping,
                attn_tp_rank=attn_tp_rank,
                attn_tp_size=server_args.attn_tp_size or mapping.attn.tp_size,
                attn_tp_cpu_group=pg_manager.get_process_group(
                    "gloo", mapping.attn.tp_group
                ),
                pg_manager=pg_manager,
            )
            reasoning = (
                reasoning_grammar(server_args.reasoning_parser, tokenizer)
                if server_args.reasoning_parser
                else None
            )
            self.config = HostConfig(
                handshake_address=server_args.zmq_handshake_endpoint(),
                engine_index=server_args.zmq_engine_index + dp_rank,
                ready_response=zmq_wire.encode(ready_response),
                in_flight_depth=in_flight_depth,
                vocab_size=model_config.vocab_size,
                eos_token_ids=tuple(sorted(eos_token_ids)),
                top_k_exclusive_max=get_sampling_backend_class(
                    server_args
                ).top_k_exclusive_max,
                max_model_len=max_model_len,
                max_req_input_len=max_req_input_len,
                logprob_servability=LogprobServability.of(
                    server_args,
                    supports_prompt_logprobs=specs.supports_prompt_logprobs,
                    vocab_size=model_config.vocab_size,
                ),
                stream_interval=server_args.stream_interval,
                spec_num_tokens=(
                    decode_input_tokens if spec_algorithm is not None else None
                ),
                require_remote_draft_probs=specs.require_remote_draft_probs,
                ngram_context_len=ngram_context_len,
                request_token_history=model_config.requires_request_token_history,
                request_token_history_lookback=(
                    resolve_history_seed_lookback(
                        model_config.model_profile,
                        (
                            draft_model_config.model_profile
                            if draft_model_config is not None
                            else None
                        ),
                    )
                ),
                physical_context_len=(
                    model_config.context_len + server_args.spec_context_pad
                ),
                kv_total_pages=geometry.num_usable_pages,
                kv_token_capacity=geometry.token_capacity,
                startup_requests=server_args.enable_startup_requests,
                max_batch_size=max_batch_size,
                chunked_prefill_size=server_args.chunked_prefill_size,
                prefix_granularity=geometry.prefix_granularity,
                rank=global_rank,
                # Every stage runs the same plan, so with a pipeline the replica
                # is the world (ServerArgs refuses attention DP with one). Under
                # rank emulation the other ranks do not run: this rank's
                # collectives are its own, as its process groups are
                # (``init_emulated_rank_zero``).
                replica_ranks=(
                    (global_rank,)
                    if server_args.emulate_rank_zero
                    else (
                        tuple(mapping.world_group)
                        if mapping.has_pp
                        else tuple(mapping.attn.tp_group)
                    )
                ),
                pp_ranks=tuple(mapping.pp_group) if mapping.has_pp else None,
                dp_ranks=dp_coordination_ranks(
                    mapping,
                    requires_forward_coordination=specs.requires_forward_coordination,
                    shared_l3=l3 is not None,
                ),
                # One node's ranks reach each other on loopback; across nodes
                # they dial get_ip(), so listen on its family's wildcard.
                collective_bind_host=(
                    "127.0.0.1" if mapping.nnodes == 1 else wildcard_host_for(get_ip())
                ),
                cpu_collective_timeout_seconds=server_args.cpu_collective_timeout_seconds,
                multimodal=model_config.is_multimodal_active,
                memory_saver=server_args.enable_memory_saver,
                memory_regions=tuple(regions),
                backup_device_kv=server_args.backup_device_kv,
                release_host_cache_on_sleep=server_args.release_host_cache_on_sleep,
                release_snapshot_on_sleep=server_args.release_snapshot_on_sleep,
                allow_reload_forward=server_args.allow_reload_forward,
                metrics_prometheus_dir=(
                    os.environ["PROMETHEUS_MULTIPROC_DIR"]
                    if metrics_enabled(server_args, "prometheus")
                    else None
                ),
                metrics_relay_endpoint=metrics_relay_endpoint,
                engine_metrics=server_args.enable_metrics and attn_tp_rank == 0,
                transfer_metrics=server_args.enable_metrics,
                metrics_model_name=server_args.served_model_name,
                metrics_app_key=server_args.app_key or "",
                prefill_execution_time_new_tokens_buckets=tuple(
                    server_args.prefill_execution_time_new_tokens_buckets or ()
                ),
                dp_rank=dp_rank,
                batch_log=attn_tp_rank == 0
                and (not mapping.has_pp or mapping.pp_rank == 0),
                decode_log_interval=server_args.decode_log_interval,
                spec_num_steps=specs.spec_num_steps,
                cache_state_group_ids=tuple(specs.cache_state_group_ids),
                log_spec_accept_lengths=envs.TOKENSPEED_LOG_SPEC_ACCEPT_LENGTHS.get(),
                log_request_stats=server_args.enable_log_request_stats,
                kv_events=kv_events,
                kv_events_publisher=kv_events_publisher,
                otlp_traces_endpoint=server_args.otlp_traces_endpoint,
                trace_sample_ratio=server_args.trace_sample_ratio,
                trace_provider=(
                    get_trace_provider(server_args.trace_provider)
                    if server_args.trace_provider is not None
                    else None
                ),
                epd_admission_max_waiting=server_args.epd_admission_max_waiting,
                epd_admission_timeout_s=float(
                    envs.TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT.get()
                ),
                epd_receive_enabled=(
                    (
                        server_args.disaggregation_mode == "prefill"
                        or server_args.enable_external_encoder
                    )
                    and model_config.is_multimodal_active
                ),
                reasoning=reasoning,
                grammar=(
                    GrammarSettings(
                        tokenizer_info=grammar_tokenizer_info(
                            tokenizer,
                            model_config.vocab_size,
                            model_config.hf_eos_token_id,
                        ),
                        any_whitespace=not server_args.disable_any_whitespace,
                        compile_timeout_s=float(
                            server_args.grammar_compile_timeout_secs
                        ),
                        max_retries=int(server_args.grammar_compile_max_retries),
                        reasoning=reasoning,
                        json_framing=inkling2_json_framing(
                            server_args.reasoning_parser,
                            tokenizer,
                            model_config.vocab_size,
                        ),
                    )
                    if server_args.grammar_backend == "xgrammar"
                    else None
                ),
                eager_grammar=specs.uses_eager_grammar,
                prefill_delay=server_args.prefill_delay,
                eplb=(
                    EplbSettings(
                        specs=specs.expert_rebalance,
                        draft_specs=specs.draft_expert_rebalance,
                        algorithm=server_args.eplb_algorithm,
                        rebalance_num_iterations=server_args.eplb_rebalance_num_iterations,
                        window_size=server_args.eplb_window_size
                        or server_args.eplb_rebalance_num_iterations,
                        layers_per_chunk=server_args.effective_eplb_layers_per_chunk(
                            specs.expert_rebalance.num_layers
                        ),
                        ep_ranks=tuple(mapping.moe.ep_group),
                    )
                    if server_args.enable_eplb
                    else None
                ),
                l3=l3,
                l3_metrics=l3 is not None and server_args.enable_metrics,
                disk=disk,
                disk_metrics=disk is not None and server_args.enable_metrics,
                attn_tp_rank=attn_tp_rank,
                engine_role=server_args.disaggregation_mode,
            )
            self._world_cpu_group = pg_manager.get_process_group(
                "gloo", mapping.world_group
            )
            self._collective_host = "127.0.0.1" if mapping.nnodes == 1 else get_ip()
            #: The PD peer the host starts its own from, None outside
            #: disaggregation.
            self.transfer_peer = device.transfer
            #: EPD: the settings the host starts its embedding receiver from,
            #: on a multimodal prefill node's first stage; else None.
            self.epd_receive = epd_receive.settings if epd_receive is not None else None
            self.data_plane = HostDataPlane(
                device.handle,
                Profiler(
                    server_args=server_args,
                    device=device.handle,
                    attn_mapping=mapping.attn,
                    # With a pipeline every stage rendezvouses around a trace.
                    sync_size=(
                        mapping.world_size if mapping.has_pp else mapping.attn.tp_size
                    ),
                    sync_group=pg_manager.get_process_group(
                        "gloo",
                        (
                            mapping.world_group
                            if mapping.has_pp
                            else mapping.attn.tp_group
                        ),
                    ),
                    host_spans=host_spans,
                ),
                regions,
                report_compiles=self.config.engine_metrics,
                max_encoder_tokens=(
                    server_args.chunked_prefill_size
                    if model_config.is_multimodal_active
                    else None
                ),
                attn_tp_cpu_group=pg_manager.get_process_group(
                    "gloo", mapping.attn.tp_group
                ),
                epd_publisher=(
                    epd_receive.publisher if epd_receive is not None else None
                ),
                replica_memory_transitions=replica_memory_transitions,
                starting=server_args.enable_startup_requests,
                record_cache_observations=device.specs.cache_observation_capacity > 0,
                defer_recurrent_state=device.specs.replay_retirement_enabled,
                draft_layer_offset=(
                    specs.expert_rebalance.num_layers
                    if specs.draft_expert_rebalance is not None
                    else None
                ),
            )
            self._device = device.handle
            on_startup_failure.pop_all()

    def wait_for_prefill_transfer_peers(self) -> None:
        """Let the KV peers finish binding before any HTTP EPD sockets open."""
        if use_http_rvq():
            # The transfer library checks an available port before binding it.
            # Other ranks' EPD listeners must wait until that bind has finished.
            dist.barrier(group=self._world_cpu_group)

    def collective_addresses(self, port: int) -> list[str]:
        """Every rank's collective address, in rank order, given this rank's
        port; a collective of the whole world, through the rendezvous the
        data plane already has."""
        gathered: list = [None] * self._world_cpu_group.size()
        dist.all_gather_object(
            gathered,
            join_host_port(self._collective_host, port),
            group=self._world_cpu_group,
        )
        return gathered

    def report_ready(self) -> None:
        """Tell the launcher the rank is serving, once the frontend
        handshake is done."""
        server_args = self._server_args
        self._connection.send(
            {
                "status": "ready",
                "max_total_num_tokens": self._max_total_num_tokens,
                "max_req_input_len": self._max_req_input_len,
                "max_single_request_tokens": self._max_single_request_tokens,
                "max_num_seqs": server_args.max_num_seqs,
                "chunked_prefill_size": server_args.chunked_prefill_size,
                "max_model_len": self._max_model_len,
                "multimodal_encoder_dtype": self._multimodal_encoder_dtype,
                "cache_storage": self._cache_storage,
                "supports_prompt_logprobs": self._supports_prompt_logprobs,
            }
        )

    def _start_memory_metrics(self) -> None:
        """Sample this rank's accelerator memory, if an output plugin is on.

        Only the rank that owns EngineMetrics reports, and only when a raw
        reporter (not just Prometheus) selected this process's sink.
        """
        if self._memory_sampler is not None:
            return
        if not raw_metrics_enabled(self._server_args):
            return
        if self._server_args.mapping.attn.tp_rank != 0:
            return
        configs = self._port_args.metrics_producer_configs
        if not configs:
            return
        try:
            metrics_service.connect(configs)
            sink = metrics_service.get_event_sink()
        except Exception:
            logger.warning("memory metrics are unavailable", exc_info=True)
            return
        if sink is None:
            return
        self._memory_sampler = MemoryMetricSampler(
            sink=sink,
            model_name=self._server_args.served_model_name or "",
            app_key=self._server_args.app_key or "",
            dp_rank=self._server_args.mapping.attn.dp_rank or 0,
            gpu_id=self._gpu_id,
            device=self._server_args.device,
        )
        self._memory_sampler.start()

    def enter_serving(self) -> None:
        """End startup: from here on a host synchronization or a kernel
        compilation on the data plane is a stall."""
        self.data_plane.finish_startup()
        arm_data_plane_sync_debug(self._server_args.device)
        mark_jit_compile_serving()
        freeze_startup_heap()
        self._start_memory_metrics()
        # One representative per attention DP rank, after all startup requests.
        if (
            self.config.engine_metrics
            and self.config.metrics_prometheus_dir is not None
            and self._server_args.mapping.pp_rank == 0
        ):
            self._device.attach_decode_graph_metrics(
                DecodeGraphMetrics(
                    model_name=self.config.metrics_model_name,
                    app_key=self.config.metrics_app_key,
                    dp_rank=self.config.dp_rank,
                )
            )

    def close(self) -> None:
        """Release the device side's caches, once the forward thread and the
        L3 executor have stopped."""
        if self._memory_sampler is not None:
            self._memory_sampler.stop()
            self._memory_sampler = None
        try:
            self._device.shutdown_cache()
        finally:
            if self._hccl_saver is not None:
                self._hccl_saver.close_hccl()
                self._hccl_saver = None
        if self._server_args.device == "npu":
            # The native host skips Python atexit; close HCCL groups while
            # CANN is still live. Each group's shutdown waits for its streams.
            pg_manager.shutdown()


def prepare_bootstrap(
    control_fd: int,
) -> tuple[bool, Callable[..., HostBootstrap | EncodeBootstrap]]:
    """Read the launch pipe once so the host can select a protocol before building the rank."""
    connection = Connection(control_fd)
    launch_args = connection.recv()
    server_args, _, _ = launch_args
    requires_v3 = (
        server_args.enable_memory_saver
        and server_args.disaggregation_mode != "encode"
        and (
            server_args.peer_prefix_port is not None
            or TorchMemorySaverAdapter.adapter_class(
                enable=True, device=server_args.device
            ).requires_replica_memory_transitions
        )
    )
    minimum_protocol = (
        memory_protocol.WEIGHT_UPDATE_WITH_MEMORY_TRANSITIONS_PROTOCOL
        if requires_v3
        else memory_protocol.WEIGHT_UPDATE_PROTOCOL
    )
    if server_args.release_snapshot_on_sleep:
        # Protocol 4 does not guard a snapshot-only release.
        minimum_protocol = memory_protocol.SNAPSHOT_SLEEP_PROTOCOL
    elif server_args.release_host_cache_on_sleep:
        # Older hosts drain L1 only and cannot authorize dropping Host pages.
        minimum_protocol = memory_protocol.HOST_CACHE_SLEEP_PROTOCOL
    return requires_v3, functools.partial(
        _build_rank, connection, launch_args, minimum_protocol, requires_v3
    )


def _build_rank(
    connection,
    launch_args,
    minimum_protocol: int,
    replica_memory_transitions: bool,
    pd_outbox,
    protocol: int,
    host_spans,
    peer_outbox,
    shared_l2_handle,
) -> HostBootstrap | EncodeBootstrap:
    server_args, port_args, metrics_relay_endpoint = launch_args
    if server_args.enable_memory_saver and protocol < minimum_protocol:
        raise RuntimeError(
            f"Memory saver requires ts-host protocol {minimum_protocol}; "
            "rebuild tokenspeed-engine together with this runtime"
        )
    if server_args.peer_prefix_port is not None and peer_outbox is None:
        raise RuntimeError(
            "--peer-prefix-port requires a ts-host binary with peer prefix "
            "sharing; rebuild tokenspeed-engine together with this runtime"
        )
    if server_args.shared_l2_config is not None and shared_l2_handle is None:
        raise RuntimeError(
            "--shared-l2-config requires a ts-host binary with the shared L2 "
            "pool client; rebuild tokenspeed-engine together with this runtime"
        )
    if server_args.disaggregation_mode == "encode":
        return EncodeBootstrap(
            server_args, port_args, connection, metrics_relay_endpoint
        )
    return HostBootstrap(
        server_args,
        port_args,
        connection,
        pd_outbox,
        host_spans,
        metrics_relay_endpoint,
        peer_outbox,
        shared_l2_handle,
        replica_memory_transitions=replica_memory_transitions,
    )


def notify_launcher_of_failure() -> None:
    """Tell the launcher this rank failed: the launcher then stops the other
    ranks."""
    os.kill(os.getppid(), signal.SIGUSR1)
