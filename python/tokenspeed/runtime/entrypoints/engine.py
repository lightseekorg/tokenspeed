# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
#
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

"""The engine launcher: starts a node's engine ranks, one ``ts-host`` process
each, for an external frontend (SMG, Dynamo) that drives them over the
msgpack ZMQ wire, and supervises them.

``python -m tokenspeed.runtime.entrypoints.engine <ServerArgs>`` and ``ts
serve --headless`` run it.
"""

import contextlib
import copy
import multiprocessing as mp
import os
import signal
import sys
import time
from collections.abc import Callable

import psutil
from tokenspeed_engine import BootstrapServer

from tokenspeed.runtime.cache.embedding_cache import encoder_host_cache_enabled
from tokenspeed.runtime.cache.l3.config import l3_registers_host_pool_over_rdma
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.configs.qwen4_exp_config import ple_offload_enabled
from tokenspeed.runtime.engine.rust_host import (
    host_binary,
    rust_host_refusals,
    start_rust_host,
)
from tokenspeed.runtime.engine.supervision import (
    join_processes,
)
from tokenspeed.runtime.engine.supervision import (
    supervise_schedulers as _supervise_schedulers,
)
from tokenspeed.runtime.epd.encode_host import encode_send_ring_on_host
from tokenspeed.runtime.epd.recv_pool import receive_pools_on_host
from tokenspeed.runtime.metrics.config import metrics_enabled
from tokenspeed.runtime.metrics.relay import MetricsRelay
from tokenspeed.runtime.metrics.service import metrics_service
from tokenspeed.runtime.pd.utils import DisaggregationMode, TransferBackend
from tokenspeed.runtime.plugins import ensure_loaded
from tokenspeed.runtime.utils import (
    configure_logger,
    get_colorful_logger,
    launch_metrics_server,
    prepare_model_and_tokenizer,
    set_prometheus_multiproc_dir,
    set_ulimit,
)
from tokenspeed.runtime.utils.launcher import (
    HostPoolPinning,
    interface_for_host,
    prepare_worker_start_context,
    set_pinned_allocator_default,
    set_rocm_tool_registration_default,
    warn_rocm_numa_balancing,
)
from tokenspeed.runtime.utils.network import split_host_port
from tokenspeed.runtime.utils.process import (
    kill_process_tree,
    receive_ready_messages,
    register_child_failure_signals,
)
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs
from tokenspeed.runtime.utils.startup_timing import startup_phase
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = get_colorful_logger(__name__)


def _set_socket_interface(server_args: ServerArgs):
    """Point gloo and NCCL at the interface that reaches the head node.

    Gloo has no peer-address heuristic: left alone it binds whatever the local
    hostname resolves to, which is a loopback entry on many hosts, and every
    cross-node gloo collective then fails to connect.
    """
    if server_args.mapping.nnodes <= 1 or not server_args.dist_init_addr:
        return

    head = split_host_port(server_args.dist_init_addr)[0]
    interface = interface_for_host(head)
    if interface is None:
        logger.warning(
            f"cannot tell which interface reaches the head node {head}; set "
            "GLOO_SOCKET_IFNAME and NCCL_SOCKET_IFNAME explicitly if cross-node setup fails"
        )
        return

    for name in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        os.environ.setdefault(name, interface)
    logger.info(f"socket interface reaching {head}: {interface}")


def _force_env(owner: str, key: str, value: str) -> None:
    """Set ``key`` to ``value``: ``owner``'s promise beats the ambient
    environment, so a conflicting value is replaced, loudly, instead of
    silently voiding it."""
    prior = os.environ.get(key)
    if prior is not None and prior != value:
        logger.warning(f"{owner} replaces {key}={prior} with {value}")
    os.environ[key] = value


def _set_envs_and_config(server_args: ServerArgs):
    """Configure the launcher while preserving explicit CUDA loading choices.

    The pinned Host allocator's default follows once the model's path
    resolves (``_set_pinned_host_default``).
    """
    # Set global environments
    if server_args.device == "cuda":
        set_rocm_tool_registration_default()
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    if server_args.disable_symm_mem:
        os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")
    if server_args.disable_nccl_nvls:
        os.environ["NCCL_NVLS_ENABLE"] = "0"
    # Preserve the caller's work-queue setting before launching CUDA workers.
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "4")
    os.environ.setdefault("CUDA_MODULE_LOADING", "AUTO")
    if server_args._beam_checkpoint is None:
        # A hub id the local cache does not hold yet (a first launch): fetch
        # its config.json now, before any process starts.
        server_args.resolve_model_defaults(download=True)
        if server_args._beam_checkpoint:
            # Beam's all-reduce fusion default across nodes reads the
            # checkpoint as well (ServerArgs.resolve_communication): resolve
            # it again from the downloaded file, as from a directory, so that
            # every node of a launch decides it from the same config.json
            # whatever its cache held when its arguments resolved.
            server_args.resolve_communication()
            server_args.resolve_numerics()
        if server_args._beam_checkpoint is None and not server_args.disable_tf32:
            logger.warning(
                f"Cannot read the config.json of {server_args.model} before "
                "launch, so TF32 stays at its default. For a Beam checkpoint, "
                "pass its local directory as --model or pass --disable-tf32 so "
                "that its FP32 router runs without TF32."
            )
    if not server_args.disable_tf32:
        # Force TF32 on for cuBLAS/cuDNN matmuls. setdefault so a user's
        # explicit env wins; --disable-tf32 is the documented opt-out.
        os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "1")
        os.environ.setdefault("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    if server_args._beam_checkpoint:
        # Beam serves without TF32 (ServerArgs.resolve_model_defaults): both
        # switches off for the processes started below, whatever the caller
        # exported.
        for key in ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            _force_env("Beam (no TF32)", key, "0")
    if server_args.numerics in BITWISE_ENVELOPES:
        # Bitwise envelopes: no TF32 anywhere, and pin NCCL to one
        # algorithm/protocol so the reduction association order cannot switch
        # with message size. The envelope's promise beats ambient
        # environment (_force_env).
        for key, value in (
            ("NVIDIA_TF32_OVERRIDE", "0"),
            ("NCCL_ALGO", "Ring"),
            ("NCCL_PROTO", "Simple"),
        ):
            _force_env(f"--numerics {server_args.numerics}", key, value)

    _set_socket_interface(server_args)

    # Set prometheus env vars
    if metrics_enabled(server_args, "prometheus"):
        set_prometheus_multiproc_dir()

    # Set ulimit
    set_ulimit()

    # Let the launcher own process-tree cleanup. A signal callback must not
    # log or acquire locks during an interrupted call.
    register_child_failure_signals()

    # Set mp start method
    mp.set_start_method("spawn", force=True)


def _set_pinned_host_default(server_args: ServerArgs) -> HostPoolPinning:
    """Default the ranks' pinned Host allocator from the large buffers they
    pin whole (``set_pinned_allocator_default``), and warn when NUMA
    balancing can move ROCm's pinned memory (``warn_rocm_numa_balancing``).

    Call it once ``--model`` names what the ranks load (a ModelScope id is
    downloaded first): ROCm's ``auto`` may read the model's config.

    Returns:
        How the ranks page-lock their Host pools.
    """
    pinning = set_pinned_allocator_default(
        server_args.host_pinned_memory,
        encoder_host_cache=encoder_host_cache_enabled(server_args.disaggregation_mode),
        encode_send_ring=encode_send_ring_on_host(server_args.disaggregation_mode),
        receive_pools=receive_pools_on_host(
            server_args.disaggregation_mode, server_args.enable_external_encoder
        ),
        kv_offload=server_args.kv_offload_config is not None,
        memory_saver=server_args.enable_memory_saver,
        # Peer prefix sharing registers the Host pool for RDMA, as does a
        # Mooncake L3 over RDMA; the Disk tier reads and writes it directly.
        host_pool_external_dma=server_args.peer_prefix_port is not None
        or server_args.disk_tier_paths is not None
        or l3_registers_host_pool_over_rdma(
            server_args.kvstore_storage_backend,
            server_args.kvstore_storage_backend_extra_config,
        ),
        ple_offload=lambda: ple_offload_enabled(server_args),
        node_headroom_bytes=server_args.mapping.nprocs_per_node
        * server_args.kvstore_host_headroom_gib
        * 1024**3,
    )
    warn_rocm_numa_balancing()
    return pinning


def _scheduler_ranks(server_args: ServerArgs) -> range:
    """Global ranks of the scheduler processes this node launches."""
    if server_args.emulate_rank_zero:
        return range(1)
    rank_start = server_args.mapping.nprocs_per_node * server_args.node_rank
    return range(rank_start, rank_start + server_args.mapping.nprocs_per_node)


def _cleanup_partial_start(procs: list, readers: list) -> None:
    """Release only this launch's ranks if a later rank fails to spawn.

    The caller has not received these handles yet, so its ordinary shutdown
    cannot own them. Startup has no serving requests to drain.
    """
    descendants = []
    for proc in procs:
        with contextlib.suppress(psutil.NoSuchProcess):
            descendants.extend(psutil.Process(proc.pid).children(recursive=True))
        proc.kill()
    join_processes(procs, timeout_s=5.0)
    for descendant in descendants:
        with contextlib.suppress(psutil.NoSuchProcess):
            descendant.kill()
    for reader in readers:
        reader.close()


def _start_ranks(
    server_args: ServerArgs,
    port_args: PortArgs,
    metrics_relay: MetricsRelay | None,
    parent_death_signal: bool,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> tuple[list, list]:
    """Start this node's engine ranks, one ``ts-host`` process each, and
    return them with their ready pipes. ``parent_death_signal`` asks the
    kernel to kill a rank when this node dies (see
    ``utils.process.set_parent_death_signal``)."""
    binary = host_binary()
    memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=server_args.enable_memory_saver, device=server_args.device
    )
    ranks = _scheduler_ranks(server_args)
    start_context = prepare_worker_start_context(
        server_args.device,
        server_args.mapping,
        len(ranks),
        memory_saver_adapter.configure_subprocess,
        stop_requested=stop_requested,
    )
    procs, readers = [], []
    try:
        for rank in ranks:
            if stop_requested is not None and stop_requested():
                raise InterruptedError("rank creation cancelled by launcher shutdown")
            rank_server_args = copy.copy(server_args)
            rank_server_args.mapping = copy.deepcopy(server_args.mapping)
            rank_server_args.mapping.rank = rank
            proc, reader = start_rust_host(
                binary,
                rank_server_args,
                port_args,
                start_context(rank_server_args.mapping),
                metrics_relay.endpoint if metrics_relay is not None else None,
                parent_death_signal,
                stop_requested=stop_requested,
            )
            procs.append(proc)
            readers.append(reader)
    except BaseException:
        _cleanup_partial_start(procs, readers)
        raise
    return procs, readers


def _start_encode_ranks(
    server_args: ServerArgs,
    port_args: PortArgs,
    metrics_relay: MetricsRelay | None,
    parent_death_signal: bool,
    *,
    stop_requested: Callable[[], bool] | None = None,
) -> tuple[list, list]:
    """Start this node's EPD encode ranks, one ``ts-host`` process each in
    encode mode (``epd/encode_host.py``), and return them with their ready
    pipes. The first rank dials the frontend's handshake
    (``server_args.zmq_handshake_endpoint()``), which then sends it the
    encode requests. ``parent_death_signal`` as for ``_start_ranks``."""
    binary = host_binary()
    ranks = _scheduler_ranks(server_args)
    start_context = prepare_worker_start_context(
        server_args.device,
        server_args.mapping,
        len(ranks),
        contextlib.nullcontext,
        stop_requested=stop_requested,
    )
    procs, readers = [], []
    try:
        for rank in ranks:
            if stop_requested is not None and stop_requested():
                raise InterruptedError("rank creation cancelled by launcher shutdown")
            rank_server_args = copy.copy(server_args)
            rank_server_args.mapping = copy.deepcopy(server_args.mapping)
            rank_server_args.mapping.rank = rank
            proc, reader = start_rust_host(
                binary,
                rank_server_args,
                port_args,
                start_context(rank_server_args.mapping),
                metrics_relay.endpoint if metrics_relay is not None else None,
                parent_death_signal,
                stop_requested=stop_requested,
            )
            procs.append(proc)
            readers.append(reader)
    except BaseException:
        _cleanup_partial_start(procs, readers)
        raise
    return procs, readers


# How long a headless launcher waits for its schedulers to exit after asking
# them to, before killing them.
_SCHEDULER_EXIT_GRACE_S = 30.0
# Total time final cleanup waits for all schedulers before killing their trees.
_SCHEDULER_CLEANUP_JOIN_S = 5.0


def _start_kv_bootstrap_server(server_args: ServerArgs):
    """Start a prefill engine's KV bootstrap server, or return None.

    Decode ranks look up the prefill ranks holding a request's KV through
    this server; the launcher hosts it, one per prefill deployment, on node
    0.
    """
    mode = DisaggregationMode(server_args.disaggregation_mode)
    if mode != DisaggregationMode.PREFILL or server_args.node_rank != 0:
        return None
    # Mooncake is the only transfer backend.
    TransferBackend(server_args.disaggregation_transfer_backend)
    return BootstrapServer(
        server_args.disaggregation_bootstrap_port, cache_layouts=True
    )


def launch_scheduler_headless(server_args: ServerArgs) -> None:
    """Launch this node's engine ranks for an external frontend (SMG,
    Dynamo) that drives them over msgpack ZMQ.

    The frontend tokenizes and detokenizes. This process only spawns and
    supervises the ranks, one ``ts-host`` process each, which connect out to
    the frontend-bound handshake/input/output sockets, then blocks until
    they exit.

    The ranks dial ``tcp://{--data-parallel-address}:
    {--data-parallel-rpc-port}`` (defaults ``127.0.0.1:30500``; the frontend
    binds it). Both flags always carry values — non-emptiness and the u16
    range are enforced at parse time. With attention DP each rank dials with
    its own engine identity, ``--zmq-engine-index`` plus its DP rank.

    An EPD encode server (``--disaggregation-mode encode``) starts its encode
    ranks instead; their first rank dials the same address and takes encode
    requests.
    """
    configure_logger(server_args)
    _set_envs_and_config(server_args)
    scheduler_procs: list[mp.Process] = []
    scheduler_pipe_readers = []
    kv_bootstrap_server = None
    metrics_relay = None

    # SIGUSR1 reports a child's internal failure (a rank's host sends it as
    # it fails), so record the failure here: an exit status alone may not
    # tell the supervisor.
    child_failed = False
    # When the first termination was requested; schedulers still running a
    # grace period later are killed with the rest of the tree.
    terminate_requested_at: list[float] = []
    # The processes the schedulers started, listed before they are asked to
    # stop: one whose scheduler exits first is no longer below this node, and
    # is killed by this list at the end.
    scheduler_descendants: list[psutil.Process] = []

    def _terminate_schedulers(signum=None, _frame=None):
        """Forward a shutdown (or child-failure SIGUSR1) to every scheduler."""
        # A signal can interrupt a buffered log write. Logging here can raise
        # reentrantly before we record the failure or request any shutdown.
        nonlocal child_failed
        if signum == signal.SIGUSR1:
            child_failed = True
        if not terminate_requested_at:
            terminate_requested_at.append(time.monotonic())
        for proc in scheduler_procs:
            if proc.is_alive():
                with contextlib.suppress(psutil.NoSuchProcess):
                    scheduler_descendants.extend(
                        psutil.Process(proc.pid).children(recursive=True)
                    )
                proc.terminate()

    try:
        metrics_service.prepare(server_args)
        # Every node serves its own node's /metrics.
        launch_metrics_server(server_args)

        # PortArgs is still derived (nccl_port drives torch.distributed); its
        # IPC names are unused in msgpack mode.
        port_args = PortArgs.init_new(server_args)
        logger.info(f"headless server_args={server_args!r}")
        with startup_phase("launcher.prepare_model", role="launcher"):
            server_args.model, server_args.tokenizer = prepare_model_and_tokenizer(
                server_args.model, server_args.tokenizer
            )
        if server_args.device == "cuda":
            server_args.host_pool_pinning = _set_pinned_host_default(server_args)

        # Install before spawning so a signal in the launch window is not lost;
        # an unhandled SIGUSR1 would kill this supervisor without cleanup.
        signal.signal(signal.SIGTERM, _terminate_schedulers)
        signal.signal(signal.SIGINT, _terminate_schedulers)
        signal.signal(signal.SIGUSR1, _terminate_schedulers)

        metrics_service.start(server_args, port_args)
        kv_bootstrap_server = _start_kv_bootstrap_server(server_args)
        # Every launcher owns its ranks, including node zero. A hard launcher
        # failure must release them before this independent engine is replaced.
        parent_death_signal = True
        if server_args.disaggregation_mode != "encode":
            # Fail before any rank loads the model.
            refusals = rust_host_refusals(server_args)
            if refusals:
                raise NotImplementedError(
                    "The engine host does not support " + ", ".join(refusals) + " yet"
                )
        # The selected reporter is node-owned for every Rust host mode.
        if port_args.metrics_producer_configs:
            metrics_relay = MetricsRelay(port_args.metrics_producer_configs)
        try:
            # From spawning the ranks until every rank reports ready: each
            # rank's scheduler.init plus what follows it (the Rust host's
            # mesh, startup requests and the frontend handshake).
            with startup_phase("launcher.ranks", role="launcher"):
                if server_args.disaggregation_mode == "encode":
                    # The encode ranks host the node's EPD bootstrap server themselves.
                    procs, readers = _start_encode_ranks(
                        server_args,
                        port_args,
                        metrics_relay,
                        parent_death_signal,
                        stop_requested=lambda: bool(terminate_requested_at),
                    )
                else:
                    procs, readers = _start_ranks(
                        server_args,
                        port_args,
                        metrics_relay,
                        parent_death_signal,
                        stop_requested=lambda: bool(terminate_requested_at),
                    )
                scheduler_procs.extend(procs)
                scheduler_pipe_readers.extend(readers)
                ready_messages = receive_ready_messages(
                    scheduler_pipe_readers,
                    scheduler_procs,
                    stop_requested=lambda: bool(terminate_requested_at),
                )
        except InterruptedError:
            # A request during rank creation may precede their registration.
            _terminate_schedulers()
        else:
            for data in ready_messages:
                if data.get("status") != "ready":
                    raise RuntimeError(
                        "Scheduler initialization failed. See the error messages above."
                    )
            logger.info(
                "headless scheduler(s) ready; SMG handshake endpoint="
                f"{server_args.zmq_handshake_endpoint()!s}",
            )

        failed = _supervise_schedulers(
            scheduler_procs,
            _terminate_schedulers,
            terminate_requested_at,
            exit_grace_s=_SCHEDULER_EXIT_GRACE_S,
        )
        if failed or child_failed:
            sys.exit(1)
    finally:
        # Backstop: never leak GPU-holding scheduler trees, whichever path
        # (signal, dead rank, readiness failure) unwound this launcher.
        _terminate_schedulers()
        remaining_grace = max(
            0.0,
            terminate_requested_at[0] + _SCHEDULER_EXIT_GRACE_S - time.monotonic(),
        )
        join_processes(
            scheduler_procs,
            timeout_s=min(_SCHEDULER_CLEANUP_JOIN_S, remaining_grace),
        )
        # The ranks sent their last events: the relay flushes its sinks
        # before the process tree, which it belongs to, goes down.
        try:
            if metrics_relay is not None:
                metrics_relay.close(timeout=2.0)
        finally:
            if scheduler_procs:
                kill_process_tree(os.getpid(), include_parent=False)
                # A prior join may have timed out before the hard kill. Reap
                # the confirmed exits so HostProcess can retire live gauges.
                join_processes(scheduler_procs, timeout_s=_SCHEDULER_CLEANUP_JOIN_S)
            for descendant in scheduler_descendants:
                with contextlib.suppress(psutil.NoSuchProcess):
                    descendant.kill()
            if kv_bootstrap_server is not None:
                kv_bootstrap_server.close()
            metrics_service.close(timeout=2.0)


def run_scheduler_headless_from_cli(argv: list[str] | None = None) -> None:
    """CLI shim: ``python -m tokenspeed.runtime.entrypoints.engine <ServerArgs>``."""
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    ensure_loaded()
    server_args = prepare_server_args(sys.argv[1:] if argv is None else argv)
    launch_scheduler_headless(server_args)


if __name__ == "__main__":
    run_scheduler_headless_from_cli()
