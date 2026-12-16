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

"""The data plane's half of PD under the Rust engine host (RFC 0002).

The host runs the whole transfer (``ts-pd``): the Mooncake engine, the P/D
handshake, the routes between unequal rank sets, the block manifests read
off each plan's block tables, and the copies. What stays here is what only
the data plane knows: the rank's cache transfer contract and arena, built
once into the settings the host starts its peer from, and the device fences
a plan's remote stream waits on.

On a Prefill rank, completed prompts' remote decodes publish directly from the
control thread through ``TransferPeer::send_remote_decode`` once their result
fence lands. On a Decode rank, ``DeviceHandle`` calls
``execute(op, landing_fences=..., fence_device=...)`` with the plan's remote
prefill stream; ``execute`` may precede page-zeroing and Host-load completion
by passing ``landing_fences``, and the host takes ownership of the staged
stream immediately and synchronizes those fences on its ordered worker before
planning and sending manifests (``outbox.remote_stream_ready``). The outbox is
an object the host provides; a sleep releases the cache's transfer registration
through it and a wake restores it.

The host registers the rank's whole cache arena with its transfer engine. On a
device that charges an RDMA registration of ordinary device memory a second
time (``tokenspeed_kernel.rdma``), the arena allocates its device regions from
a pool whose buffers are charged once (``cache_arena_pool``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import ipaddress
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.rdma import registrable_device_pool
from tokenspeed_kernel.selection import resolve_kernel_override

from tokenspeed.runtime.pd.decode_ready import ReadyPool, control_key
from tokenspeed.runtime.pd.topology import PDParallelTopology
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.network import (
    get_ip,
    get_local_ip_by_remote,
    is_valid_ipv6_address,
    join_host_port,
    resolve_host,
    split_host_port,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.slot_state import SlotStateExporter
    from tokenspeed.runtime.pd.factory import KVArgs
    from tokenspeed.runtime.sampling.backends.base import SamplingBackend


@dataclass(frozen=True)
class PeerSettings:
    """What the host starts either role's peer from.

    Attributes:
        library: The Mooncake library with the TokenSpeed C entry points.
        local_ip: Where peers reach this rank.
        protocol: The Mooncake transport selected for this rank's device.
        ib_device: The RDMA devices to use, comma-separated; empty for all.
        engine_rank: This rank's global rank.
        regions: The device ranges the transfer engine registers.
    """

    library: str
    local_ip: str
    protocol: str
    ib_device: str
    engine_rank: int
    regions: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class PrefillSettings:
    """A Prefill rank's peer settings.

    Attributes:
        status_rank: This rank in Decode's completion-tracking rank space.
        bootstrap_url: The bootstrap server's registration route.
        bootstrap_payload: The JSON this rank registers there, but its
            control port, which the host adds.
        bootstrap_timeout_s: How long a request may wait for its Decode
            ranks' pre-allocations.
        failed_session_ttl_s: Deprecated. Accepted for compatibility and ignored.
        transfer_workers: Transfer worker threads.
        layout: This rank's cache transfer contract's wire bytes, with its
            fields' landing addresses: the stage's resident fields only
            under a pipeline.
        wire_layout: The logical contract every rank registers: the complete
            model's, without addresses.
        arena_base: The cache arena's base.
        tp_size: The attention TP size within a stage.
        tp_rank: This rank's attention TP rank.
        pp_rank: This rank's pipeline stage.
        fields_by_stage: Every stage's resident cache fields.
        fields_by_step: The fields each producer step makes ready, for
            layerwise streaming (``CacheProducerSchedule``).
    """

    status_rank: int
    bootstrap_url: str
    bootstrap_payload: str
    bootstrap_timeout_s: float
    failed_session_ttl_s: float
    transfer_workers: int
    layout: bytes
    wire_layout: bytes
    arena_base: int
    tp_size: int
    tp_rank: int
    pp_rank: int
    fields_by_stage: tuple[tuple[str, ...], ...]
    fields_by_step: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class DecodeSettings:
    """A Decode rank's peer settings.

    Attributes:
        arena_base: The cache arena's base, registered with Prefill ranks.
        layout: The cache transfer contract's wire bytes, with its fields'
            landing addresses.
        tp_size: The attention TP size.
        tp_rank: The attention TP rank.
        waiting_timeout_s: Maximum wait before manifest publication and, separately,
            from publication until KV arrival.
        heartbeat_interval_s: How often the Prefill nodes' health is checked.
        retirement_timeout_s: ACK grace measured from the first attempt to send Cancel.
            The default is 60 seconds.
        heartbeat_max_failures: Failed checks after which a node is lost.
    """

    arena_base: int
    layout: bytes
    tp_size: int
    tp_rank: int
    waiting_timeout_s: float
    retirement_timeout_s: float | None
    heartbeat_interval_s: float
    heartbeat_max_failures: int
    ready_write_tasks: int
    ready_control_port: int | None = None
    ready_control_key: bytes | None = field(default=None, repr=False)
    ready_pool: ReadyPool | None = None
    ready_fingerprint: str | None = None


def enable_mooncake_ipv6_for_host(hostname: str) -> None:
    """Make Mooncake's handshake use IPv6 when ``hostname``, the address the
    host's transfer engine starts on, is an IPv6 literal.

    Mooncake opens its P2P handshake sockets as IPv4 unless ``MC_USE_IPV6``
    is set, and reads it when its first engine starts, so the bootstrap sets
    it before the host starts one; an explicit setting is kept.
    """
    if is_valid_ipv6_address(hostname):
        os.environ.setdefault("MC_USE_IPV6", "1")


def mooncake_protocol() -> str:
    """The native transport for this rank's device, resolved at startup."""
    return "ascend_direct" if current_platform().is_npu else "rdma"


def mooncake_library() -> str:
    """The Mooncake library the host loads: ``TOKENSPEED_MOONCAKE_LIBRARY``,
    else the one the installed Mooncake wheel ships."""
    override = envs.TOKENSPEED_MOONCAKE_LIBRARY.get()
    if override:
        return override
    spec = importlib.util.find_spec("mooncake")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("PD on the Rust engine host needs Mooncake")
    path = os.path.join(
        spec.submodule_search_locations[0], "libtokenspeed_transfer_engine.so"
    )
    if not os.path.exists(path):
        raise RuntimeError(
            f"{path} is missing: PD on the Rust engine host needs a Mooncake "
            "build with the TokenSpeed C entry points"
        )
    return path


def cache_arena_pool(
    *,
    disaggregation_mode: str,
    ib_device: str | None,
    enable_memory_saver: bool,
    device: str,
) -> torch.cuda.MemPool | None:
    """The memory pool a rank's cache arena allocates its device regions from,
    or None for the ordinary allocator.

    A Prefill or Decode rank's host registers the whole arena with its RDMA
    NICs. Where that registration charges ordinary device memory a second
    time, the arena comes from a pool the NICs register at a single charge,
    so the rank keeps its ``--gpu-memory-utilization`` budget.

    Args:
        disaggregation_mode: The rank's PD role (``--disaggregation-mode``).
        ib_device: The RDMA devices it registers with, comma-separated; empty
            or None for all (``--disaggregation-ib-device``).
        enable_memory_saver: Whether the memory saver manages the arena.
        device: The arena's device.

    Returns:
        A pool for this one arena, or None.

    Raises:
        ValueError: The pool is needed and the memory saver is enabled: the
            saver releases and resumes the arena at a fixed address through
            its own allocator, which cannot map the pool's buffers.
    """
    if (
        disaggregation_mode not in ("prefill", "decode")
        or mooncake_protocol() != "rdma"
    ):
        return None
    target = torch.device(device)
    index = (
        target.index
        if target.index is not None
        else torch.get_device_module(target).current_device()
    )
    nics = [name for name in (ib_device or "").split(",") if name]
    pool = registrable_device_pool(index, nics)
    if pool is not None and enable_memory_saver:
        raise ValueError(
            f"--enable-memory-saver cannot serve a {disaggregation_mode} rank "
            f"on {target}: RDMA registration of its ordinary device memory is "
            "charged twice, so its cache arena must come from buffers the "
            "memory saver cannot release and remap at a fixed address"
        )
    return pool


class _HostPeer:
    """What both roles' peers share: the settings the host starts from, and
    the outbox the device fences reach it through."""

    def __init__(
        self,
        outbox,
        settings: PeerSettings,
        role_settings: PrefillSettings | DecodeSettings,
    ) -> None:
        self.settings = settings
        self.role_settings = role_settings
        self._outbox = outbox

    def release_cache_registration(self) -> None:
        """A sleep releases the cache: the host deregisters it from its
        transfer engine before the memory saver unmaps it (refused while a
        transfer is in flight)."""
        self._outbox.release_registration()

    def restore_cache_registration(self) -> None:
        """A wake re-mapped the cache: the host registers it again, a Decode
        rank under a fresh transfer session."""
        self._outbox.restore_registration()


class HostPrefillPeer(_HostPeer):
    """A Prefill rank's peer: its settings and the layerwise step counter."""

    mode = "prefill"

    def __init__(
        self, outbox, settings: PeerSettings, role_settings: PrefillSettings
    ) -> None:
        super().__init__(outbox, settings, role_settings)
        # Layerwise streaming (``register_layerwise_step_counter``): the
        # counter the attention backends tick as each producer step's KV
        # lands, and the steps per transfer interval.
        self._step_counter = None
        self._layerwise_interval = 0

    def register_layerwise_step_counter(self, step_counter, interval: int) -> None:
        """Stream each prefill chunk's KV layerwise: ``step_counter`` ticks
        as each producer step lands, and the host's transfer workers read
        its pinned host copy (``layerwise_step_address``)."""
        if not self.role_settings.fields_by_step:
            raise ValueError("layerwise cache transfer requires a producer schedule")
        self._step_counter = step_counter
        self._layerwise_interval = max(int(interval), 1)

    @property
    def layerwise_step_address(self) -> int | None:
        """The pinned host word holding the last landed producer step, or
        None without layerwise streaming."""
        if self._step_counter is None:
            return None
        return self._step_counter.h_ready_cache_step.data_ptr()

    @property
    def layerwise_interval(self) -> int:
        """Producer steps per layerwise transfer interval; 0 without
        layerwise streaming."""
        return self._layerwise_interval


class HostDecodePeer(_HostPeer):
    """A Decode rank's peer: its settings and forward-thread receive hand-off."""

    mode = "decode"

    def execute(
        self,
        op: Any,
        *,
        landing_fences: Sequence[Any],
        fence_device: tuple[str, int] | None = None,
    ) -> None:
        """Hand off the plan's remote prefill, deferring fence sync off-thread.

        The host takes ownership of the staged stream immediately on the forward
        thread. When landing fences are provided, the host synchronizes them and
        dispatches manifests on an ordered worker thread so ``ts-forward`` never
        stalls behind device completion.

        Args:
            op: Remote prefill op from the current plan (unused; the host reads
                the staged stream from the plan itself).
            landing_fences: Device events that must complete before CPU-side
                RDMA writes touch the admitted pages; empty on the no-fence
                path.
            fence_device: ``(device_type, device_index)`` identifying the device
                context for off-thread fence synchronization, or ``None`` when
                no explicit device index is available.
        """
        del op  # The host reads the stream off the plan itself.
        fences = list(landing_fences)
        if not fences:
            self._outbox.remote_stream_ready([])
            return
        device_type, device_index = (
            fence_device if fence_device is not None else (None, None)
        )
        self._outbox.remote_stream_ready(fences, device_type, device_index)


def _ready_model_config_facts(config: dict[str, object]) -> dict[str, object]:
    """Keep model semantics while omitting HF load-location/version metadata.

    Checkpoint identity still uses the existing immutable weight manifest.
    These two HF fields do not choose weights, cache geometry or runtime math.
    """

    def visit(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: visit(item)
                for key, item in value.items()
                if key not in {"_name_or_path", "transformers_version"}
            }
        if isinstance(value, list):
            return [visit(item) for item in value]
        return value

    return {
        key: visit(value)
        for key, value in config.items()
        if key not in {"_name_or_path", "transformers_version"}
    }


def validate_ready_slot_state(
    exporters: tuple[SlotStateExporter, ...],
    *,
    runtime_states: RuntimeStates,
    sampling_backend: SamplingBackend,
) -> None:
    """Check which request state a first-decode Ready import can reconstruct."""
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend

    if not (
        sampling_backend.reads_only_argmax()
        or sampling_backend.supports_position_keyed_sampling()
    ):
        raise ValueError(
            "Decode Ready requires position-keyed sampling without a legacy coin "
            "stream; use --sampling-stream per-request without draft trees"
        )
    # Ready precedes the landing's first decode forward: its sampling exporter
    # has an unprepared marker. The target's normal prepare_step reconstructs
    # these rows from the original SamplingParams; offsets use the KV frontier.
    # A backend may instead hydrate its own private rows from the already
    # transferred endpoint cache, using the same callbacks as ordinary PD.
    # Every other private owner still needs a transport contract of its own.
    if any(
        owner.slot_state_bytes()
        for owner in exporters
        if owner is not runtime_states
        and owner is not sampling_backend
        and not (
            isinstance(owner, AttentionBackend)
            and owner.restores_slot_state_from_remote_cache()
        )
    ):
        raise ValueError(
            "Decode Ready requires attention and drafters with no private slot payload"
        )


def build_host_peer(
    server_args,
    executor,
    *,
    cache_fields_by_stage: tuple[tuple[str, ...], ...],
    producer_fields_by_step: tuple[tuple[str, ...], ...],
    logical_plan,
    model_config,
    draft_model_config,
    gpu_id: int,
    global_rank: int,
    outbox,
) -> HostPrefillPeer | HostDecodePeer | None:
    """The Rust host's ``kv_transfer_builder`` (see ``build_device_side``):
    the peer of this rank's role over the rank's KV arena (``get_kv_args``),
    or None outside disaggregation.

    Args:
        outbox: Where the peer reaches the host.
    """
    if server_args.disaggregation_mode == "null":
        return None
    from tokenspeed.runtime.pd.factory import get_kv_args

    kv_args = get_kv_args(
        global_rank,
        gpu_id,
        server_args.disaggregation_ib_device,
        executor.token_to_kv_pool,
        model_config=model_config,
        draft_model_config=draft_model_config,
        cache_fields_by_stage=cache_fields_by_stage,
        producer_fields_by_step=producer_fields_by_step,
        logical_plan=logical_plan,
    )
    topology = PDParallelTopology.from_mapping(server_args.mapping)
    local_ip = get_local_ip_by_remote()
    enable_mooncake_ipv6_for_host(local_ip)
    settings = PeerSettings(
        library=mooncake_library(),
        local_ip=local_ip,
        protocol=mooncake_protocol(),
        ib_device=kv_args.ib_device or "",
        engine_rank=topology.global_rank,
        regions=tuple(
            kv_args.registration_regions
            or ((kv_args.kv_data_ptr, kv_args.cache_layout.plan.arena_bytes),)
        ),
    )
    if server_args.disaggregation_mode == "prefill":
        return HostPrefillPeer(
            outbox,
            settings,
            _prefill_settings(server_args, kv_args, topology, local_ip),
        )
    if server_args.disaggregation_mode == "decode":
        pool = None
        fingerprint = None
        if server_args.decode_consumption == "peer":
            from tokenspeed.runtime.cache.l3.factory import (
                _kv_producer_options,
                model_checkpoint_id,
            )

            pool = ReadyPool.load(server_args.decode_ready_config)
            if model_config.is_multimodal_active:
                raise ValueError("Decode Ready requires text-only decode")
            if (
                model_config.requires_request_token_history
                != executor.runtime_states.has_request_token_history
            ):
                raise ValueError(
                    "Decode Ready token-history storage disagrees with the model contract"
                )
            exporters = executor.slot_state_exporters()
            validate_ready_slot_state(
                exporters,
                runtime_states=executor.runtime_states,
                sampling_backend=executor.sampling_backend,
            )
            # The actual backend tree owns decode dispatch facts. L3's legacy
            # MHA-only selector also exists for models whose core never uses it.
            producer_options = {
                key: value
                for key, value in _kv_producer_options(
                    server_args,
                    draft_dtype="",
                    plugin_runtime_config=(
                        model_config.runtime_config is not None
                        or draft_model_config is not None
                        and draft_model_config.runtime_config is not None
                    ),
                ).items()
                if key != "mha_decode_kernel_override"
            }
            facts = (
                "decode-ready-v1-first-decode",
                model_checkpoint_id(server_args, model_config),
                _ready_model_config_facts(model_config.hf_config.to_dict()),
                model_config.requires_request_token_history,
                (
                    model_config.model_profile.request_token_history_lookback
                    if model_config.model_profile is not None
                    else None
                ),
                str(model_config.dtype),
                server_args.kv_cache_dtype,
                producer_options,
                server_args.quantization,
                server_args.kv_cache_quant_method,
                server_args.sampling_backend,
                server_args.sampling_stream,
                server_args.grammar_backend,
                server_args.logits_gemm_override,
                resolve_kernel_override("gemm", "mm", None),
                server_args.disable_any_whitespace,
                server_args.reasoning_parser,
                topology.tp_size,
                topology.dp_size,
                server_args.mapping.lm_head.tp_size,
                server_args.mapping.moe_weight_sharing_size,
                [
                    (
                        type(o).__qualname__,
                        o.slot_state_bytes(),
                    )
                    for o in exporters
                ],
                executor.attn_backend.ready_decode_numerics(),
                executor.ready_decode_model_numerics(),
                [
                    (list(t.shape), str(t.dtype))
                    for t in executor.runtime_states.slot_state_rows(0)
                ],
            )
            fingerprint = hashlib.sha256(
                json.dumps(facts, sort_keys=True, default=str).encode()
            ).hexdigest()
        return HostDecodePeer(
            outbox,
            settings,
            DecodeSettings(
                ready_control_port=pool.port(global_rank) if pool is not None else None,
                ready_control_key=control_key() if pool is not None else None,
                ready_pool=pool,
                ready_write_tasks=pool.max_write_tasks if pool is not None else 0,
                ready_fingerprint=fingerprint,
                arena_base=kv_args.kv_data_ptr,
                layout=kv_args.cache_layout.to_wire_bytes(),
                tp_size=topology.tp_size,
                tp_rank=topology.tp_rank,
                waiting_timeout_s=float(
                    envs.TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT.get()
                ),
                retirement_timeout_s=server_args.disaggregation_retirement_timeout,
                heartbeat_interval_s=max(
                    envs.TOKENSPEED_DISAGGREGATION_HEARTBEAT_INTERVAL.get(), 2.0
                ),
                heartbeat_max_failures=max(
                    envs.TOKENSPEED_DISAGGREGATION_HEARTBEAT_MAX_FAILURE.get(), 1
                ),
            ),
        )
    raise NotImplementedError(
        f"the Rust engine host has no {server_args.disaggregation_mode} peer"
    )


def kv_bootstrap_address(server_args) -> tuple[str, int]:
    """Where a prefill deployment's KV bootstrap server listens: on its first
    node (``--dist-init-addr``'s host, else this host) at
    ``--disaggregation-bootstrap-port``. Its ranks register there, and a
    frontend sends the decode side there with each request."""
    if server_args.dist_init_addr:
        host = resolve_host(split_host_port(server_args.dist_init_addr)[0])
        # A loopback rendezvous (a one-node deployment) is no address for a
        # decode on another host: declare this host's routable IP instead
        # (TOKENSPEED_HOST_IP when set). The bootstrap server binds every
        # address, so the ranks still register.
        if ipaddress.ip_address(host.split("%", 1)[0]).is_loopback:
            host = get_ip()
    else:
        host = get_ip()
    return host, server_args.disaggregation_bootstrap_port


def _prefill_settings(
    server_args, kv_args: KVArgs, topology: PDParallelTopology, local_ip: str
) -> PrefillSettings:
    """A Prefill rank's settings and bootstrap registration."""
    bootstrap_ip, bootstrap_port = kv_bootstrap_address(server_args)
    wire_layout = kv_args.wire_layout.to_wire_bytes()
    payload = {
        "role": "Prefill",
        "world_size": topology.world_size,
        "dp_size": topology.dp_size,
        "pp_size": topology.pp_size,
        "cache_fields_by_stage": [
            list(stage) for stage in kv_args.cache_fields_by_stage
        ],
        "rank_ip": local_ip,
        "engine_rank": topology.global_rank,
        "cache_layout": wire_layout.decode("ascii"),
        # What a Decode rank must do before it allocates a request's
        # destination, and how this rank's peer admits requests.
        "epd_admission": server_args.epd_admission_max_waiting is not None,
        "decode_allocation_policy": server_args.disaggregation_decode_allocation_policy,
    }
    # Stage-major, so Decode counts pp*tp distinct completions with PP.
    status_rank = topology.pp_rank * topology.tp_size + topology.tp_rank
    schedule = kv_args.cache_producer_schedule
    return PrefillSettings(
        status_rank=status_rank,
        bootstrap_url=f"http://{join_host_port(bootstrap_ip, bootstrap_port)}/route",
        bootstrap_payload=json.dumps(payload),
        bootstrap_timeout_s=float(
            envs.TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get()
        ),
        failed_session_ttl_s=float(
            max(envs.TOKENSPEED_DISAGGREGATION_FAILED_SESSION_TTL.get(), 0)
        ),
        transfer_workers=envs.TOKENSPEED_DISAGGREGATION_QUEUE_SIZE.get(),
        layout=kv_args.cache_layout.to_wire_bytes(),
        wire_layout=wire_layout,
        arena_base=kv_args.kv_data_ptr,
        tp_size=topology.tp_size,
        tp_rank=topology.tp_rank,
        pp_rank=topology.pp_rank,
        fields_by_stage=tuple(tuple(stage) for stage in kv_args.cache_fields_by_stage),
        fields_by_step=schedule.fields_by_step if schedule is not None else (),
    )
