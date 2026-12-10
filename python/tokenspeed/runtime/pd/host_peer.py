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
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tokenspeed_kernel.platform import current_platform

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
    from tokenspeed.runtime.pd.factory import KVArgs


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
        failed_session_ttl_s: How long a session whose transfer failed
            fails fast; 0 disables.
        transfer_workers: Transfer worker threads.
        write_timeout_s: How long one write task may run before its worker
            counts as lost: creating or registering an engine, the copy calls
            and releasing the engine are included, each copy call that
            returns restarts the budget, and queueing for another writer's
            sender replacement is excluded; 0 disables the bound.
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
    write_timeout_s: float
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
            from publication until KV arrival; cancellation still fences remote writes,
            and a failed receive still unfenced after another such wait revokes the
            transfer engine.
        pinned_timeout_s: How long a failed receive's room may wait for its
            cancellation acknowledgments before it counts in the pinned-rooms
            gauge; the rank logs it when no fence can retire it. The first
            acknowledgment from each Prefill target restarts the room's clock;
            0 disables the bound.
        retirement_timeout_s: Optional cancellation drain deadline; expiry fails
            the engine without releasing unfenced KV pages.
        heartbeat_interval_s: How often the Prefill nodes' health is checked.
        heartbeat_max_failures: Failed checks after which a node is lost.
    """

    arena_base: int
    layout: bytes
    tp_size: int
    tp_rank: int
    waiting_timeout_s: float
    pinned_timeout_s: float
    retirement_timeout_s: float | None
    heartbeat_interval_s: float
    heartbeat_max_failures: int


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


def _strict_env_int(name: str, value: int) -> int:
    """The raw setting when it is set, parsed once; a malformed bound must
    fail startup, not select the field's default."""
    raw = os.environ.get(name)
    if raw is not None:
        try:
            return int(raw)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    return value


def _strict_env_float(name: str, value: float) -> float:
    """Reject a set environment value the float parser replaced with its
    default, and any non-finite value. A set value is returned as parsed, not
    as the field's fallback."""
    raw = os.environ.get(name)
    if raw is not None:
        try:
            parsed = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
        if not math.isfinite(parsed):
            raise ValueError(f"{name} must be finite, got {raw!r}")
        return parsed
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _env_int(field, name: str) -> int:
    """The field's value, parsed from the raw setting before the field's own
    parser can log the fallback default it would select."""
    return _strict_env_int(name, 0 if name in os.environ else field.get())


def _env_float(field, name: str) -> float:
    """The field's value, parsed from the raw setting before the field's own
    parser can log the fallback default it would select."""
    return _strict_env_float(name, 0.0 if name in os.environ else field.get())


def _heartbeat_interval() -> float:
    """The Prefill health poll interval, with its two-second floor."""
    value = _env_float(
        envs.TOKENSPEED_DISAGGREGATION_HEARTBEAT_INTERVAL,
        "TOKENSPEED_DISAGGREGATION_HEARTBEAT_INTERVAL",
    )
    if value < 0:
        raise ValueError(
            "TOKENSPEED_DISAGGREGATION_HEARTBEAT_INTERVAL must be >= 0, "
            f"got {value:g}"
        )
    return max(value, 2.0)


def _heartbeat_max_failures() -> int:
    """Failed Prefill health checks in a row before a node counts as lost."""
    value = _env_int(
        envs.TOKENSPEED_DISAGGREGATION_HEARTBEAT_MAX_FAILURE,
        "TOKENSPEED_DISAGGREGATION_HEARTBEAT_MAX_FAILURE",
    )
    if value < 0:
        raise ValueError(
            "TOKENSPEED_DISAGGREGATION_HEARTBEAT_MAX_FAILURE must be >= 0, "
            f"got {value}"
        )
    return max(value, 1)


def _recovery_seconds(value: int, name: str, *, zero_meaning: str) -> float:
    """A recovery bound in seconds: a negative value is a configuration error
    rather than a second way to disable it. ``zero_meaning`` states what zero
    does in the error, so a rejected value is reported against its own bound.
    """
    if value < 0:
        raise ValueError(f"{name} must be >= 0 (0 {zero_meaning}), got {value}")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(
            f"{name} is out of range for a duration in seconds: {value}"
        ) from None


# The grace the pinned bound's default keeps over the waiting bound it must
# exceed: a revocation starts only after the waiting bound, and the pinned
# bound must give it time to start before the room is counted.
_PINNED_TIMEOUT_GRACE_S = 600.0


def _waiting_timeout() -> float:
    """The receive budget in seconds: a negative value is a configuration
    error rather than an immediate timeout."""
    return _recovery_seconds(
        _env_int(
            envs.TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT,
            "TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT",
        ),
        "TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT",
        zero_meaning="times out immediately",
    )


def _pinned_timeout(waiting_timeout_s: float) -> float:
    """The pinned bound: ``TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT``, else
    the waiting bound plus its grace, because a revocation starts only after
    the waiting bound and needs time to start before the pinned bound counts
    the room."""
    name = "TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT"
    # Unset (or set to None) derives the bound; a set value is parsed once by
    # the strict reader, before EnvInt could log its fallback default.
    if name not in os.environ:
        return waiting_timeout_s + _PINNED_TIMEOUT_GRACE_S
    return _recovery_seconds(
        _env_int(envs.TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT, name),
        name,
        zero_meaning="disables the bound",
    )


def _validate_pinned_timeout(
    protocol: str, waiting_timeout_s: float, pinned_timeout_s: float
) -> None:
    """On a transport whose revocation can fence its writers, the pinned bound
    must leave the revocation time to start after the waiting bound before the
    pinned bound counts the room."""
    if protocol == "rdma" and 0 < pinned_timeout_s <= waiting_timeout_s:
        raise ValueError(
            "TOKENSPEED_DISAGGREGATION_PINNED_TIMEOUT must exceed "
            f"TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT ({waiting_timeout_s:g}s) on "
            "rdma, so a revocation has time to start after the waiting bound before "
            "the pinned bound counts the room"
        )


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
    protocol = mooncake_protocol()
    settings = PeerSettings(
        library=mooncake_library(),
        local_ip=local_ip,
        protocol=protocol,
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
        waiting_timeout_s = _waiting_timeout()
        pinned_timeout_s = _pinned_timeout(waiting_timeout_s)
        _validate_pinned_timeout(protocol, waiting_timeout_s, pinned_timeout_s)
        heartbeat_interval_s = _heartbeat_interval()
        heartbeat_max_failures = _heartbeat_max_failures()
        return HostDecodePeer(
            outbox,
            settings,
            DecodeSettings(
                arena_base=kv_args.kv_data_ptr,
                layout=kv_args.cache_layout.to_wire_bytes(),
                tp_size=topology.tp_size,
                tp_rank=topology.tp_rank,
                waiting_timeout_s=waiting_timeout_s,
                pinned_timeout_s=pinned_timeout_s,
                retirement_timeout_s=server_args.disaggregation_retirement_timeout,
                heartbeat_interval_s=heartbeat_interval_s,
                heartbeat_max_failures=heartbeat_max_failures,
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
        bootstrap_timeout_s=_recovery_seconds(
            _env_int(
                envs.TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT,
                "TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT",
            ),
            "TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT",
            zero_meaning="times out immediately",
        ),
        failed_session_ttl_s=_recovery_seconds(
            _env_int(
                envs.TOKENSPEED_DISAGGREGATION_FAILED_SESSION_TTL,
                "TOKENSPEED_DISAGGREGATION_FAILED_SESSION_TTL",
            ),
            "TOKENSPEED_DISAGGREGATION_FAILED_SESSION_TTL",
            zero_meaning="disables the bound",
        ),
        transfer_workers=envs.TOKENSPEED_DISAGGREGATION_QUEUE_SIZE.get(),
        write_timeout_s=_recovery_seconds(
            _env_int(
                envs.TOKENSPEED_DISAGGREGATION_WRITE_TIMEOUT,
                "TOKENSPEED_DISAGGREGATION_WRITE_TIMEOUT",
            ),
            "TOKENSPEED_DISAGGREGATION_WRITE_TIMEOUT",
            zero_meaning="disables the bound",
        ),
        layout=kv_args.cache_layout.to_wire_bytes(),
        wire_layout=wire_layout,
        arena_base=kv_args.kv_data_ptr,
        tp_size=topology.tp_size,
        tp_rank=topology.tp_rank,
        pp_rank=topology.pp_rank,
        fields_by_stage=tuple(tuple(stage) for stage in kv_args.cache_fields_by_stage),
        fields_by_step=schedule.fields_by_step if schedule is not None else (),
    )
