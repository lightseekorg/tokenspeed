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

"""Versioned startup settings for a Decode Ready replica."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import msgspec

Port = Annotated[int, msgspec.Meta(ge=1, le=65535)]
Limit = Annotated[int, msgspec.Meta(ge=1, le=2**31 - 1)]
ByteLimit = Annotated[int, msgspec.Meta(ge=1, le=2**63 - 1)]


class ReadyPool(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    version: int
    control_port: Port
    peers: tuple[tuple[str, Port], ...]
    max_transfer_bytes: ByteLimit
    max_write_tasks: Annotated[int, msgspec.Meta(ge=1, le=4096)]
    max_pending_requests: Limit
    max_pending_bytes: ByteLimit
    max_admission_sessions: Limit
    max_admission_session_bytes: ByteLimit
    request_timeout_ms: Limit
    local_preference_ms: Annotated[int, msgspec.Meta(ge=0, le=1000)]
    max_output_messages: Limit = 64

    @classmethod
    def load(cls, path: str) -> ReadyPool:
        pool = msgspec.json.decode(Path(path).read_bytes(), type=cls)
        if pool.version != 1:
            raise ValueError(f"unknown Decode Ready config version {pool.version}")
        if not 1 <= len(pool.peers) <= 256 or len(set(pool.peers)) != len(pool.peers):
            raise ValueError("Decode Ready requires 1 to 256 distinct peer endpoints")
        if any(not host or len(host) > 253 for host, _ in pool.peers):
            raise ValueError("invalid Decode Ready peer hostname")
        if pool.transfer_share == 0:
            raise ValueError(
                "Decode Ready transfer budget must cover every pool member"
            )
        return pool

    @property
    def transfer_share(self) -> int:
        # Each replica can import and export at the same time on the same link.
        return self.max_transfer_bytes // (2 * len(self.peers))

    def port(self, rank: int) -> int:
        port = self.control_port + rank
        if not 1 <= port <= 65535:
            raise ValueError("Decode Ready control port plus rank exceeds port range")
        return port


def control_key() -> bytes:
    name = "TOKENSPEED_DECODE_READY_CONTROL_KEY"
    value = os.environ.get(name, "")
    if len(value) != 64 or any(char not in "0123456789abcdefABCDEF" for char in value):
        raise ValueError(f"{name} must contain 64 hexadecimal characters")
    return bytes.fromhex(value)


def prefill_idle_timeout_s() -> int:
    name = "TOKENSPEED_DECODE_PEER_PREFILL_IDLE_TIMEOUT_S"
    value = os.environ.get(name, "100")
    if (
        not value.isascii()
        or not value.isdecimal()
        or len(value) > 10
        or not 1 <= int(value) <= 2**31 - 1
    ):
        raise ValueError(f"{name} must be a positive 32-bit integer")
    return int(value)


@dataclass(frozen=True)
class ReadySettings:
    instance_id: str
    compatibility_id: str
    peers: tuple[tuple[str, int], ...]
    local_peers: tuple[tuple[str, int], ...]
    local_preference_ms: int
    execution_slots: int
    resident_slots: int
    idle_timeout_s: int
    max_transfer_bytes: int
    max_write_tasks: int
    max_pending_requests: int
    max_pending_bytes: int
    max_admission_sessions: int
    max_admission_session_bytes: int
    request_timeout_ms: int
    max_output_messages: int


@dataclass(frozen=True)
class _RankPolicy:
    leader: int
    identity: str
    retraction: str
    pool: ReadyPool | None
    fingerprint: str | None
    key_digest: bytes | None
    idle_timeout_s: int | None
    execution_slots: int
    resident_slots: int
    rank: int
    endpoint: tuple[str, int] | None


def _deployment_peers(reports: list[_RankPolicy]) -> tuple[tuple[str, int], ...]:
    """Use process-group membership to identify sibling attention replicas."""
    leaders = {report.leader for report in reports}
    replicas = [report for report in reports if report.rank == report.leader]
    if {report.rank for report in replicas} != leaders or len(replicas) != len(leaders):
        raise ValueError("Decode Ready requires one endpoint per replica leader")
    endpoints = tuple(report.endpoint for report in replicas)
    if any(endpoint is None for endpoint in endpoints) or len(set(endpoints)) != len(
        endpoints
    ):
        raise ValueError("Decode Ready replica endpoints must be distinct and present")
    return endpoints


def _replica_identity(reports: list[_RankPolicy], leader: int) -> str:
    # World-coordinated forwards and drain must follow the same mode on every
    # DP replica. Their request rosters and B/E capacities remain replica-local.
    first = reports[0]
    replicas = {}
    for report in reports:
        if (
            (report.pool is None) != (first.pool is None)
            or report.fingerprint != first.fingerprint
            or report.key_digest != first.key_digest
        ):
            raise ValueError("Decode Ready policy or capabilities differ across ranks")
        other = replicas.setdefault(report.leader, report)
        if (
            report.retraction != other.retraction
            or report.pool != other.pool
            or report.idle_timeout_s != other.idle_timeout_s
            or report.execution_slots != other.execution_slots
            or report.resident_slots != other.resident_slots
        ):
            raise ValueError("Decode Ready settings differ across TP ranks")
    return replicas[leader].identity


def settings_for_rank(args, peer, tokenizer, execution_slots, resident_slots):
    """Agree on the effective policy and instantiate one identity per attention replica."""
    import torch.distributed as dist

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    pool = peer.role_settings.ready_pool
    fingerprint = None
    idle = None
    if pool is not None:
        if not tokenizer.is_fast:
            raise ValueError(
                "Decode Ready requires a tokenizer with a serializable backend"
            )
        fingerprint = hashlib.sha256(
            json.dumps(
                [
                    peer.role_settings.ready_fingerprint,
                    sorted(pool.peers),
                    pool.max_transfer_bytes,
                    pool.local_preference_ms,
                    tokenizer.backend_tokenizer.to_str(),
                    tokenizer.special_tokens_map,
                    tokenizer.all_special_ids,
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        idle = prefill_idle_timeout_s()
    identity = uuid.uuid4().hex
    mapping = args.mapping
    endpoint = (
        (peer.settings.local_ip, peer.role_settings.ready_control_port)
        if pool is not None
        else None
    )
    local_peers = (endpoint,) if endpoint is not None else ()
    if args.emulate_rank_zero:
        if pool is not None and mapping.world_size > 1:
            raise ValueError(
                "Decode Ready requires physical peers for every mapped rank"
            )
    else:
        ranks = mapping.world_group if mapping.has_attn_dp else mapping.attn.tp_group
        if len(ranks) > 1:
            leader = mapping.attn.tp_group[0]
            report = _RankPolicy(
                leader,
                identity,
                args.decode_retraction_policy,
                pool,
                fingerprint,
                (
                    hashlib.sha256(peer.role_settings.ready_control_key).digest()
                    if pool is not None
                    else None
                ),
                idle,
                execution_slots,
                resident_slots,
                mapping.rank,
                endpoint,
            )
            group = process_group_manager.get_process_group("gloo", ranks)
            members = [None] * len(ranks)
            dist.all_gather_object(members, report, group=group)
            identity = _replica_identity(members, leader)
            if pool is not None:
                local_peers = _deployment_peers(members)
    if pool is None:
        return None
    if not set(local_peers).issubset(pool.peers):
        raise ValueError("Decode Ready pool must include every local replica endpoint")
    return ReadySettings(
        identity,
        fingerprint,
        pool.peers,
        local_peers,
        pool.local_preference_ms,
        execution_slots,
        resident_slots,
        idle,
        pool.transfer_share,
        pool.max_write_tasks,
        pool.max_pending_requests,
        pool.max_pending_bytes,
        pool.max_admission_sessions,
        pool.max_admission_session_bytes,
        pool.request_timeout_ms,
        pool.max_output_messages,
    )
