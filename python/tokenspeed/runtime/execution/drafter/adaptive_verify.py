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

"""Host policy, completed feedback and cost lookup shared by block drafters."""

import os
import socket
import tempfile
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import (
    VerifyCostTable,
)
from tokenspeed.runtime.execution.drafter.verify_feedback import (
    FeedbackSnapshot,
    VerifyFeedback,
)

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


@dataclass(frozen=True)
class VerifyBudgetPacket:
    round_id: int
    actual_bs: int
    scores: tuple[tuple[float, ...] | None, ...] | None
    context_bounds: tuple[int, int] | None
    policy_ms: float = 0.0
    force_full_width: tuple[bool, ...] | None = None
    live: tuple[float, ...] | None = None


@dataclass(frozen=True)
class VerifyBudgetBatch:
    """Borrowed rank-major packet views, valid until the next exchange."""

    sizes: np.ndarray
    bounds: np.ndarray
    scores: np.ndarray
    costs: np.ndarray
    ready: bool
    force_full_width: np.ndarray | None = None
    live: np.ndarray | None = None


class VerifyBudgetTransport(ABC):
    """Fixed-size packet exchange; scheduler ticks are checked by every peer.

    The caller owns the process group. Packet storage is CPU scratch.
    """

    # The compact Gloo format carries only bounds, tick, scores and veto.
    # Timed transports also exchange arrival, policy cost and optional reservations.
    timed = True

    def __init__(self, *, group: "ProcessGroup", max_bs: int, draft_width: int):
        import torch
        import torch.distributed as dist

        self.group = group
        self.max_bs = max_bs
        self.draft_width = draft_width
        self.count_base = 1 << max_bs.bit_length()
        self.tick_modulus = (1 << 24) // self.count_base
        if self.tick_modulus < 2:
            raise ValueError("verification request capacity leaves no tick bits")
        self.partial_feedback = (
            self.timed
            and os.environ.get("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK", "0") == "1"
        )
        self.live_fields = 0
        if self.partial_feedback and int(
            os.environ.get("TOKENSPEED_VERIFY_LIVE_POLICY", "0")
        ):
            from tokenspeed.runtime.execution.drafter.verify_live import FIELDS

            self.live_fields = FIELDS
        if self.timed:
            flags = [None] * dist.get_world_size(group)
            signature = self.partial_feedback, self.live_fields
            if self.live_fields:
                signature += ("multi-bs-bucket-ema-v2",)
            dist.all_gather_object(flags, signature, group=group)
            if any(flag != signature for flag in flags):
                raise ValueError("partial feedback wire contracts disagree")
        size = 6 + max_bs * draft_width + self.live_fields
        if self.timed:
            size += 3 + (max_bs if self.partial_feedback else 0)
        self.packet = torch.empty(size, dtype=torch.float32, device="cpu")
        self.peers = torch.empty(
            (dist.get_world_size(group), size), dtype=torch.float32, device="cpu"
        )
        self.packet_view = self.packet.numpy()
        self.peers_view = self.peers.numpy()
        self.gather_buffer = self.peers.flatten()
        self.score_view = self.peers_view[:, 3 : 3 + max_bs * draft_width].reshape(
            -1, max_bs, draft_width
        )
        score_end = 3 + max_bs * draft_width
        self.force_view = (
            self.peers_view[:, score_end : score_end + max_bs]
            if self.partial_feedback
            else None
        )
        self.bulk_known_encode = (
            self.partial_feedback
            and os.environ.get("TOKENSPEED_VERIFY_BULK_KNOWN_ENCODE") == "1"
        )
        self.force_scratch = (
            np.empty(self.force_view.shape, dtype=np.bool_)
            if self.bulk_known_encode
            else None
        )
        self.arrival_view = (
            self.packet_view[-6:-4].view(np.uint64) if self.timed else None
        )
        self.peer_arrivals = (
            self.peers_view[:, -6:-4].view(np.uint64).reshape(-1)
            if self.timed
            else None
        )
        self.wait_before_last_ns = 0

    def exchange(self, packet: VerifyBudgetPacket) -> tuple[VerifyBudgetPacket, ...]:
        self._exchange(packet, control=(0, 0, 0))
        return self._read_packets(packet)

    def exchange_admitted(
        self,
        packet: VerifyBudgetPacket,
        *,
        native_required: bool,
        variant_id: int,
        graph_bs: int,
        trace: dict | None = None,
    ) -> tuple[tuple[VerifyBudgetPacket, ...], int] | None:
        """Agree veto, variant, graph batch and feedback in one collective.

        An idle replica supplies variant -1; only live variants constrain the
        common replay. Every rank executes this exact exchange even on veto.
        """
        variant = self._admit(
            packet,
            native_required=native_required,
            variant_id=variant_id,
            graph_bs=graph_bs,
            trace=trace,
        )
        if variant is None:
            return None
        if self.partial_feedback:
            raise ValueError("partial feedback requires the TP1 numeric batch path")
        return self._read_packets(packet), variant

    def exchange_admitted_batch(
        self, packet, *, native_required, variant_id, graph_bs, trace=None
    ) -> tuple[VerifyBudgetBatch, int] | None:
        """TP1 path: consume rank-major numeric views without Python row objects."""
        if not self.timed:
            raise ValueError("numeric batches require timed verification packets")
        variant = self._admit(
            packet,
            native_required=native_required,
            variant_id=variant_id,
            graph_bs=graph_bs,
            trace=trace,
        )
        if variant is None:
            return None
        sizes = self.peers_view[:, 2].astype(np.int64) % self.count_base
        if np.any(sizes > self.max_bs):
            raise ValueError("verification transport request count exceeds capacity")
        costs = self.peers_view[:, -4]
        if not np.isfinite(costs).all() or np.any(costs < 0):
            raise ValueError("invalid verification transport policy cost")
        bounds = self.peers_view[:, :2]
        ready = bool(np.isfinite(bounds).all() and np.isfinite(self.score_view).all())
        force = None
        if self.partial_feedback:
            ready = ready and self._partial_wire_valid(sizes, bounds)
            if self.force_scratch is None:
                force = self.force_view.astype(np.bool_)
            else:
                np.not_equal(self.force_view, 0, out=self.force_scratch)
                force = self.force_scratch
        return (
            VerifyBudgetBatch(
                sizes,
                bounds,
                self.score_view,
                costs,
                ready,
                force,
                (
                    self.peers_view[:, -6 - self.live_fields : -6]
                    if self.live_fields
                    else None
                ),
            ),
            variant,
        )

    def _admit(self, packet, *, native_required, variant_id, graph_bs, trace):
        self._exchange(
            packet, control=(int(native_required), variant_id, graph_bs), trace=trace
        )
        controls = self.peers_view[:, -3:]
        encoded = self.peers_view[:, 2].astype(np.int64)
        if np.any(encoded // self.count_base != packet.round_id % self.tick_modulus):
            raise ValueError("verification transport round mismatch")
        live_variants = controls[controls[:, 1] >= 0, 1]
        if (
            controls[:, 0].any()
            or not len(live_variants)
            or np.any(live_variants != live_variants[0])
            or np.any(controls[:, 2] != graph_bs)
        ):
            return None
        return int(live_variants[0])

    def _exchange(self, packet, *, control, trace=None):
        self.packet_view.fill(float("nan"))
        tick = packet.round_id % self.tick_modulus
        self.packet_view[2] = tick * self.count_base + packet.actual_bs
        if packet.actual_bs == 0:
            self.packet_view[:2] = 0
            self.packet_view[3:] = 0
        elif self.partial_feedback:
            self._encode_partial(packet)
        elif (
            0 < packet.actual_bs <= self.max_bs
            and packet.scores is not None
            and packet.context_bounds is not None
            and len(packet.scores) == packet.actual_bs
            and all(len(row) == self.draft_width for row in packet.scores)
        ):
            self.packet_view[:2] = packet.context_bounds
            # Zero unused score rows; malformed live rows remain NaN.
            if self.timed:
                self.packet_view[3 : 3 + self.max_bs * self.draft_width].fill(0)
            self.packet_view[3 : 3 + packet.actual_bs * self.draft_width] = np.asarray(
                packet.scores, dtype=np.float32
            ).ravel()
        if self.timed:
            if self.live_fields:
                self.packet_view[-6 - self.live_fields : -6] = packet.live or 0.0
            self.packet_view[-4] = packet.policy_ms
        self.packet_view[-3:] = control
        # Malformed local feedback stays NaN. Every rank must reach the collective.
        if not self.timed:
            self._gather()
            return
        arrival = perf_counter_ns()
        self.arrival_view[0] = arrival
        if trace is not None:
            trace["gather_start_ns"] = arrival
        self._gather()
        self.wait_before_last_ns = self._arrival_wait_ns(arrival)
        if trace is not None:
            trace["wait_before_last_ns"] = self.wait_before_last_ns
            trace["gather_end_ns"] = perf_counter_ns()

    def _encode_partial(self, packet):
        n = packet.actual_bs
        force = packet.force_full_width
        if force is None:
            force = (False,) * n
        bounds = packet.context_bounds
        if (
            not 0 < n <= self.max_bs
            or packet.scores is None
            or len(packet.scores) != n
            or len(force) != n
            or any(type(v) is not bool for v in force)
            or bounds is None
            or len(bounds) != 2
            or any(type(v) is not int or not 0 < v < (1 << 24) for v in bounds)
            or bounds[0] > bounds[1]
        ):
            return  # Leave NaN; ALL ranks still enter the exchange and reject.
        end = 3 + self.max_bs * self.draft_width
        payload = self.packet_view[3:end].reshape(self.max_bs, self.draft_width)
        payload.fill(0)
        self.packet_view[end : end + self.max_bs] = 0
        if (
            self.bulk_known_encode
            and not any(force)
            and all(
                isinstance(row, (tuple, list)) and len(row) == self.draft_width
                for row in packet.scores
            )
        ):
            try:
                payload[:n] = packet.scores
            except (ValueError, TypeError, OverflowError):
                # Use the original per-row conversion and error semantics.
                pass
            else:
                self.packet_view[:2] = bounds
                return
        for i, (row, unknown) in enumerate(zip(packet.scores, force, strict=True)):
            if unknown:
                if row is not None:
                    payload[i].fill(float("nan"))
                self.packet_view[end + i] = 1
            elif row is None or len(row) != self.draft_width:
                payload[i].fill(float("nan"))
            else:
                payload[i] = row
        self.packet_view[:2] = bounds

    def _partial_wire_valid(self, sizes, bounds):
        live = np.arange(self.max_bs)[None, :] < sizes[:, None]
        mask = self.force_view
        valid = ((mask == 0) | (mask == 1)).all()
        valid = valid and not np.any(mask[~live])
        valid = valid and np.all(self.score_view[(mask == 1) & live] == 0)
        valid = valid and np.all(bounds[sizes > 0, 0] > 0)
        valid = valid and np.all(bounds[sizes > 0, 0] <= bounds[sizes > 0, 1])
        valid = valid and np.all(bounds[sizes > 0] < (1 << 24))
        valid = valid and np.all(bounds == np.floor(bounds))
        return bool(valid)

    def _arrival_wait_ns(self, arrival: int) -> int:
        # Remote hosts do not share a monotonic clock.
        return 0

    @abstractmethod
    def _gather(self):
        """Fill the peer packet buffer in group-rank order."""

    def _read_packets(self, packet):
        tick = packet.round_id % self.tick_modulus
        result = []
        for row in self.peers_view:
            encoded = int(row[2])
            if encoded // self.count_base != tick:
                raise ValueError("verification transport round mismatch")
            n = encoded % self.count_base
            if not 0 <= n <= self.max_bs:
                raise ValueError(
                    "verification transport request count exceeds capacity"
                )
            values = row[3 : 3 + n * self.draft_width]
            ready = bool(np.isfinite(row[:2]).all() and np.isfinite(values).all())
            scores = (
                tuple(map(tuple, values.reshape(n, self.draft_width).tolist()))
                if ready
                else None
            )
            bounds = (int(row[0]), int(row[1])) if ready else None
            policy_ms = float(row[-4]) if self.timed else 0.0
            if self.timed and (not np.isfinite(policy_ms) or policy_ms < 0):
                raise ValueError("invalid verification transport policy cost")
            result.append(
                VerifyBudgetPacket(
                    packet.round_id, n, scores if ready else None, bounds, policy_ms
                )
            )
        return tuple(result)


class GlooVerifyBudgetTransport(VerifyBudgetTransport):
    timed = False

    def _gather(self):
        import torch.distributed as dist

        dist.all_gather_into_tensor(self.gather_buffer, self.packet, group=self.group)


class TimedGlooVerifyBudgetTransport(GlooVerifyBudgetTransport):
    timed = True


class LocalVerifyBudgetTransport(VerifyBudgetTransport):
    """Same-node fixed-size gather over Unix sockets.

    Only initialization uses the process group. The private listener is removed
    once every peer connects; the connected sockets own the session lifetime.
    Each exchange reads exactly one packet per peer and publishes one complete
    response before any next-round read, including on veto. No polling or
    shared-memory overwrite protocol is needed.
    """

    def __init__(self, *, group: "ProcessGroup", max_bs: int, draft_width: int):
        import torch.distributed as dist

        super().__init__(group=group, max_bs=max_bs, draft_width=draft_width)
        self.rank = dist.get_rank(group)
        size = dist.get_world_size(group)
        timeout = dist.default_pg_timeout.total_seconds()
        self.connections: list[socket.socket] = []
        directory = (
            tempfile.TemporaryDirectory(prefix="verify-", dir="/tmp")
            if self.rank == 0
            else None
        )
        listener = None
        try:
            address = [None]
            if directory is not None:
                address[0] = f"{directory.name}/gather"
                listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                listener.settimeout(timeout)
                listener.bind(address[0])
                listener.listen(size - 1)
            dist.broadcast_object_list(
                address, src=dist.get_global_rank(group, 0), group=group
            )
            if listener is not None:
                peers = {}
                for _ in range(size - 1):
                    conn, _ = listener.accept()
                    self.connections.append(conn)
                    conn.settimeout(timeout)
                    identity = bytearray(4)
                    self._receive(conn, memoryview(identity))
                    rank = int.from_bytes(identity, "little")
                    if not 0 < rank < size or rank in peers:
                        raise ValueError("invalid local verification peer")
                    peers[rank] = conn
                self.connections = [peers[r] for r in range(1, size)]
            else:
                conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.connections.append(conn)
                conn.settimeout(timeout)
                conn.connect(address[0])
                conn.sendall(self.rank.to_bytes(4, "little"))
        except BaseException:
            self.close()
            raise
        finally:
            if listener is not None:
                listener.close()
            if directory is not None:
                directory.cleanup()
        self.send_view = memoryview(self.packet_view).cast("B")
        self.receive_view = memoryview(self.peers_view).cast("B")
        self.row_views = [memoryview(row).cast("B") for row in self.peers_view]

    @staticmethod
    def _receive(conn, target):
        while target:
            count = conn.recv_into(target)
            if not count:
                raise ConnectionError("local verification peer disconnected")
            target = target[count:]

    def _gather(self):
        try:
            if self.rank == 0:
                self.peers_view[0] = self.packet_view
                for conn, row in zip(self.connections, self.row_views[1:], strict=True):
                    self._receive(conn, row)
                for conn in self.connections:
                    conn.sendall(self.receive_view)
            else:
                conn = self.connections[0]
                conn.sendall(self.send_view)
                self._receive(conn, self.receive_view)
        except OSError:
            self.close()
            raise

    def _arrival_wait_ns(self, arrival: int) -> int:
        return int(self.peer_arrivals.max()) - arrival

    def close(self):
        for conn in self.connections:
            conn.close()
        self.connections.clear()


class VerifyFeedbackCopy(Protocol):
    def is_ready(self) -> bool: ...
    def read(self) -> tuple[Sequence[Sequence[float]], Sequence[int]]: ...


@dataclass(frozen=True)
class VerifyDecision:
    query_capacity: int
    reason: str
    context_bounds: tuple[int, int] | None


class AdaptiveVerifyController:
    """Host policy and feedback only. Callers own allocation and graph replay."""

    def __init__(
        self,
        *,
        policy: VerifyBudgetPolicy,
        feedback: VerifyFeedback,
        costs: VerifyCostTable,
    ):
        self.policy = policy
        self.live = None
        self.by_bs = {}
        self.feedback = feedback
        self.costs = costs
        self.pending: list[tuple[tuple[FeedbackSnapshot, ...], VerifyFeedbackCopy]] = []
        self.round_id = 0
        self.online_policy_ms = 0.0
        self.safe_context_uppers = ()
        # Only timed packets contribute samples. Compact exchanges retain startup costs.
        self.policy_samples: deque[float] = deque(maxlen=32)

    def poll(self) -> None:
        while self.pending and self.pending[0][1].is_ready():
            snapshot, copy = self.pending.pop(0)
            scores, contexts = copy.read()
            if contexts and all(length > 0 for length in contexts):
                self.feedback.publish(snapshot, scores, context_lengths=contexts)
                if (
                    len(snapshot) in self.by_bs
                    and getattr(copy, "commits", None) is not None
                    and all(
                        (cur := self.feedback.slots.get(s.slot)) is not None
                        and cur.epoch == s.epoch
                        and 0 <= cur.generation - s.generation <= 2
                        for s in snapshot
                    )
                ):
                    self.by_bs[len(snapshot)].observe(
                        copy.scores.numpy(), copy.commits.numpy()
                    )

    def prepare_requests(
        self, request_ids: Sequence[object], slots: Sequence[int], *, num_extends: int
    ) -> None:
        self.safe_context_uppers = ()
        self.poll()
        self.feedback.prepare(request_ids, slots, num_extends=num_extends)

    def enqueue(
        self, snapshot: tuple[FeedbackSnapshot, ...], copy: VerifyFeedbackCopy
    ) -> None:
        self.pending.append((snapshot, copy))

    def invalidate(self) -> None:
        # In-flight copies keep their storage until ready; stale epochs cannot publish.
        self.feedback.invalidate()
        self.safe_context_uppers = ()
        self.online_policy_ms = 0.0
        self.policy_samples.clear()
        for live in self.by_bs.values():
            live.reset()

    def can_pack(self, *, graph_bs: int, replay_variant: str) -> bool:
        """Whether any measured context could beat native, even at equal reward."""
        if graph_bs in self.by_bs and replay_variant == "default":
            return self.policy.enabled and graph_bs >= self.policy.min_batch_size
        overhead = self.costs.policy_ms(replay_variant)
        if (
            overhead is None
            or not self.policy.enabled
            or graph_bs < self.policy.min_batch_size
        ):
            return False
        full = graph_bs * self.policy.verify_width
        return any(
            q < full
            and (step_ms + overhead) * (1 + self.policy.min_gain)
            < profile.native_step_ms
            for profile in self.costs.profiles(replay_variant)
            if profile.batch_size == graph_bs
            for q, step_ms in profile.adaptive_step_ms
        )

    def select(
        self,
        packets: Sequence[VerifyBudgetPacket] | VerifyBudgetBatch,
        *,
        graph_bs: int,
        rank_sizes: Sequence[int],
        reward_indices: Sequence[int],
        replay_variant: str,
    ) -> VerifyDecision:
        full = graph_bs * self.policy.verify_width
        if isinstance(packets, VerifyBudgetBatch):
            if not packets.ready or not packets.sizes.any():
                return VerifyDecision(full, "feedback_unavailable", None)
            active = packets.bounds[packets.sizes > 0]
            bounds = int(active[:, 0].min()), int(active[:, 1].max())
            observed = float(packets.costs.max())
        else:
            ready = len(packets) == len(rank_sizes) and all(
                p.actual_bs == n
                and p.scores is not None
                and p.context_bounds is not None
                for p, n in zip(packets, rank_sizes, strict=True)
            )
            if not ready:
                return VerifyDecision(full, "feedback_unavailable", None)
            active = [p.context_bounds for p in packets if p.actual_bs]
            if not active:
                return VerifyDecision(full, "feedback_unavailable", None)
            bounds = min(b[0] for b in active), max(b[1] for b in active)
            observed = max(p.policy_ms for p in packets)
        measured = self.costs.lookup(
            replay_variant,
            batch_size=graph_bs,
            min_context=bounds[1],
            max_context=bounds[1],
        )
        if measured is None:
            return VerifyDecision(full, "uncalibrated", bounds)
        profile, overhead = measured
        # Packets report local work with same-host arrival wait removed.
        # Take the maximum remaining cost, not the maximum barrier wall time.
        if observed > 0:
            self.policy_samples.append(observed)
        # Three rounds are the minimum for a median to reject one outlier.
        if len(self.policy_samples) >= 3:
            overhead = max(overhead, median(self.policy_samples))
        if (
            self.live is not None
            and graph_bs == self.live.bs
            and replay_variant == "default"
            and isinstance(packets, VerifyBudgetBatch)
            and packets.live is not None
            and packets.force_full_width is not None
            and (packets.sizes == graph_bs).all()
            and self.policy.enabled
            and self.policy.min_batch_size <= graph_bs
        ):
            q, reason = self.live.select(
                packets, profile, overhead, self.policy.min_gain
            )
            return VerifyDecision(q, reason, bounds)
        if isinstance(packets, VerifyBudgetBatch):
            selected = (
                self.policy.select_partial
                if packets.force_full_width is not None
                else self.policy.select_array
            )(
                packets.scores,
                packets.sizes,
                graph_batch_size=graph_bs,
                native_step_ms=profile.native_step_ms,
                adaptive_step_ms=dict(profile.adaptive_step_ms),
                policy_ms=overhead,
                **(
                    {"force_full_width": packets.force_full_width}
                    if packets.force_full_width is not None
                    else {}
                ),
            )
        else:
            selected = self.policy.select_distributed(
                [packets[i].scores for i in reward_indices],
                graph_batch_size=graph_bs,
                native_step_ms=profile.native_step_ms,
                adaptive_step_ms=dict(profile.adaptive_step_ms),
                policy_ms=overhead,
            )
        reason = "packed" if selected != full else "full"
        if (
            selected == full
            and isinstance(packets, VerifyBudgetBatch)
            and packets.force_full_width is not None
            and packets.force_full_width.any()
        ):
            if self.policy.average_feedback:
                if packets.force_full_width.sum() == packets.sizes.sum():
                    reason = "no_peer_feedback"
                return VerifyDecision(selected, reason, bounds)
            anchors = (
                np.full(len(packets.sizes), graph_bs)
                if self.policy.reserve_padding_anchors
                else packets.sizes
            )
            minimum = anchors + packets.force_full_width.sum(1) * (
                self.policy.verify_width - 1
            )
            tiers = [q for q, _ in profile.adaptive_step_ms if q < full]
            if tiers and all(np.any(minimum > q) for q in tiers):
                reason = "partial_capacity_full"
        return VerifyDecision(selected, reason, bounds)

    def agree(
        self,
        transport: VerifyBudgetTransport,
        *,
        actual_bs: int,
        graph_bs: int,
        rank_sizes: Sequence[int],
        reward_indices: Sequence[int],
        replay_variant: str,
    ) -> VerifyDecision:
        packets = transport.exchange(self.local_packet(actual_bs))
        self.round_id += 1
        return self.select(
            packets,
            graph_bs=graph_bs,
            rank_sizes=rank_sizes,
            reward_indices=reward_indices,
            replay_variant=replay_variant,
        )

    def local_packet(self, actual_bs: int) -> VerifyBudgetPacket:
        if self.safe_context_uppers and actual_bs:
            partial = self.feedback.partial_rows(self.safe_context_uppers)
            if partial is not None:
                scores, force, bounds = partial
                return VerifyBudgetPacket(
                    self.round_id,
                    actual_bs,
                    scores,
                    bounds,
                    self.online_policy_ms,
                    force,
                )
        return VerifyBudgetPacket(
            self.round_id,
            actual_bs,
            self.feedback.scores(),
            self.feedback.context_bounds(),
            self.online_policy_ms,
        )
