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

from collections.abc import Sequence
from dataclasses import dataclass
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
    scores: tuple[tuple[float, ...], ...] | None
    context_bounds: tuple[int, int] | None


class GlooVerifyBudgetTransport:
    """One fixed-size all-gather; scheduler ticks are checked by every peer.

    The caller owns the process group. The transport owns only CPU scratch.
    """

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
        size = 6 + max_bs * draft_width
        self.packet = torch.empty(size, dtype=torch.float32, device="cpu")
        self.peers = torch.empty(
            (dist.get_world_size(group), size), dtype=torch.float32, device="cpu"
        )
        self.packet_view = self.packet.numpy()
        self.peers_view = self.peers.numpy()
        self.gather_buffer = self.peers.flatten()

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
    ) -> tuple[tuple[VerifyBudgetPacket, ...], int] | None:
        """Agree veto, variant, graph batch and feedback in one collective.

        An idle replica supplies variant -1; only live variants constrain the
        common replay. Every rank executes this exact exchange even on veto.
        """
        self._exchange(packet, control=(int(native_required), variant_id, graph_bs))
        controls = self.peers_view[:, -3:]
        # Validate the tick even on veto, before returning to native.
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
        return self._read_packets(packet), int(live_variants[0])

    def _exchange(self, packet, *, control):
        import torch.distributed as dist

        self.packet_view.fill(float("nan"))
        tick = packet.round_id % self.tick_modulus
        self.packet_view[2] = tick * self.count_base + packet.actual_bs
        if packet.actual_bs == 0:
            self.packet_view[:2] = 0
            self.packet_view[3:] = 0
        elif (
            0 < packet.actual_bs <= self.max_bs
            and packet.scores is not None
            and packet.context_bounds is not None
            and len(packet.scores) == packet.actual_bs
            and all(len(row) == self.draft_width for row in packet.scores)
        ):
            self.packet_view[:2] = packet.context_bounds
            self.packet_view[3 : 3 + packet.actual_bs * self.draft_width] = np.asarray(
                packet.scores, dtype=np.float32
            ).ravel()
        self.packet_view[-3:] = control
        # Malformed local feedback stays NaN. Every rank must reach the collective.
        dist.all_gather_into_tensor(self.gather_buffer, self.packet, group=self.group)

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
            result.append(
                VerifyBudgetPacket(
                    packet.round_id, n, scores if ready else None, bounds
                )
            )
        return tuple(result)


class VerifyFeedbackCopy(Protocol):
    def is_ready(self) -> bool: ...
    def read(self) -> tuple[Sequence[Sequence[float]], Sequence[int]]: ...


@dataclass(frozen=True)
class VerifyDecision:
    query_capacity: int
    reason: str
    context_bounds: tuple[int, int] | None


class AdaptiveVerifyController:
    """Host policy and feedback only; callers own allocation and graph replay."""

    def __init__(
        self,
        *,
        policy: VerifyBudgetPolicy,
        feedback: VerifyFeedback,
        costs: VerifyCostTable,
    ):
        self.policy = policy
        self.feedback = feedback
        self.costs = costs
        self.pending: list[tuple[tuple[FeedbackSnapshot, ...], VerifyFeedbackCopy]] = []
        self.round_id = 0

    def poll(self) -> None:
        while self.pending and self.pending[0][1].is_ready():
            snapshot, copy = self.pending.pop(0)
            scores, contexts = copy.read()
            if contexts and all(length > 0 for length in contexts):
                self.feedback.publish(snapshot, scores, context_lengths=contexts)

    def prepare_requests(
        self, request_ids: Sequence[object], slots: Sequence[int], *, num_extends: int
    ) -> None:
        self.poll()
        self.feedback.prepare(request_ids, slots, num_extends=num_extends)

    def enqueue(
        self, snapshot: tuple[FeedbackSnapshot, ...], copy: VerifyFeedbackCopy
    ) -> None:
        self.pending.append((snapshot, copy))

    def invalidate(self) -> None:
        # In-flight copies keep their storage until ready; stale epochs cannot publish.
        self.feedback.invalidate()

    def can_pack(self, *, graph_bs: int, replay_variant: str) -> bool:
        """Whether any measured context could beat native, even at equal reward."""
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
        packets: Sequence[VerifyBudgetPacket],
        *,
        graph_bs: int,
        rank_sizes: Sequence[int],
        reward_indices: Sequence[int],
        replay_variant: str,
    ) -> VerifyDecision:
        full = graph_bs * self.policy.verify_width
        ready = len(packets) == len(rank_sizes) and all(
            p.actual_bs == n and p.scores is not None and p.context_bounds is not None
            for p, n in zip(packets, rank_sizes, strict=True)
        )
        if not ready:
            return VerifyDecision(full, "feedback_unavailable", None)
        active = [p.context_bounds for p in packets if p.actual_bs]
        if not active:
            return VerifyDecision(full, "feedback_unavailable", None)
        bounds = min(b[0] for b in active), max(b[1] for b in active)
        measured = self.costs.lookup(
            replay_variant,
            batch_size=graph_bs,
            min_context=bounds[1],
            max_context=bounds[1],
        )
        if measured is None:
            return VerifyDecision(full, "uncalibrated", bounds)
        profile, overhead = measured
        selected = self.policy.select_distributed(
            [packets[i].scores for i in reward_indices],
            graph_batch_size=graph_bs,
            native_step_ms=profile.native_step_ms,
            adaptive_step_ms=dict(profile.adaptive_step_ms),
            policy_ms=overhead,
        )
        reason = "packed" if selected != full else "full"
        return VerifyDecision(selected, reason, bounds)

    def agree(
        self,
        transport: GlooVerifyBudgetTransport,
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
        return VerifyBudgetPacket(
            self.round_id,
            actual_bs,
            self.feedback.scores(),
            self.feedback.context_bounds(),
        )
