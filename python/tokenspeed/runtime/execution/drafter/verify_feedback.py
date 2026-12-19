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

"""Completed confidence feedback keyed by request lifetime and generation."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass
class _RequestFeedback:
    request_id: object
    epoch: int
    generation: int
    completed: dict[int, tuple[float, ...]] = field(default_factory=dict)
    contexts: dict[int, int] = field(default_factory=dict)
    greedy: bool = False


@dataclass(frozen=True)
class FeedbackSnapshot:
    slot: int
    epoch: int
    generation: int


@dataclass(frozen=True)
class VerifyOutcome:
    accepted_length: int
    verified_width: int
    ended: bool
    greedy: bool


@dataclass(frozen=True)
class VerifyFeedbackBatch:
    scores: Sequence[Sequence[float]]
    context_lengths: Sequence[int]
    outcomes: Sequence[VerifyOutcome] | None = None


def _probability(logit: float) -> float:
    value = math.exp(-abs(logit))
    return 1 / (1 + value) if logit >= 0 else value / (1 + value)


class _AcceptanceCalibration:
    """Online conditional acceptance calibration, separate for greedy and sampling.

    Only attempted draft positions supply Bernoulli outcomes. A cut at the
    verify boundary is right-censored, not a rejection.
    """

    def __init__(self, width: int):
        self.stats = {
            greedy: [[0.0, 0.0, 0.0, 32.0] for _ in range(width)]
            for greedy in (False, True)
        }

    def observe(self, rows: Sequence[tuple[Sequence[float], VerifyOutcome]]) -> None:
        # Decay per completed observation batch, not per request, to avoid
        # overweighting the last row in a large batch.
        for greedy in (False, True):
            counts = [[0.0, 0.0, 0.0] for _ in self.stats[greedy]]
            for scores, outcome in rows:
                if outcome.ended or outcome.greedy != greedy:
                    continue
                accepted, width = outcome.accepted_length, outcome.verified_width
                if not 1 <= accepted <= width <= len(scores) + 1:
                    continue
                for pos in range(min(accepted, width - 1)):
                    counts[pos][0] += 1
                    counts[pos][1] += _probability(scores[pos])
                    counts[pos][2] += pos < accepted - 1
            for stats, new in zip(self.stats[greedy], counts, strict=True):
                if new[0]:
                    for j in range(3):
                        stats[j] = 0.95 * stats[j] + new[j]
                    stats[3] *= 0.95

    def apply(self, scores: Sequence[float], *, greedy: bool) -> tuple[float, ...]:
        calibrated = []
        for raw, (count, predicted, observed, prior) in zip(
            scores, self.stats[greedy], strict=True
        ):
            p = _probability(raw)
            # The neutral shrinkage decays as evidence arrives. The monotone
            # transform matches the observed conditional mean
            # without losing the ranking within each draft position.
            if observed < predicted:
                p *= (observed + prior) / (predicted + prior)
            elif observed > predicted:
                p += (1 - p) * (observed - predicted) / (count - predicted + prior)
            p = min(max(p, 1e-6), 1 - 1e-6)
            calibrated.append(math.log(p / (1 - p)))
        return tuple(calibrated)


class VerifyFeedback:
    def __init__(self, *, draft_width: int, calibrate_acceptance: bool = False):
        if type(draft_width) is not int or draft_width < 1:
            raise ValueError("draft_width must be positive")
        self.draft_width = draft_width
        self.slots: dict[int, _RequestFeedback] = {}
        self.active: tuple[int, ...] = ()
        self.epoch = 0
        self.calibration = (
            _AcceptanceCalibration(draft_width) if calibrate_acceptance else None
        )

    def prepare(
        self, request_ids: Sequence[object], slots: Sequence[int], *, num_extends: int
    ) -> None:
        if len(request_ids) != len(slots) or len(set(slots)) != len(slots):
            raise ValueError("request identities and unique slots must align")
        if not 0 <= num_extends <= len(slots) or any(slot < 0 for slot in slots):
            raise ValueError("invalid extend count or slot")
        self.active = tuple(slots)
        for row, (request_id, slot) in enumerate(zip(request_ids, slots, strict=True)):
            previous = self.slots.get(slot)
            if (
                previous is None
                or previous.request_id != request_id
                or row < num_extends
            ):
                self.epoch += 1
                self.slots[slot] = _RequestFeedback(request_id, self.epoch, 0)
            else:
                previous.generation += 1
                previous.completed = {
                    g: scores
                    for g, scores in previous.completed.items()
                    if g
                    >= previous.generation - (3 if self.calibration is not None else 2)
                }

                previous.contexts = {
                    g: length
                    for g, length in previous.contexts.items()
                    if g >= previous.generation - 2
                }

    def snapshot(self) -> tuple[FeedbackSnapshot, ...]:
        return tuple(
            FeedbackSnapshot(slot, self.slots[slot].epoch, self.slots[slot].generation)
            for slot in self.active
        )

    def publish(
        self,
        snapshot: Sequence[FeedbackSnapshot],
        scores: Sequence[Sequence[float]],
        *,
        context_lengths: Sequence[int] | None = None,
        outcomes: Sequence[VerifyOutcome] | None = None,
    ) -> None:
        """Publish only after the associated device-to-host copy has completed."""
        if len(snapshot) != len(scores):
            raise ValueError("feedback rows do not match their captured identities")
        if context_lengths is not None and (
            len(context_lengths) != len(scores)
            or any(type(length) is not int or length < 1 for length in context_lengths)
        ):
            raise ValueError("feedback context lengths must be positive and aligned")
        if outcomes is not None and len(outcomes) != len(scores):
            raise ValueError("verification outcomes must align with feedback")
        observations = []
        for index, (identity, row) in enumerate(zip(snapshot, scores, strict=True)):
            current = self.slots.get(identity.slot)
            if (
                current is None
                or current.epoch != identity.epoch
                or not current.generation - 2
                <= identity.generation
                <= current.generation
                or identity.generation in current.completed
            ):
                continue
            if len(row) != self.draft_width or any(not math.isfinite(v) for v in row):
                continue
            if self.calibration is not None and outcomes is not None:
                outcome = outcomes[index]
                previous = current.completed.get(identity.generation - 1)
                if previous is not None:
                    observations.append((previous, outcome))
                current.greedy = outcome.greedy
            current.completed[identity.generation] = tuple(row)
            if context_lengths is not None:
                current.contexts[identity.generation] = context_lengths[index]

        if self.calibration is not None:
            self.calibration.observe(observations)

    def scores(self) -> tuple[tuple[float, ...], ...] | None:
        """Use exact N-2 per request; incomplete or stale feedback means fallback."""
        result = []
        for slot in self.active:
            current = self.slots[slot]
            scores = current.completed.get(current.generation - 2)
            if scores is None:
                return None
            result.append(
                scores
                if self.calibration is None
                else self.calibration.apply(scores, greedy=current.greedy)
            )
        return tuple(result) if result else None

    def partial_rows(self, safe_context_uppers):
        """Exact N-2 rows, or explicit unknown with a current admission's safe bound.

        Bounds for unknown rows come from immutable StopCriteria.token_limit+W,
        not a device readback or an old lifetime. Missing/invalid bounds retain
        the old full-step rejection. Unknown reward is NOT filled with a score.
        """
        if len(safe_context_uppers) != len(self.active):
            return None
        scores, force, lower, upper = [], [], [], []
        for slot, safe_upper in zip(self.active, safe_context_uppers, strict=True):
            current = self.slots[slot]
            row = current.completed.get(current.generation - 2)
            length = current.contexts.get(current.generation - 2)
            if row is not None and (
                len(row) != self.draft_width or not all(math.isfinite(v) for v in row)
            ):
                return None
            if row is not None and length is not None:
                if type(length) is not int or length <= 0:
                    return None
                scores.append(
                    row
                    if self.calibration is None
                    else self.calibration.apply(row, greedy=current.greedy)
                )
                force.append(False)
                lower.append(length)
                upper.append(length + 2 * (self.draft_width + 1))
            else:
                if type(safe_upper) is not int or not 0 < safe_upper < (1 << 24):
                    return None
                scores.append(None)
                force.append(True)
                lower.append(1)
                upper.append(safe_upper)
        return tuple(scores), tuple(force), (min(lower), max(upper))

    def context_bounds(self) -> tuple[int, int] | None:
        """Bound current contexts from N-2 lengths without a device readback.

        At most the full verify width can be committed per intervening round.
        Retraction/state import must invalidate this history before reuse.
        """
        lengths = []
        for slot in self.active:
            current = self.slots[slot]
            length = current.contexts.get(current.generation - 2)
            if length is None:
                return None
            lengths.append(length)
        if not lengths:
            return None
        return min(lengths), max(lengths) + 2 * (self.draft_width + 1)

    def invalidate(self) -> None:
        self.slots.clear()
        self.active = ()
        if self.calibration is not None:
            self.calibration = _AcceptanceCalibration(self.draft_width)
