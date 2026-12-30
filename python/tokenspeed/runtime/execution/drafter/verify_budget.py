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

"""Host-side verification budget selection from measured graph-step costs.

The caller owns calibration and request feedback. No tensors, device readbacks,
or distributed operations belong in this policy.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


def _order_gains_protect_first_draft(
    cum: np.ndarray, valid_mask: np.ndarray
) -> np.ndarray:
    """Rank live position-0 first-draft gains ahead of deeper drafts, padded last."""
    ranks = cum.shape[0]
    is_first = np.arange(cum.shape[2])[None, None, :] == 0
    prio = np.where(
        valid_mask[:, :, None] & is_first,
        cum + 2.0,
        np.where(valid_mask[:, :, None], cum, -1.0),
    )
    order = np.argsort(-prio.reshape(ranks, -1), axis=1, kind="stable")
    return np.take_along_axis(cum.reshape(ranks, -1), order, axis=1)


@dataclass(frozen=True)
class VerifyBudgetPolicy:
    enabled: bool
    min_batch_size: int
    verify_width: int
    min_gain: float
    reserve_padding_anchors: bool = field(kw_only=True)
    # Kept optional solely so unmodified GPU/DSpark callers retain
    # unconstrained top-M ranking; Ascend factory callers pass it explicitly.
    protect_first_draft: bool = field(default=False, kw_only=True)
    average_feedback: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if type(self.protect_first_draft) is not bool:
            raise ValueError("protect_first_draft must be a boolean")
        if type(self.min_batch_size) is not int or self.min_batch_size < 1:
            raise ValueError("min_batch_size must be a positive integer")
        if type(self.verify_width) is not int or self.verify_width < 2:
            raise ValueError("verify_width must include an anchor and a draft token")
        if not math.isfinite(self.min_gain) or not 0 <= self.min_gain < 1:
            raise ValueError("min_gain must be finite and in [0, 1)")
        if type(self.reserve_padding_anchors) is not bool:
            raise ValueError("reserve_padding_anchors must be a boolean")

    def admits(self, *, batch_size: int, graph_batch_size: int | None) -> bool:
        """Check admission before reading scores or agreeing across TP ranks.

        Padded batches currently retain native verification. Their cost and
        reward cannot be inferred from a fully occupied graph measurement.
        """
        return (
            self.enabled
            and batch_size >= self.min_batch_size
            and graph_batch_size == batch_size
        )

    def select(
        self,
        scores: Sequence[Sequence[float]],
        *,
        graph_batch_size: int | None,
        native_step_ms: float,
        adaptive_step_ms: Mapping[int, float],
        policy_ms: float,
    ) -> int:
        """Return the physical query budget, including one anchor per request.

        Costs must represent this batch and the selected context bucket and
        include draft, verification, and sampling. Add separately measured host
        policy overhead through policy_ms. Startup wall-clock samples already
        include policy and agreement, so use policy_ms=0 for those samples.
        Missing measurements or non-finite feedback retain full width.
        Full width denotes native execution, not the adaptive full-width graph.
        """
        if not self.admits(batch_size=len(scores), graph_batch_size=graph_batch_size):
            return len(scores) * self.verify_width
        return self.select_distributed(
            (scores,),
            graph_batch_size=graph_batch_size,
            native_step_ms=native_step_ms,
            adaptive_step_ms=adaptive_step_ms,
            policy_ms=policy_ms,
        )

    def select_distributed(
        self,
        rank_scores: Sequence[Sequence[Sequence[float]]],
        *,
        graph_batch_size: int | None,
        native_step_ms: float,
        adaptive_step_ms: Mapping[int, float],
        policy_ms: float,
    ) -> int:
        """Choose a common per-rank capacity using the sum of rank rewards.

        Each rank allocates its own capacity among its own requests. Costs must
        measure the synchronized distributed step, not isolated rank execution.
        Real request counts may differ; padded rows contribute no reward.
        """
        if not rank_scores:
            raise ValueError("distributed verification requires rank scores")
        sizes = [len(scores) for scores in rank_scores]
        bs = max(sizes)
        padded = bs if graph_batch_size is None else graph_batch_size
        if padded < bs:
            raise ValueError("graph batch must cover every rank")
        full = padded * self.verify_width
        if not self.enabled or bs < self.min_batch_size or graph_batch_size is None:
            return full
        if any(
            len(row) != self.verify_width - 1
            for scores in rank_scores
            for row in scores
        ):
            raise ValueError("confidence width must match the draft window")
        if not math.isfinite(native_step_ms) or native_step_ms <= 0:
            return full
        if not math.isfinite(policy_ms) or policy_ms < 0:
            raise ValueError("policy cost must be finite and nonnegative")
        if any(
            not math.isfinite(v)
            for scores in rank_scores
            for row in scores
            for v in row
        ):
            return full
        for q, cost in adaptive_step_ms.items():
            if type(q) is not int or not padded <= q <= full:
                raise ValueError(
                    "query capacity must fit the active verification window"
                )
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("adaptive step costs must be finite and positive")

        # Costs describe the shared physical graph; rewards count only live
        # requests. DSpark reserves an anchor for every padded graph row, while
        # DFlash reserves anchors only for active requests (matching
        # verify_online.prefix_lengths). Idle ranks earn no reward.
        capacities = sorted((q for q in adaptive_step_ms if q != full), reverse=True)
        if not capacities:
            return full
        # Build all rank-local marginal prefix rewards in array operations.
        queries = np.asarray([*capacities, full])
        anchors = (
            np.full(len(sizes), padded)
            if self.reserve_padding_anchors
            else np.asarray(sizes)
        )
        budgets = queries[None, :] - anchors[:, None]
        rewards = np.full(len(queries), sum(sizes), dtype=np.float64)
        values = np.full((len(rank_scores), bs, self.verify_width - 1), -np.inf)
        for i, scores in enumerate(rank_scores):
            if len(scores):
                values[i, : len(scores)] = scores
        exp = np.exp(-np.abs(values))
        probabilities = np.where(values >= 0, 1 / (1 + exp), exp / (1 + exp))
        cum = np.cumprod(probabilities, axis=2)
        if self.protect_first_draft:
            gains = _order_gains_protect_first_draft(cum, np.isfinite(values[:, :, 0]))
        else:
            gains = np.sort(cum.reshape(len(rank_scores), -1), axis=1)[:, ::-1]
        prefix = np.concatenate(
            (np.zeros((len(rank_scores), 1)), np.cumsum(gains, axis=1)), axis=1
        )
        # Sum in rank order, preserving the scalar policy's association.
        indices = np.minimum(budgets, gains.shape[1])
        for row, rank_indices in zip(prefix, indices, strict=True):
            rewards += row[rank_indices]
        native_rate = rewards[-1] / native_step_ms
        best_q = full
        best_rate = native_rate * (1 + self.min_gain)
        for q, reward in zip(capacities, rewards[:-1], strict=True):
            rate = reward / (adaptive_step_ms[q] + policy_ms)
            if rate > best_rate:
                best_q, best_rate = q, rate
        return best_q

    def select_array(
        self,
        scores: np.ndarray,
        sizes: np.ndarray,
        *,
        graph_batch_size: int,
        native_step_ms: float,
        adaptive_step_ms: Mapping[int, float],
        policy_ms: float,
    ) -> int:
        """Consume validated FP32 wire scores directly with zero-reward padding."""
        bs = int(sizes.max())
        full = graph_batch_size * self.verify_width
        if not self.enabled or bs < self.min_batch_size:
            return full
        if bs > graph_batch_size:
            raise ValueError("graph batch must cover every rank")
        # Match the generic FP64 reward arithmetic after FP32 wire quantization.
        values = scores[:, :bs].astype(np.float64)
        values[np.arange(bs)[None, :] >= sizes[:, None]] = -np.inf
        return self._select_array(
            values,
            sizes,
            graph_batch_size,
            native_step_ms,
            adaptive_step_ms,
            policy_ms,
        )

    def select_partial(
        self,
        scores,
        sizes,
        *,
        graph_batch_size,
        native_step_ms,
        adaptive_step_ms,
        policy_ms,
        force_full_width,
    ):
        if not self.enabled or int(sizes.max()) < self.min_batch_size:
            return graph_batch_size * self.verify_width
        full = graph_batch_size * self.verify_width
        force = np.asarray(force_full_width)
        if force.shape != scores.shape[:2] or force.dtype != np.bool_:
            return full
        if not np.any(force):
            return self.select_array(
                scores,
                sizes,
                graph_batch_size=graph_batch_size,
                native_step_ms=native_step_ms,
                adaptive_step_ms=adaptive_step_ms,
                policy_ms=policy_ms,
            )
        live = np.arange(scores.shape[1])[None, :] < sizes[:, None]
        if (
            force.shape != live.shape
            or force.dtype != np.bool_
            or np.any(force & ~live)
            or not np.isfinite(scores).all()
            or np.any(scores[force] != 0)
            or not math.isfinite(native_step_ms)
            or native_step_ms <= 0
            or not math.isfinite(policy_ms)
            or policy_ms < 0
            or np.any(sizes > graph_batch_size)
        ):
            return full
        unknown = force.sum(1)
        anchors = (
            np.full(len(sizes), graph_batch_size)
            if self.reserve_padding_anchors
            else sizes
        )
        minimum = anchors + unknown * (self.verify_width - 1)
        known = live & ~force
        values = scores.astype(np.float64)
        exp = np.exp(-np.abs(values))
        probabilities = np.where(values >= 0, 1 / (1 + exp), exp / (1 + exp))
        gains = np.cumprod(probabilities, axis=2)
        gains[~known] = 0.0
        if self.protect_first_draft:
            ordered = _order_gains_protect_first_draft(gains, known)
        else:
            ordered = np.sort(gains.reshape(len(sizes), -1), axis=1)[:, ::-1]
        prefix = np.concatenate(
            (np.zeros((len(sizes), 1)), np.cumsum(ordered, axis=1)), axis=1
        )
        if self.average_feedback:
            # Average prefix survival over known live rows across all ranks.
            # Position j contributes only if all proposals through j survive.
            count = int(known.sum())
            if not count:
                return full
            marginal = gains.sum(axis=(0, 1)) / count
            bonus = np.concatenate(([0.0], np.cumsum(marginal))) * int(unknown.sum())
            base = int(sizes.sum())
            native = base + prefix[:, -1].sum() + bonus[-1]
            best_q = full
            best_rate = native / native_step_ms * (1 + self.min_gain)
            ranks = np.arange(len(sizes))
            for q in sorted(adaptive_step_ms, reverse=True):
                cost = adaptive_step_ms[q]
                if not (
                    graph_batch_size <= q < full and math.isfinite(cost) and cost > 0
                ):
                    continue
                width, remainder = divmod(q, graph_batch_size)
                # Reserve the mean width for missing rows on this rank.
                # Interpolate between adjacent prefixes for fractional budgets.
                room = q - anchors - unknown * (width - 1)
                if remainder:
                    room, frac = np.divmod(
                        room * graph_batch_size - unknown * remainder,
                        graph_batch_size,
                    )
                if np.any(room < 0):
                    continue
                indices = np.minimum(room, ordered.shape[1]).astype(np.intp)
                reward = base + prefix[ranks, indices].sum() + bonus[width - 1]
                if remainder:
                    upper = np.minimum(indices + 1, ordered.shape[1])
                    delta = prefix[ranks, upper] - prefix[ranks, indices]
                    reward += (
                        frac @ delta + remainder * (bonus[width] - bonus[width - 1])
                    ) / graph_batch_size
                rate = reward / (cost + policy_ms)
                if rate > best_rate:
                    best_q, best_rate = q, rate
            return best_q

        # Every unknown row has identical full width in both graphs. Use only
        # its guaranteed anchor reward=1, a conservative bound on the ratio.
        base = int(sizes.sum())
        native_reward = base + sum(row[-1] for row in prefix)
        best_q = full
        best_rate = native_reward / native_step_ms * (1 + self.min_gain)
        for q in sorted(adaptive_step_ms, reverse=True):
            if q == full or np.any(minimum > q):
                continue
            cost = adaptive_step_ms[q]
            if not (graph_batch_size <= q < full and math.isfinite(cost) and cost > 0):
                continue
            budgets = np.minimum(q - minimum, ordered.shape[1]).astype(np.int64)
            reward = base + sum(prefix[r, int(b)] for r, b in enumerate(budgets))
            rate = reward / (cost + policy_ms)
            if rate > best_rate:
                best_q, best_rate = q, rate
        return best_q

    def _select_array(
        self, values, sizes, padded, native_step_ms, adaptive_step_ms, policy_ms
    ):
        full = padded * self.verify_width
        capacities = sorted((q for q in adaptive_step_ms if q != full), reverse=True)
        if not capacities:
            return full
        queries = np.asarray([*capacities, full])
        anchors = np.full(len(sizes), padded) if self.reserve_padding_anchors else sizes
        budgets = queries[None, :] - anchors[:, None]
        rewards = np.full(len(queries), sizes.sum(), dtype=np.float64)
        exp = np.exp(-np.abs(values))
        probabilities = np.where(values >= 0, 1 / (1 + exp), exp / (1 + exp))
        cum = np.cumprod(probabilities, axis=2)
        if self.protect_first_draft:
            gains = _order_gains_protect_first_draft(cum, np.isfinite(values[:, :, 0]))
        else:
            gains = np.sort(cum.reshape(len(values), -1), axis=1)[:, ::-1]
        prefix = np.concatenate(
            (np.zeros((len(values), 1)), np.cumsum(gains, axis=1)), axis=1
        )
        # Sum in rank order, preserving the scalar policy's association.
        indices = np.minimum(budgets, gains.shape[1])
        for row, rank_indices in zip(prefix, indices, strict=True):
            rewards += row[rank_indices]
        native_rate = rewards[-1] / native_step_ms
        best_q = full
        best_rate = native_rate * (1 + self.min_gain)
        for q, reward in zip(capacities, rewards[:-1], strict=True):
            rate = reward / (adaptive_step_ms[q] + policy_ms)
            if rate > best_rate:
                best_q, best_rate = q, rate
        return best_q
