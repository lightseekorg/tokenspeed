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

"""Verification budget decisions use native cost and actual batch occupancy."""

import itertools
import math

import pytest

from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy


def policy(*, enabled=True, min_bs=2, width=6, reserve_padding_anchors=True):
    return VerifyBudgetPolicy(
        enabled,
        min_bs,
        width,
        0.02,
        reserve_padding_anchors=reserve_padding_anchors,
    )


def test_anchor_policy_is_explicit_keyword_only_bool():
    with pytest.raises(TypeError):
        VerifyBudgetPolicy(True, 1, 4, 0.02)
    with pytest.raises(TypeError):
        VerifyBudgetPolicy(True, 1, 4, 0.02, False)
    for bad in (0, 1, "padded", None):
        with pytest.raises(ValueError, match="reserve_padding_anchors"):
            VerifyBudgetPolicy(True, 1, 4, 0.02, reserve_padding_anchors=bad)


@pytest.mark.parametrize(
    "enabled,actual,graph,expected",
    [
        (False, 32, 32, False),
        (True, 1, 2, False),
        (True, 2, 4, False),
        (True, 2, None, False),
        (True, 0, 0, False),
        (True, 2, 2, True),
        (True, 3, 3, True),
    ],
)
def test_admission(enabled, actual, graph, expected):
    assert (
        policy(enabled=enabled).admits(batch_size=actual, graph_batch_size=graph)
        is expected
    )


def choose(p, scores, *, native=10.0, overhead=0.0, costs=None):
    return p.select(
        scores,
        graph_batch_size=len(scores),
        native_step_ms=native,
        adaptive_step_ms={} if costs is None else costs,
        policy_ms=overhead,
    )


def test_native_cost_is_not_adaptive_full_graph_cost():
    scores = [[0.0] * 5] * 2
    assert choose(policy(), scores, costs={4: 4.0, 12: 100.0}) == 4
    assert choose(policy(), scores, native=1.0, costs={4: 4.0, 12: 100.0}) == 12
    assert choose(policy(), scores, overhead=10.0, costs={4: 4.0}) == 12


@pytest.mark.parametrize("graph_bs,capacity", [(4, 24), (8, 48)])
def test_ascend_six_queries_per_request_tier(graph_bs, capacity):
    p = policy(width=8, reserve_padding_anchors=False)
    scores = [[10.0] * 7 for _ in range(graph_bs)]
    costs = {graph_bs * 4: 6.0, capacity: 7.0}
    assert choose(p, scores, costs=costs) == capacity
    assert choose(p, scores, costs=costs, overhead=0.5) == graph_bs * 8
    assert (
        p.select_distributed(
            (scores, scores[: graph_bs // 2], []),
            graph_batch_size=graph_bs,
            native_step_ms=10.0,
            adaptive_step_ms=costs,
            policy_ms=0.0,
        )
        == capacity
    )


def test_missing_costs_and_unknown_feedback_use_native():
    assert choose(policy(), [[0.0] * 5] * 2) == 12
    assert choose(policy(), [[math.inf] * 5] * 2, costs={4: 1.0}) == 12
    assert choose(policy(), [[0.0] * 5] * 2, native=math.nan, costs={4: 1.0}) == 12


def test_disabled_policy_does_not_inspect_scores_or_costs():
    assert choose(policy(enabled=False), [[], []], costs={-1: -1.0}) == 12
    assert choose(policy(min_bs=32), [[], []], costs={-1: -1.0}) == 12


def test_generic_width_and_stable_extreme_scores():
    p = policy(width=3)
    assert choose(p, [[-1000.0, -1000.0]] * 2, costs={2: 1.0}) == 2
    assert choose(p, [[1000.0, 1000.0]] * 2, costs={2: 9.0}) == 6


@pytest.mark.parametrize("costs", [{1: 1.0}, {13: 1.0}, {4: 0.0}, {4: math.nan}])
def test_invalid_cost_measurements(costs):
    with pytest.raises(ValueError):
        choose(policy(), [[0.0] * 5] * 2, costs=costs)


def test_distributed_budget_uses_all_rank_rewards():
    policy = VerifyBudgetPolicy(
        enabled=True,
        min_batch_size=1,
        verify_width=3,
        min_gain=0.0,
        reserve_padding_anchors=True,
    )
    costs = dict(
        graph_batch_size=1,
        native_step_ms=3.0,
        adaptive_step_ms={1: 1.1, 2: 2.1},
        policy_ms=0.0,
    )
    high = [[20.0, 20.0]]
    low = [[-20.0, -20.0]]
    assert policy.select_distributed((high, [[math.nan, 0.0]]), **costs) == 3
    assert policy.select(high, **costs) == 3
    assert policy.select(low, **costs) == 1
    assert policy.select_distributed((high, low), **costs) == 1
    assert policy.select_distributed((low, high), **costs) == 1


def test_distributed_budget_preserves_single_rank_selection():
    policy = VerifyBudgetPolicy(
        enabled=True,
        min_batch_size=1,
        verify_width=3,
        min_gain=0.02,
        reserve_padding_anchors=True,
    )
    scores = [[1.0, -0.5], [2.0, 0.0]]
    costs = dict(
        graph_batch_size=2,
        native_step_ms=5.0,
        adaptive_step_ms={2: 2.0, 4: 3.0},
        policy_ms=0.1,
    )
    expected = policy.select(scores, **costs)
    assert policy.select_distributed((scores,), **costs) == expected
    assert policy.select_distributed((scores, scores), **costs) == expected


@pytest.mark.parametrize("reserve_padding_anchors", [True, False])
@pytest.mark.parametrize("sizes", [(8, 7), (7, 7), (8, 6, 4, 2, 0, 0, 0, 0)])
def test_distributed_budget_accepts_padding_and_idle_ranks(
    sizes, reserve_padding_anchors
):
    policy = VerifyBudgetPolicy(
        enabled=True,
        min_batch_size=4,
        verify_width=6,
        min_gain=0.02,
        reserve_padding_anchors=reserve_padding_anchors,
    )
    scores = [[[-20.0] * 5 for _ in range(size)] for size in sizes]
    assert (
        policy.select_distributed(
            scores,
            graph_batch_size=8,
            native_step_ms=8.0,
            adaptive_step_ms={8: 2.0, 16: 3.0},
            policy_ms=0.0,
        )
        == 8
    )


def test_distributed_budget_rejects_undersized_graph():
    with pytest.raises(ValueError, match="cover every rank"):
        policy().select_distributed(
            ([[0.0] * 5] * 3, []),
            graph_batch_size=2,
            native_step_ms=3.0,
            adaptive_step_ms={},
            policy_ms=0.0,
        )


@pytest.mark.parametrize("reserve_padding_anchors", [True, False])
@pytest.mark.parametrize("sizes", [(2, 1), (1, 0), (2, 2), (0, 0)])
def test_distributed_budget_matches_exhaustive_prefix_rewards(
    sizes, reserve_padding_anchors
):
    policy = VerifyBudgetPolicy(
        enabled=True,
        min_batch_size=1,
        verify_width=3,
        min_gain=0.02,
        reserve_padding_anchors=reserve_padding_anchors,
    )
    ranks = [
        [[float(rank - row), float(row - rank - 1)] for row in range(size)]
        for rank, size in enumerate(sizes)
    ]
    physical_bs, full = 2, 6
    costs = {2: 0.8, 3: 1.0, 4: 1.4, 5: 2.0}
    native_ms, overhead = 2.5, 0.1

    def reward(capacity):
        total = 0.0
        for rows in ranks:
            prefixes = []
            for row in rows:
                p0, p1 = (1 / (1 + math.exp(-score)) for score in row)
                prefixes.append((0.0, p0, p0 + p0 * p1))
            anchors = physical_bs if reserve_padding_anchors else len(rows)
            best = max(
                sum(prefixes[i][n] for i, n in enumerate(counts))
                for counts in itertools.product(range(3), repeat=len(rows))
                if sum(counts) <= capacity - anchors
            )
            total += len(rows) + best
        return total

    expected = full
    best_rate = reward(full) / native_ms * (1 + policy.min_gain)
    for capacity, cost in sorted(costs.items(), reverse=True):
        rate = reward(capacity) / (cost + overhead)
        if rate > best_rate:
            expected, best_rate = capacity, rate
    assert (
        policy.select_distributed(
            ranks,
            graph_batch_size=physical_bs,
            native_step_ms=native_ms,
            adaptive_step_ms=costs,
            policy_ms=overhead,
        )
        == expected
    )


@pytest.mark.parametrize("reserve_padding_anchors", [True, False])
def test_dp8_vectorized_policy_matches_scalar_rewards(reserve_padding_anchors):
    import random

    rng = random.Random(97)
    p = VerifyBudgetPolicy(
        True, 1, 8, 0.02, reserve_padding_anchors=reserve_padding_anchors
    )
    for _ in range(100):
        bs = rng.choice((4, 8, 12))
        rank_scores = [
            [
                [rng.uniform(-10, 10) for _ in range(7)]
                for _ in range(rng.randrange(bs + 1))
            ]
            for _ in range(8)
        ]
        if not any(rank_scores):
            continue
        gains_by_rank = []
        for scores in rank_scores:
            gains = []
            for row in scores:
                survival = 1.0
                for score in row:
                    survival *= 1 / (1 + math.exp(-score))
                    gains.append(survival)
            gains_by_rank.append(sorted(gains, reverse=True))

        def reward(capacity):
            return sum(len(scores) for scores in rank_scores) + sum(
                sum(
                    gains[: capacity - (bs if reserve_padding_anchors else len(scores))]
                )
                for scores, gains in zip(rank_scores, gains_by_rank, strict=True)
            )

        full = 8 * bs
        best = full
        rate = reward(full) / 10.0 * 1.02
        costs = {4 * bs: rng.uniform(2, 12), 6 * bs: rng.uniform(2, 12)}
        for capacity in sorted(costs, reverse=True):
            candidate = reward(capacity) / (costs[capacity] + 0.2)
            if candidate > rate:
                best, rate = capacity, candidate
        assert (
            p.select_distributed(
                rank_scores,
                graph_batch_size=bs,
                native_step_ms=10.0,
                adaptive_step_ms=costs,
                policy_ms=0.2,
            )
            == best
        )


def test_distributed_budget_diverges_between_dflash_active_and_dspark_padded():
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashVerifyState

    # Uneven DP: rank 0 has 32 low-confidence rows; rank 1 has 16 high-confidence
    # rows (80 drafts). At capacity 96:
    # - DFlash reserves 16 active anchors on rank 1 -> 80 drafts fit -> ~128 tokens
    #   (128 / 9.0 > 128 / 10.0 * 1.02 -> selects 96).
    # - DSpark reserves 32 padded anchors on rank 1 -> only 64 drafts fit -> ~112
    #   tokens (112 / 9.0 <= 128 / 10.0 * 1.02 -> retains 192).
    ranks = ([[-10.0] * 5 for _ in range(32)], [[10.0] * 5 for _ in range(16)])
    costs = dict(
        graph_batch_size=32,
        native_step_ms=10.0,
        adaptive_step_ms={96: 9.0},
        policy_ms=0.0,
    )
    dflash_policy = VerifyBudgetPolicy(True, 1, 6, 0.02, reserve_padding_anchors=False)
    dspark_policy = VerifyBudgetPolicy(True, 1, 6, 0.02, reserve_padding_anchors=True)
    assert dflash_policy.select_distributed(ranks, **costs) == 96
    assert dspark_policy.select_distributed(ranks, **costs) == 192

    controller, _ = DFlashVerifyState.create(
        width=6,
        max_bs=32,
        device="cpu",
        mapping=Mapping(rank=0, world_size=1),
        variants=("default",),
    )
    assert controller.policy.reserve_padding_anchors is False
    assert controller.policy.select_distributed(ranks, **costs) == 96


@pytest.mark.parametrize(
    "width,graph_bs,sizes,capacity,native_ms,fast_ms,slow_ms",
    [
        # Smaller replica can verify all three drafts (1 anchor + 3 drafts = 4),
        # yielding 4 + 4 = 8 tokens instead of 4 + 3 = 7 when padding is charged.
        (4, 2, (2, 1), 4, 12.0, 7.5, 8.0),
        # Multi-replica uneven batch with an idle rank: 16 + 16 + 0 = 32 tokens
        # at capacity 16 vs 32 + 16 + 0 = 48 at full width (charging padding gives 30).
        (8, 4, (4, 2, 0), 16, 10.0, 6.3, 6.7),
        # Unsaturated smaller replica with an idle rank: 6 + 6 + 0 = 12 tokens
        # at capacity 6 vs 16 + 8 + 0 = 24 at full width (charging padding gives 10).
        (4, 4, (4, 2, 0), 6, 12.0, 5.5, 6.0),
    ],
)
def test_distributed_budget_charges_anchors_only_for_active_requests(
    width, graph_bs, sizes, capacity, native_ms, fast_ms, slow_ms
):
    dflash = VerifyBudgetPolicy(True, 1, width, 0.02, reserve_padding_anchors=False)
    dspark = VerifyBudgetPolicy(True, 1, width, 0.02, reserve_padding_anchors=True)
    rank_scores = [[[10.0] * (width - 1) for _ in range(size)] for size in sizes]
    full = graph_bs * width
    for step_ms, expected in ((fast_ms, capacity), (slow_ms, full)):
        assert (
            dflash.select_distributed(
                rank_scores,
                graph_batch_size=graph_bs,
                native_step_ms=native_ms,
                adaptive_step_ms={capacity: step_ms},
                policy_ms=0.0,
            )
            == expected
        )
    # Charging padded anchors retains full width at fast_ms on all three cases.
    assert (
        dspark.select_distributed(
            rank_scores,
            graph_batch_size=graph_bs,
            native_step_ms=native_ms,
            adaptive_step_ms={capacity: fast_ms},
            policy_ms=0.0,
        )
        == full
    )


def test_policy_matches_dflash_prefix_lengths_and_dspark_padded_budget():
    import random

    import torch

    from tokenspeed.runtime.execution.drafter.verify_online import prefix_lengths

    rng = random.Random(20261222)
    cases = [
        (4, 2, (2, 1), {4: 7.5}, 12.0, 0.0),
        (6, 32, (32, 16), {96: 9.0}, 10.0, 0.0),
        (8, 4, (4, 2, 0), {16: 6.3, 24: 8.5}, 10.0, 0.0),
    ]
    for _ in range(80):
        width = rng.choice((3, 4, 6, 8))
        graph_bs = rng.choice((2, 4, 8))
        nranks = rng.choice((2, 3, 4))
        sizes = tuple(rng.randrange(graph_bs + 1) for _ in range(nranks))
        if not any(sizes):
            continue
        full = graph_bs * width
        caps = sorted({rng.randint(graph_bs, full - 1) for _ in range(3)})
        costs = {c: rng.uniform(1.5, 10.0) for c in caps}
        cases.append(
            (width, graph_bs, sizes, costs, rng.uniform(5.0, 14.0), rng.uniform(0, 0.4))
        )

    for width, graph_bs, sizes, costs, native_ms, policy_ms in cases:
        rank_scores = [
            [[rng.uniform(-6.0, 6.0) for _ in range(width - 1)] for _ in range(size)]
            for size in sizes
        ]
        full = graph_bs * width
        dflash = VerifyBudgetPolicy(True, 1, width, 0.02, reserve_padding_anchors=False)
        dspark = VerifyBudgetPolicy(True, 1, width, 0.02, reserve_padding_anchors=True)

        def dflash_device_reward(cap):
            total = 0.0
            for size, rows in zip(sizes, rank_scores, strict=True):
                pred_a = torch.zeros((graph_bs, width - 1), dtype=torch.float64)
                active = torch.zeros(graph_bs, dtype=torch.bool)
                for r, row in enumerate(rows):
                    active[r] = True
                    for k, v in enumerate(row):
                        pred_a[r, k] = 1.0 / (1.0 + math.exp(-v))
                qlens = prefix_lengths(pred_a, active, cap)
                assert qlens[size:].eq(0).all()
                for r in range(size):
                    n = int(qlens[r].item())
                    total += 1.0
                    surv = 1.0
                    for k in range(n - 1):
                        surv *= float(pred_a[r, k].item())
                        total += surv
            return total

        def dspark_padded_reward(cap):
            total = float(sum(sizes))
            for rows in rank_scores:
                gains = []
                for row in rows:
                    surv = 1.0
                    for v in row:
                        surv *= 1.0 / (1.0 + math.exp(-v))
                        gains.append(surv)
                gains.sort(reverse=True)
                total += sum(gains[: cap - graph_bs])
            return total

        for policy_obj, ref_fn in (
            (dflash, dflash_device_reward),
            (dspark, dspark_padded_reward),
        ):
            expected = full
            best_rate = ref_fn(full) / native_ms * 1.02
            for cap in sorted(costs, reverse=True):
                rate = ref_fn(cap) / (costs[cap] + policy_ms)
                if rate > best_rate:
                    expected, best_rate = cap, rate
            assert (
                policy_obj.select_distributed(
                    rank_scores,
                    graph_batch_size=graph_bs,
                    native_step_ms=native_ms,
                    adaptive_step_ms=costs,
                    policy_ms=policy_ms,
                )
                == expected
            )
