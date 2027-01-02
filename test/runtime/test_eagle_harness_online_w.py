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


"""EAGLE-Harness online verify width: the online cap decisions (estimates,
size bands, switches, probes) and the sweep (host only), and the accepted
counts per cap (device). The round costs they price with are fitted from
``test_eagle_harness_round_costs``'s rounds."""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from runtime.test_eagle_harness_round_costs import (  # noqa: E402
    _CAPS,
    _dep,
    _f,
    _records,
)

from tokenspeed.runtime.execution.drafter.eagle_harness.online_w import (  # noqa: E402
    AcceptCounts,
    OnlineVerifyWidth,
    SweepVerifyWidth,
    size_band,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.round_costs import (  # noqa: E402
    RoundCosts,
    fit_round_costs,
)


def _costs() -> RoundCosts:
    return RoundCosts({"version": 1, **fit_round_costs(_records())})


def _controller(costs=None, *, w0=False, **kwargs) -> OnlineVerifyWidth:
    return OnlineVerifyWidth(costs or _costs(), caps=_CAPS, w0=w0, **kwargs)


def _feed(
    ctrl: OnlineVerifyWidth,
    al: dict[int, float],
    rounds: int,
    key=8,
    ctx=2000,
    bs=10,
):
    """Run ``rounds`` rounds of ``bs`` requests whose trees accept ``al[C]``
    per request within their first ``C`` ranks (``al(r)[C]`` in round ``r``
    where ``al`` is a function; a round's counts come back a round late; a
    W=0 round, cap 0, drafts no tree to count)."""
    caps = []
    pending = None
    for r in range(rounds):
        if pending is not None:
            ctrl.observe(*pending)
            pending = None
        cap = ctrl.plan(key, ctx, bs)
        ctrl.start_round(cap, bs)
        caps.append(cap)
        ctrl.observe_round(cap, {0: 0, 4: 3, 8: 5, 16: 7}[cap])
        ctrl.observe_width(cap, cap, bs)
        if cap:
            got = al(r) if callable(al) else al
            pending = (cap, bs, [got[c] * bs if c <= cap else 0 for c in _CAPS])
    return caps


def _noisy(al: dict[int, float], share: float, rounds: int, *, first=None):
    """Per round, one request's trees accepting ``al`` with probability
    ``share``, else the root alone (``first`` fixes round 0's)."""
    rng = random.Random(0)
    full = [rng.random() < share for _ in range(rounds)]
    if first is not None:
        full[0] = first
    root = {c: 1.0 for c in _CAPS}
    return lambda r: al if full[r] else root


def test_online_starts_wide_and_settles_on_the_best_rate() -> None:
    ctrl = _controller(alpha=0.3, dwell=4)
    # Before anything is seen the widest cap runs.
    assert ctrl.plan(8, 2000, 10) == 16
    # A high acceptance: 16's extra nodes pay for their verify.
    caps = _feed(ctrl, {4: 3.0, 8: 5.0, 16: 8.0}, 40)
    assert caps[-1] == 16 and ctrl.switches == 0
    # The acceptance drops: 4 wins (8 for a while, as the estimates fall).
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 40)
    assert [c for i, c in enumerate(caps) if not i or c != caps[i - 1]] == [16, 8, 4]
    assert ctrl.cur == 4 and ctrl.switches == 2
    rates = {c: ctrl.rate(8, 2000, c, 10) for c in _CAPS}
    assert max(rates, key=rates.get) == 4


def test_online_picks_the_narrowest_cap_when_nothing_is_accepted() -> None:
    ctrl = _controller(dwell=2)
    assert _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 30)[-1] == 4


def test_online_hysteresis_and_dwell_hold_a_near_tie() -> None:
    ctrl = _controller(hysteresis=0.5, dwell=4)
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 30)
    # 4's rate gain over 16 is below 50 %: no switch.
    assert set(caps) == {16} and ctrl.switches == 0


def test_online_dwells_on_a_cap_before_switching_again() -> None:
    """After a switch the new cap runs ``dwell`` more rounds before the next
    one, even where another cap's rate already wins: 16 to 8 to 4 three
    rounds apart without a dwell, eleven with a dwell of 10."""
    for dwell, gap in ((0, 3), (10, 11)):
        ctrl = _controller(dwell=dwell)
        _feed(ctrl, {4: 3.0, 8: 5.0, 16: 8.0}, 40)
        caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 40)
        switches = [i for i in range(1, len(caps)) if caps[i] != caps[i - 1]]
        assert [caps[i] for i in switches] == [8, 4]
        assert switches[1] - switches[0] == gap


def test_online_probes_the_widest_cap_and_backs_off() -> None:
    ctrl = _controller(dwell=2, probe_rounds=3, probe_interval=(16, 64))
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 400)
    # Settled on 4, it probes 16 for 3 rounds, at doubling intervals.
    first = caps.index(4)
    probes = [i for i in range(first, len(caps)) if caps[i] == 16]
    runs = [i for i in probes if i - 1 not in probes]
    assert len(runs) >= 3
    gaps = [b - a for a, b in zip(runs, runs[1:])]
    # The probe right after the switch keeps the interval at 16, then it
    # doubles up to 64 (each gap 3 probe rounds more).
    assert gaps[:4] == [19, 35, 67, 67]
    assert all(caps[i : i + 3] == [16, 16, 16] for i in runs if i + 3 <= len(caps))
    # A probe that finds a higher acceptance moves the cap there.
    caps = _feed(ctrl, {4: 2.5, 8: 5.0, 16: 9.0}, 200)
    assert caps[-1] == 16


def test_online_probes_again_soon_when_the_acceptance_drifts() -> None:
    """Settled narrower with the probe interval grown, the running cap's
    accepted length moving by more than ``drift`` brings the next probe
    within ``min_interval``."""
    ctrl = _controller(dwell=2, probe_rounds=3, probe_interval=(16, 256))
    _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 539)
    assert ctrl.cur == 4 and ctrl._interval == 256
    assert ctrl._next_probe - ctrl.rounds > 200
    # 20 % more accepted: the slower EMA drift follows passes drift within
    # about 30 rounds, the probe a min_interval later.
    caps = _feed(ctrl, {4: 3.0, 8: 3.24, 16: 3.36}, 50)
    assert caps[-3:] == [16, 16, 16] and set(caps[:-3]) == {4} and ctrl.cur == 4


def test_online_keeps_its_probe_interval_through_one_requests_noise() -> None:
    """One request whose trees accept 3 tokens at every cap half the time,
    else the root alone: 4 runs and, the acceptance holding, the probe
    interval doubles to its longest. A round's noise barely moves the EMA
    drift follows, so it probes again sooner only rarely."""
    ctrl = _controller(dwell=2, probe_rounds=3, probe_interval=(16, 128))
    al = _noisy({4: 3.0, 8: 3.0, 16: 3.0}, 0.5, 4000)
    caps = _feed(ctrl, al, 4000, bs=1)
    assert ctrl.cur == 4 and ctrl._interval == 128
    late = caps[2000:]
    runs = [i for i in range(1, len(late)) if late[i] == 16 != late[i - 1]]
    # At most one probe more than every 128 + 3 rounds.
    assert len(runs) <= 2000 // 131 + 1


def test_online_holds_the_widest_cap_until_full_bs_requests_ran_it() -> None:
    """Fewer than ``full_bs`` requests' accepted lengths are too noisy to
    leave the widest cap on: nothing accepted, 4 runs once 16 requests ran
    16, whatever the batch."""
    for bs, rounds in ((1, 16), (4, 4), (16, 1)):
        caps = _feed(_controller(), {4: 1.0, 8: 1.0, 16: 1.0}, rounds + 1, bs=bs)
        assert caps == [16] * rounds + [4]


def test_online_keeps_the_widest_cap_through_one_requests_noisy_rounds() -> None:
    """One request whose trees accept 3, 5, 8 within 4, 8, 16 two times in
    three, else the root alone: 16 pays for its verify, and a first tree
    accepting nothing past the root moves no cap off it."""
    al = _noisy({4: 3.0, 8: 5.0, 16: 8.0}, 2 / 3, 400, first=False)
    caps = _feed(_controller(), al, 400, bs=1)
    assert set(caps) == {16}


def test_online_estimates_a_wider_cap_at_least_a_narrower_one() -> None:
    ctrl = _controller()
    band = size_band(10)
    ctrl.observe(8, 10, [30, 50, 0])
    assert ctrl.estimate(4, band) == pytest.approx(3.0)
    assert ctrl.estimate(8, band) == pytest.approx(5.0)
    assert ctrl.estimate(16, band) == pytest.approx(5.0)
    # W=0's rounds (cap 0) teach nothing; a cap outside caps is refused.
    ctrl.observe(0, 10, [10, 10, 10])
    ctrl.observe_round(0, 0)
    ctrl.observe_width(0, 1, 10)
    assert ctrl.estimate(8, band) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="cap 32"):
        ctrl.observe(32, 10, [10, 10, 10])
    with pytest.raises(ValueError, match="cap 32"):
        ctrl.observe_round(32, 3)
    with pytest.raises(ValueError, match="cap 32"):
        ctrl.observe_width(32, 16, 10)


def test_online_prices_a_cap_before_it_runs_from_the_measured_rounds() -> None:
    """A cap that has not run reads the measured rounds' depth scaled by the
    running cap's depth over its measured one, and its mix's widths no key
    fitted cost the cap's own graph."""
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "8": {
                    "verify": {"4": [10.0, 0.0], "16": [16.0, 0.0]},
                    "depth": [1.0, 0.0],
                    "caps": {
                        "4": {"depth": 3.0, "mix": {"4": 1.0}},
                        "16": {"depth": 7.0, "mix": {"8": 0.5, "16": 0.5}},
                    },
                }
            },
        }
    )
    ctrl = _controller(costs)
    ctrl.observe(16, 10, [30, 50, 70])
    # The running 16 drafts twice its measured depth.
    ctrl.observe_round(16, 14)
    # 16: AL 7 over its mix (8 unfitted, priced as 16) and 14 depths.
    assert ctrl.rate(8, 0, 16, 10) == pytest.approx(7.0 / (16.0 + 14.0))
    # 4: AL 3 over F_4 and its measured 3 depths, doubled.
    assert ctrl.rate(8, 0, 4, 10) == pytest.approx(3.0 / (10.0 + 6.0))
    # 8: neither fitted nor measured, unpriced.
    assert ctrl.rate(8, 0, 8, 10) is None


def test_online_bounds_a_wider_caps_estimate_by_the_cap() -> None:
    """A wider cap's estimate (the running cap's times the gains) never
    exceeds its nodes: a verify of 16 delivers at most 16 tokens a request,
    so a falling running cap's gains cannot price 16 above 8."""
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "8": {
                    "verify": {"4": [9.0, 0.0], "8": [10.0, 0.0], "16": [24.0, 0.0]},
                    "depth": [1.0, 0.0],
                }
            },
        }
    )
    ctrl = _controller(costs, alpha=1.0, full_bs=10, dwell=0)
    for cap, sums in ((16, [20, 30, 72]), (8, [40, 75, 0])):  # gains 1.5, 2.4
        ctrl.start_round(cap, 10)
        ctrl.observe_round(cap, 1)
        ctrl.observe(cap, 10, sums)
    band = size_band(10)
    # 7.5 * 2.4 = 18 tokens would price 16 at 18 / 25 over 8's 7.5 / 11.
    assert ctrl.estimate(16, band) == 16
    assert ctrl.rate(8, 0, 16, 10) == pytest.approx(16 / 25)
    assert ctrl.rate(8, 0, 8, 10) == pytest.approx(7.5 / 11)
    # No round ran 4 and no measured round prices its depth: unpriced.
    assert ctrl.rate(8, 0, 4, 10) is None
    assert ctrl.plan(8, 0, 10) == 8


def test_online_leaves_a_cost_below_zero_unpriced() -> None:
    """A cost file whose window line falls (not one the fit writes) prices a
    long context's verify of 16 below zero: 16 is unpriced there rather than
    the cheapest, and the settled 4 holds."""
    fitted = fit_round_costs(_records())
    fitted["graph"]["8"]["verify"]["16"] = [14.0, -0.1]
    ctrl = _controller(RoundCosts({"version": 1, **fitted}), dwell=2)
    al = {4: 2.5, 8: 2.5, 16: 2.5}
    _feed(ctrl, al, 60)
    assert ctrl.cur == 4
    switches = ctrl.switches
    _feed(ctrl, al, 60, ctx=200_000)
    assert ctrl.rate(8, 200_000, 16, 10) is None
    assert ctrl.cur == 4 and ctrl.switches == switches


def test_online_leaves_a_depth_below_zero_unpriced() -> None:
    """A depth line whose intercept is below zero prices a short context's
    draft depth below zero: every cap is unpriced there rather than made
    cheaper by its depths, and the next round takes the widest cap."""
    fitted = fit_round_costs(_records())
    fitted["graph"]["8"]["depth"] = [-0.5, 0.1]
    ctrl = _controller(RoundCosts({"version": 1, **fitted}), dwell=2)
    _feed(ctrl, {4: 2.5, 8: 2.5, 16: 2.5}, 60, ctx=8000)
    assert ctrl.cur == 4
    # A depth of -0.3 ms at 2000.
    for cap in _CAPS:
        assert ctrl.rate(8, 2000, cap, 10) is None
    assert ctrl.rate(8, 8000, 16, 10) is not None
    assert ctrl.plan(8, 2000, 10) == 16


def test_online_prices_a_cap_without_a_width_it_stopped_running() -> None:
    """A width the cap's rounds no longer run (its share fell below a
    thousandth of a round's weight) leaves the mix: its line falling below
    zero at a short context leaves the cap priced, and the cheaper cap wins.
    At the default alpha its share decays toward 0 without reaching it, and
    the cap stays unpriced until the share leaves."""
    fitted = fit_round_costs(_records())
    fitted["graph"]["8"]["verify"]["8"] = [-2.0, 1.43]
    costs = RoundCosts({"version": 1, **fitted})
    assert costs.verify(8, 32, 8) < 0
    priced = pytest.approx(2.5 / (_f(16, 32) + 7 * _dep(32)))
    band = size_band(10)

    def run(ctrl: OnlineVerifyWidth, width: int) -> None:
        ctrl.start_round(16, 10)
        ctrl.observe_round(16, 7)
        ctrl.observe_width(16, width, 10)
        ctrl.observe(16, 10, [25, 25, 25])

    ctrl = _controller(costs, alpha=1.0, full_bs=10, dwell=0)
    for width in (8, 16):
        run(ctrl, width)
    assert ctrl.mix[(band, 16)] == {16: 1.0}
    assert ctrl.rate(8, 32, 16, 10) == priced
    assert ctrl.plan(8, 32, 10) == 4

    # At alpha 0.3, 8's share after n rounds at 16 is 0.7 ** n: above
    # 0.3 / 1000 for 22 rounds, below it from the 23rd.
    ctrl = _controller(costs, full_bs=10, dwell=0)
    run(ctrl, 8)
    for _ in range(22):
        run(ctrl, 16)
    assert set(ctrl.mix[(band, 16)]) == {8, 16}
    assert ctrl.rate(8, 32, 16, 10) is None
    assert ctrl.plan(8, 32, 10) == 16
    run(ctrl, 16)
    assert ctrl.mix[(band, 16)] == {16: 1.0}
    assert ctrl.rate(8, 32, 16, 10) == priced
    assert ctrl.plan(8, 32, 10) == 4

    # A stopped width's share goes to the widths still running.
    ctrl = _controller(costs, full_bs=10, dwell=0)
    for width in [4] + [8, 16] * 15:
        run(ctrl, width)
    mix = ctrl.mix[(band, 16)]
    assert set(mix) == {8, 16} and sum(mix.values()) == pytest.approx(1.0)


def test_online_prices_each_size_bands_verify_graph_widths() -> None:
    """A cap's verify widths are priced as this server's graphs (the
    narrowest holding a measured width: these graphs have no 4), and kept
    per size band: one request's narrow verifies leave a full batch's
    widths alone."""
    entry = {"verify": {"8": [20.0, 0.0], "16": [40.0, 0.0]}, "depth": [1.0, 0.0]}
    costs = RoundCosts(
        {
            "version": 1,
            "graph": {
                "1": {
                    "verify": {"4": [5.0, 0.0], "8": [10.0, 0.0], "16": [11.0, 0.0]},
                    "depth": [1.0, 0.0],
                    "caps": {
                        "8": {"depth": 1.0, "mix": {"4": 1.0}},
                        "16": {"depth": 1.0, "mix": {"16": 1.0}},
                    },
                },
                "8": entry,
            },
        }
    )
    ctrl = OnlineVerifyWidth(costs, caps=(8, 16), w0=False, alpha=1.0, full_bs=1)
    ctrl.observe(16, 1, [3, 4])
    # Cap 8's measured width 4 runs on graph 8 here: 3 / 11, not 3 / 6.
    assert ctrl.rate(1, 0, 8, 1) == pytest.approx(3 / 11)
    assert ctrl.rate(1, 0, 8, 1) < ctrl.rate(1, 0, 16, 1) == pytest.approx(4 / 12)
    for bs, width in ((8, 16), (1, 8), (8, 16)):
        for _ in range(4):
            ctrl.observe_width(16, width, bs)
    assert ctrl.mix[(size_band(8), 16)] == {16: 1.0}
    assert ctrl.mix[(size_band(1), 16)] == {8: 1.0}
    assert ctrl.rate(1, 0, 16, 1) == pytest.approx(4 / 11)
    assert ctrl.rate(8, 0, 16, 8) == pytest.approx(4 / 41)


def test_online_scales_a_wider_cap_with_the_running_one() -> None:
    ctrl = _controller(full_bs=10)
    # At 16: 4 accepts 2.0, 8 3.0, 16 4.0: gains 3/2, 4/3.
    ctrl.observe(16, 10, [20, 30, 40])
    gains = ctrl.gain[size_band(10)]
    assert gains[8] == pytest.approx(3.0 / 2.0)
    assert gains[16] == pytest.approx(4.0 / 3.0)
    # Running 4, its acceptance rises: the wider caps' estimates with it
    # (4's EMA, 0.7 * 0.3 of 2.0 and 0.3 of 3.0, over the weight it holds).
    ctrl.cur = 4
    ctrl.observe(4, 10, [30, 0, 0])
    al = (0.7 * 0.3 * 2.0 + 0.3 * 3.0) / (0.7 * 0.3 + 0.3)
    band = size_band(10)
    assert ctrl.estimate(4, band) == pytest.approx(al)
    assert ctrl.estimate(8, band) == pytest.approx(al * 3.0 / 2.0)
    assert ctrl.estimate(16, band) == pytest.approx(al * 3.0 / 2.0 * 4.0 / 3.0)


@pytest.mark.parametrize(
    "settled, bs, risen, risen_bs, switches, cur",
    [
        # One request: 8 wins.
        ({4: 1.5, 8: 1.65, 16: 1.7}, 1, {4: 3.5, 8: 4.5, 16: 4.6}, 1, 1, 8),
        # Two requests: 8, then 16.
        ({4: 1.5, 8: 1.65, 16: 1.7}, 2, {4: 3.5, 8: 4.5, 16: 6.0}, 2, 2, 16),
        # A full batch draining to one request: its band's probe finds 16.
        ({4: 2.5, 8: 2.7, 16: 2.8}, 32, {4: 2.5, 8: 3.1, 16: 3.8}, 1, 1, 16),
    ],
)
def test_online_switches_up_once_on_a_risen_acceptance(
    settled, bs, risen, risen_bs, switches, cur
) -> None:
    """Settled on 4, the acceptance rises where a wider cap wins: one switch
    per cap passed, none back. The wider caps' own EMAs aged while 4 ran,
    and a few requests' rounds move them slowly: a switch up carries the
    estimate that won it into them, or they would price the new cap below 4
    once ``dwell`` passed (a switch back, and up again)."""
    ctrl = _controller()
    _feed(ctrl, settled, 200, bs=bs)
    assert ctrl.cur == 4
    before = ctrl.switches
    _feed(ctrl, risen, 200, bs=risen_bs)
    assert ctrl.switches - before == switches and ctrl.cur == cur


def test_online_keeps_a_wider_caps_gain_per_size_band() -> None:
    """A batch draining to a few requests gains more from a wider cap than
    the full batch did: each size band (1, 2-3, 4-7, ...) keeps its own
    gains, and a band that never ran a cap reads the nearest band's."""
    assert [size_band(bs) for bs in (1, 2, 3, 4, 7, 8, 32, 63)] == [
        1, 2, 2, 3, 3, 4, 6, 6,
    ]  # fmt: skip
    ctrl = _controller(full_bs=1)
    ctrl.observe(16, 2, [4, 6, 9])  # 2 requests: 16 gains 1.5 over 8
    ctrl.observe(16, 32, [32 * 2, 32 * 3, int(32 * 3.15)])  # 32: 1.05
    ctrl.cur = 8
    al = ctrl.estimate(8, size_band(2))
    assert ctrl.estimate(16, size_band(2)) == pytest.approx(al * 1.5)
    assert ctrl.estimate(16, size_band(32)) == pytest.approx(al * int(32 * 3.15) / 96)
    # 4-7 requests read 2-3's (the nearest band), 128 requests 32-63's.
    assert ctrl.estimate(16, size_band(5)) == pytest.approx(al * 1.5)
    assert ctrl.estimate(16, size_band(128)) == ctrl.estimate(16, size_band(32))
    # So at 2 requests 16 stays worth its verify where at 32 it is not.
    assert ctrl.rate(8, 2000, 16, 2) > ctrl.rate(8, 2000, 16, 32)


def test_online_reads_a_wider_caps_gain_as_a_ratio_of_means() -> None:
    """One request whose first tree accepts the root alone and second every
    node: over the two rounds (weighed 1 : 2) 16 delivers 33 / 17 of 8, which
    an EMA of each round's ratio (1, then 2) reads as 1.5. A gain is the
    ratio of the two caps' EMAs over the same rounds."""
    ctrl = _controller(alpha=0.5, full_bs=1)
    ctrl.observe(16, 1, [1, 1, 1])
    ctrl.observe(16, 1, [4, 8, 16])
    gains = ctrl.gain[size_band(1)]
    assert gains[8] == pytest.approx((1 + 2 * 8) / (1 + 2 * 4))
    assert gains[16] == pytest.approx((1 + 2 * 16) / (1 + 2 * 8))
    ctrl.cur = 8
    assert ctrl.estimate(16, size_band(1)) == pytest.approx(ctrl.al[16])


def test_online_probes_the_widest_cap_on_a_size_bands_first_round() -> None:
    """Settled narrower on full batches, the controller probes the widest
    cap once when the batch first drains into a smaller size band (which
    learns its own gains), not again on its next rounds."""
    ctrl = _controller(dwell=2, probe_rounds=3, probe_interval=(256, 1024))
    caps = _feed(ctrl, {4: 2.5, 8: 2.7, 16: 2.8}, 60, bs=32)
    assert caps[-1] == 4 and size_band(2) not in ctrl._bands
    probes = ctrl.probes
    caps = _feed(ctrl, {4: 2.5, 8: 5.0, 16: 9.0}, 3, bs=2)
    assert caps == [16, 16, 16] and ctrl.probes == probes + 1
    assert size_band(2) in ctrl._bands
    assert ctrl.gain[size_band(2)][16] > ctrl.gain[size_band(32)][16]


def test_online_weighs_a_round_by_its_requests() -> None:
    """A round weighs ``1 - 0.7 ** (bs / 16)`` (0.3 from 16 requests up), over
    the weight the EMA holds: settled, one request moves it by that, and its
    first rounds average by their weights rather than the first counting
    whole (a first tree accepting nothing past the root moves it by its
    share)."""
    keep = 0.7 ** (1 / 16)
    for bs, step in ((1, 1 - keep), (64, 0.3)):
        ctrl = _controller(alpha=0.3, full_bs=16)
        for _ in range(60):
            ctrl.observe(16, 16, [32, 48, 64])
        ctrl.observe(16, bs, [bs * 3, bs * 5, bs * 8])
        assert ctrl.estimate(16, size_band(bs)) == pytest.approx(4.0 + step * 4.0)
    ctrl = _controller(alpha=0.3, full_bs=16)
    ctrl.observe(16, 1, [1, 1, 1])
    for _ in range(15):
        ctrl.observe(16, 1, [3, 5, 8])
    first, held = (1 - keep) * keep**15, 1 - keep**16
    for cap, al in ((4, 3.0), (8, 5.0), (16, 8.0)):
        expected = (first * 1.0 + (held - first) * al) / held
        assert ctrl.estimate(cap, size_band(1)) == pytest.approx(expected)


def _w0_costs() -> RoundCosts:
    """``_costs`` with ``F_1`` (a W=0 round's one-row verify) at 9 ms."""
    fitted = fit_round_costs(_records())
    fitted["graph"]["8"]["verify"]["1"] = [9.0, 0.0]
    return RoundCosts({"version": 1, **fitted})


def test_online_w0_rate_is_one_token_per_one_row_verify() -> None:
    ctrl = _controller(_w0_costs(), w0=True)
    assert ctrl.candidates() == [0, *_CAPS] and _controller().candidates() == [*_CAPS]
    assert ctrl.rate(8, 2000, 0, 10) == pytest.approx(1.0 / 9.0)
    # No F_1 measured: W=0 is unpriced, and a running W=0 leaves for the
    # widest, not the best priced cap (past the warmup, nothing accepted: 4).
    ctrl = _controller(w0=True)
    assert ctrl.rate(8, 2000, 0, 10) is None
    assert _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 2, bs=16) == [16, 4]
    ctrl.cur = 0
    assert ctrl.plan(8, 2000, 16) == 16


def test_online_w0_runs_where_drafting_does_not_pay_and_learns_nothing() -> None:
    """Nothing accepted: one token per ``F_1`` beats every cap's cycle, so
    the caps settle at W=0, whose rounds teach no accepted length."""
    ctrl = _controller(_w0_costs(), w0=True, dwell=2, probe_interval=(1024, 1024))
    caps = _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 30)
    assert caps[-1] == 0 and ctrl.cur == 0 and ctrl.switches == 1
    al, depth = dict(ctrl.al), dict(ctrl.depth)
    assert _feed(ctrl, {4: 3.0, 8: 5.0, 16: 8.0}, 30) == [0] * 30
    assert ctrl.al == al and ctrl.depth == depth


def test_online_w0_probes_the_widest_cap_and_leaves_on_a_risen_acceptance() -> None:
    """At W=0 the widest cap's probes run at doubling intervals and refresh
    every cap's accepted length: once drafting pays again, the caps leave
    W=0."""
    ctrl = _controller(
        _w0_costs(), w0=True, dwell=2, probe_rounds=3, probe_interval=(16, 64)
    )
    caps = _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 200)
    first = caps.index(0)
    assert set(caps[first:]) == {0, 16} and ctrl.cur == 0
    probes = [i for i in range(first, len(caps)) if caps[i] == 16]
    runs = [i for i in probes if i - 1 not in probes]
    gaps = [b - a for a, b in zip(runs, runs[1:])]
    assert len(runs) >= 3 and gaps == sorted(gaps) and gaps[-1] > gaps[0]
    caps = _feed(ctrl, {4: 3.0, 8: 5.0, 16: 8.0}, 100)
    assert caps[-1] != 0 and ctrl.cur != 0
    assert ctrl.al[16] == pytest.approx(8.0, rel=0.05)


def test_online_w0_probes_again_soon_when_a_probe_moved_the_acceptance() -> None:
    """At W=0 only probes see the acceptance: one that moved the widest
    cap's accepted length by more than ``drift`` brings the next probe within
    ``min_interval`` rather than doubling the interval, so one request whose
    acceptance recovered leaves W=0 within a few probes."""
    ctrl = _controller(_w0_costs(), w0=True, dwell=2)
    _feed(ctrl, {4: 1.0, 8: 1.0, 16: 1.0}, 3000, bs=1)
    assert ctrl.cur == 0 and ctrl._interval == ctrl.max_interval
    caps = _feed(ctrl, {4: 3.0, 8: 5.0, 16: 8.0}, 1500, bs=1)
    first = caps.index(16)
    probes = [i for i in range(first, len(caps)) if caps[i] == 16]
    runs = [i for i in probes if i - 1 not in probes]
    assert runs[1] - runs[0] < 2 * ctrl.min_interval
    last_w0 = max(i for i, c in enumerate(caps) if c == 0)
    assert last_w0 - first < 4 * ctrl.min_interval and ctrl.cur != 0


def test_online_and_sweep_refuse_arguments_out_of_range() -> None:
    for kwargs, match in (
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.5}, "alpha"),
        ({"full_bs": 0}, "full_bs"),
        ({"probe_rounds": 0}, "probe_rounds"),
        ({"hysteresis": -0.01}, "hysteresis"),
        ({"dwell": -1}, "dwell"),
        ({"drift": -0.1}, "drift"),
        ({"probe_interval": (0, 16)}, "probe_interval"),
        ({"probe_interval": (64, 16)}, "probe_interval"),
    ):
        with pytest.raises(ValueError, match=match):
            _controller(**kwargs)
    costs = _costs()
    for caps in ((), (8, 4), (0, 4), (4, 4)):
        with pytest.raises(ValueError, match="caps"):
            OnlineVerifyWidth(costs, caps=caps, w0=False)
        with pytest.raises(ValueError, match="caps"):
            SweepVerifyWidth(caps=caps, w0=False)
    with pytest.raises(ValueError, match="block"):
        SweepVerifyWidth(caps=_CAPS, w0=False, block=0)


def test_sweep_runs_every_cap_in_blocks() -> None:
    sweep = SweepVerifyWidth(caps=_CAPS, w0=False, block=2)
    seen = []
    for _ in range(12):
        cap = sweep.plan(8, 0, 8)
        sweep.start_round(cap, 8)
        seen.append(cap)
    assert seen == [16, 16, 8, 8, 4, 4] * 2
    # W=0 last.
    sweep = SweepVerifyWidth(caps=_CAPS, w0=True, block=2)
    seen = []
    for _ in range(8):
        cap = sweep.plan(8, 0, 8)
        sweep.start_round(cap, 8)
        seen.append(cap)
    assert seen == [16, 16, 8, 8, 4, 4, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_accept_counts_per_cap_of_the_delivered_path() -> None:
    """Each request's accepted path counts up to the tokens it delivered
    after the stop conditions (a request finished: none, and it leaves the
    live count)."""
    device = torch.device("cuda")
    counts = AcceptCounts(_CAPS, 16, 4, device)
    # Node indices within each tree (its ranks), -1 past the path's end.
    paths = [
        [0, 2, 5, 9],
        [0, 1],  # cut to 1 (its budget's last token)
        [0, 1, 2, 3, 12, 15],
        [0, 2],  # finished
    ]
    path = torch.full((4, 16), -1, device=device)
    for i, p in enumerate(paths):
        path[i, : len(p)] = torch.tensor(p)
    lengths = torch.tensor([4, 1, 6, 0], dtype=torch.int32, device=device)
    counts.count(path, lengths)
    counts.enqueue(4, {"cap": 16})
    (meta, sums), *rest = counts.harvest()
    assert not rest and meta == {"cap": 16}
    # Ranks < 4: 2 + 1 + 4; < 8: 3 + 1 + 4; < 16: 4 + 1 + 6; 3 delivered.
    assert sums == [7, 8, 11, 3]
    assert counts.harvest() == []
