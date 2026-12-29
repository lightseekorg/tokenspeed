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


"""CPU decisions for CUDA verification with delayed feedback."""

import numpy as np
import pytest

from tokenspeed.runtime.execution.drafter.adaptive_verify import VerifyBudgetBatch
from tokenspeed.runtime.execution.drafter.cuda_verify_features import (
    cuda_capacities,
    cuda_widths,
)
from tokenspeed.runtime.execution.drafter.verify_budget import VerifyBudgetPolicy
from tokenspeed.runtime.execution.drafter.verify_calibration import VerifyCalibration
from tokenspeed.runtime.execution.drafter.verify_live import FIELDS, LiveVerify


def batch(bs):
    return VerifyBudgetBatch(
        sizes=np.full(8, bs),
        bounds=np.full((8, 2), 100),
        scores=np.full((8, bs, 7), -4.0, dtype=np.float32),
        costs=np.zeros(8),
        ready=True,
        force_full_width=np.zeros((8, bs), dtype=bool),
        live=np.zeros((8, FIELDS)),
    )


@pytest.mark.parametrize("bs", range(2, 13))
def test_mean_budget_with_missing_feedback(bs):
    tiers = (4 * bs, 32 if bs == 6 else 6 * bs, 8 * bs)
    live = LiveVerify(1, 0, bs, tiers)
    policy = VerifyBudgetPolicy(
        True,
        2,
        8,
        0.02,
        protect_first_draft=True,
        average_feedback=True,
        reserve_padding_anchors=True,
    )
    packets = batch(bs)
    costs = {tiers[0]: 16.0, tiers[1]: 18.0}
    for missing in (0, 1, bs):
        packets.force_full_width[:, :missing] = True
        packets.scores[packets.force_full_width] = 0
        reference = policy.select_partial(
            packets.scores,
            packets.sizes,
            graph_batch_size=bs,
            native_step_ms=22,
            adaptive_step_ms=costs,
            policy_ms=0.2,
            force_full_width=packets.force_full_width,
        )
        tier, _, _ = live.choose(packets, costs, 22, 0.2, 0.02)
        assert tier == reference
        assert tier == (tiers[-1] if missing == bs else tiers[0])


def test_delayed_cost_updates_the_observed_context_and_tier():
    live = LiveVerify(4, 0)
    packets = batch(6)
    first = VerifyCalibration(6, 1, 8192, 8, 22.4, ((24, 20.0), (32, 21.4)), 8)
    second = VerifyCalibration(6, 8193, 32768, 8, 26.0, ((24, 23.0), (32, 24.0)), 8)
    live.select(packets, first, 0.2, 0.02)
    packets.live[0, :4] = [8192, 24, 24.0, 0]
    live.select(packets, second, 0.2, 0.02)
    assert live.prices[8192] == {24: 20.2, 32: 21.4, 48: 22.4}
    assert live.prices[32768] == {24: 23.0, 32: 24.0, 48: 26.0}
    packets.live[0, 1] = 31
    assert live.select(packets, second, 0.2, 0.02) == (48, "bad_live_packet")


def test_cuda_capacity_overrides(monkeypatch):
    monkeypatch.delenv("TOKENSPEED_VERIFY_DENSE_BUCKETS", raising=False)
    monkeypatch.setenv("TOKENSPEED_VERIFY_CUDA_WIDTHS", "4,6,8")
    monkeypatch.setenv("TOKENSPEED_VERIFY_CUDA_CAPACITIES", "6:24,32,48")
    assert cuda_widths(8) == (4, 6, 8)
    assert cuda_capacities(8) == {6: (24, 32, 48)}
    for spec in ("6:11,32,48", "6:24,48,48", "6:24,32", "6:24,48;6:32,48"):
        monkeypatch.setenv("TOKENSPEED_VERIFY_CUDA_CAPACITIES", spec)
        with pytest.raises(ValueError, match="capacities"):
            cuda_capacities(8)
