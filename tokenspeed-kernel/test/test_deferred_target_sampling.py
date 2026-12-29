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

"""CPU tests for deferred target probability descriptors and synthetic draw."""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.ops.sampling import (
    DeferredTargetProbs,
    sample_synthetic_targets,
)
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_MATERIALIZED,
    DEFERRED_TARGET_UNCUT,
    materialize_deferred_rows_torch,
    validate_deferred_target,
)

_LOG2E = math.log2(math.e)


def _row_stats_from_logits(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    """Compute reference ``(gshift, inv_t, inv_sum)`` stats matching pass 2.

    Args:
        logits: 2D ``[rows, vocab]`` logits tensor on CPU.
        temperatures: 1D ``[rows]`` FP32 temperatures on CPU.

    Returns:
        Contiguous ``[rows, 3]`` FP32 stats tensor.
    """
    rows = logits.shape[0]
    stats = torch.empty((rows, 3), dtype=torch.float32)
    for row in range(rows):
        x = logits[row].to(torch.float32)
        temp = float(temperatures[row].item())
        raw_inv_t = 0.0 if temp == 0.0 else _LOG2E / temp
        zero_inv_t = raw_inv_t == 0.0
        x_eval = torch.where(zero_inv_t & (x.abs() < float("inf")), 0.0, x)
        gmax = (
            float(x_eval.max().item())
            if not torch.isnan(x_eval).any()
            else float("nan")
        )
        gshift = 0.0 if zero_inv_t else gmax
        eval_inv_t = 1.0 if zero_inv_t else raw_inv_t
        exps = torch.where(
            x_eval != float("-inf"),
            torch.exp2((x_eval - gmax) * eval_inv_t),
            torch.zeros_like(x_eval),
        )
        gsum = float(exps.sum().item())
        has_mass = (gmax != float("-inf")) and (gsum > 0.0)
        inv_sum = (1.0 / gsum) if has_mass else float("nan")
        stats[row, 0] = gshift
        stats[row, 1] = raw_inv_t
        stats[row, 2] = inv_sum
    return stats


def test_validate_deferred_target_rejects_invalid_inputs() -> None:
    """Deferred target validation rejects invalid shapes, strides, dtypes."""
    rows, vocab = 6, 32
    logits = torch.randn((rows, vocab), dtype=torch.bfloat16)
    row_state = torch.full((rows,), DEFERRED_TARGET_UNCUT, dtype=torch.int32)
    row_stats = torch.zeros((rows, 3), dtype=torch.float32)
    valid = DeferredTargetProbs(logits=logits, row_state=row_state, row_stats=row_stats)
    validate_deferred_target(
        valid, rows=rows, vocab_size=vocab, device=torch.device("cpu")
    )

    bad_cases = [
        DeferredTargetProbs(
            logits=logits.reshape(-1), row_state=row_state, row_stats=row_stats
        ),
        DeferredTargetProbs(
            logits=logits[: rows - 1], row_state=row_state, row_stats=row_stats
        ),
        DeferredTargetProbs(
            logits=torch.randn((rows, vocab * 2), dtype=torch.bfloat16)[:, ::2],
            row_state=row_state,
            row_stats=row_stats,
        ),
        DeferredTargetProbs(
            logits=logits.to(torch.float64), row_state=row_state, row_stats=row_stats
        ),
        DeferredTargetProbs(
            logits=logits,
            row_state=row_state.to(torch.int64),
            row_stats=row_stats,
        ),
        DeferredTargetProbs(
            logits=logits,
            row_state=torch.zeros((rows * 2,), dtype=torch.int32)[::2],
            row_stats=row_stats,
        ),
        DeferredTargetProbs(
            logits=logits,
            row_state=row_state,
            row_stats=torch.zeros((rows, 4), dtype=torch.float32),
        ),
        DeferredTargetProbs(
            logits=logits,
            row_state=row_state,
            row_stats=torch.zeros((rows, 3), dtype=torch.bfloat16),
        ),
        DeferredTargetProbs(
            logits=logits,
            row_state=row_state,
            row_stats=torch.zeros((rows * 2, 3), dtype=torch.float32)[::2],
        ),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError, match="deferred_target"):
            validate_deferred_target(
                bad, rows=rows, vocab_size=vocab, device=torch.device("cpu")
            )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_materialize_deferred_rows_matches_reference_across_modes(
    dtype: torch.dtype,
) -> None:
    """Deferred materialization matches dense softmax across all row modes."""
    torch.manual_seed(17)
    rows, vocab = 8, 24
    logits = torch.randn((rows, vocab), dtype=dtype)
    # Row 0: filtered (materialized in target_probs).
    # Row 1: uncut normal with positive temperature.
    # Row 2: uncut with grammar-masked -inf tail.
    logits[2, vocab // 2 :] = float("-inf")
    # Row 3: uncut all -inf (must produce NaN).
    logits[3].fill_(float("-inf"))
    # Row 4: uncut zero-temperature finite (uniform 1 / vocab).
    # Row 5: uncut zero-temperature with one -inf (uniform finite, 0 masked).
    logits[5, 3] = float("-inf")
    # Row 6: deferred greedy with winner token 9.
    # Row 7: deferred greedy all-NaN sentinel (winner == vocab, all zeros).
    logits[7].fill_(float("nan"))

    temperatures = torch.tensor(
        [0.8, 0.7, 1.3, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=torch.float32
    )
    row_stats = _row_stats_from_logits(logits, temperatures)
    row_state = torch.tensor(
        [
            DEFERRED_TARGET_MATERIALIZED,
            DEFERRED_TARGET_UNCUT,
            DEFERRED_TARGET_UNCUT,
            DEFERRED_TARGET_UNCUT,
            DEFERRED_TARGET_UNCUT,
            DEFERRED_TARGET_UNCUT,
            9,
            vocab,
        ],
        dtype=torch.int32,
    )
    # Poison unmaterialized rows with NaN so any accidental read fails.
    target_probs = torch.full((rows, vocab), float("nan"), dtype=torch.float32)
    filtered_row = torch.zeros((vocab,), dtype=torch.float32)
    filtered_row[[2, 5, 11]] = torch.tensor([0.2, 0.5, 0.3])
    target_probs[0] = filtered_row

    deferred = DeferredTargetProbs(
        logits=logits, row_state=row_state, row_stats=row_stats
    )
    actual = materialize_deferred_rows_torch(target_probs, deferred)

    expected = torch.zeros((rows, vocab), dtype=torch.float32)
    expected[0] = filtered_row
    expected[1] = torch.softmax(logits[1].float() / 0.7, dim=-1)
    expected[2] = torch.softmax(logits[2].float() / 1.3, dim=-1)
    expected[3].fill_(float("nan"))
    expected[4].fill_(1.0 / vocab)
    expected[5].fill_(1.0 / (vocab - 1))
    expected[5, 3] = 0.0
    expected[6, 9] = 1.0
    # Row 7 stays all zeros.

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, equal_nan=True)
    subset = torch.tensor([6, 0, 2, 7], dtype=torch.int64)
    actual_subset = materialize_deferred_rows_torch(
        target_probs.view(2, 4, vocab), deferred, row_indices=subset
    )
    torch.testing.assert_close(
        actual_subset, expected[subset], rtol=1e-5, atol=1e-6, equal_nan=True
    )


def test_sample_synthetic_targets_cpu_deferred_matches_materialized() -> None:
    """CPU deferred synthetic sampling matches materialized draws."""
    torch.manual_seed(31)
    bs, width, vocab = 4, 3, 12
    logits = torch.randn((bs * width, vocab), dtype=torch.bfloat16) * 2.0
    # Mask the upper half on uncut row (req=1, step=1 -> flat=4).
    logits[4, vocab // 2 :] = float("-inf")
    temps = torch.full((bs * width,), 0.85, dtype=torch.float32)
    row_stats = _row_stats_from_logits(logits, temps)

    # Request 0: greedy (step 0 winner = 5)
    # Request 1: uncut stochastic with grammar mask (step 1)
    # Request 2: filtered materialized (step 2)
    # Request 3: uncut stochastic dense (step 0)
    row_state = torch.full((bs * width,), DEFERRED_TARGET_UNCUT, dtype=torch.int32)
    row_state[0:width] = 5
    row_state[2 * width : 3 * width] = DEFERRED_TARGET_MATERIALIZED

    filtered = torch.zeros((bs, width, vocab), dtype=torch.float32)
    filtered[2, 2, [1, 7, 10]] = torch.tensor([0.25, 0.5, 0.25])
    # Poison deferred rows in target_probs so reading them would produce NaN.
    poisoned = filtered.clone()
    poisoned[0].fill_(float("nan"))
    poisoned[1].fill_(float("nan"))
    poisoned[3].fill_(float("nan"))

    deferred = DeferredTargetProbs(
        logits=logits, row_state=row_state, row_stats=row_stats
    )
    materialized = materialize_deferred_rows_torch(poisoned, deferred)

    lengths = torch.tensor([1, 2, 3, 1], dtype=torch.int32)
    slots = torch.tensor([3, 1, 2, 0], dtype=torch.int64)
    seeds = torch.tensor([101, 202, 303, 404], dtype=torch.int64)
    frontiers = torch.tensor([10, 20, 30, 40], dtype=torch.int32)

    got = sample_synthetic_targets(
        poisoned,
        lengths,
        slots,
        seeds,
        frontiers,
        deferred_target=deferred,
    )
    ref = sample_synthetic_targets(
        materialized,
        lengths,
        slots,
        seeds,
        frontiers,
    )
    assert torch.equal(got, ref)
    assert int(got[0].item()) == 5
    assert 0 <= int(got[1].item()) < vocab // 2
    assert int(got[2].item()) in (1, 7, 10)

    # Reject mismatched deferred geometry on CPU too.
    bad_deferred = DeferredTargetProbs(
        logits=logits[:-1], row_state=row_state[:-1], row_stats=row_stats[:-1]
    )
    with pytest.raises(ValueError, match="deferred_target"):
        sample_synthetic_targets(
            poisoned,
            lengths,
            slots,
            seeds,
            frontiers,
            deferred_target=bad_deferred,
        )
