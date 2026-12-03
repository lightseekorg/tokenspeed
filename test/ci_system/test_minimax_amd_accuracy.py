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

"""Full evaluation gates must reject partial or inconsistent saved answers."""

from copy import deepcopy
from test.ci_system.minimax_amd_accuracy import TEST_SIZE, validate_report

import pytest


def evaluation():
    correct = 1270
    report = {
        "n-samples": {"gsm8k": {"original": TEST_SIZE, "effective": TEST_SIZE}},
        "config": {"limit": None},
        "results": {
            "gsm8k": {
                f"exact_match,{f}": correct / TEST_SIZE
                for f in ("strict-match", "flexible-extract")
            }
        },
    }
    samples = [
        {"doc_id": i, "filter": f, "exact_match": int(i < correct)}
        for f in ("strict-match", "flexible-extract")
        for i in range(TEST_SIZE)
    ]
    return report, samples


def test_full_test_reports_denominator_and_both_filters():
    report, samples = evaluation()
    summary = validate_report(report, samples)
    assert summary["passed"]
    assert summary["metrics"]["exact_match,strict-match"]["correct"] == 1270
    assert summary["metrics"]["exact_match,flexible-extract"]["total"] == 1319


def test_subset_cannot_pass():
    report, samples = evaluation()
    report["n-samples"]["gsm8k"]["effective"] = 32
    with pytest.raises(ValueError, match="full"):
        validate_report(report, samples)


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "filter", "aggregate", "nan", "limited"]
)
def test_incomplete_or_inconsistent_results_fail(mutation):
    report, samples = evaluation()
    if mutation == "missing":
        samples.pop()
    elif mutation == "duplicate":
        samples[-1] = deepcopy(samples[-2])
    elif mutation == "filter":
        samples = [s for s in samples if s["filter"] == "strict-match"]
    elif mutation == "aggregate":
        report["results"]["gsm8k"]["exact_match,strict-match"] = 1.0
    elif mutation == "nan":
        report["results"]["gsm8k"]["exact_match,strict-match"] = float("nan")
    else:
        report["config"]["limit"] = 1319
    with pytest.raises(ValueError):
        validate_report(report, samples)


def test_below_threshold_is_a_complete_failure():
    report, samples = evaluation()
    for sample in samples:
        sample["exact_match"] = int(sample["doc_id"] < 1187)
    for metric in report["results"]["gsm8k"]:
        report["results"]["gsm8k"][metric] = 1187 / TEST_SIZE
    summary = validate_report(report, samples)
    assert summary["complete"] and not summary["passed"]
