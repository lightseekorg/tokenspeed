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


"""Ascend must reject uncovered Engram seeds without reading the check on CPU."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.ops.metadata.ngram import (
    NGramHashParams,
    engram_hash_reciprocals,
    prepare_ngram_inputs,
)


def prepare(delta, reseed):
    device = "npu"

    def tensor(data):
        return torch.tensor(data, device=device)

    primes = tensor([[[7], [11], [13]]])
    params = NGramHashParams(
        tensor([0, 1, 2, 3, 4]),
        primes,
        engram_hash_reciprocals(primes),
        tensor([[0, 7, 18]]),
        tensor([[1, 3, 5, 7]]),
        0,
    )
    prefix = tensor([[0, 0, 0]])
    prepare_ngram_inputs(
        tensor([[4, 3, 2, 1]]),
        tensor([10]),
        tensor([reseed]),
        tensor([0]),
        tensor([10 + delta]),
        tensor([1]),
        tensor([[1, 2, 3]]),
        tensor([False]),
        tensor([3]),
        tensor([[0, 0, 0]]),
        tensor([False]),
        prefix,
        tensor([[[0, 0, 0]]]),
        1,
        5,
        1,
        params,
    )
    torch.npu.synchronize()
    return prefix


@pytest.mark.parametrize(
    "delta, reseed, expected",
    [(0, True, [3, 2, 1]), (1, True, [4, 3, 2]), (5, False, [1, 2, 3])],
)
def test_covered_ngram_frontier(delta, reseed, expected):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    assert prepare(delta, reseed).cpu().tolist() == [expected]


@pytest.mark.parametrize("delta", [-1, 2])
def test_uncovered_ngram_frontier(delta):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    # A device assertion invalidates this process's device context.
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(delta)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Rejected uncovered seed on device" in proc.stdout


if __name__ == "__main__":
    import torch_npu  # noqa: F401  # Registers torch.npu backend.

    try:
        prepare(int(sys.argv[1]), True)
    except RuntimeError as exc:
        if "507035" not in str(exc) and "vector core exception" not in str(exc):
            raise
        print("Rejected uncovered seed on device", flush=True)
