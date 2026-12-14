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

"""Verify projection tuning and read-only serving in a fresh CUDA process."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.ops.gemm.cublaslt import (
    gdn_projection_warmup,
    warmup_gdn_projection,
)


def test_cublaslt_projection_warmup(tmp_path, monkeypatch):
    if (
        torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 7)
    ):
        pytest.skip("requires SM107 cuBLASLt")
    if any(key.startswith("PYTORCH_TUNABLEOP_") for key in os.environ):
        pytest.skip("the caller owns TunableOp configuration")
    monkeypatch.setenv("TOKENSPEED_CUBLASLT_TUNED", "1")
    # The child runs from tmp_path, so it needs the import path the test was collected with.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    subprocess.run([sys.executable, __file__], check=True, cwd=tmp_path, timeout=90)
    assert not list(tmp_path.iterdir())


if __name__ == "__main__":
    tune = torch.cuda.tunable
    # Exact integer partial sums make different reduction orders comparable.
    w, x = [
        torch.randint(-2, 3, shape, device="cuda", dtype=torch.bfloat16)
        for shape in [(16480, 2560), (192, 2560)]
    ]
    rows = (128, 160, 192)
    stock = [torch.nn.functional.linear(x[:m], w) for m in rows]

    def warm(captures):
        with gdn_projection_warmup(captures):
            return warmup_gdn_projection(x, w)

    assert not warm([128]) and not tune.is_enabled()
    tune.tuning_enable(False)
    assert not warm(rows) and not tune.is_enabled()
    tune.tuning_enable(True)
    default_file = Path("tunableop_results0.csv")
    default_file.touch()
    assert not warm(rows) and not tune.get_filename()
    default_file.unlink()
    assert warm(rows) == (160, 192)
    assert tune.is_enabled() and not tune.tuning_is_enabled()
    records = tune.get_results()
    assert {r[1] for r in records} == {
        f"tn_16480_{m}_2560_ld_2560_2560_16480" for m in (160, 192)
    }
    for m, reference in zip(rows, stock, strict=True):
        assert torch.equal(torch.nn.functional.linear(x[:m], w), reference)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.nn.functional.linear(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = torch.nn.functional.linear(x, w)
    x.neg_()
    graph.replay()
    assert torch.equal(out, -stock[-1])
    assert not warm(rows) and tune.get_results() == records
