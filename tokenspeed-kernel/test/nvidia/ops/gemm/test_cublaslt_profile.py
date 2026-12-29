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

"""Exercise the shipped read-only profile through ordinary BF16 linear calls."""

import os
import subprocess
import sys
from importlib.resources import files

import torch
from torch.nn.functional import linear


def test_sm107_gdn_profile(tmp_path):
    import pytest

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires SM107 cuBLASLt")
    if any(key.startswith("PYTORCH_TUNABLEOP_") for key in os.environ):
        pytest.skip("the caller owns TunableOp configuration")
    configs = files("tokenspeed_kernel").joinpath("ops/gemm/_cublaslt/configs")
    env = os.environ | {
        "PYTORCH_TUNABLEOP_FILENAME": str(configs.joinpath("sm107-gdn%d.csv")),
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "PYTORCH_TUNABLEOP_TUNING": "0",
    }
    run = subprocess.run([sys.executable, __file__], env=env, cwd=tmp_path, timeout=90)
    if run.returncode == 77:
        pytest.skip("requires the profile's GPU and library versions")
    run.check_returncode()
    assert not list(tmp_path.iterdir())


if __name__ == "__main__":
    tune = torch.cuda.tunable
    torch.cuda.set_device(0)
    x = torch.randint(-8, 9, (288, 2560), dtype=torch.bfloat16, device="cuda")
    cols = torch.arange(16480, device="cuda")
    src = cols % x.shape[1]
    w = x.new_zeros((16480, 2560))
    w[cols, src] = 1
    expected = x[:, src]
    y = linear(x, w)
    if dict(tune.get_validators()) != {
        "PT_VERSION": "2.14.0",
        "CUBLASLT_VERSION": "130801",
        "CUDA_DEVICE": "10.7:NVIDIA VR NVL72",
    }:
        sys.exit(77)
    assert tune.is_enabled() and not tune.tuning_is_enabled()
    assert torch.equal(y, expected)
    records = tune.get_results()
    assert len(records) == 1
    assert tuple(records[0][:2]) == (
        "GemmTunableOp_BFloat16_TN",
        "tn_16480_288_2560_ld_2560_2560_16480",
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        linear(x, w)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = linear(x, w)
    x.neg_()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(captured, -expected)
    assert any("nvjet_sm107_tst_192x160" in e.name for e in prof.events())
    assert torch.equal(linear(x[:256], w), -expected[:256])
    assert tune.get_results() == records
