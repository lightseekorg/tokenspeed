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

"""Compare cuBLASLt configurations for a captured BF16 projection at startup."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch


def tune_projection(
    x: torch.Tensor, weight: torch.Tensor, neighbor_rows: int, count: int
) -> None:
    import tvm_ffi

    # A startup forward can contain only padding. Use nonzero inputs to reject a
    # different numerical result, without advancing the worker's RNG.
    generator = torch.Generator(device=x.device).manual_seed(0)
    sample = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
    out = sample.new_empty((sample.shape[0], weight.shape[0]))
    workspace = torch.empty(
        torch.backends.cuda.cublaslt_workspace_size(),
        dtype=torch.uint8,
        device=x.device,
    )
    module = tvm_ffi.load_module(
        str(
            Path(__file__).resolve().parent
            / "objs/cublaslt_candidates/cublaslt_candidates.so"
        )
    )
    candidates = module.bf16_projection_candidates(
        sample, weight, out, workspace, neighbor_rows, count
    )
    stream = torch.cuda.Stream(device=x.device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):

        def stock():
            torch.mm(sample, weight.T, out=out)

        stock()
        expected = out.clone()
        # Capture the default and each eligible candidate on the same stream.
        # Replay timing excludes Python and FFI launch overhead.
        graphs = {}
        for name, launch in [("Default", None), *candidates.items()]:
            run = stock if launch is None else lambda: launch(stream.cuda_stream)
            run()
            if not torch.equal(out, expected):
                continue
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                for _ in range(4):
                    run()
            finally:
                graph.capture_end()
            graphs[str(name)] = graph
        times = {name: [] for name in graphs}
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(5):
            order = graphs if i % 2 == 0 else reversed(graphs)
            for name in order:
                graph = graphs[name]
                graph.replay()
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end))
        winner = min(times, key=lambda name: median(times[name]))
    m, k = sample.shape
    n = weight.shape[0]
    tune = torch.cuda.tunable
    # read_file merges a result into the current rank's CPU cache. Include
    # the active library validators and discard the file after import.
    with TemporaryDirectory() as directory:
        path = Path(directory) / "projection.csv"
        validators = "".join(
            f"Validator,{key},{value}\n"
            for key, value in dict(tune.get_validators()).items()
        )
        signature = f"tn_{n}_{m}_{k}_ld_{k}_{k}_{n}"
        path.write_text(
            validators + f"GemmTunableOp_BFloat16_TN,{signature},{winner},0\n"
        )
        if not tune.read_file(str(path)):
            raise RuntimeError("PyTorch rejected the measured BF16 projection result")
