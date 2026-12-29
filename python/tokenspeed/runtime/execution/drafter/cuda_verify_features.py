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


"""CUDA DFlash capacity selection and graph replay of online observations."""

import os

import torch


def cuda_widths(width):
    if os.environ.get("TOKENSPEED_VERIFY_DENSE_BUCKETS") == "1":
        return tuple(range(2, width + 1))
    spec = os.environ.get("TOKENSPEED_VERIFY_CUDA_WIDTHS")
    if spec == "ascend" and width == 8:
        return spec
    if spec is None:
        return tuple(sorted({max(1, width // 2), max(1, 3 * width // 4), width}))
    widths = tuple(int(part) for part in spec.split(","))
    if widths != tuple(sorted(set(widths))) or widths[0] < 1 or widths[-1] != width:
        raise ValueError(
            "CUDA widths must increase strictly and end at the draft width"
        )
    return widths


def cuda_capacities(width):
    """Optional total query counts keyed by the graph's padded batch size."""
    spec = os.environ.get("TOKENSPEED_VERIFY_CUDA_CAPACITIES")
    result = {}
    if spec is not None:
        for item in spec.split(";"):
            batch, entries = item.split(":")
            bs = int(batch)
            caps = tuple(int(part) for part in entries.split(","))
            if (
                bs <= 0
                or bs in result
                or caps != tuple(sorted(set(caps)))
                or caps[0] < 2 * bs
                or caps[-1] != bs * width
            ):
                raise ValueError("invalid per-batch CUDA verify capacities")
            result[bs] = caps
    return result


class CudaVerifyFeedback:
    """Capture only observation math. The existing asynchronous D2H runs after replay."""

    def __init__(self, online, *, width, max_bs, stream, capture, region):
        self.online = online
        self.width = width
        device = online.has_q.device
        self.graphs = {}
        # Captured under inference mode, updated outside it by the Rust host.
        with torch.inference_mode(False), region:
            self.accepted = torch.ones(max_bs, dtype=torch.int32, device=device)
            self.ended = torch.ones(max_bs, dtype=torch.bool, device=device)
            self.lengths = torch.full(
                (max_bs,), width, dtype=torch.int64, device=device
            )

        # Capture may run when the current stream is the runner stream itself.
        # Save calibration before warmup, including a possible 32-step refit.
        saved = [(v, v.clone()) for v in online.observation_state()]
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            try:
                for bs in range(1, max_bs + 1):
                    args = self.accepted[:bs], self.ended[:bs], self.lengths[:bs]
                    for _ in range(3):
                        online.observe_step(*args)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with capture(graph, pool=None, stream=stream, tag="cuda_graph"):
                        online.observe_step(*args)
                    self.graphs[bs] = graph
            finally:
                for dst, backup in saved:
                    dst.copy_(backup)
                stream.synchronize()

    def observe(self, accepted, ended, lengths=None):
        bs = accepted.numel()
        if not bs:
            return
        graph = self.graphs.get(bs)
        if graph is None:
            # Eager requests above the capture limit still contribute feedback.
            if lengths is None:
                lengths = torch.full_like(accepted, self.width, dtype=torch.int64)
            self.online.observe_step(accepted, ended, lengths)
            return
        self.accepted[:bs].copy_(accepted)
        self.ended[:bs].copy_(ended)
        if lengths is None:
            self.lengths[:bs].fill_(self.width)
        else:
            self.lengths[:bs].copy_(lengths)
        graph.replay()
