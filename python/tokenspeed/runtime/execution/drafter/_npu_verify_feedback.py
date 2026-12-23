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

"""Replay unchanged online-calibration math with a fixed set of NPU graphs."""

import torch


class NpuVerifyFeedback:
    def __init__(
        self,
        online,
        *,
        max_bs,
        width,
        device,
        memory_saver_adapter,
        graph_memory_policy,
    ):
        with torch.inference_mode(False), torch.no_grad():
            with memory_saver_adapter.named_region("runtime_states"):
                self.accepted = torch.ones(max_bs, dtype=torch.int32, device=device)
                self.ended = torch.ones(max_bs, dtype=torch.bool, device=device)
                self.lengths = torch.full(
                    (max_bs,), width, dtype=torch.int64, device=device
                )
            self.graphs = {}
            # Keep every Tensor, including optional telemetry counters. Capture
            # runs the same method, so restore its exact live state afterwards.
            saved = {
                name: value.clone()
                for name, value in vars(online).items()
                if isinstance(value, torch.Tensor)
            }
            try:
                for bs in range(max_bs + 1):

                    def action():
                        online.observe_step(
                            self.accepted[:bs], self.ended[:bs], self.lengths[:bs]
                        )

                    for _ in range(3):
                        action()
                    torch.npu.synchronize(device)
                    graph = torch.npu.NPUGraph()
                    capture = (
                        torch.npu.graph(graph)
                        if graph_memory_policy is None
                        else memory_saver_adapter.npu_graph(
                            graph,
                            pool=None,
                            stream=torch.npu.Stream(),
                            tag="acl_graph",
                            policy=graph_memory_policy,
                            pool_scope="verify_feedback",
                            auto_dispatch_capture=True,
                        )
                    )
                    with capture:
                        action()
                    self.graphs[bs] = graph
            finally:
                torch.npu.synchronize(device)
                for name, value in saved.items():
                    getattr(online, name).copy_(value)
                torch.npu.synchronize(device)

    def observe(self, accepted, ended, lengths):
        with torch.no_grad():
            bs = accepted.numel()
            graph = self.graphs[bs]  # All supported sizes were captured at startup.
            self.accepted[:bs].copy_(accepted, non_blocking=True)
            self.ended[:bs].copy_(ended, non_blocking=True)
            self.lengths[:bs].copy_(lengths, non_blocking=True)
            graph.replay()
