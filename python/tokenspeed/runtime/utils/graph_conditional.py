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

"""Captured work that a CUDA graph replays only while a device flag holds."""

from __future__ import annotations

from collections.abc import Callable

import torch


def replay_if(flag: torch.Tensor, body: Callable[[], object]) -> None:
    """Run ``body``; a CUDA graph capturing it replays it only while ``flag``.

    During stream capture, ``body`` is captured into a conditional IF node
    gated by ``flag``, so a replay whose flag is false launches none of its
    kernels. Outside capture ``body`` always runs. ``body`` must therefore
    leave every tensor bitwise unchanged whenever ``flag`` is false: skipping
    it is an optimization, never a change of result. It must not allocate
    memory either, and a kernel library inside it that forks a side stream
    must reserve that stream for conditional bodies.

    Args:
        flag: 0-dim bool CUDA tensor that the current stream writes before
            this call; graph replay reads it when it reaches the node.
        body: The skippable work. Its return value is discarded.
    """
    if not torch.cuda.is_current_stream_capturing():
        body()
        return
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    graph.begin_capture_to_if_node(flag)
    try:
        body()
    finally:
        graph.end_capture_to_conditional_node()
