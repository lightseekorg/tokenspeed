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

import functools
from collections.abc import Callable

import torch


@functools.cache
def conditional_capture_supported() -> bool:
    """Return whether stream captures may hold conditional nodes.

    HIP graphs have no conditional nodes in the supported PyTorch builds, and
    PyTorch rejects them while the caching allocator reuses blocks across
    captured streams (``graph_capture_record_stream_reuse``). Only the native
    caching allocator reports that setting, so other allocator backends are
    treated as unsupported too. The settings are read once, at the first
    call, which the eager warm-up before each capture makes.

    Returns:
        Whether ``replay_if`` captures its body into a conditional node.
    """
    if torch.version.hip is not None:
        return False
    if torch.cuda.memory.get_allocator_backend() != "native":
        return False
    settings = torch.cuda.memory._snapshot().get("allocator_settings", {})
    return not settings.get("graph_capture_record_stream_reuse", False)


def replay_if(flag: torch.Tensor, body: Callable[[], object]) -> None:
    """Run ``body``; a CUDA graph capturing it replays it only while ``flag``.

    During stream capture, ``body`` is captured into a conditional IF node
    gated by ``flag``, so a replay whose flag is false launches none of its
    kernels. Outside capture ``body`` always runs, and so does a capture that
    cannot hold conditional nodes (see ``conditional_capture_supported``).
    ``body`` must therefore leave every tensor bitwise unchanged whenever
    ``flag`` is false: skipping it is an optimization, never a change of
    result. It must not allocate memory either, and a kernel library inside
    it that forks a side stream must reserve that stream for conditional
    bodies.

    Args:
        flag: 0-dim bool CUDA tensor that the current stream writes before
            this call; graph replay reads it when it reaches the node.
        body: The skippable work. Its return value is discarded.
    """
    if not (
        conditional_capture_supported() and torch.cuda.is_current_stream_capturing()
    ):
        body()
        return
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    graph.begin_capture_to_if_node(flag)
    try:
        body()
    finally:
        graph.end_capture_to_conditional_node()


def replay_if_else(
    flag: torch.Tensor,
    if_true: Callable[[], object],
    if_false: Callable[[], object],
) -> None:
    """Run ``if_true`` when ``flag`` holds, or ``if_false`` under capture.

    During a conditional-capable CUDA graph capture, ``if_true`` and
    ``if_false`` are captured into mutually exclusive conditional IF nodes
    gated by ``flag`` and ``~flag``. Outside capture, or when conditional
    capture is unsupported, ``if_true`` runs unconditionally, so ``if_true``
    must produce the exact result for both values of ``flag`` while
    ``if_false`` is a specialized fast path valid only when ``flag`` is false.

    Args:
        flag: 0-dim bool CUDA tensor written before this call.
        if_true: General path executed when ``flag`` is true (and outside
            conditional capture).
        if_false: Specialized path executed under conditional capture when
            ``flag`` is false.
    """
    if not (
        conditional_capture_supported() and torch.cuda.is_current_stream_capturing()
    ):
        if_true()
        return
    not_flag = torch.logical_not(flag)
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    graph.begin_capture_to_if_node(not_flag)
    try:
        if_false()
    finally:
        graph.end_capture_to_conditional_node()
    graph.begin_capture_to_if_node(flag)
    try:
        if_true()
    finally:
        graph.end_capture_to_conditional_node()
