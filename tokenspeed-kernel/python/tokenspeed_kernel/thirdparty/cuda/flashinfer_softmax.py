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

"""Vendored flashinfer softmax with bf16/fp16/fp32 input, fp32 output."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Optional, Union

import torch
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.workspace import persistent_workspace_region

_WORKSPACE_BYTES = 1 * 1024 * 1024


@functools.cache
def _load_module():
    import tvm_ffi

    so_path = (
        Path(__file__).parent / "objs" / "flashinfer_softmax" / "flashinfer_softmax.so"
    )
    if not so_path.exists():
        raise RuntimeError(
            f"tokenspeed_kernel flashinfer_softmax library not found at {so_path}. "
            "Run: pip install -e tokenspeed-kernel/python/"
        )
    return tvm_ffi.load_module(str(so_path))


@functools.cache
def _get_workspace(device: torch.device) -> torch.Tensor:
    with persistent_workspace_region():
        return torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


def softmax(
    logits: torch.Tensor,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    enable_pdl: bool | None = None,
    skip_greedy_top_ks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(logits / temperature). Returns fp32 probs.

    With PDL enabled, logits and per-request temperatures may be written by a
    preceding kernel in the same stream. Every softmax kernel waits for those
    writes before reading either input; this also applies during graph replay.

    ``skip_greedy_top_ks`` (``[rows]`` int32, read after the same wait): rows
    whose top-k is 1 do no work and leave their row of the output (``out``
    when given) unwritten.
    """
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    assert logits.is_contiguous(), "softmax expects contiguous logits"
    assert logits.is_cuda, "softmax requires CUDA tensors"
    assert logits.dim() == 2
    assert logits.dtype in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ), f"softmax: unsupported logits dtype {logits.dtype}"

    if isinstance(temperature, torch.Tensor):
        assert temperature.is_contiguous() and temperature.dtype == torch.float32
        temp_arr: Optional[torch.Tensor] = temperature.view(-1)
        temp_val = 0.0
    else:
        temp_arr = None
        temp_val = 1.0 if temperature is None else float(temperature)

    output = torch.empty_like(logits, dtype=torch.float32) if out is None else out
    workspace = _get_workspace(logits.device)
    _load_module().softmax(
        workspace,
        logits,
        output,
        temp_arr,
        float(temp_val),
        skip_greedy_top_ks,
        enable_pdl,
    )
    return output


def softmax_independent_steps(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    *,
    rows_per_step: int,
) -> torch.Tensor:
    """Normalize flattened independent steps with the serial step's reduction.

    ``logits`` is contiguous ``[steps * rows_per_step, vocab]`` and
    ``temperature`` holds one FP32 scalar per row. Return FP32 probabilities.
    The CUDA dispatch uses the map/reduce recipe for at most 128 rows and
    vocabulary size at least 24576; grouping steps must not cross that boundary.
    """
    rows = logits.shape[0]
    if rows_per_step <= 0 or rows % rows_per_step:
        raise ValueError("softmax step rows must divide the flattened row count")
    if rows_per_step > 128:
        return softmax(logits, temperature=temperature)
    return softmax_batch_invariant(logits, temperature=temperature)


def softmax_batch_invariant(
    logits: torch.Tensor,
    *,
    temperature: torch.Tensor,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Normalize rows using the same CUDA reduction as a single request."""
    # Match the dispatch thresholds in flashinfer_softmax.cu.
    rows, vocab = logits.shape
    if rows <= 128 or vocab < 24576:
        return softmax(logits, temperature=temperature, enable_pdl=enable_pdl)
    output = torch.empty_like(logits, dtype=torch.float32)
    for start in range(0, rows, 128):
        tile = slice(start, start + 128)
        softmax(
            logits[tile],
            temperature=temperature[tile],
            enable_pdl=enable_pdl,
            out=output[tile],
        )
    return output
