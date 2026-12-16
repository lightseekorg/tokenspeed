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
from typing import Optional, Union

import torch
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    triton_large_vocab_softmax,
)
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library
from tokenspeed_kernel.workspace import persistent_workspace_region

_WORKSPACE_BYTES = 1 * 1024 * 1024
_LARGE_VOCAB_TRITON_THRESHOLD = 24576


@functools.cache
def _load_module():
    return load_prebuilt_library("flashinfer_softmax")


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
    if logits.shape[1] >= _LARGE_VOCAB_TRITON_THRESHOLD:
        if (
            not output.is_contiguous()
            or output.dtype != torch.float32
            or output.shape != logits.shape
            or output.device != logits.device
        ):
            raise ValueError(
                f"softmax output must be contiguous fp32 matching "
                f"{tuple(logits.shape)} on {logits.device}"
            )
        if skip_greedy_top_ks is not None and (
            not skip_greedy_top_ks.is_contiguous()
            or skip_greedy_top_ks.dtype != torch.int32
            or skip_greedy_top_ks.device != logits.device
        ):
            raise ValueError(
                "skip_greedy_top_ks must be contiguous int32 on the logits device"
            )
        return triton_large_vocab_softmax(
            logits,
            output,
            temp_arr=temp_arr,
            temp_val=float(temp_val),
            skip_greedy_top_ks=skip_greedy_top_ks,
            enable_pdl=enable_pdl,
        )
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


def softmax_batch_invariant(
    logits: torch.Tensor,
    *,
    temperature: torch.Tensor,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Normalize rows using the same reduction as a single request.

    ``logits`` is a contiguous CUDA tensor of shape ``[rows, vocab]`` with
    dtype BF16, FP16, or FP32. ``temperature`` is a contiguous FP32 tensor
    on the same device with shape ``[rows]`` or ``[rows, 1]``, with one
    temperature per row. ``enable_pdl`` overrides the platform PDL setting
    when supplied.

    Return FP32 probabilities of shape ``[rows, vocab]`` on the logits device.
    """
    # Both the large-vocab two-pass Triton path (>= 24,576 tokens) and the
    # small-vocab SMEM-cached CUDA kernel reduce each row independently of
    # batch size.
    return softmax(logits, temperature=temperature, enable_pdl=enable_pdl)
