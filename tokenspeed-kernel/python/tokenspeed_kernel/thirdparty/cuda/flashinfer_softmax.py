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

from typing import Optional, Union

import torch
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library
from tokenspeed_kernel.workspace import persistent_workspace_region

_WORKSPACE_BYTES = 1 * 1024 * 1024

# Kept across forward reloads so captured graphs keep valid workspace addresses.
_workspaces: dict[torch.device, torch.Tensor] = globals().setdefault("_workspaces", {})


def _load_module():
    return load_prebuilt_library("flashinfer_softmax")


def _get_workspace(device: torch.device) -> torch.Tensor:
    workspace = _workspaces.get(device)
    if workspace is None:
        with persistent_workspace_region():
            workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        _workspaces[device] = workspace
    return workspace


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


def softmax_batch_invariant(
    logits: torch.Tensor,
    *,
    temperature: torch.Tensor,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    """Normalize rows using the same CUDA reduction as a single request.

    ``logits`` is a contiguous CUDA tensor of shape ``[rows, vocab]`` with
    dtype BF16, FP16, or FP32. ``temperature`` is a contiguous FP32 tensor
    on the same device with shape ``[rows]`` or ``[rows, 1]``, with one
    temperature per row. ``enable_pdl`` overrides the platform PDL setting
    when supplied.

    Return FP32 probabilities of shape ``[rows, vocab]`` on the logits device.
    """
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


def sparse_softmax_batch_invariant(
    ids: torch.Tensor,
    scores: torch.Tensor,
    *,
    vocab_size: int,
    temperature: Optional[Union[float, torch.Tensor]] = None,
    enable_pdl: bool | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize sparse candidate rows with the exact CUDA reduction order of
    :func:`softmax_batch_invariant`.

    Args:
        ids: Contiguous CUDA ``[rows, K]`` int32 global token IDs (distinct
            within each row).
        scores: Contiguous CUDA ``[rows, K]`` fp32 scores at ``ids`` (off-support
            entries are implicitly ``-inf``).
        vocab_size: Full vocabulary width ``V`` whose slice topology to reproduce.
        temperature: Scalar or contiguous ``[rows]`` / ``[rows, 1]`` fp32 per-row
            temperatures.
        enable_pdl: Programmatic dependent launch; ``None`` takes the platform
            default.
        out: Optional contiguous ``[rows, K]`` fp32 destination.

    Returns:
        Contiguous ``[rows, K]`` fp32 probabilities matching the vendored CUDA
        ``softmax_batch_invariant(dense, temperature=temperature).gather(1, ids)``
        bit-for-bit.
    """
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    assert ids.is_contiguous() and ids.is_cuda and ids.dim() == 2
    assert ids.dtype == torch.int32
    assert scores.is_contiguous() and scores.is_cuda and scores.dim() == 2
    assert scores.dtype == torch.float32
    assert ids.shape == scores.shape and ids.device == scores.device
    assert vocab_size > 0

    if isinstance(temperature, torch.Tensor):
        assert temperature.is_contiguous() and temperature.dtype == torch.float32
        temp_arr: Optional[torch.Tensor] = temperature.view(-1)
        assert temp_arr.numel() == scores.shape[0]
        temp_val = 0.0
    else:
        temp_arr = None
        temp_val = 1.0 if temperature is None else float(temperature)

    if out is not None:
        assert (
            out.is_contiguous()
            and out.is_cuda
            and out.dtype == torch.float32
            and out.shape == scores.shape
            and out.device == scores.device
        )
    output = torch.empty_like(scores, dtype=torch.float32) if out is None else out
    rows = scores.shape[0]
    if rows == 0 or scores.shape[1] == 0:
        return output
    workspace = _get_workspace(scores.device)
    mod = _load_module()
    if vocab_size < 24576:
        mod.sparse_softmax(
            workspace,
            ids,
            scores,
            output,
            temp_arr,
            float(temp_val),
            int(vocab_size),
            enable_pdl,
        )
        return output
    # Rows are independent; tile large batches to fit the persistent workspace
    # instead of allocating transient device buffers on the hot path.
    num_slices = (vocab_size + 8191) // 8192
    max_rows = (_WORKSPACE_BYTES - 64) // (num_slices * 8)
    if max_rows < 1:
        raise ValueError(
            f"vocab_size={vocab_size} ({num_slices} slices) exceeds persistent "
            f"sparse softmax workspace ({_WORKSPACE_BYTES} bytes)"
        )
    if rows <= max_rows:
        mod.sparse_softmax(
            workspace,
            ids,
            scores,
            output,
            temp_arr,
            float(temp_val),
            int(vocab_size),
            enable_pdl,
        )
        return output
    for start in range(0, rows, max_rows):
        tile = slice(start, start + max_rows)
        mod.sparse_softmax(
            workspace,
            ids[tile],
            scores[tile],
            output[tile],
            None if temp_arr is None else temp_arr[tile],
            float(temp_val),
            int(vocab_size),
            enable_pdl,
        )
    return output
