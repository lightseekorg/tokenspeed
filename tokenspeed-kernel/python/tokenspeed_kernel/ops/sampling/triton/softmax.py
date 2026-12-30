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

"""Row softmax at a per-row temperature (the no-filter route's verify p').

``softmax_row_stats`` keeps only each row's ``(max, 1 / sum, 1 / T)``: a
kernel holding them recomputes any entry of the row with
``softmax_value``, bit for bit the entry ``softmax_rows`` writes.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["softmax_row_stats", "softmax_rows"]

_SOFTMAX_BLOCK = 4096


@triton.jit
def _row_inv_temperature(temperature_ptr, index_ptr, row, rows_per_index):
    """``1 / T`` of a row, 0 at ``T == 0``; ``T`` read at ``index[row //
    rows_per_index]`` when ``index_ptr`` is given, else at ``row``."""
    if index_ptr is None:
        temperature = tl.load(temperature_ptr + row)
    else:
        temperature = tl.load(
            temperature_ptr + tl.load(index_ptr + row // rows_per_index).to(tl.int64)
        )
    temperature = temperature.to(tl.float32)
    return tl.where(temperature == 0.0, 0.0, 1.0 / temperature)


@triton.jit
def _softmax_row_max_inv_sum(logits_row, inv_temp, vocab_size, BLOCK: tl.constexpr):
    """``(max, 1 / sum(exp(x - max)))`` of a row of ``x = logits * inv_temp``
    (max 0 when every entry is -inf)."""
    cols = tl.arange(0, BLOCK)
    # Per-lane running max and sum of exp(x - max), merged at the end.
    run_max = tl.full((BLOCK,), float("-inf"), tl.float32)
    run_sum = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, vocab_size, BLOCK):
        mask = start + cols < vocab_size
        x = tl.load(logits_row + start + cols, mask=mask, other=float("-inf"))
        x = tl.where(mask, x.to(tl.float32) * inv_temp, float("-inf"))
        new_max = tl.maximum(run_max, x)
        safe = tl.where(new_max == float("-inf"), 0.0, new_max)
        run_sum = run_sum * tl.exp(run_max - safe) + tl.exp(x - safe)
        run_max = new_max
    row_max = tl.max(run_max, axis=0)
    safe_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    total = tl.sum(run_sum * tl.exp(run_max - safe_max), axis=0)
    return safe_max, 1.0 / total


@triton.jit
def softmax_value(logits, inv_temp, row_max, inv_sum):
    """Entries of ``softmax(logits * inv_temp)`` from the row's
    ``softmax_row_stats``, bit for bit as ``softmax_rows`` writes them."""
    x = logits.to(tl.float32) * inv_temp
    return tl.exp(x - row_max) * inv_sum


@triton.jit(do_not_specialize=["rows_per_index", "logits_row_stride", "out_row_stride"])
def _softmax_rows_kernel(
    logits_ptr,
    temperature_ptr,
    index_ptr,
    out_ptr,
    rows_per_index,
    logits_row_stride,
    out_row_stride,
    vocab_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    inv_temp = _row_inv_temperature(temperature_ptr, index_ptr, row, rows_per_index)
    logits_row = logits_ptr + row.to(tl.int64) * logits_row_stride
    out_row = out_ptr + row.to(tl.int64) * out_row_stride
    cols = tl.arange(0, BLOCK)
    safe_max, inv_total = _softmax_row_max_inv_sum(
        logits_row, inv_temp, vocab_size, BLOCK
    )
    for start in range(0, vocab_size, BLOCK):
        mask = start + cols < vocab_size
        x = tl.load(logits_row + start + cols, mask=mask, other=float("-inf"))
        tl.store(
            out_row + start + cols,
            softmax_value(x, inv_temp, safe_max, inv_total),
            mask=mask,
        )


@triton.jit(do_not_specialize=["rows_per_index", "logits_row_stride"])
def _softmax_row_stats_kernel(
    logits_ptr,
    temperature_ptr,
    index_ptr,
    stats_ptr,
    rows_per_index,
    logits_row_stride,
    vocab_size,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    inv_temp = _row_inv_temperature(temperature_ptr, index_ptr, row, rows_per_index)
    logits_row = logits_ptr + row.to(tl.int64) * logits_row_stride
    safe_max, inv_total = _softmax_row_max_inv_sum(
        logits_row, inv_temp, vocab_size, BLOCK
    )
    stats = stats_ptr + row.to(tl.int64) * 3
    tl.store(stats, safe_max)
    tl.store(stats + 1, inv_total)
    tl.store(stats + 2, inv_temp)


def _check_temperatures(
    op: str, temperature: torch.Tensor, index: torch.Tensor | None, rows: int
) -> None:
    """``_row_inv_temperature`` reads ``temperature`` (fp32) and ``index``
    as contiguous vectors."""
    if temperature.dtype != torch.float32:
        raise ValueError(f"{op}: temperature must be fp32")
    if temperature.dim() != 1 or not temperature.is_contiguous():
        raise ValueError(
            f"{op}: temperature must be a contiguous vector, got shape "
            f"{tuple(temperature.shape)} stride {temperature.stride()}"
        )
    if index is not None and (index.dim() != 1 or not index.is_contiguous()):
        raise ValueError(
            f"{op}: index must be a contiguous vector, got shape "
            f"{tuple(index.shape)} stride {index.stride()}"
        )
    if index is None and temperature.numel() < rows:
        raise ValueError(f"{op}: {temperature.numel()} temperatures for {rows} rows")


def softmax_rows(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    out: torch.Tensor,
    *,
    index: torch.Tensor | None,
    rows_per_index: int,
) -> torch.Tensor:
    """``out[r] = softmax(logits[r] / T_r)`` in fp32.

    Args:
        logits: ``[rows, V]`` fp32/fp16/bf16, unit column stride.
        temperature: Contiguous fp32 temperatures: ``[rows]`` when ``index``
            is None, else indexed by ``index``. ``T == 0`` scales the logits
            by 0, as the CUDA softmax does.
        out: ``[rows, V]`` fp32, unit column stride.
        index: Contiguous ``[rows // rows_per_index]`` int32/int64 entry of
            ``temperature`` for each run of ``rows_per_index`` rows (pool
            slots of a verify window), or None.
        rows_per_index: Rows sharing one ``index`` entry; 1 without one.

    Returns:
        ``out``.
    """
    rows, vocab_size = logits.shape
    if logits.stride(1) != 1 or out.stride(1) != 1 or out.shape != logits.shape:
        raise ValueError(
            f"softmax_rows: logits {tuple(logits.shape)} and out "
            f"{tuple(out.shape)} must match with unit column strides"
        )
    if out.dtype != torch.float32:
        raise ValueError("softmax_rows: out must be fp32")
    _check_temperatures("softmax_rows", temperature, index, rows)
    if rows == 0:
        return out
    _softmax_rows_kernel[(rows,)](
        logits,
        temperature,
        index,
        out,
        rows_per_index,
        logits.stride(0),
        out.stride(0),
        vocab_size,
        BLOCK=_SOFTMAX_BLOCK,
        num_warps=8,
    )
    return out


def softmax_row_stats(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    out: torch.Tensor,
    *,
    index: torch.Tensor | None,
    rows_per_index: int,
) -> torch.Tensor:
    """Each row's ``(max, 1 / sum, 1 / T)`` of ``softmax(logits[r] / T_r)``
    (the reduction ``softmax_rows`` runs), from which ``softmax_value``
    recomputes any entry of the row bit for bit.

    Args:
        logits, temperature, index, rows_per_index: As ``softmax_rows``.
        out: ``[rows, 3]`` fp32, contiguous: the row's max of ``logits / T``
            (0 when every entry is -inf), the inverse of its sum of
            ``exp(logits / T - max)`` and ``1 / T`` (0 at ``T == 0``).

    Returns:
        ``out``.
    """
    rows = logits.shape[0]
    if logits.stride(1) != 1 or out.shape != (rows, 3) or not out.is_contiguous():
        raise ValueError(
            f"softmax_row_stats: logits {tuple(logits.shape)} needs a unit column "
            f"stride and out a contiguous ({rows}, 3), got {tuple(out.shape)}"
        )
    if out.dtype != torch.float32:
        raise ValueError("softmax_row_stats: out must be fp32")
    _check_temperatures("softmax_row_stats", temperature, index, rows)
    if rows == 0:
        return out
    # The reduction of softmax_rows: same block and warps, so the same order.
    _softmax_row_stats_kernel[(rows,)](
        logits,
        temperature,
        index,
        out,
        rows_per_index,
        logits.stride(0),
        logits.shape[1],
        BLOCK=_SOFTMAX_BLOCK,
        num_warps=8,
    )
    return out
