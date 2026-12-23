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
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled


@triton.jit(do_not_specialize=["num_tokens", "rows", "stride_row"])
def _mask_padded_routes_kernel(
    ids,
    live_requests,
    num_tokens,
    rows,
    stride_row,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = index // TOPK
    column = index % TOPK
    tokens = num_tokens.to(tl.int64)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    live = tokens * tl.load(live_requests).to(tl.int64)
    live //= tl.load(live_requests + 1)
    tl.store(ids + row * stride_row + column, -1, (row < rows) & (row >= live))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def mask_padded_routes(
    ids: torch.Tensor, num_tokens: int, live_requests: torch.Tensor
) -> None:
    """Clear routes after ``num_tokens * live_requests[0] // live_requests[1]``.

    ``ids`` is a row-strided integer routing table with contiguous top-k
    columns. ``live_requests`` is the device int32 (live, padded) request pair;
    its positive denominator and uniform rows per request belong to the caller.
    Rows beyond the staged tokens are cleared as well. No storage is allocated.
    """
    if (
        ids.ndim != 2
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_cuda
        or ids.stride(1) != 1
        or ids.shape[1] == 0
        or not 0 <= num_tokens <= ids.shape[0]
    ):
        raise ValueError("expected a CUDA integer route table and a valid token count")
    if (
        live_requests.shape != (2,)
        or live_requests.dtype != torch.int32
        or live_requests.device != ids.device
        or not live_requests.is_contiguous()
    ):
        raise ValueError("live_requests must be an int32 (live, padded) device pair")
    if ids.numel() == 0:
        return
    enable_pdl = pdl_enabled()
    _mask_padded_routes_kernel[(triton.cdiv(ids.numel(), 256),)](
        ids,
        live_requests,
        num_tokens,
        ids.shape[0],
        ids.stride(0),
        ids.shape[1],
        256,
        enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(do_not_specialize=["num_tokens", "stride_row"])
def _zero_padded_moe_rows_kernel(
    out,
    live_requests,
    num_tokens,
    stride_row,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    live = num_tokens.to(tl.int64) * tl.load(live_requests).to(tl.int64)
    live //= tl.load(live_requests + 1)
    if row >= live:
        cols = tl.arange(0, BLOCK)
        for start in tl.static_range(0, WIDTH, BLOCK):
            tl.store(
                out + row * stride_row + start + cols,
                tl.zeros([BLOCK], out.dtype.element_ty),
                start + cols < WIDTH,
            )


def zero_padded_rows(
    out: torch.Tensor, num_tokens: int, live_requests: torch.Tensor
) -> None:
    """Zero rows ``num_tokens * live_requests[0] // live_requests[1]`` and on.

    The pair is read when the kernel runs, so a captured graph zeroes each
    replay's own filler rows; (1, 1) zeroes none. One program a row; live rows
    return at once.

    Args:
        out: Row-strided ``[num_tokens, width]`` tensor with contiguous columns
            whose rows past the live count a kernel left unwritten (Gluon
            Petit's Combine writes only the live rows of a padded graph
            replay).
        num_tokens: The number of rows of ``out``.
        live_requests: The device's int32 ``(live, padded)`` request pair.

    Raises:
        ValueError: ``out`` is not a CUDA ``[num_tokens, width]`` tensor with
            contiguous columns, or ``live_requests`` is not a contiguous int32
            pair on ``out``'s device.
    """
    if (
        out.ndim != 2
        or not out.is_cuda
        or out.stride(1) != 1
        or out.shape[0] != num_tokens
    ):
        raise ValueError("expected a CUDA [num_tokens, width] row-strided tensor")
    if (
        live_requests.shape != (2,)
        or live_requests.dtype != torch.int32
        or live_requests.device != out.device
        or not live_requests.is_contiguous()
    ):
        raise ValueError("live_requests must be an int32 (live, padded) device pair")
    if out.numel() == 0:
        return
    _zero_padded_moe_rows_kernel[(num_tokens,)](
        out,
        live_requests,
        num_tokens,
        out.stride(0),
        out.shape[1],
        1024,
    )
