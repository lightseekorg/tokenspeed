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

"""Gather a decode forward's input tokens from the per-slot window in one launch.

Every decode request feeds the target its slot's next verify window: the last
verified token, then the drafter's candidates. The tokens were written by the
previous round's sampler and drafter, so each is bounded into its vocabulary
before the embedding gather reads it: the first token by the input
vocabulary, a candidate by the output vocabulary it is verified against. On
CUDA (and ROCm) devices one Triton launch gathers and bounds every request's
row; other devices run the same integer arithmetic as tensor ops. Whether a
bound applies is fixed per server, so it selects the kernel's binary.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["gather_decode_input_ids"]

_BLOCK = 128


@triton.jit(
    do_not_specialize=[
        "batch_size",
        "width",
        "stride_window",
        "stride_out",
        "first_token_limit",
        "candidate_limit",
    ]
)
def _gather_decode_input_ids_kernel(
    window_ptr,
    req_pool_indices_ptr,
    out_ptr,
    batch_size,
    width,
    stride_window,
    stride_out,
    first_token_limit,
    candidate_limit,
    BLOCK: tl.constexpr,
    BOUND_FIRST_TOKEN: tl.constexpr,
    BOUND_CANDIDATES: tl.constexpr,
):
    requests = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = requests < batch_size
    slots = tl.load(req_pool_indices_ptr + requests, mask=live, other=0).to(tl.int64)
    source = window_ptr + slots * stride_window
    destination = out_ptr + requests.to(tl.int64) * stride_out
    token = tl.load(source, mask=live, other=0)
    if BOUND_FIRST_TOKEN:
        token = tl.minimum(tl.maximum(token, 0), first_token_limit - 1)
    tl.store(destination, token, mask=live)
    for column in range(1, width):
        token = tl.load(source + column, mask=live, other=0)
        if BOUND_CANDIDATES:
            token = tl.minimum(tl.maximum(token, 0), candidate_limit - 1)
        tl.store(destination + column, token, mask=live)


def _gather_decode_input_ids_torch(
    window: torch.Tensor,
    req_pool_indices: torch.Tensor,
    first_token_limit: int | None,
    candidate_limit: int | None,
    out: torch.Tensor,
) -> None:
    rows = window.index_select(0, req_pool_indices)
    if first_token_limit is not None:
        rows[:, :1].clamp_(0, first_token_limit - 1)
    if candidate_limit is not None:
        rows[:, 1:].clamp_(0, candidate_limit - 1)
    out.copy_(rows)


def gather_decode_input_ids(
    window: torch.Tensor,
    req_pool_indices: torch.Tensor,
    out: torch.Tensor,
    *,
    first_token_limit: int | None,
    candidate_limit: int | None,
) -> None:
    """Write each decode request's verify window into ``out``, bounded.

    Args:
        window: ``[pool, width]`` int32 next verify window of every slot with
            dense columns: the last verified token, then the candidates.
        req_pool_indices: ``[batch]`` contiguous int64 slot of every request.
        out: ``[batch, width]`` int32 destination with dense columns.
        first_token_limit: Tokens the model's input embedding holds; the
            first column is clamped to ``[0, first_token_limit - 1]``. None
            copies the column as written (a caller that still reads the
            tokens raw bounds them itself afterwards).
        candidate_limit: Tokens a candidate may be; the other columns are
            clamped to ``[0, candidate_limit - 1]``. None copies them as
            written.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the gather
            indexes with, or a limit is not positive.
    """
    if window.ndim != 2 or window.dtype != torch.int32 or window.stride(1) != 1:
        raise ValueError("window must be a 2D int32 tensor with dense columns")
    if (
        req_pool_indices.ndim != 1
        or req_pool_indices.dtype != torch.int64
        or not req_pool_indices.is_contiguous()
    ):
        raise ValueError("req_pool_indices must be a contiguous 1D int64 tensor")
    batch_size = req_pool_indices.shape[0]
    width = window.shape[1]
    if (
        out.shape != (batch_size, width)
        or out.dtype != torch.int32
        or (width > 1 and out.stride(1) != 1)
    ):
        raise ValueError(
            f"out must be int32 [{batch_size}, {width}] with dense columns"
        )
    if any(
        limit is not None and limit < 1
        for limit in (first_token_limit, candidate_limit)
    ):
        raise ValueError("the token limits must be positive")
    if any(t.device != window.device for t in (req_pool_indices, out)):
        raise ValueError("gather_decode_input_ids needs colocated tensors")
    if batch_size == 0:
        return
    if window.device.type != "cuda":
        _gather_decode_input_ids_torch(
            window, req_pool_indices, first_token_limit, candidate_limit, out
        )
        return
    _gather_decode_input_ids_kernel[(triton.cdiv(batch_size, _BLOCK),)](
        window,
        req_pool_indices,
        out,
        batch_size,
        width,
        window.stride(0),
        out.stride(0),
        0 if first_token_limit is None else first_token_limit,
        0 if candidate_limit is None else candidate_limit,
        BLOCK=_BLOCK,
        BOUND_FIRST_TOKEN=first_token_limit is not None,
        BOUND_CANDIDATES=candidate_limit is not None,
        num_warps=1,
    )
