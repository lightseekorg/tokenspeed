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

"""Triton sampling helper kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.jit
def verify_row_coordinates(row, owners, indptr, W: tl.constexpr):
    if owners is None:
        req = row // W
        pos = row % W
        draft = pos < W - 1
        live = True
    else:
        req = tl.load(owners + row).to(tl.int64)
        start = tl.load(indptr + req)
        end = tl.load(indptr + req + 1)
        pos = (row - start).to(tl.int32)
        draft = row + 1 < end
        live = row < end
    return req.to(tl.int64), pos, draft, live


def check_draft_q_inputs(
    *,
    fn_name: str,
    rows: int,
    num_tokens_per_req: int,
    req_pool_indices: torch.Tensor,
    candidates: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    slot: torch.Tensor,
    pos: torch.Tensor,
    row_accept: torch.Tensor,
    row_token: torch.Tensor,
    query_start_loc: torch.Tensor | None = None,
    row_owners: torch.Tensor | None = None,
) -> int:
    """Validate the draft-q and per-row output arguments of a verify kernel.

    Args:
        fn_name: The calling kernel's name, for error messages.
        rows: Verify rows of the call (requests times window width).
        num_tokens_per_req: Verify window width ``N``.
        req_pool_indices: ``[bs]`` int32 pool slot of each request.
        candidates: ``[bs, N]`` int32 verify window.
        q: ``[pool, S, K]`` fp32 recorded draft probabilities.
        q_ids: ``[pool, S, K]`` int32 their token ids.
        slot: ``[pool, >= N]`` int32 q row of each window node.
        pos: ``[pool, >= N]`` int32 lane of each window node in that row.
        row_accept: ``[rows]`` int32 output.
        row_token: ``[rows]`` int32 output.

    Returns:
        The number of candidates per recorded q row.

    Raises:
        ValueError: An argument has the wrong shape, dtype, layout or device.
    """
    if candidates.ndim != 2:
        raise ValueError(f"{fn_name}: candidates must be 2D, got {candidates.ndim}D")
    bs = candidates.shape[0]
    if num_tokens_per_req < 1 or candidates.shape[1] != num_tokens_per_req:
        raise ValueError(
            f"{fn_name}: candidates width {candidates.shape[1]} must equal "
            f"num_tokens_per_req {num_tokens_per_req} >= 1"
        )
    if query_start_loc is None and rows != bs * num_tokens_per_req:
        raise ValueError(
            f"{fn_name}: logits rows {rows} must be {bs} requests x "
            f"{num_tokens_per_req} tokens"
        )
    if (query_start_loc is None) != (row_owners is None):
        raise ValueError("packed verify needs both CSR boundaries and row owners")
    if query_start_loc is not None and (
        query_start_loc.shape != (bs + 1,)
        or row_owners.shape != (rows,)
        or not query_start_loc.is_contiguous()
        or not row_owners.is_contiguous()
        or any(
            t.dtype not in (torch.int32, torch.int64) or t.device.type != "cuda"
            for t in (query_start_loc, row_owners)
        )
    ):
        raise ValueError("invalid CSR verify row mapping")
    if req_pool_indices.shape != (bs,):
        raise ValueError(
            f"{fn_name}: req_pool_indices shape {tuple(req_pool_indices.shape)} "
            f"must be {(bs,)}"
        )
    if q.ndim != 3 or q_ids.shape != q.shape:
        raise ValueError(
            f"{fn_name}: q and q_ids must be matching [pool, S, K] tensors, got "
            f"{tuple(q.shape)} and {tuple(q_ids.shape)}"
        )
    if q.stride() != q_ids.stride() or q.stride(2) != 1:
        raise ValueError(
            f"{fn_name}: q and q_ids need equal strides and a contiguous "
            "candidate dimension"
        )
    if (
        slot.ndim != 2
        or slot.shape[1] < num_tokens_per_req
        or pos.shape != slot.shape
        or pos.stride() != slot.stride()
        or slot.stride(1) != 1
    ):
        raise ValueError(
            f"{fn_name}: slot and pos must be matching [pool, >= "
            f"{num_tokens_per_req}] tensors with contiguous rows, got "
            f"{tuple(slot.shape)} and {tuple(pos.shape)}"
        )
    if row_accept.shape != (rows,) or row_token.shape != (rows,):
        raise ValueError(
            f"{fn_name}: row_accept and row_token must be [{rows}], got "
            f"{tuple(row_accept.shape)} and {tuple(row_token.shape)}"
        )
    for name, tensor, dtype in (
        ("req_pool_indices", req_pool_indices, torch.int32),
        ("candidates", candidates, torch.int32),
        ("q", q, torch.float32),
        ("q_ids", q_ids, torch.int32),
        ("slot", slot, torch.int32),
        ("pos", pos, torch.int32),
        ("row_accept", row_accept, torch.int32),
        ("row_token", row_token, torch.int32),
    ):
        if tensor.dtype != dtype:
            raise ValueError(f"{fn_name}: {name} must be {dtype}, got {tensor.dtype}")
        if tensor.device.type != "cuda":
            raise ValueError(f"{fn_name}: {name} must be CUDA")
    return q.shape[2]
