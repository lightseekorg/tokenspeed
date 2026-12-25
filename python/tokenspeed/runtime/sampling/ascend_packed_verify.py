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

"""Vectorized CSR chain acceptance with the packaged Ascend CDF sampler."""

import torch

from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD


def packed_acceptance(
    probs, candidates, indptr, coins, *, draft_probs, draft_pool_indices
):
    batch, width = candidates.shape
    columns = torch.arange(width - 1, device=probs.device)[None, :]
    lengths = indptr.diff()
    rows = (indptr[:-1, None] + columns).clamp_max(probs.shape[0] - 1)
    next_ids = candidates[:, 1:].long()
    in_vocab = (next_ids >= 0) & (next_ids < probs.shape[1])
    safe_ids = next_ids.clamp(0, probs.shape[1] - 1)
    px = probs[rows, safe_ids]
    valid = columns < lengths[:, None] - 1
    qx = draft_probs[draft_pool_indices[:, None], columns, safe_ids]
    available = in_vocab & (qx <= DRAFT_REJECT_THRESHOLD)
    accepted = available & (qx > 0) & (coins[:, :-1] * qx < px)
    count = (accepted & valid).long().cumprod(1).sum(1)
    final_row = (indptr[:-1] + count).clamp_max(probs.shape[0] - 1)
    residual = probs.index_select(0, final_row)
    rejected = count < lengths - 1
    # Only the first rejected row needs a full proposal, never a bonus row.
    step = count.clamp_max(width - 2)
    q_final = draft_probs[draft_pool_indices, step]
    subtract = rejected & available.gather(1, step[:, None]).squeeze(1)
    difference = (residual - q_final).clamp_min(0)
    mass = difference.sum(1, keepdim=True)
    residual = torch.where(
        subtract[:, None] & (mass > 0), difference / mass.clamp_min(1e-38), residual
    )
    return count, residual


def verify_packed_chain(
    probs,
    candidates,
    indptr,
    coins,
    final_coins,
    workspace,
    *,
    draft_probs,
    draft_pool_indices
):
    from tokenspeed_kernel.ops.sampling.ascend import sample_from_probs

    count, residual = packed_acceptance(
        probs,
        candidates,
        indptr,
        coins,
        draft_probs=draft_probs,
        draft_pool_indices=draft_pool_indices,
    )
    if final_coins.ndim == 2:
        final_coins = final_coins.gather(1, count[:, None]).squeeze(1)
    bonus = sample_from_probs(residual.contiguous(), final_coins, workspace)
    columns = torch.arange(candidates.shape[1], device=probs.device)[None, :]
    next_ids = torch.cat((candidates[:, 1:], candidates[:, -1:]), dim=1)
    output = torch.where(columns < count[:, None], next_ids, 0).to(torch.int32)
    output.scatter_(1, count[:, None], bonus[:, None])
    lengths = torch.where(indptr.diff() > 0, count + 1, 0).to(torch.int32)
    return output.flatten(), lengths
