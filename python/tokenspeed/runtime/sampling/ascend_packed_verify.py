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
    probs,
    candidates,
    indptr,
    coins,
    *,
    recorded,
    threshold_single,
    threshold_acc,
    recorded_slots=None,
):
    batch, width = candidates.shape
    columns = torch.arange(width - 1, device=probs.device)[None, :]
    lengths = indptr.diff()
    rows = (indptr[:-1, None] + columns).clamp_max(probs.shape[0] - 1)
    next_ids = candidates[:, 1:].long()
    safe_ids = next_ids.clamp(0, probs.shape[-1] - 1)
    in_vocab = next_ids == safe_ids
    px = probs[rows, safe_ids]
    valid = columns < lengths[:, None] - 1
    if recorded is None:
        accepted = (px >= threshold_single) | (
            coins[:, :-1] <= px / max(threshold_acc, 1e-9)
        )
    else:
        slots = (
            torch.arange(batch, device=probs.device)
            if recorded_slots is None
            else recorded_slots
        )
        qx = recorded[slots[:, None], columns, safe_ids]
        valid_q = in_vocab & (qx <= DRAFT_REJECT_THRESHOLD)
        accepted = valid_q & (qx > 0) & (coins[:, :-1] * qx < px)
    count = (accepted & valid & in_vocab).long().cumprod(1).sum(1)
    final_row = (indptr[:-1] + count).clamp_max(probs.shape[0] - 1)
    residual = probs.index_select(0, final_row)
    rejected = count < lengths - 1
    if recorded is None:
        rejected_id = candidates.gather(
            1, (count + 1).clamp_max(width - 1)[:, None]
        ).long()
        lanes = torch.arange(probs.shape[-1], device=probs.device)[None, :]
        residual = residual.masked_fill(rejected[:, None] & (lanes == rejected_id), 0)
    else:
        batch_rows = torch.arange(batch, device=probs.device)
        q_final = recorded[slots, count]
        has_q = rejected & valid_q[batch_rows, count.clamp_max(width - 2)]
        remainder = (residual - q_final).clamp_min_(0)
        mass = remainder.sum(1, keepdim=True)
        residual = torch.where(
            has_q[:, None] & (mass > 0),
            remainder / mass.clamp_min(1e-38),
            residual,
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
    recorded,
    threshold_single,
    threshold_acc,
    recorded_slots=None,
):
    from tokenspeed_kernel.ops.sampling.ascend import sample_from_probs

    count, residual = packed_acceptance(
        probs,
        candidates,
        indptr,
        coins,
        recorded=recorded,
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        recorded_slots=recorded_slots,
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
