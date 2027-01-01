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

"""Graph-capturable DSpark prefix allocation with linear device scratch."""

import torch


def ascend_dsv41_verify_layout(
    scores,
    query_capacity,
    rows_out,
    indptr_out,
    counts_out,
    valid_out,
    *,
    latest_scores,
    request_slots,
    active_count,
):
    """Write the DSV41 verify-layout ABI into caller-owned device buffers.

    ``scores`` is FP32 history [B,D]. Finite current slot rows take precedence;
    otherwise the complete history row is used. Reserve one anchor per row,
    including padding, and rank the remaining live draft gains globally with
    request-major ties. Unknown live rows require all D draft queries; an
    insufficient capacity publishes an invalid anchor-only layout.

    All intermediate tensors have O(B*D) elements. Tensor values stay on device
    so the same captured graph reads updated scores, slots and active_count.
    """
    bs, draft = scores.shape
    device = scores.device
    live = torch.arange(bs, device=device) < (
        bs if active_count is None else active_count.reshape(())
    )
    if latest_scores is not None and latest_scores.shape[0]:
        slots = request_slots.to(torch.int64)
        slot_valid = (slots >= 0) & (slots < latest_scores.shape[0])
        latest = latest_scores.index_select(
            0, slots.clamp(0, latest_scores.shape[0] - 1)
        )
        use_latest = slot_valid & torch.isfinite(latest).all(dim=1)
        scores = torch.where(use_latest[:, None], latest, scores)
    finite = torch.isfinite(scores).all(dim=1)
    probabilities = torch.sigmoid(scores.clamp(-60, 60))
    # Preserve FP32 sequential products, including rounding at each position.
    # Parallel cumprod implementations can change cutoff ordering near ties.
    survival = torch.ones(bs, dtype=torch.float32, device=device)
    gains = []
    for column in range(draft):
        survival = survival * probabilities[:, column]
        gains.append(survival)
    gains = torch.stack(gains, dim=1)
    gains = torch.where(finite[:, None], gains, float("inf"))
    gains = torch.where(live[:, None], gains, -float("inf")).flatten()
    order = torch.argsort(gains, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(0, order, torch.arange(bs * draft, device=device))
    extra = query_capacity - bs
    wins = (ranks.reshape(bs, draft) < extra) & live[:, None]
    valid = ((~finite) & live).sum() * draft <= extra
    counts = 1 + wins.sum(dim=1)
    counts_out.copy_(torch.where(valid, counts, 1))
    valid_out.copy_(valid)
    indptr_out[0].zero_()
    torch.cumsum(counts_out, dim=0, out=indptr_out[1:])
    positions = torch.arange(query_capacity, dtype=torch.int64, device=device)
    owners = torch.searchsorted(indptr_out[1:], positions, right=True).clamp_max(bs - 1)
    rows = owners * (draft + 1) + positions - indptr_out[owners]
    rows_out.copy_(torch.where(positions < indptr_out[-1], rows, 0))
