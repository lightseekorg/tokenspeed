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

"""Dense target rows, original proposal coordinates, and fail-closed routing."""

import torch


def packed_verify_kind(*, speculative, dense_q, sparse_q, dp_sampling, grammar):
    """Resolve one proposal law before dispatch; never reinterpret RS as TO."""
    if dp_sampling or grammar:
        raise ValueError("packed verification does not support DP sampling or grammar")
    if dense_q and sparse_q:
        raise ValueError("packed verification requires an unambiguous proposal law")
    if speculative and not (dense_q or sparse_q):
        raise ValueError("packed RS requires recorded proposal distributions")
    if not speculative and (dense_q or sparse_q):
        raise ValueError("recorded q requires speculative sampling")
    return "dense" if dense_q else "sparse" if sparse_q else "target_only"


def packed_row_coordinates(indptr, capacity, *, owners=None):
    """Return owner, original local column, and live mask, including empty slots."""
    rows = torch.arange(capacity, device=indptr.device)
    if owners is None:
        owners = torch.searchsorted(indptr[1:], rows, right=True).clamp_max(
            indptr.numel() - 2
        )
    columns = rows - indptr[:-1].index_select(0, owners)
    return owners, columns, rows < indptr[-1]


def packed_sampling_supported(sp, *, allow_filters=False):
    """Host admission for packed temperature/top-k/top-p verification.

    Min-p, penalties, bias retain native verification; support
    for top-k/top-p does not imply support for those independent filters.
    """
    return (
        (allow_filters or (sp.top_k in (-1, 1, 1 << 30) and sp.top_p == 1))
        and sp.min_p == 0
        and sp.frequency_penalty == 0
        and sp.presence_penalty == 0
        and sp.repetition_penalty == 1
        and not sp.logit_bias
    )


def packed_dense_proposal_status(
    info,
    candidates,
    indptr,
    capacity,
    *,
    vocab_size,
    reject_threshold,
    owners=None,
    coordinates=None
):
    """Check selected q scalars without gathering or copying [T,V] laws.

    A producer-owned normalized row uses q(X) in (0,1]. The documented
    unavailable-proposal sentinel exceeds reject_threshold; it is legal and
    makes the verifier sample p directly, without accepting a proposal.
    """
    q = info.draft_probs
    if q.ndim != 3 or q.shape[1:] != (candidates.shape[1], vocab_size):
        raise ValueError("dense proposal q must retain original [slots,W,V] geometry")
    owners, columns, live = (
        packed_row_coordinates(indptr, capacity, owners=owners)
        if coordinates is None
        else coordinates
    )
    widths = indptr[1:] - indptr[:-1]
    proposal = live & (columns + 1 < widths[owners])
    slots = info.req_pool_indices[owners]
    columns = columns.clamp(0, candidates.shape[1] - 1)
    tokens = candidates[owners, (columns + 1).clamp_max(candidates.shape[1] - 1)].long()
    valid_token = (tokens >= 0) & (tokens < vocab_size)
    qx = q[slots, columns, tokens.clamp(0, vocab_size - 1)]
    missing = qx > reject_threshold
    valid = torch.isfinite(qx) & valid_token & (((qx > 0) & (qx <= 1)) | missing)
    torch._assert_async(
        torch.where(proposal, valid, True).all(), "invalid recorded proposal q"
    )
    return qx, missing


def validate_sparse_proposals(
    q, candidates, indptr, owners, columns, live, slots, vocab_size
):
    """Check only the small recorded support, never materialize a vocabulary row."""
    nodes = (columns + 1).clamp(0, candidates.shape[1] - 1)
    proposal = live & (columns + 1 < (indptr[1:] - indptr[:-1])[owners])
    record = q.slot[slots, nodes].long()
    lane = q.pos[slots, nodes].long()
    safe_record = record.clamp(0, q.q.shape[1] - 1)
    laws, ids = q.q[slots, safe_record], q.q_ids[slots, safe_record]
    safe_lane = lane.clamp(0, laws.shape[1] - 1)[:, None]
    valid = (
        (record >= 0)
        & (record < q.q.shape[1])
        & (lane >= 0)
        & (lane < laws.shape[1])
        & ((laws.sum(1) - 1).abs() <= 1e-5)
        & (laws.amin(1) >= 0)
        & ((ids >= 0) & (ids < vocab_size)).all(1)
        & (ids.gather(1, safe_lane).squeeze(1) == candidates[owners, nodes])
        & (laws.gather(1, safe_lane).squeeze(1) > 0)
    )
    torch._assert_async(
        (~proposal | (record == -1) | valid).all(), "invalid sparse q record"
    )


def packed_verify_logits(sampler, logits_output):
    from tokenspeed.runtime.sampling.utils import nan_guard_logits

    return nan_guard_logits(
        sampler._whole_logits(logits_output), sampler.config.enable_nan_detection
    )


def verify_packed_rows(self, logits_output, info, candidates, indptr, *, tree):
    from tokenspeed.runtime.sampling.utils import gather_packed_token_logprobs

    kind = packed_verify_kind(
        speculative=self.config.enable_speculative_sampling,
        dense_q=info.draft_probs is not None,
        sparse_q=info.draft_q is not None,
        dp_sampling=logits_output.logits_layout_plan is not None,
        grammar=info.vocab_mask is not None,
    )
    if tree is not None:
        raise ValueError("packed verify requires a chain")
    logits = packed_verify_logits(self, logits_output)
    candidates = candidates.to(torch.int32).contiguous()
    # This entry is used only by the explicit Triton backend and shares its
    # native row-decision kernels.
    from tokenspeed_kernel.ops.sampling.triton.packed_chain import (
        packed_chain_from_row_decisions,
    )

    from tokenspeed.runtime.sampling.backends.triton import (
        _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
        _SAMPLE_ROUTE_GUMBEL_TOP_K,
        _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
    )

    owners, columns, live = packed_row_coordinates(indptr, logits.shape[0])
    slots = info.req_pool_indices
    row_slots = slots.index_select(0, owners)
    offsets = self._prepare_sampling_offsets(info)
    bs, width = candidates.shape
    predict = self._predict_buf[: bs * width]
    indices = self._accept_index_buf[: bs * width].view(bs, width)
    lengths = self._accept_length_buf[:bs]
    native_rows = self._sample_route in (
        _SAMPLE_ROUTE_GUMBEL_NO_FILTER,
        _SAMPLE_ROUTE_GUMBEL_TOP_K,
        _SAMPLE_ROUTE_GUMBEL_TOP_K_TOP_P,
    )
    if kind == "sparse" and native_rows:
        validate_sparse_proposals(
            info.draft_q,
            candidates,
            indptr,
            owners,
            columns,
            live,
            row_slots,
            logits.shape[1],
        )
        row_accept, row_token = self._verify_packed_rows_with_draft_q(
            logits,
            None,
            self._req_pool_indices_for_kernels(slots, bs),
            offsets,
            candidates,
            info.draft_q,
            row_owners=owners,
            query_start_loc=indptr,
        )
        packed_chain_from_row_decisions(
            row_token,
            row_accept,
            candidates,
            indptr,
            predict,
            indices,
            lengths,
        )
    elif kind == "target_only":
        # The native sampler accepts a one-row request table. Map the packed
        # rows to their original pool parameters and position-keyed RNG.
        pools = (
            self._temperature_pool[row_slots],
            self._top_k_pool[row_slots],
            self._top_p_pool[row_slots],
            self._seed_pool[row_slots],
        )
        row_token = self._sample_verify_targets(
            logits,
            None,
            torch.arange(logits.shape[0], dtype=torch.int32, device=logits.device),
            pools,
            offsets[row_slots] + columns,
            logits.shape[0],
            1,
        )
        packed_chain_from_row_decisions(
            row_token,
            None,
            candidates,
            indptr,
            predict,
            indices,
            lengths,
        )
    else:
        raise ValueError("packed rejection sampling requires a native exact RS route")
    self.broadcast_verify_outputs()
    if self.config.enable_output_logprobs:
        logits_output.next_token_logprobs = gather_packed_token_logprobs(
            logits,
            predict,
            indices,
            indptr,
            logprob_order=self.config.logprob_order,
            scores=logits_output.logprob_scores,
        )
    return predict, lengths
