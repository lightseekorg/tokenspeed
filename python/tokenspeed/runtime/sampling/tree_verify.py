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

"""The draft trees a sampling backend verifies (--speculative-eagle-topk > 1)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "DraftTreeQ",
    "TreeVerifyBatch",
    "accepted_path_rows",
    "packed_accepted_path_rows",
]


@dataclass(frozen=True)
class DraftTreeQ:
    """Each pool slot's draft distributions behind its next-round tree (sampled
    trees) or chain (the sparse DFlash2 walk): the q a
    sampled node's siblings were drawn from, for the verifier's rejection
    sampling. Indexed by ``req_pool_idx``.

    A chain's node 0 is the anchor (slot ``-1``) and node ``i`` reads slot
    ``i - 1``, the q of draft step ``i - 1``, at lane ``pos[:, i]``; a
    request without a proposal has ``-1`` on every node. The DFlash2 walk
    (``dflash2_sample_path``) writes its chains into these tables in place.

    Attributes:
        q: ``[rows, S, NC]`` fp32 q of each expanded row (slot) over its
            candidates.
        q_ids: ``[rows, S, NC]`` int32 the candidates' token ids.
        slot: ``[rows, N]`` int32 per tree node, the slot its parent's q is in;
            ``-1`` for the root and deterministic nodes.
        pos: ``[rows, N]`` int32 per tree node, its position in that q.
    """

    q: torch.Tensor
    q_ids: torch.Tensor
    slot: torch.Tensor
    pos: torch.Tensor

    def dense_chain(self, slots: torch.Tensor, vocab_size: int) -> torch.Tensor:
        """Expand the selector's distinct target IDs, with zero off support."""
        q = self.q.index_select(0, slots)
        ids = self.q_ids.index_select(0, slots).long()
        rows = q.new_zeros((*q.shape[:2], vocab_size))
        return rows.scatter_(2, ids.clamp(0, vocab_size - 1), q)

    def load_chain(
        self, slot: int, rows: torch.Tensor, candidates: torch.Tensor
    ) -> None:
        """Recover all nonzero lanes. Overflow invalidates the proposal slot."""
        k = self.q.shape[-1]
        if not 0 < k <= rows.shape[1]:
            raise ValueError("DFlash2 selector width must fit the target vocabulary")
        values, ids = rows.topk(min(k + 1, rows.shape[1]), dim=1)
        # The extra lane detects lost support. Sum only the recovered lanes,
        # with a margin for the selector's FP32 softmax and reduction.
        fits = (values[:, k:] == 0).all(dim=1) & (rows.amin(dim=1) >= 0)
        values, ids = values[:, :k], ids[:, :k]
        fits &= (values[:, 0] <= 1) & ((values.sum(dim=1) - 1).abs() <= 1e-5)
        match = (ids == candidates[:, None]) & (values > 0)
        self.q[slot].copy_(values)
        self.q_ids[slot].copy_(ids)
        self.pos[slot, 1:].copy_(match.int().argmax(dim=1))
        steps = torch.arange(rows.shape[0], device=rows.device, dtype=torch.int32)
        self.slot[slot, 1:].copy_(torch.where(fits & match.any(dim=1), steps, -1))

    @classmethod
    def zeros(
        cls,
        rows: int,
        num_slots: int,
        num_candidates: int,
        num_nodes: int,
        device: torch.device | str,
    ) -> DraftTreeQ:
        """Empty tables: every node deterministic (slot ``-1``)."""
        shape = (rows, num_slots, num_candidates)
        return cls(
            q=torch.zeros(shape, dtype=torch.float32, device=device),
            q_ids=torch.zeros(shape, dtype=torch.int32, device=device),
            slot=torch.full((rows, num_nodes), -1, dtype=torch.int32, device=device),
            pos=torch.zeros((rows, num_nodes), dtype=torch.int32, device=device),
        )


@dataclass(frozen=True)
class TreeVerifyBatch:
    """This step's draft trees, one per request of the verify window.

    Attributes:
        parents: ``[bs, N]`` int32 parent node, ``-1`` for the root; a parent
            precedes its children.
        depths: ``[bs, N]`` int32 node depth, 0 for the root.
        draft_q: The draft distributions of sampled trees (None: every node
            deterministic), read at the requests' pool slots.
    """

    parents: torch.Tensor
    depths: torch.Tensor
    draft_q: DraftTreeQ | None


def accepted_path_rows(path: torch.Tensor) -> torch.Tensor:
    """``[bs * N]`` window row of each packed prediction: the accepted path
    first, then identity.

    Args:
        path: ``[bs, N]`` accepted path, root first, ``-1`` past it.
    """
    bs, n = path.shape
    path = path.long()
    nodes = torch.arange(n, device=path.device)
    local = torch.where(path >= 0, path, nodes)
    return (local + torch.arange(bs, device=path.device)[:, None] * n).view(-1)


def packed_accepted_path_rows(
    accept_index: torch.Tensor, query_start_loc: torch.Tensor
) -> torch.Tensor:
    """Maps flat chain-verifier acceptance indices to packed target rows.

    ``accept_index[b, i]`` is ``b * width + column`` for an emitted token and
    ``-1`` past the accepted length. Unused predictions score against the
    request's anchor row; accept lengths exclude them from the output.
    """
    bs, n = accept_index.shape
    if query_start_loc.shape != (bs + 1,):
        raise ValueError("packed accepted paths require one CSR bound per request")
    flat = accept_index.long()
    request_base = torch.arange(bs, device=flat.device)[:, None] * n
    columns = torch.where(flat >= 0, flat - request_base, 0)
    return (query_start_loc[:-1, None] + columns).view(-1)
