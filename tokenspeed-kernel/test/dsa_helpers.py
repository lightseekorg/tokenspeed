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

"""Construct a forward plan from the tensors used by a DSA kernel test."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention import dsa


def make_dsa_decode_plan(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_k_cache: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    batch_invariant: bool,
    slot_order: str,
    logits_dtype: torch.dtype,
    q_len_per_req: int = 1,
    topk_layout: str = "global_slots",
    index_k_format: str | None = None,
    forced_initial_local: bool = False,
    required_features: frozenset[str] = frozenset(),
    solution: str | None = None,
    override: str | None = None,
) -> dsa.DSADecodePlan:
    head_dim = dsa._index_query_head_dim(q)
    config = dsa.DSADecodeTopKConfig(
        page_size=page_size,
        index_heads=q.shape[1],
        head_dim=head_dim,
        topk=topk,
        q_dtype=q.dtype,
        weights_dtype=weights.dtype,
        logits_dtype=logits_dtype,
        slot_order=slot_order,
        batch_invariant=batch_invariant,
        forced_initial_local=forced_initial_local,
        topk_layout=topk_layout,
        required_features=required_features,
        **dsa._index_k_plane_traits(index_k_cache, head_dim, index_k_format),
    )
    return dsa.dsa_plan(
        config=config,
        seq_lens_2d=seq_lens[:, None].expand(-1, q_len_per_req),
        solution=solution,
        override=override,
    )
