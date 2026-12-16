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

"""Whether any row's Top-K/Top-P filters change it, as one device flag."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling._constants import FUSED_TOPK_TOPP_MAX_K
from tokenspeed_kernel.ops.sampling.triton._pdl import (
    pdl_launch_options,
    wait_for_predecessor,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_BLOCK_SIZE = 1024


# One program reduces every row, so the flag needs no second launch; the row
# count and view offsets are runtime values.
@triton.jit(
    do_not_specialize=["rows"],
    do_not_specialize_on_alignment=["top_ks", "top_ps"],
)
def _topk_topp_filters_any(
    top_ks,
    top_ps,
    flag,
    rows,
    max_top_k: tl.constexpr,
    include_greedy: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    wait_for_predecessor(enable_pdl)
    columns = tl.arange(0, block_size)
    found = tl.zeros((), dtype=tl.int32)
    for start in range(0, rows, block_size):
        index = start + columns
        live = index < rows
        top_k = tl.load(top_ks + index, mask=live, other=0)
        top_p = tl.load(top_ps + index, mask=live, other=1.0)
        cuts = (top_k != 1) & ((top_k <= max_top_k) | (top_p < 1.0))
        if include_greedy:
            cuts = cuts | (top_k == 1)
        found = tl.maximum(found, tl.max((live & cuts).to(tl.int32), axis=0))
    tl.store(flag, found != 0)


@register_kernel(
    "sampling",
    "topk_topp_filters_any",
    name="triton_topk_topp_filters_any",
    solution="triton",
    signatures=format_signatures("top_ps", "dense", {torch.float32}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PERFORMANT,
)
def triton_topk_topp_filters_any(
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    flag: torch.Tensor,
    *,
    include_greedy: bool,
) -> None:
    """Write ``flag``; see ``sampling.topk_topp_filters_any``."""
    enable_pdl, launch_options = pdl_launch_options()
    _topk_topp_filters_any[(1,)](
        top_ks,
        top_ps,
        flag,
        top_ks.shape[0],
        max_top_k=FUSED_TOPK_TOPP_MAX_K,
        include_greedy=include_greedy,
        block_size=_BLOCK_SIZE,
        enable_pdl=enable_pdl,
        **launch_options,
    )
