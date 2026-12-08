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

"""CSR target rows retain their original fixed-width candidate coordinates."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def mark_verify_live_rows(
    mask: "Tensor", query_start_loc: "Tensor", *, actual_bs: int
) -> None:
    import torch

    rows = torch.arange(mask.numel(), device=mask.device)
    torch.lt(rows, query_start_loc[actual_bs], out=mask)


def verify_layout_indices(
    counts: tuple[int, ...], *, candidate_width: int, query_capacity: int
) -> tuple[list[int], list[int]]:
    if (
        not counts
        or candidate_width < 1
        or any(not 1 <= n <= candidate_width for n in counts)
    ):
        raise ValueError("counts must include an anchor and fit the draft")
    if not sum(counts) <= query_capacity <= len(counts) * candidate_width:
        raise ValueError("query capacity must cover assigned rows")
    rows = [r * candidate_width + c for r, n in enumerate(counts) for c in range(n)]
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n)
    return rows, starts
