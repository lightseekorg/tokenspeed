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

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass
class AdaptiveVerifyLayout:
    """source_rows is a 1D [T] input map, not a 2D [B,W] accepted-output map.
    live_rows excludes graph padding and requests outside the actual batch.
    """

    query_capacity: int
    candidate_width: int
    query_start_loc: "Tensor"
    source_rows: "Tensor"
    live_rows: "Tensor | None" = None
    replay_variant: str = "default"
    widths: tuple[int, ...] = ()
    scatter_rows: "Tensor | None" = None
    owns_recurrent_state_commit: bool = False

    def decode_write_locations(self, group_id: str) -> "Tensor | None":
        """Optional device-resolved decode write locations for one cache group.

        ``group_id`` is the writing layer's cache group; a layout that only
        resolves some groups returns None for the rest so they keep the
        standard ``source_rows`` gather.
        """
        return None


def layout_owns_recurrent_state_commit(layout: object) -> bool:
    """Return True when a verify layout declares ownership of recurrent state commit."""
    return (
        isinstance(layout, AdaptiveVerifyLayout) and layout.owns_recurrent_state_commit
    )


def mark_verify_live_rows(
    mask: "Tensor", query_start_loc: "Tensor", *, actual_bs: int
) -> None:
    import torch

    rows = torch.arange(mask.numel(), device=mask.device)
    torch.lt(rows, query_start_loc[actual_bs], out=mask)


def verify_layout_indices(
    counts: tuple[int, ...],
    *,
    candidate_width: int,
    query_capacity: int,
    allow_idle: bool = False,
) -> tuple[list[int], list[int]]:
    if (
        not counts
        or candidate_width < 1
        or any(not (0 if allow_idle else 1) <= n <= candidate_width for n in counts)
    ):
        raise ValueError("counts must be nonnegative and fit the draft")
    if not sum(counts) <= query_capacity <= len(counts) * candidate_width:
        raise ValueError("query capacity must cover assigned rows")
    rows = [r * candidate_width + c for r, n in enumerate(counts) for c in range(n)]
    starts = [0]
    for n in counts:
        starts.append(starts[-1] + n)
    return rows, starts


@dataclass(frozen=True)
class AcceptedVerifyRows:
    """Committed input prefix and its last CSR row."""

    counts: "Tensor"
    last_rows: "Tensor"


def accepted_verify_rows(
    layout: AdaptiveVerifyLayout, accepted_lengths: "Tensor"
) -> AcceptedVerifyRows:
    """Map final (after stop/EOS) lengths to target hidden/KV input rows.

    Zero commits and idle intervals have last_rows=-1 and no source rows.
    The correction/bonus output has no hidden of its own in this round.
    """
    import torch

    starts = layout.query_start_loc[:-1]
    widths = layout.query_start_loc[1:] - starts
    counts = torch.minimum(accepted_lengths.to(torch.int64).clamp_min(0), widths)
    last = torch.where(counts > 0, starts + counts - 1, -1)
    return AcceptedVerifyRows(counts.to(torch.int32), last)


def packed_cache_lengths(seq_lens, indptr, width, *, out):
    """Visible cached suffix lengths with the uncomputed verify suffix removed."""
    out.copy_((seq_lens - width + indptr.diff()).clamp_min(1))


def packed_commit_lengths(accepted, indptr):
    """Never publish a recurrent endpoint beyond a live CSR prefix."""
    import torch

    return torch.minimum(
        accepted.clamp_min(0), indptr.diff()[: accepted.numel()].to(accepted.dtype)
    )
