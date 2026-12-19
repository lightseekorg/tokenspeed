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

"""EAGLE-Harness verify graph widths and the speculative CUDA graph sizes.

Pure helpers (no device kernels: ``offline_w`` imports them on hosts
without an accelerator) that serving, ``measure_run`` and ``offline_w``
share, and the full-window record a measured batch keeps with its cost.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable

__all__ = [
    "BATCH_MIN_VERIFY_WIDTH",
    "DEFAULT_SPECULATIVE_CAPTURE_SIZE",
    "FULL_WINDOW_RECORD",
    "MIN_VERIFY_WIDTH",
    "graph_batch_sizes",
    "keep_full_window",
    "read_full_window",
    "verify_graph_width",
    "verify_graph_widths",
    "write_full_window",
]

# The largest batch speculative serving runs in a CUDA graph by default
# (ServerArgs' --max-cudagraph-capture-size; 8 on GPUs under 25 GB with
# fewer than 4 ranks): batches above it run eagerly, verifying the full
# window. offline_w costs them so when the cost data has no full-window
# record.
DEFAULT_SPECULATIVE_CAPTURE_SIZE = 80
# A measured batch's record, beside its samples (test/bs_<n>) and its cost
# (cost/bs_<n>): {"full_window": whether the measurement engine verified the
# batch at the full window at every width}.
FULL_WINDOW_RECORD = "verify_graph.json"

# The narrowest verify width a one-request decode graph captures below the
# full window (num_draft_tokens, always captured too); the next ones double
# it. EAGLE-4's measured verify widths.
MIN_VERIFY_WIDTH = 8
# A batch's ladder starts at width 4: a batch's verify cost grows with its
# rows, and EAGLE-4 normalizes every width's cost by width 1's and tiers the
# batch size by width 8's ratio to it. Padding widths 1 and 4 to 8 rows reads
# as a flat cost up to width 8 (the cheapest tier at every batch size) and
# prices the step to 16 in units of a width-8 verify. Width 1 (the root alone)
# runs as 4 rows: a one-row verify would take the attention backends' decode
# path, and a batch's verify is weight-bound up to about 128 rows. Linear
# attention packs a batch's tree verify from it (PACKED_TREE_VERIFY_MIN_NODES).
BATCH_MIN_VERIFY_WIDTH = 4


def verify_graph_widths(
    batch_size: int, window: int, *, full_only: bool
) -> tuple[int, ...]:
    """The rows per request a tree round's verify graphs of ``batch_size``
    requests forward, ascending: 8, 16, 32, ... below the ``window``
    (num_draft_tokens; ``MIN_VERIFY_WIDTH`` doubled, a batch's start at
    ``BATCH_MIN_VERIFY_WIDTH``, 4), then the window; the window alone when
    ``full_only`` (chains, and rounds chained on the device)."""
    if full_only:
        return (window,)
    widths = []
    width = MIN_VERIFY_WIDTH if batch_size == 1 else BATCH_MIN_VERIFY_WIDTH
    while width < window:
        widths.append(width)
        width *= 2
    return (*widths, window)


def verify_graph_width(
    batch_size: int, verify_num: int, window: int, *, full_only: bool
) -> int:
    """The rows per request the verify of a round's ``verify_num`` nodes
    forwards: the narrowest :func:`verify_graph_widths` holding them."""
    return next(
        w
        for w in verify_graph_widths(batch_size, window, full_only=full_only)
        if w >= min(verify_num, window)
    )


def graph_batch_sizes(
    floors: Iterable[tuple[int, int]], eager_decode: bool
) -> frozenset[int] | None:
    """The live batch sizes a decode graph serves, from each graph's (padded
    batch, floor) (``decode_graph_floors``: it serves floor + 1 to padded
    batch requests): none under ``eager_decode``, None (any) without floors
    (attention DP). The others verify eagerly, at the full window."""
    if eager_decode:
        return frozenset()
    floors = tuple(floors)
    if not floors:
        return None
    return frozenset(
        bs for padded, floor in floors for bs in range(floor + 1, padded + 1)
    )


def write_full_window(batch_dir: str, full_window: bool) -> None:
    """Record under ``batch_dir`` (``test/bs_<n>`` or ``cost/bs_<n>``)
    whether the batch's verifies forwarded the full window at every width
    (:data:`FULL_WINDOW_RECORD`)."""
    os.makedirs(batch_dir, exist_ok=True)
    path = os.path.join(batch_dir, FULL_WINDOW_RECORD)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"full_window": full_window}, f)


def read_full_window(batch_dir: str) -> bool | None:
    """:func:`write_full_window`'s record under ``batch_dir``; None without
    one (cost data measured before the record)."""
    path = os.path.join(batch_dir, FULL_WINDOW_RECORD)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return bool(json.load(f)["full_window"])


def keep_full_window(test_dir: str, cost_dir: str) -> bool:
    """The measurement engine's full-window record of a batch (its
    ``test_dir`` samples), kept with the batch's cost (``cost_dir``) for
    ``offline_w``; raises without one."""
    full_window = read_full_window(test_dir)
    if full_window is None:
        raise RuntimeError(f"{test_dir}: the engine wrote no full-window record")
    write_full_window(cost_dir, full_window)
    return full_window
