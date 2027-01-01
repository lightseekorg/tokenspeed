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

"""EAGLE-Harness verify graph widths and the cost data's full-window record;
no device kernels, so offline_w runs on hosts without an accelerator."""

from __future__ import annotations

import json
import os

__all__ = [
    "FULL_WINDOW_RECORD",
    "MIN_VERIFY_WIDTH",
    "read_full_window",
    "verify_graph_width",
    "verify_graph_widths",
    "write_full_window",
]

# In test/bs_<n> and cost/bs_<n>: whether the engine verified every width at the
# full window.
FULL_WINDOW_RECORD = "verify_graph.json"

# The narrowest verify width per request a decode graph captures below the full
# window (num_draft_tokens, always captured too); the next ones double it.
MIN_VERIFY_WIDTH = 8


def verify_graph_widths(window: int, *, full_only: bool) -> tuple[int, ...]:
    """Rows per request of a round's verify graphs, ascending; the window alone
    when ``full_only`` (chains, and rounds chained on the device)."""
    if full_only:
        return (window,)
    widths = []
    width = MIN_VERIFY_WIDTH
    while width < window:
        widths.append(width)
        width *= 2
    return (*widths, window)


def verify_graph_width(verify_num: int, window: int, *, full_only: bool) -> int:
    return next(
        w
        for w in verify_graph_widths(window, full_only=full_only)
        if w >= min(verify_num, window)
    )


def write_full_window(batch_dir: str, full_window: bool) -> None:
    os.makedirs(batch_dir, exist_ok=True)
    path = os.path.join(batch_dir, FULL_WINDOW_RECORD)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"full_window": full_window}, f)


def read_full_window(batch_dir: str) -> bool | None:
    path = os.path.join(batch_dir, FULL_WINDOW_RECORD)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return bool(json.load(f)["full_window"])
