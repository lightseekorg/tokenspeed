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

"""Generate a Host KV Huffman table from a NumPy dump of raw KV pages."""

import argparse
from pathlib import Path

import numpy as np

from tokenspeed.runtime.cache.l2.huffman import HuffmanTables, KVCalibrator


def calibrate(pages: np.ndarray, *, groups_per_kind: int) -> HuffmanTables:
    """Aggregate byte counts without staging the full dump in memory."""
    if (
        pages.ndim != 5
        or pages.shape[1] != 2
        or not pages.size
        or pages.dtype != np.uint8
    ):
        raise ValueError("expected uint8 [pages, 2, layers, tokens, channels]")
    n, _, layers, tokens, channels = pages.shape
    builder = KVCalibrator(
        layers=layers,
        channels=channels,
        groups_per_kind=groups_per_kind,
        target_pages=n,
    )
    offsets = np.arange(channels, dtype=np.int64) * 256
    counts = np.zeros((2, layers, channels, 256), dtype=np.int64)
    for page in pages:
        for kind, layer in np.ndindex(2, layers):
            symbols = page[kind, layer] + offsets
            counts[kind, layer] += np.bincount(
                symbols.ravel(), minlength=channels * 256
            ).reshape(channels, 256)
    table = builder.observe(counts, pages=n, tokens_per_page=tokens)
    assert table is not None
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pages", type=Path, help="uint8 .npy [pages, 2, layers, tokens, channels]"
    )
    parser.add_argument("output", type=Path, help="new .npz table file")
    parser.add_argument("--groups-per-kind", type=int, required=True)
    args = parser.parse_args()
    samples = np.load(args.pages, mmap_mode="r", allow_pickle=False)
    table = calibrate(samples, groups_per_kind=args.groups_per_kind)
    table.save(args.output)


if __name__ == "__main__":
    main()
