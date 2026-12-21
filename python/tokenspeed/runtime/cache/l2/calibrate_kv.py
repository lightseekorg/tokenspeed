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

from tokenspeed.runtime.cache.l2.huffman.tables import calibrate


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
