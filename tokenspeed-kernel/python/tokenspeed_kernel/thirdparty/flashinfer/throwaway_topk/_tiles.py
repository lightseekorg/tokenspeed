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

"""Kimi H32 Top-2048 query tile sizes for a power-of-two KV capacity."""

MAX_QUERY_TILE = 8192


def query_rows_per_tile(
    key_capacity: int, index_k_format: str, score_bytes: int
) -> int:
    """Bound long tiles so the candidate records fit 256 MiB of scratch."""
    if key_capacity >= 65536:
        if index_k_format == "mxfp4" and score_bytes == 2:
            # BF16 and a 16-bit key ID share one word through 64K keys.
            return 2048 if key_capacity == 65536 else 1024
        if index_k_format == "fp8_scaled" and score_bytes == 4:
            return 1024
    return MAX_QUERY_TILE
