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

"""Attention architecture identifiers shared by configuration and registration."""

from enum import IntEnum, auto


class AttentionArch(IntEnum):
    MLA = auto()
    MHA = auto()
    DSA = auto()
    MSA = auto()


def balanced_sliding_cache_groups(layer_types: list[str]) -> list[str]:
    """Size sliding cache groups to the full-attention group to avoid empty slab rows."""
    sliding = layer_types.count("sliding_attention")
    full = len(layer_types) - sliding
    subgroups = -(-sliding // full) if full else 1
    if subgroups <= 1:
        return list(layer_types)
    labels: list[str] = []
    rank = 0
    for kind in layer_types:
        if kind == "sliding_attention":
            labels.append(f"sliding_attention_{rank % subgroups}")
            rank += 1
        else:
            labels.append(kind)
    return labels
