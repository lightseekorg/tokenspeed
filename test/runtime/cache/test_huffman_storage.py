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

"""Exercise prefix packing and tail storage bounds."""

import pytest

from tokenspeed.runtime.cache.l2.huffman_storage import HuffmanLayout


def layout():
    return HuffmanLayout.plan(
        total_parents=5,
        parent_bytes=8192,
        block_bytes=4096,
        parts=2,
        slot_bytes=1280,
        tail_count=6,
        alignment=128,
    )


def test_bounded_storage():
    plan = layout()
    assert (plan.parents, plan.packing, plan.blocks) == (4, 3, 12)
    assert plan.tail_bytes == 772 and plan.tail_stride == 896
    assert (
        plan.parents * plan.parent_bytes + plan.tail_count * plan.tail_stride
        <= 5 * 8192
    )
    with pytest.raises(ValueError, match="no prefix"):
        HuffmanLayout.plan(
            total_parents=1,
            parent_bytes=8192,
            block_bytes=4096,
            parts=2,
            slot_bytes=1280,
            tail_count=6,
            alignment=128,
        )
    with pytest.raises(OverflowError):
        HuffmanLayout.plan(
            total_parents=2**30,
            parent_bytes=8192,
            block_bytes=4096,
            parts=2,
            slot_bytes=1280,
            tail_count=6,
            alignment=128,
        )
