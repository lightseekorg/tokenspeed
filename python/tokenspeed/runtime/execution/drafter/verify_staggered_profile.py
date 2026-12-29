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

"""Optional synthetic profiles for the W8 TP1 KDA model, before serving starts."""

from dataclasses import replace


def staggered_profile(plan, cache_plan, context, width, bs, rank, world_size):
    """Spread the recurrent phase over the 64-token chunk, keeping cache pages disjoint.

    Reserve the original cache budget. Each lane uses its own subrange of
    those pages, with sliding-window holes recomputed for its actual length.
    """
    tables = {g.group_id: [] for g in plan}
    lengths = []
    for row in range(bs):
        lane = row * world_size + rank
        phase = ((2 * lane + 1) * 64) // (2 * bs * world_size)
        length = context - (context - width - phase) % 64
        lengths.append(length)
        groups = cache_plan(length)
        if groups is None:
            raise ValueError("staggered profiling does not fit the cache")
        for original, group in zip(plan, groups, strict=True):
            columns = original.table_width or original.pages_per_request
            if (
                group.group_id != original.group_id
                or group.pages_per_request > original.pages_per_request
                or (group.table_width or group.pages_per_request) > columns
            ):
                raise ValueError("staggered profiling changed cache group geometry")
            lane_plan = replace(
                group,
                batch_size=1,
                first_page=original.first_page + row * original.pages_per_request,
            )
            cells = lane_plan.block_tables()[0]
            tables[group.group_id].append(cells + (0,) * (columns - len(cells)))
    return lengths, tables
