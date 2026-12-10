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

"""TDM copies of the dense bases a retained KDA verify prepare moves."""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops._kda_records import (
    _DESCRIPTOR_COLUMNS,
    _PAGES,
    _STATE,
    _STATE_HEAD_STRIDE,
    _STATE_KEY_STRIDE,
    _STATE_PAGE_STRIDE,
    _STATE_VALUE_STRIDE,
)

cdna5 = gl.amd.cdna5

_PREPARE_COPY_RUNTIME_ARGUMENTS = [
    "group_count",
    "source_group_stride",
    "source_row_stride",
    "live_group_stride",
    "live_row_stride",
    "query_stride",
    "record_slot_stride",
    "record_slot_count",
    "state_stride",
]


@gluon.jit(do_not_specialize=_PREPARE_COPY_RUNTIME_ARGUMENTS)
def gluon_kda_retained_prepare_copy_gfx1250(
    descriptors,
    groups,
    sources,
    lives,
    starts,
    record_slots,
    retained_slot_state,
    group_count,
    source_group_stride,
    source_row_stride,
    live_group_stride,
    live_row_stride,
    query_stride,
    record_slot_stride,
    record_slot_count,
    state_stride,
    CAPACITY: gl.constexpr,
    WINDOW: gl.constexpr,
    DIM: gl.constexpr,
    STATE: gl.constexpr,
):
    """Copy one head of a request's dense base from its source page to its
    live page wherever ``retained_batched_prepare_kernel`` would copy it
    without folding records (a request that moved and folds nothing), on a
    unit key stride; that kernel, launched with ``COPY=False``, leaves those
    heads to this one. The head moves by one TDM load and one TDM store."""
    layer = gl.program_id(0).to(gl.int64)
    row = gl.program_id(1).to(gl.int64)
    head = gl.program_id(2).to(gl.int64)
    base = descriptors + layer * _DESCRIPTOR_COLUMNS
    pages = gl.load(base + _PAGES).to(gl.int64)
    group = gl.load(groups + layer).to(gl.int64)
    listed = (group >= 0) & (group < group_count)
    source = gl.load(
        sources + group * source_group_stride + row * source_row_stride,
        mask=listed,
        other=0,
    ).to(gl.int64)
    live = gl.load(
        lives + group * live_group_stride + row * live_row_stride,
        mask=listed,
        other=0,
    ).to(gl.int64)
    begin = gl.load(starts + row * query_stride).to(gl.int64)
    tokens = gl.load(starts + (row + 1) * query_stride).to(gl.int64) - begin
    slot = gl.load(record_slots + row * record_slot_stride).to(gl.int64)
    resident = (slot >= 0) & (slot < record_slot_count)
    count = gl.load(retained_slot_state + slot * state_stride, mask=resident, other=0)
    overflow = (count < 0) | (count > CAPACITY - WINDOW)
    folds = overflow & (count > 0) & (count <= CAPACITY)
    key_stride = gl.load(base + _STATE_KEY_STRIDE).to(gl.int64)
    moves = (
        listed
        & (source > 0)
        & (source < pages)
        & (live > 0)
        & (live < pages)
        & (tokens != 0)
        & resident
        & (source != live)
        & (key_stride == 1)
    )
    if moves & (folds == 0):
        state = gl.load(base + _STATE).to(gl.pointer_type(STATE))
        page_stride = gl.load(base + _STATE_PAGE_STRIDE).to(gl.int64)
        head_stride = gl.load(base + _STATE_HEAD_STRIDE).to(gl.int64)
        value_stride = gl.load(base + _STATE_VALUE_STRIDE).to(gl.int64)
        layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        tile = gl.allocate_shared_memory(STATE, [DIM, DIM], layout)
        cdna5.tdm.async_load(
            cdna5.tdm.make_tensor_descriptor(
                base=state + source * page_stride + head * head_stride,
                shape=(DIM, DIM),
                strides=(value_stride, 1),
                block_shape=(DIM, DIM),
                layout=layout,
            ),
            [0, 0],
            tile,
        )
        cdna5.tdm.async_wait(0)
        cdna5.tdm.async_store(
            cdna5.tdm.make_tensor_descriptor(
                base=state + live * page_stride + head * head_stride,
                shape=(DIM, DIM),
                strides=(value_stride, 1),
                block_shape=(DIM, DIM),
                layout=layout,
            ),
            [0, 0],
            tile,
        )
        cdna5.tdm.async_wait(0)


__all__ = ["gluon_kda_retained_prepare_copy_gfx1250"]
