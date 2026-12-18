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


"""Gather a KDA state page and materialize its accepted records for one extension."""

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops._kda_records import (
    kda_records_launch_metadata,
    retained_materialize_conv,
)


@gluon.jit(
    launch_metadata=kda_records_launch_metadata,
    do_not_specialize=[
        "ssm_strides",
        "ssm_pages",
        "state_strides",
        "u_strides",
        "k_strides",
        "d_strides",
        "conv_strides",
        "qkv_ring_strides",
        "vec_strides",
        "slots",
        "conv_pages",
    ],
)
def gluon_kda_retained_prefill_gfx1250(
    ssm,
    initial,
    ssm_strides,
    ssm_pages,
    state,
    u,
    key,
    decay,
    retained_slot_state,
    sources,
    lives,
    record_slots,
    conv,
    qkv_ring,
    state_strides,
    u_strides,
    k_strides,
    d_strides,
    conv_strides,
    qkv_ring_strides,
    vec_strides,
    slots,
    conv_pages,
    K: gl.constexpr,
    V: gl.constexpr,
    CAPACITY: gl.constexpr,
    V_MAJOR: gl.constexpr,
    CHANNELS: gl.constexpr,
    WINDOW: gl.constexpr,
    BLOCK: gl.constexpr,
    WAVE: gl.constexpr,
):
    slot_state_stride, source_stride, live_stride, slot_stride = (
        vec_strides[0],
        vec_strides[1],
        vec_strides[2],
        vec_strides[3],
    )
    row, head = gl.program_id(0).to(gl.int64), gl.program_id(1).to(gl.int64)
    source = gl.load(sources + row * source_stride).to(gl.int64)
    slot = gl.load(record_slots + row * slot_stride).to(gl.int64)
    valid = (source > 0) & (slot >= 0) & (slot < slots)
    slot_state = retained_slot_state + slot * slot_state_stride
    count = gl.load(slot_state, mask=valid, other=0)
    live = gl.load(lives + row * live_stride).to(gl.int64)
    seeded = gl.load(slot_state + 1, mask=valid, other=0)
    blocks = gl.num_programs(2)
    tile = gl.program_id(2)
    ordinal = (head * blocks + tile).to(gl.int32)
    in_pool = (source > 0) & (source < ssm_pages)
    if ordinal == 0:
        gl.store(initial + row, in_pool)
    live_ok = (live > 0) & (live < conv_pages)
    if valid & (seeded > 0) & live_ok:
        retained_materialize_conv(
            qkv_ring + slot * qkv_ring_strides[0],
            qkv_ring_strides[1],
            conv + live * conv_strides[0],
            conv_strides[1],
            conv_strides[2],
            seeded - 1,
            (head * blocks + gl.program_id(2)).to(gl.int32) * BLOCK,
            (gl.num_programs(1) * blocks).to(gl.int32) * BLOCK,
            CHANNELS,
            WINDOW,
            BLOCK,
            WAVE,
        )
    elif (
        (source > 0)
        & (source < conv_pages)
        & live_ok
        & (source != live)
        & (ordinal * BLOCK < CHANNELS * 3)
    ):
        # A seeded ring completely replaces the copied taps, so never do both.
        stride = (gl.num_programs(1) * blocks).to(gl.int32) * BLOCK
        for start in range(ordinal * BLOCK, CHANNELS * 3, stride):
            pos = start + gl.arange(
                0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0])
            )
            off = (pos // 3).to(gl.int64) * conv_strides[1] + (pos % 3).to(
                gl.int64
            ) * conv_strides[2]
            keep = pos < CHANNELS * 3
            taps = gl.load(conv + source * conv_strides[0] + off, mask=keep, other=0)
            gl.store(conv + live * conv_strides[0] + off, taps, mask=keep)
    offsets = gl.program_id(2) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([1], [WAVE], [4], [0])
    )
    v, k = (offsets // K).to(gl.int64), (offsets % K).to(gl.int64)
    if V_MAJOR:
        ptr = (
            state
            + row * state_strides[0]
            + head * state_strides[1]
            + v * state_strides[2]
            + k * state_strides[3]
        )
    else:
        ptr = (
            state
            + row * state_strides[0]
            + head * state_strides[1]
            + k * state_strides[2]
            + v * state_strides[3]
        )
    mask = v < V
    base = ssm + source * ssm_strides[0] + head * ssm_strides[1]
    if V_MAJOR:
        indices = v * ssm_strides[2] + k * ssm_strides[3]
    else:
        indices = k * ssm_strides[2] + v * ssm_strides[3]
    # Preserve the gather rounding even when the accepted records are in FP32.
    gathered = gl.load(base + indices, mask=mask & in_pool, other=0).to(
        state.dtype.element_ty
    )
    if count <= 0 or count > CAPACITY:
        gl.store(ptr, gathered, mask=mask)
        return
    value = gathered.to(gl.float32)
    for token in range(count):
        uv = gl.load(
            u
            + slot * u_strides[0]
            + head * u_strides[1]
            + token * u_strides[2]
            + v * u_strides[3],
            mask=mask,
            other=0,
        )
        kv = gl.load(
            key
            + slot * k_strides[0]
            + head * k_strides[1]
            + token * k_strides[2]
            + k * k_strides[3],
            mask=mask,
            other=0,
        )
        dv = gl.load(
            decay
            + slot * d_strides[0]
            + head * d_strides[1]
            + token * d_strides[2]
            + k * d_strides[3],
            mask=mask,
            other=0,
        )
        value = value * dv + uv * kv
    gl.store(ptr, value.to(state.dtype.element_ty), mask=mask)
