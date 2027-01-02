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
"""Branches and LDS accesses for code that only some waves of a CTA run.

The compiler puts a CTA barrier ahead of every LDS access that conflicts with
an earlier one. In a branch that only some waves take, such a barrier waits
for waves that never come. The functions here access an allocation through its
raw address: the compiler sees no hazard and adds no barrier. So the caller
orders them with explicit barriers that every wave runs, also against a later
allocation that takes the same LDS.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import (
    shared_add_i32_masked,
    shared_load_i32_masked,
    shared_load_i64_masked,
    shared_store_i32_masked,
    shared_store_i64_masked,
    wave_uniform_i32,
)
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox


@gluon.jit
def wave_index():
    """This wave's index in the CTA, in an SGPR: a branch on it runs a region
    on some waves only."""
    lanes = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
    # asm: Gluon has no wave index, and a tensor cannot turn into a scalar
    # that differs between waves.
    wave = gl.inline_asm("v_lshrrev_b32 $0, 6, $1", "=v,v", [lanes], gl.int32, True)
    return wave_uniform_i32(wave)


@gluon.jit
def scalar(x):
    """Lane 0's int32 of a wave as a scalar, which may differ between waves. A
    branch on it takes each wave its own way."""
    # asm: Gluon turns a tensor into a scalar only by a reduction over the CTA.
    return gl.inline_asm("", "=s,0", (wave_uniform_i32(x),), gl.int32, is_pure=True)


@gluon.jit
def any_lane(flag):
    """Whether int32 ``flag`` (one a lane) is nonzero on a lane of this wave:
    0 or 1 in an SGPR, to branch on in a region that some waves run."""
    # asm: a reduction gives a CTA-wide scalar, and a tensor cannot turn into
    # a scalar that differs between waves.
    return gl.inline_asm(
        "v_cmp_ne_u32 vcc, 0, $1\ns_cmp_lg_u64 vcc, 0\ns_cselect_b32 $0, 1, 0",
        "=s,v,~{vcc},~{scc}",
        [flag],
        gl.int32,
        is_pure=False,
    )


@gluon.jit
def _address(smem):
    # asm: an empty template. Gluon has no op that gives an allocation's LDS
    # address, and the operand keeps the allocation alive up to the access.
    return gl.inline_asm("", "=s,0", (smem,), gl.int32, is_pure=False)


@gluon.jit
def load_i32(smem, index, live):
    """32-bit elements ``index`` of ``smem`` as int32, 0 where not ``live``."""
    return shared_load_i32_masked(_address(smem), index, live.to(gl.int32))


@gluon.jit
def load_f32(smem, index, live):
    return load_i32(smem, index, live).to(gl.float32, bitcast=True)


@gluon.jit
def load_i64(smem, index, live):
    """64-bit elements ``index`` (in units of 8 bytes) of ``smem`` as int64."""
    return shared_load_i64_masked(_address(smem), index, live.to(gl.int32))


@gluon.jit
def store_i32(smem, index, value, live):
    """Store int32 ``value`` at the 32-bit elements ``index`` where ``live``."""
    shared_store_i32_masked(_address(smem), index, value, live.to(gl.int32))


# The same for every lane of the wave: a mask costs a branch, so a lane without
# a value stores it to a spare element. An element is at the scalar ``base``
# plus the tensor ``index``.
@gluon.jit
def load_i32_all(smem, base, index):
    return shared_load_i32_masked(_address(smem) + base * 4, index, 1)


@gluon.jit
def load_i64_all(smem, base, index):
    return shared_load_i64_masked(_address(smem) + base * 8, index, 1)


@gluon.jit
def store_i32_all(smem, base, index, value):
    shared_store_i32_masked(_address(smem) + base * 4, index, value, 1)


@gluon.jit
def store_i64_all(smem, base, index, value):
    shared_store_i64_masked(_address(smem) + base * 8, index, value, 1)


@gluon.jit
def count_all(smem, base, index):
    """Add 1 to 32-bit elements of ``smem``, atomically."""
    shared_add_i32_masked(_address(smem) + base * 4, index, index * 0 + 1, 1)


__all__ = [
    "any_lane",
    "count_all",
    "load_f32",
    "load_i32",
    "load_i32_all",
    "load_i64",
    "load_i64_all",
    "scalar",
    "store_i32",
    "store_i32_all",
    "store_i64_all",
    "wave_index",
]
