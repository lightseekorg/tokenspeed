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

"""Portable Triton interpreter for the prep tape (a few programs per op).

Descriptor fields and register semantics match ``prep_tape.py``; pointers
travel as int64 immediates or register references and are dereferenced via
``tl.cast(addr, tl.pointer_type(...))``, so the same kernel serves every
vendor tokenspeed-triton targets.
"""

from __future__ import annotations

from tokenspeed_kernel._triton import tl, triton

_REG_FLAG = 1 << 62


@triton.jit
def _resolve(v, regs_ptr):
    is_ref = (v >= 0) & ((v & (1 << 62)) != 0)
    slot = v & 0xFFFF
    reg = tl.load(regs_ptr + slot, mask=is_ref, other=0)
    return tl.where(is_ref, reg, v)


@triton.jit
def _prep_tape_kernel(descs_ptr, regs_ptr, BLOCK: tl.constexpr):
    d = descs_ptr + tl.program_id(0) * 8
    # The programs along axis 1 share the op's range, one block apart.
    first = tl.program_id(1).to(tl.int64) * BLOCK
    step = tl.num_programs(1).to(tl.int64) * BLOCK
    opcode = tl.load(d)
    dst = tl.cast(_resolve(tl.load(d + 1), regs_ptr), tl.pointer_type(tl.int32))
    src = tl.cast(_resolve(tl.load(d + 2), regs_ptr), tl.pointer_type(tl.int32))
    idx = tl.cast(_resolve(tl.load(d + 3), regs_ptr), tl.pointer_type(tl.int32))
    n = _resolve(tl.load(d + 4), regs_ptr)
    m = _resolve(tl.load(d + 5), regs_ptr)
    stride = tl.load(d + 6)
    scalar = _resolve(tl.load(d + 7), regs_ptr)
    offs = tl.arange(0, BLOCK)

    if opcode == 0:  # FILL: dst[0:n] = scalar
        for base in range(first, n, step):
            o = base + offs
            tl.store(dst + o, tl.full([BLOCK], 0, tl.int32) + scalar, mask=o < n)
    elif opcode == 1:  # COPY: dst[0:n] = src[soff : soff + n]
        soff = _resolve(stride, regs_ptr)
        for base in range(first, n, step):
            o = base + offs
            v = tl.load(src + soff + o, mask=o < n, other=0)
            tl.store(dst + o, v, mask=o < n)
    elif opcode == 2:  # GATHER: dst[i] = src[idx[i]], idx<0 -> scalar
        for base in range(first, n, step):
            o = base + offs
            mask = o < n
            j = tl.load(idx + o, mask=mask, other=0)
            v = tl.load(src + j, mask=mask & (j >= 0), other=0)
            tl.store(dst + o, tl.where(j >= 0, v, scalar.to(tl.int32)), mask=mask)
    elif opcode == 3:  # COPY2D with column pad; stride = dst row stride
        total = n * stride
        for base in range(first, total, step):
            o = base + offs
            mask = o < total
            r = o // stride
            c = o - r * stride
            v = tl.load(src + r * m + c, mask=mask & (c < m), other=0)
            tl.store(dst + o, tl.where(c < m, v, scalar.to(tl.int32)), mask=mask)
    elif opcode == 4:  # FILLTAIL: dst[n:m] = scalar
        start = tl.maximum(n, 0) // BLOCK * BLOCK
        for base in range(start + first, m, step):
            o = base + offs
            mask = (o >= n) & (o < m)
            if stride == 0:
                tl.store(dst + o, tl.full([BLOCK], 0, tl.int32) + scalar, mask=mask)
            else:
                dst64 = tl.cast(dst, tl.pointer_type(tl.int64))
                tl.store(dst64 + o, tl.full([BLOCK], 0, tl.int64) + scalar, mask=mask)
    elif opcode == 5:  # STATE_PAGES: two-slot table, row stride m
        rows = src  # [n, m] block table: slot 0 input checkpoint, slot 1 live
        state_out = idx  # second output rides the idx slot
        for base in range(first, n, step):
            o = base + offs
            mask = o < n
            checkpoint = tl.load(rows + o * m, mask=mask, other=0)
            working = tl.load(rows + o * m + 1, mask=mask, other=0)
            tl.store(dst + o, tl.where(checkpoint > 0, checkpoint, working), mask=mask)
            tl.store(state_out + o, working, mask=mask)


_BLOCK = 1024
_BLOCKS_PER_PROGRAM = 1
_MAX_PROGRAMS_PER_OP = 32


def run_tape(descs, regs, extents) -> None:
    """Execute ordered stages; each descriptor's range is split over programs.

    ``extents`` holds each stage's largest destination size (a tuple when
    ``descs`` is): a tail fill scrubs up to a buffer's capacity every step,
    so wide ranges take several programs, each a few wide blocks.
    """
    if isinstance(descs, tuple):
        for stage, extent in zip(descs, extents, strict=True):
            run_tape(stage, regs, extent)
        return
    n_ops = descs.shape[0]
    if n_ops == 0:
        return
    programs = min(
        _MAX_PROGRAMS_PER_OP, max(1, -(-extents // (_BLOCK * _BLOCKS_PER_PROGRAM)))
    )
    _prep_tape_kernel[(n_ops, programs)](descs, regs, BLOCK=_BLOCK, num_warps=4)
