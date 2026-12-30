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

"""Decode inline NVFP4 cache rows into the shared K and V operands of QSA."""

import cutlass
from cutlass import BFloat16, Int16, Int32, Int64, cute
from tokenspeed_kernel.thirdparty.cute_dsl.conversion import (
    cvt_e4m3x2_bf16x2,
    cvt_fp4x8_e2m1_bf16x8,
    mul_bf16x2,
)
from tokenspeed_kernel.thirdparty.cute_dsl.primitives import load_words, store_words

HEAD_BYTES = 128 + 16


@cute.jit
def _load_half(cache, slots, tile, half, tid, data):
    # Eight lanes expand one 128-channel half. The scale for 16 channels
    # follows the full row of packed E2M1 values at byte 128.
    group = tid % 8
    block = half * 8 + group
    for i in cutlass.range_constexpr(8):
        row = tid // 8 + 16 * i
        raw = slots[tile * 128 + row]
        slot = raw if raw > 0 else Int32(1)
        head = cache + Int64(slot) * (2 * HEAD_BYTES)
        packed_scale = Int32(
            cute.make_tensor(head + 128 + block, cute.make_layout(1))[0]
        )
        words = load_words(head + 8 * block, count=2, mutable=True, cache_policy="")
        scale = packed_scale if raw > 0 else Int32(0)
        data[i, 0] = Int32(words[0])
        data[i, 1] = Int32(words[1])
        data[i, 2] = scale


@cute.jit
def _expand_half(data, smem, tid):
    group = tid % 8
    for i in cutlass.range_constexpr(8):
        row = tid // 8 + 16 * i
        # Two 128x64 BF16 matrices with the same SW128 layout as the BF16
        # gather. Each store writes eight adjacent channels.
        factor = cvt_e4m3x2_bf16x2(Int16(data[i, 2] * 257))
        dest = smem.toint() + (group // 4) * 16384 + row * 128
        for j in cutlass.range_constexpr(2):
            values = cvt_fp4x8_e2m1_bf16x8(data[i, j])
            scaled = [mul_bf16x2(values[x], factor) for x in range(4)]
            address = dest + (2 * (group % 4) + j) * 16
            address = address ^ ((address >> 3) & 0x70)
            target = cute.make_ptr(
                BFloat16, address, cute.AddressSpace.smem, assumed_align=16
            )
            store_words(target, scaled, shared=True)


@cute.jit
def produce_nvfp4(k, v, slots, tiles, smem_address, producer, phase, tid):
    """Publish K low/high and V low/high to the existing four-stage MMA ring."""
    # Each producer owns one operand. Reuse its two stages only after the
    # corresponding QK or PV consumer has released them.
    for _ in cutlass.range(phase * 2):
        producer.advance()
    address = k.toint() + Int64(phase) * (v.toint() - k.toint())
    cache = cute.make_ptr(
        cutlass.Uint8, address, cute.AddressSpace.gmem, assumed_align=16
    )
    smem = cute.make_ptr(
        BFloat16, smem_address, cute.AddressSpace.smem, assumed_align=16
    )
    # Issue the next gather while MMA owns the destination stage.
    data = cute.make_rmem_tensor((8, 3), Int32)
    for tile in cutlass.range(tiles):
        for half in cutlass.range_constexpr(2):
            _load_half(cache, slots, tile, half, tid, data)
            handle = producer.acquire_and_advance()
            _expand_half(data, smem + handle.index * 16384, tid)
            cute.arch.fence_view_async_shared()
            handle.commit()
        producer.advance()
        producer.advance()
