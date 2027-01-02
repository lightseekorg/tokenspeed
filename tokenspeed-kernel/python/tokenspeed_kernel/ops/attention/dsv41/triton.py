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

from __future__ import annotations

from typing import NamedTuple

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import _IS_NPU, cached_launch, libdevice, tl, triton
from tokenspeed_kernel.ops.attention.dsv41._inputs import PreparedIndexQuery
from tokenspeed_kernel.ops.attention.dsv41._triton.ascend import (
    _ascend_e4m3_to_fp32,
    _ascend_load_global_history,
    _ascend_swa_prefill_rows,
    _ascend_swa_square,
)
from tokenspeed_kernel.ops.attention.mla._triton.page_table import resolve_group_slot
from tokenspeed_kernel.ops.embedding.triton import (
    MLARopeSetKVBufferLaunch,
    _mla_rope_set_kv_buffer_lanes,
    _mla_rope_set_kv_buffer_token,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    _index_k_layernorm_fp8_scatter_args,
    _index_k_layernorm_fp8_scatter_row,
)
from tokenspeed_kernel.ops.layernorm.triton import reference_rmsnorm_row
from tokenspeed_kernel.ops.quantization import triton as quantization_triton
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import (
    _e2m1_decode,
    _e2m1_encode,
    _mxfp4_index_rows,
    _ue8m0_exponent,
    _ue8m0_word,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.flash_mla import INTERLEAVED_KV
from tokenspeed_kernel.warmup import (
    compile_registered_variants,
    kernel_launcher,
    register_triton_warmup,
)

# (decoded dimensions, quantization group, value bytes, total row bytes,
#  quantized dimensions). QUANTIZED == D means the whole row is quantized. The
# V4 rows quantize only their leading dims: the data row carries the trailing
# RoPE dims as unquantized BF16 right after its values, and the scale row ends
# in a pad byte. Those rows exist because sm90 FlashMLA reads V4 (584 B/token)
# but neither V4.1 (528 B) nor V4.1 FP4 (288 B); the default V4.1 rows stay the
# model's own format on every other target.
_LAYOUTS = {
    "swa": (512, 32, 512, 528, 512),
    "global": (512, 16, 256, 288, 512),
    "index": (128, 32, 64, 68, 128),
    "swa_v4": (512, 64, 448, 584, 448),
    "global_v4": (512, 64, 448, 584, 448),
    "index_v4": (128, 128, 128, 132, 128),
}
# The op signature carries paged fields, not a format name, so both solutions
# read the encoding off the row width. Each role has one width per format.
_PAGED_FORMATS = {
    "swa": {528: "swa", 584: "swa_v4"},
    "global": {288: "global", 584: "global_v4"},
    "index": {68: "index", 132: "index_v4"},
}
_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia", "amd"}))
_INTERLEAVED_KV = tl.constexpr(INTERLEAVED_KV)
_ASCEND_DSPARK = tl.constexpr(current_platform().is_ascend_950)
_CACHE_CAPABILITY = (
    CapabilityRequirement(vendors=frozenset({"ascend"}))
    if current_platform().is_ascend_950
    else _CAPABILITY
)


def _paged_format(cache, role):
    if cache is None or cache.ndim != 3:
        raise ValueError(f"{role} cache must be uint8 [pages, rows, row_bytes]")
    cache_format = _PAGED_FORMATS[role].get(cache.shape[2])
    if cache_format is None:
        raise ValueError(
            f"{role} cache row must be one of "
            f"{sorted(_PAGED_FORMATS[role])} bytes, got {cache.shape[2]}"
        )
    return cache_format


_FLOAT_SIGNATURES = frozenset(
    format_signature(x=dense_tensor_format(dtype))
    for dtype in (torch.bfloat16, torch.float32)
)
_BYTE_SIGNATURES = frozenset({format_signature(x=dense_tensor_format(torch.uint8))})
_INTEGER_SIGNATURES = frozenset(
    format_signature(x=dense_tensor_format(dtype))
    for dtype in (torch.int32, torch.int64)
)
_QUERY_SIGNATURES = frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))})


@triton.jit
def _global_e4m3_scale(amax):
    # The global codec rounds its group scales to E4M3, unlike index scales.
    return (
        tl.div_rn(tl.maximum(amax, 6 * 2.0**-9), 6.0).to(tl.float8e4nv).to(tl.float32)
    )


@triton.jit
def _decode_positive_e4m3(byte):
    bits = byte.to(tl.int32)
    exponent, mantissa = bits >> 3, bits & 7
    return tl.where(
        exponent == 0,
        mantissa.to(tl.float32) * 2.0**-9,
        (((exponent + 120) << 23) | (mantissa << 20)).to(tl.float32, bitcast=True),
    )


@triton.jit
def _row_offsets(
    row,
    rows: tl.constexpr,
    data: tl.constexpr,
    scales: tl.constexpr,
    is_v41_kv: tl.constexpr,
):
    # Units are bytes for the codecs and uint32 words for the vector gathers.
    if _INTERLEAVED_KV and is_v41_kv:
        start = row * (data + scales)
        return start, start + data
    return row * data, rows * data + row * scales


@triton.jit
def _page_offset(byte, CR: tl.constexpr, CB: tl.constexpr, ROW_BYTES: tl.constexpr):
    # Byte offsets address the logical page, including noncontiguous views.
    if CR == ROW_BYTES * CB:
        return byte * CB
    return (byte // ROW_BYTES) * CR + (byte % ROW_BYTES) * CB


@triton.jit
def _pack_kernel(
    X,
    C,
    Slots,
    XS0,
    XS1,
    CP,
    CR: tl.constexpr,
    CB: tl.constexpr,
    SS,
    PAGE_ROWS: tl.constexpr,
    # Rows the destination holds; it follows the buffer's size, which can
    # track the batch, so it stays a runtime bound.
    CAPACITY,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    QUANTIZED: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    FORMAT: tl.constexpr,
    SCATTER: tl.constexpr,
    enable_pdl: tl.constexpr,
    ASCEND: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    # The row reads a caller-sized input, so its offset is 64-bit like the
    # gather's output offset; the cache side is already 64-bit through slot.
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row * SS).to(tl.int64) if SCATTER else row
    if slot >= 0 and slot < CAPACITY:
        # V4 rows keep their trailing RoPE dims unquantized, so the scale groups
        # past QUANTIZED cover BF16 data. Their scale bytes are never read back;
        # scaling the whole row keeps one reduction and one divide for both
        # layouts, and the pad byte below overwrites the unused tail.
        d = tl.arange(0, D)
        x = tl.load(X + row * XS0 + d * XS1).to(tl.float32).reshape(D // GROUP, GROUP)
        amax = tl.max(tl.abs(x), axis=1)
        if FORMAT == "index_v4":
            # One plain FP32 scale for the whole row; no exponent rounding.
            scale = tl.maximum(amax, 1.0e-6) * (1.0 / 448.0)
        elif FORMAT == "global":
            scale = _global_e4m3_scale(amax)
            scale_byte = scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            if ASCEND:
                # Decode the byte that will be stored. The Ascend compiler can
                # elide an FP32 -> E4M3 -> FP32 pair in the normalization path.
                scale = _decode_positive_e4m3(scale_byte)
        else:
            if FORMAT == "index":
                scaled_max = tl.maximum(amax, 6 * 2.0**-126) * (1.0 / 6.0)
            else:
                scaled_max = tl.maximum(amax, 1.0e-4) * (1.0 / 448.0)
            exponent = _ue8m0_exponent(scaled_max)
            scale = (exponent << 23).to(tl.float32, bitcast=True)
            scale_byte = exponent.to(tl.uint8)
        y = tl.div_rn(x, scale[:, None]).reshape(D)
        base = C + (slot // PAGE_ROWS) * CP
        page_row = slot % PAGE_ROWS
        ROPE: tl.constexpr = D - QUANTIZED
        DATA_BYTES: tl.constexpr = VALUES + ROPE * 2
        ROW_BYTES: tl.constexpr = DATA_BYTES + SCALE_BYTES
        data_byte, scale_byte_offset = _row_offsets(
            page_row,
            PAGE_ROWS,
            DATA_BYTES,
            SCALE_BYTES,
            FORMAT == "swa" or FORMAT == "global",
        )
        rope_byte = data_byte + VALUES
        if FORMAT == "global" or FORMAT == "index":
            codes = _e2m1_encode(y).reshape(D // 2, 2)
            lo, hi = tl.split(codes)
            tl.store(
                base
                + _page_offset(data_byte + tl.arange(0, D // 2), CR, CB, ROW_BYTES),
                lo | (hi << 4),
            )
        else:
            # QUANTIZED is not a power of two, so the store spans the whole row
            # and masks the RoPE tail off rather than shortening the range.
            encoded = (
                tl.clamp(y, -448.0, 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            )
            tl.store(
                base + _page_offset(data_byte + d, CR, CB, ROW_BYTES),
                encoded,
                mask=d < QUANTIZED,
            )
            if ROPE > 0:
                # RoPE dims travel as raw BF16 halves, little-endian in the row.
                r = tl.arange(0, ROPE)
                word = (
                    tl.load(X + row * XS0 + (QUANTIZED + r) * XS1)
                    .to(tl.bfloat16)
                    .to(tl.uint16, bitcast=True)
                )
                tl.store(
                    base + _page_offset(rope_byte + r * 2, CR, CB, ROW_BYTES),
                    (word & 0xFF).to(tl.uint8),
                )
                tl.store(
                    base + _page_offset(rope_byte + r * 2 + 1, CR, CB, ROW_BYTES),
                    (word >> 8).to(tl.uint8),
                )
        if FORMAT == "index_v4":
            # GROUP == D, so the reduction left one scale; spill its four
            # little-endian FP32 bytes.
            word = tl.sum(scale.to(tl.int32, bitcast=True))
            b = tl.arange(0, 4)
            tl.store(
                base + _page_offset(scale_byte_offset + b, CR, CB, ROW_BYTES),
                ((word >> (b * 8)) & 0xFF).to(tl.uint8),
            )
        else:
            # D // GROUP equals SCALE_BYTES for these layouts, so the scale
            # vector lands one-to-one; V4's trailing group covers RoPE and
            # stores as pad.
            s = tl.arange(0, SCALE_BYTES)
            tl.store(
                base + _page_offset(scale_byte_offset + s, CR, CB, ROW_BYTES),
                tl.where(s < QUANTIZED // GROUP, scale_byte, 0),
            )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _gather_kernel(
    C,
    Slots,
    O,
    CP,
    CR: tl.constexpr,
    CB: tl.constexpr,
    OS0,
    OS1,
    PAGE_ROWS: tl.constexpr,
    # Rows the destination holds; it follows the buffer's size, which can
    # track the batch, so it stays a runtime bound.
    CAPACITY,
    D: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    QUANTIZED: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    FORMAT: tl.constexpr,
    GATHER: tl.constexpr,
):
    # A batch's gathered history can pass 2**31 / D output rows (the prefill
    # workspace near a 1M-token context), so the row offset is 64-bit.
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64) if GATHER else row
    valid = (slot >= 0) & (slot < CAPACITY)
    slot = tl.where(valid, slot, 0)
    d = tl.arange(0, D)
    base = C + (slot // PAGE_ROWS) * CP
    page_row = slot % PAGE_ROWS
    ROPE: tl.constexpr = D - QUANTIZED
    DATA_BYTES: tl.constexpr = VALUES + ROPE * 2
    ROW_BYTES: tl.constexpr = DATA_BYTES + SCALE_BYTES
    data_start, scale_start = _row_offsets(
        page_row,
        PAGE_ROWS,
        DATA_BYTES,
        SCALE_BYTES,
        FORMAT == "swa" or FORMAT == "global",
    )
    scale_byte_offset = scale_start + d // GROUP
    if FORMAT == "global" or FORMAT == "index":
        data_byte = data_start + d // 2
        byte = tl.load(
            base + _page_offset(data_byte, CR, CB, ROW_BYTES), valid, other=0
        )
        scale_byte = tl.load(
            base + _page_offset(scale_byte_offset, CR, CB, ROW_BYTES), valid, other=0
        )
        if FORMAT == "global":
            scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        else:
            # E8M0 byte 0 represents 2**-127 (a float32 subnormal).
            scale = tl.where(
                scale_byte == 0,
                2.0**-127,
                (scale_byte.to(tl.int32) << 23).to(tl.float32, bitcast=True),
            )
        value = _e2m1_decode((byte >> ((d % 2) * 4)) & 15) * scale
    elif FORMAT == "index_v4":
        byte = tl.load(
            base + _page_offset(data_start + d, CR, CB, ROW_BYTES),
            valid,
            other=0,
        )
        # Reassemble the row's single little-endian FP32 scale.
        b = tl.arange(0, 4)
        raw = tl.load(
            base
            + _page_offset(
                scale_start + b,
                CR,
                CB,
                ROW_BYTES,
            ),
            valid,
            other=0,
        ).to(tl.int32)
        scale = tl.sum(raw << (b * 8)).to(tl.float32, bitcast=True)
        value = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale
    else:
        quantized = valid & (d < QUANTIZED)
        byte = tl.load(
            base + _page_offset(data_start + d, CR, CB, ROW_BYTES),
            quantized,
            other=0,
        )
        scale_byte = tl.load(
            base + _page_offset(scale_byte_offset, CR, CB, ROW_BYTES),
            quantized,
            other=0,
        )
        scale = tl.where(
            scale_byte == 0,
            2.0**-127,
            (scale_byte.to(tl.int32) << 23).to(tl.float32, bitcast=True),
        )
        value = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale
        if ROPE > 0:
            # Halves were stored little-endian; rebuild the BF16 word in place.
            rope = valid & (d >= QUANTIZED)
            rope_byte = data_start + VALUES + tl.maximum(d - QUANTIZED, 0) * 2
            lo = tl.load(
                base + _page_offset(rope_byte, CR, CB, ROW_BYTES),
                rope,
                other=0,
            )
            hi = tl.load(
                base + _page_offset(rope_byte + 1, CR, CB, ROW_BYTES),
                rope,
                other=0,
            )
            word = (hi.to(tl.uint16) << 8) | lo.to(tl.uint16)
            value = tl.where(
                d < QUANTIZED,
                value,
                word.to(tl.bfloat16, bitcast=True).to(tl.float32),
            )
    tl.store(O + row * OS0 + d * OS1, tl.where(valid, value, 0.0))


@triton.jit(
    do_not_specialize=["cp_vec", "capacity", "nrows"],
    do_not_specialize_on_alignment=["slots_ptr"],
)
def _gather_fp4_u32_kernel(
    c_ptr,
    slots_ptr,
    o_ptr,
    cp_vec,
    capacity,
    nrows,
    words: tl.constexpr,
    scale_words: tl.constexpr,
    words_per_group: tl.constexpr,
    is_global: tl.constexpr,
    native_global: tl.constexpr,
    row_tile: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    # Vectorized 2D gather for 16-byte-aligned paged FP4 caches
    # ("global" and "index") into contiguous BF16 outputs. Passing cp_vec in
    # 16-byte (4x uint32) units keeps 64-row strided LCM pages on the fast
    # path while preserving 128-bit coalesced loads and stores.
    c_u32 = c_ptr.to(tl.pointer_type(tl.uint32))
    o_u32 = o_ptr.to(tl.pointer_type(tl.uint32))
    zero64 = tl.zeros((), dtype=tl.int64)
    rows = tl.program_id(0).to(tl.int64) * row_tile + tl.arange(0, row_tile)
    rmask = rows < nrows
    slot = tl.load(slots_ptr + rows, mask=rmask, other=-1).to(tl.int64)
    valid = rmask & (slot >= 0) & (slot < capacity)
    slot = tl.where(valid, slot, 0)
    page = slot // 64
    prow = slot % 64
    pbase = c_u32 + (page[:, None] * (zero64 + cp_vec)) * 4

    data, scales = _row_offsets(prow, 64, words, scale_words, is_global)
    w = tl.arange(0, words)[None, :]
    word = tl.load(pbase + data[:, None] + w, mask=valid[:, None], other=0)
    grp = w // words_per_group
    sw_word = tl.load(
        pbase + scales[:, None] + (grp // 4),
        mask=valid[:, None],
        other=0,
    )
    s_byte = ((sw_word >> ((grp & 3) * 8)) & 0xFF).to(tl.uint8)
    if native_global:
        # Each low byte holds two E2M1 values. Keep the four bytes in word order.
        codes = tl.join(tl.join(word, word >> 16), tl.join(word >> 8, word >> 24))
        pairs = tl.inline_asm_elementwise(
            "{ .reg .b8 b; cvt.u8.u32 b, $1; cvt.rn.f16x2.e2m1x2 $0, b; }",
            constraints="=r,r",
            args=[codes],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        # Finite E2M1 × E4M3 products are exactly representable in FP16.
        scale = s_byte.to(tl.float8e4nv, bitcast=True).to(tl.float16)[:, :, None, None]
        lo = pairs.to(tl.uint16).to(tl.float16, bitcast=True)
        hi = (pairs >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        lo = (lo * scale).to(tl.bfloat16).to(tl.uint16, bitcast=True)
        hi = (hi * scale).to(tl.bfloat16).to(tl.uint16, bitcast=True)
        packed = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
        dst = o_u32 + rows[:, None] * (words * 4) + tl.arange(0, words * 4)[None, :]
        tl.store(
            dst,
            packed.reshape(row_tile, words * 4),
            mask=rmask[:, None],
            eviction_policy="evict_first",
        )
    else:
        if is_global:
            scale = s_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        else:
            scale = tl.where(
                s_byte == 0,
                2.0**-127,
                (s_byte.to(tl.int32) << 23).to(tl.float32, bitcast=True),
            )
        v0 = tl.where(valid[:, None], _e2m1_decode(word & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        v1 = tl.where(valid[:, None], _e2m1_decode((word >> 4) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        p0 = (v1.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v0.to(
            tl.uint16, bitcast=True
        ).to(tl.uint32)
        v2 = tl.where(valid[:, None], _e2m1_decode((word >> 8) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        v3 = tl.where(valid[:, None], _e2m1_decode((word >> 12) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        p1 = (v3.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v2.to(
            tl.uint16, bitcast=True
        ).to(tl.uint32)
        v4 = tl.where(valid[:, None], _e2m1_decode((word >> 16) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        v5 = tl.where(valid[:, None], _e2m1_decode((word >> 20) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        p2 = (v5.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v4.to(
            tl.uint16, bitcast=True
        ).to(tl.uint32)
        v6 = tl.where(valid[:, None], _e2m1_decode((word >> 24) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        v7 = tl.where(valid[:, None], _e2m1_decode((word >> 28) & 15) * scale, 0.0).to(
            tl.bfloat16
        )
        p3 = (v7.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v6.to(
            tl.uint16, bitcast=True
        ).to(tl.uint32)
        p0123 = tl.reshape(
            tl.join(tl.join(p0, p2), tl.join(p1, p3)), (row_tile, words * 4)
        )
        b = tl.arange(0, words * 4)[None, :]
        tl.store(
            o_u32 + rows[:, None] * (words * 4) + b,
            p0123,
            mask=rmask[:, None],
            eviction_policy="evict_first",
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["cp_vec", "capacity", "nrows"],
    do_not_specialize_on_alignment=["slots_ptr"],
)
def _gather_swa_u32_kernel(
    c_ptr,
    slots_ptr,
    o_ptr,
    cp_vec,
    capacity,
    nrows,
    row_tile: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    # Vectorized 2D gather for 16-byte-aligned paged FP8 SWA caches
    # (512 FP8 bytes = 128 u32 data words + 16 UE8M0 bytes = 4 u32 scale
    # words). cp_vec is in 16-byte (4x uint32) units.
    c_u32 = c_ptr.to(tl.pointer_type(tl.uint32))
    o_u32 = o_ptr.to(tl.pointer_type(tl.uint32))
    zero64 = tl.zeros((), dtype=tl.int64)
    rows = tl.program_id(0).to(tl.int64) * row_tile + tl.arange(0, row_tile)
    rmask = rows < nrows
    slot = tl.load(slots_ptr + rows, mask=rmask, other=-1).to(tl.int64)
    valid = rmask & (slot >= 0) & (slot < capacity)
    slot = tl.where(valid, slot, 0)
    page = slot // 64
    prow = slot % 64
    pbase = c_u32 + (page[:, None] * (zero64 + cp_vec)) * 4

    data, scales = _row_offsets(prow, 64, 128, 4, True)
    w = tl.arange(0, 128)[None, :]
    word = tl.load(pbase + data[:, None] + w, mask=valid[:, None], other=0)
    grp = w // 8
    sw_word = tl.load(
        pbase + scales[:, None] + (grp // 4),
        mask=valid[:, None],
        other=0,
    )
    s_byte = ((sw_word >> ((grp & 3) * 8)) & 0xFF).to(tl.int32)
    scale = tl.where(
        s_byte == 0,
        2.0**-127,
        (s_byte << 23).to(tl.float32, bitcast=True),
    )
    b0 = (word & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    b1 = (
        ((word >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    )
    b2 = (
        ((word >> 16) & 0xFF)
        .to(tl.uint8)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    b3 = (
        ((word >> 24) & 0xFF)
        .to(tl.uint8)
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    v0 = tl.where(valid[:, None], b0 * scale, 0.0).to(tl.bfloat16)
    v1 = tl.where(valid[:, None], b1 * scale, 0.0).to(tl.bfloat16)
    p0 = (v1.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v0.to(
        tl.uint16, bitcast=True
    ).to(tl.uint32)
    v2 = tl.where(valid[:, None], b2 * scale, 0.0).to(tl.bfloat16)
    v3 = tl.where(valid[:, None], b3 * scale, 0.0).to(tl.bfloat16)
    p1 = (v3.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v2.to(
        tl.uint16, bitcast=True
    ).to(tl.uint32)
    p01 = tl.reshape(tl.join(p0, p1), (row_tile, 256))
    o_col = tl.arange(0, 256)[None, :]
    tl.store(
        o_u32 + rows[:, None] * 256 + o_col,
        p01,
        mask=rmask[:, None],
        eviction_policy="evict_first",
    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def _layout(cache_format):
    if cache_format not in _LAYOUTS:
        raise ValueError(f"cache_format must be one of {sorted(_LAYOUTS)}")
    return _LAYOUTS[cache_format]


def _scale_bytes(cache_format):
    """Bytes the row reserves for scales, including V4's trailing pad byte."""
    dim, _, values, row_bytes, quantized = _layout(cache_format)
    return row_bytes - values - (dim - quantized) * 2


def _same_device(x, tensors):
    if x.device.type not in ("cuda", "npu") or any(
        t.device != x.device for t in tensors if t is not None
    ):
        raise ValueError("all tensors must share an accelerator device")


def _integers(x, shape, name):
    if x.shape != shape or x.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32/int64 with shape {shape}")


def _cache(cache, cache_format):
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[1:] != (64, _layout(cache_format)[3])
    ):
        raise ValueError(
            f"{cache_format} cache must be uint8 [pages, 64, {_layout(cache_format)[3]}]"
        )


def _output(out, shape, dtype, device):
    if out is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if (
        out.shape != shape
        or out.dtype != dtype
        or out.device != device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must have the specified shape, dtype, device and be contiguous"
        )
    return out


def _pack(rows, cache, slots, cache_format):
    dim, group, values, _, quantized = _layout(cache_format)
    if (
        rows.ndim != 2
        or rows.shape[1] != dim
        or rows.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(f"rows must be BF16/FP32 [rows, {dim}]")
    _same_device(rows, (cache, slots))
    if slots is not None:
        _integers(slots, (rows.shape[0],), "slots")
    if rows.shape[0]:
        enable_pdl = pdl_enabled()
        _pack_kernel[(rows.shape[0],)](
            rows,
            cache,
            slots,
            *rows.stride(),
            *cache.stride(),
            slots.stride(0) if slots is not None else 0,
            PAGE_ROWS=cache.shape[1],
            CAPACITY=cache.shape[0] * cache.shape[1],
            D=dim,
            GROUP=group,
            VALUES=values,
            QUANTIZED=quantized,
            SCALE_BYTES=_scale_bytes(cache_format),
            FORMAT=cache_format,
            SCATTER=slots is not None,
            enable_pdl=enable_pdl,
            ASCEND=rows.device.type == "npu",
            num_warps=4,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


def _can_use_vectorized_gather(cache, slots, cache_format, out):
    if (
        cache.device.type != "cuda"
        or slots is None
        or out.dtype != torch.bfloat16
        or cache.shape[1] != 64
        or cache_format not in ("global", "index", "swa")
    ):
        return False
    row_bytes = _layout(cache_format)[3]
    return (
        cache.stride(1) == row_bytes
        and cache.stride(2) == 1
        and cache.stride(0) >= 0
        and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
    )


def _gather(cache, slots, cache_format, out):
    dim, group, values, _, quantized = _layout(cache_format)
    _same_device(cache, (slots, out))
    shape = (*slots.shape, dim) if slots is not None else (cache.shape[0], dim)
    dtype = torch.bfloat16 if out is None else out.dtype
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("dequantized output must be BF16 or FP32")
    out = _output(out, shape, dtype, cache.device)
    if slots is not None:
        _integers(slots, slots.shape, "slots")
        slots = slots.contiguous()
    rows = out.numel() // dim
    if rows:
        capacity = cache.shape[0] * cache.shape[1]
        if _can_use_vectorized_gather(cache, slots, cache_format, out):
            native_global = cache_format == "global" and current_platform().is_blackwell
            row_tile = 8
            grid = (triton.cdiv(rows, row_tile),)
            cp_vec = cache.stride(0) // 16
            enable_pdl = pdl_enabled()
            pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
            if cache_format == "swa":
                _gather_swa_u32_kernel[grid](
                    cache,
                    slots,
                    out,
                    cp_vec,
                    capacity,
                    rows,
                    row_tile=row_tile,
                    enable_pdl=enable_pdl,
                    num_warps=4,
                    **pdl_kwargs,
                )
            else:
                words, scale_words, words_per_group, is_global = (
                    (64, 8, 2, True) if cache_format == "global" else (16, 1, 4, False)
                )
                _gather_fp4_u32_kernel[grid](
                    cache,
                    slots,
                    out,
                    cp_vec,
                    capacity,
                    rows,
                    words=words,
                    scale_words=scale_words,
                    words_per_group=words_per_group,
                    is_global=is_global,
                    native_global=native_global,
                    row_tile=row_tile,
                    enable_pdl=enable_pdl,
                    num_warps=4,
                    **pdl_kwargs,
                )
        else:
            _gather_kernel[(rows,)](
                cache,
                slots,
                out,
                *cache.stride(),
                dim,
                1,
                PAGE_ROWS=cache.shape[1],
                CAPACITY=capacity,
                D=dim,
                GROUP=group,
                VALUES=values,
                QUANTIZED=quantized,
                SCALE_BYTES=_scale_bytes(cache_format),
                FORMAT=cache_format,
                GATHER=slots is not None,
                num_warps=4,
            )
    return out


@register_kernel(
    "attention",
    "dsv41_load_global_history",
    name="ascend_dsv41_load_global_history",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=_BYTE_SIGNATURES,
    priority=Priority.SPECIALIZED,
)
def ascend_dsv41_load_global_history(cache, table, out):
    """Read a request's page-planar global FP4 history directly into BF16 rows."""
    _cache(cache, "global")
    if table.ndim != 1 or table.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one request's integer page table")
    if out.ndim != 2 or out.size(1) != 512 or out.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 [history rows, 512] output")
    _same_device(cache, (table, out))
    if out.size(0):
        _ascend_load_global_history[(triton.cdiv(out.size(0), 16),)](
            cache,
            table,
            out,
            out.size(0),
            table.stride(0),
            table.numel(),
            *cache.stride(),
            cache.size(0),
            *out.stride(),
            16,
        )


@register_kernel(
    "attention",
    "dsv41_load_global_histories",
    name="ascend_triton_load_global_histories",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=_BYTE_SIGNATURES,
    traits={"compact_page": frozenset({False, True})},
    priority=Priority.PORTABLE,
)
def ascend_triton_load_global_histories(cache, table, spans, out, max_rows):
    from tokenspeed_kernel.ops.attention.dsv41._triton.ascend import (
        _ascend_load_strided_histories,
    )

    _ascend_load_strided_histories[(triton.cdiv(max_rows, 16), spans.size(0))](
        cache,
        table,
        spans,
        out,
        *table.shape,
        *table.stride(),
        *cache.stride(),
        cache.size(0),
        *out.stride(),
        16,
    )


@register_kernel(
    "attention",
    "dsv41_cache_pack",
    name="triton_dsv41_cache_pack",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=_FLOAT_SIGNATURES,
    priority=Priority.PORTABLE,
)
def cache_pack(rows, cache_format, out):
    width = _layout(cache_format)[3]
    out = _output(out, (rows.shape[0], width), torch.uint8, rows.device)
    _pack(rows, out.unsqueeze(1), None, cache_format)
    return out


@register_kernel(
    "attention",
    "dsv41_cache_unpack",
    name="triton_dsv41_cache_unpack",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=_BYTE_SIGNATURES,
    priority=Priority.PORTABLE,
)
def cache_unpack(packed, cache_format, out):
    if (
        packed.ndim != 2
        or packed.dtype != torch.uint8
        or packed.shape[1] != _layout(cache_format)[3]
    ):
        raise ValueError("packed must be a uint8 row matrix of the specified format")
    return _gather(packed.unsqueeze(1), None, cache_format, out)


@register_kernel(
    "attention",
    "dsv41_cache_scatter",
    name="triton_dsv41_cache_scatter",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=_FLOAT_SIGNATURES,
    priority=Priority.PORTABLE,
)
def cache_scatter(rows, cache, slots, cache_format):
    _cache(cache, cache_format)
    _pack(rows, cache, slots, cache_format)


@register_kernel(
    "attention",
    "dsv41_cache_gather",
    name="triton_dsv41_cache_gather",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=_BYTE_SIGNATURES,
    priority=Priority.PORTABLE,
)
def cache_gather(cache, slots, cache_format, out):
    _cache(cache, cache_format)
    return _gather(cache, slots, cache_format, out)


@triton.jit(do_not_specialize=["CS0", "SS0", "CAPACITY"])
def _compressor_tail_scatter_kernel(
    Content,
    Scores,
    Tail,
    Slots,
    CS0,
    CS1,
    SS0,
    SS1,
    TP,
    TR,
    TK,
    TD,
    LS,
    # Rows the destination holds; it follows the buffer's size, which can
    # track the batch, so it stays a runtime bound.
    CAPACITY,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row * LS).to(tl.int64)
    if slot >= 0 and slot < CAPACITY:
        d = tl.arange(0, 512)
        base = Tail + slot // 2 * TP + slot % 2 * TR + d * TD
        tl.store(base, tl.load(Content + row * CS0 + d * CS1))
        tl.store(base + TK, tl.load(Scores + row * SS0 + d * SS1))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_compressor_tail_scatter",
    name="triton_dsv41_compressor_tail_scatter",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.float32))}),
    priority=Priority.PORTABLE,
)
def compressor_tail_scatter(content, scores, tail, slots):
    if (
        content.ndim != 2
        or content.shape[1] != 512
        or scores.shape != content.shape
        or content.dtype != torch.float32
        or scores.dtype != torch.float32
        or tail.ndim != 4
        or tail.shape[1:] != (2, 2, 512)
        or tail.dtype != torch.float32
    ):
        raise ValueError(
            "require FP32 content/scores [T, 512] and tail [pages, 2, 2, 512]"
        )
    _same_device(content, (scores, tail, slots))
    _integers(slots, (content.shape[0],), "slots")
    if content.shape[0]:
        enable_pdl = pdl_enabled()
        _compressor_tail_scatter_kernel[(content.shape[0],)](
            content,
            scores,
            tail,
            slots,
            *content.stride(),
            *scores.stride(),
            *tail.stride(),
            slots.stride(0),
            CAPACITY=tail.shape[0] * 2,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


@register_kernel(
    "attention",
    "dsv41_index_q_quantize",
    name="triton_dsv41_index_q_quantize",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_QUERY_SIGNATURES,
    priority=Priority.PORTABLE,
)
def index_q_quantize(q, cache_format, out):
    if q.ndim != 3 or q.shape[-1] != 128 or q.dtype != torch.bfloat16:
        raise ValueError("index q must be BF16 [tokens, heads, 128]")
    out = _output(out, q.shape, q.dtype, q.device)
    # Queries are quantized exactly like the keys they will meet, so the
    # simulation matches whichever index rows this target stores.
    packed = cache_pack(q.reshape(-1, 128), cache_format, None)
    cache_unpack(packed, cache_format, out.view(-1, 128))
    return out


@register_kernel(
    "attention",
    "dsv41_selected_attention",
    name="triton_dsv41_selected_attention",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_QUERY_SIGNATURES,
    priority=Priority.PORTABLE,
)
def selected_attention(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    softmax_scale,
    out,
    query_chunk_size,
    schedule,
    prefill_kv,
    prefill_indices,
    *,
    lse=None,
):
    if attn_sink is not None:
        attn_sink = attn_sink[: q.shape[1]]

    if prefill_kv is not None:
        if prefill_indices is None:
            raise ValueError("prefill_kv requires prefill_indices")
        out = _output(out, q.shape, q.dtype, q.device)
        _triton_compact_attention(
            q, prefill_kv, prefill_indices, attn_sink, softmax_scale, out, lse
        )
        return out
    if prefill_indices is not None:
        raise ValueError("prefill_indices requires prefill_kv")
    return _paged_selected_attention(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        out,
        query_chunk_size,
        lse,
        _triton_compact_attention,
    )


def _triton_compact_attention(q, kv, indices, attn_sink, softmax_scale, out, lse):
    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    lens = torch.full(
        (q.shape[0],), indices.shape[-1], dtype=torch.int32, device=q.device
    )
    dense_prefill(
        q=q.contiguous(),
        kv=kv,
        indices=indices,
        lens=lens,
        attn_sink=None if attn_sink is None else attn_sink.contiguous(),
        softmax_scale=softmax_scale,
        out=out,
        lse=lse,
        override=None,
        solution="triton",
    )


def _paged_selected_attention(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    attn_sink,
    softmax_scale,
    out,
    query_chunk_size,
    lse,
    compact_attention,
):
    """Read paged rows in bounded tiles and pass physical selections to compact attention."""
    if q.ndim != 3 or q.shape[-1] != 512 or q.dtype != torch.bfloat16 or q.shape[1] < 1:
        raise ValueError("q must be BF16 [tokens, heads, 512]")
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")
    _same_device(
        q,
        (
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            out,
        ),
    )
    if attn_sink is not None and (
        attn_sink.shape != (q.shape[1],) or attn_sink.dtype != torch.float32
    ):
        raise ValueError("attn_sink must be FP32 [heads]")
    segments = [(swa_cache, swa_slots, swa_lens, "swa")]
    if global_cache is None:
        if global_slots is not None or global_lens is not None:
            raise ValueError(
                "absent global cache requires None global slots and lengths"
            )
    else:
        if global_slots is None or global_lens is None:
            raise ValueError("global cache requires global slots and lengths")
        segments.append((global_cache, global_slots, global_lens, "global"))
    for cache, slots, lens, fmt in segments:
        _cache(cache, fmt)
        if slots.ndim != 2 or slots.shape[0] != q.shape[0]:
            raise ValueError("slots must have one row per query")
        _integers(slots, slots.shape, "slots")
        _integers(lens, (q.shape[0],), "lens")
    out = _output(out, q.shape, q.dtype, q.device)
    width = sum(slots.shape[1] for _, slots, _, _ in segments)
    if width == 0:
        if lse is not None:
            lse.fill_(-float("inf"))
        return out.zero_()
    # ponytail: bounded gather costs 640 KiB/query at width 640; replace with a
    # direct two-reader attention kernel when memory bandwidth/launches dominate.
    for start in range(0, q.shape[0], query_chunk_size):
        end = min(start + query_chunk_size, q.shape[0])
        kv_parts, valid_parts = [], []
        for cache, slots, lens, fmt in segments:
            slots = slots[start:end]
            valid = (
                (torch.arange(slots.shape[1], device=q.device) < lens[start:end, None])
                & (slots >= 0)
                & (slots < cache.shape[0] * 64)
            )
            masked_slots = slots.masked_fill(~valid, -1)
            kv_parts.append(cache_gather(cache, masked_slots, fmt, None))
            valid_parts.append(valid)
        kv = torch.cat(kv_parts, dim=1)
        valid = torch.cat(valid_parts, dim=1)
        indices = torch.arange(
            (end - start) * width, dtype=torch.int32, device=q.device
        ).view(end - start, width)
        indices = indices.masked_fill(~valid, -1)
        compact_attention(
            q[start:end],
            kv,
            indices,
            attn_sink,
            softmax_scale,
            out[start:end],
            None if lse is None else lse[start:end],
        )
    return out


def _score(q, weights, cache, slots, process_group):
    q, weights, shards = _index_gather_heads(q, weights, process_group)
    keys = cache_gather(cache, slots, _paged_format(cache, "index"), None)
    # Reference einsum materializes BF16 dots; weighting and each shard's head
    # sum round to weights' dtype, as in the fused scan below.
    dots = torch.bmm(q, keys.transpose(1, 2))
    products = dots.relu_() * weights.unsqueeze(-1)
    scores = torch.zeros(slots.shape, dtype=torch.float32, device=q.device)
    for partial in products.chunk(shards, dim=1):
        scores.add_(partial.sum(dim=1).float())
    scores = scores.to(weights.dtype)
    return scores.masked_fill((slots < 0) | (slots >= cache.shape[0] * 64), -torch.inf)


def _index_inputs(q, weights, cache):
    """Validate scoring inputs and return the underlying query tensor."""
    if isinstance(q, PreparedIndexQuery):
        data = q.data
        if (
            data.shape[1:] != (32, 64)
            or data.dtype != torch.uint8
            or data.stride()[1:] != (64, 1)
        ):
            raise ValueError("Prepared index queries require native 32-head MXFP4 rows")
        if (
            q.scales.shape != data.shape[:2]
            or q.scales.dtype != torch.int32
            or q.scales.device != data.device
            or q.scales.stride(1) != 1
        ):
            raise ValueError(
                "Prepared index scales must be int32 [tokens, heads] on the query device"
            )
        q = data
    elif (
        q.ndim != 3 or q.shape[-1] != 128 or q.dtype != torch.bfloat16 or q.shape[1] < 1
    ):
        raise ValueError("index_q must be BF16 [tokens, heads, 128]")
    if (
        weights is None
        or weights.shape != q.shape[:2]
        or weights.dtype
        not in (
            torch.bfloat16,
            torch.float32,
        )
    ):
        raise ValueError("weights must be BF16/FP32 [tokens, heads], already scaled")
    _cache(cache, _paged_format(cache, "index"))
    _same_device(q, (weights, cache))
    return q


@register_kernel(
    "attention",
    "dsv41_index_score",
    name="triton_dsv41_index_score",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_QUERY_SIGNATURES,
    priority=Priority.PORTABLE,
)
def index_score(index_q, weights, index_cache, physical_slots, process_group, out):
    _index_inputs(index_q, weights, index_cache)
    if physical_slots.ndim != 2 or physical_slots.shape[0] != index_q.shape[0]:
        raise ValueError("physical_slots must have one row per query")
    _integers(physical_slots, physical_slots.shape, "physical_slots")
    _same_device(index_q, (physical_slots, out))
    out = _output(out, physical_slots.shape, weights.dtype, index_q.device)
    out.copy_(
        _score(
            index_q_quantize(index_q, _paged_format(index_cache, "index"), None),
            weights,
            index_cache,
            physical_slots,
            process_group,
        )
    )
    return out


@triton.jit
def _index_pack_scores(scores, ids):
    bits = scores.to(tl.uint32, bitcast=True)
    ordered = bits ^ tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
    packed = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - ids.to(tl.uint32)).to(
        tl.uint64
    )
    return tl.where(scores > -float("inf"), packed, 0)


@triton.jit
def _index_merge(acc, scores, ids, N: tl.constexpr, K: tl.constexpr):
    # Two opposite-order lists form a bitonic sequence. The pairwise maxima
    # contain its exact upper half, not an elementwise approximation to TopK.
    offsets = tl.arange(0, K)
    packed = _index_pack_scores(scores, ids)
    padded = tl.where(offsets < N, tl.gather(packed, offsets % N, 0), 0)
    new = tl.sort(padded, descending=True)
    return tl.sort(tl.maximum(tl.flip(acc, 0), new), descending=True)


@triton.jit
def _index_unpack(packed):
    ordered = (packed >> 32).to(tl.uint32)
    bits = ordered ^ tl.where((ordered & 0x80000000) != 0, 0x80000000, 0xFFFFFFFF)
    scores = tl.where(packed != 0, bits.to(tl.float32, bitcast=True), -float("inf"))
    ids = tl.where(packed != 0, (0xFFFFFFFF - (packed & 0xFFFFFFFF)).to(tl.int64), -1)
    return scores, ids


@triton.jit
def _index_scan_kernel(
    Q,
    W,
    Cache,
    Table,
    Visible,
    Candidates,
    RowScores,
    RowIds,
    BlockScores,
    BlockIds,
    QS0,
    QS1,
    QS2,
    WS0,
    WS1,
    CP,
    CR: tl.constexpr,
    CB: tl.constexpr,
    TS0,
    TS1,
    VS,
    CS0,
    CS1,
    PAGES: tl.constexpr,
    # The page-table width follows the batch; a compile-time value would
    # recompile the scan for every new longest request.
    TABLE_WIDTH,
    CANDIDATES: tl.constexpr,
    HEADS: tl.constexpr,
    SHARD_HEADS: tl.constexpr,
    SHARDS: tl.constexpr,
    H: tl.constexpr,
    PARTS: tl.constexpr,
    B: tl.constexpr,
    STEP: tl.constexpr,
    ROW_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MAKE_BLOCKS: tl.constexpr,
    INDEX_FP8: tl.constexpr,
):
    query, part = tl.program_id(0), tl.program_id(1)
    visible = tl.minimum(tl.maximum(tl.load(Visible + query * VS), 0), TABLE_WIDTH * 64)
    if CANDIDATES >= 0:
        width = tl.where(visible > 0, CANDIDATES * 8, 0)
    else:
        width = visible
    # All partitions have stable storage and launches; their bounds are device
    # values and are recomputed on every graph replay. Never scan unused pages.
    span = tl.cdiv(width, PARTS * 8) * 8
    begin = part * span
    end = tl.minimum(begin + span, width)
    row_acc = tl.full((ROW_K,), 0, tl.uint64)
    if MAKE_BLOCKS:
        block_acc = tl.full((BLOCK_K,), 0, tl.uint64)
    h = tl.arange(0, H)
    d = tl.arange(0, 128)
    q = tl.load(
        Q + query * QS0 + h[:, None] * QS1 + d[None, :] * QS2,
        h[:, None] < HEADS,
        other=0,
    )
    weights = tl.load(W + query * WS0 + h * WS1, h < HEADS, other=0)
    for start in range(begin, end, STEP):
        col = start + tl.arange(0, B)
        if CANDIDATES >= 0:
            block = tl.load(
                Candidates + query * CS0 + (col // 8) * CS1,
                col < tl.minimum(start + STEP, end),
                other=-1,
            ).to(tl.int64)
            logical = tl.where(block >= 0, block * 8 + col % 8, -1)
        else:
            logical = col.to(tl.int64)
        valid = (
            (col < tl.minimum(start + STEP, end)) & (logical >= 0) & (logical < visible)
        )
        page = tl.load(Table + query * TS0 + (logical // 64) * TS1, valid, other=-1).to(
            tl.int64
        )
        valid = valid & (page >= 0) & (page < PAGES)
        base = Cache + page * CP
        row = logical % 64
        if INDEX_FP8:
            # 128 E4M3 bytes per data row, then one little-endian FP32 scale
            # per row -- DeepGEMM's index-K layout, read here byte by byte so
            # the portable path sees exactly what its kernels do.
            ROW_BYTES: tl.constexpr = 132
            byte = tl.load(
                base[None, :]
                + _page_offset(row[None, :] * 128 + d[:, None], CR, CB, ROW_BYTES),
                valid[None, :],
                other=0,
            )
            value = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale_base = 64 * 128 + row * 4
            word = tl.full(row.shape, 0, tl.int32)
            for shift in tl.static_range(4):
                part_byte = tl.load(
                    base + _page_offset(scale_base + shift, CR, CB, ROW_BYTES),
                    valid,
                    other=0,
                ).to(tl.int32)
                word = word | (part_byte << (shift * 8))
            scale = word.to(tl.float32, bitcast=True)[None, :]
        else:
            ROW_BYTES: tl.constexpr = 68
            byte = tl.load(
                base[None, :]
                + _page_offset(row[None, :] * 64 + d[:, None] // 2, CR, CB, ROW_BYTES),
                valid[None, :],
                other=0,
            )
            value = _e2m1_decode((byte >> ((d[:, None] % 2) * 4)) & 15)
            scale_byte = tl.load(
                base[None, :]
                + _page_offset(
                    64 * 64 + row[None, :] * 4 + d[:, None] // 32, CR, CB, ROW_BYTES
                ),
                valid[None, :],
                other=0,
            )
            scale = tl.where(
                scale_byte == 0,
                2.0**-127,
                (scale_byte.to(tl.int32) << 23).to(tl.float32, bitcast=True),
            )
        key = (value * scale).to(tl.bfloat16)
        dots = tl.dot(q, key).to(tl.bfloat16).to(tl.float32)
        products = (
            (tl.maximum(dots, 0.0) * weights[:, None].to(tl.float32))
            .to(W.dtype.element_ty)
            .to(tl.float32)
        )
        # Keep each TP shard's rounded head sum, then use a defined rank-order
        # FP32 sum. NCCL's topology/protocol-dependent order is not bitwise fixed.
        scores = tl.full((B,), 0.0, tl.float32)
        for rank in tl.static_range(SHARDS):
            partial = tl.sum(
                tl.where(
                    (h[:, None] >= rank * SHARD_HEADS)
                    & (h[:, None] < (rank + 1) * SHARD_HEADS),
                    products,
                    0.0,
                ),
                0,
            )
            scores = scores + partial.to(W.dtype.element_ty).to(tl.float32)
        scores = scores.to(W.dtype.element_ty).to(tl.float32)
        scores = tl.where(valid, scores, -float("inf"))
        row_acc = _index_merge(row_acc, scores, logical, B, ROW_K)
        if MAKE_BLOCKS:
            block_scores = tl.max(scores.reshape(B // 8, 8), 1)
            block_ids = (start // 8 + tl.arange(0, B // 8)).to(tl.int64)
            block_scores = tl.where(
                (block_ids == (visible - 1) // 8) & (block_scores > -float("inf")),
                float("inf"),
                block_scores,
            )
            block_acc = _index_merge(
                block_acc, block_scores, block_ids, B // 8, BLOCK_K
            )
    offset = (query * PARTS + part) * ROW_K + tl.arange(0, ROW_K)
    scores, ids = _index_unpack(row_acc)
    tl.store(RowScores + offset, scores)
    tl.store(RowIds + offset, ids)
    if MAKE_BLOCKS:
        offset = (query * PARTS + part) * BLOCK_K + tl.arange(0, BLOCK_K)
        scores, ids = _index_unpack(block_acc)
        tl.store(BlockScores + offset, scores)
        tl.store(BlockIds + offset, ids)


def _index_gather_heads(q, weights, process_group):
    if process_group is None:
        return q, weights, 1
    shards = torch.distributed.get_world_size(process_group)
    # One small collective per query tile instead of one per history tile.
    # Promoting BF16 Q to FP32 when weights are FP32 is lossless.
    packed = torch.cat((q.to(weights.dtype), weights.unsqueeze(-1)), dim=-1)
    gathered = torch.empty(
        (shards * q.shape[0], q.shape[1], 129), dtype=weights.dtype, device=q.device
    )
    torch.distributed.all_gather_single(gathered, packed, group=process_group)
    gathered = gathered.view(shards, *packed.shape).permute(1, 0, 2, 3).flatten(1, 2)
    return gathered[..., :128].to(torch.bfloat16), gathered[..., 128], shards


def _index_finish_parts(scores, ids, k, output, lengths):
    bits = scores.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = bits ^ torch.where(
        bits & 0x80000000 != 0,
        0xFFFFFFFF,
        0x80000000,
    )
    packed = ((ordered - 0x80000000) << 32) | (0xFFFFFFFF - ids)
    packed.masked_fill_(scores == -torch.inf, torch.iinfo(torch.int64).min)
    positions = packed.topk(k, dim=1, sorted=False).indices
    values = scores.gather(1, positions)
    _finish_topk(values, ids.gather(1, positions), output, lengths)


@triton.jit
def _finish_topk_kernel(
    Scores,
    Ids,
    Cands,
    Out,
    Lens,
    S0,
    I0,
    C0,
    C1,
    O0,
    WIDTH,
    K,
    BLOCK_SIZE: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    taken = i < WIDTH
    score = tl.load(Scores + row * S0 + i, taken, other=-float("inf"))
    ident = tl.load(Ids + row * I0 + i, taken, other=0).to(tl.int64)
    if HAS_CANDIDATES:
        # Pool columns, not row ids: resolve each through its candidate block.
        block = tl.load(
            Cands + row * C0 + (ident // BLOCK_SIZE) * C1, taken, other=-1
        ).to(tl.int64)
        ident = block * BLOCK_SIZE + ident % BLOCK_SIZE
    # A selector may return padding or masked entries; the score, not the id,
    # says which ones count. Sentinels sort past every real id.
    live = taken & (score > -float("inf"))
    ident = tl.where(live, ident, 9223372036854775807)
    ident = tl.sort(ident)
    tl.store(
        Out + row * O0 + i,
        tl.where(ident == 9223372036854775807, -1, ident).to(tl.int32),
        i < K,
    )
    tl.store(Lens + row, tl.sum(live.to(tl.int32), axis=0))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def _finish_topk(scores, ids, output, lengths, candidates=None):
    """Pack the selected ids into a sorted, -1 padded prefix and count them.

    ``scores``/``ids`` are one selector's unsorted picks; entries scoring -inf
    are padding. ``output`` is at least as wide as the picks, so one sorted
    pass covers it. With ``candidates``, ``ids`` index the compacted candidate
    pool and are resolved to row ids here rather than by the caller.
    """
    rows, width = scores.shape
    if rows == 0:
        return
    enable_pdl = pdl_enabled()
    _finish_topk_kernel[(rows,)](
        scores,
        ids,
        candidates if candidates is not None else ids,
        output,
        lengths,
        scores.stride(0),
        ids.stride(0),
        *(candidates.stride() if candidates is not None else (0, 0)),
        output.stride(0),
        width,
        output.shape[1],
        BLOCK_SIZE=8,
        HAS_CANDIDATES=candidates is not None,
        BLOCK=triton.next_power_of_2(max(1, output.shape[1])),
        enable_pdl=enable_pdl,
        num_warps=8,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def _index_topk_outputs(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
):
    """Validate the shared selection contract and obtain caller-owned outputs."""
    query_data = _index_inputs(index_q, weights, index_cache)
    tokens = query_data.shape[0]
    if page_table.ndim != 2 or page_table.shape[0] != tokens:
        raise ValueError(
            "page_table must be [tokens, logical pages], one request table per query"
        )
    _integers(page_table, page_table.shape, "page_table")
    _integers(visible_lens, (tokens,), "visible_lens")
    _same_device(query_data, (page_table, visible_lens, candidate_blocks))
    if (
        not 1 <= topk <= 512
        or not 0 <= candidate_topk <= 2048
        or candidate_block_size != 8
        or query_chunk_size < 1
        or score_chunk_size < 8
        or score_chunk_size % 8
    ):
        raise ValueError(
            "require 1 <= topk <= 512, 0 <= candidate_topk <= 2048, block_size = 8, positive query chunk and score chunk divisible by 8"
        )
    if candidate_blocks is not None:
        if (
            candidate_blocks.ndim != 2
            or candidate_blocks.shape[0] != tokens
            or candidate_blocks.shape[1] > 2048
        ):
            raise ValueError(
                "candidate_blocks must be [tokens, blocks] with at most 2048 blocks"
            )
        _integers(candidate_blocks, candidate_blocks.shape, "candidate_blocks")
        if candidate_topk:
            raise ValueError(
                "reindex consumes candidates; it does not generate new ones"
            )
    shapes = ((tokens, topk), (tokens,), (tokens, candidate_topk), (tokens,))
    if out is None:
        out = tuple(
            torch.empty(shape, dtype=torch.int32, device=query_data.device)
            for shape in shapes
        )
    if len(out) != 4:
        raise ValueError(
            "out must contain row IDs, row lengths, block IDs, block lengths"
        )
    for tensor, shape in zip(out, shapes, strict=True):
        _output(tensor, shape, torch.int32, query_data.device)
    return out


@register_kernel(
    "attention",
    "dsv41_index_topk",
    name="triton_dsv41_index_topk",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_QUERY_SIGNATURES,
    priority=Priority.PORTABLE,
)
def index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
):
    del index_metadata
    out = _index_topk_outputs(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    tokens = index_q.shape[0]
    row_out, row_lens, block_out, block_lens = out
    row_out.fill_(-1)
    row_lens.zero_()
    block_out.fill_(-1)
    block_lens.zero_()
    if not tokens or not page_table.shape[1]:
        return out
    # ponytail: exact bitonic TopK is deliberately portable. At long *visible*
    # histories a radix selector can replace it without changing this API.
    index_format = _paged_format(index_cache, "index")
    parts = 16
    tile = max(16, min(256, 1 << (score_chunk_size.bit_length() - 1)))
    row_k = max(tile, triton.next_power_of_2(topk))
    block_k = max(tile // 8, triton.next_power_of_2(max(1, candidate_topk)))
    query_chunk_size = min(query_chunk_size, 256)
    for start in range(0, tokens, query_chunk_size):
        end = min(start + query_chunk_size, tokens)
        q, w, shards = _index_gather_heads(
            index_q[start:end], weights[start:end], process_group
        )
        q = index_q_quantize(q, index_format, None)
        table, visible = page_table[start:end], visible_lens[start:end]
        candidates = None if candidate_blocks is None else candidate_blocks[start:end]
        shape = (end - start, parts * row_k)
        row_scores = torch.empty(shape, dtype=torch.float32, device=q.device)
        row_ids = torch.empty(shape, dtype=torch.int64, device=q.device)
        shape = (end - start, parts * block_k if candidate_topk else 0)
        block_scores = torch.empty(shape, dtype=torch.float32, device=q.device)
        block_ids = torch.empty(shape, dtype=torch.int64, device=q.device)
        _index_scan_kernel[(end - start, parts)](
            q,
            w,
            index_cache,
            table,
            visible,
            candidates,
            row_scores,
            row_ids,
            block_scores,
            block_ids,
            *q.stride(),
            *w.stride(),
            *index_cache.stride(),
            *table.stride(),
            visible.stride(0),
            *(candidates.stride() if candidates is not None else (0, 0)),
            index_cache.shape[0],
            table.shape[1],
            -1 if candidates is None else candidates.shape[1],
            q.shape[1],
            index_q.shape[1],
            shards,
            max(16, triton.next_power_of_2(q.shape[1])),
            parts,
            tile,
            min(tile, score_chunk_size),
            row_k,
            block_k,
            bool(candidate_topk),
            index_format == "index_v4",
            enable_fp_fusion=False,
        )
        _index_finish_parts(
            row_scores, row_ids, topk, row_out[start:end], row_lens[start:end]
        )
        if candidate_topk:
            _index_finish_parts(
                block_scores,
                block_ids,
                candidate_topk,
                block_out[start:end],
                block_lens[start:end],
            )
    return out


@triton.jit(do_not_specialize=["N", "PAGES", "C0", "G0"])
def _compressor_pool(
    CONTENT,
    SCORES,
    PREVIOUS,
    TAIL,
    SLOTS,
    ACTIVE,
    OUT,
    NORM,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    # The row count is the forward's token count; a constexpr here would
    # recompile the kernel for every new prefill length. Row strides C0 and G0
    # stay runtime so standalone and joint compressor outputs share one build.
    N,
    C0,
    C1: tl.constexpr,
    G0,
    G1: tl.constexpr,
    P0: tl.constexpr,
    S0: tl.constexpr,
    A0: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    T3: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    PAGES,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, 512)
    # Ascend loads torch.bool as a byte. Form a predicate for masked loads.
    live = tl.load(ACTIVE + row * A0) != 0
    # Both rows index the caller's projections, so they are 64-bit as well.
    previous = tl.load(PREVIOUS + row * P0).to(tl.int64)
    slot = tl.load(SLOTS + row * S0).to(tl.int64)
    in_current = live & (previous >= 0) & (previous < N)
    # Pool capacity changes when startup replaces the probe arena. Widen
    # before multiplying so a runtime int32 page count cannot wrap the bound.
    in_tail = live & (previous < 0) & (slot >= 2) & (slot < PAGES.to(tl.int64) * 2)
    old_content = tl.load(CONTENT + previous * C0 + channels * C1, in_current, 0.0)
    old_scores = tl.load(SCORES + previous * G0 + channels * G1, in_current, 0.0)
    tail_offset = slot // 2 * T0 + slot % 2 * T1 + channels * T3
    tail_content = tl.load(TAIL + tail_offset, in_tail, 0.0)
    tail_scores = tl.load(TAIL + tail_offset + T2, in_tail, 0.0)
    old_content = tl.where(in_current, old_content, tail_content)
    old_scores = tl.where(in_current, old_scores, tail_scores)
    current = tl.load(CONTENT + row * C0 + channels * C1, live, 0.0)
    scores = tl.load(SCORES + row * G0 + channels * G1, live, 0.0)
    maximum = tl.maximum(old_scores, scores)
    old_exp = libdevice.exp(old_scores - maximum)
    new_exp = libdevice.exp(scores - maximum)
    denominator = old_exp + new_exp
    old_weight = tl.div_rn(old_exp, denominator)
    new_weight = tl.div_rn(new_exp, denominator)
    # The launch disables FP fusion so these remain separate FP32 operations.
    pooled = old_content * old_weight + current * new_weight
    pooled = tl.where(live, pooled, 0.0)
    if HAS_NORM:
        # The released compressor rounds pooled inputs to BF16 before RMSNorm.
        pooled = pooled.to(tl.bfloat16).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(pooled * pooled, 0) / 512 + EPS)
        pooled = pooled * inv_rms
        pooled = pooled * tl.load(NORM + channels).to(tl.float32)
    tl.store(OUT + row * O0 + channels * O1, pooled)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_compressor_pool",
    name="triton_dsv41_compressor_pool",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.float32))}),
    priority=Priority.PORTABLE,
)
def compressor_pool(
    content, scores, previous, tail, tail_slots, active, out, norm_weight, norm_eps
):
    if (
        content.ndim != 2
        or content.shape[1] != 512
        or scores.shape != content.shape
        or content.dtype != torch.float32
        or scores.dtype != torch.float32
        or tail.ndim != 4
        or tail.shape[1:] != (2, 2, 512)
        or tail.dtype != torch.float32
    ):
        raise ValueError(
            "Compressor pooling requires FP32 [N,512] and [pages,2,2,512] tail"
        )
    count = content.shape[0]
    for value in (previous, tail_slots):
        if value.shape != (count,) or value.dtype not in (torch.int32, torch.int64):
            raise ValueError("Compressor previous rows and slots must be integer [N]")
    if active.shape != (count,) or active.dtype != torch.bool:
        raise ValueError("Compressor active mask must be bool [N]")
    if any(
        x.device != content.device for x in (scores, previous, tail, tail_slots, active)
    ):
        raise ValueError("Compressor operands must share one device")
    dtype = torch.float32 if norm_weight is None else torch.bfloat16
    if norm_weight is not None and (
        norm_weight.shape != (512,)
        or norm_weight.device != content.device
        or norm_eps <= 0
    ):
        raise ValueError(
            "Compressor normalization requires a device [512] weight and positive epsilon"
        )
    if out is None:
        out = torch.empty(content.shape, device=content.device, dtype=dtype)
    elif (
        out.shape != content.shape or out.dtype != dtype or out.device != content.device
    ):
        raise ValueError("Compressor output must be FP32 [N,512] on the input device")
    if count and any(
        out.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
        for value in (content, scores, tail)
    ):
        raise ValueError("Compressor output must not alias projection or tail storage")
    if count:
        enable_pdl = pdl_enabled()
        _compressor_pool[(count,)](
            content,
            scores,
            previous,
            tail,
            tail_slots,
            active,
            out,
            norm_weight,
            norm_eps,
            norm_weight is not None,
            count,
            *content.stride(),
            *scores.stride(),
            previous.stride(0),
            tail_slots.stride(0),
            active.stride(0),
            *tail.stride(),
            *out.stride(),
            tail.shape[0],
            enable_pdl=enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return out


@triton.jit
def _rotate_interleaved(value, partner, cosine, sine, odd):
    first = value.to(tl.float32) * cosine
    second = partner.to(tl.float32) * sine
    return tl.where(odd, first + second, first - second)


@triton.jit
def _load_rope_pairs(cos_sin, position, row_stride, rope_dim: tl.constexpr, valid):
    # Load cosine/sine for the trailing rope_dim pairs once per token.
    pair = tl.arange(0, 256) - (256 - rope_dim // 2)
    rope_pair = pair >= 0
    base = cos_sin + position * row_stride
    cosine = tl.load(base + pair, rope_pair & valid, 1.0)
    sine = tl.load(base + rope_dim // 2 + pair, rope_pair & valid, 0.0)
    return cosine, sine, rope_pair


@triton.jit
def _apply_rope_pairs(x, cosine, sine, rope_pair):
    # Rotate the trailing rope_dim dims in adjacent (even, odd) pairs in
    # registers so callers share one bit-exact sequence without tl.gather.
    even, odd = tl.split(tl.reshape(x, (256, 2)))
    rot_even = tl.where(rope_pair, even * cosine - odd * sine, even)
    rot_odd = tl.where(rope_pair, odd * cosine + even * sine, odd)
    return tl.reshape(tl.join(rot_even, rot_odd), (512,))


@triton.jit
def _rotate_pairs(x, cos_sin, position, row_stride, rope_dim: tl.constexpr, valid):
    cosine, sine, rope_pair = _load_rope_pairs(
        cos_sin, position, row_stride, rope_dim, valid
    )
    return _apply_rope_pairs(x, cosine, sine, rope_pair)


@triton.jit(do_not_specialize=["NP"], do_not_specialize_on_alignment=["POS", "SLOTS"])
def _swa_rope_insert(
    X,
    W,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    POS,
    CS,
    CACHE,
    SLOTS,
    OUT,
    X0,
    X1: tl.constexpr,
    POS0: tl.constexpr,
    CS0: tl.constexpr,
    C0: tl.constexpr,
    S0: tl.constexpr,
    O0,
    O1: tl.constexpr,
    P: tl.constexpr,
    NP,
    MAX_POS: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    HAS_OUT: tl.constexpr,
    enable_pdl: tl.constexpr,
    PREFILL_COUNTS=None,
    SRC=None,
    DST=None,
    ASCEND: tl.constexpr = False,
    RSTD=None,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    token = row if SRC is None else tl.load(SRC + row).to(tl.int64)
    target = row if DST is None else tl.load(DST + row).to(tl.int64)
    _swa_rope_insert_row(
        token,
        X,
        W,
        EPS,
        HAS_NORM,
        POS,
        CS,
        CACHE,
        SLOTS,
        OUT,
        X0,
        X1,
        POS0,
        CS0,
        C0,
        S0,
        O0,
        O1,
        P,
        NP,
        MAX_POS,
        GROUP,
        VALUES,
        SCALE_BYTES,
        HAS_OUT,
        PREFILL_COUNTS,
        target,
        ASCEND,
        RSTD,
    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _swa_rope_insert_row(
    token,
    X,
    W,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    POS,
    CS,
    CACHE,
    SLOTS,
    OUT,
    X0,
    X1: tl.constexpr,
    POS0: tl.constexpr,
    CS0: tl.constexpr,
    C0: tl.constexpr,
    S0: tl.constexpr,
    O0,
    O1: tl.constexpr,
    P: tl.constexpr,
    NP,
    MAX_POS: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    HAS_OUT: tl.constexpr,
    PREFILL_COUNTS,
    target=None,
    ASCEND: tl.constexpr = False,
    RSTD=None,
):
    """Token ``token``'s SWA row of :func:`_swa_rope_insert`."""
    if PREFILL_COUNTS is not None:
        if token >= tl.load(PREFILL_COUNTS + 1):
            return
    d = tl.arange(0, 512)
    position = tl.maximum(tl.load(POS + token * POS0).to(tl.int64), 0)
    position_valid = position < MAX_POS
    tl.device_assert(
        position_valid, "SWA RoPE position is outside the cosine/sine table"
    )
    slot = tl.load(SLOTS + token * S0).to(tl.int64)
    # Capacity is a runtime bound, not kernel geometry. Promote before the
    # product to retain the constexpr path's range for large pools.
    live = (slot >= P) & (slot < NP.to(tl.int64) * P)
    x = tl.load(X + token * X0 + d * X1).to(tl.float32)
    normalized = x
    if HAS_NORM:
        if RSTD is None:
            rstd = tl.rsqrt(tl.sum(x * x, 0) / 512 + EPS)
        else:
            rstd = tl.load(RSTD + token)
        normalized = (
            (x * rstd * tl.load(W + d).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        )
    if ASCEND:
        partner = tl.gather(normalized, d ^ 1, axis=0)
        pair = (d - 448) // 2
        rope = d >= 448
        cosine = tl.load(CS + position * CS0 + pair, rope & position_valid, 1.0)
        sine = tl.load(CS + position * CS0 + 32 + pair, rope & position_valid, 0.0)
        # Complex64 multiplication on NPU accumulates the signed cross term
        # before the final BF16 rounding, including values near a midpoint.
        signed_sine = tl.where((d & 1) != 0, sine, -sine)
        rotation = tl.where(
            (d & 1) != 0,
            tl.fma(partner, signed_sine, normalized * cosine),
            tl.fma(normalized, cosine, partner * signed_sine),
        )
        rotated = tl.where(rope, rotation.to(tl.bfloat16), normalized.to(tl.bfloat16))
    else:
        rotated = _rotate_pairs(normalized, CS, position, CS0, 64, position_valid).to(
            tl.bfloat16
        )
    # The V4 row stores only the 448 NoPE dims as E4M3; its RoPE tail -- exactly
    # the dims rotated above -- travels as raw BF16 in a plane of its own. The
    # reduction still covers all 512 so one divide serves both layouts; the
    # trailing group's scale is overwritten as pad and never read back.
    GROUPS: tl.constexpr = 512 // GROUP
    ROPE_BYTES: tl.constexpr = (512 - VALUES) * 2
    DATA_BYTES: tl.constexpr = VALUES + ROPE_BYTES
    values = tl.reshape(rotated.to(tl.float32), (GROUPS, GROUP))
    amax = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4)
    # Use the same IEEE exponent rule as the portable cache codec.
    exponent = _ue8m0_exponent(amax * (1.0 / 448.0))
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    if ASCEND:
        quantized = tl.reshape(tl.div_rn(values, scale[:, None]), (512,)).to(
            tl.float8e4nv
        )
    else:
        inv_scale = _ue8m0_inverse(exponent)
        quantized = tl.reshape(values * inv_scale[:, None], (512,)).to(tl.float8e4nv)
    if HAS_OUT:
        write_out = True
        if PREFILL_COUNTS is not None:
            write_out = token < tl.load(PREFILL_COUNTS)
        if write_out:
            if ASCEND:
                # Decode the actual E4M3 bits. The Ascend compiler can fold
                # an FP32 -> E4M3 -> FP32 round-trip into the original value.
                decoded = _ascend_e4m3_to_fp32(quantized)
            else:
                decoded = quantized.to(tl.float32)
            restored = decoded * tl.reshape(
                tl.broadcast_to(scale[:, None], (GROUPS, GROUP)), (512,)
            )
            if ROPE_BYTES > 0:
                restored = tl.where(d < VALUES, restored, rotated.to(tl.float32))
            out_row = token if target is None else target
            tl.store(OUT + out_row * O0 + d * O1, restored.to(tl.bfloat16))
    page = tl.maximum(slot, 0) // P
    row = tl.maximum(slot, 0) % P
    data_start, scale_start = _row_offsets(
        row, P, DATA_BYTES, SCALE_BYTES, ROPE_BYTES == 0
    )
    tl.store(
        CACHE + page * C0 + data_start + d,
        quantized.to(tl.uint8, bitcast=True),
        live & (d < VALUES),
    )
    if ROPE_BYTES > 0:
        word = rotated.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        rope_byte = CACHE + page * C0 + data_start + VALUES + (d - VALUES) * 2
        tl.store(rope_byte, (word & 0xFF).to(tl.uint8), live & (d >= VALUES))
        tl.store(rope_byte + 1, (word >> 8).to(tl.uint8), live & (d >= VALUES))
    s = tl.arange(0, SCALE_BYTES)
    tl.store(
        CACHE + page * C0 + scale_start + s,
        tl.where(s < VALUES // GROUP, exponent, 0).to(tl.uint8),
        live,
    )


@register_kernel(
    "attention",
    "dsv41_swa_prefill_rows",
    name="triton_dsv41_swa_prefill_rows",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    traits={"simd_input": frozenset({False, True})},
    priority=Priority.PORTABLE,
)
def triton_dsv41_swa_prefill_rows(
    values,
    weight,
    eps,
    positions,
    table,
    slots,
    cache,
    out,
    src,
    dst,
    group_size,
    value_bytes,
    scale_bytes,
):
    block = 4
    _ascend_swa_prefill_rows[(triton.cdiv(values.shape[0], block),)](
        values,
        weight,
        eps,
        positions,
        table,
        slots,
        cache,
        out,
        src,
        dst,
        values.shape[0],
        cache.shape[0],
        values.stride(0),
        out.stride(0),
        values.stride(1),
        positions.stride(0),
        table.stride(0),
        slots.stride(0),
        cache.stride(0),
        table.shape[0],
        group_size,
        value_bytes,
        scale_bytes,
        block,
        enable_fp_fusion=False,
        debug=True,
    )


@register_kernel(
    "attention",
    "dsv41_swa_rope_scatter",
    name="triton_dsv41_swa_rope_scatter",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_swa_rope_scatter(
    values,
    positions,
    cos_sin_cache,
    cache,
    slots,
    cache_format,
    out,
    norm_weight,
    norm_eps,
    prefill_counts=None,
    *,
    out_rows=None,
):
    if prefill_counts is not None and (
        prefill_counts.shape != (2,)
        or prefill_counts.dtype != torch.int64
        or not prefill_counts.is_contiguous()
        or prefill_counts.device != values.device
    ):
        raise ValueError("prefill_counts must hold two contiguous device int64 counts")
    if cache_format not in _PAGED_FORMATS["swa"].values():
        raise ValueError(f"{cache_format!r} is not a SWA row format")
    dim, group, value_bytes, row_bytes, quantized = _layout(cache_format)
    _cache(cache, cache_format)
    _same_device(values, (positions, cos_sin_cache, cache, slots, out, norm_weight))
    if norm_weight is not None and (
        norm_weight.shape != (512,) or not norm_weight.is_contiguous() or norm_eps <= 0
    ):
        raise ValueError(
            "SWA normalization requires contiguous [512] weights and positive epsilon"
        )
    if values.dtype != torch.bfloat16 or values.ndim != 2 or values.shape[1] != 512:
        raise ValueError("SWA values must be BF16 [tokens,512]")
    _integers(positions, values.shape[:1], "positions")
    _integers(slots, values.shape[:1], "slots")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError("SWA RoPE table must be FP32 [positions,64]")
    if cache.stride(1) != row_bytes or cache.stride(2) != 1:
        raise ValueError("Fused SWA requires contiguous page bytes")
    src = dst = None
    if out_rows is not None:
        if out is None or prefill_counts is not None:
            raise ValueError("Mapped SWA rows require a prefill workspace")
        src, dst = out_rows
        _same_device(values, (src, dst))
        for indices in (src, dst):
            _integers(indices, values.shape[:1], "out_rows")
            if not indices.is_contiguous():
                raise ValueError("SWA workspace row maps must be contiguous")
    if out is not None:
        shape = values.shape if dst is None else (out.shape[0], 512)
        _output(out, shape, torch.bfloat16, values.device)
    page_size = 64
    cache = cache.as_strided(
        (cache.shape[0], page_size * row_bytes), (cache.stride(0), 1)
    )
    if values.shape[0] == 0:
        return
    enable_pdl = pdl_enabled()
    if values.device.type == "npu" and src is not None and norm_weight is not None:
        # Ascend vector transfers read contiguous channels. A projection slice
        # normally has unit channel stride even when its row stride is padded.
        if values.stride(1) != 1:
            values = values.contiguous()
        kernel = select_kernel(
            "attention",
            "dsv41_swa_prefill_rows",
            format_signature(x=dense_tensor_format(values.dtype)),
            features=None,
            platform=None,
            traits={
                "simd_input": (
                    norm_weight.dtype == torch.bfloat16 and norm_eps >= 2.0**-126
                )
            },
            solution=None,
            override=None,
        )
        kernel(
            values,
            norm_weight,
            norm_eps,
            positions,
            cos_sin_cache,
            slots,
            cache,
            out,
            src,
            dst,
            group,
            value_bytes,
            _scale_bytes(cache_format),
        )
        return
    if (
        out is None
        and prefill_counts is None
        and norm_weight is not None
        and values.device.type == "npu"
        and current_platform().is_ascend_950
        and values.stride(1) == 1
        and norm_weight.dtype == torch.bfloat16
        and norm_eps >= 2.0**-126
        and has_optional_package("tile_kernels")
    ):
        kernel = select_kernel(
            "attention",
            "dsv41_swa_decode_rows",
            format_signature(x=dense_tensor_format(values.dtype)),
            features=None,
            platform=None,
            traits={"simd_input": True},
            solution=None,
            override=None,
        )
        kernel(
            values,
            norm_weight,
            norm_eps,
            positions,
            cos_sin_cache,
            slots,
            cache,
            group,
            value_bytes,
            _scale_bytes(cache_format),
        )
        return
    # Keep NPU's FP32 reduction order. A one-ULP rstd change can move
    # the normalized KV across BF16 and subsequently FP8 midpoints.
    rstd = None
    if norm_weight is not None and values.device.type == "npu":
        if out is None:
            squares = values.new_empty(values.shape, dtype=torch.float32)
            _ascend_swa_square[(values.shape[0],)](
                values, squares, values.stride(0), values.stride(1)
            )
        else:
            squares = values.float().square()
        rstd = torch.rsqrt(squares.mean(-1) + norm_eps)
    _swa_rope_insert[(values.shape[0],)](
        values,
        norm_weight,
        norm_eps,
        norm_weight is not None,
        positions,
        cos_sin_cache,
        cache,
        slots,
        out,
        values.stride(0),
        values.stride(1),
        positions.stride(0),
        cos_sin_cache.stride(0),
        cache.stride(0),
        slots.stride(0),
        0 if out is None else out.stride(0),
        0 if out is None else out.stride(1),
        page_size,
        cache.shape[0],
        cos_sin_cache.shape[0],
        group,
        value_bytes,
        _scale_bytes(cache_format),
        out is not None,
        enable_pdl=enable_pdl,
        PREFILL_COUNTS=prefill_counts,
        SRC=src,
        DST=dst,
        ASCEND=values.device.type == "npu",
        RSTD=rstd,
        num_warps=4,
        enable_fp_fusion=False,
        debug=True,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def _register_rope(name):
    return register_kernel(
        "attention",
        name,
        name="triton_" + name,
        solution="triton",
        capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
        signatures=frozenset(
            format_signature(values=dense_tensor_format(t))
            for t in (torch.bfloat16, torch.float16)
        ),
        traits={},
        priority=Priority.PORTABLE,
    )


@triton.jit
def _rope_inplace_kernel(
    X,
    POS,
    CS,
    X0,
    X1,
    P0,
    CS0,
    H,
    R: tl.constexpr,
    MAX_POS: tl.constexpr,
    B: tl.constexpr,
    HB: tl.constexpr,
    WEIGHTS,
    W0,
    W1,
    WEIGHT_SCALE,
    SCALE_WEIGHTS: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1) * HB + tl.arange(0, HB)
    live = head < H
    if SCALE_WEIGHTS:
        weight_ptr = WEIGHTS + token * W0 + head * W1
        weight = tl.load(weight_ptr, live).to(tl.float32)
        tl.store(weight_ptr, weight * WEIGHT_SCALE, live)
    # Keep padding/compressor sentinels in the caller's metadata. Only this
    # frequency-table lookup maps negative positions to the identity row.
    position = tl.maximum(tl.load(POS + token * P0).to(tl.int64), 0)
    valid = position < MAX_POS
    tl.device_assert(valid, "RoPE position is outside the cosine/sine table")
    pair = tl.arange(0, B)
    pair_mask = (pair < R // 2) & valid
    mask = live[:, None] & pair_mask[None, :]
    base = X + token * X0 + head[:, None] * X1 + 2 * pair[None, :]
    even = tl.load(base, mask, 0.0)
    odd = tl.load(base + 1, mask, 0.0)
    cosine = tl.load(CS + position * CS0 + pair, pair_mask, 0.0)[None, :]
    sine = tl.load(CS + position * CS0 + R // 2 + pair, pair_mask, 0.0)[None, :]
    out_even = _rotate_interleaved(even, odd, cosine, sine, False)
    out_odd = _rotate_interleaved(odd, even, cosine, sine, True)
    tl.store(base, out_even.to(even.dtype), mask)
    tl.store(base + 1, out_odd.to(odd.dtype), mask)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@_register_rope("dsv41_rope_inplace")
def rope_inplace(values, positions, cache):
    return _launch_rope_inplace(values, positions, cache, None, 1.0)


@_register_rope("dsv41_rope_weights_inplace")
def rope_weights_inplace(values, positions, cache, weights, weight_scale):
    return _launch_rope_inplace(values, positions, cache, weights, weight_scale)


def _launch_rope_inplace(values, positions, cache, weights, weight_scale):
    if values.numel() == 0:
        return values
    rotary_dim = cache.shape[1]
    heads = 1 if values.ndim == 2 else values.shape[1]
    # The extra scalar store helps small indexer launches, but loses its
    # launch-saving benefit for larger grids on gfx950. Keep the ordinary RoPE
    # launch there and scale the owned weights with the existing tensor op.
    scale_separately = weights is not None and values.shape[0] * heads > 4096
    fused_weights = None if scale_separately else weights
    # A program per token and 8 heads: one head's tail is too little work for a program.
    heads_per_program = min(triton.next_power_of_2(heads), 8)
    enable_pdl = pdl_enabled()
    _rope_inplace_kernel[(values.shape[0], triton.cdiv(heads, heads_per_program))](
        values[..., -rotary_dim:],
        positions,
        cache,
        values.stride(0),
        0 if values.ndim == 2 else values.stride(1),
        positions.stride(0),
        cache.stride(0),
        heads,
        rotary_dim,
        cache.shape[0],
        max(triton.next_power_of_2(rotary_dim // 2), 16),
        heads_per_program,
        fused_weights,
        0 if fused_weights is None else fused_weights.stride(0),
        0 if fused_weights is None else fused_weights.stride(1),
        weight_scale,
        fused_weights is not None,
        enable_pdl=enable_pdl,
        num_warps=4,
        enable_fp_fusion=False,
        debug=True,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    if scale_separately:
        weights.mul_(weight_scale)
    return values


_QUERY_HEADS_PER_CTA_COARSE = 8
_QUERY_HEADS_PER_CTA_BUCKETS = (1, _QUERY_HEADS_PER_CTA_COARSE)


def _query_heads_per_cta(tokens: int, heads_to_write: int) -> int:
    """Choose heads per CTA from SM count and batch width."""
    if (
        heads_to_write >= _QUERY_HEADS_PER_CTA_COARSE
        and tokens * triton.cdiv(heads_to_write, _QUERY_HEADS_PER_CTA_COARSE)
        >= current_platform().sm_count
    ):
        return _QUERY_HEADS_PER_CTA_COARSE
    return 1


@triton.jit
def _rope_pad_query(
    x_ptr,
    pos_ptr,
    cs_ptr,
    out_ptr,
    x0: tl.constexpr,
    x1: tl.constexpr,
    p0: tl.constexpr,
    cs0: tl.constexpr,
    heads: tl.constexpr,
    heads_padded: tl.constexpr,
    heads_to_write: tl.constexpr,
    rope_dim: tl.constexpr,
    max_pos: tl.constexpr,
    heads_per_cta: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    _rope_pad_query_heads(
        tl.program_id(0).to(tl.int64),
        tl.program_id(1).to(tl.int64) * heads_per_cta,
        x_ptr,
        pos_ptr,
        cs_ptr,
        out_ptr,
        x0,
        x1,
        p0,
        cs0,
        heads,
        heads_padded,
        heads_to_write,
        rope_dim,
        max_pos,
        heads_per_cta,
    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _rope_pad_query_heads(
    token,
    head_base,
    x_ptr,
    pos_ptr,
    cs_ptr,
    out_ptr,
    x0: tl.constexpr,
    x1: tl.constexpr,
    p0: tl.constexpr,
    cs0: tl.constexpr,
    heads: tl.constexpr,
    heads_padded: tl.constexpr,
    heads_to_write: tl.constexpr,
    rope_dim: tl.constexpr,
    max_pos: tl.constexpr,
    heads_per_cta: tl.constexpr,
):
    """Rotate and zero-pad up to ``heads_per_cta`` heads of ``token``."""
    d = tl.arange(0, 512)
    zeros = tl.zeros((512,), dtype=out_ptr.dtype.element_ty)
    if head_base < heads:
        position = tl.maximum(tl.load(pos_ptr + token * p0).to(tl.int64), 0)
        valid_position = position < max_pos
        tl.device_assert(
            valid_position, "RoPE position is outside the cosine/sine table"
        )
        # Load cos/sin once per CTA and reuse across all coarsened heads.
        pair = tl.arange(0, 256) - (256 - rope_dim // 2)
        rope_pair = pair >= 0
        cosine = tl.load(
            cs_ptr + position * cs0 + pair, rope_pair & valid_position, 1.0
        )
        sine = tl.load(
            cs_ptr + position * cs0 + rope_dim // 2 + pair,
            rope_pair & valid_position,
            0.0,
        )
        for offset in tl.static_range(heads_per_cta):
            head = head_base + offset
            if head < heads_to_write:
                if head < heads:
                    x = tl.load(x_ptr + token * x0 + head * x1 + d)
                    even, odd = tl.split(tl.reshape(x.to(tl.float32), (256, 2)))
                    rot_even = tl.where(rope_pair, even * cosine - odd * sine, even)
                    rot_odd = tl.where(rope_pair, odd * cosine + even * sine, odd)
                    value = tl.reshape(tl.join(rot_even, rot_odd), (512,)).to(x.dtype)
                else:
                    value = zeros
                tl.store(out_ptr + (token * heads_padded + head) * 512 + d, value)
    else:
        for offset in tl.static_range(heads_per_cta):
            head = head_base + offset
            if head < heads_to_write:
                tl.store(out_ptr + (token * heads_padded + head) * 512 + d, zeros)


register_triton_warmup(
    _rope_pad_query,
    variants=({"heads_per_cta": _QUERY_HEADS_PER_CTA_BUCKETS},),
)


@_register_rope("dsv41_rope_pad_query")
def rope_pad_query(values, positions, cache):
    n, h, _ = values.shape
    hp = 64 if h <= 64 else 128
    output = torch.empty((n, hp, 512), dtype=values.dtype, device=values.device)
    return _launch_query(values, positions, cache, output, hp)


def _launch_query(values, positions, cache, output, heads_to_write):
    n, h, _ = values.shape
    hp = output.shape[1]
    if n:
        enable_pdl = pdl_enabled()
        heads_per_cta = _query_heads_per_cta(n, heads_to_write)
        grid = (n, triton.cdiv(heads_to_write, heads_per_cta))
        kernel_launcher(_rope_pad_query, grid)(
            values,
            positions,
            cache,
            output,
            values.stride(0),
            values.stride(1),
            positions.stride(0),
            cache.stride(0),
            h,
            hp,
            heads_to_write,
            cache.shape[1],
            cache.shape[0],
            heads_per_cta=heads_per_cta,
            enable_pdl=enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            debug=True,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return output


@triton.jit(
    do_not_specialize=["NP"], do_not_specialize_on_alignment=["SWA_POS", "SLOTS"]
)
def _rope_pad_query_swa_insert(
    Q,
    Q_POS,
    Q_CS,
    Q_OUT,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    QP0: tl.constexpr,
    Q_CS0: tl.constexpr,
    H: tl.constexpr,
    HP: tl.constexpr,
    R: tl.constexpr,
    Q_MAX_POS: tl.constexpr,
    HEADS: tl.constexpr,
    X,
    W,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    SWA_POS,
    CS,
    CACHE,
    SLOTS,
    X0,
    X1: tl.constexpr,
    POS0: tl.constexpr,
    CS0: tl.constexpr,
    C0: tl.constexpr,
    S0: tl.constexpr,
    P: tl.constexpr,
    NP,
    MAX_POS: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    heads_per_cta: tl.constexpr,
):
    """Fused :func:`_rope_pad_query` and :func:`_swa_rope_insert` in one launch.

    Head blocks ``b < ceil(HEADS / heads_per_cta)`` run query RoPE padding and
    the final block along axis 1 runs SWA RoPE scatter without ``out``, each
    matching its separate kernel bit for bit.
    """
    token = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    head_blocks: tl.constexpr = (HEADS + heads_per_cta - 1) // heads_per_cta
    if block < head_blocks:
        _rope_pad_query_heads(
            token,
            block * heads_per_cta,
            Q,
            Q_POS,
            Q_CS,
            Q_OUT,
            Q0,
            Q1,
            QP0,
            Q_CS0,
            H,
            HP,
            HEADS,
            R,
            Q_MAX_POS,
            heads_per_cta,
        )
    else:
        _swa_rope_insert_row(
            token,
            X,
            W,
            EPS,
            HAS_NORM,
            SWA_POS,
            CS,
            CACHE,
            SLOTS,
            X,
            X0,
            X1,
            POS0,
            CS0,
            C0,
            S0,
            0,
            0,
            P,
            NP,
            MAX_POS,
            GROUP,
            VALUES,
            SCALE_BYTES,
            False,
            None,
        )


class _DecodeSwaRows(NamedTuple):
    """The cache view and row geometry that _decode_swa_rows checks."""

    # The cache viewed as [pages, page bytes].
    flat_cache: torch.Tensor
    # The rows in a page.
    page_size: int
    # The quantization group size.
    group: int
    # The value bytes in a row.
    value_bytes: int


def _decode_swa_rows(
    swa,
    positions,
    cos_sin_cache,
    cache,
    slots,
    cache_format,
    norm_weight,
    norm_eps,
    n,
):
    """Check that there is one SWA row per decode token.

    The rows are for the in-launch writes of _swa_rope_insert_row.

    Returns:
        A _DecodeSwaRows with the flat cache view, the rows in a page, the
        quantization group size and the value bytes in a row.
    """
    if cache_format not in _PAGED_FORMATS["swa"].values():
        raise ValueError(f"{cache_format!r} is not a SWA row format")
    dim, group, value_bytes, row_bytes, quantized = _layout(cache_format)
    _cache(cache, cache_format)
    _same_device(swa, (positions, cos_sin_cache, cache, slots, norm_weight))
    if norm_weight is not None and (
        norm_weight.shape != (512,) or not norm_weight.is_contiguous() or norm_eps <= 0
    ):
        raise ValueError(
            "SWA normalization requires contiguous [512] weights and positive epsilon"
        )
    if swa.dtype != torch.bfloat16 or swa.shape != (n, 512):
        raise ValueError("SWA values must be BF16 [tokens,512], a row a query token")
    _integers(positions, swa.shape[:1], "positions")
    _integers(slots, swa.shape[:1], "slots")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError("SWA RoPE table must be FP32 [positions,64]")
    if cache.stride(1) != row_bytes or cache.stride(2) != 1:
        raise ValueError("Fused SWA requires contiguous page bytes")
    page_size = 64
    flat = cache.as_strided(
        (cache.shape[0], page_size * row_bytes), (cache.stride(0), 1)
    )
    return _DecodeSwaRows(flat, page_size, group, value_bytes)


@_register_rope("dsv41_rope_pad_query_swa_scatter")
def rope_pad_query_swa_scatter(
    values,
    positions,
    cache,
    swa,
    swa_positions,
    swa_cos_sin_cache,
    swa_cache,
    slots,
    cache_format,
    norm_weight,
    norm_eps,
    heads_out,
):
    n, h, _ = values.shape
    hp = (64 if h <= 64 else 128) if heads_out is None else heads_out
    if hp < h:
        raise ValueError(f"heads_out {hp} is below the query's {h} heads")
    output = torch.empty((n, hp, 512), dtype=values.dtype, device=values.device)
    swa_rows = _decode_swa_rows(
        swa,
        swa_positions,
        swa_cos_sin_cache,
        swa_cache,
        slots,
        cache_format,
        norm_weight,
        norm_eps,
        n,
    )
    if n:
        heads_per_cta = _query_heads_per_cta(n, hp)
        grid = (n, triton.cdiv(hp, heads_per_cta) + 1)
        kernel_launcher(_rope_pad_query_swa_insert, grid)(
            values,
            positions,
            cache,
            output,
            values.stride(0),
            values.stride(1),
            positions.stride(0),
            cache.stride(0),
            h,
            hp,
            cache.shape[1],
            cache.shape[0],
            hp,
            swa,
            norm_weight,
            norm_eps,
            norm_weight is not None,
            swa_positions,
            swa_cos_sin_cache,
            swa_rows.flat_cache,
            slots,
            swa.stride(0),
            swa.stride(1),
            swa_positions.stride(0),
            swa_cos_sin_cache.stride(0),
            swa_rows.flat_cache.stride(0),
            slots.stride(0),
            swa_rows.page_size,
            swa_rows.flat_cache.shape[0],
            swa_cos_sin_cache.shape[0],
            swa_rows.group,
            swa_rows.value_bytes,
            _scale_bytes(cache_format),
            heads_per_cta=heads_per_cta,
            num_warps=4,
            enable_fp_fusion=False,
            debug=True,
        )
    return output


register_triton_warmup(
    _rope_pad_query_swa_insert,
    variants=({"heads_per_cta": _QUERY_HEADS_PER_CTA_BUCKETS},),
)


@triton.jit(
    do_not_specialize=["M", "SA", "NP"],
    do_not_specialize_on_alignment=["SWA_POS", "SLOTS"],
)
def _rmsnorm_fp8_group32_swa_insert(
    X,
    W,
    N,
    Q,
    S,
    M,
    X0,
    SA,
    K: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    LAYOUT: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    RETURN_NORMALIZED: tl.constexpr,
    SWA,
    SWA_W,
    SWA_EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    SWA_POS,
    CS,
    CACHE,
    SLOTS,
    SWA0,
    SWA1: tl.constexpr,
    POS0: tl.constexpr,
    CS0: tl.constexpr,
    C0: tl.constexpr,
    S0: tl.constexpr,
    P: tl.constexpr,
    NP,
    MAX_POS: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Run q-latent FP8 norm+quant and SWA scatter in one launch.

    Programs ``(r, 0)`` match ``_rmsnorm_fp8_group32_ue8m0`` and programs
    ``(t, 1)`` for ``t < M`` match ``_swa_rope_insert`` without ``out``, bit
    for bit.
    """
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 0:
        quantization_triton._rmsnorm_fp8_group32_ue8m0_row(
            row,
            X,
            W,
            N,
            Q,
            S,
            M,
            X0,
            SA,
            K,
            EPS,
            BLOCK,
            LAYOUT,
            PADDED_GROUPS,
            RETURN_NORMALIZED,
            None,
        )
    elif row < M:
        _swa_rope_insert_row(
            row,
            SWA,
            SWA_W,
            SWA_EPS,
            HAS_NORM,
            SWA_POS,
            CS,
            CACHE,
            SLOTS,
            SWA,
            SWA0,
            SWA1,
            POS0,
            CS0,
            C0,
            S0,
            0,
            0,
            P,
            NP,
            MAX_POS,
            GROUP,
            VALUES,
            SCALE_BYTES,
            False,
            None,
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


# Registered for gfx950+ and NVIDIA Blackwell (sm100+): on both architectures,
# decode attention rotates queries itself, so folding the SWA KV scatter into
# the q-latent RMSNorm+quantization launch removes one launch per layer.
@register_kernel(
    "attention",
    "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
    name="triton_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
    solution="triton",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia", "amd"}),
        vendor_min_arch_versions={
            "nvidia": ArchVersion(10, 0),
            "amd": ArchVersion(9, 5),
        },
    ),
    signatures=frozenset(
        {format_signature(values=dense_tensor_format(torch.bfloat16))}
    ),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_rmsnorm_quantize_fp8_group32_swa_scatter(
    values,
    weight,
    eps,
    scale_layout,
    return_normalized,
    swa,
    swa_positions,
    swa_cos_sin_cache,
    swa_cache,
    slots,
    cache_format,
    norm_weight,
    norm_eps,
):
    """Normalize and quantize the q latent, and write the decode SWA rows, in one launch.

    Programs (r, 0) run the row of triton_rmsnorm_fp8_group32_ue8m0 and
    programs (t, 1) the row of swa_rope_scatter's kernel (without out), each
    bit for bit. The SWA rows are normalized, rotated, quantized and written
    into swa_cache in place.

    Args:
        values, weight, eps, scale_layout, return_normalized: As the x,
            weight, eps, scale_layout and return_normalized of
            triton_rmsnorm_fp8_group32_ue8m0.
        swa, swa_positions, swa_cos_sin_cache, swa_cache, slots, cache_format,
        norm_weight, norm_eps: As the values, positions, cos_sin_cache, cache,
            slots, cache_format, norm_weight and norm_eps of swa_rope_scatter;
            one BF16 [512] SWA row for each row of values.

    Returns:
        A tuple (normalized, codes, scales), as triton_rmsnorm_fp8_group32_ue8m0
        returns it, where normalized is the BF16 normalized rows or None.
    """
    buffers = quantization_triton.rmsnorm_fp8_group32_buffers(
        values, weight, eps, scale_layout, return_normalized
    )
    m, k = values.shape
    swa_rows = _decode_swa_rows(
        swa,
        swa_positions,
        swa_cos_sin_cache,
        swa_cache,
        slots,
        cache_format,
        norm_weight,
        norm_eps,
        m,
    )
    if m:
        enable_pdl = pdl_enabled()
        kernel_launcher(_rmsnorm_fp8_group32_swa_insert, (buffers.rows, 2))(
            values,
            weight,
            buffers.normalized if buffers.normalized is not None else values,
            buffers.quantized,
            buffers.scales,
            m,
            values.stride(0),
            buffers.scale_stride,
            k,
            eps,
            triton.next_power_of_2(k),
            scale_layout,
            triton.next_power_of_2(triton.cdiv(k, 128) * 4),
            return_normalized,
            swa,
            norm_weight,
            norm_eps,
            norm_weight is not None,
            swa_positions,
            swa_cos_sin_cache,
            swa_rows.flat_cache,
            slots,
            swa.stride(0),
            swa.stride(1),
            swa_positions.stride(0),
            swa_cos_sin_cache.stride(0),
            swa_rows.flat_cache.stride(0),
            slots.stride(0),
            swa_rows.page_size,
            swa_rows.flat_cache.shape[0],
            swa_cos_sin_cache.shape[0],
            swa_rows.group,
            swa_rows.value_bytes,
            _scale_bytes(cache_format),
            enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            debug=True,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return buffers.normalized, buffers.quantized, buffers.scales


register_triton_warmup(
    _rmsnorm_fp8_group32_swa_insert,
    variants=({"RETURN_NORMALIZED": (False, True)},),
)


@triton.jit
def _ue8m0_inverse(exponent):
    # Scales are powers of two, so multiplying by the exact reciprocal rounds
    # exactly like dividing.
    return tl.div_rn(1.0, (exponent << 23).to(tl.float32, bitcast=True))


# Adapted from vLLM's fused_inv_rope_fp8_quant (Apache-2.0), TMA-aligned path only.
@triton.jit(do_not_specialize=["T", "OG", "SG", "SK"])
def _rope_quantize_fp8_grouped(
    X,
    POS,
    CS,
    OUT,
    S,
    T,
    X0,
    X1,
    P0,
    CS0,
    OG,
    OT,
    SG,
    SK,
    HPG: tl.constexpr,
    HB: tl.constexpr,
    R: tl.constexpr,
    MAX_POS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    # One program quantizes one token's group of HPG heads, as [head, 32-channel
    # block, channel] tiles: 512 - R NoPE channels, then R interleaved RoPE ones.
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    head = tl.arange(0, HB)[:, None, None]
    live = head < HPG
    block = tl.arange(0, 16)[None, :, None]
    # S is the int32 scale storage as bytes: each int32 word packs the UE8M0
    # exponents of four 32-channel blocks, byte j (little endian) for block
    # 4w+j, so every block's exponent is stored as one byte.
    scale_row = S + 4 * (group * SG + token)
    head2 = tl.arange(0, HB)[:, None]
    block2 = tl.arange(0, 16)[None, :]
    scale_ptr = scale_row + 4 * (head2 * 4 + block2 // 4).to(tl.int64) * SK + block2 % 4
    # Rows past T only pad the TMA-aligned scale storage; they must read as 0.
    if token >= T:
        tl.store(scale_ptr, tl.zeros((HB, 16), dtype=tl.uint8), head2 < HPG)
        return
    position = tl.maximum(tl.load(POS + token * P0).to(tl.int64), 0)
    valid_position = position < MAX_POS
    tl.device_assert(valid_position, "RoPE position is outside the cosine/sine table")
    x_ptr = X + token * X0 + group * HPG * X1 + head * X1
    out_ptr = OUT + group * OG + token * OT + head * 512

    nope_blocks: tl.constexpr = (512 - R) // 32
    nope = live & (block < nope_blocks)
    offset = block * 32 + tl.arange(0, 32)[None, None, :]
    values = tl.load(x_ptr + offset, nope, 0.0).to(tl.float32)
    # As _fp8_group32_ue8m0_quantize_swizzled: amax floored at 1e-4, over 448.
    amax = tl.maximum(tl.max(tl.abs(values), 2), 1.0e-4)
    exponent = _ue8m0_exponent(amax * (1.0 / 448.0))
    codes = values * _ue8m0_inverse(exponent)[:, :, None]
    tl.store(out_ptr + offset, codes.to(tl.float8e4nv), nope)
    tl.store(scale_ptr, exponent.to(tl.uint8), (head2 < HPG) & (block2 < nope_blocks))

    # RoPE blocks, as (even, odd) channel pairs: pair = 16 * tail block + lane.
    tail = tl.arange(0, R // 32)[None, :, None]
    pair = tail * 16 + tl.arange(0, 16)[None, None, :]
    offset = 512 - R + 2 * pair
    even = tl.load(x_ptr + offset, live, 0.0)
    odd = tl.load(x_ptr + offset + 1, live, 0.0)
    cosine = tl.load(CS + position * CS0 + pair, valid_position, 1.0)
    sine = tl.load(CS + position * CS0 + R // 2 + pair, valid_position, 0.0)
    # Round to BF16 first, as the unfused path stores RoPE output before quantizing.
    even_out = _rotate_interleaved(even, odd, cosine, sine, False).to(even.dtype)
    odd_out = _rotate_interleaved(odd, even, cosine, sine, True).to(odd.dtype)
    even_out = even_out.to(tl.float32)
    odd_out = odd_out.to(tl.float32)
    tail_amax = tl.maximum(tl.max(tl.abs(even_out), 2), tl.max(tl.abs(odd_out), 2))
    tail_exponent = _ue8m0_exponent(tl.maximum(tail_amax, 1.0e-4) * (1.0 / 448.0))
    inverse = _ue8m0_inverse(tail_exponent)[:, :, None]
    tl.store(out_ptr + offset, (even_out * inverse).to(tl.float8e4nv), live)
    tl.store(out_ptr + offset + 1, (odd_out * inverse).to(tl.float8e4nv), live)

    block2 = nope_blocks + tl.arange(0, R // 32)[None, :]
    tail_scale_ptr = (
        scale_row + 4 * (head2 * 4 + block2 // 4).to(tl.int64) * SK + block2 % 4
    )
    tl.store(tail_scale_ptr, tail_exponent.to(tl.uint8), head2 < HPG)


@register_kernel(
    "attention",
    "dsv41_rope_quantize_fp8_grouped",
    name="triton_dsv41_rope_quantize_fp8_grouped",
    solution="triton",
    # The packed scales use DeepGEMM's SM100 MN-major UE8M0 layout.
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0), vendors=frozenset({"nvidia"})
    ),
    signatures=_QUERY_SIGNATURES,
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_rope_quantize_fp8_grouped(values, positions, cos_sin_cache, groups):
    """Rotate each head's interleaved RoPE tail, then quantize heads in groups.

    Args:
        values: BF16 [T,H,512] with unit channel stride; token and head strides
            may be arbitrary. H must be divisible by groups.
        positions: Int32/int64 [T]; negative positions use table row 0, and
            positions past the table assert on device.
        cos_sin_cache: FP32 [max_positions,64], cosine then sine halves. The
            rotation formula is rope_inplace's; pass the inverse table to undo
            RoPE.
        groups: Number of output head groups; each holds D = H/groups*512.

    Returns:
        (codes, scales). codes is FP8 E4M3 [T,groups,D], a transposed view of
        contiguous [groups,T,D] storage. scales is int32 [T,groups,D/128] with
        strides (1, D/128*aligned_T, aligned_T), aligned_T = ceil(T/4)*4; each
        element packs the UE8M0 exponents of four consecutive 32-channel groups,
        byte j for group 4w+j. Storage rows [T, aligned_T) are zero.
    """
    if values.dtype != torch.bfloat16 or values.ndim != 3:
        raise ValueError("values must be BF16 [tokens,heads,512]")
    if values.shape[2] != 512 or values.stride(2) != 1:
        raise ValueError("values must have 512 channels with unit channel stride")
    tokens, heads, _ = values.shape
    if groups <= 0 or heads % groups != 0:
        raise ValueError(f"heads {heads} must be divisible by groups {groups}")
    if positions.dtype not in (torch.int32, torch.int64) or positions.shape != (
        tokens,
    ):
        raise ValueError(f"positions must be int32/int64 [{tokens}]")
    if (
        cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != 64
        or cos_sin_cache.stride(1) != 1
    ):
        raise ValueError("cos_sin_cache must be FP32 [max_positions,64], unit stride")
    if positions.device != values.device or cos_sin_cache.device != values.device:
        raise ValueError("values, positions and cos_sin_cache must share a device")
    heads_per_group = heads // groups
    dim = heads_per_group * 512
    words = dim // 128
    aligned_tokens = triton.cdiv(tokens, 4) * 4
    codes = torch.empty(
        (groups, tokens, dim), dtype=torch.float8_e4m3fn, device=values.device
    )
    storage = torch.empty(
        groups * words * aligned_tokens, dtype=torch.int32, device=values.device
    )
    scales = storage.as_strided(
        (tokens, groups, words), (1, words * aligned_tokens, aligned_tokens)
    )
    if tokens:
        enable_pdl = pdl_enabled()
        _rope_quantize_fp8_grouped[(aligned_tokens, groups)](
            values,
            positions,
            cos_sin_cache,
            codes,
            storage.view(torch.uint8),
            tokens,
            values.stride(0),
            values.stride(1),
            positions.stride(0),
            cos_sin_cache.stride(0),
            codes.stride(0),
            codes.stride(1),
            words * aligned_tokens,
            aligned_tokens,
            heads_per_group,
            triton.next_power_of_2(heads_per_group),
            cos_sin_cache.shape[1],
            cos_sin_cache.shape[0],
            enable_pdl,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
            debug=True,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return codes.transpose(0, 1), scales


@triton.jit
def _dspark_quantize_roundtrip(x):
    # All-channel 1x32 E4M3/E8M0 round trip, the reference SWA row codec.
    values = tl.reshape(x, (16, 32))
    amax = tl.maximum(tl.max(tl.abs(values), 1), 1.0e-4)
    exponent = _ue8m0_exponent(amax * (1.0 / 448.0))
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    if _ASCEND_DSPARK:
        quantized = tl.div_rn(values, scale[:, None]).to(tl.float8e4nv)
        # Decode the stored E4M3 bits so the compiler preserves FP8 rounding.
        bits = quantized.to(tl.uint8, bitcast=True)
        magnitude = _decode_positive_e4m3(bits & 127)
        decoded = tl.where((bits & 128) != 0, -magnitude, magnitude)
    else:
        quantized = (values * _ue8m0_inverse(exponent)[:, None]).to(tl.float8e4nv)
        decoded = quantized.to(tl.float32)
    return tl.reshape(decoded * scale[:, None], (512,)).to(tl.bfloat16)


@triton.jit
def _dspark_stage_row(
    x_row_ptr,
    w_ptr,
    cosine,
    sine,
    rope_mask,
    eps: tl.constexpr,
    has_norm: tl.constexpr,
    has_rope: tl.constexpr,
):
    d = tl.arange(0, 512)
    x = tl.load(x_row_ptr + d).to(tl.float32)
    if has_norm:
        weight = tl.load(w_ptr + d).to(tl.float32)
        # The reference rounds the normalized row to BF16 before rotating it.
        x = reference_rmsnorm_row(x, weight, eps, 512).to(tl.bfloat16).to(tl.float32)
    if has_rope:
        if _ASCEND_DSPARK:
            partner = tl.gather(x, d ^ 1, axis=0)
            rotated = _rotate_interleaved(x, partner, cosine, sine, (d & 1) != 0)
            x = tl.where(rope_mask, rotated.to(tl.bfloat16), x.to(tl.bfloat16)).to(
                tl.float32
            )
        else:
            x = (
                _apply_rope_pairs(x, cosine, sine, rope_mask)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
    return _dspark_quantize_roundtrip(x)


@triton.jit
def _dspark_row_value(
    X,
    W,
    POS,
    CS,
    token,
    X0,
    POS0,
    CS0,
    MAX_POS: tl.constexpr,
    R: tl.constexpr,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    d = tl.arange(0, 512)
    if HAS_ROPE:
        position = tl.maximum(tl.load(POS + token * POS0).to(tl.int64), 0)
        valid = position < MAX_POS
        tl.device_assert(valid, "DSpark RoPE position is outside the cosine/sine table")
        if _ASCEND_DSPARK:
            rope_mask = d >= 512 - R
            pair = (d - (512 - R)) // 2
            cosine = tl.load(CS + position * CS0 + pair, rope_mask & valid, 1.0)
            sine = tl.load(CS + position * CS0 + R // 2 + pair, rope_mask & valid, 0.0)
        else:
            cosine, sine, rope_mask = _load_rope_pairs(CS, position, CS0, R, valid)
    else:
        cosine = 0.0
        sine = 0.0
        rope_mask = False
    return _dspark_stage_row(
        X + token * X0,
        W,
        cosine,
        sine,
        rope_mask,
        EPS,
        HAS_NORM,
        HAS_ROPE,
    )


@triton.jit(
    do_not_specialize=["X0", "POS0", "CS0", "S0", "W0", "W1", "O0", "PAGES"],
)
def _dspark_rows_kernel(
    X,
    W,
    POS,
    CS,
    SLOTS,
    WINDOW,
    OUT,
    X0,
    POS0,
    CS0,
    S0,
    W0,
    W1,
    O0,
    PAGES,
    P: tl.constexpr,
    MAX_POS: tl.constexpr,
    R: tl.constexpr,
    EPS: tl.constexpr,
    HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_OUT: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, 512)
    restored = _dspark_row_value(
        X,
        W,
        POS,
        CS,
        token,
        X0,
        POS0,
        CS0,
        MAX_POS,
        R,
        EPS,
        HAS_NORM,
        HAS_ROPE,
    )
    if HAS_OUT:
        tl.store(OUT + token * O0 + d, restored)
    if HAS_WINDOW:
        slot = tl.load(SLOTS + token * S0).to(tl.int64)
        live = (slot >= 0) & (slot // P < PAGES)
        page = tl.maximum(slot, 0) // P
        row = tl.maximum(slot, 0) % P
        tl.store(WINDOW + page * W0 + row * W1 + d, restored, live)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_dspark_rows",
    name="triton_dsv41_dspark_rows",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_rows(
    values, norm_weight, norm_eps, positions, cos_sin_cache, window, slots, out
):
    if values.ndim != 2 or values.shape[1] != 512 or values.stride(1) != 1:
        raise ValueError(
            "DSpark rows must be BF16 [tokens,512] with unit column stride"
        )
    tokens = values.shape[0]
    has_norm = norm_weight is not None
    if has_norm != (norm_eps is not None):
        raise ValueError("DSpark kv_norm weight and epsilon come together")
    if has_norm and (norm_weight.shape != (512,) or not norm_weight.is_contiguous()):
        raise ValueError("DSpark kv_norm weight must be a contiguous [512] vector")
    has_rope = cos_sin_cache is not None
    if has_rope:
        if positions is None:
            raise ValueError("DSpark RoPE needs the rows' positions")
        _integers(positions, (tokens,), "positions")
        if (
            cos_sin_cache.ndim != 2
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.shape[1] % 2
            or not 2 <= cos_sin_cache.shape[1] <= 512
            or cos_sin_cache.stride(1) != 1
        ):
            raise ValueError(
                "DSpark RoPE table must be FP32 [positions,even rotary_dim]"
            )
    elif positions is not None:
        raise ValueError("DSpark rows without a RoPE table take no positions")
    has_window = window is not None
    if has_window:
        if slots is None:
            raise ValueError("DSpark window writes need the rows' slots")
        _integers(slots, (tokens,), "slots")
        if (
            window.ndim != 3
            or window.dtype != torch.bfloat16
            or window.shape[2] != 512
            or window.stride(2) != 1
        ):
            raise ValueError("DSpark window must be a BF16 [pages,rows,512] field")
    elif slots is not None:
        raise ValueError("DSpark rows without a window take no slots")
    if out is not None:
        _output(out, (tokens, 512), torch.bfloat16, values.device)
    if not (has_window or out is not None):
        raise ValueError("DSpark rows need a window and/or an out destination")
    _same_device(values, (norm_weight, positions, cos_sin_cache, window, slots, out))
    if tokens == 0:
        return
    if (
        values.device.type == "npu"
        and current_platform().is_ascend_950
        and has_optional_package("tilelang")
        and has_optional_package("tile_kernels")
        and (not has_rope or cos_sin_cache.shape[1] == 64)
        and (not has_window or window.stride(1) == 512)
        and (out is None or out.stride(1) == 1)
    ):
        from tokenspeed_kernel_npu.ops.fp8_projection import (
            ascend_dsv41_dspark_rows_kernel,
        )

        pos_arg = (
            positions
            if has_rope
            else torch.empty((tokens,), dtype=torch.int64, device=values.device)
        )
        slot_arg = (
            slots
            if has_window
            else torch.empty((tokens,), dtype=torch.int64, device=values.device)
        )
        w_arg = (
            norm_weight
            if has_norm
            else torch.empty((512,), dtype=torch.bfloat16, device=values.device)
        )
        cs_arg = (
            cos_sin_cache
            if has_rope
            else torch.empty((1, 64), dtype=torch.float32, device=values.device)
        )
        win_arg = (
            window
            if has_window
            else torch.empty((1, 1, 512), dtype=torch.bfloat16, device=values.device)
        )
        out_arg = out if out is not None else values
        kernel = ascend_dsv41_dspark_rows_kernel(
            has_norm,
            has_rope,
            has_window,
            out is not None,
            float(norm_eps) if has_norm else 0.0,
            "int64" if pos_arg.dtype == torch.int64 else "int32",
            "int64" if slot_arg.dtype == torch.int64 else "int32",
        )
        kernel(values, w_arg, pos_arg, cs_arg, slot_arg, win_arg, out_arg)
        return
    enable_pdl = pdl_enabled()
    _dspark_rows_kernel[(tokens,)](
        values,
        norm_weight if has_norm else values,
        positions if has_rope else values,
        cos_sin_cache if has_rope else values,
        slots if has_window else values,
        window if has_window else values,
        out if out is not None else values,
        values.stride(0),
        positions.stride(0) if has_rope else 0,
        cos_sin_cache.stride(0) if has_rope else 0,
        slots.stride(0) if has_window else 0,
        window.stride(0) if has_window else 0,
        window.stride(1) if has_window else 0,
        out.stride(0) if out is not None else 0,
        window.shape[0] if has_window else 0,
        window.shape[1] if has_window else 1,
        cos_sin_cache.shape[0] if has_rope else 1,
        cos_sin_cache.shape[1] if has_rope else 2,
        float(norm_eps) if has_norm else 0.0,
        has_norm,
        has_rope,
        has_window,
        out is not None,
        enable_pdl=enable_pdl,
        num_warps=4,
        enable_fp_fusion=False,
        debug=True,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(
    do_not_specialize=[
        "x_stride",
        "pos_stride",
        "cs_stride",
        "slot_stride",
        "win_stride0",
        "win_stride1",
        "pages",
    ],
    do_not_specialize_on_alignment=[
        "x_ptr",
        "w0_ptr",
        "w1_ptr",
        "w2_ptr",
        "w3_ptr",
        "pos_ptr",
        "cs_ptr",
        "slot_ptr",
        "win0_ptr",
        "win1_ptr",
        "win2_ptr",
        "win3_ptr",
    ],
)
def _dspark_rows_multi_kernel(
    x_ptr,
    w0_ptr,
    w1_ptr,
    w2_ptr,
    w3_ptr,
    pos_ptr,
    cs_ptr,
    slot_ptr,
    win0_ptr,
    win1_ptr,
    win2_ptr,
    win3_ptr,
    x_stride,
    pos_stride,
    cs_stride,
    slot_stride,
    win_stride0,
    win_stride1,
    pages,
    page_rows: tl.constexpr,
    max_pos: tl.constexpr,
    rotary_dim: tl.constexpr,
    eps: tl.constexpr,
    num_stages: tl.constexpr,
    has_norm: tl.constexpr,
    has_rope: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, 512)
    slot = tl.load(slot_ptr + token * slot_stride).to(tl.int64)
    live = (slot >= 0) & (slot // page_rows < pages)
    clamped_slot = tl.maximum(slot, 0)
    dst_offset = (clamped_slot // page_rows) * win_stride0 + (
        clamped_slot % page_rows
    ) * win_stride1
    if has_rope:
        position = tl.maximum(tl.load(pos_ptr + token * pos_stride).to(tl.int64), 0)
        valid_pos = position < max_pos
        tl.device_assert(
            valid_pos, "DSpark RoPE position is outside the cosine/sine table"
        )
        if _ASCEND_DSPARK:
            rope_mask = d >= 512 - rotary_dim
            pair = (d - (512 - rotary_dim)) // 2
            cs_base = cs_ptr + position * cs_stride
            cosine = tl.load(cs_base + pair, rope_mask & valid_pos, 1.0)
            sine = tl.load(cs_base + rotary_dim // 2 + pair, rope_mask & valid_pos, 0.0)
        else:
            cosine, sine, rope_mask = _load_rope_pairs(
                cs_ptr, position, cs_stride, rotary_dim, valid_pos
            )
    else:
        cosine = 0.0
        sine = 0.0
        rope_mask = False

    x_base = x_ptr + token * x_stride
    restored0 = _dspark_stage_row(
        x_base, w0_ptr, cosine, sine, rope_mask, eps, has_norm, has_rope
    )
    tl.store(win0_ptr + dst_offset + d, restored0, live)
    if num_stages >= 2:
        restored1 = _dspark_stage_row(
            x_base + 512, w1_ptr, cosine, sine, rope_mask, eps, has_norm, has_rope
        )
        tl.store(win1_ptr + dst_offset + d, restored1, live)
    if num_stages >= 3:
        restored2 = _dspark_stage_row(
            x_base + 1024, w2_ptr, cosine, sine, rope_mask, eps, has_norm, has_rope
        )
        tl.store(win2_ptr + dst_offset + d, restored2, live)
    if num_stages >= 4:
        restored3 = _dspark_stage_row(
            x_base + 1536, w3_ptr, cosine, sine, rope_mask, eps, has_norm, has_rope
        )
        tl.store(win3_ptr + dst_offset + d, restored3, live)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_dspark_rows_multi",
    name="triton_dsv41_dspark_rows_multi",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_rows_multi(
    values, norm_weights, norm_eps, positions, cos_sin_cache, windows, slots
):
    """Write multiple DSpark stage windows in a fused multi-stage launch.

    Args:
        values: BF16 ``[tokens, stages * 512]`` projected rows with unit
            column stride.
        norm_weights: Optional sequence of ``stages`` contiguous ``[512]``
            RMSNorm weights sharing dtype and device, paired with ``norm_eps``.
        norm_eps: Optional RMSNorm epsilon, supplied iff ``norm_weights`` is.
        positions: Optional integer ``[tokens]`` positions, supplied iff
            ``cos_sin_cache`` is.
        cos_sin_cache: Optional FP32 ``[max_positions, even rotary_dim]`` RoPE
            table shared by all stages.
        windows: Non-empty sequence of ``stages`` BF16 ``[pages, rows, 512]``
            window fields sharing shape, ``stride(0)``, ``stride(1)``, and
            unit channel stride.
        slots: Integer ``[tokens]`` physical SWA slots.

    Returns:
        None; updates each stage window in place.
    """
    windows = tuple(windows)
    num_stages = len(windows)
    if num_stages < 1:
        raise ValueError("DSpark multi-stage rows require at least one stage window")
    if values.ndim != 2 or values.shape[1] != num_stages * 512 or values.stride(1) != 1:
        raise ValueError(
            f"DSpark multi-stage rows must be BF16 [tokens,{num_stages * 512}] "
            "with unit column stride"
        )
    tokens = values.shape[0]
    has_norm = norm_weights is not None
    if has_norm != (norm_eps is not None):
        raise ValueError("DSpark kv_norm weights and epsilon come together")
    weights: tuple[torch.Tensor, ...] = ()
    if has_norm:
        weights = tuple(norm_weights)
        if len(weights) != num_stages:
            raise ValueError(
                "DSpark kv_norm weight count must match the number of stages"
            )
        weight_dtype = weights[0].dtype
        for weight in weights:
            if (
                weight.shape != (512,)
                or not weight.is_contiguous()
                or weight.dtype != weight_dtype
            ):
                raise ValueError(
                    "DSpark kv_norm weights must be contiguous [512] vectors "
                    "sharing a dtype"
                )
    has_rope = cos_sin_cache is not None
    if has_rope:
        if positions is None:
            raise ValueError("DSpark RoPE needs the rows' positions")
        _integers(positions, (tokens,), "positions")
        if (
            cos_sin_cache.ndim != 2
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.shape[1] % 2
            or not 2 <= cos_sin_cache.shape[1] <= 512
            or cos_sin_cache.stride(1) != 1
        ):
            raise ValueError(
                "DSpark RoPE table must be FP32 [positions,even rotary_dim]"
            )
    elif positions is not None:
        raise ValueError("DSpark rows without a RoPE table take no positions")
    if slots is None:
        raise ValueError("DSpark window writes need the rows' slots")
    _integers(slots, (tokens,), "slots")
    ref_win = windows[0]
    for window in windows:
        if (
            window.ndim != 3
            or window.dtype != torch.bfloat16
            or window.shape[2] != 512
            or window.stride(2) != 1
        ):
            raise ValueError("DSpark window must be a BF16 [pages,rows,512] field")
        if (
            window.shape != ref_win.shape
            or window.stride(0) != ref_win.stride(0)
            or window.stride(1) != ref_win.stride(1)
        ):
            raise ValueError(
                "DSpark multi-stage windows must share shape and page/row strides"
            )
    _same_device(
        values,
        (*weights, positions, cos_sin_cache, *windows, slots),
    )
    if tokens == 0:
        return
    if (
        values.device.type == "npu"
        and current_platform().is_ascend_950
        and has_optional_package("tilelang")
        and has_optional_package("tile_kernels")
        and (not has_rope or cos_sin_cache.shape[1] == 64)
        and ref_win.stride(1) == 512
    ):
        for stage, window in enumerate(windows):
            triton_dsv41_dspark_rows(
                values[:, stage * 512 : (stage + 1) * 512],
                weights[stage] if has_norm else None,
                norm_eps,
                positions,
                cos_sin_cache,
                window,
                slots,
                None,
            )
        return
    enable_pdl = pdl_enabled()
    pos_arg = positions if has_rope else values
    cs_arg = cos_sin_cache if has_rope else values
    pos_stride = positions.stride(0) if has_rope else 0
    cs_stride = cos_sin_cache.stride(0) if has_rope else 0
    max_pos = cos_sin_cache.shape[0] if has_rope else 1
    rotary_dim = cos_sin_cache.shape[1] if has_rope else 2
    eps_val = float(norm_eps) if has_norm else 0.0
    for offset in range(0, num_stages, 4):
        chunk = min(4, num_stages - offset)
        chunk_vals = values[:, offset * 512 : (offset + chunk) * 512]
        chunk_wins = windows[offset : offset + chunk]
        win0 = chunk_wins[0]
        win1 = chunk_wins[1] if chunk >= 2 else win0
        win2 = chunk_wins[2] if chunk >= 3 else win0
        win3 = chunk_wins[3] if chunk >= 4 else win0
        if has_norm:
            chunk_weights = weights[offset : offset + chunk]
            w0 = chunk_weights[0]
            w1 = chunk_weights[1] if chunk >= 2 else w0
            w2 = chunk_weights[2] if chunk >= 3 else w0
            w3 = chunk_weights[3] if chunk >= 4 else w0
        else:
            w0 = w1 = w2 = w3 = chunk_vals
        _dspark_rows_multi_kernel[(tokens,)](
            chunk_vals,
            w0,
            w1,
            w2,
            w3,
            pos_arg,
            cs_arg,
            slots,
            win0,
            win1,
            win2,
            win3,
            chunk_vals.stride(0),
            pos_stride,
            cs_stride,
            slots.stride(0),
            ref_win.stride(0),
            ref_win.stride(1),
            ref_win.shape[0],
            ref_win.shape[1],
            max_pos,
            rotary_dim,
            eps_val,
            chunk,
            has_norm,
            has_rope,
            enable_pdl=enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            debug=True,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


@triton.jit(
    do_not_specialize=[
        "w0",
        "w1",
        "p0",
        "p1",
        "r0",
        "r1",
        "o0",
        "history",
        "history_tiles",
        "pages",
        "page_rows",
    ],
    do_not_specialize_on_alignment=["page_ptr", "row_ptr"],
)
def _dspark_workspace_kernel(
    window_ptr,
    page_ptr,
    row_ptr,
    out_ptr,
    w0,
    w1,
    p0,
    p1,
    r0,
    r1,
    o0,
    history,
    history_tiles,
    pages,
    page_rows,
    col_tile: tl.constexpr,
    vec_u64: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Copy DSpark history rows into the workspace with low register pressure.

    Splitting the pure-history copy from the current-block norm/RoPE kernel
    keeps register usage compact and lets the 16-byte-aligned uint64 path issue
    128-bit vector loads and stores across history columns.
    """
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0).to(tl.int64)
    tiles_64 = history_tiles.to(tl.int64)
    request = pid // tiles_64
    col_base = (pid - request * tiles_64) * col_tile
    p0_64 = p0.to(tl.int64)
    p1_64 = p1.to(tl.int64)
    r0_64 = r0.to(tl.int64)
    r1_64 = r1.to(tl.int64)
    w0_64 = w0.to(tl.int64)
    w1_64 = w1.to(tl.int64)
    o0_64 = o0.to(tl.int64)
    c = col_base + tl.arange(0, col_tile).to(tl.int64)
    in_bounds = c < history
    page_row = page_ptr + request * p0_64
    row_row = row_ptr + request * r0_64
    page_ids = tl.load(page_row + c * p1_64, in_bounds, 0).to(tl.int64)
    row_ids = tl.load(row_row + c * r1_64, in_bounds, 0).to(tl.int64)
    valid = (~in_bounds) | (
        (page_ids >= 0) & (page_ids < pages) & (row_ids >= 0) & (row_ids < page_rows)
    )
    tl.device_assert(valid, "DSpark workspace history address is outside its field")
    live = (
        in_bounds
        & (page_ids >= 0)
        & (page_ids < pages)
        & (row_ids >= 0)
        & (row_ids < page_rows)
    )
    if vec_u64:
        d64 = tl.arange(0, 128)
        win_u64 = tl.cast(window_ptr, tl.pointer_type(tl.uint64))
        out_u64 = tl.cast(out_ptr, tl.pointer_type(tl.uint64))
        w0_u64 = tl.multiple_of(w0 // 4, 2).to(tl.int64)
        w1_u64 = tl.multiple_of(w1 // 4, 2).to(tl.int64)
        o0_u64 = tl.multiple_of(o0 // 4, 2).to(tl.int64)
        vals = tl.load(
            win_u64
            + page_ids[:, None] * w0_u64
            + row_ids[:, None] * w1_u64
            + d64[None, :],
            mask=live[:, None],
            other=0,
        )
        tl.store(
            out_u64 + request * o0_u64 + c[:, None] * 128 + d64[None, :],
            vals,
            mask=in_bounds[:, None],
        )
    else:
        d = tl.arange(0, 512)
        out_row = out_ptr + request * o0_64
        for i in range(col_tile):
            column = col_base + i
            if column < history:
                page = tl.load(page_row + column * p1_64).to(tl.int64)
                row = tl.load(row_row + column * r1_64).to(tl.int64)
                ok = (page >= 0) & (page < pages) & (row >= 0) & (row < page_rows)
                value = tl.load(window_ptr + page * w0_64 + row * w1_64 + d, ok, 0)
                tl.store(out_row + column * 512 + d, value)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "x0",
        "pos0",
        "cs0",
        "o0",
        "history",
        "block",
    ],
    do_not_specialize_on_alignment=["x_ptr", "pos_ptr"],
)
def _dspark_workspace_current_kernel(
    x_ptr,
    norm_ptr,
    pos_ptr,
    cs_ptr,
    out_ptr,
    x0,
    pos0,
    cs0,
    o0,
    history,
    block,
    max_pos: tl.constexpr,
    rotary: tl.constexpr,
    eps: tl.constexpr,
    has_norm: tl.constexpr,
    has_rope: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Encode current DSpark block tokens into the workspace suffix."""
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)
    block_64 = block.to(tl.int64)
    request = token // block_64
    offset = token - request * block_64
    value = _dspark_row_value(
        x_ptr,
        norm_ptr,
        pos_ptr,
        cs_ptr,
        token,
        x0,
        pos0,
        cs0,
        max_pos,
        rotary,
        eps,
        has_norm,
        has_rope,
    )
    d = tl.arange(0, 512)
    tl.store(
        out_ptr + request * o0.to(tl.int64) + (history.to(tl.int64) + offset) * 512 + d,
        value,
    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def _can_use_ascend_dspark_tilelang_gather(window, page, row) -> bool:
    return (
        window.device.type == "npu"
        and current_platform().is_ascend_950
        and has_optional_package("tilelang")
        and has_optional_package("tile_kernels")
        and window.stride(1) == 512
        and page.stride(1) == 1
        and row.stride(1) == 1
        and page.dtype == row.dtype
        and page.dtype in (torch.int32, torch.int64)
    )


def _validate_dspark_workspace_history_inputs(window, page, row):
    """Validate history inputs and return ``(batch, history)``."""
    if page.ndim != 2:
        raise ValueError("DSpark workspace pages must be [batch,history_width]")
    batch, history = page.shape
    _integers(page, (batch, history), "page")
    _integers(row, (batch, history), "row")
    if (
        window.ndim != 3
        or window.dtype != torch.bfloat16
        or window.shape[2] != 512
        or window.stride(2) != 1
    ):
        raise ValueError(
            "DSpark workspace history must be BF16 [pages,page_rows,512] with unit column stride"
        )
    _same_device(window, (page, row))
    return batch, history


def _validate_dspark_workspace_current_inputs(
    values, norm_weight, norm_eps, positions, cos_sin_cache, batch, block_size
):
    """Validate current-block inputs and return whether RoPE is active."""
    if values.ndim != 2 or values.shape[1] != 512 or values.stride(1) != 1:
        raise ValueError(
            "DSpark workspace values must be BF16 [tokens,512] with unit column stride"
        )
    if block_size < 1 or values.shape[0] != batch * block_size:
        raise ValueError("DSpark workspace values must cover batch * block_size rows")
    if norm_weight is not None:
        if (
            norm_weight.shape != (512,)
            or norm_weight.dtype != torch.bfloat16
            or norm_weight.stride(0) != 1
        ):
            raise ValueError(
                "DSpark workspace norm weight must be contiguous BF16 [512]"
            )
        if norm_eps is None:
            raise ValueError("DSpark workspace normalization requires epsilon")
    elif norm_eps is not None:
        raise ValueError("DSpark workspace epsilon requires a norm weight")
    has_rope = cos_sin_cache is not None
    if has_rope:
        if positions is None:
            raise ValueError("DSpark workspace RoPE needs positions")
        _integers(positions, (values.shape[0],), "positions")
        if (
            cos_sin_cache.ndim != 2
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.shape[1] % 2
            or not 2 <= cos_sin_cache.shape[1] <= 512
            or cos_sin_cache.stride(1) != 1
        ):
            raise ValueError(
                "DSpark workspace RoPE table must be FP32 [positions,even rotary_dim]"
            )
    elif positions is not None:
        raise ValueError("DSpark workspace without a RoPE table takes no positions")
    _same_device(values, (norm_weight, positions, cos_sin_cache))
    return has_rope


def _validate_dspark_workspace_out(
    out: torch.Tensor, batch: int, min_cols: int, device: torch.device
) -> None:
    """Validate a caller-owned ``[batch, >= min_cols, 512]`` BF16 workspace."""
    if (
        out.ndim != 3
        or out.dtype != torch.bfloat16
        or out.device != device
        or out.shape[0] != batch
        or out.shape[1] < min_cols
        or out.shape[2] != 512
        or out.stride(1) != 512
        or out.stride(2) != 1
        or (batch > 1 and out.stride(0) < out.shape[1] * 512)
    ):
        raise ValueError(
            "DSpark workspace out must be BF16 [batch, >= cols, 512] with "
            "contiguous rows on the input device"
        )


def _launch_dspark_workspace_history(
    window: torch.Tensor,
    page: torch.Tensor,
    row: torch.Tensor,
    out: torch.Tensor,
    *,
    batch: int,
    history: int,
    enable_pdl: bool,
) -> None:
    """Launch ``_dspark_workspace_kernel`` to copy history rows into ``out``.

    Writes columns ``out[:, :history, :]`` in place without touching the
    trailing current-block columns.

    Args:
        window: BF16 ``[pages, page_rows, 512]`` history field.
        page: Integer ``[batch, history]`` page addresses.
        row: Integer ``[batch, history]`` page-row offsets.
        out: BF16 ``[batch, >= history, 512]`` destination written in place.
        batch: Number of requests.
        history: Number of history columns per request.
        enable_pdl: Whether to launch with Programmatic Dependent Launch.
    """
    if batch == 0 or history == 0:
        return
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    vec_u64 = (
        window.data_ptr() % 16 == 0
        and window.stride(0) % 8 == 0
        and window.stride(1) % 8 == 0
        and out.data_ptr() % 16 == 0
        and out.stride(0) % 8 == 0
    )
    col_tile = 2 if vec_u64 else 4
    history_tiles = triton.cdiv(history, col_tile)
    _dspark_workspace_kernel[(batch * history_tiles,)](
        window,
        page,
        row,
        out,
        window.stride(0),
        window.stride(1),
        page.stride(0),
        page.stride(1),
        row.stride(0),
        row.stride(1),
        out.stride(0),
        history,
        history_tiles,
        window.shape[0],
        window.shape[1],
        col_tile=col_tile,
        vec_u64=vec_u64,
        enable_pdl=enable_pdl,
        num_warps=2 if vec_u64 else 4,
        debug=True,
        **pdl_kwargs,
    )


def _launch_dspark_workspace_current(
    values: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    out: torch.Tensor,
    *,
    batch: int,
    history: int,
    block_size: int,
    has_rope: bool,
    enable_pdl: bool,
) -> None:
    """Launch ``_dspark_workspace_current_kernel`` into ``out`` suffix.

    Writes columns ``out[:, history : history + block_size, :]`` in place
    without touching the history prefix.

    Args:
        values: BF16 ``[batch * block_size, 512]`` current rows.
        norm_weight: Optional BF16 ``[512]`` RMSNorm weight.
        norm_eps: Optional RMSNorm epsilon paired with ``norm_weight``.
        positions: Optional integer ``[batch * block_size]`` RoPE positions.
        cos_sin_cache: Optional FP32 interleaved-tail RoPE table.
        out: BF16 ``[batch, >= history + block_size, 512]`` destination written
            in place.
        batch: Number of requests.
        history: History prefix column count.
        block_size: Number of current rows per request.
        has_rope: Whether ``cos_sin_cache`` is supplied.
        enable_pdl: Whether to launch with Programmatic Dependent Launch.
    """
    if batch == 0:
        return
    pdl_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _dspark_workspace_current_kernel[(batch * block_size,)](
        values,
        norm_weight if norm_weight is not None else values,
        positions if has_rope else values,
        cos_sin_cache if has_rope else values,
        out,
        values.stride(0),
        positions.stride(0) if has_rope else 0,
        cos_sin_cache.stride(0) if has_rope else 0,
        out.stride(0),
        history,
        block_size,
        max_pos=cos_sin_cache.shape[0] if has_rope else 1,
        rotary=cos_sin_cache.shape[1] if has_rope else 2,
        eps=norm_eps if norm_weight is not None else 0.0,
        has_norm=norm_weight is not None,
        has_rope=has_rope,
        enable_pdl=enable_pdl,
        num_warps=4,
        enable_fp_fusion=False,
        debug=True,
        **pdl_kwargs,
    )


@register_kernel(
    "attention",
    "dsv41_dspark_workspace_history",
    name="triton_dsv41_dspark_workspace_history",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_workspace_history(
    window: torch.Tensor,
    page: torch.Tensor,
    row: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Copy DSpark history rows into the prefix of a preallocated workspace.

    Args:
        window: BF16 ``[pages, page_rows, 512]`` history field with unit column
            stride.
        page: Integer ``[batch, history_width]`` history page addresses.
        row: Integer ``[batch, history_width]`` history row offsets.
        out: Caller-owned BF16 ``[batch, >= history_width, 512]`` workspace
            whose prefix ``[:, :history_width, :]`` is written in place.

    Returns:
        ``out``, with its history prefix populated.
    """
    batch, history = _validate_dspark_workspace_history_inputs(window, page, row)
    _validate_dspark_workspace_out(out, batch, history, window.device)
    _launch_dspark_workspace_history(
        window,
        page,
        row,
        out,
        batch=batch,
        history=history,
        enable_pdl=pdl_enabled(),
    )
    return out


@register_kernel(
    "attention",
    "dsv41_dspark_workspace_current",
    name="triton_dsv41_dspark_workspace_current",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_workspace_current(
    values: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    out: torch.Tensor,
    history: int,
    block_size: int,
) -> torch.Tensor:
    """Encode current DSpark block rows into the suffix of ``out``.

    Args:
        values: BF16 ``[batch * block_size, 512]`` current rows with unit
            column stride.
        norm_weight: Optional BF16 ``[512]`` RMSNorm weight.
        norm_eps: Optional RMSNorm epsilon paired with ``norm_weight``.
        positions: Optional integer ``[batch * block_size]`` RoPE positions.
        cos_sin_cache: Optional FP32 interleaved-tail RoPE table.
        out: Caller-owned BF16 ``[batch, >= history + block_size, 512]``
            workspace whose suffix ``[:, history : history + block_size, :]``
            is written in place.
        history: Non-negative number of leading history columns in ``out``.
        block_size: Positive number of current rows per request.

    Returns:
        ``out``, with its current-block suffix populated.
    """
    if history < 0:
        raise ValueError(
            f"DSpark workspace history must be non-negative, got {history}"
        )
    if out.ndim != 3:
        raise ValueError(
            "DSpark workspace out must be BF16 [batch, >= cols, 512] with "
            "contiguous rows on the input device"
        )
    batch = out.shape[0]
    has_rope = _validate_dspark_workspace_current_inputs(
        values, norm_weight, norm_eps, positions, cos_sin_cache, batch, block_size
    )
    _validate_dspark_workspace_out(out, batch, history + block_size, values.device)
    _launch_dspark_workspace_current(
        values,
        norm_weight,
        norm_eps,
        positions,
        cos_sin_cache,
        out,
        batch=batch,
        history=history,
        block_size=block_size,
        has_rope=has_rope,
        enable_pdl=pdl_enabled(),
    )
    return out


@register_kernel(
    "attention",
    "dsv41_dspark_workspace",
    name="triton_dsv41_dspark_workspace",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_workspace(
    values,
    norm_weight,
    norm_eps,
    positions,
    cos_sin_cache,
    window,
    page,
    row,
    block_size,
):
    """Gather history and encode current rows into a fresh workspace tensor."""
    batch, history = _validate_dspark_workspace_history_inputs(window, page, row)
    has_rope = _validate_dspark_workspace_current_inputs(
        values, norm_weight, norm_eps, positions, cos_sin_cache, batch, block_size
    )
    _same_device(values, (window,))
    out = torch.empty(
        (batch, history + block_size, 512), dtype=torch.bfloat16, device=values.device
    )
    if batch:
        if _can_use_ascend_dspark_tilelang_gather(window, page, row) and (
            not has_rope or cos_sin_cache.shape[1] == 64
        ):
            from tokenspeed_kernel_npu.ops.fp8_projection import (
                ascend_dsv41_dspark_workspace_kernel,
            )

            has_norm = norm_weight is not None
            w_arg = (
                norm_weight
                if has_norm
                else torch.empty((512,), dtype=torch.bfloat16, device=values.device)
            )
            pos_arg = (
                positions
                if has_rope
                else torch.empty(
                    (values.shape[0],), dtype=torch.int64, device=values.device
                )
            )
            cs_arg = (
                cos_sin_cache
                if has_rope
                else torch.empty((1, 64), dtype=torch.float32, device=values.device)
            )
            kernel = ascend_dsv41_dspark_workspace_kernel(
                has_norm,
                has_rope,
                float(norm_eps) if has_norm else 0.0,
                "int64" if page.dtype == torch.int64 else "int32",
                "int64" if pos_arg.dtype == torch.int64 else "int32",
            )
            kernel(values, w_arg, pos_arg, cs_arg, window, page, row, out)
            return out
        enable_pdl = pdl_enabled()
        _launch_dspark_workspace_history(
            window,
            page,
            row,
            out,
            batch=batch,
            history=history,
            enable_pdl=enable_pdl,
        )
        _launch_dspark_workspace_current(
            values,
            norm_weight,
            norm_eps,
            positions,
            cos_sin_cache,
            out,
            batch=batch,
            history=history,
            block_size=block_size,
            has_rope=has_rope,
            enable_pdl=enable_pdl,
        )
    return out


@triton.jit(
    do_not_specialize=["EXTENDS", "PREFILL_OUTPUTS"],
    do_not_specialize_on_alignment=["POSITIONS", "START"],
)
def _dspark_anchors_kernel(
    TOKENS,
    ACCEPT,
    POSITIONS,
    NEXT,
    START,
    INDPTR,
    N0,
    EXTENDS,
    PREFILL_OUTPUTS,
    RAGGED: tl.constexpr,
    WIDTH: tl.constexpr,
    SPEC: tl.constexpr,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    one = tl.arange(0, 1)
    decode = row >= EXTENDS
    index = row - EXTENDS
    offset = index * WIDTH
    query_length = tl.full((), WIDTH, tl.int64)
    if RAGGED:
        offset = tl.load(INDPTR + index, decode, 0).to(tl.int64)
        end = tl.load(INDPTR + index + 1, decode, WIDTH).to(tl.int64)
        query_length = end - offset
    accepted = tl.minimum(
        tl.maximum(tl.load(ACCEPT + row).to(tl.int64), 1), query_length
    )
    active = (row < PREFILL_OUTPUTS) | decode
    verify = PREFILL_OUTPUTS + index * WIDTH + accepted - 1
    bonus = tl.load(TOKENS + tl.where(decode, verify, row), active, 0).to(tl.int32)
    columns = tl.arange(0, BLOCK)
    tl.store(
        NEXT + row * N0 + columns,
        tl.zeros_like(columns) + bonus,
        active & (columns < SPEC),
    )
    anchor_mask = decode & (one == 0)
    anchor = tl.load(POSITIONS + offset + accepted - 1 + one, anchor_mask, -1)
    tl.store(START + index + one, anchor.to(tl.int64), anchor_mask)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_dspark_anchors",
    name="triton_dsv41_dspark_anchors",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=_INTEGER_SIGNATURES,
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_anchors(
    output_tokens,
    accept_lengths,
    positions,
    num_extends,
    num_prefill_outputs,
    width,
    next_tokens,
    start_pos,
    decode_query_indptr,
):
    rows = accept_lengths.shape[0]
    if rows == 0:
        return
    enable_pdl = pdl_enabled()
    _dspark_anchors_kernel[(rows,)](
        output_tokens,
        accept_lengths,
        positions,
        next_tokens,
        start_pos,
        decode_query_indptr,
        next_tokens.stride(0),
        num_extends,
        num_prefill_outputs,
        RAGGED=decode_query_indptr is not None,
        WIDTH=width,
        SPEC=next_tokens.shape[1],
        BLOCK=triton.next_power_of_2(next_tokens.shape[1]),
        enable_pdl=enable_pdl,
        num_warps=1,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(
    do_not_specialize=["B0", "S0", "H0", "NOISE"],
    do_not_specialize_on_alignment=["BONUS", "START", "HISTORY"],
)
def _dspark_block_kernel(
    BONUS,
    START,
    HISTORY,
    IDS,
    POSITIONS,
    PRE_MIX,
    REQUESTS,
    PAGE,
    ROW,
    INDICES,
    rope_positions_ptr,
    B0,
    S0,
    H0,
    NOISE,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
    HC: tl.constexpr,
    P: tl.constexpr,
    WINDOW_P2: tl.constexpr,
    BLOCK_P2: tl.constexpr,
    HC_P2: tl.constexpr,
    WIDTH_P2: tl.constexpr,
    has_rope_positions: tl.constexpr,
    enable_pdl: tl.constexpr,
    READS=None,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK_P2)
    in_block = j < BLOCK
    token = request * BLOCK + j
    bonus = tl.load(BONUS + request * B0).to(tl.int32)
    tl.store(IDS + token, tl.where(j == 0, bonus, NOISE), in_block)
    start = tl.load(START + request * S0).to(tl.int64)
    pos = start + 1 + j
    tl.store(POSITIONS + token, pos, in_block)
    if has_rope_positions:
        tl.store(rope_positions_ptr + token, tl.maximum(pos, 0).to(tl.int32), in_block)
    tl.store(REQUESTS + token, tl.zeros_like(token) + request, in_block)
    c = tl.arange(0, HC_P2)
    one_hot = tl.where(c == 0, 1.0, 0.0).to(tl.float32)
    tl.store(
        PRE_MIX + token[:, None] * HC + c[None, :],
        tl.broadcast_to(one_hot[None, :], (BLOCK_P2, HC_P2)),
        in_block[:, None] & (c[None, :] < HC),
    )
    k = tl.arange(0, WINDOW_P2)
    in_window = k < WINDOW
    slot = tl.load(HISTORY + request * H0 + k, in_window, -1).to(tl.int64)
    clamped = tl.maximum(slot, 0)
    tl.store(PAGE + request * WINDOW + k, clamped // P, in_window)
    tl.store(ROW + request * WINDOW + k, clamped % P, in_window)
    # Workspace columns: history rows first, then the block's own rows; a
    # history column is -1 where its slot is invalid.
    WIDTH: tl.constexpr = WINDOW + BLOCK
    column = tl.arange(0, WIDTH_P2)
    history = column < WINDOW
    in_width = column < WIDTH
    history_slot = tl.load(HISTORY + request * H0 + column, history, -1)
    hidden = history_slot < 0
    value = tl.where(history & hidden, -1, request * WIDTH + column).to(tl.int32)
    tl.store(
        INDICES + token[:, None] * WIDTH + column[None, :],
        tl.broadcast_to(value[None, :], (BLOCK_P2, WIDTH_P2)),
        in_block[:, None] & in_width[None, :],
    )
    if READS is not None:
        # Cache reads: the request's history slots, then its block rows.
        read = tl.where(history, history_slot, request * BLOCK + column - WINDOW)
        tl.store(
            READS + token[:, None] * WIDTH + column[None, :],
            tl.broadcast_to(read.to(tl.int32)[None, :], (BLOCK_P2, WIDTH_P2)),
            in_block[:, None] & in_width[None, :],
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_dspark_block",
    name="triton_dsv41_dspark_block",
    solution="triton",
    capability=_CACHE_CAPABILITY,
    signatures=_INTEGER_SIGNATURES,
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_dspark_block(
    bonus,
    start_pos,
    history_slots,
    noise_token,
    rows_per_page,
    hc_mult,
    block_size,
    reads=None,
    *,
    rope_positions=None,
):
    """Expand per-request DSpark anchors into block inputs and addressing.

    Args:
        bonus: Integer ``[requests]`` bonus token IDs.
        start_pos: Integer ``[requests]`` anchor positions.
        history_slots: Integer ``[requests, window]`` SWA history slots.
        noise_token: Fill token ID for non-anchor block positions.
        rows_per_page: Number of SWA rows per physical page.
        hc_mult: Hyper-Connection stream count.
        block_size: Proposal block length per request.
        rope_positions: Optional contiguous int32 ``[requests * block_size]``
            destination receiving ``max(position, 0)`` for fused attention.

    Returns:
        Tuple ``(ids, positions, pre_mix, request_indices, page, row,
        indices)`` for the draft block.
    """
    requests, window = history_slots.shape
    device = bonus.device
    ids = torch.empty((requests * block_size,), dtype=torch.int32, device=device)
    positions = torch.empty((requests * block_size,), dtype=torch.int64, device=device)
    pre_mix = torch.empty(
        (requests * block_size, hc_mult), dtype=torch.float32, device=device
    )
    request_indices = torch.empty(
        (requests * block_size,), dtype=torch.int64, device=device
    )
    page = torch.empty((requests, window), dtype=torch.int64, device=device)
    row = torch.empty((requests, window), dtype=torch.int64, device=device)
    indices = torch.empty(
        (requests * block_size, window + block_size), dtype=torch.int32, device=device
    )
    has_rope_positions = rope_positions is not None
    if requests:
        enable_pdl = pdl_enabled()
        _dspark_block_kernel[(requests,)](
            bonus,
            start_pos,
            history_slots,
            ids,
            positions,
            pre_mix,
            request_indices,
            page,
            row,
            indices,
            rope_positions if has_rope_positions else ids,
            bonus.stride(0),
            start_pos.stride(0),
            history_slots.stride(0),
            noise_token,
            WINDOW=window,
            BLOCK=block_size,
            HC=hc_mult,
            P=rows_per_page,
            WINDOW_P2=triton.next_power_of_2(window),
            BLOCK_P2=triton.next_power_of_2(block_size),
            HC_P2=triton.next_power_of_2(hc_mult),
            WIDTH_P2=triton.next_power_of_2(window + block_size),
            has_rope_positions=has_rope_positions,
            enable_pdl=enable_pdl,
            READS=reads,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return ids, positions, pre_mix, request_indices, page, row, indices


@triton.jit
def _pack_index_query_row(X, V, S, X0, X1, X2, row, HEADS: tl.constexpr):
    d = tl.arange(0, 128)
    # Widen before multiplication: large inner strides overflow int32 offsets.
    x = tl.load(X + (row // HEADS) * X0 + (row % HEADS) * X1 + d.to(tl.int64) * X2).to(
        tl.float32
    )
    grouped = tl.reshape(x, (1, 4, 32))
    amax = tl.maximum(tl.max(tl.abs(grouped), 2), 6 * 2.0**-126)
    packed, exponent = _mxfp4_index_rows(grouped, tl.div_rn(amax, 6.0), 1)
    tl.store(V + row * 64 + tl.arange(0, 64), tl.reshape(packed, (64,)))
    tl.store(S + row + tl.arange(0, 1), _ue8m0_word(exponent))


@cached_launch
@triton.jit(
    do_not_specialize=["X0", "X1", "X2", "weights_stride"],
    do_not_specialize_on_alignment=["weights_ptr", "weights_out_ptr"],
)
def _pack_index_queries(
    X,
    V,
    S,
    X0,
    X1,
    X2,
    weights_ptr,
    weights_out_ptr,
    weights_stride,
    softmax_scale,
    heads: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    _pack_index_query_row(X, V, S, X0, X1, X2, row, heads)
    if weights_out_ptr is not None:
        token = row // heads
        head = row % heads
        w = tl.load(weights_ptr + token * weights_stride + head).to(tl.float32)
        tl.store(weights_out_ptr + row, w * softmax_scale)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["X0", "X1", "X2", "weights_stride"],
    do_not_specialize_on_alignment=["weights_ptr", "weights_out_ptr"],
)
def _index_k_write_pack_query_kernel(
    fp8_buf_ptr,
    scale_buf_ptr,
    x_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    loc_ptr,
    write_mask_ptr,
    x_row_stride,
    page_bytes,
    scale_base_off,
    eps,
    X,
    V,
    S,
    X0,
    X1,
    X2,
    weights_ptr,
    weights_out_ptr,
    weights_stride,
    softmax_scale,
    HAS_WRITE_MASK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MXFP4: tl.constexpr,
    UE8M0: tl.constexpr,
    HEADS: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    row = token * HEADS + head
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    _pack_index_query_row(X, V, S, X0, X1, X2, row, HEADS)
    if weights_out_ptr is not None:
        w = tl.load(weights_ptr + token * weights_stride + head).to(tl.float32)
        tl.store(weights_out_ptr + row, w * softmax_scale)
    # A row's first head also writes its key.
    if head == 0:
        _index_k_layernorm_fp8_scatter_row(
            fp8_buf_ptr,
            scale_buf_ptr,
            x_ptr,
            norm_weight_ptr,
            norm_bias_ptr,
            loc_ptr,
            write_mask_ptr,
            token,
            x_row_stride,
            page_bytes,
            scale_base_off,
            eps,
            HAS_WRITE_MASK,
            PAGE_SIZE,
            HD,
            GROUP,
            NG,
            BLOCK_NG,
            FP8_MAX,
            MXFP4,
            UE8M0,
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _absorb_query_tile(
    A,
    W,
    O,
    tile,
    num_tokens,
    A0: tl.constexpr,
    A1: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    HEADS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Output tile ``tile`` of ``O[t, h] = A[t, h] @ W[h].T``: one chain of
    16x16x32 MFMAs over K in order per element, rounded to ``A``'s dtype
    before ``O``'s store converts it, as the grouped decode GEMM computes it."""
    tl.static_assert(BLOCK_M == 16 and BLOCK_N == 16)
    blocks: tl.constexpr = N // BLOCK_N
    m = tile // (HEADS * blocks) * BLOCK_M + tl.arange(0, BLOCK_M)
    h = tile // blocks % HEADS
    n = tile % blocks * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, K)
    rows = m[:, None] < num_tokens
    a = tl.load(A + m[:, None] * A0 + h * A1 + k[None, :], mask=rows, other=0.0)
    w = tl.load(W + h * W0 + n[None, :] * W1 + k[:, None])
    q = tl.dot(a, w).to(A.dtype.element_ty)
    tl.store(O + m[:, None] * O0 + h * O1 + n[None, :], q, mask=rows)


@cached_launch
@triton.jit(
    do_not_specialize=["X0", "X1", "X2", "weights_stride", "num_tokens"],
    do_not_specialize_on_alignment=["weights_ptr", "weights_out_ptr"],
)
def _index_k_write_pack_query_mla_kernel(
    fp8_buf_ptr,
    scale_buf_ptr,
    x_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    loc_ptr,
    write_mask_ptr,
    x_row_stride,
    page_bytes,
    scale_base_off,
    eps,
    X,
    V,
    S,
    X0,
    X1,
    X2,
    weights_ptr,
    weights_out_ptr,
    weights_stride,
    softmax_scale,
    q_rope_ptr,
    k_nope_ptr,
    k_rope_ptr,
    q_out_rope_ptr,
    kv_buffer_ptr,
    kv_loc_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    q_nope_ptr,
    num_tokens,
    kv_write_mask_ptr,
    kv_loc_stride: tl.constexpr,
    q_rope_stride_t: tl.constexpr,
    q_rope_stride_h: tl.constexpr,
    k_nope_stride_t: tl.constexpr,
    k_rope_stride_t: tl.constexpr,
    q_out_rope_stride_t: tl.constexpr,
    q_out_rope_stride_h: tl.constexpr,
    kv_buffer_stride_t,
    kv_buffer_stride_p,
    KV_PAGE_SIZE: tl.constexpr,
    cos_sin_stride_p: tl.constexpr,
    q_nope_stride_t: tl.constexpr,
    q_nope_stride_h: tl.constexpr,
    num_q_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    A,
    W,
    O,
    A0: tl.constexpr,
    A1: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    HAS_WRITE_MASK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MXFP4: tl.constexpr,
    UE8M0: tl.constexpr,
    HEADS: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    IS_NEOX: tl.constexpr,
    ASSEMBLE_FULL_QUERY: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    INDEX_INT64: tl.constexpr,
    SANITIZE: tl.constexpr,
    MAX_FINITE: tl.constexpr,
    ABSORB: tl.constexpr,
    ABSORB_K: tl.constexpr,
    ABSORB_N: tl.constexpr,
    ABSORB_BLOCK_M: tl.constexpr,
    ABSORB_BLOCK_N: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """One program each: with ``ABSORB``, first the absorbed query's tiles
    (:func:`_absorb_query_tile`); then a token's index query head, as
    :func:`_index_k_write_pack_query_kernel` (a token's first head also
    writing its key); then a token's NoPE ``_mla_rope_set_kv_buffer_kernel``
    query head or latent row."""
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    if ABSORB:
        tiles = (
            tl.cdiv(num_tokens, ABSORB_BLOCK_M)
            * num_q_heads
            * (ABSORB_N // ABSORB_BLOCK_N)
        )
        if pid < tiles:
            _absorb_query_tile(
                A,
                W,
                O,
                pid,
                num_tokens,
                A0,
                A1,
                W0,
                W1,
                O0,
                O1,
                num_q_heads,
                ABSORB_K,
                ABSORB_N,
                ABSORB_BLOCK_M,
                ABSORB_BLOCK_N,
            )
            return
        pid -= tiles
    if pid < num_tokens * HEADS:
        token = (pid // HEADS).to(tl.int64)
        head = pid % HEADS
        _pack_index_query_row(X, V, S, X0, X1, X2, token * HEADS + head, HEADS)
        if weights_out_ptr is not None:
            w = tl.load(weights_ptr + token * weights_stride + head).to(tl.float32)
            tl.store(weights_out_ptr + token * HEADS + head, w * softmax_scale)
        if head == 0:
            _index_k_layernorm_fp8_scatter_row(
                fp8_buf_ptr,
                scale_buf_ptr,
                x_ptr,
                norm_weight_ptr,
                norm_bias_ptr,
                loc_ptr,
                write_mask_ptr,
                token,
                x_row_stride,
                page_bytes,
                scale_base_off,
                eps,
                HAS_WRITE_MASK,
                PAGE_SIZE,
                HD,
                GROUP,
                NG,
                BLOCK_NG,
                FP8_MAX,
                MXFP4,
                UE8M0,
            )
        return
    pid -= num_tokens * HEADS
    token_idx = pid // (num_q_heads + 1)
    if INDEX_INT64:
        token_idx = token_idx.to(tl.int64)
    _mla_rope_set_kv_buffer_token(
        token_idx,
        (pid % (num_q_heads + 1)).to(tl.int64),
        _mla_rope_set_kv_buffer_lanes(
            nope_dim, rope_dim, NOPE_BLOCK, HALF_BLOCK, IS_NEOX
        ),
        q_rope_ptr,
        k_nope_ptr,
        k_rope_ptr,
        q_out_rope_ptr,
        kv_buffer_ptr,
        kv_loc_ptr,
        cos_sin_cache_ptr,
        positions_ptr,
        q_nope_ptr,
        kv_write_mask_ptr,
        kv_loc_stride,
        q_rope_stride_t,
        q_rope_stride_h,
        k_nope_stride_t,
        k_rope_stride_t,
        q_out_rope_stride_t,
        q_out_rope_stride_h,
        kv_buffer_stride_t,
        kv_buffer_stride_p,
        KV_PAGE_SIZE,
        cos_sin_stride_p,
        q_nope_stride_t,
        q_nope_stride_h,
        num_q_heads,
        nope_dim,
        rope_dim,
        IS_NEOX,
        ASSEMBLE_FULL_QUERY,
        APPLY_ROPE,
        SANITIZE,
        MAX_FINITE,
    )


@triton.jit
def _quantize_index_queries_kernel(
    Q,
    W,
    QOut,
    WOut,
    Q0,
    Q1,
    Q2,
    W0,
    W1,
    O0,
    O1,
    F0,
    F1,
    D: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, D)
    value = tl.load(Q + row * Q0 + head * Q1 + d * Q2).to(tl.float32)
    # PyTorch divides a tensor by a Python scalar as a multiply by its
    # reciprocal, so the reference scale is amax * (1 / 448), not amax / 448.
    scale = tl.maximum(tl.max(tl.abs(value), axis=0), 1.0e-6) * (1.0 / 448.0)
    quantized = tl.minimum(tl.maximum(tl.div_rn(value, scale), -448.0), 448.0)
    tl.store(QOut + row * O0 + head * O1 + d, quantized.to(tl.float8e4nv))
    weight = tl.load(W + row * W0 + head * W1).to(tl.float32)
    tl.store(WOut + row * F0 + head * F1, weight * scale)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_index_queries(index_q, weights):
    """Quantize index queries to E4M3 and fold their scale into the weights.

    Args:
        index_q: BF16 [tokens, heads, 128] post-RoPE queries.
        weights: [tokens, heads] per-head score weights.

    Returns:
        (E4M3 [tokens, heads, 128], FP32 [tokens, heads]) -- the scale rides in
        the returned weights because DeepGEMM's FP8 logits kernels take no
        query scale of their own. Quantization mirrors the ``index_v4`` cache
        codec so queries and keys are quantized the same way.
    """
    tokens, heads, dim = index_q.shape
    quantized = torch.empty(
        (tokens, heads, dim), dtype=torch.float8_e4m3fn, device=index_q.device
    )
    folded = torch.empty((tokens, heads), dtype=torch.float32, device=index_q.device)
    if tokens:
        enable_pdl = pdl_enabled()
        _quantize_index_queries_kernel[(tokens, heads)](
            index_q,
            weights,
            quantized,
            folded,
            *index_q.stride(),
            *weights.stride(),
            *quantized.stride()[:2],
            *folded.stride(),
            D=dim,
            enable_pdl=enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return quantized, folded


def _validate_fold_weights(
    query_weights: torch.Tensor | None,
    weights_out: torch.Tensor | None,
    softmax_scale: float | None,
    *,
    tokens: int,
    heads: int,
    device: torch.device,
) -> tuple[int, float]:
    """Validate optional fused weight-folding tensors and return ``(stride, scale)``."""
    if (query_weights is None) != (weights_out is None):
        raise ValueError("query_weights and weights_out must be supplied together")
    if query_weights is None:
        return 0, 1.0
    if softmax_scale is None:
        raise ValueError("softmax_scale must be supplied when folding query_weights")
    if (
        query_weights.shape != (tokens, heads)
        or query_weights.stride(-1) != 1
        or query_weights.device != device
        or weights_out.device != device
        or weights_out.shape != query_weights.shape
        or not weights_out.is_contiguous()
        or weights_out.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            "expected per-head weights and a contiguous BF16/FP32 output on the query device"
        )
    return query_weights.stride(0), float(softmax_scale)


@register_kernel(
    "attention",
    "dsa_quantize_index_query_mxfp4",
    name="triton_dsa_quantize_index_query_mxfp4",
    solution="triton",
    signatures=_QUERY_SIGNATURES,
    priority=Priority.PORTABLE,
)
def pack_index_queries(
    values,
    *,
    query_weights: torch.Tensor | None = None,
    weights_out: torch.Tensor | None = None,
    softmax_scale: float | None = None,
):
    """Pack [..., H, 128] BF16 index queries into the MXFP4 index format.

    ``values`` may be strided, including a column slice of a wider projection
    or a broadcast read view; it is read in place. When ``query_weights``,
    ``weights_out`` and ``softmax_scale`` are supplied for 3-D
    ``[tokens, H, 128]`` queries, the same launch folds
    ``query_weights * softmax_scale`` into ``weights_out`` (contiguous
    BF16 or FP32 ``[tokens, H]``). Returns uint8 [..., H, 64] E2M1 codes and
    int32 [..., H] UE8M0 scale words, one per 128-value row.
    """
    if query_weights is not None and values.ndim != 3:
        raise ValueError("folding query_weights requires [tokens, heads, 128] queries")
    w_stride, w_scale = _validate_fold_weights(
        query_weights,
        weights_out,
        softmax_scale,
        tokens=values.shape[0] if values.ndim == 3 else 0,
        heads=values.shape[1] if values.ndim == 3 else 0,
        device=values.device,
    )
    data = torch.empty(
        (*values.shape[:-1], 64), dtype=torch.uint8, device=values.device
    )
    scales = torch.empty(values.shape[:-1], dtype=torch.int32, device=values.device)
    if values.numel():
        # Token and head strides stay separate: a column slice of a wider
        # projection would not flatten to rows without a copy.
        heads = values.shape[-2] if values.ndim > 2 else 1
        rows = values.reshape(-1, heads, 128)
        enable_pdl = pdl_enabled()
        _pack_index_queries[(rows.shape[0] * heads,)](
            rows,
            data,
            scales,
            *rows.stride(),
            query_weights,
            weights_out,
            w_stride,
            w_scale,
            heads=heads,
            enable_pdl=enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return data, scales


# Absorption tiles of the fused index-K write (mla_query_absorb_folds).
_ABSORB_BLOCK_M = 16
_ABSORB_BLOCK_N = 16
# Larger batches absorb with the standalone bmm.
_ABSORB_MAX_TOKENS = 64


def mla_query_absorb_folds(q_nope: torch.Tensor, w_kc: torch.Tensor) -> bool:
    """Whether :func:`index_k_layernorm_scatter_and_pack_query` can absorb the
    MLA query (``mla_absorb``), ``bmm(q_nope.transpose(0, 1),
    w_kc.transpose(1, 2))``, on gfx950.

    The absorb sums each output as one chain of 16x16x32 MFMAs over K in
    order, so it matches a ``bmm`` that sums the same way (Kimi-K3.1's at TP8)
    bit for bit for finite ``q_nope`` rows.

    Args:
        q_nope: ``[tokens, heads, K]`` BF16 query part with unit inner stride.
        w_kc: ``[heads, K, N]`` BF16 absorption weight, K-major.
    """
    if q_nope.ndim != 3 or w_kc.ndim != 3:
        return False
    tokens, heads, k = q_nope.shape
    return (
        current_platform().is_cdna4
        and 0 < tokens <= _ABSORB_MAX_TOKENS
        and q_nope.dtype == w_kc.dtype == torch.bfloat16
        and w_kc.shape[:2] == (heads, k)
        and k in (64, 128, 256)
        and w_kc.shape[2] % _ABSORB_BLOCK_N == 0
        and q_nope.stride(2) == 1
        and w_kc.stride(1) == 1
    )


@register_kernel(
    "attention",
    "dsa_index_pack",
    solution="triton",
    signatures=_QUERY_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_dsa_index_pack(
    q, key_args, key_constexprs, weights, folded, scale, codes, scales, enable_pdl
):
    """Pack arbitrary query strides with the reference one-warp key reduction."""
    tokens, heads, _ = q.shape
    _index_k_write_pack_query_kernel[(tokens, heads)](
        *key_args,
        q,
        codes,
        scales,
        *q.stride(),
        weights,
        folded,
        0 if weights is None else weights.stride(0),
        scale,
        **key_constexprs,
        HEADS=heads,
        enable_pdl=enable_pdl,
        num_warps=1,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def index_k_layernorm_scatter_and_pack_query(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    loc: torch.Tensor,
    q: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    write_mask: torch.Tensor | None,
    query_weights: torch.Tensor | None = None,
    weights_out: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    mla_rope: MLARopeSetKVBufferLaunch | None = None,
    mla_absorb: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write mxfp4 index keys and pack the same rows' index queries in one launch.

    The plane's bytes are exactly those of ``index_k_layernorm_fp8_scatter(buf,
    index_k, norm_weight, norm_bias, loc, ..., group_size=32,
    index_k_format="mxfp4")`` and the outputs exactly ``pack_index_queries(q)``.
    Both implementations preserve the scatter kernel's one-warp LayerNorm
    reduction order.

    Args:
        buf: uint8 mxfp4 index-K plane, as for ``index_k_layernorm_fp8_scatter``.
        index_k: ``[tokens, 128]`` pre-norm keys with unit inner stride.
        norm_weight: ``[128]`` LayerNorm weight.
        norm_bias: ``[128]`` LayerNorm bias.
        loc: ``[tokens]`` non-negative integer slot indices.
        q: ``[tokens, heads, 128]`` BF16 index queries; may be strided.
        eps: Positive LayerNorm epsilon.
        page_size: Rows per page of the plane.
        write_mask: Optional bool ``[tokens]`` ownership mask; False rows'
            keys are not written. None writes every row.
        query_weights: Optional ``[tokens, heads]`` input head weights with
            unit inner stride.
        weights_out: Contiguous BF16 or FP32 ``[tokens, heads]`` output
            buffer for ``query_weights * softmax_scale``, required when
            ``query_weights`` is provided.
        softmax_scale: Score scale to fold into ``query_weights``; required
            when ``query_weights`` is provided.
        mla_rope: Optional NoPE ``mla_rope_set_kv_buffer_args`` of the same
            tokens, whose MLA query assembly and latent cache write the
            launch then also makes, bit for bit as
            ``apply_rope_mla_set_kv_buffer_triton`` does. A rotation is
            refused: its FMA rounding depends on that kernel's compile
            options, which the index pack does not take.
        mla_absorb: Optional ``(q_nope, w_kc, out)`` with ``mla_rope``: the
            launch also stores ``bmm(q_nope.transpose(0, 1), w_kc.transpose(1,
            2))`` into ``out`` (``[tokens, heads, N]``, unit inner stride),
            rounded to ``q_nope``'s dtype first, where
            :func:`mla_query_absorb_folds` holds.

    Returns:
        uint8 ``[tokens, heads, 64]`` E2M1 codes and int32 ``[tokens, heads]``
        UE8M0 scale words; ``buf`` is written in place.
    """
    key_args, key_constexprs = _index_k_layernorm_fp8_scatter_args(
        buf,
        index_k,
        norm_weight,
        norm_bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=32,
        write_mask=write_mask,
        index_k_format="mxfp4",
    )
    if q.ndim != 3 or q.shape[-1] != 128 or q.dtype != torch.bfloat16:
        raise ValueError("mxfp4 index queries pack BF16 [tokens, heads, 128]")
    tokens, heads = q.shape[:2]
    w_stride, w_scale = _validate_fold_weights(
        query_weights,
        weights_out,
        softmax_scale,
        tokens=tokens,
        heads=heads,
        device=q.device,
    )
    if index_k.shape[0] != tokens:
        raise ValueError(
            f"index_k has {index_k.shape[0]} rows and q has {tokens}; the "
            "fused write packs the queries of its own rows"
        )
    if mla_rope is not None and mla_rope.num_tokens != tokens:
        raise ValueError(
            f"the MLA write has {mla_rope.num_tokens} tokens and q has {tokens}"
        )
    if mla_rope is not None and mla_rope.constexprs["APPLY_ROPE"]:
        raise ValueError("the fused index-K write takes a NoPE MLA write only")
    absorb = {"A": None, "W": None, "O": None, "A0": 0, "A1": 0}
    absorb.update(W0=0, W1=0, O0=0, O1=0, ABSORB=False, ABSORB_K=0, ABSORB_N=0)
    absorb_tiles = 0
    if mla_absorb is not None:
        q_nope, w_kc, out = mla_absorb
        if mla_rope is None or not mla_query_absorb_folds(q_nope, w_kc):
            raise ValueError(
                "the fused index-K write absorbs with an MLA write, where "
                "mla_query_absorb_folds holds"
            )
        q_heads, k = q_nope.shape[1:]
        n = w_kc.shape[2]
        if (
            q_nope.shape[0] != tokens
            or q_heads != mla_rope.num_q_heads
            or out.shape != (tokens, q_heads, n)
            or out.stride(2) != 1
        ):
            raise ValueError(
                f"absorbing {tuple(q_nope.shape)} by {tuple(w_kc.shape)} into "
                f"{tuple(out.shape)} does not match the write's {tokens} tokens "
                f"and {mla_rope.num_q_heads} heads"
            )
        weight = w_kc.transpose(1, 2)
        absorb = dict(
            A=q_nope,
            W=weight,
            O=out,
            A0=q_nope.stride(0),
            A1=q_nope.stride(1),
            W0=weight.stride(0),
            W1=weight.stride(1),
            O0=out.stride(0),
            O1=out.stride(1),
            ABSORB=True,
            ABSORB_K=k,
            ABSORB_N=n,
            matrix_instr_nonkdim=16,
        )
        absorb_tiles = (
            triton.cdiv(tokens, _ABSORB_BLOCK_M) * q_heads * (n // _ABSORB_BLOCK_N)
        )
    data = torch.empty((tokens, heads, 64), dtype=torch.uint8, device=q.device)
    scales = torch.empty((tokens, heads), dtype=torch.int32, device=q.device)
    if tokens and mla_rope is not None:
        enable_pdl = pdl_enabled()
        programs = absorb_tiles + tokens * (heads + mla_rope.num_q_heads + 1)
        _index_k_write_pack_query_mla_kernel[(programs,)](
            *key_args,
            q,
            data,
            scales,
            *q.stride(),
            query_weights,
            weights_out,
            w_stride,
            w_scale,
            *mla_rope.args,
            **key_constexprs,
            HEADS=heads,
            **mla_rope.constexprs,
            **absorb,
            ABSORB_BLOCK_M=_ABSORB_BLOCK_M,
            ABSORB_BLOCK_N=_ABSORB_BLOCK_N,
            enable_pdl=enable_pdl,
            num_warps=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    elif tokens and heads:
        # Each CuTe lane reads eight adjacent BF16 channels in a single load.
        aligned = (
            q.stride(2) == 1
            and q.stride(1) % 8 == 0
            and q.stride(0) % 8 == 0
            and q.data_ptr() % 16 == 0
        )
        kernel = select_kernel(
            "attention",
            "dsa_index_pack",
            format_signature(x=dense_tensor_format(q.dtype)),
            traits={
                "inputs_aligned": aligned,
                "key_dtype": index_k.dtype,
                "norm_dtype": frozenset((norm_weight.dtype, norm_bias.dtype)),
                "slot_dtype": loc.dtype,
                "weights_dtype": None if query_weights is None else query_weights.dtype,
            },
        )
        kernel(
            q,
            key_args,
            key_constexprs,
            query_weights,
            weights_out,
            w_scale,
            data,
            scales,
            pdl_enabled(),
        )
    return data, scales


_ACTIVE_PAGE_TILE = 2048


@triton.jit(
    do_not_specialize=["length_stride", "num_rows", "table_cols", "capacity"],
)
def _safe_metadata_max_pages(
    lengths_ptr,
    stats_ptr,
    length_stride,
    num_rows,
    table_cols,
    capacity,
    page_size: tl.constexpr,
    block_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    """Compute batch-wide max sanitized page count and reset invalid flag."""
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    l0_64 = length_stride.to(tl.int64)
    tc64 = table_cols.to(tl.int64)
    limit = tl.minimum(capacity.to(tl.int64), tc64 * page_size)
    max_len = tl.zeros((), dtype=tl.int64)
    offs = tl.arange(0, block_size)
    for start in range(0, num_rows, block_size):
        idx = start + offs
        mask = idx < num_rows
        val = tl.load(lengths_ptr + idx.to(tl.int64) * l0_64, mask, other=0).to(
            tl.int64
        )
        clamped = tl.minimum(tl.maximum(val, 0), limit)
        max_len = tl.maximum(max_len, tl.max(clamped, axis=0))
    # Clamp to at least page 0 so zero-length rows clamped to 1 still have a
    # valid page entry.
    max_pages = tl.minimum(tl.maximum((max_len + page_size - 1) // page_size, 1), tc64)
    tl.store(stats_ptr, max_pages.to(tl.int32))
    tl.store(stats_ptr + 1, tl.full((), 0, tl.int32))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["T0", "T1", "L0", "TC", "NP", "CAP"],
    do_not_specialize_on_alignment=["T"],
)
def _safe_metadata(
    T,
    L,
    STATS,
    OT,
    OL,
    T0,
    T1,
    L0,
    TC,
    NP,
    CAP,
    P: tl.constexpr,
    B: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    tc64 = TC.to(tl.int64)
    t0_64 = T0.to(tl.int64)
    t1_64 = T1.to(tl.int64)
    length = tl.minimum(
        tl.maximum(tl.load(L + row * L0.to(tl.int64)).to(tl.int64), 0),
        tl.minimum(CAP.to(tl.int64), tc64 * P),
    )
    if pid_c == 0:
        tl.store(OL + row, length.to(tl.int32))
    # Sanitize up to the batch's largest active page count so grouped runs
    # whose scheduler reads the first row's table up to the last row's length
    # never see uninitialized columns.
    active_pages = tl.load(STATS).to(tl.int64)
    num_chunks = (active_pages + B - 1) // B
    offs = tl.arange(0, B).to(tl.int64)
    for chunk in range(pid_c, num_chunks, tl.num_programs(1)):
        column = chunk * B + offs
        mask = column < active_pages
        page = tl.load(T + row * t0_64 + column * t1_64, mask, other=0).to(tl.int64)
        valid = (page >= 0) & (page < NP)
        tl.store(
            OT + row * tc64 + column,
            tl.where(valid, page, 0).to(tl.int32),
            mask,
        )
        # Only live pages inside this row's clamped length can create a logit
        # hole that mask_invalid_table_pages needs to set to -inf.
        live_invalid = mask & (column * P < length) & ~valid
        if tl.max(live_invalid.to(tl.int32), axis=0) > 0:
            tl.atomic_or(STATS + 1, 1)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def safe_metadata_with_invalid_flag(table, lengths, pages, capacity, page_size):
    """Sanitize active page-table entries, clamp lengths, and flag live holes.

    Args:
        table: Integer ``[rows, cols]`` logical-to-physical page table.
        lengths: Int32 ``[rows]`` visible sequence lengths.
        pages: Total physical page count for bounds masking.
        capacity: Maximum supported sequence length.
        page_size: Tokens per page.

    Returns:
        Tuple ``(safe_table, safe_lengths, has_invalid)`` where ``has_invalid``
        is a 0D int32 device tensor equal to 1 if any live page in
        ``[0, safe_lengths[row])`` lies outside ``[0, pages)``, else 0.
    """
    safe_table = torch.empty(table.shape, dtype=torch.int32, device=table.device)
    safe_lengths = torch.empty(lengths.shape, dtype=torch.int32, device=lengths.device)
    if lengths.numel():
        enable_pdl = pdl_enabled()
        stats = torch.empty((2,), dtype=torch.int32, device=table.device)
        _safe_metadata_max_pages[(1,)](
            lengths,
            stats,
            lengths.stride(0),
            lengths.numel(),
            table.shape[1],
            capacity,
            page_size,
            1024,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
        block = 1024
        col_programs = min(4, max(1, triton.cdiv(table.shape[1], block)))
        _safe_metadata[(table.shape[0], col_programs)](
            table,
            lengths,
            stats,
            safe_table,
            safe_lengths,
            table.stride(0),
            table.stride(1),
            lengths.stride(0),
            table.shape[1],
            pages,
            capacity,
            page_size,
            block,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
        return safe_table, safe_lengths, stats[1]
    return (
        safe_table,
        safe_lengths,
        torch.zeros((), dtype=torch.int32, device=table.device),
    )


def safe_metadata(table, lengths, pages, capacity, page_size):
    """Sanitize active page-table entries and clamp lengths to capacity.

    Args:
        table: Integer ``[rows, cols]`` logical-to-physical page table.
        lengths: Int32 ``[rows]`` visible sequence lengths.
        pages: Total physical page count for bounds masking.
        capacity: Maximum supported sequence length.
        page_size: Tokens per page.

    Returns:
        Tuple ``(safe_table, safe_lengths)`` with out-of-range page IDs
        zeroed across the active prefix and lengths clamped to ``[0, capacity]``.
    """
    safe_table, safe_lengths, _ = safe_metadata_with_invalid_flag(
        table, lengths, pages, capacity, page_size
    )
    return safe_table, safe_lengths


@triton.jit(
    do_not_specialize=["X0", "L0", "T0", "T1", "TC", "NP", "CAP", "O0"],
)
def _clean_logits(
    X,
    L,
    T,
    O,
    X0,
    L0,
    T0,
    T1,
    TC,
    NP,
    CAP,
    O0,
    P: tl.constexpr,
    PAGED: tl.constexpr,
    LIVE_TILES_ONLY: tl.constexpr,
    B: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), CAP)
    # A row's programs stride over its tiles. A live-only clean visits just the
    # tiles before end, so a wide capacity launches no idle programs.
    if LIVE_TILES_ONLY:
        tiles = tl.cdiv(end, B).to(tl.int32)
    else:
        tiles = tl.cdiv(O0, B)
    for tile in range(tl.program_id(1), tiles, tl.num_programs(1)):
        column = tile.to(tl.int64) * B + tl.arange(0, B)
        valid = (column < CAP) & (column < end)
        if PAGED:
            page = tl.load(
                T + row * T0 + (column // P) * T1, valid & (column // P < TC), other=0
            ).to(tl.int64)
            valid &= (page >= 0) & (page < NP) & (column // P < TC)
        value = tl.load(X + row * X0 + column, valid, other=-float("inf"))
        # Write the entire last live 1024-value tile, including its -inf tail.
        # DeepSelect can prefetch the last 512-value segment before masking it.
        tl.store(O + row * O0 + column, value, column < O0)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def clean_logits(values, lengths, table, pages, capacity, page_size):
    """Copy logits, masking every future row and invalid page to -inf."""
    return _clean_logits_output(
        values, lengths, table, pages, capacity, page_size, 1, False
    )


@triton.jit(
    do_not_specialize=[
        "num_chunks",
        "total_tasks",
        "x_stride",
        "len_stride",
        "table_stride",
        "start_stride",
        "table_cols",
        "num_pages",
    ],
    do_not_specialize_on_alignment=[
        "x_ptr",
        "len_ptr",
        "table_ptr",
        "start_ptr",
        "flag_ptr",
    ],
)
def _mask_invalid_pages(
    x_ptr,
    len_ptr,
    table_ptr,
    start_ptr,
    flag_ptr,
    num_chunks,
    total_tasks,
    x_stride,
    len_stride,
    table_stride,
    start_stride,
    table_cols,
    num_pages,
    page_size: tl.constexpr,
    block_pages: tl.constexpr,
    group_pages: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    # Fast-exit when gather_index_pages_with_invalid_flag proved every gathered
    # history page is valid: one persistent wave returns without scanning.
    if tl.load(flag_ptr) == 0:
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    n_chunks = num_chunks.to(tl.int64)
    n_tasks = total_tasks.to(tl.int64)
    x0_64 = x_stride.to(tl.int64)
    l0_64 = len_stride.to(tl.int64)
    t0_64 = table_stride.to(tl.int64)
    s0_64 = start_stride.to(tl.int64)
    tc64 = table_cols.to(tl.int64)
    np64 = num_pages.to(tl.int64)
    for task in range(pid, n_tasks, stride):
        row = task // n_chunks
        chunk = task - row * n_chunks
        first = chunk * block_pages
        end = tl.minimum(
            tl.maximum(tl.load(len_ptr + row * l0_64).to(tl.int64), 0),
            tc64 * page_size,
        )
        if first * page_size < end:
            # The row's history starts at packed key column start[row], i.e.
            # page start[row] // page_size of history_pages.
            base = tl.load(start_ptr + row * s0_64).to(tl.int64) // page_size
            x_row = x_ptr + row * x0_64
            page_index = first + tl.arange(0, block_pages).to(tl.int64)
            live = page_index * page_size < end
            page = tl.load(table_ptr + (base + page_index) * t0_64, live, other=0).to(
                tl.int64
            )
            invalid = live & ((page < 0) | (page >= np64))
            if tl.max(invalid.to(tl.int32), axis=0) > 0:
                last = tl.minimum(
                    first + block_pages, (end + page_size - 1) // page_size
                )
                for group in range(first, last, group_pages):
                    index = group + tl.arange(0, group_pages).to(tl.int64)
                    held = tl.load(
                        table_ptr + (base + index) * t0_64, index < last, other=0
                    ).to(tl.int64)
                    hole = (index < last) & ((held < 0) | (held >= np64))
                    column = index[:, None] * page_size + tl.arange(0, page_size)[
                        None, :
                    ].to(tl.int64)
                    tl.store(
                        x_row + column,
                        float("-inf"),
                        hole[:, None] & (column < end),
                    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def mask_invalid_pages(
    values, lengths, history_pages, starts, pages, page_size, invalid_flag
):
    """Set logits of invalid pages in [0, length) to -inf in place.

    Rows sharing one packed history share its page slice starting at
    ``starts[row] // page_size`` inside ``history_pages``. Columns at or beyond
    ``length`` are left untouched. When ``invalid_flag`` is 0, a single
    persistent wave returns immediately without scanning ``history_pages``;
    when nonzero, the wave strides over ``(row, 1024-page chunk)`` tasks in
    parallel across SMs.

    Args:
        values: Score tensor ``[rows, >= width * page_size]`` with unit column
            stride, modified in place.
        lengths: Int32 ``[rows]`` visible sequence lengths.
        history_pages: Flattened integer ``[histories * width]`` page list.
        starts: Integer ``[rows]`` packed key column starts.
        pages: Total physical page count; valid pages are in ``[0, pages)``.
        page_size: Tokens per page.
        invalid_flag: 0D int32 tensor on ``values.device`` (from
            ``gather_index_pages_with_invalid_flag``); 0 skips the page scan
            and nonzero runs the chunk-parallel mask.

    Returns:
        ``values`` after masking live invalid pages in place.
    """
    if (
        values.ndim != 2
        or values.stride(1) != 1
        or values.shape[0] != lengths.numel()
        or starts.numel() != lengths.numel()
        or history_pages.ndim != 1
    ):
        raise RuntimeError("DeepGEMM returned incompatible score geometry")
    if (
        invalid_flag.ndim != 0
        or invalid_flag.dtype != torch.int32
        or invalid_flag.device != values.device
    ):
        raise ValueError("invalid_flag must be a 0D int32 tensor on values.device")
    width = values.shape[1] // page_size
    if values.shape[0] and width:
        enable_pdl = pdl_enabled()
        num_chunks = triton.cdiv(width, 1024)
        total_tasks = values.shape[0] * num_chunks
        if values.device.type == "cpu":
            # Triton CPU interpreter tests have no GPU SMs to query.
            num_programs = min(total_tasks, 4)
        else:
            num_programs = min(total_tasks, current_platform().sm_count)
        _mask_invalid_pages[(num_programs,)](
            values,
            lengths,
            history_pages,
            starts,
            invalid_flag,
            num_chunks,
            total_tasks,
            values.stride(0),
            lengths.stride(0),
            history_pages.stride(0),
            starts.stride(0),
            width,
            pages,
            page_size,
            1024,
            max(1, 1024 // page_size),
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return values


@triton.jit(
    do_not_specialize=[
        "num_chunks",
        "total_tasks",
        "x_stride",
        "len_stride",
        "table_row_stride",
        "table_col_stride",
        "table_cols",
        "num_pages",
    ],
    do_not_specialize_on_alignment=["x_ptr", "len_ptr", "table_ptr", "flag_ptr"],
)
def _mask_invalid_table_pages(
    x_ptr,
    len_ptr,
    table_ptr,
    flag_ptr,
    num_chunks,
    total_tasks,
    x_stride,
    len_stride,
    table_row_stride,
    table_col_stride,
    table_cols,
    num_pages,
    page_size: tl.constexpr,
    block_pages: tl.constexpr,
    group_pages: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    # Fast-exit when safe_metadata proved no live page in the batch is out of
    # range: one wave of programs returns immediately without scanning T.
    if tl.load(flag_ptr) == 0:
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return
    # Persistent grid over (row, chunk) tasks checks table pages
    # [chunk * block_pages, (chunk + 1) * block_pages) in parallel across SMs
    # when any hole exists, so a long row's chunks do not serialize on one CTA.
    pid = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    n_chunks = num_chunks.to(tl.int64)
    n_tasks = total_tasks.to(tl.int64)
    x0_64 = x_stride.to(tl.int64)
    l0_64 = len_stride.to(tl.int64)
    t0_64 = table_row_stride.to(tl.int64)
    t1_64 = table_col_stride.to(tl.int64)
    tc64 = table_cols.to(tl.int64)
    np64 = num_pages.to(tl.int64)
    for task in range(pid, n_tasks, stride):
        row = task // n_chunks
        chunk = task - row * n_chunks
        first = chunk * block_pages
        end = tl.minimum(
            tl.maximum(tl.load(len_ptr + row * l0_64).to(tl.int64), 0),
            tc64 * page_size,
        )
        if first * page_size < end:
            x_row = x_ptr + row * x0_64
            t_row = table_ptr + row * t0_64
            page_index = first + tl.arange(0, block_pages).to(tl.int64)
            live = page_index * page_size < end
            page = tl.load(t_row + page_index * t1_64, live, other=0).to(tl.int64)
            invalid = live & ((page < 0) | (page >= np64))
            # Write -inf group_pages at a time, rereading ids in the store
            # layout so registers stay compact even when nothing is written.
            if tl.max(invalid.to(tl.int32), axis=0) > 0:
                last = tl.minimum(
                    first + block_pages, (end + page_size - 1) // page_size
                )
                for group in range(first, last, group_pages):
                    index = group + tl.arange(0, group_pages).to(tl.int64)
                    held = tl.load(t_row + index * t1_64, index < last, other=0).to(
                        tl.int64
                    )
                    hole = (index < last) & ((held < 0) | (held >= np64))
                    column = index[:, None] * page_size + tl.arange(0, page_size)[
                        None, :
                    ].to(tl.int64)
                    tl.store(
                        x_row + column,
                        float("-inf"),
                        hole[:, None] & (column < end),
                    )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def mask_invalid_table_pages(values, lengths, table, pages, page_size, invalid_flag):
    """Set logits of invalid pages in [0, length) to -inf in place per row.

    Row ``r`` scored its history through ``table[r]`` (paged scoring). Any page
    outside ``[0, pages)`` is masked to ``-inf`` within ``[0, length)``,
    matching ``clean_logits_for_selection`` bitwise while leaving columns at or
    beyond ``length`` untouched. When ``invalid_flag`` is 0, a single persistent
    wave returns immediately without rescanning ``table``; when nonzero, the
    wave strides over ``(row, 1024-page chunk)`` tasks in parallel across SMs.

    Args:
        values: Score tensor ``[rows, >= width * page_size]`` with unit column
            stride, modified in place.
        lengths: Int32 ``[rows]`` visible sequence lengths.
        table: Integer ``[rows, width]`` logical-to-physical page table.
        pages: Total physical page count; valid pages are in ``[0, pages)``.
        page_size: Tokens per page.
        invalid_flag: 0D int32 tensor on ``values.device`` (from
            ``safe_metadata_with_invalid_flag``); 0 skips the table scan and
            nonzero runs the chunk-parallel mask.

    Returns:
        ``values`` after masking live invalid pages in place.
    """
    if (
        values.ndim != 2
        or values.stride(1) != 1
        or table.ndim != 2
        or values.shape[0] != lengths.numel()
        or table.shape[0] != values.shape[0]
        or values.shape[1] < table.shape[1] * page_size
    ):
        raise RuntimeError("DeepGEMM returned incompatible score geometry")
    if (
        invalid_flag.ndim != 0
        or invalid_flag.dtype != torch.int32
        or invalid_flag.device != values.device
    ):
        raise ValueError("invalid_flag must be a 0D int32 tensor on values.device")
    if values.shape[0] and table.shape[1]:
        enable_pdl = pdl_enabled()
        num_chunks = triton.cdiv(table.shape[1], 1024)
        total_tasks = values.shape[0] * num_chunks
        if values.device.type == "cpu":
            # Triton CPU interpreter tests have no GPU SMs to query.
            num_programs = min(total_tasks, 4)
        else:
            num_programs = min(total_tasks, current_platform().sm_count)
        _mask_invalid_table_pages[(num_programs,)](
            values,
            lengths,
            table,
            invalid_flag,
            num_chunks,
            total_tasks,
            values.stride(0),
            lengths.stride(0),
            table.stride(0),
            table.stride(1),
            table.shape[1],
            pages,
            page_size,
            1024,
            max(1, 1024 // page_size),
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return values


@triton.jit(
    do_not_specialize=["L0", "O0", "N", "CAP"],
    do_not_specialize_on_alignment=["OFFSET"],
)
def _dense_ranges(L, OFFSET, START, END, L0, O0, N, CAP, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    length = tl.load(L + row * L0, row < N, other=0)
    origin = tl.load(OFFSET + row * O0, row < N, other=0)
    begin = tl.maximum(origin, 0).to(tl.int32)
    span = tl.minimum(tl.maximum(length, 0), CAP).to(tl.int32)
    tl.store(START + row, begin, row < N)
    tl.store(END + row, begin + span, row < N)


def dense_ranges(lengths, capacity, offsets=None):
    """Exclusive [start, end) into packed keys; offsets default to 0 (one history)."""
    starts = torch.empty(lengths.shape, dtype=torch.int32, device=lengths.device)
    ends = torch.empty_like(starts)
    if lengths.numel():
        packed = offsets
        packed_stride = 0
        if packed is None:
            packed = torch.zeros(1, dtype=torch.int32, device=lengths.device)
        else:
            packed_stride = packed.stride(0)
        _dense_ranges[(triton.cdiv(lengths.numel(), 256),)](
            lengths,
            packed,
            starts,
            ends,
            lengths.stride(0),
            packed_stride,
            lengths.numel(),
            capacity,
            256,
            num_warps=4,
        )
    return starts, ends


@triton.jit
def _candidate_scores_kernel(
    Logits,
    Cands,
    Out,
    WIDTH,
    COLUMNS,
    L0,
    L1,
    C0,
    C1,
    O0,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    keep = col < COLUMNS
    block = tl.load(Cands + token * C0 + (col // 8) * C1, keep, other=-1).to(tl.int64)
    row = block * 8 + col % 8
    live = keep & (block >= 0) & (row < WIDTH)
    score = tl.load(Logits + token * L0 + row * L1, live, other=-float("inf"))
    tl.store(Out + token * O0 + col, score, keep)


def candidate_scores(logits, candidates):
    """Gather each query's candidate-block scores into one compact row.

    Args:
        logits: FP32 [tokens, width] scores addressed by row id.
        candidates: Int [tokens, blocks] request-local block ids, -1 padded.

    Returns:
        FP32 [tokens, blocks * 8] scores in candidate order. A null block or a
        row past ``width`` scores -inf, so it loses to any live row. Column
        ``c`` holds row ``candidates[:, c // 8] * 8 + c % 8``; the caller maps
        winners back with that identity rather than materializing the ids.
    """
    tokens, width = logits.shape
    columns = candidates.shape[1] * 8
    out = torch.empty((tokens, columns), dtype=logits.dtype, device=logits.device)
    if tokens and columns:
        _candidate_scores_kernel[(tokens, triton.cdiv(columns, 512))](
            logits,
            candidates,
            out,
            width,
            columns,
            *logits.stride(),
            *candidates.stride(),
            out.stride(0),
            BLOCK=512,
            num_warps=4,
        )
    return out


@triton.jit(
    do_not_specialize=["X0", "X1", "L0", "S0", "W", "SW", "alignment"],
    do_not_specialize_on_alignment=["X", "L"],
)
def _prepare_dense(
    X,
    L,
    S,
    E,
    X0,
    X1,
    L0,
    S0,
    W,
    SW,
    alignment,
    B: tl.constexpr,
    full_width: tl.constexpr,
    contiguous_x: tl.constexpr,
    aligned_16b: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    num_tiles = tl.num_programs(1).to(tl.int64)
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), W)
    end64 = end.to(tl.int64)
    sw64 = SW.to(tl.int64)
    if full_width:
        stop = sw64
    else:
        # Native selection may prefetch the final aligned segment before
        # masking, so only live columns and that tail segment need writing.
        align64 = alignment.to(tl.int64)
        stop = tl.minimum(tl.cdiv(end64, align64) * align64, sw64)
    x_row = X + row * X0
    s_row = S + row * S0
    step = num_tiles * B
    raw_offs = tl.arange(0, B)
    for start in range(tile * B, stop, step):
        pos = start + raw_offs
        s_ptr = s_row + pos
        if aligned_16b:
            s_ptr = tl.max_contiguous(tl.multiple_of(s_ptr, 16), B)
        if start + B <= end64:
            if contiguous_x:
                x_ptr = x_row + pos
                if aligned_16b:
                    x_ptr = tl.max_contiguous(tl.multiple_of(x_ptr, 16), B)
                value = tl.load(x_ptr, eviction_policy="evict_first")
            else:
                value = tl.load(x_row + pos * X1, eviction_policy="evict_first")
            tl.store(s_ptr, value, eviction_policy="evict_first")
        elif start < end64:
            if contiguous_x:
                x_ptr = x_row + pos
                if aligned_16b:
                    x_ptr = tl.max_contiguous(tl.multiple_of(x_ptr, 16), B)
                value = tl.load(
                    x_ptr,
                    pos < end64,
                    other=-float("inf"),
                    eviction_policy="evict_first",
                )
            else:
                value = tl.load(
                    x_row + pos * X1,
                    pos < end64,
                    other=-float("inf"),
                    eviction_policy="evict_first",
                )
            if start + B <= stop:
                tl.store(s_ptr, value, eviction_policy="evict_first")
            else:
                tl.store(s_ptr, value, pos < stop, eviction_policy="evict_first")
        else:
            neg_inf = tl.full((B,), -float("inf"), tl.float32).to(S.dtype.element_ty)
            if start + B <= stop:
                tl.store(s_ptr, neg_inf, eviction_policy="evict_first")
            else:
                tl.store(s_ptr, neg_inf, pos < stop, eviction_policy="evict_first")
    if tile == 0:
        tl.store(E + row, end)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["X0", "X1", "L0", "S0", "W", "SW"],
)
def _reduce_blocks(
    X,
    L,
    S,
    E,
    X0,
    X1,
    L0,
    S0,
    W,
    SW,
    BLOCK_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    PIN_NEWEST: tl.constexpr,
    FULL_WIDTH: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    B: tl.constexpr,
    contiguous_pow2: tl.constexpr,
    aligned_16b: tl.constexpr,
    vec_align: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    num_tiles = tl.num_programs(1).to(tl.int64)
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), W)
    count = tl.cdiv(end, BLOCK_SIZE)
    if FULL_WIDTH:
        stop = SW
    else:
        # Native selection may prefetch the final aligned segment before masking.
        stop = tl.cdiv(count, ALIGNMENT) * ALIGNMENT
    x_stride = tl.multiple_of(X0, vec_align) if aligned_16b else X0
    s_stride = tl.multiple_of(S0, vec_align) if aligned_16b else S0
    x_row = X + row * x_stride
    s_row = S + row * s_stride
    newest_block = (end - 1) // BLOCK_SIZE
    step = num_tiles * B
    if contiguous_pow2:
        raw_flat = tl.arange(0, B * BLOCK_SIZE)
        flat_offs = (
            tl.max_contiguous(tl.multiple_of(raw_flat, vec_align), B * BLOCK_SIZE)
            if aligned_16b
            else raw_flat
        )
        blk_offs = tl.arange(0, B)
        full_blocks = end // BLOCK_SIZE
        for start in range(tile * B, stop, step):
            block = start + blk_offs
            base_pos = (
                tl.multiple_of(start * BLOCK_SIZE, vec_align)
                if aligned_16b
                else start * BLOCK_SIZE
            )
            position = base_pos + flat_offs
            if start + B <= full_blocks:
                value = tl.load(x_row + position, eviction_policy="evict_first")
            else:
                value = tl.load(
                    x_row + position,
                    position < end,
                    other=-float("inf"),
                    eviction_policy="evict_first",
                )
            # torch.amax propagates NaNs, including in the pinned newest block.
            if BLOCK_SIZE == 1:
                scores = value
            else:
                scores = tl.max(
                    tl.reshape(value, (B, BLOCK_SIZE)),
                    axis=1,
                    propagate_nan=tl.PropagateNan.ALL,
                )
            if PIN_NEWEST:
                scores = tl.where(
                    (end > 0) & (block == newest_block) & (scores > -float("inf")),
                    float("inf"),
                    scores,
                )
            tl.store(s_row + block, scores, block < stop)
    else:
        lane = tl.arange(0, GROUP)
        for start in range(tile * B, stop, step):
            block = start + tl.arange(0, B)
            position = block[:, None] * BLOCK_SIZE + lane[None, :]
            value = tl.load(
                x_row + position * X1,
                (position < end) & (lane[None, :] < BLOCK_SIZE),
                other=-float("inf"),
            )
            # torch.amax propagates NaNs, including in the pinned newest block.
            scores = tl.max(value, axis=1, propagate_nan=tl.PropagateNan.ALL)
            if PIN_NEWEST:
                scores = tl.where(
                    (end > 0) & (block == newest_block) & (scores > -float("inf")),
                    float("inf"),
                    scores,
                )
            tl.store(s_row + block, scores, block < stop)
    if tile == 0:
        tl.store(E + row, count)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["C0", "C1", "L0", "N", "W", "X0", "X1", "SW"],
)
def _normalize_candidates(
    C,
    L,
    O,
    E,
    C0,
    C1,
    L0,
    N,
    W,
    X,
    S,
    X0,
    X1,
    SW,
    GATHER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, B)
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), W)
    candidate = tl.load(C + row * C0 + i * C1, i < N, other=-1)
    count = (end + BLOCK_SIZE - 1) // BLOCK_SIZE
    candidate = tl.where(
        (candidate >= 0) & (candidate < count), candidate, 2147483647
    ).to(tl.int32)
    previous = tl.gather(candidate, tl.maximum(i - 1, 0), axis=0)
    if tl.sum((candidate < previous).to(tl.int32), axis=0) != 0:
        candidate = tl.sort(candidate, descending=False)
    previous = tl.gather(candidate, tl.maximum(i - 1, 0), axis=0)
    valid = (candidate != 2147483647) & ((i == 0) | (candidate != previous))
    tl.store(O + row * N + i, tl.where(valid, candidate, -1), i < N)
    span = i * BLOCK_SIZE + tl.minimum(BLOCK_SIZE, end - candidate * BLOCK_SIZE)
    tl.store(E + row, tl.max(tl.where(valid, span, 0), axis=0))
    if GATHER:
        lane = tl.arange(0, BLOCK_SIZE)
        position = tl.where(valid, candidate, 0)[:, None] * BLOCK_SIZE + lane[None, :]
        value = tl.load(
            X + row * X0 + position * X1,
            valid[:, None] & (i[:, None] < N) & (position < end),
            other=-float("inf"),
        )
        offset = i[:, None] * BLOCK_SIZE + lane[None, :]
        tl.store(S + row * SW + offset, value, offset < SW)


@triton.jit(
    do_not_specialize=["X0", "X1", "L0", "S0", "W", "NC", "SW"],
)
def _gather_candidates(
    X,
    L,
    C,
    S,
    X0,
    X1,
    L0,
    S0,
    W,
    NC,
    SW,
    BLOCK_SIZE: tl.constexpr,
    B: tl.constexpr,
):
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i = tile * B + tl.arange(0, B)
    candidate = tl.load(C + row * NC + i // BLOCK_SIZE, i < NC * BLOCK_SIZE, other=-1)
    position = candidate * BLOCK_SIZE + i % BLOCK_SIZE
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), W)
    valid = (candidate >= 0) & (position < end) & (i < NC * BLOCK_SIZE)
    value = tl.load(X + row * X0 + position * X1, valid, other=-float("inf"))
    tl.store(S + row * S0 + i, value, i < SW)


@triton.jit(
    do_not_specialize=["I0", "S0", "NC", "K", "W"],
)
def _finish_selection(
    I,
    S,
    E,
    C,
    O,
    I0,
    S0,
    NC,
    K,
    W,
    BLOCK_SIZE: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    POSITION_SORT: tl.constexpr,
    B: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, B)
    selected = tl.load(I + row * I0 + i, i < K, other=-1)
    end = tl.load(E + row)
    valid = (i < K) & (selected >= 0) & (selected < end)
    score = tl.load(S + row * S0 + selected, valid, other=-float("inf"))
    valid &= score > -float("inf")
    position = selected
    if HAS_CANDIDATES:
        candidate = tl.load(C + row * NC + selected // BLOCK_SIZE, valid, other=-1)
        position = candidate * BLOCK_SIZE + selected % BLOCK_SIZE
        valid &= (candidate >= 0) & (position < W)
    position = tl.where(valid, position, 2147483647)
    if POSITION_SORT:
        position = tl.sort(position, descending=False)
    tl.store(O + row * K + i, tl.where(position != 2147483647, position, -1), i < K)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["COUNT", "WIDTH", "L0"],
)
def _clamp_selection_ends(L, E, COUNT, WIDTH, L0, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.load(L + row * L0, row < COUNT, other=0)
    tl.store(E + row, tl.minimum(tl.maximum(value, 0), WIDTH), row < COUNT)


def _prepare_dense_vec_params(
    logits: torch.Tensor,
    scores: torch.Tensor,
    tile_cols: int,
) -> tuple[bool, bool]:
    """Compute vectorization flags for ``_prepare_dense``.

    Args:
        logits: 2D input score tensor ``[rows, width]``.
        scores: 2D output score tensor ``[rows, stride]``.
        tile_cols: Number of columns processed per tile iteration.

    Returns:
        Tuple ``(contiguous_x, aligned_16b)`` controlling the 1D vectorized
        copy path and its 16-byte alignment hints.
    """
    contiguous_x = logits.stride(1) == 1
    elem_bytes = logits.element_size()
    vec_align = max(1, 16 // elem_bytes)
    aligned_16b = (
        contiguous_x
        and (logits.stride(0) * elem_bytes) % 16 == 0
        and logits.stride(0) % vec_align == 0
        and logits.data_ptr() % 16 == 0
        and (scores.stride(0) * scores.element_size()) % 16 == 0
        and scores.stride(0) % vec_align == 0
        and scores.data_ptr() % 16 == 0
        and tile_cols % vec_align == 0
    )
    return contiguous_x, aligned_16b


def _launch_prepare_dense(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    alignment: int,
    *,
    full_width: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate aligned score storage and launch ``_prepare_dense``.

    Args:
        logits: 2D input score tensor ``[rows, width]``.
        lengths: 1D integer visible lengths ``[rows]``.
        alignment: Row-stride alignment in elements.
        full_width: When True, fill every padded column past ``end`` with
            ``-inf``; when False, initialize only through the final aligned
            live segment ``cdiv(end, alignment) * alignment``.

    Returns:
        Tuple ``(scores, ends)`` of aligned scores ``[rows, stride]`` and
        clamped int32 exclusive row ends ``[rows]``.
    """
    rows, width = logits.shape
    stride = (width + alignment - 1) // alignment * alignment
    scores = torch.empty((rows, stride), dtype=logits.dtype, device=logits.device)
    ends = torch.empty(rows, dtype=torch.int32, device=logits.device)
    if rows:
        tile_cols = 2048
        # Cap tiles per row on large batches to avoid spawning empty CTAs, while
        # keeping enough column tiles on small batches to saturate the device.
        max_tiles = min(65535, max(32, triton.cdiv(512, rows)))
        num_tiles = max(1, min(triton.cdiv(stride, tile_cols), max_tiles))
        contiguous_x, aligned_16b = _prepare_dense_vec_params(logits, scores, tile_cols)
        enable_pdl = pdl_enabled()
        kernel_launcher(_prepare_dense, (rows, num_tiles))(
            logits,
            lengths,
            scores,
            ends,
            logits.stride(0),
            logits.stride(1),
            lengths.stride(0),
            stride,
            width,
            stride,
            alignment,
            tile_cols,
            full_width,
            contiguous_x,
            aligned_16b,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return scores, ends


def prepare_native_dense_scores(logits, lengths, alignment):
    """Borrow aligned read-only logits; native exclusive ends enforce causality.

    Padded rows whose backing storage covers the final aligned segment avoid
    vector-load access beyond tensor storage without copying. Unaligned or
    strided inputs fall back to ``_prepare_dense`` with ``full_width=False``,
    writing only live columns and their final aligned segment. Unlike
    ``prepare_scores``, future score values beyond the final aligned live
    segment are unspecified and must never be accessed past the clamped ends.
    """
    rows, columns = logits.shape
    aligned_width = (columns + alignment - 1) // alignment * alignment
    needed = (
        0
        if rows == 0
        else logits.storage_offset() + (rows - 1) * logits.stride(0) + aligned_width
    )
    if (
        logits.stride(1) == 1
        and logits.stride(0) >= aligned_width
        and logits.stride(0) % alignment == 0
        and logits.data_ptr() % (alignment * logits.element_size()) == 0
        and needed * logits.element_size() <= logits.untyped_storage().nbytes()
    ):
        ends = torch.empty(rows, dtype=torch.int32, device=logits.device)
        if rows:
            _clamp_selection_ends[(triton.cdiv(rows, 256),)](
                lengths, ends, rows, columns, lengths.stride(0), 256
            )
        return logits, ends
    return _launch_prepare_dense(logits, lengths, alignment, full_width=False)


def _reduce_blocks_vec_params(
    logits: torch.Tensor,
    scores: torch.Tensor,
    block_size: int,
    group: int,
    tile_blocks: int,
) -> tuple[bool, bool, int]:
    """Compute vectorization flags for ``_reduce_blocks``.

    Args:
        logits: 2D input score tensor ``[rows, width]``.
        scores: 2D output block-score tensor ``[rows, stride]``.
        block_size: Logical number of tokens per candidate block.
        group: Power-of-two lane count covering ``block_size``.
        tile_blocks: Number of blocks processed per tile iteration.

    Returns:
        Tuple ``(contiguous_pow2, aligned_16b, vec_align)`` controlling the 1D
        vectorized load path and its 16-byte alignment hints.
    """
    contiguous_pow2 = logits.stride(1) == 1 and block_size == group
    elem_bytes = logits.element_size()
    vec_align = max(1, 16 // elem_bytes)
    aligned_16b = (
        contiguous_pow2
        and (logits.stride(0) * elem_bytes) % 16 == 0
        and logits.data_ptr() % 16 == 0
        and (scores.stride(0) * scores.element_size()) % 16 == 0
        and scores.data_ptr() % 16 == 0
        and (tile_blocks * block_size) % vec_align == 0
        and scores.stride(0) % vec_align == 0
    )
    return contiguous_pow2, aligned_16b, vec_align


def prepare_native_block_scores(logits, lengths, block_size, alignment):
    """Return block maxima/newest pin and clamped native exclusive ends.

    Preserves ``logits.dtype`` for BF16/FP32 inputs (max and ``+inf``/``-inf``
    pinning are exact in BF16, avoiding FP32 widening and letting native
    selection run its BF16 Top-K). Rows have ``alignment``-element padding.
    Only live blocks and their final aligned segment are initialized; native
    consumers must honor the ends. Rows split over enough programs to fill the
    GPU, which shortens the longest per-program loop when a batch mixes short
    and long contexts.
    """
    width = logits.shape[1]
    logical_width = (width + block_size - 1) // block_size
    stride = (logical_width + alignment - 1) // alignment * alignment
    out_dtype = (
        logits.dtype
        if logits.dtype in (torch.float32, torch.bfloat16)
        else torch.float32
    )
    scores = torch.empty(
        (logits.shape[0], stride), dtype=out_dtype, device=logits.device
    )
    ends = torch.empty(logits.shape[0], dtype=torch.int32, device=logits.device)
    if logits.shape[0]:
        enable_pdl = pdl_enabled()
        group = triton.next_power_of_2(block_size)
        tile_blocks = max(16, min(512, 2048 // group))
        contiguous_pow2, aligned_16b, vec_align = _reduce_blocks_vec_params(
            logits, scores, block_size, group, tile_blocks
        )
        # A row's tiles stride over its programs, so the longest row sets the
        # kernel's time. Decode runs this beside the layer's FFN, whose expert
        # kernel needs every SM on every EP rank and so waits for the last
        # program. On NVIDIA GPUs, each program takes 4 of an SM's 64 warps (16
        # programs fill one wave). Short rows exit on their first tile check, so
        # budgeting two waves (32 * sm_count) gives long rows in uneven batches
        # more programs without inflating short-context launches. Other
        # platforms keep the previous 32 programs per row.
        platform = current_platform()
        if logits.is_cuda and platform.is_nvidia:
            num_sms = platform.sm_count
            max_tiles = max(1, triton.cdiv(stride, tile_blocks))
            num_tiles = min(max_tiles, triton.cdiv(32 * num_sms, logits.shape[0]))
        else:
            num_tiles = 32
        kernel_launcher(_reduce_blocks, (logits.shape[0], num_tiles))(
            logits,
            lengths,
            scores,
            ends,
            logits.stride(0),
            logits.stride(1),
            lengths.stride(0),
            stride,
            width,
            stride,
            block_size,
            group,
            True,
            False,
            alignment,
            tile_blocks,
            contiguous_pow2,
            aligned_16b,
            vec_align,
            enable_pdl=enable_pdl,
            num_warps=4,
            num_stages=2,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return scores, ends


def prepare_scores(logits, lengths, block_size, alignment, pin_newest):
    """Fuse causal masking/alignment, optionally block maxima and newest pin."""
    if block_size == 1 and not pin_newest:
        return _launch_prepare_dense(logits, lengths, alignment, full_width=True)
    width = logits.shape[1]
    logical_width = (width + block_size - 1) // block_size
    stride = (logical_width + alignment - 1) // alignment * alignment
    scores = torch.empty(
        (logits.shape[0], stride), dtype=torch.float32, device=logits.device
    )
    end = torch.empty(logits.shape[0], dtype=torch.int32, device=logits.device)
    enable_pdl = pdl_enabled()
    group = triton.next_power_of_2(block_size)
    tile_blocks = 128
    contiguous_pow2, aligned_16b, vec_align = _reduce_blocks_vec_params(
        logits, scores, block_size, group, tile_blocks
    )
    kernel_launcher(
        _reduce_blocks, (logits.shape[0], triton.cdiv(stride, tile_blocks))
    )(
        logits,
        lengths,
        scores,
        end,
        logits.stride(0),
        logits.stride(1),
        lengths.stride(0),
        stride,
        width,
        stride,
        block_size,
        group,
        pin_newest,
        True,
        alignment,
        tile_blocks,
        contiguous_pow2,
        aligned_16b,
        vec_align,
        enable_pdl=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return scores, end


def prepare_candidate_scores(logits, lengths, candidates, block_size, alignment):
    """Deduplicate candidate block IDs, then gather a bounded causal score table."""
    count = candidates.shape[1]
    normalized = torch.empty(
        (logits.shape[0], count), dtype=torch.int32, device=logits.device
    )
    end = torch.empty(logits.shape[0], dtype=torch.int32, device=logits.device)
    stride = (count * block_size + alignment - 1) // alignment * alignment
    scores = torch.empty(
        (logits.shape[0], stride), dtype=logits.dtype, device=logits.device
    )
    # Small candidate sets fit their scores in the normalization CTA. Larger
    # sets need the separate tiled gather to retain memory-level parallelism.
    fused_gather = (
        0 < count <= 512
        and block_size in (1, 2, 4, 8)
        and stride <= triton.next_power_of_2(count) * block_size
    )
    _normalize_candidates[(logits.shape[0],)](
        candidates,
        lengths,
        normalized,
        end,
        candidates.stride(0),
        candidates.stride(1),
        lengths.stride(0),
        count,
        logits.shape[1],
        logits,
        scores,
        logits.stride(0),
        logits.stride(1),
        stride,
        fused_gather,
        block_size,
        triton.next_power_of_2(count),
        num_warps=4 if fused_gather else 8,
    )
    if fused_gather:
        return scores, end, normalized
    _gather_candidates[(logits.shape[0], triton.cdiv(stride, 1024))](
        logits,
        lengths,
        normalized,
        scores,
        logits.stride(0),
        logits.stride(1),
        lengths.stride(0),
        stride,
        logits.shape[1],
        count,
        stride,
        block_size,
        1024,
    )
    return scores, end, normalized


def finish_selection(
    indices, scores, lengths, candidates, width, block_size, sort_positions
):
    """Filter masked native selections and return logical IDs with -1 padding.

    Selection width is runtime data; only its power-of-two tile specializes.
    """
    output = torch.empty(indices.shape, dtype=torch.int32, device=indices.device)
    enable_pdl = pdl_enabled()
    kernel_launcher(_finish_selection, (indices.shape[0],))(
        indices,
        scores,
        lengths,
        candidates if candidates is not None else indices,
        output,
        indices.stride(0),
        scores.stride(0),
        candidates.shape[1] if candidates is not None else 0,
        indices.shape[1],
        width,
        block_size,
        candidates is not None,
        sort_positions,
        triton.next_power_of_2(indices.shape[1]),
        enable_pdl=enable_pdl,
        num_warps=8,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return output


@triton.jit(
    do_not_specialize=["selected_stride", "candidate_stride", "K", "C"],
    do_not_specialize_on_alignment=["Lengths", "BlockLengths"],
)
def _write_selection(
    Selected,
    Candidates,
    Rows,
    Lengths,
    Blocks,
    BlockLengths,
    selected_stride,
    candidate_stride,
    K,
    C,
    ROW_BLOCK: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    k = tl.arange(0, ROW_BLOCK)
    ids = tl.load(Selected + row * selected_stride + k, k < K, other=-1)
    tl.store(Rows + row * K + k, ids, k < K)
    tl.store(Lengths + row, tl.sum((ids >= 0).to(tl.int32)))
    count = tl.full((), 0, tl.int32)
    if C:
        c = tl.arange(0, CANDIDATE_BLOCK)
        candidates = tl.load(Candidates + row * candidate_stride + c, c < C, other=-1)
        count = tl.sum((candidates >= 0).to(tl.int32))
        # Candidate IDs have no score ordering contract. Publish ascending
        # positions, with invalid IDs in the trailing suffix.
        candidates = tl.sort(tl.where(candidates >= 0, candidates, 2147483647))
        candidates = tl.where(candidates == 2147483647, -1, candidates)
        tl.store(Blocks + row * C + c, candidates, c < C)
    tl.store(BlockLengths + row, count)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def write_selection(selected, candidates, out):
    """Copy logical selections and count valid IDs in caller-owned output tiles.

    Selection and candidate widths are runtime data; only their power-of-two
    tiles specialize.
    """
    rows, lengths, blocks, block_lengths = out
    if selected.shape[0] == 0:
        return
    enable_pdl = pdl_enabled()
    kernel_launcher(_write_selection, (selected.shape[0],))(
        selected,
        candidates if candidates is not None else selected,
        rows,
        lengths,
        blocks,
        block_lengths,
        selected.stride(0),
        candidates.stride(0) if candidates is not None else 0,
        rows.shape[1],
        blocks.shape[1],
        triton.next_power_of_2(rows.shape[1]),
        triton.next_power_of_2(max(1, blocks.shape[1])),
        enable_pdl=enable_pdl,
        num_warps=8,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit
def _finished_ids(
    I,
    S,
    E,
    C,
    row,
    i,
    I0,
    S0,
    NC,
    K,
    W,
    BLOCK_SIZE: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    SHORT_ROWS_UNSCORED: tl.constexpr,
):
    # _finish_selection's filter and position sort for one row, returning the
    # IDs it stores: valid positions ascending, then -1.
    end = tl.load(E + row)
    if SHORT_ROWS_UNSCORED:
        # Sparse scoring left pools that fit K unwritten; the dropped candidate
        # mask scored them 0.0, which selects the whole pool [0, end). Take it
        # without reading those logits or the selector's picks for them.
        short = end <= K
        selected = tl.load(I + row * I0 + i, (i < K) & (end > K), other=-1)
        selected = tl.where(short, i, selected)
        valid = (i < K) & (selected >= 0) & (selected < end)
        score = tl.load(S + row * S0 + selected, valid & (end > K), other=-float("inf"))
        valid &= short | (score > -float("inf"))
    else:
        selected = tl.load(I + row * I0 + i, i < K, other=-1)
        valid = (i < K) & (selected >= 0) & (selected < end)
        score = tl.load(S + row * S0 + selected, valid, other=-float("inf"))
        valid &= score > -float("inf")
    position = selected
    if HAS_CANDIDATES:
        candidate = tl.load(C + row * NC + selected // BLOCK_SIZE, valid, other=-1)
        position = candidate * BLOCK_SIZE + selected % BLOCK_SIZE
        valid &= (candidate >= 0) & (position < W)
    position = tl.where(valid, position, 2147483647)
    position = tl.sort(position, descending=False)
    return tl.where(position != 2147483647, position, -1)


@triton.jit(
    do_not_specialize=[
        "I0",
        "S0",
        "NC",
        "K",
        "W",
        "J0",
        "T0",
        "CK",
        "TR",
        "TC",
        "TS0",
        "TS1",
        "PAGES",
    ],
    do_not_specialize_on_alignment=["Lengths", "BlockLengths", "P", "Req", "Table"],
)
def _finish_write_selection(
    I,
    S,
    E,
    C,
    Rows,
    Lengths,
    J,
    T,
    F,
    Blocks,
    BlockLengths,
    Slots,
    P,
    Req,
    Table,
    I0,
    S0,
    NC,
    K,
    W,
    J0,
    T0,
    CK,
    TR,
    TC,
    TS0,
    TS1,
    PAGES,
    BLOCK_SIZE: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    SHORT_ROWS_UNSCORED: tl.constexpr,
    POOL: tl.constexpr,
    SLOTS: tl.constexpr,
    RATIO: tl.constexpr,
    PS: tl.constexpr,
    RS: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    POOL_BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    # Program (row, 0) finishes the row picks; (row, 1) the candidate-block
    # picks of a pass that sources a pool, concurrently.
    row = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 0:
        i = tl.arange(0, ROW_BLOCK)
        ids = _finished_ids(
            I,
            S,
            E,
            C,
            row,
            i,
            I0,
            S0,
            NC,
            K,
            W,
            BLOCK_SIZE,
            HAS_CANDIDATES,
            SHORT_ROWS_UNSCORED,
        )
        tl.store(Rows + row * K + i, ids, i < K)
        tl.store(Lengths + row, tl.sum((ids >= 0).to(tl.int32)))
        if SLOTS:
            # _global_slots_kernel's causality bound and page lookup.
            pos = tl.load(P + row * PS)
            req = tl.load(Req + row * RS)
            raw = tl.where(
                (ids >= 0) & (ids < (pos + 1) // RATIO),
                ids.to(tl.int64) * RATIO,
                -1,
            )
            slots = resolve_group_slot(
                Table, raw, req, TR, TC, TS0, TS1, 64, RATIO, 1, PAGES
            )
            tl.store(Slots + row * K + i, slots, i < K)
        if not POOL:
            # A pass that sources no candidates still owes empty pool counts.
            tl.store(BlockLengths + row, tl.full((), 0, tl.int32))
    if POOL:
        if tl.program_id(1) == 1:
            c = tl.arange(0, POOL_BLOCK)
            # Candidate IDs carry no score order; publish them ascending.
            ids = _finished_ids(J, T, F, J, row, c, J0, T0, 0, CK, 0, 1, False, False)
            tl.store(Blocks + row * CK + c, ids, c < CK)
            tl.store(BlockLengths + row, tl.sum((ids >= 0).to(tl.int32)))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def finish_write_selection(rows, pool, out, slots, short_rows_unscored):
    """Finish native picks straight into caller-owned selection outputs.

    One launch replaces finish_selection, write_selection and global_slots.

    Args:
        rows: (indices, scores, ends, candidates, width, block_size) row picks,
            as finish_selection takes them; rows are position-sorted.
        pool: (indices, scores, ends) candidate-block picks of a pass that
            sources candidates, or None. Without a pool, blocks must have no
            columns and the block counts are zeroed.
        out: Contiguous int32 (rows [N, K], lengths [N], blocks [N, CK],
            block lengths [N]) tiles, with K and CK the pick widths.
        slots: SelectionSlots for these N rows, or None for no slots.
        short_rows_unscored: True when rows whose end is at most K were not
            scored (sparse scoring with skip_score_topk = K): such rows select
            their whole [0, end) without reading scores or picks. Their logits
            may be uninitialized; DeepSelect skips its NaN check for them.

    Bit-identical to write_selection of finish_selection(*rows, True) and
    finish_selection(*pool, None, pool scores width, 8, False), followed by
    global_slots of the written rows into slots.out; with
    short_rows_unscored, to that composition run on the logits after
    _mask_candidate_logits. Pool IDs come out ascending either way, since
    write_selection sorts them.
    """
    indices, scores, ends, candidates, width, block_size = rows
    row_ids, lengths, blocks, block_lengths = out
    n, k = indices.shape
    pool_indices, pool_scores, pool_ends = pool if pool is not None else (None,) * 3
    pool_k = pool_indices.shape[1] if pool is not None else 0
    if (
        row_ids.shape != (n, k)
        or lengths.shape != (n,)
        or blocks.shape != (n, pool_k)
        or block_lengths.shape != (n,)
        or not all(t.is_contiguous() for t in out)
        or (pool is not None and (pool_k == 0 or pool_indices.shape[0] != n))
        or (slots is not None and slots.out.shape != (n, k))
        or (slots is not None and not slots.out.is_contiguous())
    ):
        raise ValueError("selection outputs disagree with the picks they finish")
    if n == 0:
        return
    table = slots.table if slots is not None else indices
    enable_pdl = pdl_enabled()
    kernel_launcher(_finish_write_selection, (n, 1 if pool is None else 2))(
        indices,
        scores,
        ends,
        candidates if candidates is not None else indices,
        row_ids,
        lengths,
        pool_indices if pool is not None else indices,
        pool_scores if pool is not None else scores,
        pool_ends if pool is not None else ends,
        blocks,
        block_lengths,
        slots.out if slots is not None else row_ids,
        slots.positions if slots is not None else ends,
        slots.requests if slots is not None else ends,
        table,
        indices.stride(0),
        scores.stride(0),
        candidates.shape[1] if candidates is not None else 0,
        k,
        width,
        pool_indices.stride(0) if pool is not None else 0,
        pool_scores.stride(0) if pool is not None else 0,
        pool_k,
        *(table.shape if slots is not None else (0, 0)),
        *(table.stride() if slots is not None else (0, 0)),
        slots.pages if slots is not None else 0,
        block_size,
        candidates is not None,
        short_rows_unscored,
        pool is not None,
        slots is not None,
        slots.ratio if slots is not None else 1,
        slots.positions.stride(0) if slots is not None else 1,
        slots.requests.stride(0) if slots is not None else 1,
        triton.next_power_of_2(k),
        triton.next_power_of_2(pool_k) if pool is not None else 1,
        enable_pdl=enable_pdl,
        num_warps=8,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(
    do_not_specialize=["indices_stride", "scores_stride", "pool_k"],
    do_not_specialize_on_alignment=[
        "ends_ptr",
        "blocks_ptr",
        "block_lengths_ptr",
    ],
)
def _finish_write_candidates(
    indices_ptr,
    scores_ptr,
    ends_ptr,
    blocks_ptr,
    block_lengths_ptr,
    indices_stride,
    scores_stride,
    pool_k,
    pool_block: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, pool_block)
    # Candidate IDs carry no score order; publish them ascending.
    ids = _finished_ids(
        indices_ptr,
        scores_ptr,
        ends_ptr,
        indices_ptr,
        row,
        col,
        indices_stride,
        scores_stride,
        0,
        pool_k,
        0,
        1,
        False,
        False,
    )
    tl.store(blocks_ptr + row * pool_k + col, ids, col < pool_k)
    tl.store(block_lengths_ptr + row, tl.sum((ids >= 0).to(tl.int32)))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def finish_write_candidates(
    pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    blocks: torch.Tensor,
    block_lengths: torch.Tensor,
) -> None:
    """Finish candidate-block picks straight into caller-owned outputs.

    Bit-identical to the candidate-pool branch of ``finish_write_selection``,
    allowing candidate-block extraction to run asynchronously after row picks
    and physical slots have already been published.

    Args:
        pool: Tuple ``(indices, scores, ends)`` of candidate-block picks with
            ``indices`` int32 ``[rows, pool_k]``, ``scores`` BF16/FP32
            ``[rows, width]``, and ``ends`` int32 ``[rows]``.
        blocks: Contiguous int32 ``[rows, pool_k]`` destination for ascending
            candidate block IDs padded with ``-1``.
        block_lengths: Contiguous int32 ``[rows]`` destination for valid
            candidate block counts.
    """
    pool_indices, pool_scores, pool_ends = pool
    n, pool_k = pool_indices.shape
    if (
        pool_k == 0
        or blocks.shape != (n, pool_k)
        or block_lengths.shape != (n,)
        or not blocks.is_contiguous()
        or not block_lengths.is_contiguous()
    ):
        raise ValueError("candidate outputs disagree with the picks they finish")
    if n == 0:
        return
    enable_pdl = pdl_enabled()
    kernel_launcher(_finish_write_candidates, (n,))(
        pool_indices,
        pool_scores,
        pool_ends,
        blocks,
        block_lengths,
        pool_indices.stride(0),
        pool_scores.stride(0),
        pool_k,
        pool_block=triton.next_power_of_2(pool_k),
        enable_pdl=enable_pdl,
        num_warps=8,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(
    do_not_specialize=[
        "BS",
        "ACTUAL",
        "EXTENDS",
        "TOKENS",
        "SW_ROWS",
        "SW_COLS",
        "SW_RS",
        "SW_CS",
        "SW_PAGES",
        "TAIL_ROWS",
        "TAIL_COLS",
        "TAIL_RS",
        "TAIL_CS",
        "TAIL_PAGES",
    ]
)
def _decode_rows_kernel(
    Seq,
    Req,
    Positions,
    Requests,
    Lengths,
    PoolRows,
    Indptr,
    BS,
    TOKENS,
    ACTUAL,
    EXTENDS,
    RAGGED: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
    Swa=None,
    SwaWrite=None,
    SwaRead=None,
    WindowLen=None,
    Rope=None,
    Tail=None,
    Active=None,
    PairPositions=None,
    PairRequests=None,
    Previous=None,
    TailRead=None,
    TailWrite=None,
    SW_ROWS=0,
    SW_COLS=0,
    SW_RS=0,
    SW_CS=0,
    SW_PAGES=0,
    TAIL_ROWS=0,
    TAIL_COLS=0,
    TAIL_RS=0,
    TAIL_CS=0,
    TAIL_PAGES=0,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    token = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    row = token // WIDTH
    offset = token % WIDTH
    if RAGGED:
        # Upper-bound search skips empty padded request intervals. All bounds
        # stay on device and vary between replays of the same physical graph.
        lo = tl.full((BLOCK,), 0, tl.int64)
        hi = tl.full((BLOCK,), BS + 1, tl.int64)
        while tl.sum((lo < hi).to(tl.int32), 0) > 0:
            mid = (lo + hi) // 2
            boundary = tl.load(Indptr + mid, mid <= BS, 2147483647)
            right = boundary <= token
            active = lo < hi
            lo = tl.where(active & right, mid + 1, lo)
            hi = tl.where(active & ~right, mid, hi)
        row = lo - 1
        begin = tl.load(Indptr + row, (row >= 0) & (row < ACTUAL), 0)
        offset = token - begin
    valid_request = (row >= EXTENDS) & (row < ACTUAL)
    length = tl.load(Seq + row, valid_request, other=0).to(tl.int64)
    position = tl.maximum(length, WIDTH) - WIDTH + offset
    tl.store(Positions + token, tl.where(valid_request, position, -1), token < TOKENS)
    tl.store(Requests + token, tl.where(valid_request, row, -1), token < TOKENS)

    if Swa is not None:
        pos = tl.where(valid_request, position, -1)
        req = tl.where(valid_request, row, -1)
        lane = tl.arange(0, 128)
        wanted = tl.maximum(pos - 127, 0)[:, None] + lane[None, :]
        wanted = tl.where(wanted <= pos[:, None], wanted, -1)
        read = resolve_group_slot(
            Swa,
            wanted,
            req[:, None],
            SW_ROWS,
            SW_COLS,
            SW_RS,
            SW_CS,
            64,
            1,
            1,
            SW_PAGES,
        )
        write = resolve_group_slot(
            Swa, pos, req, SW_ROWS, SW_COLS, SW_RS, SW_CS, 64, 1, 1, SW_PAGES
        )
        tl.store(
            SwaRead + token[:, None] * 128 + lane[None, :],
            read,
            token[:, None] < TOKENS,
        )
        tl.store(SwaWrite + token, write, token < TOKENS)
        tl.store(
            WindowLen + token, tl.minimum(tl.maximum(pos + 1, 0), 128), token < TOKENS
        )
        tl.store(Rope + token, tl.maximum(pos, 0), token < TOKENS)

        active = (pos >= 0) & ((pos % 2) == 1)
        pair = tl.where(active, pos - 1, -1)
        pair_req = tl.where(active, req, -1)
        # Consecutive rows within one request share a predecessor even when
        # the packed prefix crosses a tile boundary.
        previous = tl.where(active & (offset > 0), token - 1, -1)
        tail_read = resolve_group_slot(
            Tail,
            pair,
            pair_req,
            TAIL_ROWS,
            TAIL_COLS,
            TAIL_RS,
            TAIL_CS,
            2,
            1,
            1,
            TAIL_PAGES,
        )
        tail_write = resolve_group_slot(
            Tail, pos, req, TAIL_ROWS, TAIL_COLS, TAIL_RS, TAIL_CS, 2, 1, 1, TAIL_PAGES
        )
        tl.store(Active + token, active, token < TOKENS)
        tl.store(PairPositions + token, pair, token < TOKENS)
        tl.store(PairRequests + token, pair_req, token < TOKENS)
        tl.store(Previous + token, previous, token < TOKENS)
        tl.store(TailRead + token, tail_read, token < TOKENS)
        tl.store(TailWrite + token, tail_write, token < TOKENS)

    # Request vectors have their own extent; clear them even when graph token
    # capacity is smaller than the padded request capacity.
    live_request = token < ACTUAL
    length = tl.load(Seq + token, live_request, other=0).to(tl.int64)
    length = tl.where(live_request, tl.maximum(length, WIDTH), 0)
    if RAGGED:
        begin = tl.load(Indptr + token, token < BS, 0)
        end = tl.load(Indptr + token + 1, token < BS, 0)
        length = tl.where(live_request, length - WIDTH + end - begin, 0)
    pool = tl.load(Req + token, live_request, other=-1)
    tl.store(Lengths + token, length, token < BS)
    tl.store(PoolRows + token, pool, token < BS)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_decode_rows",
    name="triton_dsv41_decode_rows",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def decode_rows(
    seq_lens,
    request_pool_indices,
    positions,
    requests,
    lengths,
    pool_rows,
    actual_bs,
    num_extends,
    width,
    query_start_loc,
    *,
    cache_addresses=None,
):
    """Refresh request vectors and packed token coordinates, including padding."""
    extent = max(positions.numel(), lengths.numel())
    if extent:
        enable_pdl = pdl_enabled()
        address_args = {}
        block = 256
        if cache_addresses is not None:
            plan = cache_addresses
            swa, tail = plan.swa_table, plan.tail_table
            active, pair_pos, pair_req, previous, tail_read, tail_write = (
                plan.compressor
            )
            address_args = dict(
                Swa=swa,
                SwaWrite=plan.swa_write,
                SwaRead=plan.swa_read,
                WindowLen=plan.swa_lens,
                Rope=plan.rope_positions,
                Tail=tail,
                Active=active,
                PairPositions=pair_pos,
                PairRequests=pair_req,
                Previous=previous,
                TailRead=tail_read,
                TailWrite=tail_write,
                SW_ROWS=swa.shape[0],
                SW_COLS=swa.shape[1],
                SW_RS=swa.stride(0),
                SW_CS=swa.stride(1),
                SW_PAGES=plan.swa_pages,
                TAIL_ROWS=tail.shape[0],
                TAIL_COLS=tail.shape[1],
                TAIL_RS=tail.stride(0),
                TAIL_CS=tail.stride(1),
                TAIL_PAGES=plan.tail_pages,
            )
            block = 16
        _decode_rows_kernel[(triton.cdiv(extent, block),)](
            seq_lens,
            request_pool_indices,
            positions,
            requests,
            lengths,
            pool_rows,
            query_start_loc,
            lengths.numel(),
            positions.numel(),
            actual_bs,
            num_extends,
            RAGGED=query_start_loc is not None,
            WIDTH=width,
            BLOCK=block,
            **address_args,
            enable_pdl=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


@triton.jit(
    do_not_specialize=[
        "SW",
        "SS",
        "SC",
        "TABLE_ROWS",
        "SWA_PAGES",
        "PS",
        "RS",
        "WS",
        "READ_ROW",
        "READ_COL",
        "LS",
    ],
    do_not_specialize_on_alignment=["Positions", "Requests", "Write"],
)
def _decode_window_kernel(
    Positions,
    Requests,
    Write,
    Read,
    ReadLen,
    Swa,
    SW,
    SS,
    SC,
    TABLE_ROWS,
    PS,
    RS,
    WS,
    READ_ROW,
    READ_COL,
    LS,
    SWA_PAGES,
    enable_pdl: tl.constexpr,
    RoPE=None,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    pos = tl.load(Positions + row * PS).to(tl.int64)
    req = tl.load(Requests + row * RS).to(tl.int64)
    offsets = tl.arange(0, 128)
    wanted = tl.maximum(pos - 127, 0) + offsets
    wanted = tl.where(wanted <= pos, wanted, -1)
    slots = resolve_group_slot(
        Swa, wanted, req, TABLE_ROWS, SW, SS, SC, 64, 1, 1, SWA_PAGES
    )
    write = resolve_group_slot(
        Swa, pos, req, TABLE_ROWS, SW, SS, SC, 64, 1, 1, SWA_PAGES
    )
    tl.store(Write + row * WS, write)
    tl.store(Read + row * READ_ROW + offsets.to(tl.int64) * READ_COL, slots)
    tl.store(ReadLen + row * LS, tl.minimum(tl.maximum(pos + 1, 0), 128))
    if RoPE is not None:
        tl.store(RoPE + row, tl.maximum(pos, 0).to(tl.int32))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_decode_window",
    name="triton_dsv41_decode_window",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def decode_window(
    positions,
    requests,
    write_slots,
    read_slots,
    read_lens,
    swa_table,
    swa_pages,
    *,
    rope_positions=None,
):
    """Write SWA addresses for consecutive, possibly ragged request spans.

    positions/requests include negative padding. swa_table contains LCM group
    pages. Output buffers have N rows (read_slots [N,128]). Every output row
    is overwritten, so the buffers are reusable under graphs.
    """
    if positions.numel():
        enable_pdl = pdl_enabled()
        _decode_window_kernel[(positions.numel(),)](
            positions,
            requests,
            write_slots,
            read_slots,
            read_lens,
            swa_table,
            swa_table.shape[1],
            swa_table.stride(0),
            swa_table.stride(1),
            swa_table.shape[0],
            positions.stride(0),
            requests.stride(0),
            write_slots.stride(0),
            read_slots.stride(0),
            read_slots.stride(1),
            read_lens.stride(0),
            swa_pages,
            enable_pdl=enable_pdl,
            RoPE=rope_positions,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


@triton.jit(do_not_specialize=["N", "TR", "TC", "T0", "T1", "PS", "RS", "FS", "PAGES"])
def _global_write_slots_kernel(
    P,
    R,
    T,
    Floor,
    Out,
    N,
    TR,
    TC,
    T0,
    T1,
    PS,
    RS,
    FS,
    PAGES,
    RATIO: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    pos = tl.load(P + i * PS, i < N, -1).to(tl.int64)
    req = tl.load(R + i * RS, i < N, -1).to(tl.int64)
    slot = resolve_group_slot(T, pos, req, TR, TC, T0, T1, 64, RATIO, 1, PAGES)
    if Floor is not None:
        floor = tl.load(Floor + req * FS, (req >= 0) & (req < TR), 0)
        slot = tl.where(pos + RATIO - 1 < floor, -1, slot)
    tl.store(Out + i, slot, i < N)


@register_kernel(
    "attention",
    "dsv41_global_write_slots",
    name="triton_dsv41_global_write_slots",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_dsv41_global_write_slots(positions, requests, table, ratio, pages, floor):
    """Resolve global writes and skip the prefix already resident in shared pages."""
    if positions.shape != requests.shape or positions.ndim != 1:
        raise ValueError("Global writes require one request for each position")
    if floor is not None and (floor.ndim != 1 or floor.size(0) < table.size(0)):
        raise ValueError("Write floors must cover all page-table requests")
    slots = torch.empty_like(
        positions, dtype=torch.int64, memory_format=torch.contiguous_format
    )
    if positions.numel():
        _global_write_slots_kernel[(triton.cdiv(positions.numel(), 256),)](
            positions,
            requests,
            table,
            floor,
            slots,
            positions.numel(),
            *table.shape,
            *table.stride(),
            positions.stride(0),
            requests.stride(0),
            floor.stride(0) if floor is not None else 0,
            pages,
            ratio,
            256,
        )
    return slots


@triton.jit(
    do_not_specialize=["N", "TR", "TC", "TS0", "TS1", "PAGES"],
    do_not_specialize_on_alignment=["Table", "P", "Req"],
)
def _global_slots_kernel(
    Rows,
    P,
    Req,
    Table,
    Out,
    N,
    K: tl.constexpr,
    LS0: tl.constexpr,
    LS1: tl.constexpr,
    PS: tl.constexpr,
    RS: tl.constexpr,
    TR,
    TC,
    TS0,
    TS1,
    RATIO: tl.constexpr,
    PAGES,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = i // K
    logical = tl.load(Rows + row * LS0 + i % K * LS1, i < N, other=-1)
    pos = tl.load(P + row * PS, i < N, other=-1)
    req = tl.load(Req + row * RS, i < N, other=-1)
    raw = tl.where(
        (logical >= 0) & (logical < (pos.to(tl.int64) + 1) // RATIO),
        logical.to(tl.int64) * RATIO,
        -1,
    )
    slots = resolve_group_slot(Table, raw, req, TR, TC, TS0, TS1, 64, RATIO, 1, PAGES)
    tl.store(Out + i, slots, i < N)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_global_slots",
    name="triton_dsv41_global_slots",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def global_slots(rows, positions, requests, table, ratio, pages):
    """Map selected logical rows, applying per-query causality and page bounds."""
    out = torch.empty(rows.shape, device=rows.device, dtype=torch.int32)
    write_global_slots(rows, positions, requests, table, ratio, pages, out)
    return out


def write_global_slots(rows, positions, requests, table, ratio, pages, out):
    """global_slots into a caller-owned contiguous int32 out shaped like rows."""
    if out.shape != rows.shape or out.dtype != torch.int32 or not out.is_contiguous():
        raise ValueError("out must be contiguous int32 shaped like rows")
    if rows.numel():
        enable_pdl = pdl_enabled()
        _global_slots_kernel[(triton.cdiv(rows.numel(), 256),)](
            rows,
            positions,
            requests,
            table,
            out,
            rows.numel(),
            rows.shape[1],
            *rows.stride(),
            positions.stride(0),
            requests.stride(0),
            *table.shape,
            *table.stride(),
            ratio,
            pages,
            BLOCK=256,
            enable_pdl=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


@triton.jit(
    do_not_specialize=[
        "Q",
        "ROW0",
        "SS0",
        "LS0",
        "GS0",
        "T",
        "RS0",
        "BS0",
        "POS_STRIDE",
        "SWA_OFFSET",
    ],
    do_not_specialize_on_alignment=["Rows", "Logical", "Slots"],
)
def _prefill_indices_kernel(
    Swa,
    Logical,
    Slots,
    Rows,
    Base,
    Out,
    Q,
    ROW0,
    SS0,
    LS0,
    GS0,
    T,
    RS0,
    BS0,
    W: tl.constexpr,
    K: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    POS=None,
    POS_OUT=None,
    POS_STRIDE=1,
    SWA_OFFSET=None,
):
    q64 = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = q64 < Q
    if HAS_ROWS:
        row = tl.load(Rows + q64 * RS0, live, other=0).to(tl.int64)
        row = tl.where(row < 0, row + T, row)
    else:
        row = q64 + ROW0
    if POS_OUT is not None:
        if tl.program_id(1) == 0:
            position = tl.load(POS + row * POS_STRIDE, live, other=0)
            tl.store(POS_OUT + q64, tl.maximum(position, 0).to(tl.int32), live)
    out_row = Out + q64[:, None] * (W + K)

    w = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = live[:, None] & (w[None, :] < W)
    swa = tl.load(Swa + q64[:, None] * SS0 + w[None, :], w_mask, other=-1)
    if SWA_OFFSET is not None:
        swa = tl.where(swa >= 0, swa.to(tl.int64) + SWA_OFFSET, swa)
    tl.store(out_row + w[None, :], swa.to(tl.int32), w_mask)

    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = live[:, None] & (k[None, :] < K)
    selected = tl.load(Logical + row[:, None] * LS0 + k[None, :], k_mask, other=-1)
    slots = tl.load(Slots + row[:, None] * GS0 + k[None, :], k_mask, other=-1)
    base = tl.load(Base + q64 * BS0, live, other=0).to(tl.int64)
    rows = tl.where(
        (selected >= 0) & (slots >= 0), selected.to(tl.int64) + base[:, None], -1
    )
    tl.store(out_row + W + k[None, :], rows.to(tl.int32), k_mask)


@triton.jit(
    do_not_specialize=[
        "first_request",
        "first_row",
        "rows",
        "prefix_rows",
        "request_stride",
        "pos_stride",
    ]
)
def _prefill_workspace_rows_kernel(
    Requests,
    Spans,
    Prefix,
    Current,
    Indices,
    Bases,
    Pos,
    Rope,
    pos_stride,
    first_request,
    first_row,
    rows,
    prefix_rows,
    request_stride,
    RATIOS: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = row < rows
    if Rope is not None:
        pos = tl.load(Pos + row * pos_stride, valid, 0)
        tl.store(Rope + row, tl.maximum(pos, 0).to(tl.int32), valid)
    request = tl.load(Requests + row * request_stride, valid, other=first_request).to(
        tl.int64
    )
    span = Spans + (request - first_request) * (4 + RATIOS)
    start = tl.load(span, valid, other=0)
    before = tl.load(span + 1, valid, other=0)
    count = tl.load(span + 3, valid, other=0)
    tl.store(Current + row, first_row + row, valid)
    tl.store(Current + rows + row, row + before + count, valid)
    col = tl.arange(0, BLOCK_W)
    local = (row - start + count)[:, None] + (col + 1 - WINDOW)[None, :]
    indices = tl.where(local >= 0, local + (start + before)[:, None], -1)
    tl.store(
        Indices + row[:, None] * WINDOW + col[None, :],
        indices.to(tl.int32),
        valid[:, None] & (col[None, :] < WINDOW),
    )
    source = tl.load(span + 2, valid, other=0)
    address = before[:, None] + col[None, :]
    write = (valid & (row == start))[:, None] & (col[None, :] < count[:, None])
    tl.store(Prefix + address, source[:, None] + col[None, :], write)
    tl.store(
        Prefix + prefix_rows + address, (start + before)[:, None] + col[None, :], write
    )
    for i in tl.static_range(RATIOS):
        base = tl.load(span + 4 + i, valid, other=0)
        tl.store(Bases + i * rows.to(tl.int64) + row, base.to(tl.int32), valid)


@register_kernel(
    "attention",
    "dsv41_prefill_workspace_rows",
    name="triton_dsv41_prefill_workspace_rows",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_dsv41_prefill_workspace_rows(
    requests, spans, first_request, first_row, prefix_rows, window, *, rope_io=None
):
    rows = requests.numel()
    ratios = spans.size(1) - 4
    prefix = spans.new_empty((2, prefix_rows))
    current = spans.new_empty((2, rows))
    indices = spans.new_empty((rows, window), dtype=torch.int32)
    bases = spans.new_empty((ratios, rows), dtype=torch.int32)
    if rows:
        block = 16
        kernel_launcher(_prefill_workspace_rows_kernel, (triton.cdiv(rows, block),))(
            requests,
            spans,
            prefix if prefix_rows else current,
            current,
            indices,
            bases,
            None if rope_io is None else rope_io[0],
            None if rope_io is None else rope_io[1],
            0 if rope_io is None else rope_io[0].stride(0),
            first_request,
            first_row,
            rows,
            prefix_rows,
            requests.stride(0),
            RATIOS=ratios,
            WINDOW=window,
            BLOCK_M=block,
            BLOCK_W=triton.next_power_of_2(window),
        )
    return prefix, current, indices, bases


@triton.jit(do_not_specialize=["rows", "pos_stride", "req_stride", "begin_stride"])
def _prefill_swa_indices_kernel(
    Positions,
    Requests,
    Begins,
    Out,
    rows,
    pos_stride,
    req_stride,
    begin_stride,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = row < rows
    pos = tl.load(Positions + row * pos_stride, live, other=0).to(tl.int64)
    req = tl.load(Requests + row * req_stride, live, other=0).to(tl.int64)
    begin = tl.load(Begins + req * begin_stride, live, other=0).to(tl.int64)
    col = tl.arange(0, BLOCK_W)
    local = (pos - begin)[:, None] + (col + 1 - WINDOW)[None, :]
    tl.store(
        Out + row[:, None] * WINDOW + col[None, :],
        tl.maximum(local, -1).to(tl.int32),
        live[:, None] & (col[None, :] < WINDOW),
    )


@register_kernel(
    "attention",
    "dsv41_prefill_swa_indices",
    name="triton_dsv41_prefill_swa_indices",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_dsv41_prefill_swa_indices(positions, requests, prefix_begins, window):
    rows = positions.numel()
    out = torch.empty((rows, window), dtype=torch.int32, device=positions.device)
    if rows:
        block_m = 16
        kernel_launcher(_prefill_swa_indices_kernel, (triton.cdiv(rows, block_m),))(
            positions,
            requests,
            prefix_begins,
            out,
            rows,
            positions.stride(0),
            requests.stride(0),
            prefix_begins.stride(0),
            WINDOW=window,
            BLOCK_M=block_m,
            BLOCK_W=triton.next_power_of_2(window),
        )
    return out


@register_kernel(
    "attention",
    "dsv41_prefill_indices",
    name="triton_dsv41_prefill_indices",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def prefill_indices(
    swa_indices,
    logical_rows,
    global_slots,
    rows,
    history_base,
    *,
    positions=None,
    swa_offset,
):
    """Join SWA and selected-history workspace rows into int32 attention indices."""
    queries, window = swa_indices.shape
    width = logical_rows.shape[1]
    out = torch.empty(
        (queries, window + width), dtype=torch.int32, device=swa_indices.device
    )
    selected_positions = out.new_empty((queries,)) if positions is not None else None
    if queries:
        has_rows = not isinstance(rows, slice)
        block_w = triton.next_power_of_2(window)
        block_k = triton.next_power_of_2(width)
        if swa_indices.device.type == "npu":
            # Bound the eight-row tile in Ascend's vector-core local memory.
            block_w, block_k = min(block_w, 256), min(block_k, 256)
        column_tiles = max(triton.cdiv(window, block_w), triton.cdiv(width, block_k))
        kernel_launcher(
            _prefill_indices_kernel, (triton.cdiv(queries, 8), column_tiles)
        )(
            swa_indices,
            logical_rows,
            global_slots,
            rows if has_rows else history_base,
            history_base,
            out,
            queries,
            0 if has_rows else rows.indices(logical_rows.shape[0])[0],
            swa_indices.stride(0),
            logical_rows.stride(0),
            global_slots.stride(0),
            logical_rows.shape[0],
            rows.stride(0) if has_rows else 1,
            history_base.stride(0),
            W=window,
            K=width,
            BLOCK_W=block_w,
            BLOCK_K=block_k,
            BLOCK_M=8,
            HAS_ROWS=has_rows,
            POS=positions,
            SWA_OFFSET=swa_offset if swa_offset else None,
            POS_OUT=selected_positions,
            POS_STRIDE=positions.stride(0) if positions is not None else 1,
            num_warps=4,
        )
    return out if selected_positions is None else (out, selected_positions)


@triton.jit(
    do_not_specialize=["N", "TC", "TR", "TS0", "TS1", "PS", "RS"],
    do_not_specialize_on_alignment=["Table", "P", "Req"],
)
def _selection_table_kernel(
    P,
    Req,
    Table,
    Out,
    Lens,
    N,
    TC,
    TR,
    TS0,
    TS1,
    PS,
    RS,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(Req + row * RS).to(tl.int64)
    pos = tl.load(P + row * PS).to(tl.int64)
    live = (req >= 0) & (req < TR)
    page = tl.load(
        Table + req * TS0 + col.to(tl.int64) * TS1, live & (col < TC), other=-1
    )
    tl.store(Out + row * TC + col, tl.where(page > 0, page, -1), col < TC)
    if tl.program_id(1) == 0:
        tl.store(Lens + row, tl.maximum((pos + 1) // RATIO, 0))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["N", "TC", "TR", "TS0", "TS1", "PS", "RS"],
    do_not_specialize_on_alignment=["Table", "P", "Req"],
)
def _selection_table_active_kernel(
    P,
    Req,
    Table,
    Out,
    Lens,
    N,
    TC,
    TR,
    TS0,
    TS1,
    PS,
    RS,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tc64 = TC.to(tl.int64)
    ts0_64 = TS0.to(tl.int64)
    ts1_64 = TS1.to(tl.int64)
    ps_64 = PS.to(tl.int64)
    rs_64 = RS.to(tl.int64)
    n64 = N.to(tl.int64)
    pos = tl.load(P + row * ps_64).to(tl.int64)
    vis = tl.maximum((pos + 1) // RATIO, 0)
    tl.store(Lens + row, vis)
    req = tl.load(Req + row * rs_64).to(tl.int64)
    live = (req >= 0) & (req < TR)
    # Paged MQA scoring groups consecutive rows sharing a request and reads the
    # first row's table up to the run's largest visible length.
    max_vis = vis
    if live:
        next_row = row + 1
        while (
            tl.load(Req + next_row * rs_64, next_row < n64, other=-1).to(tl.int64)
            == req
        ):
            next_pos = tl.load(P + next_row * ps_64).to(tl.int64)
            next_vis = tl.maximum((next_pos + 1) // RATIO, 0)
            max_vis = tl.maximum(max_vis, next_vis)
            next_row += 1
    active_pages = tl.minimum(tl.maximum((max_vis + 63) // 64, 1), tc64)
    num_chunks = (active_pages + BLOCK - 1) // BLOCK
    offs = tl.arange(0, BLOCK)
    for chunk in range(0, num_chunks):
        col = chunk * BLOCK + offs
        mask = col < active_pages
        page = tl.load(
            Table + req * ts0_64 + col.to(tl.int64) * ts1_64,
            live & mask,
            other=-1,
        )
        tl.store(
            Out + row * tc64 + col.to(tl.int64),
            tl.where(page > 0, page, -1),
            mask,
        )
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_selection_table",
    name="triton_dsv41_selection_table",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def selection_table(
    positions, requests, table, ratio, *, active_only: bool | None = None
):
    """Gather indexer rows and visible lengths, mapping null page zero to -1.

    Args:
        positions: Int32 ``[n]`` token positions.
        requests: Int32 ``[n]`` request indices into ``table``.
        table: Int32 ``[num_requests, max_pages]`` page table.
        ratio: Token-to-indexer-entry stride ratio.
        active_only: When true, copy only each row's active page prefix.

    Returns:
        Tuple ``(out, lengths)`` of gathered page table and visible lengths.
    """
    n = positions.numel()
    out = torch.empty((n, table.shape[1]), dtype=torch.int32, device=table.device)
    lengths = torch.empty(n, dtype=torch.int32, device=table.device)
    if n:
        enable_pdl = pdl_enabled()
        block = 2048 if current_platform().is_ascend_950 else 256
        args = (
            positions,
            requests,
            table,
            out,
            lengths,
            n,
            table.shape[1],
            table.shape[0],
            *table.stride(),
            positions.stride(0),
            requests.stride(0),
            ratio,
        )
        kwargs = {
            "BLOCK": block,
            "enable_pdl": enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        }
        active = {**kwargs, "BLOCK": _ACTIVE_PAGE_TILE}
        if bool(active_only):
            if is_warming_up() and not _IS_NPU:
                compile_registered_variants(_selection_table_kernel, *args, **kwargs)
            kernel_launcher(_selection_table_active_kernel, (n,))(*args, **active)
            return out, lengths
        if is_warming_up() and not _IS_NPU:
            compile_registered_variants(_selection_table_active_kernel, *args, **active)
        kernel_launcher(
            _selection_table_kernel, (n, max(1, triton.cdiv(table.shape[1], block)))
        )(*args, **kwargs)
    return out, lengths


@triton.jit(
    do_not_specialize=["N", "TR", "TC", "TS0", "TS1", "PAGES"],
    do_not_specialize_on_alignment=["Table"],
)
def _compressor_metadata(
    Positions,
    Requests,
    Table,
    Active,
    PairPositions,
    PairRequests,
    Previous,
    ReadSlots,
    WriteSlots,
    N,
    P0: tl.constexpr,
    R0: tl.constexpr,
    # Table geometry grows with every prefill chunk; a constexpr here would
    # recompile the kernel once per chunk.
    TR,
    TC,
    TS0,
    TS1,
    PAGES,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    position = tl.load(Positions + row * P0, row < N, -1).to(tl.int64)
    request = tl.load(Requests + row * R0, row < N, -1).to(tl.int64)
    active = (position >= 0) & (position % 2 == 1)
    pair = tl.where(active, position - 1, -1)
    pair_request = tl.where(active, request, -1)
    prior_position = tl.load(Positions + (row - 1) * P0, (row > 0) & (row < N), -1)
    prior_request = tl.load(Requests + (row - 1) * R0, (row > 0) & (row < N), -1)
    previous = tl.where(
        active
        & (request >= 0)
        & (row > 0)
        & (prior_position == pair)
        & (prior_request == request),
        row - 1,
        -1,
    )
    read_slot = resolve_group_slot(
        Table, pair, pair_request, TR, TC, TS0, TS1, 2, 1, 1, PAGES
    )
    write_slot = resolve_group_slot(
        Table, position, request, TR, TC, TS0, TS1, 2, 1, 1, PAGES
    )
    tl.store(Active + row, active, row < N)
    tl.store(PairPositions + row, pair, row < N)
    tl.store(PairRequests + row, pair_request, row < N)
    tl.store(Previous + row, previous, row < N)
    tl.store(ReadSlots + row, read_slot, row < N)
    tl.store(WriteSlots + row, write_slot, row < N)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_compressor_metadata",
    name="triton_dsv41_compressor_metadata",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def compressor_metadata(
    positions,
    requests,
    table,
    pages,
    active,
    pair_positions,
    pair_requests,
    previous,
    read_slots,
    write_slots,
):
    """Fill a ratio-2 plan for consecutive rows within each request in O(N)."""
    n = positions.numel()
    _integers(positions, (n,), "positions")
    _integers(requests, (n,), "requests")
    if table.ndim != 2:
        raise ValueError("Compressor tail page table must be two-dimensional")
    _integers(table, table.shape, "table")
    out = active, pair_positions, pair_requests, previous, read_slots, write_slots
    _same_device(positions, (requests, table, *out))
    if active.shape != (n,) or active.dtype != torch.bool:
        raise ValueError("active must be bool [N]")
    for name, value in zip(
        ("pair_positions", "pair_requests", "previous", "read_slots", "write_slots"),
        out[1:],
        strict=True,
    ):
        _integers(value, (n,), name)
    if any(not value.is_contiguous() for value in out):
        raise ValueError("Compressor metadata outputs must be contiguous")
    if n:
        enable_pdl = pdl_enabled()
        _compressor_metadata[(triton.cdiv(n, 256),)](
            positions,
            requests,
            table,
            *out,
            n,
            positions.stride(0),
            requests.stride(0),
            *table.shape,
            *table.stride(),
            pages,
            BLOCK=256,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )


@triton.jit(
    do_not_specialize=[
        "KEPT_ROWS",
        "BS",
        "EXTENDS",
        "TR0",
        "TR1",
        "TC",
        "SR0",
        "SR1",
        "SC",
        "TAIL_PAGES",
        "SWA_PAGES",
    ]
)
def _prefill_addresses(
    Plan,
    SeqLens,
    Tail,
    Swa,
    Positions,
    Requests,
    WriteSwa,
    Active,
    PairPos,
    PairReq,
    Previous,
    ReadTail,
    WriteTail,
    Kept,
    KEPT_ROWS,
    BS,
    EXTENDS,
    TR0,
    TR1,
    TC,
    SR0,
    SR1,
    SC,
    TAIL_PAGES,
    SWA_PAGES,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Binary search once per tile. The exclusive tile ends omit empty spans,
    # so a short request never pays for the longest request's grid.
    tile = tl.program_id(0).to(tl.int64)
    plane_stride = BS.to(tl.int64)
    lo = 0
    hi = BS
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if tile >= tl.load(Plan + mid):
            lo = mid + 1
        else:
            hi = mid
    req = lo.to(tl.int64)
    first_tile = tl.load(Plan + req - 1, req > 0, 0)
    start = tl.load(Plan + BS + req - 1, req > 0, 0)
    end = tl.load(Plan + BS + req)
    prefix = tl.load(Plan + 2 * plane_stride + req)
    if req >= EXTENDS:
        prefix = tl.maximum(tl.load(SeqLens + req).to(tl.int64), WIDTH) - WIDTH
    local = (tile - first_tile) * BLOCK + tl.arange(0, BLOCK)
    i = start + local
    live = i < end
    pos = prefix + local
    active = (pos >= 0) & ((pos & 1) == 1)
    pair = tl.where(active, pos - 1, -1)
    pair_req = tl.where(active, req, -1)
    tail_read = resolve_group_slot(
        Tail, pair, pair_req, BS, TC, TR0, TR1, 2, 1, 1, TAIL_PAGES
    )
    tail_write = resolve_group_slot(
        Tail, pos, req, BS, TC, TR0, TR1, 2, 1, 1, TAIL_PAGES
    )
    swa_write = resolve_group_slot(Swa, pos, req, BS, SC, SR0, SR1, 64, 1, 1, SWA_PAGES)
    tl.store(Positions + i, pos, live)
    tl.store(Requests + i, req, live)
    tl.store(WriteSwa + i, swa_write, live)
    tl.store(Active + i, active, live)
    tl.store(PairPos + i, pair, live)
    tl.store(PairReq + i, pair_req, live)
    tl.store(Previous + i, tl.where(active & (local > 0), i - 1, -1), live)
    tl.store(ReadTail + i, tail_read, live)
    tl.store(WriteTail + i, tail_write, live)
    if Kept is not None:
        keep_end = tl.load(Plan + 4 * plane_stride + req)
        keep_start = tl.load(Plan + 4 * plane_stride + req - 1, req > 0, 0)
        dst = keep_end - (end - i)
        retained = live & (dst >= keep_start)
        tl.store(Kept + dst, i, retained)
        tl.store(Kept + KEPT_ROWS + dst, pos, retained)
        tl.store(Kept + 2 * KEPT_ROWS.to(tl.int64) + dst, req, retained)
        tl.store(Kept + 3 * KEPT_ROWS.to(tl.int64) + dst, swa_write, retained)


@register_kernel(
    "attention",
    "dsv41_prefill_addresses",
    name="triton_dsv41_prefill_addresses",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CACHE_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_dsv41_prefill_addresses(
    counts,
    prefixes,
    floors,
    seq_lens,
    width,
    tail,
    swa,
    tail_pages,
    swa_pages,
    compressor,
    kept_counts,
):
    """Expand request spans into token coordinates, pair metadata and LCM slots."""
    from itertools import accumulate

    bs = len(counts)
    extends = len(prefixes)
    block = 256
    ends = list(accumulate(counts))
    tiles = list(accumulate(triton.cdiv(count, block) for count in counts))
    pad = [0] * (bs - extends)
    planes = [tiles, ends, prefixes + pad, floors + pad]
    kept = None
    kept_rows = 0
    if kept_counts is not None:
        if len(kept_counts) != bs or any(
            k < 0 or k > n for k, n in zip(kept_counts, counts, strict=True)
        ):
            raise ValueError("decoder keep counts must fit each request span")
        planes.append(list(accumulate(kept_counts)))
        kept_rows = sum(kept_counts)
        kept = torch.empty((4, kept_rows), dtype=torch.int64, device=seq_lens.device)
    descriptors = torch.tensor(
        planes,
        dtype=torch.int64,
        device="cpu",
        pin_memory=True,
    ).to(seq_lens.device, non_blocking=True)
    total = ends[-1] if bs else 0
    rows = torch.empty((3, total), dtype=torch.int64, device=seq_lens.device)
    positions, requests, write_slots = rows.unbind()
    if total:
        _prefill_addresses[(tiles[-1],)](
            descriptors,
            seq_lens,
            tail,
            swa,
            positions,
            requests,
            write_slots,
            *compressor,
            kept if kept_rows else None,
            kept_rows,
            bs,
            extends,
            *tail.stride(),
            tail.shape[1],
            *swa.stride(),
            swa.shape[1],
            tail_pages,
            swa_pages,
            width,
            block,
        )
    return positions, requests, write_slots, descriptors[3], kept


@triton.jit
def _block_maxima_kernel(
    Logits,
    Visible,
    Output,
    Ends,
    width,
    stride_row,
    stride_col,
    visible_stride,
    blocks,
    TILE: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    values = tl.load(
        Logits + row * stride_row + col * stride_col,
        mask=col < width,
        other=-float("inf"),
    ).to(tl.float32)
    # torch.amax propagates NaNs, including in the pinned newest block.
    has_nan = tl.sum((values != values).to(tl.int32), axis=1) != 0
    maxima = tl.max(values, axis=1)
    maxima = tl.where(has_nan, float("nan"), maxima)
    visible = tl.load(Visible + row * visible_stride).to(tl.int64)
    if tl.program_id(1) == 0:
        end = (tl.minimum(tl.maximum(visible, 0), width) + 7) // 8
        tl.store(Ends + row, end.to(tl.int32))
    newest = tl.minimum(tl.maximum(visible - 1, 0) // 8, blocks - 1)
    maxima = tl.where(
        (block == newest) & (maxima > -float("inf")), float("inf"), maxima
    )
    tl.store(Output + row * blocks + block, maxima, mask=block < blocks)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def block_maxima(logits: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Reduce each eight-score block and pin the valid newest block to +inf.

    Preserve input row order, NaNs and -inf padding. Widths and tensor strides
    remain runtime arguments so varying history capacity does not recompile.
    """
    return block_maxima_with_lengths(logits, visible)[0]


def block_maxima_with_lengths(
    logits: torch.Tensor, visible: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return eight-score maxima and GPU-resident valid block counts.

    Consumers may ignore scores at or after each returned block count only
    when scores outside the visible prefix have already been masked to -inf.
    """
    rows, width = logits.shape
    if width == 0:
        raise ValueError("block maxima requires a positive score width")
    blocks = triton.cdiv(width, 8)
    output = torch.empty((rows, blocks), dtype=logits.dtype, device=logits.device)
    ends = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    if rows:
        enable_pdl = pdl_enabled()
        _block_maxima_kernel[(rows, triton.cdiv(blocks, 128))](
            logits,
            visible,
            output,
            ends,
            width,
            logits.stride(0),
            logits.stride(1),
            visible.stride(0),
            blocks,
            128,
            enable_pdl=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return output, ends


@triton.jit(
    do_not_specialize=[
        "width",
        "score_stride",
        "length_stride",
        "table_stride",
        "page_stride",
        "table_width",
        "num_pages",
        "blocks",
        "workers",
    ],
)
def _clean_block_maxima_kernel(
    Scores,
    Lengths,
    Table,
    Cleaned,
    Maxima,
    Ends,
    width,
    score_stride,
    length_stride,
    table_stride,
    page_stride,
    table_width,
    num_pages,
    blocks,
    workers,
    TILE: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    worker = tl.program_id(1)
    length = tl.minimum(tl.maximum(tl.load(Lengths + row * length_stride), 0), width)
    end = (length + 7) // 8
    if worker == 0:
        tl.store(Ends + row, end)
    # Keep the launch shape fixed for graph replay, but visit only live tiles.
    for tile in range(worker, tl.cdiv(length, TILE), workers):
        block = tile * (TILE // 8) + tl.arange(0, TILE // 8)
        column = block[:, None] * 8 + tl.arange(0, 8)[None, :]
        live = column < length
        page = tl.load(
            Table + row * table_stride + (column // 64) * page_stride,
            live & (column // 64 < table_width),
            other=-1,
        )
        valid = live & (column // 64 < table_width) & (page >= 0) & (page < num_pages)
        value = tl.load(
            Scores + row * score_stride + column, valid, other=-float("inf")
        )
        tl.store(Cleaned + row * width + column, value, live)
        # Preserve amax NaN propagation, even for the pinned newest block.
        has_nan = tl.sum((value != value).to(tl.int32), axis=1) != 0
        maximum = tl.max(value, axis=1)
        maximum = tl.where(has_nan, float("nan"), maximum)
        maximum = tl.where(
            (block == end - 1) & (maximum > -float("inf")), float("inf"), maximum
        )
        tl.store(Maxima + row * blocks + block, maximum, block < end)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def clean_block_maxima(
    scores: torch.Tensor, visible: torch.Tensor, table: torch.Tensor, num_pages: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clean paged FP32/BF16 scores and return FP32 eight-token block maxima.

    ``table`` maps each row's logical 64-token pages to physical page IDs.
    Invalid pages inside the visible prefix are masked to -inf. Return fixed-
    shape cleaned scores, block maxima, and GPU-resident valid block counts.
    Only the clamped visible score prefix and returned block prefix are written:
    consumers must bound every read, including after CUDA Graph length changes.
    """
    if (
        scores.ndim != 2
        or scores.shape[1] == 0
        or scores.stride(1) != 1
        or scores.dtype not in (torch.float32, torch.bfloat16)
        or visible.ndim != 1
        or visible.numel() != scores.shape[0]
        or table.ndim != 2
        or table.shape[0] != scores.shape[0]
    ):
        raise ValueError("incompatible paged score geometry")
    rows, width = scores.shape
    blocks = triton.cdiv(width, 8)
    # Enough independent tiles for long contexts; short rows exit on the GPU.
    workers = min(triton.cdiv(width, 1024), 256)
    cleaned = torch.empty((rows, width), device=scores.device, dtype=scores.dtype)
    maxima = torch.empty((rows, blocks), device=scores.device, dtype=torch.float32)
    ends = torch.empty((rows,), device=scores.device, dtype=torch.int32)
    if rows:
        enable_pdl = pdl_enabled()
        _clean_block_maxima_kernel[(rows, workers)](
            scores,
            visible,
            table,
            cleaned,
            maxima,
            ends,
            width,
            scores.stride(0),
            visible.stride(0),
            table.stride(0),
            table.stride(1),
            table.shape[1],
            num_pages,
            blocks,
            workers,
            1024,
            enable_pdl=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return cleaned, maxima, ends


@triton.jit(do_not_specialize=["N"])
def _pack_index_inputs(
    X,
    W,
    V,
    S,
    OW,
    N,
    H: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    CONVERT_WEIGHTS: tl.constexpr,
    ROWS: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    d = tl.arange(0, 128)
    token, head = row // H, row % H
    x = tl.load(
        X + token[:, None] * X0 + head[:, None] * X1 + d[None, :] * X2,
        (row < N)[:, None],
        other=0,
    ).to(tl.float32)
    grouped = tl.reshape(x, (ROWS, 4, 32))
    amax = tl.maximum(tl.max(tl.abs(grouped), 2), 6 * 2.0**-126)
    packed, exponent = _mxfp4_index_rows(grouped, tl.div_rn(amax, 6.0), ROWS)
    tl.store(
        V + row[:, None] * 64 + tl.arange(0, 64)[None, :], packed, (row < N)[:, None]
    )
    tl.store(S + row, _ue8m0_word(exponent), row < N)
    if CONVERT_WEIGHTS:
        weight = tl.load(W + token * W0 + head * W1, row < N, other=0).to(tl.float32)
        tl.store(OW + row, weight, row < N)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def pack_index_inputs(values, weights, weights_dtype):
    """Pack [T,H,128] queries and convert head weights for the selected scorer.

    Both inputs may be strided, including broadcast read views. Returns packed
    uint8 [T,H,64] codes/int32 [T,H] scales and contiguous [T,H] weights with
    explicit weights_dtype (FP32 or BF16 for full scoring, BF16 for native sparse).
    Contiguous matching weights are borrowed read-only; other weights are
    converted in the packing launch. No additional scaling is applied.
    """
    if weights_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Native index head weights must be FP32 or BF16")
    convert = weights.dtype != weights_dtype or not weights.is_contiguous()
    if not convert and values.shape[0] < 16:
        # With no conversion to fuse, small batches favor the original
        # per-head launch. Larger batches benefit from sharing each CTA.
        return pack_index_queries(values), weights
    data = torch.empty((*values.shape[:2], 64), dtype=torch.uint8, device=values.device)
    scales = torch.empty(values.shape[:2], dtype=torch.int32, device=values.device)
    output_weights = (
        torch.empty(weights.shape, dtype=weights_dtype, device=weights.device)
        if convert
        else weights
    )
    count = values.shape[0] * values.shape[1]
    if count:
        rows = 4 if values.shape[0] <= 64 else 8
        enable_pdl = pdl_enabled()
        _pack_index_inputs[(triton.cdiv(count, rows),)](
            values,
            weights,
            data,
            scales,
            output_weights,
            count,
            values.shape[1],
            *values.stride(),
            *weights.stride(),
            convert,
            rows,
            enable_pdl=enable_pdl,
            num_warps=4,
            enable_fp_fusion=False,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return (data, scales), output_weights


@triton.jit(do_not_specialize=["tokens"])
def _copy_attention_heads_kernel(
    X,
    Y,
    S,
    D,
    tokens,
    HX: tl.constexpr,
    HY: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    Y0: tl.constexpr,
    Y1: tl.constexpr,
    Y2: tl.constexpr,
    HS: tl.constexpr,
    S0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A flat index over the destination, which grows with the step's tokens, so
    # it is 64-bit: a wrapped index would go negative and still pass the
    # row < tokens mask.
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, head, col = i // (HY * 512), i // 512 % HY, i % 512
    x = tl.load(X + row * X0 + head * X1 + col * X2, (row < tokens) & (head < HX), 0)
    tl.store(Y + row * Y0 + head * Y1 + col * Y2, x, row < tokens)
    if HS:
        if tl.program_id(0) == 0:
            h = tl.arange(0, triton.next_power_of_2(HY))
            sink = tl.load(S + h * S0, h < HS, -float("inf"))
            tl.store(D + h, sink, h < HY)


def _copy_attention_heads(dst, src, sink, sink_out):
    """Copy 512-wide heads, zero extra heads, and optionally pad the FP32 sink."""
    _copy_attention_heads_kernel[(max(1, triton.cdiv(dst.numel(), 4096)),)](
        src,
        dst,
        sink,
        sink_out,
        src.shape[0],
        src.shape[1],
        dst.shape[1],
        *src.stride(),
        *dst.stride(),
        0 if sink is None else sink.numel(),
        0 if sink is None else sink.stride(0),
        4096,
        num_warps=4,
    )


@triton.jit(
    do_not_specialize=["TS0", "TS1", "LS", "TC", "PAGES", "C"],
    # Prefill tiles pass row slices of shared buffers, so the pointers'
    # alignment changes with the tile start.
    do_not_specialize_on_alignment=[
        "Table",
        "Visible",
        "Rows",
        "Lengths",
        "Blocks",
        "BlockLengths",
    ],
)
def _index_select_all(
    Table,
    Visible,
    Rows,
    Lengths,
    Blocks,
    BlockLengths,
    TS0,
    TS1,
    LS,
    TC,
    PAGES,
    K: tl.constexpr,
    C,
    BLOCK_SIZE: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    CANDIDATE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    visible = tl.load(Visible + row * LS)
    ids = tl.arange(0, ROW_BLOCK)
    page = tl.load(
        Table + row * TS0 + (ids // 64) * TS1, (ids < K) & (ids // 64 < TC), other=-1
    )
    valid = (ids < K) & (ids < visible) & (page > 0) & (page < PAGES)
    # Logical IDs are already ordered; compact holes without sorting them.
    prefix = tl.cumsum(valid.to(tl.int32))
    length = tl.sum(valid.to(tl.int32))
    tl.store(Rows + row * K + prefix - 1, ids, valid)
    tl.store(Rows + row * K + ids, -1, (ids < K) & (ids >= length))
    tl.store(Lengths + row, length)
    count = tl.full((), 0, tl.int32)
    if C:
        candidate_ids = tl.arange(0, CANDIDATE_BLOCK)
        offsets = candidate_ids * BLOCK_SIZE
        candidate_pages = tl.load(
            Table + row * TS0 + (offsets // 64) * TS1,
            (candidate_ids < C) & (offsets // 64 < TC),
            other=-1,
        )
        candidate_valid = (
            (candidate_ids < C)
            & (offsets < visible)
            & (candidate_pages > 0)
            & (candidate_pages < PAGES)
        )
        candidate_selected = tl.sort(
            tl.where(candidate_valid, candidate_ids, 2147483647)
        )
        tl.store(
            Blocks + row * C + candidate_ids,
            tl.where(candidate_selected == 2147483647, -1, candidate_selected),
            candidate_ids < C,
        )
        # Visible rows fit K; the larger candidate destination only needs padding.
        for start in range(CANDIDATE_BLOCK, C, 1024):
            padding = start + tl.arange(0, 1024)
            tl.store(Blocks + row * C + padding, -1, padding < C)
        count = tl.sum(candidate_valid.to(tl.int32))
    tl.store(BlockLengths + row, count)


@triton.jit(do_not_specialize=["K", "S0", "S1", "LS"])
def _compact_slots_kernel(
    Slots,
    Lengths,
    Out,
    Counts,
    K,
    S0,
    S1,
    LS,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    length = tl.load(Lengths + row * LS)
    value = tl.load(Slots + row * S0 + i * S1, i < K, other=-1)
    valid = (i < K) & (i < length) & (value >= 0)
    prefix = tl.cumsum(valid.to(tl.int32))
    count = tl.sum(valid.to(tl.int32), 0)
    # Packed writes and padding writes cover disjoint output addresses.
    tl.store(Out + row * K + prefix - 1, value, valid)
    tl.store(Out + row * K + i, -1, (i < K) & (i >= count))
    tl.store(Counts + row, count)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_index_select_all",
    name="triton_dsv41_index_select_all",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def index_select_all(page_table, visible_lens, pages, candidate_block_size, out):
    """Publish every valid causal row and block into caller-owned destinations."""
    if page_table.shape[0]:
        _index_select_all[(page_table.shape[0],)](
            page_table,
            visible_lens,
            *out,
            *page_table.stride(),
            visible_lens.stride(0),
            page_table.shape[1],
            pages,
            out[0].shape[1],
            out[2].shape[1],
            candidate_block_size,
            triton.next_power_of_2(out[0].shape[1]),
            triton.next_power_of_2(triton.cdiv(out[0].shape[1], candidate_block_size)),
            num_warps=4,
        )
    return out


def clean_logits_for_selection(
    values, lengths, table, pages, capacity, page_size, alignment
):
    """Copy valid logits to rows padded to ``alignment`` elements for DeepSelect.

    Every live 1024-value tile is fully initialized, including its -inf tail;
    wholly future tiles are unspecified. Consumers must pass exclusive ends.
    Ordinary clean_logits retains its full-width contract, including on Hopper.
    """
    return _clean_logits_output(
        values, lengths, table, pages, capacity, page_size, alignment, True
    )


def _clean_logits_output(
    values, lengths, table, pages, capacity, page_size, alignment, live_tiles_only
):
    if (
        values.ndim != 2
        or values.shape[0] != lengths.numel()
        or values.shape[1] < capacity
        or values.stride(1) != 1
        or values.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise RuntimeError("DeepGEMM returned incompatible score geometry")
    stride = (capacity + alignment - 1) // alignment * alignment
    output = torch.empty(
        (values.shape[0], stride), dtype=values.dtype, device=values.device
    )
    if output.numel():
        # Enough programs per row to fill the GPU, and no more than a row has
        # tiles: the live tiles of a wide capacity are a small prefix.
        tiles = triton.cdiv(stride, 1024)
        programs = min(tiles, max(16, triton.cdiv(2048, values.shape[0])))
        enable_pdl = pdl_enabled()
        _clean_logits[(values.shape[0], programs)](
            values,
            lengths,
            table if table is not None else lengths,
            output,
            values.stride(0),
            lengths.stride(0),
            table.stride(0) if table is not None else 0,
            table.stride(1) if table is not None else 0,
            table.shape[1] if table is not None else 0,
            pages,
            capacity,
            stride,
            page_size,
            table is not None,
            live_tiles_only,
            1024,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return output


@triton.jit
def _block_select_keys(row, start, n, latest, BLOCK: tl.constexpr):
    # Order-preserving uint32 keys of 8-row block maxima. The newest visible
    # block with a finite score is forced in.
    idx = start + tl.arange(0, BLOCK)
    in_range = idx < n
    x = tl.max(
        tl.load(
            row + idx[:, None] * 8 + tl.arange(0, 8)[None, :],
            mask=in_range[:, None],
            other=-float("inf"),
        ),
        axis=1,
    )
    x = tl.where((idx == latest) & (x > -float("inf")), float("inf"), x)
    valid = in_range & (x > -float("inf"))
    bits = x.to(tl.uint32, bitcast=True)
    key = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
    return idx, key, valid


@triton.jit(
    do_not_specialize=["visible_capacity"],
)
def _index_block_select_kernel(
    logits,
    visible,
    block_out,
    block_lens,
    width,
    stride_logits,
    stride_block_out,
    k,
    cap,
    visible_capacity,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0)
    row = logits + query.to(tl.int64) * stride_logits
    seen = tl.minimum(
        tl.maximum(tl.load(visible + query).to(tl.int64), 0), visible_capacity
    ).to(tl.int32)
    latest = tl.where(seen > 0, (seen - 1) // 8, -1)
    # Logits past the visible rows are -inf, so only visible blocks are read.
    n = tl.minimum(width // 8, (tl.maximum(seen, 0) + 7) // 8)
    out = block_out + query.to(tl.int64) * stride_block_out

    # MSB-first radix select of the k-th largest key, 8 bits per pass.
    bins = tl.arange(0, 256)
    prefix = tl.full([], 0, tl.uint32)
    high = tl.full([], 0, tl.uint32)
    remaining = k
    total = 0
    for p in tl.static_range(4):
        hist = tl.zeros([256], dtype=tl.int32)
        for start in range(0, n, BLOCK):
            _, key, valid = _block_select_keys(row, start, n, latest, BLOCK)
            match = valid & ((key & high) == prefix)
            bucket = ((key >> (24 - 8 * p)) & 255).to(tl.int32)
            hist += tl.histogram(bucket, 256, mask=match)
        if p == 0:
            total = tl.sum(hist)
        at_least = tl.sum(hist) - tl.cumsum(hist, 0) + hist
        digit = tl.max(tl.where(at_least >= remaining, bins, 0))
        above = tl.sum(tl.where(bins == digit, at_least - hist, 0))
        remaining -= above
        prefix |= digit.to(tl.uint32) << (24 - 8 * p)
        high |= tl.full([], 255, tl.uint32) << (24 - 8 * p)
    take_all = total <= k

    # Emit in block order: everything above the threshold, then the first
    # remaining ties.
    selected = 0
    ties = 0
    for start in range(0, n, BLOCK):
        idx, key, valid = _block_select_keys(row, start, n, latest, BLOCK)
        equal = (valid & (key == prefix)).to(tl.int32)
        tie_rank = ties + tl.cumsum(equal, 0) - equal
        take = valid & ((key > prefix) | ((equal != 0) & (tie_rank < remaining)))
        take = take | (take_all & valid)
        chosen = take.to(tl.int32)
        position = selected + tl.cumsum(chosen, 0) - chosen
        tl.store(out + position, idx, mask=take)
        selected += tl.sum(chosen)
        ties += tl.sum(equal)
    tl.store(block_lens + query, selected)
    for start in range(0, cap, BLOCK):
        pad = start + tl.arange(0, BLOCK)
        tl.store(out + pad, -1, mask=(pad >= selected) & (pad < cap))


@triton.jit
def _radix_digits(hist, k, PASSES: tl.constexpr):
    # Replay the MSB-first digit choices of the first PASSES 256-bin histograms.
    bins = tl.arange(0, 256)
    prefix = tl.full([], 0, tl.uint32)
    high = tl.full([], 0, tl.uint32)
    remaining = k
    total = 0
    for p in tl.static_range(PASSES):
        hist_p = tl.load(hist + p * 256 + bins)
        if p == 0:
            total = tl.sum(hist_p)
        at_least = tl.sum(hist_p) - tl.cumsum(hist_p, 0) + hist_p
        digit = tl.max(tl.where(at_least >= remaining, bins, 0))
        above = tl.sum(tl.where(bins == digit, at_least - hist_p, 0))
        remaining -= above
        prefix |= digit.to(tl.uint32) << (24 - 8 * p)
        high |= tl.full([], 255, tl.uint32) << (24 - 8 * p)
    return prefix, high, remaining, total


@triton.jit
def _visible_blocks(visible, query, n_blocks, visible_capacity):
    seen = tl.minimum(
        tl.maximum(tl.load(visible + query).to(tl.int64), 0), visible_capacity
    ).to(tl.int32)
    return seen, tl.minimum(n_blocks, (tl.maximum(seen, 0) + 7) // 8)


@triton.jit(
    do_not_specialize=["visible_capacity"],
)
def _block_keys_pass(
    logits,
    visible,
    keys,
    hist,
    n_blocks,
    stride_logits,
    visible_capacity,
    BLOCK: tl.constexpr,
):
    # Long rows, step 1: one key per visible block (0 marks no finite score),
    # and the histogram of the keys' top byte.
    query = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    seen, n = _visible_blocks(visible, query, n_blocks, visible_capacity)
    if start >= n:
        return
    latest = tl.where(seen > 0, (seen - 1) // 8, -1)
    row = logits + query.to(tl.int64) * stride_logits
    idx, key, valid = _block_select_keys(row, start, n, latest, BLOCK)
    key = tl.where(valid, key, 0)
    tl.store(
        keys + query.to(tl.int64) * n_blocks + idx,
        key.to(tl.int32, bitcast=True),
        mask=idx < n,
    )
    counts = tl.histogram((key >> 24).to(tl.int32), 256, mask=valid)
    bins = tl.arange(0, 256)
    tl.atomic_add(hist + query * 1024 + bins, counts, mask=counts > 0, sem="relaxed")


@triton.jit
def _load_block_keys(keys, query, start, n, n_blocks, BLOCK: tl.constexpr):
    idx = start + tl.arange(0, BLOCK)
    in_range = idx < n
    key = tl.load(
        keys + query.to(tl.int64) * n_blocks + idx, mask=in_range, other=0
    ).to(tl.uint32, bitcast=True)
    return idx, key, in_range & (key != 0)


@triton.jit(
    do_not_specialize=["visible_capacity"],
)
def _block_hist_pass(
    keys,
    visible,
    hist,
    n_blocks,
    k,
    visible_capacity,
    PASS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Long rows, steps 2-4: histogram of byte PASS among the keys that match
    # the digits chosen so far.
    query = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    _, n = _visible_blocks(visible, query, n_blocks, visible_capacity)
    if start >= n:
        return
    prefix, high, _, _ = _radix_digits(hist + query * 1024, k, PASS)
    _, key, valid = _load_block_keys(keys, query, start, n, n_blocks, BLOCK)
    match = valid & ((key & high) == prefix)
    bucket = ((key >> (24 - 8 * PASS)) & 255).to(tl.int32)
    counts = tl.histogram(bucket, 256, mask=match)
    bins = tl.arange(0, 256)
    tl.atomic_add(
        hist + query * 1024 + PASS * 256 + bins,
        counts,
        mask=counts > 0,
        sem="relaxed",
    )


@triton.jit(
    do_not_specialize=["visible_capacity"],
)
def _block_count_pass(
    keys,
    visible,
    hist,
    counts,
    n_blocks,
    k,
    chunks,
    visible_capacity,
    BLOCK: tl.constexpr,
):
    # Long rows, step 5: per chunk, keys above the threshold, ties, and valid keys.
    query = tl.program_id(0)
    chunk = tl.program_id(1)
    _, n = _visible_blocks(visible, query, n_blocks, visible_capacity)
    if chunk * BLOCK >= n:
        return
    prefix, _, _, _ = _radix_digits(hist + query * 1024, k, 4)
    _, key, valid = _load_block_keys(keys, query, chunk * BLOCK, n, n_blocks, BLOCK)
    out = counts + (query * chunks + chunk) * 3
    tl.store(out, tl.sum((valid & (key > prefix)).to(tl.int32)))
    tl.store(out + 1, tl.sum((valid & (key == prefix)).to(tl.int32)))
    tl.store(out + 2, tl.sum(valid.to(tl.int32)))


@triton.jit(
    do_not_specialize=["visible_capacity"],
)
def _block_emit_pass(
    keys,
    visible,
    hist,
    counts,
    block_out,
    block_lens,
    n_blocks,
    stride_block_out,
    k,
    cap,
    chunks,
    visible_capacity,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Long rows, step 6: the single-program emit, with the selections and
    # ties of earlier chunks taken from their counts.
    query = tl.program_id(0)
    chunk = tl.program_id(1)
    _, n = _visible_blocks(visible, query, n_blocks, visible_capacity)
    prefix, _, remaining, total = _radix_digits(hist + query * 1024, k, 4)
    take_all = total <= k
    others = tl.arange(0, CHUNKS)
    live = others < tl.cdiv(n, BLOCK)
    row_counts = counts + (query * chunks + others) * 3
    above = tl.load(row_counts, mask=live, other=0)
    equal = tl.load(row_counts + 1, mask=live, other=0)
    valid_count = tl.load(row_counts + 2, mask=live, other=0)
    out = block_out + query.to(tl.int64) * stride_block_out
    if chunk == 0:
        selected = tl.where(
            take_all, total, tl.sum(above) + tl.minimum(tl.sum(equal), remaining)
        )
        tl.store(block_lens + query, selected)
        for pad_start in range(0, cap, BLOCK):
            pad = pad_start + tl.arange(0, BLOCK)
            tl.store(out + pad, -1, mask=(pad >= selected) & (pad < cap))
    if chunk * BLOCK >= n:
        return
    before = others < chunk
    ties = tl.sum(tl.where(before, equal, 0))
    selected = tl.where(
        take_all,
        tl.sum(tl.where(before, valid_count, 0)),
        tl.sum(tl.where(before, above, 0)) + tl.minimum(ties, remaining),
    )
    idx, key, valid = _load_block_keys(keys, query, chunk * BLOCK, n, n_blocks, BLOCK)
    is_tie = (valid & (key == prefix)).to(tl.int32)
    tie_rank = ties + tl.cumsum(is_tie, 0) - is_tie
    take = valid & ((key > prefix) | ((is_tie != 0) & (tie_rank < remaining)))
    take = take | (take_all & valid)
    chosen = take.to(tl.int32)
    position = selected + tl.cumsum(chosen, 0) - chosen
    tl.store(out + position, idx, mask=take)


def index_block_select(
    logits, visible, candidate_topk, block_out, block_lens, *, visible_capacity
):
    """Select each query's best 8-row blocks from scored logits, position-sorted.

    Args:
        logits: FP32 [Q, width] full-selection scores with unit inner stride;
            columns at or past ``visible[q]`` must be -inf and are not read.
        visible: Contiguous int32/int64 [Q] raw visible row counts.
        visible_capacity: Page-table row capacity used to clamp lengths before
            narrowing to int32. This may exceed compact Reindex logits width.
        candidate_topk: Number of blocks to keep.
        block_out: Int32 [Q, cap] destination with unit inner stride. Row q
            receives the ids of its ``min(candidate_topk, width // 8)`` best
            blocks by maximum logit in ascending order, then -1. The block
            holding row ``visible[q] - 1`` is forced in when it has a finite
            score; equal-score boundary ties keep the lowest blocks.
        block_lens: Int32 [Q] destination for the number of ids written.

    Returns:
        None.
    """
    queries, width = logits.shape
    if not queries:
        return
    if queries > 1 and visible.stride(0) != 1:
        raise ValueError("block select requires contiguous visible row counts")
    k = min(int(candidate_topk), width // 8)
    if k < 1:
        block_out.fill_(-1)
        block_lens.zero_()
        return
    if logits.stride(1) != 1 or block_out.stride(1) != 1:
        raise ValueError("block select requires unit inner strides")
    n_blocks = width // 8
    if n_blocks > 16384:
        # One program per row serializes long rows (a 1M-row history is
        # 131072 blocks); split the same radix select across chunk programs.
        chunk = 2048
        chunks = triton.cdiv(n_blocks, chunk)
        grid = (queries, chunks)
        keys = torch.empty((queries, n_blocks), dtype=torch.int32, device=logits.device)
        hist = torch.zeros((queries, 4, 256), dtype=torch.int32, device=logits.device)
        counts = torch.empty(
            (queries, chunks, 3), dtype=torch.int32, device=logits.device
        )
        _block_keys_pass[grid](
            logits,
            visible,
            keys,
            hist,
            n_blocks,
            logits.stride(0),
            visible_capacity,
            BLOCK=chunk,
        )
        for p in range(1, 4):
            _block_hist_pass[grid](
                keys, visible, hist, n_blocks, k, visible_capacity, PASS=p, BLOCK=chunk
            )
        _block_count_pass[grid](
            keys,
            visible,
            hist,
            counts,
            n_blocks,
            k,
            chunks,
            visible_capacity,
            BLOCK=chunk,
        )
        _block_emit_pass[grid](
            keys,
            visible,
            hist,
            counts,
            block_out,
            block_lens,
            n_blocks,
            block_out.stride(0),
            k,
            block_out.shape[1],
            chunks,
            visible_capacity,
            CHUNKS=triton.next_power_of_2(chunks),
            BLOCK=chunk,
        )
        return
    _index_block_select_kernel[(queries,)](
        logits,
        visible,
        block_out,
        block_lens,
        width,
        logits.stride(0),
        block_out.stride(0),
        k,
        block_out.shape[1],
        visible_capacity,
        BLOCK=1024,
        num_warps=8,
    )


@register_kernel(
    "attention",
    "dsv41_compact_slots",
    name="triton_dsv41_compact_slots",
    solution="triton",
    signatures=_INTEGER_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def compact_slots(slots, lengths):
    out = torch.empty(slots.shape, dtype=slots.dtype, device=slots.device)
    counts = torch.empty(slots.shape[0], dtype=torch.int32, device=slots.device)
    if slots.shape[0]:
        enable_pdl = pdl_enabled()
        _compact_slots_kernel[(slots.shape[0],)](
            slots,
            lengths,
            out,
            counts,
            slots.shape[1],
            *slots.stride(),
            lengths.stride(0),
            BLOCK=triton.next_power_of_2(max(1, slots.shape[1])),
            enable_pdl=enable_pdl,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return out, counts


# Candidate budgets vary with history and are bounded by 2048 in _index_topk_outputs.
_SELECTION_BLOCKS = tuple(1 << bit for bit in range(12))
register_triton_warmup(
    _finish_selection,
    variants=lambda args: () if args["POSITION_SORT"] else ({"B": _SELECTION_BLOCKS},),
)
register_triton_warmup(
    _write_selection, variants=({"CANDIDATE_BLOCK": _SELECTION_BLOCKS},)
)


def _finish_write_selection_variants(args):
    """Build warmup specialization sets for ``_finish_write_selection``.

    Args:
        args: Mapping of bound launch argument names to values from an
            ordinary ``_finish_write_selection`` call. Inspects ``SLOTS``,
            ``POOL``, and ``S.dtype`` to select specializations compatible
            with the bound tensor dtypes and pointer types.

    Returns:
        Tuple of specialization dictionaries mapping ``tl.constexpr``
        parameter names (``BLOCK_SIZE``, ``HAS_CANDIDATES``,
        ``SHORT_ROWS_UNSCORED``, ``POOL``, ``POOL_BLOCK``, ``SLOTS``, and
        ``RATIO``) to tuples of candidate values whose Cartesian products
        are precompiled during warmup.
    """
    # Precompile every execution specialization reached after startup: Full
    # (row scoring, with/without pool across POOL_BLOCK), Dense Reindex, and
    # BF16 native Sparse Reindex (with/without SHORT_ROWS_UNSCORED). Guard SLOTS
    # on whether real slots tensors are bound so P/Req match runtime int64 ptrs.
    slots_variants = (
        ({"SLOTS": (False,), "RATIO": (1,)}, {"SLOTS": (True,), "RATIO": (1, 2)})
        if args["SLOTS"]
        else ({"SLOTS": (False,), "RATIO": (1,)},)
    )
    if args["S"].dtype == torch.bfloat16:
        if args["POOL"]:
            # Blackwell Full scoring passes BF16 row logits alongside a BF16
            # candidate pool (T.dtype == bfloat16). Warm every candidate-pool
            # block width so runtime pools never JIT-compile.
            base = (
                {
                    "BLOCK_SIZE": (1,),
                    "HAS_CANDIDATES": (False,),
                    "SHORT_ROWS_UNSCORED": (False,),
                    "POOL": (True,),
                    "POOL_BLOCK": _SELECTION_BLOCKS,
                },
            )
        else:
            base = (
                {
                    "BLOCK_SIZE": (1,),
                    "HAS_CANDIDATES": (False,),
                    "SHORT_ROWS_UNSCORED": (False,),
                    "POOL": (False,),
                    "POOL_BLOCK": (1,),
                },
                {
                    "BLOCK_SIZE": (8,),
                    "HAS_CANDIDATES": (True,),
                    "SHORT_ROWS_UNSCORED": (False, True),
                    "POOL": (False,),
                    "POOL_BLOCK": (1,),
                },
            )
    else:
        base = (
            {
                "BLOCK_SIZE": (1,),
                "HAS_CANDIDATES": (False,),
                "SHORT_ROWS_UNSCORED": (False,),
                "POOL": (False,),
                "POOL_BLOCK": (1,),
            },
            {
                "BLOCK_SIZE": (1,),
                "HAS_CANDIDATES": (False,),
                "SHORT_ROWS_UNSCORED": (False,),
                "POOL": (True,),
                "POOL_BLOCK": _SELECTION_BLOCKS,
            },
            {
                "BLOCK_SIZE": (8,),
                "HAS_CANDIDATES": (True,),
                "SHORT_ROWS_UNSCORED": (False,),
                "POOL": (False,),
                "POOL_BLOCK": (1,),
            },
        )
    variants = []
    for shape in base:
        for slot_cfg in slots_variants:
            variants.append(shape | slot_cfg)
    return tuple(variants)


register_triton_warmup(
    _finish_write_selection,
    variants=_finish_write_selection_variants,
)
register_triton_warmup(
    _finish_write_candidates,
    variants=({"pool_block": _SELECTION_BLOCKS},),
)
register_triton_warmup(
    _prepare_dense,
    variants=(
        {
            "contiguous_x": (True,),
            "aligned_16b": (False, True),
            "full_width": (False, True),
        },
        {
            "contiguous_x": (False,),
            "aligned_16b": (False,),
            "full_width": (False, True),
        },
    ),
)
register_triton_warmup(
    _reduce_blocks,
    variants=lambda args: (
        ({"aligned_16b": (False, True)},) if args["contiguous_pow2"] else ({},)
    ),
)
# Canonical windows pass a row slice, reordered subsets an index tensor.
register_triton_warmup(_prefill_indices_kernel, variants=({"HAS_ROWS": (False, True)},))


def _selection_table_ratio_variants(args):
    return ({"RATIO": tuple(sorted({1, args["RATIO"]}))},)


register_triton_warmup(
    _selection_table_kernel,
    variants=_selection_table_ratio_variants,
)
register_triton_warmup(
    _selection_table_active_kernel,
    variants=_selection_table_ratio_variants,
)


@triton.jit(
    do_not_specialize=["BS", "CAPACITY", "STRIDE", "LATEST_STRIDE", "LATEST_ROWS"]
)
def _verify_layout_kernel(
    Scores,
    Latest,
    Slots,
    ActiveCount,
    Rows,
    Indptr,
    Counts,
    Valid,
    BS,
    CAPACITY,
    STRIDE,
    LATEST_STRIDE,
    LATEST_ROWS,
    DRAFT: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_LATEST: tl.constexpr,
    HAS_ACTIVE_COUNT: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    index = tl.arange(0, BLOCK).to(tl.int64)
    request = index // DRAFT
    column = index % DRAFT
    active_bs = tl.load(ActiveCount).to(tl.int32) if HAS_ACTIVE_COUNT else BS
    live = request < active_bs
    if USE_LATEST:
        slot = tl.load(Slots + request, request < BS, 0).to(tl.int64)
        slot_valid = live & (slot >= 0) & (slot < LATEST_ROWS)
        latest_finite = slot_valid
        for j in tl.static_range(DRAFT):
            value = tl.load(Latest + slot * LATEST_STRIDE + j, slot_valid, 0)
            latest_finite = latest_finite & (tl.abs(value) < float("inf"))
    finite = tl.full((BLOCK,), True, tl.int1)
    survival = tl.full((BLOCK,), 1.0, tl.float32)
    for j in tl.static_range(DRAFT):
        score = tl.load(Scores + request * STRIDE + j, request < BS, 0)
        if USE_LATEST:
            value = tl.load(Latest + slot * LATEST_STRIDE + j, slot_valid, 0)
            score = tl.where(latest_finite, value, score)
        finite = finite & (tl.abs(score) < float("inf"))
        score = tl.minimum(tl.maximum(score, -60.0), 60.0)
        probability = tl.div_rn(1.0, 1.0 + libdevice.exp(-score))
        survival = survival * tl.where(j <= column, probability, 1.0)
    gain = tl.where(finite, survival, float("inf"))
    # Positive IEEE float bits sort in numeric order. The low word makes
    # ties deterministic in request/token order, preserving each prefix.
    key = (gain.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (
        0xFFFFFFFF - index.to(tl.uint64)
    )
    key = tl.where(live, key, 0)
    ordered = tl.sort(key, descending=True)
    extra = CAPACITY - BS
    cutoff = tl.sum(tl.where(index == extra - 1, ordered, 0), 0)
    selected = live & (extra > 0) & (key >= cutoff)
    unknown = tl.sum((live & ~finite & (column == 0)).to(tl.int32), 0)
    valid = unknown * DRAFT <= extra
    counts = tl.full((BLOCK,), 1, tl.int32)
    for j in tl.static_range(DRAFT):
        selected_index = tl.minimum(index * DRAFT + j, BLOCK - 1).to(tl.int32)
        counts += tl.gather(selected.to(tl.int32), selected_index, axis=0)
    counts = tl.where(index < BS, tl.where(valid, counts, 1), 0)
    ends = tl.cumsum(counts, 0)
    tl.store(Counts + index, counts.to(tl.int64), index < BS)
    tl.store(Indptr + index + 1, ends.to(tl.int64), index < BS)
    tl.store(Indptr, 0)
    tl.store(Valid, valid)
    # Upper bound over cumulative lengths maps each packed output to its owner.
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), BS, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.gather(ends, tl.minimum(mid, BLOCK - 1), axis=0)
        active = lo < hi
        right = end <= index
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    owner = tl.minimum(lo, BS - 1)
    before = tl.gather(ends, tl.maximum(owner - 1, 0), axis=0)
    before = tl.where(owner == 0, 0, before)
    total = tl.sum(counts, 0)
    rows = owner.to(tl.int64) * (DRAFT + 1) + index - before
    tl.store(Rows + index, tl.where(index < total, rows, 0), index < CAPACITY)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_verify_layout",
    name="triton_dsv41_verify_layout",
    solution="triton",
    capability=_CAPABILITY,
    signatures=[format_signature(x=dense_tensor_format(torch.float32))],
    traits={},
    priority=Priority.PORTABLE + 1,
)
def triton_dsv41_verify_layout(
    scores,
    query_capacity,
    rows_out,
    indptr_out,
    counts_out,
    valid_out,
    latest_scores=None,
    request_slots=None,
    active_count=None,
):
    bs, draft = scores.shape
    block = triton.next_power_of_2(bs * (draft + 1))
    enable_pdl = pdl_enabled()
    _verify_layout_kernel[(1,)](
        scores,
        latest_scores,
        request_slots,
        active_count,
        rows_out,
        indptr_out,
        counts_out,
        valid_out,
        bs,
        query_capacity,
        scores.stride(0),
        latest_scores.stride(0) if latest_scores is not None else 0,
        latest_scores.shape[0] if latest_scores is not None else 0,
        DRAFT=draft,
        BLOCK=block,
        USE_LATEST=latest_scores is not None,
        HAS_ACTIVE_COUNT=active_count is not None,
        enable_pdl=enable_pdl,
        num_warps=4,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(
    do_not_specialize=["page_stride", "pages"],
    do_not_specialize_on_alignment=["descriptor"],
)
def _snapshot_swa_prefix(
    cache,
    descriptor,
    page_stride,
    pages,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    QUANTIZED: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    FORMAT: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    vectorized_swa: tl.constexpr,
    row_tile: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    slots = tl.load(descriptor).to(tl.pointer_type(tl.int64))
    out_addr = tl.load(descriptor + 1)
    count = tl.load(descriptor + 2)
    tl.device_assert(count <= tl.load(descriptor + 3), "SWA snapshot exceeds workspace")
    pid = tl.program_id(0).to(tl.int64)
    capacity = pages.to(tl.int64) * 64
    if vectorized_swa:
        # Vectorized 128-bit page-planar FP8 SWA decode matching
        # _gather_swa_u32_kernel (128 uint32 data words + 4 uint32 scale words).
        c_u32 = cache.to(tl.pointer_type(tl.uint32))
        out_aligned = (out_addr & 3) == 0
        out_u32 = out_addr.to(tl.pointer_type(tl.uint32))
        out_bf16 = out_addr.to(tl.pointer_type(tl.bfloat16))
        cp_vec = page_stride.to(tl.int64) // 16
        w = tl.arange(0, 128)[None, :]
        grp = w // 8
        o_u32_col = tl.arange(0, 256)[None, :]
        o_bf16_col = tl.arange(0, 512)[None, :]
        step = tl.num_programs(0).to(tl.int64) * row_tile
        row_base = pid * row_tile
        while row_base < count:
            rows = row_base + tl.arange(0, row_tile)
            rmask = rows < count
            slot = tl.load(slots + rows, mask=rmask, other=-1).to(tl.int64)
            valid = rmask & (slot >= 0) & (slot < capacity)
            slot = tl.where(valid, slot, 0)
            page = slot // 64
            prow = slot % 64
            pbase = c_u32 + (page[:, None] * cp_vec) * 4

            word = tl.load(
                pbase + prow[:, None] * 128 + w, mask=valid[:, None], other=0
            )
            sw_word = tl.load(
                pbase + 64 * 128 + prow[:, None] * 4 + (grp // 4),
                mask=valid[:, None],
                other=0,
            )
            s_byte = ((sw_word >> ((grp & 3) * 8)) & 0xFF).to(tl.int32)
            scale = tl.where(
                s_byte == 0,
                2.0**-127,
                (s_byte << 23).to(tl.float32, bitcast=True),
            )
            b0 = (
                (word & 0xFF)
                .to(tl.uint8)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
            )
            b1 = (
                ((word >> 8) & 0xFF)
                .to(tl.uint8)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
            )
            b2 = (
                ((word >> 16) & 0xFF)
                .to(tl.uint8)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
            )
            b3 = (
                ((word >> 24) & 0xFF)
                .to(tl.uint8)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
            )
            v0 = tl.where(valid[:, None], b0 * scale, 0.0).to(tl.bfloat16)
            v1 = tl.where(valid[:, None], b1 * scale, 0.0).to(tl.bfloat16)
            v2 = tl.where(valid[:, None], b2 * scale, 0.0).to(tl.bfloat16)
            v3 = tl.where(valid[:, None], b3 * scale, 0.0).to(tl.bfloat16)
            if out_aligned:
                p0 = (v1.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v0.to(
                    tl.uint16, bitcast=True
                ).to(tl.uint32)
                p1 = (v3.to(tl.uint16, bitcast=True).to(tl.uint32) << 16) | v2.to(
                    tl.uint16, bitcast=True
                ).to(tl.uint32)
                p01 = tl.reshape(tl.join(p0, p1), (row_tile, 256))
                tl.store(
                    out_u32 + rows[:, None] * 256 + o_u32_col,
                    p01,
                    mask=rmask[:, None],
                    eviction_policy="evict_first",
                )
            else:
                v0123 = tl.reshape(
                    tl.join(tl.join(v0, v2), tl.join(v1, v3)), (row_tile, 512)
                )
                tl.store(
                    out_bf16 + rows[:, None] * 512 + o_bf16_col,
                    v0123,
                    mask=rmask[:, None],
                    eviction_policy="evict_first",
                )
            row_base += step
    else:
        out = out_addr.to(tl.pointer_type(tl.bfloat16))
        row = pid
        while row < count:
            # _gather_kernel addresses its row by program_id(0).
            offset = row - pid
            _gather_kernel(
                cache,
                slots + offset,
                out + offset * 512,
                page_stride,
                ROW_BYTES,
                1,
                512,
                1,
                64,
                capacity,
                512,
                GROUP,
                VALUES,
                QUANTIZED,
                SCALE_BYTES,
                FORMAT,
                True,
            )
            row += tl.num_programs(0)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "attention",
    "dsv41_snapshot_swa_prefix",
    name="triton_dsv41_snapshot_swa_prefix",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_BYTE_SIGNATURES,
    traits={},
    priority=Priority.PORTABLE,
)
def triton_dsv41_snapshot_swa_prefix(cache, descriptor, cache_format):
    _cache(cache, cache_format)
    if cache_format not in _PAGED_FORMATS["swa"].values() or cache.stride()[1:] != (
        cache.shape[2],
        1,
    ):
        raise ValueError("SWA snapshot requires contiguous SWA page bytes")
    if (
        descriptor.shape != (6,)
        or descriptor.dtype != torch.int64
        or not descriptor.is_contiguous()
    ):
        raise ValueError("SWA snapshot requires six contiguous int64 descriptor words")
    _same_device(cache, (descriptor,))
    _, group, values, row_bytes, quantized = _layout(cache_format)
    vectorized_swa = (
        cache.device.type == "cuda"
        and cache_format == "swa"
        and cache.stride(0) >= 0
        and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0
    )
    enable_pdl = pdl_enabled()
    grid_ctas = (
        max(1, min(current_platform().sm_count * 4, 512)) if vectorized_swa else 256
    )
    _snapshot_swa_prefix[(grid_ctas,)](
        cache,
        descriptor,
        cache.stride(0),
        cache.shape[0],
        group,
        values,
        quantized,
        _scale_bytes(cache_format),
        cache_format,
        row_bytes,
        vectorized_swa=vectorized_swa,
        row_tile=4,
        enable_pdl=enable_pdl,
        num_warps=4,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(
    do_not_specialize=[
        "bs",
        "padded_bs",
        "context_advance",
        "min_batch_size",
        "min_gain",
        "num_profiles",
        "num_candidates",
        "latest_rows",
        "latest_stride",
        "prof_stride",
    ],
    do_not_specialize_on_alignment=[
        "latest_ptr",
        "slots_ptr",
        "seq_lens_ptr",
        "prof_ranges_ptr",
        "prof_native_ms_ptr",
        "prof_capacities_ptr",
        "prof_step_ms_ptr",
        "out_ptr",
    ],
)
def _select_verify_budget_kernel(
    latest_ptr,
    slots_ptr,
    seq_lens_ptr,
    prof_ranges_ptr,
    prof_native_ms_ptr,
    prof_capacities_ptr,
    prof_step_ms_ptr,
    out_ptr,
    bs,
    padded_bs,
    context_advance,
    min_batch_size,
    min_gain,
    num_profiles,
    num_candidates,
    latest_rows,
    latest_stride,
    prof_stride,
    draft: tl.constexpr,
    block: tl.constexpr,
    req_block: tl.constexpr,
    prof_block: tl.constexpr,
    cap_block: tl.constexpr,
):
    full = (padded_bs * (draft + 1)).to(tl.int32)
    req = tl.arange(0, req_block)
    req_ok = req < bs
    seq_len = tl.load(seq_lens_ptr + req, mask=req_ok, other=0).to(tl.int32)
    has_zero_ctx = tl.sum((req_ok & (seq_len <= 0)).to(tl.int32), axis=0) > 0
    min_ctx = tl.where(
        bs > 0, tl.min(tl.where(req_ok, seq_len, 0x7FFFFFFF), axis=0), 0
    ).to(tl.int32)
    max_ctx = tl.where(bs > 0, tl.max(tl.where(req_ok, seq_len, 0), axis=0), 0).to(
        tl.int32
    )
    upper_ctx = max_ctx + context_advance

    index = tl.arange(0, block).to(tl.int64)
    request = index // draft
    column = index % draft
    live = request < bs
    slot = tl.load(slots_ptr + request, mask=live, other=0).to(tl.int64)
    slot_ok = live & (slot >= 0) & (slot < latest_rows)

    finite = slot_ok
    survival = tl.full((block,), 1.0, tl.float32)
    for j in tl.static_range(draft):
        value = tl.load(latest_ptr + slot * latest_stride + j, mask=slot_ok, other=0.0)
        finite = finite & (tl.abs(value) < float("inf"))
        clamped = tl.minimum(tl.maximum(value, -60.0), 60.0)
        prob = tl.div_rn(1.0, 1.0 + libdevice.exp(-clamped))
        survival = survival * tl.where(j <= column, prob, 1.0)
    invalid_slots = tl.sum((live & ~finite).to(tl.int32), axis=0)

    masked_gain = tl.where(live, survival, -1.0)
    sorted_gains = tl.sort(masked_gain, descending=True)
    positive_gains = tl.where(sorted_gains >= 0.0, sorted_gains, 0.0)
    cum_gains = tl.cumsum(positive_gains, axis=0)

    prof_idx = tl.arange(0, prof_block)
    prof_ok = prof_idx < num_profiles
    p_min = tl.load(prof_ranges_ptr + prof_idx * 2, mask=prof_ok, other=0).to(tl.int32)
    p_max = tl.load(prof_ranges_ptr + prof_idx * 2 + 1, mask=prof_ok, other=0).to(
        tl.int32
    )
    prof_match = prof_ok & (upper_ctx >= p_min) & (upper_ctx <= p_max)
    best_prof = tl.min(tl.where(prof_match, prof_idx, prof_block), axis=0)
    has_profile = best_prof < num_profiles

    native_vals = tl.load(prof_native_ms_ptr + prof_idx, mask=prof_ok, other=1.0).to(
        tl.float32
    )
    native_ms = tl.sum(tl.where(prof_idx == best_prof, native_vals, 0.0), axis=0)
    safe_prof = tl.minimum(best_prof, tl.maximum(num_profiles - 1, 0)).to(tl.int64)

    cap_idx = tl.arange(0, cap_block)
    cap_ok = cap_idx < num_candidates
    caps = tl.load(prof_capacities_ptr + cap_idx, mask=cap_ok, other=full).to(tl.int32)
    step_vals = tl.load(
        prof_step_ms_ptr + safe_prof * prof_stride + cap_idx, mask=cap_ok, other=-1.0
    ).to(tl.float32)

    extra_k = tl.minimum(tl.maximum(caps - padded_bs, 0), bs * draft)
    pos_k = tl.maximum(extra_k - 1, 0)
    prefix_k = tl.gather(cum_gains, pos_k, axis=0)
    prefix_k = tl.where(extra_k > 0, prefix_k, 0.0)
    reward_k = bs.to(tl.float32) + prefix_k

    full_k = bs * draft
    full_pos = tl.maximum(full_k - 1, 0)
    full_prefix = tl.sum(tl.where(index == full_pos, cum_gains, 0.0), axis=0)
    full_reward = tl.where(
        full_k > 0, bs.to(tl.float32) + full_prefix, bs.to(tl.float32)
    )
    threshold = (full_reward / tl.maximum(native_ms, 1e-30)) * (1.0 + min_gain)

    cand_ok = (
        cap_ok
        & (caps >= padded_bs)
        & (caps < full)
        & (step_vals > 0.0)
        & (step_vals < float("inf"))
    )
    rates = tl.where(cand_ok, reward_k / step_vals, -1.0)
    best_rate = tl.max(rates, axis=0)
    improved = (
        (bs >= min_batch_size)
        & (bs > 0)
        & (~has_zero_ctx)
        & (invalid_slots == 0)
        & has_profile
        & (native_ms > 0.0)
        & (native_ms < float("inf"))
        & (best_rate > threshold)
    )
    winner_idx = tl.min(
        tl.where(cand_ok & (rates == best_rate), cap_idx, cap_block), axis=0
    )
    winner_q = tl.sum(tl.where(cap_idx == winner_idx, caps, 0), axis=0).to(tl.int32)
    selected_q = tl.where(improved, winner_q, full).to(tl.int32)

    out_idx = tl.arange(0, 4)
    out_vals = tl.where(
        out_idx == 0, selected_q, tl.where(out_idx == 1, min_ctx, max_ctx)
    )
    tl.store(out_ptr + out_idx, out_vals, mask=out_idx < 3)


@register_kernel(
    "attention",
    "dsv41_select_verify_budget",
    name="triton_dsv41_select_verify_budget",
    solution="triton",
    capability=_CAPABILITY,
    signatures=[format_signature(x=dense_tensor_format(torch.float32))],
    traits={},
    priority=Priority.PORTABLE + 1,
)
def triton_dsv41_select_verify_budget(
    latest_scores: torch.Tensor,
    request_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    profile_ranges: torch.Tensor,
    profile_native_ms: torch.Tensor,
    profile_capacities: torch.Tensor,
    profile_step_ms: torch.Tensor,
    selected_out: torch.Tensor,
    padded_bs: int,
    context_advance: int,
    min_batch_size: int,
    min_gain: float,
) -> None:
    """Select an adaptive verification budget on GPU via Triton.

    Args:
        latest_scores: Slot-indexed FP32 confidence logits ``[slots, draft]``.
        request_slots: Active request slot indices ``[bs]`` on device.
        seq_lens: Active request sequence lengths ``[bs]`` on device.
        profile_ranges: Calibration context intervals ``[P, 2]`` in int32.
        profile_native_ms: Full-width latency ``[P]`` in FP32 milliseconds.
        profile_capacities: Candidate query capacities ``[C]`` in int32.
        profile_step_ms: Candidate latencies ``[P, C]`` in FP32 milliseconds.
        selected_out: Output int32 buffer ``[3]`` receiving
            ``[selected_q, min_ctx, max_ctx]``.
        padded_bs: Captured decode graph batch size.
        context_advance: Context headroom added to ``max(seq_lens)``.
        min_batch_size: Minimum live batch size eligible for shortening.
        min_gain: Minimum relative throughput gain required to shorten.
    """
    if not latest_scores.is_cuda:
        raise ValueError("device budget selection requires a CUDA or ROCm GPU")
    bs = int(request_slots.shape[0])
    draft = int(latest_scores.shape[1])
    num_profiles = int(profile_ranges.shape[0])
    num_candidates = int(profile_capacities.shape[0])
    _select_verify_budget_kernel[(1,)](
        latest_scores,
        request_slots,
        seq_lens,
        profile_ranges,
        profile_native_ms,
        profile_capacities,
        profile_step_ms,
        selected_out,
        bs,
        padded_bs,
        context_advance,
        min_batch_size,
        float(min_gain),
        num_profiles,
        num_candidates,
        latest_scores.shape[0],
        latest_scores.stride(0),
        profile_step_ms.stride(0),
        draft=draft,
        block=triton.next_power_of_2(max(padded_bs * draft, 1)),
        req_block=triton.next_power_of_2(max(padded_bs, 1)),
        prof_block=triton.next_power_of_2(max(num_profiles, 16)),
        cap_block=triton.next_power_of_2(max(num_candidates, 128)),
        num_warps=4,
    )
