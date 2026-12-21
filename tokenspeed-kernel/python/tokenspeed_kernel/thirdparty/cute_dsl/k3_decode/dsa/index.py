# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Adapted from vLLM's Kimi-K3 specialized_decode/cutedsl/dsa/index.py.

Pack strided index queries into separate E2M1 and UE8M0 planes, fold head
weights, and write owned index keys with TokenSpeed's LayerNorm arithmetic.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.host import fake
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.primitives import (
    asm,
    at,
    bits_float,
    load_bf16x8,
    load_words,
    mul2,
    store_words,
    unpack_bf16,
)
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.dsa.front import (
    DIM,
    MXFP4_AMAX_FLOOR,
    MXFP4_CODE_BYTES,
    abs_f32,
    div_rn,
    max3_f32,
    max_f32,
    normalize_index_key,
    rcp_rn,
    store_u16,
    ue8m0_exponent,
)

WARPS = 4
HEADS_PER_CTA = 2 * WARPS


@asm(Uint32, pure=True)
def pack_e2m1(values):
    """Eight values in one word, with the even elements in the low nibbles."""
    code = "{ .reg .b8 b0,b1,b2,b3; cvt.rn.satfinite.e2m1x2.f32 b0,$2,$1; "
    code += "cvt.rn.satfinite.e2m1x2.f32 b1,$4,$3; "
    code += "cvt.rn.satfinite.e2m1x2.f32 b2,$6,$5; "
    code += "cvt.rn.satfinite.e2m1x2.f32 b3,$8,$7; mov.b32 $0,{b0,b1,b2,b3}; }"
    return code, "=r,f,f,f,f,f,f,f,f", values


def quantize(values, first_lane):
    """A scale covers four lanes of Q or eight lanes of K, always 32 values."""
    group = 32 // len(values)
    amax = Float32(MXFP4_AMAX_FLOOR)
    for v in values:
        amax = max_f32(amax, abs_f32(v))
    for shift in range(group.bit_length() - 1):
        amax = max_f32(amax, cute.arch.shuffle_sync_bfly(amax, 1 << shift))
    exponent = ue8m0_exponent(div_rn(amax, Float32(6.0)))
    inv = rcp_rn(bits_float(exponent << Int32(23)))
    packed = pack_e2m1(
        tuple(x * inv for x in values) + (Float32(0),) * (8 - len(values))
    )
    scales = Uint32(0)
    for i in range(4):
        byte = cute.arch.shuffle_sync(exponent, first_lane + i * group)
        scales |= Uint32(byte) << Uint32(8 * i)
    return packed, scales


class DsaIndexPack:
    """The first CTAs write one key per warp. The rest pack two heads per warp."""

    def __init__(self, heads, page_size, enable_pdl):
        self.heads = heads
        self.tiles = (heads + HEADS_PER_CTA - 1) // HEADS_PER_CTA
        self.page_size = page_size
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(self, *args):
        rows = args[0].shape[0]
        key_blocks = cute.ceil_div(rows, WARPS)
        self.kernel(*args[:-1]).launch(
            grid=(key_blocks + rows * self.tiles, 1, 1),
            block=(32 * WARPS, 1, 1),
            stream=args[-1],
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q,
        key,
        gamma,
        beta,
        slots,
        mask,
        weights,
        cache,
        codes,
        scales,
        folded,
        eps: Float32,
        scale: Float32,
        page_bytes: Int64,
    ):
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        half, part = lane // 16, lane % 16
        key_blocks = cute.ceil_div(q.shape[0], WARPS)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        if block < key_blocks:
            token = Int64(block) * WARPS + warp
            write = token < q.shape[0]
            if cutlass.const_expr(mask is not None):
                if write:
                    write = mask[token] != Uint8(0)
            if write:
                x = [Float32(key[token, 4 * lane + j]) for j in range(4)]
                w = [Float32(gamma[4 * lane + j]) for j in range(4)]
                b = [Float32(beta[4 * lane + j]) for j in range(4)]
                normalized = normalize_index_key(x, w, b, eps)
                data, exp = quantize(normalized, Int32(0))
                slot = Int64(slots[token])
                page = slot // self.page_size
                offset = slot % self.page_size
                base = cache.iterator + page * page_bytes
                store_u16(base + offset * MXFP4_CODE_BYTES + 2 * lane, data)
                if lane == 0:
                    store_words(
                        base + self.page_size * MXFP4_CODE_BYTES + offset * 4, (exp,)
                    )
        else:
            token = Int64((block - key_blocks) // self.tiles)
            tile = (block - key_blocks) % self.tiles
            head = tile * HEADS_PER_CTA + warp * 2 + half
            # Both halves participate in the scale shuffles on a partial tile.
            src = head
            if cutlass.const_expr(self.heads % HEADS_PER_CTA):
                src = min(head, self.heads - 1)
            values = load_bf16x8(at(q, token, src, part * 8), mutable=True)
            packed, word = quantize(values, half * 16)
            if head < self.heads:
                store_words(at(codes, token, head, part * 4), (packed,))
                if part == 0:
                    scales[token, head] = Int32(word)
                    if cutlass.const_expr(weights is not None):
                        w = Float32(weights[token, head])
                        folded[token, head] = folded.element_type(w * scale)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def compile_index_pack(
    heads,
    page_size,
    norm_type,
    bias_type,
    slot_type,
    masked,
    weight_type,
    folded_type,
    enable_pdl,
):
    """Compile per model geometry and dtype. Batch sizes and row pitches are dynamic."""
    rows = cute.sym_int()
    stride = cute.sym_int64
    args = (
        fake((rows, heads, DIM), (stride(), stride(), 1)),
        fake((rows, DIM), (stride(), 1), align=2),
        fake((DIM,), dtype=norm_type, align=norm_type.itemsize),
        fake((DIM,), dtype=bias_type, align=bias_type.itemsize),
        fake((rows,), (stride(),), slot_type, slot_type.itemsize),
        fake((rows,), (stride(),), torch.uint8, 1) if masked else None,
        (
            fake((rows, heads), (stride(), 1), weight_type, weight_type.itemsize)
            if weight_type
            else None
        ),
        fake((cute.sym_int64(), cute.sym_int()), (stride(), 1), torch.uint8, 4),
        fake((rows, heads, MXFP4_CODE_BYTES), dtype=torch.uint8, align=4),
        fake((rows, heads), dtype=torch.int32, align=4),
        (
            fake((rows, heads), dtype=folded_type, align=folded_type.itemsize)
            if folded_type
            else None
        ),
        Float32(0),
        Float32(0),
        Int64(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return cute.compile(
        DsaIndexPack(heads, page_size, enable_pdl), *args, options="--enable-tvm-ffi"
    )


def _pack_query_half(pointer, half):
    """Pack two 32-channel groups and assemble the head's four scale bytes."""
    codes = ()
    scales = Uint32(0)
    for group in range(2):
        values = ()
        for offset in (0, 16):
            words = load_words(
                pointer + group * 32 + offset, count=8, cache_policy="", mutable=True
            )
            values += tuple(unpack_bf16(word) for word in words)
        amax = Float32(MXFP4_AMAX_FLOOR)
        for lo, hi in values:
            amax = max3_f32(amax, abs_f32(lo), abs_f32(hi))
        exponent = ue8m0_exponent(div_rn(amax, Float32(6.0)))
        # Negate the unbiased exponent. An infinite scale has reciprocal +0.
        inverse_exponent = cutlass.max(Int32(254) - exponent, Int32(0))
        inv = bits_float(inverse_exponent << Int32(23))
        scales |= Uint32(exponent) << Uint32(8 * group)
        for i in range(0, 16, 4):
            scaled = ()
            for pair in values[i : i + 4]:
                scaled += mul2(pair, (inv, inv))
            codes += (pack_e2m1(scaled),)
    scales <<= Uint32(half * 16)
    return codes, scales | cute.arch.shuffle_sync_bfly(scales, 1)


class DsaIndexQueryPack:
    """One warp packs 16 heads, with two lanes per head."""

    def __init__(self, heads, enable_pdl):
        self.heads = heads
        self.tiles = (heads + 15) // 16
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(self, *args):
        self.kernel(*args[:-1]).launch(
            grid=(args[0].shape[0] * self.tiles, 1, 1),
            block=(32, 1, 1),
            stream=args[-1],
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(self, q, weights, codes, scales, folded, scale: Float32):
        block, _, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        token = Int64(block // self.tiles)
        head = (block % self.tiles) * 16 + lane // 2
        half = lane % 2
        # Keep every lane active for the scale shuffle on a partial tile.
        src = head
        if cutlass.const_expr(self.heads % 16):
            src = min(head, self.heads - 1)
        pointer = at(q, token, src, half * 64)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(weights is not None):
            weight = Float32(weights[token, src])
        words, word = _pack_query_half(pointer, half)
        if head < self.heads:
            dest = at(codes, token, head, half * 32)
            store_words(dest, words[:4])
            store_words(dest + 16, words[4:])
            if half == 0:
                scales[token, head] = Int32(word)
                if cutlass.const_expr(weights is not None):
                    folded[token, head] = folded.element_type(weight * scale)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@functools.cache
def compile_index_query_pack(heads, weight_type, folded_type, enable_pdl):
    """Token counts and row pitches remain dynamic across batches."""
    rows = cute.sym_int()
    stride = cute.sym_int64
    return cute.compile(
        DsaIndexQueryPack(heads, enable_pdl),
        fake((rows, heads, DIM), (stride(), stride(), 1), align=32),
        (
            fake((rows, heads), (stride(), 1), weight_type, weight_type.itemsize)
            if weight_type
            else None
        ),
        fake((rows, heads, MXFP4_CODE_BYTES), dtype=torch.uint8, align=16),
        fake((rows, heads), dtype=torch.int32, align=4),
        (
            fake((rows, heads), dtype=folded_type, align=folded_type.itemsize)
            if folded_type
            else None
        ),
        Float32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
