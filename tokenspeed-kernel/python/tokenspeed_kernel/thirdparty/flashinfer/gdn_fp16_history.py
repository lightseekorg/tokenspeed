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


"""Direct-input launch for FlashInfer's nonpersistent Rubin retained GDN kernel."""

from functools import lru_cache, partial

import torch


@lru_cache(maxsize=128)
def _compile(
    device, tokens, heads, value_heads, pitches, heads_per_cta, paged, packed_page_bits
):
    from cutlass import BFloat16, Float16, Float32, Int32, cute
    from flashinfer.gdn_kernels import gdn_replay_mtp_umma_rubin as fi

    target = fi.gdn_device_target(device)
    batch, pool = cute.sym_int(), cute.sym_int()
    dense = fi.U.make_fake_tensor_lead_dyn
    qkv = [
        dense(BFloat16, (batch, tokens, h, 128), 8, (tokens, pitch, 128))
        for h, pitch in zip((heads, heads, value_heads), pitches, strict=True)
    ]
    gate = cute.runtime.make_fake_tensor(
        BFloat16,
        (batch, tokens, value_heads),
        stride=(cute.sym_int64(), cute.sym_int64(), 1),
        assumed_align=2,
    )
    row = dense(Int32, (batch,), 1)
    decay = dense(Float32, (value_heads,), 1)
    out = dense(BFloat16, (batch, tokens, value_heads, 128), 8)
    replay = fi.GdnReplayMtpUmmaRubin
    if paged:
        from tokenspeed_kernel.thirdparty.flashinfer.gdn_paged_history import (
            PagedGdnReplay,
        )

        replay = partial(PagedGdnReplay, packed_page_bits=packed_page_bits)
    # At T=4 with three value heads per CTA, the shorter FI read-modify-
    # write loop keeps mixed flush and verify batches close to dense replay.
    # On this build small_b selects the loop and its FP16 x FP32 FMAs.
    compact_flush = (
        packed_page_bits is not None
        and tokens == 4
        and heads_per_cta == 3
        and (target.major, target.minor) in fi._FHFMA2_CC
    )
    kernel = replay(
        tokens,
        heads,
        value_heads,
        u_bf16=False,
        hpc=heads_per_cta,
        mixed_fma=(target.major, target.minor) in fi._FHFMA2_CC,
        small_b=compact_flush or fi._small_b_build(target, heads, value_heads),
    )
    if compact_flush:
        # FI splits each 64-column half into TMEM reads of ldn columns.
        kernel.ldn = 16
        kernel.ngrp = 64 // kernel.ldn
    # Row reordering and stochastic rounding are off. The paged adapter
    # uses the row_order operand for its independent state indices.
    opts = fi.gdn_compile_options(device, cute.EnableTVMFFI(True))
    return cute.compile[opts](
        kernel,
        *qkv,
        gate,
        gate,
        decay,
        decay,
        dense(Float16, (cute.sym_int() if paged else pool, value_heads, 128, 128), 8),
        row,
        dense(BFloat16, (pool, heads, 32, 128), 8),
        dense(Float16, (pool, value_heads, 32, 128), 8),
        dense(Float32, (pool, value_heads, 32), 1),
        row,
        row,
        row,
        out,
        row,
        Float32(1),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )


@lru_cache(maxsize=32)
def _compile_tiers(
    device, tokens, heads, value_heads, pitches, paged, packed_page_bits
):
    # FlashInfer picks the value heads per CTA from the batch size: 1, then 2
    # when it divides the value heads of a key head, then all of them. Compile
    # every tier with the first launch, so that a batch size seen later cannot
    # compile on the forward thread.
    heads_per_key = value_heads // heads
    tiers = {1, heads_per_key, 2 if heads_per_key % 2 == 0 else 1}
    return {
        hpc: _compile(
            device, tokens, heads, value_heads, pitches, hpc, paged, packed_page_bits
        )
        for hpc in sorted(tiers)
    }


def verify_fp16_history(
    q,
    k,
    v,
    *,
    a,
    b,
    A_log,
    dt_bias,
    state,
    pages,
    keys,
    updates,
    gates,
    lengths,
    bases,
    output,
    scale,
    flush_min,
    state_pages=None,
    packed_page_bits=None,
):
    """Apply a retained FI verify round into a caller-owned contiguous BF16 output.

    Q/K/V are BF16 request-major views with dense head dimensions. The BF16 gates
    a and b share a row layout, including views into a wider projection. State
    is [slots, HV, 128, 128] in FP16. With a separate int32 state_pages
    vector, its first dimension indexes physical pages with a padded stride.
    With packed_page_bits, pages contains the physical page in the low
    bits and the execution slot above them. Negative words skip the row.
    The BF16 K, FP16 U and FP32 log-decay buffers have 32 ring entries
    per execution slot and head. Pages, lengths and bases are
    batch-indexed int32 vectors. A_log and dt_bias are contiguous FP32 vectors.
    Negative pages leave their output rows untouched. The caller owns the output
    until its last consumer, handles padding, and advances cursors after acceptance.
    """
    from flashinfer.gdn_kernels import gdn_replay_mtp_umma_rubin as fi

    batch, tokens, heads, dim = q.shape
    hv = v.shape[2]
    target = fi.gdn_device_target(q.device)
    if (target.major, target.minor) != (10, 7):
        raise ValueError("the direct FI retained prototype targets SM107")
    if (
        dim != 128
        or not 1 <= tokens <= 8
        or not 1 <= flush_min <= 17 - tokens
        or hv % heads
        or not 1 <= hv // heads <= 4
    ):
        raise ValueError(
            "unsupported retained GDN head geometry, verify width or flush threshold"
        )
    if k.shape != q.shape or v.shape != (batch, tokens, hv, dim):
        raise ValueError("inconsistent Q/K/V geometry")
    device = q.device
    for x in (q, k, v):
        if (
            x.dtype != torch.bfloat16
            or x.device != device
            or x.stride()[2:] != (dim, 1)
            or x.stride(1) % dim
            or x.stride(1) < x.shape[2] * dim
            or x.stride(0) % 8
            or x.stride(0) < (tokens - 1) * x.stride(1) + x.shape[2] * dim
            or x.data_ptr() % 16
        ):
            raise ValueError(
                "expected aligned BF16 Q/K/V with nonoverlapping head-dense rows"
            )
    if (
        a.shape != (batch, tokens, hv)
        or b.shape != a.shape
        or b.stride() != a.stride()
        or a.stride(2) != 1
        or a.stride(1) < hv
        or a.stride(0) < (tokens - 1) * a.stride(1) + hv
        or any(g.dtype != torch.bfloat16 or g.device != device for g in (a, b))
    ):
        raise ValueError("expected BF16 gates with matching nonoverlapping row strides")
    pool = keys.shape[0]
    if packed_page_bits is not None and (
        state_pages is not None
        or not 1 <= packed_page_bits <= 30
        or state.size(0) > 1 << packed_page_bits
        or pool - 2 >= 1 << (31 - packed_page_bits)
    ):
        raise ValueError("invalid packed GDN page or slot range")
    paged = state_pages is not None or packed_page_bits is not None
    if not paged:
        if state.shape != (pool, hv, dim, dim) or not state.is_contiguous():
            raise ValueError("expected dense state per execution slot")
    elif (
        (
            state_pages is not None
            and (
                state_pages.shape != (batch,)
                or state_pages.device != device
                or state_pages.dtype != torch.int32
                or not state_pages.is_contiguous()
            )
        )
        or state.shape[1:] != (hv, dim, dim)
        or state.stride()[1:] != (dim * dim, dim, 1)
        or state.stride(0) < hv * dim * dim
        or state.stride(0) % 8
    ):
        raise ValueError("expected aligned head-dense state pages and int32 page IDs")
    if state.dtype != torch.float16 or state.device != device:
        raise ValueError(f"expected FP16 state on {device}")
    for x, shape, dtype in (
        (keys, (pool, heads, 32, dim), torch.bfloat16),
        (updates, (pool, hv, 32, dim), torch.float16),
        (gates, (pool, hv, 32), torch.float32),
        (A_log, (hv,), torch.float32),
        (dt_bias, (hv,), torch.float32),
        (pages, (batch,), torch.int32),
        (lengths, (batch,), torch.int32),
        (bases, (batch,), torch.int32),
        (output, (batch, tokens, hv, dim), torch.bfloat16),
    ):
        if (
            x.shape != shape
            or not x.is_contiguous()
            or x.dtype != dtype
            or x.device != device
        ):
            raise ValueError(f"expected contiguous {shape} {dtype} on {device}")
    if any(x.data_ptr() % 16 for x in (state, keys, updates, output)):
        raise ValueError("FI requires 16-byte-aligned vector operands")
    hpc = fi.auto_heads_per_cta(
        batch,
        heads,
        target.num_sms,
        hv // heads,
        tokens,
        None,
        "",
        0,
        whole_device=True,
    )
    fn = _compile_tiers(
        device,
        tokens,
        heads,
        hv,
        tuple(x.stride(1) // dim for x in (q, k, v)),
        paged,
        packed_page_bits,
    )[hpc]
    fn(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        pages,
        keys,
        updates,
        gates,
        lengths,
        bases,
        pages if state_pages is None else state_pages,
        output,
        pages,
        scale,
        flush_min,
        0,
    )
    return output
