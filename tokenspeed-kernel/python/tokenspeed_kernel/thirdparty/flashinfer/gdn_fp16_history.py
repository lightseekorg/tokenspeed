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

from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def _compile(device, tokens, heads, value_heads, pitches, heads_per_cta):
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
    kernel = fi.GdnReplayMtpUmmaRubin(
        tokens,
        heads,
        value_heads,
        u_bf16=False,
        hpc=heads_per_cta,
        mixed_fma=(target.major, target.minor) in fi._FHFMA2_CC,
        small_b=fi._small_b_build(target, heads, value_heads),
    )
    # Neither row order nor stochastic rounding is active. Describe their unread
    # arguments with the same type as 'row' so the caller can reuse its pointer.
    opts = fi.gdn_compile_options(device, cute.EnableTVMFFI(True))
    return cute.compile[opts](
        kernel,
        *qkv,
        gate,
        gate,
        decay,
        decay,
        dense(Float16, (pool, value_heads, 128, 128), 8),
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
def _compile_tiers(device, tokens, heads, value_heads, pitches):
    # FlashInfer picks the value heads per CTA from the batch size: 1, then 2
    # when it divides the value heads of a key head, then all of them. Compile
    # every tier with the first launch, so that a batch size seen later cannot
    # compile on the forward thread.
    heads_per_key = value_heads // heads
    tiers = {1, heads_per_key, 2 if heads_per_key % 2 == 0 else 1}
    return {
        hpc: _compile(device, tokens, heads, value_heads, pitches, hpc)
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
):
    """Apply a retained FI verify round into a caller-owned contiguous BF16 output.

    Q/K/V are BF16 request-major views with dense head dimensions. The BF16 gates
    a and b share a row layout, including views into a wider projection. State
    is [slots, HV, 128, 128] in FP16; the BF16 K, FP16 U and FP32 log-decay
    buffers have 32 ring entries per head. Pages, lengths and bases are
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
    pool = state.shape[0]
    for x, shape, dtype in (
        (state, (pool, hv, dim, dim), torch.float16),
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
        device, tokens, heads, hv, tuple(x.stride(1) // dim for x in (q, k, v))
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
        pages,
        output,
        pages,
        scale,
        flush_min,
        0,
    )
    return output
