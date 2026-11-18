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

import math
from collections.abc import Callable

import torch
from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm_gated_sigmoid
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry, Priority
from tokenspeed_kernel.selection import (
    NoKernelFoundError,
    resolve_kernel_override,
    select_kernel,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import (
    MXFP8_BLOCK_SCALE,
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    tensor_format,
)

AttentionResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]


# One UE8M0 scale per 32 consecutive head_dim elements (MXFP8).
MXFP8_ATTENTION_BLOCK_SCALE = MXFP8_BLOCK_SCALE
# One fp32 scale per K or V cache tensor (a layer's per-tensor scaled FP8 cache).
FP8_ATTENTION_TENSOR_SCALE = ScaleFormat(
    storage_dtype=torch.float32, granularity="tensor"
)


def _attention_format_signature(**roles: torch.Tensor):
    return format_signature(
        **{role: dense_tensor_format(tensor.dtype) for role, tensor in roles.items()}
    )


def _mxfp8_attention_format_signature(**roles: torch.Tensor):
    return format_signature(
        **{
            role: tensor_format(
                "mxfp8", tensor.dtype, scale=MXFP8_ATTENTION_BLOCK_SCALE
            )
            for role, tensor in roles.items()
        }
    )


def _blockscaled_signature_and_scales(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    fp8_kv_scales: tuple[float, float] | None,
):
    """Pick dense vs MXFP8 vs per-tensor scaled FP8 signature and build the
    scale kwargs splat.

    q_scale selects the block-scaled path; k_scale/v_scale must accompany it.
    fp8_kv_scales selects a per-tensor scaled FP8 cache, which only kernels
    declaring that signature (and so taking ``fp8_kv_scales``) serve.
    Returns (signature, scale_kwargs) for the paged-KV-cache entry points.
    """
    if fp8_kv_scales is not None:
        assert (
            q_scale is None and k_scale is None and v_scale is None
        ), "a cache is MXFP8 or per-tensor scaled, not both"
        scale = FP8_ATTENTION_TENSOR_SCALE
        signature = format_signature(
            q=dense_tensor_format(q.dtype),
            k_cache=tensor_format("scaled-fp8", k_cache.dtype, scale=scale),
            v_cache=tensor_format("scaled-fp8", v_cache.dtype, scale=scale),
        )
        return signature, dict(
            q_scale=None, k_scale=None, v_scale=None, fp8_kv_scales=fp8_kv_scales
        )
    if q_scale is not None:
        assert (
            k_scale is not None and v_scale is not None
        ), "MXFP8 attention requires q_scale, k_scale, and v_scale together"
        signature = _mxfp8_attention_format_signature(
            q=q, k_cache=k_cache, v_cache=v_cache
        )
    else:
        signature = _attention_format_signature(q=q, k_cache=k_cache, v_cache=v_cache)
    return signature, dict(q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)


LSE_LN = math.log2(math.e)


# ===-----------------------------------------------------------------------===#
# MHA Kernels
# ===-----------------------------------------------------------------------===#


def mha_plan(
    dtype: torch.dtype,
    head_dim: int,
    window_left: int = -1,
    window_sink: int = 0,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    solution: str | None = None,
) -> dict:
    """Build a dense MHA execution plan from registered kernel capabilities.

    Args:
        dtype: Query/K/V dtype for prefill planning.
        head_dim: Attention head dimension.
        window_left: Exclusive left sliding-window size, or -1 for full-context
            attention.
        logit_cap: Logit soft-cap value, or 0.0 when disabled.
        sinks: Attention sinks tensor when sinks are enabled.
        return_lse: Whether the selected path must return LSE values.
        solution: Optional kernel solution to restrict planning.

    Returns:
        A dict containing:
        - "extend_mode":
          "postwrite" means prefill attends the new K/V rows directly;
          "prewrite" means extend attention reads them from the KV cache.
        - "mixed_decode": whether the single-token decode rows of a mixed
          prefill/decode batch run decode attention (``mha_decode_with_kvcache``)
          instead of extend attention: a decode kernel registered with the
          ``mixed_batch_rows`` feature asks for them.
    """
    if dtype == torch.float8_e4m3fn:
        return {"extend_mode": "prewrite", "mixed_decode": False}

    traits = {
        "head_dim": head_dim,
        "logit_cap": logit_cap != 0.0,
        "return_lse": return_lse,
        "sinks": sinks is not None,
        "sliding_window": window_left >= 0,
        # Distinct from "sinks" above: that one is the attention-sink tensor
        # FA3/FA4 take, this one is a count of leading TOKENS kept visible
        # outside the sliding window. Like its neighbours this is a capability
        # predicate, not the length -- a leaf declares only whether it serves a
        # sink at all. FA3's window_size cannot express one, so a leaf declares
        # support or the plan refuses rather than serving plain SWA.
        "window_sink": window_sink > 0,
    }
    signature = format_signature(
        q=dense_tensor_format(dtype),
        k=dense_tensor_format(dtype),
        v=dense_tensor_format(dtype),
    )
    candidates = KernelRegistry.get().get_for_operator(
        "attention",
        "mha_prefill",
        platform=current_platform(),
        format_signature=signature,
        solution=solution,
    )
    candidates = [spec for spec in candidates if spec_matches_traits(spec, traits)]
    extend_mode = (
        "postwrite"
        if any(spec.priority >= Priority.PERFORMANT for spec in candidates)
        else "prewrite"
    )
    mixed_decode = bool(
        KernelRegistry.get().get_for_operator(
            "attention",
            "mha_decode_with_kvcache",
            features=_MIXED_BATCH_ROWS,
            platform=current_platform(),
            format_signature=format_signature(
                q=dense_tensor_format(dtype),
                k_cache=dense_tensor_format(dtype),
                v_cache=dense_tensor_format(dtype),
            ),
            solution=solution,
        )
    )
    return {"extend_mode": extend_mode, "mixed_decode": mixed_decode}


_KVCACHE_READS = ("mha_decode_with_kvcache", "mha_extend_with_kvcache")


def mha_fp8_kvcache_query_dtype(
    mode: str,
    kv_cache_dtype: torch.dtype,
    activation_dtype: torch.dtype,
    head_dim: int,
    page_size: int,
    window_left: int,
    logit_cap: float,
    sinks: bool | None,
    solution: str | None,
    fp8_kv_scaled: bool,
) -> torch.dtype:
    """The query dtype a paged read of an FP8 KV cache takes.

    Queries are cast to the cache dtype when a kernel of ``mode`` reads FP8
    queries under these traits. Otherwise they stay in the activation dtype
    when a kernel takes a 16-bit query and widens the FP8 K/V in registers
    (the portable Triton kernels). With neither, the cache dtype is returned,
    so kernel selection reports the missing kernel as before.

    Args:
        mode: ``"mha_decode_with_kvcache"`` or ``"mha_extend_with_kvcache"``.
        kv_cache_dtype: FP8 storage dtype of the K/V cache.
        activation_dtype: Dtype of the projected queries.
        head_dim: Attention head dimension.
        page_size: KV cache page size the kernel reads.
        window_left: Exclusive left sliding-window size, or -1.
        logit_cap: Logit soft-cap value, or 0.0 when disabled.
        sinks: Whether attention sinks are used; ``None`` when the caller
            does not know yet (any kernel matches on this trait).
        solution: Optional kernel solution to restrict selection.
        fp8_kv_scaled: Whether the cache is at per-tensor scales
            (``fp8_kv_scales``), which selects among the kernels declaring it.

    Returns:
        ``kv_cache_dtype`` or ``activation_dtype``.
    """
    if mode not in _KVCACHE_READS:
        raise ValueError(f"mode must be one of {_KVCACHE_READS}, got {mode!r}")
    traits = {
        "head_dim": head_dim,
        "page_size": page_size,
        "logit_cap": logit_cap != 0.0,
        "return_lse": False,
        "sliding_window": window_left >= 0,
    }
    if sinks is not None:
        traits["sinks"] = sinks
    if mode == "mha_extend_with_kvcache":
        traits["is_causal"] = True
    cache_format = (
        tensor_format("scaled-fp8", kv_cache_dtype, scale=FP8_ATTENTION_TENSOR_SCALE)
        if fp8_kv_scaled
        else dense_tensor_format(kv_cache_dtype)
    )
    for q_dtype in (kv_cache_dtype, activation_dtype):
        signature = format_signature(
            q=dense_tensor_format(q_dtype), k_cache=cache_format, v_cache=cache_format
        )
        candidates = KernelRegistry.get().get_for_operator(
            "attention",
            mode,
            platform=current_platform(),
            format_signature=signature,
            solution=solution,
        )
        if any(spec_matches_traits(spec, traits) for spec in candidates):
            return q_dtype
    return kv_cache_dtype


def mha_prefill(
    # attention inputs
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: list[int],
    max_seqlen: int,
    # attention options
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    skip_softmax_threshold: float = 0.0,
    # dispatch options
    override: str | None = None,
    solution: str | None = None,
) -> AttentionResult:
    """MHA prefill from uncached KV.

    Args:
        q: Query tensor with shape [total_q, num_q_heads, head_dim].
        k: Key tensor with shape [total_kv, num_kv_heads, head_dim].
        v: Value tensor with shape [total_kv, num_kv_heads, head_dim].
        cu_seqlens: Cumulative sequence lengths with shape [batch + 1].
            KV cumulative sequence lengths are assumed to be identical.
        cu_seqlens_cpu: Host-side cumulative sequence lengths as a strict
            list[int]. Used for host-side launch metadata; must match cu_seqlens.
        max_seqlen: Maximum sequence length.
        window_left: Exclusive left sliding-window size. -1 means full attention.
        window_sink: Number of leading tokens that stay visible outside the
            sliding window (attention sinks, StreamingLLM). 0 disables it.
            Distinct from ``sinks``, which is a learned per-head logit bias.
        logit_cap: Optional soft cap applied to attention logits.
        sinks: Optional attention sink tensor.
        return_lse: Whether to also return natural-log log-sum-exp values with
            shape [total_q, num_q_heads].
        softmax_scale: Scale applied to QK logits before softmax. None uses the
            backend default 1/sqrt(head_dim).
        skip_softmax_threshold: a K/V block is skipped only when every row
            in the query tile has exp(block_max_score - running_max) below
            this threshold; if even one row misses, the block runs normally
            and its result is exact. 0.0 (default) disables skipping for
            exact dense attention; higher values skip more but change the
            output more, and the skip rate for a given threshold must be
            calibrated per workload. Above 1.0, a skipped block's score can
            be higher than the running max, which is outside the method's
            intended range. Only kernels that declare the
            "support_skip_softmax" trait are selected. With return_lse, the
            returned LSE is missing the skipped blocks' contribution, so it
            is biased low, and two LSEs are only comparable if they used the
            same threshold.
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.

    Standard full-sequence prefill assumes query and KV sequence boundaries match.
    """
    batch_size = cu_seqlens.shape[0] - 1

    # Select kernel
    traits = {
        "head_dim": q.shape[-1],
        "logit_cap": logit_cap != 0.0,
        "return_lse": return_lse,
        "sinks": sinks is not None,
        "skip_softmax": skip_softmax_threshold > 0.0,
        "sliding_window": window_left >= 0,
    }
    signature = _attention_format_signature(q=q, k=k, v=v)
    kernel = select_kernel(
        "attention",
        "mha_prefill",
        signature,
        traits=traits,
        solution=solution,
        override=override,
    )

    # Record shapes
    shape_params = {
        "batch_size": batch_size,
        "total_q": q.shape[0],
        "total_kv": k.shape[0],
        "num_q_heads": q.shape[1],
        "num_kv_heads": k.shape[1],
        "head_dim": q.shape[-1],
        "max_seqlen": max_seqlen,
    }
    ShapeCapture.get().record(
        "attention",
        "mha_prefill",
        kernel.name,
        q.dtype,
        shape_params,
    )

    # A zero threshold does not request the trait, so selection can land on a
    # kernel that has no such parameter.
    extra_kwargs = (
        {"skip_softmax_threshold": skip_softmax_threshold}
        if skip_softmax_threshold > 0.0
        else {}
    )

    # Enter profiling scope
    with kernel_scope(
        "attention",
        "mha_prefill",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            k=k,
            v=v,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            max_seqlen=max_seqlen,
            window_left=window_left,
            logit_cap=logit_cap,
            sinks=sinks,
            return_lse=return_lse,
            softmax_scale=softmax_scale,
            **extra_kwargs,
        )


def mha_extend_with_kvcache(
    # attention inputs
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    # attention options
    is_causal: bool = False,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    fp8_kv_scales: tuple[float, float] | None = None,
    # dispatch options
    override: str | None = None,
    solution: str | None = None,
) -> AttentionResult:
    """MHA extend with paged KV cache.

    Args:
        q: Query tensor with shape [total_q, num_q_heads, head_dim].
        cu_seqlens_q: Query cumulative sequence lengths with shape [batch + 1].
        cu_seqlens_kv: KV cumulative sequence lengths with shape [batch + 1].
        k_cache: Paged key cache with shape [num_pages, page_size, num_kv_heads, head_dim].
        v_cache: Paged value cache with shape [num_pages, page_size, num_kv_heads, head_dim].
        page_table: Page table with shape [batch, max_pages_per_seq].
        cache_seqlens: Visible KV lengths in the cache, shape [batch]. Query
            lengths are independent and may be smaller than KV lengths.
        max_seqlen_q: Maximum query length.
        max_seqlen_k: Maximum KV length.
        is_causal: Whether query tokens are a causal suffix of cached KV.
        window_left: Exclusive left sliding-window size. -1 means full attention.
        logit_cap: Optional soft cap applied to attention logits.
        sinks: Optional attention sink tensor.
        return_lse: Whether to also return natural-log log-sum-exp values with
            shape [total_q, num_q_heads].
        softmax_scale: Scale applied to QK logits before softmax. None uses the
            backend default 1/sqrt(head_dim).
        q_scale: MXFP8 block scales for q (UE8M0, one per 32 head_dim
            elements), shape [total_q, num_q_heads, head_dim // 32]. Providing
            it selects the block-scaled path; q/k_cache/v_cache must then be
            float8_e4m3fn.
        k_scale: MXFP8 block scales for k_cache in the kernel's paged layout
            (interleaved [num_pages, num_kv_heads, 32, 4, 4] atom at
            page_size 128).
        v_scale: MXFP8 block scales for v_cache, same layout as k_scale.
        fp8_kv_scales: ``(k_scale, v_scale)`` of a per-tensor scaled FP8
            cache, whose rows hold ``K / k_scale`` and ``V / v_scale``;
            ``None`` for a unit-scale cache.
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.

    Each request's query tokens attend all visible cached KV tokens.
    """
    signature, scale_kwargs = _blockscaled_signature_and_scales(
        q, k_cache, v_cache, q_scale, k_scale, v_scale, fp8_kv_scales
    )

    # Select kernel
    traits = {
        "head_dim": q.shape[-1],
        "page_size": k_cache.shape[1],
        "is_causal": is_causal,
        "logit_cap": logit_cap != 0.0,
        "return_lse": return_lse,
        "sinks": sinks is not None,
        "sliding_window": window_left >= 0,
    }
    kernel = select_kernel(
        "attention",
        "mha_extend_with_kvcache",
        signature,
        traits=traits,
        solution=solution,
        override=override,
    )

    # Record shapes
    shape_params = {
        "batch_size": cache_seqlens.shape[0],
        "total_q": q.shape[0],
        "num_pages": k_cache.shape[0],
        "page_size": k_cache.shape[1],
        "max_pages_per_seq": page_table.shape[1],
        "num_q_heads": q.shape[1],
        "num_kv_heads": k_cache.shape[2],
        "head_dim": q.shape[-1],
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
    }
    ShapeCapture.get().record(
        "attention",
        "mha_extend_with_kvcache",
        kernel.name,
        q.dtype,
        shape_params,
    )

    # Enter profiling scope
    with kernel_scope(
        "attention",
        "mha_extend_with_kvcache",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            is_causal=is_causal,
            window_left=window_left,
            logit_cap=logit_cap,
            sinks=sinks,
            return_lse=return_lse,
            softmax_scale=softmax_scale,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            enable_pdl=pdl_enabled(),
            **scale_kwargs,
        )


# Feature of decode kernels that take a split schedule (mha_decode_schedule).
_SPLIT_SCHEDULE = frozenset({"split_schedule"})
# Feature of decode kernels that apply mha_decode_with_kvcache's output_gate
# where they store the output.
_RMSNORM_OUTPUT_GATE = frozenset({"rmsnorm_output_gate"})
# Feature of decode kernels that read mha_decode_with_kvcache's
# uniform_row_groups and run each group of one-row requests as one request.
_UNIFORM_ROW_GROUPS = frozenset({"uniform_row_groups"})
# Feature of decode kernels that should take the single-token decode rows of
# a mixed prefill/decode batch (see mha_plan).
_MIXED_BATCH_ROWS = frozenset({"mixed_batch_rows"})

# Decode kernels whose rows do not depend on the batch they ride in.
_BATCH_INVARIANT = frozenset({"batch_invariant"})

# Schedule-reading decode kernel -> whether calls of a shape (num_q_heads,
# num_kv_heads, max_seqlen_q) should take it; the others keep the default.
_SCHEDULE_PREFERS: dict[str, Callable[..., bool]] = {}
if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        prefers_gluon_mha_decode_balanced_gfx950,
    )

    _SCHEDULE_PREFERS["gluon_mha_decode_balanced_gfx950"] = (
        prefers_gluon_mha_decode_balanced_gfx950
    )


def _decode_selection(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    max_seqlen_q: int,
    window_left: int,
    window_sink: int,
    logit_cap: float,
    sinks: torch.Tensor | None,
    return_lse: bool,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    fp8_kv_scales: tuple[float, float] | None,
    block_draft: bool,
):
    """Signature, scale kwargs and traits that select a decode kernel; shared
    by mha_decode_with_kvcache and mha_decode_schedule so both pick the same
    solution."""
    signature, scale_kwargs = _blockscaled_signature_and_scales(
        q, k_cache, v_cache, q_scale, k_scale, v_scale, fp8_kv_scales
    )
    traits = {
        "block_draft": block_draft,
        "q_len": max_seqlen_q,
        "head_dim": q.shape[-1],
        "page_size": k_cache.shape[1],
        "logit_cap": logit_cap != 0.0,
        "return_lse": return_lse,
        "sinks": sinks is not None,
        "sliding_window": window_left >= 0,
        # FA3's window_size=(window_left, 0) is a plain sliding mask and cannot
        # express a token sink, so this trait has to drive the selection.
        # Declaring it only on mha_plan leaves this shared path picking FA3 and
        # then handing it a window_sink it does not take.
        "window_sink": window_sink > 0,
    }
    return signature, scale_kwargs, traits


def mha_decode_with_kvcache(
    # attention inputs
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int,
    # attention options
    window_left: int = -1,
    window_sink: int = 0,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    fp8_kv_scales: tuple[float, float] | None = None,
    schedule: torch.Tensor | None = None,
    # dispatch options
    override: str | None = None,
    solution: str | None = None,
    *,
    block_draft: bool,
    batch_invariant: bool,
    output_gate: torch.Tensor | None = None,
    output_gate_eps: float | None = None,
    uniform_row_groups: int = 1,
) -> AttentionResult:
    """MHA decode with paged KV cache.

    Args:
        q: Query tensor with shape [batch * max_seqlen_q, num_q_heads, head_dim].
        k_cache: Paged key cache with shape [num_pages, page_size, num_kv_heads, head_dim].
        v_cache: Paged value cache with shape [num_pages, page_size, num_kv_heads, head_dim].
        page_table: Page table with shape [batch, max_pages_per_seq].
        cache_seqlens: Total visible KV lengths after appending current decode tokens, shape [batch].
        max_seqlen_k: Maximum KV length.
        max_seqlen_q: Number of uniformly packed query tokens per request. This
            is 1 for normal decode and `spec_num_tokens` for compact
            speculative decode.
        window_left: Exclusive left sliding-window size. -1 means full attention.
        logit_cap: Optional soft cap applied to attention logits.
        sinks: Optional attention sink tensor.
        return_lse: Whether to also return log-sum-exp values.
        softmax_scale: Scale applied to QK logits before softmax. None uses the
            backend default 1/sqrt(head_dim).
        q_scale: MXFP8 block scales for q (UE8M0, one per 32 head_dim
            elements), shape [batch * max_seqlen_q, num_q_heads, head_dim // 32].
            Providing it selects the block-scaled path; q/k_cache/v_cache must
            then be float8_e4m3fn.
        k_scale: MXFP8 block scales for k_cache in the kernel's paged layout
            (interleaved [num_pages, num_kv_heads, 32, 4, 4] atom at
            page_size 128).
        v_scale: MXFP8 block scales for v_cache, same layout as k_scale.
        fp8_kv_scales: ``(k_scale, v_scale)`` of a per-tensor scaled FP8
            cache, whose rows hold ``K / k_scale`` and ``V / v_scale``;
            ``None`` for a unit-scale cache.
        schedule: The split schedule :func:`mha_decode_schedule` returned for
            this call's shape and current lengths, or None. A schedule selects
            only kernels that read one.
        output_gate: Optional gate logits, [batch * max_seqlen_q,
            num_q_heads * head_dim] with unit column stride. The output is
            then ``weightless_rmsnorm_gated_sigmoid`` of the attention output
            with this gate and ``output_gate_eps``, with the same bits. A
            kernel with the ``rmsnorm_output_gate`` feature applies it where it
            stores the output; otherwise the separate op runs after.
        output_gate_eps: The RMSNorm epsilon; given exactly with output_gate.
        uniform_row_groups: G > 1 asserts that the call lists one request per
            query row (``max_seqlen_q`` 1) and that each run of G consecutive
            rows shares its page-table row and length, as a block
            drafter's positions do (they see the same keys). A kernel
            with the ``uniform_row_groups`` feature then reads each run's keys
            once for its G rows, with the same bits; any other kernel serves
            the rows as the one-row requests they are. 1 asserts nothing.
        override: Optional kernel override name.
        solution: Optional kernel solution to force through normal selection.
        block_draft: Select noncausal draft-block attention via its trait.
            Pass False for ordinary decode and True for a noncausal draft block.
        batch_invariant: Require a leaf declaring ``batch_invariant``. A caller
            that needs rows independent of the batch passes True (the DFLASH draft
            under ``--enable-draft-forward-batch-invariant``); selection then fails
            rather than falling back to the adaptive leaf. Such a leaf takes no
            split ``schedule``.
    """
    signature, scale_kwargs, traits = _decode_selection(
        q,
        k_cache,
        v_cache,
        max_seqlen_q,
        window_left,
        window_sink,
        logit_cap,
        sinks,
        return_lse,
        q_scale,
        k_scale,
        v_scale,
        fp8_kv_scales,
        block_draft,
    )
    schedule_kwargs = {}
    if schedule is not None:
        schedule_kwargs["schedule"] = schedule
    if (output_gate is None) != (output_gate_eps is None) or (
        output_gate is not None and return_lse
    ):
        raise ValueError(
            "output_gate and output_gate_eps come together, without return_lse"
        )
    if uniform_row_groups < 1 or (uniform_row_groups > 1 and max_seqlen_q != 1):
        raise ValueError(
            f"uniform_row_groups {uniform_row_groups} needs one row per request"
        )
    features = _SPLIT_SCHEDULE if schedule is not None else frozenset()
    if batch_invariant:
        features = features | _BATCH_INVARIANT
    gate_kwargs = {}
    group_kwargs = {}
    kernel = None
    # Optional features, preferred in this order; a kernel without them still
    # serves the call (the gate then runs separately below, and the rows run
    # as their own one-row requests).
    optional = []
    # A kernel gates in its store only where it reduces a head in the separate
    # op's order: 64-wide heads, BF16 output (FP8 queries give BF16) and a
    # BF16 gate. Other calls run the separate op below.
    gate_in_kernel = (
        output_gate is not None
        and q.shape[-1] == 64
        and q.dtype != torch.float16
        and output_gate.dtype == torch.bfloat16
    )
    if gate_in_kernel and uniform_row_groups > 1:
        optional.append(_RMSNORM_OUTPUT_GATE | _UNIFORM_ROW_GROUPS)
    if uniform_row_groups > 1:
        optional.append(_UNIFORM_ROW_GROUPS)
    if gate_in_kernel:
        optional.append(_RMSNORM_OUTPUT_GATE)
    for extra in optional:
        try:
            kernel = select_kernel(
                "attention",
                "mha_decode_with_kvcache",
                signature,
                features=features | extra,
                traits=traits,
                solution=solution,
                override=override,
            )
        except NoKernelFoundError:
            continue
        if _RMSNORM_OUTPUT_GATE <= extra:
            gate_kwargs = dict(output_gate=output_gate, output_gate_eps=output_gate_eps)
        if _UNIFORM_ROW_GROUPS <= extra:
            group_kwargs = dict(uniform_row_groups=uniform_row_groups)
        break
    if kernel is None:
        kernel = select_kernel(
            "attention",
            "mha_decode_with_kvcache",
            signature,
            features=features or None,
            traits=traits,
            solution=solution,
            override=override,
        )
    # Only the leaf the trait selected takes this argument.
    sink_kwargs = {"window_sink": window_sink} if window_sink > 0 else {}

    # Record shapes
    shape_params = {
        "batch_size": cache_seqlens.shape[0],
        "total_q": q.shape[0],
        "num_pages": k_cache.shape[0],
        "page_size": k_cache.shape[1],
        "max_pages_per_seq": page_table.shape[1],
        "num_q_heads": q.shape[1],
        "num_kv_heads": k_cache.shape[2],
        "head_dim": q.shape[-1],
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
    }
    ShapeCapture.get().record(
        "attention",
        "mha_decode_with_kvcache",
        kernel.name,
        q.dtype,
        shape_params,
    )

    # Enter profiling scope
    with kernel_scope(
        "attention",
        "mha_decode_with_kvcache",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        output = kernel(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            window_left=window_left,
            logit_cap=logit_cap,
            sinks=sinks,
            return_lse=return_lse,
            softmax_scale=softmax_scale,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            enable_pdl=pdl_enabled(),
            **sink_kwargs,
            **scale_kwargs,
            **schedule_kwargs,
            **gate_kwargs,
            **group_kwargs,
        )
    if output_gate is None or gate_kwargs:
        return output
    tokens, heads, head_dim = output.shape
    return weightless_rmsnorm_gated_sigmoid(
        output.reshape(tokens, heads * head_dim),
        output_gate,
        heads,
        head_dim,
        output_gate_eps,
        pdl_enabled(),
    ).view(tokens, heads, head_dim)


def mha_decode_schedule(
    # attention inputs
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    # attention options
    *,
    window_left: int = -1,
    block_draft: bool,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    fp8_kv_scales: tuple[float, float] | None = None,
    out: torch.Tensor | None = None,
    # dispatch options
    solution: str | None = None,
) -> torch.Tensor | None:
    """Split schedule for the decode calls of one layer shape.

    Some decode kernels split each request's keys in proportion to the
    lengths of the whole batch, reading the split counts from a schedule
    computed once per step from ``cache_seqlens``. Call this after the
    lengths change, with the arguments of the :func:`mha_decode_with_kvcache`
    calls that will read it, and pass the result to them as ``schedule``.
    :func:`mha_decode_takes_schedule` tells which calls take one.

    Args:
        q, k_cache, v_cache, cache_seqlens, max_seqlen_q, window_left,
        logit_cap, sinks, return_lse, q_scale, k_scale, v_scale,
        fp8_kv_scales, block_draft: As for :func:`mha_decode_with_kvcache`; they select the
            same kernel.
        out: int32 [>= batch + 1, 2] tensor to write the schedule into in
            place (a persistent buffer keeps the address a captured graph
            reads), or None to allocate one.
        solution: Optional kernel solution to force through normal selection.

    Returns:
        The schedule, or None when these calls take none
        (:func:`mha_decode_takes_schedule`).
    """
    kernel = _schedule_kernel(
        "mha_decode_schedule",
        q,
        k_cache,
        v_cache,
        max_seqlen_q,
        window_left,
        logit_cap,
        sinks,
        return_lse,
        q_scale,
        k_scale,
        v_scale,
        fp8_kv_scales,
        block_draft,
        solution,
    )
    if kernel is None:
        return None
    shape_params = {
        "batch_size": cache_seqlens.shape[0],
        "num_q_heads": q.shape[1],
        "num_kv_heads": k_cache.shape[2],
        "max_seqlen_q": max_seqlen_q,
    }
    ShapeCapture.get().record(
        "attention", "mha_decode_schedule", kernel.name, q.dtype, shape_params
    )
    with kernel_scope(
        "attention",
        "mha_decode_schedule",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            k_cache=k_cache,
            cache_seqlens=cache_seqlens,
            max_seqlen_q=max_seqlen_q,
            window_left=window_left,
            out=out,
        )


def mha_decode_takes_schedule(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    max_seqlen_q: int,
    window_left: int = -1,
    block_draft: bool,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    fp8_kv_scales: tuple[float, float] | None = None,
    solution: str | None = None,
) -> bool:
    """Whether :func:`mha_decode_with_kvcache` calls with these arguments
    should pass a split schedule (:func:`mha_decode_schedule`): a
    schedule-reading kernel serves them and beats the default for their
    shape, whatever the batch and lengths.

    Args:
        q, k_cache, v_cache: Tensors of the decode call's dtypes and shapes,
            ``q`` shaped [rows, heads, dim]; only their metadata is read
            (meta tensors work).
        max_seqlen_q, window_left, logit_cap, sinks, return_lse, q_scale,
        k_scale, v_scale, fp8_kv_scales, block_draft, solution: As for
            :func:`mha_decode_with_kvcache`.
    """
    return (
        _schedule_kernel(
            "mha_decode_with_kvcache",
            q,
            k_cache,
            v_cache,
            max_seqlen_q,
            window_left,
            logit_cap,
            sinks,
            return_lse,
            q_scale,
            k_scale,
            v_scale,
            fp8_kv_scales,
            block_draft,
            solution,
        )
        is not None
    )


def _schedule_kernel(
    mode: str,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    max_seqlen_q: int,
    window_left: int,
    logit_cap: float,
    sinks: torch.Tensor | None,
    return_lse: bool,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    fp8_kv_scales: tuple[float, float] | None,
    block_draft: bool,
    solution: str | None,
):
    """The schedule-reading decode kernel for these arguments
    (``mode="mha_decode_with_kvcache"``) or its solution's kernel for
    ``mode``, or None when these calls take no schedule (no decode kernel
    for them reads one, or it does not pay for their shape).
    Memoized on what the selection reads (dtypes, shapes past the rows,
    options, active kernel overrides), since a step computes its schedule on
    the host path."""
    key = (
        mode,
        resolve_kernel_override("attention", "mha_decode_with_kvcache", None),
        resolve_kernel_override("attention", mode, None),
        q.dtype,
        tuple(q.shape[1:]),
        k_cache.dtype,
        tuple(k_cache.shape[1:]),
        v_cache.dtype,
        max_seqlen_q,
        window_left,
        logit_cap,
        sinks is not None,
        return_lse,
        q_scale is not None,
        k_scale is not None,
        v_scale is not None,
        fp8_kv_scales is not None,
        block_draft,
        solution,
    )
    if key not in _SCHEDULE_KERNELS:
        _SCHEDULE_KERNELS[key] = _select_schedule_kernel(
            mode,
            q,
            k_cache,
            v_cache,
            max_seqlen_q,
            window_left,
            logit_cap,
            sinks,
            return_lse,
            q_scale,
            k_scale,
            v_scale,
            fp8_kv_scales,
            block_draft,
            solution,
        )
    return _SCHEDULE_KERNELS[key]


_SCHEDULE_KERNELS: dict[tuple, object] = {}


def _select_schedule_kernel(
    mode: str,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    max_seqlen_q: int,
    window_left: int,
    logit_cap: float,
    sinks: torch.Tensor | None,
    return_lse: bool,
    q_scale: torch.Tensor | None,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    fp8_kv_scales: tuple[float, float] | None,
    block_draft: bool,
    solution: str | None,
):
    signature, _, traits = _decode_selection(
        q,
        k_cache,
        v_cache,
        max_seqlen_q,
        window_left,
        # The split schedule carries no sink: mha_decode_schedule takes no
        # window_sink, so a sink-bearing layer reaches the unscheduled entry.
        0,
        logit_cap,
        sinks,
        return_lse,
        q_scale,
        k_scale,
        v_scale,
        fp8_kv_scales,
        block_draft,
    )
    try:
        decode = select_kernel(
            "attention",
            "mha_decode_with_kvcache",
            signature,
            features=_SPLIT_SCHEDULE,
            traits=traits,
            solution=solution,
        )
        prefers = _SCHEDULE_PREFERS.get(decode.name)
        if prefers is None or not prefers(
            num_q_heads=q.shape[1],
            num_kv_heads=k_cache.shape[2],
            max_seqlen_q=max_seqlen_q,
        ):
            return None
        if mode == "mha_decode_with_kvcache":
            return decode
        return select_kernel(
            "attention",
            mode,
            signature,
            traits=traits,
            solution=KernelRegistry.get().get_by_name(decode.name).solution,
        )
    except NoKernelFoundError:
        return None


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.attention.mha.triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.mha.cuda  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.mha.flashinfer  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.mha.gluon  # noqa: E402,F401

# isort: on

__all__ = [
    "mha_plan",
    "mha_fp8_kvcache_query_dtype",
    "mha_prefill",
    "mha_extend_with_kvcache",
    "mha_decode_with_kvcache",
    "mha_decode_schedule",
    "mha_decode_takes_schedule",
]
