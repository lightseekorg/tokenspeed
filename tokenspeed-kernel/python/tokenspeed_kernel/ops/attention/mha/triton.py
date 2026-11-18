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


import torch
from tokenspeed_kernel.ops.attention.mha._triton.context import *  # noqa: F403
from tokenspeed_kernel.ops.attention.mha._triton.decode import (
    _triton_mha_decode_with_kvcache_impl,
)
from tokenspeed_kernel.ops.attention.mha._triton.invariant_decode import (
    triton_invariant_mha_decode_with_kvcache_impl,
)
from tokenspeed_kernel.ops.attention.mha._triton.prefill import (
    _triton_mha_extend_with_kvcache_impl,
    _triton_mha_prefill_impl,
)
from tokenspeed_kernel.ops.attention.mha._triton.qkv_rotary import *  # noqa: F403
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    ScaleFormat,
    dense_tensor_format,
    format_signature,
    format_signatures,
    tensor_format,
)

_PORTABLE_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia", "amd"}))
_PORTABLE_DTYPES = {torch.float16, torch.bfloat16}
# Paged reads also take an fp8 e4m3 KV cache under a 16-bit query: the kernels
# upcast each K/V tile to the query dtype in registers, so q stays in its
# activation dtype. A cache at per-tensor scales (``fp8_kv_scales``) folds the
# K scale into the softmax scale and the V scale into the output.
_SCALED_FP8_CACHE = tensor_format(
    "scaled-fp8",
    torch.float8_e4m3fn,
    scale=ScaleFormat(storage_dtype=torch.float32, granularity="tensor"),
)
_PORTABLE_KVCACHE_SIGNATURES = (
    format_signatures(("q", "k_cache", "v_cache"), "dense", _PORTABLE_DTYPES)
    | {
        format_signature(
            q=dense_tensor_format(dtype),
            k_cache=dense_tensor_format(torch.float8_e4m3fn),
            v_cache=dense_tensor_format(torch.float8_e4m3fn),
        )
        for dtype in _PORTABLE_DTYPES
    }
    | {
        format_signature(
            q=dense_tensor_format(dtype),
            k_cache=_SCALED_FP8_CACHE,
            v_cache=_SCALED_FP8_CACHE,
        )
        for dtype in _PORTABLE_DTYPES
    }
)


@register_kernel(
    "attention",
    "mha_prefill",
    name="triton_mha_prefill",
    solution="triton",
    capability=_PORTABLE_CAPABILITY,
    signatures=format_signatures(("q", "k", "v"), "dense", _PORTABLE_DTYPES),
    priority=Priority.PORTABLE,
    traits={
        "logit_cap": frozenset({False, True}),
        "return_lse": frozenset({False, True}),
        "sinks": frozenset({False, True}),
        "skip_softmax": frozenset({False}),
        "sliding_window": frozenset({False, True}),
    },
)
def triton_mha_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: list[int],
    max_seqlen: int,
    window_left: int = -1,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mha_prefill_impl(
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
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )


@register_kernel(
    "attention",
    "mha_extend_with_kvcache",
    name="triton_mha_extend_with_kvcache",
    solution="triton",
    capability=_PORTABLE_CAPABILITY,
    signatures=_PORTABLE_KVCACHE_SIGNATURES,
    priority=Priority.PORTABLE,
    traits={
        "is_causal": frozenset({False, True}),
        "logit_cap": frozenset({False, True}),
        "return_lse": frozenset({False, True}),
        "sinks": frozenset({False, True}),
        "sliding_window": frozenset({False, True}),
    },
)
def triton_mha_extend_with_kvcache(
    q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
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
    enable_pdl: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mha_extend_with_kvcache_impl(
        q=q,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        is_causal=is_causal,
        window_left=window_left,
        logit_cap=logit_cap,
        sinks=sinks,
        return_lse=return_lse,
        softmax_scale=softmax_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_kv_scales=fp8_kv_scales,
        enable_pdl=enable_pdl,
    )


_DECODE = dict(
    solution="triton",
    signatures=_PORTABLE_KVCACHE_SIGNATURES,
    traits={
        "logit_cap": frozenset({False, True}),
        "return_lse": frozenset({False, True}),
        "sinks": frozenset({False, True}),
        "sliding_window": frozenset({False, True}),
        "window_sink": frozenset({False, True}),
    },
)


@register_kernel(
    "attention",
    "mha_decode_with_kvcache",
    name="triton_mha_decode_with_kvcache",
    capability=_PORTABLE_CAPABILITY,
    priority=Priority.PORTABLE,
    **_DECODE,
)
def triton_mha_decode_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int = 1,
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
    enable_pdl: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mha_decode_with_kvcache_impl(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        max_seqlen_q=max_seqlen_q,
        window_left=window_left,
        window_sink=window_sink,
        logit_cap=logit_cap,
        sinks=sinks,
        return_lse=return_lse,
        softmax_scale=softmax_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_kv_scales=fp8_kv_scales,
        enable_pdl=enable_pdl,
    )


# The extend kernel is slow for single-token rows on RDNA4, so the decode
# kernel also takes the decode rows of a mixed prefill/decode batch there.
@register_kernel(
    "attention",
    "mha_decode_with_kvcache",
    name="triton_mha_decode_with_kvcache_gfx120x",
    features={"mixed_batch_rows"},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(12, 0),
        max_arch_version=ArchVersion(12, 0),
        vendors=frozenset({"amd"}),
    ),
    priority=Priority.PORTABLE + 1,
    **_DECODE,
)
def triton_mha_decode_with_kvcache_gfx120x(*args, **kwargs):
    return triton_mha_decode_with_kvcache(*args, **kwargs)


@register_kernel(
    "attention",
    "mha_decode_with_kvcache",
    name="triton_invariant_mha_decode_with_kvcache",
    solution="triton",
    capability=_PORTABLE_CAPABILITY,
    signatures=format_signatures(
        ("q", "k_cache", "v_cache"), "dense", _PORTABLE_DTYPES
    ),
    # Selected only by a caller that requires batch_invariant.
    priority=Priority.REFERENCE,
    features={"batch_invariant"},
    traits={
        "logit_cap": frozenset({False}),
        "return_lse": frozenset({False, True}),
        "sinks": frozenset({False, True}),
        "sliding_window": frozenset({False, True}),
        "window_sink": frozenset({False, True}),
    },
)
def triton_invariant_mha_decode_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    max_seqlen_q: int = 1,
    window_left: int = -1,
    window_sink: int = 0,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    return_lse: bool = False,
    softmax_scale: float | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """MHA decode whose rows do not depend on the batch (``_triton/invariant_decode.py``)."""
    del enable_pdl
    if logit_cap != 0.0 or any(x is not None for x in (q_scale, k_scale, v_scale)):
        raise ValueError(
            "the batch-invariant MHA decode takes no logit cap or q/k/v scales"
        )
    return triton_invariant_mha_decode_with_kvcache_impl(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        max_seqlen_q=max_seqlen_q,
        window_left=window_left,
        window_sink=window_sink,
        sinks=sinks,
        return_lse=return_lse,
        softmax_scale=softmax_scale,
    )


if current_platform().is_npu:
    from tokenspeed_kernel_npu.ops.mha import (
        mha_decode_with_kvcache as _mha_decode_with_kvcache,
    )
    from tokenspeed_kernel_npu.ops.mha import (
        mha_extend_with_kvcache as _mha_extend_with_kvcache,
    )
    from tokenspeed_kernel_npu.ops.mha import mha_prefill as _mha_prefill

    _NPU_CAPABILITY = CapabilityRequirement(vendors=frozenset({"ascend"}))
    _NPU_OPTIONS = {
        "logit_cap": frozenset({False}),
        "return_lse": frozenset({False}),
        "sinks": frozenset({False}),
        "skip_softmax": frozenset({False}),
        "sliding_window": frozenset({False}),
    }

    @register_kernel(
        "attention",
        "mha_prefill",
        name="torch_npu_mha_prefill",
        solution="torch_npu",
        capability=_NPU_CAPABILITY,
        signatures=format_signatures(("q", "k", "v"), "dense", _PORTABLE_DTYPES),
        priority=Priority.PERFORMANT,
        traits=_NPU_OPTIONS,
    )
    def torch_npu_mha_prefill(**kwargs):
        return _mha_prefill(**kwargs)

    @register_kernel(
        "attention",
        "mha_extend_with_kvcache",
        name="torch_npu_mha_extend_with_kvcache",
        solution="torch_npu",
        capability=_NPU_CAPABILITY,
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"), "dense", _PORTABLE_DTYPES
        ),
        priority=Priority.PERFORMANT,
        traits={
            **_NPU_OPTIONS,
            "page_size": frozenset({64, 128}),
            "is_causal": frozenset({False, True}),
        },
    )
    def torch_npu_mha_extend_with_kvcache(**kwargs):
        return _mha_extend_with_kvcache(**kwargs)

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="torch_npu_mha_decode_with_kvcache",
        solution="torch_npu",
        capability=_NPU_CAPABILITY,
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"), "dense", _PORTABLE_DTYPES
        ),
        priority=Priority.PERFORMANT,
        traits={
            **_NPU_OPTIONS,
            "q_len": frozenset({1}),
            "page_size": frozenset({64, 128}),
        },
    )
    def torch_npu_mha_decode_with_kvcache(**kwargs):
        return _mha_decode_with_kvcache(**kwargs)
