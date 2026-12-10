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
from tokenspeed_kernel.ops.attention.mla._triton.absorb_prologue import (
    ABSORB_PROLOGUE_BLOCK_N,
    ABSORB_PROLOGUE_MAX_TOKENS,
    launch_triton_mla_absorb_prologue,
)
from tokenspeed_kernel.ops.attention.mla._triton.decode import (
    _triton_mla_decode_with_kvcache_impl,
)
from tokenspeed_kernel.ops.attention.mla._triton.page_table import *  # noqa: F403
from tokenspeed_kernel.ops.attention.mla._triton.prefill import (
    _triton_mla_prefill_impl,
)
from tokenspeed_kernel.ops.attention.mla._triton.window_decode import (
    _triton_mla_window_decode_with_kvcache_impl,
)
from tokenspeed_kernel.ops.embedding.triton import MLARopeSetKVBufferLaunch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)

_FP8_DTYPES = frozenset({torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz})
_PORTABLE_DTYPES = frozenset({torch.float16, torch.bfloat16}) | _FP8_DTYPES
_PORTABLE_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia", "amd"}))


@register_kernel(
    "attention",
    "mla_prefill",
    name="triton_mla_prefill",
    solution="triton",
    capability=_PORTABLE_CAPABILITY,
    signatures=format_signatures(("q", "k", "v"), "dense", _PORTABLE_DTYPES),
    priority=Priority.PORTABLE,
    features={"sliding_window", "query_start_offsets"},
    traits={
        "is_causal": frozenset({False, True}),
        "logit_cap": frozenset({False, True}),
        "return_lse": frozenset({False, True}),
    },
)
def triton_mla_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    softmax_scale: float,
    *,
    is_causal: bool = True,
    logit_cap: float = 0.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    seq_lens_kv: torch.Tensor | None = None,
    window_left: int = -1,
    query_start_offsets: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mla_prefill_impl(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        logit_cap=logit_cap,
        return_lse=return_lse,
        out=out,
        seq_lens_kv=seq_lens_kv,
        window_left=window_left,
        query_start_offsets=query_start_offsets,
    )


@register_kernel(
    "attention",
    "mla_decode_with_kvcache",
    name="triton_mla_decode_with_kvcache",
    solution="triton",
    capability=_PORTABLE_CAPABILITY,
    signatures=format_signatures(("q", "kv_cache"), "dense", _PORTABLE_DTYPES),
    priority=Priority.PORTABLE,
    traits={
        "q_len": frozenset({1}),
        "logit_cap": frozenset({False, True}),
        "return_lse": frozenset({False, True}),
        "sliding_window": frozenset({False, True}),
    },
)
def triton_mla_decode_with_kvcache(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    *,
    logit_cap: float = 0.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    window_left: int = -1,
    noncausal_block_size: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mla_decode_with_kvcache_impl(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        logit_cap=logit_cap,
        return_lse=return_lse,
        out=out,
        window_left=window_left,
        noncausal_block_size=noncausal_block_size,
    )


# The Gluon MLA decode kernels take no window, so on CDNA4 and CDNA5 a
# windowed decode (a DFlash draft's attention) falls to here rather than the
# portable kernel.
_WINDOW_DECODE_TRAITS = {
    "q_len": frozenset({1}),
    "kv_lora_rank": frozenset({512}),
    "qk_rope_head_dim": frozenset({64}),
    "logit_cap": frozenset({False}),
    "return_lse": frozenset({False, True}),
    "sliding_window": frozenset({True}),
}


@register_kernel(
    "attention",
    "mla_decode_with_kvcache",
    name="triton_mla_window_decode_with_kvcache",
    solution="triton",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    ),
    signatures=format_signatures(("q", "kv_cache"), "dense", _PORTABLE_DTYPES),
    priority=Priority.PERFORMANT,
    traits=_WINDOW_DECODE_TRAITS,
)
def triton_mla_window_decode_with_kvcache(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    *,
    logit_cap: float = 0.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    window_left: int = -1,
    noncausal_block_size: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mla_window_decode_with_kvcache_impl(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        logit_cap=logit_cap,
        return_lse=return_lse,
        out=out,
        window_left=window_left,
        noncausal_block_size=noncausal_block_size,
    )


# On MI455X a DFlash2 draft window (1024 keys, 12 heads, block 8) takes 11-15
# us per layer at 1-4 requests and 88 us at 48, against 130-160 and 930-1020
# us on the portable kernel.
@register_kernel(
    "attention",
    "mla_decode_with_kvcache",
    name="triton_mla_window_decode_with_kvcache_gfx1250",
    solution="triton",
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(12, 5),
        max_arch_version=ArchVersion(12, 5),
        vendors=frozenset({"amd"}),
    ),
    signatures=format_signatures(("q", "kv_cache"), "dense", _PORTABLE_DTYPES),
    priority=Priority.PERFORMANT,
    traits=_WINDOW_DECODE_TRAITS,
)
def triton_mla_window_decode_with_kvcache_gfx1250(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen_k: int,
    qk_nope_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    softmax_scale: float,
    *,
    logit_cap: float = 0.0,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    window_left: int = -1,
    noncausal_block_size: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return _triton_mla_window_decode_with_kvcache_impl(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        logit_cap=logit_cap,
        return_lse=return_lse,
        out=out,
        window_left=window_left,
        noncausal_block_size=noncausal_block_size,
    )


@register_kernel(
    "attention",
    "mla_absorb_prologue",
    name="triton_mla_absorb_prologue",
    solution="triton",
    # Measured on gfx950 only, where it also compiles with MFMA and LLVM
    # options of that target.
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    ),
    signatures=frozenset(
        {
            format_signature(
                query=dense_tensor_format(torch.bfloat16),
                weight=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    priority=Priority.SPECIALIZED,
    traits={
        "num_tokens_min": frozenset({1}),
        "num_tokens_max": frozenset({ABSORB_PROLOGUE_MAX_TOKENS}),
        # K as one MFMA chain of one or two powers of two; N in whole tiles.
        "qk_nope_head_dim": frozenset({64, 128, 192, 256}),
        "kv_lora_rank_align": frozenset({ABSORB_PROLOGUE_BLOCK_N}),
        "rotary": frozenset({False, True}),
    },
)
def triton_mla_absorb_prologue(
    *,
    launch: MLARopeSetKVBufferLaunch,
    q_nope: torch.Tensor,
    w_kc: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """The absorption tiles and ``launch``'s per-token write in one launch,
    ``w_kc`` of any strides."""
    launch_triton_mla_absorb_prologue(launch, q_nope, w_kc, out)
