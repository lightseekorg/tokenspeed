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

"""Fused native-cache GQA prologue for Ascend vector cores (native AscendC)."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.prologue.types import (
    BOOLS,
    ROPE_STYLES,
    GQAPrologueOutput,
    HeadKVCache,
    HeadNorm,
    RopeStyle,
    Rotary,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


def _resolve_gqa_prologue_op():
    op = getattr(torch.ops.custom, "npu_dflash_gqa_prologue", None)
    if op is None:
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            return None
        op = getattr(torch.ops.custom, "npu_dflash_gqa_prologue", None)
    return op


def _gqa_prologue_available() -> bool:
    return _resolve_gqa_prologue_op() is not None


@register_kernel(
    "attention",
    "gqa_prologue",
    name="ascend_gqa_prologue",
    solution="ascend",
    features=frozenset({"materialized_qk_norm"}),
    capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
    signatures=format_signatures(("q",), "dense", {torch.float16, torch.bfloat16}),
    priority=Priority.PERFORMANT,
    availability=_gqa_prologue_available,
    traits={
        "head_dim_max": frozenset({512}),
        "has_norm": BOOLS,
        "relative_norm": frozenset({False}),
        "kv_conv": frozenset({"none"}),
        "kv_format": frozenset({"native"}),
        "kv_convert": BOOLS,
        "fp8_query": frozenset({False}),
        "mrope": frozenset({False}),
        "partial_rotary": BOOLS,
        "return_kv": BOOLS,
        "rope_style": ROPE_STYLES,
    },
)
def ascend_gqa_prologue(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    norm: HeadNorm | None,
    rotary: Rotary | None,
    cache: HeadKVCache,
    query_dtype: torch.dtype,
    return_kv: bool,
    enable_pdl: bool,
) -> GQAPrologueOutput:
    """Prepare packed query and native KV cache via native AscendC C++ kernel."""
    del enable_pdl
    num_tokens = int(q.shape[0])
    num_kv_heads, head_dim = cache.k_cache.shape[-2:]
    num_q_heads = q.shape[1:].numel() // head_dim
    half_rotary = 0 if rotary is None else rotary.rotary_dim // 2
    transform = norm is not None or half_rotary > 0
    flatten_is_view = q.ndim == 2 or num_q_heads <= 1 or q.stride(1) == head_dim
    write_q = (
        num_tokens > 0
        and num_q_heads > 0
        and (transform or not flatten_is_view or query_dtype != q.dtype)
    )
    q_out = (
        q.new_empty((num_tokens, num_q_heads * head_dim), dtype=query_dtype)
        if write_q
        else q.flatten(1).to(query_dtype)
    )
    write_k = return_kv and transform
    k_out = (
        torch.empty_like(k, memory_format=torch.contiguous_format) if write_k else None
    )

    num_slots = int(cache.slots.numel())
    num_q_write = num_q_heads if write_q else 0
    kv_tokens = num_tokens if write_k else min(num_tokens, num_slots)
    if num_tokens * num_q_write + kv_tokens * num_kv_heads > 0:
        op = _resolve_gqa_prologue_op()
        if op is None:
            raise RuntimeError(
                "Native AscendC custom::npu_dflash_gqa_prologue is not available; "
                "rebuild flash_ops with dflash_gqa_prologue"
            )
        page_size = (
            max(int(cache.k_cache.shape[1]), 1) if cache.k_cache.ndim == 4 else 1
        )
        op(
            q,
            k,
            v,
            q_out,
            k_out,
            None if norm is None else norm.q_weight,
            None if norm is None else norm.k_weight,
            None if rotary is None else rotary.cos_sin_cache,
            None if rotary is None else rotary.positions,
            cache.k_cache,
            cache.v_cache,
            cache.slots,
            num_q_write,
            num_kv_heads,
            head_dim,
            2 * half_rotary,
            rotary is not None and rotary.style is RopeStyle.NEOX,
            0.0 if norm is None else float(norm.eps),
            0.0 if norm is None else float(norm.weight_offset),
            False if norm is None else bool(norm.round_before_rope),
            write_k,
            page_size,
        )
    return GQAPrologueOutput(
        q=q_out,
        k=(k_out if write_k else k) if return_kv else None,
        v=v if return_kv else None,
    )
