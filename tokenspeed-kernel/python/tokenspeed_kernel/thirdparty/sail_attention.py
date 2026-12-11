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

"""Optional T-HEAD FlashAttention query-sparse attention entry point."""

from __future__ import annotations

import torch
from tokenspeed_kernel._optional import has_optional_package


def available() -> bool:
    return has_optional_package("flash_attn_interface")


def qsa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    *,
    scale: float,
    cu_seqlens_q: torch.Tensor,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    num_splits: int,
) -> torch.Tensor:
    """Attend each query's compact physical slots with the SDK's QSA extension."""
    from flash_attn_interface import flash_attn_with_kvcache

    kv_heads = k_cache.shape[1]
    # Match SAIL's 64-slot pages when possible; page size one also represents
    # a flat cache whose capacity is not page-aligned, without copying it.
    page_size = 64 if k_cache.shape[0] % 64 == 0 else 1
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    # The native FP8 path consumes FP8 Q as well as K/V, matching SAIL QSA.
    query = q.to(torch.float8_e4m3fn).contiguous() if fp8 else q.contiguous()
    return flash_attn_with_kvcache(
        query,
        k_cache.view(-1, page_size, kv_heads, k_cache.shape[-1]),
        v_cache.view(-1, page_size, kv_heads, v_cache.shape[-1]),
        cache_seqlens=counts,
        page_table=slots.unsqueeze(1),
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        max_seqlen_k=slots.shape[1],
        softmax_scale=scale,
        causal=True,
        num_splits=num_splits,
        pack_gqa=True,
        # Sparse physical slots do not certify contiguous groups of 16.
        qsa_allow_aiu=False,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
