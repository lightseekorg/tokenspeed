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

"""Ascend NPU wrappers for DFlash KV scatter."""

from __future__ import annotations

import functools

import torch


@functools.cache
def _resolve_custom_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            import flash_ops  # noqa: F401 -- registers torch.ops.custom
        except ImportError:
            return None
        op = getattr(torch.ops.custom, name, None)
    return op


def _require_custom_op(name: str):
    op = _resolve_custom_op(name)
    if op is None:
        raise RuntimeError(
            f"Native AscendC custom::{name} is unavailable on NPU; rebuild flash_ops"
        )
    return op


def is_dflash_op_available_npu(name: str) -> bool:
    """Return whether native AscendC ``torch.ops.custom.<name>`` is registered."""
    return _resolve_custom_op(name) is not None


def supports_dflash_kv_scatter_npu(
    *,
    kv_dtype: torch.dtype,
    cache_dtype: torch.dtype,
    head_dim: int,
    rotary_dim: int,
    require_op: bool = False,
) -> bool:
    """Whether AscendC ``npu_dflash_kv_scatter`` supports this KV geometry and dtype."""
    return (
        kv_dtype in (torch.bfloat16, torch.float16)
        and cache_dtype == kv_dtype
        and head_dim <= 512
        and 0 <= rotary_dim <= head_dim
        and rotary_dim % 2 == 0
        and (not require_op or is_dflash_op_available_npu("npu_dflash_kv_scatter"))
    )


def dflash_kv_scatter_npu(
    kv: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    geometry: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    cache_dtype: torch.dtype,
) -> None:
    """Fused AscendC K RMSNorm + NEOX RoPE + paged multi-layer KV scatter."""
    if not supports_dflash_kv_scatter_npu(
        kv_dtype=kv.dtype,
        cache_dtype=cache_dtype,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
    ):
        raise RuntimeError(
            "Ascend DFlash fused KV scatter requires BF16/FP16 matching KV cache with "
            "head_dim <= 512 and even rotary_dim in [0, head_dim]"
        )
    _require_custom_op("npu_dflash_kv_scatter")(
        kv,
        k_norm_weight,
        eps,
        cos_sin_cache,
        positions,
        loc,
        k_ptrs,
        v_ptrs,
        geometry,
        int(num_kv_heads),
        int(head_dim),
        int(rotary_dim),
    )


__all__ = [
    "dflash_kv_scatter_npu",
    "is_dflash_op_available_npu",
    "supports_dflash_kv_scatter_npu",
]
