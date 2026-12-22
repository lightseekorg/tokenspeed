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

"""FlashInfer default QSA sparse paged attention adapter for SM90."""

from __future__ import annotations

import math
from functools import cache

import torch
from tokenspeed_kernel.ops.attention.qsa.metadata import QSASparseMetadata, QSAWorkspace
from tokenspeed_kernel.ops.attention.qsa.triton import qwen4_exp_qsa_logical_indices
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.workspace import retain_for_capture

# In FP32, exp2(-64 * log2(e)) < 2^-92, so 1.0f + exp2(...) == 1.0f exactly and
# sigmoid(64.0) is bit-exact 1.0 in FlashInfer's qsa_sparse_paged kernel.
_UNITY_GATE_VALUE = 64.0


@cache
def is_available() -> bool:
    """Return whether FlashInfer provides ``qsa_sparse_paged_attention``."""
    try:
        import flashinfer.sparse as flashinfer_sparse
    except ImportError:
        return False
    return hasattr(flashinfer_sparse, "qsa_sparse_paged_attention")


def _paged_4d(tensor: torch.Tensor, page_size: int) -> torch.Tensor:
    slots, heads, width = tensor.shape
    s0, s1, s2 = tensor.stride()
    return tensor.as_strided(
        (slots // page_size, page_size, heads, width),
        (page_size * s0, s0, s1, s2),
    )


def _unity_gate(q: torch.Tensor, workspace: QSAWorkspace) -> torch.Tensor:
    """Return a contiguous BF16 unity-sigmoid gate matching ``q.shape``."""
    needed = q.numel()
    buf = workspace.unity_gates.get(q.device)
    capturing = torch.cuda.is_current_stream_capturing()
    if buf is None or buf.numel() < needed:
        if capturing:
            return torch.full(
                q.shape, _UNITY_GATE_VALUE, dtype=torch.bfloat16, device=q.device
            )
        capacity = 1 << (needed - 1).bit_length()
        with workspace.allocation_region():
            buf = torch.full(
                (capacity,),
                _UNITY_GATE_VALUE,
                dtype=torch.bfloat16,
                device=q.device,
            )
        workspace.unity_gates[q.device] = buf
    if capturing:
        retain_for_capture(buf)
    return buf[:needed].view(q.shape)


def qsa_sparse_paged_qsa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    metadata: QSASparseMetadata,
    *,
    scale: float,
    is_prefill: bool,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> torch.Tensor:
    """Run SM90 NVFP4/FP8/BF16 QSA attention through FlashInfer's default backend.

    Args:
        q: BF16 queries ``[tokens, query_heads, 256]``.
        k_cache: Flattened paged keys ``[slots, kv_heads, width]``:
            - ``uint8`` (width 144): inline-scale NVFP4 (128 E2M1 payload bytes
              followed by 16 token-major E4M3 scale bytes per head).
            - ``float8_e4m3fn`` (width 256): FP8 keys with scalar ``k_scale``.
            - ``bfloat16`` (width 256): BF16 keys (default softmax scale only).
        v_cache: Flattened paged values matching ``k_cache``.
        metadata: Logical block selection, block table, and request geometry.
        scale: QK softmax scale.
        is_prefill: Passed through to ``qsa_sparse_paged_attention``.
        k_scale: Optional scalar key descale for FP8 caches.
        v_scale: Optional scalar value descale for FP8 caches.

    Returns:
        Contiguous BF16 attention output shaped like ``q``.
    """
    from flashinfer.sparse import qsa_sparse_paged_attention

    head_dim = q.shape[-1]
    if k_cache.dtype == torch.bfloat16 and not math.isclose(
        float(scale), head_dim**-0.5, rel_tol=1e-6, abs_tol=1e-8
    ):
        raise ValueError(
            "FlashInfer default BF16 QSA only supports default softmax scale "
            f"1/sqrt({head_dim}), got {scale}"
        )

    logical_indices = qwen4_exp_qsa_logical_indices(
        metadata.selected_blocks,
        metadata.query_positions,
        metadata.block_size,
        enable_pdl=pdl_enabled(),
    )
    k_4d = _paged_4d(k_cache, metadata.page_size)
    v_4d = _paged_4d(v_cache, metadata.page_size)
    if k_cache.dtype == torch.uint8:
        data_dim = head_dim // 2
        k_data = k_4d[..., :data_dim]
        v_data = v_4d[..., :data_dim]
        k_sf = k_4d[..., data_dim:].view(torch.float8_e4m3fn)
        v_sf = v_4d[..., data_dim:].view(torch.float8_e4m3fn)
        # FlashInfer scales logits by k_scale / sqrt(head_dim).
        fi_k_scale = float(scale) * math.sqrt(head_dim)
        fi_v_scale = 1.0
    elif k_cache.dtype == torch.float8_e4m3fn:
        k_data, v_data = k_4d, v_4d
        k_sf = v_sf = None
        fi_k_scale = (
            (1.0 if k_scale is None else float(k_scale))
            * float(scale)
            * math.sqrt(head_dim)
        )
        fi_v_scale = 1.0 if v_scale is None else float(v_scale)
    elif k_cache.dtype == torch.bfloat16:
        k_data, v_data = k_4d, v_4d
        k_sf = v_sf = None
        fi_k_scale = 1.0
        fi_v_scale = 1.0
    else:
        raise ValueError(
            f"FlashInfer default QSA does not support KV dtype {k_cache.dtype}"
        )

    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    gate = _unity_gate(q, metadata.workspace)
    return qsa_sparse_paged_attention(
        q,
        k_data,
        v_data,
        logical_indices,
        metadata.block_table,
        metadata.token_to_request,
        is_prefill,
        out=out,
        k_scale=fi_k_scale,
        v_scale=fi_v_scale,
        output_gate=gate,
        k_sf=k_sf,
        v_sf=v_sf,
        backend="default",
    )


__all__ = ["is_available", "qsa_sparse_paged_qsa_attention"]
