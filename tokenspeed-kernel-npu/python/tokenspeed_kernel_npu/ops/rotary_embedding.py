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

"""Ascend rotary embedding operator."""

from __future__ import annotations

from functools import lru_cache

import torch
import torch_npu
from tokenspeed_kernel._triton import tl, triton


@lru_cache(maxsize=16)
def _npu_vector_core_num(device_index: int) -> int:
    try:
        props = torch.npu.get_device_properties(device_index)
    except (AttributeError, RuntimeError):
        return 48
    n = int(getattr(props, "vector_core_num", 0))
    return n if n > 0 else 48


@triton.jit(
    do_not_specialize=["num_tokens", "k_row_stride", "out_row_stride", "cache_stride"]
)
def _npu_k_rope_neox_kernel(
    pos_ptr,
    k_ptr,
    out_ptr,
    cache_ptr,
    k_row_stride,
    out_row_stride,
    cache_stride,
    num_tokens,
    NUM_HEADS: tl.constexpr,
    HEAD_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CAST_CACHE_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    t_per_prog = tl.cdiv(num_tokens, num_progs)
    t_start = pid * t_per_prog
    t_end = tl.minimum(t_start + t_per_prog, num_tokens)

    d_offs = tl.arange(0, HALF_DIM)
    h_offs = tl.arange(0, HEAD_PAD)
    h_mask = h_offs < NUM_HEADS
    for tb in range(t_start, t_end, BLOCK_T):
        t_offs = tb + tl.arange(0, BLOCK_T)
        t_mask = t_offs < t_end
        pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        c_offs = pos[:, None] * cache_stride + d_offs[None, :]
        cos = tl.load(cache_ptr + c_offs, mask=t_mask[:, None], other=0.0)
        sin = tl.load(cache_ptr + c_offs + HALF_DIM, mask=t_mask[:, None], other=0.0)
        if CAST_CACHE_BF16:
            cos = cos.to(tl.bfloat16).to(tl.float32)
            sin = sin.to(tl.bfloat16).to(tl.float32)
        else:
            cos = cos.to(tl.float32)
            sin = sin.to(tl.float32)
        cos3 = cos[:, None, :]
        sin3 = sin[:, None, :]

        base = (
            t_offs[:, None, None].to(tl.int64) * k_row_stride
            + h_offs[None, :, None] * HEAD_DIM
            + d_offs[None, None, :]
        )
        m3 = t_mask[:, None, None] & h_mask[None, :, None]
        k0 = tl.load(k_ptr + base, mask=m3, other=0.0).to(tl.float32)
        k1 = tl.load(k_ptr + base + HALF_DIM, mask=m3, other=0.0).to(tl.float32)
        o0 = (k0 * cos3 - k1 * sin3).to(tl.bfloat16)
        o1 = (k1 * cos3 + k0 * sin3).to(tl.bfloat16)
        obase = (
            t_offs[:, None, None].to(tl.int64) * out_row_stride
            + h_offs[None, :, None] * HEAD_DIM
            + d_offs[None, None, :]
        )
        tl.store(out_ptr + obase, o0, mask=m3)
        tl.store(out_ptr + obase + HALF_DIM, o1, mask=m3)


def _tensors_overlap_non_identical(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return False
    if a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride():
        return False

    def _byte_bounds(t: torch.Tensor) -> tuple[int, int]:
        elem = t.element_size()
        lo = hi = t.storage_offset() * elem
        for size, stride in zip(t.shape, t.stride()):
            if size <= 1:
                continue
            span = (size - 1) * stride * elem
            if span >= 0:
                hi += span
            else:
                lo += span
        return lo, hi + elem

    a_lo, a_hi = _byte_bounds(a)
    b_lo, b_hi = _byte_bounds(b)
    return a_lo < b_hi and b_lo < a_hi


def apply_rope(
    *,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
    q_rope_out: torch.Tensor | None = None,
    k_rope_out: torch.Tensor | None = None,
) -> None:
    """Apply RoPE to Q and K, writing into outputs or the inputs in place."""
    if not positions.numel():
        return
    key_only = not q.numel()
    rotary_dim = int(cos_sin_cache.shape[-1])
    half_dim = rotary_dim // 2
    num_tokens = int(positions.numel())
    dst_k = k if k_rope_out is None else k_rope_out
    if (
        key_only
        and is_neox
        and rotary_dim == head_size
        and half_dim > 0
        and (half_dim & (half_dim - 1)) == 0
        and k.dtype == torch.bfloat16
        and dst_k.dtype == torch.bfloat16
        and k.ndim in (2, 3)
        and dst_k.ndim == k.ndim
        and k.stride(-1) == 1
        and dst_k.stride(-1) == 1
        and (k.ndim == 2 or k.stride(-2) == head_size)
        and (dst_k.ndim == 2 or dst_k.stride(-2) == head_size)
        and k.shape[-1] % head_size == 0
        and k.shape[0] == num_tokens
        and dst_k.shape == k.shape
        and cos_sin_cache.stride(-1) == 1
    ):
        num_heads = k.shape[1] if k.ndim == 3 else (k.shape[1] // head_size)
        if 1 <= num_heads <= 32:
            head_pad = 1 << (num_heads - 1).bit_length()
            block_t = 16 if num_tokens >= 16 else max(1, 1 << (num_tokens - 1).bit_length())
            # Keep total UB working tile <= 32 KB.
            while block_t > 1 and block_t * head_pad * head_size > 8192:
                block_t //= 2
            num_progs = min(
                _npu_vector_core_num(k.device.index or 0),
                triton.cdiv(num_tokens, block_t),
            )
            pos_flat = positions.reshape(-1)
            k_src = k.clone() if (k_rope_out is not None and _tensors_overlap_non_identical(k, dst_k)) else k
            k_2d = k_src.view(num_tokens, num_heads * head_size)
            dst_2d = dst_k.view(num_tokens, num_heads * head_size)
            _npu_k_rope_neox_kernel[(num_progs,)](
                pos_flat,
                k_2d,
                dst_2d,
                cos_sin_cache,
                k_2d.stride(0),
                dst_2d.stride(0),
                cos_sin_cache.stride(0),
                num_tokens,
                NUM_HEADS=num_heads,
                HEAD_PAD=head_pad,
                HEAD_DIM=head_size,
                HALF_DIM=half_dim,
                BLOCK_T=block_t,
                CAST_CACHE_BF16=(cos_sin_cache.dtype != torch.bfloat16),
            )
            return

    # aclnnRopeWithSinCosCache requires a nonempty 2D query and 2D key.
    native_q = (
        k.new_zeros((num_tokens, head_size))
        if key_only
        else (q if q.ndim == 2 else q.reshape(num_tokens, -1))
    )
    native_k = k if k.ndim == 2 else k.reshape(num_tokens, -1)
    native_positions = positions
    cache = cos_sin_cache
    if cache.dtype != native_q.dtype:
        # Select live rows before casting: long-context tables can be hundreds
        # of MB, while a decode touches only a few positions. Local positions
        # address the selected table and preserve the original cast rounding.
        cache = cache.index_select(0, positions.reshape(-1)).to(native_q.dtype)
        native_positions = torch.arange(
            positions.numel(), device=positions.device, dtype=positions.dtype
        ).reshape_as(positions)
    q_out, k_out = torch_npu.npu_mrope(
        native_positions,
        native_q,
        native_k,
        cache,
        head_size,
        mrope_section=[0, 0, 0],
        rotary_mode="half" if is_neox else "interleave",
    )
    if not key_only:
        (q if q_rope_out is None else q_rope_out).copy_(q_out.reshape_as(q))
    (k if k_rope_out is None else k_rope_out).copy_(k_out.reshape_as(k))


__all__ = ["apply_rope"]
