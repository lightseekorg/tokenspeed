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

"""Group-128 FP8 packing with FP32 ceil-pow2 scales for the shared MLA prologue.

Each written row holds ``width`` FP8 E4M3 payload bytes followed by
``width // 128`` FP32 power-of-two scales (528 bytes for 512-wide ``[K | V]``
sparse-MQA rows), matching the format read by ``_dsa_packed_kv_kernel``.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform

_GROUP_SIZE = 128


@triton.jit(
    do_not_specialize=[
        "cache_ptr",
        "nope_ptr",
        "rope_ptr",
        "amax_floor",
        "cache_page_stride",
        "cache_row_stride",
        "page_size",
        "nope_stride",
        "rope_stride",
    ]
)
def _store_fp8_packed_latent_kernel(
    cache_ptr,
    slots_ptr,
    nope_ptr,
    rope_ptr,
    mask_ptr,
    amax_floor,
    cache_page_stride,
    cache_row_stride,
    page_size,
    nope_stride,
    rope_stride,
    RANK: tl.constexpr,
    ROPE: tl.constexpr,
    GROUP: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    SANITIZE: tl.constexpr,
    LIMIT: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    token = tl.program_id(0).to(tl.int64)
    if HAS_MASK:
        if not tl.load(mask_ptr + token).to(tl.int1):
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    slot = tl.load(slots_ptr + token).to(tl.int64)
    if slot < 0:
        if ENABLE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    row = (
        cache_ptr
        + (slot // page_size) * cache_page_stride
        + (slot % page_size) * cache_row_stride
    )
    width: tl.constexpr = RANK + ROPE
    scales_ptr = (row + width).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    nope_base = nope_ptr + token * nope_stride
    rope_base = rope_ptr + token * rope_stride

    for group in tl.static_range(NUM_GROUPS):
        ch = group * GROUP + cols
        if ROPE == 0:
            x = tl.load(nope_base + ch).to(tl.float32)
        else:
            x_nope = tl.load(nope_base + ch, mask=ch < RANK, other=0.0).to(tl.float32)
            x_rope = tl.load(
                rope_base + (ch - RANK),
                mask=(ch >= RANK) & (ch < width),
                other=0.0,
            ).to(tl.float32)
            x = tl.where(ch < RANK, x_nope, x_rope)
        if SANITIZE:
            x = tl.where(x != x, 0.0, tl.minimum(tl.maximum(x, -LIMIT), LIMIT))
        # Exact ceil-pow2 scale per 128 elements.
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor.to(tl.float32))
        scale = amax / 448.0
        tl.static_assert(scale.dtype == tl.float32)
        scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
            tl.float32, bitcast=True
        )
        quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
        quant = tl.clamp(x * quant_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(row + ch, quant.to(tl.uint8, bitcast=True))
        tl.store(scales_ptr + group, scale)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def store_fp8_packed_latent(
    cache: torch.Tensor,
    slots: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    *,
    scale_floor: float,
    sanitize: bool,
    write_mask: torch.Tensor | None,
    enable_pdl: bool,
) -> None:
    """Quantize and scatter group-128 packed FP8 latent rows into ``cache``.

    Called after descriptor validation by the attention prologue. Accepts
    ``[slots, 1, record_bytes]`` or ``[pages, page_size, 1, record_bytes]``
    uint8 cache views; input rows may be strided along dim 0 with contiguous
    channels. Rows with a False ``write_mask`` or negative slot are skipped.
    Allocates no temporary or persistent device tensors.
    """
    num_tokens = slots.numel()
    if num_tokens == 0:
        return
    rank = int(k_nope.shape[-1])
    rope = int(k_rope.shape[-1])
    width = rank + rope
    if width <= 0 or width % _GROUP_SIZE != 0:
        raise ValueError(
            f"packed FP8 latent width must be a positive multiple of {_GROUP_SIZE}, "
            f"got {width}"
        )
    if cache.ndim == 4:
        page_size = int(cache.shape[1])
        cache_page_stride = int(cache.stride(0))
        cache_row_stride = int(cache.stride(1))
    else:
        page_size = 1
        cache_page_stride = int(cache.stride(0))
        cache_row_stride = int(cache.stride(0))

    use_pdl = bool(enable_pdl and current_platform().is_hopper_plus)
    _store_fp8_packed_latent_kernel[(num_tokens,)](
        cache,
        slots,
        k_nope,
        k_rope,
        write_mask,
        448.0 * float(scale_floor),
        cache_page_stride,
        cache_row_stride,
        page_size,
        int(k_nope.stride(0)),
        int(k_rope.stride(0)),
        RANK=rank,
        ROPE=rope,
        GROUP=_GROUP_SIZE,
        NUM_GROUPS=width // _GROUP_SIZE,
        HAS_MASK=write_mask is not None,
        SANITIZE=sanitize,
        LIMIT=float(torch.finfo(k_nope.dtype).max),
        ENABLE_PDL=use_pdl,
        num_warps=1,
        **({"launch_pdl": True} if use_pdl else {}),
    )
