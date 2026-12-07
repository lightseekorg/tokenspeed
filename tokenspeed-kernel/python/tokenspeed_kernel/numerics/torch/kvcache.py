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

"""PyTorch references for ``tokenspeed_kernel.ops.kvcache``."""

from __future__ import annotations

import torch
from tokenspeed_kernel.numerics.torch.quantization import dequantize_nvfp4_blocks
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@register_kernel(
    "kvcache",
    "virtual_slots_to_local",
    name="torch_virtual_slots_to_local",
    solution="torch",
    signatures=format_signatures("slots", "dense", {torch.int32, torch.int64}),
    priority=Priority.REFERENCE,
)
def torch_virtual_slots_to_local(
    slots: torch.Tensor,
    *,
    rows_per_page: int,
    virtual_block_count: int,
    degree: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate virtual cache slots to this owner's local slots.

    Virtual block ``b >= 1`` belongs to rank ``(b - 1) % degree`` and lands in
    local block ``(b - 1) // degree + 1``; block 0, negative slots, slots past
    ``virtual_block_count`` blocks and other ranks' blocks are not owned.

    Returns:
        ``(local, owned)``: local slots, 0 where not owned, and the mask.
    """
    block = slots.clamp_min(0) // rows_per_page
    owned = (
        (slots >= rows_per_page)
        & (slots < virtual_block_count * rows_per_page)
        & ((block - 1) % degree == rank)
    )
    local = ((block - 1) // degree + 1) * rows_per_page + slots.clamp_min(
        0
    ) % rows_per_page
    return torch.where(owned, local, torch.zeros_like(local)), owned


@register_kernel(
    "kvcache",
    "store_sf_interleaved",
    name="torch_store_sf_interleaved",
    solution="torch",
    signatures=format_signatures("sf_in", "dense", {torch.uint8}),
    priority=Priority.REFERENCE,
)
def torch_store_sf_interleaved(
    sf_in: torch.Tensor, sf_out: torch.Tensor, loc: torch.Tensor, page_size: int
) -> None:
    """Scatter each token's per-head 4-byte MXFP8 scale word into its page.

    Token slot ``s`` lands in page ``s // page_size`` at word ``(off % 32) * 4
    + off // 32`` (``off = s % page_size``) of each head's 128-word block;
    ``sf_out`` is updated in place.

    Args:
        sf_in: ``[tokens, heads, 4]`` scale bytes (any 1-byte dtype).
        sf_out: Paged scale storage, ``heads * 128`` words per page.
        loc: ``[tokens]`` cache slots.
    """
    heads = sf_in.shape[1]
    out_words = sf_out.view(torch.uint8).reshape(-1, 4).view(torch.int32).reshape(-1)
    in_words = (
        sf_in.view(torch.uint8)
        .reshape(sf_in.shape[0], heads, 4)
        .contiguous()
        .view(torch.int32)
        .reshape(sf_in.shape[0], heads)
    )
    page_stride = heads * 128
    for token in range(sf_in.shape[0]):
        page, off = divmod(int(loc[token]), page_size)
        pos = (off % 32) * 4 + (off // 32)
        for head in range(heads):
            out_words[page * page_stride + head * 128 + pos] = in_words[token, head]


# One E4M3 scale covers this many consecutive head_dim channels of an FP4 KV
# row; the E2M1 payload packs two channels per byte, even channel low nibble.
FP4_KV_SCALE_BLOCK = 16


def torch_quantize_fp4_kv(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows to block-16 E2M1 with E4M3 scales, the FP4 KV recipe.

    Per 16-channel block the scale is ``clamp(amax / 6, 2**-9, 448)`` rounded
    to E4M3; a block whose amax is not finite stores scale byte 127 (E4M3
    NaN) while its payload quantizes against 448. Channels divide by the
    stored scale in fp32 and round to E2M1 with ties to even. Runs on CPU.

    Args:
        x: ``[..., dim]`` rows, ``dim`` a power-of-two multiple of 16.

    Returns:
        ``(packed, scales)``: uint8 ``[..., dim // 2]`` payloads (even channel
        in the low nibble) and uint8 ``[..., dim // 16]`` E4M3 scale bytes.
    """
    dim = x.shape[-1]
    if dim % FP4_KV_SCALE_BLOCK or dim & (dim - 1):
        raise ValueError("FP4 KV needs a power-of-two head dim divisible by 16")
    groups = x.float().reshape(
        *x.shape[:-1], dim // FP4_KV_SCALE_BLOCK, FP4_KV_SCALE_BLOCK
    )
    amax = torch.nan_to_num(groups.abs(), nan=float("inf"), posinf=float("inf")).amax(
        -1
    )
    sf = (amax / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    scale = sf.float()
    sf = torch.where(torch.isfinite(amax), sf.view(torch.uint8), 127)
    normalized = groups / scale.unsqueeze(-1)
    absolute = normalized.abs()
    # RNE: ties alternate between the lower and upper code (even mantissa).
    code = (
        (absolute > 0.25).to(torch.uint8)
        + (absolute >= 0.75).to(torch.uint8)
        + (absolute > 1.25).to(torch.uint8)
        + (absolute >= 1.75).to(torch.uint8)
        + (absolute > 2.5).to(torch.uint8)
        + (absolute >= 3.5).to(torch.uint8)
        + (absolute > 5).to(torch.uint8)
    )
    code |= torch.signbit(normalized).to(torch.uint8) << 3
    code = code.reshape(x.shape)
    return code[..., 0::2] | (code[..., 1::2] << 4), sf


def torch_dequantize_fp4_kv(
    packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize block-16 E2M1 rows with E4M3 scales, the FP4 KV recipe.

    Args:
        packed: uint8 ``[..., dim // 2]`` payloads, even channel low nibble.
        scales: uint8 ``[..., dim // 16]`` E4M3 scale bytes.
        dtype: Output dtype; the fp32 product rounds to it once.

    Returns:
        ``[..., dim]`` rows in ``dtype``.
    """
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise ValueError("packed KV and scale storage must be uint8")
    if scales.shape != (*packed.shape[:-1], packed.shape[-1] // 8):
        raise ValueError("packed KV / block scale shape mismatch")
    fp8_scales = scales.view(torch.float8_e4m3fn)
    return dequantize_nvfp4_blocks(packed, fp8_scales).to(dtype)


def torch_interleave_fp4_value_scales(scales: torch.Tensor) -> torch.Tensor:
    """Convert token-major [slots, heads, scales] to the FP4 V cache layout."""
    _, heads, scales_per_head = scales.shape
    # Make each group channel-block-major, then put the resulting physical
    # rows back into the cache's NHD storage order.
    return (
        scales.reshape(-1, 4, heads, scales_per_head)
        .permute(0, 2, 3, 1)
        .reshape(-1, heads, 4, scales_per_head)
        .transpose(1, 2)
        .reshape_as(scales)
        .contiguous()
    )
