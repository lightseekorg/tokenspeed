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


"""PPU MXFP4 expert layouts, input quantization and DeepGEMM routing."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _e2m1_encode(x):
    a = tl.minimum(tl.abs(x), 6.0)
    # Nearest, ties to even code, including signed zero.
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    )
    return (code | ((x.to(tl.int32, bitcast=True) >> 28) & 8)).to(tl.uint8)


@triton.jit
def _quantize_mxfp4_kernel(
    x, codes, scales, K: tl.constexpr, SCALE_PAIRS: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    _quantize_mxfp4_block(x, codes, scales, row, block, K, SCALE_PAIRS)


@triton.jit
def _quantize_mxfp4_block(
    x, codes, scales, row, block, K: tl.constexpr, SCALE_PAIRS: tl.constexpr
):
    columns = block * 128 + tl.arange(0, 128)
    values = tl.load(x + row * K + columns, columns < K, other=0).to(tl.float32)
    groups = tl.reshape(values, (4, 32))
    amax = tl.maximum(tl.max(tl.abs(groups), 1), 1.0e-10)
    raw_scale = amax / 6.0
    bits = (raw_scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    scaled = tl.reshape(groups / bits.to(tl.float32, bitcast=True)[:, None], (64, 2))
    low, high = tl.split(scaled)
    packed = _e2m1_encode(low) | (_e2m1_encode(high) << 4)
    packed_columns = block * 64 + tl.arange(0, 64)
    tl.store(codes + row * (K // 2) + packed_columns, packed, packed_columns < K // 2)
    exponents = tl.where(block * 4 + tl.arange(0, 4) < tl.cdiv(K, 32), bits >> 23, 0)
    first, second = tl.split(tl.reshape(exponents, (2, 2)))
    pairs = block * 2 + tl.arange(0, 2)
    tl.store(
        scales + row * SCALE_PAIRS + pairs,
        (first | (second << 8)).to(tl.uint16),
        pairs < SCALE_PAIRS,
    )


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-up group32 E8M0, packed E2M1, and row-major uint16 scale pairs."""
    rows, width = x.shape
    if not x.is_contiguous() or width % 32:
        raise ValueError("PPU MXFP4 input requires contiguous rows aligned to 32")
    codes = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty(
        (rows, triton.cdiv(width, 64)), dtype=torch.uint16, device=x.device
    )
    if rows:
        _quantize_mxfp4_kernel[(rows, triton.cdiv(width, 128))](
            x, codes, scales, K=width, SCALE_PAIRS=scales.shape[1], num_warps=4
        )
    return codes, scales


def quantize_masked_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve DeepEP's [expert, capacity] axes in the packed inputs and scales."""
    experts, capacity, hidden = x.shape
    values, scales = quantize_mxfp4(x.reshape(-1, hidden))
    return values.view(experts, capacity, -1), scales.view(experts, capacity, -1)


def mxfp4_expert_weights(w: torch.nn.Module):
    """Pair each packed projection with its preprocessed E8M0 scales."""
    return (w.w13_weight, w.w13_weight_scale), (w.w2_weight, w.w2_weight_scale)


def use_m16_tiles(rows: int, packed_w2: torch.Tensor) -> bool:
    """Select the small DeepGEMM schedule shared by local and dispatched rows."""
    hidden, intermediate = packed_w2.shape[1], packed_w2.shape[2] * 2
    return (
        rows <= 32
        and hidden >= 512
        and hidden % 256 == 0
        and intermediate >= 256
        and intermediate % 128 == 0
    )
