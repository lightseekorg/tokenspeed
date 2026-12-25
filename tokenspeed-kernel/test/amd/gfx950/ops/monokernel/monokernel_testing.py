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

"""Host helpers shared by the monokernel tests: MXFP reference
quantization and reading or filling a launch's mailbox regions."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.quantization import quantize_mxfp4 as kernel_quantize_mxfp4
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import dequantize_mxfp4


def random_mxfp4(
    shape: tuple[int, ...], generator: torch.Generator, lo: int = 116, hi: int = 121
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random MXFP4 codes ``[..., n, k / 2]`` and UE8M0 scales ``[..., n,
    k / 32]`` in ``[lo, hi)`` of a ``[..., n, k]`` weight, on the GPU."""
    *lead, n, k = shape
    codes = torch.randint(
        0, 256, (*lead, n, k // 2), generator=generator, dtype=torch.uint8
    )
    scales = torch.randint(
        lo, hi, (*lead, n, k // 32), generator=generator, dtype=torch.uint8
    )
    return codes.cuda(), scales.cuda()


def mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed E2M1 codes ``[N, K / 2]`` and UE8M0 exponents ``[N, K / 32]``
    of BF16 ``x [N, K]``, by TokenSpeed's activation quantizer."""
    return kernel_quantize_mxfp4(
        x.bfloat16().contiguous(), scale_layout="linear", solution="triton"
    )


def round_mxfp4(x: torch.Tensor) -> torch.Tensor:
    """``x [N, K]`` through TokenSpeed's MXFP4 activation quantizer and back."""
    return dequantize_mxfp4(*mxfp4(x))


def softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 20, x, torch.log1p(torch.exp(x)))


def _start(plan: Plan, region: str, copy: int) -> int:
    """Pair offset of row 0 of ``region``, copy ``copy`` of a peer region."""
    return plan.offset(region) + (copy * plan.peer_copy(region) if copy else 0)


def fill(
    scratch: torch.Tensor,
    plan: Plan,
    region: str,
    payload: torch.Tensor,
    tag: int,
    *,
    row: int = 0,
    copy: int = 0,
) -> None:
    """Publish ``payload`` (32-bit words) in row ``row`` of ``region`` with
    ``tag``, as the stage that writes the region would (``copy``: the launch
    parity's copy of a peer region)."""
    start = _start(plan, region, copy) + row * plan.row_pairs
    words = payload.reshape(-1).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scratch[start : start + words.numel()] = (tag << 32) | words


def payloads(
    scratch: torch.Tensor,
    plan: Plan,
    region: str,
    count: int,
    tag: int,
    row: int = 0,
    copy: int = 0,
) -> torch.Tensor:
    """The first ``count`` int32 payloads of row ``row`` of ``region`` (copy
    ``copy`` of a peer region), after checking that every one carries ``tag``."""
    start = _start(plan, region, copy) + row * plan.row_pairs
    pairs = scratch[start : start + count]
    assert torch.all((pairs >> 32) == tag), region
    return (pairs & 0xFFFFFFFF).to(torch.int32)


def fill_words(
    scratch: torch.Tensor,
    plan: Plan,
    region: str,
    payload: torch.Tensor,
    *,
    row: int = 0,
    copy: int = 0,
) -> None:
    """Store ``payload`` (32-bit words) as plain words in row ``row`` of
    ``region``, as a producer's ``store_words`` would (2 words a pair)."""
    start = 2 * (_start(plan, region, copy) + row * plan.row_pairs)
    words = payload.reshape(-1).view(torch.int32)
    scratch.view(torch.int32)[start : start + words.numel()] = words


def words(
    scratch: torch.Tensor,
    plan: Plan,
    region: str,
    count: int,
    *,
    row: int = 0,
    copy: int = 0,
) -> torch.Tensor:
    """The first ``count`` plain words of row ``row`` of ``region``."""
    start = 2 * (_start(plan, region, copy) + row * plan.row_pairs)
    return scratch.view(torch.int32)[start : start + count].clone()


# mailbox.ZS_ONES: the zero-sentinel word that carries all ones.
ZS_ONES = 0x003F003F


def zs_enc(values: torch.Tensor) -> torch.Tensor:
    """32-bit ``values`` as the zero-sentinel words a producer stores
    (``mailbox.zs_enc``): the complement, never 0 (all ones becomes
    ``ZS_ONES``)."""
    e = ~values.reshape(-1).view(torch.int32)
    return torch.where(e == 0, torch.full_like(e, ZS_ONES), e)


def fill_zs(
    scratch: torch.Tensor, plan: Plan, region: str, payload: torch.Tensor, at: int
) -> None:
    """Store ``payload`` (32-bit values) as zero-sentinel words at words
    ``at ..`` of fixed region ``region`` (the one copy of a fixed peer
    region), as a producer's ``store_zs`` (or ``store_zs_peer``) would."""
    start = 2 * plan.offset(region) + at
    e = zs_enc(payload).to(scratch.device)
    scratch.view(torch.int32)[start : start + e.numel()] = e


def zs_words(
    scratch: torch.Tensor, plan: Plan, region: str, count: int, at: int
) -> torch.Tensor:
    """The ``count`` words at words ``at ..`` of fixed region ``region`` as
    stored: 0 for a word not written since its re-arm, else the complement
    of its value (``mailbox.zs_dec`` reads it back)."""
    start = 2 * plan.offset(region) + at
    return scratch.view(torch.int32)[start : start + count].clone()


__all__ = [
    "ZS_ONES",
    "fill",
    "fill_words",
    "fill_zs",
    "words",
    "mxfp4",
    "payloads",
    "random_mxfp4",
    "round_mxfp4",
    "softplus",
    "zs_enc",
    "zs_words",
]
