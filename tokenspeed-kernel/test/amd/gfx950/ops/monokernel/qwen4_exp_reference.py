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

"""Reference math of TokenSpeed's Qwen4-Exp attention prologue and QSA
indexer, and the geometries the monokernel tests run (Qwen3.8-Flash-Next and
Qwen4-35B-A3B), shared by the monokernel tests."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import (
    DeltaDims,
    QsaDims,
)


@dataclass(frozen=True)
class Geometry:
    """A checkpoint's Qwen4-Exp layer dimensions (``dims.DeltaDims`` and
    ``dims.QsaDims``)."""

    name: str
    hidden: int
    lowrank: int
    experts: int
    top_k: int
    inter: int
    key_heads: int  # Gated DeltaNet heads of 128
    value_heads: int
    heads: int  # attention heads of 256
    kv_heads: int
    # The longest context the QSA layer serves (``QsaDims.blocks_of``).
    max_positions: int = 262144

    @property
    def width(self) -> int:
        return 4 * self.hidden

    @property
    def qkv(self) -> int:
        """Gated DeltaNet conv channels."""
        return (2 * self.key_heads + self.value_heads) * 128

    @property
    def value(self) -> int:
        """Gated DeltaNet value width."""
        return self.value_heads * 128

    @property
    def qkv_n(self) -> int:
        """Attention ``qkv_proj`` rows."""
        return (2 * self.heads + 2 * self.kv_heads) * 256

    @property
    def group(self) -> int:
        return self.heads // self.kv_heads

    def _shared(self) -> dict:
        return {
            "hidden": self.hidden,
            "lowrank": self.lowrank,
            "experts": self.experts,
            "top_k": self.top_k,
            "inter": self.inter,
        }

    def delta_dims(self) -> DeltaDims:
        return DeltaDims(
            **self._shared(), key_heads=self.key_heads, value_heads=self.value_heads
        )

    def qsa_dims(self) -> QsaDims:
        return QsaDims(
            **self._shared(),
            heads=self.heads,
            kv_heads=self.kv_heads,
            max_blocks=QsaDims.blocks_of(self.max_positions),
        )


FLASH_NEXT = Geometry("flash-next", 2560, 320, 512, 10, 640, 16, 48, 24, 2)
QWEN4_35B = Geometry("qwen4-35b", 2048, 256, 256, 8, 512, 16, 32, 16, 2)
# The Qwen4-35B-A3B checkpoint's own context: 1048576 positions, whose index
# blocks take the three-level selection (Q4, Q4M, Q4F).
QWEN4_35B_1M = dataclasses.replace(
    QWEN4_35B, name="qwen4-35b-1m", max_positions=1048576
)
# Both geometries, as pytest parameters named after the checkpoint.
GEOMETRIES = [pytest.param(g, id=g.name) for g in (FLASH_NEXT, QWEN4_35B)]


def bf(x: torch.Tensor) -> torch.Tensor:
    """``x`` rounded to BF16, as FP32."""
    return x.bfloat16().float()


def cos_sin(max_pos: int) -> torch.Tensor:
    """TokenSpeed's rotary cache: FP32 ``[max_pos, 64]`` = ``[cos | sin]``,
    rotary dim 64 (partial factor 0.25 of 256), theta 1e7."""
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    freqs = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv_freq[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], -1).cuda()


def rotate(n: torch.Tensor, table: torch.Tensor, pos: int) -> torch.Tensor:
    """NeoX rotation of dims 0-63 at ``pos`` (pairs ``(i, i + 32)``)."""
    cos, sin = table[pos, :32], table[pos, 32:]
    n1, n2 = n[:32], n[32:64]
    return torch.cat([n1 * cos - n2 * sin, n2 * cos + n1 * sin, n[64:]])


def gemma(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The attention prologue's RMS norm: ``(1 + w)`` formed in FP32."""
    inv = torch.rsqrt(x.square().sum() / x.numel() + 1e-6)
    return (x * inv) * (w.float() + 1.0)


def index_norm(x: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    """The indexer's RMS norm: ``w1`` is the BF16 ``1 + w``."""
    s = x[:32].square().sum() + x[32:64].square().sum() + x[64:].square().sum()
    return (x * (1.0 / torch.sqrt(s / 128 + 1e-6))) * w1.float()


def fp8_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(E4M3 weight, FP32 row scales)`` of ``weight [N, K]`` quantized per
    row (``amax / 448``), as a per-channel FP8 checkpoint holds a projection."""
    w = weight.float()
    scale = (w.abs().amax(1) / 448.0).clamp(min=1e-12)
    return (w / scale[:, None]).to(torch.float8_e4m3fn).contiguous(), scale


def a16w8(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """TokenSpeed's FP8-weight decode GEMV, the regular path of a per-channel
    FP8 projection at decode rows: BF16 ``(x @ codes.T) * scale`` of BF16
    rows ``x [M, K]``."""
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (
        launch_gluon_gemv_a16w8_gfx950,
    )

    x = x.bfloat16().contiguous()
    out = torch.empty(x.shape[0], codes.shape[0], dtype=torch.bfloat16, device=x.device)
    launch_gluon_gemv_a16w8_gfx950(x, codes, scale, out)
    return out
