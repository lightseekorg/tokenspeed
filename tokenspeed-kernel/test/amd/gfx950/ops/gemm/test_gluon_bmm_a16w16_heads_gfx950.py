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

"""Per-head BF16 GEMM: the MLA query absorption and value projection of a
prefill chunk, its rounding, its quantizing epilogue, and its bounds."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.communication.iris import (  # noqa: E402
    fp8_group_quantize_into,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.heads import (  # noqa: E402
    gluon_bmm_a16w16_heads_gfx950,
    launch_gluon_bmm_a16w16_heads_gfx950,
)

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
# GLM-5.3: the absorption (K 192 -> N 512, rows strided inside q_b's output)
# and the value projection (K 512 -> N 256).
ABSORB = (192, 512)
VALUE = (512, 256)


def _rows(m: int, heads: int, k: int, *, row_width: int, seed: int) -> torch.Tensor:
    """``[m, heads, k]`` BF16 rows inside wider per-head rows (q_b's layout)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    wide = torch.randn((m, heads, row_width), device="cuda", generator=g)
    return wide.to(BF16)[..., :k]


def _weight(heads: int, k: int, n: int, *, seed: int) -> torch.Tensor:
    """K-major ``[heads, k, n]``: the absorbed weights' gfx950 layout."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn((heads, n, k), device="cuda", generator=g) * 0.05
    return weight.to(BF16).transpose(1, 2)


def _reference(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.einsum("mhk,hkn->mhn", a.double(), w.double())


@pytest.mark.parametrize("heads", (8, 16))
@pytest.mark.parametrize("m", (1, 127, 128, 1025, 8195))
def test_absorption_rounds_once_to_bf16_and_fp8_converts_it(m, heads):
    k, n = ABSORB
    a = _rows(m, heads, k, row_width=256, seed=m + heads)
    w = _weight(heads, k, n, seed=1)
    bf16 = torch.empty((m, heads, n), device="cuda", dtype=BF16)
    # The FP8 destination is a query's leading channels (576-wide rows).
    query = torch.empty((m, heads, n + 64), device="cuda", dtype=FP8)
    launch_gluon_bmm_a16w16_heads_gfx950(
        a, w, bf16, scales=None, quant_group=0, mla_write=None
    )
    launch_gluon_bmm_a16w16_heads_gfx950(
        a, w, query[..., :n], scales=None, quant_group=0, mla_write=None
    )
    exact = _reference(a, w)
    # FP32 accumulation over K = 192, then one BF16 rounding.
    torch.testing.assert_close(bf16.double(), exact, rtol=2**-8, atol=2**-12)
    assert torch.equal(query[..., :n].view(torch.uint8), bf16.to(FP8).view(torch.uint8))


@pytest.mark.parametrize("m", (1, 300, 8192))
def test_quantizing_value_projection_is_the_token_group_quantizer(m):
    k, n = VALUE
    heads = 16
    a = _rows(m, heads, k, row_width=k, seed=m)
    w = _weight(heads, k, n, seed=2)
    bf16 = torch.empty((m, heads, n), device="cuda", dtype=BF16)
    launch_gluon_bmm_a16w16_heads_gfx950(
        a, w, bf16, scales=None, quant_group=0, mla_write=None
    )
    codes = torch.empty((m, heads, n), device="cuda", dtype=FP8)
    scales = torch.empty((m, heads * n // 128), device="cuda", dtype=torch.float32)
    launch_gluon_bmm_a16w16_heads_gfx950(
        a, w, codes, scales=scales, quant_group=128, mla_write=None
    )
    expected_codes = torch.empty((m, heads * n), device="cuda", dtype=FP8)
    expected_scales = torch.empty_like(scales)
    fp8_group_quantize_into(bf16.view(m, -1), expected_codes, expected_scales)
    assert torch.equal(
        codes.view(m, -1).view(torch.uint8), expected_codes.view(torch.uint8)
    )
    assert torch.equal(scales, expected_scales)


def test_a_row_does_not_depend_on_the_other_rows():
    k, n = ABSORB
    heads = 16
    a = _rows(4096, heads, k, row_width=256, seed=7)
    w = _weight(heads, k, n, seed=3)
    full = torch.empty((4096, heads, n), device="cuda", dtype=BF16)
    part = torch.empty((1100, heads, n), device="cuda", dtype=BF16)
    launch_gluon_bmm_a16w16_heads_gfx950(
        a, w, full, scales=None, quant_group=0, mla_write=None
    )
    launch_gluon_bmm_a16w16_heads_gfx950(
        a[1000:2100], w, part, scales=None, quant_group=0, mla_write=None
    )
    assert torch.equal(full[1000:2100], part)


def test_row_counts_reuse_the_binary():
    heads = 16
    for k, n in (ABSORB, VALUE):
        w = _weight(heads, k, n, seed=4)
        launch_gluon_bmm_a16w16_heads_gfx950(
            _rows(64, heads, k, row_width=k, seed=5),
            w,
            torch.empty((64, heads, n), device="cuda", dtype=FP8),
            scales=None,
            quant_group=0,
            mla_write=None,
        )
    with assert_no_triton_compile(gluon_bmm_a16w16_heads_gfx950):
        for m in (1, 2, 17, 128, 129, 1000, 4097, 8192, 8193):
            k, n = ABSORB
            launch_gluon_bmm_a16w16_heads_gfx950(
                _rows(m, heads, k, row_width=k, seed=m),
                _weight(heads, k, n, seed=4),
                torch.empty((m, heads, n), device="cuda", dtype=FP8),
                scales=None,
                quant_group=0,
                mla_write=None,
            )


def test_rows_past_two_to_the_31_elements_land_in_place():
    # Rows 8M elements apart: the fourth row tile starts past 2**31 elements
    # (6.4 GB in), while each tile stays inside the int32 byte offsets the
    # launcher bounds. Only the head columns the GEMM reads are written.
    k, n = ABSORB
    heads, m, stride = 2, 400, 8_000_000
    storage = torch.empty((m * stride,), device="cuda", dtype=BF16)
    a = storage.as_strided((m, heads, k), (stride, 256, 1))
    near = _rows(m, heads, k, row_width=256, seed=9)
    a.copy_(near)
    assert 384 * stride >= 2**31 and 129 * stride * 2 < 2**31
    w = _weight(heads, k, n, seed=6)
    far_out = torch.empty((m, heads, n), device="cuda", dtype=BF16)
    near_out = torch.empty_like(far_out)
    launch_gluon_bmm_a16w16_heads_gfx950(
        a, w, far_out, scales=None, quant_group=0, mla_write=None
    )
    launch_gluon_bmm_a16w16_heads_gfx950(
        near, w, near_out, scales=None, quant_group=0, mla_write=None
    )
    assert torch.equal(far_out, near_out)
    del storage


def test_contract_violations_raise():
    k, n = ABSORB
    a = _rows(8, 4, k, row_width=256, seed=0)
    w = _weight(4, k, n, seed=0)
    out = torch.empty((8, 4, n), device="cuda", dtype=BF16)
    with pytest.raises(ValueError, match="K-major"):
        launch_gluon_bmm_a16w16_heads_gfx950(
            a, w.contiguous(), out, scales=None, quant_group=0, mla_write=None
        )
    with pytest.raises(ValueError, match="aligned A"):
        launch_gluon_bmm_a16w16_heads_gfx950(
            _rows(8, 4, k, row_width=196, seed=0),
            w,
            out,
            scales=None,
            quant_group=0,
            mla_write=None,
        )
    with pytest.raises(ValueError, match="no config"):
        launch_gluon_bmm_a16w16_heads_gfx950(
            a[..., :128], w[:, :128], out, scales=None, quant_group=0, mla_write=None
        )
    with pytest.raises(ValueError, match="codes and scales"):
        launch_gluon_bmm_a16w16_heads_gfx950(
            a, w, out, scales=None, quant_group=128, mla_write=None
        )


@pytest.mark.parametrize(
    "value_dim,k_major",
    # GLM-5.3's K-major w_vc takes the per-head GEMM; other shapes and
    # layouts project then quantize.
    [(256, True), (256, False), (128, True)],
)
def test_quantized_value_projection_is_the_projection_quantized(value_dim, k_major):
    from tokenspeed_kernel.ops.attention.mla import (
        mla_project_value,
        mla_project_value_fp8,
    )

    rows, heads, latent = 1500, 16, 512
    attention = _rows(rows, heads, latent, row_width=latent, seed=11)
    weight = _weight(heads, latent, value_dim, seed=12)
    if not k_major:
        weight = weight.contiguous()
    width = heads * value_dim
    codes = torch.empty((rows, width), device="cuda", dtype=FP8)
    scales = torch.empty((rows, width // 128), device="cuda", dtype=torch.float32)
    mla_project_value_fp8(
        attention,
        weight,
        codes_out=codes,
        scales_out=scales,
        override=None,
        solution=None,
    )
    expected_codes = torch.empty_like(codes)
    expected_scales = torch.empty_like(scales)
    fp8_group_quantize_into(
        mla_project_value(attention, weight, gate=None),
        expected_codes,
        expected_scales,
    )
    if (value_dim, k_major) == (256, True):
        # The per-head GEMM sums K in order; the library GEMM may not, and a
        # one-step BF16 difference moves a code by at most one E4M3 step.
        assert torch.equal(scales, expected_scales) or torch.allclose(
            scales, expected_scales, rtol=2**-7, atol=0
        )
        torch.testing.assert_close(
            codes.float(), expected_codes.float(), rtol=2**-3, atol=2**-9
        )
    else:
        assert torch.equal(codes.view(torch.uint8), expected_codes.view(torch.uint8))
        assert torch.equal(scales, expected_scales)
