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

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

pytest.importorskip(
    "tokenspeed_kernel_amd.ops.gfx950.moe.fp16",
    reason="tokenspeed-kernel-amd is required for Gluon latent input tests",
)

from tokenspeed_kernel_amd._triton import triton  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16 import (  # noqa: E402
    latent_input_routed_mxfp4 as routed,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (  # noqa: E402
    _quantize_mxfp4_activation,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (  # noqa: E402
    empty_swizzled_cdna4_mxfp4_scale,
)

requires_cdna4 = pytest.mark.skipif(
    not is_cdna4(), reason="AMD CDNA4 is required to launch Gluon latent input kernels"
)

_ROUTER = 896
_ROUTED = 3584
_HIDDEN = 7168
_TOTAL = _ROUTER + _ROUTED + 2 * 768


def _latent_destinations(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.full((rows, _ROUTED // 2), 0x77, dtype=torch.uint8, device="cuda")
    scales = empty_swizzled_cdna4_mxfp4_scale(rows, _ROUTED // 32, device="cuda")
    return data, scales


def _valid_scale_rows(scales: torch.Tensor, rows: int) -> torch.Tensor:
    """The swizzled scale bytes of the first ``rows`` rows, as [rows, 112]."""
    k_blocks = scales.shape[0] // 256
    unswizzled = (
        scales.transpose(0, 1)
        .reshape(-1, k_blocks, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .reshape(-1, k_blocks * 8)
    )
    return unswizzled[:rows]


def test_split_count_fills_one_round_of_cus() -> None:
    # 1024 owned rows are 4 x 18 tiles: three parts keep 216 workgroups in one
    # round of 256 CUs; fewer rows split further, up to 28 two-unit parts.
    assert routed.routed_mxfp4_split_count(1024, 256) == 3
    assert routed.routed_mxfp4_split_count(384, 256) == 7
    assert routed.routed_mxfp4_split_count(128, 256) == 14
    assert routed.routed_mxfp4_split_count(1, 256) == 14
    assert routed.routed_mxfp4_split_count(2048, 256) == 1
    assert routed.routed_mxfp4_split_count(16, 1024) == 28


@requires_cdna4
@pytest.mark.parametrize("rows", [24, 128, 384, 1032])
def test_routed_projection_matches_fp32_and_quantizes_its_bf16_rows(rows: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows)
    hidden = torch.randn(
        rows, _HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    packed = (
        torch.randn(
            _TOTAL, _HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        * 0.02
    )
    data, scales = _latent_destinations(rows)
    logits = routed.launch_gluon_latent_input_routed_mxfp4_gfx950(
        hidden, packed, (data, scales)
    )
    reference = hidden.float() @ packed[: _ROUTER + _ROUTED].float().t()
    # FP32 sums of 7168 BF16 products in another order.
    torch.testing.assert_close(logits, reference[:, :_ROUTER], atol=1e-4, rtol=1e-5)
    # The latent is quantized from its BF16 rounding, which can differ from
    # the FP32 reference's only where the two sums straddle a BF16 boundary.
    latent = reference[:, _ROUTER:].to(torch.bfloat16)
    expected_data, expected_scales = _quantize_mxfp4_activation(latent)
    assert (data != expected_data).float().mean().item() < 1e-3
    assert (
        _valid_scale_rows(scales, rows) != _valid_scale_rows(expected_scales, rows)
    ).float().mean().item() < 1e-3


@requires_cdna4
def test_one_part_rows_take_the_unsplit_projection_bits() -> None:
    # Rows that fill the CUs with one K part each skip the FP32 parts: the
    # unsplit projection's logits and its BF16 latent, quantized, bit for bit.
    num_cus = torch.cuda.get_device_properties(0).multi_processor_count
    rows = 8 * routed._BLOCK_M
    while routed.routed_mxfp4_split_count(rows, num_cus) != 1:
        rows += routed._BLOCK_M
    rows += 8
    generator = torch.Generator(device="cuda").manual_seed(rows)
    hidden = torch.randn(
        rows, _HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    packed = (
        torch.randn(
            _TOTAL, _HIDDEN, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        * 0.02
    )
    data, scales = _latent_destinations(rows)
    logits = routed.launch_gluon_latent_input_routed_mxfp4_gfx950(
        hidden, packed, (data, scales)
    )
    expected_logits, latent = routed.launch_gluon_latent_input_largem_routed_gfx950(
        hidden, packed
    )
    expected_data, expected_scales = _quantize_mxfp4_activation(latent)
    assert torch.equal(logits, expected_logits)
    assert torch.equal(data, expected_data)
    assert torch.equal(
        _valid_scale_rows(scales, rows), _valid_scale_rows(expected_scales, rows)
    )


@requires_cdna4
@pytest.mark.parametrize(("rows", "splits"), [(40, 3), (300, 14), (1024, 1)])
def test_epilogue_sums_parts_in_order_and_quantizes_like_the_activation_quantizer(
    rows: int, splits: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows + splits)
    workspace = torch.randn(
        splits,
        rows,
        _ROUTER + _ROUTED,
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    router = torch.empty(rows, _ROUTER, dtype=torch.float32, device="cuda")
    data, scales = _latent_destinations(rows)
    routed.gluon_latent_input_routed_mxfp4_epilogue_gfx950[
        (triton.cdiv(rows, routed._EPILOGUE_BLOCK_M), (_ROUTER + _ROUTED) // 128)
    ](
        workspace,
        router,
        data,
        scales,
        rows,
        splits,
        workspace.stride(0),
        workspace.stride(1),
        router.stride(0),
        data.stride(0),
        scales.stride(0),
        scales.stride(1),
        ROUTER_N=_ROUTER,
        BLOCK_M=routed._EPILOGUE_BLOCK_M,
        BLOCK_N=routed._EPILOGUE_BLOCK_N,
        SCALE_N_BLOCK=32,
        SCALE_K_BLOCK=8,
        num_warps=routed._EPILOGUE_NUM_WARPS,
    )
    total = workspace[0].clone()
    for part in workspace[1:]:
        total += part
    assert torch.equal(router, total[:, :_ROUTER])
    expected_data, expected_scales = _quantize_mxfp4_activation(
        total[:, _ROUTER:].to(torch.bfloat16)
    )
    assert torch.equal(data, expected_data)
    assert torch.equal(
        _valid_scale_rows(scales, rows), _valid_scale_rows(expected_scales, rows)
    )


@requires_cdna4
def test_routed_projection_compiles_once_for_every_row_count() -> None:
    packed = torch.randn(_TOTAL, _HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.02

    def run(rows: int) -> None:
        hidden = torch.randn(rows, _HIDDEN, dtype=torch.bfloat16, device="cuda")
        routed.launch_gluon_latent_input_routed_mxfp4_gfx950(
            hidden, packed, _latent_destinations(rows)
        )

    run(256)
    with assert_no_triton_compile(
        routed.gluon_latent_input_routed_mxfp4_gfx950,
        routed.gluon_latent_input_routed_mxfp4_epilogue_gfx950,
    ):
        for rows in (8, 33, 128, 640, 1024, 1032):
            run(rows)
