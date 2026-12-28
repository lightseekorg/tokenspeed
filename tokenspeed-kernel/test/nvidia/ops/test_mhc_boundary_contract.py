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

"""CPU contract tests for the multi-wave FP8/staging mHC decode boundary."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.ops import residual as residual_pkg
from tokenspeed_kernel.ops.residual import (
    prepare_mhc_decode_weight,
    try_mhc_decode_boundary,
)
from tokenspeed_kernel.ops.residual._cute_dsl.mhc import (
    _validate_mega_moe_destinations,
)
from tokenspeed_kernel.registry import KernelRegistry


def _cpu_args(rows: int = 8, hidden: int = 5120) -> dict:
    """Build contiguous CPU tensors matching try_mhc_decode_boundary shapes."""
    return dict(
        x=torch.zeros((rows, hidden), dtype=torch.bfloat16),
        residual=torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        pre=torch.zeros((rows, 4), dtype=torch.float32),
        post=torch.zeros((rows, 4), dtype=torch.float32),
        comb=torch.zeros((rows, 4, 4), dtype=torch.float32),
        packed_weight=torch.zeros((16, 80, 3, 32, 4), dtype=torch.int32),
        scale=torch.ones((3,), dtype=torch.float32),
        base=torch.zeros((24,), dtype=torch.float32),
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_weight=torch.ones((hidden,), dtype=torch.bfloat16),
        norm_eps=1e-5,
    )


def _cpu_mega_moe_targets(
    rows: int = 8, hidden: int = 5120, block_m: int = 64, capacity: int = 256
) -> dict:
    """Build valid CPU MegaMoE destination views for contract validation."""
    return dict(
        y_fp8_out=torch.empty((rows, hidden), dtype=torch.float8_e4m3fn),
        y_routed_sf_out=torch.empty((rows, hidden // 128), dtype=torch.int32),
        y_shared_sf_out=torch.empty((hidden // 128, capacity), dtype=torch.int32).mT[
            :rows
        ],
        shared_sf_block_m=block_m,
    )


def test_try_mhc_decode_boundary_validates_modes_and_targets():
    """Verify invalid quantize_mode, store_y_bf16, and staging combinations."""
    args = _cpu_args()
    targets = _cpu_mega_moe_targets()

    with pytest.raises(ValueError, match="quantize_mode"):
        try_mhc_decode_boundary(**args, quantize_mode="invalid", store_y_bf16=True)
    with pytest.raises(ValueError, match="store_y_bf16=False"):
        try_mhc_decode_boundary(**args, quantize_mode="none", store_y_bf16=False)
    with pytest.raises(ValueError, match="staging destinations"):
        try_mhc_decode_boundary(**args, quantize_mode="mega_moe", store_y_bf16=True)
    with pytest.raises(ValueError, match="staging destinations"):
        try_mhc_decode_boundary(
            **args,
            quantize_mode="mega_moe",
            store_y_bf16=True,
            y_fp8_out=targets["y_fp8_out"],
        )
    with pytest.raises(ValueError, match="positive"):
        try_mhc_decode_boundary(
            **args,
            quantize_mode="mega_moe",
            store_y_bf16=True,
            **{**targets, "shared_sf_block_m": 0},
        )
    with pytest.raises(ValueError, match="quantize_mode='mega_moe'"):
        try_mhc_decode_boundary(
            **args, quantize_mode="packed", store_y_bf16=True, **targets
        )
    with pytest.raises(ValueError, match="quantize_mode='mega_moe'"):
        try_mhc_decode_boundary(
            **args,
            quantize_mode="none",
            store_y_bf16=True,
            shared_sf_block_m=64,
        )

    # Valid mode combinations decline cleanly on CPU / unwarmed devices.
    for mode, store_bf16, extra in (
        ("none", True, {}),
        ("packed", True, {}),
        ("packed", False, {}),
        ("mega_moe", True, targets),
    ):
        assert (
            try_mhc_decode_boundary(
                **args, quantize_mode=mode, store_y_bf16=store_bf16, **extra
            )
            is None
        )


def test_prepare_mhc_decode_weight_cpu_and_refresh_contract():
    """Verify CPU weight prep returns None and rejects in-place refresh."""
    weight = torch.zeros((24, 4 * 5120), dtype=torch.float32)
    assert prepare_mhc_decode_weight(weight, 20, out=None) is None
    out = torch.zeros((16, 80, 3, 32, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="captured layout"):
        prepare_mhc_decode_weight(weight, 20, out=out)


def test_validate_mega_moe_destinations_rejects_bad_layouts():
    """Verify MegaMoE destination validation rejects invalid layouts."""
    rows, hidden, block_m = 200, 5120, 64
    # ceil(200 / 64) * 128 = 4 * 128 = 512 required rows in y_shared_sf.
    good = _cpu_mega_moe_targets(rows, hidden, block_m, capacity=512)
    _validate_mega_moe_destinations(
        rows,
        hidden,
        torch.device("cpu"),
        good["y_fp8_out"],
        good["y_routed_sf_out"],
        good["y_shared_sf_out"],
        block_m,
    )

    too_small = _cpu_mega_moe_targets(rows, hidden, block_m, capacity=511)
    with pytest.raises(ValueError, match="MegaMoE FP8 destinations"):
        _validate_mega_moe_destinations(
            rows,
            hidden,
            torch.device("cpu"),
            too_small["y_fp8_out"],
            too_small["y_routed_sf_out"],
            too_small["y_shared_sf_out"],
            block_m,
        )

    row_major_shared = torch.empty((rows, hidden // 128), dtype=torch.int32)
    with pytest.raises(ValueError, match="MegaMoE FP8 destinations"):
        _validate_mega_moe_destinations(
            rows,
            hidden,
            torch.device("cpu"),
            good["y_fp8_out"],
            good["y_routed_sf_out"],
            row_major_shared,
            block_m,
        )


def test_branchless_ue8m0_quantization_matches_reference_exhaustively():
    """Verify branchless UE8M0 quantization across all finite BF16 values."""
    # Every finite non-negative BF16 value (0x0000..0x7F7F), reshaped into
    # 32-element groups to exercise quantize_fp8_ue8m0_groups directly.
    finite_u16 = torch.arange(0, 0x7F80, dtype=torch.int32).to(torch.uint16)
    bf16_vals = finite_u16.view(torch.bfloat16)
    groups = bf16_vals.reshape(-1, 32)
    ref_codes, ref_exp = quantize_fp8_ue8m0_groups(groups, 32, min_amax=1e-4)

    amax = groups.float().abs().amax(dim=-1).clamp_min(1.0e-4)
    raw = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    bits = raw.view(torch.int32)
    exp = (((bits + 0x007FFFFF) >> 23) & 0xFF).clamp(1, 254)
    inv_scale = ((254 - exp) << 23).view(torch.float32)
    codes = (
        (groups.float() * inv_scale[:, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )

    torch.testing.assert_close(exp, ref_exp.squeeze(-1), atol=0, rtol=0)
    torch.testing.assert_close(
        codes.view(torch.uint8), ref_codes.view(torch.uint8), atol=0, rtol=0
    )


def test_cute_dsl_mhc_kernels_are_registered_without_adding_new_modes():
    """Verify both BF16 and FP8 CuTe DSL decode kernels register on residual."""
    registry = KernelRegistry.get()
    bf16_names = {
        spec.name
        for spec in registry.list_kernels("residual", "mhc_shifted_post_pre_norm")
    }
    fp8_names = {
        spec.name
        for spec in registry.list_kernels(
            "residual", "mhc_shifted_post_pre_norm_quantize_fp8"
        )
    }
    assert "cute_dsl_mhc_shifted_post_pre_norm" in bf16_names
    assert "cute_dsl_mhc_shifted_post_pre_norm_quantize_fp8" in fp8_names
    assert "try_mhc_decode_boundary" in residual_pkg.__all__
    assert "prepare_mhc_decode_weight" in residual_pkg.__all__
