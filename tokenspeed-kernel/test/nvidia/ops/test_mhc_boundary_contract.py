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
from tokenspeed_kernel.ops.residual import (
    mhc_shifted_supports_elided_y_bf16,
    prepare_mhc_decode_weight,
    try_mhc_decode_boundary,
    try_mhc_decode_boundary_quantize_fp8,
    try_mhc_shifted_post_pre_norm_quantize_fp8,
)
from tokenspeed_kernel.ops.residual._cute_dsl.mhc import (
    _FORMAT,
    _validate_mega_moe_destinations,
)
from tokenspeed_kernel.selection import (
    NoKernelFoundError,
    kernel_override,
    select_kernel,
)
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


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
    """Verify original BF16 signature and FP8 quantize/staging validation."""
    args = _cpu_args()
    targets = _cpu_mega_moe_targets()

    # Original 13-argument BF16 signature declines cleanly on CPU / unwarmed.
    assert try_mhc_decode_boundary(**args) is None

    with pytest.raises(ValueError, match="quantize_mode"):
        try_mhc_decode_boundary_quantize_fp8(
            **args, quantize_mode="none", store_y_bf16=True
        )
    with pytest.raises(ValueError, match="quantize_mode"):
        try_mhc_decode_boundary_quantize_fp8(
            **args, quantize_mode="invalid", store_y_bf16=True
        )
    with pytest.raises(ValueError, match="staging destinations"):
        try_mhc_decode_boundary_quantize_fp8(
            **args, quantize_mode="mega_moe", store_y_bf16=True
        )
    with pytest.raises(ValueError, match="staging destinations"):
        try_mhc_decode_boundary_quantize_fp8(
            **args,
            quantize_mode="mega_moe",
            store_y_bf16=True,
            y_fp8_out=targets["y_fp8_out"],
        )
    with pytest.raises(ValueError, match="positive"):
        try_mhc_decode_boundary_quantize_fp8(
            **args,
            quantize_mode="mega_moe",
            store_y_bf16=True,
            **{**targets, "shared_sf_block_m": 0},
        )
    with pytest.raises(ValueError, match="quantize_mode='mega_moe'"):
        try_mhc_decode_boundary_quantize_fp8(
            **args, quantize_mode="packed", store_y_bf16=True, **targets
        )

    # Valid FP8 combinations decline cleanly on CPU / unwarmed devices.
    for mode, store_bf16, extra in (
        ("packed", True, {}),
        ("packed", False, {}),
        ("mega_moe", True, targets),
    ):
        assert (
            try_mhc_decode_boundary_quantize_fp8(
                **args, quantize_mode=mode, store_y_bf16=store_bf16, **extra
            )
            is None
        )


def test_prepare_mhc_decode_weight_cpu_and_variant_contract():
    """Verify CPU weight prep, refresh errors, and variant validation."""
    weight = torch.zeros((24, 4 * 5120), dtype=torch.float32)
    assert prepare_mhc_decode_weight(weight, 20, out=None) is None
    assert (
        prepare_mhc_decode_weight(weight, 20, out=None, variants=(("none", True),))
        is None
    )
    out = torch.zeros((16, 80, 3, 32, 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="captured layout"):
        prepare_mhc_decode_weight(weight, 20, out=out)
    with pytest.raises(ValueError, match="at least one"):
        prepare_mhc_decode_weight(weight, 20, out=None, variants=())
    with pytest.raises(ValueError, match="warmup variant"):
        prepare_mhc_decode_weight(weight, 20, out=None, variants=(("none", False),))
    with pytest.raises(ValueError, match="warmup variant"):
        prepare_mhc_decode_weight(weight, 20, out=None, variants=(("bad", True),))


def test_validate_mega_moe_destinations_rejects_bad_layouts():
    """Verify MegaMoE destination validation rejects undersized views."""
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

    # Trailing slice has stride (1, 128) but only 8 rows remain in the last
    # column; UTCCP maps token 7 to row 28, which would write past storage.
    tail_buf = torch.empty((hidden // 128, 128), dtype=torch.int32)
    tail_targets = _cpu_mega_moe_targets(8, hidden, 64, capacity=128)
    with pytest.raises(ValueError, match="MegaMoE FP8 destinations"):
        _validate_mega_moe_destinations(
            8,
            hidden,
            torch.device("cpu"),
            tail_targets["y_fp8_out"],
            tail_targets["y_routed_sf_out"],
            tail_buf.mT[-8:],
            64,
        )

    # Shifting storage_offset by even one element leaves the final column short.
    shifted_buf = torch.empty((hidden // 128, 512), dtype=torch.int32)
    with pytest.raises(ValueError, match="MegaMoE FP8 destinations"):
        _validate_mega_moe_destinations(
            rows,
            hidden,
            torch.device("cpu"),
            good["y_fp8_out"],
            good["y_routed_sf_out"],
            shifted_buf.mT[1 : rows + 1],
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


def test_shifted_mhc_overrides_reject_incompatible_weight_contracts():
    """Verify overrides cannot cross packed and canonical mHC contracts."""
    canonical_sig = format_signature(residual=dense_tensor_format(torch.bfloat16))
    for mode in (
        "mhc_shifted_post_pre_norm",
        "mhc_shifted_post_pre_norm_quantize_fp8",
    ):
        with kernel_override("residual", mode, "deep_gemm"):
            with pytest.raises(NoKernelFoundError):
                select_kernel(
                    "residual",
                    mode,
                    _FORMAT,
                    features=frozenset({"packed_decode_boundary"}),
                )
        with kernel_override("residual", mode, "cute_dsl"):
            with pytest.raises(NoKernelFoundError):
                select_kernel(
                    "residual",
                    mode,
                    canonical_sig,
                    features=frozenset({"canonical_mhc_boundary"}),
                )


def test_shifted_mhc_optional_y_bf16_contract_declines_prepared_weights():
    """Verify prepared weights and missing optional_y_bf16 kernels decline."""
    rows, hidden = 4, 1024
    prepared_weight = torch.zeros((2, 24, 4 * hidden), dtype=torch.bfloat16)
    residual = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16)
    fp32_weight = torch.zeros((24, 4 * hidden), dtype=torch.float32)
    assert not mhc_shifted_supports_elided_y_bf16(residual, prepared_weight)
    # Non-BF16 residuals have no optional_y_bf16 kernel and must return False
    # cleanly via NoKernelFoundError rather than raising.
    fp16_residual = torch.zeros((rows, 4, hidden), dtype=torch.float16)
    assert not mhc_shifted_supports_elided_y_bf16(fp16_residual, fp32_weight)
    result = try_mhc_shifted_post_pre_norm_quantize_fp8(
        torch.zeros((rows, hidden), dtype=torch.bfloat16),
        residual,
        torch.ones((rows, 4), dtype=torch.float32),
        torch.ones((rows, 4), dtype=torch.float32),
        torch.ones((rows, 4, 4), dtype=torch.float32),
        prepared_weight,
        torch.ones((3,), dtype=torch.float32),
        torch.zeros((24,), dtype=torch.float32),
        1e-20,
        1e-6,
        20,
        torch.ones((hidden,), dtype=torch.bfloat16),
        1e-5,
        store_y_bf16=False,
    )
    assert result is None
