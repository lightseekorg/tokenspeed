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

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from utils import assert_no_triton_compile, is_cdna4, recorded_triton_launches

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for Gluon MXFP4 direct decode tests",
        allow_module_level=True,
    )


from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_warmup  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage1 import (  # noqa: E402
    _stage1_mxfp4_direct_mfma_gluon,
    gluon_mxfp4_moe_route_groups_gfx950,
    gluon_mxfp4_moe_stage1_route_tiles_gfx950,
    invoke_stage1_mxfp4_mfma_decode_gluon,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_stage2 import (  # noqa: E402
    _stage2_mxfp4_direct_mfma_gluon,
    gluon_mxfp4_moe_stage2_route_tiles_gfx950,
    invoke_stage2_mxfp4_mfma_decode_gluon,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (  # noqa: E402
    _extract_gluon_raw_s,
    _extract_gluon_raw_w,
    _quantize_mxfp4_activation,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.moe import (  # noqa: E402
    _launch_mxfp4_route_tiles,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.tuning import (  # noqa: E402
    _ROUTE_TILE_CONFIGS,
    _RouteTileConfig,
    _select_route_tile_config,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (  # noqa: E402
    _max_padded_route_capacity,
    _moe_sorting_stage1_kernel,
    _moe_sorting_stage2_kernel,
    _moe_sorting_stage3_kernel,
    _moe_sorting_stage4_kernel,
    gluon_moe_sorting,
    gluon_mxfp4_moe_sort_histogram_prefix_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (  # noqa: E402
    gluon_mxfp4_moe_stage1_e2m1_wide_gfx950,
    gluon_mxfp4_moe_stage1_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (  # noqa: E402
    gluon_mxfp4_moe_stage2_1x2_kernel,
    gluon_mxfp4_moe_stage2_e2m1_wide_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (  # noqa: E402
    _local_route_map_kernel,
    gluon_local_route_map,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale import (  # noqa: E402
    _gather_package_cdna4_scale_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (  # noqa: E402
    empty_swizzled_cdna4_mxfp4_scale,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (  # noqa: E402
    preprocess_gluon_mxfp4_gfx950_moe_weights,
)

NUM_EXPERTS = 4
HIDDEN = 512
INTERMEDIATE = 256
TOPK = 2
# Inputs dequantize exactly; leave only a small margin above BF16's worst-case
# relative rounding error (2**-8) when comparing against the FP32 reference.
_BF16_ATOL = 4e-3
_BF16_RTOL = 4e-3
# ``_E2M1_VALUES`` without the +-6 endpoint, which every group carries anyway.
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def _exact_mxfp4_activation(
    rows: int, cols: int, generator: torch.Generator
) -> torch.Tensor:
    """Build a bf16 tensor that MXFP4-quantizes losslessly at unit scale.

    Every 32-element group is drawn from the E2M1 grid and pinned to an
    amax of 6.0, so the quantizer must select ``2**0`` and the payload
    round-trips exactly.  That keeps activation quantization out of the
    tolerance budget for the reference comparison below.
    """
    grid = torch.tensor(_E2M1_GRID, device="cuda")
    codes = torch.randint(
        0, len(_E2M1_GRID), (rows, cols), device="cuda", generator=generator
    )
    signs = (
        torch.randint(0, 2, (rows, cols), device="cuda", generator=generator) * 2 - 1
    )
    values = grid[codes] * signs
    values = values.view(rows, -1, 32)
    values[:, :, 0] = 6.0
    return values.view(rows, cols).to(torch.bfloat16)


def _assert_lossless(reference: torch.Tensor, packed: torch.Tensor) -> None:
    """Fail loudly if the quantizer did not pick the assumed unit scale."""
    unit_scale = torch.full(
        (packed.shape[0], packed.shape[1] * 2 // 32),
        127,
        dtype=torch.uint8,
        device=packed.device,
    )
    torch.testing.assert_close(
        dequantize_mxfp4(packed, unit_scale).to(torch.bfloat16),
        reference,
        atol=0,
        rtol=0,
    )


def _make_runtime_weights(
    generator: torch.Generator,
    *,
    num_experts: int = NUM_EXPERTS,
    hidden_size: int = HIDDEN,
    intermediate_size: int = INTERMEDIATE,
    scale: int = 127,
) -> tuple[torch.Tensor, ...]:
    """Random MXFP4 experts, both raw (for the reference) and gdot128-shuffled."""

    def payload(*shape: int) -> torch.Tensor:
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device="cuda", generator=generator
        )

    def unit_scales(*shape: int) -> torch.Tensor:
        return torch.full(shape, scale, dtype=torch.uint8, device="cuda")

    module = torch.nn.Module()
    module.w13_input_layout = "interleaved"
    module.quant_config = SimpleNamespace(use_dynamic_mxfp4_activations=True)
    raw_w13 = payload(num_experts, 2 * intermediate_size, hidden_size // 2)
    raw_w2 = payload(num_experts, hidden_size, intermediate_size // 2)
    raw_w13_scale = unit_scales(num_experts, 2 * intermediate_size, hidden_size // 32)
    raw_w2_scale = unit_scales(num_experts, hidden_size, intermediate_size // 32)
    module.w13_weight = torch.nn.Parameter(raw_w13.clone(), requires_grad=False)
    module.w13_weight_scale = torch.nn.Parameter(
        raw_w13_scale.clone(), requires_grad=False
    )
    module.w2_weight = torch.nn.Parameter(raw_w2.clone(), requires_grad=False)
    module.w2_weight_scale = torch.nn.Parameter(
        raw_w2_scale.clone(), requires_grad=False
    )
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module)

    return (
        raw_w13,
        raw_w13_scale,
        raw_w2,
        raw_w2_scale,
        _extract_gluon_raw_w(module.w13_weight_triton_tensor),
        _extract_gluon_raw_s(module.w13_precision_config.b_mx_scale),
        _extract_gluon_raw_w(module.w2_weight_triton_tensor),
        _extract_gluon_raw_s(module.w2_precision_config.b_mx_scale),
    )


def _round_robin_topk(num_tokens: int) -> torch.Tensor:
    ids = (
        torch.arange(num_tokens, device="cuda")[:, None]
        + torch.arange(TOPK, device="cuda")
    ) % NUM_EXPERTS
    return ids.to(torch.int32)


def _logical_cdna4_scales(
    scales: torch.Tensor,
    rows: int,
    cols: int,
) -> torch.Tensor:
    """Read only the logical rows from a padded CDNA4 scale allocation."""
    logical_m = torch.arange(rows, device=scales.device)[:, None]
    logical_k = torch.arange(cols, device=scales.device)[None, :]
    m_in_block = logical_m % 32
    m_hi = m_in_block // 16
    m_lo = m_in_block % 16
    k_block = logical_k // 8
    k_hi = (logical_k % 8) // 4
    k_lo = logical_k % 4
    swizzled_k = (((k_block * 4 + k_lo) * 16 + m_lo) * 2 + k_hi) * 2 + m_hi
    offsets = swizzled_k * scales.stride(0) + (logical_m // 32) * scales.stride(1)
    # Logical flattening interleaves the separate 32-row storage blocks.
    physical = scales.as_strided((scales.numel(),), (1,))
    return physical[offsets]


@pytest.mark.parametrize("num_tokens", [1, 2])
@pytest.mark.parametrize("block_n", [16, 32])
def test_direct_mfma_decode_stage1_matches_reference(
    num_tokens: int, block_n: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260809 + num_tokens)
    raw_w13, raw_w13_scale, _, _, w13, w13_scale, _, _ = _make_runtime_weights(
        generator
    )

    hidden = _exact_mxfp4_activation(num_tokens, HIDDEN, generator)
    topk_ids = _round_robin_topk(num_tokens)
    hidden_mxfp4, hidden_scale = _quantize_mxfp4_activation(hidden)
    _assert_lossless(hidden, hidden_mxfp4)

    actual = torch.empty(
        (num_tokens * TOPK, INTERMEDIATE), dtype=torch.bfloat16, device="cuda"
    )
    invoke_stage1_mxfp4_mfma_decode_gluon(
        hidden_mxfp4,
        hidden_scale,
        w13,
        w13_scale,
        topk_ids,
        actual,
        TOPK,
        0,
        None,
        prefetch_tiles=0,
        BLOCK_N=block_n,
    )
    torch.cuda.synchronize()

    alpha, limit, beta = 1.702, 7.0, 1.0
    expected = torch.empty_like(actual, dtype=torch.float32)
    for token in range(num_tokens):
        for slot in range(TOPK):
            expert = int(topk_ids[token, slot])
            w = dequantize_mxfp4(raw_w13[expert], raw_w13_scale[expert])
            acc = hidden[token].float() @ w.t()
            gate = acc[0::2].clamp(max=limit)
            linear = acc[1::2].clamp(-limit, limit)
            silu = gate / (1.0 + torch.exp(-alpha * gate))
            expected[token * TOPK + slot] = silu * (linear + beta)

    torch.testing.assert_close(
        actual.float(), expected, atol=_BF16_ATOL, rtol=_BF16_RTOL
    )


@pytest.mark.parametrize("num_tokens", [1, 8])
@pytest.mark.parametrize("prefetch_tiles", [1, 2, 8])
def test_direct_stage1_prefetch_is_bitwise(
    num_tokens: int, prefetch_tiles: int
) -> None:
    """Keeping K tiles in flight reorders loads, never the MFMAs."""
    generator = torch.Generator(device="cuda").manual_seed(20261102 + num_tokens)
    _, _, _, _, w13, w13_scale, _, _ = _make_runtime_weights(generator)
    hidden = _exact_mxfp4_activation(num_tokens, HIDDEN, generator)
    topk_ids = _round_robin_topk(num_tokens)
    hidden_mxfp4, hidden_scale = _quantize_mxfp4_activation(hidden)

    def run(prefetch: int) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty(
            (num_tokens * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
        )
        out_scale = empty_swizzled_cdna4_mxfp4_scale(
            num_tokens * TOPK, INTERMEDIATE // 32, device=torch.device("cuda")
        )
        invoke_stage1_mxfp4_mfma_decode_gluon(
            hidden_mxfp4,
            hidden_scale,
            w13,
            w13_scale,
            topk_ids,
            out,
            TOPK,
            0,
            out_scale,
            prefetch_tiles=prefetch,
            BLOCK_N=64,
        )
        return out, _logical_cdna4_scales(
            out_scale, num_tokens * TOPK, INTERMEDIATE // 32
        )

    expected, expected_scale = run(0)
    actual, actual_scale = run(prefetch_tiles)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_scale, expected_scale)


@pytest.mark.parametrize("num_tokens", [1, 4, 16])
def test_direct_stage1_fused_quantization_matches_staged(num_tokens: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260916 + num_tokens)
    _, _, _, _, w13, w13_scale, _, _ = _make_runtime_weights(generator)
    hidden = _exact_mxfp4_activation(num_tokens, HIDDEN, generator)
    topk_ids = _round_robin_topk(num_tokens)
    hidden_mxfp4, hidden_scale = _quantize_mxfp4_activation(hidden)

    staged = torch.empty(
        (num_tokens * TOPK, INTERMEDIATE),
        dtype=torch.bfloat16,
        device="cuda",
    )
    invoke_stage1_mxfp4_mfma_decode_gluon(
        hidden_mxfp4,
        hidden_scale,
        w13,
        w13_scale,
        topk_ids,
        staged,
        TOPK,
        0,
        None,
        prefetch_tiles=0,
        BLOCK_N=64,
    )
    expected, expected_scale = _quantize_mxfp4_activation(staged)

    actual = torch.empty_like(expected)
    actual_scale = empty_swizzled_cdna4_mxfp4_scale(
        num_tokens * TOPK,
        INTERMEDIATE // 32,
        device=torch.device("cuda"),
    )
    invoke_stage1_mxfp4_mfma_decode_gluon(
        hidden_mxfp4,
        hidden_scale,
        w13,
        w13_scale,
        topk_ids,
        actual,
        TOPK,
        0,
        actual_scale,
        prefetch_tiles=0,
        BLOCK_N=64,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    logical_rows = num_tokens * TOPK
    logical_cols = INTERMEDIATE // 32
    torch.testing.assert_close(
        _logical_cdna4_scales(actual_scale, logical_rows, logical_cols),
        _logical_cdna4_scales(expected_scale, logical_rows, logical_cols),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("num_tokens", [1, 2])
@pytest.mark.parametrize("pipeline_k", [True, False])
def test_direct_mfma_decode_stage2_matches_reference(
    num_tokens: int, pipeline_k: bool
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260810 + num_tokens)
    _, _, raw_w2, raw_w2_scale, _, _, w2, w2_scale = _make_runtime_weights(generator)

    inter = _exact_mxfp4_activation(num_tokens * TOPK, INTERMEDIATE, generator)
    topk_ids = _round_robin_topk(num_tokens)
    topk_weights = torch.rand(
        (num_tokens, TOPK), dtype=torch.float32, device="cuda", generator=generator
    )
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)
    inter_mxfp4, inter_scale = _quantize_mxfp4_activation(inter)
    _assert_lossless(inter, inter_mxfp4)

    actual = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device="cuda")
    invoke_stage2_mxfp4_mfma_decode_gluon(
        inter_mxfp4,
        inter_scale,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        actual,
        TOPK,
        0,
        True,
        None,
        BLOCK_N=16,
        PIPELINE_K=pipeline_k,
    )
    torch.cuda.synchronize()

    # The kernel epilogue rounds each expert partial to bf16 and applies the
    # routed weight in bf16 before reducing top-k; mirror that ordering.
    expected = torch.zeros((num_tokens, HIDDEN), dtype=torch.float32, device="cuda")
    for token in range(num_tokens):
        for slot in range(TOPK):
            expert = int(topk_ids[token, slot])
            w = dequantize_mxfp4(raw_w2[expert], raw_w2_scale[expert])
            partial = (inter[token * TOPK + slot].float() @ w.t()).to(torch.bfloat16)
            gate = topk_weights[token, slot].to(torch.bfloat16)
            expected[token] += (partial * gate).float()

    torch.testing.assert_close(
        actual.float(), expected, atol=_BF16_ATOL, rtol=_BF16_RTOL
    )


@pytest.mark.parametrize("num_tokens", [1, 16])
@pytest.mark.parametrize(
    ("block_n", "pipeline_k"),
    [(16, True), (32, False), (32, True), (64, True)],
)
def test_direct_mfma_decode_deferred_ep_routes(
    num_tokens: int,
    block_n: int,
    pipeline_k: bool,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260915 + num_tokens)
    _, _, _, _, w13, w13_scale, w2, w2_scale = _make_runtime_weights(generator)
    hidden = _exact_mxfp4_activation(num_tokens, HIDDEN, generator)
    hidden_mxfp4, hidden_scale = _quantize_mxfp4_activation(hidden)
    expert_start = NUM_EXPERTS
    local_ids = expert_start + torch.arange(num_tokens, device="cuda") % NUM_EXPERTS
    remote_ids = torch.arange(num_tokens, device="cuda") % NUM_EXPERTS
    topk_ids = torch.stack((local_ids, remote_ids), dim=1).to(torch.int32)
    topk_weights = torch.rand(
        (num_tokens, TOPK),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )

    intermediate = torch.zeros(
        (num_tokens * TOPK, INTERMEDIATE),
        dtype=torch.bfloat16,
        device="cuda",
    )
    invoke_stage1_mxfp4_mfma_decode_gluon(
        hidden_mxfp4,
        hidden_scale,
        w13,
        w13_scale,
        topk_ids,
        intermediate,
        TOPK,
        expert_start,
        None,
        prefetch_tiles=0,
        BLOCK_N=32,
    )
    inter_mxfp4, inter_scale = _quantize_mxfp4_activation(intermediate)
    route_output = torch.zeros(
        (num_tokens * TOPK, HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
    )
    expanded_idx = torch.empty((num_tokens * TOPK,), dtype=torch.int32, device="cuda")
    invoke_stage2_mxfp4_mfma_decode_gluon(
        inter_mxfp4,
        inter_scale,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        route_output,
        TOPK,
        expert_start,
        False,
        expanded_idx,
        BLOCK_N=block_n,
        PIPELINE_K=pipeline_k,
    )
    finalized = torch.empty(
        (num_tokens, HIDDEN),
        dtype=torch.bfloat16,
        device="cuda",
    )
    invoke_stage2_mxfp4_mfma_decode_gluon(
        inter_mxfp4,
        inter_scale,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        finalized,
        TOPK,
        expert_start,
        True,
        None,
        BLOCK_N=block_n,
        PIPELINE_K=pipeline_k,
    )
    torch.cuda.synchronize()

    route_output = route_output.view(num_tokens, TOPK, HIDDEN)
    torch.testing.assert_close(
        route_output[:, 1],
        torch.zeros_like(route_output[:, 1]),
        atol=0,
        rtol=0,
    )
    expected_map = torch.stack(
        (
            torch.arange(num_tokens, device="cuda", dtype=torch.int32) * TOPK,
            torch.full((num_tokens,), -1, device="cuda", dtype=torch.int32),
        ),
        dim=1,
    ).flatten()
    torch.testing.assert_close(expanded_idx, expected_map, atol=0, rtol=0)
    weighted = (
        (route_output.to(torch.bfloat16) * topk_weights.to(torch.bfloat16)[:, :, None])
        .float()
        .sum(dim=1)
    )
    torch.testing.assert_close(
        finalized.float(), weighted, atol=_BF16_ATOL, rtol=_BF16_RTOL
    )


def test_route_tiled_gemms_preserve_route_slots() -> None:
    # Past 16 rows an expert's routes span several 16-route groups: 19 rows
    # route every token to the same local experts, so each expert's routes
    # split into a full group and a short one.
    rows = 19
    generator = torch.Generator(device="cuda").manual_seed(41)
    _, _, _, _, w13, s13, w2, s2 = _make_runtime_weights(generator, scale=120)
    packed, scales = _quantize_mxfp4_activation(
        _exact_mxfp4_activation(rows, HIDDEN, generator)
    )
    expert_start = NUM_EXPERTS
    ids = (
        torch.arange(
            expert_start, expert_start + TOPK, device="cuda", dtype=torch.int32
        )
        .expand(rows, TOPK)
        .clone()
    )
    ids[-1, -1] += NUM_EXPERTS
    weights = torch.full((rows, TOPK), 1 / TOPK, device="cuda")
    intermediate = torch.empty(
        (rows * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
    )
    reference_intermediate = torch.empty_like(intermediate)
    intermediate_scales = empty_swizzled_cdna4_mxfp4_scale(
        rows * TOPK, INTERMEDIATE // 32, device="cuda"
    )
    reference_scales = torch.empty_like(intermediate_scales)
    output = torch.empty((rows * TOPK, HIDDEN), dtype=torch.bfloat16, device="cuda")
    reference = torch.empty_like(output)
    mapping = torch.empty(rows * TOPK, dtype=torch.int32, device="cuda")
    reference_mapping = torch.empty_like(mapping)
    max_rows = 32
    descriptors = torch.empty(
        (NUM_EXPERTS * (max_rows // 16), 3), dtype=torch.int32, device="cuda"
    )
    sorted_routes = torch.empty(
        descriptors.shape[0] * 16, dtype=torch.int32, device="cuda"
    )
    group_count = torch.empty(1, dtype=torch.int32, device="cuda")

    invoke_stage1_mxfp4_mfma_decode_gluon(
        packed,
        scales,
        w13,
        s13,
        ids,
        reference_intermediate,
        TOPK,
        expert_start,
        reference_scales,
        prefetch_tiles=0,
        BLOCK_N=64,
        swiglu_alpha=1.0,
        swiglu_limit=0.0,
        swiglu_beta=0.0,
    )
    invoke_stage2_mxfp4_mfma_decode_gluon(
        reference_intermediate,
        reference_scales,
        w2,
        s2,
        ids,
        weights,
        reference,
        TOPK,
        expert_start,
        False,
        reference_mapping,
        BLOCK_N=16,
        BLOCK_K=128,
        PIPELINE_K=False,
    )
    gluon_mxfp4_moe_stage1_route_tiles_gfx950[(64,)](
        packed,
        scales,
        w13,
        s13,
        ids,
        mapping,
        group_count,
        sorted_routes,
        descriptors,
        intermediate,
        intermediate_scales,
        rows,
        HIDDEN=HIDDEN,
        INTERMEDIATE=INTERMEDIATE,
        TOPK=TOPK,
        X_ROW=packed.stride(0),
        XS0=scales.stride(0),
        XS1=scales.stride(1),
        WE=w13.stride(0),
        SE=s13.stride(0),
        SS0=s13.stride(1),
        SS1=s13.stride(2),
        OS0=intermediate_scales.stride(0),
        OS1=intermediate_scales.stride(1),
        BLOCK_N=64,
        BLOCK_K=128,
        BLOCK_M=16,
        PREFETCH_TILES=0,
        CACHE_REPEATED=False,
        EXPERT_START=expert_start,
        NUM_EXPERTS=NUM_EXPERTS,
        MAX_ROWS=max_rows,
        PREGROUPED=False,
        PAIR_SCALES=False,
        PACK_MEMBERS=False,
        SINGLE_JOB=False,
        num_warps=4,
    )
    gluon_mxfp4_moe_stage2_route_tiles_gfx950[(64,)](
        intermediate,
        intermediate_scales,
        w2,
        s2,
        sorted_routes,
        descriptors,
        group_count,
        descriptors.shape[0],
        output,
        INTERMEDIATE=INTERMEDIATE,
        OUTPUT=HIDDEN,
        XS0=intermediate_scales.stride(0),
        XS1=intermediate_scales.stride(1),
        WE=w2.stride(0),
        SE=s2.stride(0),
        SS0=s2.stride(1),
        SS1=s2.stride(2),
        BLOCK_N=16,
        BLOCK_K=128,
        BLOCK_M=16,
        PREFETCH_TILES=1,
        PERSISTENT_PROGRAMS=64,
        SINGLE_ROUND_JOBS=0,
        PAIR_SCALES=False,
        num_warps=1,
    )
    owned = (ids.flatten() >= expert_start) & (
        ids.flatten() < expert_start + NUM_EXPERTS
    )
    expected_mapping = torch.where(
        owned, torch.arange(rows * TOPK, device="cuda", dtype=torch.int32), -1
    )
    torch.testing.assert_close(mapping, expected_mapping, atol=0, rtol=0)
    # TOPK - 1 experts hold 19 routes and one holds 18: two groups each.
    assert group_count.item() == 2 * TOPK
    torch.testing.assert_close(
        intermediate[owned], reference_intermediate[owned], atol=0, rtol=0
    )
    torch.testing.assert_close(
        _logical_cdna4_scales(intermediate_scales, rows * TOPK, INTERMEDIATE // 32)[
            owned
        ],
        _logical_cdna4_scales(reference_scales, rows * TOPK, INTERMEDIATE // 32)[owned],
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        output[owned].view(torch.int16),
        reference[owned].view(torch.int16),
        atol=0,
        rtol=0,
    )


# Each table schedule at both ends of its row range; the upper end fills an
# expert's route list when it equals the capacity.
_ROUTE_TILE_CASES = sorted(
    {
        (rows, config)
        for entries in _ROUTE_TILE_CONFIGS.values()
        for min_rows, max_rows, config in entries
        for rows in (min_rows, max_rows)
    }
)


@pytest.mark.parametrize(("rows", "config"), _ROUTE_TILE_CASES)
def test_route_tile_schedules_match_direct_reference(
    rows: int, config: _RouteTileConfig
) -> None:
    """Every route-tile schedule keeps every route, up to a full expert list."""
    _check_route_tiles_match_direct_reference(rows, config, 2048, 0)


def _ep4_wide_cases() -> list[tuple[int, _RouteTileConfig]]:
    """The EP4 entries whose tiles hold 32 routes, at sampled row counts.

    The samples are every eighth row count of each entry plus its upper end.
    """
    cases = []
    for min_rows, max_rows, config in _ROUTE_TILE_CONFIGS[(4096, 4096, 64, 256, 8)]:
        if config.block_m != 32:
            continue
        for rows in [*range(min_rows, max_rows, 8), max_rows]:
            cases.append((rows, config))
    return cases


_EP4_WIDE_CASES = _ep4_wide_cases()


@pytest.mark.parametrize(("rows", "config"), _EP4_WIDE_CASES)
def test_wide_route_tiles_match_direct_reference_at_sampled_row_counts(
    rows: int, config: _RouteTileConfig
) -> None:
    """32-route tiles keep every route's bits at sampled row counts.

    The samples are every eighth row count of each entry plus its upper end.
    Every local expert holds all rows' routes, so each spans several tiles.
    """
    _check_route_tiles_match_direct_reference(rows, config, 2048, 0)


@pytest.mark.parametrize(
    ("rows", "config"),
    [case for case in _EP4_WIDE_CASES if case[0] in (56, 97, 128, 137, 193, 256)],
)
def test_route_tile_size_does_not_change_bits(
    rows: int, config: _RouteTileConfig
) -> None:
    """32-route and 16-route tiles of one schedule give the same bits.

    Under random routing, the route map and every route this rank owns match.
    """
    generator = torch.Generator(device="cuda").manual_seed(rows + 1)
    _, _, _, _, w13, s13, w2, s2 = _make_runtime_weights(generator, scale=120)
    packed, scales = _quantize_mxfp4_activation(
        _exact_mxfp4_activation(rows, HIDDEN, generator)
    )
    ids = _random_route_ids(rows, generator)

    def launch(config: _RouteTileConfig) -> tuple[torch.Tensor, torch.Tensor]:
        output = torch.full(
            (rows * TOPK, HIDDEN), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        actual, _, mapping = _launch_mxfp4_route_tiles(
            packed,
            scales,
            w13,
            s13,
            w2,
            s2,
            ids,
            torch.empty(
                (rows * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
            ),
            empty_swizzled_cdna4_mxfp4_scale(
                rows * TOPK, INTERMEDIATE // 32, device="cuda"
            ),
            output,
            expert_start=NUM_EXPERTS,
            top_k=TOPK,
            config=config,
            stage2_programs=2048,
            stage2_single_round_jobs=0,
        )
        return actual, mapping

    wide, wide_mapping = launch(config)
    narrow, narrow_mapping = launch(
        config._replace(block_m=16, single_job=False, cache_repeated=False)
    )
    torch.testing.assert_close(wide_mapping, narrow_mapping, atol=0, rtol=0)
    owned = wide_mapping >= 0
    assert owned.any()
    torch.testing.assert_close(
        wide[owned].view(torch.int16), narrow[owned].view(torch.int16), atol=0, rtol=0
    )


def test_route_tile_row_counts_share_their_entry_compile() -> None:
    """Every EP4 route-tile row count compiles nothing beyond its entry's.

    The row count is a runtime argument; only the entry's schedule (tile
    widths, prefetch depth, waves, route capacity and caching) is compile-time. Each
    entry's first row count warms its kernels, then every row count served by
    the 17-256 row entries launches without a new specialization.
    """
    entries = [
        (min_rows, max_rows, config)
        for min_rows, max_rows, config in _ROUTE_TILE_CONFIGS[(4096, 4096, 64, 256, 8)]
        if min_rows >= 17
    ]
    generator = torch.Generator(device="cuda").manual_seed(17)
    _, _, _, _, w13, s13, w2, s2 = _make_runtime_weights(generator, scale=120)

    def launch(rows: int, config: _RouteTileConfig) -> None:
        # Buffers sized per call, as the serving path allocates them.
        packed, scales = _quantize_mxfp4_activation(
            _exact_mxfp4_activation(rows, HIDDEN, generator)
        )
        _launch_mxfp4_route_tiles(
            packed,
            scales,
            w13,
            s13,
            w2,
            s2,
            _random_route_ids(rows, generator),
            torch.empty(
                (rows * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
            ),
            empty_swizzled_cdna4_mxfp4_scale(
                rows * TOPK, INTERMEDIATE // 32, device="cuda"
            ),
            None,
            expert_start=NUM_EXPERTS,
            top_k=TOPK,
            config=config,
            stage2_programs=2048,
            stage2_single_round_jobs=0,
        )

    for min_rows, _, config in entries:
        launch(min_rows, config)
    torch.cuda.synchronize()
    with assert_no_triton_compile(
        gluon_mxfp4_moe_route_groups_gfx950,
        gluon_mxfp4_moe_stage1_route_tiles_gfx950,
        gluon_mxfp4_moe_stage2_route_tiles_gfx950,
    ):
        for min_rows, entry_max_rows, config in entries:
            for rows in range(min_rows + 1, entry_max_rows + 1, 7):
                launch(rows, config)
            launch(entry_max_rows, config)
    torch.cuda.synchronize()


@pytest.mark.parametrize("bound_offset", [-1, 0])
def test_route_tile_stage2_programs_cover_every_job(bound_offset: int) -> None:
    """Stage 2 on 4 persistent programs covers every job: with its
    one-program-a-job bound one below the job count the 4 programs loop over
    all jobs; at the job count every job gets its own program."""
    rows = 65
    # The EP4 schedule that has a one-program-a-job bound at 65-128 rows.
    config = _select_route_tile_config(
        rows,
        hidden_dim=4096,
        inter_dim=4096,
        num_local_experts=64,
        num_experts=256,
        top_k=8,
    )
    # The test routes every token to TOPK experts; the last token's last route
    # belongs to another rank.
    groups = sum(
        (count + config.block_m - 1) // config.block_m
        for count in [rows] * (TOPK - 1) + [rows - 1]
    )
    jobs = groups * (HIDDEN // config.stage2.block_n)
    _check_route_tiles_match_direct_reference(rows, config, 4, jobs + bound_offset)


def _check_route_tiles_match_direct_reference(
    rows: int,
    config: _RouteTileConfig,
    stage2_programs: int,
    stage2_single_round_jobs: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(rows)
    _, _, _, _, w13, s13, w2, s2 = _make_runtime_weights(generator, scale=120)
    if config.stage1.pair_scales or config.stage2.pair_scales:
        # Distinguish the K steps that share a swizzled scale word.
        s13.random_(118, 123, generator=generator)
        s2.random_(118, 123, generator=generator)
        if rows == config.route_capacity:
            # A byte offset forces the unaligned load path on full lists.
            scale = s2 if config.stage2.pair_scales else s13
            storage = scale.new_empty(scale.numel() + 1)
            view = storage[1:].as_strided(scale.shape, scale.stride())
            if config.stage2.pair_scales:
                s2 = view.copy_(s2)
            else:
                s13 = view.copy_(s13)
    packed, scales = _quantize_mxfp4_activation(
        _exact_mxfp4_activation(rows, HIDDEN, generator)
    )
    expert_start = NUM_EXPERTS
    # Every token routes to the same local experts, so each of them holds
    # exactly ``rows`` routes: a full list when rows == capacity. The last
    # token's last route belongs to another rank.
    ids = (
        torch.arange(
            expert_start, expert_start + TOPK, device="cuda", dtype=torch.int32
        )
        .expand(rows, TOPK)
        .clone()
    )
    ids[-1, -1] += NUM_EXPERTS
    weights = torch.full((rows, TOPK), 1 / TOPK, device="cuda")
    reference_intermediate = torch.empty(
        (rows * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
    )
    reference_scales = empty_swizzled_cdna4_mxfp4_scale(
        rows * TOPK, INTERMEDIATE // 32, device="cuda"
    )
    reference = torch.empty((rows * TOPK, HIDDEN), dtype=torch.bfloat16, device="cuda")
    reference_mapping = torch.empty(rows * TOPK, dtype=torch.int32, device="cuda")
    invoke_stage1_mxfp4_mfma_decode_gluon(
        packed,
        scales,
        w13,
        s13,
        ids,
        reference_intermediate,
        TOPK,
        expert_start,
        reference_scales,
        prefetch_tiles=0,
        BLOCK_N=64,
        swiglu_alpha=1.0,
        swiglu_limit=0.0,
        swiglu_beta=0.0,
    )
    invoke_stage2_mxfp4_mfma_decode_gluon(
        reference_intermediate,
        reference_scales,
        w2,
        s2,
        ids,
        weights,
        reference,
        TOPK,
        expert_start,
        False,
        reference_mapping,
        BLOCK_N=16,
        BLOCK_K=128,
        PIPELINE_K=False,
    )
    intermediate = torch.empty_like(reference_intermediate)
    intermediate_scales = empty_swizzled_cdna4_mxfp4_scale(
        rows * TOPK, INTERMEDIATE // 32, device="cuda"
    )
    output = torch.full_like(reference, float("nan"))
    actual, bias, mapping = _launch_mxfp4_route_tiles(
        packed,
        scales,
        w13,
        s13,
        w2,
        s2,
        ids,
        intermediate,
        intermediate_scales,
        output,
        expert_start=expert_start,
        top_k=TOPK,
        config=config,
        stage2_programs=stage2_programs,
        stage2_single_round_jobs=stage2_single_round_jobs,
    )
    assert bias is None
    assert actual.data_ptr() == output.data_ptr()
    owned = (ids.flatten() >= expert_start) & (
        ids.flatten() < expert_start + NUM_EXPERTS
    )
    expected_mapping = torch.where(
        owned, torch.arange(rows * TOPK, device="cuda", dtype=torch.int32), -1
    )
    torch.testing.assert_close(mapping, expected_mapping, atol=0, rtol=0)
    torch.testing.assert_close(
        actual[owned].view(torch.int16),
        reference[owned].view(torch.int16),
        atol=0,
        rtol=0,
    )


def _direct_route_reference(packed, scales, w13, s13, w2, s2, ids, expert_start):
    """Per-route intermediates, their scales and outputs from direct decode."""
    rows = ids.shape[0]
    intermediate = torch.empty(
        (rows * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
    )
    intermediate_scales = empty_swizzled_cdna4_mxfp4_scale(
        rows * TOPK, INTERMEDIATE // 32, device="cuda"
    )
    output = torch.empty((rows * TOPK, HIDDEN), dtype=torch.bfloat16, device="cuda")
    invoke_stage1_mxfp4_mfma_decode_gluon(
        packed,
        scales,
        w13,
        s13,
        ids,
        intermediate,
        TOPK,
        expert_start,
        intermediate_scales,
        prefetch_tiles=0,
        BLOCK_N=64,
        swiglu_alpha=1.0,
        swiglu_limit=0.0,
        swiglu_beta=0.0,
    )
    invoke_stage2_mxfp4_mfma_decode_gluon(
        intermediate,
        intermediate_scales,
        w2,
        s2,
        ids,
        torch.full((rows, TOPK), 1 / TOPK, device="cuda"),
        output,
        TOPK,
        expert_start,
        False,
        torch.empty(rows * TOPK, dtype=torch.int32, device="cuda"),
        BLOCK_N=16,
        BLOCK_K=128,
        PIPELINE_K=False,
    )
    return intermediate, intermediate_scales, output


def _random_route_ids(rows: int, generator: torch.Generator) -> torch.Tensor:
    """Random distinct top-k experts per token across two ranks.

    The IDs cover this rank's and the next rank's experts, so tokens share
    some local experts and skip others.
    """
    return (
        torch.stack(
            [
                torch.randperm(2 * NUM_EXPERTS, device="cuda", generator=generator)[
                    :TOPK
                ]
                for _ in range(rows)
            ]
        ).to(torch.int32)
        + NUM_EXPERTS
    )


@pytest.mark.parametrize("rows", [4, 7, 16])
def test_id_grouped_route_tiles_match_direct_under_replay(rows: int) -> None:
    """ID-grouped route tiles match direct decode under graph replay.

    Every local route stays bitwise equal to direct decode, including tokens
    that skip an expert, and a captured graph regroups new IDs on replay.
    """
    config = next(
        config
        for entries in _ROUTE_TILE_CONFIGS.values()
        for min_rows, max_rows, config in entries
        if config.route_capacity == 16 and min_rows <= rows <= max_rows
    )
    generator = torch.Generator(device="cuda").manual_seed(100 + rows)
    _, _, _, _, w13, s13, w2, s2 = _make_runtime_weights(generator, scale=120)
    packed, scales = _quantize_mxfp4_activation(
        _exact_mxfp4_activation(rows, HIDDEN, generator)
    )
    expert_start = NUM_EXPERTS
    ids = _random_route_ids(rows, generator)
    intermediate = torch.empty(
        (rows * TOPK, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda"
    )
    intermediate_scales = empty_swizzled_cdna4_mxfp4_scale(
        rows * TOPK, INTERMEDIATE // 32, device="cuda"
    )
    output = torch.empty((rows * TOPK, HIDDEN), dtype=torch.bfloat16, device="cuda")

    def launch():
        return _launch_mxfp4_route_tiles(
            packed,
            scales,
            w13,
            s13,
            w2,
            s2,
            ids,
            intermediate,
            intermediate_scales,
            output,
            expert_start=expert_start,
            top_k=TOPK,
            config=config,
            stage2_programs=2048,
            stage2_single_round_jobs=0,
        )

    def check(mapping):
        reference = _direct_route_reference(
            packed, scales, w13, s13, w2, s2, ids, expert_start
        )
        owned = (ids.flatten() >= expert_start) & (
            ids.flatten() < expert_start + NUM_EXPERTS
        )
        assert bool(owned.any()) and not bool(owned.all())
        expected_mapping = torch.where(
            owned, torch.arange(rows * TOPK, device="cuda", dtype=torch.int32), -1
        )
        torch.testing.assert_close(mapping, expected_mapping, atol=0, rtol=0)
        torch.testing.assert_close(
            intermediate[owned], reference[0][owned], atol=0, rtol=0
        )
        torch.testing.assert_close(
            _logical_cdna4_scales(intermediate_scales, rows * TOPK, INTERMEDIATE // 32)[
                owned
            ],
            _logical_cdna4_scales(reference[1], rows * TOPK, INTERMEDIATE // 32)[owned],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            output[owned].view(torch.int16),
            reference[2][owned].view(torch.int16),
            atol=0,
            rtol=0,
        )

    _, _, mapping = launch()
    check(mapping)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, _, mapping = launch()
    ids.copy_(_random_route_ids(rows, generator))
    graph.replay()
    torch.cuda.synchronize()
    check(mapping)


def test_scatter_writes_original_route_slots() -> None:
    # Straddle both ownership boundaries in a full and a partial scatter tile.
    ids = torch.tensor(
        [63, 64, 127, 128, 65, 126, 255, 0], device="cuda", dtype=torch.int32
    ).repeat(33, 1)
    weights = torch.full(ids.shape, 0.125, device="cuda")
    mapping = torch.full((ids.numel(),), -2, device="cuda", dtype=torch.int32)

    def sort(route_rank):
        gluon_moe_sorting(
            ids,
            weights,
            num_experts=64,
            model_dim=4096,
            out_dtype=torch.bfloat16,
            block_size=64,
            use_minimum_route_chunks=False,
            runtime_rows=False,
            deterministic_order=False,
            single_chunk=True,
            expert_start=64,
            route_rank=route_rank,
            local_route_map=mapping,
        )

    sort(None)
    assert torch.equal(mapping, gluon_local_route_map(ids, 64, 64))
    with pytest.raises(ValueError, match="route_rank and local_route_map"):
        sort(torch.empty_like(mapping))


@pytest.mark.parametrize("ep_size", [1, 4, 8])
def test_package_muse_changed_graph_inputs(ep_size) -> None:

    local_experts = 256 // ep_size
    intermediate_size = 512 if ep_size == 1 else 4096
    expert_start = 0 if ep_size == 1 else local_experts
    generator = torch.Generator(device="cuda").manual_seed(20261003)
    runtime = _make_runtime_weights(
        generator,
        num_experts=local_experts,
        hidden_size=4096,
        intermediate_size=intermediate_size,
        scale=120,
    )
    w13, s13, w2, s2 = runtime[4:]
    if ep_size == 4:
        # Distinguish both N fragments and K steps in every gate/up scale word.
        s13.random_(118, 123, generator=generator)
    del runtime
    module = SimpleNamespace(
        hidden_size=4096,
        intermediate_size=4096,
        num_local_experts=local_experts,
        num_experts=256,
        top_k=8,
        ep_rank=0 if ep_size == 1 else 1,
        w13_weight_triton_tensor=w13,
        w2_weight_triton_tensor=w2,
        w13_precision_config=SimpleNamespace(b_mx_scale=s13),
        w2_precision_config=SimpleNamespace(b_mx_scale=s2, out_dtype=torch.bfloat16),
    )
    plan = moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        requires_deferred_finalize=True,
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=intermediate_size,
        hidden=4096,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        internal_activation_dtype="mxfp4",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="gluon",
    )

    def warmup(active_plan, max_tokens):
        previous_dtype = torch.get_default_dtype()
        try:
            # Weight loading invokes this lifecycle under the model's dtype.
            torch.set_default_dtype(torch.bfloat16)
            moe_warmup(active_plan, module, max_num_tokens=max_tokens)
        finally:
            torch.set_default_dtype(previous_dtype)

    generic = plan
    if ep_size == 4:
        from tokenspeed_kernel.ops.moe import gluon

        # Earlier tests can leave both route-count specializations cached.
        gluon._warmed_a4w4_ep_families.clear()
        _local_route_map_kernel.device_caches.clear()
        plan = dict(plan, routing_profile="muse_spark")
        packed_w2 = w2.gluon_package_prefill_weight
    warmup(plan, 48)
    kernels = (
        gluon_mxfp4_moe_stage1_route_tiles_gfx950,
        gluon_mxfp4_moe_stage2_route_tiles_gfx950,
        _stage1_mxfp4_direct_mfma_gluon,
        _stage2_mxfp4_direct_mfma_gluon,
        gluon_mxfp4_moe_sort_histogram_prefix_gfx950,
        _moe_sorting_stage1_kernel,
        _moe_sorting_stage2_kernel,
        _moe_sorting_stage3_kernel,
        _moe_sorting_stage4_kernel,
        gluon_mxfp4_moe_stage1_e2m1_wide_gfx950,
        gluon_mxfp4_moe_stage2_e2m1_wide_gfx950,
        gluon_mxfp4_moe_stage1_kernel,
        gluon_mxfp4_moe_stage2_1x2_kernel,
        _gather_package_cdna4_scale_kernel,
        _local_route_map_kernel,
    )
    # The actual startup lifecycle warms families; these held-out tails must
    # execute through public dispatch without compiling new variants.
    row_counts = (
        3,
        5,
        15,
        18,
        31,
        47,
        53,
        64,
        65,
        128,
        191,
        207,
        256,
        257,
        8191,
        8192,
    )
    if ep_size == 1:
        # Exercise every density-selected row tile with an unwarmed token tail.
        row_counts = (*row_counts[:-2], 263, 1031, 2055, 4103, *row_counts[-2:])
    if ep_size == 4:
        # Cover partial and full scatter tiles and the return to multiple chunks.
        row_counts = (
            *row_counts[:-2],
            192,
            194,
            195,
            258,
            287,
            288,
            289,
            291,
            296,
            *row_counts[-2:],
        )
        row_counts = tuple(sorted((*row_counts, 55, 56)))
    for rows in row_counts:
        if rows == 53:
            warmup(plan, 128)
        elif rows == 191:
            if ep_size == 4:
                # An earlier layer without aliases must not satisfy warmup
                # for an identically shaped layer with wide tiles.
                w2.gluon_package_prefill_weight = None
                warmup(plan, 256)
                w2.gluon_package_prefill_weight = packed_w2
                warmup(generic, 256)
            # 296 has an aligned route count but is below the next aligned
            # row count (304) after the separate map resumes.
            warmup(plan, 296 if ep_size == 4 else 8192)
        elif ep_size == 4 and rows == 8191:
            warmup(plan, 8192)
        # A replacement scale invalidates the package alias. Compare against
        # the supplied scale in the direct reference too.
        live_s2 = torch.full_like(s2, 121) if rows == 194 else s2
        module.w2_precision_config.b_mx_scale = live_s2
        if ep_size == 4:
            # Same shape and strides, different backing storage.
            w2.gluon_package_prefill_weight = (
                w13.gluon_package_prefill_weight[:32].view_as(packed_w2)
                if rows == 195
                else packed_w2
            )
        hidden = _exact_mxfp4_activation(rows, 4096, generator)
        packed, scales = _quantize_mxfp4_activation(hidden)
        ids = (
            torch.arange(
                expert_start, expert_start + 8, device="cuda", dtype=torch.int32
            )
            .expand(rows, 8)
            .clone()
        )
        weights = torch.full((rows, 8), 0.125, device="cuda")
        intermediate = torch.empty(
            (rows * 8, intermediate_size // 2), dtype=torch.uint8, device="cuda"
        )
        intermediate_scales = empty_swizzled_cdna4_mxfp4_scale(
            rows * 8, intermediate_size // 32, device="cuda"
        )
        reference = torch.empty((rows * 8, 4096), dtype=torch.bfloat16, device="cuda")
        reference_map = torch.empty(rows * 8, dtype=torch.int32, device="cuda")
        guarded = torch.full(
            (rows * 8 + 2, 4096), 17, dtype=torch.bfloat16, device="cuda"
        )
        destination = guarded[1:-1]

        def run_reference():
            invoke_stage1_mxfp4_mfma_decode_gluon(
                packed,
                scales,
                w13,
                s13,
                ids,
                intermediate,
                8,
                expert_start,
                intermediate_scales,
                prefetch_tiles=0,
                BLOCK_N=64,
                swiglu_alpha=1.0,
                swiglu_limit=0.0,
                swiglu_beta=0.0,
            )
            invoke_stage2_mxfp4_mfma_decode_gluon(
                intermediate,
                intermediate_scales,
                w2,
                live_s2,
                ids,
                weights,
                reference,
                8,
                expert_start,
                False,
                reference_map,
                BLOCK_N=16,
                BLOCK_K=128,
                PIPELINE_K=False,
            )

        def run_actual(active_plan, output, input_scales):
            # Exercise both forms of the same prequantized input at the boundary.
            separate = ep_size == 4 and rows in (192, 194, 288) and output is not None
            return moe_apply(
                active_plan,
                hidden if separate else (packed, input_scales),
                module,
                None,
                x_quantized=(packed, input_scales) if separate else None,
                topk_weights=weights,
                topk_ids=ids,
                do_finalize=False,
                deferred_out=output,
                routing_staged=False,
            )

        if rows == 64 and ep_size in (1, 4):
            # Observe both real launches. Equal outputs alone cannot tell
            # paired loads from byte loads on the same expert schedule.
            up = gluon_mxfp4_moe_stage1_route_tiles_gfx950
            down = gluon_mxfp4_moe_stage2_route_tiles_gfx950
            storage = s2.new_empty(s2.numel() + 1)
            offset = storage[1:].as_strided(s2.shape, s2.stride()).copy_(s2)
            for panel, paired in ((s2, True), (offset, False)):
                with patch.object(module.w2_precision_config, "b_mx_scale", panel):
                    warmup(plan, 128)
                    destination.fill_(torch.nan)
                    with (
                        assert_no_triton_compile(*kernels),
                        patch.object(up, "run", wraps=up.run) as gate,
                        patch.object(down, "run", wraps=down.run) as proj,
                    ):
                        output, _, mapping = run_actual(plan, destination, scales)
                    assert output.data_ptr() == destination.data_ptr()
                    if paired:
                        assert torch.isfinite(output).all()
                        baseline = output.clone(), mapping.clone()
                    else:
                        assert torch.equal(
                            output.view(torch.int16), baseline[0].view(torch.int16)
                        )
                        assert torch.equal(mapping, baseline[1])
                    assert gate.call_count == proj.call_count == 1
                    assert gate.call_args.kwargs["PAIR_SCALES"] is True
                    assert gate.call_args.kwargs["SINGLE_JOB"] is (ep_size == 4)
                    assert proj.call_args.kwargs["PAIR_SCALES"] is paired

            if ep_size == 4:
                storage = s13.new_empty(s13.numel() + 1)
                unaligned = storage[1:].as_strided(s13.shape, s13.stride()).copy_(s13)
                with patch.object(module.w13_precision_config, "b_mx_scale", unaligned):
                    warmup(plan, 128)
                    destination.fill_(torch.nan)
                    with (
                        assert_no_triton_compile(*kernels),
                        patch.object(up, "run", wraps=up.run) as gate,
                    ):
                        output, _, mapping = run_actual(plan, destination, scales)
                    assert output.data_ptr() == destination.data_ptr()
                    assert gate.call_count == 1
                    assert not gate.call_args.kwargs["SINGLE_JOB"]
                    assert not gate.call_args.kwargs["PAIR_SCALES"]
                    assert torch.equal(
                        output.view(torch.int16), baseline[0].view(torch.int16)
                    )
                    assert torch.equal(mapping, baseline[1])

        run_reference()
        if ep_size == 4 and rows == 192:
            # The route tiles read bytes. The wide gather needs aligned words
            # at the start of every panel, including the first one.
            for offset, padding in ((1, 0), (0, 1)):
                width, panels = scales.shape
                storage = scales.new_empty((panels, width + 1))
                view = storage.as_strided(scales.shape, (1, width + padding), offset)
                view.copy_(scales)
                for output in (None, destination):
                    with recorded_triton_launches() as fallback:
                        result, _, mapping = run_actual(plan, output, view)
                    for kernel in (
                        gluon_mxfp4_moe_stage1_route_tiles_gfx950,
                        gluon_mxfp4_moe_stage2_route_tiles_gfx950,
                    ):
                        assert kernel.fn.__name__ in fallback
                    torch.testing.assert_close(mapping, reference_map, atol=0, rtol=0)
                    torch.testing.assert_close(result, reference, atol=0, rtol=0)
        with assert_no_triton_compile(*kernels):
            if ep_size == 4 and rows == 192:
                with recorded_triton_launches() as generic_launches:
                    generic_result, _, generic_map = run_actual(generic, None, scales)
                assert (
                    gluon_mxfp4_moe_stage1_route_tiles_gfx950.fn.__name__
                    in generic_launches
                )
            with recorded_triton_launches() as launches:
                allocated, _, allocated_map = run_actual(plan, None, scales)
                supplied, _, supplied_map = run_actual(plan, destination, scales)
            if ep_size == 4 and rows == 192:
                owned = allocated_map[allocated_map >= 0]
                torch.testing.assert_close(
                    generic_result[owned], allocated[owned], atol=0, rtol=0
                )
                torch.testing.assert_close(generic_map, allocated_map, atol=0, rtol=0)
            if ep_size == 4 and rows in (191, 194, 195):
                assert (
                    launches.count(
                        gluon_mxfp4_moe_stage1_route_tiles_gfx950.fn.__name__
                    )
                    == 2
                )
            elif ep_size == 4 and 192 <= rows <= 296:
                fused = rows <= 288
                for kernel, expected in (
                    (gluon_mxfp4_moe_sort_histogram_prefix_gfx950, fused),
                    (_moe_sorting_stage1_kernel, not fused),
                    (_moe_sorting_stage2_kernel, not fused),
                    (_moe_sorting_stage3_kernel, not fused),
                    (_moe_sorting_stage4_kernel, True),
                    (_local_route_map_kernel, not fused),
                    (gluon_mxfp4_moe_stage1_e2m1_wide_gfx950, True),
                    (gluon_mxfp4_moe_stage2_e2m1_wide_gfx950, True),
                ):
                    count = launches.count(kernel.fn.__name__)
                    assert count == (2 if expected else 0), launches
            torch.testing.assert_close(supplied, allocated, atol=0, rtol=0)
            torch.testing.assert_close(supplied_map, allocated_map, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_reference()
                actual, _, actual_map = run_actual(plan, destination, scales)
        assert actual.data_ptr() == destination.data_ptr()
        for phase in range(3):
            hidden.copy_(_exact_mxfp4_activation(rows, 4096, generator))
            new_packed, new_scales = _quantize_mxfp4_activation(hidden)
            packed.copy_(new_packed)
            scales.copy_(new_scales)
            if phase == 0 and ep_size == 4 and rows in (64, 128):
                # 33 or 1 hits per expert leave exactly 31 padding slots each.
                # Every program up to the final gate/up tile has live work.
                heavy = (rows * 8 - local_experts) // 32
                counts = [33] * heavy + [1] * (local_experts - heavy)
                routes = [
                    e + expert_start
                    for e, count in enumerate(counts)
                    for _ in range(count)
                ]
                ids.copy_(
                    torch.tensor(routes, device="cuda", dtype=torch.int32)
                    .view(8, rows)
                    .T
                )
            elif phase == 0 and rows == 191 and ep_size > 1:
                # Maximizes B32 padding while keeping each token's top8 distinct.
                remaining = (
                    [161] * 9 + [89 - local_experts] + [1] * (local_experts - 10)
                )
                routes = []
                for _ in range(rows):
                    selected = sorted(
                        range(local_experts), key=lambda e: (-remaining[e], e)
                    )[:8]
                    assert all(remaining[e] > 0 for e in selected)
                    routes.append(selected)
                    for expert in selected:
                        remaining[expert] -= 1
                assert not any(remaining)
                ids.copy_(
                    torch.tensor(routes, device="cuda", dtype=torch.int32)
                    + expert_start
                )
                sorted_ids, _, _, valid, _ = gluon_moe_sorting(
                    ids,
                    weights,
                    local_experts,
                    4096,
                    torch.bfloat16,
                    32,
                    runtime_rows=True,
                    deterministic_order=False,
                    single_chunk=False,
                    use_minimum_route_chunks=False,
                    expert_start=expert_start,
                )
                assert (
                    int(valid[0])
                    == sorted_ids.numel()
                    == _max_padded_route_capacity(rows * 8, local_experts, 32)
                    == (3488 if local_experts == 64 else 2496)
                )
            elif phase == 0 and (ep_size, rows) in ((1, 65), (4, 56), (4, 65)):
                config = _select_route_tile_config(
                    rows,
                    hidden_dim=4096,
                    inter_dim=intermediate_size,
                    num_local_experts=local_experts,
                    num_experts=256,
                    top_k=8,
                )
                assert config is not None and config.pack_members
                # One 16-slot run straddles a group boundary at hit 17 or 33.
                # Hit 33 starts the final group alone.
                ids.copy_(torch.arange(128, 136, device="cuda").expand(rows, 8))
                ids[1:34:2, 0] = expert_start
                ids[2:34:2, 7] = expert_start
            elif phase == 0 and ep_size == 4 and rows == 194:
                # The only local group is full and has no neighbors.
                ids.copy_(torch.arange(128, 136, device="cuda").expand(rows, 8))
                ids[:32, 0] = expert_start
            elif phase == 0:
                ids.copy_(
                    torch.arange(expert_start, expert_start + 8, device="cuda").expand(
                        rows, 8
                    )
                )
            elif phase == 1:
                ids.copy_(torch.arange(128, 136, device="cuda").expand(rows, 8))
            else:
                ids.copy_(
                    torch.stack(
                        [
                            torch.randperm(256, device="cuda", generator=generator)[:8]
                            for _ in range(rows)
                        ]
                    )
                )
            reference.fill_(float("nan"))
            actual.fill_(float("nan"))
            reference_map.fill_(-123)
            actual_map.fill_(-123)
            graph.replay()
            torch.cuda.synchronize()
            owned = (ids.flatten() >= expert_start) & (
                ids.flatten() < expert_start + local_experts
            )
            expected_map = torch.where(
                owned, torch.arange(rows * 8, device="cuda", dtype=torch.int32), -1
            )
            torch.testing.assert_close(actual_map, expected_map, rtol=0, atol=0)
            torch.testing.assert_close(reference_map, expected_map, rtol=0, atol=0)
            torch.testing.assert_close(
                actual[owned].view(torch.int16),
                reference[owned].view(torch.int16),
                rtol=0,
                atol=0,
            )
            assert bool(torch.isfinite(actual[owned]).all())
            torch.testing.assert_close(
                guarded[0], torch.full_like(guarded[0], 17), rtol=0, atol=0
            )
            torch.testing.assert_close(
                guarded[-1], torch.full_like(guarded[-1], 17), rtol=0, atol=0
            )
