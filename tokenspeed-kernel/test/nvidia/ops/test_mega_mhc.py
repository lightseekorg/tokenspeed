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

"""Shifted MegaMHC arithmetic, fallback contracts and graph input refresh."""

from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.ops.residual import (
    mhc_shifted_supports_elided_y_bf16,
    prepare_mhc_decode_ffn,
    prepare_mhc_decode_weight,
    try_mhc_decode_boundary,
    try_mhc_decode_boundary_quantize_fp8,
    try_mhc_shifted_post_pre_norm,
    try_mhc_shifted_post_pre_norm_quantize_fp8,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major != 10,
    reason="requires an SM100-family GPU",
)


def _inputs(tokens, hidden, iters):
    torch.manual_seed(41)

    def rand(*shape, dtype):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    return dict(
        x=rand(tokens, hidden, dtype=torch.bfloat16),
        residual=rand(tokens, 4, hidden, dtype=torch.bfloat16),
        pre=torch.rand(tokens, 4, device="cuda"),
        post=torch.rand(tokens, 4, device="cuda") * 2,
        comb=torch.rand(tokens, 4, 4, device="cuda").softmax(-2),
        weight=rand(24, 4 * hidden, dtype=torch.float32) * 0.03,
        scale=torch.tensor([0.7, 1.1, 0.5], device="cuda"),
        base=rand(24, dtype=torch.float32) * 0.1,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=iters,
        norm_weight=rand(hidden, dtype=torch.bfloat16) * 0.1 + 1,
        norm_eps=1e-5,
    )


def _reference(a):
    # Preserve both BF16 rounding boundaries before RMSNorm.
    r = (
        (a["comb"][..., None] * a["residual"].float()[:, :, None, :]).sum(1)
        + a["post"][..., None] * a["x"].float()[:, None, :]
    ).bfloat16()
    y = (r.float() * a["pre"][..., None]).sum(1).bfloat16().float()
    y = (
        y
        * torch.rsqrt(y.square().mean(-1, keepdim=True) + a["norm_eps"])
        * a["norm_weight"].float()
    ).bfloat16()
    flat = r.float().flatten(1)
    logits = F.linear(flat, a["weight"]) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + a["rms_eps"]
    )
    scale, base, eps = a["scale"], a["base"], a["hc_eps"]
    pre = (logits[:, :4] * scale[0] + base[:4]).sigmoid() + eps
    post = (logits[:, 4:8] * scale[1] + base[4:8]).sigmoid() * 2
    comb = (logits[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(a["sinkhorn_iters"] - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return r, y, pre, post, comb


@pytest.mark.parametrize(
    "tokens,hidden,iters",
    [
        (1, 1024, 1),
        (16, 5120, 20),
        (17, 5120, 20),
        (64, 1024, 3),
        (257, 5120, 20),
        (2048, 5120, 20),
    ],
)
def test_shifted_mhc_matches_reference(tokens, hidden, iters):
    args = _inputs(tokens, hidden, iters)
    before = {k: v.clone() for k, v in args.items() if isinstance(v, torch.Tensor)}
    actual = try_mhc_shifted_post_pre_norm(**args)
    assert actual is not None
    for got, ref in zip(actual, _reference(args), strict=True):
        torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)
    for name, original in before.items():
        torch.testing.assert_close(args[name], original, atol=0, rtol=0)


@pytest.mark.parametrize(
    "staged,iters", [(False, 1), (False, 3), (False, 20), (True, 7), (True, 20)]
)
def test_packed_decode_continuation_matches_inline(staged, iters, request):
    previous = pdl_enabled()
    request.addfinalizer(lambda: pdl_enabled(previous))
    pdl_enabled(True)
    weight = _inputs(17, 5120, iters)["weight"]
    variants = (("mega_moe" if staged else "none", True),)
    packed, inline_tail = prepare_mhc_decode_ffn(
        weight, iters, overlap=False, out=None, variants=variants
    )
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")
    assert inline_tail is None

    refreshed, tail = prepare_mhc_decode_ffn(
        weight, iters, overlap=True, out=packed, variants=variants
    )
    assert refreshed is packed and tail is not None

    def boundary(args, iterations, shared):
        inputs = dict(args, sinkhorn_iters=iterations, packed_weight=packed)
        if not staged:
            return try_mhc_decode_boundary(**inputs)
        rows = args["x"].shape[0]
        return try_mhc_decode_boundary_quantize_fp8(
            **inputs,
            quantize_mode="mega_moe",
            store_y_bf16=True,
            y_fp8_out=torch.empty_like(args["x"], dtype=torch.float8_e4m3fn),
            y_routed_sf_out=torch.empty((rows, 40), dtype=torch.int32, device="cuda"),
            y_shared_sf_out=shared[:rows],
            shared_sf_block_m=128,
        )

    with assert_no_cute_compile():
        # A second layer on the same device reuses the warmed continuation.
        _, balance = prepare_mhc_decode_ffn(
            weight.clone(), iters, overlap=True, out=None, variants=variants
        )
        assert balance is not None
        for rows in (1, 17, 127, 128, 129, 320, 336):
            args = _inputs(rows, 5120, iters)
            args.pop("weight")
            first = torch.full((40, 384), -1, dtype=torch.int32, device="cuda").mT
            second = torch.empty_like(first)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                inline = boundary(args, iters, first)
                separate = boundary(args, 1, second)
                assert inline is not None and separate is not None
                balance(separate[4].view(-1, 16), args["hc_eps"])
            for _ in range(2):
                args["residual"].normal_()
                args["scale"].normal_()
                first.fill_(-1)
                second.fill_(-1)
                graph.replay()
                if staged:
                    assert torch.equal(first, second)
                for got, expected in zip(separate, inline, strict=True):
                    assert torch.equal(
                        got.view(torch.uint8), expected.view(torch.uint8)
                    )


def test_packed_decode_ffn_keeps_sinkhorn_inline_without_pdl(request):
    previous = pdl_enabled()
    request.addfinalizer(lambda: pdl_enabled(previous))
    pdl_enabled(False)
    args = _inputs(17, 5120, 20)
    packed, tail = prepare_mhc_decode_ffn(
        args["weight"], 20, overlap=True, out=None, variants=(("none", True),)
    )
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")
    assert tail is None
    expected = _reference(args)
    args.pop("weight")
    with assert_no_cute_compile():
        result = try_mhc_decode_boundary(**args, packed_weight=packed)
    assert result is not None
    torch.testing.assert_close(result[4], expected[4], atol=0.02, rtol=0.01)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_packed_decode_mhc_replays_new_inputs_and_weights(enable_pdl, request):
    """Verify BF16 packed decode mHC across single- and multi-wave graphs."""
    previous = pdl_enabled()
    request.addfinalizer(lambda: pdl_enabled(previous))
    pdl_enabled(enable_pdl)
    args = _inputs(16, 5120, 20)
    packed = prepare_mhc_decode_weight(args.pop("weight"), 20, out=None)
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")

    with assert_no_cute_compile():
        args["pre"] = args["pre"].t().contiguous().t()
        assert try_mhc_decode_boundary(**args, packed_weight=packed) is None
        for rows in (0, 1, 15, 126, 224, 230, 336, 337, 864, 1440):
            args = _inputs(rows, 5120, 20)
            weight = args.pop("weight")
            if rows == 0:
                assert try_mhc_decode_boundary(**args, packed_weight=packed) is None
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = try_mhc_decode_boundary(**args, packed_weight=packed)
            assert outputs is not None
            for _ in range(2):
                args["residual"].normal_()
                weight.neg_()
                assert prepare_mhc_decode_weight(weight, 20, out=packed) is packed
                graph.replay()
                expected = _reference(dict(args, weight=weight))
                for got, ref in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)


def _shared_utccp_rows(tokens: int, block_m: int, device: torch.device) -> torch.Tensor:
    """Return MegaMoE shared-expert UTCCP scale row indices for each token."""
    aligned = (block_m + 127) // 128 * 128
    rows = []
    for token in range(tokens):
        m_in_block = token % block_m
        rows.append(
            (token // block_m) * aligned
            + (m_in_block // 128) * 128
            + (m_in_block % 32) * 4
            + (m_in_block % 128) // 32
        )
    return torch.tensor(rows, dtype=torch.int64, device=device)


def _unpack_ue8m0_exponents(packed: torch.Tensor) -> torch.Tensor:
    """Unpack int32 packed UE8M0 scale words into int32 per-group exponents."""
    shifts = torch.arange(4, device=packed.device) * 8
    return ((packed[..., None] >> shifts) & 255).flatten(-2).to(torch.int32)


def test_packed_decode_mhc_fp8_matches_reference_and_skips_y_bf16():
    """Verify packed FP8 decode mHC parity, y_bf16 elision, and no compiles."""
    args = _inputs(16, 5120, 20)
    packed = prepare_mhc_decode_weight(args.pop("weight"), 20, out=None)
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")

    with assert_no_cute_compile():
        for rows in (1, 15, 16, 17, 126, 230, 336, 337, 864, 960, 1440):
            case = _inputs(rows, 5120, 20)
            weight = case.pop("weight")
            # Exercise zero and sub-threshold groups (min_amax = 1e-4).
            case["x"][0, :32] = 0.0
            case["residual"][0, :, :32] = 0.0
            case["x"][-1, 32:64] = 1.0e-7
            case["residual"][-1, :, 32:64] = 1.0e-7
            assert prepare_mhc_decode_weight(weight, 20, out=packed) is packed

            with_bf16 = try_mhc_decode_boundary_quantize_fp8(
                **case,
                packed_weight=packed,
                quantize_mode="packed",
                store_y_bf16=True,
            )
            without_bf16 = try_mhc_decode_boundary_quantize_fp8(
                **case,
                packed_weight=packed,
                quantize_mode="packed",
                store_y_bf16=False,
            )
            assert with_bf16 is not None and without_bf16 is not None
            assert with_bf16[1] is not None and without_bf16[1] is None

            # Parity against FP32 reference and MegaMHC FP8 when available.
            ref = _reference(dict(case, weight=weight))
            for got, expected in zip(with_bf16[:5], ref, strict=True):
                torch.testing.assert_close(got, expected, atol=0.02, rtol=0.01)
            mega = try_mhc_shifted_post_pre_norm_quantize_fp8(
                **case, weight=weight, store_y_bf16=True
            )
            if mega is not None:
                for got, expected in zip(with_bf16[:5], mega[:5], strict=True):
                    torch.testing.assert_close(got, expected, atol=0.02, rtol=0.01)

            # Bit-exact group-32 E4M3 codes and MN-major packed UE8M0 scales.
            y_bf16, codes, scales = with_bf16[1], with_bf16[5], with_bf16[6]
            assert codes.dtype == torch.float8_e4m3fn and codes.shape == (rows, 5120)
            assert scales.dtype == torch.int32 and scales.shape == (rows, 5120 // 128)
            assert scales.stride() == (1, (rows + 3) // 4 * 4)
            expected_codes, expected_exp = quantize_fp8_ue8m0_groups(
                y_bf16, 32, min_amax=1e-4
            )
            torch.testing.assert_close(
                _unpack_ue8m0_exponents(scales), expected_exp, atol=0, rtol=0
            )
            torch.testing.assert_close(
                codes.view(torch.uint8),
                expected_codes.view(torch.uint8),
                atol=0,
                rtol=0,
            )

            # store_y_bf16=False must produce bit-identical residual, mixes,
            # codes, and scales.
            for idx in (0, 2, 3, 4, 6):
                torch.testing.assert_close(
                    without_bf16[idx], with_bf16[idx], atol=0, rtol=0
                )
            torch.testing.assert_close(
                without_bf16[5].view(torch.uint8),
                with_bf16[5].view(torch.uint8),
                atol=0,
                rtol=0,
            )

        # Verify CUDA-graph capture and replay with store_y_bf16=False.
        graph_case = _inputs(864, 5120, 20)
        graph_weight = graph_case.pop("weight")
        assert prepare_mhc_decode_weight(graph_weight, 20, out=packed) is packed
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = try_mhc_decode_boundary_quantize_fp8(
                **graph_case,
                packed_weight=packed,
                quantize_mode="packed",
                store_y_bf16=False,
            )
        assert graph_out is not None and graph_out[1] is None
        for _ in range(2):
            graph_case["residual"].normal_()
            graph_weight.neg_()
            assert prepare_mhc_decode_weight(graph_weight, 20, out=packed) is packed
            graph.replay()
            eager_out = try_mhc_decode_boundary_quantize_fp8(
                **graph_case,
                packed_weight=packed,
                quantize_mode="packed",
                store_y_bf16=True,
            )
            assert eager_out is not None
            for idx in (0, 2, 3, 4, 6):
                torch.testing.assert_close(
                    graph_out[idx], eager_out[idx], atol=0, rtol=0
                )
            torch.testing.assert_close(
                graph_out[5].view(torch.uint8),
                eager_out[5].view(torch.uint8),
                atol=0,
                rtol=0,
            )
            ref = _reference(dict(graph_case, weight=graph_weight))
            for got, expected in zip(eager_out[:5], ref, strict=True):
                torch.testing.assert_close(got, expected, atol=0.02, rtol=0.01)


def test_packed_decode_mhc_mega_moe_staging_matches_reference():
    """Verify MegaMoE direct-staged decode mHC scales and zero recompiles."""
    args = _inputs(16, 5120, 20)
    packed = prepare_mhc_decode_weight(args.pop("weight"), 20, out=None)
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")

    hidden = 5120
    capacity = 2048
    shared_storage = torch.full(
        (hidden // 128, capacity), -1, dtype=torch.int32, device="cuda"
    ).mT

    with assert_no_cute_compile():
        for rows, block_m in (
            (1, 16),
            (17, 32),
            (65, 48),
            (200, 64),
            (336, 128),
            (337, 192),
            (864, 192),
            (1440, 256),
        ):
            case = _inputs(rows, hidden, 20)
            weight = case.pop("weight")
            assert prepare_mhc_decode_weight(weight, 20, out=packed) is packed
            shared_storage.fill_(-1)
            y_fp8_out = torch.empty(
                (rows, hidden), dtype=torch.float8_e4m3fn, device="cuda"
            )
            y_routed_sf_out = torch.empty(
                (rows, hidden // 128), dtype=torch.int32, device="cuda"
            )
            y_shared_sf_out = shared_storage[:rows]

            outputs = try_mhc_decode_boundary_quantize_fp8(
                **case,
                packed_weight=packed,
                quantize_mode="mega_moe",
                store_y_bf16=True,
                y_fp8_out=y_fp8_out,
                y_routed_sf_out=y_routed_sf_out,
                y_shared_sf_out=y_shared_sf_out,
                shared_sf_block_m=block_m,
            )
            assert outputs is not None
            assert outputs[5] is y_fp8_out and outputs[6] is y_routed_sf_out
            y_bf16 = outputs[1]
            assert y_bf16 is not None

            expected_codes, expected_exp = quantize_fp8_ue8m0_groups(
                y_bf16, 32, min_amax=1e-4
            )
            torch.testing.assert_close(
                y_fp8_out.view(torch.uint8),
                expected_codes.view(torch.uint8),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                _unpack_ue8m0_exponents(y_routed_sf_out),
                expected_exp,
                atol=0,
                rtol=0,
            )
            shared_rows = _shared_utccp_rows(rows, block_m, y_bf16.device)
            torch.testing.assert_close(
                shared_storage[shared_rows], y_routed_sf_out, atol=0, rtol=0
            )
            untouched = torch.ones(capacity, dtype=torch.bool, device="cuda")
            untouched[shared_rows] = False
            assert (shared_storage[untouched] == -1).all()

        # Verify CUDA-graph capture and replay for direct MegaMoE staging.
        g_rows, g_block_m = 864, 192
        g_case = _inputs(g_rows, hidden, 20)
        g_weight = g_case.pop("weight")
        assert prepare_mhc_decode_weight(g_weight, 20, out=packed) is packed
        shared_storage.fill_(-1)
        g_fp8 = torch.empty((g_rows, hidden), dtype=torch.float8_e4m3fn, device="cuda")
        g_routed_sf = torch.empty(
            (g_rows, hidden // 128), dtype=torch.int32, device="cuda"
        )
        g_shared_sf = shared_storage[:g_rows]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = try_mhc_decode_boundary_quantize_fp8(
                **g_case,
                packed_weight=packed,
                quantize_mode="mega_moe",
                store_y_bf16=True,
                y_fp8_out=g_fp8,
                y_routed_sf_out=g_routed_sf,
                y_shared_sf_out=g_shared_sf,
                shared_sf_block_m=g_block_m,
            )
        assert g_out is not None and g_out[1] is not None
        g_shared_rows = _shared_utccp_rows(g_rows, g_block_m, g_fp8.device)
        for _ in range(2):
            g_case["residual"].normal_()
            g_weight.neg_()
            assert prepare_mhc_decode_weight(g_weight, 20, out=packed) is packed
            graph.replay()
            expected_codes, expected_exp = quantize_fp8_ue8m0_groups(
                g_out[1], 32, min_amax=1e-4
            )
            torch.testing.assert_close(
                g_fp8.view(torch.uint8),
                expected_codes.view(torch.uint8),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                _unpack_ue8m0_exponents(g_routed_sf), expected_exp, atol=0, rtol=0
            )
            torch.testing.assert_close(
                shared_storage[g_shared_rows], g_routed_sf, atol=0, rtol=0
            )


def test_packed_decode_mhc_handles_int64_offsets_past_2gb():
    """Verify multi-wave packed decode mHC stays exact past 2**31 elements."""
    # 108,000 * 4 * 5120 = 2.21e9 > 2**31 elements (~4.42 GB per residual).
    rows, hidden = 108_000, 5120
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 16 << 30:
        pytest.skip("requires at least 16 GiB free GPU memory for >2**31 test")
    args = _inputs(16, hidden, 20)
    weight = args.pop("weight")
    packed = prepare_mhc_decode_weight(weight, 20, out=None)
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")

    x = torch.zeros((rows, hidden), dtype=torch.bfloat16, device="cuda")
    residual = torch.zeros((rows, 4, hidden), dtype=torch.bfloat16, device="cuda")
    pre = torch.full((rows, 4), 0.25, dtype=torch.float32, device="cuda")
    post = torch.full((rows, 4), 0.5, dtype=torch.float32, device="cuda")
    comb = torch.full((rows, 4, 4), 0.25, dtype=torch.float32, device="cuda")
    # Populate the far end past 2**31 elements so int32 wraparound fails.
    tail = 32
    tail_case = _inputs(tail, hidden, 20)
    x[-tail:].copy_(tail_case["x"])
    residual[-tail:].copy_(tail_case["residual"])
    pre[-tail:].copy_(tail_case["pre"])
    post[-tail:].copy_(tail_case["post"])
    comb[-tail:].copy_(tail_case["comb"])

    with assert_no_cute_compile():
        outputs = try_mhc_decode_boundary_quantize_fp8(
            x,
            residual,
            pre,
            post,
            comb,
            packed,
            tail_case["scale"],
            tail_case["base"],
            tail_case["rms_eps"],
            tail_case["hc_eps"],
            20,
            tail_case["norm_weight"],
            tail_case["norm_eps"],
            quantize_mode="packed",
            store_y_bf16=True,
        )
    assert outputs is not None
    ref = _reference(dict(tail_case, weight=weight))
    for got, expected in zip(outputs[:5], ref, strict=True):
        torch.testing.assert_close(got[-tail:], expected, atol=0.02, rtol=0.01)
    expected_codes, expected_exp = quantize_fp8_ue8m0_groups(
        outputs[1][-tail:], 32, min_amax=1e-4
    )
    torch.testing.assert_close(
        outputs[5][-tail:].view(torch.uint8),
        expected_codes.view(torch.uint8),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        _unpack_ue8m0_exponents(outputs[6][-tail:]), expected_exp, atol=0, rtol=0
    )


def test_packed_decode_mhc_fp8_exact_ue8m0_boundaries():
    """Verify CuTe FP8 epilogue at exact 448 * 2**k and 1e-4 floor edges."""
    hidden = 5120
    args = _inputs(1, hidden, 20)
    weight = args.pop("weight")
    packed = prepare_mhc_decode_weight(weight, 20, out=None)
    if packed is None:
        pytest.skip("requires the 16-CTA CuTe DSL mHC boundary")

    # Unit lagged stream (li == 1, rstd == 1) passes norm_weight into y_bf16
    # bit-for-bit, letting us pin exact group maxima at UE8M0 boundaries.
    args["x"].zero_()
    args["residual"].zero_()
    args["residual"][:, 0, :] = 1.0
    args["pre"].zero_()
    args["pre"][:, 0] = 1.0
    args["post"].zero_()
    args["comb"].zero_()
    args["comb"][:, 0, 0] = 1.0
    args["norm_eps"] = 1e-20

    zero = torch.tensor(0.0, dtype=torch.bfloat16)
    pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
    floor_val = torch.tensor(1.0e-4, dtype=torch.bfloat16)
    maxima: list[torch.Tensor] = [
        zero,
        torch.nextafter(floor_val, zero),
        floor_val,
        torch.nextafter(floor_val, pos_inf),
    ]
    for exp in range(-16, 7):
        edge = torch.tensor(448.0 * (2.0**exp), dtype=torch.bfloat16)
        maxima.extend(
            (
                torch.nextafter(edge, zero),
                edge,
                torch.nextafter(edge, pos_inf),
                -torch.nextafter(edge, zero),
                -edge,
                -torch.nextafter(edge, pos_inf),
            )
        )
    assert len(maxima) <= hidden // 32
    norm_weight = torch.zeros((hidden // 32, 32), dtype=torch.bfloat16)
    ramp = torch.linspace(-0.75, 0.75, 32, dtype=torch.float32)
    for idx, val in enumerate(maxima):
        norm_weight[idx] = (ramp * val.float()).to(torch.bfloat16)
        norm_weight[idx, idx % 32] = val
    args["norm_weight"] = norm_weight.reshape(hidden).to(device="cuda").contiguous()

    with assert_no_cute_compile():
        out = try_mhc_decode_boundary_quantize_fp8(
            **args,
            packed_weight=packed,
            quantize_mode="packed",
            store_y_bf16=True,
        )
    assert out is not None and out[1] is not None
    y_bf16, codes, scales = out[1], out[5], out[6]
    torch.testing.assert_close(y_bf16[0], args["norm_weight"], atol=0, rtol=0)
    expected_codes, expected_exp = quantize_fp8_ue8m0_groups(y_bf16, 32, min_amax=1e-4)
    torch.testing.assert_close(
        _unpack_ue8m0_exponents(scales), expected_exp, atol=0, rtol=0
    )
    torch.testing.assert_close(
        codes.view(torch.uint8), expected_codes.view(torch.uint8), atol=0, rtol=0
    )


@pytest.mark.parametrize(
    "tokens,hidden", [(1, 1024), (17, 5120), (257, 5120), (2048, 5120)]
)
def test_shifted_mhc_quantize_fp8_matches_group32_reference(tokens, hidden):
    """Verify MegaMHC FP8 parity and bit-exact y_bf16 elision."""
    args = _inputs(tokens, hidden, 20)
    plain = try_mhc_shifted_post_pre_norm(**args)
    actual = try_mhc_shifted_post_pre_norm_quantize_fp8(**args, store_y_bf16=True)
    elided = try_mhc_shifted_post_pre_norm_quantize_fp8(**args, store_y_bf16=False)
    assert plain is not None and actual is not None and elided is not None
    assert mhc_shifted_supports_elided_y_bf16(args["residual"], args["weight"])
    assert actual[1] is not None and elided[1] is None
    for got, ref in zip(actual[:5], plain, strict=True):
        torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)
    y, codes, packed = actual[1], actual[5], actual[6]
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == (tokens, hidden)
    assert packed.dtype == torch.int32 and packed.shape == (tokens, hidden // 128)
    # MN-major words, the token count padded to four for TMA.
    assert packed.stride() == (1, (tokens + 3) // 4 * 4)
    shifts = torch.arange(4, device=packed.device) * 8
    exponent = ((packed[..., None] >> shifts) & 255).flatten(-2).to(torch.int32)
    expected_codes, expected_exponent = quantize_fp8_ue8m0_groups(y, 32, min_amax=1e-4)
    torch.testing.assert_close(exponent, expected_exponent, atol=0, rtol=0)
    torch.testing.assert_close(
        codes.view(torch.uint8), expected_codes.view(torch.uint8), atol=0, rtol=0
    )
    for idx in (0, 2, 3, 4, 6):
        torch.testing.assert_close(elided[idx], actual[idx], atol=0, rtol=0)
    torch.testing.assert_close(
        elided[5].view(torch.uint8), actual[5].view(torch.uint8), atol=0, rtol=0
    )


@pytest.mark.parametrize("tokens", [33, 512, 8192])
def test_shifted_mhc_refresh_on_two_streams(tokens):
    args = _inputs(tokens, 5120, 20)
    # A fresh stream needs its own native barrier initialization.
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                args["x"].normal_()
                args["residual"].normal_()
                args["pre"].uniform_()
                actual = try_mhc_shifted_post_pre_norm(**args)
                for got, ref in zip(actual, _reference(args), strict=True):
                    torch.testing.assert_close(got, ref, atol=0.02, rtol=0.01)
        stream.synchronize()


@pytest.mark.parametrize(
    ("quantize_fp8", "store_y_bf16"),
    [(False, True), (True, True), (True, False)],
    ids=["bf16", "fp8", "fp8_no_bf16"],
)
def test_shifted_mhc_consecutive_graph_replays(quantize_fp8, store_y_bf16):
    """Verify MegaMHC consecutive graph replays for BF16, FP8, and no-BF16."""
    args = _inputs(33, 5120, 20)

    def join(**kwargs):
        if quantize_fp8:
            return try_mhc_shifted_post_pre_norm_quantize_fp8(
                **kwargs, store_y_bf16=store_y_bf16
            )
        return try_mhc_shifted_post_pre_norm(**kwargs)

    residual = args["residual"]
    inputs = (residual.clone(), -residual)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Compute both references during stream warmup. Interleaved eager
        # MegaMHC calls would overwrite the barrier state we want to exercise.
        expected = [join(**{**args, "residual": value}) for value in inputs]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = join(**args)
        assert outputs is not None
        if quantize_fp8 and not store_y_bf16:
            assert outputs[1] is None
        for i in range(32):
            residual.copy_(inputs[i % 2])
            graph.replay()
            for actual, ref in zip(outputs, expected[i % 2], strict=True):
                if actual is None:
                    assert ref is None
                    continue
                if actual.dtype == torch.float8_e4m3fn:
                    actual, ref = actual.view(torch.uint8), ref.view(torch.uint8)
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "empty",
        "hidden",
        "residual_dtype",
        "norm_dtype",
        "strided",
        "mix_shape",
        "iterations",
        "dependency",
        "architecture",
    ],
)
def test_shifted_mhc_unsupported_returns_none(monkeypatch, case):
    from tokenspeed_kernel.ops.residual import deep_gemm as impl
    from tokenspeed_kernel.thirdparty.cuda import mega_mhc as native

    args = _inputs(17, 1024, 20)
    if case == "cpu":
        args = {
            k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in args.items()
        }
    elif case in ("empty", "hidden"):
        args = _inputs(
            0 if case == "empty" else 17, 128 if case == "hidden" else 1024, 20
        )
    elif case == "residual_dtype":
        args["residual"] = args["residual"].float()
    elif case == "norm_dtype":
        args["norm_weight"] = args["norm_weight"].float()
    elif case == "strided":
        args["residual"] = args["residual"].transpose(1, 2).contiguous().transpose(1, 2)
    elif case == "mix_shape":
        args["pre"] = args["pre"].unsqueeze(-1)
    elif case == "iterations":
        args["sinkhorn_iters"] = 0
    elif case == "dependency":
        monkeypatch.setattr(native, "is_mega_mhc_available", lambda: False)
    elif case == "architecture":
        monkeypatch.setattr(
            impl,
            "platform",
            SimpleNamespace(
                is_nvidia=True,
                is_ascend_950=False,
                arch_version=SimpleNamespace(major=9),
            ),
        )
    assert try_mhc_shifted_post_pre_norm(**args) is None


def test_shifted_mhc_direct_staging_needs_a_capable_mega_mhc(monkeypatch):
    """Verify direct staging requires capable mega_mhc signatures or docs.

    A mega_mhc without the MegaMoE staging keywords keeps its other joins and
    declines direct staging; bindings that list the keywords only in their
    docstring take it.
    """
    from tokenspeed_kernel.thirdparty.cuda import mega_mhc as native

    real_api = native._api()
    real_fn = real_api.mega_mhc
    calls = []

    def legacy_mega_mhc(
        *,
        x,
        residual,
        shifted_prev_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        hc_mult,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        num_sinkhorn_iters,
        rmsnorm_weight,
        rmsnorm_eps,
        rmsnorm_scale,
        new_residual,
        new_prev_mix,
        new_post_mix,
        new_comb_res_mix,
        y_bf16,
        y_fp8=None,
        y_gemm_sf=None,
    ):
        calls.append(y_fp8 is not None)
        return real_fn(
            x=x,
            residual=residual,
            shifted_prev_mix=shifted_prev_mix,
            post_mix=post_mix,
            comb_res_mix=comb_res_mix,
            fn=fn,
            mix_scales=mix_scales,
            mix_bases=mix_bases,
            hc_mult=hc_mult,
            hc_norm_eps=hc_norm_eps,
            hc_pre_eps=hc_pre_eps,
            hc_post_scale=hc_post_scale,
            sinkhorn_eps=sinkhorn_eps,
            num_sinkhorn_iters=num_sinkhorn_iters,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=rmsnorm_eps,
            rmsnorm_scale=rmsnorm_scale,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
            y_fp8=y_fp8,
            y_gemm_sf=y_gemm_sf,
        )

    class DocumentedBinding:
        """A native binding whose signature inspect cannot read."""

        def __init__(self, doc):
            self.__doc__ = doc

        def __call__(self, *args, **kwargs):
            return real_fn(*args, **kwargs)

    tokens, hidden = 8, 1024
    args = _inputs(tokens, hidden, 20)
    staging = dict(
        y_fp8_out=torch.empty(tokens, hidden, device="cuda", dtype=torch.float8_e4m3fn),
        y_routed_sf_out=torch.empty(
            tokens, hidden // 128, device="cuda", dtype=torch.int32
        ),
        y_shared_sf_out=torch.empty(
            hidden // 128, 128, device="cuda", dtype=torch.int32
        ).mT[:tokens],
        shared_sf_block_m=64,
    )
    monkeypatch.setattr(real_api, "mega_mhc", legacy_mega_mhc)
    native.is_mega_mhc_direct_staging_available.cache_clear()
    native.is_mega_mhc_optional_y_bf16_available.cache_clear()
    try:
        assert not native.is_mega_mhc_direct_staging_available()
        assert not native.is_mega_mhc_optional_y_bf16_available()
        assert not mhc_shifted_supports_elided_y_bf16(args["residual"], args["weight"])
        assert try_mhc_shifted_post_pre_norm(**args) is not None
        assert try_mhc_shifted_post_pre_norm_quantize_fp8(**args) is not None
        assert (
            try_mhc_shifted_post_pre_norm_quantize_fp8(**args, store_y_bf16=False)
            is None
        )
        assert calls == [False, True]
        assert (
            try_mhc_shifted_post_pre_norm_quantize_fp8(
                **args, store_y_bf16=True, **staging
            )
            is None
        )
        assert calls == [False, True]
        with pytest.raises(ValueError, match="together"):
            try_mhc_shifted_post_pre_norm_quantize_fp8(
                **args, store_y_bf16=True, y_fp8_out=staging["y_fp8_out"]
            )
        with pytest.raises(ValueError, match="together"):
            native.shifted_post_pre_norm_quantize_fp8(
                **args, store_y_bf16=True, y_fp8_out=staging["y_fp8_out"]
            )
        with pytest.raises(ValueError, match="together"):
            native.shifted_post_pre_norm_quantize_fp8(
                **args,
                store_y_bf16=True,
                shared_sf_block_m=staging["shared_sf_block_m"],
            )

        for doc, available in (
            (
                "mega_mhc(..., y_routed_sf: Tensor, y_shared_sf: Tensor, "
                "shared_sf_block_m: int)",
                True,
            ),
            ("mega_mhc(...)", False),
        ):
            monkeypatch.setattr(real_api, "mega_mhc", DocumentedBinding(doc))
            native.is_mega_mhc_direct_staging_available.cache_clear()
            assert native.is_mega_mhc_direct_staging_available() is available

        def opt_annotated_wrapper(y_bf16: Optional[torch.Tensor]):
            return y_bf16

        def unannotated_opt_wrapper(y_bf16):
            """mega_mhc(..., y_bf16: typing.Optional[torch.Tensor]) -> None"""
            return y_bf16

        def req_annotated_wrapper(y_bf16: torch.Tensor):
            return y_bf16

        for binding, available in (
            (
                DocumentedBinding("mega_mhc(..., y_bf16: torch.Tensor | None = None)"),
                True,
            ),
            (
                DocumentedBinding(
                    "mega_mhc(..., y_bf16: typing.Optional[torch.Tensor])"
                ),
                True,
            ),
            (DocumentedBinding("mega_mhc(..., y_bf16: None | torch.Tensor)"), True),
            (
                DocumentedBinding(
                    "mega_mhc(..., y_bf16: torch.Tensor, y_fp8: torch.Tensor | None = None)"
                ),
                False,
            ),
            (
                DocumentedBinding(
                    "mega_mhc(\n"
                    "    y_bf16: torch.Tensor,\n"
                    "    y_fp8: torch.Tensor | None = None,\n"
                    ")"
                ),
                False,
            ),
            (opt_annotated_wrapper, True),
            (unannotated_opt_wrapper, True),
            (req_annotated_wrapper, False),
        ):
            monkeypatch.setattr(real_api, "mega_mhc", binding)
            native.is_mega_mhc_optional_y_bf16_available.cache_clear()
            assert native.is_mega_mhc_optional_y_bf16_available() is available
    finally:
        native.is_mega_mhc_direct_staging_available.cache_clear()
        native.is_mega_mhc_optional_y_bf16_available.cache_clear()
