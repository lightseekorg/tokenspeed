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

"""PPU W4A4 experts and channelwise FP8 GEMM: numerics and live graph replay."""

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from tokenspeed_kernel.ops.activation.triton import moe_finalize_gate_add
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.ops.moe._triton.bf16 import _stage1_kernel, _stage2_kernel
from tokenspeed_kernel.ops.moe._triton.common import _routing_kernel
from tokenspeed_kernel.ops.moe.routed_norm import gather_moe_routes
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.profiling import ShapeCapture
from utils import assert_no_triton_compile, assert_warmup_covers

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import (
        _quantize_mxfp4_kernel,
        quantize_mxfp4,
    )
    from tokenspeed_kernel_ppu.ops.moe.routing import _finalize_kernel, finalize_routes

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu, reason="T-HEAD PPU required"
)


def _finalize_deferred(result, x, weights):
    routes, _, row_map = result
    return moe_finalize_gate_add(
        routes, row_map, weights, x, torch.zeros_like(x[0]), torch.zeros_like(x)
    )


def _quantize_reference(x):
    groups = x.float().unflatten(-1, (-1, 32))
    raw = groups.abs().amax(-1).clamp_min(1e-10) / 6.0
    exponents = ((raw.view(torch.int32) + 0x7FFFFF) >> 23).to(torch.uint8)
    scale = torch.exp2(exponents.float() - 127)
    values = (groups / scale[..., None]).flatten(-2)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    distance = (values.abs()[..., None] - levels).abs()
    codes = distance.argmin(-1)
    # Hardware E2M1 conversion rounds ties to an even significand.
    high = (codes + 1).clamp_max(7)
    tie = distance.gather(-1, codes[..., None]) == distance.gather(-1, high[..., None])
    codes += (tie.squeeze(-1) & (codes % 2 == 1) & (codes < 7)).to(codes.dtype)
    codes = codes.to(torch.uint8) | (torch.signbit(values).to(torch.uint8) << 3)
    return codes[..., ::2] | (codes[..., 1::2] << 4), exponents


def _roundtrip(x):
    return dequantize_mxfp4(*_quantize_reference(x))


class Experts(torch.nn.Module):
    def __init__(self, hidden, intermediate, experts, ep_rank):
        super().__init__()
        self.ep_rank = ep_rank
        self.w13_input_layout = "concatenated"
        self.reference = (
            torch.randint(
                0,
                256,
                (experts, 2 * intermediate, hidden // 2),
                device="cuda",
                dtype=torch.uint8,
            ),
            torch.randint(
                119,
                122,
                (experts, 2 * intermediate, hidden // 32),
                device="cuda",
                dtype=torch.uint8,
            ),
            torch.randint(
                0,
                256,
                (experts, hidden, intermediate // 2),
                device="cuda",
                dtype=torch.uint8,
            ),
            torch.randint(
                119,
                122,
                (experts, hidden, intermediate // 32),
                device="cuda",
                dtype=torch.uint8,
            ),
        )
        for name, value in zip(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            self.reference,
        ):
            self.register_parameter(
                name, torch.nn.Parameter(value.clone(), requires_grad=False)
            )

    def expected(self, x, ids, scores):
        w13, s13, w2, s2 = self.reference
        output = torch.zeros(
            (ids.numel(), x.shape[1]), device=x.device, dtype=torch.bfloat16
        )
        xq = _roundtrip(x)
        for expert in range(w13.shape[0]):
            rows, slots = torch.where(ids == expert + self.ep_rank * w13.shape[0])
            if not rows.numel():
                continue
            mid = (
                (xq[rows] @ dequantize_mxfp4(w13[expert], s13[expert]).t())
                .bfloat16()
                .float()
            )
            gate, up = mid.chunk(2, -1)
            activated = _roundtrip(F.silu(gate) * up)
            value = (
                activated @ dequantize_mxfp4(w2[expert], s2[expert]).t()
            ).bfloat16()
            output[rows * ids.shape[1] + slots] = value
        weighted = output.view(*ids.shape, x.shape[1]).float() * scores[..., None]
        total = torch.zeros_like(x, dtype=torch.float32)
        for slot in range(ids.shape[1]):
            total += weighted[:, slot]
        return total.bfloat16(), output


def _plan(hidden, intermediate, solution):
    return moe_plan(
        "mxfp4",
        activation="silu",
        routing_mode="precomputed_topk",
        hidden=hidden,
        ispp=intermediate,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        internal_activation_dtype="mxfp4",
        activation_scale_calculation_mode="ceil",
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
        solution=solution,
    )


@pytest.mark.parametrize("width", [128, 160, 2560])
def test_mxfp4_quantization(width):
    torch.manual_seed(10)
    x = torch.randn(17, width, device="cuda", dtype=torch.bfloat16)
    x[0] = 0
    codes, packed_scales = quantize_mxfp4(x)
    expected_codes, expected_scales = _quantize_reference(x)
    scales = packed_scales.view(torch.uint8)[:, : width // 32]
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,hidden,intermediate,experts,topk,ep_rank,solution",
    [
        (1, 32, 32, 1, 1, 0, "deep_gemm"),
        (1, 128, 64, 4, 2, 0, None),
        (17, 128, 64, 4, 2, 1, None),
        (16, 128, 64, 4, 4, 1, None),
        (4097, 128, 64, 4, 4, 1, None),
        (1, 2560, 160, 512, 10, 0, None),
        (17, 2560, 160, 16, 10, 0, None),
        (17, 2560, 640, 128, 10, 1, None),
    ],
)
def test_mxfp4_moe(rows, hidden, intermediate, experts, topk, ep_rank, solution):
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    module = Experts(hidden, intermediate, experts, ep_rank)
    plan = _plan(hidden, intermediate, solution)
    assert plan["apply_kernel_name"] == "ppu_mxfp4_precomputed_moe_apply"
    moe_process_weights(plan, module)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.2
    ids = torch.rand(rows, experts * (ep_rank + 1), device="cuda").topk(topk).indices
    weights = torch.rand(rows, topk, device="cuda").softmax(-1)

    def forward(finalize=True):
        return moe_apply(
            plan,
            x,
            module,
            None,
            routing_staged=False,
            topk_ids=ids,
            topk_weights=weights,
            do_finalize=finalize,
        )

    expected, expected_routes = module.expected(x, ids, weights)
    actual = forward()
    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.003)
    deferred_result = forward(False)
    routes, _, expanded = deferred_result
    gathered = gather_moe_routes(routes, expanded, rows, topk, hidden)
    torch.testing.assert_close(
        gathered.flatten(0, 1), expected_routes, rtol=0.025, atol=0.003
    )
    torch.testing.assert_close(expanded >= 0, (ids >= ep_rank * experts).flatten())
    deferred = _finalize_deferred(deferred_result, x, weights)
    torch.testing.assert_close(deferred, actual, rtol=0, atol=0)
    # Warming both grouped GEMMs keeps native compilation outside capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
        captured_result = forward(False)
        captured_deferred = _finalize_deferred(captured_result, x, weights)
    x.copy_(torch.randn_like(x) * 0.2)
    ids.copy_(ids.roll(1, dims=-1))
    graph.replay()
    torch.testing.assert_close(captured, forward(), rtol=0, atol=0)
    torch.testing.assert_close(
        captured_deferred,
        _finalize_deferred(forward(False), x, weights),
        rtol=0,
        atol=0,
    )
    saved_ids = ids.clone()
    ids.fill_(-1)
    for invalid_weight in (float("nan"), float("inf")):
        weights.fill_(invalid_weight)
        captured_result[2].fill_(1234567)
        graph.replay()
        torch.testing.assert_close(
            captured_result[2], torch.full_like(captured_result[2], -1), rtol=0, atol=0
        )
        torch.testing.assert_close(captured, torch.zeros_like(captured), rtol=0, atol=0)
        torch.testing.assert_close(
            captured_deferred, torch.zeros_like(captured_deferred), rtol=0, atol=0
        )
    ids.copy_(saved_ids)
    weights.fill_(1.0 / topk)
    captured_result[2].fill_(1234567)
    graph.replay()
    torch.testing.assert_close(
        captured_deferred,
        _finalize_deferred(forward(False), x, weights),
        rtol=0,
        atol=0,
    )
    empty = moe_apply(
        plan,
        x[:0],
        module,
        None,
        routing_staged=False,
        topk_ids=ids[:0],
        topk_weights=weights[:0],
    )
    assert empty.shape == (0, hidden)
    empty_routes, _, empty_map = moe_apply(
        plan,
        x[:0],
        module,
        None,
        routing_staged=False,
        topk_ids=ids[:0],
        topk_weights=weights[:0],
        do_finalize=False,
    )
    assert empty_routes.shape == (0, hidden) and empty_map.numel() == 0


@pytest.mark.parametrize(
    "n,k,sizes",
    [
        (256, 2048, (2, 28, 29, 32, 33, 96, 97, 128)),
        (512, 2560, (2, 14, 15, 16, 17, 32, 33, 64)),
    ],
)
def test_small_n_bf16_gemm(n, k, sizes):
    from tokenspeed_kernel_ppu.ops.gemm.striped import (
        _reduce_stripes,
        _striped_bf16_mm,
    )

    torch.manual_seed(731)
    weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    x = weight.new_empty((sizes[-1] + 1, k)).normal_()

    def warm():
        with kernel_warmup(enabled=True):
            mm(x, weight)

    def check(rows):
        out = x.new_empty((rows, n))
        assert mm(x[:rows], weight, out=out) is out
        assert capture._records[-1].kernel_name == "ppu_mm_bf16_small_n"
        torch.testing.assert_close(out, F.linear(x[:rows], weight), rtol=0, atol=0)

    capture = ShapeCapture.get()
    previous = capture.enabled
    capture.enabled = True
    try:
        assert_warmup_covers((_striped_bf16_mm, _reduce_stripes), warm, check, sizes)
    finally:
        capture.enabled = previous
        capture.clear()


def test_small_n_bf16_rejects_incompatible_storage():
    x = torch.randn(16, 2048, device="cuda", dtype=torch.bfloat16)
    weight = x.new_empty((256, 2048))
    with pytest.raises(ValueError, match="Unsupported small-N GEMM shapes"):
        mm(x, weight[:, :1024].contiguous())
    padded = x.new_empty((16, 272))
    with pytest.raises(ValueError, match="contiguous"):
        mm(x, weight, out=padded[:, :256], override="ppu_mm_bf16_small_n")


@pytest.mark.parametrize("rows,n,k", [(1, 640, 2560), (17, 2560, 160)])
def test_fp8_channel_gemm(rows, n, k):
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(rows, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn).t()
    sa, sb = torch.rand(rows, 1, device="cuda"), torch.rand(n, 1, device="cuda")
    out = torch.empty(rows, n, device="cuda", dtype=torch.bfloat16)

    def forward():
        return mm(a, b, A_scales=sa, B_scales=sb, quant="fp8", out=out, solution="ppu")

    def check(actual):
        expected = ((a.float() @ b.float()) * sa * sb.t()).bfloat16().float()
        error = actual.float() - expected
        # Native FP8 accumulation differs even with unit scales; near-zero
        # cancellation makes elementwise relative error unsuitable here.
        assert error.norm() <= 2**-8 * expected.norm()
        assert error.abs().max() <= 2**-7 * expected.abs().max()

    check(forward())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    a.copy_(torch.randn_like(a.float()).to(a.dtype))
    graph.replay()
    check(out)
    captured = out.clone()
    torch.testing.assert_close(captured, forward(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,hidden,intermediate,experts,topk,ep_rank,solution",
    [
        (17, 128, 64, 4, 2, 0, "triton"),
        (3, 128, 64, 4, 2, 0, "deep_gemm"),
        (16, 128, 64, 4, 4, 1, None),
        (4097, 128, 64, 4, 4, 1, None),
        (1, 2560, 160, 16, 10, 0, None),
        (17, 2560, 640, 128, 10, 1, None),
    ],
)
def test_bf16_moe(rows, hidden, intermediate, experts, topk, ep_rank, solution):
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = torch.nn.Module()
    w.ep_rank, w.w13_input_layout = ep_rank, "concatenated"
    w.top_k = topk
    w.w13_weight = (
        torch.randn(
            experts, 2 * intermediate, hidden, device="cuda", dtype=torch.bfloat16
        )
        * 0.02
    )
    w.w2_weight = (
        torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.bfloat16)
        * 0.02
    )
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    ids = torch.rand(rows, experts * (ep_rank + 1), device="cuda").topk(topk).indices
    scores = torch.rand(rows, topk, device="cuda").softmax(-1)
    plan = moe_plan(
        "unquant",
        activation="silu",
        routing_mode="precomputed_topk",
        hidden=hidden,
        ispp=intermediate,
        ep_size=ep_rank + 1,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=False,
        combine_order="rank",
        features=frozenset(),
        solution=solution,
    )
    assert plan["apply_kernel_name"] == (
        "deep_gemm_ppu_bf16_precomputed_moe_apply"
        if solution != "triton"
        else "ppu_bf16_precomputed_moe_apply"
    )
    expected_routes = torch.zeros(
        rows * topk, hidden, device="cuda", dtype=torch.bfloat16
    )
    for expert in range(experts):
        token, slot = torch.where(ids == expert + ep_rank * experts)
        if not token.numel():
            continue
        gate_up = x[token].float() @ w.w13_weight[expert].float().t()
        if solution != "triton":
            gate_up = gate_up.bfloat16().float()
        gate, up = gate_up.chunk(2, -1)
        mid = (F.silu(gate) * up).bfloat16()
        expected_routes[token * topk + slot] = (
            mid.float() @ w.w2_weight[expert].float().t()
        ).bfloat16()
    expected = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(topk):
        expected += (
            expected_routes.view(rows, topk, hidden)[:, slot].float()
            * scores[:, slot, None]
        )

    def forward(finalize=True):
        return moe_apply(
            plan,
            x,
            w,
            None,
            routing_staged=False,
            topk_ids=ids,
            topk_weights=scores,
            do_finalize=finalize,
        )

    actual = forward()
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0.02, atol=2e-5)
    deferred_result = forward(False)
    routes, _, expanded = deferred_result
    gathered = gather_moe_routes(routes, expanded, rows, topk, hidden)
    torch.testing.assert_close(
        gathered.flatten(0, 1), expected_routes, rtol=0.02, atol=2e-5
    )
    deferred = _finalize_deferred(deferred_result, x, scores)
    torch.testing.assert_close(deferred, actual, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
        captured_result = forward(False)
        captured_deferred = _finalize_deferred(captured_result, x, scores)
    x.mul_(2)
    ids.copy_(ids.roll(1, dims=-1))
    graph.replay()
    torch.testing.assert_close(captured, forward(), rtol=0, atol=0)
    torch.testing.assert_close(
        captured_deferred, _finalize_deferred(forward(False), x, scores), rtol=0, atol=0
    )
    saved_ids = ids.clone()
    ids.fill_(-1)
    scores.fill_(float("nan"))
    captured_result[2].fill_(1234567)
    graph.replay()
    torch.testing.assert_close(
        captured_result[2], torch.full_like(captured_result[2], -1), rtol=0, atol=0
    )
    torch.testing.assert_close(captured, torch.zeros_like(captured), rtol=0, atol=0)
    torch.testing.assert_close(
        captured_deferred, torch.zeros_like(captured_deferred), rtol=0, atol=0
    )

    ids.copy_(saved_ids)
    scores.fill_(1.0 / topk)
    captured_result[2].fill_(1234567)
    graph.replay()
    torch.testing.assert_close(
        captured_deferred, _finalize_deferred(forward(False), x, scores), rtol=0, atol=0
    )

    empty = moe_apply(
        plan,
        x[:0],
        w,
        None,
        routing_staged=False,
        topk_ids=ids[:0],
        topk_weights=scores[:0],
    )
    torch.testing.assert_close(empty, x[:0], rtol=0, atol=0)
    empty_routes, _, empty_map = moe_apply(
        plan,
        x[:0],
        w,
        None,
        routing_staged=False,
        topk_ids=ids[:0],
        topk_weights=scores[:0],
        do_finalize=False,
    )
    assert empty_routes.shape == (0, hidden) and empty_map.numel() == 0

    if rows == 17 and solution == "triton":
        plan["warmup_max_num_tokens"] = 256
        plan["warmup"](plan, w)
        with assert_no_triton_compile(
            _stage1_kernel, _stage2_kernel, _routing_kernel, _finalize_kernel
        ):
            for count in (3, 7, 8, 13, 16, 19, 33, 64, 129, 256):
                dynamic_x = x[:1].repeat(count, 1)
                dynamic_ids = ids[:1].repeat(count, 1).to(torch.int32)
                dynamic_weights = scores[:1].repeat(count, 1)
                moe_apply(
                    plan,
                    dynamic_x,
                    w,
                    None,
                    routing_staged=False,
                    topk_ids=dynamic_ids,
                    topk_weights=dynamic_weights,
                )


def test_finalize_routes_large_source_offset():
    if torch.cuda.mem_get_info()[0] < 8 * (1 << 30):
        pytest.skip("a route buffer past 2**31 BF16 elements needs 8 GiB free")
    hidden = 2560
    last_row = (1 << 31) // hidden + 1
    assert last_row * hidden > 1 << 31
    # Reserve the span, but initialize and read only the final route row.
    routes = torch.empty((last_row + 1, hidden), device="cuda", dtype=torch.bfloat16)
    reference = (torch.arange(hidden, device="cuda") % 17 - 8).to(torch.bfloat16)
    routes[-1].copy_(reference)
    inverse = torch.tensor([last_row], device="cuda", dtype=torch.int32)
    ids = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    weights = torch.full((1, 1), 0.25, device="cuda", dtype=torch.float32)
    for finalize in (True, False):
        actual = finalize_routes(routes, inverse, ids, weights, 1, finalize=finalize)
        expected = reference * 0.25 if finalize else reference
        torch.testing.assert_close(actual, expected.unsqueeze(0), rtol=0, atol=0)


def test_mxfp4_batch_sizes_do_not_compile():
    def run(rows):
        x = torch.randn(rows, 160, device="cuda", dtype=torch.bfloat16)
        quantize_mxfp4(x)
        ids = torch.zeros(rows, 2, device="cuda", dtype=torch.int32)
        inverse = torch.arange(rows * 2, device="cuda", dtype=torch.int32)
        weights = torch.ones(rows, 2, device="cuda")
        for finalize in (True, False):
            finalize_routes(
                x.repeat_interleave(2, dim=0),
                inverse,
                ids,
                weights,
                4,
                finalize=finalize,
            )

    run(1)
    with assert_no_triton_compile(_quantize_mxfp4_kernel, _finalize_kernel):
        for rows in (2, 7, 16, 17, 33):
            run(rows)
