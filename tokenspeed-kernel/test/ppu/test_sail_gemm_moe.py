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

"""PPU expert routing, BF16 and MXFP4 MoE, and channelwise FP8 GEMM."""

from functools import partial

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from tokenspeed_kernel.ops.activation.triton import moe_finalize_gate_add
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights, moe_topk
from tokenspeed_kernel.ops.moe._triton.bf16 import _stage1_kernel, _stage2_kernel
from tokenspeed_kernel.ops.moe._triton.common import _routing_kernel
from tokenspeed_kernel.ops.moe.routed_norm import gather_moe_routes
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.moe.mxfp4 import (
        _quantize_mxfp4_kernel,
        quantize_mxfp4,
    )
    from tokenspeed_kernel_ppu.ops.moe.routing import (
        _finalize_kernel,
        _local_route_ids_kernel,
        finalize_routes,
        local_route_ids,
    )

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
    """Keep reference weights intact while the backend prepares its local shard."""

    def __init__(
        self,
        hidden,
        intermediate,
        experts,
        ep_rank,
        *,
        mxfp4=True,
        topk=None,
        ep_size=None,
    ):
        super().__init__()
        self.ep_rank = ep_rank
        self.hidden_size = hidden
        self.ep_size = ep_size
        self.num_experts = experts
        self.top_k = topk
        self.w13_input_layout = "concatenated"
        self.mxfp4 = mxfp4
        # DeepEP compares the combined result against all experts. A local
        # plan only sees the experts owned by this rank.
        self.offset = 0 if ep_size is not None else ep_rank * experts
        self.reference = {}
        packed = partial(torch.randint, device="cuda", dtype=torch.uint8)
        for name, out_dim, in_dim in (
            ("w13_weight", 2 * intermediate, hidden),
            ("w2_weight", hidden, intermediate),
        ):
            if mxfp4:
                self.reference[name] = packed(0, 256, (experts, out_dim, in_dim // 2))
                self.reference[name + "_scale"] = packed(
                    119, 122, (experts, out_dim, in_dim // 32)
                )
            else:
                shape = (experts, out_dim, in_dim)
                self.reference[name] = (
                    torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
                )
        for name, full in self.reference.items():
            shard = full if ep_size is None else full.chunk(ep_size)[ep_rank]
            self.register_parameter(
                name, torch.nn.Parameter(shard.clone(), requires_grad=False)
            )

    def _weight(self, name, expert):
        value = self.reference[name][expert]
        if self.mxfp4:
            return dequantize_mxfp4(value, self.reference[name + "_scale"][expert])
        return value.float()

    def expected(self, x, ids, scores, *, fused_gate):
        routes = x.new_zeros((ids.numel(), x.shape[1]))
        inputs = _roundtrip(x) if self.mxfp4 else x.float()
        for expert in range(self.num_experts):
            rows, slots = torch.where(ids == expert + self.offset)
            if not rows.numel():
                continue
            gate_up = inputs[rows] @ self._weight("w13_weight", expert).t()
            if not fused_gate:
                gate_up = gate_up.bfloat16().float()
            gate, up = gate_up.chunk(2, -1)
            mid = F.silu(gate) * up
            mid = _roundtrip(mid) if self.mxfp4 else mid.bfloat16().float()
            down = mid @ self._weight("w2_weight", expert).t()
            routes[rows * ids.shape[1] + slots] = down.bfloat16()
        weighted = routes.view(*ids.shape, x.shape[1]).float() * scores[..., None]
        total = torch.zeros_like(x, dtype=torch.float32)
        for slot in range(ids.shape[1]):
            total += weighted[:, slot]
        return total.bfloat16(), routes


def _plan(
    hidden, intermediate, solution, *, mxfp4=True, features=frozenset(), **options
):
    return moe_plan(
        "mxfp4" if mxfp4 else "unquant",
        activation="silu",
        routing_mode="precomputed_topk",
        hidden=hidden,
        ispp=intermediate,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        internal_activation_dtype="mxfp4" if mxfp4 else "input",
        activation_scale_calculation_mode="ceil" if mxfp4 else None,
        fast_math=False,
        combine_order="rank",
        features=features,
        solution=solution,
        **options,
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
    _check_moe(rows, hidden, intermediate, experts, topk, ep_rank, solution, mxfp4=True)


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
    _check_moe(
        rows, hidden, intermediate, experts, topk, ep_rank, solution, mxfp4=False
    )


def _check_moe(rows, hidden, intermediate, experts, topk, ep_rank, solution, *, mxfp4):
    torch.manual_seed(731)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = Experts(hidden, intermediate, experts, ep_rank, mxfp4=mxfp4, topk=topk)
    plan = _plan(
        hidden,
        intermediate,
        solution,
        mxfp4=mxfp4,
        ep_size=None if mxfp4 else ep_rank + 1,
    )
    if mxfp4:
        assert plan["apply_kernel_name"] == "ppu_mxfp4_precomputed_moe_apply"
        moe_process_weights(plan, w)
        rtol, atol = 0.025, 0.003
    else:
        assert plan["apply_kernel_name"] == (
            "ppu_bf16_precomputed_moe_apply"
            if solution == "triton"
            else "deep_gemm_ppu_bf16_precomputed_moe_apply"
        )
        rtol, atol = 0.02, 2e-5
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * (
        0.2 if mxfp4 else 0.1
    )
    ids = torch.rand(rows, experts * (ep_rank + 1), device="cuda").topk(topk).indices
    scores = torch.rand(rows, topk, device="cuda").softmax(-1)
    _check_routes(plan, w, x, ids, scores, rtol=rtol, atol=atol)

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


def _check_routes(plan, module, x, ids, weights, *, rtol, atol):
    expected, expected_routes = module.expected(
        x,
        ids,
        weights,
        fused_gate=plan["apply_kernel_name"] == "ppu_bf16_precomputed_moe_apply",
    )
    rows, hidden = x.shape
    topk = ids.shape[1]

    def forward(finalize=True, *, size=rows):
        return moe_apply(
            plan,
            x[:size],
            module,
            None,
            routing_staged=False,
            topk_ids=ids[:size],
            topk_weights=weights[:size],
            do_finalize=finalize,
        )

    actual = forward()
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    deferred_result = forward(False)
    routes, _, expanded = deferred_result
    gathered = gather_moe_routes(routes, expanded, rows, topk, hidden)
    torch.testing.assert_close(
        gathered.flatten(0, 1), expected_routes, rtol=rtol, atol=atol
    )
    if module.mxfp4:
        torch.testing.assert_close(expanded >= 0, (ids >= module.offset).flatten())
    deferred = _finalize_deferred(deferred_result, x, weights)
    torch.testing.assert_close(deferred, actual, rtol=0, atol=0)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
        captured_result = forward(False)
        captured_deferred = _finalize_deferred(captured_result, x, weights)

    def check_replay():
        graph.replay()
        torch.testing.assert_close(
            captured_deferred,
            _finalize_deferred(forward(False), x, weights),
            rtol=0,
            atol=0,
        )

    if module.mxfp4:
        x.copy_(torch.randn_like(x) * 0.2)
        invalid_weights = (float("nan"), float("inf"))
    else:
        x.mul_(2)
        invalid_weights = (float("nan"),)
    ids.copy_(ids.roll(1, dims=-1))
    check_replay()
    torch.testing.assert_close(captured, forward(), rtol=0, atol=0)
    saved_ids = ids.clone()
    ids.fill_(-1)
    for invalid_weight in invalid_weights:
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
    check_replay()
    torch.testing.assert_close(forward(size=0), x[:0], rtol=0, atol=0)
    empty_routes, _, empty_map = forward(False, size=0)
    assert empty_routes.shape == (0, hidden) and empty_map.numel() == 0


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


@pytest.mark.parametrize(
    "dtype,offset,experts",
    [(torch.int32, 0, 256), (torch.int64, 64, 64), (torch.int32, 192, 64)],
)
def test_local_routes_match_native_expression_and_reuse_rows(dtype, offset, experts):
    torch.manual_seed(123)
    ids = torch.randint(-8, 270, (4097, 16), dtype=dtype, device="cuda")

    def check(rows, stride):
        source = ids[:rows, ::stride][:, :8]
        x = source.to(torch.int32) - offset
        expected = torch.where((x >= 0) & (x < experts), x, -1)
        actual = local_route_ids(source, offset, experts)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    check(4, 1)
    with assert_no_triton_compile(_local_route_ids_kernel):
        for n in (0, 1, 2, 5, 8, 17, 129, 4097):
            for stride in (1, 2):
                check(n, stride)


def test_local_routes_source_offset_exceeds_int32():
    stride = 2**31 + 17
    source = torch.empty_strided((2, 1), (stride, 1), dtype=torch.int32, device="cuda")
    source[0, 0] = 3
    source[1, 0] = 9
    expected = torch.tensor([[-1], [5]], dtype=torch.int32, device="cuda")
    torch.testing.assert_close(local_route_ids(source, 4, 8), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,experts,k,id_dtype",
    [
        (63, 255, 7, torch.int32),
        (256, 256, 8, torch.int64),
        (257, 256, 8, torch.int64),
    ],
)
def test_ppu_bf16_compact_routes_match_full_width(rows, experts, k, id_dtype):
    logits = torch.randn(rows, experts, dtype=torch.bfloat16, device="cuda")
    logits[0].zero_()
    logits[0, ::2] = -0.0
    logits[1].fill_(-2.0)
    logits[1, ::3] = -float("inf")
    logits[1, -1] = -2.0 + torch.finfo(torch.bfloat16).eps  # Next BF16 above -2.

    def select(scores):
        return moe_topk(
            scores,
            k,
            score_function="softmax",
            selection_method="topk",
            renormalize=True,
            routed_scaling_factor=1.0,
            topk_indices_dtype=id_dtype,
            solution="triton",
        )

    expected_weights, expected_ids = select(logits.float())
    weights, ids = select(logits)
    assert torch.equal(ids, expected_ids)
    assert torch.equal(weights.view(torch.int32), expected_weights.view(torch.int32))
    assert torch.equal(ids[0], torch.arange(k, device="cuda", dtype=id_dtype))
