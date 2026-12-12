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

"""DeepGEMM MegaMoE through its apply: an MXFP8 shared expert run inside its
launch, and the filler rows of a padded decode replay."""

import importlib.util
import tempfile
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

if not (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] == 10
    and importlib.util.find_spec("deep_gemm") is not None
):
    pytest.skip("DeepGEMM MegaMoE needs an SM100-family GPU", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.quantization import (
    dequantize_fp8_groups,
    fake_quantize_fp8_groups,
)
from tokenspeed_kernel.ops.activation import silu_and_mul
from tokenspeed_kernel.ops.moe import deep_gemm as mega_moe

EXPERTS, HIDDEN, INTER, TOP_K, LIMIT = 16, 2048, 512, 4, 10.0


class _Experts(nn.Module):
    """The routed MXFP4 weights and fields the MegaMoE kernel functions read."""

    def __init__(self):
        super().__init__()
        g = torch.Generator(device="cuda").manual_seed(1)

        def tensor(shape, low, high):
            return nn.Parameter(
                torch.randint(
                    low, high, shape, dtype=torch.uint8, device="cuda", generator=g
                ),
                requires_grad=False,
            )

        e, h, i = EXPERTS, HIDDEN, INTER
        self.w13_weight = tensor((e, 2 * i, h // 2), 0, 256)
        self.w13_weight_scale = tensor((e, 2 * i, h // 32), 118, 122)
        self.w2_weight = tensor((e, h, i // 2), 0, 256)
        self.w2_weight_scale = tensor((e, h, i // 32), 118, 122)
        self.tp_size = 1
        self.num_local_experts = self.num_experts = e
        self.hidden_size, self.intermediate_size, self.top_k = h, i, TOP_K
        self.swiglu_arg = type("SwigluArg", (), {"limit": LIMIT})()
        self._moe_backend_state = None


def _fp8_round_trip(x):
    """Group-32 UE8M0 E4M3 quantize and dequantize, as the input staging rounds."""
    return fake_quantize_fp8_groups(
        x, 32, power_of_two_scale=True, min_scale=1e-4 / 448
    )


def _shared_weights(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    gate_up = (torch.randn(2 * INTER, HIDDEN, device="cuda", generator=g) * 2).to(
        torch.float8_e4m3fn
    )
    down = (torch.randn(HIDDEN, INTER, device="cuda", generator=g) * 2).to(
        torch.float8_e4m3fn
    )

    def scales(rows, columns):
        return torch.randint(
            117, 121, (rows, columns), dtype=torch.uint8, device="cuda", generator=g
        )

    return gate_up, scales(2 * INTER, HIDDEN // 32), down, scales(HIDDEN, INTER // 32)


@pytest.fixture
def process_group():
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group(
            "nccl",
            init_method=f"file://{tmp}/rendezvous",
            rank=0,
            world_size=1,
            timeout=timedelta(minutes=10),
            device_id=torch.cuda.current_device(),
        )
        try:
            yield
        finally:
            dist.destroy_process_group()


def _apply(plan, w, x, weights, ids):
    return mega_moe.deep_gemm_mxfp4_mega_moe_apply(
        plan, x, w, None, weights, ids, None, None, True, False, routing_staged=False
    )


@pytest.mark.usefixtures("process_group")
def test_fused_shared_expert_adds_its_output():
    plan = {
        "persistent_max_num_tokens_per_gpu": 256,
        "process_group": None,
        "fast_math": True,
    }
    w = _Experts()
    mega_moe.deep_gemm_mxfp4_mega_moe_process_weights(plan, w)
    gate_up, gate_up_scale, down, down_scale = _shared_weights(2)
    # Reference: E4M3 inputs, BF16 gate/up as the kernel clamps them, then the
    # FP8 round trip of the activations before the down projection.
    w1 = dequantize_fp8_groups(gate_up, gate_up_scale, 32)
    w2 = dequantize_fp8_groups(down, down_scale, 32)
    g = torch.Generator(device="cuda").manual_seed(3)
    cases = []
    for tokens in (1, 64, 200):
        x = torch.randn(
            tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g
        )
        ids = torch.stack(
            [
                torch.randperm(EXPERTS, device="cuda", generator=g)[:TOP_K]
                for _ in range(tokens)
            ]
        ).int()
        weights = torch.rand(tokens, TOP_K, device="cuda", generator=g)
        routed = _apply(plan, w, x, weights, ids).clone()
        gate_up_out = (_fp8_round_trip(x) @ w1.T).bfloat16()
        activation = torch.empty(tokens, INTER, device="cuda", dtype=torch.bfloat16)
        silu_and_mul(gate_up_out, activation, limit=LIMIT)
        shared = _fp8_round_trip(activation) @ w2.T
        # Zero routing weights isolate the shared expert from the BF16 rounding
        # of a much larger routed sum.
        cases.append((x, ids, weights, torch.zeros_like(weights), routed, shared))

    assert mega_moe.fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
        plan, w, gate_up, gate_up_scale, down, down_scale
    )
    for x, ids, weights, no_routes, routed, shared in cases:
        got = _apply(plan, w, x, no_routes, ids).float()
        # The kernel re-quantizes the SwiGLU output from FP32, the reference
        # from BF16; an E4M3 code flip moves an element by up to 1/16.
        assert (got - shared).norm() / shared.norm() < 0.03
        assert (
            torch.nn.functional.cosine_similarity(
                got.flatten(), shared.flatten(), dim=0
            )
            > 0.999
        )
        both = _apply(plan, w, x, weights, ids).float()
        expected = routed.float() + shared
        assert (both - expected).norm() / expected.norm() < 0.01


@pytest.mark.usefixtures("process_group")
def test_fused_shared_expert_takes_an_empty_batch():
    # A DP rank with no local tokens still joins the MegaMoE launch.
    plan = {
        "persistent_max_num_tokens_per_gpu": 64,
        "process_group": None,
        "fast_math": True,
    }
    w = _Experts()
    mega_moe.deep_gemm_mxfp4_mega_moe_process_weights(plan, w)
    assert mega_moe.fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
        plan, w, *_shared_weights(5)
    )
    x = torch.empty(0, HIDDEN, device="cuda", dtype=torch.bfloat16)
    weights = torch.empty(0, TOP_K, device="cuda")
    ids = torch.empty(0, TOP_K, device="cuda", dtype=torch.int32)
    out = _apply(plan, w, x, weights, ids)
    torch.cuda.synchronize()
    assert out.shape == (0, HIDDEN)


@pytest.mark.usefixtures("process_group")
def test_mismatched_shared_expert_stays_unfused():
    plan = {
        "persistent_max_num_tokens_per_gpu": 64,
        "process_group": None,
        "fast_math": True,
    }
    w = _Experts()
    mega_moe.deep_gemm_mxfp4_mega_moe_process_weights(plan, w)
    gate_up, gate_up_scale, down, down_scale = _shared_weights(4)
    # Twice the routed intermediate size: not one routed expert's shape.
    wide = gate_up.repeat(2, 1), gate_up_scale.repeat(2, 1)
    before = [t.clone() for t in (*wide, down, down_scale)]
    assert not mega_moe.fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
        plan, w, *wide, down, down_scale
    )
    for tensor, original in zip((*wide, down, down_scale), before, strict=True):
        assert torch.equal(tensor.view(torch.uint8), original.view(torch.uint8))
    assert w._moe_backend_state.num_shared_experts == 0


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.usefixtures("process_group")
def test_filler_rows_get_no_routed_output(fused):
    plan = {
        "persistent_max_num_tokens_per_gpu": 256,
        "process_group": None,
        "fast_math": True,
    }
    w = _Experts()
    mega_moe.deep_gemm_mxfp4_mega_moe_process_weights(plan, w)
    if fused:
        assert mega_moe.fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
            plan, w, *_shared_weights(6)
        )
    live_requests = mega_moe.mega_moe_live_requests("cuda")
    g = torch.Generator(device="cuda").manual_seed(7)
    # (rows, live requests, padded requests): a rank with only filler, 8
    # requests of 5 rows with 3 live, and 8 requests of 25 rows with 5 live.
    for tokens, live, padded in ((16, 0, 4), (40, 3, 8), (200, 5, 8)):
        x = torch.randn(
            tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g
        )
        ids = torch.stack(
            [
                torch.randperm(EXPERTS, device="cuda", generator=g)[:TOP_K]
                for _ in range(tokens)
            ]
        ).int()
        weights = torch.rand(tokens, TOP_K, device="cuda", generator=g)
        every_row = _apply(plan, w, x, weights, ids)
        # Zero routing weights leave only the shared expert's output: zero
        # when it is not fused.
        unrouted = _apply(plan, w, x, torch.zeros_like(weights), ids)
        live_requests.copy_(torch.tensor([live, padded]))
        try:
            got = _apply(plan, w, x, weights, ids)
        finally:
            live_requests.fill_(1)
        rows = tokens * live // padded
        # The live requests' rows are unchanged; a filler row reaches no
        # routed expert.
        assert torch.equal(got[:rows], every_row[:rows])
        assert torch.equal(got[rows:], unrouted[rows:])
        if not fused:
            assert not got[rows:].any()


@pytest.mark.usefixtures("process_group")
def test_direct_staging_skips_the_staging_kernel(monkeypatch):
    """Verify direct activation and routing staging skips full staging.

    MegaMHC and the fused router write the launch's inputs into the symmetric
    buffer; MegaMoE then stages only what they did not write.
    """
    from tokenspeed_kernel.ops.moe import (
        EplbDispatch,
        moe_prepare_mega_moe_staging_buffers,
        moe_topk,
    )
    from tokenspeed_kernel.ops.moe._deep_gemm import mega_moe_stage
    from tokenspeed_kernel.ops.residual import (
        try_mhc_shifted_post_pre_norm,
        try_mhc_shifted_post_pre_norm_quantize_fp8,
    )
    from tokenspeed_kernel.thirdparty.cuda.mega_gate import (
        is_bf16_mega_gate_available,
    )
    from tokenspeed_kernel.thirdparty.cuda.mega_mhc import (
        is_mega_mhc_direct_staging_available,
    )
    from utils import assert_no_triton_compile

    if not (is_bf16_mega_gate_available() and is_mega_mhc_direct_staging_available()):
        pytest.skip("requires DeepGEMM bf16_mega_gate and mega_mhc staging targets")
    plan = {
        "persistent_max_num_tokens_per_gpu": 256,
        "process_group": None,
        "fast_math": True,
        "prepare_mega_moe_staging_buffers": (
            mega_moe.deep_gemm_mxfp4_mega_moe_apply._tokenspeed_prepare_mega_moe_staging_buffers
        ),
    }
    w = _Experts()
    mega_moe.deep_gemm_mxfp4_mega_moe_process_weights(plan, w)
    # Direct staging writes the shared expert's scales, so it needs that expert.
    assert moe_prepare_mega_moe_staging_buffers(plan, w, 8) is None
    assert mega_moe.fuse_deep_gemm_mxfp4_mega_moe_shared_expert(
        plan, w, *_shared_weights(8)
    )
    assert moe_prepare_mega_moe_staging_buffers(plan, w, 257) is None

    g = torch.Generator(device="cuda").manual_seed(9)
    tokens = 48
    mhc = {
        "x": torch.randn(
            tokens, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g
        ),
        "residual": torch.randn(
            tokens, 4, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g
        ),
        "pre": torch.rand(tokens, 4, device="cuda", generator=g),
        "post": torch.rand(tokens, 4, device="cuda", generator=g) * 2,
        "comb": torch.rand(tokens, 4, 4, device="cuda", generator=g).softmax(-2),
        "weight": torch.randn(24, 4 * HIDDEN, device="cuda", generator=g) * 0.03,
        "scale": torch.tensor([0.7, 1.1, 0.5], device="cuda"),
        "base": torch.randn(24, device="cuda", generator=g) * 0.1,
        "rms_eps": 1e-20,
        "hc_eps": 1e-6,
        "sinkhorn_iters": 20,
        "norm_weight": (
            torch.randn(HIDDEN, device="cuda", dtype=torch.bfloat16, generator=g) * 0.1
            + 1
        ),
        "norm_eps": 1e-5,
    }
    gate_weight = (
        torch.randn(EXPERTS, HIDDEN, device="cuda", generator=g) * 0.05
    ).bfloat16()
    bias = torch.randn(EXPERTS, device="cuda", generator=g) * 0.02

    def route(x, **kwargs):
        return moe_topk(
            None,
            TOP_K,
            "sqrt_softplus",
            "topk",
            True,
            1.0,
            correction_bias=bias,
            hidden_states=x,
            gate_weight=gate_weight,
            topk_weights_dtype=torch.float32,
            override="deep_gemm_bf16_mega_gate",
            **kwargs,
        )

    ref_res, ref_x, *_ = try_mhc_shifted_post_pre_norm(**mhc)
    ref_weights, ref_ids = route(ref_x)
    ref_out = _apply(plan, w, ref_x, ref_weights, ref_ids)

    def stage_activations(rows):
        buffers = moe_prepare_mega_moe_staging_buffers(plan, w, rows)
        per_row = ("x", "residual", "pre", "post", "comb")
        res, x, *_, codes, scales = try_mhc_shifted_post_pre_norm_quantize_fp8(
            **{k: v[:rows] if k in per_row else v for k, v in mhc.items()},
            y_fp8_out=buffers.x,
            y_routed_sf_out=buffers.x_sf,
            y_shared_sf_out=buffers.shared_x_sf,
            shared_sf_block_m=buffers.shared_block_m,
        )
        assert codes.data_ptr() == buffers.x.data_ptr()
        assert scales.data_ptr() == buffers.x_sf.data_ptr()
        return buffers, res, x

    def apply(buffers, x, topk_weights, topk_ids, *, routing_staged: bool, **kwargs):
        return mega_moe.deep_gemm_mxfp4_mega_moe_apply(
            plan,
            x,
            w,
            None,
            topk_weights,
            topk_ids,
            None,
            None,
            True,
            False,
            x_quantized=buffers.x_quantized,
            routing_staged=routing_staged,
            **kwargs,
        )

    # Compile the routing-only staging of this tile size first.
    warm_buffers, _, warm_x = stage_activations(17)
    apply(warm_buffers, warm_x, *route(warm_x), routing_staged=False)

    stage_calls = {"full": 0, "routing": 0}
    for name, key in (
        ("stage_mxfp4_mega_moe_inputs", "full"),
        ("stage_mega_moe_routing_inputs", "routing"),
    ):
        original = getattr(mega_moe, name)

        def tracked(*args, original=original, key=key, **kwargs):
            stage_calls[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(mega_moe, name, tracked)

    buffers, res, x = stage_activations(tokens)
    torch.testing.assert_close(res, ref_res, atol=1e-3, rtol=1e-3)
    weights, ids = route(x, out=buffers.routing_out, topk_indices_dtype=torch.int64)
    assert weights is buffers.topk_weights and ids is buffers.topk_idx
    direct = apply(buffers, x, weights, ids, routing_staged=True)
    assert stage_calls == {"full": 0, "routing": 0}
    assert (direct.float() - ref_out.float()).norm() / ref_out.float().norm() < 0.02

    # Staged routing must be the buffer's views, and EPLB maps its ids while
    # staging, so it cannot take staged routing.
    with pytest.raises(ValueError, match="symmetric buffer"):
        apply(buffers, x, weights.clone(), ids, routing_staged=True)
    eplb = EplbDispatch(
        torch.arange(EXPERTS, device="cuda", dtype=torch.int32)[:, None],
        torch.ones(EXPERTS, device="cuda", dtype=torch.int32),
        torch.zeros(EXPERTS, device="cuda", dtype=torch.int64),
        None,
    )
    live = torch.ones(tokens, device="cuda", dtype=torch.bool)
    with pytest.raises(ValueError, match="EPLB"):
        apply(
            buffers, x, weights, ids, routing_staged=True, routing_prepared=(eplb, live)
        )

    # Without staged routing only the routes are staged, and a new row count
    # of a warmed tile size compiles nothing.
    with assert_no_triton_compile(mega_moe_stage._stage_mxfp4_mega_moe_inputs_kernel):
        routed = apply(buffers, x, weights.clone(), ids.int(), routing_staged=False)
    assert stage_calls == {"full": 0, "routing": 1}
    torch.testing.assert_close(routed, direct, atol=0, rtol=0)
