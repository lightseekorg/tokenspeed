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

"""End-to-end runtime tests for NemoChonk MoE, dense MLP, and quantization."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=90, suite="runtime-1gpu")

from tokenspeed_kernel.ops.moe import moe_warmup  # noqa: E402

from tokenspeed.runtime.layers.dense.fp8 import (  # noqa: E402
    Fp8LinearMethod,
    prepare_fp8_linear_weight_scales,
)
from tokenspeed.runtime.layers.dense.unquant import (  # noqa: E402
    UnquantizedLinearMethod,
)
from tokenspeed.runtime.layers.mlp import ClampedRelu2MLP  # noqa: E402
from tokenspeed.runtime.layers.moe import (  # noqa: E402
    ShortcutLatentMoE,
    build_moe_checkpoint_loader,
)
from tokenspeed.runtime.layers.moe.types import MoELayerSpec  # noqa: E402
from tokenspeed.runtime.layers.moe.weights.mxfp4 import (  # noqa: E402
    create_mxfp4_weight_pair,
)
from tokenspeed.runtime.layers.quantization import get_quantization_config  # noqa: E402
from tokenspeed.runtime.layers.quantization.mxfp4 import (  # noqa: E402
    dequantize_mxfp4_to_bf16,
)
from tokenspeed.runtime.layers.quantization.mxfp8_mxfp4 import (  # noqa: E402
    Mxfp8Mxfp4Config,
    collect_mxfp8_linear_prefixes,
    dequantize_mxfp8_weight_to_bf16,
    mxfp8_scale_exponents,
    preprocess_mxfp8_mxfp4_weights,
    quantize_weight_to_mxfp8,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _pow2_qscale_for_weight(weight: torch.Tensor) -> torch.Tensor:
    """Create valid power-of-two FP32 1x32 qscale_weight matching Nano's checkpoint."""
    rows, cols = weight.shape
    assert cols % 32 == 0
    amax = weight.float().view(rows, cols // 32, 32).abs().amax(dim=-1)
    # Smallest power of two >= amax / 448, clamped to normal E8M0 exponents.
    raw = (amax / 448.0).clamp(min=2.0**-120)
    exp = torch.ceil(torch.log2(raw)).clamp(-126.0, 126.0)
    return torch.exp2(exp).to(torch.float32)


def _mxfp8_quant_dequant_fp32(t: torch.Tensor) -> torch.Tensor:
    """Model 1x32 MXFP8 (E4M3 + E8M0) activation quantization in plain PyTorch."""
    rows, cols = t.shape
    blocks = t.float().view(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    exp = torch.ceil(torch.log2((amax / 448.0).clamp(min=2.0**-126))).clamp(
        -127.0, 127.0
    )
    scale = torch.exp2(exp)
    finfo = torch.finfo(torch.float8_e4m3fn)
    q = (blocks / scale).clamp(finfo.min, finfo.max).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(rows, cols)


def _reference_mxfp8_mlp(
    x: torch.Tensor,
    w1_bf16: torch.Tensor,
    s1: torch.Tensor,
    w2_bf16: torch.Tensor,
    s2: torch.Tensor,
    clamp_scale: float,
) -> torch.Tensor:
    q1, e1 = quantize_weight_to_mxfp8(w1_bf16, s1)
    q2, e2 = quantize_weight_to_mxfp8(w2_bf16, s2)
    w1_deq = dequantize_mxfp8_weight_to_bf16(q1, e1).float()
    w2_deq = dequantize_mxfp8_weight_to_bf16(q2, e2).float()
    h = F.linear(_mxfp8_quant_dequant_fp32(x), w1_deq).to(x.dtype)
    h = _reference_clamped_relu2(h, clamp_scale)
    return F.linear(_mxfp8_quant_dequant_fp32(h), w2_deq).to(x.dtype)


def _reference_clamped_relu2(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    clamped = clamp_scale * torch.tanh(x.float() / clamp_scale)
    return torch.relu(clamped).square().to(x.dtype)


def _dequantize_mxfp4_3d(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            dequantize_mxfp4_to_bf16(packed[e], scales[e]).float()
            for e in range(packed.shape[0])
        ]
    )


def _reference_shortcut_latent_moe(
    routed_x: torch.Tensor,
    shared_x: torch.Tensor,
    *,
    gate_weight: torch.Tensor,
    router_biases: torch.Tensor,
    down_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    up_weight: torch.Tensor,
    w1_packed: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_packed: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_w1: torch.Tensor,
    shared_w2: torch.Tensor,
    top_k: int,
    routed_scale: float,
    bias_space: str,
    clamp_scale: float,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 1. Router (FP32 logits + logit/score bias space + unbiased sigmoid weights * 3.16)
    logits = F.linear(routed_x.float(), gate_weight.float())
    scores = torch.sigmoid(logits)
    keys = (
        logits + router_biases.float().unsqueeze(0)
        if bias_space == "logit"
        else scores + router_biases.float().unsqueeze(0)
    )
    topk_ids = torch.topk(keys, k=top_k, dim=-1, sorted=True).indices
    topk_w = scores.gather(1, topk_ids)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True) * routed_scale

    # 2. Down projection to latent space
    latent_in = F.linear(routed_x, down_weight).float()

    # 3. Dequantized non-gated ClampedRelu2 experts
    w1_deq = _dequantize_mxfp4_3d(w1_packed, w1_scale)
    w2_deq = _dequantize_mxfp4_3d(w2_packed, w2_scale)
    latent_out = torch.zeros_like(latent_in)
    for e in range(w1_deq.shape[0]):
        rows, slots = torch.where(topk_ids == e)
        if rows.numel() == 0:
            continue
        h = F.linear(latent_in[rows], w1_deq[e])
        h = _reference_clamped_relu2(h, clamp_scale)
        y = F.linear(h, w2_deq[e])
        latent_out.index_add_(0, rows, y * topk_w[rows, slots].unsqueeze(-1))

    # 4. Latent RMSNorm + up projection
    rms = torch.rsqrt(latent_out.pow(2).mean(dim=-1, keepdim=True) + rms_norm_eps)
    normed = (latent_out * rms * norm_weight.float()).to(routed_x.dtype)
    routed_out = F.linear(normed, up_weight)

    # 5. Shared expert (non-gated ClampedRelu2 MLP on post-mixer read)
    sh = F.linear(shared_x, shared_w1)
    sh = _reference_clamped_relu2(sh, clamp_scale)
    shared_out = F.linear(sh, shared_w2)
    return routed_out, shared_out


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp(min=1e-12)
    ).item()


def test_non_gated_mxfp4_weight_pair_and_checkpoint_loader() -> None:
    spec = MoELayerSpec(
        top_k=4,
        num_experts=8,
        num_local_experts=4,
        hidden_size=256,
        intermediate_size=256,
        activation="clamped_relu2",
        tp_rank=1,
        tp_size=2,
        ep_rank=1,
        ep_size=2,
    )
    assert not spec.gated
    layer = torch.nn.Module()
    create_mxfp4_weight_pair(spec, layer, solution="flashinfer_cutedsl")
    assert layer.w13_weight.shape == (4, 128, 128)
    assert layer.w13_weight_scale.shape == (4, 128, 8)
    assert layer.w2_weight.shape == (4, 256, 64)
    assert layer.w2_weight_scale.shape == (4, 256, 4)

    holder = torch.nn.Module()
    holder.experts = layer
    loader = build_moe_checkpoint_loader(
        params_dict=dict(holder.named_parameters()),
        expert_schema=ShortcutLatentMoE.expert_checkpoint_schema(),
        num_experts=8,
        ep_rank=1,
        ep_size=2,
    )
    # Global expert 5 -> local slot 1 on ep_rank=1, tp_rank=1 takes rows [128:256].
    w1_full = torch.randint(0, 256, (256, 128), dtype=torch.uint8)
    w1_s_full = torch.randint(120, 126, (256, 8), dtype=torch.uint8)
    w2_full = torch.randint(0, 256, (256, 128), dtype=torch.uint8)
    w2_s_full = torch.randint(120, 126, (256, 8), dtype=torch.uint8)

    loader.load("experts.5.w1.weight", w1_full)
    loader.load("experts.5.w1.weight_scale", w1_s_full)
    loader.load("experts.5.w2.weight", w2_full)
    loader.load("experts.5.w2.weight_scale", w2_s_full)

    assert torch.equal(layer.w13_weight[1], w1_full[128:256])
    assert torch.equal(layer.w13_weight_scale[1], w1_s_full[128:256])
    assert torch.equal(layer.w2_weight[1], w2_full[:, 64:128])
    assert torch.equal(layer.w2_weight_scale[1], w2_s_full[:, 4:8])


def test_shortcut_latent_moe_requires_router_biases() -> None:
    """Without router_biases the route would leave the sigmoid top-k path."""
    with pytest.raises(NotImplementedError, match="router_biases"):
        ShortcutLatentMoE(
            hidden_size=64,
            latent_size=32,
            moe_intermediate_size=32,
            shared_intermediate_size=0,
            num_experts=8,
            top_k=2,
            routed_scaling_factor=1.0,
            router_bias_space="score",
            use_load_balancing_bias=False,
            clamp_scale=16.0,
            rms_norm_eps=1e-5,
            layer_index=0,
            moe_tp_rank=0,
            moe_tp_size=1,
            moe_ep_rank=0,
            moe_ep_size=1,
            moe_tp_ep_group=None,
            shared_tp_rank=0,
            shared_tp_size=1,
            shared_tp_group=None,
            reduce_routed_results=False,
            reduce_shared_results=False,
            quant_config=None,
            prefix="layers.0.mlp",
        )


def test_shortcut_latent_moe_requires_a_latent_reducer_when_sharded() -> None:
    """routed_expert_norm needs the summed latent, so sharded experts without
    reduce_routed_results or latent_reduce are refused."""
    with pytest.raises(ValueError, match="need reduce_routed_results or latent_reduce"):
        ShortcutLatentMoE(
            hidden_size=64,
            latent_size=32,
            moe_intermediate_size=32,
            shared_intermediate_size=0,
            num_experts=8,
            top_k=2,
            routed_scaling_factor=1.0,
            router_bias_space="score",
            use_load_balancing_bias=True,
            clamp_scale=16.0,
            rms_norm_eps=1e-5,
            layer_index=0,
            moe_tp_rank=0,
            moe_tp_size=1,
            moe_ep_rank=0,
            moe_ep_size=2,
            moe_tp_ep_group=None,
            shared_tp_rank=0,
            shared_tp_size=1,
            shared_tp_group=None,
            reduce_routed_results=False,
            reduce_shared_results=False,
            quant_config=None,
            prefix="layers.0.mlp",
        )


def test_mxfp8_e8m0_byte_zero_decodes_to_two_to_the_minus_127() -> None:
    """E8M0 byte 0 is the scale 2**-127, not zero: an all-zero block quantizes
    and dequantizes to zeros instead of NaN, next to an ordinary block."""
    weight = torch.zeros(1, 64, dtype=torch.bfloat16)
    weight[0, 32:] = torch.linspace(-1.0, 1.0, 32, dtype=torch.bfloat16)
    e8m0 = torch.tensor([[0, 127]], dtype=torch.uint8)  # 2**-127 and 1.0
    qweight, scale = quantize_weight_to_mxfp8(weight, e8m0)
    assert torch.equal(scale, e8m0)
    assert torch.isfinite(qweight.float()).all()
    assert torch.equal(qweight[0, :32].float(), torch.zeros(32))
    dequant = dequantize_mxfp8_weight_to_bf16(qweight, e8m0)
    assert torch.isfinite(dequant.float()).all()
    assert torch.equal(dequant[0, :32], weight[0, :32])
    torch.testing.assert_close(dequant[0, 32:], weight[0, 32:], atol=0.07, rtol=0.07)


def test_mxfp8_e8m0_byte_255_fails_the_load() -> None:
    """E8M0 byte 255 is NaN; both weight helpers refuse it instead of decoding
    an infinity."""
    weight = torch.ones(1, 32, dtype=torch.bfloat16)
    nan_scale = torch.tensor([[255]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="byte 255 is NaN"):
        quantize_weight_to_mxfp8(weight, nan_scale)
    with pytest.raises(ValueError, match="byte 255 is NaN"):
        dequantize_mxfp8_weight_to_bf16(
            torch.ones(1, 32, dtype=torch.float8_e4m3fn), nan_scale
        )


def test_mxfp8_mxfp4_config_and_registry() -> None:
    assert get_quantization_config("mxfp8_mxfp4") is Mxfp8Mxfp4Config
    assert (
        Mxfp8Mxfp4Config.override_quantization_method(
            {"quant_method": "mxfp8", "moe_quant_algo": "MXFP4"}, None
        )
        == "mxfp8_mxfp4"
    )
    assert (
        Mxfp8Mxfp4Config.override_quantization_method(
            {"quant_method": "bf16_mxfp4"}, None
        )
        == "mxfp8_mxfp4"
    )

    bf16_cfg = Mxfp8Mxfp4Config(linear_quant="bf16")
    assert bf16_cfg.moe_weight_dtype("layers.5.mlp") == "mxfp4"
    assert isinstance(
        bf16_cfg.get_quant_method(torch.nn.Module(), "layers.1.mlp.w1"),
        UnquantizedLinearMethod,
    )

    mxfp8_cfg = Mxfp8Mxfp4Config(
        linear_quant="mxfp8",
        exclude_modules=[
            "*routed_expert_down_proj",
            "*routed_expert_up_proj",
            "*lm_head",
        ],
    )
    assert mxfp8_cfg.moe_weight_dtype("layers.5.mlp") == "mxfp4"
    assert isinstance(
        mxfp8_cfg.get_quant_method(torch.nn.Module(), "layers.1.mlp.w1"),
        Fp8LinearMethod,
    )
    assert isinstance(
        mxfp8_cfg.get_quant_method(
            torch.nn.Module(), "layers.5.mlp.routed_expert_down_proj"
        ),
        UnquantizedLinearMethod,
    )


def test_cuda_qscale_validation_fails_the_load() -> None:
    """On CUDA an invalid scale is a device-side assert, not a silent truncation.

    Run in a subprocess: a device-side assert poisons the CUDA context.
    """
    code = (
        "import torch\n"
        "from tokenspeed.runtime.layers.quantization.mxfp8_mxfp4 import "
        "mxfp8_scale_exponents\n"
        "mxfp8_scale_exponents(torch.tensor([[1.5]], device='cuda'))\n"
        "torch.cuda.synchronize()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode != 0, result.stdout + result.stderr


def test_qscale_weight_conversion_without_cuda_host_sync() -> None:
    # CPU validation catches non-power-of-two and out-of-range scales.
    with pytest.raises(ValueError, match="powers of 2"):
        mxfp8_scale_exponents(torch.tensor([[1.5]], dtype=torch.float32))
    with pytest.raises(ValueError, match="E8M0"):
        mxfp8_scale_exponents(torch.tensor([[0.0]], dtype=torch.float32))

    torch.manual_seed(11)
    w_bf16 = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    qscale = _pow2_qscale_for_weight(w_bf16)

    # Verify zero host syncs on CUDA when converting weight + qscale_weight.
    torch.cuda.synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        qweight, e8m0 = quantize_weight_to_mxfp8(w_bf16, qscale)
        stream_a = list(
            preprocess_mxfp8_mxfp4_weights(
                [
                    ("mlp.w1.weight", w_bf16),
                    ("mlp.w1.qscale_weight", qscale),
                    ("mlp.w1.qscale_act", torch.ones(1, device="cuda")),
                    ("mlp.w2.qscale_weight", qscale),
                    ("mlp.w2.weight", w_bf16),
                ],
                Mxfp8Mxfp4Config(linear_quant="mxfp8"),
                mxfp8_modules={"mlp.w1", "mlp.w2"},
            )
        )
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    assert qweight.dtype == torch.float8_e4m3fn
    assert e8m0.dtype == torch.uint8
    deq = dequantize_mxfp8_weight_to_bf16(qweight, e8m0)
    assert _rel_l2(deq, w_bf16) < 0.03

    out_map = dict(stream_a)
    assert set(out_map.keys()) == {
        "mlp.w1.weight",
        "mlp.w1.weight_scale_inv",
        "mlp.w2.weight",
        "mlp.w2.weight_scale_inv",
    }
    assert torch.equal(
        out_map["mlp.w1.weight"].view(torch.uint8), qweight.view(torch.uint8)
    )
    assert torch.equal(out_map["mlp.w1.weight_scale_inv"], e8m0)
    assert torch.equal(
        out_map["mlp.w2.weight"].view(torch.uint8), qweight.view(torch.uint8)
    )
    assert torch.equal(out_map["mlp.w2.weight_scale_inv"], e8m0)


def test_qscale_weight_conversion_copies_the_tensor_that_waits() -> None:
    """A stream owns each tensor only until the next one is requested."""
    torch.manual_seed(13)
    w_bf16 = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    qscale = _pow2_qscale_for_weight(w_bf16)
    qweight, e8m0 = quantize_weight_to_mxfp8(w_bf16, qscale)

    def stream():
        # w1: weight before its scale; w2: scale before its weight.
        for name, tensor in (
            ("mlp.w1.weight", w_bf16),
            ("mlp.w1.qscale_weight", qscale),
            ("mlp.w2.qscale_weight", qscale),
            ("mlp.w2.weight", w_bf16),
        ):
            reused = tensor.clone()
            yield name, reused
            # The stream reuses the memory. One is a valid scale and weight,
            # so a missing copy fails the comparison, not a device assert.
            reused.fill_(1)

    out_map = {
        name: tensor.clone()
        for name, tensor in preprocess_mxfp8_mxfp4_weights(
            stream(),
            Mxfp8Mxfp4Config(linear_quant="mxfp8"),
            mxfp8_modules={"mlp.w1", "mlp.w2"},
        )
    }

    for module in ("mlp.w1", "mlp.w2"):
        assert torch.equal(
            out_map[f"{module}.weight"].view(torch.uint8), qweight.view(torch.uint8)
        )
        assert torch.equal(out_map[f"{module}.weight_scale_inv"], e8m0)


@pytest.mark.parametrize("linear_quant", ["bf16", "mxfp8"])
def test_clamped_relu2_mlp_matches_reference(linear_quant: str) -> None:
    hidden, intermediate, clamp_scale = 256, 512, 16.0
    quant_config = Mxfp8Mxfp4Config(linear_quant=linear_quant)
    mlp = ClampedRelu2MLP(
        hidden_size=hidden,
        intermediate_size=intermediate,
        clamp_scale=clamp_scale,
        tp_rank=0,
        tp_size=1,
        tp_group=None,
        reduce_results=False,
        quant_config=quant_config,
        prefix="mlp",
        params_dtype=torch.bfloat16,
    ).cuda()

    torch.manual_seed(77)
    w1_bf16 = (
        torch.randn(intermediate, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    w2_bf16 = (
        torch.randn(hidden, intermediate, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    s1 = _pow2_qscale_for_weight(w1_bf16)
    s2 = _pow2_qscale_for_weight(w2_bf16)

    mxfp8_mods = collect_mxfp8_linear_prefixes(mlp)
    raw_stream = [
        ("w1.weight", w1_bf16),
        ("w1.qscale_weight", s1),
        ("w2.weight", w2_bf16),
        ("w2.qscale_weight", s2),
    ]
    params = dict(mlp.named_parameters())
    for name, tensor in preprocess_mxfp8_mxfp4_weights(
        raw_stream, quant_config, mxfp8_modules=mxfp8_mods
    ):
        param = params[name]
        param.weight_loader(param, tensor)
    for mod in mlp.modules():
        qm = getattr(mod, "quant_method", None)
        if qm is not None:
            qm.process_weights_after_loading(mod)
    prepare_fp8_linear_weight_scales(mlp)

    x = torch.randn(32, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
    actual = mlp(x)
    ref_bf16 = F.linear(
        _reference_clamped_relu2(F.linear(x, w1_bf16), clamp_scale), w2_bf16
    )
    if linear_quant == "bf16":
        assert _rel_l2(actual, ref_bf16) < 0.005
    else:
        ref_mxfp8 = _reference_mxfp8_mlp(x, w1_bf16, s1, w2_bf16, s2, clamp_scale)
        assert _rel_l2(actual, ref_mxfp8) < 0.015
        assert _rel_l2(actual, ref_bf16) < 0.08


@pytest.mark.parametrize(
    "linear_quant,bias_space,ep_size",
    [
        ("bf16", "logit", 1),
        ("mxfp8", "score", 1),
        ("bf16", "logit", 2),
        ("mxfp8", "score", 2),
    ],
)
def test_shortcut_latent_moe_end_to_end(
    linear_quant: str, bias_space: str, ep_size: int
) -> None:
    """Real ShortcutLatentMoE end-to-end vs plain-PyTorch dequantized reference."""
    hidden = 512
    latent = 256
    moe_inter = 256
    shared_inter = 256
    num_experts = 16
    top_k = 4
    routed_scale = 3.16
    clamp_scale = 16.0
    rms_eps = 1e-5

    quant_config = Mxfp8Mxfp4Config(
        linear_quant=linear_quant,
        exclude_modules=["*routed_expert_down_proj", "*routed_expert_up_proj"],
    )

    torch.manual_seed(123 + ep_size)
    gate_w = torch.randn(num_experts, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    router_biases = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.5
    down_w = torch.randn(latent, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    norm_w = torch.ones(latent, device="cuda", dtype=torch.bfloat16) + (
        torch.randn(latent, device="cuda", dtype=torch.bfloat16) * 0.05
    )
    up_w = torch.randn(hidden, latent, device="cuda", dtype=torch.bfloat16) * 0.1
    w1_packed = torch.randint(
        0, 256, (num_experts, moe_inter, latent // 2), dtype=torch.uint8, device="cuda"
    )
    w1_scale = torch.randint(
        121,
        125,
        (num_experts, moe_inter, latent // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    w2_packed = torch.randint(
        0, 256, (num_experts, latent, moe_inter // 2), dtype=torch.uint8, device="cuda"
    )
    w2_scale = torch.randint(
        121,
        125,
        (num_experts, latent, moe_inter // 32),
        dtype=torch.uint8,
        device="cuda",
    )
    shared_w1 = (
        torch.randn(shared_inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    shared_w2 = (
        torch.randn(hidden, shared_inter, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    shared_s1 = _pow2_qscale_for_weight(shared_w1)
    shared_s2 = _pow2_qscale_for_weight(shared_w2)

    # Build one real ShortcutLatentMoE per EP rank and verify the reduced output.
    ranks: list[ShortcutLatentMoE] = []
    for ep_rank in range(ep_size):
        mod = ShortcutLatentMoE(
            hidden_size=hidden,
            latent_size=latent,
            moe_intermediate_size=moe_inter,
            shared_intermediate_size=shared_inter,
            num_experts=num_experts,
            top_k=top_k,
            routed_scaling_factor=routed_scale,
            router_bias_space=bias_space,
            use_load_balancing_bias=True,
            clamp_scale=clamp_scale,
            rms_norm_eps=rms_eps,
            layer_index=0,
            moe_tp_rank=0,
            moe_tp_size=1,
            moe_ep_rank=ep_rank,
            moe_ep_size=ep_size,
            moe_tp_ep_group=None,
            shared_tp_rank=0,
            shared_tp_size=1,
            shared_tp_group=None,
            reduce_routed_results=False,
            reduce_shared_results=False,
            quant_config=quant_config,
            prefix="layers.5.mlp",
            params_dtype=torch.bfloat16,
            # Replaced per batch below by the simulated EP all-reduce.
            latent_reduce=(lambda partial: partial) if ep_size > 1 else None,
        ).cuda()

        # Verify latent projections stay BF16 while shared_experts follows linear_quant.
        assert isinstance(
            mod.routed_expert_down_proj.quant_method, UnquantizedLinearMethod
        )
        assert isinstance(
            mod.routed_expert_up_proj.quant_method, UnquantizedLinearMethod
        )
        expected_shared_cls = (
            Fp8LinearMethod if linear_quant == "mxfp8" else UnquantizedLinearMethod
        )
        assert isinstance(mod.shared_experts.w1.quant_method, expected_shared_cls)

        params = dict(mod.named_parameters())
        moe_loader = build_moe_checkpoint_loader(
            params_dict=params,
            expert_schema=ShortcutLatentMoE.expert_checkpoint_schema(),
            num_experts=num_experts,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
        raw_stream: list[tuple[str, torch.Tensor]] = [
            ("gate.weight", gate_w),
            ("router_biases", router_biases),
            ("routed_expert_down_proj.weight", down_w),
            ("routed_expert_norm.weight", norm_w),
            ("routed_expert_up_proj.weight", up_w),
            ("shared_experts.w1.weight", shared_w1),
            ("shared_experts.w1.qscale_weight", shared_s1),
            ("shared_experts.w2.weight", shared_w2),
            ("shared_experts.w2.qscale_weight", shared_s2),
        ]
        for e in range(num_experts):
            raw_stream.extend(
                [
                    (f"experts.{e}.w1.weight", w1_packed[e]),
                    (f"experts.{e}.w1.weight_scale", w1_scale[e]),
                    (f"experts.{e}.w2.weight", w2_packed[e]),
                    (f"experts.{e}.w2.weight_scale", w2_scale[e]),
                ]
            )

        mxfp8_mods = collect_mxfp8_linear_prefixes(mod)
        for name, tensor in preprocess_mxfp8_mxfp4_weights(
            raw_stream, quant_config, mxfp8_modules=mxfp8_mods
        ):
            if moe_loader.is_expert_checkpoint_weight(name):
                if moe_loader.matches(name):
                    moe_loader.load(name, tensor)
                continue
            param = params[name]
            weight_loader = getattr(param, "weight_loader", None)
            if weight_loader is not None:
                weight_loader(param, tensor)
            else:
                param.data.copy_(tensor)

        mod.experts.process_weights_after_loading(mod.experts)
        for sub in mod.modules():
            qm = getattr(sub, "quant_method", None)
            if qm is not None:
                qm.process_weights_after_loading(sub)
        prepare_fp8_linear_weight_scales(mod)
        moe_warmup(mod.experts.plan, mod.experts, max_num_tokens=1030)
        ranks.append(mod)

    # Test distinct pre-mixer (routed) and post-mixer (shared) inputs across 1024 boundary.
    token_counts = (16, 1025) if ep_size == 1 else (16,)
    for tokens in token_counts:
        routed_x = (
            torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
        )
        shared_x = (
            torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
        )
        ref_routed, ref_shared = _reference_shortcut_latent_moe(
            routed_x,
            shared_x,
            gate_weight=gate_w,
            router_biases=router_biases,
            down_weight=down_w,
            norm_weight=norm_w,
            up_weight=up_w,
            w1_packed=w1_packed,
            w1_scale=w1_scale,
            w2_packed=w2_packed,
            w2_scale=w2_scale,
            shared_w1=shared_w1,
            shared_w2=shared_w2,
            top_k=top_k,
            routed_scale=routed_scale,
            bias_space=bias_space,
            clamp_scale=clamp_scale,
            rms_norm_eps=rms_eps,
        )

        if ep_size == 1:
            actual_routed = ranks[0].forward_routed(routed_x)
            actual_shared = ranks[0].forward_shared(shared_x)
            both_routed, both_shared = ranks[0](routed_x, shared_x)
            if tokens > 1024 and torch.cuda.get_device_capability() == (10, 3):
                # Deterministic non-fused finalize above 1024 tokens on SM103.
                assert torch.equal(both_routed, actual_routed)
            else:
                # Fused atomic finalize differs at most by BF16 accumulation order.
                assert _rel_l2(both_routed, actual_routed) < 0.005
            assert torch.equal(both_shared, actual_shared)
        else:
            # Simulate EP all-reduce at latent width before norm + up_proj.
            latent_sum = torch.zeros(
                (tokens, latent), device="cuda", dtype=torch.float32
            )
            for mod in ranks:
                router_logits = mod._compute_router_logits(routed_x)
                topk_output = mod.topk(routed_x, router_logits)
                routed_in, _ = mod.routed_expert_down_proj(routed_x)
                latent_sum += mod.experts(
                    hidden_states=routed_in,
                    topk_output=topk_output,
                    num_global_tokens=tokens,
                    max_num_tokens_per_gpu=tokens,
                    routing_staged=False,
                ).float()
            # forward_routed reduces through latent_reduce before the norm.
            ranks[0].latent_reduce = lambda partial: latent_sum.to(partial.dtype)
            actual_routed = ranks[0].forward_routed(routed_x)
            actual_shared = ranks[0].forward_shared(shared_x)

        assert _rel_l2(actual_routed, ref_routed) < 0.06
        if linear_quant == "bf16":
            assert _rel_l2(actual_shared, ref_shared) < 0.005
        else:
            ref_shared_mxfp8 = _reference_mxfp8_mlp(
                shared_x, shared_w1, shared_s1, shared_w2, shared_s2, clamp_scale
            )
            assert _rel_l2(actual_shared, ref_shared_mxfp8) < 0.015
            assert _rel_l2(actual_shared, ref_shared) < 0.08


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
