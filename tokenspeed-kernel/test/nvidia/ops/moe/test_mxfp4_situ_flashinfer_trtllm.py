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

"""FlashInfer TRTLLM-Gen hybrid-routing SiTU MoE vs the portable K3 reference.

Exercises the full in-repo chain -- the weight preprocessor (concatenated
[gate|up] loader layout -> shuffled TRTLLM [up|gate]) and the registered
apply -- against ``torch_moe_experts`` on the same MXFP4 weights, with the
kernel's MXFP8 GEMM inputs. SiTU inputs are large enough that the SiTU cap
binds, so a SwiGLU result fails the comparison.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.activation import torch_situ_and_mul
from tokenspeed_kernel.numerics.torch.moe import (
    DequantizedExperts,
    dequantize_mxfp4,
    torch_moe_experts,
)
from tokenspeed_kernel.numerics.torch.quantization import (
    fake_quantize_block_scaled_mxfp8,
)
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from utils import kernel_supported, make_mxfp4_moe_weights

NUM_EXPERTS = 8
TOP_K = 2
HIDDEN = 256  # multiple of 256: no hidden padding path
ISPP = 128  # multiple of 128: no intermediate padding path
SITU_BETA = 4.0  # K3 activation_situ_beta
SITU_LINEAR_BETA = 25.0  # K3 activation_situ_linear_beta
ROUTING_SCALE = 1.25
SWIGLU_INPUT_SCALE = 0.2
# fc1 outputs reach several times SITU_BETA, so the SiTU cap binds.
SITU_INPUT_SCALE = 16.0
# Output and row relative L2 errors; SM107 measures at most 2.6e-3 and 2.4e-2.
SITU_REL_L2 = 1e-2
SITU_ROW_REL_L2 = 1e-1


requires_flashinfer_situ = pytest.mark.skipif(
    not kernel_supported("flashinfer_trtllm_mxfp4_situ_moe_apply"),
    reason="requires the FlashInfer TRTLLM-Gen MXFP4 SiTU MoE kernel",
)
requires_flashinfer_swiglu = pytest.mark.skipif(
    not kernel_supported("flashinfer_trtllm_mxfp4_moe_apply"),
    reason="requires the FlashInfer TRTLLM-Gen MXFP4 MoE kernel",
)


class _MoEWeights(torch.nn.Module):
    """Minimal module carrying what the preprocessor and apply consume."""

    def __init__(self, raw: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.w13_weight = torch.nn.Parameter(raw["w13_weight"], requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(
            raw["w13_scale"], requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(raw["w2_weight"], requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(raw["w2_scale"], requires_grad=False)
        self.w13_input_layout = "concatenated"
        self.num_experts = NUM_EXPERTS
        self.num_local_experts = NUM_EXPERTS
        self.top_k = TOP_K
        self.hidden_size = HIDDEN
        self.activation_situ_beta = SITU_BETA
        self.activation_situ_linear_beta = SITU_LINEAR_BETA


def _kernel_routing_case(seed: int, num_tokens: int, input_scale: float):
    generator = torch.Generator().manual_seed(seed)
    raw = make_mxfp4_moe_weights(NUM_EXPERTS, HIDDEN, ISPP, generator, device="cpu")
    hidden_states = (
        torch.randn(num_tokens, HIDDEN, generator=generator) * input_scale
    ).bfloat16()
    router_logits = torch.randn(
        num_tokens, NUM_EXPERTS, generator=generator, dtype=torch.float32
    )
    correction_bias = (
        torch.randn(NUM_EXPERTS, generator=generator, dtype=torch.float32) * 0.1
    )
    scores = router_logits.sigmoid()
    topk_ids = torch.topk(
        scores + correction_bias.unsqueeze(0), TOP_K, dim=-1, sorted=False
    ).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights * ROUTING_SCALE
    return raw, hidden_states, router_logits, correction_bias, topk_ids, topk_weights


def _prepare_kernel_routing_weights(raw, correction_bias):
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_weights,
    )

    w = _MoEWeights({k: v.clone() for k, v in raw.items()}).cuda()
    w.routing_config = {
        "n_group": 1,
        "topk_group": 1,
        "routed_scaling_factor": ROUTING_SCALE,
        "normalize_topk_weights": True,
        "correction_bias": correction_bias.cuda(),
        "routing_method_type": 2,  # DeepSeekV3
    }
    flashinfer_trtllm_mxfp4_situ_moe_weights({}, w)
    return w


def _mxfp8(values: torch.Tensor) -> torch.Tensor:
    return fake_quantize_block_scaled_mxfp8(values.float())


def _situ_reference(raw, hidden_states, topk_ids, topk_weights) -> torch.Tensor:
    """MXFP8 GEMM inputs, SiTU of the FP32 fc1 output, BF16 expert outputs."""
    raw = {name: value.cuda() for name, value in raw.items()}
    return torch_moe_experts(
        hidden_states.cuda(),
        DequantizedExperts(dequantize_mxfp4, raw["w13_weight"], raw["w13_scale"]),
        DequantizedExperts(dequantize_mxfp4, raw["w2_weight"], raw["w2_scale"]),
        topk_ids.cuda(),
        topk_weights.cuda(),
        activation=lambda gate_up: torch_situ_and_mul(
            gate_up, SITU_BETA, SITU_LINEAR_BETA
        ),
        w13_bias=None,
        w2_bias=None,
        quantize_input=_mxfp8,
        quantize_intermediate=_mxfp8,
        round_expert_output=torch.Tensor.bfloat16,
        first_expert=0,
    )


def _assert_matches_reference(actual: torch.Tensor, expected: torch.Tensor):
    """Bound the relative L2 error of the output and of each nonzero row."""
    actual, expected = actual.float(), expected.float()
    error = torch.linalg.vector_norm(actual - expected, dim=-1)
    norm = torch.linalg.vector_norm(expected, dim=-1)
    assert error.norm() <= SITU_REL_L2 * norm.norm()
    assert (error <= SITU_ROW_REL_L2 * norm).logical_or(norm == 0).all()


@requires_flashinfer_situ
@pytest.mark.parametrize("num_tokens", [1, 65, 513, 8192])
def test_flashinfer_situ_kernel_routing_matches_portable_reference(num_tokens) -> None:
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_apply,
    )

    raw, hidden_states, router_logits, bias, topk_ids, topk_weights = (
        _kernel_routing_case(20260825, num_tokens, SITU_INPUT_SCALE)
    )
    expected = _situ_reference(raw, hidden_states, topk_ids, topk_weights)

    w = _prepare_kernel_routing_weights(raw, bias)
    actual = flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, hidden_states.cuda(), w, router_logits.cuda()
    )

    _assert_matches_reference(actual, expected)


@requires_flashinfer_situ
@pytest.mark.parametrize("num_tokens", [1, 65, 513, 8192])
def test_flashinfer_situ_precomputed_routing_matches_portable_reference(
    num_tokens,
) -> None:
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_apply,
    )

    raw, hidden_states, router_logits, bias, topk_ids, topk_weights = (
        _kernel_routing_case(20260827, num_tokens, SITU_INPUT_SCALE)
    )
    topk_ids[0, 0] = -1
    topk_ids[1:2] = -1
    expected = _situ_reference(raw, hidden_states, topk_ids, topk_weights)

    w = _prepare_kernel_routing_weights(raw, bias)
    actual = flashinfer_trtllm_mxfp4_situ_moe_apply(
        {},
        hidden_states.cuda(),
        w,
        router_logits.cuda(),
        topk_weights=topk_weights.cuda(),
        topk_ids=topk_ids.cuda(),
    )

    _assert_matches_reference(actual, expected)
    assert not actual[1:2].any()


@requires_flashinfer_situ
def test_flashinfer_situ_kernel_routing_deferred_matches_finalized() -> None:
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_apply,
    )

    num_tokens = 16
    raw, hidden_states, router_logits, bias, topk_ids, topk_weights = (
        _kernel_routing_case(20260826, num_tokens, SITU_INPUT_SCALE)
    )
    hidden_states = hidden_states.cuda()
    router_logits = router_logits.cuda()
    w = _prepare_kernel_routing_weights(raw, bias)

    finalized = flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, hidden_states, w, router_logits
    )
    gemm2_out, expert_weights, expanded_idx = flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, hidden_states, w, router_logits, do_finalize=False
    )
    torch.cuda.synchronize()

    assert gemm2_out.dtype == torch.bfloat16
    assert expert_weights.dtype == torch.bfloat16
    assert expert_weights.shape == (num_tokens, TOP_K)
    assert expanded_idx.dtype == torch.int32
    assert expanded_idx.shape == (num_tokens * TOP_K,)
    assert int(expanded_idx.max()) < gemm2_out.shape[0]
    assert int(expanded_idx.min()) >= -1

    idx = expanded_idx.view(num_tokens, TOP_K).long()
    acc = torch.zeros(num_tokens, HIDDEN, dtype=torch.float32, device="cuda")
    magnitude = torch.zeros_like(acc)
    for k in range(TOP_K):
        valid = idx[:, k] >= 0
        rows = gemm2_out[idx[:, k].clamp(min=0)].float()
        term = torch.where(
            valid[:, None],
            expert_weights[:, k].float()[:, None] * rows,
            torch.zeros_like(rows),
        )
        acc += term
        magnitude += term.abs()
    manual = acc.to(torch.bfloat16)
    # One BF16 step, plus the FP32 summation-order error that dominates where the terms cancel.
    torch.testing.assert_close(
        manual, finalized, atol=2**-16 * float(magnitude.max()), rtol=2**-7
    )
    _assert_matches_reference(
        finalized, _situ_reference(raw, hidden_states, topk_ids, topk_weights)
    )


@requires_flashinfer_situ
@pytest.mark.parametrize("precomputed", [False, True])
def test_situ_owner_shards_rebuild_resident_weights(precomputed) -> None:
    """Shards preprocessed by separate owners serve like resident weights."""
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_apply,
        flashinfer_trtllm_mxfp4_situ_moe_weights,
    )

    raw, hidden_states, router_logits, bias, topk_ids, topk_weights = (
        _kernel_routing_case(20260901, 16, SITU_INPUT_SCALE)
    )
    resident = _prepare_kernel_routing_weights(raw, bias)
    owned = NUM_EXPERTS // 2
    owners = []
    for first in (0, owned):
        owner = _MoEWeights(
            {name: value[first : first + owned].clone() for name, value in raw.items()}
        ).cuda()
        owners.append((owner, flashinfer_trtllm_mxfp4_situ_moe_weights({}, owner)))
    shared, prepared = owners[0]
    shared.routing_config = resident.routing_config
    prepared.bind(
        shared,
        {
            shard.name: torch.cat(
                [owner.get_parameter(shard.name).data for owner, _ in owners]
            )
            for shard in prepared.shards
        },
    )

    hidden_states, router_logits = hidden_states.cuda(), router_logits.cuda()
    routes = (
        {"topk_weights": topk_weights.cuda(), "topk_ids": topk_ids.cuda()}
        if precomputed
        else {}
    )
    expected = flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, hidden_states, resident, router_logits, **routes
    )
    actual = flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, hidden_states, shared, router_logits, **routes
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_flashinfer_swiglu
def test_swiglu_defaults_match_silu_times_up() -> None:
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_moe_apply,
        flashinfer_trtllm_mxfp4_moe_weights,
    )

    # Two FP4 ones per byte, scaled by 2**-4 for every projection.
    raw = {
        "w13_weight": torch.full(
            (NUM_EXPERTS, 2 * ISPP, HIDDEN // 2), 0x22, dtype=torch.uint8
        ),
        "w13_scale": torch.full(
            (NUM_EXPERTS, 2 * ISPP, HIDDEN // 32), 123, dtype=torch.uint8
        ),
        "w2_weight": torch.full(
            (NUM_EXPERTS, HIDDEN, ISPP // 2), 0x22, dtype=torch.uint8
        ),
        "w2_scale": torch.full(
            (NUM_EXPERTS, HIDDEN, ISPP // 32), 123, dtype=torch.uint8
        ),
    }
    w = _MoEWeights(raw).cuda()
    flashinfer_trtllm_mxfp4_moe_weights({}, w)
    x = torch.full((4, HIDDEN), 0.25, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(4 * TOP_K, dtype=torch.int32, device="cuda").reshape(4, TOP_K)
    weights = torch.full(ids.shape, 1 / TOP_K, dtype=torch.bfloat16, device="cuda")
    actual = flashinfer_trtllm_mxfp4_moe_apply(
        {}, x, w, None, topk_ids=ids, topk_weights=weights
    )
    gate_up = x.float().sum(dim=-1, keepdim=True) / 16
    expected = torch.nn.functional.silu(gate_up) * gate_up * (ISPP / 16)
    torch.testing.assert_close(
        actual.float(), expected.expand_as(actual), rtol=0.05, atol=0.0
    )


@requires_flashinfer_swiglu
@pytest.mark.parametrize("num_tokens", [0, 4, 1025])
@pytest.mark.parametrize("precomputed", [False, True])
def test_swiglu_deferred_finalize(num_tokens, precomputed, monkeypatch) -> None:
    from tokenspeed_kernel.ops.moe.cuda import moe_finalize_fuse_shared
    from tokenspeed_kernel.platform import pdl_enabled

    raw, x, logits, _, ids, weights = _kernel_routing_case(
        31, num_tokens, SWIGLU_INPUT_SCALE
    )
    w = _MoEWeights(raw).cuda()
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=1,
        ispp=ISPP,
        internal_activation_dtype="input",
        solution="flashinfer_trtllm",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["supports_deferred_finalize"]
    assert plan["topk_weights_dtype"] == torch.bfloat16
    kernel_moe_process_weights(plan, w)
    x, logits = x.cuda(), logits.cuda()
    routes = (
        {"topk_weights": weights.cuda(), "topk_ids": ids.cuda()} if precomputed else {}
    )
    from tokenspeed_kernel.ops.moe import flashinfer as flashinfer_moe

    # Compare CuTe and CUDA quantization through the expert kernels.
    with monkeypatch.context() as context:
        context.setattr(flashinfer_moe, "is_cute_dsl_available", lambda: False)
        expected = kernel_moe_apply(
            plan, x, w, logits, do_finalize=True, **routes, routing_staged=False
        )
    seen = []
    original_quantizer = flashinfer_moe.mxfp8_quantize

    def observe_quantizer(*args, **kwargs):
        seen.append(kwargs["backend"])
        return original_quantizer(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(flashinfer_moe, "mxfp8_quantize", observe_quantizer)
        actual_finalized = kernel_moe_apply(
            plan, x, w, logits, do_finalize=True, **routes, routing_staged=False
        )
    expected_backend = "cute-dsl" if flashinfer_moe.is_cute_dsl_available() else "cuda"
    assert seen == ([expected_backend] if num_tokens else [])
    torch.testing.assert_close(actual_finalized, expected, rtol=0, atol=0)
    if precomputed:
        bf16_routes = {
            "topk_weights": routes["topk_weights"].bfloat16(),
            "topk_ids": routes["topk_ids"],
        }
        bf16_result = kernel_moe_apply(
            plan, x, w, logits, do_finalize=True, **bf16_routes, routing_staged=False
        )
        torch.testing.assert_close(bf16_result, expected, rtol=0, atol=0)
    gemm, weights, idx = kernel_moe_apply(
        plan, x, w, logits, do_finalize=False, **routes, routing_staged=False
    )
    assert weights.shape == (num_tokens, TOP_K)
    assert weights.dtype == torch.bfloat16
    assert idx.shape == (num_tokens * TOP_K,)
    shared = torch.randn_like(expected)

    def finalize_reference(expert_output, row_indices, route_weights):
        acc = torch.zeros(num_tokens, HIDDEN, device="cuda", dtype=torch.float32)
        for k in range(TOP_K):
            rows = row_indices.view(num_tokens, TOP_K)[:, k].long()
            values = expert_output[rows.clamp_min(0)].double()
            weight = torch.where(rows >= 0, route_weights[:, k], 0).double()
            acc = (acc.double() + weight[:, None] * values).float()
        return (acc + shared.float()).bfloat16()

    actual = moe_finalize_fuse_shared(
        gemm,
        idx,
        weights,
        shared,
        top_k=TOP_K,
        enable_pdl=pdl_enabled(),
        hidden_dim=HIDDEN,
    )
    torch.testing.assert_close(
        actual, finalize_reference(gemm, idx, weights), atol=0, rtol=0
    )
    routed_only = moe_finalize_fuse_shared(
        gemm,
        idx,
        weights,
        None,
        top_k=TOP_K,
        enable_pdl=pdl_enabled(),
        hidden_dim=HIDDEN,
    )
    torch.testing.assert_close(routed_only, expected, atol=2e-3, rtol=8e-3)
    if num_tokens:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = kernel_moe_apply(
                plan, x, w, logits, do_finalize=True, **routes, routing_staged=False
            )
            gemm, route_weights, row_map = kernel_moe_apply(
                plan, x, w, logits, do_finalize=False, **routes, routing_staged=False
            )
            captured_fused = moe_finalize_fuse_shared(
                gemm,
                row_map,
                route_weights,
                shared,
                top_k=TOP_K,
                enable_pdl=pdl_enabled(),
                hidden_dim=HIDDEN,
            )
        x.normal_()
        with monkeypatch.context() as context:
            context.setattr(flashinfer_moe, "is_cute_dsl_available", lambda: False)
            expected_replay = kernel_moe_apply(
                plan, x, w, logits, do_finalize=True, **routes, routing_staged=False
            )
        graph.replay()
        torch.testing.assert_close(captured, expected_replay, atol=0, rtol=0)
        torch.testing.assert_close(
            captured_fused,
            finalize_reference(gemm, row_map, route_weights),
            atol=0,
            rtol=0,
        )


@requires_flashinfer_situ
def test_moe_plan_selects_mxfp4_situ_hybrid_routing() -> None:

    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        ep_size=1,
        ispp=ISPP,
        internal_activation_dtype="fp8",
        solution="flashinfer_trtllm",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["apply_kernel_name"] == "flashinfer_trtllm_mxfp4_situ_moe_apply"
    assert plan["support_routing"] is True
    assert plan["supports_precomputed_topk"] is True


@requires_flashinfer_swiglu
def test_swiglu_quantizer_keeps_native_padding(monkeypatch) -> None:
    from tokenspeed_kernel.ops.moe import flashinfer as flashinfer_moe

    raw, x, logits, _, ids, weights = _kernel_routing_case(37, 4, SWIGLU_INPUT_SCALE)
    w = _MoEWeights(raw).cuda()
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        ep_size=1,
        ispp=ISPP,
        internal_activation_dtype="input",
        solution="flashinfer_trtllm",
        hidden=None,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, w)
    original_hidden = HIDDEN - 32
    w.hidden_size_original = original_hidden
    x = x[:, :original_hidden].cuda().contiguous()
    logits, ids, weights = logits.cuda(), ids.cuda(), weights.cuda()
    padded = torch.nn.functional.pad(x, (0, HIDDEN - original_hidden))
    expected = kernel_moe_apply(
        plan,
        padded,
        w,
        logits,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=True,
        routing_staged=False,
    )
    seen = []
    original_quantizer = flashinfer_moe.mxfp8_quantize

    def observe_quantizer(*args, **kwargs):
        seen.append(kwargs["backend"])
        return original_quantizer(*args, **kwargs)

    monkeypatch.setattr(flashinfer_moe, "mxfp8_quantize", observe_quantizer)
    actual = kernel_moe_apply(
        plan,
        x,
        w,
        logits,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=True,
        routing_staged=False,
    )
    assert seen == ["cuda"]
    assert actual.shape == (4, original_hidden)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_flashinfer_situ
@pytest.mark.parametrize("precomputed", [False, True])
def test_situ_dispatch_autotune_preserves_normal_output(
    monkeypatch, precomputed
) -> None:

    from tokenspeed_kernel.ops import tuning

    raw, hidden_states, router_logits, bias, topk_ids, topk_weights = (
        _kernel_routing_case(20260913, 16, SITU_INPUT_SCALE)
    )
    w = _prepare_kernel_routing_weights(raw, bias)
    hidden_states, router_logits = hidden_states.cuda(), router_logits.cuda()
    topk_ids, topk_weights = topk_ids.cuda(), topk_weights.cuda()
    out = torch.empty_like(hidden_states)
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        requires_deferred_finalize=True,
        routing_mode=None,
        a2a_backend=None,
        ep_size=1,
        ispp=ISPP,
        hidden=HIDDEN,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        fp8_scale_block_shape=None,
        internal_activation_dtype="fp8",
        with_bias=False,
        process_group=None,
        deepep_mode=None,
        deepep_low_latency_max_num_tokens_per_gpu=None,
        solution="flashinfer_trtllm",
    )
    # Bound memory/time while leaving FI's native bucket policy unchanged.
    monkeypatch.setattr(tuning, "_autotune_max_num_tokens", 32)

    def apply():
        return kernel_moe_apply(
            plan,
            hidden_states,
            w,
            router_logits,
            topk_weights=topk_weights if precomputed else None,
            topk_ids=topk_ids if precomputed else None,
            num_tokens_global=16,
            max_num_tokens_per_gpu=16,
            do_finalize=True,
            low_latency=False,
            overlap_fn=None,
            shared_input=None,
            shared_weight=None,
            shared_out=None,
            out=out,
            routing_staged=False,
        )

    with torch.no_grad():
        expected = apply().clone()
        with tuning.autotune(tune_mode=True, tuning_buckets=None, round_up=None):
            actual = apply()
        torch.cuda.synchronize()
    assert actual.data_ptr() == out.data_ptr()
    reference = _situ_reference(raw, hidden_states, topk_ids, topk_weights)
    _assert_matches_reference(expected, reference)
    _assert_matches_reference(actual, reference)
