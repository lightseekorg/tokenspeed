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

from unittest import mock

import pytest
import torch
from tokenspeed_kernel.numerics.torch.moe import mxfp4_situ_moe_experts
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from utils import is_cdna4, make_mxfp4_moe_weights, make_round_robin_topk

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for Gluon MXFP4 SiTU tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from tokenspeed_kernel.ops.moe.routed_norm import (  # noqa: E402
    routed_input_scale_rmsnorm_sum_gathered,
)
from tokenspeed_kernel.selection import kernel_override  # noqa: E402
from tokenspeed_kernel_amd._triton import gl  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.decode_common import (  # noqa: E402
    _compact_mxfp4_scale_tile,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (  # noqa: E402
    gluon_moe_sorting,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (  # noqa: E402
    B_LAYOUT_GDOT128,
    B_LAYOUT_MFMA16,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (  # noqa: E402
    invoke_gluon_mxfp4_moe_stage2_1x2,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.preprocess import (  # noqa: E402
    _make_gdot128_scale_alias,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (  # noqa: E402
    gluon_local_route_map,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (  # noqa: E402
    swizzle_cdna4_mxfp4_scale,
)

# noqa: E402

_A8W4_EP_APPLY = "gluon_mxfp4_a8w4_situ_ep_precomputed_moe_apply"


@pytest.mark.parametrize(
    "num_tokens, expected_block_n, expected_combined",
    [
        (1, 16, False),
        (8, 16, True),
        (16, 32, True),
        (24, 64, False),
        (32, 64, False),
        (64, 128, False),
    ],
)
def test_kimi_k3_stage2_decode_policy(
    num_tokens: int,
    expected_block_n: int,
    expected_combined: bool,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe

    assert moe._select_a8w4_stage2_block_n(num_tokens) == expected_block_n
    assert moe._use_a8w4_combined_topk(num_tokens, False) == expected_combined
    assert not moe._use_a8w4_combined_topk(num_tokens, True)


@pytest.mark.parametrize(
    "per_lane, scales_per_lane, group",
    [(64, 2, 32), (32, 1, 32), (16, 1, 16), (8, 1, 8)],
    ids=["two_blocks", "one_block", "half_block", "quarter_block"],
)
def test_compact_scale_tile_holds_one_scale_per_upcast_group(
    per_lane: int, scales_per_lane: int, group: int
) -> None:
    # A lane spanning a whole 32-value MXFP4 block keeps that block's single
    # scale; a lane spanning less keeps one scale and re-reads the block byte.
    expanded = gl.BlockedLayout([2, per_lane], [1, 64], [4, 1], [1, 0])
    layout, elements_per_scale = _compact_mxfp4_scale_tile(expanded, 1)
    assert elements_per_scale == group
    assert layout.size_per_thread == [2, scales_per_lane]
    assert layout.threads_per_warp == expanded.threads_per_warp
    assert layout.warps_per_cta == expanded.warps_per_cta
    assert layout.order == expanded.order


def test_compact_scale_tile_rejects_partial_upcast_groups() -> None:
    # Under eight values per lane a v_cvt_scalef32_pk_bf16_fp4 group would span
    # two scales, so the K tile may not shrink that far.
    expanded = gl.BlockedLayout([2, 4], [1, 64], [4, 1], [1, 0])
    with pytest.raises(ValueError, match="whole 8-element groups"):
        _compact_mxfp4_scale_tile(expanded, 1)


def _a8w4_ep_plan(intermediate_size: int) -> dict:
    with kernel_override("moe", "apply", _A8W4_EP_APPLY):
        return kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="situ",
            routing_mode="precomputed_topk",
            ep_size=8,
            ispp=intermediate_size,
            internal_activation_dtype="input",
            solution="gluon",
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )


def _make_mxfp4_module(
    *,
    num_experts: int,
    latent_size: int,
    intermediate_size: int,
    top_k: int,
    generator: torch.Generator,
) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    raw = make_mxfp4_moe_weights(
        num_experts,
        latent_size,
        intermediate_size,
        generator,
    )

    module = torch.nn.Module()
    module.w13_weight = torch.nn.Parameter(raw["w13_weight"], requires_grad=False)
    module.w13_weight_scale = torch.nn.Parameter(raw["w13_scale"], requires_grad=False)
    module.w2_weight = torch.nn.Parameter(raw["w2_weight"], requires_grad=False)
    module.w2_weight_scale = torch.nn.Parameter(raw["w2_scale"], requires_grad=False)
    module.top_k = top_k
    module.num_experts = num_experts
    module.ep_size = 1
    # The selected plan is authoritative for the activation. Keep this
    # direct-kernel test independent of the runtime MoELayer attribute.
    module.activation_situ_beta = 4.0
    module.activation_situ_linear_beta = 25.0
    return module, raw


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 5, 8, 16])
def test_ep_decode_matches_kimi_k3_shape_gfx950(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as gluon_mxfp4

    generator = torch.Generator(device="cuda").manual_seed(20260720 + num_tokens)
    num_local_experts = 2
    num_experts = 16
    ep_size = 8
    ep_rank = 3
    top_k = 16
    latent_size = 3584
    intermediate_size = 3072
    module, raw = _make_mxfp4_module(
        num_experts=num_local_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    module.num_experts = num_experts
    module.num_local_experts = num_local_experts
    module.ep_size = ep_size
    module.ep_rank = ep_rank
    hidden_states = (
        torch.randn(
            (num_tokens, latent_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        * 0.1
    )
    if num_tokens == 2:
        hidden_storage = torch.empty(
            (num_tokens, 2 * latent_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        hidden_storage[:, ::2].copy_(hidden_states)
        hidden_states = hidden_storage[:, ::2]
        assert not hidden_states.is_contiguous()
    expert_ids = torch.arange(num_experts, dtype=torch.int32, device="cuda")
    topk_ids = torch.stack(
        [torch.roll(expert_ids, token) for token in range(num_tokens)]
    )
    topk_weights = torch.softmax(
        torch.randn(
            (num_tokens, top_k),
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        ),
        dim=-1,
    )
    if num_tokens == 2:
        ids_storage = torch.empty(
            (num_tokens, 2 * top_k), dtype=topk_ids.dtype, device="cuda"
        )
        weights_storage = torch.empty(
            (num_tokens, 2 * top_k), dtype=topk_weights.dtype, device="cuda"
        )
        ids_storage[:, ::2].copy_(topk_ids)
        weights_storage[:, ::2].copy_(topk_weights)
        topk_ids = ids_storage[:, ::2]
        topk_weights = weights_storage[:, ::2]
        assert not topk_ids.is_contiguous()
        assert not topk_weights.is_contiguous()
    router_logits = torch.zeros(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    plan = _a8w4_ep_plan(intermediate_size)
    assert plan["apply_kernel_name"] == _A8W4_EP_APPLY
    kernel_moe_process_weights(plan, module)
    decode_calls = []
    decode = gluon_mxfp4.gluon_a16w4_situ_warp_decode_ep_gfx950

    def record_decode(*args, **kwargs):
        decode_calls.append(int(args[0].shape[0]))
        return decode(*args, **kwargs)

    monkeypatch.setattr(
        gluon_mxfp4,
        "gluon_a16w4_situ_warp_decode_ep_gfx950",
        record_decode,
    )
    output_storage = torch.empty(
        (num_tokens, latent_size + 7168),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    routed_out = output_storage[:, :latent_size]
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        out=routed_out,
        routing_staged=False,
    )

    expert_start = ep_rank * num_local_experts
    local_ids = topk_ids - expert_start
    local_mask = (local_ids >= 0) & (local_ids < num_local_experts)
    local_ids = torch.where(local_mask, local_ids, torch.full_like(local_ids, -1))
    local_weights = torch.where(
        local_mask, topk_weights, torch.zeros_like(topk_weights)
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        local_ids,
        local_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    assert actual.shape == (num_tokens, latent_size)
    assert actual.dtype == torch.bfloat16
    assert actual.data_ptr() == output_storage.data_ptr()
    assert actual.stride() == (latent_size + 7168, 1)
    # Strided inputs and batches above four rows use the MXFP8 expert path.
    assert decode_calls == ([num_tokens] if num_tokens in (1, 4) else [])
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)


def test_ep_decode_unsupported_a16_shape_uses_a8_fallback_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as gluon_mxfp4

    generator = torch.Generator(device="cuda").manual_seed(20260903)
    num_tokens, top_k = 1, 1
    num_local_experts, num_experts = 1, 8
    latent_size, intermediate_size = 2880, 3072
    module, raw = _make_mxfp4_module(
        num_experts=num_local_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    module.num_experts = num_experts
    module.num_local_experts = num_local_experts
    module.ep_size = 8
    module.ep_rank = 0
    hidden_states = 0.1 * torch.randn(
        (num_tokens, latent_size),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_ids = torch.zeros((num_tokens, top_k), dtype=torch.int32, device="cuda")
    topk_weights = torch.ones((num_tokens, top_k), dtype=torch.float32, device="cuda")
    router_logits = torch.empty(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    plan = _a8w4_ep_plan(intermediate_size)
    kernel_moe_process_weights(plan, module)

    def reject_a16(*_args, **_kwargs):
        raise AssertionError("unsupported hidden width must use the A8 fallback")

    monkeypatch.setattr(
        gluon_mxfp4,
        "gluon_a16w4_situ_warp_decode_ep_gfx950",
        reject_a16,
    )
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)


def test_gdot_decode_accepts_padded_w2_scale_gfx950() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.situ_decode import (
        gluon_a16w4_situ_warp_decode_ep_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
        preprocess_gluon_mxfp4_gfx950_moe_weights,
    )

    generator = torch.Generator(device="cuda").manual_seed(20260903)
    num_experts, latent_size, intermediate_size, top_k = 1, 256, 128, 1
    module, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = 0.1 * torch.randn(
        (1, latent_size),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights = torch.ones((1, top_k), dtype=torch.float32, device="cuda")
    topk_ids = torch.zeros((1, top_k), dtype=torch.int32, device="cuda")
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module)

    actual = gluon_a16w4_situ_warp_decode_ep_gfx950(
        hidden_states,
        module.w13_weight_triton_tensor,
        module.w13_precision_config.b_mx_scale,
        module.w2_weight_triton_tensor,
        module.w2_precision_config.b_mx_scale,
        topk_weights,
        topk_ids,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)


def test_ep_idle_forward_returns_empty_output_gfx950() -> None:
    hidden_states = torch.empty((0, 3584), dtype=torch.bfloat16, device="cuda")
    topk_ids = torch.empty((0, 16), dtype=torch.int32, device="cuda")
    topk_weights = torch.empty((0, 16), dtype=torch.float32, device="cuda")
    router_logits = torch.empty((0, 896), dtype=torch.float32, device="cuda")
    output_storage = torch.empty((0, 3584 + 7168), dtype=torch.bfloat16, device="cuda")
    output = output_storage[:, :3584]
    module = torch.nn.Module()

    plan = _a8w4_ep_plan(3072)
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        out=output,
        routing_staged=False,
    )

    assert actual is output


def test_ep_unclipped_situ_uses_a16_fallback_gfx950() -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260831)
    num_tokens = 17
    latent_size = 3584
    intermediate_size = 3072
    module, raw = _make_mxfp4_module(
        num_experts=1,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=1,
        generator=generator,
    )
    module.num_experts = 8
    module.num_local_experts = 1
    module.ep_size = 8
    module.ep_rank = 0
    module.activation_situ_linear_beta = None
    hidden_states = (
        torch.randn(
            (num_tokens, latent_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        * 0.1
    )
    topk_ids = torch.zeros((num_tokens, 1), dtype=torch.int32, device="cuda")
    topk_weights = torch.ones((num_tokens, 1), dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=8,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )

    kernel_moe_process_weights(plan, module)
    assert hasattr(module, "w13_weight")
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        torch.empty((num_tokens, 0), dtype=torch.float32, device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=None,
    )

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16])
def test_ep_decode_all_remote_routes_return_zero_gfx950(
    num_tokens: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260722)
    module, _ = _make_mxfp4_module(
        num_experts=4,
        latent_size=512,
        intermediate_size=512,
        top_k=16,
        generator=generator,
    )
    module.num_experts = 32
    module.num_local_experts = 4
    module.ep_size = 8
    module.ep_rank = 7
    hidden_states = torch.randn(
        (num_tokens, 512),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_ids = torch.arange(16, dtype=torch.int32, device="cuda").repeat(num_tokens, 1)
    topk_weights = torch.full(
        (num_tokens, 16), 1.0 / 16, dtype=torch.float32, device="cuda"
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=8,
        ispp=512,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        torch.zeros((num_tokens, 32), dtype=torch.float32, device="cuda"),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0.0, rtol=0.0)


def test_gluon_grouped_a16w4_situ_matches_kimi_k3_shape_gfx950() -> None:
    generator = torch.Generator(device="cuda").manual_seed(124)
    num_tokens = 17
    num_experts = 2
    top_k = 1
    latent_size = 3584
    intermediate_size = 3072
    module, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    module.num_local_experts = num_experts
    module.ep_rank = 0
    hidden_states = (
        torch.randn(
            (num_tokens, latent_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        * 0.1
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    router_logits = torch.zeros(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-2)


def test_grouped_atomic_combine_matches_partial_reduction_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The FP32 atomic stage-2 epilogue must match the default partials path.

    ``GROUPED_ATOMIC_COMBINE_MAX_TOKENS`` is 0 because atomics are slower on
    every reachable batch, so this is the only coverage the atomic branch gets.
    Keep it: the constant exists so the crossover can be re-measured, and that
    is only safe while the branch is known to be correct.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import situ_grouped

    generator = torch.Generator(device="cuda").manual_seed(20260809)
    num_tokens = 12
    num_experts = 8
    top_k = 4
    latent_size = 3584
    intermediate_size = 512
    raw = make_mxfp4_moe_weights(num_experts, latent_size, intermediate_size, generator)
    hidden_states = (
        torch.randn(
            (num_tokens, latent_size),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        )
        * 0.1
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)

    def run() -> torch.Tensor:
        return situ_grouped.gluon_a16w4_situ_grouped_ep_gfx950(
            hidden_states,
            raw["w13_weight"],
            raw["w13_scale"],
            raw["w2_weight"],
            raw["w2_scale"],
            topk_weights,
            topk_ids,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            block_m=64,
            expert_start=0,
        )

    monkeypatch.setattr(
        situ_grouped, "GROUPED_ATOMIC_COMBINE_MAX_TOKENS", 0, raising=True
    )
    partials = run()
    monkeypatch.setattr(
        situ_grouped, "GROUPED_ATOMIC_COMBINE_MAX_TOKENS", num_tokens, raising=True
    )
    atomic = run()

    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    torch.testing.assert_close(partials, expected, atol=2e-4, rtol=2e-2)
    torch.testing.assert_close(atomic, expected, atol=2e-4, rtol=2e-2)


def _make_local_ep_module(
    raw: dict[str, torch.Tensor],
    *,
    ep_rank: int,
    ep_size: int,
    top_k: int,
) -> torch.nn.Module:
    num_experts = int(raw["w13_weight"].shape[0])
    num_local = num_experts // ep_size
    start = ep_rank * num_local
    stop = start + num_local
    module = torch.nn.Module()
    module.w13_weight = torch.nn.Parameter(
        raw["w13_weight"][start:stop].clone(), requires_grad=False
    )
    module.w13_weight_scale = torch.nn.Parameter(
        raw["w13_scale"][start:stop].clone(), requires_grad=False
    )
    module.w2_weight = torch.nn.Parameter(
        raw["w2_weight"][start:stop].clone(), requires_grad=False
    )
    module.w2_weight_scale = torch.nn.Parameter(
        raw["w2_scale"][start:stop].clone(), requires_grad=False
    )
    module.top_k = top_k
    module.num_experts = num_experts
    module.num_local_experts = num_local
    module.ep_rank = ep_rank
    module.ep_size = ep_size
    module.activation_situ_beta = 4.0
    module.activation_situ_linear_beta = 25.0
    return module


@pytest.mark.parametrize("num_tokens", [33, 65])
def test_gluon_grouped_device_align_localizes_global_ep_routes_gfx950(
    num_tokens: int,
) -> None:
    """The larger-M fallback consumes global IDs without torch localization."""
    generator = torch.Generator(device="cuda").manual_seed(20260723)
    num_experts = 8
    ep_size = 8
    ep_rank = 3
    top_k = 4
    latent_size = 512
    intermediate_size = 512
    _, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    module = _make_local_ep_module(
        raw,
        ep_rank=ep_rank,
        ep_size=ep_size,
        top_k=top_k,
    )
    hidden_states = (
        torch.randn(
            (num_tokens, latent_size),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    topk_weights, topk_ids = make_round_robin_topk(
        num_tokens,
        num_experts,
        top_k,
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        torch.zeros(
            (num_tokens, num_experts),
            dtype=torch.float32,
            device="cuda",
        ),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )

    expert_start = ep_rank * module.num_local_experts
    local_ids = topk_ids - expert_start
    local_mask = (local_ids >= 0) & (local_ids < module.num_local_experts)
    local_ids = torch.where(local_mask, local_ids, torch.full_like(local_ids, -1))
    local_weights = torch.where(
        local_mask,
        topk_weights,
        torch.zeros_like(topk_weights),
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        module.w13_weight,
        module.w13_weight_scale,
        module.w2_weight,
        module.w2_weight_scale,
        local_ids,
        local_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-2)


@pytest.mark.parametrize("top_k", [1, 4])
def test_mxfp4_situ_virtual_ep_sum_matches_global_reference_gfx950(
    top_k: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(321)
    num_experts = 8
    num_tokens = 8
    ep_size = 8
    _, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=512,
        intermediate_size=512,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = (
        torch.randn(
            num_tokens,
            512,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * 0.1
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    router_logits = torch.zeros(
        num_tokens, num_experts, device="cuda", dtype=torch.float32
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=512,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )

    partials = []
    for ep_rank in range(ep_size):
        module = _make_local_ep_module(
            raw,
            ep_rank=ep_rank,
            ep_size=ep_size,
            top_k=top_k,
        )
        kernel_moe_process_weights(plan, module)
        partials.append(
            kernel_moe_apply(
                plan,
                hidden_states,
                module,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                routing_staged=False,
            )
        )
    actual = torch.stack([partial.float() for partial in partials]).sum(0)
    actual = actual.to(torch.bfloat16)
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    torch.testing.assert_close(actual, expected, atol=3e-4, rtol=3e-2)


# A16 decode at one and four rows, the MXFP8 expert path, and the grouped path.
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16])
def test_mxfp4_situ_ep_paths_are_cuda_graph_capturable_gfx950(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as mxfp4_module

    grouped = mxfp4_module.gluon_a16w4_situ_grouped_ep_gfx950
    grouped_calls = 0

    def tracked_grouped(*args, **kwargs):
        nonlocal grouped_calls
        grouped_calls += 1
        return grouped(*args, **kwargs)

    monkeypatch.setattr(
        mxfp4_module,
        "gluon_a16w4_situ_grouped_ep_gfx950",
        tracked_grouped,
    )
    generator = torch.Generator(device="cuda").manual_seed(20260718)
    top_k = 4
    _, raw = _make_mxfp4_module(
        num_experts=8,
        latent_size=512,
        intermediate_size=512,
        top_k=top_k,
        generator=generator,
    )
    ep_size = 8
    module = _make_local_ep_module(
        raw,
        ep_rank=1,
        ep_size=ep_size,
        top_k=top_k,
    )
    hidden_states = torch.randn(
        (num_tokens, 512),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, 8, top_k)
    router_logits = torch.zeros((num_tokens, 8), dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=512,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    expected = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    ).clone()
    assert bool(grouped_calls) == (num_tokens >= 16)
    output = torch.empty_like(hidden_states)

    def apply() -> torch.Tensor:
        result = kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            out=output,
            routing_staged=False,
        )
        assert result.data_ptr() == output.data_ptr()
        return result

    eager = apply().clone()
    torch.testing.assert_close(eager, expected, atol=0.0, rtol=0.0)
    warmup_stream = torch.cuda.Stream()
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            apply()
    torch.cuda.current_stream().wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, eager, atol=3e-4, rtol=3e-2)


@pytest.mark.parametrize(
    ("num_tokens", "invalid_routes"),
    [
        (1, False),
        (2, False),
        (4, False),
        (32, False),
        (64, False),
        (32, True),
        (64, True),
    ],
)
def test_tp_situ_selects_a8w4_and_matches_reference_gfx950(
    num_tokens: int,
    invalid_routes: bool,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260818 + num_tokens)
    num_experts, latent_size, intermediate_size, top_k = 16, 3584, 384, 16
    module, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    if invalid_routes:
        # Routes that name no expert contribute zero, including on the
        # expert-sorted path, whose sort drops them.
        topk_ids.view(-1)[::7] = -1
    router_logits = torch.zeros(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["apply_kernel_name"] == "gluon_mxfp4_a8w4_situ_precomputed_moe_apply"
    kernel_moe_process_weights(plan, module)
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)
    if num_tokens <= 4:
        output = torch.empty_like(actual)

        buffered = kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            out=output,
            routing_staged=False,
        )
        assert buffered.data_ptr() == output.data_ptr()
        torch.testing.assert_close(buffered, expected, atol=2e-3, rtol=8e-2)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = kernel_moe_apply(
                plan,
                hidden_states,
                module,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                out=output,
                routing_staged=False,
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, atol=2e-3, rtol=8e-2)


@pytest.mark.parametrize(
    ("path", "num_tokens", "routing"),
    [
        # One row routes to the same experts under either routing.
        ("plain", 1, "round_robin"),
        # The Kimi-K3.1 verify width.
        ("sorted", 8, "round_robin"),
        ("sorted", 8, "hot_experts"),
        # Above 2,048 rows the prefill package reduces its routes in FP32 in a
        # fixed order. At or below it, BF16 atomic adds make the result vary run
        # to run, even within one layout.
        ("prefill", 2049, "round_robin"),
        ("prefill", 2049, "hot_experts"),
        ("prefill_e2m1", 2064, "round_robin"),
    ],
)
def test_tp_situ_n16_plan_matches_gdot128_gfx950(
    path: str,
    num_tokens: int,
    routing: str,
) -> None:
    """A plan asking for N16 expert banks computes bit-identically to gdot128.

    Both plans load the same weights. Decode rows and the prefill package are
    covered, the latter from BF16 rows and from pre-quantized E2M1 rows.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe

    num_experts, latent_size, intermediate_size, top_k = 64, 3584, 384, 16

    def load(expert_layout):
        generator = torch.Generator(device="cuda").manual_seed(1234 + num_tokens)
        module, _ = _make_mxfp4_module(
            num_experts=num_experts,
            latent_size=latent_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            generator=generator,
        )
        plan = kernel_moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="situ",
            routing_mode="precomputed_topk",
            ep_size=1,
            ispp=intermediate_size,
            internal_activation_dtype="input",
            expert_layout=expert_layout,
            solution="gluon",
            hidden=None,
            swiglu_form=None,
            activation_clamped=False,
            expert_id_repeats=False,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
        )
        kernel_moe_process_weights(plan, module)
        return plan, module

    gdot128_plan, gdot128 = load("gdot128")
    n16_plan, n16 = load("n16")
    # The N16 plan runs the apply that reads N16 banks, not the default one.
    assert (
        n16_plan["apply_kernel_name"]
        == "gluon_mxfp4_a8w4_situ_precomputed_n16_moe_apply"
    )

    generator = torch.Generator(device="cuda").manual_seed(31 + num_tokens)
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    if routing == "round_robin":
        topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    else:
        # Every token on the same experts: the most rows per expert.
        topk_ids = torch.arange(top_k, dtype=torch.int32, device="cuda").repeat(
            num_tokens, 1
        )
        topk_weights = torch.softmax(
            torch.randn(num_tokens, top_k, device="cuda", generator=generator), dim=-1
        )
    router_logits = torch.zeros(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    x = hidden_states
    if path == "prefill_e2m1":
        x = moe._quantize_mxfp4_activation(hidden_states)

    def apply(plan, module):
        return kernel_moe_apply(
            plan,
            x,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )

    expected = apply(gdot128_plan, gdot128)
    actual = apply(n16_plan, n16)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_tokens", [2, 33, 48, 49, 288])
def test_tp_situ_n16_sorted_decode_matches_reference_gfx950(num_tokens: int) -> None:
    """N16 decode at the Kimi-K3.1 rank shape through each sorted path (the
    cooperative W13 ring, W13 and W2 in one launch, split-K W13), eager and
    replayed from a CUDA graph."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe

    num_experts, latent_size, intermediate_size, top_k = 64, 3584, 384, 16
    generator = torch.Generator(device="cuda").manual_seed(4321 + num_tokens)
    module, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        expert_layout="n16",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    router_logits = torch.zeros(
        (num_tokens, num_experts), dtype=torch.float32, device="cuda"
    )
    assert num_tokens >= moe._A8W4_SORTED_STAGE1_MIN_M

    def apply():
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )

    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    eager = apply().clone()
    torch.testing.assert_close(eager, expected, atol=2e-3, rtol=8e-2)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply()
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager)


def test_sorted_ready_counters_stay_in_the_registered_region_gfx950() -> None:
    """The one-launch sorted decode's ready counters persist across calls, so
    they land in the region a memory-releasing runtime registers rather than
    in an ordinary allocator segment."""
    from tokenspeed_kernel import workspace
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe

    device = torch.device("cuda", torch.cuda.current_device())
    pool = torch.cuda.MemPool()
    region, cached = workspace._STATE_REGION, moe._SORTED_READY.pop(device, None)
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(pool))
    try:
        ready = moe._sorted_ready_counters(device, 1)
        assert ready is not None
        pointer = ready.data_ptr()
        pools = {
            tuple(segment["segment_pool_id"])
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == device.index
            and segment["address"]
            <= pointer
            < segment["address"] + segment["total_size"]
        }
        assert pools == {tuple(pool.id)}
        del ready
    finally:
        workspace.set_zeroed_state_region(region)
        moe._SORTED_READY.pop(device, None)
        if cached is not None:
            moe._SORTED_READY[device] = cached


@pytest.mark.parametrize(
    ("num_tokens", "num_experts", "top_k", "block_m", "use_minimum_route_chunks"),
    [
        (257, 17, 4, 64, False),
        (4097, 3, 1, 64, False),
        (257, 17, 4, 64, True),
        # K3 width-64 decode: 1,024 routes take the fused one-program
        # histogram and prefix scan; most of the 896 experts stay empty.
        (64, 896, 16, 16, True),
        # Dense 1,024 routes over 256 experts: most experts get a padded block.
        (128, 256, 8, 16, True),
    ],
)
def test_route_sort_contract_gfx950(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    block_m: int,
    use_minimum_route_chunks: bool,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
        _max_padded_route_capacity,
        gluon_moe_sorting,
    )

    generator = torch.Generator().manual_seed(20260829 + num_tokens)
    topk_ids_cpu = torch.randint(
        num_experts,
        (num_tokens, top_k),
        dtype=torch.int32,
        generator=generator,
    )
    topk_ids_cpu.view(-1)[::13] = -1
    topk_weights_cpu = torch.arange(
        num_tokens * top_k,
        dtype=torch.float32,
    ).view(num_tokens, top_k)
    topk_ids = topk_ids_cpu.to("cuda")
    topk_weights = topk_weights_cpu.to("cuda")

    sorted_ids, sorted_weights, sorted_experts, num_valid, _ = gluon_moe_sorting(
        topk_ids,
        topk_weights,
        num_experts,
        1,
        torch.bfloat16,
        block_m,
        use_minimum_route_chunks=use_minimum_route_chunks,
        runtime_rows=False,
        deterministic_order=False,
        single_chunk=False,
    )
    valid_extent, reported_tokens = num_valid.cpu().tolist()
    assert reported_tokens == num_tokens
    assert sorted_ids.numel() == _max_padded_route_capacity(
        num_tokens * top_k,
        num_experts,
        block_m,
    )
    expected_extent = sum(
        ((int((topk_ids_cpu == expert).sum()) + block_m - 1) // block_m) * block_m
        for expert in range(num_experts)
    )
    assert valid_extent == expected_extent

    ids = sorted_ids[:valid_extent].cpu()
    weights = sorted_weights[:valid_extent].cpu()
    experts = sorted_experts[: valid_extent // block_m].cpu()
    expected_routes = {
        (slot << 24) | token
        for token in range(num_tokens)
        for slot in range(top_k)
        if int(topk_ids_cpu[token, slot]) >= 0
    }
    actual_routes: set[int] = set()
    actual_route_count = 0
    for row, packed_tensor in enumerate(ids):
        packed = int(packed_tensor)
        token = packed & 0xFFFFFF
        if token == num_tokens:
            continue
        slot = packed >> 24
        expert = int(experts[row // block_m])
        assert int(topk_ids_cpu[token, slot]) == expert
        assert float(weights[row]) == float(topk_weights_cpu[token, slot])
        actual_routes.add(packed)
        actual_route_count += 1
    assert actual_route_count == len(expected_routes)
    assert actual_routes == expected_routes


def test_package_prefill_sort_localizes_ep_routes_gfx950() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
        gluon_moe_sorting,
    )

    num_tokens, top_k = 19, 16
    num_local_experts, expert_start = 2, 6
    global_ids = torch.arange(top_k, dtype=torch.int32).repeat(num_tokens, 1)
    topk_ids = global_ids.to("cuda")
    topk_weights = torch.arange(
        num_tokens * top_k,
        dtype=torch.float32,
        device="cuda",
    ).view(num_tokens, top_k)
    output = torch.empty(
        (num_tokens, 32),
        dtype=torch.bfloat16,
        device="cuda",
    )

    sorted_ids, sorted_weights, sorted_experts, num_valid, actual_out = (
        gluon_moe_sorting(
            topk_ids,
            topk_weights,
            num_local_experts,
            32,
            torch.bfloat16,
            64,
            use_minimum_route_chunks=False,
            expert_start=expert_start,
            out=output,
            runtime_rows=False,
            deterministic_order=False,
            single_chunk=False,
        )
    )

    valid_extent = int(num_valid[0].cpu())
    assert valid_extent == 128
    assert actual_out.data_ptr() == output.data_ptr()
    experts = sorted_experts[: valid_extent // 64].cpu()
    weights = sorted_weights[:valid_extent].cpu()
    assert experts.tolist() == [0, 1]
    for row, packed_tensor in enumerate(sorted_ids[:valid_extent].cpu()):
        packed = int(packed_tensor)
        token = packed & 0xFFFFFF
        if token == num_tokens:
            continue
        slot = packed >> 24
        local_expert = int(experts[row // 64])
        assert int(global_ids[token, slot]) == expert_start + local_expert
        assert float(weights[row]) == float(token * top_k + slot)


def test_package_prefill_low_density_route_capacity_gfx950() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import (
        _max_padded_route_capacity,
        gluon_moe_sorting,
    )

    num_tokens, top_k, num_experts, block_m = 9, 16, 896, 128
    topk_ids = torch.arange(
        num_tokens * top_k,
        dtype=torch.int32,
        device="cuda",
    ).view(num_tokens, top_k)
    topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
    sorted_ids, _, sorted_experts, num_valid, _ = gluon_moe_sorting(
        topk_ids,
        topk_weights,
        num_experts,
        1,
        torch.bfloat16,
        block_m,
        use_minimum_route_chunks=False,
        runtime_rows=False,
        deterministic_order=False,
        single_chunk=False,
    )

    expected_capacity = _max_padded_route_capacity(
        num_tokens * top_k,
        num_experts,
        block_m,
    )
    assert expected_capacity == 18_432
    assert sorted_ids.numel() == expected_capacity
    assert sorted_experts.numel() == expected_capacity // block_m
    assert int(num_valid[0].cpu()) == expected_capacity


@pytest.mark.parametrize(
    "rows,output_k,scale_rows,block_m,error",
    [
        (64, 128, 64, 64, "complete CDNA4 scale panels"),
        # Scale rows must round up to whole 32-row panels.
        (48, 256, 48, 16, "out_scale must have shape"),
    ],
)
def test_stage1_quantized_output_scale_panels_gfx950(
    monkeypatch, rows, output_k, scale_rows, block_m, error
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import prefill_stage1

    # Test host validation without allowing an undersized buffer onto the GPU.
    kernel = mock.MagicMock()
    monkeypatch.setattr(prefill_stage1, "gluon_mxfp4_moe_stage1_kernel", kernel)
    hidden_states = torch.empty((64, 128), dtype=torch.uint8, device="cuda")
    w1 = torch.empty((1, 2 * output_k, 128), dtype=torch.uint8, device="cuda")
    sorted_ids = torch.zeros(rows, dtype=torch.int32, device="cuda")
    sorted_experts = torch.zeros(rows // block_m, dtype=torch.int32, device="cuda")
    num_valid = torch.tensor([rows, rows], dtype=torch.int32, device="cuda")
    out = torch.empty((rows, output_k // 2), dtype=torch.uint8, device="cuda")
    out_scale = torch.empty(
        (scale_rows, output_k // 32), dtype=torch.uint8, device="cuda"
    )
    a_scale = torch.empty((64, 8), dtype=torch.uint8, device="cuda")
    w_scale = torch.empty((1, 2 * output_k, 8), dtype=torch.uint8, device="cuda")

    with pytest.raises(ValueError, match=error):
        prefill_stage1.invoke_gluon_mxfp4_moe_stage1(
            hidden_states,
            w1,
            sorted_ids,
            sorted_experts,
            num_valid,
            out,
            1,
            w1_scale=w_scale,
            a1_scale=a_scale,
            block_m=block_m,
            sorted_weights=None,
            b_preshuffled=True,
            output_sorted=True,
            output_quantized=True,
            out_scale=out_scale,
            output_k=output_k,
            b_layout=B_LAYOUT_MFMA16.value,
            num_warps=max(1, block_m // 32),
            wide_tile=False,
        )
    kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize(
    "intermediate_size",
    # Below the 256-wide minimum K (one 128-aligned, one not), a 128-wide pad
    # inside the physical K, a width rounding up to the physical K, and the
    # GPT-OSS and Kimi-K3 widths.
    [128, 192, 384, 448, 2880, 3072],
)
def test_package_prefill_intermediate_padding_gfx950(
    monkeypatch: pytest.MonkeyPatch,
    intermediate_size: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import prefill_stage2
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import (
        gluon_mxfp4_fp8_precomputed_situ,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe as fused_moe
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
        preprocess_gluon_mxfp4_gfx950_moe_weights,
    )

    generator = torch.Generator(device="cuda").manual_seed(20260830)
    # One row past the warp-decode bound, so this keeps exercising package
    # prefill wherever that bound is set.
    num_tokens = fused_moe._SITU_WARP_DECODE_MAX_M + 1
    num_experts, top_k = 2, 2
    latent_size = 256
    module, raw = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_ids = (
        torch.arange(
            num_tokens * top_k,
            dtype=torch.int32,
            device="cuda",
        ).view(num_tokens, top_k)
        % num_experts
    )
    topk_weights = torch.full(
        (num_tokens, top_k),
        1.0 / top_k,
        dtype=torch.float32,
        device="cuda",
    )
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module)

    activation_formats = []
    package_prefill = fused_moe._maybe_gluon_package_mxfp4_prefill

    def record_activation_format(*args, **kwargs):
        activation_formats.append(kwargs["activation_format"])
        return package_prefill(*args, **kwargs)

    monkeypatch.setattr(
        fused_moe,
        "_maybe_gluon_package_mxfp4_prefill",
        record_activation_format,
    )

    stage2 = prefill_stage2.invoke_gluon_mxfp4_moe_stage2_1x2
    stage2_widths = []

    def check_stage2_view(inter_states, w2, *args, **kwargs):
        physical_k = (intermediate_size + 255) // 256 * 256
        logical_k = max(256, (intermediate_size + 127) // 128 * 128)
        stage2_widths.append(inter_states.shape[1] * 2)
        assert inter_states.shape[1] * 2 == logical_k
        assert inter_states.stride() == (physical_k // 2, 1)
        assert w2.shape[2] * 2 == physical_k
        assert kwargs["a2_scale"].shape[1] == physical_k // 32
        return stage2(inter_states, w2, *args, **kwargs)

    monkeypatch.setattr(
        prefill_stage2, "invoke_gluon_mxfp4_moe_stage2_1x2", check_stage2_view
    )

    actual = gluon_mxfp4_fp8_precomputed_situ(
        hidden_states,
        topk_weights,
        topk_ids,
        module.w13_weight_triton_tensor,
        module.w2_weight_triton_tensor,
        w13_mx_scale=module.w13_precision_config.b_mx_scale,
        w2_mx_scale=module.w2_precision_config.b_mx_scale,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    assert isinstance(actual, torch.Tensor)
    assert activation_formats == ["e2m1"]
    assert len(stage2_widths) == 1
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)


# Every kernel configuration runs one padded K (384 or 640: an odd number of
# 128-wide K steps inside a 256-aligned physical K) and one unpadded K (256 or
# 512), each with a different top-k, so the atomic configurations see both the
# exact two-route sum and the 16-route rounding bound.
@pytest.mark.parametrize(
    "logical_k,topk,a_format,input_sorted,b_gdot128,force_reduce,block_m,sort_block_m",
    [
        (384, 16, "e2m1", True, True, True, 16, 16),
        (256, 2, "e2m1", True, True, True, 16, 16),
        (640, 2, "e2m1", False, False, False, 16, 32),
        (512, 16, "e2m1", False, False, False, 16, 32),
        (640, 16, "e2m1", True, True, True, 64, 64),
        (512, 2, "e2m1", True, True, True, 64, 64),
        (384, 2, "e2m1", False, False, False, 32, 64),
        (256, 16, "e2m1", False, False, False, 32, 64),
        (384, 16, "e4m3", True, True, True, 64, 64),
        (256, 2, "e4m3", True, True, True, 64, 64),
        (640, 2, "e4m3", False, False, False, 32, 64),
        (512, 16, "e4m3", False, False, False, 32, 64),
        (640, 16, "e2m1", True, False, True, 128, 128),
        (512, 2, "e2m1", True, False, True, 128, 128),
        (384, 2, "e4m3", True, False, False, 128, 128),
        (256, 16, "e4m3", True, False, False, 128, 128),
        (384, 16, "e2m1", False, True, True, 64, 128),
        (256, 2, "e2m1", False, True, True, 64, 128),
        (640, 2, "e4m3", False, True, True, 64, 128),
        (512, 16, "e4m3", False, True, True, 64, 128),
    ],
)
def test_stage2_logical_k_ignores_padding_gfx950(
    logical_k,
    topk,
    a_format,
    input_sorted,
    b_gdot128,
    force_reduce,
    block_m,
    sort_block_m,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import gluon_moe_sorting
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (
        _b_preshuffle_3d,
        invoke_gluon_mxfp4_moe_stage2_1x2,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.preprocess import (
        _make_gdot128_scale_alias,
        _make_gdot128_weight_alias,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
        swizzle_cdna4_mxfp4_scale,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
        shuffle_weight_for_gluon_dot_layout,
    )

    tokens, experts, n = 73, 4, 256
    physical_k = (logical_k + 255) // 256 * 256
    a_div = 1 if a_format == "e4m3" else 2
    generator = torch.Generator(device="cuda").manual_seed(104 + logical_k)
    ids = torch.arange(tokens * topk, device="cuda", dtype=torch.int32)
    ids = (ids % (experts - 1)).view(tokens, topk)
    weights = torch.full((tokens, topk), 1 / topk, device="cuda")
    if topk == 2:
        weights = (
            torch.tensor([0.25, 0.75], device="cuda").expand(tokens, topk).contiguous()
        )
    sorted_ids, sorted_weights, sorted_experts, valid, out = gluon_moe_sorting(
        ids,
        weights,
        experts,
        n,
        torch.bfloat16,
        sort_block_m,
        use_minimum_route_chunks=False,
        runtime_rows=False,
        deterministic_order=False,
        single_chunk=False,
    )
    output_storage = torch.full(
        (tokens, n + 16), 42, dtype=torch.bfloat16, device="cuda"
    )
    out = output_storage[:, :n]
    raw_a = torch.randint(
        0,
        256,
        (tokens * topk, physical_k // a_div),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    if a_format == "e4m3":
        raw_a = ((raw_a.to(torch.float32) % 17 - 8) / 2).to(torch.float8_e4m3fn)
    a_scales = torch.randint(
        124,
        129,
        (tokens * topk, physical_k // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    raw_w = torch.randint(
        0,
        256,
        (experts, n, physical_k // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    w_scales = torch.randint(
        124,
        129,
        (experts, n, physical_k // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    if a_format == "e2m1":
        a_ref = dequantize_mxfp4(raw_a, a_scales)
    else:
        a_ref = raw_a.float() * torch.exp2(a_scales.float() - 127).repeat_interleave(
            32, -1
        )
    w_ref = dequantize_mxfp4(raw_w, w_scales)
    partials = torch.empty((tokens * topk, n), dtype=torch.bfloat16, device="cuda")
    flat_ids = ids.flatten().long()
    flat_weights = weights.flatten().to(torch.bfloat16)
    for expert in range(experts):
        mask = flat_ids == expert
        gemm = (a_ref[mask, :logical_k] @ w_ref[expert, :, :logical_k].T).to(
            torch.bfloat16
        )
        partials[mask] = gemm * flat_weights[mask, None]
    reference = partials.view(tokens, topk, n).float().sum(1).to(torch.bfloat16)

    # Nonzero data and invalid scales make computing a padded K tile observable.
    raw_a.view(torch.uint8)[:, logical_k // a_div :] = 0x7F
    raw_w[:, :, logical_k // 2 :] = 0x77
    a_scales[:, logical_k // 32 :] = 255
    w_scales[:, :, logical_k // 32 :] = 255
    token_ids = sorted_ids & 0xFFFFFF
    route_rows = (
        (token_ids * topk + (sorted_ids >> 24)).clamp(0, tokens * topk - 1).long()
    )
    a = raw_a.view(torch.uint8)[route_rows].view(raw_a.dtype) if input_sorted else raw_a
    sorted_scales = a_scales[route_rows].clone()
    sorted_scales[token_ids >= tokens] = 255
    a_scale = _make_gdot128_scale_alias(
        swizzle_cdna4_mxfp4_scale(sorted_scales.unsqueeze(0)),
        logical_k_packed=None,
    ).squeeze(0)
    w_scale = _make_gdot128_scale_alias(
        swizzle_cdna4_mxfp4_scale(w_scales), logical_k_packed=None
    )
    if b_gdot128:
        w = _make_gdot128_weight_alias(
            shuffle_weight_for_gluon_dot_layout(
                raw_w.transpose(-1, -2), block_k_pk=128, block_n=128
            ),
            preserve_logical_k=False,
        ).view(torch.uint8)
    else:
        w = _b_preshuffle_3d(raw_w)
    a_view = a[:, : logical_k // a_div]

    def run():
        return invoke_gluon_mxfp4_moe_stage2_1x2(
            a_view,
            w,
            sorted_ids,
            sorted_experts,
            valid,
            out,
            topk,
            True,
            initialize_unowned_routes=True,
            w2_scale=w_scale,
            a2_scale=a_scale,
            sorted_weights=sorted_weights,
            block_m=block_m,
            sort_block_m=sort_block_m,
            b_preshuffled=True,
            b_layout=(B_LAYOUT_GDOT128 if b_gdot128 else B_LAYOUT_MFMA16).value,
            force_reduce=force_reduce,
            input_sorted=input_sorted,
            a_format=a_format,
            wide_tile=False,
            out_initialized=False,
        )

    result = run()
    assert result is out
    assert a_view.stride() == (physical_k // a_div, 1)
    assert a_scale.shape == (sorted_ids.numel(), physical_k // 32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        # Every replay must clear the atomic destination, not accumulate into
        # the previous invocation or overwrite the adjacent output columns.
        out.fill_(float("nan"))
        graph.replay()
        assert torch.all(output_storage[:, n:] == 42)
        if force_reduce or topk == 2:
            torch.testing.assert_close(out, reference, rtol=0.0, atol=0.0)
        else:
            # BF16 atomics round after each route; bound cancellation error by
            # the sum of absolute partials, not by the near-zero final sum.
            unit_roundoff = torch.finfo(torch.bfloat16).eps / 2
            gamma = (topk - 1) * unit_roundoff / (1 - (topk - 1) * unit_roundoff)
            magnitude = partials.view(tokens, topk, n).float().abs().sum(1)
            error = (out.float() - reference.float()).abs()
            assert torch.all(error <= (gamma + unit_roundoff) * magnitude)
            assert error.norm() / reference.float().norm() < 0.01


def test_deferred_stage2_masks_uninitialized_remote_routes_gfx950() -> None:
    tokens, topk, experts, width, k = 33, 2, 2, 256, 256
    generator = torch.Generator(device="cuda").manual_seed(20261003)
    x = torch.randint(
        0,
        256,
        (tokens * topk, k // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    w = torch.randint(
        0,
        256,
        (experts, width, k // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    w_scale = _make_gdot128_scale_alias(
        swizzle_cdna4_mxfp4_scale(
            torch.full((experts, width, k // 32), 124, dtype=torch.uint8, device="cuda")
        ),
        logical_k_packed=None,
    )
    weights = torch.full((tokens, topk), 0.5, device="cuda")
    norm_weight = torch.ones(width, dtype=torch.bfloat16, device="cuda")
    base_ids = torch.arange(tokens * topk, dtype=torch.int32, device="cuda").view(
        tokens, topk
    )
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill_uninitialized = torch.utils.deterministic.fill_uninitialized_memory
    try:
        # NaNs in unwritten route rows expose accidental reads after ownership changes.
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        for ids in (base_ids % 4, torch.zeros_like(base_ids)):
            sorted_ids, sorted_weights, sorted_experts, valid, out = gluon_moe_sorting(
                ids,
                weights,
                experts,
                width,
                torch.bfloat16,
                32,
                expert_start=2,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                deterministic_order=False,
                single_chunk=False,
            )
            a_scale = _make_gdot128_scale_alias(
                swizzle_cdna4_mxfp4_scale(
                    torch.full(
                        (1, sorted_ids.numel(), k // 32),
                        124,
                        dtype=torch.uint8,
                        device="cuda",
                    )
                ),
                logical_k_packed=None,
            ).squeeze(0)
            outputs = []
            for initialize in (True, False):
                outputs.append(
                    invoke_gluon_mxfp4_moe_stage2_1x2(
                        x,
                        w,
                        sorted_ids,
                        sorted_experts,
                        valid,
                        out,
                        topk,
                        False,
                        initialize_unowned_routes=initialize,
                        w2_scale=w_scale,
                        a2_scale=a_scale,
                        sorted_weights=sorted_weights,
                        block_m=32,
                        sort_block_m=32,
                        b_preshuffled=False,
                        b_layout=B_LAYOUT_MFMA16.value,
                        force_reduce=True,
                        input_sorted=False,
                        a_format="e2m1",
                        wide_tile=False,
                        out_initialized=False,
                    )
                )
            initialized, uninitialized = outputs
            route_map = gluon_local_route_map(ids, 2, experts)
            owned = route_map >= 0
            torch.testing.assert_close(
                uninitialized[owned], initialized[owned], rtol=0, atol=0
            )
            assert torch.isnan(uninitialized[~owned]).all()
            reduced = [
                routed_input_scale_rmsnorm_sum_gathered(
                    routes,
                    route_map,
                    tokens,
                    topk,
                    weights,
                    norm_weight,
                    1e-6,
                    0.0,
                    False,
                    None,
                    None,
                )
                for routes in outputs
            ]
            torch.testing.assert_close(reduced[1], reduced[0], rtol=0, atol=0)
            assert torch.isfinite(reduced[1]).all()
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill_uninitialized
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.mark.parametrize(
    "num_tokens,num_experts,block_m",
    [
        # Every expert ends on a one-row tail tile.
        pytest.param(289, 16, 16, id="289-16-16"),
        pytest.param(289, 16, 64, id="289-16-64"),
        # Fewer rows per expert than one 64-row tile.
        pytest.param(296, 64, 32, id="296-64-32"),
        # Whole small tiles, a half tile against the 128-row reference.
        pytest.param(320, 16, 32, id="320-16-32"),
        # The last row count that combines with atomics, and the first that
        # reduces in FP32.
        pytest.param(2048, 16, 64, id="2048-16-64"),
        pytest.param(2049, 16, 16, id="2049-16-16"),
    ],
)
def test_tp_situ_package_prefill_tiles_match_block128_gfx950(
    monkeypatch: pytest.MonkeyPatch,
    block_m: int,
    num_tokens: int,
    num_experts: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import prefill_stage2
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import tuning

    stage2 = prefill_stage2.invoke_gluon_mxfp4_moe_stage2_1x2
    selected_combine_modes = []

    def reduce_stage2(*args, **kwargs):
        # Compare tile arithmetic independently of atomic summation order.
        selected_combine_modes.append(kwargs["force_reduce"])
        kwargs["force_reduce"] = True
        return stage2(*args, **kwargs)

    monkeypatch.setattr(
        prefill_stage2, "invoke_gluon_mxfp4_moe_stage2_1x2", reduce_stage2
    )

    generator = torch.Generator(device="cuda").manual_seed(20260828)
    top_k = 16
    latent_size, intermediate_size = 3584, 384
    module, _ = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(
        num_tokens,
        num_experts,
        top_k,
    )
    router_logits = torch.empty((num_tokens, 0), dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)

    monkeypatch.setattr(
        tuning,
        "_select_grouped_moe_block_m",
        lambda *_args: block_m,
    )
    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    monkeypatch.setattr(
        tuning,
        "_select_grouped_moe_block_m",
        lambda *_args: 128,
    )
    block128 = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )

    torch.testing.assert_close(actual, block128, atol=0.0, rtol=0.0)
    assert selected_combine_modes == [num_tokens > 2048] * 2


def test_tp_situ_package_prefill_wide_n_tile_matches_two_waves_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four-wave 64-row stage-1 tiles over N16 banks cover 256 weight columns;
    they keep every output element's K order, so they match two-wave tiles."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import (
        prefill_stage1,
        prefill_stage2,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.tuning import (
        _GroupedMoEConfig,
    )

    stage2 = prefill_stage2.invoke_gluon_mxfp4_moe_stage2_1x2

    def reduce_stage2(*args, **kwargs):
        kwargs["force_reduce"] = True
        return stage2(*args, **kwargs)

    monkeypatch.setattr(
        prefill_stage2, "invoke_gluon_mxfp4_moe_stage2_1x2", reduce_stage2
    )
    stage1_kernel = prefill_stage1.gluon_mxfp4_moe_stage1_kernel
    stage1_tiles = []

    class RecordStage1Tile:
        def __getitem__(self, grid):
            launch = stage1_kernel[grid]

            def run(*args, **kwargs):
                stage1_tiles.append(
                    (kwargs["BLOCK_M"], kwargs["BLOCK_N"], kwargs["num_warps"])
                )
                return launch(*args, **kwargs)

            return run

    monkeypatch.setattr(
        prefill_stage1, "gluon_mxfp4_moe_stage1_kernel", RecordStage1Tile()
    )

    num_tokens = 4608
    num_experts, latent_size, intermediate_size, top_k = 16, 3584, 384, 16
    generator = torch.Generator(device="cuda").manual_seed(20261128)
    module, _ = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        expert_layout="n16",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    router_logits = torch.empty((num_tokens, 0), dtype=torch.float32, device="cuda")

    def apply(stage1_num_warps: int) -> torch.Tensor:
        monkeypatch.setattr(
            moe,
            "_select_grouped_moe_config",
            lambda *_args, **_kwargs: _GroupedMoEConfig(
                64,
                stage1_num_warps,
                use_minimum_route_chunks=False,
                runtime_rows=False,
                wide_tiles=False,
            ),
        )
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )

    wide_n = apply(4)
    two_waves = apply(2)
    assert stage1_tiles == [(64, 256, 4), (64, 128, 2)]
    torch.testing.assert_close(wide_n, two_waves, atol=0.0, rtol=0.0)


# Above 2048 rows TP E2M1 reduces in FP32 instead of atomics, so runs are exact.
@pytest.mark.parametrize("num_tokens", [2304, 4096])
def test_tp_situ_package_prefill_accepts_prequantized_row_shards_gfx950(
    num_tokens: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
        _quantize_mxfp4_activation,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.scale_layout import (
        empty_swizzled_cdna4_mxfp4_scale,
    )

    generator = torch.Generator(device="cuda").manual_seed(20261030)
    top_k, num_experts = 16, 64
    latent_size, intermediate_size = 3584, 384
    module, _ = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, num_experts, top_k)
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    expected = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )

    # Quantize consecutive row shards in place, as each rank does before a gather.
    packed = torch.full(
        (num_tokens, latent_size // 2), 0x77, dtype=torch.uint8, device="cuda"
    )
    scales = empty_swizzled_cdna4_mxfp4_scale(
        num_tokens, latent_size // 32, device=hidden_states.device
    )
    scales.fill_(0x55)
    shard = num_tokens // 2
    for first in (0, shard):
        rows = slice(first, first + shard)
        _quantize_mxfp4_activation(
            hidden_states[rows],
            out=(packed[rows], scales[:, first // 32 :][:, : shard // 32]),
        )
    reference = _quantize_mxfp4_activation(hidden_states)
    assert torch.equal(packed, reference[0])
    assert torch.equal(scales, reference[1])

    actual = kernel_moe_apply(
        plan,
        (packed, scales),
        module,
        None,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "num_tokens,num_experts,block_m", [(2049, 16, 64), (300, 64, 16), (320, 64, 32)]
)
def test_tp_situ_package_prefill_xcd_tile_order_is_exact_gfx950(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    num_experts: int,
    block_m: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import (
        prefill_stage1,
        prefill_stage2,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import tuning

    stage2 = prefill_stage2.invoke_gluon_mxfp4_moe_stage2_1x2
    stage2_calls = []

    def reduce_stage2(*args, **kwargs):
        # The XCD order applies to the scratch-and-reduce combine.
        stage2_calls.append(kwargs["force_reduce"])
        kwargs["force_reduce"] = True
        return stage2(*args, **kwargs)

    monkeypatch.setattr(
        prefill_stage2, "invoke_gluon_mxfp4_moe_stage2_1x2", reduce_stage2
    )
    monkeypatch.setattr(tuning, "_select_grouped_moe_block_m", lambda *_args: block_m)

    generator = torch.Generator(device="cuda").manual_seed(20261028)
    top_k = 16
    latent_size, intermediate_size = 3584, 384
    module, _ = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    # Uneven expert loads leave many padded route tiles without routes.
    topk_ids = (
        torch.rand(num_tokens, num_experts, device="cuda", generator=generator)
        .pow(4)
        .topk(top_k, dim=1)
        .indices.to(torch.int32)
    )
    topk_weights = torch.rand(
        num_tokens, top_k, device="cuda", generator=generator
    ).softmax(dim=-1)
    router_logits = torch.empty((num_tokens, 0), dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)

    def run():
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).clone()

    assert prefill_stage1._NUM_XCDS == prefill_stage2._NUM_XCDS == 8
    xcd_order = run()
    monkeypatch.setattr(prefill_stage1, "_NUM_XCDS", 1)
    monkeypatch.setattr(prefill_stage2, "_NUM_XCDS", 1)
    linear_order = run()

    assert len(stage2_calls) == 2
    assert torch.isfinite(xcd_order).all()
    assert torch.equal(xcd_order, linear_order)


def test_tp_situ_package_prefill_minimum_route_chunks_keep_reduced_bits_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Minimum route chunks only move routes within an expert, so the
    # scratch-and-reduce combine keeps its bits (the Kimi K3.1 sort past
    # 2048 rows takes them).
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import prefill_stage2
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe as fused_moe

    stage2 = prefill_stage2.invoke_gluon_mxfp4_moe_stage2_1x2

    def reduce_stage2(*args, **kwargs):
        kwargs["force_reduce"] = True
        return stage2(*args, **kwargs)

    monkeypatch.setattr(
        prefill_stage2, "invoke_gluon_mxfp4_moe_stage2_1x2", reduce_stage2
    )
    select = fused_moe._select_grouped_moe_config
    minimum_chunks = []

    def select_chunks(*args, **kwargs):
        config = select(*args, **kwargs)
        return config._replace(use_minimum_route_chunks=minimum_chunks[-1])

    monkeypatch.setattr(fused_moe, "_select_grouped_moe_config", select_chunks)

    generator = torch.Generator(device="cuda").manual_seed(20261226)
    num_tokens, num_experts, top_k = 3072, 64, 16
    latent_size, intermediate_size = 3584, 384
    module, _ = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    # Skewed loads put more than one 1024-route chunk on the busiest experts.
    expert_bias = torch.linspace(1.0, 4.0, num_experts, device="cuda")
    topk_ids = (
        (
            torch.rand(num_tokens, num_experts, device="cuda", generator=generator)
            * expert_bias
        )
        .topk(top_k, dim=1)
        .indices.to(torch.int32)
    )
    topk_weights = torch.rand(
        num_tokens, top_k, device="cuda", generator=generator
    ).softmax(dim=-1)
    assert torch.bincount(topk_ids.flatten()).max() > 1024
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)

    outputs = []
    for minimum in (False, True):
        minimum_chunks.append(minimum)
        outputs.append(
            kernel_moe_apply(
                plan,
                hidden_states,
                module,
                None,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                routing_staged=False,
            ).clone()
        )
    assert torch.isfinite(outputs[0]).all()
    assert torch.equal(outputs[0], outputs[1])


def test_ep_situ_package_prefill_matches_reference_gfx950(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as gluon_mxfp4

    generator = torch.Generator(device="cuda").manual_seed(20260830)
    # Exercise a ragged MXFP8 tile beyond this plan's four-row A16 decode path.
    num_tokens, top_k = 33, 16
    num_local_experts, num_experts = 2, 16
    ep_size, ep_rank = 8, 3
    latent_size, intermediate_size = 3584, 3072
    module, raw = _make_mxfp4_module(
        num_experts=num_local_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    module.num_experts = num_experts
    module.num_local_experts = num_local_experts
    module.ep_size = ep_size
    module.ep_rank = ep_rank
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    global_ids = torch.arange(num_experts, dtype=torch.int32, device="cuda")
    topk_ids = torch.stack(
        [torch.roll(global_ids, token) for token in range(num_tokens)]
    )
    topk_weights = torch.softmax(
        torch.randn(
            num_tokens,
            top_k,
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        ),
        dim=-1,
    )
    router_logits = torch.empty((num_tokens, 0), dtype=torch.float32, device="cuda")
    plan = _a8w4_ep_plan(intermediate_size)
    assert plan["apply_kernel_name"] == _A8W4_EP_APPLY
    kernel_moe_process_weights(plan, module)
    output_storage = torch.empty(
        (num_tokens, latent_size + 7168),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    output = output_storage[:, :latent_size]
    assert not output.is_contiguous()

    prefill_calls = []
    package_prefill = gluon_mxfp4.mxfp8_situ_prefill

    def record_prefill(*args, **kwargs):
        prefill_calls.append(
            (args[0].dtype, kwargs["expert_start"], kwargs["global_experts"])
        )
        return package_prefill(*args, **kwargs)

    monkeypatch.setattr(
        gluon_mxfp4,
        "mxfp8_situ_prefill",
        record_prefill,
    )

    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        out=output,
        routing_staged=False,
    )
    expert_start = ep_rank * num_local_experts
    local_ids = topk_ids - expert_start
    local_mask = (local_ids >= 0) & (local_ids < num_local_experts)
    local_ids = torch.where(local_mask, local_ids, torch.full_like(local_ids, -1))
    local_weights = torch.where(
        local_mask,
        topk_weights,
        torch.zeros_like(topk_weights),
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        local_ids,
        local_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    assert actual.data_ptr() == output.data_ptr()
    assert prefill_calls == [(torch.bfloat16, ep_rank * num_local_experts, num_experts)]
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            out=output,
            routing_staged=False,
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, atol=2e-3, rtol=8e-2)


# Route-direct, deduplicated route-direct, and narrow and wide expert-sorted.
@pytest.mark.parametrize("num_tokens", [1, 3, 4, 8, 32, 64])
def test_tp_situ_deferred_topk_reduce_returns_slot_rows_gfx950(num_tokens: int) -> None:
    """Route-direct and expert-sorted decode hand back their top-k slot rows,
    whose slot-order sum is the finalized output bit for bit; paths without a
    separate top-k reduce finalize as before."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe

    generator = torch.Generator(device="cuda").manual_seed(20261030 + num_tokens)
    module, _ = _make_mxfp4_module(
        num_experts=16,
        latent_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens,
        3584,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, 16, 16)
    router_logits = torch.zeros(num_tokens, 16, dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=384,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)

    def apply(defer_topk_reduce: bool):
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            defer_topk_reduce=defer_topk_reduce,
            routing_staged=False,
        )

    finalized = apply(defer_topk_reduce=False)
    deferred = apply(defer_topk_reduce=True)
    sorted_tiles = num_tokens >= moe._A8W4_SORTED_STAGE1_MIN_M
    if not sorted_tiles and moe._use_a8w4_combined_topk(num_tokens, False):
        torch.testing.assert_close(deferred, finalized, atol=0, rtol=0)
        return
    assert deferred.shape == (num_tokens * 16, 3584) and deferred.is_contiguous()
    summed = torch.zeros(num_tokens, 3584, dtype=torch.float32, device="cuda")
    for slot in range(16):
        summed += deferred.view(num_tokens, 16, 3584)[:, slot].float()
    torch.testing.assert_close(summed.to(torch.bfloat16), finalized, atol=0, rtol=0)


# Deduplicated route-direct, and narrow and wide expert-sorted.
@pytest.mark.parametrize("num_tokens", [2, 8, 64])
def test_tp_situ_decode_reads_upstream_fp8_input_gfx950(num_tokens: int) -> None:
    """Decode takes a producer's FP8 copy of its input for one call: the
    dynamic quantizer's own copy reproduces the output bit for bit, another
    copy is what the experts read, and a mismatched one is refused."""
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
        _dynamic_fp8_quantize,
    )

    generator = torch.Generator(device="cuda").manual_seed(20261031 + num_tokens)
    module, _ = _make_mxfp4_module(
        num_experts=16,
        latent_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    other = torch.randn(
        num_tokens, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, 16, 16)
    router_logits = torch.zeros(num_tokens, 16, dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=384,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["apply_kernel_name"] == "gluon_mxfp4_a8w4_situ_precomputed_moe_apply"
    kernel_moe_process_weights(plan, module)

    def apply(x, quantized=None):
        module._situ_input_fp8 = quantized
        out = kernel_moe_apply(
            plan,
            x,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).clone()
        assert module._situ_input_fp8 is None
        return out

    expected = apply(hidden_states)
    torch.testing.assert_close(
        apply(hidden_states, _dynamic_fp8_quantize(hidden_states)),
        expected,
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        apply(hidden_states, _dynamic_fp8_quantize(other)), apply(other), atol=0, rtol=0
    )
    fp8, scale = _dynamic_fp8_quantize(hidden_states)
    with pytest.raises(ValueError, match="x_quantized"):
        apply(hidden_states, (fp8[:, :-16], scale))


@pytest.mark.parametrize("num_tokens", [1, 3, 4, 64])
def test_tp_situ_joint_shared_projection_gfx950(num_tokens: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20260818 + num_tokens)
    module, _ = _make_mxfp4_module(
        num_experts=16,
        latent_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=generator,
    )
    hidden_states = torch.randn(
        num_tokens,
        3584,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, 16, 16)
    router_logits = torch.zeros(num_tokens, 16, dtype=torch.float32, device="cuda")
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=384,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)
    routed_reference = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    shared_input = torch.randn(
        num_tokens, 768, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    shared_weight = torch.randn(
        7168, 768, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    shared_reference = shared_input @ shared_weight.T
    shared_out = torch.empty_like(shared_reference)

    routed, shared = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        shared_input=shared_input,
        shared_weight=shared_weight,
        shared_out=shared_out,
        routing_staged=False,
    )

    if num_tokens == 64:
        # Sorted and route-direct GEMMs have different accumulation orders.
        torch.testing.assert_close(routed, routed_reference, atol=2e-3, rtol=8e-2)
    else:
        torch.testing.assert_close(routed, routed_reference, atol=0, rtol=0)
    assert shared.data_ptr() == shared_out.data_ptr()
    torch.testing.assert_close(shared, shared_reference, atol=0.125, rtol=2e-2)

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_routed, captured_shared = kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_input=shared_input,
            shared_weight=shared_weight,
            shared_out=shared_out,
            routing_staged=False,
        )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured_routed, routed, atol=0, rtol=0)
    torch.testing.assert_close(captured_shared, shared_reference, atol=0.125, rtol=2e-2)


@pytest.mark.parametrize(
    "num_tokens",
    # Widths the warp-decode bound now covers that it did not at 16. 32 and 64
    # are Kimi-K3 decode at concurrency 8 and 16 with EAGLE3; 17 is the first
    # row past the old bound; 288 is K3.1's 6-token verify of 48 requests.
    [17, 32, 64, 288],
)
def test_situ_warp_decode_matches_reference_above_old_bound_gfx950(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The warp-decode path must be correct at the widths the bound admits.

    Raising the bound moves these widths off package prefill, so the numerics
    that used to be supplied by the tiled kernels are now supplied by the
    warp-decode ones. Nothing else covered them: the existing decode tests stop
    at 16, which is exactly where the bound used to be.
    """
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe as fused_moe

    assert num_tokens <= fused_moe._SITU_WARP_DECODE_MAX_M

    generator = torch.Generator(device="cuda").manual_seed(20260916 + num_tokens)
    top_k = 16
    num_local_experts, num_experts = 2, 16
    ep_size, ep_rank = 8, 3
    latent_size, intermediate_size = 3584, 3072
    module, raw = _make_mxfp4_module(
        num_experts=num_local_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    module.num_experts = num_experts
    module.num_local_experts = num_local_experts
    module.ep_size = ep_size
    module.ep_rank = ep_rank
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    global_ids = torch.arange(num_experts, dtype=torch.int32, device="cuda")
    topk_ids = torch.stack(
        [torch.roll(global_ids, token) for token in range(num_tokens)]
    )
    topk_weights = torch.softmax(
        torch.randn(
            num_tokens,
            top_k,
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        ),
        dim=-1,
    )
    router_logits = torch.empty((num_tokens, 0), dtype=torch.float32, device="cuda")
    plan = _a8w4_ep_plan(intermediate_size)
    kernel_moe_process_weights(plan, module)
    output_storage = torch.empty(
        (num_tokens, latent_size + 7168),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    routed_out = output_storage[:, :latent_size]

    # Assert the routing, not just the numbers: a silent fall back to package
    # prefill would still produce a correct result and hide the regression.
    package_prefill_calls = []
    package_prefill = fused_moe._maybe_gluon_package_mxfp4_prefill

    def record_package_prefill(*args, **kwargs):
        package_prefill_calls.append(num_tokens)
        return package_prefill(*args, **kwargs)

    monkeypatch.setattr(
        fused_moe,
        "_maybe_gluon_package_mxfp4_prefill",
        record_package_prefill,
    )

    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        out=routed_out,
        routing_staged=False,
    )

    assert package_prefill_calls == []

    expert_start = ep_rank * num_local_experts
    local_ids = topk_ids - expert_start
    local_mask = (local_ids >= 0) & (local_ids < num_local_experts)
    local_ids = torch.where(local_mask, local_ids, torch.full_like(local_ids, -1))
    local_weights = torch.where(
        local_mask,
        topk_weights,
        torch.zeros_like(topk_weights),
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        local_ids,
        local_weights,
        activation_dtype=torch.bfloat16,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)


# Each shape runs two rows of a pairwise covering array over (partial dtype,
# split-major partials, masked routes), so every shape and top-k sees both
# partial dtypes and both masking modes.
@pytest.mark.parametrize(
    (
        "num_tokens",
        "topk",
        "width",
        "column_stride",
        "partial_dtype",
        "split_major",
        "mask_invalid_routes",
    ),
    [
        pytest.param(1, 1, 1, 1, torch.bfloat16, False, False, id="1-1-bf16"),
        pytest.param(1, 1, 1, 1, torch.float32, False, True, id="1-1-fp32-mask"),
        pytest.param(
            5, 2, 127, 2, torch.float32, True, False, id="5-2-strided-fp32-split"
        ),
        pytest.param(
            5, 2, 127, 2, torch.bfloat16, True, True, id="5-2-strided-bf16-split-mask"
        ),
        pytest.param(31, 4, 257, 1, torch.bfloat16, False, False, id="31-4-bf16"),
        pytest.param(31, 4, 257, 1, torch.float32, False, True, id="31-4-fp32-mask"),
        pytest.param(
            96, 16, 3584, 1, torch.float32, True, False, id="96-16-fp32-split"
        ),
        pytest.param(
            96, 16, 3584, 1, torch.bfloat16, True, True, id="96-16-bf16-split-mask"
        ),
        pytest.param(513, 8, 7168, 1, torch.bfloat16, False, False, id="513-8-bf16"),
        pytest.param(513, 8, 7168, 1, torch.float32, False, True, id="513-8-fp32-mask"),
        # The largest prefill chunk, once.
        pytest.param(
            8192, 16, 3584, 1, torch.bfloat16, False, True, id="8192-16-bf16-mask"
        ),
    ],
)
def test_partial_reduce_matches_reference_gfx950(
    num_tokens: int,
    topk: int,
    width: int,
    column_stride: int,
    partial_dtype: torch.dtype,
    split_major: bool,
    mask_invalid_routes: bool,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage2 import (
        gluon_mxfp4_moe_stage2_reduce_kernel,
    )

    generator = torch.Generator(device="cuda").manual_seed(42)
    partials = torch.randn(
        (num_tokens, topk, width * column_stride),
        dtype=partial_dtype,
        device="cuda",
        generator=generator,
    )
    if split_major:
        partials = partials.transpose(0, 1).contiguous().transpose(0, 1)
    partials = partials[:, :, ::column_stride]
    num_experts = 4
    route_ids = (
        torch.arange(num_tokens * topk, dtype=torch.int32, device="cuda").view(
            num_tokens, topk
        )
        % num_experts
    )
    if mask_invalid_routes:
        route_ids.view(-1)[::3] = -1
        route_ids.view(-1)[1::5] = num_experts
        # A producer never writes these rows; reading one would yield NaN.
        partials[(route_ids < 0) | (route_ids >= num_experts)] = float("nan")
    valid = (route_ids >= 0) & (route_ids < num_experts)
    expected = torch.zeros((num_tokens, width), dtype=torch.float32, device="cuda")
    for slot in range(topk):
        rows = partials[:, slot].float()
        if mask_invalid_routes:
            rows = torch.where(valid[:, slot, None], rows, 0.0)
        expected += rows
    expected = expected.to(torch.bfloat16)
    actual = torch.empty(
        (num_tokens, width * column_stride), dtype=torch.bfloat16, device="cuda"
    )[:, ::column_stride]

    gluon_mxfp4_moe_stage2_reduce_kernel[(num_tokens * ((width + 255) // 256),)](
        partials,
        actual,
        num_tokens,
        width,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        actual.stride(0),
        actual.stride(1),
        BLOCK_N=256,
        BLOCK_M=1,
        TOP_K=topk,
        MASK_INVALID_ROUTES=mask_invalid_routes,
        route_ids_ptr=route_ids,
        stride_rt=route_ids.stride(0),
        stride_rs=route_ids.stride(1),
        expert_start=0,
        num_experts=num_experts,
        num_warps=1,
    )

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("use_minimum_route_chunks", [False, True])
def test_route_sort_reuses_compilation_gfx950(use_minimum_route_chunks: bool) -> None:
    from contextlib import ExitStack

    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import moe_sorting
    from utils import assert_no_triton_compile

    def run(tokens: int) -> None:
        weights, ids = make_round_robin_topk(tokens, 16, 4)
        sorted_ids, _, sorted_experts, valid, _ = moe_sorting.gluon_moe_sorting(
            ids,
            weights,
            16,
            1,
            torch.bfloat16,
            16,
            use_minimum_route_chunks=use_minimum_route_chunks,
            runtime_rows=False,
            deterministic_order=False,
            single_chunk=False,
        )
        assert valid[1].item() == tokens
        counts = torch.bincount(ids.flatten().to(torch.int64), minlength=16)
        padded = ((counts + 15) // 16) * 16
        assert valid[0].item() == padded.sum().item()
        offset = 0
        for expert, (count, extent) in enumerate(zip(counts.tolist(), padded.tolist())):
            assert torch.all(
                sorted_experts[offset // 16 : (offset + extent) // 16] == expert
            )
            assert torch.all(
                sorted_ids[offset + count : offset + extent] == ((4 << 24) | tokens)
            )
            offset += extent

    # Warm one route program and each program-scan width, then vary exact counts.
    for tokens in (129, 257, 513):
        run(tokens)
    with ExitStack() as stack:
        for kernel in (
            moe_sorting.gluon_mxfp4_moe_sort_histogram_prefix_gfx950,
            moe_sorting._moe_sorting_stage1_kernel,
            moe_sorting._moe_sorting_stage2_kernel,
            moe_sorting._moe_sorting_stage3_kernel,
            moe_sorting._moe_sorting_stage4_kernel,
        ):
            stack.enter_context(assert_no_triton_compile(kernel))
        for tokens in (143, 191, 255, 271, 383, 511, 527, 639, 767):
            run(tokens)


@pytest.mark.parametrize("intermediate_size", [384, 512])
def test_sorted_situ_dispatch_and_compilation_gfx950(monkeypatch, intermediate_size):
    from contextlib import ExitStack

    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe, warp_decode
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
        preprocess_gluon_mxfp4_gfx950_moe_weights,
    )
    from utils import assert_no_triton_compile

    generator = torch.Generator(device="cuda").manual_seed(17)
    module, raw = _make_mxfp4_module(
        num_experts=16,
        latent_size=512,
        intermediate_size=intermediate_size,
        top_k=4,
        generator=generator,
    )
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module, preshuffle=True)
    # Exercise the low-level sorted kernels at changing M within the production
    # dispatch bound, which admits M from 2 through 288.
    if intermediate_size != 384:

        class UnexpectedSortedKernel:
            def __getitem__(self, grid):
                pytest.fail("unsupported intermediate selected the sorted kernel")

        monkeypatch.setattr(
            moe,
            "_warp_decode_precomputed_situ_sorted_stage1_kernel",
            UnexpectedSortedKernel(),
        )

    def run(tokens):
        x = 0.1 * torch.randn(
            tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
        )
        weights, ids = make_round_robin_topk(tokens, 16, 4)
        actual = moe.gluon_mxfp4_fp8_precomputed_situ(
            x,
            weights,
            ids,
            module.w13_weight_triton_tensor,
            module.w2_weight_triton_tensor,
            w13_mx_scale=module.w13_precision_config.b_mx_scale,
            w2_mx_scale=module.w2_precision_config.b_mx_scale,
            situ_beta=4.0,
            situ_linear_beta=25.0,
        )
        expected = mxfp4_situ_moe_experts(
            x,
            raw["w13_weight"],
            raw["w13_scale"],
            raw["w2_weight"],
            raw["w2_scale"],
            ids,
            weights,
            activation_dtype=torch.bfloat16,
            situ_beta=4.0,
            situ_linear_beta=25.0,
        )
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=8e-2)

    run(64)
    if intermediate_size == 384:
        # Stage 2 narrows its W2 tile through _A8W4_SORTED_STAGE2_NARROW_MAX_M
        # tokens, and _A8W4_SORTED_FUSED_ROWS run both stages in one launch;
        # warm each at aligned and unaligned M.
        for tokens in (65, 32, 33, 8, 9):
            run(tokens)
        with ExitStack() as stack:
            for kernel in (
                warp_decode._warp_decode_precomputed_situ_sorted_stage1_kernel,
                warp_decode._warp_decode_sorted_stage2_fp8_mxfp4_kernel,
                warp_decode._warp_decode_sorted_fused_kernel,
            ):
                stack.enter_context(assert_no_triton_compile(kernel))
            for tokens in (2, 5, 12, 17, 48, 49, 70, 97, 130):
                run(tokens)


# The sorted bound, one full row block at the deduplicated reference's last
# row, and past that reference.
@pytest.mark.parametrize("tokens", [2, 16, 31])
def test_sorted_situ_from_two_verify_requests_matches_route_direct_gfx950(
    monkeypatch, tokens
):
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
        preprocess_gluon_mxfp4_gfx950_moe_weights,
    )

    generator = torch.Generator(device="cuda").manual_seed(23)
    module, _ = _make_mxfp4_module(
        num_experts=16,
        latent_size=512,
        intermediate_size=384,
        top_k=4,
        generator=generator,
    )
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module, preshuffle=True)
    x = 0.1 * torch.randn(
        tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    scores = torch.rand(tokens, 16, device="cuda", generator=generator)
    ids = torch.argsort(scores, dim=1)[:, :4].to(torch.int32)
    # Neighbouring verify tokens of one request often route to the same experts.
    pairs = tokens // 2
    ids[1 : 2 * pairs : 2] = ids[0 : 2 * pairs : 2].flip(1)
    weights = torch.rand(tokens, 4, device="cuda", generator=generator)

    # The cooperative W13 ring sums K in route-direct order.
    monkeypatch.setattr(moe, "_A8W4_SORTED_FUSED_ROWS", range(0))
    monkeypatch.setattr(moe, "_A8W4_SORTED_STAGE1_SPLITK_MIN_M", 1 << 30)
    sorted_kernel = moe._warp_decode_precomputed_situ_sorted_stage1_kernel

    class CountingSortedKernel:
        launches = 0

        def __getitem__(self, grid):
            CountingSortedKernel.launches += 1
            return sorted_kernel[grid]

    monkeypatch.setattr(
        moe,
        "_warp_decode_precomputed_situ_sorted_stage1_kernel",
        CountingSortedKernel(),
    )

    def apply():
        return moe.gluon_mxfp4_fp8_precomputed_situ(
            x,
            weights,
            ids,
            module.w13_weight_triton_tensor,
            module.w2_weight_triton_tensor,
            w13_mx_scale=module.w13_precision_config.b_mx_scale,
            w2_mx_scale=module.w2_precision_config.b_mx_scale,
            situ_beta=4.0,
            situ_linear_beta=25.0,
        )

    actual = apply()
    assert CountingSortedKernel.launches == 1
    monkeypatch.setattr(moe, "_A8W4_SORTED_STAGE1_MIN_M", 1 << 30)
    expected = apply()
    assert CountingSortedKernel.launches == 1
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "tokens,expert_start", [(1, 0), (2, 0), (7, 0), (4, 8), (12, 8), (16, 8)]
)
def test_dedup_stage1_matches_route_direct_gfx950(monkeypatch, tokens, expert_start):
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import moe
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
        preprocess_gluon_mxfp4_gfx950_moe_weights,
    )

    num_local_experts, top_k = 16, 4
    # An EP shard owns experts [expert_start, expert_start + 16) of 32.
    global_num_experts = num_local_experts + 2 * expert_start
    generator = torch.Generator(device="cuda").manual_seed(29)
    module, _ = _make_mxfp4_module(
        num_experts=num_local_experts,
        latent_size=512,
        intermediate_size=384,
        top_k=top_k,
        generator=generator,
    )
    preprocess_gluon_mxfp4_gfx950_moe_weights({}, module, preshuffle=True)
    x = 0.1 * torch.randn(
        tokens, 512, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    # Each row reuses half the previous row's experts, as consecutive verify tokens do.
    order = torch.randperm(global_num_experts, device="cuda", generator=generator)
    window = 2 * torch.arange(tokens, device="cuda")[:, None] + torch.arange(
        top_k, device="cuda"
    )
    ids = order[window % global_num_experts].to(torch.int32)
    weights = torch.rand(tokens, top_k, device="cuda", generator=generator)

    monkeypatch.setattr(moe, "_A8W4_SORTED_STAGE1_MIN_M", 1 << 30)
    dedup_kernel = moe._warp_decode_precomputed_situ_dedup_stage1_kernel

    class CountingDedupKernel:
        launches = 0

        def __getitem__(self, grid):
            CountingDedupKernel.launches += 1
            return dedup_kernel[grid]

    monkeypatch.setattr(
        moe, "_warp_decode_precomputed_situ_dedup_stage1_kernel", CountingDedupKernel()
    )

    def apply():
        return moe.gluon_mxfp4_fp8_precomputed_situ(
            x,
            weights,
            ids,
            module.w13_weight_triton_tensor,
            module.w2_weight_triton_tensor,
            w13_mx_scale=module.w13_precision_config.b_mx_scale,
            w2_mx_scale=module.w2_precision_config.b_mx_scale,
            situ_beta=4.0,
            situ_linear_beta=25.0,
            expert_start=expert_start,
            global_num_experts=global_num_experts,
        )

    actual = apply()
    expected_launches = 1 if tokens >= 2 else 0
    assert CountingDedupKernel.launches == expected_launches
    monkeypatch.setattr(moe, "_A8W4_STAGE1_DEDUP_MIN_M", 1 << 30)
    expected = apply()
    assert CountingDedupKernel.launches == expected_launches
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_tp_situ_prefill_warmup_covers_serving_rows_gfx950() -> None:
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4 import (
        moe_sorting,
        prefill_stage1,
        prefill_stage2,
        scale,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused import quantize
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import (
        _quantize_mxfp4_activation,
    )
    from utils import assert_no_triton_compile

    generator = torch.Generator(device="cuda").manual_seed(20261031)
    top_k, num_experts = 4, 16
    latent_size, intermediate_size = 512, 384
    module, _ = _make_mxfp4_module(
        num_experts=num_experts,
        latent_size=latent_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate_size,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    kernel_moe_process_weights(plan, module)

    def apply(x, rows):
        weights, ids = make_round_robin_topk(rows, num_experts, top_k)
        return kernel_moe_apply(
            plan,
            x,
            module,
            None,
            topk_weights=weights,
            topk_ids=ids,
            routing_staged=False,
        )

    # The startup prefill runs inside kernel_warmup at the chunk size.
    max_rows = 2600
    hidden = 0.1 * torch.randn(
        max_rows,
        latent_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    with kernel_warmup(enabled=True):
        apply(hidden, max_rows)

    # Serving chunks cross every tile, reduction and alignment bound below it.
    kernels = [
        kernel
        for module_ in (moe_sorting, prefill_stage1, prefill_stage2, scale, quantize)
        for kernel in vars(module_).values()
        if hasattr(kernel, "_do_compile")
    ]
    with assert_no_triton_compile(*kernels):
        for rows in (289, 296, 383, 384, 513, 1000, 1500, 2047, 2049, 2600):
            x = hidden[:rows]
            assert torch.isfinite(apply(x, rows)).all()
            assert torch.isfinite(apply(_quantize_mxfp4_activation(x), rows)).all()
