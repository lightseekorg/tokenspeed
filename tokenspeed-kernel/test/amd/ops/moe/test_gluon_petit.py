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

from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_plan
from tokenspeed_kernel.ops.moe.gluon import (
    _DSV4_PROFILE,
    _DSV41_FLASH_DSPARK_PROFILE,
    _DSV41_FLASH_PROFILE,
    _GPT_OSS_120B_PROFILE,
    _KIMI_K3_PROFILE,
    _MUSE_SPARK_PROFILE,
    _build_workspace,
    _GluonPetitState,
    _import_petit_kernel,
    _largest_max_tokens_per_rank,
    _megamoe_config,
    _Profile,
    _validate_layer,
    _Workspace,
    gluon_petit_mxfp4_megamoe_apply,
    gluon_petit_mxfp4_megamoe_weights,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.selection import NoKernelFoundError


@pytest.mark.parametrize(
    "profile",
    [_GPT_OSS_120B_PROFILE, _DSV4_PROFILE, _KIMI_K3_PROFILE, _MUSE_SPARK_PROFILE],
)
def test_petit_plan_selects_gluon_registration(profile, mi350_platform) -> None:
    with mock.patch(
        "tokenspeed_kernel.selection.current_platform", return_value=mi350_platform
    ):
        plan = moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation=profile.activation,
            requires_deferred_finalize=True,
            routing_mode="precomputed_topk",
            a2a_backend="gluon_petit",
            ep_size=8,
            persistent_max_num_tokens_per_gpu=8192,
            ispp=profile.logical_intermediate,
            hidden=profile.model_dim,
            swiglu_form="generalized" if profile.has_bias else None,
            activation_clamped=profile.has_bias,
            expert_id_repeats=False,
            internal_activation_dtype="mxfp4",
            with_bias=profile.has_bias,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            solution="gluon",
        )

    assert plan["solution"] == "gluon"
    assert plan["apply_kernel_name"] == "gluon_petit_mxfp4_megamoe_apply"
    assert plan["weight_preprocessor"] is gluon_petit_mxfp4_megamoe_weights
    assert plan["a2a_backend"] == "gluon_petit"
    # Per-route consumers take the unsummed routes.
    assert plan["supports_deferred_finalize"]


def test_petit_cannot_replace_explicit_deepep(mi350_platform) -> None:
    with mock.patch(
        "tokenspeed_kernel.selection.current_platform", return_value=mi350_platform
    ), pytest.raises(NoKernelFoundError):
        moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            a2a_backend="deepep",
            ep_size=8,
            ispp=2880,
            hidden=2880,
            swiglu_form="generalized",
            activation_clamped=True,
            expert_id_repeats=False,
            internal_activation_dtype="mxfp4",
            with_bias=True,
            fast_math=True,
            combine_order="rank",
            features=frozenset(),
            solution="gluon",
        )


@pytest.mark.parametrize("ep_size,selected", [(4, True), (8, True), (2, False)])
def test_petit_plan_ep_sizes(ep_size, selected, mi350_platform) -> None:
    profile = _DSV41_FLASH_PROFILE
    with mock.patch(
        "tokenspeed_kernel.selection.current_platform", return_value=mi350_platform
    ):
        try:
            plan = moe_plan(
                "mxfp4",
                input_dtype=torch.bfloat16,
                activation="swiglu",
                routing_mode="precomputed_topk",
                a2a_backend="gluon_petit",
                ep_size=ep_size,
                persistent_max_num_tokens_per_gpu=8192,
                ispp=profile.logical_intermediate,
                hidden=profile.model_dim,
                swiglu_form="standard",
                activation_clamped=True,
                expert_id_repeats=False,
                internal_activation_dtype="mxfp4",
                with_bias=False,
                fast_math=True,
                combine_order="rank",
                features=frozenset(),
                solution="gluon",
            )
        except NoKernelFoundError:
            plan = None
    assert (plan is not None) == selected


def _gpt_oss_layer(ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=128,
        top_k=4,
        hidden_size=2880,
        intermediate_size=2880,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=128 // ep_size,
        activation="swiglu",
        swiglu_beta=1.0,
        swiglu_arg=SimpleNamespace(alpha=1.702, limit=7.0),
        w13_input_layout="interleaved",
        w13_weight_bias=object(),
        w2_weight_bias=object(),
    )


def _dsv4_layer(limit: float | None, ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=384,
        top_k=6,
        hidden_size=7168,
        intermediate_size=3072,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=384 // ep_size,
        activation="swiglu",
        swiglu_beta=None,
        swiglu_arg=SimpleNamespace(alpha=None, limit=limit),
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


def _muse_spark_layer(ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=256,
        top_k=8,
        hidden_size=4096,
        intermediate_size=4096,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=256 // ep_size,
        activation="silu",
        swiglu_beta=None,
        swiglu_arg=None,
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


def test_validate_layer_selects_muse_spark_profile() -> None:
    assert _validate_layer(_muse_spark_layer()) == _MUSE_SPARK_PROFILE


def test_validate_layer_selects_gpt_oss_120b_profile() -> None:
    assert _validate_layer(_gpt_oss_layer()) == _GPT_OSS_120B_PROFILE


def test_validate_layer_preserves_dsv4_activation_contract() -> None:
    assert _validate_layer(_dsv4_layer(None)) == _DSV4_PROFILE
    with pytest.raises(ValueError, match="does not support an activation clamp"):
        _validate_layer(_dsv4_layer(10.0))


def _dsv41_layer(profile: _Profile, ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=profile.num_experts,
        top_k=profile.top_k,
        hidden_size=profile.model_dim,
        intermediate_size=profile.logical_intermediate,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=profile.num_experts // ep_size,
        activation="swiglu",
        swiglu_beta=None,
        swiglu_arg=SimpleNamespace(alpha=None, limit=10.0),
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


def _kimi_k3_layer(ep_size: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=896,
        top_k=16,
        hidden_size=3584,
        intermediate_size=3072,
        ep_size=ep_size,
        tp_size=1,
        num_local_experts=896 // ep_size,
        activation="situ",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        swiglu_beta=None,
        swiglu_arg=None,
        w13_input_layout="concatenated",
        w13_weight_bias=None,
        w2_weight_bias=None,
    )


@pytest.mark.parametrize(
    "profile", [_DSV41_FLASH_PROFILE, _DSV41_FLASH_DSPARK_PROFILE], ids=lambda p: p.name
)
@pytest.mark.parametrize("ep_size", [4, 8])
def test_validate_layer_accepts_dsv41_at_ep4_and_ep8(profile, ep_size) -> None:
    layer = _dsv41_layer(profile, ep_size)
    assert _validate_layer(layer) == profile


# One profile that supports only EP8 and one that also supports EP4.
@pytest.mark.parametrize(
    "build,ep_size,error",
    [
        (_gpt_oss_layer, 4, "supports EP8 for gpt_oss_120b; got EP4"),
        (
            partial(_dsv41_layer, _DSV41_FLASH_PROFILE),
            2,
            "supports EP4/8 for dsv41_flash; got EP2",
        ),
    ],
    ids=["gpt_oss_120b-ep4", "dsv41_flash-ep2"],
)
def test_validate_layer_rejects_ep_sizes_outside_the_profile(
    build, ep_size, error
) -> None:
    # Each layer is valid at the default EP8, so only the EP size can trigger the error.
    _validate_layer(build())
    with pytest.raises(ValueError, match=error):
        _validate_layer(build(ep_size=ep_size))


@pytest.mark.parametrize(
    "profile,world_size,error",
    [
        (_DSV4_PROFILE, 4, "world size of 8 for dsv4; got 4"),
        (_DSV41_FLASH_PROFILE, 2, "world size of 4/8 for dsv41_flash; got 2"),
    ],
    ids=["dsv4-ws4", "dsv41_flash-ws2"],
)
def test_workspace_rejects_world_size_outside_the_profile(
    profile, world_size, error
) -> None:
    # The workspace is sized from the process group, which _validate_layer never
    # sees; only the missing process group is faked.
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.is_initialized", return_value=True
        ),
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.get_world_size",
            return_value=world_size,
        ),
        pytest.raises(RuntimeError, match=error),
    ):
        _build_workspace(torch.device("cuda", 0), profile, 8192)


def test_megamoe_config_sizes_the_workspace_for_its_capacity() -> None:
    # 7808 is the largest DSv4.1 Flash capacity at EP4.
    config = _megamoe_config(_DSV41_FLASH_PROFILE, 4, 7808)
    info = _import_petit_kernel().ops.mega_moe_workspace_info(0, config._solution_id)
    assert config.max_tokens_per_rank == info.max_tokens_per_rank == 7808


def test_megamoe_config_rejects_a_partial_token_block() -> None:
    with pytest.raises(ValueError, match="positive multiple of 32"):
        _megamoe_config(_DSV41_FLASH_PROFILE, 4, 1000)


def test_workspace_names_the_largest_capacity_that_fits() -> None:
    # The DSv4.1 Flash heap at EP4 passes 32-bit offsets above 7808 rows.
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.is_initialized", return_value=True
        ),
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon.dist.get_world_size", return_value=4
        ),
        pytest.raises(
            ValueError,
            match="fits at most 7808 tokens per rank for dsv41_flash at EP4; got 8192",
        ),
    ):
        _build_workspace(torch.device("cuda", 0), _DSV41_FLASH_PROFILE, 8192)


def test_capacity_search_propagates_errors_other_than_the_heap_size() -> None:
    # Only a workspace past 32-bit offsets means "does not fit".
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._megamoe_config",
            side_effect=ValueError("unsupported activation"),
        ),
        pytest.raises(ValueError, match="unsupported activation"),
    ):
        _largest_max_tokens_per_rank.__wrapped__(_DSV41_FLASH_PROFILE, 4)


def test_apply_refuses_more_rows_than_the_workspace_holds() -> None:
    profile = _DSV41_FLASH_PROFILE
    config = mock.Mock(max_tokens_per_rank=4)
    workspace = SimpleNamespace(config=config, heap=object(), inputs=None)
    state = _GluonPetitState(
        profile=profile,
        w13_weight=torch.empty(0),
        w2_weight=torch.empty(0),
        w13_scale=torch.empty(0),
        w2_scale=torch.empty(0),
        w13_bias=None,
        w2_bias=None,
    )
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._get_workspace", return_value=workspace
        ),
        pytest.raises(
            ValueError, match="received 5 tokens on one rank; its workspace holds 4"
        ),
    ):
        gluon_petit_mxfp4_megamoe_apply(
            plan={},
            x=torch.empty((5, profile.model_dim), dtype=torch.bfloat16),
            w=SimpleNamespace(_moe_backend_state=state),
            router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
            topk_weights=torch.empty((5, profile.top_k), dtype=torch.float32),
            topk_ids=torch.empty((5, profile.top_k), dtype=torch.int32),
            num_tokens_global=5,
            max_num_tokens_per_gpu=5,
            do_finalize=True,
            enable_pdl=False,
            low_latency=None,
            overlap_fn=None,
        )
    config.quantize.assert_not_called()


def test_weight_preprocessor_requires_a_capacity() -> None:
    with pytest.raises(ValueError, match="persistent_max_num_tokens_per_gpu"):
        gluon_petit_mxfp4_megamoe_weights(plan={}, w=torch.nn.Module())


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({}, None),
        ({"activation": "silu"}, "SiTU"),
        ({"activation_situ_beta": 3.0}, "SiTU"),
        ({"activation_situ_linear_beta": 24.0}, "SiTU"),
        ({"swiglu_beta": 1.0}, "SiTU"),
        ({"swiglu_arg": SimpleNamespace(alpha=None, limit=7.0)}, "SiTU"),
        ({"w13_input_layout": "interleaved"}, "concatenated"),
        ({"w13_weight_bias": object()}, "bias"),
        ({"w2_weight_bias": object()}, "bias"),
    ],
)
def test_validate_layer_preserves_kimi_k3_activation_contract(overrides, error):
    layer = SimpleNamespace(**{**vars(_kimi_k3_layer()), **overrides})
    if error:
        with pytest.raises(ValueError, match=error):
            _validate_layer(layer)
    else:
        assert _validate_layer(layer) == _KIMI_K3_PROFILE


def _register_parameter(
    module: torch.nn.Module,
    name: str,
    shape: tuple[int, ...],
) -> None:
    module.register_parameter(
        name,
        torch.nn.Parameter(torch.ones(shape, dtype=torch.uint8), requires_grad=False),
    )


def test_weight_preprocessor_repacks_and_releases_source_parameters() -> None:
    module = torch.nn.Module()
    _register_parameter(module, "w13_weight", (2, 64, 32))
    _register_parameter(module, "w13_weight_scale", (2, 64, 2))
    _register_parameter(module, "w2_weight", (2, 64, 16))
    _register_parameter(module, "w2_weight_scale", (2, 64, 1))
    module.w13_weight_bias = None
    module.w2_weight_bias = None
    module._moe_backend_state = None
    profile = _Profile(
        name="test",
        num_experts=2,
        top_k=1,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    layouts = []

    def repack(
        data: torch.Tensor,
        scales: torch.Tensor | None,
        *,
        layout: object,
        petit_format: bool,
    ):
        assert petit_format
        layouts.append(layout)
        if scales is None:
            return data
        return data, scales

    workspace = mock.Mock()
    native_layout = object()
    petit_kernel = SimpleNamespace(
        MEGA_MOE_SORTED_TOKEN_BLOCK=32,
        MoeKernelLayout=SimpleNamespace(native_mxfp4=native_layout),
        repack_moe_kernel_layout=repack,
    )
    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._validate_layer",
            return_value=profile,
        ),
        mock.patch("tokenspeed_kernel.ops.moe.gluon._build_workspace", workspace),
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._import_petit_kernel",
            return_value=petit_kernel,
        ),
        mock.patch("tokenspeed_kernel.ops.moe.gluon.torch.cuda.empty_cache"),
    ):
        gluon_petit_mxfp4_megamoe_weights(
            plan={"persistent_max_num_tokens_per_gpu": 1000}, w=module
        )

    state = module._moe_backend_state
    assert state.profile == profile
    # The capacity rounds up to Petit's 32-row sorted-token block.
    assert workspace.call_args.args[1:] == (profile, 1024)
    assert state.w13_weight.shape == (2, 64, 256)
    assert state.w13_scale.shape == (2, 64, 16)
    assert state.w2_weight.shape == (2, 512, 16)
    assert state.w2_scale.shape == (2, 512, 1)
    assert layouts == [native_layout, native_layout]
    for name in (
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    ):
        assert getattr(module, name) is None


def test_apply_keeps_zero_token_rank_in_collective() -> None:
    profile = _Profile(
        name="test",
        num_experts=8,
        top_k=1,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    inputs = SimpleNamespace(
        tokens=torch.empty((4, 32), dtype=torch.uint8),
        scales=torch.empty((4, 2), dtype=torch.uint8),
        expert_ids=torch.empty((4, 1), dtype=torch.int32),
        expert_weights=torch.empty((4, 1), dtype=torch.float32),
    )
    config = mock.Mock(max_tokens_per_rank=4)
    config.run.side_effect = lambda *args, **kwargs: kwargs["out"]
    workspace = SimpleNamespace(config=config, heap=object(), inputs=inputs)
    layer = SimpleNamespace(
        _moe_backend_state=_GluonPetitState(
            profile=profile,
            w13_weight=torch.empty(0),
            w2_weight=torch.empty(0),
            w13_scale=torch.empty(0),
            w2_scale=torch.empty(0),
            w13_bias=None,
            w2_bias=None,
        )
    )
    overlap = mock.Mock()
    x = torch.empty((0, profile.model_dim), dtype=torch.bfloat16)

    with mock.patch(
        "tokenspeed_kernel.ops.moe.gluon._get_workspace",
        return_value=workspace,
    ):
        output = gluon_petit_mxfp4_megamoe_apply(
            plan={},
            x=x,
            w=layer,
            router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
            topk_weights=torch.empty((0, 1), dtype=torch.float32),
            topk_ids=torch.empty((0, 1), dtype=torch.int32),
            num_tokens_global=1,
            max_num_tokens_per_gpu=1,
            do_finalize=True,
            enable_pdl=False,
            low_latency=None,
            overlap_fn=overlap,
        )

    assert output.shape == (0, profile.model_dim)
    config.quantize.assert_not_called()
    config.run.assert_called_once()
    assert config.run.call_args.args[5] == 0
    overlap.assert_called_once_with()


@pytest.mark.parametrize(
    "warming,capturing,compiles", [(True, False, 1), (False, False, 0), (True, True, 0)]
)
def test_apply_compiles_every_variant_once_under_startup_warmup(
    warming, capturing, compiles
) -> None:
    profile = _Profile(
        name="test",
        num_experts=8,
        top_k=1,
        model_dim=64,
        logical_intermediate=32,
        inter_dim=32,
        has_bias=False,
        activation="silu",
    )
    inputs = SimpleNamespace(
        tokens=torch.empty((4, 32), dtype=torch.uint8),
        scales=torch.empty((4, 2), dtype=torch.uint8),
        expert_ids=torch.empty((4, 1), dtype=torch.int32),
        expert_weights=torch.empty((4, 1), dtype=torch.float32),
    )
    config = mock.Mock(max_tokens_per_rank=4)
    config.run.side_effect = lambda *args, **kwargs: kwargs["out"]
    heap = object()
    workspace = _Workspace(config=config, heap=heap, inputs=inputs)
    state = _GluonPetitState(
        profile=profile,
        w13_weight=torch.empty(0),
        w2_weight=torch.empty(0),
        w13_scale=torch.empty(0),
        w2_scale=torch.empty(0),
        w13_bias=None,
        w2_bias=None,
    )
    layer = SimpleNamespace(_moe_backend_state=state)
    x = torch.empty((0, profile.model_dim), dtype=torch.bfloat16)

    with (
        mock.patch(
            "tokenspeed_kernel.ops.moe.gluon._get_workspace", return_value=workspace
        ),
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=capturing),
        kernel_warmup(enabled=warming),
    ):
        # Two layers of one profile: the variants compile once per workspace.
        for _ in range(2):
            gluon_petit_mxfp4_megamoe_apply(
                plan={},
                x=x,
                w=layer,
                router_logits=torch.empty((0, 0), dtype=torch.bfloat16),
                topk_weights=torch.empty((0, 1), dtype=torch.float32),
                topk_ids=torch.empty((0, 1), dtype=torch.int32),
                num_tokens_global=1,
                max_num_tokens_per_gpu=1,
                do_finalize=True,
                enable_pdl=False,
                low_latency=None,
                overlap_fn=None,
            )

    assert config.compile_variants.call_count == compiles
    if compiles:
        call = config.compile_variants.call_args
        assert call.args == (
            heap,
            state.w13_weight,
            state.w2_weight,
            state.w13_scale,
            state.w2_scale,
        )
        assert call.kwargs == {
            "w13_bias": None,
            "w2_bias": None,
            "inputs": inputs,
        }
    # The serving launches are unchanged.
    assert config.run.call_count == 2
