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

"""Compatibility and isolation checks for the private MoE tactic policy."""

import functools
import inspect

import pytest
import torch
from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
    _CLUSTER_POLICY_TAG,
    _SM107_MXFP4_CLUSTER_POLICY_TAG,
    _clone,
    _cluster_persistent_configs,
    _cluster_persistent_verified,
    _entrypoints,
    _module_cluster_persistent_configs,
    _prefer_tile_32,
    _register_private,
    _require_runner_rebinding,
    _require_tactic_hooks,
    _without_cluster_persistent,
)

_CLONE_VALUE = object()


def test_function_rebinding_does_not_mutate_upstream():
    sentinel = object()

    def original(x, *, value):
        return x, value, _CLONE_VALUE

    clone = _clone(original, {**original.__globals__, "_CLONE_VALUE": sentinel})
    assert clone(3, value=4) == (3, 4, sentinel)
    assert inspect.signature(clone) == inspect.signature(original)
    assert original(3, value=4) == (3, 4, _CLONE_VALUE)
    assert original.__globals__["_CLONE_VALUE"] is not sentinel


def test_operator_names_are_private():
    def register(name, *, mutates_args):
        return name, mutates_args

    assert _register_private(register, "flashinfer::moe", mutates_args=("out",)) == (
        "tokenspeed_flashinfer_route_init::moe",
        ("out",),
    )
    with pytest.raises(RuntimeError, match="Unexpected FlashInfer operator"):
        _register_private(register, "another::moe", mutates_args=())


def test_tile_32_filter_accepts_ffi_arrays():
    tvm_ffi = pytest.importorskip("tvm_ffi")
    tactics = [
        tvm_ffi.Array([8, 1]),
        tvm_ffi.Array([32, 2]),
        tvm_ffi.Array([16, 3]),
        tvm_ffi.Array([32, 4]),
    ]
    assert _prefer_tile_32(tactics) == [tactics[1], tactics[3]]
    without_tile_32 = [tactics[0], tactics[2]]
    assert _prefer_tile_32(without_tile_32) is without_tile_32


_QWEN38 = dict(top_k=10, num_local_experts=128, intermediate_size=640, num_experts=512)
_QWEN38_TP1 = {**_QWEN38, "num_local_experts": 512}
_KIMI_K3 = dict(top_k=16, num_local_experts=896, intermediate_size=384, num_experts=896)


def _moe_runner_and_inputs(
    num_tokens,
    hidden_size,
    weight_dtype,
    geometry=_QWEN38,
    *,
    device="cpu",
    act_dtype="Bfloat16",
    first_fc1_config=-1,
):
    core = pytest.importorskip("flashinfer.fused_moe.core")
    inputs_module = pytest.importorskip("flashinfer.fused_moe.shared.inputs")
    enums = pytest.importorskip("flashinfer.tllm_enums")
    tvm_ffi = pytest.importorskip("tvm_ffi")
    tactics = [tvm_ffi.Array([8, 1]), tvm_ffi.Array([32, 2])]

    class MoeOp:
        def trtllm_get_valid_moe_configs(self, *query_key):
            return tactics

        def trtllm_get_valid_moe_factorizations(self, *query_key):
            # Config -1 is never cluster-persistent; first_fc1_config may name one.
            return [
                [8, 1, first_fc1_config, -1, 1],
                [32, 2, -1, -1, 1],
            ]

    runner = _entrypoints()["TrtllmMoERunner"](
        MoeOp(),
        top_k=geometry["top_k"],
        num_local_experts=geometry["num_local_experts"],
        dtype_act=enums.DtypeTrtllmGen[act_dtype],
        dtype_weights=enums.DtypeTrtllmGen[weight_dtype],
        fp8_quantization_type=enums.Fp8QuantizationType.NoneFp8,
        hidden_size=hidden_size,
        intermediate_size=geometry["intermediate_size"],
        num_experts=geometry["num_experts"],
    )
    inputs = [None] * len(inputs_module.MoeRunnerInputs._FIELDS)
    hidden_index = inputs_module.MoeRunnerInputs._FIELDS.index("hidden_states")
    inputs[hidden_index] = torch.empty((num_tokens, hidden_size), device=device)
    return core, runner, inputs, tactics, hidden_index


def _input_shapes(inputs):
    return tuple(tuple(tensor.shape) if tensor is not None else () for tensor in inputs)


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "weight_dtype", "targeted"),
    [
        (4, 2560, "E2m1", True),
        (32, 2560, "E2m1", True),
        (33, 2560, "E2m1", False),
        (128, 2560, "E2m1", False),
        (4, 4096, "E2m1", False),
        (4, 2560, "Bfloat16", False),
    ],
)
def test_tactic_cache_key_changes_only_for_target_shape(
    num_tokens, hidden_size, weight_dtype, targeted
):
    core, runner, inputs, tactics, _ = _moe_runner_and_inputs(
        num_tokens, hidden_size, weight_dtype
    )
    autotuner = pytest.importorskip("flashinfer.autotuner")
    upstream_extras = core.TrtllmMoERunner.get_cache_key_extras(runner, inputs)
    # Tensor properties stay invariant; the target profile adds the policy tag.
    assert runner.get_cache_key_extras(inputs) == upstream_extras
    key = core.AutoTuner._get_cache_key(
        "test_moe",
        runner,
        _input_shapes(inputs),
        autotuner.TuningConfig(),
        upstream_extras,
    )
    policy = (*upstream_extras, _CLUSTER_POLICY_TAG)
    if targeted:
        assert key.extras == (*policy, "tokenspeed-qwen38-tile32-v1")
    else:
        assert key.extras == policy


@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "weight_dtype", "geometry", "targeted"),
    [
        (64, 2560, "E2m1", _QWEN38_TP1, False),
        (128, 2560, "E2m1", _QWEN38_TP1, True),
        (256, 2560, "E2m1", _QWEN38_TP1, True),
        (512, 2560, "E2m1", _QWEN38_TP1, True),
        (768, 2560, "E2m1", _QWEN38_TP1, False),
        (1024, 2560, "E2m1", _QWEN38_TP1, False),
        (128, 2560, "Bfloat16", _QWEN38_TP1, False),
        (128, 2560, "E2m1", {**_QWEN38_TP1, "num_local_experts": 256}, False),
        (128, 2560, "E2m1", {**_QWEN38_TP1, "num_local_experts": 384}, False),
        (128, 2048, "E2m1", {**_QWEN38_TP1, "intermediate_size": 512}, False),
        (128, 2560, "E2m1", {**_QWEN38_TP1, "top_k": 8}, False),
    ],
)
def test_qwen38_tp1_decode_policy_tags_only_its_buckets(
    num_tokens, hidden_size, weight_dtype, geometry, targeted
):
    core, runner, inputs, _, _ = _moe_runner_and_inputs(
        num_tokens, hidden_size, weight_dtype, geometry
    )
    autotuner = pytest.importorskip("flashinfer.autotuner")
    extras = runner.get_cache_key_extras(inputs)
    key = core.AutoTuner._get_cache_key(
        "test_moe", runner, _input_shapes(inputs), autotuner.TuningConfig(), extras
    )
    policy = (*extras, _CLUSTER_POLICY_TAG)
    if targeted:
        assert key.extras == (*policy, "tokenspeed-qwen38-tile32-v1")
    else:
        assert key.extras == policy


@pytest.mark.parametrize(
    ("num_tokens", "weight_dtype", "geometry", "targeted"),
    [
        (256, "MxE2m1", _KIMI_K3, True),
        (512, "MxE2m1", _KIMI_K3, True),
        (128, "MxE2m1", _KIMI_K3, False),
        (768, "MxE2m1", _KIMI_K3, False),
        (256, "E2m1", _KIMI_K3, False),
        (256, "MxE2m1", {**_KIMI_K3, "num_local_experts": 112}, False),
    ],
)
def test_kimi_k3_decode_policy_tags_only_its_buckets(
    num_tokens, weight_dtype, geometry, targeted
):
    core, runner, inputs, _, _ = _moe_runner_and_inputs(
        num_tokens, 3584, weight_dtype, geometry
    )
    autotuner = pytest.importorskip("flashinfer.autotuner")
    extras = runner.get_cache_key_extras(inputs)
    key = core.AutoTuner._get_cache_key(
        "test_moe", runner, _input_shapes(inputs), autotuner.TuningConfig(), extras
    )
    policy = (*extras, _CLUSTER_POLICY_TAG)
    if targeted:
        assert key.extras == (*policy, "tokenspeed-kimi-k3-tile32-v1")
    else:
        assert key.extras == policy


def _is_blackwell():
    from tokenspeed_kernel.platform import current_platform

    platform = current_platform()
    return platform.is_nvidia and platform.arch_version.major == 10


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_blackwell(),
    reason="the cluster filter reads the Blackwell TRT-LLM MoE module's kernel list",
)
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "targeted"),
    [(4, 2560, True), (33, 2560, False), (4, 4096, False)],
)
def test_valid_tactics_apply_the_target_policy(num_tokens, hidden_size, targeted):
    _, runner, inputs, tactics, _ = _moe_runner_and_inputs(
        num_tokens, hidden_size, "E2m1", device="cuda"
    )
    expected = [tactics[1]] if targeted else tactics
    assert runner.get_valid_tactics(inputs, None) == expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_blackwell(),
    reason="the cluster filter reads the Blackwell TRT-LLM MoE module's kernel list",
)
@pytest.mark.parametrize(
    ("num_tokens", "targeted"), [(64, False), (128, True), (1024, False)]
)
def test_qwen38_tp1_decode_valid_tactics_keep_tile_32(num_tokens, targeted):
    _, runner, inputs, tactics, _ = _moe_runner_and_inputs(
        num_tokens, 2560, "E2m1", _QWEN38_TP1, device="cuda"
    )
    expected = [tactics[1]] if targeted else tactics
    assert runner.get_valid_tactics(inputs, None) == expected


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_blackwell(),
    reason="the cluster filter reads the Blackwell TRT-LLM MoE module's kernel list",
)
@pytest.mark.parametrize(("num_tokens", "targeted"), [(256, True), (128, False)])
def test_kimi_k3_decode_valid_tactics_keep_tile_32(num_tokens, targeted):
    _, runner, inputs, tactics, _ = _moe_runner_and_inputs(
        num_tokens, 3584, "MxE2m1", _KIMI_K3, device="cuda"
    )
    expected = [tactics[1]] if targeted else tactics
    assert runner.get_valid_tactics(inputs, None) == expected


@pytest.mark.parametrize(
    ("dtype_act", "dtype_weights", "capability", "kept"),
    [
        ("MxE4m3", "MxE2m1", (10, 7), True),
        ("MxE4m3", "MxE2m1", (10, 3), False),
        ("MxE4m3", "MxE2m1", (10, 0), False),
        ("MxE4m3", "E2m1", (10, 7), False),
        ("Bfloat16", "MxE2m1", (10, 7), False),
        ("E2m1", "E2m1", (10, 7), False),
    ],
)
def test_cluster_persistent_tactics_are_kept_only_where_verified(
    dtype_act, dtype_weights, capability, kept
):
    assert _cluster_persistent_verified(dtype_act, dtype_weights, capability) is kept


def _is_sm107():
    return torch.cuda.get_device_capability() == (10, 7)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _is_blackwell(),
    reason="the cluster policy follows the Blackwell or Rubin device",
)
@pytest.mark.parametrize(
    ("act_dtype", "weight_dtype", "kept_on_sm107"),
    [
        ("MxE4m3", "MxE2m1", True),
        ("Bfloat16", "MxE2m1", False),
        ("E2m1", "E2m1", False),
    ],
)
def test_sm107_mxfp4_policy_keeps_cluster_persistent_tactics(
    act_dtype, weight_dtype, kept_on_sm107
):
    configs = _module_cluster_persistent_configs(_is_sm107())
    core, runner, inputs, tactics, _ = _moe_runner_and_inputs(
        8192,
        3584,
        weight_dtype,
        _KIMI_K3,
        device="cuda",
        act_dtype=act_dtype,
        first_fc1_config=min(configs),
    )
    autotuner = pytest.importorskip("flashinfer.autotuner")
    extras = runner.get_cache_key_extras(inputs)
    key = core.AutoTuner._get_cache_key(
        "test_moe", runner, _input_shapes(inputs), autotuner.TuningConfig(), extras
    )
    if kept_on_sm107 and _is_sm107():
        assert runner.get_valid_tactics(inputs, None) == tactics
        assert key.extras == (*extras, _SM107_MXFP4_CLUSTER_POLICY_TAG)
        assert key.extras != (*extras, _CLUSTER_POLICY_TAG)
    else:
        assert runner.get_valid_tactics(inputs, None) == [tactics[1]]
        assert key.extras == (*extras, _CLUSTER_POLICY_TAG)


def _metainfo(*entries, length=None):
    body = "".join(
        '{nullptr, 0, 1, "bmm", 512, "hash", 0\n'
        f", /* mClusterDimX */ {x}\n, /* mClusterDimY */ {y}\n"
        f", /* mClusterDimZ */ {z}\n, /* mFallbackClusterDimX */ 1\n"
        f", /* mTileScheduler */ gemm::TileScheduler({scheduler})\n"
        " }, gemm::SmVersion::Sm100f},\n"
        for x, y, z, scheduler in entries
    )
    count = len(entries) if length is None else length
    return (
        f"static constexpr size_t tllmGenBatchedGemmListLen = {count};\n"
        "static const batchedGemm::BatchedGemmConfig tllmGenBatchedGemmList[] = {\n"
        f"{body}}};\n"
    )


def test_cluster_persistent_configs_need_a_cluster_and_the_dynamic_scheduler():
    header = _metainfo(
        (1, 1, 1, 1),  # one CTA, dynamic persistent
        (2, 1, 1, 0),  # 2-CTA cluster, static
        (2, 1, 1, 1),  # 2-CTA cluster, dynamic persistent
        (1, 1, 4, 1),  # cluster along z, dynamic persistent
    )
    assert _cluster_persistent_configs(header) == {2, 3}
    with pytest.raises(RuntimeError, match="list"):
        _cluster_persistent_configs(_metainfo((2, 1, 1, 1), length=2))
    with pytest.raises(RuntimeError, match="entry"):
        _cluster_persistent_configs(
            _metainfo((2, 1, 1, 1)).replace("mTileScheduler", "mOther")
        )


def test_cluster_filter_drops_tactics_with_either_gemm_in_the_set():
    da_tuner = pytest.importorskip("flashinfer.fused_moe.da_tuner")
    tvm_ffi = pytest.importorskip("tvm_ffi")

    def tactic(tile, config, fc1, fc2):
        return da_tuner.FactorizedTactic((tile, config), tile, fc1, fc2)

    space = da_tuner.FactorizedTacticSpace(
        [
            tactic(8, 0, 10, 20),
            tactic(8, 1, 11, 20),
            tactic(8, 2, 10, 21),
            tactic(32, 3, 12, 22),
        ],
        {8: (8, 0), 32: (32, 3)},
    )
    tactics = [tvm_ffi.Array([8, 0]), tvm_ffi.Array([8, 1]), tvm_ffi.Array([8, 2])]
    kept = _without_cluster_persistent(tactics, space, frozenset({11, 21}))
    assert kept == [tactics[0]]
    assert _without_cluster_persistent(tactics, space, frozenset()) == tactics


@pytest.mark.parametrize(
    "caller_tokens,profile_tokens", [(4, 64), (8192, 1), (8192, 32)]
)
def test_profile_cache_lookup_matches_stored_winner(caller_tokens, profile_tokens):
    core, runner, caller_inputs, tactics, hidden_index = _moe_runner_and_inputs(
        caller_tokens, 2560, "E2m1"
    )
    autotuner = pytest.importorskip("flashinfer.autotuner")
    profile_inputs = list(caller_inputs)
    profile_inputs[hidden_index] = torch.empty((profile_tokens, 2560))
    profile_shapes = _input_shapes(profile_inputs)
    config = autotuner.TuningConfig()
    tuner = core.AutoTuner()
    stored = core.AutoTuner._get_cache_key(
        "test_moe",
        runner,
        profile_shapes,
        config,
        runner.get_cache_key_extras(profile_inputs),
    )
    winner = tactics[1] if profile_tokens <= 32 else tactics[0]
    tuner.profiling_cache[stored] = (winner, None)
    # This is choose_one's lookup: target profile shapes plus caller tensors.
    hit, _, actual, _ = tuner.search_cache(
        "test_moe", [runner], profile_shapes, config, inputs=caller_inputs
    )
    assert hit
    assert actual is winner
    assert ("tokenspeed-qwen38-tile32-v1" in stored.extras) == (profile_tokens <= 32)
    other = core.AutoTuner._get_cache_key(
        "test_moe",
        runner,
        _input_shapes(caller_inputs),
        config,
        runner.get_cache_key_extras(caller_inputs),
    )
    assert stored != other  # Different token profiles still select independently.


def test_serving_lookup_uses_mapped_profile_for_policy_tag():
    core, runner, inputs, _, hidden_index = _moe_runner_and_inputs(33, 2560, "E2m1")
    autotuner = pytest.importorskip("flashinfer.autotuner")
    config = autotuner.TuningConfig(
        dynamic_tensor_specs=(
            autotuner.DynamicTensorSpec(
                input_idx=(hidden_index,),
                dim_idx=(0,),
                gen_tuning_buckets=(32, 64),
                map_to_tuning_buckets=lambda tokens: 32,
            ),
        )
    )
    key = core.AutoTuner._get_cache_key(
        "test_moe",
        runner,
        _input_shapes(inputs),
        config,
        runner.get_cache_key_extras(inputs),
    )
    assert key.nearest_profile[hidden_index][0] == 32
    assert key.extras[-1] == "tokenspeed-qwen38-tile32-v1"
    profile_shapes = list(key.nearest_profile)
    profile_shapes[hidden_index] = (64, 2560)
    explicit = core.AutoTuner._get_cache_key(
        "test_moe",
        runner,
        _input_shapes(inputs),
        config,
        runner.get_cache_key_extras(inputs),
        nearest_profile=tuple(profile_shapes),
    )
    assert explicit.nearest_profile[hidden_index][0] == 64
    assert "tokenspeed-qwen38-tile32-v1" not in explicit.extras


def test_cache_key_hook_preserves_stock_runner_keys():
    core = pytest.importorskip("flashinfer.fused_moe.core")
    autotuner = pytest.importorskip("flashinfer.autotuner")
    stock_runner = object()
    shapes = ((4, 2560),)
    config = autotuner.TuningConfig()
    expected = core.AutoTuner._get_cache_key(
        "test_stock", stock_runner, shapes, config, ("explicit-extra",)
    )
    _entrypoints()
    actual = core.AutoTuner._get_cache_key(
        "test_stock", stock_runner, shapes, config, ("explicit-extra",)
    )
    assert actual == expected
    assert actual.extras == ("explicit-extra",)


def test_tactic_hooks_must_exist_on_upstream_runner():
    class CacheOnly:
        def get_cache_key_extras(self, inputs):
            return ()

    class TacticsOnly:
        def get_valid_tactics(self, inputs, profile):
            return []

    class InheritedHooks(CacheOnly, TacticsOnly):
        pass

    _require_tactic_hooks(InheritedHooks)
    with pytest.raises(RuntimeError, match="get_cache_key_extras"):
        _require_tactic_hooks(TacticsOnly)
    with pytest.raises(RuntimeError, match="get_valid_tactics"):
        _require_tactic_hooks(CacheOnly)


def test_runner_rebinding_requires_cloned_global_reference():
    def uses_runner():
        return TrtllmMoERunner

    def omits_runner():
        return None

    namespace = {"trtllm_fp4_block_scale_moe": uses_runner}
    with pytest.raises(RuntimeError, match="through cloned globals"):
        _require_runner_rebinding(namespace)

    namespace["trtllm_fp4_block_scale_moe"] = _clone(uses_runner, namespace)
    _require_runner_rebinding(namespace)

    namespace["trtllm_fp4_block_scale_moe"] = _clone(omits_runner, namespace)
    with pytest.raises(RuntimeError, match="no longer construct"):
        _require_runner_rebinding(namespace)


def test_upstream_dispatch_and_caches_are_unchanged():
    core = pytest.importorskip("flashinfer.fused_moe.core")
    before = dict(vars(core))
    private = _entrypoints()
    assert vars(core) == before
    assert (
        private["get_trtllm_moe_sm100_module"] is not core.get_trtllm_moe_sm100_module
    )
    assert issubclass(private["TrtllmMoERunner"], core.TrtllmMoERunner)
    assert private["TrtllmMoERunner"] is not core.TrtllmMoERunner
    for name in ("trtllm_fp4_block_scale_moe", "trtllm_fp4_block_scale_routed_moe"):
        assert private[name].__globals__ is private
        assert inspect.signature(private[name]) == inspect.signature(
            getattr(core, name)
        )
    factory = private["_get_trtllm_moe_sm100_module_impl"]
    assert isinstance(factory, functools._lru_cache_wrapper)
    assert factory is not core._get_trtllm_moe_sm100_module_impl


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_private_fp4_dispatch_matches_upstream_output():
    """Factory/builder splits must retain working operators and their arguments."""
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
        trtllm_fp4_block_scale_routed_moe,
    )

    if not current_platform().is_nvidia or current_platform().arch_version.major != 10:
        pytest.skip("requires Blackwell or Rubin")
    core = pytest.importorskip("flashinfer.fused_moe.core")
    from flashinfer import fp4_quantize

    torch.manual_seed(6604)
    batch, experts, hidden, intermediate, top_k = 8, 16, 256, 256, 2

    def codes(*shape):
        return torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8)

    def scales(*shape):
        return torch.full(shape, 0.015625, device="cuda").to(torch.float8_e4m3fn)

    ids = torch.arange(batch * top_k, device="cuda", dtype=torch.int32)
    ids = ids.reshape(batch, top_k) % experts
    hidden_states, hidden_states_scale = fp4_quantize(
        torch.randn(batch, hidden, device="cuda", dtype=torch.bfloat16) * 0.1,
        torch.ones(1, device="cuda"),
        is_sf_swizzled_layout=False,
    )
    kwargs = dict(
        topk_ids=(
            ids,
            torch.full((batch, top_k), 0.5, device="cuda", dtype=torch.bfloat16),
        ),
        routing_bias=None,
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale.view(torch.float8_e4m3fn),
        gemm1_weights=codes(experts, 2 * intermediate, hidden // 2),
        gemm1_weights_scale=scales(experts, 2 * intermediate, hidden // 16),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=codes(experts, hidden, intermediate // 2),
        gemm2_weights_scale=scales(experts, hidden, intermediate // 16),
        gemm2_bias=None,
        output1_scale_scalar=torch.ones(experts, device="cuda"),
        output1_scale_gate_scalar=torch.ones(experts, device="cuda"),
        output2_scale_scalar=torch.ones(experts, device="cuda"),
        num_experts=experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate,
        local_expert_offset=0,
        local_num_experts=experts,
        routed_scaling_factor=1.0,
        routing_method_type=0,
        do_finalize=True,
        enable_pdl=False,
    )
    expected = core.trtllm_fp4_block_scale_routed_moe(**kwargs)[0].clone()
    actual = trtllm_fp4_block_scale_routed_moe(**kwargs)[0]
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
