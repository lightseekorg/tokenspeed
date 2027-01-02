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

"""The sm100 MoE benchmark cases and the generator fields their kernels read."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import tokenspeed_kernel.benchmark.generators.moe as moe_generator
import torch
from tokenspeed_kernel.benchmark.ci import SuiteCase, load_suite
from tokenspeed_kernel.ops import moe as moe_ops
from tokenspeed_kernel.platform import Platform, PlatformInfo, current_platform
from tokenspeed_kernel.registry import load_builtin_kernels

_CASE_ROOT = Path(__file__).parents[3] / "benchmarks" / "nvidia" / "sm100"
_CASE_FILES = ("glm53_flash/moe.json", "qwen38_flash/moe.json")
# Case ID -> number of expanded token counts. Changing a grid remaps the IDs.
_EXPANSIONS = {
    "nvidia.sm100.glm53_flash.moe.sigmoid_bias_topk/decode-bfloat16": 4,
    "nvidia.sm100.glm53_flash.moe.sigmoid_bias_topk/prefill-bfloat16": 2,
    "nvidia.sm100.glm53_flash.moe.apply/ep4-decode-bfloat16": 3,
    "nvidia.sm100.glm53_flash.moe.apply/ep4-prefill-bfloat16": 2,
    "nvidia.sm100.qwen38_flash.moe.softmax_topk/decode-bfloat16": 4,
    "nvidia.sm100.qwen38_flash.moe.softmax_topk/prefill-bfloat16": 1,
    "nvidia.sm100.qwen38_flash.moe.apply/mtp-ep2-draft-unquant": 3,
}
# (mode, expert weight dtype) -> the registration a B200 selects.
_REGISTRATIONS = {
    ("sigmoid_bias_topk", None): "triton_minimax_sigmoid_bias_topk",
    ("softmax_topk", None): "triton_softmax_topk",
    ("apply", "fp8"): "flashinfer_trtllm_fp8_routed_moe_apply",
    ("apply", "unquant"): "flashinfer_trtllm_unquant_routed_moe_apply",
}
_PREPARE = {
    "sigmoid_bias_topk": moe_generator.prepare_sigmoid_bias_topk,
    "softmax_topk": moe_generator.prepare_softmax_topk,
    "apply": moe_generator.prepare_moe_apply,
}
_nvidia_only = pytest.mark.skipif(
    not current_platform().is_nvidia,
    reason="NVIDIA MoE kernels register only on NVIDIA hosts",
)


def _load_cases() -> tuple[SuiteCase, ...]:
    """Expand the case files through the suite loader, as a suite entry does."""
    suite = {
        "schema_version": 1,
        "suite_id": "nvidia-sm100-moe-cases",
        "environment": {"vendor": "nvidia", "arch": "10.0"},
        "timer": {
            "eager_warmup_iterations": 5,
            "replay_warmup_iterations": 3,
            "measurement_blocks": 30,
        },
        "min_regression_absolute_us": 1.0,
        "case_files": [str(_CASE_ROOT / name) for name in _CASE_FILES],
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as directory:
        suite_path = Path(directory) / "suite.json"
        suite_path.write_text(json.dumps(suite), encoding="utf-8")
        return load_suite(suite_path).cases


_CASES = _load_cases()


def _allocate_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the generator's tensors on the CPU: selection needs no device."""
    for name in ("empty", "full", "zeros", "ones"):
        allocate = getattr(torch, name)

        def on_cpu(*args, _allocate=allocate, **kwargs):
            kwargs.pop("device", None)
            return _allocate(*args, **kwargs)

        monkeypatch.setattr(torch, name, on_cpu)
    monkeypatch.setattr(
        moe_generator, "_generator", lambda seed: torch.Generator().manual_seed(seed)
    )
    monkeypatch.setattr(
        moe_generator,
        "_randn",
        lambda shape, *, generator, dtype: torch.randn(
            shape, generator=generator, dtype=dtype
        ),
    )


def _select_as_b200(
    monkeypatch: pytest.MonkeyPatch, b200_platform: PlatformInfo
) -> None:
    """Make selection see a B200, with the kernels registered as on this host."""
    # Registered first: a module imported as a B200 would keep that platform.
    load_builtin_kernels()
    monkeypatch.setattr(Platform, "_instance", b200_platform)


def test_cases_expand_to_stable_sm100_ids_under_normal_selection() -> None:
    assert {case.id for case in _CASES} == {
        case_id if count == 1 else f"{case_id}_{index}"
        for case_id, count in _EXPANSIONS.items()
        for index in range(count)
    }
    for case in _CASES:
        assert case.request.solution is None and case.request.registration is None
        assert "gfx950" not in json.dumps(case.definition)


@_nvidia_only
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.id)
def test_case_selects_its_nvidia_registration_on_b200(
    monkeypatch: pytest.MonkeyPatch, b200_platform: PlatformInfo, case: SuiteCase
) -> None:
    _select_as_b200(monkeypatch, b200_platform)
    _allocate_on_cpu(monkeypatch)
    # Converting the full-size experts' layout needs the GPU; selection does not.
    monkeypatch.setattr(moe_ops, "moe_process_weights", lambda plan, weights: None)
    request = case.request

    prepared = _PREPARE[request.mode](request, b200_platform)

    weight_dtype = request.parameters.get("weight_dtype")
    assert prepared.registration.name == _REGISTRATIONS[(request.mode, weight_dtype)]


@_nvidia_only
@pytest.mark.parametrize(
    ("weight_dtype", "activation", "block_shape"),
    [("fp8", "swiglu", (128, 128)), ("unquant", "silu", None)],
)
def test_trtllm_weights_carry_the_layer_geometry(
    monkeypatch: pytest.MonkeyPatch,
    b200_platform: PlatformInfo,
    weight_dtype: str,
    activation: str,
    block_shape: tuple[int, int] | None,
) -> None:
    _select_as_b200(monkeypatch, b200_platform)
    _allocate_on_cpu(monkeypatch)

    plan, weights = moe_generator._prepare_routed_weights(
        weight_dtype_name=weight_dtype,
        weight_dtype=moe_generator._IMPLEMENTED_WEIGHT_FORMATS[weight_dtype],
        input_dtype=torch.bfloat16,
        activation=activation,
        routing_mode="precomputed_topk",
        ep_size=2,
        hidden_size=256,
        intermediate_size_per_partition=128,
        num_experts=8,
        num_local_experts=4,
        top_k=2,
        ep_rank=1,
        swiglu_limit=10.0 if activation == "swiglu" else None,
        situ_beta=None,
        situ_linear_beta=None,
        block_shape=block_shape,
        internal_activation_dtype="input",
        requires_deferred_finalize=False,
    )

    assert plan["solution"] == "flashinfer_trtllm"
    # The TRT-LLM apply kernels read these from the layer at every call.
    assert weights.top_k == 2 and weights.num_experts == 8
    assert weights.intermediate_size == 128
    assert (weights.num_local_experts, weights.ep_rank) == (4, 1)


@pytest.mark.parametrize("weight_dtype", ["fp8", "unquant", "mxfp4"])
def test_layer_geometry_keeps_every_existing_weight_field(
    monkeypatch: pytest.MonkeyPatch, weight_dtype: str
) -> None:
    _allocate_on_cpu(monkeypatch)
    layout = {
        "num_local_experts": 4,
        "hidden_size": 128,
        "intermediate_size_per_partition": 128,
        "activation": "silu",
        "swiglu_limit": None,
        "ep_rank": 1,
        "ep_size": 4,
    }
    situ = {"situ_beta": None, "situ_linear_beta": None}
    if weight_dtype == "fp8":
        made = moe_generator._make_fp8_weights(
            num_experts=16,
            block_shape=(128, 128),
            weight_dtype=torch.float8_e4m3fn,
            **layout,
        )
    elif weight_dtype == "unquant":
        made = moe_generator._make_unquant_weights(
            weight_dtype=torch.bfloat16, **layout, **situ
        )
    else:
        made = moe_generator._make_mxfp4_weights(num_experts=16, **layout, **situ)
    before = dict(vars(made))

    weights = moe_generator._with_layer_geometry(
        made, num_experts=16, top_k=2, intermediate_size_per_partition=128
    )

    after = vars(weights)
    # Every field the other platforms' kernels read keeps its object or value.
    for name, value in before.items():
        assert after[name] is value or after[name] == value
    assert set(after) - set(before) <= {"num_experts", "top_k", "intermediate_size"}
    assert weights.num_experts == 16 and weights.top_k == 2
    assert weights.intermediate_size == 128
