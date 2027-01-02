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

"""The sm100 KDA case groups resolve to NVIDIA's retained kernels and stay on them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import tokenspeed_kernel.benchmark.generators.kda as kda_generator
import torch
from tokenspeed_kernel.benchmark.ci import SuiteCase, load_suite
from tokenspeed_kernel.benchmark.graph import GraphBenchmarkConfig, GraphTimer
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkRequest,
    BenchmarkStatus,
    KernelBenchmarkHarness,
)
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo, current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia, reason="NVIDIA KDA registrations"
)

_CASE_ROOT = Path(__file__).resolve().parents[3] / "benchmarks" / "nvidia" / "sm100"
_MODELS = ("glm53_flash", "kimi_k3")


def _registration(request: BenchmarkRequest) -> str:
    """The sm100 registration normal dispatch resolves a case to."""
    if request.mode == "kda_paged_prefill":
        return "cutedsl_kda_nvidia_segment_paged_prefill"
    if request.mode == "kda_retained_commit":
        return "triton_nvidia_kda_batched_retained_commit"
    step = request.parameters["draft_token_num"] == 1
    return f"cute_dsl_kda_fused_paged_verify_{'step' if step else 'window'}"


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> tuple[SuiteCase, ...]:
    suite = tmp_path_factory.mktemp("sm100") / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "suite_id": "nvidia-sm100-kda",
                "environment": {"vendor": "nvidia", "arch": "10.0"},
                "timer": {
                    "eager_warmup_iterations": 5,
                    "replay_warmup_iterations": 3,
                    "measurement_blocks": 30,
                },
                "min_regression_absolute_us": 1.0,
                "case_files": [str(_CASE_ROOT / m / "kda.json") for m in _MODELS],
                "cases": [],
            }
        )
    )
    return load_suite(suite).cases


def _mode_cases(cases: tuple[SuiteCase, ...], mode: str) -> list[SuiteCase]:
    selected = [case for case in cases if case.request.mode == mode]
    assert selected
    return selected


def test_cases_have_stable_sm100_ids_and_normal_dispatch(cases) -> None:
    for case in cases:
        request = case.request
        model = request.parameters["model_profile"].rsplit("_", 1)[0]
        assert case.id.startswith(f"nvidia.sm100.{model}.attention.{request.mode}/")
        # No registration or solution pin: the result names what dispatch ran.
        assert request.selection_mode == "normal"
        assert request.parameters["recurrent_layout"] == "v_major"


def test_prefill_cases_select_the_segment_scan(
    cases, b200_platform: PlatformInfo
) -> None:
    kda_generator.load_builtin_kernels()
    for case in _mode_cases(cases, "kda_paged_prefill"):
        spec = kda_generator._select_registration(case.request, b200_platform, None)
        assert spec.name == _registration(case.request), case.id
        # The scan takes the caller's V-major state as it is.
        assert "v_major" in spec.traits["recurrent_layout"]


def test_commit_cases_select_the_batched_commit(
    cases, b200_platform: PlatformInfo
) -> None:
    kda_generator.load_builtin_kernels()
    for case in _mode_cases(cases, "kda_retained_commit"):
        common = kda_generator._fused_common(case.request)
        spec = kda_generator._select_registration(
            case.request, b200_platform, kda_generator._retained_commit_traits(common)
        )
        assert spec.name == _registration(case.request), case.id
        assert spec.traits["batched_layers"] == frozenset({True})


def test_verify_cases_stay_on_the_fused_kernels(
    cases, b200_platform: PlatformInfo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each window's operands are ones the selected fused kernel addresses.

    Otherwise the registration would run the split producers under its name.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("quack")
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_step import (
        fused_verify_step_supported,
    )
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_window import (
        fused_verify_window_supported,
    )

    layers = []
    build_layer = kda_generator._retained_benchmark_layer

    def capture_layer(*args):
        layers.append(build_layer(*args))
        return layers[-1]

    # The host stands in for the GPU: preparation launches nothing.
    monkeypatch.setattr(
        kda_generator, "_generator", lambda seed: torch.Generator().manual_seed(seed)
    )
    monkeypatch.setattr(kda_generator, "_retained_benchmark_layer", capture_layer)
    for case in _mode_cases(cases, "kda_fused_paged_verify"):
        parameters = case.request.parameters
        batch, window = parameters["batch"], parameters["draft_token_num"]
        capacity = kda_generator._history_capacity(parameters, window)
        # Pages past the requests' own are never addressed.
        request = replace(
            case.request, parameters={**parameters, "state_pages": batch + 1}
        )
        prepared = kda_generator.prepare_kda_fused_paged_verify(request, b200_platform)
        assert prepared.registration.name == _registration(request), case.id

        layer = layers.pop()
        profile = kda_generator._MODEL_PROFILES[parameters["model_profile"]]
        projection, weights, records = (
            layer["projection"],
            layer["weights"],
            layer["records"],
        )
        history, ring = records.history, records.qkv_ring.rows
        # FP32 records of the whole capacity and a BF16 ring of window + 3 rows.
        assert history.correction.shape == (batch, profile.heads, capacity, 128)
        assert ring.shape == (batch, window + 3, 3 * profile.heads * 128)
        assert (history.key.dtype, ring.dtype) == (torch.float32, torch.bfloat16)
        operands = (
            projection.mixed_qkv,
            weights.conv_weights,
            records.qkv_ring,
            projection.f_a_out,
            weights.f_b_weight,
            projection.beta_logits,
            weights.a_log,
            weights.dt_bias,
            layer["state"],
            history,
            records.query_start_loc,
            layer["reads"],
            profile.heads,
            profile.head_dim,
        )
        bound = parameters["lower_bound"]
        if window == 1:
            assert fused_verify_step_supported(*operands, bound), case.id
        else:
            assert fused_verify_window_supported(*operands, window, bound), case.id

        # Every case is captured and replayed: the reset puts the pages and
        # the accepted count back before each replay.
        state = layer["state"].clone()
        layer["state"].add_(1.0)
        history.length.fill_(capacity)
        prepared.invocation.reset()
        torch.testing.assert_close(layer["state"], state, atol=0, rtol=0)
        assert history.length.unique().tolist() == [parameters.get("history_length", 0)]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or current_platform().arch_version != ArchVersion(10, 0),
    reason="requires an sm100 GPU",
)
def test_first_case_of_each_group_replays_on_sm100(cases) -> None:
    harness = KernelBenchmarkHarness(
        GraphTimer(
            GraphBenchmarkConfig(eager_warmup_iterations=2, replay_warmup_iterations=1)
        ),
        platform_provider=current_platform,
    )
    failures = []
    for case in cases:
        if not case.id.endswith(("bfloat16", "_0")):
            continue
        result = harness.run(case.request, measurement_blocks=5)
        expected = (BenchmarkStatus.SUCCESS, _registration(case.request))
        if (result.status, result.registration_name) != expected:
            failures.append((case.id, result.registration_name, result.error_message))
    assert not failures
