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

"""The sm100 Qwen benchmark cases load as a suite and reach sm100 kernels."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.benchmark.ci import SuiteCase, load_suite
from tokenspeed_kernel.benchmark.generators import gdn, qsa, residual
from tokenspeed_kernel.platform import ArchVersion, PlatformInfo, current_platform

_SM100 = Path(__file__).parents[3] / "benchmarks" / "nvidia" / "sm100"
_GENERATORS = {
    "qsa_sparse_attention": qsa.prepare_qsa_sparse_attention,
    "gdn_decode_mtp": gdn.prepare_gdn_decode_mtp,
    "gdn_chunk_prefill": gdn.prepare_gdn_chunk_prefill,
    "hyperconnection_mix": residual.prepare_hyperconnection_mix,
}
_CUTE_QSA = "cute_dsl_blackwell_qsa_sparse_attention"
_PRIMTS = "flashinfer_prims_qsa_sparse_attention"
_FUSED_MIX = "cute_fused_hyperconnection_mix"
# Per fragment: case ID before grid expansion -> (expanded cases, the
# registration normal dispatch selects on sm100 with CI's CUDA 13 packages).
_CASES = {
    "qwen38_flash/qsa.json": {
        "attention.qsa_sparse_attention/tp1-verify-ctx90k-bfloat16": (2, _CUTE_QSA),
        "attention.qsa_sparse_attention/tp1-verify-ctx90k-fp8": (2, _CUTE_QSA),
        "attention.qsa_sparse_attention/tp1-draft-ctx90k-bfloat16": (2, _CUTE_QSA),
        "attention.qsa_sparse_attention/tp1-draft-ctx90k-fp8": (2, _CUTE_QSA),
        "attention.qsa_sparse_attention/tp1-prefill-4x1k-ctx90k-bfloat16": (1, _PRIMTS),
    },
    "qwen38_flash/gdn.json": {
        "attention.gdn_decode_mtp/tp1-verify-output_only-bfloat16_state": (
            4,
            "cute_dsl_gdn_decode_mtp",
        ),
        "attention.gdn_chunk_prefill/tp1-prefill-4x1k-bfloat16_state": (
            1,
            "flashinfer_gdn_chunk_prefill",
        ),
    },
    "qwen38_flash/residual.json": {
        "residual.hyperconnection_mix/tp1-decode-bfloat16": (14, _FUSED_MIX),
    },
    # 16 query heads over 2 KV heads: outside the sm100 CuTe decode kernel.
    "qwen4/qsa.json": {
        "attention.qsa_sparse_attention/tp1-verify-ctx90k-bfloat16": (2, _PRIMTS),
        "attention.qsa_sparse_attention/tp1-draft-ctx90k-bfloat16": (2, _PRIMTS),
        "attention.qsa_sparse_attention/tp1-verify-ctx1500-bfloat16": (3, _PRIMTS),
        "attention.qsa_sparse_attention/tp1-draft-ctx1500-bfloat16": (2, _PRIMTS),
        "attention.qsa_sparse_attention/tp1-prefill-4x1k-ctx90k-bfloat16": (1, _PRIMTS),
    },
    "qwen4/residual.json": {
        "residual.hyperconnection_mix/tp1-decode-bfloat16": (16, _FUSED_MIX),
    },
}
_EXPECTED = {
    f"nvidia.sm100.{Path(fragment).parent}.{case}": expected
    for fragment, cases in _CASES.items()
    for case, expected in cases.items()
}


def _unexpanded(case_id: str) -> str:
    return re.sub(r"_\d+$", "", case_id)


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> tuple[SuiteCase, ...]:
    # The hardware suite entry composes the same fragments the same way.
    suite = {
        "schema_version": 1,
        "suite_id": "nvidia-sm100-qwen",
        "environment": {"vendor": "nvidia", "arch": "10.0"},
        "timer": {
            "eager_warmup_iterations": 5,
            "replay_warmup_iterations": 3,
            "measurement_blocks": 30,
        },
        "min_regression_absolute_us": 1.0,
        "case_files": [str(_SM100 / fragment) for fragment in _CASES],
        "cases": [],
    }
    path = tmp_path_factory.mktemp("sm100") / "suite.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    return load_suite(path).cases


@pytest.fixture
def sm100() -> PlatformInfo:
    if not torch.cuda.is_available():
        pytest.skip("requires an NVIDIA sm100 GPU")
    platform = current_platform()
    if not platform.is_nvidia or platform.arch_version != ArchVersion(10, 0):
        pytest.skip("requires an NVIDIA sm100 GPU")
    return platform


def test_fragments_compose_into_a_suite_with_stable_ids(cases) -> None:
    assert Counter(_unexpanded(case.id) for case in cases) == {
        case_id: count for case_id, (count, _) in _EXPECTED.items()
    }
    for case in cases:
        request = case.request
        model = request.parameters["model_profile"].removesuffix("_tp1")
        assert case.id.startswith(
            f"nvidia.sm100.{model}.{request.family}.{request.mode}/"
        )
        assert request.mode in _GENERATORS
        # Dispatch, not a pin carried over from another platform, picks the kernel.
        assert request.selection_mode == "normal"


def test_expanded_ids_keep_their_grid_points(cases) -> None:
    parameters = {case.id: case.request.parameters for case in cases}
    verify = "nvidia.sm100.qwen4.attention.qsa_sparse_attention/tp1-verify-ctx1500"
    batches = [parameters[f"{verify}-bfloat16_{index}"]["batch"] for index in range(3)]
    assert batches == [8, 32, 64]
    # Two grids expand with the alphabetically first parameter outermost.
    mix = "nvidia.sm100.qwen4.residual.hyperconnection_mix/tp1-decode-bfloat16"
    assert [
        (parameters[f"{mix}_{index}"]["inject"], parameters[f"{mix}_{index}"]["tokens"])
        for index in range(16)
    ] == [
        (inject, tokens)
        for inject in (True, False)
        for tokens in (1, 4, 8, 16, 32, 64, 128, 256)
    ]


def test_gdn_cases_pass_validation_and_ask_for_what_their_ids_name(
    cases, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: dict[str, list[dict[str, object]]] = {}

    def capture(family, mode, signature, **selection):
        requested.setdefault(mode, []).append(selection["traits"])
        raise RuntimeError("selection captured")

    # Selection follows parameter validation and precedes the GPU allocations.
    monkeypatch.setattr(gdn, "select_kernel", capture)
    monkeypatch.setattr(gdn, "load_builtin_kernels", lambda: None)
    for case in cases:
        if case.request.mode.startswith("gdn_"):
            with pytest.raises(RuntimeError, match="selection captured"):
                _GENERATORS[case.request.mode](case.request, None)

    assert len(requested["gdn_decode_mtp"]) == 4
    for traits in requested["gdn_decode_mtp"]:
        # The output-only four-token chain the CuTe DSL verify kernel serves.
        assert (traits["output_only"], traits["verify_tokens"]) == (True, 4)
        assert not traits["tree"] and not traits["pending_replay"]
    (prefill,) = requested["gdn_chunk_prefill"]
    assert (prefill["head_dim"], prefill["value_head_dim"]) == (128, 128)
    assert prefill["num_v_gte_num_q"] and not prefill["state_checkpoints"]


def test_normal_dispatch_selects_the_intended_sm100_kernels(cases, sm100) -> None:
    selected = {}
    # The timer invokes on its own stream, and the fused mix probes cluster
    # occupancy for the current stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in cases:
            request = case.request
            if request.mode == "qsa_sparse_attention":
                # Selection does not read the context length: keep the KV small.
                request = replace(
                    request,
                    parameters={**request.parameters, "context_tokens": 1024},
                )
            prepared = _GENERATORS[request.mode](request, sm100)
            selected[case.id] = prepared.registration.name

    assert selected == {case.id: _EXPECTED[_unexpanded(case.id)][1] for case in cases}
