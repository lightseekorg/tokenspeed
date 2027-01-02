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

"""The sm100 GEMM cases pin what sm100 selects, with MXFP8 scales pre-swizzled."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import tokenspeed_kernel.benchmark.generators.gemm as gemm_generator
import torch
from tokenspeed_kernel.benchmark.ci import SuiteCase, load_suite
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
    KernelBenchmarkHarness,
)
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from tokenspeed_kernel.ops.quantization import mxfp8_swizzled_scale_count
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, load_builtin_kernels
from utils import FakeTimer

_CASE_DIR = Path(__file__).parents[3] / "benchmarks" / "nvidia" / "sm100"
_MODELS = ("dsv41_flash", "kimi_k3", "qwen38_flash")
_SWIZZLED = "flashinfer_mm_mxfp8"
_GENERATORS = {
    "mm": gemm_generator.prepare_mm,
    "mv": gemm_generator.prepare_mv,
    "grouped_bf16_projection": gemm_generator.prepare_grouped_bf16_projection,
}


def _sm100_cases(tmp_path: Path) -> tuple[SuiteCase, ...]:
    suite = {
        "schema_version": 1,
        "suite_id": "sm100-gemm-cases",
        "environment": {"vendor": "nvidia", "arch": "10.0"},
        "timer": {
            "eager_warmup_iterations": 5,
            "replay_warmup_iterations": 3,
            "measurement_blocks": 30,
        },
        "min_regression_absolute_us": 1.0,
        "case_files": [str(_CASE_DIR / model / "gemm.json") for model in _MODELS],
        "cases": [],
    }
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    return load_suite(path).cases


class _Selected(Exception):
    """Carries the registration an unpinned request selects."""


def test_sm100_cases_pin_the_registration_sm100_selects(
    tmp_path, b200_platform, monkeypatch
):
    select = gemm_generator._select_registration

    def select_unpinned(request, platform, signature, traits, shape):
        if "is_cuda" in traits:
            # The benchmark's tensors are on the device; the stand-ins are not.
            traits = {**traits, "is_cuda": True}
        unpinned = replace(request, registration=None)
        spec, _ = select(unpinned, platform, signature, traits, shape)
        raise _Selected(spec.name)

    monkeypatch.setattr(gemm_generator, "_select_registration", select_unpinned)
    # Selection reads only shapes and strides, so host tensors stand in.
    monkeypatch.setattr(
        gemm_generator,
        "_random_tensors",
        lambda _seed, dtype, *shapes: [torch.zeros(s, dtype=dtype) for s in shapes],
    )
    load_builtin_kernels()
    cases = _sm100_cases(tmp_path)
    assert {case.id.split(".")[2] for case in cases} == set(_MODELS)
    for case in cases:
        request = case.request
        assert case.id.startswith("nvidia.sm100.") and "gfx950" not in case.id
        if KernelRegistry.get().get_by_name(request.registration) is None:
            # FlashInfer's MXFP8 GEMM registers only on a Blackwell host.
            assert request.registration == _SWIZZLED, case.id
            continue
        with pytest.raises(_Selected) as selected:
            _GENERATORS[request.mode](request, b200_platform)
        assert selected.value.args == (request.registration,), case.id


def _mxfp8_request(registration: str = _SWIZZLED, **updates) -> BenchmarkRequest:
    parameters = {
        "M": 3,
        "N": 130,
        "K": 256,
        "quant": "mxfp8",
        "block_size": [1, 32],
        "scale_layout": "swizzled",
        "out_dtype": "bfloat16",
        "validation": {"runs": 2, "atol": 0.0, "rtol": 0.0},
    }
    parameters.update(updates)
    return BenchmarkRequest(
        family="gemm",
        mode="mm",
        parameters=parameters,
        solution=None,
        registration=registration,
        cold_cache=True,
        seed=42,
    )


def _unswizzle(scales: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Invert ``swizzle_mxfp8_scale`` back to canonical ``[rows, k / 32]``."""
    row_tiles, k_tiles = -(-rows // 128), -(-k // 128)
    tiles = scales.view(row_tiles, k_tiles, 32, 4, 4).transpose(1, 3)
    return tiles.reshape(row_tiles * 128, k_tiles * 4)[:rows, : k // 32]


def _register_mxfp8(name: str, monkeypatch) -> list[tuple[torch.Size, torch.Size]]:
    """Register a host stand-in for GPU kernel ``name`` and the Torch reference.

    Returns the ``(A_scales, B_scales)`` shapes of each stand-in call.
    """
    scale_shapes = []

    def candidate(**inputs):
        (m, k), n = inputs["A"].shape, inputs["B"].shape[0]
        scale_shapes.append((inputs["A_scales"].shape, inputs["B_scales"].shape))
        inputs["A_scales"] = _unswizzle(inputs["A_scales"], m, k)
        inputs["B_scales"] = _unswizzle(inputs["B_scales"], n, k)
        return torch_mm_fp8_blockscale(**inputs)

    for spec_name, solution, kernel in (
        (name, "flashinfer", candidate),
        ("unit_mxfp8_reference", "torch", torch_mm_fp8_blockscale),
    ):
        spec = KernelSpec(
            name=spec_name,
            family="gemm",
            mode="mm",
            solution=solution,
            format_signatures=frozenset({gemm_generator._MXFP8_SIGNATURE}),
        )
        KernelRegistry.get().register(spec, kernel)
    get_generator = gemm_generator.get_input_generator
    monkeypatch.setattr(
        gemm_generator,
        "get_input_generator",
        lambda *args, **kwargs: get_generator(*args, **dict(kwargs, device="cpu")),
    )
    monkeypatch.setattr(gemm_generator, "load_builtin_kernels", lambda: None)
    return scale_shapes


def test_swizzled_mxfp8_scales_reach_only_the_timed_registration(
    b200_platform, fresh_registry, monkeypatch
):
    scale_shapes = _register_mxfp8(_SWIZZLED, monkeypatch)
    timer = FakeTimer()

    result = KernelBenchmarkHarness(timer, platform_provider=lambda: b200_platform).run(
        _mxfp8_request(), measurement_blocks=3
    )

    # The Torch reference rejects any but canonical scales, and only matching
    # exponents reproduce it exactly.
    assert result.status is BenchmarkStatus.SUCCESS, result.to_dict()
    assert result.correctness["passed"] is True
    assert result.parameters["scale_layout"] == "swizzled"
    swizzled = tuple(
        torch.Size([mxfp8_swizzled_scale_count(rows, 256)]) for rows in (3, 130)
    )
    # Two validation runs and the timed call.
    assert scale_shapes == [swizzled] * 3


@pytest.mark.parametrize(
    ("registration", "updates", "status"),
    [
        (_SWIZZLED, {"scale_layout": "packed"}, BenchmarkStatus.INVALID_CASE),
        (_SWIZZLED, {"block_size": [128, 128]}, BenchmarkStatus.INVALID_CASE),
        ("unit_mxfp8", {}, BenchmarkStatus.NOT_APPLICABLE),
    ],
)
def test_swizzled_mxfp8_scales_reject_unsupported_cases(
    b200_platform, fresh_registry, monkeypatch, registration, updates, status
):
    _register_mxfp8(registration, monkeypatch)

    with pytest.raises(BenchmarkCaseError, match="swizzled") as raised:
        gemm_generator.prepare_mm(
            _mxfp8_request(registration, **updates), b200_platform
        )

    assert raised.value.status is status
