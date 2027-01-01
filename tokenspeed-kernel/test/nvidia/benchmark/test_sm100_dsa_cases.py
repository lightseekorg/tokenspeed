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

"""The sm100 GLM-5.3-Flash DSA cases meet the contracts of the cores they time."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import tokenspeed_kernel.benchmark.generators.dsa as dsa_generator
import torch
from tokenspeed_kernel.benchmark.ci import SuiteCase, load_suite
from tokenspeed_kernel.benchmark.harness import BenchmarkCaseError
from tokenspeed_kernel.platform import ArchVersion, current_platform

_BENCHMARKS = Path(__file__).resolve().parents[3] / "benchmarks"
_SM100_CASES = _BENCHMARKS / "nvidia/sm100/glm53_flash/dsa.json"
_GFX950_CASES = _BENCHMARKS / "amd/gfx950/glm53_flash/dsa.json"
# The registration each mode is meant to time on sm100.
_REGISTRATIONS = {
    "kpool_prefill_write": "triton_kpool_prefill_write",
    "kpool_prefill_topk": "deep_gemm_kpool_prefill_topk",
    "kpool_decode_append": "triton_kpool_decode_append",
    "kpool_decode_topk": "triton_dense_kpool_decode_topk",
    "dsa_prefill": "flashinfer_trtllm_nope_dsa_prefill",
    "dsa_decode": "flashinfer_trtllm_nope_dsa_decode",
}


def _load_cases(case_file: Path, directory: Path) -> tuple[SuiteCase, ...]:
    """The file's expanded cases, through the suite loader."""
    suite = directory / "suite.json"
    timer = {
        "eager_warmup_iterations": 5,
        "replay_warmup_iterations": 3,
        "measurement_blocks": 30,
    }
    suite.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "suite_id": "dsa-cases",
                "environment": {"vendor": "nvidia", "arch": "10.0"},
                "timer": timer,
                "min_regression_absolute_us": 1.0,
                "case_files": [str(case_file)],
                "cases": [],
            }
        )
    )
    return load_suite(suite).cases


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> tuple[SuiteCase, ...]:
    return _load_cases(_SM100_CASES, tmp_path_factory.mktemp("sm100"))


def _prepare(case: SuiteCase, **overrides: object) -> None:
    """Run the case's generator, named after its mode."""
    request = case.request
    request = replace(request, parameters={**request.parameters, **overrides})
    getattr(dsa_generator, f"prepare_{request.mode}")(request, current_platform())


def _strided(
    case: SuiteCase, kv_region: str
) -> tuple[dsa_generator._SparseSelection, torch.Tensor, torch.Tensor, int]:
    """The strided selection of a sparse attention case's shortest and longest
    rows, with their causal lengths, request ids and each request's tokens."""
    parameters = case.request.parameters
    config = dsa_generator._resolve_config(
        case.request, dsa_generator._SPARSE_ATTENTION_MODEL_PROFILES
    )
    batch = parameters["batch"]
    if case.request.mode == "dsa_prefill":
        prefix_tokens = parameters["prefix_tokens"]
        query_tokens = parameters["query_tokens_per_sequence"]
        metadata = dsa_generator._prefill_metadata(
            batch, prefix_tokens, query_tokens, config=config, device="cpu"
        )
        causal_lens, req_ids = metadata["causal_lens"], metadata["req_ids"]
        sequence_length = prefix_tokens + query_tokens
    else:
        # The rows a decode case builds: the last q_len tokens of each request.
        q_len = parameters["q_len_per_req"]
        sequence_length = parameters["sequence_length"]
        causal_lens = torch.arange(1 - q_len, 1, dtype=torch.int32)
        causal_lens = causal_lens.add(sequence_length).repeat(batch)
        req_ids = torch.arange(batch, dtype=torch.int32).repeat_interleave(q_len)
    ends = (causal_lens == causal_lens.min()) | (causal_lens == causal_lens.max())
    causal_lens, req_ids = causal_lens[ends], req_ids[ends]
    selected = dsa_generator._sparse_selection(
        "strided",
        causal_lens,
        req_ids,
        batch=batch,
        sequence_length=sequence_length,
        config=config,
        generator=torch.Generator(),
        kv_region=kv_region,
    )
    return selected, causal_lens, req_ids, sequence_length


def _sparse(cases: tuple[SuiteCase, ...]) -> list[SuiteCase]:
    return [case for case in cases if case.request.mode.startswith("dsa_")]


def test_cases_have_sm100_ids_and_leave_dispatch_unpinned(
    cases: tuple[SuiteCase, ...],
) -> None:
    assert {case.request.mode for case in cases} == set(_REGISTRATIONS)
    for case in cases:
        mode = case.request.mode
        assert case.id.startswith(f"nvidia.sm100.glm53_flash.attention.{mode}/")
        assert case.request.solution is None and case.request.registration is None


def test_sparse_cases_give_the_paged_nope_core_whole_pages_and_packed_slots(
    cases: tuple[SuiteCase, ...],
) -> None:
    for case in _sparse(cases):
        batch = case.request.parameters["batch"]
        paged, causal_lens, req_ids, sequence_length = _strided(
            case, case.request.parameters["kv_region"]
        )
        # trtllm-gen views the KV cache as 64-slot pages.
        region = paged.kv_pool_slots // batch
        assert paged.kv_pool_slots == batch * region, case.id
        assert region % 64 == 0 and 0 <= region - sequence_length < 64, case.id
        # It reads each row's first topk_lens slots, as KPool's expansion
        # packs them: no -1 before a row's partial-pool tail.
        live = paged.slots >= 0
        columns = torch.arange(paged.slots.shape[1])
        assert torch.equal(live, columns < paged.lens.unsqueeze(1)), case.id
        # Every slot is a token of its request's history, on its own pages.
        offsets = paged.slots - req_ids.unsqueeze(1) * region
        assert torch.all((offsets >= 0)[live]), case.id
        assert torch.all((offsets < causal_lens.unsqueeze(1))[live]), case.id


def test_gfx950_cases_keep_back_to_back_kv_regions(tmp_path: Path) -> None:
    sparse = _sparse(_load_cases(_GFX950_CASES, tmp_path))
    # Among them, histories that end inside a page.
    assert any(
        case.request.parameters.get("sequence_length", 0) % 64 for case in sparse
    )
    for case in sparse:
        # A case that names no kv_region keeps "sequence".
        assert "kv_region" not in case.request.parameters
        selected, causal_lens, req_ids, sequence_length = _strided(case, "sequence")
        slots, lens = dsa_generator._strided_selected_slots(
            causal_lens,
            req_ids,
            config=dsa_generator._resolve_config(
                case.request, dsa_generator._SPARSE_ATTENTION_MODEL_PROFILES
            ),
            region_slots=sequence_length,
            device="cpu",
        )
        batch = case.request.parameters["batch"]
        assert selected.kv_pool_slots == batch * sequence_length, case.id
        assert torch.equal(selected.slots, slots), case.id
        assert torch.equal(selected.lens, lens), case.id


@pytest.mark.parametrize(
    ("mode", "overrides", "message"),
    [
        ("dsa_decode", {"kv_region": "slots"}, "Implemented DSA kv_region"),
        (
            "dsa_prefill",
            {
                # Overlapping selections need single-token top-k (full GLM-5.3).
                "model_profile": "glm53_tp4",
                "pool_size": 1,
                "index_page_stride_bytes": 8448,
                "selection": "overlapping",
            },
            "kv_region lays out strided selections",
        ),
    ],
)
def test_unsupported_kv_region_is_an_invalid_case(
    cases: tuple[SuiteCase, ...],
    mode: str,
    overrides: dict[str, object],
    message: str,
) -> None:
    case = next(case for case in cases if case.request.mode == mode)
    # Rejected before any device tensor is built.
    with pytest.raises(BenchmarkCaseError, match=message):
        _prepare(case, **overrides)


class _Selected(Exception):
    """Carries the registration a generator selected."""


@pytest.mark.skipif(
    not current_platform().is_nvidia
    or current_platform().arch_version != ArchVersion(10, 0),
    reason="selects among the registrations of an sm100 device",
)
def test_cases_select_their_sm100_registrations(
    cases: tuple[SuiteCase, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    select = dsa_generator._select_registration

    def stop_after_selection(*args, **kwargs):
        # Selection is what this test checks; the inputs a generator builds
        # after it take the case's full device memory.
        raise _Selected(select(*args, **kwargs).name)

    monkeypatch.setattr(dsa_generator, "_select_registration", stop_after_selection)
    for case in cases:
        with pytest.raises(_Selected) as selected:
            _prepare(case)
        assert str(selected.value) == _REGISTRATIONS[case.request.mode], case.id
