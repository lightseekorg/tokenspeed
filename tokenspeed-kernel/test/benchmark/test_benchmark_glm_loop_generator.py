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

"""The GLM-5.4 rows of the gfx950 kernel benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.benchmark.ci import load_suite
from tokenspeed_kernel.benchmark.generators import dsa, glm_loop
from tokenspeed_kernel.benchmark.harness import BenchmarkCaseError, BenchmarkRequest
from tokenspeed_kernel.platform import current_platform

_SUITE = Path(__file__).parents[2] / "benchmarks" / "amd" / "gfx950.json"
_VERIFY = {"batch": 1, "q_len_per_req": 4, "sequence_length": 4096}


def _request(mode: str, parameters: dict[str, object]) -> BenchmarkRequest:
    return BenchmarkRequest(
        family="monokernel",
        mode=mode,
        parameters=parameters,
        solution=None,
        registration=None,
        cold_cache=True,
        seed=11,
    )


@pytest.mark.parametrize(
    ("mode", "parameters", "match"),
    [
        ("glm_loop_attn_front", {"kind": "S", "rows": 0}, "rows"),
        ("glm_loop_attn_front", {"kind": "X", "rows": 1}, "kind"),
        ("glm_loop_moe_ffn", {"rows": True}, "rows"),
        ("glm_loop_repeat_attn", {**_VERIFY, "sequence_length": 0}, "sequence_length"),
    ],
)
def test_glm_loop_generators_reject_invalid_parameters(mode, parameters, match) -> None:
    with pytest.raises(BenchmarkCaseError, match=match):
        getattr(glm_loop, f"prepare_{mode}")(_request(mode, parameters), None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(
    ("mode", "parameters"),
    [
        ("glm_loop_attn_front", {"kind": "Ib", "rows": 4}),
        ("glm_loop_attn_front", {"kind": "S", "rows": 4}),
        ("glm_loop_moe_ffn", {"rows": 4}),
        ("glm_loop_repeat_attn", _VERIFY),
    ],
)
def test_monokernel_cases_launch_their_kernel(mode, parameters) -> None:
    if not current_platform().is_cdna4:
        pytest.skip("GLM-5.4's monokernels require a gfx950 GPU")
    prepared = getattr(glm_loop, f"prepare_{mode}")(
        _request(mode, parameters), current_platform()
    )
    prepared.invocation.invoke()
    torch.cuda.synchronize()

    assert prepared.registration.name == f"gluon_{mode}_decode_gfx950"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_glm54_prefill_topk_selects_within_each_history() -> None:
    if not current_platform().is_cdna4:
        pytest.skip("FlashInfer's tie order requires a gfx950 GPU")
    parameters = next(
        case.definition["parameters"]
        for case in load_suite(_SUITE).cases
        if case.id.startswith("glm54.attention.dsa_prefill_topk/")
    )
    request = BenchmarkRequest(
        family="attention",
        mode="dsa_prefill_topk",
        parameters={**parameters, "rows": 8, "prefix_tokens": 4096},
        solution=None,
        registration=None,
        cold_cache=True,
        seed=11,
    )
    prepared = dsa.prepare_dsa_prefill_topk(request, current_platform())
    slots, lens = prepared.invocation.invoke()

    assert prepared.registration.name == "gluon_dsa_prefill_topk_flashinfer_gfx950"
    assert lens.tolist() == [2048] * 8
    for row, keys in enumerate(slots.tolist()):
        assert len(set(keys)) == 2048 and 0 <= min(keys) and max(keys) < 4097 + row
