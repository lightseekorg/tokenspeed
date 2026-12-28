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

"""CPU regressions for packed admission, restored feedback and graph layouts."""

from dataclasses import dataclass
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

from tokenspeed.runtime.execution.drafter.dflash_verify import (
    DFlashAdaptiveVerify,
    DFlashVerifyState,
)
from tokenspeed.runtime.layers.attention.packed_verify import (
    packed_mha_supported,
    packed_verify_layer_supported,
)
from tokenspeed.runtime.sampling.packed_verify import packed_verify_logits

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("solution", [None, "fa3", "triton"])
def test_mha_packed_cache_formats(dtype, solution):
    assert packed_mha_supported(
        is_hopper=True,
        is_draft=False,
        kernel_solution=solution,
        kv_cache_dtype=dtype,
        is_mxfp8=False,
        scaled_fp8=False,
    ) == (dtype != torch.float8_e4m3fn or solution != "triton")


@pytest.mark.parametrize(
    "dtype,solution,scaled,mxfp8",
    [
        (torch.float8_e5m2, None, False, False),
        (torch.float8_e4m3fn, "triton", False, False),
        (torch.float8_e4m3fn, None, True, False),
        (torch.float8_e4m3fn, "fa3", True, False),
        (torch.float8_e4m3fn, None, False, True),
    ],
)
def test_mha_packed_rejects_unrepresentable_cache(dtype, solution, scaled, mxfp8):
    assert not packed_mha_supported(
        is_hopper=True,
        is_draft=False,
        kernel_solution=solution,
        kv_cache_dtype=dtype,
        is_mxfp8=mxfp8,
        scaled_fp8=scaled,
    )


@pytest.mark.parametrize("scale,sink", [(None, 0), (None, 16), (torch.ones(2), 0)])
def test_mha_layer_scales_and_window_sink(scale, sink):
    assert packed_verify_layer_supported(
        fp8_kv_scales=scale, sliding_window_sink=sink
    ) == (scale is None and sink == 0)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("detect", [False, True])
def test_packed_logits_resolves_vocab_shards_and_nan_guard(
    sharded, detect, monkeypatch
):
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend

    monkeypatch.setenv("CI", "0")
    monkeypatch.setenv("GITHUB_ACTIONS", "0")

    @dataclass
    class Shard:
        logits: torch.Tensor

        def full_logits(self):
            return self.logits

    @dataclass
    class Output:
        next_token_logits: torch.Tensor | None
        vocab_shard: Shard | None

    @dataclass
    class Config:
        enable_nan_detection: bool

    class Sampler:
        _whole_logits = staticmethod(TritonSamplingBackend._whole_logits)
        config = Config(detect)

    full = torch.tensor([[1.0, float("nan"), 3.0]])
    output = Output(None, Shard(full)) if sharded else Output(full, None)
    actual = packed_verify_logits(Sampler(), output)
    assert actual.shape == full.shape
    assert actual[0, 0] == 1 and actual[0, 2] == 3
    assert actual[0, 1] == -1e5 if detect else torch.isnan(actual[0, 1])


@pytest.mark.parametrize("actual", [0, 1, 4])
def test_capture_layout_initializes_active_requests(actual):
    state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
    state.prepare_requests(actual)
    layout = state.capture_layout(batch_size=4, query_capacity=8)
    assert state.active.tolist() == [True] * 4
    assert layout.query_start_loc.tolist() == [0, 2, 4, 6, 8]
    assert layout.live_rows.all()


@pytest.mark.parametrize("cached", [None, (2, 4), (4, 8)])
def test_profile_layout_matches_requested_shape(cached):
    from test.runtime.test_dflash2 import cpu_dflash

    d = cpu_dflash()
    state = DFlashVerifyState(width=4, max_bs=4, device="cpu", single_rank=True)
    d._adaptive_verify = DFlashAdaptiveVerify(None, state)
    if cached is not None:
        d._adaptive_layout = state.capture_layout(
            batch_size=cached[0], query_capacity=cached[1]
        )
    layout = d.decode_verify_layout(batch_size=3, query_capacity=6)
    assert layout.query_capacity == 6 and layout.query_start_loc.numel() == 4
    assert layout.source_rows.numel() == layout.live_rows.numel() == 6
    assert d.decode_verify_layout(batch_size=3, query_capacity=12) is None


def test_slot_restore_discards_old_feedback_for_same_admission():
    from test.runtime.test_dflash2 import cpu_dflash
    from test.runtime.test_dflash_adaptive_verify import controller_for

    d = cpu_dflash()
    state = DFlashVerifyState(width=4, max_bs=1, device="cpu", single_rank=True)
    d._adaptive_verify = DFlashAdaptiveVerify(controller_for(state), state)
    f = d._adaptive_verify.controller.feedback
    for _ in range(3):
        f.prepare(["same-admission"], [0], num_extends=0)
        f.publish(f.snapshot(), [[1.0, 2.0, 3.0]], context_lengths=[100])
    assert f.scores() is not None and f.context_bounds() is not None
    d.import_slot_state(0, torch.empty(0, dtype=torch.uint8), None, admission_id=5)
    f.prepare(["same-admission"], [0], num_extends=0)
    assert f.scores() is None and f.context_bounds() is None
