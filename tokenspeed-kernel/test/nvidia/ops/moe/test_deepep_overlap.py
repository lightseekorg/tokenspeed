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

"""DeepEP dispatch-window overlap seam.

DeepEP's dispatch is split into a send and a receive step, so work queued
between them runs while the tokens are in flight instead of behind the receive.
The MoE path exposes that window as ``overlap_fn``. Ordering is the whole point:
running the callback after the receive would silently cost the overlap, and no
numerical check would notice, so it is asserted here.
"""

from __future__ import annotations

import pytest
import tokenspeed_kernel.ops.moe.deep_ep as deepep_fp8
import torch
from tokenspeed_kernel.ops.moe import moe_apply

pytestmark = pytest.mark.skipif(
    not hasattr(deepep_fp8, "_deep_gemm_fp8_apply_low_latency"),
    reason="DeepEP FP8 MoE path needs an NVIDIA platform with DeepGEMM",
)

NUM_LOCAL_EXPERTS = 2
RECV_M = 4
HIDDEN = 256
INTERMEDIATE = 128
TOP_K = 2


class _RecordingDispatcher:
    """Fake dispatcher that records the order of the legs it is driven through."""

    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def dispatch_a(self, x, topk_ids, topk_weights, low_latency=None) -> None:
        del x, topk_ids, topk_weights, low_latency
        self.calls.append("dispatch_a")

    def dispatch_b(self):
        self.calls.append("dispatch_b")
        recv_x = torch.zeros(
            (NUM_LOCAL_EXPERTS, RECV_M, HIDDEN), dtype=torch.float8_e4m3fn
        )
        recv_scales = torch.zeros((NUM_LOCAL_EXPERTS, RECV_M, HIDDEN // 128))
        masked_m = torch.full((NUM_LOCAL_EXPERTS,), RECV_M, dtype=torch.int32)
        return (recv_x, recv_scales), None, None, None, None, None, masked_m

    def combine_a(self, out, topk_ids, topk_weights, low_latency=None) -> None:
        del out, topk_ids, topk_weights, low_latency
        self.calls.append("combine_a")

    def combine_b(self):
        self.calls.append("combine_b")
        return torch.zeros((1, HIDDEN), dtype=torch.bfloat16)


def _weights() -> torch.nn.Module:
    w = torch.nn.Module()
    w.num_experts = NUM_LOCAL_EXPERTS
    w.ep_size = 1
    w.w13_weight = torch.zeros(
        (NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN), dtype=torch.float8_e4m3fn
    )
    w.w13_weight_scale_inv = torch.zeros((NUM_LOCAL_EXPERTS, 1, 1))
    w.w2_weight = torch.zeros(
        (NUM_LOCAL_EXPERTS, HIDDEN, INTERMEDIATE), dtype=torch.float8_e4m3fn
    )
    w.w2_weight_scale_inv = torch.zeros((NUM_LOCAL_EXPERTS, 1, 1))
    return w


@pytest.fixture
def stub_compute(monkeypatch):
    """Replace the GEMM / activation kernels: only the call order is under test."""
    seen = {"activation_pdl": []}
    monkeypatch.setattr(
        deepep_fp8, "m_grouped_fp8_gemm_nt_masked", lambda *a, **k: None
    )
    monkeypatch.setattr(
        deepep_fp8, "get_mn_major_tma_aligned_tensor", lambda scales: scales
    )
    monkeypatch.setattr(deepep_fp8, "deep_gemm_requires_ue8m0", lambda: True)

    def fake_packed_activation(gateup, masked_m, *, expected_m, enable_pdl=False):
        del masked_m, expected_m
        seen["activation_pdl"].append(enable_pdl)
        experts, rows, two_intermediate = gateup.shape
        intermediate = two_intermediate // 2
        return (
            torch.empty((experts, rows, intermediate), dtype=torch.float8_e4m3fn),
            torch.empty(
                (experts, rows, (intermediate // 128 + 3) // 4),
                dtype=torch.int32,
            ),
        )

    monkeypatch.setattr(
        deepep_fp8,
        "fused_swiglu_fp8_ue8m0_masked_packed",
        fake_packed_activation,
    )
    return seen


def _run_low_latency(calls: list[str], overlap_fn, *, enable_pdl: bool = False) -> None:
    deepep_fp8._deep_gemm_fp8_apply_low_latency(
        _RecordingDispatcher(calls),
        torch.zeros((1, HIDDEN), dtype=torch.bfloat16),
        _weights(),
        torch.zeros((1, TOP_K)),
        torch.zeros((1, TOP_K), dtype=torch.int64),
        None,
        enable_pdl,
        overlap_fn=overlap_fn,
    )


def test_overlap_runs_inside_the_dispatch_window(stub_compute) -> None:
    calls: list[str] = []
    _run_low_latency(calls, lambda: calls.append("overlap"))
    assert calls.index("overlap") > calls.index("dispatch_a")
    assert calls.index("overlap") < calls.index("dispatch_b")


def test_overlap_runs_exactly_once(stub_compute) -> None:
    calls: list[str] = []
    _run_low_latency(calls, lambda: calls.append("overlap"))
    assert calls.count("overlap") == 1


def test_without_overlap_the_legs_are_unchanged(stub_compute) -> None:
    calls: list[str] = []
    _run_low_latency(calls, None)
    assert calls == ["dispatch_a", "dispatch_b", "combine_a", "combine_b"]


def test_pdl_is_configured_and_forwarded_to_the_fused_activation(
    stub_compute, monkeypatch
) -> None:
    configured: list[bool] = []
    monkeypatch.setattr(deepep_fp8, "_configure_deep_gemm_pdl", configured.append)

    _run_low_latency([], None, enable_pdl=True)

    assert configured == [True]
    assert stub_compute["activation_pdl"] == [True]


def test_deep_gemm_pdl_configuration_avoids_redundant_updates(monkeypatch) -> None:
    state = {"enabled": False}
    updates: list[bool] = []

    monkeypatch.setattr(deepep_fp8, "get_pdl", lambda: state["enabled"])

    def set_pdl(enabled: bool) -> None:
        state["enabled"] = enabled
        updates.append(enabled)

    monkeypatch.setattr(deepep_fp8, "set_pdl", set_pdl)

    deepep_fp8._configure_deep_gemm_pdl(False)
    deepep_fp8._configure_deep_gemm_pdl(True)
    deepep_fp8._configure_deep_gemm_pdl(True)

    assert updates == [True]


def test_routing_metadata_is_reused_when_already_canonical() -> None:
    weights = torch.zeros((4, TOP_K), dtype=torch.float32)
    ids = torch.zeros((4, TOP_K), dtype=torch.int64)

    got_weights, got_ids = deepep_fp8._prepare_routing_tensors(weights, ids)

    assert got_weights is weights
    assert got_ids is ids


def test_routing_metadata_is_canonicalized_once() -> None:
    weights = torch.zeros((TOP_K, 4), dtype=torch.bfloat16).t()
    ids = torch.zeros((TOP_K, 4), dtype=torch.int32).t()

    got_weights, got_ids = deepep_fp8._prepare_routing_tensors(weights, ids)

    assert got_weights.dtype == torch.float32
    assert got_ids.dtype == torch.int64
    assert got_weights.is_contiguous()
    assert got_ids.is_contiguous()


def test_overlap_only_reaches_all_to_all_plans() -> None:
    """Plans that own no dispatch legs must not see the window argument."""
    seen: dict = {}

    def kernel(**kw):
        seen.update(kw)

    x = torch.zeros((1, HIDDEN), dtype=torch.bfloat16)

    def overlap_fn() -> None:
        return None

    moe_apply(
        {"apply_kernel": kernel, "features": frozenset(), "a2a_backend": "deepep"},
        x,
        _weights(),
        torch.zeros((1, NUM_LOCAL_EXPERTS)),
        overlap_fn=overlap_fn,
        routing_staged=False,
    )
    assert seen["overlap_fn"] is overlap_fn

    seen.clear()
    moe_apply(
        {"apply_kernel": kernel, "features": frozenset(), "a2a_backend": None},
        x,
        _weights(),
        torch.zeros((1, NUM_LOCAL_EXPERTS)),
        overlap_fn=overlap_fn,
        routing_staged=False,
    )
    assert "overlap_fn" not in seen
