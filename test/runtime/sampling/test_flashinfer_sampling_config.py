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

"""Construct the FlashInfer backend with supported and unsupported verify modes."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu", disabled_on_runners=["amd-*"])

from tokenspeed.runtime.layers.logits_processor import (
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends import flashinfer as fi
from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (
    SamplingBatchInfo,
)
from tokenspeed.runtime.utils.env import global_server_args_dict


def _config(
    *,
    sampled: bool,
    stream: str,
    synthetic_length: float | None,
) -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=synthetic_length,
        enable_speculative_sampling=sampled,
        sampling_stream=stream,
        logprob_order="torch",
        max_bs=2,
        max_draft_tokens_per_req=4,
        max_req_pool_size=2,
        vocab_size=8,
        device="cpu",
        enable_packed_verify=False,
    )


@pytest.fixture(autouse=True)
def _cpu_constructor(monkeypatch):
    # CPU construction cannot prepare a CUDA stream. GPU law comparisons
    # retain the real preparation and kernel path.
    native_prepare = fi.fused_topk_topp_prepare

    def prepare(device):
        if torch.device(device).type != "cpu":
            native_prepare(device)

    monkeypatch.setattr(fi, "fused_topk_topp_prepare", prepare)


@pytest.mark.parametrize(
    "stream, method, synthetic_length",
    [
        ("batch", "standard", None),
        ("per-request", "block", None),
        ("per-request", "synthetic", None),
        ("per-request", "standard", 2.0),
    ],
)
def test_sampled_adaptive_dspark_rejects_unsupported_modes(
    monkeypatch, stream, method, synthetic_length
):
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )
    with pytest.raises(ValueError, match="sampled adaptive DSpark requires"):
        fi.FlashInferSamplingBackend(
            _config(sampled=True, stream=stream, synthetic_length=synthetic_length)
        )


@pytest.mark.parametrize(
    "adaptive, sampled, stream, method, synthetic_length",
    [
        (True, True, "per-request", "standard", None),
        (False, True, "batch", "block", None),
        (False, True, "batch", "synthetic", 2.0),
        (True, False, "batch", "block", None),
    ],
)
def test_flashinfer_preserves_supported_construction_modes(
    monkeypatch, adaptive, sampled, stream, method, synthetic_length
):
    monkeypatch.setitem(
        global_server_args_dict, "enable_dsv41_adaptive_dspark", adaptive
    )
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )
    fi.FlashInferSamplingBackend(
        _config(sampled=sampled, stream=stream, synthetic_length=synthetic_length)
    )


def test_flashinfer_requires_adaptive_dspark_configuration(monkeypatch):
    monkeypatch.delitem(global_server_args_dict, "enable_dsv41_adaptive_dspark")
    with pytest.raises(KeyError, match="enable_dsv41_adaptive_dspark"):
        fi.FlashInferSamplingBackend(
            _config(sampled=True, stream="per-request", synthetic_length=None)
        )


def test_flashinfer_packed_rs_rejects_missing_proposal_law(monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", False)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    backend = fi.FlashInferSamplingBackend(
        _config(sampled=True, stream="per-request", synthetic_length=None)
    )
    with pytest.raises(ValueError, match="requires recorded proposal distributions"):
        backend.verify(
            LogitsProcessorOutput(next_token_logits=torch.zeros(2, 8)),
            SamplingBatchInfo(
                req_pool_indices=torch.tensor([1]),
                valid_cache_lengths=torch.zeros(3, dtype=torch.int32),
                vocab_size=8,
                device="cpu",
            ),
            torch.zeros((1, 4), dtype=torch.int32),
            tree=None,
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        )


@pytest.mark.parametrize("method, expected", [("standard", True), ("block", False)])
def test_flashinfer_packed_filter_admission(monkeypatch, method, expected):
    from tokenspeed.runtime.sampling.packed_verify import packed_sampling_supported
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", False)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", method
    )
    backend = fi.FlashInferSamplingBackend(
        _config(sampled=True, stream="per-request", synthetic_length=None)
    )
    assert ("dense" in backend.packed_verify_kinds()) == expected
    if expected:
        params = [
            SamplingParams(temperature=1.0, top_p=0.95),
            SamplingParams(temperature=1.0, top_k=20, top_p=0.95),
            SamplingParams(temperature=1.0, top_p=1.0),
            SamplingParams(temperature=0.0),
        ]
        assert all(
            packed_sampling_supported(
                p, allow_filters=backend.supports_packed_verify_filters
            )
            for p in params
        )
        assert not packed_sampling_supported(
            SamplingParams(temperature=1.0, top_p=0.95, min_p=0.05),
            allow_filters=backend.supports_packed_verify_filters,
        )
        assert backend.packed_profile_sampling_parameters("default") == (1 << 30, 0.95)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA renorm")
@pytest.mark.parametrize("vocab", [8, 1024])
def test_packed_and_native_target_laws_share_request_filters(monkeypatch, vocab):
    from dataclasses import replace

    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", False)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    backend = fi.FlashInferSamplingBackend(
        replace(
            _config(sampled=False, stream="per-request", synthetic_length=None),
            device="cuda",
            vocab_size=vocab,
            max_bs=4,
            max_req_pool_size=3,
        )
    )
    backend._temperature_pool.fill_(1.0)
    backend._top_k_pool[:3].copy_(
        torch.tensor([1, 2, 3], device="cuda", dtype=torch.int32)
    )
    backend._top_p_pool.fill_(0.9)
    # Reordered/repeated slots model compact rows with nonuniform prefixes.
    row_slots = torch.tensor([2, 0, 2, 1], device="cuda")
    logits = torch.randn(4, vocab, device="cuda")
    logits[1].fill_(0)  # Greedy ties must retain canonical lowest-id argmax.
    packed, _ = backend._verify_row_probabilities(logits, row_slots)
    native = backend._dspark_probabilities(logits, row_slots)
    torch.testing.assert_close(packed, native, rtol=0, atol=0)
    torch.testing.assert_close(packed.sum(1), torch.ones(4, device="cuda"))
    assert packed[1, 0] == 1 and torch.count_nonzero(packed[1]) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
