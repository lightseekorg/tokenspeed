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

"""Samplers declare the request features they drop, so admission refuses them.

The declared names must be ``SamplingParams.requested_features()`` names
(the Rust admission check mirrors that list), and the default NVIDIA sampler
must apply the model's own generation_config defaults, which the gateway adds
to every request.
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

import torch  # noqa: E402

NARROW = {
    "frequency_penalty",
    "logit_bias",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
}
VOCAB = 1024
POOL = 4


def _backend(name):
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.flashinfer_full import (
        FlashInferFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
    from tokenspeed.runtime.sampling.backends.triton_full import (
        TritonFullSamplingBackend,
    )

    cls = {
        "flashinfer": FlashInferSamplingBackend,
        "flashinfer_full": FlashInferFullSamplingBackend,
        "triton": TritonSamplingBackend,
        "triton_full": TritonFullSamplingBackend,
    }[name]
    return cls(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=2,
            max_draft_tokens_per_req=1,
            max_req_pool_size=POOL,
            vocab_size=VOCAB,
            device="cuda",
            enable_packed_verify=False,
        )
    )


@pytest.mark.parametrize(
    "name", ["flashinfer", "flashinfer_full", "triton", "triton_full"]
)
def test_declared_features_are_the_ones_the_sampler_drops(name):
    """logit_bias moves a greedy draw exactly where it is not declared ignored."""
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = _backend(name)
    sp = SamplingParams(top_k=1, logit_bias={"5": -100.0})
    sp.resolve_seed("rid")
    sp.normalize(None)
    backend.prepare_step(
        admission_ids=[1], request_pool_indices=[1], sampling_params_list=[sp]
    )
    logits = torch.zeros((1, VOCAB), device="cuda")
    logits[0, 5], logits[0, 9] = 2.0, 1.0
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
        valid_cache_lengths=torch.zeros((POOL + 1,), dtype=torch.int32, device="cuda"),
        vocab_size=VOCAB,
        device="cuda",
    )
    sampled, _ = backend.sample(LogitsProcessorOutput(next_token_logits=logits), info)
    ignored = type(backend).ignored_request_features
    assert ignored == (NARROW if name in ("flashinfer", "triton") else frozenset())
    assert sampled.tolist() == ([5] if "logit_bias" in ignored else [9])


def test_declared_names_are_requested_feature_names():
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    sp = SamplingParams(
        min_p=0.1,
        frequency_penalty=0.5,
        presence_penalty=0.5,
        repetition_penalty=1.1,
        logit_bias={"3": -1.0},
    )
    assert NARROW <= sp.requested_features()


@pytest.mark.parametrize(
    "config,expected",
    [
        ({"temperature": 0.7, "top_p": 0.8, "top_k": 20}, []),
        ({"repetition_penalty": 1.0}, []),
        ({"repetition_penalty": 1.05}, ["repetition_penalty=1.05"]),
        ({"min_p": 0.0}, []),
        (
            {"repetition_penalty": 1.1, "min_p": 0.05},
            ["repetition_penalty=1.1", "min_p=0.05"],
        ),
    ],
)
def test_generation_config_penalties(tmp_path, config, expected):
    from tokenspeed.runtime.utils.server_args import generation_config_penalties

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (tmp_path / "generation_config.json").write_text(json.dumps(config))
    assert generation_config_penalties(str(tmp_path), False, None) == expected


def test_generation_config_penalties_without_a_config(tmp_path):
    from tokenspeed.runtime.utils.server_args import generation_config_penalties

    assert generation_config_penalties(str(tmp_path), False, None) == []
