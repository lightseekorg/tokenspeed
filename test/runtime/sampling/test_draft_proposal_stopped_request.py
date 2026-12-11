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

"""A stopped request's draft proposals are keyed as if it kept one token."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.execution.drafter.speculative_sampling import (  # noqa: E402
    DraftProposalSampler,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

POOL_SIZE, VOCAB_SIZE, WIDTH, MAX_BS = 8, 32768, 4, 4
SLOTS = [3, 5, 6]
FRONTIERS = [1041, 77, 500]


@pytest.fixture
def round_proposals():
    """Draft one round of sampled proposals for three decode requests."""
    device = "cuda"
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=True,
        sampling_stream="per-request",
        logprob_order="blockwise",
        enable_output_logprobs=False,
        max_bs=MAX_BS,
        max_draft_tokens_per_req=WIDTH,
        max_req_pool_size=POOL_SIZE,
        vocab_size=VOCAB_SIZE,
        device=device,
        enable_packed_verify=False,
    )
    backend = TritonSamplingBackend(config)
    states = RuntimeStates(POOL_SIZE, VOCAB_SIZE, VOCAB_SIZE, WIDTH, device)
    states.init_draft_probs(spec_num_tokens=WIDTH, reject_threshold=2.0)
    buffers = InputBuffers(MAX_BS, MAX_BS * WIDTH, POOL_SIZE, device)
    sampler = DraftProposalSampler(
        pools=backend.speculative_sampling_pools(),
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=WIDTH,
        sampling_stream=config.sampling_stream,
        vocab_map=None,
        device=device,
    )
    params = SamplingParams(temperature=1.0, top_k=-1, top_p=1.0, seed=42)
    params.normalize(None)
    backend.prepare_step(SLOTS, SLOTS, [params] * len(SLOTS), WIDTH)
    bs = len(SLOTS)
    slots = torch.tensor(SLOTS, device=device)
    buffers.req_pool_indices_buf[:bs] = slots
    buffers.state_write_req_pool_indices_buf[:bs] = slots
    states.valid_cache_lengths[slots] = torch.tensor(
        FRONTIERS, dtype=states.valid_cache_lengths.dtype, device=device
    )
    logits = torch.zeros(bs, VOCAB_SIZE, device=device)

    def propose(accept_lengths):
        lengths = torch.tensor(accept_lengths, dtype=torch.int32, device=device)
        sampler.prepare_round(lengths, num_extends=0)
        steps = [
            sampler.propose(logits, step=step).clone() for step in range(WIDTH - 1)
        ]
        return torch.stack(steps, dim=1).tolist()

    return propose


def test_a_stopped_request_drafts_as_if_it_kept_one_token(round_proposals):
    """The drafter continues a stopped request from one row, so its draws are
    those of a request that accepted one token, and the live requests' draws
    do not depend on it."""
    stopped = round_proposals([0, 2, 3])
    kept_one = round_proposals([1, 2, 3])

    assert stopped == kept_one


def test_proposals_follow_each_requests_accepted_frontier(round_proposals):
    """The comparison above is not vacuous: a different accepted length
    draws different tokens for that request only."""
    kept_one = round_proposals([1, 2, 3])
    kept_two = round_proposals([2, 2, 3])

    assert kept_two[0] != kept_one[0]
    assert kept_two[1:] == kept_one[1:]
