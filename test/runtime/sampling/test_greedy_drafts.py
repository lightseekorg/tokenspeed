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


"""``--speculative-greedy-drafts``: one-hot proposals under a sampled target."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-1gpu")

from tokenspeed.runtime.execution.drafter.speculative_sampling import (  # noqa: E402
    DraftProposalSampler,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

ROWS, VOCAB, WIDTH = 512, 64, 2


def _round(monkeypatch, greedy_drafts: bool):
    """Draft one token for ``ROWS`` sampled requests, then verify it."""
    monkeypatch.setitem(
        global_server_args_dict, "speculative_greedy_drafts", greedy_drafts
    )
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    device = "cuda"
    backend = TritonSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=ROWS,
            max_draft_tokens_per_req=WIDTH,
            max_req_pool_size=ROWS,
            vocab_size=VOCAB,
            device=device,
            enable_packed_verify=False,
        )
    )
    states = RuntimeStates(ROWS, VOCAB, VOCAB, WIDTH, device)
    states.init_draft_probs(spec_num_tokens=WIDTH, reject_threshold=2.0)
    buffers = InputBuffers(ROWS, ROWS * WIDTH, ROWS, device)
    slots = torch.arange(ROWS, device=device)
    buffers.req_pool_indices_buf[:ROWS] = slots
    buffers.state_write_req_pool_indices_buf[:ROWS] = slots
    params = [SamplingParams(temperature=1.0, top_p=1.0, seed=i) for i in range(ROWS)]
    for p in params:
        p.normalize(None)
    backend.prepare_step(list(range(ROWS)), list(range(ROWS)), params, WIDTH)
    states.valid_cache_lengths[:ROWS] = 100
    sampler = DraftProposalSampler(
        pools=backend.speculative_sampling_pools(),
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=WIDTH,
        sampling_stream="per-request",
        vocab_map=None,
        device=device,
    )
    sampler.prepare_round(
        torch.ones(ROWS, dtype=torch.int32, device=device), num_extends=0
    )
    generator = torch.Generator().manual_seed(3)
    draft = torch.randn(VOCAB, generator=generator).to(device)
    # The target gives the draft's argmax a probability of one half.
    target = torch.zeros(VOCAB, device=device)
    target[draft.argmax()] = torch.log(torch.tensor(VOCAB - 1.0))
    proposed = sampler.propose(draft.expand(ROWS, -1).contiguous(), step=0).clone()
    q = states.draft_probs[:ROWS, 0].clone()
    candidates = torch.zeros(ROWS, WIDTH, dtype=torch.int32, device=device)
    candidates[:, 1] = proposed
    tokens, lengths = backend.verify(
        LogitsProcessorOutput(
            next_token_logits=target.expand(ROWS * WIDTH, -1).contiguous()
        ),
        SamplingBatchInfo(
            req_pool_indices=slots,
            valid_cache_lengths=states.valid_cache_lengths,
            draft_probs=states.draft_probs,
        ),
        candidates,
        tree=None,
    )
    first = tokens.view(ROWS, WIDTH)[:, 0]
    return int(draft.argmax()), proposed, q, first, lengths


def test_greedy_drafts_record_one_hot_q_and_the_target_still_samples(monkeypatch):
    argmax, proposed, q, first, lengths = _round(monkeypatch, True)

    assert (proposed == argmax).all()
    expected = torch.zeros_like(q)
    expected[:, argmax] = 1.0
    assert torch.equal(q, expected)
    # Accept at the target's one half (4.5 standard errors), and replace a
    # rejected draft by a draw from the rest of the target distribution.
    accepted = lengths == 2
    assert abs(accepted.float().mean().item() - 0.5) < 0.1
    assert (first[accepted] == argmax).all()
    replaced = first[~accepted]
    assert (replaced != argmax).all()
    assert replaced.unique().numel() > 30


def test_drafts_are_sampled_by_default(monkeypatch):
    _, proposed, q, _, _ = _round(monkeypatch, False)

    assert proposed.unique().numel() > 10
    assert (q.max(dim=1).values < 1.0).all()
    torch.testing.assert_close(q.sum(dim=1), torch.ones(ROWS, device="cuda"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
