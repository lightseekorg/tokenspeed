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

"""Bind the production greedy proposal sampler without loading model weights."""

from __future__ import annotations

import torch

from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend


def bind_greedy_block(
    drafter: DFlash, rows: int, width: int, vocab: int, device: torch.device | str
) -> tuple[RuntimeStates, torch.Tensor]:
    """Bind dense q rows in reverse slot order, leaving slot zero reserved."""
    drafter.spec_num_tokens = width
    drafter._shares_dp_head = False
    buffers = InputBuffers(rows, rows * width, rows + 1, device)
    slots = torch.arange(rows, 0, -1, device=device)
    buffers.req_pool_indices_buf.copy_(slots)
    buffers.state_write_req_pool_indices_buf.copy_(slots)
    states = RuntimeStates(rows + 1, vocab, vocab, width, device)
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    drafter.input_buffers, drafter.runtime_states = buffers, states
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=rows,
        max_req_pool_size=rows + 1,
        max_draft_tokens_per_req=width,
        vocab_size=vocab,
        device=str(device),
    )
    drafter.bind_sampling_backend(GreedySamplingBackend(config))
    return states, slots


def make_greedy_block(kind: str, rows: int, width: int, vocab: int, device: str):
    """Use supplied logits to exercise the block sampler without a checkpoint."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.models.dspark import VanillaMarkov

    cls = {"dflash": DFlash, "dspark": DSpark}[kind]
    drafter = cls.__new__(cls)
    drafter.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=vocab), dp_lm_head_tp=False, attn_tp_size=1
    )
    if kind == "dspark":
        drafter._samples_vocab_shard = False
        drafter.markov_head = VanillaMarkov(vocab_size=vocab, markov_rank=16).to(
            device=device, dtype=torch.bfloat16
        )
    states, slots = bind_greedy_block(drafter, rows, width, vocab, device)
    return drafter, states, slots
