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

"""Build block drafters and bind their proposal samplers for runtime tests."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackend,
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter


def make_v41_drafter(adapter, sampler: SamplingBackend, saver: TorchMemorySaverAdapter):
    """Bind the V4.1 draft head and allocate its buffers as the executor does."""
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )

    config = sampler.config
    rows, width = config.max_bs, config.max_draft_tokens_per_req
    pool, vocab, device = config.max_req_pool_size, config.vocab_size, config.device
    with saver.named_region("executor_inputs"):
        buffers = InputBuffers(rows, rows * width, pool, device=device)
    with saver.named_region("runtime_states"):
        states = RuntimeStates(pool, vocab, vocab, width, device=device)
        if isinstance(sampler, GreedySamplingBackend):
            states.init_point_proposals(width)
        else:
            states.validate_remote_draft = sampler.validate_remote_draft
            states.validate_local_drafts = sampler.validates_local_drafts
            states.init_draft_probs(
                spec_num_tokens=width, reject_threshold=DRAFT_REJECT_THRESHOLD
            )
        drafter = DeepseekV41DSpark(
            spec_num_tokens=width,
            spec_num_steps=width - 1,
            draft_model_runner=SimpleNamespace(model=adapter, device=device),
            attn_backend=None,
            token_to_kv_pool=None,
            runtime_states=states,
            input_buffers=buffers,
            vocab_size=vocab,
        )
        drafter.bind_memory_saver_adapter(saver)
        drafter.wire_target(adapter)
        drafter.bind_sampling_backend(sampler)
    return drafter


def bind_greedy_block(
    drafter: DFlash,
    rows: int,
    width: int,
    vocab: int,
    device: torch.device | str,
    *,
    point_proposals: bool,
    shares_dp_head: bool,
) -> tuple[RuntimeStates, torch.Tensor]:
    """Bind dense q rows, or point proposals, in reverse slot order, leaving slot zero reserved."""
    drafter.spec_num_tokens = width
    drafter._shares_dp_head = shares_dp_head
    buffers = InputBuffers(rows, rows * width, rows + 1, device)
    slots = torch.arange(rows, 0, -1, device=device)
    buffers.req_pool_indices_buf.copy_(slots)
    buffers.state_write_req_pool_indices_buf.copy_(slots)
    states = RuntimeStates(rows + 1, vocab, vocab, width, device)
    if point_proposals:
        states.init_point_proposals(width)
    else:
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    drafter.input_buffers, drafter.runtime_states = buffers, states
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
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


def make_greedy_block(
    kind: str,
    rows: int,
    width: int,
    vocab: int,
    device: str,
    *,
    point_proposals: bool,
    vocab_shards: int,
):
    """Use supplied logits to exercise the block sampler without a checkpoint.

    With ``vocab_shards`` above 1 the drafter is rank 0 of a head sharded that
    many ways, whose block logits are its first shard; otherwise it has no head.
    """
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.dspark import VanillaMarkov

    cls = {"dflash": DFlash, "dspark": DSpark}[kind]
    drafter = cls.__new__(cls)
    tp = (
        {}
        if vocab_shards == 1
        else {
            "tp_rank": 0,
            "tp_size": vocab_shards,
            "tp_group": tuple(range(vocab_shards)),
        }
    )
    drafter.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=vocab),
        dp_lm_head_tp=False,
        attn_tp_size=vocab_shards,
        **tp,
    )
    if kind == "dspark":
        # Only the head's shard geometry is read: the block logits are supplied.
        drafter.lm_head = (
            None
            if vocab_shards == 1
            else ParallelLMHead(
                vocab, 8, params_dtype=torch.bfloat16, padding_size=1, **tp
            )
        )
        drafter._samples_vocab_shard = False
        drafter._greedy_workspace = None
        drafter._greedy_keys = drafter._greedy_gathered_keys = None
        drafter.markov_head = VanillaMarkov(vocab_size=vocab, markov_rank=16).to(
            device=device, dtype=torch.bfloat16
        )
    states, slots = bind_greedy_block(
        drafter,
        rows,
        width,
        vocab,
        device,
        point_proposals=point_proposals,
        shares_dp_head=False,
    )
    return drafter, states, slots
