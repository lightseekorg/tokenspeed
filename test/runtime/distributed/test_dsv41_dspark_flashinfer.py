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

"""Fixed-width V4.1 DSpark with a sharded Markov head and FlashInfer rejection."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.distributed.test_vocab_shard_logprobs_nccl import _run
from types import SimpleNamespace

import pytest
import torch

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")


@torch.no_grad()
def _check_tp_drafts(rank, world_size, device, group):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import DSparkVanillaMarkov
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_batch_info import (
        DRAFT_REJECT_THRESHOLD,
        SamplingBatchInfo,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    rows, width, pool, vocab = 2, 4, 6, 4096
    columns = vocab // world_size
    with torch.device(device):
        embedding = VocabParallelEmbedding(vocab, 64, params_dtype=torch.bfloat16)
        head = ParallelLMHead(
            vocab,
            64,
            params_dtype=torch.bfloat16,
            tp_rank=rank,
            tp_size=world_size,
            tp_group=group,
        )
        # With zero base logits, each shard's first token selects the next shard's first token.
        embedding.weight.zero_()
        for i in range(world_size):
            embedding.weight[i * columns, i] = 1
        head.weight.zero_()
        head.weight[0, (rank - 1) % world_size] = 1
        base = torch.zeros(rows, width - 1, columns)
        logits = torch.empty(rows * width, vocab)
        positions = torch.zeros(rows, dtype=torch.int64)
        meta = SimpleNamespace(
            request_indices=torch.arange(rows).repeat_interleave(width)
        )
    model = SimpleNamespace(
        block_size=width - 1,
        target_layer_ids=[0],
        hidden_size=64,
        markov_projection=head,
        markov_head=DSparkVanillaMarkov(embedding, head),
        forward_backbone=lambda *args, **kwargs: base,
        local_base_logits=lambda hidden, weight: hidden,
    )
    draft = SimpleNamespace(
        model=model, lm_head=head, mapping=SimpleNamespace(attn=head)
    )
    buffers = InputBuffers(rows, rows * width, pool, device=device)
    states = RuntimeStates(pool, vocab, vocab, width, device=device)
    states.init_draft_probs(
        spec_num_tokens=width, reject_threshold=DRAFT_REJECT_THRESHOLD
    )
    drafter = DeepseekV41DSpark(
        width,
        width - 1,
        SimpleNamespace(model=draft, device=device),
        None,
        None,
        states,
        buffers,
        vocab,
    )
    drafter.wire_target(SimpleNamespace(logits_processor=head))
    verifier = FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=rows,
            max_draft_tokens_per_req=width,
            max_req_pool_size=pool,
            vocab_size=vocab,
            device=device,
            tp_group=group,
        )
    )
    drafter.bind_sampling_backend(verifier)
    ctx = ForwardContext(
        attn_backend=SimpleNamespace(
            query_metadata=lambda mode: meta, window_slots=lambda *args: (None, None)
        ),
        token_to_kv_pool=None,
        bs=rows,
        num_extends=0,
        input_num_tokens=rows * width,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, rows, width),
    )
    slots = buffers.req_pool_indices_buf
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=states.valid_cache_lengths,
        draft_probs=states.draft_probs,
        vocab_size=vocab,
        device=device,
    )
    tokens = drafter.next_tokens_buf

    def prepare(order):
        slots.copy_(torch.tensor(order, device=device))
        buffers.state_write_req_pool_indices_buf.copy_(slots)
        states.reset_draft_probs(slots)
        params = [SamplingParams(temperature=1.0, seed=i) for i in order]
        verifier.prepare_step(order, order, params, width)
        expected = (
            (slots[:, None] + torch.arange(width, device=device)) % world_size * columns
        )
        tokens[:, 0].copy_(expected[:, 0])
        # Accept all three proposals on row zero. Reject the second on row one.
        target = expected.roll(-1, dims=1)
        target[1, 1] = 7
        logits.fill_(-100).scatter_(1, target.reshape(-1, 1), 100)
        return expected, target

    def run():
        drafter._draft_decode_rows(ctx, positions, tokens)
        return verifier.verify(
            LogitsProcessorOutput(logits.clone()), info, tokens, tree=None
        )

    def check(expected, target, output, lengths):
        assert torch.equal(tokens, expected)
        assert not states.invalid_draft_rows(slots, tokens[:, 1:]).any()
        q = torch.nn.functional.one_hot(expected[:, 1:], vocab).float()
        assert torch.equal(states.draft_probs[slots, :-1], q)
        assert lengths.tolist() == [width, 2]
        assert torch.equal(output.view(rows, width)[0], target[0])
        assert torch.equal(output.view(rows, width)[1, :2], target[1, :2])

    expected, target = prepare([1, 2])
    check(expected, target, *run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    try:
        for order in ([2, 1], [4, 5]):
            expected, target = prepare(order)
            graph.replay()
            check(expected, target, *result)
    finally:
        graph.reset()


@pytest.mark.parametrize("world_size", [2, 4])
def test_flashinfer_verifies_distributed_markov_proposals(world_size):
    if torch.version.cuda is None:
        pytest.skip("FlashInfer verification requires NVIDIA GPUs")
    _run(world_size, _check_tp_drafts)
