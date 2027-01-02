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

"""Fixed-width V4.1 DSpark with a sharded LM head and sampled verification."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.distributed.test_vocab_shard_logprobs_nccl import _run
from types import SimpleNamespace

import pytest
import torch

register_cuda_ci(est_time=90, suite="runtime-2gpu", exclusive_group="process-groups")


def _build_drafter(rank, world_size, device, group, backend, *, memory_saver: bool):
    from test.runtime.block_draft_test_utils import make_v41_drafter

    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import DSparkVanillaMarkov
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.registry import resolve_sampling_backend_class
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=memory_saver, device=str(device))
    rows, width, pool, vocab = 2, 4, 6, 4096
    columns = vocab // world_size
    tp = {"tp_rank": rank, "tp_size": world_size, "tp_group": group}
    with saver.region(tag="weights", enable_cpu_backup=True), torch.device(device):
        embedding = VocabParallelEmbedding(vocab, 64, params_dtype=torch.bfloat16)
        head = ParallelLMHead(vocab, 64, params_dtype=torch.bfloat16, **tp)
        projection_tp = tp if backend == "greedy" else {}
        projection = ParallelLMHead(
            vocab, 64, params_dtype=torch.bfloat16, **projection_tp
        )
        # Each shard contributes one token. Its Markov bias favors the next shard.
        weight = torch.zeros_like(embedding.weight)
        embedding.weight.zero_()
        for i in range(world_size):
            embedding.weight[i * columns, i] = 1
            weight[i * columns, (i - 1) % world_size] = 0.375
        projection.weight_loader(projection.weight, weight)
    with saver.named_region("runtime_states"), torch.device(device):
        base = torch.full((rows, width - 1, columns), -100.0)
        base[:, :, 0] = rank * 0.25
        meta = SimpleNamespace(
            request_indices=torch.arange(rows).repeat_interleave(width)
        )
    model = SimpleNamespace(
        block_size=width - 1,
        target_layer_ids=[0],
        hidden_size=64,
        aux_stream=None,
        markov_projection=projection,
        markov_embedding=embedding,
        markov_head=DSparkVanillaMarkov(embedding, projection),
        forward_backbone=lambda *args, **kwargs: base,
        # The backbone supplies the precomputed local head scores. The
        # Markov projection still multiplies the actual predecessor embedding.
        local_base_logits=lambda hidden, weight, fp8=None: (
            hidden if hidden.ndim == 3 else hidden.float() @ weight.float().T
        ),
    )
    draft = SimpleNamespace(
        model=model,
        lm_head=head,
        mapping=SimpleNamespace(attn=head, lm_head=head),
        logits_processor=LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            dp_lm_head_tp=False,
            attn_tp_size=world_size,
            **tp,
        ),
    )
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=rows,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device=device,
        tp_group=group,
    )
    with saver.named_region("runtime_states"):
        verifier = resolve_sampling_backend_class(backend)(config)
    drafter = make_v41_drafter(draft, verifier, saver)
    drafter.start_pos_buf.zero_()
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
    return drafter, verifier, ctx


def _prepare_requests(drafter, verifier, order, *, filtered: bool):
    from tokenspeed.runtime.sampling.backends.deepinfer import DeepInferSamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    buffers = drafter.input_buffers
    slots = buffers.req_pool_indices_buf
    slots.copy_(torch.tensor(order, device=slots.device))
    buffers.state_write_req_pool_indices_buf.copy_(slots)
    drafter.runtime_states.reset_draft_probs(slots)
    # Both filters keep just the highest score. Sonic replays its other graph
    # when the batch contains unfiltered requests.
    # The DeepInfer and Sonic streams use different random keys. Seeds 3
    # and 4 make the first DeepInfer TP2 draw cross the argmax on each rank.
    offset = 2 if isinstance(verifier, DeepInferSamplingBackend) else 0
    params = (
        [SamplingParams(temperature=0), SamplingParams(top_p=0.1, seed=order[1])]
        if filtered
        else [SamplingParams(seed=i + offset) for i in order]
    )
    verifier.prepare_step(order, order, params, drafter.spec_num_tokens)
    head = drafter.lm_head
    drafter.next_tokens_buf[:, 0].copy_(
        slots % head.tp_size * head.num_embeddings_per_partition
    )


@torch.no_grad()
def _check_tp_drafts(rank, world_size, device, group):
    for backend in ("flashinfer", "deepinfer", "sonic"):
        drafter, verifier, ctx = _build_drafter(
            rank, world_size, device, group, backend, memory_saver=False
        )
        _check_verifier(drafter, verifier, ctx)


def _check_verifier(drafter, verifier, ctx):
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    tokens, states = drafter.next_tokens_buf, drafter.runtime_states
    rows, width = tokens.shape
    vocab, device = drafter.vocab_size, tokens.device
    head = drafter.lm_head
    rank, world_size = head.tp_rank, head.tp_size
    columns = head.num_embeddings_per_partition
    logits = torch.empty(rows * width, vocab, device=device)
    shard = None
    if isinstance(verifier, SonicSamplingBackend):
        processor = drafter.target_model.logits_processor
        assert processor.keep_sampled_logits_vocab_sharded(
            head, verifier.supports_vocab_shard
        )
        local = head.weight.new_empty((rows * width, columns))
        shard = processor.sampled_vocab_shard(local, head)
    slots = drafter.input_buffers.req_pool_indices_buf
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=states.valid_cache_lengths,
        draft_probs=states.draft_probs,
        vocab_size=vocab,
        device=device,
    )

    def run():
        drafter._draft_blocks(ctx, drafter.start_pos_buf, tokens)
        # Accept the first chain and reject the second chain at proposal two.
        target = tokens.roll(-1, dims=1)
        target[1, 1].fill_(7)
        logits.fill_(-100).scatter_(1, target.long().reshape(-1, 1), 100)
        if shard is not None:
            shard.logits.copy_(logits[:, rank * columns : (rank + 1) * columns])
        output = LogitsProcessorOutput(
            logits if shard is None else None, vocab_shard=shard
        )
        return verifier.verify(output, info, tokens, tree=None)

    def check(output, lengths, *, filtered: bool):
        ranks = torch.arange(world_size, device=device)
        previous = tokens[:, :-1, None] // columns
        scores = ranks * 0.25 + 0.375 * (ranks == (previous + 1) % world_size)
        greedy_ids = scores.argmax(-1) * columns
        q = states.draft_probs[slots, :-1]
        expected = torch.zeros_like(q)
        if filtered:
            expected.scatter_(2, greedy_ids.unsqueeze(-1), 1.0)
        else:
            expected[:, :, ::columns] = scores.softmax(-1)
            # The fixed seeds produce at least one non-argmax draw.
            assert (tokens[:, 1:] != greedy_ids).any()
        torch.testing.assert_close(q, expected, atol=1e-6, rtol=1e-6)
        assert not states.invalid_draft_rows(slots, tokens[:, 1:]).any()
        peers = [torch.empty_like(tokens) for _ in range(world_size)]
        torch.distributed.all_gather(peers, tokens)
        assert all(torch.equal(peer, tokens) for peer in peers)
        assert lengths.tolist() == [width, 2]
        emitted = output.view(rows, width)
        assert torch.equal(emitted[0], tokens[0].roll(-1))
        assert emitted[1, 0] == tokens[1, 1] and emitted[1, 1] == 7

    _prepare_requests(drafter, verifier, [1, 2], filtered=False)
    check(*run(), filtered=False)
    eager = tokens.clone()
    graphs = {}
    stream = torch.cuda.Stream()
    try:
        for variant in verifier.cuda_graph_capture_variants(width):
            verifier.prepare_capture_variant(rows, width, variant)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = run()
            graphs[variant] = graph, result
        for order, filtered in (([3, 4], True), ([2, 1], False)):
            _prepare_requests(drafter, verifier, order, filtered=filtered)
            stream.wait_stream(torch.cuda.current_stream())
            graph, result = graphs[verifier.cuda_graph_replay_variant(width)]
            with torch.cuda.stream(stream):
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            check(*result, filtered=filtered)
        assert torch.equal(tokens, eager.flip(0))
    finally:
        stream.synchronize()
        for graph, _ in graphs.values():
            graph.reset()


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_markov_proposals_and_verification(world_size):
    if torch.version.cuda is None:
        pytest.skip("This suite exercises Sonic and DeepInfer on NVIDIA GPUs")
    _run(world_size, _check_tp_drafts)


@torch.no_grad()
def _check_drafting_after_resume(rank, world_size, device, group):
    from functools import partial

    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    # NCCL barriers retain a device scalar in the ordinary allocator.
    barrier = process_group_manager.get_process_group("gloo", group)
    for backend in ("greedy", "sonic", "deepinfer"):
        drafter, verifier, ctx = _build_drafter(
            rank, world_size, device, group, backend, memory_saver=True
        )
        register_workspace_region(
            partial(drafter.memory_saver_adapter.named_region, "workspace")
        )
        try:
            _prepare_requests(drafter, verifier, [1, 2], filtered=False)
            _check_release_cycles(drafter, ctx, barrier)
        finally:
            register_workspace_region(None)


def _check_release_cycles(drafter, ctx, barrier):
    from test.runtime.test_torch_memory_saver_adapter import _ordinary_cuda_bytes

    saver = drafter.memory_saver_adapter
    tokens = drafter.next_tokens_buf
    states = drafter.runtime_states
    slots = drafter.input_buffers.req_pool_indices_buf
    columns = drafter.lm_head.num_embeddings_per_partition

    def draft():
        states.reset_draft_probs(slots)
        tokens[:, 1:].fill_(-1)
        drafter._draft_blocks(ctx, drafter.start_pos_buf, tokens)
        if states.point_proposals:
            states.publish_draft_window(slots, tokens, proposed=True)
        assert not states.invalid_draft_rows(slots, tokens[:, 1:]).any()
        probs = (
            states.bootstrap_draft_probs(slots).cpu()
            if states.point_proposals
            else states.draft_probs[slots, :-1].cpu()
        )
        return tokens[:, 1:].cpu(), probs

    expected_ids, expected_probs = draft()
    retained = [drafter.model.markov_projection.weight, tokens]
    if drafter._sampled_workspace is None:
        assert states.point_proposals and states.draft_probs is None
        expected = torch.nn.functional.one_hot(expected_ids.long(), drafter.vocab_size)
        assert torch.equal(expected_probs, expected.float())
        retained.extend((states.draft_sample_ids, drafter.candidates, drafter.partials))
    else:
        # Both vocabulary shards contribute to every conditional distribution.
        assert (expected_probs[:, :, ::columns] > 0).all()
        assert drafter.candidates is None and drafter.partials is None
        from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
            DsparkSampledWorkspace,
        )

        retained.extend((states.draft_probs, states.draft_sample_ids))
        if isinstance(drafter._sampled_workspace, DsparkSampledWorkspace):
            retained.append(drafter._sampled_workspace.kernel_ws.probs)
    saved = [(t, t.data_ptr(), t.cpu()) for t in retained]
    for cycle in range(3):
        torch.cuda.synchronize()
        torch.distributed.barrier(group=barrier)
        # Match DeviceHandle.empty_cache after eager GEMMs drain.
        torch._C._cuda_clearCublasWorkspaces()
        saver.pause(tag="weights")
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary = _ordinary_cuda_bytes()
            assert ordinary == 0, (cycle, ordinary)
        finally:
            saver.resume(tag="weights")
        for tensor, address, contents in saved:
            assert tensor.data_ptr() == address
            assert torch.equal(tensor.cpu(), contents)
        ids, probs = draft()
        assert torch.equal(ids, expected_ids)
        assert torch.equal(probs, expected_probs)


def test_tp_drafting_survives_weights_release_and_resume():
    if torch.version.cuda is None:
        pytest.skip("requires native CUDA VMM memory-saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        _run(2, _check_drafting_after_resume)
