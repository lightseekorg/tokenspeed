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

"""Block drafters share a target head across active and idle attention-DP ranks."""

from datetime import timedelta
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

register_cuda_ci(est_time=90, suite="runtime-2gpu", exclusive_group="process-groups")


def _worker(rank, rendezvous, runtime_kind):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.dflash2 import CandidateSelector
    from tokenspeed.runtime.models.dspark import VanillaMarkov
    from tokenspeed.runtime.sampling.backends.base import SpeculativeSamplingPools
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    group = (0, 1)
    process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    set_global_backend(NcclBackend())
    torch.manual_seed(17)
    vocab, hidden, width, max_bs, pool = 256, 16, 4, 4, 6
    if runtime_kind == "dflash2":
        # Non-periodic weights so top-k draws distinct values from both shards
        # instead of tying inside rank 0's leading slice.
        gen = torch.Generator(device="cpu").manual_seed(29)
        weights = (torch.randn(vocab, hidden, generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        )
    else:
        weights = (
            (
                torch.arange(vocab * hidden, device=device).reshape(vocab, hidden) % 17
                - 8
            )
            / 32
        ).bfloat16()
    head = ParallelLMHead(
        vocab,
        hidden,
        params_dtype=torch.bfloat16,
        padding_size=1,
        tp_rank=rank,
        tp_size=2,
        tp_group=group,
    ).to(device)
    head.requires_grad_(False)
    head.weight_loader(head.weight, weights)
    processor = LogitsProcessor(
        PretrainedConfig(vocab_size=vocab),
        skip_all_gather=True,
        tp_rank=rank,
        tp_size=2,
        tp_group=group,
        attn_tp_size=1,
        dp_lm_head_tp=True,
        do_argmax=True,
    )
    buffers = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_bs * width,
        state_write_padding_pool_index=pool,
        device=str(device),
    )
    indices = torch.arange(1, max_bs + 1, device=device)
    buffers.req_pool_indices_buf[:max_bs].copy_(indices)
    buffers.state_write_req_pool_indices_buf[:max_bs].copy_(indices)
    buffers.seq_lens_buf[:max_bs].fill_(8)
    states = RuntimeStates(
        req_pool_size=pool,
        input_vocab_size=vocab,
        vocab_size=vocab,
        output_length=width,
        device=str(device),
    )
    states.valid_cache_lengths.fill_(8)
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    drafter_cls = {"dflash": DFlash, "dflash2": DFlash2, "dspark": DSpark}[runtime_kind]
    drafter = drafter_cls.__new__(drafter_cls)
    BaseDrafter.__init__(
        drafter, spec_num_tokens=width, input_buffers=buffers, runtime_states=states
    )
    # The draft network and checkpoint are unnecessary for head projection.
    drafter.draft_model_runner = SimpleNamespace(
        memory_saver_adapter=TorchMemorySaverAdapter.create(
            enable=False, device=str(device)
        )
    )
    drafter.lm_head = head
    drafter.logits_processor = processor
    drafter.hidden_size = hidden
    drafter.draft_query_width = width - int(drafter.sample_from_anchor)
    drafter._shares_dp_head = False
    drafter._head_max_bs = max_bs
    drafter._dist_argmax_state = None
    if runtime_kind == "dflash2":
        top_k = 4
        drafter.device = device
        drafter.selector_top_k = top_k
        drafter.draft_vocab_size = vocab
        drafter.output_multiplier = 1.0
        drafter.final_logit_softcapping = 0.0
        drafter.model = SimpleNamespace(
            config=PretrainedConfig(vocab_size=vocab),
            fp8_head=None,
            monokernel_state=None,
        )
        selector = CandidateSelector(
            hidden_size=hidden,
            vocab_size=vocab,
            rank=8,
            top_k=top_k,
            params_dtype=torch.bfloat16,
        ).to(device)
        with torch.no_grad():
            selector.predecessor_codebook.copy_(
                ((torch.arange(vocab * 8, device=device).view(vocab, 8) % 13) - 6) / 32
            )
            selector.successor_codebook.copy_(
                ((torch.arange(vocab * 8, device=device).view(vocab, 8) % 11) - 5) / 32
            )
            selector.hidden_projection.weight.copy_(
                ((torch.arange(8 * hidden, device=device).view(8, hidden) % 7) - 3) / 16
            )
        selector.requires_grad_(False)
        drafter.candidate_selector = selector
        drafter.candidate_logits_processor = LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            skip_all_gather=processor.skip_all_gather,
            logit_scale=drafter.output_multiplier,
            tp_rank=processor.tp_rank,
            tp_size=processor.tp_size,
            tp_group=processor.tp_group,
            attn_tp_size=processor.attn_tp_size,
            dp_lm_head_tp=processor.dp_lm_head_tp,
        )
        drafter.candidate_logits_processor.final_logit_softcapping = None
        drafter.candidate_topk = SimpleNamespace(enabled=False)
        drafter._walk_pools = SpeculativeSamplingPools(
            temperature=torch.ones((1,), dtype=torch.float32, device=device),
            top_k=torch.ones((1,), dtype=torch.int32, device=device),
            top_p=torch.ones((1,), dtype=torch.float32, device=device),
            seed=torch.zeros((1,), dtype=torch.int64, device=device),
        )
        drafter._draft_q = None
        drafter._greedy_pool_indices = torch.zeros(
            (max_bs,), dtype=torch.int64, device=device
        )
        drafter._greedy_table_rows = torch.arange(
            max_bs, dtype=torch.int64, device=device
        )
        drafter._greedy_q = DraftTreeQ.zeros(max_bs, width - 1, top_k, width, device)
        drafter._pick_logits = torch.empty(
            (max_bs, vocab), dtype=torch.float32, device=device
        )
    if runtime_kind == "dspark":
        drafter._samples_vocab_shard = False
        drafter._markov_argmax_resolved = False
        drafter._markov_argmax_workspace = None
        drafter._walk_words = None
        drafter._walk_gathered = None
    drafter._greedy_gathered_max = None
    drafter._greedy_gathered_ids = None
    drafter._greedy_gather_cap = 0
    drafter.block_ids_buf = torch.zeros(
        (max_bs, drafter.draft_query_width), device=device, dtype=torch.int32
    )
    drafter.next_tokens_buf = torch.empty(
        (max_bs, width), device=device, dtype=torch.int32
    )
    if runtime_kind == "dspark":
        drafter.markov_head = VanillaMarkov(vocab_size=vocab, markov_rank=16).to(
            device, torch.bfloat16
        )
        drafter.markov_head.requires_grad_(False)
    drafter._configure_target_head()
    assert drafter.lm_head is head and drafter.logits_processor is processor
    assert head.weight.numel() == vocab // 2 * hidden
    if runtime_kind == "dflash2":
        drafter._use_dp_shared_topk = drafter._plan_dp_shared_topk()
        assert drafter._use_dp_shared_topk is True
    pools = SpeculativeSamplingPools(
        temperature=torch.ones(pool + 1, device=device),
        top_k=torch.full((pool + 1,), vocab, device=device, dtype=torch.int32),
        top_p=torch.ones(pool + 1, device=device),
        seed=torch.arange(pool + 1, device=device, dtype=torch.int64),
    )
    sampler = DraftProposalSampler(
        pools=pools,
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=width,
        sampling_stream="per-request",
        vocab_map=None,
        device=device,
    )
    seen_dflash2_shards: set[int] = set()
    for sampled in (False, True):
        drafter.draft_sampler = sampler if sampled else None
        for counts in ([2, 1], [2, 0], [0, 2], [0, 0], [2, 2]):
            rows = counts[rank]
            queries = drafter.draft_query_width
            hidden_rows = torch.zeros(
                (rows, queries, hidden), device=device, dtype=torch.bfloat16
            )
            hidden_rows[:, :, :4] = (
                torch.arange(rows * queries * 4, device=device).view(rows, queries, 4)
                % 7
                + rank
                + 1
            ) / 8
            block_ids = drafter.block_ids_buf[:rows]
            block_ids.fill_(rank + 3)
            actual = drafter.next_tokens_buf[:rows]
            accepted = torch.ones(rows, device=device, dtype=torch.int32)
            sampler.prepare_round(accepted, num_extends=0)
            ctx = ForwardContext(
                attn_backend=None,
                token_to_kv_pool=None,
                bs=rows,
                num_extends=0,
                input_num_tokens=rows,
                forward_mode=ForwardMode.DECODE,
                output_layout=ForwardOutputLayout(0, 0, rows, 1),
                global_bs=counts,
                global_num_tokens=counts,
                all_decode_or_idle=True,
            )
            if runtime_kind == "dflash2" and sum(counts) > 0 and not sampled:
                # Directly verify exchanged (ids, unary) against the full-vocab top-k.
                cand_ids, cand_vals = drafter._dp_shared_candidates(
                    hidden_rows[:, 1:].contiguous(), counts, counts
                )
                if rows:
                    ref_logits = (
                        hidden_rows[:, 1:].reshape(-1, hidden) @ weights.T
                    ).float()
                    ref_ids = torch.argsort(
                        ref_logits.cpu(), dim=-1, descending=True, stable=True
                    )[:, : drafter.selector_top_k].to(device)
                    ref_vals = ref_logits.gather(-1, ref_ids)
                    assert torch.equal(cand_ids, ref_ids)
                    assert torch.equal(cand_vals, ref_vals)
                    assert (cand_vals[:, 0] > cand_vals[:, -1]).all()
                    if (cand_ids < vocab // 2).any():
                        seen_dflash2_shards.add(0)
                    if (cand_ids >= vocab // 2).any():
                        seen_dflash2_shards.add(1)
            if rows:
                drafter._sample_native_block(
                    hidden_rows, block_ids, actual, base_ctx=ctx
                )
            else:
                drafter.finish_idle_forward(ctx)
            if rows:

                def check_proposals():
                    expected = torch.empty_like(actual)
                    first_query = 0 if runtime_kind == "dspark" else 1
                    proposal_hidden = hidden_rows[:, first_query:]
                    logits = (
                        (proposal_hidden.reshape(-1, hidden) @ weights.T)
                        .view(rows, width - 1, vocab)
                        .transpose(0, 1)
                        .contiguous()
                    )
                    if runtime_kind == "dflash2":
                        full_logits = (
                            hidden_rows[:, 1:].reshape(-1, hidden) @ weights.T
                        ).float()
                        # Reference top-k with deterministic tie-break (lowest id).
                        ids = torch.argsort(
                            full_logits.cpu(),
                            dim=-1,
                            descending=True,
                            stable=True,
                        )[:, : drafter.selector_top_k].to(device)
                        vals = full_logits.gather(-1, ids)
                        if sampled:
                            recorded = states.draft_probs.clone()
                            sampler.prepare_round(accepted, num_extends=0)
                            drafter._sample_block(
                                hidden_rows,
                                block_ids,
                                expected,
                                block_candidates=(ids, vals),
                            )
                            torch.testing.assert_close(
                                states.draft_probs, recorded, rtol=0, atol=0
                            )
                        else:
                            drafter._sample_block(
                                hidden_rows,
                                block_ids,
                                expected,
                                block_candidates=(ids, vals),
                            )
                    elif sampled:
                        recorded = states.draft_probs.clone()
                        sampler.prepare_round(accepted, num_extends=0)
                        drafter._sample_block(
                            hidden_rows, block_ids, expected, block_logits=logits
                        )
                        torch.testing.assert_close(
                            states.draft_probs, recorded, rtol=0, atol=0
                        )
                    elif runtime_kind == "dspark":
                        expected[:, 0] = block_ids[:, 0]
                        for step in range(1, width):
                            bias = drafter.markov_head.compute_step_bias(
                                expected[:, step - 1]
                            )
                            expected[:, step] = (
                                (logits[step - 1] + bias).argmax(-1).to(torch.int32)
                            )
                    else:
                        expected[:, 0] = block_ids[:, 0]
                        expected[:, 1:] = (
                            logits.argmax(-1).transpose(0, 1).to(torch.int32)
                        )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

                check_proposals()
                if counts == [2, 2]:
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        drafter._sample_native_block(
                            hidden_rows, block_ids, actual, base_ctx=ctx
                        )
                    for delta in (0.125, -0.25):
                        hidden_rows.add_(delta)
                        sampler.prepare_round(accepted, num_extends=0)
                        graph.replay()
                        torch.cuda.synchronize()
                        check_proposals()
                    graph.reset()
                    del graph
            dist.barrier()
    if runtime_kind == "dflash2":
        assert seen_dflash2_shards == {0, 1}
    torch.cuda.synchronize()
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.parametrize("runtime_kind", ["dflash", "dflash2", "dspark"])
def test_shared_head_proposals_with_idle_ranks(tmp_path, runtime_kind):
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}", runtime_kind),
        nprocs=2,
        join=True,
    )
