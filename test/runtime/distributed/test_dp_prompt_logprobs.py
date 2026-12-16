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

"""Check sharded prompt scores against a dense head over NCCL and Gloo."""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-2gpu", exclusive_group="process-groups")

NCCL_WORLD_SIZE = 2
GLOO_WORLD_SIZE = 4


def test_only_head_groups_with_planned_rows_join_prompt_scoring():
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.types import DpForwardMetadata
    from tokenspeed.runtime.layers.logits_processor import LogitsMetadata

    # An idle rank must join its own peer, but not another group's prefill.
    ctx = ForwardContext(None, None, 0, 0, 0, ForwardMode.IDLE, None)
    for scoring, join in [((), False), ((2,), False), ((1,), True), ((), False)]:
        dp = DpForwardMetadata.from_ranks(
            global_num_tokens=[0, 1, 7, 2],
            global_batch_size=[0, 1, 1, 1],
            global_num_extends=[0, 1, 1, 0],
            prompt_logprob_ranks=frozenset(scoring),
            need_idle_forward=True,
        )
        ctx.apply_dp_metadata(dp, required=True)
        metadata = LogitsMetadata.from_forward_context(ctx)
        assert metadata.needs_prompt_scoring((0, 1)) is join
        assert not metadata.needs_prompt_scoring(None)


@pytest.mark.parametrize(
    "owners,limit", [([256] * 4, 256), ([0, 2, 7, 1], 3), ([3, 0, 1, 5], 1)]
)
def test_replicated_prompt_chunks_share_one_vocab_gather_budget(owners, limit):
    from tokenspeed.runtime.layers.logits_processor import _prompt_chunks

    counts = [n for n in owners for _ in range(2)]
    schedules = [
        list(_prompt_chunks(counts, limit, rank=rank, replicas=2))
        for rank in range(len(counts))
    ]
    # Every distinct DP row is scored once, in order, including chunks
    # spanning two owners. Both attention peers contribute the same slice.
    consumed = [0] * len(counts)
    for step in zip(*schedules, strict=True):
        sizes = [end - begin for begin, end, _ in step]
        assert sizes[::2] == sizes[1::2]
        assert 0 < sum(sizes[::2]) <= limit
        for rank, (begin, end, splits) in enumerate(step):
            assert splits == sizes
            assert begin == consumed[rank]
            consumed[rank] = end
    assert consumed == counts


def _nccl_worker(rank: int, rendezvous: str):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=NCCL_WORLD_SIZE,
        device_id=device,
        timeout=timedelta(seconds=90),
    )
    try:
        _check_prompt_chunks(rank, device, attn_tp_size=1)
    finally:
        dist.destroy_process_group()


def _gloo_worker(rank: int, rendezvous: str):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=GLOO_WORLD_SIZE,
        timeout=timedelta(seconds=90),
    )
    try:
        _check_prompt_chunks(rank, torch.device("cpu"), attn_tp_size=2)
    finally:
        dist.destroy_process_group()


def _check_prompt_chunks(rank: int, device: torch.device, *, attn_tp_size: int):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.context import InputLogprobRows
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.sampling.utils import gather_token_logprobs
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["force_deterministic_rsag"] = True
    group = tuple(range(dist.get_world_size()))
    owner = rank // attn_tp_size
    # NcclBackend looks up this key for torch.distributed collectives.
    # The registered process group selects Gloo for CPU tensors.
    process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
    set_global_backend(NcclBackend())
    vocab, hidden_size = 32768, 8
    # Dyadic products make the reference independent of cuBLAS's tiling.
    weight = (
        torch.arange(vocab * hidden_size, device=device).reshape(vocab, hidden_size)
        % 31
        - 15
    ).float() / 16
    head = (
        ParallelLMHead(
            vocab,
            hidden_size,
            params_dtype=torch.float32,
            padding_size=1,
            tp_rank=rank,
            tp_size=len(group),
            tp_group=group,
        )
        .to(device)
        .requires_grad_(False)
    )
    with torch.no_grad():
        head.weight.copy_(weight.chunk(len(group))[rank])
    for order in ("torch", "blockwise"):
        global_server_args_dict["logprob_order"] = order
        processor = LogitsProcessor(
            PretrainedConfig(vocab_size=vocab),
            tp_rank=rank,
            tp_size=len(group),
            tp_group=group,
            attn_tp_size=attn_tp_size,
            dp_lm_head_tp=True,
            skip_all_gather=True,
        )
        processor.prepare_communication(head)
        # Uneven plans, an idle peer and a decode-only peer in turn.
        # With two replicas and limit 3 the first chunk takes one row from
        # owner 0 and two from owner 1. Peers replicate rows only within an owner.
        for rows, scoring_owners in [((1, 7), (0, 1)), ((0, 7), (1,)), ((7, 2), (0,))]:
            counts = [rows[r // attn_tp_size] for r in group]
            scoring = frozenset(r for r in group if r // attn_tp_size in scoring_owners)
            for chunk in (1, 3, 16):
                count = counts[rank]
                hidden = (
                    torch.arange(count * hidden_size, device=device).reshape(
                        count, hidden_size
                    )
                    % 13
                    - 6
                    + owner
                ).float() / 8
                targets = (
                    torch.arange(count, device=device, dtype=torch.int64) * 13 + owner
                )
                plan = None
                top_k = 5 if order == "torch" else 0
                if rank in scoring:
                    plan = InputLogprobRows(
                        rows=torch.arange(count, device=device),
                        targets=targets,
                        slots=torch.zeros(count, device=device, dtype=torch.int64),
                        num_input_rows=count,
                        chunk_tokens=chunk + owner,
                        rows_per_rank=None,
                        gathered_to_rows=None,
                        top_k=top_k,
                    )
                    mode = ForwardMode.EXTEND
                    sampled = torch.tensor([count - 1], device=device)
                else:
                    mode = ForwardMode.DECODE if count else ForwardMode.IDLE
                    sampled = torch.arange(count, device=device)
                metadata = LogitsMetadata(
                    forward_mode=mode,
                    query_shard=None,
                    input_logprob_rows=plan,
                    prompt_logprob_ranks=scoring,
                    gather_ids=sampled,
                    all_decode_or_idle=False,
                    global_num_tokens=counts,
                    logits_rows_selected=not count,
                )
                output = processor(None, hidden, head, metadata)
                expected = hidden @ weight.T
                assert torch.equal(output.next_token_logits, expected[sampled])
                if plan is None:
                    assert output.input_token_logprobs is None
                else:
                    expected_scores = gather_token_logprobs(
                        expected, targets, logprob_order=order
                    )
                    assert torch.equal(output.input_token_logprobs, expected_scores)
                    if top_k:
                        logprobs = torch.log_softmax(
                            expected, dim=-1, dtype=torch.float32
                        )
                        values = logprobs.topk(top_k, dim=-1).values
                        assert torch.equal(output.input_top_logprobs_val, values)
                        # The fixture repeats weights across tokens, so ties can
                        # return different IDs for the same top-k scores.
                        ids = output.input_top_logprobs_idx
                        assert torch.equal(logprobs.gather(-1, ids), values)
                        sorted_ids = ids.sort(dim=-1).values
                        assert torch.all(sorted_ids[..., 1:] != sorted_ids[..., :-1])


@pytest.mark.skipif(
    torch.cuda.device_count() < NCCL_WORLD_SIZE, reason="requires two GPUs"
)
def test_dp_prompt_chunks_nccl(tmp_path):
    mp.spawn(_nccl_worker, args=((tmp_path / "rv").as_uri(),), nprocs=NCCL_WORLD_SIZE)


def test_replicated_dp_prompt_chunks_gloo(tmp_path):
    mp.spawn(_gloo_worker, args=((tmp_path / "rv").as_uri(),), nprocs=GLOO_WORLD_SIZE)
