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
from functools import partial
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


def _gloo_worker(rank: int, rendezvous: str, check):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=GLOO_WORLD_SIZE,
        timeout=timedelta(seconds=90),
    )
    try:
        check(rank)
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
    process_group_manager.init_process_group(group, backend="gloo", name="lm_head_rows")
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
                # Under torch's order every odd row also names two token ids,
                # its own target first: only its owner holds them.
                id_rows = ids = None
                if top_k and count > 1:
                    id_rows = torch.arange(1, count, 2, device=device)
                    ids = torch.stack([targets[id_rows], id_rows + 7], dim=1).flatten()
                    id_rows = id_rows.repeat_interleave(2)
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
                        token_id_rows=id_rows,
                        token_ids=ids,
                        token_id_offsets=(
                            tuple(2 * (row // 2) for row in range(count + 1))
                            if ids is not None
                            else ()
                        ),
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
                if plan is None or ids is None:
                    assert output.input_token_ids_logprobs_val is None
                else:
                    logprobs = torch.log_softmax(expected, dim=-1, dtype=torch.float32)
                    assert torch.equal(
                        output.input_token_ids_logprobs_val, logprobs[id_rows, ids]
                    )
                    own = output.input_token_ids_logprobs_val[::2]
                    assert torch.equal(own, output.input_token_logprobs[1::2])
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
    check = partial(_check_prompt_chunks, device=torch.device("cpu"), attn_tp_size=2)
    mp.spawn(
        _gloo_worker, args=((tmp_path / "rv").as_uri(), check), nprocs=GLOO_WORLD_SIZE
    )


def _check_attention_tp_head(rank: int):
    """Attention DP 2 x attention TP 2 with the head sharded over each
    attention TP group: every row is read over the whole vocabulary."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.context import InputLogprobRows
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import LogitsMetadata
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
    from tokenspeed.runtime.models.beam import BeamLogitsProcessor
    from tokenspeed.runtime.sampling.utils import (
        gather_token_logprobs,
        top_token_logprobs,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict.update(force_deterministic_rsag=True, logprob_order="torch")
    mapping = Mapping(
        rank=rank, world_size=GLOO_WORLD_SIZE, attn_tp_size=2, attn_dp_size=2
    )
    tp = mapping.attn
    # Every rank creates both attention TP groups, in the same order.
    groups = {
        ranks: dist.new_group(list(ranks), timeout=timedelta(seconds=90))
        for ranks in ((0, 1), (2, 3))
    }
    process_group_manager.register_process_group(
        "nccl", tp.tp_group, groups[tp.tp_group]
    )
    set_global_backend(NcclBackend())
    vocab, hidden_size = 64, 8
    # Dyadic products: the shards' logits are the dense head's bit for bit.
    # No two token ids share weights and no row ties in its top scores, so
    # the top-k ids are exact too.
    weight = (
        torch.arange(vocab * hidden_size).reshape(vocab, hidden_size) % 65 - 32
    ).float() / 16
    head = ParallelLMHead(
        vocab,
        hidden_size,
        params_dtype=torch.float32,
        padding_size=1,
        tp_rank=tp.tp_rank,
        tp_size=tp.tp_size,
        tp_group=tp.tp_group,
    ).requires_grad_(False)
    with torch.no_grad():
        head.weight.copy_(weight.chunk(tp.tp_size)[tp.tp_rank])
    # Built the way a model with such a head builds its processor.
    processor = BeamLogitsProcessor(
        PretrainedConfig(vocab_size=vocab, final_logit_softcapping=None), mapping
    )
    processor.prepare_communication(head)
    # The DP groups hold different rows, the peers of a group the same; in
    # the second round the second group is idle.
    for counts in ((5, 6), (4, 0)):
        count = counts[tp.dp_rank]
        hidden = (
            torch.arange(count * hidden_size).reshape(count, hidden_size) % 13
            - 6
            + tp.dp_rank
        ).float() / 8
        if not count:
            idle = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)
            logits = processor(None, hidden, head, idle).next_token_logits
            assert logits.shape == (0, vocab)
            continue
        # Targets in both shards; row 1 targets the last token id.
        targets = (torch.arange(count) * 13 + tp.dp_rank) % vocab
        targets[1] = vocab - 1
        # Row 1 also names the last token id, row 3 every token id.
        id_rows = torch.tensor([1] + [3] * vocab)
        ids = torch.tensor([vocab - 1, *range(vocab)])
        plan = InputLogprobRows(
            rows=torch.arange(count),
            targets=targets,
            slots=torch.zeros(count, dtype=torch.int64),
            num_input_rows=count,
            chunk_tokens=2,
            rows_per_rank=None,
            gathered_to_rows=None,
            top_k=3,
            token_id_rows=id_rows,
            token_ids=ids,
            token_id_offsets=tuple(
                int((id_rows < row).sum()) for row in range(count + 1)
            ),
        )
        metadata = LogitsMetadata(
            forward_mode=ForwardMode.EXTEND,
            query_shard=None,
            input_logprob_rows=plan,
            gather_ids=torch.tensor([count - 1]),
        )
        output = processor(None, hidden, head, metadata)
        expected = hidden @ weight.T
        assert torch.equal(output.next_token_logits, expected[-1:])
        assert torch.equal(
            output.input_token_logprobs,
            gather_token_logprobs(expected, targets, logprob_order="torch"),
        )
        values, top_ids = top_token_logprobs(expected, plan.top_k)
        assert torch.equal(output.input_top_logprobs_val, values)
        assert torch.equal(output.input_top_logprobs_idx, top_ids)
        logprobs = torch.log_softmax(expected, dim=-1, dtype=torch.float32)
        assert torch.equal(output.input_token_ids_logprobs_val, logprobs[id_rows, ids])


def test_attention_tp_head_prompt_chunks_gloo(tmp_path):
    mp.spawn(
        _gloo_worker,
        args=((tmp_path / "rv").as_uri(), _check_attention_tp_head),
        nprocs=GLOO_WORLD_SIZE,
    )
