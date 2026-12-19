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

"""Candidate selection with a sharded target head.

Four ranks run attention DP 2 x attention TP 2. The ranks of an attention TP
group hold the same rows, so a head sharded within that group needs neither a
row exchange nor a replica. A head spanning DP replicas still needs a copy.
"""

import sys
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=120, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD_SIZE = 4
ATTN_TP_SIZE = 2
VOCAB, HIDDEN, WIDTH, MAX_BS, TOP_K = 64, 8, 4, 4, 4
# Requests of the two DP replicas; the second replica is idle in the last round.
DP_ROWS = ((2, 1), (3, 0))


def _worker(rank: int, rendezvous: str, backend: str, check):
    if backend == "nccl":
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device("cuda", rank)
    else:
        torch.set_num_threads(1)
        device = torch.device("cpu")
    dist.init_process_group(
        backend,
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD_SIZE,
        device_id=device if backend == "nccl" else None,
        timeout=timedelta(seconds=90),
    )
    try:
        _register_groups(rank)
        check(rank, device)
    finally:
        dist.destroy_process_group()


def _register_groups(rank: int) -> None:
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    global_server_args_dict["force_deterministic_rsag"] = True
    # Every rank creates both attention TP groups, in the same order.
    groups = {
        ranks: dist.new_group(list(ranks), timeout=timedelta(seconds=90))
        for ranks in ((0, 1), (2, 3))
    }
    groups[tuple(range(WORLD_SIZE))] = dist.group.WORLD
    # NcclBackend looks up this key for torch.distributed collectives.
    # The registered process group selects Gloo for CPU tensors.
    for ranks, group in groups.items():
        if rank in ranks:
            process_group_manager.register_process_group("nccl", ranks, group)
    set_global_backend(NcclBackend())


def _target_head(rank: int, device: torch.device, lm_head_tp_size: int):
    """The target's head shard and processor, built as a model builds them."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    mapping = Mapping(
        rank=rank,
        world_size=WORLD_SIZE,
        attn_tp_size=ATTN_TP_SIZE,
        attn_dp_size=WORLD_SIZE // ATTN_TP_SIZE,
        lm_head_tp_size=lm_head_tp_size,
    )
    shard = mapping.lm_head
    # Dyadic products: the shards' logits are the dense head's bit for bit,
    # and no row of the rounds below ties among its best scores.
    weight = (
        torch.arange(VOCAB * HIDDEN, device=device).reshape(VOCAB, HIDDEN) % 65 - 32
    ).float() / 16
    head = (
        ParallelLMHead(
            VOCAB,
            HIDDEN,
            params_dtype=torch.float32,
            padding_size=1,
            tp_rank=shard.tp_rank,
            tp_size=shard.tp_size,
            tp_group=shard.tp_group,
        )
        .to(device)
        .requires_grad_(False)
    )
    with torch.no_grad():
        head.weight.copy_(weight.chunk(shard.tp_size)[shard.tp_rank])
    processor = LogitsProcessor(
        PretrainedConfig(vocab_size=VOCAB),
        skip_all_gather=mapping.attn.has_dp,
        tp_rank=shard.tp_rank,
        tp_size=shard.tp_size,
        tp_group=shard.tp_group,
        attn_tp_size=mapping.attn.tp_size,
        dp_lm_head_tp=mapping.attn.has_dp and shard.has_tp,
    )
    return mapping, weight, head, processor


def _block_hidden(rows: int, dp_rank: int, device: torch.device) -> torch.Tensor:
    """A DP replica's block rows: the same on both ranks of its TP group."""
    return (
        torch.arange(rows * WIDTH * HIDDEN, device=device).reshape(rows, WIDTH, HIDDEN)
        % 29
        - 14
        + dp_rank
    ).float() / 8


def _selector(mapping, head, processor):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2

    # The draft network and the target's layers are unnecessary for the
    # candidates: the drafter is wired to the target's head alone.
    drafter = DFlash2.__new__(DFlash2)
    drafter.model = SimpleNamespace(
        config=PretrainedConfig(vocab_size=VOCAB),
        mapping=mapping.replicated_for_draft(),
        fp8_head=None,
        monokernel_state=None,
    )
    drafter.input_buffers = SimpleNamespace(max_bs=MAX_BS)
    drafter.spec_num_tokens = WIDTH
    drafter.selector_top_k = TOP_K
    drafter.output_multiplier = 0.5
    drafter.final_logit_softcapping = 0.0
    drafter.wire_target(
        SimpleNamespace(
            lm_head=head,
            logits_processor=processor,
            get_input_embeddings=lambda: torch.nn.Embedding(VOCAB, HIDDEN),
        )
    )
    return drafter


def _check_candidate_selector(rank: int, device: torch.device):
    for lm_head_tp_size in (ATTN_TP_SIZE, WORLD_SIZE):
        mapping, weight, head, processor = _target_head(rank, device, lm_head_tp_size)
        spans_dp = lm_head_tp_size > ATTN_TP_SIZE
        drafter = _selector(mapping, head, processor)
        processor.fuse_argmax()
        drafter.require_full_draft_logits()
        assert processor.do_argmax
        # Within its attention TP group the selector projects through the
        # target's shard. Across the DP replicas it keeps the whole head.
        assert (drafter.lm_head is head) == (not spans_dp)
        assert drafter.lm_head.weight.shape[0] == (VOCAB if spans_dp else VOCAB // 2)
        for dp_rows in DP_ROWS:
            rows = dp_rows[mapping.attn.dp_rank]
            if not rows:
                continue
            hidden = _block_hidden(rows, mapping.attn.dp_rank, device)[:, 1:]
            hidden = hidden.reshape(-1, HIDDEN)
            # The second pass follows a target weight update. A head that is
            # the target's shards has no copy to refresh.
            for update in (False,) if spans_dp else (False, True):
                if update:
                    head.weight.neg_()
                    weight = -weight
                candidate_ids, scores = drafter._compute_candidates(hidden)
                expected_scores, expected_ids = torch.topk(
                    0.5 * (hidden @ weight.T), TOP_K
                )
                order = candidate_ids.argsort(-1)
                expected_order = expected_ids.argsort(-1)
                assert torch.equal(
                    candidate_ids.gather(-1, order),
                    expected_ids.gather(-1, expected_order),
                )
                assert torch.equal(
                    scores.gather(-1, order),
                    expected_scores.gather(-1, expected_order),
                )
        dist.barrier()


def _run(tmp_path, backend: str, check) -> None:
    mp.spawn(
        _worker,
        args=((tmp_path / "rv").as_uri(), backend, check),
        nprocs=WORLD_SIZE,
    )


_BACKENDS = pytest.mark.parametrize(
    "backend",
    [
        "gloo",
        pytest.param(
            "nccl",
            marks=pytest.mark.skipif(
                torch.cuda.device_count() < WORLD_SIZE, reason="requires four GPUs"
            ),
        ),
    ],
)


@_BACKENDS
def test_candidate_selector_keeps_the_target_shards_within_an_attention_tp_group(
    tmp_path, backend
):
    _run(tmp_path, backend, _check_candidate_selector)


def _check_candidate_release(rank: int, device: torch.device):
    from test.runtime.test_torch_memory_saver_adapter import (
        _assert_sleep_cycle_zero_ordinary_bytes,
    )

    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict.update(
        force_deterministic_rsag=False, enable_memory_saver=True
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device=str(device))
    register_workspace_region(partial(saver.named_region, "workspace"))
    with saver.named_region("runtime_states"):
        mapping, _, head, processor = _target_head(rank, device, ATTN_TP_SIZE)
        drafter = _selector(mapping, head, processor)
        hidden = _block_hidden(2, mapping.attn.dp_rank, device)[:, 1:].reshape(
            -1, HIDDEN
        )

    # The first candidate projection lazily creates the multicast workspace.
    expected = tuple(t.cpu() for t in drafter._compute_candidates(hidden))
    state = drafter.candidate_logits_processor._all_gather_state
    assert state.comm_buff is not None
    snapshots = [(t, t.data_ptr(), t.cpu()) for t in (head.weight, hidden)]
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        result = drafter._compute_candidates(hidden)
    for _ in range(3):
        dist.barrier()
        _assert_sleep_cycle_zero_ordinary_bytes(saver, snapshots)
        dist.barrier()
        graph.replay()
        for actual, reference in zip(result, expected, strict=True):
            assert torch.equal(actual.cpu(), reference)
    graph.reset()
    register_workspace_region(None)


def test_candidate_gather_survives_repeated_release_and_resume(tmp_path):
    if torch.version.hip is not None or torch.cuda.device_count() < WORLD_SIZE:
        pytest.skip("requires four GPUs with CUDA memory saver hooks")
    with pytest.importorskip("torch_memory_saver").configure_subprocess():
        _run(tmp_path, "nccl", _check_candidate_release)
