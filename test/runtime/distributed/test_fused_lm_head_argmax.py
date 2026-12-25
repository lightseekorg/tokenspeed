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

"""The logits processor's fused LM head argmax (``request_fused_head_argmax``)
over a real four-rank group (CDNA4).

GLM-5.3-Flash's head at TP4 (a [38720, 4096] BF16 shard a rank), prepared as
the server prepares it: the group's Iris word MAX first, then
``prepare_communication``. Against a processor that keeps the regular path
(the head GEMM, the local argmax and the group's word MAX), the fused one
returns the same greedy tokens -- the argmax of its own logits, gathered
over the group -- and this rank's logits within the GEMM's summation order;
runs the fused kernel and no collective library; keeps the regular path
past its rows (16, or fewer where the server's word MAX takes fewer: a
max_num_seqs of 2 with 6 verify tokens prepares 12); and replays under a
CUDA graph.
"""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, suite="runtime-4gpu", exclusive_group="process-groups")

WORLD = 4
# GLM-5.3-Flash: 154880 tokens, hidden 4096.
VOCAB, HIDDEN = 154880, 4096
SHARD = VOCAB // WORLD
FUSED_ROWS = (1, 2, 6, 12, 16)


def _hidden(rows, seed):
    """The same rows on every rank."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, HIDDEN, generator=generator).bfloat16()


def _plant(weight, hidden, rank):
    """Row ``r``'s clear winner on rank ``r % WORLD`` at shard row 100 + r:
    half the row's norm (about 32), far above the random logits (at most
    about 20). Returns the planted token ids."""
    for r in range(hidden.shape[0]):
        if r % WORLD == rank:
            x = hidden[r].float()
            weight[100 + r] = (x / x.norm() * 0.5).bfloat16()
    return torch.tensor(
        [(r % WORLD) * SHARD + 100 + r for r in range(hidden.shape[0])],
        device=weight.device,
    )


def _assert_close(got, want, what):
    """Within two BF16 steps of the larger magnitude: the FP32 summation
    order of 4096 products, then the rounding."""
    diff = (got.float() - want.float()).abs()
    mag = torch.maximum(got.float().abs(), want.float().abs())
    bad = diff > 2 * mag * 2.0**-7 + 2.0**-9
    assert not bad.any(), f"{what}: {int(bad.sum())} of {got.numel()} off"


def _kernel_names(fn):
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return {
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }


def _worker(rank, rendezvous, word_max_rows):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.comm_ops import (
        prepare_all_reduce_runtime,
        prepare_word_max,
    )
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
    )
    from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD,
        device_id=device,
        timeout=timedelta(seconds=300),
    )
    graph = None
    try:
        group = tuple(range(WORLD))
        coordination = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        process_group_manager.register_process_group("nccl", group, dist.group.WORLD)
        process_group_manager.register_process_group("gloo", group, coordination)
        backend = AutoBackend()
        backend.configure(use_pynccl=False)
        set_global_backend(backend)
        # The server's order: the group's word MAX before the model's heads.
        assert prepare_all_reduce_runtime([group], torch.bfloat16, backend=None)
        assert prepare_word_max(group, word_max_rows, backend=None)
        max_rows = min(16, word_max_rows)

        head = (
            ParallelLMHead(
                VOCAB,
                HIDDEN,
                params_dtype=torch.bfloat16,
                tp_rank=rank,
                tp_size=WORLD,
                tp_group=group,
            )
            .to(device)
            .requires_grad_(False)
        )
        assert head.weight.shape == (SHARD, HIDDEN)
        generator = torch.Generator(device=device).manual_seed(10 + rank)
        head.weight.copy_(
            torch.randn(SHARD, HIDDEN, generator=generator, device=device) / 16
        )

        def processor(fused):
            proc = LogitsProcessor(
                PretrainedConfig(vocab_size=VOCAB),
                do_argmax=True,
                tp_rank=rank,
                tp_size=WORLD,
                tp_group=group,
                dp_lm_head_tp=False,
                attn_tp_size=WORLD,
            )
            if fused:
                proc.request_fused_head_argmax()
            proc.prepare_communication(head)
            return proc

        fused, regular = processor(True), processor(False)
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE, query_shard=None)

        for rows in (rows for rows in FUSED_ROWS if rows <= max_rows):
            hidden = _hidden(rows, rows).to(device)
            out = fused(None, hidden, head, metadata)
            # The argmax of the fused logits, gathered over the group.
            gathered = [torch.empty_like(out.next_token_logits) for _ in group]
            dist.all_gather(gathered, out.next_token_logits)
            full = torch.cat(gathered, dim=1)
            assert torch.equal(
                out.next_token_ids, full.float().argmax(dim=1)
            ), f"rows={rows}: not the argmax of the gathered logits"
            want = regular(None, hidden, head, metadata)
            _assert_close(
                out.next_token_logits, want.next_token_logits, f"rows={rows} logits"
            )
            # Clear winners: the regular path picks the same tokens.
            saved = head.weight[100 : 100 + rows].clone()
            planted = _plant(head.weight, hidden, rank)
            got = fused(None, hidden, head, metadata).next_token_ids
            want = regular(None, hidden, head, metadata).next_token_ids
            assert torch.equal(want, planted), f"rows={rows}: regular {want}"
            assert torch.equal(got, planted), f"rows={rows}: fused {got}"
            head.weight[100 : 100 + rows] = saved
            kernels = _kernel_names(lambda: fused(None, hidden, head, metadata))
            assert any("gluon_lm_head_argmax_gfx950" in k for k in kernels), kernels
            assert not any("ccl" in k.lower() for k in kernels), sorted(kernels)

        # Past the kernel's rows the processor keeps the regular path.
        hidden = _hidden(max_rows + 1, 99).to(device)
        planted = _plant(head.weight, hidden, rank)
        kernels = _kernel_names(lambda: fused(None, hidden, head, metadata))
        assert not any("gluon_lm_head_argmax" in k for k in kernels), sorted(kernels)
        got = fused(None, hidden, head, metadata).next_token_ids
        assert torch.equal(got, planted), f"rows={max_rows + 1}: {got}"

        # Graph replay with new rows in the captured input.
        rows = 6
        hidden = _hidden(rows, 7).to(device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fused(None, hidden, head, metadata)
        torch.cuda.current_stream().wait_stream(stream)
        dist.barrier(group=coordination)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = fused(None, hidden, head, metadata)
        for seed in (8, 9, 10):
            hidden.copy_(_hidden(rows, seed))
            planted = _plant(head.weight, hidden, rank)
            dist.barrier(group=coordination)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured.next_token_ids, planted), f"replay {seed}"
        dist.barrier(group=coordination)
    finally:
        if graph is not None:
            graph.reset()
        dist.destroy_process_group()


@pytest.mark.parametrize("word_max_rows", [64, 12])
def test_fused_lm_head_argmax_matches_the_regular_path(tmp_path, word_max_rows):
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires {WORLD} GPUs")
    if not current_platform().is_cdna4:
        pytest.skip("the fused LM head argmax runs on CDNA4")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'rendezvous'}", word_max_rows),
        nprocs=WORLD,
        join=True,
    )
