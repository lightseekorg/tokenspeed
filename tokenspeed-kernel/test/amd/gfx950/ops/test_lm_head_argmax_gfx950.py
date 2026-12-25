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

"""The fused vocabulary-parallel LM head argmax (``ops.sampling.lm_head_argmax``)
against the regular path: the head GEMM (the decode GEMV, whose tiles the
fused kernel runs at its own tile heights, the row GEMV and hipBLASLt, all
within their summation order), the local argmax,
``vocab_parallel_argmax_keys``, the group's word MAX and
``argmax_key_index``. One rank and four ranks, ties to the lowest id across
shards, NaN logits, the workspace left as found, and no compile on a
repeated call."""

from __future__ import annotations

import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.communication._iris import (  # noqa: E402
    IrisGroup,
    get_or_create_context,
)
from tokenspeed_kernel.ops.communication._iris.word_max import (  # noqa: E402
    LamportWordMax,
)
from tokenspeed_kernel.ops.sampling.lm_head_argmax import (  # noqa: E402
    lm_head_argmax,
    prepare_lm_head_argmax,
)
from tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax import (  # noqa: E402
    argmax_key_index,
    vocab_parallel_argmax_keys,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.decode_gemv import (  # noqa: E402
    gluon_rowcta_bf16_gemv_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.gemv import (  # noqa: E402
    launch_gluon_gemv_a16w16_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.sampling import (  # noqa: E402
    lm_head_argmax as amd_lm_head_argmax,
)

WORLD = 4
# GLM-5.3-Flash's LM head at TP4: 154880 / 4 rows of 4096.
N, K = 38720, 4096
ROWS = (1, 2, 4, 6, 8, 12, 16)


def _weights(seed, n=N, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(n, K, generator=g, device=device) / 16).bfloat16()


def _hidden(seed, m, device="cuda"):
    g = torch.Generator(device=device).manual_seed(1000 + seed)
    return torch.randn(m, K, generator=g, device=device).bfloat16()


def _plant(w, x, rows_ids):
    """Make weight row ``i`` the clear winner of hidden row ``r`` for each
    ``(r, i)``: its logit is half the row's norm (about 32), far above every
    random logit (at most about 20), so every head computes the same argmax."""
    for r, i in rows_ids:
        w[i] = (x[r].float() / x[r].float().norm() * 0.5).bfloat16()


def _regular_logits(x, w):
    """The regular head GEMM: the row GEMV at one row, else hipBLASLt."""
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=x.device)
    if x.shape[0] == 1:
        return gluon_rowcta_bf16_gemv_gfx950(x, w, out)
    return torch.mm(x, w.T, out=out)


def _assert_close(got, want, what):
    """Within two BF16 steps of the larger magnitude: the FP32 summation
    order of 4096 products, then the rounding."""
    diff = (got.float() - want.float()).abs()
    mag = torch.maximum(got.float().abs(), want.float().abs())
    bad = diff > 2 * mag * 2.0**-7 + 2.0**-9
    assert not bad.any(), f"{what}: {int(bad.sum())} of {got.numel()} off"


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


def test_lm_head_argmax_workspace_is_its_only_persistent_memory():
    """The runtime prepares the op inside the memory saver's
    ``runtime_states`` region (``torch_memory_saver`` has no ROCm build, so a
    private pool stands in for it). Launches, eager or replayed from a graph,
    add nothing to ordinary allocator segments and leave the workspace at its
    address with its prepared contents, so a release and resume of that
    region restores a working op."""
    device = torch.device("cuda")
    region, inputs = torch.cuda.MemPool(), torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(region):
        op = prepare_lm_head_argmax(
            max_rows=16, vocab_rows=N, hidden=K, world=1, word_max=None, device=device
        )
    with torch.cuda.use_mem_pool(inputs):
        w = _weights(3)
        x = _hidden(3, 6)
        _plant(w, x, [(r, 500 + 97 * r) for r in range(6)])
        ids = torch.empty(6, dtype=torch.int64, device=device)
        graph = torch.cuda.CUDAGraph()
    expected = torch.tensor([500 + 97 * r for r in range(6)], device=device)
    pointer, prepared = op.workspace.data_ptr(), op.workspace.cpu()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
        with torch.cuda.graph(graph, stream=stream):
            lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = _ordinary_bytes()
    for _ in range(3):
        ids.zero_()
        lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
        assert torch.equal(ids, expected)
        ids.zero_()
        graph.replay()
        assert torch.equal(ids, expected)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert _ordinary_bytes() == before
        assert op.workspace.data_ptr() == pointer
        assert torch.equal(op.workspace.cpu(), prepared)


@pytest.mark.parametrize("rows", ROWS)
def test_lm_head_argmax_one_rank(rows):
    device = torch.device("cuda")
    w = _weights(0)
    x = _hidden(rows, rows)
    op = prepare_lm_head_argmax(
        max_rows=16, vocab_rows=N, hidden=K, world=1, word_max=None, device=device
    )
    ws0 = op.workspace.clone()
    ids = torch.empty(rows, dtype=torch.int64, device=device)
    logits = torch.empty(rows, N, dtype=torch.bfloat16, device=device)
    lm_head_argmax(op, x, w, vocab_offset=0, out=ids, logits=logits)
    torch.cuda.synchronize()
    # The decode GEMV's tiles at the launch's tile heights: its sums up to
    # the order the tiles split K in.
    gemv = torch.empty_like(logits)
    launch_gluon_gemv_a16w16_gfx950(x, w, gemv)
    _assert_close(logits, gemv, "the logits against the decode GEMV")
    _assert_close(logits, _regular_logits(x, w), "the logits")
    assert torch.equal(ids, logits.float().argmax(dim=1)), "the ids"
    assert torch.equal(op.workspace, ws0), "the workspace was left changed"
    # A call with new hidden values compiles nothing.
    x2 = _hidden(100 + rows, rows)
    with assert_no_triton_compile(amd_lm_head_argmax.gluon_lm_head_argmax_gfx950):
        lm_head_argmax(op, x2, w, vocab_offset=0, out=ids, logits=logits)
    torch.cuda.synchronize()
    assert torch.equal(ids, logits.float().argmax(dim=1)), "the ids of new rows"
    # Without the logits' store, the same ids.
    lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
    gemv = torch.empty_like(logits)
    launch_gluon_gemv_a16w16_gfx950(x, w, gemv)
    torch.cuda.synchronize()
    assert torch.equal(ids, gemv.float().argmax(dim=1)), "the ids without logits"
    # Clear winners: the regular head and argmax pick the same ids.
    _plant(w, x, [(r, 1000 + 37 * r) for r in range(rows)])
    lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
    torch.cuda.synchronize()
    want = _regular_logits(x, w).float().argmax(dim=1)
    assert torch.equal(ids, want), f"{ids} != regular {want}"


@pytest.mark.parametrize("n", (40, 1000))
@pytest.mark.parametrize("rows", (1, 6))
def test_lm_head_argmax_narrow_shard(n, rows):
    """Fewer programs than the workspace's buckets (40 vocabulary rows), and
    buckets of unequal program counts (1000): every launch finds its last
    program and leaves the workspace as found."""
    device = torch.device("cuda")
    w = _weights(3, n=n)
    op = prepare_lm_head_argmax(
        max_rows=16, vocab_rows=n, hidden=K, world=1, word_max=None, device=device
    )
    ws0 = op.workspace.clone()
    ids = torch.empty(rows, dtype=torch.int64, device=device)
    logits = torch.empty(rows, n, dtype=torch.bfloat16, device=device)
    for call in range(3):
        x = _hidden(200 + call, rows)
        lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
        launch_gluon_gemv_a16w16_gfx950(x, w, logits)
        torch.cuda.synchronize()
        assert torch.equal(ids, logits.float().argmax(dim=1)), f"call {call}: ids"
        assert torch.equal(op.workspace, ws0), "the workspace was left changed"


def test_lm_head_argmax_ties_and_nan():
    """Equal logits: the lowest id; NaN logits: never selected."""
    device = torch.device("cuda")
    w = _weights(1)
    x = _hidden(2, 3)
    # Rows 5 and 9 duplicate the row that wins (so three-way equal values),
    # and a NaN row sits before them.
    logits = torch.empty(3, N, dtype=torch.bfloat16, device=device)
    launch_gluon_gemv_a16w16_gfx950(x, w, logits)
    top = int(logits[0].float().argmax())
    w[5] = w[top]
    w[9] = w[top]
    w[3] = float("nan")
    op = prepare_lm_head_argmax(
        max_rows=16, vocab_rows=N, hidden=K, world=1, word_max=None, device=device
    )
    ids = torch.empty(3, dtype=torch.int64, device=device)
    lm_head_argmax(op, x, w, vocab_offset=0, out=ids)
    torch.cuda.synchronize()
    assert int(ids[0]) == min(5, top), f"tie: got {int(ids[0])}"
    assert all(int(i) != 3 for i in ids), "a NaN logit won"


def _worker(rank, port, rows):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=WORLD,
        timeout=timedelta(seconds=600),
    )
    try:
        device = torch.device(f"cuda:{rank}")
        ctx = get_or_create_context(heap_size=1 << 28)
        group = IrisGroup(ctx, dist.group.WORLD, rank, device)
        word_max = LamportWordMax(group, 64)
        group.finish_prepare()
        op = prepare_lm_head_argmax(
            max_rows=16,
            vocab_rows=N,
            hidden=K,
            world=WORLD,
            word_max=word_max,
            device=device,
        )
        ws0 = op.workspace.clone()
        w = _weights(10 + rank, device=device)
        x = _hidden(rows, rows, device=device)
        # Row r's clear winner on rank r % WORLD (shard row 7 + r); row 0's
        # also on rank 1 at the same shard row: equal logits, the lower id.
        mine = [(r, 7 + r) for r in range(rows) if r % WORLD == rank]
        if rank == 1:
            mine.append((0, 7))
        _plant(w, x, mine)
        for call in range(3):
            ids = torch.empty(rows, dtype=torch.int64, device=device)
            logits = torch.empty(rows, N, dtype=torch.bfloat16, device=device)
            dist.barrier()
            lm_head_argmax(op, x, w, vocab_offset=rank * N, out=ids, logits=logits)
            # The regular path on the regular logits.
            keys = torch.empty(rows, dtype=torch.int64, device=device)
            vocab_parallel_argmax_keys(
                _regular_logits(x, w), vocab_offset=rank * N, out=keys
            )
            word_max.run(keys, out=keys)
            want = argmax_key_index(keys, out=torch.empty_like(keys))
            torch.cuda.synchronize()
            gathered = [torch.empty_like(logits.cpu()) for _ in range(WORLD)]
            dist.all_gather(gathered, logits.cpu())
            full = torch.cat(gathered, dim=1)
            assert torch.equal(
                ids.cpu(), full.float().argmax(dim=1)
            ), f"call {call}: the ids are not the argmax of the gathered logits"
            assert torch.equal(ids, want), f"call {call}: {ids} != regular {want}"
            expect = torch.tensor(
                [(r % WORLD) * N + 7 + r for r in range(rows)], device=device
            )
            assert torch.equal(ids, expect), f"call {call}: {ids} != planted {expect}"
            assert torch.equal(op.workspace, ws0), "the workspace was left changed"
    except Exception as error:
        print(f"rank {rank}: {error!r}", flush=True)
        raise
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("rows", (1, 2, 6, 12))
def test_lm_head_argmax_four_ranks(rows):
    if torch.cuda.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    mp.spawn(_worker, args=(_free_port(), rows), nprocs=WORLD, join=True)
