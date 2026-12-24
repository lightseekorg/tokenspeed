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

"""K3 TP8 on two gfx1250 trays. Run one selector per torchrun invocation.

On both trays, from tokenspeed-kernel, with the same fresh rendezvous ID::

    torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d \\
        --rdzv-endpoint "$HEAD_ADDR" --rdzv-id "$RUN_ID" -m pytest -q -s -rs \\
        "test/amd/gfx1250/ops/test_iris_k3_fabric_gfx1250.py::$CASE"
"""

import os
from datetime import timedelta
from functools import partial

import pytest
import torch
import torch.distributed as dist
from iris_dist_utils import require_iris
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna5

_HIDDEN = 7168
_LATENT = 3584
_PAIR = _HIDDEN + _LATENT
_EPS = 1e-6
_ROWS = 8192
_TOPK = 2048
_QUERY_BYTES = 12 * 576


@pytest.fixture(scope="module")
def k3():
    yield from _prepared_k3(enable_lamport=True)


@pytest.fixture(scope="module")
def k3_push():
    yield from _prepared_k3(enable_lamport=False)


def _prepared_k3(*, enable_lamport):
    """Prepare all consumers together, in rank order, using the default heap."""
    if not is_cdna5() or int(os.environ.get("WORLD_SIZE", "1")) != 8:
        pytest.skip("requires torchrun on two four-GPU CDNA5 trays")
    if int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != 4:
        pytest.skip("requires four ranks per tray")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    require_iris()
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication.fabric import host_identity
    from tokenspeed_kernel.ops.communication.iris import (
        IRIS_ALL_REDUCE_MAX_BYTES,
        discover_iris_world,
    )

    timeout = timedelta(seconds=300)
    dist.init_process_group("gloo", timeout=timeout)
    try:
        reports = [None] * 8
        dist.all_gather_object(
            reports,
            (
                host_identity(),
                os.getenv("IRIS_ALLOCATOR"),
                enable_lamport,
            ),
        )
        hosts, allocators, modes = zip(*reports, strict=True)
        assert len(set(modes)) == 1, f"rank Lamport settings differ: {modes}"
        assert set(allocators) == {None}, "unset IRIS_ALLOCATOR on both trays"
        assert hosts[0] != hosts[4] and hosts == (hosts[0],) * 4 + (hosts[4],) * 4
        assert discover_iris_world(), "the trays must share one fabric domain"
        group = dist.new_group(backend="nccl", timeout=timeout)
        dist.barrier(group=group, device_ids=[device.index])
        state = prepare_k3_communication(
            group=group,
            rank_in_group=dist.get_rank(),
            staged_max_numel=IRIS_ALL_REDUCE_MAX_BYTES // torch.bfloat16.itemsize,
            producer_direct_max_numel=_ROWS * _PAIR,
            attnres_max_numel=16 * _HIDDEN,
            attnres_max_rows=16,
            enable_lamport=enable_lamport,
            sharded_max_rows=_ROWS,
            dtype=torch.bfloat16,
            device=device,
            all_reduce=None,
            pull_exchange_max_bytes=288 * (_TOPK * 4 + 2 * _QUERY_BYTES),
            word_max_rows=4096,
        )
        ctx = state.all_reduce.peers.ctx
        assert ctx.gpu_id == device.index
        assert type(ctx.heap.allocator).__name__ == "VMemChunkedAllocator"
        yield state
        torch.cuda.synchronize()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _exercise(rank, refresh, run, check, *kernels):
    """Refresh inputs in place and build independent references outside capture."""
    expected = refresh(0)
    check(run(), expected)
    torch.cuda.synchronize()
    dist.barrier()
    with assert_no_triton_compile(*kernels):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for step in range(1, 6):
            expected = refresh(step)
            torch.cuda.synchronize()
            dist.barrier()
            if rank == (3 * step) % 8:
                torch.cuda._sleep(200_000)
            if step == 3:
                check(run(), expected)
            else:
                graph.replay()
                check(captured, expected)


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_iris_attnres_across_hosts(k3):
    """Dispatch to the fused Lamport finish, with push as an eager oracle."""
    assert k3.attnres.lamport_max_rows == 32
    _check_attnres(k3, warm=(1, 8, 16, 32), sweep=(7, 9, 17, 31))


def test_iris_attnres_push_across_hosts(k3_push):
    """Replay public AttnRes dispatch with only the push inbox prepared."""
    assert k3_push.attnres.lamport_max_rows == 0
    assert k3_push.attnres.lamport_epochs is None
    _check_attnres(k3_push, warm=(1, 8, 16), sweep=(7, 9, 15))


def _check_attnres(k3, *, warm, sweep):
    from amd.gfx950.ops.test_iris_communication import (
        _check_all_reduce_residual_attnres,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres import (
        iris_k3attn_lamport_twoshot,
        iris_k3attn_push_oneshot,
    )

    rank, device = k3.all_reduce.rank_in_group, k3.all_reduce.device
    attnres = k3.attnres
    assert attnres.max_rows == 16
    generations = attnres.epochs.clone()
    stages = attnres.lamport_epochs
    if stages is not None:
        stages = stages.clone()
    _check_all_reduce_residual_attnres(k3, rank, device, token_counts=warm)
    with assert_no_triton_compile(
        iris_k3attn_lamport_twoshot, iris_k3attn_push_oneshot
    ):
        _check_all_reduce_residual_attnres(k3, rank, device, token_counts=sweep)

    # The helper calls push directly four times within inbox capacity.
    # Only public dispatch gets the four eager calls and three replays.
    for count in (*warm, *sweep):
        if count <= attnres.max_rows:
            generations[:count] += 4
        if stages is None:
            generations[:count] += 7
        else:
            stages[:count] += 7
    _exact(attnres.epochs, generations)
    if stages is not None:
        _exact(attnres.lamport_epochs, stages % 3)

    unsupported = max(attnres.max_rows, attnres.lamport_max_rows) + 1
    rows = torch.zeros((unsupported, _HIDDEN), dtype=torch.bfloat16, device=device)
    m = torch.empty(unsupported, device=device)
    assert not k3.attnres_supported(
        rows,
        rows.clone(),
        rows[0].clone(),
        rows[1].clone(),
        (m, m.clone(), rows.float()),
    )


def test_iris_moe_tail_across_hosts(k3):
    """The plain row tail borrows its own producer even past the generic cap."""
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        iris_k3moe_pull_scatter,
        iris_k3moe_push_gather,
    )
    from tokenspeed_kernel.ops.gemm import kimi3_latent_projection
    from tokenspeed_kernel.ops.layernorm.triton import rmsnorm
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    state = k3.all_reduce
    rank, device = state.rank_in_group, state.device
    gen = torch.Generator(device=device).manual_seed(88)
    weight = (
        torch.randn((_HIDDEN, _LATENT), device=device, generator=gen) / 60
    ).bfloat16()
    norm = (torch.rand(_LATENT, device=device, generator=gen) + 0.5).bfloat16()
    prefix = torch.empty((_ROWS + 8, _HIDDEN), device=device, dtype=torch.bfloat16)

    def acquire(rows, residual, eps):
        return k3.acquire_sharded_moe_outputs(
            ((rows, _LATENT), (rows, _HIDDEN)),
            residual,
            weight,
            norm_weight=norm,
            eps=eps,
        )

    assert acquire(129, prefix[:129], _EPS) is None
    assert acquire(8200, prefix, _EPS) is None
    assert acquire(136, prefix[:136], float("nan")) is None
    assert acquire(136, k3.sharded.output[1:137], _EPS) is None
    assert acquire(136, prefix[:272:2], _EPS) is None

    def refresh(residual, sources, step):
        gen.manual_seed(123 + step)
        residual.normal_(generator=gen)
        gen.manual_seed(800 * step + rank)
        reduced = []
        for partial in sources:
            # Dyadic inputs make the FP32 RCCL sum exact under any tree.
            partial.random_(0, 17, generator=gen).sub_(8).div_(64)
            total = partial.float()
            dist.all_reduce(total, group=state.group)
            reduced.append(total.bfloat16())
        routed, shared = reduced
        # Match the projection's row count so the GEMM uses the same rounding.
        local = routed.chunk(8)[rank]
        projected = torch.empty_like(shared)
        shard = torch.empty_like(shared.chunk(8)[rank])
        kimi3_latent_projection(
            rmsnorm(local, norm, _EPS), weight, out=shard, solution="auto"
        )
        dist.all_gather_into_tensor(projected, shard, group=state.group)
        return (residual.float() + projected.float() + shared.float()).bfloat16()

    def run(residual, inputs, sources):
        for dest, source in zip(inputs, sources, strict=True):
            dest.copy_(source)
        result = k3.moe_tail(
            *inputs,
            residual,
            weight,
            prefix_is_sharded=False,
            norm_weight=norm,
            eps=_EPS,
            shared_reduced=None,
        )
        assert result is not None and result.data_ptr() == k3.sharded.output.data_ptr()
        return result.clone()

    kernels = (iris_k3moe_pull_scatter, iris_k3moe_push_gather)

    def check_rows(rows):
        residual = prefix[:rows]
        inputs = acquire(rows, residual, _EPS)
        assert inputs is not None and state.owns_outputs(inputs)
        sources = tuple(torch.empty_like(t) for t in inputs)
        if rows in (40, 264, 1032):
            _exercise(
                rank,
                partial(refresh, residual, sources),
                partial(run, residual, inputs, sources),
                _exact,
            )
        else:
            expected = refresh(residual, sources, rows)
            _exact(run(residual, inputs, sources), expected)

    def warm():
        with kernel_warmup(enabled=True):
            check_rows(_ROWS)

    # The first eager request after a full-budget startup can be any bucket.
    assert_warmup_covers(
        kernels, warm, check_rows, (512, 40, 128, 136, 256, 264, 1024, 1032, _ROWS)
    )
    # A partial shard or an oversized extend never launches the tail.
    for skipped in (8191, 16384):
        assert_warmup_covers(
            kernels,
            partial(k3.warmup_skipped_collectives, skipped),
            check_rows,
            (512, 256, 1032),
        )


def test_iris_kvp_across_hosts(k3):
    """Compare KVP8 prefill rows and decode exchanges to RCCL in rank order."""
    from amd.gfx950.ops.test_iris_pull_exchange import (
        HEAD_DIM,
        _check_pull_grid,
        _records,
        _same_bits,
    )
    from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
        combine_dcp_attention_partials,
    )
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        iris_k3_pull_gather_topk_rows,
    )
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import (
        _iris_pull_combine_records,
        _iris_pull_exchange,
    )

    state, exchange = k3.all_reduce, k3.pull_exchange
    rank, device = state.rank_in_group, state.device
    gen = torch.Generator(device=device)
    assert exchange.input(exchange.max_bytes + 16) is None
    dtypes = dict(partial_dtype=torch.bfloat16, output_dtype=torch.bfloat16)

    def gathered(tensor):
        output = tensor.new_empty((8 * tensor.shape[0], *tensor.shape[1:]))
        dist.all_gather_into_tensor(output, tensor, group=state.group)
        return output

    def refresh(step):
        gen.manual_seed(8 * step + rank)
        slots.random_(-1, 0xFFFF, generator=gen)
        slots[:, -1] = -1
        lengths.random_(0, _TOPK + 1, generator=gen)
        for data in packets:
            data.random_(0, 256, generator=gen)
        records.copy_(_records(tokens, rank, device, step))
        received = torch.empty_like(records)
        dist.all_to_all_single(received.flatten(), records.flatten(), group=state.group)
        combined = combine_dcp_attention_partials(
            received, head_dim=HEAD_DIM, sink=None, **dtypes
        )
        return (
            gathered(slots).short(),
            gathered(lengths),
            *map(gathered, packets),
            received,
            combined,
        )

    def run():
        selection = k3.gather_prefill_topk(slots, lengths)
        assert selection is not None
        results = list(selection)
        for data in packets:
            send = exchange.input(data.nbytes)
            send.copy_(data)
            out = data.new_empty(8 * data.numel())
            assert exchange.can_all_gather(out, send)
            exchange.all_gather(out, send)
            results.append(out)
        send = exchange.input(records.nbytes).view(torch.int32).view_as(records)
        send.copy_(records)
        received = torch.empty_like(records)
        assert exchange.can_all_to_all(received, send)
        exchange.all_to_all(received, send)
        assert exchange.can_combine_records(send, head_dim=HEAD_DIM, **dtypes)
        return (*results, received, exchange.combine_records(send, head_dim=HEAD_DIM))

    def check(actual, expected):
        _exact(actual[:-1], expected[:-1])
        assert _same_bits(actual[-1], expected[-1])

    # The dummy extend skips decode. Check the last pack beyond a Wave32
    # tile as well as both changes of the pull grid.
    assert_warmup_covers(
        [_iris_pull_exchange],
        lambda: k3.warmup_skipped_collectives(_ROWS),
        lambda words: _check_pull_grid(exchange, words),
        (132, 16384, 16388, 65536, 65540),
    )

    # Score words with the FP8 query rider, then standalone BF16 query heads.
    for local_rows, tokens in ((8, 1), (96, 17), (1024, 64)):
        slots = torch.empty((local_rows, _TOPK), dtype=torch.int32, device=device)
        lengths = torch.empty(local_rows, dtype=torch.int32, device=device)
        packets = [
            torch.empty(tokens * width, dtype=torch.uint8, device=device)
            for width in (_TOPK * 4 + _QUERY_BYTES, 2 * _QUERY_BYTES)
        ]
        records = _records(tokens, rank, device, 0)
        assert not exchange.can_combine_records(records, head_dim=HEAD_DIM, **dtypes)
        _exercise(
            rank,
            refresh,
            run,
            check,
            iris_k3_pull_gather_topk_rows,
            _iris_pull_exchange,
            _iris_pull_combine_records,
        )
    assert k3.gather_prefill_topk(slots[:12], lengths[:12]) is None


def test_iris_word_max_across_hosts(k3):
    """Packed signed words, including ties and marker patterns, in both modes."""
    from amd.gfx950.ops.test_iris_word_max import _group_words
    from tokenspeed_kernel.ops.communication._iris import word_max
    from tokenspeed_kernel.ops.communication.iris import iris_lamport_word_max

    state = k3.word_max
    rank, device = state.peers.rank, state.peers.device
    words = [
        torch.empty(rows, dtype=torch.int64, device=device)
        for rows in (1, 127, 128, 129, 4096)
    ]

    def refresh(step):
        expected = []
        for local in words:
            all_words = _group_words(local.numel(), 8, step)
            local.copy_(all_words[rank])
            expected.append(all_words.amax(0).to(device))
        return expected

    def run():
        return [
            iris_lamport_word_max(state, local, out=local if i % 2 else None)
            for i, local in enumerate(words)
        ]

    _exercise(rank, refresh, run, _exact, word_max.iris_lamport_word_max)
    assert torch.all(state.mailbox.view(torch.int32) == -(1 << 31))
