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

"""The DCP value tail (``DcpValue``) keeps the bits of the unfused chain.

Its output equals the records all-to-all, ``combine_dcp_attention_partials``
and ``mla_value``, and its merge alone the first two (more rows than the
mailbox holds merged in rounds of it, in one launch), call after call and under
CUDA graph replay with new inputs; a peer that never calls traps the kernel at
the timeout, and every refusal is voted on. Projecting every source first
(``project_partials``) stays within 2^-7 of the output's maximum of the FP64
merge and projection, and within 2^-6 of merging first.
"""

import os
import socket
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from utils import assert_no_cute_compile

HEADS, LATENT, VALUE = 12, 512, 128
CAP = 128
BATCHES = (1, 8, 17, 64, 128)
# Prefill merges go through a decode-sized mailbox, with decode merges between them.
PREFILL_CAP = 512
PREFILL_BATCHES = (512, 513, 8, 1024, 2048, 1, 2014, 512, 8192, 16384, 24)
TIMEOUT_NS = 60 * 10**9
ARCHES = ((10, 0), (10, 3), (10, 7))


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _partials(batch, degree, rank, device, seed):
    """This rank's partials of every gathered head, in padded storage.

    BF16 rows carry negative zeros and NaNs; natural-log LSEs carry empty (-inf,
    and +inf as the combine also reads it) and NaN entries.
    """
    gen = torch.Generator(device=device).manual_seed(1000 * seed + rank)
    gathered = degree * HEADS
    rows = torch.randn((batch, gathered + 16, LATENT), device=device, generator=gen)
    rows = rows.to(torch.bfloat16)
    rows.view(-1)[5::97] = -0.0
    rows.view(-1)[11::4099] = float("nan")
    lse = torch.randn((batch, gathered + 4), device=device, generator=gen) * 4
    lse.view(-1)[::7] = -float("inf")
    lse.view(-1)[3::29] = float("inf")
    lse.view(-1)[13::211] = float("nan")
    # A row whose every rank is empty.
    lse[batch // 2, :gathered] = -float("inf")
    return rows[:, :gathered], lse[:, :gathered]


def _merged(rows, lse, degree):
    """The records all-to-all and combine: this rank's ``[batch, HEADS, 512]``."""
    from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
        combine_dcp_attention_partials,
        dispatch_dcp_attention_partials,
    )

    records = dispatch_dcp_attention_partials(rows, lse, degree=degree)
    received = torch.empty_like(records)
    dist.all_to_all_single(received.flatten(), records.flatten())
    return combine_dcp_attention_partials(
        received,
        head_dim=LATENT,
        partial_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        sink=None,
    )


def _reference(rows, lse, w_uv, gate, degree):
    from tokenspeed_kernel.ops.attention.mla.cute_dsl import cute_dsl_mla_project_value

    latent = _merged(rows, lse, degree)
    out = torch.empty(
        (rows.shape[0], HEADS * VALUE), dtype=torch.bfloat16, device=rows.device
    )
    cute_dsl_mla_project_value(latent, w_uv, gate, out)
    return out


def _same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _worker(rank, degree, port):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    try:
        from tokenspeed_kernel.ops.attention.mla.cute_dsl import create_dcp_value_tail
        from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

        gather_fabric_map()
        tail = create_dcp_value_tail(
            dist.new_group(backend="gloo"),
            device,
            heads=HEADS,
            rows=CAP,
            timeout_ns=TIMEOUT_NS,
            eligible=True,
        )
        assert tail is not None
        gen = torch.Generator(device=device).manual_seed(77 + rank)
        w_uv = torch.randn((HEADS, VALUE, LATENT), device=device, generator=gen)
        w_uv = (w_uv / 16).to(torch.bfloat16).transpose(1, 2)
        # SM107's tail refuses every projection and only merges.
        projects = torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
        failures = []
        # Back-to-back calls of changing sizes alternate the parities; merges
        # and projecting calls share them.
        for seed, batch in enumerate(BATCHES * 2):
            rows, lse = _partials(batch, degree, rank, device, seed)
            gate = None
            if seed % 2:
                gate = torch.randn((batch, HEADS * VALUE), device=device, generator=gen)
                gate = gate.to(torch.bfloat16)
            out = torch.full(
                (batch, HEADS * VALUE), 7, dtype=torch.bfloat16, device=device
            )
            assert tail.serves(rows, lse, w_uv, gate, out) == projects
            if projects:
                tail(rows, lse, w_uv, gate, out)
                torch.cuda.synchronize()
                if not _same_bits(out, _reference(rows, lse, w_uv, gate, degree)):
                    failures.append(("eager", batch, seed))
            assert tail.serves_merge(rows, lse)
            if not _same_bits(tail.merge(rows, lse), _merged(rows, lse, degree)):
                failures.append(("merge", batch, seed))
        # Serving batch sizes reuse the compiled merge and projection.
        with assert_no_cute_compile():
            for batch in (3, 40, CAP):
                rows, lse = _partials(batch, degree, rank, device, 30)
                tail.merge(rows, lse)
                out = torch.empty(
                    (batch, HEADS * VALUE), dtype=torch.bfloat16, device=device
                )
                if projects:
                    tail(rows, lse, w_uv, None, out)
        torch.cuda.synchronize()
        rows, lse = _partials(CAP + 1, degree, rank, device, 40)
        out = torch.empty((CAP + 1, HEADS * VALUE), dtype=torch.bfloat16, device=device)
        assert not tail.serves(rows, lse, w_uv, None, out)
        assert not tail.serves_merge(rows[:CAP].float(), lse[:CAP])
        # More rows than the mailbox holds merge in rounds of it, in one launch.
        for seed, batch in ((41, CAP + 1), (42, 3 * CAP + 5)):
            rows, lse = _partials(batch, degree, rank, device, seed)
            assert tail.serves_merge(rows, lse)
            if not _same_bits(tail.merge(rows, lse), _merged(rows, lse, degree)):
                failures.append(("streamed merge", batch, seed))
        # Graph replays with new inputs.
        batch = 24
        rows, lse = _partials(batch, degree, rank, device, 50)
        gate = torch.randn((batch, HEADS * VALUE), device=device, generator=gen).to(
            torch.bfloat16
        )
        out = torch.empty((batch, HEADS * VALUE), dtype=torch.bfloat16, device=device)
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            if projects:
                tail(rows, lse, w_uv, gate, out)
            tail.merge(rows, lse)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(3):
                assert tail.serves(rows, lse, w_uv, gate, out) == projects
            if projects:
                tail(rows, lse, w_uv, gate, out)
            latent = tail.merge(rows, lse)
        for seed in (60, 61):
            fresh_rows, fresh_lse = _partials(batch, degree, rank, device, seed)
            rows.copy_(fresh_rows)
            lse.copy_(fresh_lse)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            if projects and not _same_bits(
                out, _reference(rows, lse, w_uv, gate, degree)
            ):
                failures.append(("graph", batch, seed))
            if not _same_bits(latent, _merged(rows, lse, degree)):
                failures.append(("graph merge", batch, seed))
        graph.reset()
        flag = torch.tensor([len(failures)], device=device)
        dist.all_reduce(flag)
        assert int(flag) == 0, f"rank {rank}: {failures}"
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("degree", [2, 4])
def test_dcp_value_is_the_combine_and_projection_bit_for_bit(degree):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    if torch.cuda.get_device_capability() not in ARCHES:
        pytest.skip("DcpValue needs SM100, SM103 or SM107")
    mp.spawn(_worker, args=(degree, _port()), nprocs=degree, join=True)


def _prefill_worker(rank, degree, port):
    """Merge past mailbox capacity with the same collective calls on every rank.

    Eager merges of many rounds between decode-sized ones match the records exchange bit for
    bit and advance the use count by one per mailbox of rows; other row counts reuse the
    compiled kernel; a captured graph of a multi-round and a decode-sized merge replays on
    fresh inputs. A strided tensor whose rows start past 2**31 elements checks that each
    round addresses its partials from a 64-bit base.
    """
    device = _init(rank, degree, port)
    try:
        from tokenspeed_kernel.ops.attention.mla.cute_dsl import create_dcp_value_tail

        group = dist.new_group(backend="gloo")
        common = dict(timeout_ns=TIMEOUT_NS, eligible=True)
        tail = create_dcp_value_tail(
            group, device, heads=HEADS, rows=PREFILL_CAP, **common
        )
        assert tail is not None
        ctrl = tail.mailbox.ctrl
        failures = []
        # One use per mailbox of rows; decode-sized calls follow and precede many rounds.
        for seed, batch in enumerate(PREFILL_BATCHES):
            rows, lse = _partials(batch, degree, rank, device, 100 + seed)
            uses = int(ctrl[0])
            merged = tail.merge(rows, lse)
            torch.cuda.synchronize()
            if int(ctrl[0]) != uses + -(-batch // PREFILL_CAP):
                failures.append(("uses", batch, seed))
            if not _same_bits(merged, _merged(rows, lse, degree)):
                failures.append(("merge", batch, seed))
            del rows, lse, merged
        # Every row count reuses the compiled merge.
        with assert_no_cute_compile():
            for batch in (3, 600, 4100):
                tail.merge(*_partials(batch, degree, rank, device, 130))
        torch.cuda.synchronize()
        # Graph replays of a merge of many rounds and a decode-sized one, new inputs.
        inputs = [_partials(batch, degree, rank, device, 140) for batch in (2014, 8)]
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for rows, lse in inputs:
                tail.merge(rows, lse)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            latents = [tail.merge(rows, lse) for rows, lse in inputs]
        for seed in (150, 151):
            for rows, lse in inputs:
                fresh_rows, fresh_lse = _partials(rows.shape[0], degree, rank, device, seed)  # fmt: skip
                rows.copy_(fresh_rows)
                lse.copy_(fresh_lse)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            for (rows, lse), latent in zip(inputs, latents):
                if not _same_bits(latent, _merged(rows, lse, degree)):
                    failures.append(("graph merge", rows.shape[0], seed))
        graph.reset()
        # Rounds start past 2**31 elements of a one-row mailbox's partials.
        far = create_dcp_value_tail(group, device, heads=HEADS, rows=1, **common)
        stride = 2**30 - 2**20
        gathered = degree * HEADS
        storage = torch.empty(
            3 * stride + gathered * LATENT, dtype=torch.bfloat16, device=device
        )
        rows = storage.as_strided((4, gathered, LATENT), (stride, LATENT, 1))
        compact, lse = _partials(4, degree, rank, device, 160)
        rows.copy_(compact)
        if not _same_bits(far.merge(rows, lse), _merged(compact, lse, degree)):
            failures.append(("rows past 2**31", 4, 160))
        del storage, rows
        flag = torch.tensor([len(failures)], device=device)
        dist.all_reduce(flag)
        assert int(flag) == 0, f"rank {rank}: {failures}"
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("degree", [2, 4])
def test_dcp_merge_of_prefill_rows_is_the_combine_bit_for_bit(degree):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    if torch.cuda.get_device_capability() not in ARCHES:
        pytest.skip("DcpValue needs SM100, SM103 or SM107")
    mp.spawn(_prefill_worker, args=(degree, _port()), nprocs=degree, join=True)


def _init(rank, degree, port):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=degree,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    gather_fabric_map()
    return device


def _finite_partials(batch, degree, rank, device, seed):
    """Partials and LSEs without NaNs or +inf: empty sources only (-inf)."""
    gen = torch.Generator(device=device).manual_seed(1000 * seed + rank)
    gathered = degree * HEADS
    rows = torch.randn((batch, gathered, LATENT), device=device, generator=gen)
    lse = torch.randn((batch, gathered), device=device, generator=gen) * 4
    lse.view(-1)[::7] = -float("inf")
    # A row whose every rank is empty, beside others.
    lse[batch // 2 : batch // 2 + (batch > 1)] = -float("inf")
    return rows.to(torch.bfloat16), lse


def _exact(rows, lse, weight, gate, degree, rank):
    """FP64 merge then W_UV and gate of this rank's heads, from every rank's partials."""
    mine = slice(rank * HEADS, (rank + 1) * HEADS)
    every = [torch.empty_like(rows) for _ in range(degree)]
    every_lse = [torch.empty_like(lse) for _ in range(degree)]
    dist.all_gather(every, rows.contiguous())
    dist.all_gather(every_lse, lse.contiguous())
    x = torch.stack([r[:, mine] for r in every]).double()
    s = torch.stack([v[:, mine] for v in every_lse]).double()
    top = s.max(0).values.nan_to_num(neginf=0.0)
    w = torch.exp(s - top)
    w = w / w.sum(0).clamp_min(torch.finfo(torch.float32).tiny)
    merged = (w[..., None] * x).sum(0)
    out = torch.einsum("bhl,hvl->bhv", merged, weight[mine].double())
    out = out.reshape(rows.shape[0], HEADS * VALUE)
    return out if gate is None else out * torch.sigmoid(gate.double())


def _close(got, want, bound, cosine):
    err = float((got.double() - want.double()).abs().max())
    scale = float(want.double().abs().max())
    cos = float(
        torch.nn.functional.cosine_similarity(
            got.double().flatten(), want.double().flatten(), dim=0
        )
    )
    return err <= bound * scale and cos > cosine, err / scale, cos


def _project_first_worker(rank, degree, port):
    """``project_partials`` against the FP64 reference and the merge-first chain,
    eager, past the capacity in rounds, under graph replay, and with no compile at
    serving row counts; a NaN partial makes NaN exactly where merging first does."""
    device = _init(rank, degree, port)
    try:
        from tokenspeed_kernel.ops.attention.mla import mla_project_value
        from tokenspeed_kernel.ops.attention.mla.cute_dsl import create_dcp_value_tail

        group = dist.new_group(backend="gloo")
        tail = create_dcp_value_tail(
            group, device, heads=HEADS, rows=CAP, timeout_ns=TIMEOUT_NS, eligible=True
        )
        gen = torch.Generator(device=device).manual_seed(5)
        weight = (
            torch.randn((degree * HEADS, VALUE, LATENT), device=device, generator=gen)
            / 16
        ).to(torch.bfloat16)
        mine = weight[rank * HEADS : (rank + 1) * HEADS].transpose(1, 2)

        def call(rows, lse, gate):
            out = torch.empty(
                (rows.shape[0], HEADS * VALUE), dtype=torch.bfloat16, device=device
            )
            assert tail.serves_partials(rows, lse, weight, gate, out)
            return tail.project_partials(rows, lse, weight, gate, out)

        def merged_first(rows, lse, gate):
            latent = _merged(rows, lse, degree)
            return mla_project_value(latent, mine, gate=gate)

        failures = []
        for seed, batch in enumerate((1, 8, 64, CAP, CAP + 1, 3 * CAP + 5, 24)):
            rows, lse = _finite_partials(batch, degree, rank, device, 200 + seed)
            gate = None
            if seed % 2:
                # A column slice of a wider projection, as the model's packed rows carry it.
                packed = torch.randn(
                    (batch, HEADS * VALUE + 70), device=device, generator=gen
                )
                gate = packed.to(torch.bfloat16)[:, 6 : 6 + HEADS * VALUE]
            got = call(rows, lse, gate)
            torch.cuda.synchronize()
            ok, err, cos = _close(got, _exact(rows, lse, weight, gate, degree, rank), 2**-7, 0.9999)  # fmt: skip
            if not ok:
                failures.append(("exact", batch, seed, err, cos))
            ok, err, cos = _close(got, merged_first(rows, lse, gate), 2**-6, 0.99999)
            if not ok:
                failures.append(("merge first", batch, seed, err, cos))
        # NaN partials and LSEs poison the rows that merging first poisons.
        rows, lse = _partials(40, degree, rank, device, 220)
        got, want = call(rows, lse, None), merged_first(rows, lse, None)
        if not torch.equal(got.isnan(), want.isnan()):
            failures.append(("nan", 40, 220))
        # Serving row counts reuse the compiled kernels.
        with assert_no_cute_compile():
            for batch in (3, 40, CAP):
                call(*_finite_partials(batch, degree, rank, device, 230), None)
        torch.cuda.synchronize()
        # Graph replays with new inputs, after a latent merge through the same slots.
        batch = 24
        rows, lse = _finite_partials(batch, degree, rank, device, 240)
        gate = torch.randn((batch, HEADS * VALUE), device=device, generator=gen)
        gate = gate.to(torch.bfloat16)
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            call(rows, lse, gate)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            latent = tail.merge(rows, lse)
            got = call(rows, lse, gate)
        for seed in (250, 251):
            fresh_rows, fresh_lse = _finite_partials(batch, degree, rank, device, seed)
            rows.copy_(fresh_rows)
            lse.copy_(fresh_lse)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            ok, err, cos = _close(got, merged_first(rows, lse, gate), 2**-6, 0.99999)
            if not ok:
                failures.append(("graph", batch, seed, err, cos))
            if not _same_bits(latent, _merged(rows, lse, degree)):
                failures.append(("graph merge", batch, seed))
        graph.reset()
        flag = torch.tensor([len(failures)], device=device)
        dist.all_reduce(flag)
        assert int(flag) == 0, f"rank {rank}: {failures}"
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("degree", [2, 4])
def test_dcp_value_projected_first_is_close_to_merging_first(degree):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    if torch.cuda.get_device_capability() not in ARCHES:
        pytest.skip("DcpValue needs SM100, SM103 or SM107")
    mp.spawn(_project_first_worker, args=(degree, _port()), nprocs=degree, join=True)


def _refusal_worker(rank, degree, port):
    device = _init(rank, degree, port)
    try:
        from tokenspeed_kernel.ops.attention.mla.cute_dsl import create_dcp_value_tail

        group = dist.new_group(backend="gloo")
        common = dict(heads=HEADS, rows=CAP, timeout_ns=TIMEOUT_NS, eligible=True)
        # One rank's refusal leaves every rank without a tail.
        mine = dict(common, eligible=rank != 1)
        assert create_dcp_value_tail(group, device, **mine) is None
        assert (
            create_dcp_value_tail(group, device, **dict(common, timeout_ns=0)) is None
        )
        # A mailbox of 2**31 elements would wrap the merge's int32 offsets.
        rows = -(-(2**31) // (2 * degree * HEADS * LATENT))
        assert create_dcp_value_tail(group, device, **dict(common, rows=rows)) is None
        # A merge past the mailbox leaves half the SMs to the pushing CTAs.
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        heads = sms // 2 + 1
        assert create_dcp_value_tail(group, device, **dict(common, heads=heads)) is None
        # Called directly, such a mailbox fails a multi-round merge at launch, not at the timeout.
        from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.mla.dcp import (
            DcpValueMailbox,
        )

        box = DcpValueMailbox(
            group, device, heads=heads, cap=CAP, timeout_ns=TIMEOUT_NS
        )
        with pytest.raises(ValueError, match="push plane"):
            box.grid(CAP + 1, LATENT)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _timeout_worker(rank, degree, port):
    """Rank 1 never calls: rank 0's tail traps once its polls pass the timeout."""
    device = _init(rank, degree, port)
    from tokenspeed_kernel.ops.attention.mla.cute_dsl import create_dcp_value_tail

    group = dist.new_group(backend="gloo")
    timeout_ns = 2 * 10**9
    tail = create_dcp_value_tail(
        group, device, heads=HEADS, rows=CAP, timeout_ns=timeout_ns, eligible=True
    )
    assert tail is not None
    verdict = torch.zeros(1, dtype=torch.int64)
    if rank == 0:
        rows, lse = _partials(8, degree, rank, device, 0)
        start = time.monotonic()
        try:
            tail.merge(rows, lse)
            torch.cuda.synchronize()
        except RuntimeError:
            waited = time.monotonic() - start
            verdict[0] = int(timeout_ns / 1e9 <= waited < 60)
    # The trap ends rank 0's CUDA context: report over gloo and exit at once.
    dist.all_reduce(verdict, group=group)
    os._exit(0 if int(verdict) == 1 else 1)


@pytest.mark.parametrize("degree", [2])
def test_dcp_value_refusals_are_voted(degree):
    if torch.cuda.device_count() < degree:
        pytest.skip(f"needs {degree} GPUs")
    if torch.cuda.get_device_capability() not in ARCHES:
        pytest.skip("DcpValue needs SM100, SM103 or SM107")
    mp.spawn(_refusal_worker, args=(degree, _port()), nprocs=degree, join=True)


def test_dcp_value_traps_when_a_peer_never_calls():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    if torch.cuda.get_device_capability() not in ARCHES:
        pytest.skip("DcpValue needs SM100, SM103 or SM107")
    mp.spawn(_timeout_worker, args=(2, _port()), nprocs=2, join=True)
