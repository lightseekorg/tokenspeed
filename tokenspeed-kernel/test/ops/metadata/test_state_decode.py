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

"""Tests for slot-indexed state block table updates and in-graph decode refresh."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.metadata import PrepTape, Reg
from tokenspeed_kernel.ops.metadata.state_decode import (
    _prepare_state_verify_commit_kernel,
    _refresh_state_decode_metadata_kernel,
    _update_slot_state_tables_kernel,
    prepare_state_verify_commit,
    refresh_state_decode_metadata,
    update_slot_state_tables,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_update_slot_state_tables_parity(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    num_groups, num_slots = 3, 19
    slot_tables = torch.full(
        (num_groups, num_slots, 2), -1, dtype=torch.int32, device=device
    )
    expected = slot_tables.clone()

    # Empty update is a no-op.
    empty_updates = torch.empty((0, 4), dtype=torch.int32, device=device)
    update_slot_state_tables(slot_tables, empty_updates)
    torch.testing.assert_close(slot_tables, expected, atol=0, rtol=0)

    raw_updates = [
        [0, 3, 10, 11],
        [0, 18, 0, 22],
        [1, 0, -1, -1],
        [1, 7, 30, 31],
        [2, 12, 0, 45],
        [2, 1, 50, 51],
    ]
    updates = torch.tensor(raw_updates, dtype=torch.int32, device=device)
    update_slot_state_tables(slot_tables, updates)
    for g, s, s0, s1 in raw_updates:
        expected[g, s, 0] = s0
        expected[g, s, 1] = s1
    torch.testing.assert_close(slot_tables, expected, atol=0, rtol=0)

    # Non-contiguous updates (strided row 0) and overwritten slot.
    strided_base = torch.zeros((4, 6), dtype=torch.int32, device=device)
    strided_base[0, :4] = torch.tensor([0, 3, 0, 99], dtype=torch.int32, device=device)
    strided_base[2, :4] = torch.tensor(
        [2, 12, 60, 61], dtype=torch.int32, device=device
    )
    strided_updates = strided_base[::2, :4]
    update_slot_state_tables(slot_tables, strided_updates)
    expected[0, 3, 0], expected[0, 3, 1] = 0, 99
    expected[2, 12, 0], expected[2, 12, 1] = 60, 61
    torch.testing.assert_close(slot_tables, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("actual_bs", [0, 1, 3, 6])
@pytest.mark.parametrize("use_dev_bs", [False, True])
@pytest.mark.parametrize("with_stopped", [False, True])
@pytest.mark.parametrize("tokens_per_req", [1, 4])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_refresh_state_decode_metadata_parity(
    device: str,
    actual_bs: int,
    use_dev_bs: bool,
    with_stopped: bool,
    tokens_per_req: int,
    idx_dtype: torch.dtype,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    num_groups = 3
    num_slots = 16
    padded_bs = 6
    pad_slot_id = -1

    # Populate slot tables with a mix of checkpoint-rotation (s0 > 0),
    # in-place (s0 == 0), and already-padded (-1, -1) rows.
    slot_tables = torch.full(
        (num_groups, num_slots, 2), -1, dtype=torch.int32, device=device
    )
    entries = {
        2: (10, 11),
        5: (0, 22),
        9: (33, 34),
        11: (0, 44),
        13: (-1, -1),
        15: (55, 56),
    }
    for g in range(num_groups):
        for s, (s0, s1) in entries.items():
            slot_tables[g, s, 0] = s0 + (g * 100 if s0 > 0 else 0)
            slot_tables[g, s, 1] = s1 + (g * 100 if s1 > 0 else 0)

    # Put intentionally invalid slots in padding tail so masking is verified.
    req_slots = torch.tensor([2, 5, 9, 11, 13, 15], dtype=idx_dtype, device=device)
    stopped = None
    if with_stopped:
        stopped = torch.zeros((num_slots,), dtype=torch.bool, device=device)
        stopped[5] = True
        stopped[15] = True

    pitch = 32
    io_buf = torch.full((2, num_groups, pitch), -99, dtype=torch.int32, device=device)
    state_in = io_buf[0, :, :padded_bs]
    state_out = io_buf[1, :, :padded_bs]
    qsl = torch.full((padded_bs + 1,), -99, dtype=torch.int32, device=device)
    actual_bs_dev = (
        torch.tensor([actual_bs], dtype=torch.int32, device=device)
        if use_dev_bs
        else None
    )

    refresh_state_decode_metadata(
        slot_tables,
        req_slots,
        state_in,
        state_out,
        padded_bs=padded_bs,
        actual_bs_dev=actual_bs_dev,
        actual_bs=None if use_dev_bs else actual_bs,
        stopped=stopped,
        query_start_loc=qsl,
        tokens_per_req=tokens_per_req,
        pad_slot_id=pad_slot_id,
    )

    # Build reference matching PrepTape.state_pages + mask_stopped_state_tables + QSL.
    expected_in = torch.full((num_groups, padded_bs), pad_slot_id, dtype=torch.int32)
    expected_out = torch.full((num_groups, padded_bs), pad_slot_id, dtype=torch.int32)
    req_cpu = req_slots.cpu().tolist()
    stopped_cpu = stopped.cpu().tolist() if stopped is not None else None
    st_cpu = slot_tables.cpu()
    for r in range(actual_bs):
        s = req_cpu[r]
        if stopped_cpu is not None and stopped_cpu[s]:
            continue
        for g in range(num_groups):
            s0 = int(st_cpu[g, s, 0])
            s1 = int(st_cpu[g, s, 1])
            expected_in[g, r] = s0 if s0 > 0 else s1
            expected_out[g, r] = s1
    expected_qsl = torch.tensor(
        [min(r, actual_bs) * tokens_per_req for r in range(padded_bs + 1)],
        dtype=torch.int32,
    )

    torch.testing.assert_close(state_in.cpu(), expected_in, atol=0, rtol=0)
    torch.testing.assert_close(state_out.cpu(), expected_out, atol=0, rtol=0)
    torch.testing.assert_close(qsl.cpu(), expected_qsl, atol=0, rtol=0)

    # On CUDA, also verify exact parity against PrepTape.state_pages + filltail.
    if device == "cuda":
        dense = torch.full(
            (num_groups, padded_bs, 2), pad_slot_id, dtype=torch.int32, device="cuda"
        )
        for r in range(actual_bs):
            s = req_cpu[r]
            if stopped_cpu is not None and stopped_cpu[s]:
                continue
            dense[:, r, :] = slot_tables[:, s, :]
        tape_in = torch.empty((num_groups, padded_bs), dtype=torch.int32, device="cuda")
        tape_out = torch.empty(
            (num_groups, padded_bs), dtype=torch.int32, device="cuda"
        )
        tape = PrepTape("cuda")
        for g in range(num_groups):
            tape.state_pages(
                tape_in[g],
                tape_out[g],
                rows_ptr=Reg(Reg.PTR0 + g),
                bs=Reg.REAL_BS,
                row_stride=Reg(Reg.USER0 + g),
            )
            tape.filltail(
                tape_in[g], live=Reg.REAL_BS, total=padded_bs, value=pad_slot_id
            )
            tape.filltail(
                tape_out[g], live=Reg.REAL_BS, total=padded_bs, value=pad_slot_id
            )
        tape.finalize()
        regs = {Reg.REAL_BS: actual_bs}
        for g in range(num_groups):
            regs[Reg(Reg.PTR0 + g)] = dense[g]
            regs[Reg(Reg.USER0 + g)] = dense[g].stride(0)
        tape.run(regs)
        torch.testing.assert_close(state_in, tape_in, atol=0, rtol=0)
        torch.testing.assert_close(state_out, tape_out, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mask_zero_counts", [False, True])
@pytest.mark.parametrize("with_replay_reads", [False, True])
@pytest.mark.parametrize("acc_dtype", [torch.int32, torch.int64])
def test_prepare_state_verify_commit_parity(
    device: str,
    mask_zero_counts: bool,
    with_replay_reads: bool,
    acc_dtype: torch.dtype,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    num_groups, num_layers, bs, width = 2, 5, 7, 4
    pitch = 32
    io_buf = torch.full((2, num_groups, pitch), -1, dtype=torch.int32, device=device)
    state_in = io_buf[0, :, :bs]
    state_out = io_buf[1, :, :bs]
    state_in.copy_(
        torch.tensor(
            [[10, 11, 12, 13, 14, -1, -1], [20, 21, 22, 23, 24, -1, -1]],
            dtype=torch.int32,
            device=device,
        )
    )
    state_out.copy_(
        torch.tensor(
            [[110, 111, 112, 113, 114, -1, -1], [210, 211, 212, 213, 214, -1, -1]],
            dtype=torch.int32,
            device=device,
        )
    )
    accepted = torch.tensor([0, 1, 3, 7, -2, 2, 0], dtype=acc_dtype, device=device)
    write_stack = torch.empty((num_groups, bs), dtype=torch.int32, device=device)
    steps = torch.empty((bs,), dtype=torch.int32, device=device)
    group_indices = torch.tensor([0, 1, 0, 1, 1], dtype=torch.int64, device=device)
    read_indices = (
        torch.empty((num_layers, bs), dtype=torch.int32, device=device)
        if with_replay_reads
        else None
    )

    prepare_state_verify_commit(
        accepted,
        state_out,
        write_stack,
        steps,
        verify_width=width,
        mask_zero_counts=mask_zero_counts,
        state_in_table=state_in if with_replay_reads else None,
        group_indices=group_indices if with_replay_reads else None,
        read_indices_out=read_indices,
    )

    acc_cpu = accepted.cpu().to(torch.int64)
    is_zero = (acc_cpu <= 0) if mask_zero_counts else torch.zeros(bs, dtype=torch.bool)
    expected_steps = torch.where(is_zero, 0, acc_cpu.clamp(1, width)).to(torch.int32)
    expected_write = torch.where(is_zero.unsqueeze(0), -1, state_out.cpu()).to(
        torch.int32
    )
    torch.testing.assert_close(steps.cpu(), expected_steps, atol=0, rtol=0)
    torch.testing.assert_close(write_stack.cpu(), expected_write, atol=0, rtol=0)
    if with_replay_reads:
        expected_reads = state_in.cpu().index_select(0, group_indices.cpu())
        torch.testing.assert_close(read_indices.cpu(), expected_reads, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_state_decode_kernels_do_not_recompile() -> None:
    from utils import assert_no_triton_compile

    # 1. Warmup + no-recompile check for update_slot_state_tables.
    st0 = torch.zeros((1, 4, 2), dtype=torch.int32, device="cuda")
    u0 = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")
    update_slot_state_tables(st0, u0)
    with assert_no_triton_compile(_update_slot_state_tables_kernel):
        for g, slots, n, extra_stride in (
            (2, 17, 5, 0),
            (4, 33, 200, 2),
            (1, 9, 1, 4),
        ):
            st = torch.zeros(
                (g, slots + extra_stride, 2), dtype=torch.int32, device="cuda"
            )[:, :slots, :]
            upd = torch.zeros((n, 4 + extra_stride), dtype=torch.int32, device="cuda")[
                :, :4
            ]
            upd[:, 0] = torch.arange(n, device="cuda", dtype=torch.int32) % g
            upd[:, 1] = torch.arange(n, device="cuda", dtype=torch.int32) % slots
            upd[:, 2] = 7
            upd[:, 3] = 8
            update_slot_state_tables(st, upd)

    # 2. Warmup + no-recompile check for refresh_state_decode_metadata.
    req0 = torch.tensor([1], dtype=torch.int64, device="cuda")
    abs_dev = torch.tensor([1], dtype=torch.int32, device="cuda")
    stopped0 = torch.zeros((4,), dtype=torch.bool, device="cuda")
    sin0 = torch.empty((1, 1), dtype=torch.int32, device="cuda")
    sout0 = torch.empty((1, 1), dtype=torch.int32, device="cuda")
    qsl0 = torch.empty((2,), dtype=torch.int32, device="cuda")
    refresh_state_decode_metadata(
        st0,
        req0,
        sin0,
        sout0,
        padded_bs=1,
        actual_bs_dev=abs_dev,
        stopped=stopped0,
        query_start_loc=qsl0,
        tokens_per_req=1,
        pad_slot_id=-1,
    )
    with assert_no_triton_compile(_refresh_state_decode_metadata_kernel):
        for g, slots, pbs, live, tpr, pitch in (
            (1, 16, 4, 2, 1, 32),
            (3, 37, 19, 13, 4, 64),
            (5, 64, 300, 270, 2, 320),
            (2, 11, 8, 0, 8, 32),
        ):
            st = torch.zeros((g, slots, 2), dtype=torch.int32, device="cuda")
            req = torch.arange(pbs, dtype=torch.int64, device="cuda") % slots
            stopped = torch.zeros((slots,), dtype=torch.bool, device="cuda")
            io = torch.empty((2, g, pitch), dtype=torch.int32, device="cuda")
            qsl = torch.empty((pbs + 1,), dtype=torch.int32, device="cuda")
            abs_dev.fill_(live)
            refresh_state_decode_metadata(
                st,
                req,
                io[0, :, :pbs],
                io[1, :, :pbs],
                padded_bs=pbs,
                actual_bs_dev=abs_dev,
                stopped=stopped,
                query_start_loc=qsl,
                tokens_per_req=tpr,
                pad_slot_id=-1,
            )

    # 3. Warmup + no-recompile check for prepare_state_verify_commit.
    acc0 = torch.ones((1,), dtype=torch.int32, device="cuda")
    w0 = torch.empty((1, 1), dtype=torch.int32, device="cuda")
    steps0 = torch.empty((1,), dtype=torch.int32, device="cuda")
    gsel0 = torch.zeros((1,), dtype=torch.int64, device="cuda")
    r0 = torch.empty((1, 1), dtype=torch.int32, device="cuda")
    prepare_state_verify_commit(
        acc0,
        sout0,
        w0,
        steps0,
        verify_width=1,
        mask_zero_counts=False,
        state_in_table=sin0,
        group_indices=gsel0,
        read_indices_out=r0,
    )
    with assert_no_triton_compile(_prepare_state_verify_commit_kernel):
        for g, layers, bs, width, mask_zero, pitch in (
            (1, 4, 8, 4, False, 32),
            (3, 12, 19, 6, True, 64),
            (2, 32, 300, 2, True, 320),
        ):
            io = torch.ones((2, g, pitch), dtype=torch.int32, device="cuda")
            acc = torch.full((bs,), 2, dtype=torch.int32, device="cuda")
            w = torch.empty((g, bs), dtype=torch.int32, device="cuda")
            steps = torch.empty((bs,), dtype=torch.int32, device="cuda")
            gsel = torch.arange(layers, dtype=torch.int64, device="cuda") % g
            reads = torch.empty((layers, bs), dtype=torch.int32, device="cuda")
            prepare_state_verify_commit(
                acc,
                io[1, :, :bs],
                w,
                steps,
                verify_width=width,
                mask_zero_counts=mask_zero,
                state_in_table=io[0, :, :bs],
                group_indices=gsel,
                read_indices_out=reads,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_refresh_state_decode_metadata_cuda_graph_replay() -> None:
    num_groups, num_slots, padded_bs, tpr = 2, 16, 8, 4
    slot_tables = torch.full(
        (num_groups, num_slots, 2), -1, dtype=torch.int32, device="cuda"
    )
    req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")
    stopped = torch.zeros((num_slots,), dtype=torch.bool, device="cuda")
    io = torch.full((2, num_groups, 32), -1, dtype=torch.int32, device="cuda")
    state_in = io[0, :, :padded_bs]
    state_out = io[1, :, :padded_bs]
    qsl = torch.zeros((padded_bs + 1,), dtype=torch.int32, device="cuda")

    def run_once() -> None:
        refresh_state_decode_metadata(
            slot_tables,
            req_slots,
            state_in,
            state_out,
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            stopped=stopped,
            query_start_loc=qsl,
            tokens_per_req=tpr,
            pad_slot_id=-1,
        )

    # Warmup outside capture.
    run_once()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_once()

    # Replay 1: actual_bs = 3, slot 5 has checkpoint rotation, slot 7 is in-place, slot 12 is stopped.
    updates1 = torch.tensor(
        [
            [0, 5, 10, 11],
            [1, 5, 110, 111],
            [0, 7, 0, 22],
            [1, 7, 0, 122],
            [0, 12, 30, 31],
            [1, 12, 130, 131],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    update_slot_state_tables(slot_tables, updates1)
    req_slots.copy_(
        torch.tensor([5, 7, 12, 0, 0, 0, 0, 0], dtype=torch.int64, device="cuda")
    )
    actual_bs_dev.fill_(3)
    stopped.zero_()
    stopped[12] = True
    graph.replay()
    torch.cuda.synchronize()

    assert state_in.cpu().tolist() == [
        [10, 22, -1, -1, -1, -1, -1, -1],
        [110, 122, -1, -1, -1, -1, -1, -1],
    ]
    assert state_out.cpu().tolist() == [
        [11, 22, -1, -1, -1, -1, -1, -1],
        [111, 122, -1, -1, -1, -1, -1, -1],
    ]
    assert qsl.cpu().tolist() == [0, 4, 8, 12, 12, 12, 12, 12, 12]

    # Replay 2: actual_bs = 0 (idle).
    actual_bs_dev.fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    assert (state_in == -1).all()
    assert (state_out == -1).all()
    assert qsl.cpu().tolist() == [0] * (padded_bs + 1)

    # Replay 3: delta update rotates slot 5 to in-place (0, 11), unstop slot 12, actual_bs = 2.
    update_slot_state_tables(
        slot_tables,
        torch.tensor([[0, 5, 0, 11], [1, 5, 0, 111]], dtype=torch.int32, device="cuda"),
    )
    stopped.zero_()
    req_slots[:2].copy_(torch.tensor([5, 12], dtype=torch.int64, device="cuda"))
    actual_bs_dev.fill_(2)
    graph.replay()
    torch.cuda.synchronize()
    assert state_in[:, :3].cpu().tolist() == [[11, 30, -1], [111, 130, -1]]
    assert state_out[:, :3].cpu().tolist() == [[11, 31, -1], [111, 131, -1]]
    assert qsl.cpu().tolist() == [0, 4, 8, 8, 8, 8, 8, 8, 8]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_state_decode_offsets_beyond_int32() -> None:
    # Touch only the far end of a >2**31-element strided buffer so the test
    # verifies 64-bit global-memory offset arithmetic cheaply.
    if torch.cuda.mem_get_info()[0] < 9 * (1 << 30):
        pytest.skip("needs 9 GiB free addressable device memory")
    stride = (1 << 31) + 16
    storage = torch.empty(stride + 16, dtype=torch.int32, device="cuda")
    # 2 groups separated by > 2**31 int32 elements.
    slot_tables = storage.as_strided((2, 4, 2), (stride, 2, 1))
    slot_tables[0].fill_(-1)
    slot_tables[1].fill_(-1)

    updates = torch.tensor(
        [[0, 2, 10, 11], [1, 3, 20, 21]], dtype=torch.int32, device="cuda"
    )
    update_slot_state_tables(slot_tables, updates)
    assert slot_tables[0, 2].cpu().tolist() == [10, 11]
    assert slot_tables[1, 3].cpu().tolist() == [20, 21]

    req = torch.tensor([2, 3], dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
    sin = torch.empty((2, 2), dtype=torch.int32, device="cuda")
    sout = torch.empty((2, 2), dtype=torch.int32, device="cuda")
    qsl = torch.empty((3,), dtype=torch.int32, device="cuda")
    refresh_state_decode_metadata(
        slot_tables,
        req,
        sin,
        sout,
        padded_bs=2,
        actual_bs_dev=actual_bs_dev,
        stopped=None,
        query_start_loc=qsl,
        tokens_per_req=1,
        pad_slot_id=-1,
    )
    assert sin.cpu().tolist() == [[10, -1], [-1, 20]]
    assert sout.cpu().tolist() == [[11, -1], [-1, 21]]
    assert qsl.cpu().tolist() == [0, 1, 2]

    # Also check prepare_state_verify_commit with > 2**31-element state_out stride.
    wide_io = storage.as_strided((2, 2), (stride, 1))
    wide_io[0].copy_(torch.tensor([11, 12], dtype=torch.int32, device="cuda"))
    wide_io[1].copy_(torch.tensor([21, 22], dtype=torch.int32, device="cuda"))
    acc = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    write_stack = torch.empty((2, 2), dtype=torch.int32, device="cuda")
    steps = torch.empty((2,), dtype=torch.int32, device="cuda")
    gsel = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    reads = torch.empty((2, 2), dtype=torch.int32, device="cuda")
    prepare_state_verify_commit(
        acc,
        wide_io,
        write_stack,
        steps,
        verify_width=4,
        mask_zero_counts=True,
        state_in_table=wide_io,
        group_indices=gsel,
        read_indices_out=reads,
    )
    assert write_stack.cpu().tolist() == [[11, -1], [21, -1]]
    assert steps.cpu().tolist() == [2, 0]
    assert reads.cpu().tolist() == [[11, 12], [21, 22]]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("actual_bs", [0, 1, 3, 6])
@pytest.mark.parametrize("use_dev_bs", [False, True])
@pytest.mark.parametrize("with_stopped", [False, True])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_refresh_state_decode_metadata_seq_lens_eos_semantics(
    device: str,
    actual_bs: int,
    use_dev_bs: bool,
    with_stopped: bool,
    idx_dtype: torch.dtype,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    num_groups = 1
    num_slots = 16
    padded_bs = 6
    slot_tables = torch.full(
        (num_groups, num_slots, 2), -1, dtype=torch.int32, device=device
    )
    entries = {
        2: (10, 11),
        5: (0, 22),
        9: (33, 34),
        11: (0, 44),
        13: (50, 51),
        15: (0, 66),
    }
    for s, (s0, s1) in entries.items():
        slot_tables[0, s, 0] = s0
        slot_tables[0, s, 1] = s1

    req_slots = torch.tensor([2, 5, 9, 11, 13, 15], dtype=idx_dtype, device=device)
    # Mix of seq_len == 0, 1 (EOS -> s_in = 0) and > 1 (normal checkpoint/in-place).
    seq_lens = torch.tensor([1, 5, 0, 1, 7, 2], dtype=torch.int32, device=device)
    stopped = None
    if with_stopped:
        stopped = torch.zeros((num_slots,), dtype=torch.bool, device=device)
        stopped[5] = True
        stopped[13] = True

    state_in = torch.full(
        (num_groups, padded_bs), -99, dtype=torch.int32, device=device
    )
    state_out = torch.full(
        (num_groups, padded_bs), -99, dtype=torch.int32, device=device
    )
    actual_bs_dev = (
        torch.tensor([actual_bs], dtype=torch.int32, device=device)
        if use_dev_bs
        else None
    )

    refresh_state_decode_metadata(
        slot_tables,
        req_slots,
        state_in,
        state_out,
        padded_bs=padded_bs,
        actual_bs_dev=actual_bs_dev,
        actual_bs=None if use_dev_bs else actual_bs,
        stopped=stopped,
        seq_lens=seq_lens,
        query_start_loc=None,
        tokens_per_req=1,
        pad_slot_id=-1,
    )

    expected_in = torch.full((num_groups, padded_bs), -1, dtype=torch.int32)
    expected_out = torch.full((num_groups, padded_bs), -1, dtype=torch.int32)
    req_cpu = req_slots.cpu().tolist()
    seq_cpu = seq_lens.cpu().tolist()
    stopped_cpu = stopped.cpu().tolist() if stopped is not None else None
    st_cpu = slot_tables.cpu()
    for r in range(actual_bs):
        s = req_cpu[r]
        if stopped_cpu is not None and stopped_cpu[s]:
            continue
        s0 = int(st_cpu[0, s, 0])
        s1 = int(st_cpu[0, s, 1])
        expected_in[0, r] = 0 if seq_cpu[r] <= 1 else (s0 if s0 > 0 else s1)
        expected_out[0, r] = s1

    torch.testing.assert_close(state_in.cpu(), expected_in, atol=0, rtol=0)
    torch.testing.assert_close(state_out.cpu(), expected_out, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_refresh_state_decode_metadata_seq_lens_no_recompile_and_graph_replay() -> None:
    from utils import assert_no_triton_compile

    st0 = torch.full((1, 16, 2), -1, dtype=torch.int32, device="cuda")
    st0[0, 3] = torch.tensor([10, 11], dtype=torch.int32, device="cuda")
    st0[0, 7] = torch.tensor([0, 22], dtype=torch.int32, device="cuda")
    req0 = torch.tensor([3, 7, 0, 0], dtype=torch.int64, device="cuda")
    seq0 = torch.tensor([1, 5, 1, 1], dtype=torch.int32, device="cuda")
    abs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
    stopped0 = torch.zeros((16,), dtype=torch.bool, device="cuda")
    sin0 = torch.empty((1, 4), dtype=torch.int32, device="cuda")
    sout0 = torch.empty((1, 4), dtype=torch.int32, device="cuda")

    # Warm once without seq_lens and once with seq_lens; varying shapes must not recompile.
    refresh_state_decode_metadata(
        st0,
        req0[:1],
        sin0[:, :1],
        sout0[:, :1],
        padded_bs=1,
        actual_bs_dev=abs_dev,
        stopped=stopped0,
        seq_lens=seq0[:1],
        query_start_loc=None,
        tokens_per_req=1,
        pad_slot_id=-1,
    )
    with assert_no_triton_compile(_refresh_state_decode_metadata_kernel):
        for pbs, live in ((4, 2), (8, 0), (19, 13)):
            req = torch.arange(pbs, dtype=torch.int64, device="cuda") % 16
            seq = torch.arange(pbs, dtype=torch.int32, device="cuda") % 3
            sin = torch.empty((1, pbs), dtype=torch.int32, device="cuda")
            sout = torch.empty((1, pbs), dtype=torch.int32, device="cuda")
            abs_dev.fill_(live)
            refresh_state_decode_metadata(
                st0,
                req,
                sin,
                sout,
                padded_bs=pbs,
                actual_bs_dev=abs_dev,
                stopped=stopped0,
                seq_lens=seq,
                query_start_loc=None,
                tokens_per_req=1,
                pad_slot_id=-1,
            )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refresh_state_decode_metadata(
            st0,
            req0,
            sin0,
            sout0,
            padded_bs=4,
            actual_bs_dev=abs_dev,
            stopped=stopped0,
            seq_lens=seq0,
            query_start_loc=None,
            tokens_per_req=1,
            pad_slot_id=-1,
        )
    abs_dev.fill_(2)
    seq0.copy_(torch.tensor([1, 5, 1, 1], dtype=torch.int32, device="cuda"))
    graph.replay()
    assert sin0[0].cpu().tolist() == [0, 22, -1, -1]
    assert sout0[0].cpu().tolist() == [11, 22, -1, -1]
    seq0[0] = 2
    graph.replay()
    assert sin0[0].cpu().tolist() == [10, 22, -1, -1]
    assert sout0[0].cpu().tolist() == [11, 22, -1, -1]
    graph.reset()
