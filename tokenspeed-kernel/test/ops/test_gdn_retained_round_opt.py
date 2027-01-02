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

"""Correctness and no-recompile tests for compact work-stealing gdn_retained_round."""

from __future__ import annotations

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.gdn import gdn_retained_round
from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
    gdn_retained_round_kernel,
)
from tokenspeed_kernel.ops.attention.gdn.triton import _retained_fold_tiles

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _run_round_case(
    *,
    use_legacy_reference: bool,
    accept_mode: bool,
    batch: int,
    n_overflow: int,
    state_dtype: torch.dtype,
    capacity: int,
    records: torch.Tensor,
    ring: torch.Tensor,
    base_states: list[tuple[torch.Tensor, torch.Tensor]],
    geometry: tuple[int, int, int, int],
):
    device = records.device
    layers, slot_count, _, _ = records.shape
    taps = base_states[0][0].shape[-1]
    verify_width = ring.shape[2] - taps
    states = [(c.clone(), s.clone()) for c, s in base_states]
    state_addr = torch.tensor(
        [s.data_ptr() for _, s in states], device=device, dtype=torch.uint64
    )
    state_str = torch.tensor(
        [s.stride(0) for _, s in states], device=device, dtype=torch.int64
    )
    conv_addr = torch.tensor(
        [c.data_ptr() for c, _ in states], device=device, dtype=torch.uint64
    )
    conv_str = torch.tensor(
        [list(c.stride()) for c, _ in states], device=device, dtype=torch.int64
    )
    group_idx = torch.zeros(layers, device=device, dtype=torch.int64)

    slot_state = torch.zeros((slot_count, 2), device=device, dtype=torch.int32)
    slot_state[1 : batch + 1, 0] = 5
    slot_state[1 : 1 + n_overflow, 0] = capacity - verify_width + 1
    slot_state[1 : batch + 1, 1] = 2
    slots = torch.arange(1, batch + 1, device=device, dtype=torch.int64)
    read_pages = torch.arange(1, batch + 1, device=device, dtype=torch.int32).unsqueeze(
        0
    )
    write_pages = read_pages.clone()
    if not accept_mode and batch > n_overflow + 2:
        write_pages[0, n_overflow : n_overflow + 2] = torch.arange(
            batch + 1, batch + 3, device=device, dtype=torch.int32
        )
    req_slots = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    prep_len = torch.full((batch,), 5, device=device, dtype=torch.int32)
    prep_head = torch.full((batch,), 2, device=device, dtype=torch.int32)
    stopped = None
    accepted = None
    if accept_mode:
        stopped = torch.zeros((slot_count,), device=device, dtype=torch.bool)
        stopped[1 : min(batch + 1, 5)] = True
        accepted = torch.full((batch,), 3, device=device, dtype=torch.int32)

    if use_legacy_reference:
        state_tl_dtype = {
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
        }[state_dtype]
        tiles, budget, config = _retained_fold_tiles(
            geometry, state_dtype, capacity, fp32_tile_limit=32
        )
        splits = min(tiles, triton.cdiv(budget, layers * batch))
        gdn_retained_round_kernel[(batch, layers, splits)](
            records,
            ring,
            slot_state,
            slots,
            read_pages,
            write_pages,
            req_slots,
            stopped,
            accepted,
            prep_len,
            prep_head,
            state_addr,
            state_str,
            conv_addr,
            conv_str,
            group_idx,
            slot_count,
            0 if stopped is None else stopped.numel(),
            read_pages.stride(0),
            write_pages.stride(0),
            records.stride(1),
            records.stride(0),
            ring.stride(1),
            ring.stride(0),
            GROUPS=1,
            GROUP_BLOCK=1,
            WIDTH=verify_width,
            CAPACITY=capacity,
            CHANNELS=ring.shape[-1],
            TAPS=taps,
            CONV_BLOCK=256,
            ACCEPT=accepted is not None,
            STATE_DTYPE=state_tl_dtype,
            SPLIT_FIRST=False,
            **config,
        )
    else:
        gdn_retained_round(
            records,
            ring,
            slot_state=slot_state,
            slots=slots,
            read_pages=read_pages,
            write_pages=write_pages,
            request_slots=req_slots,
            stopped=stopped,
            accepted=accepted,
            prepared_lengths=prep_len,
            prepared_heads=prep_head,
            state_addresses=state_addr,
            state_strides=state_str,
            conv_addresses=conv_addr,
            conv_strides=conv_str,
            group_indices=group_idx,
            geometry=geometry,
            state_dtype=state_dtype,
            verify_width=verify_width,
            taps=taps,
        )
    torch.cuda.synchronize()
    return states, slot_state, prep_len, prep_head


@pytest.mark.parametrize("accept_mode", [False, True])
@pytest.mark.parametrize(
    "state_dtype,capacity",
    [(torch.float32, 16), (torch.bfloat16, 16), (torch.float32, 32)],
)
@pytest.mark.parametrize("n_overflow", [0, 1, 8])
def test_gdn_retained_round_opt_matches_baseline(
    accept_mode, state_dtype, capacity, n_overflow
):
    device = torch.device("cuda")
    layers = 4
    H, HV, K, V = 4, 8, 128, 128
    channels = 2 * H * K + HV * V
    taps, verify_width = 3, 4
    batch, slot_count, num_pages = 16, 24, 24
    torch.manual_seed(7)
    records = (
        torch.randn(
            (layers, slot_count, capacity, H * K + HV * (V + 1)),
            device=device,
            dtype=torch.float32,
        )
        * 0.05
    )
    ring = (
        torch.randn(
            (layers, slot_count, taps + verify_width, channels),
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.05
    )
    base_states = [
        (
            torch.randn(
                (num_pages, channels, taps), device=device, dtype=torch.bfloat16
            )
            * 0.05,
            torch.randn((num_pages, HV, V, K), device=device, dtype=state_dtype) * 0.05,
        )
        for _ in range(layers)
    ]

    s0, ss0, pl0, ph0 = _run_round_case(
        use_legacy_reference=True,
        accept_mode=accept_mode,
        batch=batch,
        n_overflow=n_overflow,
        state_dtype=state_dtype,
        capacity=capacity,
        records=records,
        ring=ring,
        base_states=base_states,
        geometry=(H, HV, K, V),
    )
    s1, ss1, pl1, ph1 = _run_round_case(
        use_legacy_reference=False,
        accept_mode=accept_mode,
        batch=batch,
        n_overflow=n_overflow,
        state_dtype=state_dtype,
        capacity=capacity,
        records=records,
        ring=ring,
        base_states=base_states,
        geometry=(H, HV, K, V),
    )
    assert torch.equal(ss0, ss1)
    assert torch.equal(pl0, pl1)
    assert torch.equal(ph0, ph1)
    for (c0, st0), (c1, st1) in zip(s0, s1):
        assert torch.equal(c0, c1)
        tol = 1e-5 if state_dtype == torch.float32 else 1e-2
        assert (st0.float() - st1.float()).abs().max().item() <= tol


def test_gdn_retained_round_opt_no_recompile_across_batches():
    device = torch.device("cuda")
    layers = 4
    H, HV, K, V = 4, 8, 128, 128
    channels = 2 * H * K + HV * V
    taps, verify_width, capacity = 3, 4, 16
    slot_count, num_pages = 80, 80
    records = torch.zeros(
        (layers, slot_count, capacity, H * K + HV * (V + 1)),
        device=device,
        dtype=torch.float32,
    )
    ring = torch.zeros(
        (layers, slot_count, taps + verify_width, channels),
        device=device,
        dtype=torch.bfloat16,
    )
    base_states = [
        (
            torch.zeros(
                (num_pages, channels, taps), device=device, dtype=torch.bfloat16
            ),
            torch.zeros((num_pages, HV, V, K), device=device, dtype=torch.float32),
        )
        for _ in range(layers)
    ]

    from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
        gdn_retained_round_compact_tile_kernel,
        gdn_retained_round_head_fold_kernel,
        gdn_retained_round_kernel,
        gdn_retained_round_select_kernel,
    )

    for accept_mode in (False, True):
        _run_round_case(
            use_legacy_reference=False,
            accept_mode=accept_mode,
            batch=8,
            n_overflow=2,
            state_dtype=torch.float32,
            capacity=capacity,
            records=records,
            ring=ring,
            base_states=base_states,
            geometry=(H, HV, K, V),
        )
    with assert_no_triton_compile(
        gdn_retained_round_select_kernel,
        gdn_retained_round_head_fold_kernel,
        gdn_retained_round_compact_tile_kernel,
        gdn_retained_round_kernel,
    ):
        for batch in (1, 16, 32, 70):
            for accept_mode in (False, True):
                _run_round_case(
                    use_legacy_reference=False,
                    accept_mode=accept_mode,
                    batch=batch,
                    n_overflow=min(batch, 4),
                    state_dtype=torch.float32,
                    capacity=capacity,
                    records=records,
                    ring=ring,
                    base_states=base_states,
                    geometry=(H, HV, K, V),
                )


def test_gdn_retained_round_async_fold_stream_and_scratch():
    """Side-stream fold with reusable scratch matches synchronous fold bit-for-bit."""
    device = torch.device("cuda")
    layers = 4
    H, HV, K, V = 4, 8, 128, 128
    channels = 2 * H * K + HV * V
    taps, verify_width, capacity = 3, 4, 16
    batch, slot_count, num_pages = 16, 24, 24
    n_overflow = 6
    torch.manual_seed(19)
    records = (
        torch.randn(
            (layers, slot_count, capacity, H * K + HV * (V + 1)),
            device=device,
            dtype=torch.float32,
        )
        * 0.05
    )
    ring = (
        torch.randn(
            (layers, slot_count, taps + verify_width, channels),
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.05
    )
    base_states = [
        (
            torch.randn(
                (num_pages, channels, taps), device=device, dtype=torch.bfloat16
            )
            * 0.05,
            torch.randn((num_pages, HV, V, K), device=device, dtype=torch.float32)
            * 0.05,
        )
        for _ in range(layers)
    ]

    s_sync, ss_sync, pl_sync, ph_sync = _run_round_case(
        use_legacy_reference=False,
        accept_mode=False,
        batch=batch,
        n_overflow=n_overflow,
        state_dtype=torch.float32,
        capacity=capacity,
        records=records,
        ring=ring,
        base_states=base_states,
        geometry=(H, HV, K, V),
    )

    states = [(c.clone(), s.clone()) for c, s in base_states]
    state_addr = torch.tensor(
        [s.data_ptr() for _, s in states], device=device, dtype=torch.uint64
    )
    state_str = torch.tensor(
        [s.stride(0) for _, s in states], device=device, dtype=torch.int64
    )
    conv_addr = torch.tensor(
        [c.data_ptr() for c, _ in states], device=device, dtype=torch.uint64
    )
    conv_str = torch.tensor(
        [list(c.stride()) for c, _ in states], device=device, dtype=torch.int64
    )
    group_idx = torch.zeros(layers, device=device, dtype=torch.int64)
    slot_state = torch.zeros((slot_count, 2), device=device, dtype=torch.int32)
    slot_state[1 : batch + 1, 0] = 5
    slot_state[1 : 1 + n_overflow, 0] = capacity - verify_width + 1
    slot_state[1 : batch + 1, 1] = 2
    slots = torch.arange(1, batch + 1, device=device, dtype=torch.int64)
    read_pages = torch.arange(1, batch + 1, device=device, dtype=torch.int32).unsqueeze(
        0
    )
    write_pages = read_pages.clone()
    write_pages[0, n_overflow : n_overflow + 2] = torch.arange(
        batch + 1, batch + 3, device=device, dtype=torch.int32
    )
    req_slots = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    prep_len = torch.full((batch,), 5, device=device, dtype=torch.int32)
    prep_head = torch.full((batch,), 2, device=device, dtype=torch.int32)
    fold_stream = torch.cuda.Stream(device=device)
    fold_ready = torch.cuda.Event()
    fold_done = torch.cuda.Event()
    round_scratch = torch.empty((3, batch), device=device, dtype=torch.int32)
    round_count = torch.empty((1,), device=device, dtype=torch.int32)

    gdn_retained_round(
        records,
        ring,
        slot_state=slot_state,
        slots=slots,
        read_pages=read_pages,
        write_pages=write_pages,
        request_slots=req_slots,
        stopped=None,
        accepted=None,
        prepared_lengths=prep_len,
        prepared_heads=prep_head,
        state_addresses=state_addr,
        state_strides=state_str,
        conv_addresses=conv_addr,
        conv_strides=conv_str,
        group_indices=group_idx,
        geometry=(H, HV, K, V),
        state_dtype=torch.float32,
        verify_width=verify_width,
        taps=taps,
        fold_stream=fold_stream,
        fold_ready_event=fold_ready,
        fold_done_event=fold_done,
        round_scratch=round_scratch,
        round_count=round_count,
    )
    torch.cuda.current_stream(device).wait_event(fold_done)
    torch.cuda.synchronize()
    assert torch.equal(slot_state, ss_sync)
    assert torch.equal(prep_len, pl_sync)
    assert torch.equal(prep_head, ph_sync)
    for (c0, st0), (c1, st1) in zip(s_sync, states, strict=True):
        assert torch.equal(c0, c1)
        assert torch.equal(st0, st1)

    with pytest.raises(ValueError, match="round_scratch and round_count"):
        gdn_retained_round(
            records,
            ring,
            slot_state=slot_state,
            slots=slots,
            read_pages=read_pages,
            write_pages=write_pages,
            request_slots=req_slots,
            stopped=None,
            accepted=None,
            prepared_lengths=prep_len,
            prepared_heads=prep_head,
            state_addresses=state_addr,
            state_strides=state_str,
            conv_addresses=conv_addr,
            conv_strides=conv_str,
            group_indices=group_idx,
            geometry=(H, HV, K, V),
            state_dtype=torch.float32,
            verify_width=verify_width,
            taps=taps,
            fold_stream=fold_stream,
            fold_ready_event=fold_ready,
            fold_done_event=fold_done,
            round_scratch=round_scratch,
            round_count=None,
        )


def test_retained_round_device_count_and_slot_copy():
    from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
        gdn_retained_round_compact_tile_kernel,
        gdn_retained_round_head_fold_kernel,
        gdn_retained_round_select_kernel,
    )

    # Each record adds one to every state element (unit keys/corrections,
    # zero log decay). Every padded row would overflow or move a real page.
    with torch.device("cuda"):
        records = torch.ones(1, 6, 8, 65)
        records[..., -1] = 0
        ring = torch.arange(6 * 7 * 96, dtype=torch.float32).reshape(1, 6, 7, 96)
        state = torch.zeros(7, 1, 32, 32)
        conv = torch.zeros(7, 96, 3)
        slot_state = torch.zeros(6, 2, dtype=torch.int32)
        source = torch.tensor([0, 0, 3, 0, 1, 0, 2, 0, 4])[::2]
        slots = torch.zeros_like(source)
        requests = torch.tensor([0, 2, 3, 4, 1])
        stopped = torch.tensor([False, True, False, True, True, False])
        reads = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int32)
        writes = torch.tensor([[0, 1, 5, 6, 4]], dtype=torch.int32)
        lengths = torch.zeros(5, dtype=torch.int32)
        heads = torch.zeros_like(lengths)
        count = torch.zeros(2, dtype=torch.int32)
        args = dict(
            slot_state=slot_state,
            state_addresses=torch.tensor([state.data_ptr()], dtype=torch.uint64),
            state_strides=torch.tensor([state.stride(0)]),
            conv_addresses=torch.tensor([conv.data_ptr()], dtype=torch.uint64),
            conv_strides=torch.tensor([conv.stride()]),
            group_indices=torch.tensor([0]),
            geometry=(1, 1, 32, 32),
            state_dtype=state.dtype,
            verify_width=4,
            taps=3,
        )

    def run(batch, offset, accepted, *, destination=slots, **kwargs):
        rows = slice(offset, offset + batch)
        gdn_retained_round(
            records,
            ring,
            slots=destination[rows],
            read_pages=reads[:, rows],
            write_pages=writes[:, rows],
            request_slots=requests[rows],
            prepared_lengths=lengths[rows],
            prepared_heads=heads[rows],
            stopped=stopped if accepted is not None else None,
            accepted=accepted,
            **args,
            **kwargs,
        )

    accepted = torch.tensor([0, 3, 2, 1, 4], device="cuda")
    for invalid in (count, count[:1].long(), count[:1].cpu()):
        with pytest.raises(ValueError, match="actual_bs_dev"):
            run(4, 1, None, actual_bs_dev=invalid)
    with pytest.raises(ValueError, match="source_slots"):
        run(4, 1, accepted[1:], source_slots=source[1:])

    for invalid in (slots[:3], slots.repeat(2)[::2]):
        with pytest.raises(ValueError, match="slots"):
            run(4, 0, None, destination=invalid)
    scratch = torch.empty((3, 5), device="cuda", dtype=torch.int32)
    for invalid in (
        scratch[:2],
        scratch[:, :3].contiguous(),
        scratch[:, :4],
        scratch.long(),
    ):
        with pytest.raises(ValueError, match="round_scratch"):
            run(4, 0, None, round_scratch=invalid, round_count=count[:1])
    with pytest.raises(ValueError, match="round_count"):
        run(4, 0, None, round_scratch=scratch, round_count=count)

    # Warm only the old interface with aligned pointers. Vary both flags,
    # the bucket, and the alignment of the row slices without recompiling.
    run(4, 0, None)
    run(4, 0, accepted[:4])
    with assert_no_triton_compile(
        gdn_retained_round_select_kernel,
        gdn_retained_round_head_fold_kernel,
        gdn_retained_round_compact_tile_kernel,
    ):
        for batch in (1, 2, 3, 4):
            for actual in (-1, 0, 2, 7):
                live = min(batch, max(0, actual))
                count[1] = actual
                state.zero_()
                state[2].fill_(9)
                conv.zero_()
                slot_state[1:5, 0] = 6
                slot_state[1, 0] = 2
                slot_state[1:5, 1] = 2
                slots.fill_(4)
                lengths.fill_(-1)
                heads.fill_(-1)
                rows = slice(1, 1 + batch)
                run(batch, 1, None, source_slots=source[rows], actual_bs_dev=count[1:])
                assert slots[rows].tolist() == [3, 1, 2, 4][:live] + [0] * (
                    batch - live
                )
                assert lengths[rows].tolist() == [0, 2, 0, 0][:live] + [0] * (
                    batch - live
                )
                assert heads[rows].tolist() == [2] * live + [0] * (batch - live)
                assert (state[1] == (6 if live else 0)).all()
                assert (state[5] == (9 if live >= 2 else 0)).all()
                assert (state[6] == (6 if live >= 3 else 0)).all()
                assert (state[4] == (6 if live >= 4 else 0)).all()

                # Reintroduce valid slots in padding to test the commit mask independently.
                slots[rows].copy_(source[rows])
                run(
                    batch,
                    1,
                    accepted[rows],
                    actual_bs_dev=count[1:],
                    mask_zero_counts=True,
                )
                assert slot_state[3].tolist() == ([3, 5] if live else [6, 2])
                assert slot_state[1].tolist() == ([0, 0] if live >= 2 else [2, 2])
                assert (state[5] == (13 if live >= 2 else 0)).all()
                if live >= 2:
                    assert torch.equal(conv[5], ring[0, 1, :3].T)
                else:
                    assert not conv.any()
                if live < 3:
                    assert slot_state[2].tolist() == [6, 2]
                    assert not state[6].any() and not conv[6].any()

        accepted[1] = 0
        slot_state[3].zero_()
        lengths[1] = 0
        run(1, 1, accepted[1:2], mask_zero_counts=True)
        assert slot_state[3, 0] == 0
        run(1, 1, accepted[1:2], mask_zero_counts=False)
        assert slot_state[3, 0] == 1

    # Keep the stride in i32 while the last element offset exceeds its range.
    if torch.cuda.mem_get_info()[0] >= 17 * (1 << 30):
        stride = (1 << 30) + 16
        far = torch.empty(2 * stride + 1, device="cuda", dtype=slots.dtype)[::stride]
        far.copy_(source[1:4])
        with assert_no_triton_compile(gdn_retained_round_select_kernel):
            run(3, 1, None, source_slots=far)
        assert slots[1:4].tolist() == [3, 1, 2]
