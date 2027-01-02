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

"""Correctness coverage for Qwen GDN ReplaySSM accepted-prefix commits."""

from contextlib import ExitStack

import pytest
import tokenspeed_kernel.ops.attention.gdn.triton as gdn_triton
import torch
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    gdn_l2norm,
    torch_gdn_recurrence,
)
from tokenspeed_kernel.ops.attention.gdn import (
    GdnRetainedReplay,
    gdn_decode_mtp,
    gdn_replay_commit,
    gdn_retained_commit,
    gdn_retained_conv_update,
    gdn_retained_conv_writeback,
    gdn_retained_replay_supported,
    gdn_retained_round,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chain_verify import (
    gdn_chain_verify_kernel,
)
from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
    gdn_retained_commit_kernel,
    gdn_retained_round_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import (
    assert_no_cute_compile,
    assert_no_triton_compile,
    compiled_kernels,
    kernel_supported,
)

_STATE_TOLERANCES = {
    torch.bfloat16: {"rtol": 2e-2, "atol": 1e-3},
    torch.float16: {"rtol": 1e-3, "atol": 1e-6},
    torch.float32: {"rtol": 1e-5, "atol": 1e-6},
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize(
    "state_dtype,far_slot,far_checkpoint,verify_width,capacity,initial_accept,geometry,offsets",
    [
        (torch.float32, False, False, 1, 16, 1, (2, 1, 2, 32, 24), (0, 0)),
        (torch.bfloat16, False, False, 1, 16, 1, (2, 1, 2, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 28, 3, (2, 1, 2, 32, 24), (0, 0)),
        (torch.float32, True, False, 4, 28, 3, (2, 1, 2, 32, 24), (0, 0)),
        (torch.float32, True, False, 3, 24, 3, (2, 1, 2, 64, 64), (0, 0)),
        (torch.float32, False, False, 2, 16, 2, (2, 1, 2, 64, 64), (1, 0)),
        (torch.float32, False, True, 3, 16, 2, (2, 1, 2, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 16, 4, (8, 8, 24, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 16, 4, (8, 16, 48, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 16, 4, (8, 16, 32, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 16, 3, (8, 2, 6, 128, 128), (1, 1)),
        (torch.float32, True, False, 4, 16, 4, (4, 2, 4, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 16, 4, (128, 8, 24, 128, 128), (0, 0)),
        (torch.float32, False, False, 4, 32, 4, (8, 8, 24, 128, 128), (0, 0)),
        (torch.float32, False, False, 6, 32, 6, (8, 8, 24, 128, 128), (0, 0)),
        (torch.float32, False, False, 8, 32, 8, (8, 8, 24, 128, 128), (0, 0)),
        (torch.float32, False, False, 8, 32, 7, (32, 8, 24, 128, 128), (1, 0)),
        (torch.float32, False, False, 4, 16, 3, (2, 1, 2, 256, 256), (0, 0)),
        (torch.float16, False, False, 4, 16, 3, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 3, 24, 2, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 3, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, False, True, 4, 16, 3, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, True, False, 4, 16, 4, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, True, False, 4, 28, 3, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 6, 16, 6, (8, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 6, 32, 6, (32, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 8, 16, 8, (8, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 8, 32, 8, (32, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 8, 32, 7, (64, 8, 24, 128, 128), (1, 1)),
        (torch.bfloat16, False, False, 8, 40, 7, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 2, 16, 2, (8, 16, 48, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 4, (8, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 4, (8, 16, 48, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 4, (32, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 4, (32, 8, 24, 128, 128), (1, 0)),
        (torch.bfloat16, True, False, 4, 16, 4, (32, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 3, (64, 8, 24, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 4, 16, 4, (64, 8, 24, 128, 128), (1, 0)),
        (torch.bfloat16, False, False, 4, 16, 4, (64, 8, 24, 128, 128), (0, 1)),
        (torch.bfloat16, False, False, 4, 16, 4, (128, 8, 24, 128, 128), (0, 0)),
        # Chains wider than 16 tokens, where the chunked tree verify holds them (gfx950).
        (torch.bfloat16, False, False, 17, 68, 16, (2, 1, 2, 128, 128), (0, 0)),
        (torch.float32, False, False, 24, 72, 5, (2, 1, 2, 32, 24), (0, 0)),
        (torch.bfloat16, False, False, 32, 96, 31, (2, 1, 2, 128, 128), (0, 0)),
        (torch.bfloat16, False, False, 32, 64, 1, (32, 8, 24, 128, 128), (0, 0)),
    ],
)
def test_gdn_retained_history_matches_recurrence_across_rounds(
    state_dtype,
    far_slot,
    far_checkpoint,
    verify_width,
    capacity,
    initial_accept,
    geometry,
    offsets,
):
    if not gdn_retained_replay_supported(
        torch.bfloat16,
        state_dtype=state_dtype,
        verify_width=verify_width,
        num_householder=1,
        decay_lower_bound=None,
    ):
        pytest.skip(f"no retained verify of {verify_width} tokens on this platform")
    batch_size, heads, value_heads, key_dim, value_dim = geometry
    record_offset, value_offset = offsets
    full_rounds = (capacity - initial_accept - verify_width) // verify_width
    check_gate_alignment = (
        state_dtype == torch.bfloat16 and verify_width == 4 and capacity == 16
    )
    record_width = heads * key_dim + value_heads * (value_dim + 1)
    slot_stride = capacity * record_width
    last_slot = (1 << 31) // slot_stride + 1 if far_slot else batch_size
    slot_count = last_slot + 2
    if far_slot and torch.cuda.mem_get_info()[0] < slot_count * slot_stride * 4 + 2**26:
        pytest.skip("requires room for a record offset above 2**31 FP32 elements")
    records = torch.empty(
        slot_count * slot_stride + record_offset, device="cuda", dtype=torch.float32
    )[record_offset:].view(1, slot_count, capacity, record_width)
    if far_slot:
        slots = torch.arange(batch_size, device="cuda")
        slots[0] = last_slot
    else:
        slots = torch.arange(1, batch_size + 1, device="cuda")
    previous_rows = torch.arange(batch_size, device="cuda", dtype=torch.int32)
    previous_lengths = torch.zeros((2, batch_size), device="cuda", dtype=torch.int32)
    generator = torch.Generator(device="cuda").manual_seed(2718)
    base = (
        torch.randn(
            (batch_size + 1, value_heads, value_dim, key_dim),
            device="cuda",
            generator=generator,
        )
        * 0.02
    )
    base = base.to(state_dtype)
    if far_checkpoint:
        page_stride = (1 << 31) + value_heads * value_dim * key_dim
        storage_elements = batch_size * page_stride + base[0].numel()
        if (
            torch.cuda.mem_get_info()[0]
            < storage_elements * base.element_size() + 2**26
        ):
            pytest.skip("requires room for a checkpoint offset above 2**31 elements")
        padded_base = torch.empty_strided(
            base.shape,
            (page_stride, *base.stride()[1:]),
            device=base.device,
            dtype=state_dtype,
        )
        padded_base.copy_(base)
        base = padded_base
    reference = base[1:].float().clone()
    pages = torch.arange(1, batch_size + 1, device="cuda", dtype=torch.int32)
    state_addresses = torch.tensor([base.data_ptr()], device="cuda", dtype=torch.uint64)
    state_strides = torch.tensor([base.stride(0)], device="cuda", dtype=torch.int64)
    A_log = torch.full((value_heads,), -3.0, device="cuda")
    dt_bias = torch.zeros_like(A_log)
    mask = torch.ones(batch_size, device="cuda", dtype=torch.bool)
    selection = torch.empty(batch_size + 1, device="cuda", dtype=torch.int32)

    def verify(batch, accepted, *, scale, pad_last=False):
        def inputs(heads, dim):
            return (
                torch.randn(
                    (batch, verify_width, heads, dim),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=generator,
                )
                * 0.2
            )

        q, k, v = (
            inputs(heads, key_dim),
            inputs(heads, key_dim),
            inputs(value_heads, value_dim),
        )
        if value_offset:
            storage = v.new_empty(v.numel() + value_offset)
            v = storage[value_offset:].view(v.shape).copy_(v)
        a, b = inputs(value_heads, 1).squeeze(-1), inputs(value_heads, 1).squeeze(-1)
        if check_gate_alignment and batch == 1:
            # Projection views can start at a two-byte offset after warmup.
            a, b = (
                gate.new_empty(gate.numel() + 1)[1:].view(gate.shape).copy_(gate)
                for gate in (a, b)
            )
        checkpoint_pages = pages[:batch]
        replay_rows = previous_rows[:batch]
        if pad_last:
            checkpoint_pages = checkpoint_pages.clone()
            checkpoint_pages[-1] = -1
            replay_rows = replay_rows.clone()
            replay_rows[-1] = torch.iinfo(replay_rows.dtype).max
            padded_records = records[0, slots[batch - 1]].clone()
        actual = gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=base,
            initial_state_indices=checkpoint_pages,
            scale=scale,
            tree_ancestors=None,
            pending_replay=GdnRetainedReplay(
                records[0], slots[:batch], replay_rows, previous_lengths
            ),
            num_householder=1,
            decay_lower_bound=None,
        )
        default_scale = key_dim**-0.5
        expected_scale = default_scale if scale is None else scale
        expected, states = torch_gdn_recurrence(
            gdn_l2norm(q.float(), 1e-6),
            gdn_l2norm(k.float(), 1e-6),
            v,
            gdn_gate(a.float(), dt_bias, A_log),
            b.float().sigmoid(),
            reference[:batch],
            scale=expected_scale,
            parents=None,
            compute_dtype=torch.float32,
        )
        if pad_last:
            expected[-1].zero_()
            torch.testing.assert_close(
                records[0, slots[batch - 1]],
                padded_records,
                atol=0,
                rtol=0,
                equal_nan=True,
            )
        torch.testing.assert_close(
            actual,
            expected.to(actual.dtype),
            rtol=1e-2,
            atol=2e-4 * abs(expected_scale) / default_scale,
        )
        if accepted:
            reference[:batch].copy_(states[:, accepted - 1])
            previous_lengths[0, :batch].add_(accepted)

    def materialize(batch):
        gdn_retained_commit(
            records,
            slots=slots[:batch],
            lengths=previous_lengths[0, :batch],
            state_addresses=state_addresses,
            state_row_strides=state_strides,
            read_indices=pages[None, :batch],
            write_indices=pages[None, :batch],
            request_mask=mask[:batch],
            request_workspace=selection[: batch + 1],
            geometry=(heads, value_heads, key_dim, value_dim),
            state_dtype=base.dtype,
        )

    # Compile using the same layouts before checking that live counts do not
    # create a new binary. A zero-record fold leaves the dense base intact.
    materialize(batch_size)
    before = base.clone()
    if batch_size > 2:
        # Compile the small launch tier before sweeping from the wide tier.
        verify(1, 0, scale=None)
    # CuTe tiers depend on the SM count, so one row fewer can select another tier
    # than the full batch. Warm them all, as serving does, and leave that batch
    # size unseen until the no-compile check.
    cute_retained = kernel_supported("cute_dsl_gdn_decode_mtp_retained")
    with kernel_warmup(enabled=check_gate_alignment or cute_retained):
        verify(batch_size, initial_accept, scale=None)
    platform = current_platform()
    full_wave_batch = 6 * platform.sm_count // value_heads
    rolling_wave_batch = 11 * platform.sm_count // value_heads
    if (
        check_gate_alignment
        and platform.arch_version == ArchVersion(10, 3)
        and full_wave_batch < batch_size <= rolling_wave_batch
        and record_offset == value_offset == 0
    ):
        verify(batch_size, 0, scale=-0.125)
        verify(batch_size, 0, scale=2.0**-40)
    with ExitStack() as stack:
        stack.enter_context(
            assert_no_triton_compile(
                gdn_triton._gdn_tree_verify_chunked_kernel,
                gdn_chain_verify_kernel,
                gdn_retained_commit_kernel,
            )
        )
        if cute_retained:
            stack.enter_context(assert_no_cute_compile())
        if batch_size > 2:
            verify(batch_size - 1, 0, scale=None)
        if (
            check_gate_alignment
            and platform.arch_version == ArchVersion(10, 3)
            and 1 < full_wave_batch < batch_size
        ):
            verify(full_wave_batch, 0, scale=None)
            verify(full_wave_batch + 1, 0, scale=None)
        for _ in range(full_rounds):
            verify(1, verify_width, scale=None)
        if state_dtype == torch.float32 and capacity == 16:
            # Cover signed gains and very small scales with live history.
            verify(batch_size, 0, scale=-0.125)
            verify(batch_size, 0, scale=2.0**-40)
        # Verify different live history lengths in the same launch.
        if batch_size > 2:
            verify(batch_size, 0, scale=None, pad_last=True)
        verify(batch_size, 1, scale=None)
        torch.testing.assert_close(base, before, atol=0, rtol=0)
        materialize(1)
    if state_dtype == torch.float32:
        torch.testing.assert_close(base[1], reference[0], atol=6e-6, rtol=2e-4)
    else:
        actual = base[1]
        expected = reference[0].to(state_dtype)
        if state_dtype == torch.bfloat16:
            # Replay can round to either adjacent BF16 value at a midpoint.
            neighbor = torch.nextafter(expected, actual)
            expected = torch.where(actual == neighbor, neighbor, expected)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=6e-3)
    torch.testing.assert_close(base[2:], before[2:], atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_retained_verify_takes_explicit_singleton_householder_axes():
    """num_householder=1 accepts k, v and b with an explicit size-1
    Householder axis; retained verify reads them as the classic layout."""
    width, capacity, heads, dim = 4, 16, 2, 128
    if not gdn_retained_replay_supported(
        torch.bfloat16,
        state_dtype=torch.bfloat16,
        verify_width=width,
        num_householder=1,
        decay_lower_bound=None,
    ):
        pytest.skip(f"no retained verify of {width} tokens on this platform")
    generator = torch.Generator(device="cuda").manual_seed(31)

    def randn(*shape):
        return (
            torch.randn(shape, device="cuda", generator=generator).to(torch.bfloat16)
            * 0.2
        )

    q, k, v = (
        randn(1, width, heads, dim),
        randn(1, width, heads, dim),
        randn(1, width, heads, dim),
    )
    a, b = randn(1, width, heads), randn(1, width, heads)
    base = randn(2, heads, dim, dim) * 0.1
    records = torch.zeros((2, capacity, heads * dim + heads * (dim + 1)), device="cuda")
    A_log = torch.full((heads,), -3.0, device="cuda")

    def verify(k, v, b):
        state, arena = base.clone(), records.clone()
        out = gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=torch.zeros_like(A_log),
            b=b,
            initial_state=state,
            initial_state_indices=torch.ones(1, device="cuda", dtype=torch.int32),
            scale=None,
            tree_ancestors=None,
            pending_replay=GdnRetainedReplay(
                arena,
                torch.ones(1, device="cuda", dtype=torch.int64),
                torch.zeros(1, device="cuda", dtype=torch.int32),
                torch.zeros((2, 1), device="cuda", dtype=torch.int32),
            ),
            num_householder=1,
            decay_lower_bound=None,
        )
        return out, arena

    classic = verify(k, v, b)
    explicit = verify(k.unsqueeze(-2), v.unsqueeze(-2), b.unsqueeze(-1))
    for got, want in zip(explicit, classic, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_retained_round_reuses_kernels_for_different_batch_sizes():
    def round_state(batch, *, far_pages):
        width, capacity, taps, dim, channels = 4, 9, 3, 96, 288
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int64)
        slot_state = torch.zeros((batch + 2, 2), device="cuda", dtype=torch.int32)
        slot_state[1 : batch + 1, 0] = 3
        slot_state[1 : batch + 1, 1] = 7
        # The second row's previous history needs folding to make room.
        if batch > 1:
            slot_state[2, 0] = 6
            slot_state[2, 1] = 3
        read = torch.ones((1, batch + 31), device="cuda", dtype=torch.int32)[:, :batch]
        write = torch.empty_like(read, memory_format=torch.contiguous_format)
        write[0].copy_(slots + 1)
        stopped = torch.zeros(batch + 2, device="cuda", dtype=torch.bool)
        stopped[-2] = True
        reqs = slots.to(torch.int32)
        accepted = torch.full_like(reqs, 2)
        lengths = torch.empty_like(reqs)
        heads = torch.empty_like(reqs)
        page_count = batch + 2
        page_span = dim * dim + channels * taps
        # The last recurrent and convolution pages are past int32 element offsets.
        stride = 2**29 + page_span if far_pages else page_span
        if far_pages:
            assert (page_count - 1) * stride > 2**31
        storage = torch.empty(
            (page_count - 1) * stride + page_span, device="cuda", dtype=torch.bfloat16
        )
        states = storage.as_strided(
            (page_count, 1, dim, dim), (stride, dim * dim, dim, 1)
        )
        conv = storage.as_strided(
            (page_count, channels, taps), (stride, taps, 1), storage_offset=dim * dim
        )
        states[1].fill_(3)
        conv.zero_()
        records = torch.zeros(1, batch + 2, capacity, 2 * dim + 1, device="cuda")
        # A zero log decay and keys and corrections of 1/8 give exact sums
        # even in the partial tiles at the edges of the page.
        records[..., :-1] = 0.125
        ring = torch.ones(
            1, batch + 2, width + taps, channels, device="cuda", dtype=torch.bfloat16
        )

        def address(tensor):
            return torch.tensor([tensor.data_ptr()], device="cuda", dtype=torch.uint64)

        args = dict(
            slot_state=slot_state,
            slots=slots,
            write_pages=write,
            request_slots=reqs,
            prepared_lengths=lengths,
            prepared_heads=heads,
            state_addresses=address(states),
            state_strides=torch.tensor([states.stride(0)], device="cuda"),
            conv_addresses=address(conv),
            conv_strides=torch.tensor([conv.stride()], device="cuda"),
            group_indices=torch.zeros(1, device="cuda", dtype=torch.int64),
            geometry=(1, 1, dim, dim),
            state_dtype=states.dtype,
            verify_width=width,
            taps=taps,
        )
        gdn_retained_round(
            records, ring, read_pages=read, stopped=None, accepted=None, **args
        )
        gdn_retained_round(
            records, ring, read_pages=write, stopped=stopped, accepted=accepted, **args
        )
        return lengths, slot_state, states, conv

    round_state(1, far_pages=False)
    with assert_no_triton_compile(gdn_retained_round_kernel):
        lengths, slot_state, states, conv = round_state(3, far_pages=True)
    assert lengths.tolist() == [3, 0, 3]
    assert slot_state[1:4].tolist() == [[5, 2], [2, 5], [0, 0]]
    # Copy, fold six records on overflow, and fold five on acceptance.
    for page, folded in ((2, 0), (3, 6), (4, 5)):
        expected = torch.full_like(states[page], 3 + folded / 64)
        torch.testing.assert_close(states[page], expected, atol=0, rtol=0)
    torch.testing.assert_close(conv[:4], torch.zeros_like(conv[:4]))
    torch.testing.assert_close(conv[4], torch.ones_like(conv[4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("width", [4, 17])
def test_retained_convolution_seeds_and_writes_back_a_far_page(width):
    channels, taps = 32, 3
    page_stride = 2**30 + 64
    storage = torch.empty(
        2 * page_stride + channels * taps, device="cuda", dtype=torch.bfloat16
    )
    conv_state = storage.as_strided((3, channels, taps), (page_stride, 1, channels))
    generator = torch.Generator(device="cuda").manual_seed(4103)
    initial = torch.randn(channels, taps, device="cuda", generator=generator).bfloat16()
    raw = torch.randn(width, channels, device="cuda", generator=generator).bfloat16()
    weights = torch.randn(
        channels, taps + 1, device="cuda", generator=generator
    ).bfloat16()
    conv_state[1].zero_()
    conv_state[2].copy_(initial)
    ring = torch.empty((1, 3, taps + width, channels), device="cuda", dtype=raw.dtype)
    slots = torch.tensor([1], device="cuda", dtype=torch.int64)
    page = torch.tensor([2], device="cuda", dtype=torch.int32)
    actual = gdn_retained_conv_update(
        raw,
        weights,
        conv_state=conv_state,
        ring=ring[0],
        heads=torch.zeros_like(page),
        slots=slots,
        read_indices=page,
        write_indices=page,
        query_start_loc=torch.tensor([0, width], device="cuda", dtype=torch.int32),
        verify_width=width,
        activation="silu",
        bias=None,
    )
    inputs = torch.cat((initial.T, raw))
    expected = torch.nn.functional.conv1d(
        inputs.T[None].float(), weights[:, None].float(), groups=channels
    )
    expected = torch.nn.functional.silu(expected[0].T).to(raw.dtype)
    torch.testing.assert_close(actual, expected, rtol=8e-3, atol=1e-4)
    torch.testing.assert_close(conv_state[2], initial, atol=0, rtol=0)

    accepted = 2
    gdn_retained_conv_writeback(
        ring,
        slots=slots,
        heads=torch.tensor([taps + accepted + 1], device="cuda", dtype=torch.int32),
        pages=page[None],
        selected=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        conv_addresses=torch.tensor(
            [conv_state.data_ptr()], device="cuda", dtype=torch.uint64
        ),
        conv_strides=torch.tensor(
            [conv_state.stride()], device="cuda", dtype=torch.int64
        ),
        group_indices=torch.zeros(1, device="cuda", dtype=torch.int64),
        taps=taps,
    )
    torch.testing.assert_close(
        conv_state[2], inputs[accepted : accepted + taps].T, atol=0, rtol=0
    )
    torch.testing.assert_close(conv_state[1], torch.zeros_like(initial), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("capacity", [16, 24])
def test_retained_commit_graph_folds_selected_pages_across_layers(capacity):
    layers, pages, batch = 2, 9, 4
    heads, value_heads, dim = 1, 2, 128
    state_elements = value_heads * dim * dim
    width = heads * dim + value_heads * (dim + 1)
    generator = torch.Generator(device="cuda").manual_seed(1618)
    storage = (
        torch.randn(
            (layers, pages, state_elements + 2), device="cuda", generator=generator
        )
        .mul_(0.02)
        .to(torch.bfloat16)
    )
    # The state view starts off alignment and has padding between pages.
    states = storage[..., 1:-1].view(layers, pages, value_heads, dim, dim)
    before = storage.clone()
    records = torch.randn(
        (layers, batch + 1, capacity, width), device="cuda", generator=generator
    ).mul_(0.03)
    records[..., -value_heads:] -= 0.2
    slots = torch.tensor([4, 3, 2, 1], device="cuda", dtype=torch.int64)
    lengths = torch.tensor([0, capacity, 7, 4], device="cuda", dtype=torch.int32)
    reads = torch.tensor([[1, 2, 3, 0], [4, 0, 2, 3]], device="cuda", dtype=torch.int32)
    writes = torch.tensor(
        [[5, 6, 7, 8], [8, 7, 6, -1]], device="cuda", dtype=torch.int32
    )
    addresses = torch.tensor(
        [layer.data_ptr() for layer in states], device="cuda", dtype=torch.uint64
    )
    strides = torch.full((layers,), states.stride(1), device="cuda", dtype=torch.int64)
    mask = torch.zeros(batch, device="cuda", dtype=torch.bool)
    workspace = torch.empty(batch + 1, device="cuda", dtype=torch.int32)

    def commit():
        gdn_retained_commit(
            records,
            slots=slots,
            lengths=lengths,
            state_addresses=addresses,
            state_row_strides=strides,
            read_indices=reads,
            write_indices=writes,
            request_mask=mask,
            request_workspace=workspace,
            geometry=(heads, value_heads, dim, dim),
            state_dtype=states.dtype,
        )

    commit()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit()
    graph.replay()
    torch.testing.assert_close(storage, before, rtol=0, atol=0)

    selected = [True, True, False, True]
    mask.copy_(torch.tensor(selected, device="cuda"))
    graph.replay()

    expected = before.clone()
    expected_states = expected[..., 1:-1].view_as(states)
    written = torch.zeros((layers, pages), device="cuda", dtype=torch.bool)
    for layer, (sources, destinations) in enumerate(
        zip(reads.tolist(), writes.tolist(), strict=True)
    ):
        for slot, length, source, destination, keep in zip(
            slots.tolist(),
            lengths.tolist(),
            sources,
            destinations,
            selected,
            strict=True,
        ):
            if not keep or destination <= 0:
                continue
            state = expected_states[layer, source].float()
            if source == 0:
                state.zero_()
            for record in records[layer, slot, :length]:
                key = record[:dim]
                correction = record[dim:-value_heads].view(value_heads, dim)
                decay = record[-value_heads:].exp()
                state = state * decay[:, None, None] + correction[..., None] * key
            expected_states[layer, destination].copy_(state)
            written[layer, destination] = True

    torch.testing.assert_close(states, expected_states, rtol=2e-2, atol=1e-4)
    torch.testing.assert_close(storage[~written], before[~written], rtol=0, atol=0)
    torch.testing.assert_close(storage[..., 0], before[..., 0], rtol=0, atol=0)
    torch.testing.assert_close(storage[..., -1], before[..., -1], rtol=0, atol=0)


def test_gdn_replay_commit_registration_stays_portable():
    spec = KernelRegistry.get().get_by_name("triton_gdn_replay_commit")

    assert spec is not None
    assert spec.solution == "triton"
    assert spec.capability.vendors == frozenset({"nvidia", "amd"})


def _reference_states(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial: torch.Tensor,
    accepted: torch.Tensor,
) -> torch.Tensor:
    """The K-last state after each request's accepted prefix; FP32 arithmetic."""
    key = gdn_l2norm(k.float(), 1e-6)
    _, states = torch_gdn_recurrence(
        key,
        key,
        v,
        gdn_gate(a.float(), dt_bias.float(), A_log.float()),
        torch.sigmoid(b.float()),
        initial,
        scale=1.0,
        parents=None,
        compute_dtype=torch.float32,
    )
    final = initial.float().clone()
    for batch, count in enumerate(accepted.clamp(max=k.shape[1]).tolist()):
        if count > 0:
            final[batch] = states[batch, count - 1]
    return final


def _inputs(
    device: str,
    state_dtype: torch.dtype,
    *,
    head_k_dim: int = 32,
    head_v_dim: int = 24,
    pool_size: int = 20,
):
    torch.manual_seed(17)
    batch, draft_tokens = 4, 4
    num_k_heads, num_v_heads = 2, 4
    input_dtype = torch.float16 if state_dtype == torch.float16 else torch.bfloat16
    k = torch.randn(
        batch,
        draft_tokens,
        num_k_heads,
        head_k_dim,
        device=device,
        dtype=input_dtype,
    )
    v = torch.randn(
        batch,
        draft_tokens,
        num_v_heads,
        head_v_dim,
        device=device,
        dtype=input_dtype,
    )
    a = torch.randn(
        batch,
        draft_tokens,
        num_v_heads,
        device=device,
        dtype=input_dtype,
    )
    b = torch.randn_like(a)
    A_log = torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
    pool = (
        torch.randn(
            pool_size,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device=device,
            dtype=state_dtype,
        )
        * 0.02
    )
    read = torch.tensor([1, 2, 3, 4], device=device, dtype=torch.int32)
    write = torch.tensor([8, 9, 10, 11], device=device, dtype=torch.int32)
    accepted = torch.tensor([0, 1, 3, 4], device=device, dtype=torch.int32)
    return k, v, a, b, A_log, dt_bias, pool, read, write, accepted


def _replay(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    pool: torch.Tensor,
    read: torch.Tensor,
    write: torch.Tensor,
    accepted: torch.Tensor,
    *,
    rows_aligned: bool,
    verify_window: int | None = None,
) -> None:
    """Pack one layer into the same layer-major API used by the runtime."""
    batch, draft_tokens, num_k_heads, head_k_dim = k.shape
    num_v_heads, head_v_dim = v.shape[2:]
    payload = torch.cat(
        (
            k.reshape(batch, draft_tokens, -1),
            v.reshape(batch, draft_tokens, -1),
            a,
            b,
        ),
        dim=-1,
    ).reshape(1, batch * draft_tokens, -1)
    gdn_replay_commit(
        payload,
        torch.stack((A_log, dt_bias)).unsqueeze(0),
        state_addresses=torch.tensor(
            [pool.data_ptr()], dtype=torch.uint64, device=pool.device
        ),
        state_row_strides=torch.tensor(
            [pool.stride(0)], dtype=torch.int64, device=pool.device
        ),
        read_indices=read.unsqueeze(0),
        write_indices=write.unsqueeze(0),
        accepted_length=accepted,
        draft_token_num=draft_tokens,
        verify_window=verify_window,
        geometry=(num_k_heads, num_v_heads, head_k_dim, head_v_dim),
        state_dtype=pool.dtype,
        solution="triton",
        rows_aligned=rows_aligned,
        request_mask=None,
        selected_requests=None,
        num_householder=1,
        decay_lower_bound=None,
    )


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("head_dims", [(32, 24), (33, 65), (128, 65), (128, 128)])
def test_gdn_replay_commit_matches_accepted_prefix_reference(
    device: str,
    state_dtype: torch.dtype,
    head_dims: tuple[int, int],
    require,
):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device,
        state_dtype,
        head_k_dim=head_dims[0],
        head_v_dim=head_dims[1],
    )
    expected = _reference_states(
        k, v, a, b, A_log, dt_bias, pool[read.long()], accepted
    )
    original = pool.clone()

    _replay(
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        pool,
        read,
        write,
        accepted,
        rows_aligned=False,
    )

    torch.testing.assert_close(
        pool[write.long()].float(),
        expected.to(state_dtype).float(),
        **_STATE_TOLERANCES[state_dtype],
    )
    torch.testing.assert_close(pool[read.long()], original[read.long()])
    untouched = torch.tensor(
        [i for i in range(pool.shape[0]) if i not in set(write.tolist())],
        device=device,
    )
    torch.testing.assert_close(pool[untouched], original[untouched])


def _record_ring_gate(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record each decision of the pipelined-replay gate in the returned list."""
    gate = gdn_triton._ring_replay_supported
    taken = []

    def recording_gate(*args):
        taken.append(gate(*args))
        return taken[-1]

    monkeypatch.setattr(gdn_triton, "_ring_replay_supported", recording_gate)
    return taken


@pytest.mark.parametrize("edges", [False, True])
@pytest.mark.parametrize("head_v_dim", [64, 128])
@pytest.mark.parametrize("accepted_list", [[0, 1, 3, 4], [4, 4, 4, 4], [2, 0, 1, 3]])
def test_gdn_replay_commit_ring_matches_reference_kernel_bitwise(
    device: str,
    head_v_dim: int,
    accepted_list: list[int],
    edges: bool,
    monkeypatch,
    require,
):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    if not current_platform().is_nvidia:
        pytest.skip("the pipelined replay is NVIDIA-only")
    k, v, a, b, A_log, dt_bias, pool, read, write, _ = _inputs(
        device, torch.bfloat16, head_k_dim=128, head_v_dim=head_v_dim
    )
    accepted = torch.tensor(accepted_list, device=device, dtype=torch.int32)
    if edges:
        read[0] = -1  # A fresh request: the masked state copy zero-fills.
        write[1] = read[1]  # An in-place commit.
        write[-1] = -1  # CUDA graph padding must not store.
        for row, length in enumerate(accepted_list):
            for tensor in (k, v, a, b):
                tensor[row, length:] = float("nan")  # Rejected tokens.
    # A store to page -1 would land in the leading guard row.
    guarded = torch.cat((torch.randn_like(pool[:1]), pool))
    taken = _record_ring_gate(monkeypatch)
    pools = []
    for rows_aligned in (False, True):
        out = guarded.clone()
        _replay(
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out[1:],
            read,
            write,
            accepted,
            rows_aligned=rows_aligned,
        )
        pools.append(out)

    assert taken == [True]
    assert torch.equal(pools[0].view(torch.int16), pools[1].view(torch.int16))
    assert torch.equal(pools[1][0], guarded[0])


@pytest.mark.parametrize("window", [4, 8, 16, 32])
def test_gdn_replay_commit_picks_the_kernel_from_the_verify_window(
    device: str, window: int, monkeypatch, require
):
    """A narrower verify's replay (4 rows per request of a ``window``-row
    verify) asks the pipelined-kernel gate about the window, not its rows: it
    takes the kernel the window's replay takes (on NVIDIA the pipelined one up
    to 8 tokens, the per-tile one past them), so serving compiles no other,
    and replays the accepted prefix all the same."""
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device, torch.bfloat16, head_k_dim=128, head_v_dim=128
    )
    expected = _reference_states(
        k, v, a, b, A_log, dt_bias, pool[read.long()], accepted
    )
    gate = gdn_triton._ring_replay_supported
    asked = []

    def recording_gate(payload, tokens, *args):
        asked.append(tokens)
        return gate(payload, tokens, *args)

    monkeypatch.setattr(gdn_triton, "_ring_replay_supported", recording_gate)
    _replay(
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        pool,
        read,
        write,
        accepted,
        rows_aligned=True,
        verify_window=window,
    )

    assert asked == [window]
    torch.testing.assert_close(
        pool[write.long()].float(),
        expected.to(torch.bfloat16).float(),
        **_STATE_TOLERANCES[torch.bfloat16],
    )
    with pytest.raises(ValueError, match="below draft_token_num"):
        _replay(
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            pool,
            read,
            write,
            accepted,
            rows_aligned=True,
            verify_window=3,
        )


def test_gdn_replay_commit_ring_skips_float16_payload(
    device: str, monkeypatch, require
):
    """The pipelined kernel stages value rows as raw BF16, so an FP16 payload
    over a BF16 state pool keeps the per-tile kernel despite aligned rows."""
    require("attention", "gdn_replay_commit", "triton", torch.float16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device, torch.bfloat16, head_k_dim=128, head_v_dim=128
    )
    k, v, a, b = (tensor.half() for tensor in (k, v, a, b))
    expected = _reference_states(
        k, v, a, b, A_log, dt_bias, pool[read.long()], accepted
    )
    taken = _record_ring_gate(monkeypatch)
    pools = []
    for rows_aligned in (False, True):
        out = pool.clone()
        _replay(
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            out,
            read,
            write,
            accepted,
            rows_aligned=rows_aligned,
        )
        pools.append(out)

    assert taken == [False]
    assert torch.equal(pools[0].view(torch.int16), pools[1].view(torch.int16))
    torch.testing.assert_close(
        pools[1][write.long()].float(),
        expected.to(torch.bfloat16).float(),
        **_STATE_TOLERANCES[torch.bfloat16],
    )


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("storage_offset", [1, 4])
def test_gdn_replay_commit_preserves_unaligned_pool_padding(
    device: str, state_dtype: torch.dtype, storage_offset: int, require
):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device, state_dtype, head_k_dim=128, head_v_dim=65
    )
    row_elements = pool[0].numel()
    stride = row_elements + 1
    backing = torch.randn(
        pool.shape[0] * stride + storage_offset, device=device, dtype=state_dtype
    )
    padded_pool = torch.as_strided(
        backing,
        pool.shape,
        (stride, pool.stride(1), pool.stride(2), 1),
        storage_offset=storage_offset,
    )
    padded_pool.copy_(pool)
    write[1] = read[1]  # Cover in-place replay as well as separate destinations.
    accepted[0], accepted[-1] = -2, 9
    expected = _reference_states(
        k, v, a, b, A_log, dt_bias, padded_pool[read.long()], accepted
    )
    original = backing.clone()

    _replay(
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        padded_pool,
        read,
        write,
        accepted,
        rows_aligned=False,
    )

    torch.testing.assert_close(
        padded_pool[write.long()].float(),
        expected.to(state_dtype).float(),
        **_STATE_TOLERANCES[state_dtype],
    )
    written = torch.zeros_like(backing, dtype=torch.bool)
    for row in write.tolist():
        start = storage_offset + row * stride
        written[start : start + row_elements] = True
    torch.testing.assert_close(backing[~written], original[~written], rtol=0, atol=0)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gdn_replay_commit_reuses_shared_chunks_without_reading_rejected_tokens(
    device: str, state_dtype: torch.dtype, require
):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, _ = _inputs(
        device, state_dtype, head_k_dim=128, head_v_dim=65
    )
    draft_tokens = 19
    k, v, a, b = (
        torch.randn(
            tensor.shape[0],
            draft_tokens,
            *tensor.shape[2:],
            device=device,
            dtype=tensor.dtype,
        )
        for tensor in (k, v, a, b)
    )
    accepted = torch.tensor([0, 1, 9, 23], dtype=torch.int32, device=device)
    k[:, 1, 0] = 0
    a[:, 0, 0] = 128  # Exercise the linear softplus branch.
    b[:, 0, 0] = -128
    for row, length in enumerate(accepted.tolist()):
        for tensor in (k, v, a, b):
            tensor[row, length:] = float("nan")
    expected = _reference_states(
        k, v, a, b, A_log, dt_bias, pool[read.long()], accepted
    )

    _replay(k, v, a, b, A_log, dt_bias, pool, read, write, accepted, rows_aligned=False)

    torch.testing.assert_close(
        pool[write.long()].float(),
        expected.to(state_dtype).float(),
        **_STATE_TOLERANCES[state_dtype],
    )


@pytest.mark.parametrize(
    ("state_dtype", "rows_aligned"),
    [(torch.bfloat16, False), (torch.float32, False), (torch.bfloat16, True)],
)
@pytest.mark.parametrize("masked", [False, True])
def test_gdn_replay_commit_batch_window_and_capacity_do_not_recompile(
    device: str,
    state_dtype: torch.dtype,
    rows_aligned: bool,
    monkeypatch: pytest.MonkeyPatch,
    require,
    masked: bool,
):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    if rows_aligned and not current_platform().is_nvidia:
        pytest.skip("the pipelined replay is NVIDIA-only")
    taken = _record_ring_gate(monkeypatch)
    H, HV, K, V = 2, 4, 128, 128
    width = H * K + HV * V + 2 * HV
    # Aligned BF16 rows take the pipelined kernel, which covers up to 8 tokens.
    # Read from the module: another test may reload it, replacing its kernels.
    kernel, longest_window = (
        (gdn_triton._gdn_replay_commit_ring_kernel, 8)
        if rows_aligned
        else (gdn_triton._gdn_replay_commit_kernel, 16)
    )

    def commit(batch: int, tokens: int, capacity: int, layers: int):
        payload = torch.randn(
            layers, capacity, width, dtype=torch.bfloat16, device=device
        )
        pool = torch.zeros(
            layers, batch * 2, HV, V, K, dtype=state_dtype, device=device
        )
        read = torch.arange(batch, dtype=torch.int32, device=device).repeat(layers, 1)
        gdn_replay_commit(
            payload,
            torch.zeros(layers, 2, HV, device=device),
            state_addresses=torch.tensor(
                [pool[layer].data_ptr() for layer in range(layers)],
                dtype=torch.uint64,
                device=device,
            ),
            state_row_strides=torch.full(
                (layers,), HV * V * K, dtype=torch.int64, device=device
            ),
            read_indices=read,
            write_indices=read + batch,
            accepted_length=torch.full(
                (batch,), tokens, dtype=torch.int32, device=device
            ),
            draft_token_num=tokens,
            geometry=(H, HV, K, V),
            state_dtype=pool.dtype,
            solution="triton",
            rows_aligned=rows_aligned,
            request_mask=(
                torch.ones(batch, device=device, dtype=torch.bool) if masked else None
            ),
            selected_requests=None,
            num_householder=1,
            decay_lower_bound=None,
        )
        torch.cuda.synchronize()

    kernel.device_caches.clear()
    commit(batch=1, tokens=1, capacity=7, layers=2)
    # With the cache cleared, a compiled binary shows the warm-up launched it.
    assert len(compiled_kernels(kernel)) == 1
    with assert_no_triton_compile(kernel, gdn_triton._gdn_selected_requests):
        commit(batch=4, tokens=3, capacity=13, layers=3)
        commit(batch=17, tokens=longest_window, capacity=281, layers=1)
    # Each call took the kernel watched above.
    assert taken == ([True] * 3 if rows_aligned else [])


@pytest.mark.parametrize("batch", [16, 32, 64])
@pytest.mark.parametrize(
    ("state_dtype", "rows_aligned"),
    [(torch.bfloat16, False), (torch.float32, False), (torch.bfloat16, True)],
)
def test_gdn_replay_commit_tp4_graph_refresh(
    device: str,
    batch: int,
    state_dtype: torch.dtype,
    rows_aligned: bool,
    monkeypatch: pytest.MonkeyPatch,
    require,
):
    """TP4 head grouping preserves state as graph acceptance and padding change.

    With aligned BF16 rows this geometry (three value heads per key head, two
    layers) takes the pipelined kernel, replayed from a CUDA graph.
    """
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    if rows_aligned and not current_platform().is_nvidia:
        pytest.skip("the pipelined replay is NVIDIA-only")
    taken = _record_ring_gate(monkeypatch)
    torch.manual_seed(3109)
    layers, tokens, H, HV, K, V = 2, 4, 4, 12, 128, 128
    width = H * K + HV * V + 2 * HV
    payload = torch.randn(
        layers, batch * tokens, width, device=device, dtype=torch.bfloat16
    )
    original_payload = payload.clone()
    parameters = torch.randn(layers, 2, HV, device=device) * 0.1
    pool = (
        torch.randn(layers, batch * 2 + 3, HV, V, K, device=device, dtype=state_dtype)
        * 0.02
    )
    read = torch.arange(1, batch + 1, device=device, dtype=torch.int32).repeat(
        layers, 1
    )
    read[1].copy_(read[1].roll(1))
    read[:, 0] = -1
    write = torch.arange(
        batch + 1, batch * 2 + 1, device=device, dtype=torch.int32
    ).repeat(layers, 1)
    write[:, 1] = read[:, 1]  # Each in-place row belongs to only one request.
    write[:, -1] = -1
    accepted = torch.arange(batch, device=device, dtype=torch.int32) % (tokens + 1)
    addresses = torch.tensor(
        [pool[layer].data_ptr() for layer in range(layers)],
        device=device,
        dtype=torch.uint64,
    )
    strides = torch.full((layers,), pool.stride(1), device=device, dtype=torch.int64)

    def commit():
        gdn_replay_commit(
            payload,
            parameters,
            state_addresses=addresses,
            state_row_strides=strides,
            read_indices=read,
            write_indices=write,
            accepted_length=accepted,
            draft_token_num=tokens,
            geometry=(H, HV, K, V),
            state_dtype=state_dtype,
            solution="triton",
            rows_aligned=rows_aligned,
            request_mask=None,
            selected_requests=None,
            num_householder=1,
            decay_lower_bound=None,
        )

    commit()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit()

    packed = payload.view(layers, batch, tokens, width)
    for offset in (0, 1):
        accepted.copy_((torch.arange(batch, device=device) + offset) % (tokens + 1))
        payload.copy_(original_payload)
        rejected = torch.arange(tokens, device=device)[None, :] >= accepted[:, None]
        packed[:, rejected] = float("nan")
        original = pool.clone()
        expected = []
        for layer in range(layers):
            initial = original[layer, read[layer].clamp_min(0).long()].clone()
            initial[read[layer] < 0] = 0
            expected.append(
                _reference_states(
                    packed[layer, :, :, : H * K].reshape(batch, tokens, H, K),
                    packed[layer, :, :, H * K : H * K + HV * V].reshape(
                        batch, tokens, HV, V
                    ),
                    packed[layer, :, :, H * K + HV * V : -HV],
                    packed[layer, :, :, -HV:],
                    parameters[layer, 0],
                    parameters[layer, 1],
                    initial,
                    accepted,
                )
            )

        graph.replay()
        torch.cuda.synchronize()

        for layer in range(layers):
            live = write[layer] >= 0
            torch.testing.assert_close(
                pool[layer, write[layer, live].long()].float(),
                expected[layer][live].to(state_dtype).float(),
                **_STATE_TOLERANCES[state_dtype],
            )
            written = torch.zeros(pool.shape[1], device=device, dtype=torch.bool)
            written[write[layer, live].long()] = True
            torch.testing.assert_close(
                pool[layer, ~written], original[layer, ~written], rtol=0, atol=0
            )
    # The eager call and the capture asked the gate; the replays reuse them.
    assert taken == ([True] * 2 if rows_aligned else [])


def test_gdn_replay_commit_ignores_rejected_suffix(device: str, require):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device, torch.float32
    )
    baseline = pool.clone()
    changed = pool.clone()

    _replay(
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        baseline,
        read,
        write,
        accepted,
        rows_aligned=False,
    )

    k_changed, v_changed, a_changed, b_changed = (
        tensor.clone() for tensor in (k, v, a, b)
    )
    for row, length in enumerate(accepted.tolist()):
        k_changed[row, length:].normal_(mean=3.0, std=0.5)
        v_changed[row, length:].normal_(mean=-3.0, std=0.5)
        a_changed[row, length:].fill_(2.0)
        b_changed[row, length:].fill_(-2.0)
    _replay(
        k_changed,
        v_changed,
        a_changed,
        b_changed,
        A_log,
        dt_bias,
        changed,
        read,
        write,
        accepted,
        rows_aligned=False,
    )

    torch.testing.assert_close(changed[write.long()], baseline[write.long()])


def test_gdn_replay_commit_handles_fresh_and_padding_rows(device: str, require):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device, torch.float32
    )
    read[0] = -1  # A fresh request starts from the logical zero state.
    write[-1] = -1  # CUDA graph padding must not write any pool row.
    accepted[0] = 2
    expected_initial = pool[read.clamp_min(0).long()].clone()
    expected_initial[0].zero_()
    expected = _reference_states(k, v, a, b, A_log, dt_bias, expected_initial, accepted)
    original = pool.clone()

    _replay(
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        pool,
        read,
        write,
        accepted,
        rows_aligned=False,
    )

    torch.testing.assert_close(
        pool[write[:-1].long()].float(),
        expected[:-1].float(),
        rtol=2e-2,
        atol=3e-2,
    )
    # The padded request's original destination remains untouched.
    torch.testing.assert_close(pool[11], original[11])


def test_gdn_replay_commit_matches_flashinfer_qwen_geometry(device: str, require):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    require("attention", "gdn_decode_mtp", "flashinfer", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, _, accepted = _inputs(
        device,
        torch.float32,
        head_k_dim=128,
        head_v_dim=128,
        pool_size=32,
    )
    batch, draft_tokens = k.shape[:2]
    accepted = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    scratch_rows = torch.arange(
        8,
        8 + batch * draft_tokens,
        device=device,
        dtype=torch.int32,
    ).view(batch, draft_tokens)
    write = torch.arange(24, 24 + batch, device=device, dtype=torch.int32)
    flashinfer_pool = pool.clone()
    replay_pool = pool.clone()

    # Query affects only attention output, not the state recurrence, so K is a
    # sufficient query input for this state-only cross-backend comparison.
    gdn_decode_mtp(
        k,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=flashinfer_pool,
        initial_state_indices=read,
        output_state_indices=scratch_rows,
        disable_state_update=False,
        use_qk_l2norm=True,
        solution="flashinfer",
        tree_ancestors=None,
        pending_replay=None,
        num_householder=1,
        decay_lower_bound=None,
    )
    _replay(
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        replay_pool,
        read,
        write,
        accepted,
        rows_aligned=False,
    )
    expected = torch.stack(
        [flashinfer_pool[scratch_rows[row, accepted[row] - 1]] for row in range(batch)]
    )
    torch.testing.assert_close(
        replay_pool[write.long()], expected, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("head_dims", [(32, 24), (128, 128)])
def test_gdn_replay_commit_replays_disjoint_layer_pools_in_one_launch(
    device: str, require, head_dims: tuple[int, int]
):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    k, v, a, b, A_log, dt_bias, pool, read, write, accepted = _inputs(
        device,
        torch.float32,
        head_k_dim=head_dims[0],
        head_v_dim=head_dims[1],
    )
    batch, draft_tokens, num_k_heads, head_k_dim = k.shape
    num_v_heads, head_v_dim = v.shape[2:]
    num_layers = 3
    key_width = num_k_heads * head_k_dim
    value_width = num_v_heads * head_v_dim
    payload_width = key_width + value_width + 2 * num_v_heads
    payload = torch.empty(
        num_layers,
        batch * draft_tokens,
        payload_width,
        dtype=k.dtype,
        device=device,
    )
    parameters = torch.empty(
        num_layers, 2, num_v_heads, dtype=torch.float32, device=device
    )
    pools = []
    reads = []
    writes = []
    expected = []
    for layer in range(num_layers):
        layer_k = (k.float() + layer * 0.05).to(k.dtype)
        layer_v = (v.float() - layer * 0.04).to(v.dtype)
        layer_a = (a.float() + layer * 0.03).to(a.dtype)
        layer_b = (b.float() - layer * 0.02).to(b.dtype)
        layer_A_log = A_log + layer * 0.01
        layer_dt_bias = dt_bias - layer * 0.01
        state_row_elements = pool[0].numel()
        state_row_stride = state_row_elements + 17 + layer
        state_backing = torch.empty(
            pool.shape[0] * state_row_stride,
            dtype=pool.dtype,
            device=device,
        )
        layer_pool = torch.as_strided(
            state_backing,
            size=pool.shape,
            stride=(
                state_row_stride,
                head_v_dim * head_k_dim,
                head_k_dim,
                1,
            ),
        )
        layer_pool.copy_(pool + layer * 0.005)
        layer_read = (read + layer).remainder(6) + 1
        layer_write = write + layer

        packed = payload[layer]
        packed[:, :key_width].copy_(layer_k.reshape(batch * draft_tokens, -1))
        packed[:, key_width : key_width + value_width].copy_(
            layer_v.reshape(batch * draft_tokens, -1)
        )
        packed[:, key_width + value_width : -num_v_heads].copy_(
            layer_a.reshape(batch * draft_tokens, -1)
        )
        packed[:, -num_v_heads:].copy_(layer_b.reshape(batch * draft_tokens, -1))
        parameters[layer, 0].copy_(layer_A_log)
        parameters[layer, 1].copy_(layer_dt_bias)
        expected.append(
            _reference_states(
                layer_k,
                layer_v,
                layer_a,
                layer_b,
                layer_A_log,
                layer_dt_bias,
                layer_pool[layer_read.long()],
                accepted,
            )
        )
        pools.append(layer_pool)
        reads.append(layer_read)
        writes.append(layer_write)

    state_addresses = torch.tensor(
        [layer_pool.data_ptr() for layer_pool in pools],
        dtype=torch.uint64,
        device=device,
    )
    state_row_strides = torch.tensor(
        [layer_pool.stride(0) for layer_pool in pools],
        dtype=torch.int64,
        device=device,
    )
    gdn_replay_commit(
        payload,
        parameters,
        state_addresses=state_addresses,
        state_row_strides=state_row_strides,
        read_indices=torch.stack(reads),
        write_indices=torch.stack(writes),
        accepted_length=accepted,
        draft_token_num=draft_tokens,
        geometry=(num_k_heads, num_v_heads, head_k_dim, head_v_dim),
        state_dtype=torch.float32,
        solution="triton",
        rows_aligned=False,
        request_mask=None,
        selected_requests=None,
        num_householder=1,
        decay_lower_bound=None,
    )

    for layer_pool, layer_write, layer_expected in zip(pools, writes, expected):
        torch.testing.assert_close(
            layer_pool[layer_write.long()],
            layer_expected,
            rtol=2e-2,
            atol=3e-2,
        )


def test_gdn_replay_commit_batch_heads_exceed_grid_z_limit(device: str, require):
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    torch.manual_seed(23)
    batch, draft_tokens, num_k_heads, num_v_heads = 8200, 2, 2, 8
    head_k_dim, head_v_dim = 32, 16
    assert batch * num_v_heads > 65535
    k = torch.randn(batch, draft_tokens, num_k_heads, head_k_dim, device=device)
    v = torch.randn(batch, draft_tokens, num_v_heads, head_v_dim, device=device)
    k, v = k.bfloat16(), v.bfloat16()
    a = torch.randn(batch, draft_tokens, num_v_heads, device=device).bfloat16()
    b = torch.randn_like(a)
    A_log = torch.randn(num_v_heads, device=device) * 0.1
    dt_bias = torch.randn(num_v_heads, device=device) * 0.1
    pool = torch.randn(
        2 * batch, num_v_heads, head_v_dim, head_k_dim, device=device
    ).mul_(0.02)
    read = torch.arange(batch, device=device, dtype=torch.int32)
    write = read + batch
    accepted = torch.randint(0, draft_tokens + 1, (batch,), device=device)
    accepted = accepted.to(torch.int32)
    expected = _reference_states(
        k, v, a, b, A_log, dt_bias, pool[read.long()], accepted
    )

    _replay(k, v, a, b, A_log, dt_bias, pool, read, write, accepted, rows_aligned=False)

    torch.testing.assert_close(pool[write.long()], expected, rtol=2e-2, atol=3e-2)


def test_gdn_replay_commit_layer_offsets_beyond_int32(device: str, require):
    """Qwen3.8 TP1 payload [48 layers, 88 x 64 rows, 8288]: the last layer's base
    is past 2**31 elements and must commit like a payload holding only it."""
    require("attention", "gdn_replay_commit", "triton", torch.bfloat16, "q")
    L, H, HV, K, V, T, B, rows = 48, 16, 48, 128, 128, 64, 2, 88 * 64
    width = H * K + HV * V + 2 * HV
    assert (L - 1) * rows * width > 2**31
    gen = torch.Generator(device=device).manual_seed(0)
    payload = torch.empty(L, rows, width, dtype=torch.bfloat16, device=device)
    payload[:, : B * T] = torch.randn(
        L, B * T, width, generator=gen, device=device
    ).bfloat16()
    parameters = torch.randn(L, 2, HV, generator=gen, device=device)
    pools = torch.randn(L, 4, HV, V, K, generator=gen, device=device) * 0.1
    initial = pools.clone()

    def commit(payload, parameters, pools):
        layers = payload.shape[0]
        gdn_replay_commit(
            payload,
            parameters,
            state_addresses=torch.tensor(
                [pools[i].data_ptr() for i in range(layers)],
                dtype=torch.uint64,
                device=device,
            ),
            state_row_strides=torch.full(
                (layers,), HV * V * K, dtype=torch.int64, device=device
            ),
            read_indices=torch.tensor(
                [[0, 1]] * layers, dtype=torch.int32, device=device
            ),
            write_indices=torch.tensor(
                [[2, 3]] * layers, dtype=torch.int32, device=device
            ),
            accepted_length=torch.tensor([5, 7], dtype=torch.int32, device=device),
            draft_token_num=T,
            geometry=(H, HV, K, V),
            state_dtype=torch.float32,
            solution="triton",
            rows_aligned=False,
            request_mask=None,
            selected_requests=None,
            num_householder=1,
            decay_lower_bound=None,
        )

    commit(payload, parameters, pools)
    last = initial[L - 1 :].clone()
    commit(payload[L - 1 :, : B * T].contiguous(), parameters[L - 1 :], last)
    assert torch.equal(pools[L - 1, 2:4], last[0, 2:4])


@pytest.mark.parametrize("rows_aligned", [False, True])
@pytest.mark.parametrize("precompacted", [False, True])
def test_selected_replay_skips_unselected_state_reads(
    device, rows_aligned, precompacted
):
    layers = 3
    k, v, a, b, A, bias, pool, read, write, accepted = _inputs(
        device, torch.bfloat16, head_k_dim=128, head_v_dim=128
    )
    payload = torch.cat((k.flatten(2), v.flatten(2), a, b), -1).reshape(
        1, -1, k.shape[2] * 128 + v.shape[2] * 128 + 2 * v.shape[2]
    )
    payload = payload.repeat(layers, 1, 1)
    pools = [pool.clone() for _ in range(layers)]
    mask = torch.tensor([True, False, True, False], device=device)
    selection = (
        torch.tensor([0, 2, 0, 0, 2], device=device, dtype=torch.int32)
        if precompacted
        else None
    )
    expected = _reference_states(k, v, a, b, A, bias, pool[read.long()], accepted)
    original = pool.clone()
    # These pages must never be dereferenced, even in an empty materialization.
    read = torch.where(mask, read, 2**30)
    write = torch.where(mask, write, 2**30)
    parameters = torch.stack((A, bias))[None].repeat(layers, 1, 1)
    args = dict(
        state_row_strides=torch.tensor(
            [pool.stride(0)] * layers, device=device, dtype=torch.int64
        ),
        read_indices=read[None].repeat(layers, 1),
        write_indices=write[None].repeat(layers, 1),
        accepted_length=accepted,
        request_mask=None if precompacted else mask,
        selected_requests=selection,
        draft_token_num=4,
        geometry=(k.shape[2], v.shape[2], 128, 128),
        state_dtype=torch.bfloat16,
        rows_aligned=rows_aligned,
    )
    gdn_replay_commit(
        payload,
        parameters,
        state_addresses=torch.tensor(
            [state.data_ptr() for state in pools], device=device, dtype=torch.uint64
        ),
        **args,
        num_householder=1,
        decay_lower_bound=None,
    )
    original[write[mask].long()] = expected[mask].bfloat16()
    for state in pools:
        torch.testing.assert_close(state, original, rtol=2e-2, atol=1e-3)
    mask.zero_()
    if selection is not None:
        selection[-1].zero_()
    gdn_replay_commit(
        payload,
        parameters,
        state_addresses=torch.zeros(layers, device=device, dtype=torch.uint64),
        **args,
        num_householder=1,
        decay_lower_bound=None,
    )
    for state in pools:
        torch.testing.assert_close(state, original, rtol=2e-2, atol=1e-3)


@pytest.mark.skipif(
    not kernel_supported("cute_dsl_gdn_decode_mtp_retained"),
    reason="requires Blackwell CuTe DSL retained GDN kernel",
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_retained_cute_dsl_selection_and_edge_cases(state_dtype: torch.dtype):
    """Verify Blackwell BF16/FP32 CuTe DSL selection, fallbacks, warmup, and B=8/B=128 sweeps."""
    sig = format_signature(
        q=dense_tensor_format(torch.bfloat16),
        k=dense_tensor_format(torch.bfloat16),
        v=dense_tensor_format(torch.bfloat16),
    )
    base_traits = {
        "state_dtype": state_dtype,
        "verify_tokens": 4,
        "head_dim": 128,
        "value_head_dim": 128,
        "history_capacity_32": True,
        "dense_chain_rows": True,
        "aligned_tma_state": True,
        "aligned_qk": True,
        "supported_gate_params": True,
    }
    for tokens in (2, 3, 4, 5, 6, 7, 8):
        selected = select_kernel(
            "attention",
            "gdn_decode_mtp_retained",
            sig,
            traits={**base_traits, "verify_tokens": tokens},
        )
        assert selected.name == "cute_dsl_gdn_decode_mtp_retained"

    for fallback_override in (
        {"state_dtype": torch.float16},
        {"verify_tokens": 9},
        {"head_dim": 64, "value_head_dim": 64},
        {"history_capacity_32": False},
        {"dense_chain_rows": False},
        {"aligned_tma_state": False},
        {"aligned_qk": False},
        {"supported_gate_params": False},
    ):
        selected = select_kernel(
            "attention",
            "gdn_decode_mtp_retained",
            sig,
            traits={**base_traits, **fallback_override},
        )
        assert selected.name == "triton_gdn_decode_mtp_retained"

    # Warmup from a single large batch must cover both launch tiers without
    # recompiling when serving sweeps across B=1, B=8, and B=128. Also cover
    # use_qk_l2norm=False/True, empty batch, and parity with solution="triton".
    from tokenspeed_kernel.ops.attention.gdn._cute_dsl import retained_chain

    retained_chain._COMPILED.clear()
    platform = current_platform()
    H, HV, D, T, capacity = 8, 24, 128, 4, 16
    large_batch = max(6 * platform.sm_count // HV + 2, 128)
    width = H * D + HV * (D + 1)
    gen = torch.Generator(device="cuda").manual_seed(919)

    def make_inputs(batch: int, history_len: int = 0):
        q = (
            torch.randn(
                (batch, T, H, D), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        k = (
            torch.randn(
                (batch, T, H, D), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        v = (
            torch.randn(
                (batch, T, HV, D), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        a = (
            torch.randn(
                (batch, T, HV), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        b = (
            torch.randn(
                (batch, T, HV), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        A_log = torch.full((HV,), -3.0, device="cuda")
        dt_bias = torch.zeros_like(A_log)
        state = (
            torch.randn((max(batch, 1) + 1, HV, D, D), device="cuda", generator=gen)
            * 0.02
        ).to(state_dtype)
        indices = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        records = (
            torch.randn(
                (max(batch, 1) + 2, capacity, width),
                device="cuda",
                dtype=torch.float32,
                generator=gen,
            )
            * 0.05
        )
        records[..., -HV:] -= 0.2
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int64)
        prev_rows = torch.arange(batch, device="cuda", dtype=torch.int32)
        prev_lens = torch.full(
            (2, max(batch, 1)), history_len, device="cuda", dtype=torch.int32
        )
        replay = GdnRetainedReplay(records, slots, prev_rows, prev_lens)
        return q, k, v, A_log, a, dt_bias, b, state, indices, replay

    # Empty batch check.
    q0, k0, v0, A_log0, a0, dt0, b0, st0, idx0, rep0 = make_inputs(0)
    out0 = gdn_decode_mtp(
        q0,
        k0,
        v0,
        A_log=A_log0,
        a=a0,
        dt_bias=dt0,
        b=b0,
        initial_state=st0,
        initial_state_indices=idx0,
        use_qk_l2norm=False,
        tree_ancestors=None,
        pending_replay=rep0,
        num_householder=1,
        decay_lower_bound=None,
    )
    assert out0.shape == (0, T, HV, D)

    # Single large-batch warmup for both use_qk_l2norm settings, then sweep
    # B=1, B=8, and B=128 across history lengths with zero new compilations.
    qL, kL, vL, A_logL, aL, dtL, bL, stL, idxL, repL = make_inputs(large_batch)
    for norm_flag in (False, True):
        with kernel_warmup(enabled=True):
            out_large = gdn_decode_mtp(
                qL,
                kL,
                vL,
                A_log=A_logL,
                a=aL,
                dt_bias=dtL,
                b=bL,
                initial_state=stL,
                initial_state_indices=idxL,
                use_qk_l2norm=norm_flag,
                tree_ancestors=None,
                pending_replay=repL,
                num_householder=1,
                decay_lower_bound=None,
            )
        assert out_large.shape == (large_batch, T, HV, D)

    for sweep_batch, hist_len, norm_flag in (
        (1, 0, False),
        (8, 8, True),
        (128, 8, True),
        (128, 12, True),
    ):
        qs, ks, vs, A_logs, as_, dts, bs, sts, idxs, reps = make_inputs(
            sweep_batch, history_len=hist_len
        )
        reps_triton = GdnRetainedReplay(
            reps.records.clone(), reps.slots, reps.previous_rows, reps.previous_lengths
        )
        with assert_no_cute_compile():
            out_cute = gdn_decode_mtp(
                qs,
                ks,
                vs,
                A_log=A_logs,
                a=as_,
                dt_bias=dts,
                b=bs,
                initial_state=sts,
                initial_state_indices=idxs,
                use_qk_l2norm=norm_flag,
                tree_ancestors=None,
                pending_replay=reps,
                num_householder=1,
                decay_lower_bound=None,
            )
        out_triton = gdn_decode_mtp(
            qs,
            ks,
            vs,
            A_log=A_logs,
            a=as_,
            dt_bias=dts,
            b=bs,
            initial_state=sts,
            initial_state_indices=idxs,
            use_qk_l2norm=norm_flag,
            tree_ancestors=None,
            pending_replay=reps_triton,
            solution="triton",
            num_householder=1,
            decay_lower_bound=None,
        )
        if hist_len == 0:
            q_ref = gdn_l2norm(qs.float(), 1e-6) if norm_flag else qs.float()
            k_ref = gdn_l2norm(ks.float(), 1e-6) if norm_flag else ks.float()
            expected, _ = torch_gdn_recurrence(
                q_ref,
                k_ref,
                vs,
                gdn_gate(as_.float(), dts, A_logs),
                bs.float().sigmoid(),
                sts[1:].float(),
                scale=D**-0.5,
                parents=None,
                compute_dtype=torch.float32,
            )
            torch.testing.assert_close(
                out_cute, expected.to(out_cute.dtype), rtol=1e-2, atol=2e-4
            )
        torch.testing.assert_close(out_cute, out_triton, rtol=1e-2, atol=2e-4)
        torch.testing.assert_close(
            reps.records[1 : sweep_batch + 1, : hist_len + T],
            reps_triton.records[1 : sweep_batch + 1, : hist_len + T],
            rtol=1e-2,
            atol=5e-4,
        )


@pytest.mark.skipif(
    not kernel_supported("cute_dsl_gdn_decode_mtp_retained"),
    reason="requires Blackwell CuTe DSL retained GDN kernel",
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_retained_cute_dsl_wide_window_and_cap32_bucketing(
    state_dtype: torch.dtype,
):
    """Verify static (max_tokens=8, max_hist=32) covers T=5..8 and cap<=32 with zero recompiles."""
    from tokenspeed_kernel.ops.attention.gdn._cute_dsl import retained_chain

    retained_chain._COMPILED.clear()
    platform = current_platform()
    H, HV, D = 8, 24, 128
    large_batch = max(6 * platform.sm_count // HV + 2, 128)
    width = H * D + HV * (D + 1)
    gen = torch.Generator(device="cuda").manual_seed(1423)

    def run_pair(
        batch: int, tokens: int, capacity: int, hist_len: int, norm_flag: bool
    ):
        q = (
            torch.randn(
                (batch, tokens, H, D),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.2
        )
        k = (
            torch.randn(
                (batch, tokens, H, D),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.2
        )
        v = (
            torch.randn(
                (batch, tokens, HV, D),
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.2
        )
        a = (
            torch.randn(
                (batch, tokens, HV), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        b = (
            torch.randn(
                (batch, tokens, HV), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.2
        )
        A_log = torch.full((HV,), -3.0, device="cuda")
        dt_bias = torch.zeros_like(A_log)
        state = (
            torch.randn((batch + 1, HV, D, D), device="cuda", generator=gen) * 0.02
        ).to(state_dtype)
        indices = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        records = (
            torch.randn(
                (batch + 2, capacity, width),
                device="cuda",
                dtype=torch.float32,
                generator=gen,
            )
            * 0.04
        )
        records[..., -HV:] -= 0.2
        slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int64)
        prev_rows = torch.arange(batch, device="cuda", dtype=torch.int32)
        prev_lens = torch.full((2, batch), hist_len, device="cuda", dtype=torch.int32)
        rep_cute = GdnRetainedReplay(records, slots, prev_rows, prev_lens)
        rep_triton = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)
        out_cute = gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=state,
            initial_state_indices=indices,
            use_qk_l2norm=norm_flag,
            tree_ancestors=None,
            pending_replay=rep_cute,
            num_householder=1,
            decay_lower_bound=None,
        )
        out_triton = gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=state,
            initial_state_indices=indices,
            use_qk_l2norm=norm_flag,
            tree_ancestors=None,
            pending_replay=rep_triton,
            solution="triton",
            num_householder=1,
            decay_lower_bound=None,
        )
        return out_cute, out_triton, rep_cute.records, rep_triton.records

    # Warm all tiers of static bucket (max_tokens=8, max_hist=32) once.
    with kernel_warmup(enabled=True):
        run_pair(large_batch, tokens=8, capacity=32, hist_len=24, norm_flag=True)

    # Varying T in {5, 6, 7, 8}, capacity in {24, 32}, batch in {8, 32, 128},
    # and history length across all 4 chunks (0, 12, 20, 24) must not recompile.
    with assert_no_cute_compile():
        for batch, tokens, capacity, hist_len in (
            (8, 6, 24, 18),
            (8, 8, 32, 24),
            (32, 6, 32, 20),
            (32, 8, 32, 12),
            (128, 6, 32, 24),
            (128, 8, 32, 24),
            (8, 5, 24, 0),
            (8, 7, 32, 25),
        ):
            out_cute, out_triton, rec_cute, rec_triton = run_pair(
                batch, tokens, capacity, hist_len, norm_flag=True
            )
            torch.testing.assert_close(out_cute, out_triton, rtol=1e-2, atol=3e-4)
            torch.testing.assert_close(
                rec_cute[1 : batch + 1, : hist_len + tokens],
                rec_triton[1 : batch + 1, : hist_len + tokens],
                rtol=1e-2,
                atol=5e-4,
            )


@pytest.mark.skipif(
    not kernel_supported("cute_dsl_gdn_decode_mtp_retained"),
    reason="requires Blackwell CuTe DSL retained GDN kernel",
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_retained_cute_dsl_extreme_gates_int64_padding_and_expanded_state(
    state_dtype: torch.dtype,
):
    """Cover extreme log-gate suffix sums, int64 INT64_MIN padding, and stride-0 state fallback."""
    B, T, H, HV, D, capacity = 2, 4, 2, 4, 128, 16
    width = H * D + HV * (D + 1)
    gen = torch.Generator(device="cuda").manual_seed(2029)
    q = torch.randn((B, T, H, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    k = torch.randn((B, T, H, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    v = torch.randn((B, T, HV, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    a = torch.randn((B, T, HV), device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn((B, T, HV), device="cuda", dtype=torch.bfloat16, generator=gen)
    A_log = torch.full((HV,), -3.0, device="cuda")
    dt_bias = torch.zeros_like(A_log)
    state = (torch.randn((B + 1, HV, D, D), device="cuda", generator=gen) * 0.02).to(
        state_dtype
    )

    # 1. Extreme log gates [-1e8, -1.0]: exclusive suffix must give exp(-1.0)
    #    for record 0 rather than cancelling suf - g_val to 0.0.
    records = torch.randn((B + 2, capacity, width), device="cuda", generator=gen) * 0.05
    records[1, 0, -HV:] = -1e8
    records[1, 1, -HV:] = -1.0
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int64)
    prev_rows = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    prev_lens = torch.tensor([[2, 0], [0, 0]], device="cuda", dtype=torch.int32)

    # 2. Row 1 uses INT64_MIN (low 32 bits == 0) as a padded int64 page index
    #    with a live slot; verify must zero its output and leave slot 2 intact.
    indices = torch.tensor(
        [1, torch.iinfo(torch.int64).min], device="cuda", dtype=torch.int64
    )
    slot2_before = records[2].clone()
    rep_cute = GdnRetainedReplay(records, slots, prev_rows, prev_lens)
    rep_triton = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)

    out_cute = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=state,
        initial_state_indices=indices,
        tree_ancestors=None,
        pending_replay=rep_cute,
        num_householder=1,
        decay_lower_bound=None,
    )
    out_triton = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=state,
        initial_state_indices=indices,
        tree_ancestors=None,
        pending_replay=rep_triton,
        solution="triton",
        num_householder=1,
        decay_lower_bound=None,
    )
    torch.testing.assert_close(out_cute[0], out_triton[0], rtol=1e-2, atol=2e-4)
    assert out_cute[1].count_nonzero() == 0
    assert torch.equal(rep_cute.records[2], slot2_before)

    # 3. Zero-stride expanded read-only state must fall back cleanly to Triton.
    expanded_state = state[:1].expand(B + 1, HV, D, D)
    assert expanded_state.stride(0) == 0
    live_indices = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    rep_exp = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)
    rep_exp_ref = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)
    out_exp = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=expanded_state,
        initial_state_indices=live_indices,
        tree_ancestors=None,
        pending_replay=rep_exp,
        num_householder=1,
        decay_lower_bound=None,
    )
    out_exp_ref = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=expanded_state,
        initial_state_indices=live_indices,
        tree_ancestors=None,
        pending_replay=rep_exp_ref,
        solution="triton",
        num_householder=1,
        decay_lower_bound=None,
    )
    torch.testing.assert_close(out_exp, out_exp_ref, rtol=1e-2, atol=2e-4)

    # 4. Overflowing exp(A_log) * 0 softplus (A_log=89, a+dt_bias=-20) must
    #    clamp via fmax to -1e30 instead of producing NaN in outputs or records.
    a_nan = a.clone()
    a_nan[0, 1, :] = -20.0
    A_log_hi = torch.full((HV,), 89.0, device="cuda")
    rep_nan = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)
    out_nan = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log_hi,
        a=a_nan,
        dt_bias=dt_bias,
        b=b,
        initial_state=state,
        initial_state_indices=live_indices,
        tree_ancestors=None,
        pending_replay=rep_nan,
        num_householder=1,
        decay_lower_bound=None,
    )
    assert torch.isfinite(out_nan).all()
    assert torch.isfinite(rep_nan.records[1, : 2 + T]).all()

    # 5. FP64 gate parameters must fall back to Triton cleanly rather than raising.
    rep_fp64 = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)
    rep_fp64_ref = GdnRetainedReplay(records.clone(), slots, prev_rows, prev_lens)
    A_log_fp64 = A_log.double()
    out_fp64 = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log_fp64,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=state,
        initial_state_indices=live_indices,
        tree_ancestors=None,
        pending_replay=rep_fp64,
        num_householder=1,
        decay_lower_bound=None,
    )
    out_fp64_ref = gdn_decode_mtp(
        q,
        k,
        v,
        A_log=A_log_fp64,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=state,
        initial_state_indices=live_indices,
        tree_ancestors=None,
        pending_replay=rep_fp64_ref,
        solution="triton",
        num_householder=1,
        decay_lower_bound=None,
    )
    torch.testing.assert_close(out_fp64, out_fp64_ref, rtol=1e-2, atol=2e-4)

    # 6. CPU initial_state_indices must raise ValueError instead of reading host memory.
    with pytest.raises(ValueError, match="same CUDA device"):
        gdn_decode_mtp(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=state,
            initial_state_indices=live_indices.cpu(),
            tree_ancestors=None,
            pending_replay=GdnRetainedReplay(
                records.clone(), slots, prev_rows, prev_lens
            ),
            solution="cute_dsl",
            num_householder=1,
            decay_lower_bound=None,
        )

    # 7. Strided A_log or dt_bias must raise ValueError before dispatch,
    #    including on the FP32 T=6 chunked Triton fallback that skips the chain launcher.
    strided_A_log = torch.repeat_interleave(A_log, 2)[::2]
    assert not strided_A_log.is_contiguous()
    T6 = 6
    q6 = torch.randn((B, T6, H, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    k6 = torch.randn((B, T6, H, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    v6 = torch.randn((B, T6, HV, D), device="cuda", dtype=torch.bfloat16, generator=gen)
    a6 = torch.randn((B, T6, HV), device="cuda", dtype=torch.bfloat16, generator=gen)
    b6 = torch.randn((B, T6, HV), device="cuda", dtype=torch.bfloat16, generator=gen)
    with pytest.raises(ValueError, match="contiguous"):
        gdn_decode_mtp(
            q6,
            k6,
            v6,
            A_log=strided_A_log,
            a=a6,
            dt_bias=dt_bias,
            b=b6,
            initial_state=state.float(),
            initial_state_indices=live_indices,
            tree_ancestors=None,
            pending_replay=GdnRetainedReplay(
                records.clone(), slots, prev_rows, prev_lens
            ),
            solution="triton",
            num_householder=1,
            decay_lower_bound=None,
        )
