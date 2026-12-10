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

"""Segment-parallel CuTe KDA prefill against the recurrence and the serial chain."""

import pytest
import tokenspeed_kernel.ops.attention.kda.cute_dsl as cutedsl_op
import torch
from tokenspeed_kernel.ops.attention.kda import (
    KdaPrefillCapacity,
    _attention_format_signature,
    build_kda_prefill_plan,
    kda_paged_prefill,
    refresh_kda_prefill_plan,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.thirdparty.flashinfer.kda_plan import (
    SEQUENCE_SEGMENTS,
    _kda_segment_plan,
)
from tokenspeed_kernel.thirdparty.flashinfer.kda_segments import (
    _segment_chain_inputs,
    _segment_finish,
)
from utils import assert_no_cute_compile, assert_no_triton_compile

HEADS, DIM = 12, 128
SEGMENT_SCAN = "cutedsl_kda_nvidia_segment_paged_prefill"
SERIAL_CHAIN = "cutedsl_kda_nvidia_paged_prefill"


@pytest.fixture
def native_cuda():
    if not torch.cuda.is_available() or not cutedsl_op.cutedsl_kda_supported():
        pytest.skip("requires FlashInfer CuTe KDA")


def _inputs(lengths, extent):
    torch.manual_seed(7)
    q, k, g = (
        torch.randn(1, extent, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    v = torch.randn(1, extent, HEADS, DIM, device="cuda", dtype=torch.bfloat16) * 0.5
    beta = torch.randn(1, extent, HEADS, device="cuda", dtype=torch.bfloat16)
    live = sum(lengths)
    for tensor in (q, k, v, g, beta):
        tensor[:, live:].zero_()
    a_log = torch.randn(HEADS, device="cuda") * 0.25
    dt_bias = (torch.randn(HEADS, DIM, device="cuda") * 1.4 - 4.6).clamp(-9.0, -0.7)
    cpu = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    state = torch.randn(len(lengths), HEADS, DIM, DIM, device="cuda") * 0.05
    return (q, k, v, g, beta, a_log, dt_bias), state, cpu.cuda(), cpu


def _scan(inputs, state, bounds, cpu, *, capacity, plan, override):
    return kda_paged_prefill(
        *inputs,
        initial_state=state,
        cu_seqlens=bounds,
        cu_seqlens_cpu=cpu,
        capacity=capacity,
        plan=plan,
        plan_layer=0,
        lower_bound=-5.0,
        override=override,
        solution="cutedsl_kda",
        recurrent_layout="v_major",
    )


def _selected():
    probe = torch.empty(0, dtype=torch.bfloat16, device="meta")
    return select_kernel(
        "attention",
        "kda_paged_prefill",
        _attention_format_signature(q=probe, k=probe, v=probe),
        solution="cutedsl_kda",
    ).name


def _identity_scans(plan, sequences):
    # A plan with no segment slots has a one-column table and splits nothing.
    if plan.segment_slots == 0:
        return 0
    return plan.segment_table[SEQUENCE_SEGMENTS.value, sequences].item()


def _relative_error(result, reference):
    difference = torch.linalg.vector_norm(result.double() - reference.double())
    return (difference / torch.linalg.vector_norm(reference.double())).item()


@pytest.mark.parametrize(
    "lengths", [[2048], [3001], [8113], [6000, 2000], [2500, 700, 130]]
)
def test_segment_scan_matches_recurrence(native_cuda, lengths):
    """Split scans track the FP32 recurrence as closely as the serial chain."""
    from tokenspeed_kernel.numerics.torch.attention.kda import torch_kda_recurrent

    inputs, state, bounds, cpu = _inputs(lengths, sum(lengths))
    plan = build_kda_prefill_plan(bounds, heads=HEADS, layers=1)
    assert _selected() == SEGMENT_SCAN
    assert _identity_scans(plan, len(lengths)) > 0
    actual = _scan(inputs, state, bounds, cpu, capacity=None, plan=plan, override=None)
    serial = _scan(
        inputs, state, bounds, cpu, capacity=None, plan=plan, override=SERIAL_CHAIN
    )
    outputs, states = [], []
    for row, (start, end) in enumerate(zip(cpu[:-1].tolist(), cpu[1:].tolist())):
        out, final = torch_kda_recurrent(
            *(tensor[0, start:end] for tensor in inputs[:5]),
            state[row],
            *inputs[5:],
            output_dtype=torch.float32,
            lower_bound=-5.0,
            eps=1e-6,
        )
        outputs.append(out)
        states.append(final)
    reference_out, reference_state = torch.cat(outputs), torch.stack(states)
    for result, chain, reference in (
        (actual.out[0], serial.out[0], reference_out),
        (actual.final_state, serial.final_state, reference_state),
    ):
        error = _relative_error(result, reference)
        assert error < 1e-2
        assert error < 1.1 * _relative_error(chain, reference) + 1e-4


@pytest.mark.parametrize(
    ("capacity", "partitions"),
    [
        (8192, [[8192], [2049], [5000], [1], [4096]]),
        (7168, [[6000, 1000], [1, 7000], [3000, 3000], [64, 64]]),
    ],
)
def test_segment_scan_capacity_replay(native_cuda, capacity, partitions):
    """A captured split scan follows each forward's live bounds.

    The plan places segments from live bounds alone, so the replay equals an
    exact-length scan of the same batch bit for bit.
    """
    sequences = len(partitions[0])
    assert _selected() == SEGMENT_SCAN
    inputs, state, bounds, cpu = _inputs(partitions[0], capacity)
    plan = build_kda_prefill_plan(bounds, heads=HEADS, layers=1)
    assert _identity_scans(plan, sequences) > 0

    def run():
        return _scan(
            inputs,
            state,
            bounds,
            cpu,
            capacity=KdaPrefillCapacity(capacity, sequences),
            plan=plan,
            override=None,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    # Short exact scans take the serial chain; compile it before the guard.
    _scan(inputs, state, bounds, cpu, capacity=None, plan=None, override=SERIAL_CHAIN)
    kernels = (_kda_segment_plan, _segment_chain_inputs, _segment_finish)
    for lengths in partitions:
        live = sum(lengths)
        new_cpu = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
        cpu.copy_(new_cpu)
        bounds.copy_(new_cpu)
        for tensor in inputs[:5]:
            tensor.copy_(torch.randn_like(tensor) * 0.5)
            tensor[:, live:].zero_()
        exact = tuple(t[:, :live] for t in inputs[:5]) + inputs[5:]
        with assert_no_cute_compile(), assert_no_triton_compile(*kernels):
            refresh_kda_prefill_plan(bounds, plan)
            graph.replay()
            expected = _scan(
                exact, state, bounds, new_cpu, capacity=None, plan=None, override=None
            )
        serial = _scan(
            exact,
            state,
            bounds,
            new_cpu,
            capacity=None,
            plan=None,
            override=SERIAL_CHAIN,
        )
        torch.testing.assert_close(captured.out[:, :live], expected.out, rtol=0, atol=0)
        torch.testing.assert_close(
            captured.final_state, expected.final_state, rtol=0, atol=0
        )
        assert _relative_error(captured.out[:, :live], serial.out) < 1e-2
        assert _relative_error(captured.final_state, serial.final_state) < 1e-2


@pytest.mark.parametrize("lengths", [[2048] * 4, [1024] * 5, [3000] * 3])
def test_unsplittable_batch_runs_the_serial_chain(native_cuda, lengths):
    """A batch whose longest sequence no split shortens scans exactly as the serial chain."""
    inputs, state, bounds, cpu = _inputs(lengths, sum(lengths))
    plan = build_kda_prefill_plan(bounds, heads=HEADS, layers=1)
    assert _selected() == SEGMENT_SCAN
    assert _identity_scans(plan, len(lengths)) == 0
    actual = _scan(inputs, state, bounds, cpu, capacity=None, plan=plan, override=None)
    serial = _scan(
        inputs, state, bounds, cpu, capacity=None, plan=plan, override=SERIAL_CHAIN
    )
    torch.testing.assert_close(actual.out, serial.out, rtol=0, atol=0)
    torch.testing.assert_close(actual.final_state, serial.final_state, rtol=0, atol=0)


@pytest.mark.parametrize("override", [None, SERIAL_CHAIN])
def test_segment_finish_is_order_free_under_contention(native_cuda, override):
    """Graph replays beside a busy stream stay exact and never stall.

    Fixup CTAs wait for their segment's combine; work goes by arrival ticket,
    so a waiting CTA's combine is always claimed by a running one. A stalled
    wait traps (bounded by %globaltimer) instead of hanging the test.
    """
    capacity = 8192
    partitions = [[8192], [6001], [2049], [4096]]
    assert _selected() == SEGMENT_SCAN
    inputs, state, bounds, cpu = _inputs(partitions[0], capacity)
    plan = build_kda_prefill_plan(bounds, heads=HEADS, layers=1)
    assert _identity_scans(plan, 1) > 0

    def run():
        return _scan(
            inputs,
            state,
            bounds,
            cpu,
            capacity=KdaPrefillCapacity(capacity, 1),
            plan=plan,
            override=override,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    expected = []
    for lengths in partitions:
        cpu.copy_(torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0))
        bounds.copy_(cpu)
        refresh_kda_prefill_plan(bounds, plan)
        graph.replay()
        live = sum(lengths)
        expected.append((captured.out[:, :live].clone(), captured.final_state.clone()))
    busy = torch.cuda.Stream()
    with torch.cuda.stream(busy):
        left = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for replay in range(200):
        lengths = partitions[replay % len(partitions)]
        if replay % 3 == 0:
            with torch.cuda.stream(busy):
                for _ in range(4):
                    left = left @ left.T * 1e-3
        cpu.copy_(torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0))
        bounds.copy_(cpu)
        refresh_kda_prefill_plan(bounds, plan)
        graph.replay()
        out, final = expected[replay % len(partitions)]
        assert torch.equal(captured.out[:, : sum(lengths)], out)
        assert torch.equal(captured.final_state, final)
    torch.cuda.synchronize()
