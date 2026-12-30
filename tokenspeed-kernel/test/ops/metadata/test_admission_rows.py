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

"""Admitted slots reset and stop rows bind in one upload and one launch each."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import (
    PrefillAdmission,
    PrefillTokenIds,
    SparseDraftRows,
    bind_stop_rows,
    fuses_admission_rows,
    prefill_input_rows,
    prepare_draft_handoff,
    reset_request_rows,
    stages_packed_prefill_inputs,
)
from tokenspeed_kernel.ops.metadata.admission import (
    _consume_draft_handoff,
    _prefill_input_rows,
    _reset_request_rows,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import kernel_override
from utils import assert_no_triton_compile, assert_warmup_covers

# Ascend 950 runs the same kernels in test/npu/ops/test_v41_prefill_metadata.py.
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
_DEVICE = "cuda"


def test_the_device_fuses_admission_rows_and_the_host_does_not():
    assert fuses_admission_rows(_DEVICE)
    assert stages_packed_prefill_inputs(_DEVICE)
    assert not fuses_admission_rows("cpu")
    assert not stages_packed_prefill_inputs("cpu")


@pytest.mark.parametrize("with_history", [False, True])
def test_admission_rows(with_history):
    device = _DEVICE
    valid = torch.tensor([12, 1, 0, 5], device=device, dtype=torch.int32)
    ready = torch.ones_like(valid, dtype=torch.bool)
    stopped = ready.clone()
    tail = torch.zeros(4, 3, dtype=torch.int64, device=device) if with_history else None
    seed = torch.zeros_like(ready) if with_history else None
    ids = torch.full((4, 16), 77, dtype=torch.int32, device=device)
    limits = torch.full_like(valid, 8)
    rows = bind_stop_rows([3, 1], [(7, (10, 11)), (23, ())], ids, limits)
    reset_request_rows(
        rows, torch.tensor([19, 45], device=device), valid, ready, stopped, tail, seed
    )
    assert rows.cpu().tolist() == [3, 1]
    assert valid.cpu().tolist() == [12, 45, 0, 19]
    assert ready.cpu().tolist() == stopped.cpu().tolist() == [True, False, True, False]
    assert limits.cpu().tolist() == [8, 23, 8, 7]
    assert ids.cpu().tolist() == [[77] * 16, [-1] * 16, [77] * 16, [10, 11] + [-1] * 14]
    if with_history:
        assert tail.cpu().tolist() == [[0] * 3, [-1] * 3, [0] * 3, [-1] * 3]
        assert seed.cpu().tolist() == [False, True, False, True]


def test_bind_stop_rows_int32_limits():
    ids = torch.full((2, 4), -1, dtype=torch.int32, device=_DEVICE)
    limits = torch.zeros(2, dtype=torch.int32, device=_DEVICE)
    low, high = -(2**31), 2**31 - 1
    bind_stop_rows([0, 1], [(low, (11,)), (high, (22,))], ids, limits)
    for limit in (low - 1, high + 1):
        with pytest.raises(OverflowError, match="int32"):
            bind_stop_rows([0], [(limit, (33,))], ids, limits)
    assert limits.tolist() == [low, high]
    assert ids.tolist() == [[11, -1, -1, -1], [22, -1, -1, -1]]


@pytest.mark.parametrize("extends", [1, 3])
@pytest.mark.parametrize("bind", [True, False])
def test_prefill_input_and_padding(extends, bind):
    device = _DEVICE
    n, capacity, total = 3, 73, 36
    lens = torch.tensor([3, 31, 2] + [99] * 77, dtype=torch.int32, device=device)
    req = torch.tensor([2, 1, 0, 9, 8], dtype=torch.int64, device=device)
    values = torch.tensor([7, 5, 9], device=device)
    prefix = torch.tensor([62, 210, 78], device=device)
    pos = torch.full((capacity,), -19, device=device)
    ids = torch.full((capacity,), 8, dtype=torch.int32, device=device)
    mrope = torch.full((3, capacity), -2, device=device)
    writable = req.clone()
    seqs = torch.full((5,), -55, device=device)
    row_slots = torch.full((3, 5), -99, dtype=torch.int64, device=device)
    e = torch.full((5,), -1, dtype=torch.int32, device=device)
    prompt = e.clone()
    prefix.fill_(-1)
    last = torch.empty(n, dtype=torch.int32, device=device)
    ready = torch.ones(3, device=device, dtype=torch.bool)
    stopped = ready.clone()
    seed = ~ready
    tail = torch.zeros((3, 3), dtype=torch.int64, device=device)
    stops = torch.full((3, 9), 77, dtype=torch.int32, device=device)
    limits = stops[:, 0].clone()
    admission = (
        PrefillAdmission(
            [(1, 24, [7, 11]), (0, 12, [])], ready, stopped, tail, seed, stops, limits
        )
        if bind
        else None
    )
    raw = torch.full_like(ids, -4)
    shifted = torch.full_like(ids, -2)
    pc = sum([3, 31, 2][:extends])
    pair = (
        PrefillTokenIds(list(range(pc)), list(range(-pc, 0)), raw, shifted)
        if bind
        else None
    )
    rebound = prefill_input_rows(
        [3, 31, 2],
        [2, 1, 0],
        [1, 2, 3],
        [2],
        [62, 210, 78][:extends],
        [65, 300, 80][:extends],
        row_slots,
        lens,
        values,
        prefix,
        e,
        prompt,
        last,
        pos,
        seqs,
        ids,
        mrope,
        writable,
        total,
        7,
        6,
        admission=admission,
        token_ids=pair,
    )
    assert last.cpu().tolist() == [2, 33, 35]
    req = row_slots[2]
    assert row_slots[0, 0].item() == 2
    assert row_slots[1].cpu().tolist() == [1, 2, 3, 6, 6]
    assert e[:extends].cpu().tolist() == [3, 31, 2][:extends]
    assert prefix[:extends].cpu().tolist() == [62, 210, 78][:extends]
    assert prompt[:extends].cpu().tolist() == [65, 300, 80][:extends]
    starts = [62, 210, 78] if extends == 3 else [62, 5, 7]
    assert pos.cpu().tolist() == [
        a + i for a, c in zip(starts, [3, 31, 2], strict=True) for i in range(c)
    ] + [0] * (capacity - total)
    if bind:
        assert raw[:pc].tolist() == list(range(pc))
        assert shifted[:pc].tolist() == list(range(-pc, 0))
        assert raw[pc:].tolist() == [-4] * (capacity - pc)
        assert rebound.tolist() == [1, 0]
        assert stops[1].tolist() == [7, 11] + [-1] * 7
        assert stops[0].tolist() == [-1] * 9 and stops[2].tolist() == [77] * 9
        assert limits.tolist() == [12, 24, 77]
        assert (
            ready.tolist()
            == stopped.tolist()
            == ([True, True, False] if extends == 1 else [False] * 3)
        )
        assert seed.tolist() == [not x for x in ready.tolist()]
        assert tail.tolist() == [([0] * 3 if x else [-1] * 3) for x in ready.tolist()]
        assert seqs.tolist() == (
            [65, 36, 9, 1, 1] if extends == 1 else [65, 241, 80, 1, 1]
        )
    else:
        assert rebound is None
        assert seqs.cpu().tolist() == [12, 36, 9, 1, 1]
    assert writable.cpu().tolist() == [2, 1, 0, 7, 7]
    assert req.cpu().tolist() == [2, 1, 0, 0, 0]
    assert ids.cpu().tolist() == [8] * total + [1] * (capacity - total)
    assert lens.cpu().tolist() == [3, 31, 2] + [0] * 77
    assert mrope.cpu().tolist() == [[-2] * total + [0] * (capacity - total)] * 3


def test_staging_compiles_once_for_every_batch_shape():
    """Request, token, prompt and rebind counts vary per batch; none recompiles."""
    device = _DEVICE
    capacity, slots = 64, 8

    def stage(counts, changed):
        n, total = len(counts), sum(counts)
        ready = torch.ones(slots, dtype=torch.bool, device=device)
        prefill_input_rows(
            counts,
            list(range(n)),
            list(range(n)),
            [],
            [0] * n,
            counts,
            torch.zeros((3, slots), dtype=torch.int64, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
            torch.zeros(slots, dtype=torch.int32, device=device),
            torch.zeros(slots, dtype=torch.int32, device=device),
            torch.zeros(slots, dtype=torch.int32, device=device),
            torch.zeros(slots, dtype=torch.int32, device=device),
            torch.empty(n, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int64, device=device),
            torch.zeros(slots, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
            torch.zeros((3, capacity), dtype=torch.int64, device=device),
            torch.zeros(slots, dtype=torch.int64, device=device),
            total,
            slots - 1,
            slots - 1,
            admission=PrefillAdmission(
                [(i, 9, [5]) for i in range(changed)],
                ready,
                ready.clone(),
                None,
                None,
                torch.zeros((slots, 16), dtype=torch.int32, device=device),
                torch.zeros(slots, dtype=torch.int32, device=device),
            ),
            token_ids=PrefillTokenIds(
                [1] * total,
                [2] * total,
                torch.zeros(capacity, dtype=torch.int32, device=device),
                torch.zeros(capacity, dtype=torch.int32, device=device),
            ),
        )

    stage([3], 1)
    with assert_no_triton_compile(_prefill_input_rows):
        for counts, changed in (([1], 0), ([5, 2], 2), ([16, 1, 7], 1), ([2] * 4, 3)):
            stage(counts, changed)


def test_reset_compiles_once_for_every_slot_count():
    """A served reset reads its lengths from the second row of one packet,
    16-byte aligned only for an even slot count; neither parity recompiles."""
    valid = torch.zeros(8, dtype=torch.int32, device=_DEVICE)
    ready, stopped = valid.bool(), valid.bool()

    def reset(n):
        rows, lengths = torch.tensor(
            [list(range(n)), [3] * n], dtype=torch.int64, device=_DEVICE
        ).unbind()
        reset_request_rows(rows, lengths, valid, ready, stopped, None, None)

    assert_warmup_covers((_reset_request_rows,), lambda: reset(1), reset, (2, 3, 4))
    assert valid.cpu().tolist() == [3] * 4 + [0] * 4


def test_dense_handoff_sharded_mass_and_unaligned_slots():
    slots = torch.tensor([0, 5, 1, 4, 3, 2], dtype=torch.int64, device=_DEVICE)
    window = torch.tensor([[7, 0, 4, 9]] * 6, dtype=torch.int32, device=_DEVICE)
    samples = window[:, 1:].contiguous()
    probs = torch.zeros(6, 4, 4, device=_DEVICE)
    probs[:, 1, 0] = 0.125
    probs[4, 1, 0] = float("nan")
    samples[3, 0] = 1
    ready = torch.ones(6, dtype=torch.bool, device=_DEVICE)
    stopped = torch.zeros_like(ready)
    stopped[2] = True

    consume = prepare_draft_handoff(
        window, samples, probs, ready, stopped, vocab=10, start=4
    )
    assert consume is not None
    assert consume(slots[:1], [-1]).tolist() == [False]
    with assert_no_triton_compile(_consume_draft_handoff):
        result = consume(slots[1:], [-1, 7, 7, 7, 3])
    assert result.tolist() == [False, False, True, True, False]
    assert ready.tolist() == [True, False, False, False, False, True]
    assert samples.tolist() == [[0, 4, 9], *([[-2] * 3] * 4), [0, 4, 9]]
    assert window[:, 0].tolist() == [7, 7, 3, 7, 7, 7]


def test_dense_handoff_reads_mass_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 10 << 30:
        pytest.skip("requires a probability table with more than 2^31 elements")
    pool, width, vocab = 4097, 4, 131072
    slots = torch.tensor([pool - 1], device=_DEVICE)
    window = torch.zeros(pool, width, device=_DEVICE, dtype=torch.int32)
    samples = window[:, 1:].contiguous()
    ready = torch.ones(pool, device=_DEVICE, dtype=torch.bool)
    stopped = torch.zeros_like(ready)
    probs = torch.empty(pool, width, vocab, device=_DEVICE, dtype=torch.float32)
    probs[-1, :-1, 0] = 1.0
    consume = prepare_draft_handoff(
        window, samples, probs, ready, stopped, vocab=vocab, start=0
    )
    assert consume is not None
    bad = consume(slots, [0])
    assert bad.tolist() == [False]
    assert samples[-1].tolist() == [-2, -2, -2]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("kind", ["point", "dense", "sparse"])
def test_draft_handoff_strided_chain_views(kind, dtype):
    def run(stride):
        def table(shape, dtype, value):
            base = torch.full(
                (*shape[:-1], shape[-1] * stride), value, dtype=dtype, device=_DEVICE
            )
            return base[..., stride - 1 :: stride]

        slots = table((5,), dtype, 0)
        slots.copy_(torch.tensor([4, 1, 0, 3, 2], device=_DEVICE))
        window = table((5, 4), torch.int32, 7)
        draws = table((5, 3), torch.int32, 7)
        ready = table((5,), torch.bool, True)
        stopped = table((5,), torch.bool, False)
        draws[0, 1] = -2
        ready[3] = False
        proposals = None
        if kind == "dense":
            proposals = table((5, 3, 16), torch.float32, 0.5)
        elif kind == "sparse":
            proposals = SparseDraftRows(
                table((5, 3, 2), torch.float32, 0.5),
                table((5, 3, 2), torch.int32, 7),
                table((5, 4), torch.int32, -1),
                table((5, 4), torch.int32, 1),
            )
            proposals.slot[:, 1:] = torch.arange(3, device=_DEVICE)
        consume = prepare_draft_handoff(
            window, draws, proposals, ready, stopped, vocab=16, start=0
        )
        assert consume is not None
        bad = consume(slots, [-1, 7, 7, 7, 8])
        assert bad.tolist() == [False, False, True, True, True]
        assert ready.tolist() == [False] * 4 + [True]
        assert window[:, 0].tolist() == [7, 7, 8, 7, 7]
        assert draws.tolist() == [[-2] * 3] * 4 + [[7] * 3]

    assert_warmup_covers((_consume_draft_handoff,), lambda: run(1), run, (2, 5))


def test_sparse_handoff_checks_owner_lane_token_and_mass():
    slots = torch.arange(6, device=_DEVICE)
    window = torch.full((6, 3), 5, dtype=torch.int32, device=_DEVICE)
    samples = window[:, 1:].contiguous()
    ready = torch.ones_like(slots, dtype=torch.bool)
    probs = torch.full((6, 2, 3), 0.25, device=_DEVICE)
    sparse = SparseDraftRows(
        probs,
        torch.full_like(probs, 5, dtype=torch.int32),
        torch.tensor([[-1, 0, 1]] * 6, device=_DEVICE, dtype=torch.int32),
        torch.ones_like(window),
    )
    sparse.slot[1, 2] = 0
    sparse.pos[2, 1] = -1
    sparse.pos[3, 2] = 3
    sparse.ids[4, 0, 1] = 6
    sparse.probs[5, 1, 1] = 0.0
    consume = prepare_draft_handoff(
        window, samples, sparse, ready, torch.zeros_like(ready), vocab=10, start=0
    )
    assert consume is not None
    bad = consume(slots, [5] * 6)
    assert bad.tolist() == [False, True, True, True, True, True]


@pytest.mark.parametrize("kind", ["shard", "point", "sparse"])
def test_draft_handoff_matches_torch_on_mixed_rows(kind):
    slots = torch.tensor([1, 0, 3, 5, 2, 4], device=_DEVICE, dtype=torch.int32)
    anchors = [7, -1, 7, 7, 6, 8]

    def run(solution):
        window = torch.tensor([[7, 2, 9]] * 6, device=_DEVICE, dtype=torch.int32)
        draws = window[:, 1:].contiguous()
        ready = torch.ones(6, device=_DEVICE, dtype=torch.bool)
        stopped = torch.zeros_like(ready)
        ready[5] = False
        stopped[4] = True
        proposals = None
        if kind == "shard":
            proposals = torch.zeros((6, 2, 4), device=_DEVICE)
            proposals[:, 1, 1] = 0.25
            proposals[3, 1, 1] = float("nan")
        elif kind == "sparse":
            proposals = SparseDraftRows(
                torch.ones(6, 2, 1, device=_DEVICE),
                draws.clone().unsqueeze(-1),
                torch.tensor([[-1, 0, 1]] * 6, device=_DEVICE, dtype=torch.int32),
                torch.zeros_like(window),
            )
            proposals.pos[3, 2] = 1
        else:
            draws[3, 1] = -2
        with kernel_override("metadata", "prepare_draft_handoff", solution):
            consume = prepare_draft_handoff(
                window, draws, proposals, ready, stopped, vocab=12, start=8
            )
        failures = consume(slots, anchors)
        return failures, window, draws, ready

    expected = run("torch")
    assert expected[0].tolist() == [False, False, True, True, True, False]
    for actual, reference in zip(run("triton"), expected, strict=True):
        assert torch.equal(actual, reference)
