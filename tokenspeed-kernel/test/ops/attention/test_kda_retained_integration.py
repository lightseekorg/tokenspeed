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

"""Retained serving contract: batched prepare, public verify, gathered endpoints,
batched commit."""

import re
import threading

import pytest
import torch
from kda_retained_reference import prepare_history
from tokenspeed_kernel.numerics.torch.attention.kda import kda_delta_rule_steps
from tokenspeed_kernel.ops.attention import kda
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _history(heads=2, capacity=8, dim=128, values=128):
    # Deliberately interleaved views: no slot/record axis is contiguous.
    shape = (3, heads, capacity, dim * 2)
    correction_shape = (3, heads, capacity, values * 2)
    correction = (
        torch.randn(correction_shape, device="cuda", dtype=torch.float32) * 0.03
    )[..., ::2]
    key = (torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03)[..., ::2]
    decay = (torch.rand(shape, device="cuda", dtype=torch.float32) * 0.2 + 0.7)[
        ..., ::2
    ]
    # One strided accepted count per request slot.
    length = torch.zeros(3, 7, device="cuda", dtype=torch.int32)[:, 2:3]
    live = torch.tensor([3, 4, 5, 0], device="cuda", dtype=torch.int32)
    slots = torch.tensor([2, -1, 0, -1, 1, -1, -1, -1], device="cuda")[::2]
    return kda.KdaRetainedHistory(correction, key, decay, length, live, slots)


def _endpoint(base, history, slot, count):
    state = base.clone()
    for token in range(count):
        state = (
            state * history.decay[slot, :, token, None, :]
            + history.correction[slot, :, token, :, None]
            * history.key[slot, :, token, None, :]
        )
    return state


def _reference_tokens(running, taps, raw, weights, gate, beta, begin, end):
    """Verify tokens [begin, end) of one request from ``running`` and its taps.

    Two heads of dim 128, gate bound -5. Returns the per-token outputs,
    corrections, keys and decays as [tokens, heads, dim] and the final state.
    """
    qs, keys, values, decays, betas = [], [], [], [], []
    for token in range(begin, end):
        window_taps = torch.cat([taps, raw[token, :, None].float()], dim=-1)
        convolved = (
            torch.nn.functional.silu((window_taps * weights.float()).sum(-1))
            .to(raw.dtype)
            .float()
        )
        taps = window_taps[:, 1:]
        q, key, value = (x.reshape(2, 128) for x in convolved.chunk(3))
        qs.append(q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) / (128**0.5))
        keys.append(key / torch.sqrt(key.square().sum(-1, keepdim=True) + 1e-6))
        values.append(value)
        decays.append((-5.0 * torch.sigmoid(gate[token].float().view(2, 128))).exp())
        betas.append(torch.sigmoid(beta[token].float()))
    keys, decays = torch.stack(keys), torch.stack(decays)
    outputs, states, corrections = kda_delta_rule_steps(
        torch.stack(qs), keys, torch.stack(values), decays, torch.stack(betas), running
    )
    return outputs, corrections, keys, decays, states[-1]


@pytest.mark.parametrize("layout", ["v_major", "k_major"])
def test_materialize_shared_source_and_reset_private_lengths(layout):
    history = _history()
    # The shared checkpoint is dense. Only the third request (slot 1) has
    # pending records.
    history.length[1] = 1
    reads = torch.tensor([1, 1, 2, 0], device="cuda", dtype=torch.int32)
    base = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
    gathered = base[reads.long()].clone()
    gathered[-1].zero_()
    expected = gathered.clone()
    expected[2] = _endpoint(gathered[2], history, 1, 1)
    if layout == "k_major":
        gathered = gathered.transpose(-1, -2).contiguous()
        expected = expected.transpose(-1, -2)
    before = [
        x.clone()
        for x in (base, history.correction, history.key, history.decay, history.length)
    ]
    kda.kda_materialize_retained_state(
        gathered, history=history, source_indices=reads, recurrent_layout=layout
    )
    torch.testing.assert_close(gathered, expected, atol=2e-6, rtol=2e-6)
    for value, original in zip(
        (base, history.correction, history.key, history.decay, history.length), before
    ):
        torch.testing.assert_close(value, original, atol=0, rtol=0)
    history.length[:, 0] = torch.tensor([5, 6, 7], device="cuda")
    # Rows own slots 2, 0, 1 and -1. A nonpositive page keeps slot 0's count,
    # and a page past the pool keeps slot 1's, as materialization skips both
    # rows; the invalid slot is ignored.
    pages = torch.tensor([3, 0, 5, 4], device="cuda", dtype=torch.int32)
    kda.kda_reset_retained_length(
        history.length,
        write_indices=pages,
        record_slots=history.record_slots,
        page_count=5,
    )
    assert history.length[:, 0].tolist() == [5, 6, 0]
    kda.kda_reset_retained_length(
        history.length,
        write_indices=pages,
        record_slots=history.record_slots,
        page_count=6,
    )
    assert history.length[:, 0].tolist() == [5, 0, 0]


def _resolve_fold():
    kernel = kda.resolve_kda_batched_retained_materialize(
        torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
    )
    assert kernel is not None
    return kernel


def _fold_descriptor_row(pages, state_ptr, state_strides):
    """One layer's descriptor row; a fold reads only the page count and the
    State columns, so the QKV and convolution columns stay zero."""
    row = [0] * kda.KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS
    row[2] = pages
    row[7:12] = state_ptr, *state_strides
    return row


def _fold_descriptors(states):
    """The descriptor table of a batched fold over v-major states, one per layer."""
    rows = [_fold_descriptor_row(x.shape[0], x.data_ptr(), x.stride()) for x in states]
    return torch.tensor(rows, dtype=torch.uint64, device="cuda")


def _fold_records(slots, layers, *, scale, decay=None):
    """FP32 (correction, key, decay) records [slots, layers, 2, 16, 128].

    Decays lie in [0.5, 0.9), or all equal ``decay`` when it is given.
    """
    shape = (slots, layers, 2, 16, 128)
    correction, key = (
        torch.randn(shape, device="cuda", dtype=torch.float32) * scale for _ in range(2)
    )
    if decay is None:
        decays = torch.rand(shape, device="cuda", dtype=torch.float32) * 0.4 + 0.5
    else:
        decays = torch.full(shape, decay, device="cuda", dtype=torch.float32)
    return correction, key, decays


def _launch_fold(
    descriptors,
    groups,
    group_starts,
    pages,
    record_slots,
    records,
    length,
    *,
    state_dtype=torch.float32,
    **kwargs,
):
    """Run one batched fold, checked unless kwargs say otherwise.

    The routing lists become INT32 vectors, max_group_rows is the longest
    group slice, and the geometry is that of the
    [slots, layers, heads, capacity, dim] records. kwargs (check_fault,
    fault_record) pass through to the launch.
    """
    slots, _, heads, capacity, dim = records[0].shape

    def vector(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    _resolve_fold()(
        descriptors=descriptors,
        group_indices=vector(groups),
        group_starts=vector(group_starts),
        pages=vector(pages),
        record_slots=vector(record_slots),
        max_group_rows=max(b - a for a, b in zip(group_starts, group_starts[1:])),
        record_slot_count=slots,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        replay_length=length,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        recurrent_state_dtype=state_dtype,
        **kwargs,
    )


def _fold_page_args(state, history, pages):
    """One-layer batched fold of history's slots into pages of a v-major state."""
    _, heads, capacity, dim = history.key.shape
    return dict(
        descriptors=_fold_descriptors([state]),
        group_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
        group_starts=torch.tensor([0, pages.numel()], dtype=torch.int32, device="cuda"),
        pages=pages,
        record_slots=history.record_slots,
        max_group_rows=pages.numel(),
        record_slot_count=history.length.shape[0],
        retained_correction=history.correction.unsqueeze(1),
        retained_key=history.key.unsqueeze(1),
        retained_decay=history.decay.unsqueeze(1),
        replay_length=history.length,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        recurrent_state_dtype=state.dtype,
    )


def test_materialize_private_pages_uses_request_slots_and_keeps_counts():
    history = _history()
    pages = torch.tensor([3, 4, 5, 6], device="cuda", dtype=torch.int32)
    # Rows own slots 2, 0, 1 and -1; the invalid slot's row is skipped.
    history.length[:, 0] = torch.tensor([1, 0, 3], device="cuda")
    state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
    expected = state.clone()
    expected[3] = _endpoint(state[3], history, 2, 3)
    expected[4] = _endpoint(state[4], history, 0, 1)
    _resolve_fold()(**_fold_page_args(state, history, pages))
    torch.testing.assert_close(state, expected, atol=2e-6, rtol=2e-6)
    # Every layer folds from the counts its request shares, so a fold keeps
    # them; one reset after the last layer clears them.
    assert history.length[:, 0].tolist() == [1, 0, 3]
    kda.kda_reset_retained_length(
        history.length,
        write_indices=pages,
        record_slots=history.record_slots,
        page_count=state.shape[0],
    )
    assert history.length[:, 0].tolist() == [0, 0, 0]


@pytest.mark.parametrize("layout", ["v_major", "k_major"])
def test_materialize_rectangular_rows_use_request_slots_and_keep_counts(layout):
    history = _history(dim=19, values=37)
    sources = torch.tensor([3, 4, 5, 6], device="cuda", dtype=torch.int32)
    # Rows own slots 2, 0, 1 and -1; the invalid slot's row is skipped.
    history.length[:, 0] = torch.tensor([1, 0, 3], device="cuda")
    gathered = torch.randn(4, 2, 37, 19, device="cuda", dtype=torch.float32)
    expected = gathered.clone()
    expected[0] = _endpoint(gathered[0], history, 2, 3)
    expected[1] = _endpoint(gathered[1], history, 0, 1)
    if layout == "k_major":
        gathered = gathered.transpose(-1, -2).contiguous()
        expected = expected.transpose(-1, -2)
    kda.kda_materialize_retained_state(
        gathered, history=history, source_indices=sources, recurrent_layout=layout
    )
    torch.testing.assert_close(gathered, expected, atol=2e-6, rtol=2e-6)
    assert history.length[:, 0].tolist() == [1, 0, 3]
    kda.kda_reset_retained_length(
        history.length,
        write_indices=sources,
        record_slots=history.record_slots,
        page_count=8,
    )
    assert history.length[:, 0].tolist() == [0, 0, 0]


class _FaultCase:
    """A fold and a gather of one history whose slot 2 count is switchable.

    Row 0 owns slot 2; ``bad`` lies outside the history and ``good`` within it.
    """

    def __init__(self, capacity=8, bad=9, good=3):
        self.history = _history(capacity=capacity)
        self.capacity, self.bad, self.good = capacity, bad, good
        self.pages = torch.tensor([3, 4, 5, 6], device="cuda", dtype=torch.int32)
        self.state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
        self.gathered = torch.randn(4, 2, 128, 128, device="cuda", dtype=torch.float32)
        self.state_base = self.state.clone()
        self.gathered_base = self.gathered.clone()
        self.args = _fold_page_args(self.state, self.history, self.pages)
        self.fold = _resolve_fold()
        self.history.length[2] = bad

    def run(self, **kwargs):
        self.fold(**self.args, **kwargs)
        kda.kda_materialize_retained_state(
            self.gathered,
            history=self.history,
            source_indices=self.pages,
            recurrent_layout="v_major",
            **kwargs,
        )

    def restore(self):
        self.state.copy_(self.state_base)
        self.gathered.copy_(self.gathered_base)

    def assert_untouched(self):
        torch.testing.assert_close(self.state, self.state_base, atol=0, rtol=0)
        torch.testing.assert_close(self.gathered, self.gathered_base, atol=0, rtol=0)

    def message(self):
        return re.escape(
            f"length {self.bad} for record slot 2 is outside valid range "
            f"[0, {self.capacity}]"
        )

    def run_valid_checked(self):
        """Run a valid checked fold and gather and check their results."""
        self.restore()
        self.history.length[2] = self.good
        self.run()
        expected = self.state_base.clone()
        expected[3] = _endpoint(self.state_base[3], self.history, 2, self.good)
        torch.testing.assert_close(self.state, expected, atol=2e-6, rtol=2e-6)
        expected = self.gathered_base.clone()
        expected[0] = _endpoint(self.gathered_base[0], self.history, 2, self.good)
        torch.testing.assert_close(self.gathered, expected, atol=2e-6, rtol=2e-6)
        self.restore()
        self.history.length[2] = self.bad


def test_unchecked_and_captured_faults_never_reach_a_checked_launch():
    """Faults no host check reads leave later checked launches clean.

    check_fault=False and CUDA graph capture launch without a host check;
    neither may raise, modify state or make a later valid checked launch
    raise. A checked fault raises with its own slot, count and capacity, and
    a valid checked launch after it succeeds.
    """
    case = _FaultCase()
    case.run_valid_checked()

    case.run(check_fault=False)
    torch.cuda.synchronize()
    case.assert_untouched()
    case.run_valid_checked()

    # A launch captured with or without a check cannot run one on the host.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        case.run()
        case.run(check_fault=False)
    case.assert_untouched()
    # An eager checked launch between capture and the first replay.
    case.run_valid_checked()
    graph.replay()
    torch.cuda.synchronize()
    case.assert_untouched()
    case.run_valid_checked()
    # A replay that reads valid counts still folds them, once per captured
    # launch.
    case.history.length[2] = case.good
    graph.replay()
    torch.cuda.synchronize()
    expected = case.state_base.clone()
    for _ in range(2):
        expected[3] = _endpoint(expected[3], case.history, 2, case.good)
    torch.testing.assert_close(case.state, expected, atol=1e-5, rtol=1e-5)
    case.restore()
    case.history.length[2] = case.bad

    with pytest.raises(RuntimeError, match=case.message()):
        case.fold(**case.args)
    with pytest.raises(RuntimeError, match=case.message()):
        kda.kda_materialize_retained_state(
            case.gathered,
            history=case.history,
            source_indices=case.pages,
            recurrent_layout="v_major",
        )
    case.assert_untouched()
    case.run_valid_checked()


def test_checked_faults_on_concurrent_streams_stay_with_their_launch():
    """Checked launches on separate streams and threads never share a fault."""
    cases = [_FaultCase(), _FaultCase(capacity=16, bad=17, good=5), _FaultCase()]
    valid = cases[2]
    # Compile both checked entry points for each capacity before the threads
    # start. Valid counts run the fold and the gather alike; a faulting fold
    # would raise before its gather compiles.
    for case in cases:
        case.run_valid_checked()
    valid.history.length[2] = valid.good
    expected_state = valid.state_base.clone()
    expected_state[3] = _endpoint(valid.state_base[3], valid.history, 2, valid.good)
    expected_gathered = valid.gathered_base.clone()
    expected_gathered[0] = _endpoint(
        valid.gathered_base[0], valid.history, 2, valid.good
    )
    torch.cuda.synchronize()

    barrier = threading.Barrier(len(cases))
    failures = []

    def worker(case, stream):
        try:
            with torch.cuda.stream(stream):
                barrier.wait()
                for _ in range(16):
                    if case is valid:
                        case.restore()
                        case.run()
                        torch.testing.assert_close(
                            case.state, expected_state, atol=2e-6, rtol=2e-6
                        )
                        torch.testing.assert_close(
                            case.gathered, expected_gathered, atol=2e-6, rtol=2e-6
                        )
                        continue
                    with pytest.raises(RuntimeError, match=case.message()):
                        case.fold(**case.args)
                    with pytest.raises(RuntimeError, match=case.message()):
                        kda.kda_materialize_retained_state(
                            case.gathered,
                            history=case.history,
                            source_indices=case.pages,
                            recurrent_layout="v_major",
                        )
                stream.synchronize()
        except BaseException as error:
            failures.append(error)

    threads = [
        threading.Thread(target=worker, args=(case, torch.cuda.Stream()))
        for case in cases
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    torch.cuda.synchronize()
    assert not failures, failures
    for case in cases[:2]:
        case.assert_untouched()
        case.run_valid_checked()


def _fold(base, records, slot, layer, count):
    """Apply a slot's first ``count`` records of one layer to a dense state."""
    correction, key, decay = (field[slot, layer] for field in records)
    state = base.float().clone()
    for token in range(count):
        state = (
            state * decay[:, token, None, :]
            + correction[:, token, :, None] * key[:, token, None, :]
        )
    return state


def _commit_case(
    window,
    *,
    stopped_slots=(),
    state_dtype=torch.float32,
    request_slots=(1, 3, 0, -1),
    request_slot_dtype=torch.int32,
):
    """Three layers in two State groups commit four rows; row 3 is padding.

    Every layer of a request shares its count: the rows' record slots hold 2,
    the records their verify read, and slot 2, which has no row, holds 7. The
    commit writes each row's count once, from that and its acceptance.
    ``stopped_slots`` are the request slots set in the five stop flags, and
    ``request_slots`` the rows' request slots (by default their record
    slots); a request slot outside the flags reads as not ended.
    """
    heads, dim, channels, layers, capacity = 2, 128, 768, 3, 8
    reads = torch.tensor(
        [[1, 1, 2, 0], [5, 1, 2, -1]], device="cuda", dtype=torch.int32
    )
    writes = torch.tensor(
        [[3, 4, 2, 0], [3, 4, 2, 0]], device="cuda", dtype=torch.int32
    )
    groups = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int32)
    starts = torch.tensor(
        [
            0,
            window,
            window + max(1, window - 1),
            2 * window + max(1, window - 1),
            2 * window + max(1, window - 1),
        ],
        device="cuda",
        dtype=torch.int32,
    )
    accepted = torch.tensor(
        [1, max(1, window - 1), window, 1], device="cuda", dtype=torch.int32
    )
    record_slots = torch.tensor([1, 3, 0, -1], device="cuda", dtype=torch.int64)
    # FP32 records per request slot and layer; no axis is contiguous.
    shape = (4, layers + 1, heads, capacity, dim * 2)
    records = tuple(
        field[:, :layers, ..., ::2]
        for field in (
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.rand(shape, device="cuda", dtype=torch.float32) * 0.2 + 0.7,
        )
    )
    # One more flag than record slots; slot 2 ends without a row here.
    request_stopped = torch.zeros(5, device="cuda", dtype=torch.bool)
    request_stopped[list(stopped_slots)] = True
    # A row's request ended when its request slot's flag is set.
    ended = [0 <= slot < 5 and slot in stopped_slots for slot in request_slots]
    # Strided counts the layers share.
    length = torch.full((4, 5), 2, device="cuda", dtype=torch.int32)[:, 1:2]
    length[2] = 7
    expected_length = length.clone()
    for row in range(3):
        slot = int(record_slots[row])
        expected_length[slot] = 0 if ended[row] else 2 + int(accepted[row])
    originals, convs, states, descriptors = [], [], [], []
    expected_convs, expected_states = [], []
    for layer in range(layers):
        pages = 7 + layer
        qkv = torch.randn(
            int(starts[-1]), channels + layer * 4, device="cuda", dtype=torch.bfloat16
        )[:, :channels]
        conv = torch.randn(
            pages, channels + layer * 3, 8, device="cuda", dtype=torch.float32
        )[:, :channels, 1:7:2]
        state = (
            torch.randn(pages, heads + 1, dim, dim, device="cuda", dtype=torch.float32)
            * 0.05
        ).to(state_dtype)[:, :heads]
        expected_conv = conv.clone()
        expected_state = state.to(torch.float32, copy=True)
        group = int(groups[layer])
        for row in range(3):
            source, target = int(reads[group, row]), int(writes[group, row])
            take, start = int(accepted[row]), int(starts[row])
            expected_conv[target] = torch.cat(
                (conv[source], qkv[start : start + take].float().T), dim=-1
            )[:, -3:]
            if ended[row]:
                expected_state[target] = _fold(
                    state[target], records, int(record_slots[row]), layer, 2 + take
                )
        descriptors.append(
            [
                qkv.data_ptr(),
                conv.data_ptr(),
                pages,
                qkv.stride(0),
                conv.stride(0),
                conv.stride(1),
                conv.stride(2),
                state.data_ptr(),
                *state.stride(),
            ]
        )
        originals.append(qkv)
        convs.append(conv)
        states.append(state)
        expected_convs.append(expected_conv)
        expected_states.append(expected_state.to(state_dtype))
    kwargs = dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        group_indices=groups,
        read_indices=reads,
        write_indices=writes,
        accepted_length=accepted,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=4,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        replay_length=length,
        # Serving passes the rows' request-pool rows, a contiguous INT32 vector.
        request_slots=torch.tensor(
            request_slots, device="cuda", dtype=request_slot_dtype
        ),
        request_stopped=request_stopped,
        draft_token_num=window,
        history_capacity=capacity,
        num_heads=heads,
        head_dim=dim,
        conv_width=4,
        activation_dtype=torch.bfloat16,
        conv_state_dtype=torch.float32,
        recurrent_state_dtype=state_dtype,
    )
    expected = (expected_convs, expected_length, expected_states)
    return kwargs, originals, (convs, length, states), expected


def _resolve_commit():
    commit = kda.resolve_kda_batched_retained_commit(
        torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
    )
    assert commit is not None
    return commit


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("padded", [False, True])
def test_batched_retained_commit_packed_groups_and_stamps(window, padded):
    args, keepalive, actual, expected = _commit_case(window)
    if not padded:
        # Trim the trailing padding row when testing an unpadded batch.
        args["read_indices"] = args["read_indices"][:, :3].contiguous()
        args["write_indices"] = args["write_indices"][:, :3].contiguous()
        args["accepted_length"] = args["accepted_length"][:3].contiguous()
        args["query_start_loc"] = args["query_start_loc"][:4].contiguous()
        args["record_slots"] = args["record_slots"][:3].contiguous()
        args["request_slots"] = args["request_slots"][:3].contiguous()
    states_before = [state.clone() for state in actual[2]]
    _resolve_commit()(**args)
    for value, expected_value in zip(actual[0], expected[0]):
        torch.testing.assert_close(value, expected_value, atol=0, rtol=0)
    # One count per request: the records its verify read plus its acceptance.
    # Slot 2 has no row and keeps its count.
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    assert actual[1][:, 0].tolist() == [2 + window, 3, 7, 2 + max(1, window - 1)]
    # Without an ended request the commit writes no dense state.
    for state, before in zip(actual[2], states_before):
        torch.testing.assert_close(state, before, atol=0, rtol=0)


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_retained_commit_folds_ended_requests(window, state_dtype):
    """A request that ended in this forward leaves a dense live page.

    Slots 3 and 0 (rows 1 and 2) ended, so their records through this
    round's acceptance fold into their live pages and their count clears.
    Slot 2 ended earlier and has no row.
    """
    args, keepalive, actual, expected = _commit_case(
        window, stopped_slots=(3, 0, 2), state_dtype=state_dtype
    )
    _resolve_commit()(**args)
    convs, length, states = actual
    expected_convs, expected_length, expected_states = expected
    for conv, expected_conv in zip(convs, expected_convs):
        torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
    torch.testing.assert_close(length, expected_length, atol=0, rtol=0)
    tolerance = (
        dict(atol=2e-6, rtol=2e-6)
        if state_dtype == torch.float32
        else dict(atol=1e-5, rtol=8e-3)
    )
    for state, expected_state in zip(states, expected_states):
        torch.testing.assert_close(state, expected_state, **tolerance)


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_batched_retained_commit_reads_stop_flags_by_request_slot(window, dtype):
    """Stop flags follow request slots; records and counts follow record slots.

    Rows 0-2 hold record slots 1, 3 and 0 and request slots 4, 1 and one
    outside the five flags; request slots 0, 1 and 3 ended. Row 1's request
    ended: its record slot 3's records fold into its live page and that count
    clears. Row 0's request did not end, though its record slot 1 is row 1's
    ended request slot, and row 2's out-of-range request slot reads as not
    ended, though its record slot 0 is an ended request slot: both advance
    their counts and fold nothing. Padding row 3's request slot 3 ended, but
    no layer carries the row. The request slots are a strided view.
    """
    far = 2**32 if dtype == torch.int64 else 2**31 - 1
    tolerance = dict(atol=2e-6, rtol=2e-6)
    for outside in (-1, 5, far):
        args, keepalive, actual, expected = _commit_case(
            window,
            stopped_slots=(0, 1, 3),
            request_slots=(4, 1, outside, 3),
            request_slot_dtype=dtype,
        )
        slots = args["request_slots"]
        args["request_slots"] = torch.stack((slots, slots), 1)[:, 0]
        assert args["request_slots"].stride(0) == 2
        states_before = [state.clone() for state in actual[2]]
        _resolve_commit()(**args)
        convs, length, states = actual
        expected_convs, expected_length, expected_states = expected
        for conv, expected_conv in zip(convs, expected_convs):
            torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
        torch.testing.assert_close(length, expected_length, atol=0, rtol=0)
        assert length[:, 0].tolist() == [2 + window, 3, 7, 0]
        for layer, (state, expected_state) in enumerate(zip(states, expected_states)):
            torch.testing.assert_close(state, expected_state, **tolerance)
            group = int(args["group_indices"][layer])
            # Only row 1's live page changed.
            for row in (0, 2):
                target = int(args["write_indices"][group, row])
                torch.testing.assert_close(
                    state[target], states_before[layer][target], atol=0, rtol=0
                )
            target = int(args["write_indices"][group, 1])
            assert not torch.equal(state[target], states_before[layer][target])


def test_batched_retained_commit_validates_request_slots():
    """A request slot vector of the wrong shape, dtype or device launches
    nothing; one per row of any stride is accepted."""
    args, keepalive, actual, _ = _commit_case(4)
    commit = _resolve_commit()
    length_before = actual[1].clone()
    slots = args["request_slots"]
    for bad, match in (
        (slots[:3], "one record and request slot per request"),
        (slots[None], "one record and request slot per request"),
        (slots.float(), "must be integer tensors"),
        (slots.bool(), "must be integer tensors"),
        (slots.cpu(), "must share a device"),
    ):
        with pytest.raises(ValueError, match=match):
            commit(**dict(args, request_slots=bad))
    torch.testing.assert_close(actual[1], length_before, atol=0, rtol=0)


@pytest.mark.parametrize("count", [-1, 8 - 4 + 1, 8, 9])
def test_a_commit_applies_no_record_of_an_overflowing_count(count):
    """A count outside [0, capacity - window] overflowed: the round's prepare
    folded its records into the live page, and its verify read none. The
    commit starts that request from zero records, so an ended request folds
    only this round's, and a decoding one counts only its acceptance."""
    for stopped in ((), (3,)):
        args, keepalive, actual, expected = _commit_case(4, stopped_slots=stopped)
        convs, length, states = actual
        length[3] = count
        before = [state.clone() for state in states]
        _resolve_commit()(**args)
        take = 3
        assert int(length[3]) == (0 if stopped else take)
        # Row 1's commit still shifts every layer's window.
        for conv, expected_conv in zip(convs, expected[0]):
            torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
        if stopped:
            for layer, state in enumerate(states):
                target = int(
                    args["write_indices"][int(args["group_indices"][layer]), 1]
                )
                expected_state = _fold(
                    before[layer][target],
                    (
                        args["retained_correction"],
                        args["retained_key"],
                        args["retained_decay"],
                    ),
                    3,
                    layer,
                    take,
                )
                torch.testing.assert_close(
                    state[target], expected_state, atol=2e-6, rtol=2e-6
                )


@pytest.mark.parametrize("stopped", [True, False], ids=["masked_stopped", "padding"])
def test_rows_no_layer_carries_keep_their_count(stopped):
    """Row 1 (slot 3) has invalid pages in every group: a masked overlap row
    whose request ended earlier, or graph padding. No layer carries it, so
    it reports nothing new and its slot keeps its count."""
    args, keepalive, actual, _ = _commit_case(4, stopped_slots=(3,) if stopped else ())
    length = actual[1]
    args["read_indices"][:, 1] = -1
    args["write_indices"][:, 1] = -1
    _resolve_commit()(**args)
    assert int(length[3]) == 2


@pytest.mark.parametrize(
    "window,far_slot", [(1, False), (4, False), pytest.param(4, True, id="far_slot")]
)
def test_public_retained_verify_keeps_shared_source_and_materializes_endpoint(
    window, far_slot
):
    torch.manual_seed(42)
    history = _history()
    if far_slot:
        # Two request strides fit individually in int32. The last slot's
        # element offset exceeds 2**31. Only the three short rows are touched.
        sources = (history.correction, history.key, history.decay)
        slots, heads, capacity, dim = history.correction.shape
        row_size = heads * capacity * dim
        stride = (1 << 30) + 3 * row_size
        if torch.cuda.mem_get_info()[0] < 10 << 30:
            pytest.skip("large request-slot offset needs 10 GiB free")
        storage = torch.empty(
            2 * stride + 3 * row_size, device="cuda", dtype=torch.float32
        )
        payload = [
            storage.as_strided(
                (slots, heads, capacity, dim),
                (stride, capacity * dim, dim, 1),
                i * row_size,
            ).copy_(source)
            for i, source in enumerate(sources)
        ]
        history = kda.KdaRetainedHistory(
            *payload, history.length, history.live_state_indices, history.record_slots
        )
        history.record_slots.copy_(torch.tensor([1, 0, 2, -1], device="cuda"))
    # Rows 0 and 1 resume from the shared dense page 1. Row 2 continues its
    # own page 2 with two accepted records in its slot.
    history.length[int(history.record_slots[2])] = 2
    reads = torch.tensor([1, 1, 2, 0], device="cuda", dtype=torch.int32)
    total = 2 * window + max(1, window - 1)
    starts = torch.tensor(
        [0, window, window + max(1, window - 1), total, total],
        device="cuda",
        dtype=torch.int32,
    )
    raw = torch.randn(total, 768, device="cuda", dtype=torch.bfloat16) * 0.2
    original = torch.empty_like(raw)
    conv = torch.randn(8, 768, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    weights = torch.randn(768, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(total, 256, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(total, 2, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(2, device="cuda", dtype=torch.float32)
    bias = torch.zeros(256, device="cuda", dtype=torch.float32)
    state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    saved = state[1].clone()
    records = kda.KdaRetainedRecords(
        history=history,
        original_qkv=original,
        query_start_loc=starts,
    )
    producer = {}
    # The split producer consumes the same packed boundaries as verification.
    if current_platform().is_nvidia:
        producer["conv_qkv"] = kda.kda_verify_conv_update(
            raw,
            weights,
            conv,
            reads,
            num_heads=2,
            head_dim=128,
            query_start_loc=starts,
            draft_token_num=window,
            original_qkv=None,
            bias=None,
            recurrent_layout="v_major",
        )
    expected_out = torch.empty(total, 2, 128, device="cuda", dtype=torch.float32)
    expected_final = []
    expected_u, expected_key, expected_decay = (
        torch.empty_like(expected_out) for _ in range(3)
    )
    for row, (begin, end) in enumerate(zip(starts[:3].tolist(), starts[1:4].tolist())):
        page = int(reads[row])
        slot = int(history.record_slots[row])
        running = _endpoint(state[page], history, slot, int(history.length[slot]))
        (
            expected_out[begin:end],
            expected_u[begin:end],
            expected_key[begin:end],
            expected_decay[begin:end],
            running,
        ) = _reference_tokens(
            running, conv[page].float(), raw, weights, gate, beta, begin, end
        )
        expected_final.append(running)
    # Every row moves to a private live page, so the prepare copies them all;
    # row 2's two records stay valid on top of its copied base.
    counts = history.length[:, 0].tolist()
    source_2 = state[2].clone()
    prepare_history(state, history, reads, starts, draft_token_num=window)
    out = kda.kda_fused_paged_verify(
        raw,
        weights,
        conv,
        torch.empty(0, device="cuda", dtype=torch.float32),
        torch.empty(0, device="cuda", dtype=torch.float32),
        beta,
        a,
        bias,
        state_pool=state,
        read_indices=reads,
        num_heads=2,
        head_dim=128,
        draft_token_num=window,
        lower_bound=-5.0,
        recurrent_layout="v_major",
        retained_records=records,
        output_norm=None,
        g_raw=gate,
        **producer,
        override=None,
        solution=None,
    )
    assert out is not None
    torch.testing.assert_close(original, raw, atol=0, rtol=0)
    torch.testing.assert_close(state[1], saved, atol=0, rtol=0)
    torch.testing.assert_close(state[3], saved, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(state[4], saved, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(state[5], source_2, atol=0, rtol=0)
    assert history.length[:, 0].tolist() == counts
    torch.testing.assert_close(
        out.reshape(total, 2, 128).float(), expected_out, atol=2e-4, rtol=1e-2
    )
    for row in range(3):
        slot = int(history.record_slots[row])
        begin, end = int(starts[row]), int(starts[row + 1])
        # Candidates follow the records the slot already holds.
        first = counts[slot]
        last = first + end - begin
        torch.testing.assert_close(
            history.correction[slot, :, first:last],
            expected_u[begin:end].transpose(0, 1),
            atol=2e-4,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            history.key[slot, :, first:last],
            expected_key[begin:end].transpose(0, 1),
            atol=1e-3,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            history.decay[slot, :, first:last],
            expected_decay[begin:end].transpose(0, 1),
            atol=1e-6,
            rtol=1e-6,
        )
        history.length[slot] = last
    endpoint = state[history.live_state_indices[:3].long()].clone()
    kda.kda_materialize_retained_state(
        endpoint,
        history=history,
        source_indices=history.live_state_indices[:3],
        recurrent_layout="v_major",
    )
    torch.testing.assert_close(
        endpoint, torch.stack(expected_final), atol=2e-4, rtol=1e-2
    )


@pytest.mark.parametrize(
    "window,capacity,count", [(8, 24, 20), (16, 16, 5)], ids=["rows16", "rows0"]
)
def test_a_short_window_folds_the_records_verify_cannot_read(window, capacity, count):
    """A request shorter than the verify's window folds as a full one would.

    The window kernels read at most capacity - window records (16 when the
    capacity is 24 and the window 8; none when both are 16). A 2-token request
    holding more fits its own window, yet the prepare must fold it, or verify
    would leave records out of its outputs.
    """
    torch.manual_seed(11)
    history = _history(capacity=capacity)
    # Row 0 continues its own page 3 with two tokens; rows 1-3 are empty.
    slot = int(history.record_slots[0])
    history.length[slot] = count
    reads = torch.tensor([3, 0, 0, 0], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 2, 2, 2, 2], device="cuda", dtype=torch.int32)
    raw = torch.randn(2, 768, device="cuda", dtype=torch.bfloat16) * 0.2
    original = torch.empty_like(raw)
    conv = torch.randn(8, 768, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    weights = torch.randn(768, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(2, 2, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    endpoint = _endpoint(state[3], history, slot, count)
    expected_out, *_ = _reference_tokens(
        endpoint, conv[3].float(), raw, weights, gate, beta, 0, 2
    )

    prepare_history(state, history, reads, starts, draft_token_num=window)
    # The count stays; past capacity - window, the verify applies none of it.
    assert int(history.length[slot]) == count
    torch.testing.assert_close(state[3], endpoint, atol=2e-6, rtol=2e-5)

    producer = {}
    if current_platform().is_nvidia:
        producer["conv_qkv"] = kda.kda_verify_conv_update(
            raw,
            weights,
            conv,
            reads,
            num_heads=2,
            head_dim=128,
            query_start_loc=starts,
            draft_token_num=window,
            original_qkv=None,
            bias=None,
            recurrent_layout="v_major",
        )
    out = kda.kda_fused_paged_verify(
        raw,
        weights,
        conv,
        torch.empty(0, device="cuda", dtype=torch.float32),
        torch.empty(0, device="cuda", dtype=torch.float32),
        beta,
        torch.zeros(2, device="cuda", dtype=torch.float32),
        torch.zeros(256, device="cuda", dtype=torch.float32),
        state_pool=state,
        read_indices=reads,
        num_heads=2,
        head_dim=128,
        draft_token_num=window,
        lower_bound=-5.0,
        recurrent_layout="v_major",
        retained_records=kda.KdaRetainedRecords(
            history=history,
            original_qkv=original,
            query_start_loc=starts,
        ),
        output_norm=None,
        g_raw=gate,
        **producer,
        override=None,
        solution=None,
    )
    assert out is not None
    torch.testing.assert_close(
        out.reshape(2, 2, 128).float(), expected_out, atol=2e-4, rtol=1e-2
    )


def test_packed_verify_convolution_uses_request_boundaries():
    if not current_platform().is_nvidia:
        pytest.skip("NVIDIA split producer; AMD verifies packed convolution in fusion")
    torch.manual_seed(7)
    raw = torch.randn(7, 768, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(768, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    conv = torch.randn(6, 768, 3, device="cuda", dtype=torch.bfloat16)
    reads = torch.tensor([1, 2, 3, 0], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 4, 5, 7, 7], device="cuda", dtype=torch.int32)
    expected = torch.empty_like(raw)
    for row, (begin, end) in enumerate(zip(starts[:-1].tolist(), starts[1:].tolist())):
        history = conv[int(reads[row])].float()
        for token in range(begin, end):
            taps = torch.cat([history, raw[token, :, None].float()], dim=-1)
            expected[token] = torch.nn.functional.silu((taps * weights.float()).sum(-1))
            history = taps[:, 1:]
    output = kda.kda_verify_conv_update(
        raw,
        weights,
        conv,
        reads,
        num_heads=2,
        head_dim=128,
        draft_token_num=4,
        query_start_loc=starts,
        recurrent_layout="v_major",
        bias=None,
        original_qkv=None,
    )
    torch.testing.assert_close(output, expected, atol=0.003, rtol=0.005)


def test_retained_commit_graph_refresh_and_layer_subset():
    args, keepalive, (convs, length, _), _ = _commit_case(4)
    commit = _resolve_commit()
    # Noncontiguous record layer views must retain their parent strides;
    # record layers follow the descriptor rows. The layers a commit lists
    # are the request's: their counts advance together.
    subset = dict(
        args,
        descriptors=args["descriptors"][::2].contiguous(),
        group_indices=args["group_indices"][::2].contiguous(),
        retained_correction=args["retained_correction"][:, ::2],
        retained_key=args["retained_key"][:, ::2],
        retained_decay=args["retained_decay"][:, ::2],
    )
    before_conv = [x.clone() for x in convs]
    before_length = length.clone()
    commit(**subset)
    for actual, initial in zip(convs, before_conv):
        actual.copy_(initial)
    length.copy_(before_length)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        commit(**subset)
    for actual, initial in zip(convs, before_conv):
        actual.copy_(initial)
    length.copy_(before_length)
    subset["accepted_length"].fill_(1)
    graph.replay()
    for layer in (0, 2):
        for row in range(3):
            group = int(subset["group_indices"][layer // 2])
            source = int(args["read_indices"][group, row])
            target = int(args["write_indices"][group, row])
            start = int(args["query_start_loc"][row])
            expected_conv = torch.cat(
                (
                    before_conv[layer][source],
                    keepalive[layer][start : start + 1].float().T,
                ),
                dim=-1,
            )[:, -3:]
            torch.testing.assert_close(
                convs[layer][target], expected_conv, atol=0, rtol=0
            )
    torch.testing.assert_close(convs[1], before_conv[1], atol=0, rtol=0)
    # The replay accepted one token per carried row; slot 2 has no row and
    # keeps its count.
    assert length[:, 0].tolist() == [3, 3, 7, 3]

    # Rows paged only in group 0, which no launched layer lists, are carried
    # by no layer: their counts stay, whether the request continues (row 1,
    # slot 3) or ended in this forward (row 0, slot 1). Row 2 (slot 0) is
    # paged in group 1 and advances.
    args, keepalive, (convs, length, _), _ = _commit_case(4, stopped_slots=(1,))
    args["read_indices"][1, 0] = 0
    args["write_indices"][1, 1] = 0
    subset = dict(
        args,
        descriptors=args["descriptors"][::2].contiguous(),
        group_indices=args["group_indices"][::2].contiguous(),
        retained_correction=args["retained_correction"][:, ::2],
        retained_key=args["retained_key"][:, ::2],
        retained_decay=args["retained_decay"][:, ::2],
    )
    assert subset["group_indices"].tolist() == [1, 1]
    before_conv = [x.clone() for x in convs]
    commit(**subset)
    assert length[:, 0].tolist() == [2 + int(args["accepted_length"][2]), 2, 7, 2]
    for layer in (0, 2):
        for row in (0, 1):
            target = int(args["write_indices"][1, row])
            torch.testing.assert_close(
                convs[layer][target], before_conv[layer][target], atol=0, rtol=0
            )
    torch.testing.assert_close(convs[1], before_conv[1], atol=0, rtol=0)


def test_retained_commit_does_not_specialize_dynamic_metadata():
    from tokenspeed_kernel.ops.attention.kda._retained import _kernels

    args, keepalive, _, _ = _commit_case(4)
    commit = _resolve_commit()
    args["accepted_length"].fill_(1)
    commit(**args)
    kernels, _ = _kernels()
    # A mixed forward's decode rows follow its extend rows in the request rows:
    # their contiguous view starts one INT32 past a 16-byte boundary.
    rows = torch.zeros(5, device="cuda", dtype=torch.int32)[1:]
    rows.copy_(args["request_slots"])
    assert rows.data_ptr() % 16 != 0
    offset = dict(args, request_slots=rows)
    slots = args["request_slots"]
    strided = dict(args, request_slots=torch.stack((slots, slots), 1)[:, 0])
    shorter = dict(
        args,
        read_indices=args["read_indices"][:, :2],
        write_indices=args["write_indices"][:, :2],
        accepted_length=args["accepted_length"][:2],
        query_start_loc=args["query_start_loc"][:3],
        record_slots=args["record_slots"][:2],
        request_slots=args["request_slots"][:2],
    )
    with assert_no_triton_compile(
        kernels.retained_batched_conv_kernel, kernels.retained_batched_publish_kernel
    ):
        commit(**offset)
        commit(**strided)
        commit(**shorter)
        # Serving packs each [groups, batch] page table contiguously at the
        # start of its buffer, so its row stride is the batch size: 1,
        # multiples of 16 and the rest.
        for batch in (1, 2, 16, 17, 33):
            reads, writes = (
                torch.full((2, batch), -1, device="cuda", dtype=torch.int32)
                for _ in range(2)
            )
            commit(
                **dict(
                    args,
                    read_indices=reads,
                    write_indices=writes,
                    accepted_length=torch.ones(batch, device="cuda", dtype=torch.int32),
                    query_start_loc=torch.arange(
                        batch + 1, device="cuda", dtype=torch.int32
                    ),
                    record_slots=torch.zeros(batch, device="cuda", dtype=torch.int64),
                    request_slots=torch.zeros(batch, device="cuda", dtype=torch.int32),
                )
            )


def _prepare_case(window, *, state_dtype=torch.float32):
    """Three layers in two State groups, each layer with its own arena strides.

    Every layer of a request reads the count its slot keeps, and a count
    past capacity - window overflows. Row 0 moves from a shared source page
    to its private live page in both groups and fits: its live pages get the
    source state, with no record applied. Row 1 continues its own pages and
    overflows the capacity by one record: it folds in place. Row 2 continues
    its own pages and fits exactly. Rows 3-6 are padding -- an empty window,
    a source one past the pool, a slot past the record slots, the null page
    -- and keep their pages. Row 7 continues its own pages with fewer tokens
    than the window: its own tokens fit, but it folds whenever a full window
    would overflow. Row 8 moves to a private page in group 0 only and fits:
    the group-0 layer copies its source, and the group-1 layers leave it.
    """
    heads, dim, layers, capacity, slots, pages, rows = 2, 128, 3, 8, 8, 10, 9
    groups = torch.tensor([1, 0, 1], device="cuda", dtype=torch.int32)
    # [groups, rows] views of 16-row tables, like serving's padded per-batch
    # tables: every row starts on a 16-byte boundary.
    tables = torch.full((2, 2, 16), -1, device="cuda", dtype=torch.int32)
    sources, lives = tables[0, :, :rows], tables[1, :, :rows]
    # Each group names its own pages; live pages are private within a group.
    sources.copy_(
        torch.tensor([[1, 2, 3, 4, pages, 1, 0, 4, 7], [2, 6, 7, 4, pages, 2, 0, 4, 3]])
    )
    lives.copy_(
        torch.tensor([[5, 2, 3, 6, 7, 8, 9, 4, 8], [9, 6, 7, 5, 8, 1, 3, 4, 3]])
    )
    sizes = [window, window, window, 0, window, window, window, max(1, window - 3)]
    sizes.append(window)
    starts = torch.tensor(
        [0] + torch.tensor(sizes).cumsum(0).tolist(), device="cuda", dtype=torch.int32
    )
    record_slots = torch.tensor([2, 4, 0, 1, 3, slots, 5, 6, 7], device="cuda")
    counts = {
        0: capacity - window,
        1: 5,
        2: 3,
        3: 6,
        4: capacity - window + 1,
        5: 7,
        6: capacity - window + 1,
        7: 2,
    }
    shape = (slots, layers + 1, heads, capacity, dim * 2)
    records = tuple(
        field[:, :layers, ..., ::2]
        for field in (
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.randn(shape, device="cuda", dtype=torch.float32) * 0.03,
            torch.rand(shape, device="cuda", dtype=torch.float32) * 0.2 + 0.7,
        )
    )
    # Strided counts the layers share.
    length = torch.zeros(slots, 5, device="cuda", dtype=torch.int32)[:, 1:2]
    for slot, count in counts.items():
        length[slot] = count
    states, descriptors, expected_states = [], [], []
    for layer in range(layers):
        state = (
            torch.randn(
                pages,
                heads + 1 + layer,
                dim,
                dim,
                device="cuda",
                dtype=torch.float32,
            )
            * 0.05
        ).to(state_dtype)[:, :heads]
        expected_state = state.clone()
        group = int(groups[layer])
        for row in range(rows):
            source, live = int(sources[group, row]), int(lives[group, row])
            slot, tokens = int(record_slots[row]), sizes[row]
            if not (
                0 < source < pages and 0 < live < pages and tokens and slot < slots
            ):
                continue
            if counts[slot] > capacity - window:
                expected_state[live] = _fold(
                    state[source], records, slot, layer, counts[slot]
                ).to(state_dtype)
            elif source != live:
                expected_state[live] = state[source]
        row = [0] * kda.KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS
        row[2] = pages
        row[7:12] = state.data_ptr(), *state.stride()
        descriptors.append(row)
        states.append(state)
        expected_states.append(expected_state)
    args = dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        group_indices=groups,
        source_indices=sources,
        live_indices=lives,
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=slots,
        retained_correction=records[0],
        retained_key=records[1],
        retained_decay=records[2],
        replay_length=length,
        history_capacity=capacity,
        draft_token_num=window,
        num_heads=heads,
        head_dim=dim,
        recurrent_state_dtype=state_dtype,
    )
    return args, states, expected_states


def _resolve_prepare():
    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
    )
    assert prepare is not None
    return prepare


@pytest.mark.parametrize("window", [1, 4])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("captured", [False, True])
def test_batched_retained_prepare_folds_private_and_overflowing_rows(
    window, state_dtype, captured
):
    args, states, expected_states = _prepare_case(window, state_dtype=state_dtype)
    fields = ("retained_correction", "retained_key", "retained_decay")
    records = [args[name].clone() for name in fields]
    counts = args["replay_length"].clone()
    initial = [x.clone() for x in states]
    prepare = _resolve_prepare()
    prepare(**args)
    if captured:
        for value, before in zip(states, initial):
            value.copy_(before)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prepare(**args)
        for value, before in zip(states, initial):
            value.copy_(before)
        graph.replay()
    tolerance = (
        dict(atol=2e-6, rtol=2e-5)
        if state_dtype == torch.float32
        else dict(atol=2e-3, rtol=4e-3)
    )
    for state, expected, before in zip(states, expected_states, initial):
        changed = (expected != before).flatten(1).any(1)
        torch.testing.assert_close(state[changed], expected[changed], **tolerance)
        torch.testing.assert_close(state[~changed], before[~changed], atol=0, rtol=0)
    # A move that fits copies the dense base and applies no record: row 0's
    # live pages and row 8's group-0 live page hold their sources exactly.
    torch.testing.assert_close(states[1][5], initial[1][1], atol=0, rtol=0)
    torch.testing.assert_close(states[1][8], initial[1][7], atol=0, rtol=0)
    for layer in (0, 2):
        torch.testing.assert_close(states[layer][9], initial[layer][2], atol=0, rtol=0)
        # Row 8 did not move in group 1, so its layers leave its page.
        torch.testing.assert_close(states[layer][3], initial[layer][3], atol=0, rtol=0)
    # The commit writes the counts; a prepare only reads them.
    torch.testing.assert_close(args["replay_length"], counts, atol=0, rtol=0)
    for name, before in zip(fields, records):
        torch.testing.assert_close(args[name], before, atol=0, rtol=0)


def test_batched_retained_prepare_does_not_specialize_dynamic_metadata():
    from tokenspeed_kernel.ops.attention.kda._triton.retained import (
        retained_batched_prepare_kernel,
    )

    args, _, _ = _prepare_case(4)
    prepare = _resolve_prepare()
    prepare(**args)
    with assert_no_triton_compile(retained_batched_prepare_kernel):
        for batch, padded in ((1, 1), (2, 5), (5, 16), (17, 17), (33, 48)):
            # Padding rows only: the launches still run with these strides. As
            # in serving, each row of the padded tables starts on 128 bytes.
            pitch = -(-padded // 32) * 32
            tables = torch.full((2, 2, pitch), -1, device="cuda", dtype=torch.int32)
            prepare(
                **dict(
                    args,
                    source_indices=tables[0, :, :batch],
                    live_indices=tables[1, :, :batch],
                    query_start_loc=torch.arange(
                        batch + 1, device="cuda", dtype=torch.int32
                    ),
                    record_slots=torch.zeros(batch, device="cuda", dtype=torch.int64),
                )
            )


@pytest.mark.parametrize("count", [-1, 9])
def test_a_count_outside_the_history_applies_no_record(count):
    """A count below 0 or past the capacity overflows, so the verify applies
    no record, but the prepare has no records to fold: a row that keeps its
    page leaves it as it is, and a row that moves gets its source copied."""
    args, states, _ = _prepare_case(4)
    # Row 2 (slot 0) keeps its pages; row 0 (slot 2) moves in both groups.
    args["replay_length"][[0, 2]] = count
    before = [state.clone() for state in states]
    _resolve_prepare()(**args)
    assert args["replay_length"][[0, 2], 0].tolist() == [count, count]
    for layer, state in enumerate(states):
        kept = 3 if layer == 1 else 7
        torch.testing.assert_close(state[kept], before[layer][kept], atol=0, rtol=0)
        source, live = (1, 5) if layer == 1 else (2, 9)
        torch.testing.assert_close(state[live], before[layer][source], atol=0, rtol=0)


def test_far_pages_of_a_pool_past_int32_prepare_like_near_ones():
    """A page whose element offset passes 2**31 folds like a near one."""
    heads, dim, capacity = 2, 128, 8
    page_stride = (1 << 30) + heads * dim * dim
    if torch.cuda.mem_get_info()[0] < 6 << 30:
        pytest.skip("a pool past 2**31 elements needs 6 GiB free")
    storage = torch.empty(
        2 * page_stride + heads * dim * dim, device="cuda", dtype=torch.bfloat16
    )
    state = storage.as_strided((3, heads, dim, dim), (page_stride, dim * dim, dim, 1))
    state[1:].normal_(std=0.05)
    history = _history(heads=heads, capacity=capacity)
    # Past capacity - window, so the prepare folds the records.
    history.length.fill_(5)
    reads = torch.tensor([1, 0, 0, 0], device="cuda", dtype=torch.int32)
    history.live_state_indices.copy_(
        torch.tensor([2, 0, 0, 0], device="cuda", dtype=torch.int32)
    )
    starts = torch.tensor([0, 4, 4, 4, 4], device="cuda", dtype=torch.int32)
    slot = int(history.record_slots[0])
    expected = _endpoint(state[1].float(), history, slot, 5).to(torch.bfloat16)
    source = state[1].clone()
    prepare_history(state, history, reads, starts, draft_token_num=4)
    torch.testing.assert_close(state[2], expected, atol=2e-3, rtol=4e-3)
    torch.testing.assert_close(state[1], source, atol=0, rtol=0)
    assert int(history.length[slot]) == 5


def test_retained_capability_requires_every_explicit_contract():
    assert kda.kda_retained_supported(
        torch.bfloat16,
        recurrent_layout="v_major",
        num_heads=2,
        head_dim=128,
        conv_kernel_size=4,
    )
    for resolve in (
        kda.resolve_kda_batched_retained_prepare,
        kda.resolve_kda_batched_retained_commit,
    ):
        assert resolve(
            torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="v_major"
        )
        assert not resolve(
            torch.bfloat16, num_heads=2, head_dim=128, recurrent_layout="k_major"
        )
    for dtype, layout, heads, dim, width in [
        (torch.float32, "v_major", 2, 128, 4),
        (torch.bfloat16, "k_major", 2, 128, 4),
        (torch.bfloat16, "v_major", 2, 128, 3),
        (torch.bfloat16, "v_major", 0, 128, 4),
    ]:
        assert not kda.kda_retained_supported(
            dtype,
            recurrent_layout=layout,
            num_heads=heads,
            head_dim=dim,
            conv_kernel_size=width,
        )
    assert (
        kda.kda_fused_paged_verify_uses_split_producers(
            torch.bfloat16,
            recurrent_layout="v_major",
            num_heads=2,
            head_dim=128,
        )
        == current_platform().is_nvidia
    )


def test_invalid_checkpoint_verify_raises_without_mutation():
    """A conv/state page-count mismatch fails before touching any page or record."""
    history = _history(heads=1, dim=128)
    reads = torch.tensor([1, 1, 2, 0], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 1, 2, 3, 3], device="cuda", dtype=torch.int32)
    raw = torch.randn(3, 384, device="cuda", dtype=torch.bfloat16)
    conv = torch.randn(8, 384, 3, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(7, 1, 128, 128, device="cuda", dtype=torch.float32)
    original = torch.full_like(raw, 7)
    records = kda.KdaRetainedRecords(original, history, starts)
    mutable = (
        raw,
        conv,
        state,
        original,
        history.correction,
        history.key,
        history.decay,
        history.length,
    )
    before = [value.clone() for value in mutable]
    with pytest.raises(ValueError):
        kda.kda_fused_paged_verify(
            raw,
            torch.ones(384, 4, device="cuda", dtype=torch.bfloat16),
            conv,
            torch.empty(0, device="cuda", dtype=torch.float32),
            torch.empty(0, device="cuda", dtype=torch.float32),
            torch.zeros(3, 1, device="cuda", dtype=torch.bfloat16),
            torch.zeros(1, device="cuda", dtype=torch.float32),
            torch.zeros(128, device="cuda", dtype=torch.float32),
            state_pool=state,
            read_indices=reads,
            num_heads=1,
            head_dim=128,
            draft_token_num=1,
            recurrent_layout="v_major",
            retained_records=records,
            output_norm=None,
            g_raw=torch.zeros(3, 128, device="cuda", dtype=torch.bfloat16),
            conv_qkv=raw if current_platform().is_nvidia else None,
            lower_bound=-5.0,
            override=None,
            solution=None,
        )
    for actual, expected in zip(mutable, before):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_batched_materialize_multi_group_varied_victims_matches_reference(state_dtype):
    """Batched retraction fold handles unequal group victim lists, empty groups and padding."""
    torch.manual_seed(31)
    states = [
        torch.randn(10, 2, 128, 128, device="cuda", dtype=state_dtype) for _ in range(4)
    ]
    records = _fold_records(5, 4, scale=0.2)
    replay_length = torch.tensor(
        [[0], [3], [9], [16], [5]], dtype=torch.int32, device="cuda"
    )
    expected = [s.clone() for s in states]
    for layer in (0, 2):
        expected[layer][2] = _fold(states[layer][2], records, 2, layer, 9).to(
            state_dtype
        )
    expected[3][5] = _fold(states[3][5], records, 3, 3, 16).to(state_dtype)

    # Layer -> group: group 0 (layers 0, 2), group 1 (layer 1), group 2 (layer 3).
    # Group 0: 3 entries (including a padding page=0 and a count=0 slot=0);
    # Group 1: empty; Group 2: 2 entries (including an out-of-range slot=-1).
    _launch_fold(
        _fold_descriptors(states),
        [0, 1, 0, 2],
        [0, 3, 3, 5],
        [2, 0, 4, 5, 6],
        [2, 1, 0, 3, -1],
        records,
        replay_length,
        state_dtype=state_dtype,
    )

    tol = 2e-6 if state_dtype == torch.float32 else 1e-2
    for actual, ref in zip(states, expected):
        torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("bad_count", [-1, 17])
def test_materialize_invalid_count_raises_and_leaves_state_untouched(bad_count):
    """Invalid replay_length raises RuntimeError on host without corrupting state.

    A valid checked launch after the fault succeeds.
    """
    capacity = 16
    history = _history(capacity=capacity)
    history.length[:, 0] = torch.tensor(
        [0, bad_count, 2], dtype=torch.int32, device="cuda"
    )

    # 1. Single-layer gathered materialize
    reads = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    history_sub = kda.KdaRetainedHistory(
        history.correction,
        history.key,
        history.decay,
        history.length,
        reads,
        torch.tensor([1, 0], device="cuda", dtype=torch.int64),
    )
    gathered = torch.randn(2, 2, 128, 128, device="cuda", dtype=torch.float32)
    before = gathered.clone()
    with pytest.raises(RuntimeError, match="outside valid range"):
        kda.kda_materialize_retained_state(
            gathered,
            history=history_sub,
            source_indices=reads,
            recurrent_layout="v_major",
        )
    torch.testing.assert_close(gathered[0], before[0], atol=0, rtol=0)

    # 2. Batched materialize of slot 1 into page 2
    state = torch.randn(6, 2, 128, 128, device="cuda", dtype=torch.float32)
    state_before = state.clone()
    records = tuple(
        x.unsqueeze(1).contiguous()
        for x in (history.correction, history.key, history.decay)
    )

    def fold():
        _launch_fold(
            _fold_descriptors([state]), [0], [0, 1], [2], [1], records, history.length
        )

    with pytest.raises(RuntimeError, match="outside valid range"):
        fold()
    torch.testing.assert_close(state, state_before, atol=0, rtol=0)

    # A valid checked launch after a caught fault succeeds.
    history.length[1] = 2
    expected = _fold(state[2], records, 1, 0, 2)
    fold()
    torch.testing.assert_close(state[2], expected, atol=2e-6, rtol=2e-6)


def test_batched_materialize_records_faults_in_a_caller_zeroed_fault_record():
    """A checked fold writes its fault into a caller-zeroed fault_record.

    An unchecked fold leaves a valid record untouched, and a malformed record
    raises ValueError whether or not the launch is checked or has work.
    """
    torch.manual_seed(43)
    state = torch.randn(4, 2, 128, 128, device="cuda", dtype=torch.float32)
    state_before = state.clone()
    records = _fold_records(2, 1, scale=0.2, decay=0.85)
    capacity = records[0].shape[3]
    replay_length = torch.tensor(
        [[0], [capacity + 1]], dtype=torch.int32, device="cuda"
    )
    descriptors = _fold_descriptors([state])

    def fold(fault_record, group_starts=(0, 1), pages=(2,), slots=(1,), **kwargs):
        _launch_fold(
            descriptors,
            [0],
            list(group_starts),
            list(pages),
            list(slots),
            records,
            replay_length,
            fault_record=fault_record,
            **kwargs,
        )

    def zeroed():
        return torch.zeros(3, dtype=torch.int32, device="cuda")

    fault_record = zeroed()
    with pytest.raises(RuntimeError, match="outside valid range"):
        fold(fault_record)
    assert fault_record.tolist() == [1, 1, capacity + 1]
    torch.testing.assert_close(state, state_before, atol=0, rtol=0)

    fault_record = zeroed()
    fold(fault_record, check_fault=False)
    torch.cuda.synchronize()
    assert fault_record.tolist() == [0, 0, 0]
    torch.testing.assert_close(state, state_before, atol=0, rtol=0)

    replay_length[1] = 2
    expected = _fold(state[2], records, 1, 0, 2)
    fault_record = zeroed()
    fold(fault_record)
    assert fault_record.tolist() == [0, 0, 0]
    torch.testing.assert_close(state[2], expected, atol=2e-6, rtol=2e-6)

    malformed = (
        torch.zeros(4, dtype=torch.int32, device="cuda"),
        torch.zeros(3, dtype=torch.int64, device="cuda"),
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(6, dtype=torch.int32, device="cuda")[::2],
    )
    state_before = state.clone()
    for bad in malformed:
        for check_fault in (True, False):
            with pytest.raises(ValueError, match="fault_record"):
                fold(bad, check_fault=check_fault)
        with pytest.raises(ValueError, match="fault_record"):
            fold(bad, group_starts=(0, 0), pages=(), slots=())
    torch.testing.assert_close(state, state_before, atol=0, rtol=0)


def test_batched_materialize_reuses_compilation_across_group_sizes():
    """Varying group counts, victim row counts and buffer sizes must reuse one compiled kernel."""
    from tokenspeed_kernel.ops.attention.kda import _retained

    kernels, _ = _retained._kernels()
    states = [
        torch.randn(8, 2, 128, 128, device="cuda", dtype=torch.float32)
        for _ in range(3)
    ]
    descriptors = _fold_descriptors(states)
    records = _fold_records(6, 3, scale=0.1, decay=0.9)
    replay_length = torch.tensor(
        [[1], [2], [3], [4], [0], [2]], dtype=torch.int32, device="cuda"
    )

    # Warm once with 2 groups and max_group_rows=1.
    _launch_fold(
        descriptors, [0, 1, 0], [0, 1, 2], [1, 2], [0, 1], records, replay_length
    )

    # Re-run with 3 groups and larger unequal victim counts: zero new compilations.
    with assert_no_triton_compile(kernels.retained_batched_materialize_kernel):
        _launch_fold(
            descriptors,
            [0, 1, 2],
            [0, 3, 3, 5],
            [3, 4, 5, 6, 7],
            [2, 3, 4, 5, 0],
            records,
            replay_length,
        )


def test_batched_materialize_handles_large_64bit_state_offsets():
    """64-bit page-stride addressing works when page * state_page_stride exceeds 2**31 elements."""
    torch.manual_seed(41)
    # Allocate one valid state page and synthesize a virtual descriptor base whose
    # page=1 offset exceeds 2**31 elements while landing back on state[0].
    state = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float32)
    large_page_stride = (1 << 31) + 16384
    byte_offset = large_page_stride * state.element_size()
    assert state.data_ptr() > byte_offset
    descriptors = torch.tensor(
        [
            _fold_descriptor_row(
                3,
                state.data_ptr() - byte_offset,
                (large_page_stride, *state.stride()[1:]),
            )
        ],
        dtype=torch.uint64,
        device="cuda",
    )
    records = _fold_records(2, 1, scale=0.2, decay=0.85)
    replay_length = torch.tensor([[0], [5]], dtype=torch.int32, device="cuda")
    expected = _fold(state[0], records, 1, 0, 5)

    _launch_fold(descriptors, [0], [0, 1], [1], [1], records, replay_length)
    torch.testing.assert_close(state[0], expected, atol=2e-6, rtol=2e-6)
