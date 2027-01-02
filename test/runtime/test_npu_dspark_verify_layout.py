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

"""DSpark device prefix allocation against the sequential FP32 reference."""

import pytest
import torch

ascend_dsv41_verify_layout = pytest.importorskip(
    "tokenspeed_kernel_npu.ops.dsv41_verify"
).ascend_dsv41_verify_layout


@pytest.fixture(params=["cpu", "npu"])
def device(request):
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires an Ascend device")
    return request.param


def _outputs(bs, capacity, device):
    return dict(
        rows_out=torch.empty(capacity, dtype=torch.int64, device=device),
        indptr_out=torch.empty(bs + 1, dtype=torch.int64, device=device),
        counts_out=torch.empty(bs, dtype=torch.int64, device=device),
        valid_out=torch.empty((), dtype=torch.bool, device=device),
    )


def _layout(scores, capacity, out, *, latest=None, slots=None, active=None):
    if scores.device.type == "npu":
        # Exercise public validation and kernel selection on the real device.
        from tokenspeed_kernel.ops.attention.dsv41 import verify_layout

        verify_layout(
            scores,
            query_capacity=capacity,
            latest_scores=latest,
            request_slots=slots,
            active_count=active,
            **out,
        )
    else:
        ascend_dsv41_verify_layout(
            scores,
            capacity,
            latest_scores=latest,
            request_slots=slots,
            active_count=active,
            **out,
        )


def _reference(scores, capacity, *, latest=None, slots=None, active=None):
    scores = scores.cpu().clone()
    bs, draft = scores.shape
    live = bs if active is None else int(active.cpu().item())
    if latest is not None:
        latest = latest.cpu()
        for row, slot in enumerate(slots.cpu().tolist()):
            if 0 <= slot < len(latest) and torch.isfinite(latest[slot]).all():
                scores[row] = latest[slot]
    probabilities = torch.sigmoid(scores.clamp(-60, 60))
    gains = []
    unknown = 0
    for row in range(live):
        finite = bool(torch.isfinite(scores[row]).all())
        unknown += not finite
        survival = torch.tensor(1.0, dtype=torch.float32)
        for column in range(draft):
            survival = survival * probabilities[row, column]
            gains.append((float(survival) if finite else float("inf"), row, column))
    gains.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    counts = [1] * bs
    valid = unknown * draft <= capacity - bs
    if valid:
        for _, row, _ in gains[: capacity - bs]:
            counts[row] += 1
    starts = [0]
    rows = []
    for row, count in enumerate(counts):
        starts.append(starts[-1] + count)
        rows.extend(row * (draft + 1) + column for column in range(count))
    rows.extend([0] * (capacity - len(rows)))
    return dict(
        rows_out=torch.tensor(rows, dtype=torch.int64),
        indptr_out=torch.tensor(starts, dtype=torch.int64),
        counts_out=torch.tensor(counts, dtype=torch.int64),
        valid_out=torch.tensor(valid),
    )


def _check(actual, expected):
    for name, tensor in actual.items():
        torch.testing.assert_close(tensor.cpu(), expected[name], atol=0, rtol=0)


def test_known_global_budget_and_request_major_ties(device):
    scores = torch.tensor(
        [[8.0, 8.0, 8.0], [-8.0, -8.0, -8.0], [0.0, 0.0, 0.0]], device=device
    )
    out = _outputs(3, 7, device)
    _layout(scores, 7, out)
    assert out["counts_out"].tolist() == [4, 1, 2]
    assert out["indptr_out"].tolist() == [0, 4, 5, 7]
    assert out["rows_out"].tolist() == [0, 1, 2, 3, 4, 8, 9]
    scores.fill_(1000)
    _layout(scores, 7, out)
    assert out["counts_out"].tolist() == [4, 2, 1]
    _check(out, _reference(scores, 7))


@pytest.mark.parametrize(
    "capacity,valid,counts", [(4, False, [1, 1]), (5, True, [4, 1])]
)
def test_unknown_history_requires_full_row(device, capacity, valid, counts):
    scores = torch.tensor([[float("nan"), 8.0, 8.0], [0.0, 0.0, 0.0]], device=device)
    out = _outputs(2, capacity, device)
    _layout(scores, capacity, out)
    assert out["valid_out"].item() == valid
    assert out["counts_out"].tolist() == counts
    _check(out, _reference(scores, capacity))


@pytest.mark.parametrize("bs,draft", [(1, 1), (4, 3), (8, 31), (682, 5)])
@pytest.mark.parametrize("kind", ["random", "zero", "underflow", "nonfinite"])
def test_layout_matches_sequential_reference(device, bs, draft, kind):
    scores = torch.randn(bs, draft, generator=torch.Generator().manual_seed(42))
    if kind == "zero":
        scores.zero_()
    elif kind == "underflow":
        scores.fill_(-1000)
    elif kind == "nonfinite":
        scores[::2, 0] = float("nan")
        scores[1::4, -1] = float("inf")
    scores = scores.to(device)
    for capacity in sorted({bs, bs + 1, bs * (draft + 1) - 1, bs * (draft + 1)}):
        out = _outputs(bs, capacity, device)
        _layout(scores, capacity, out)
        _check(out, _reference(scores, capacity))


@pytest.mark.parametrize("live", [0, 1, 3, 4])
@pytest.mark.parametrize("capacity", [4, 7, 16])
def test_latest_slot_gather_history_fallback_and_padding(device, live, capacity):
    # Both history and current rows may be strided views. A nonfinite current
    # row must use the whole history row, not a per-position mixture.
    history = torch.zeros(4, 6, device=device)[:, :3]
    history[0].fill_(8)
    history[1].fill_(-8)
    history[2, 0] = float("nan")
    table = torch.zeros(5, 6, device=device)[:, :3]
    table[3].fill_(-8)
    table[1] = torch.tensor([float("nan"), 8.0, 8.0], device=device)
    table[4].fill_(8)
    slots = torch.tensor([3, 1, 4, 0], dtype=torch.int32, device=device)
    active = torch.tensor(live, dtype=torch.int64, device=device)
    out = _outputs(4, capacity, device)
    _layout(history, capacity, out, latest=table, slots=slots, active=active)
    _check(out, _reference(history, capacity, latest=table, slots=slots, active=active))


@pytest.mark.parametrize("rows", [0, 2])
def test_missing_latest_slots_use_history(device, rows):
    history = torch.tensor([[8.0, 8.0], [-8.0, -8.0]], device=device)
    latest = torch.zeros(rows, 2, device=device)
    slots = torch.tensor([-1, rows], dtype=torch.int64, device=device)
    out = _outputs(2, 4, device)
    _layout(history, 4, out, latest=latest, slots=slots)
    _check(out, _reference(history, 4, latest=latest, slots=slots))


def test_npu_graph_replay_refreshes_scores_slots_and_active_count():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend device")
    scores = torch.zeros(4, 3, device="npu")
    latest = torch.zeros(6, 3, device="npu")
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="npu")
    active = torch.tensor(4, dtype=torch.int64, device="npu")
    out = _outputs(4, 9, "npu")
    addresses = {name: tensor.data_ptr() for name, tensor in out.items()}

    def run():
        _layout(scores, 9, out, latest=latest, slots=slots, active=active)

    for _ in range(3):
        run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for live, bad_row in [(4, False), (2, True), (0, False), (3, False)]:
        scores.fill_(-8)
        latest.fill_(-8)
        latest[5].fill_(8)
        if bad_row:
            latest[1, 0] = float("nan")
            scores[1, 1] = float("inf")
        slots.copy_(torch.tensor([5, 1, 0, 2], dtype=slots.dtype, device="npu"))
        active.fill_(live)
        graph.replay()
        _check(out, _reference(scores, 9, latest=latest, slots=slots, active=active))
        assert addresses == {name: tensor.data_ptr() for name, tensor in out.items()}
    graph.reset()
