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

"""Validate explicit chain proposals on CUDA and ROCm."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import SparseDraftRows, prepare_draft_handoff
from tokenspeed_kernel.ops.metadata.admission import _consume_draft_handoff
from tokenspeed_kernel.selection import kernel_override
from utils import assert_no_triton_compile, assert_warmup_covers

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA or ROCm"
)
_DEVICE = "cuda"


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
