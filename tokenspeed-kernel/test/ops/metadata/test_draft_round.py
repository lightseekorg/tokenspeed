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

"""A hidden-state drafter's round start: last verified tokens, accepted
lengths and the first step's kept rows."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import prepare_draft_round
from tokenspeed_kernel.ops.metadata.draft_round import _prepare_draft_round_kernel
from utils import assert_no_triton_compile


def _inputs(batch, num_extends, rows_per_request, device, seed, id_dtype=torch.int32):
    torch.manual_seed(seed)
    num_decodes = batch - num_extends
    verified = torch.randint(
        0, 1 << 20, (num_extends + num_decodes * rows_per_request,), dtype=id_dtype
    )
    accepts = torch.randint(1, rows_per_request + 1, (batch,), dtype=torch.int32)
    slots = torch.randperm(batch + 3)[:batch]
    cached = torch.randint(0, 1 << 20, (batch + 3,), dtype=torch.int32)
    seq_lens = torch.randint(0, 1 << 20, (batch,), dtype=torch.int32)
    return tuple(t.to(device) for t in (verified, accepts, slots, cached, seq_lens))


def _expected(inputs, num_extends, rows_per_request, num_prefill_rows, window):
    """Extend request r continues from verified row r at its own length;
    decode request d from row ``d * rows_per_request - 1 + accepted`` of the
    decode rows, at its cache length plus the accepted tokens."""
    verified, accepts, slots, cached, seq_lens = (t.cpu() for t in inputs)
    tokens, frontier, gather = [], [], []
    for request in range(seq_lens.shape[0]):
        if request < num_extends:
            tokens.append(int(verified[request]))
            frontier.append(int(seq_lens[request]))
            continue
        accepted = int(accepts[request])
        row = (request - num_extends) * rows_per_request - 1 + accepted
        tokens.append(int(verified[num_extends + row]))
        frontier.append(int(cached[slots[request]]) + accepted)
        gather.append(num_prefill_rows + row)
    return [[token] * window for token in tokens], frontier, gather


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("batch", "num_extends", "rows_per_request"),
    ((1, 0, 4), (8, 0, 4), (5, 2, 4), (3, 3, 4), (64, 0, 1), (300, 7, 5)),
)
def test_round_continues_from_each_requests_last_verified_row(
    device, batch, num_extends, rows_per_request
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    inputs = _inputs(batch, num_extends, rows_per_request, device, batch)
    window, num_prefill_rows = rows_per_request, 3 * num_extends
    tokens, frontier, gather = _expected(
        inputs, num_extends, rows_per_request, num_prefill_rows, window
    )

    next_tokens, accepted, gather_ids = prepare_draft_round(
        *inputs,
        num_extends=num_extends,
        rows_per_request=rows_per_request,
        num_prefill_rows=num_prefill_rows,
        window=window,
    )

    assert next_tokens.dtype == torch.int32 and next_tokens.tolist() == tokens
    assert accepted.dtype == inputs[4].dtype and accepted.tolist() == frontier
    assert gather_ids.dtype == torch.int64 and gather_ids.tolist() == gather
    # The accepted lengths are a tensor of their own, not the caller's.
    assert accepted.data_ptr() != inputs[4].data_ptr()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("num_extends", [0, 2])
def test_round_continues_a_stopped_request_from_one_row(device, num_extends):
    """A stopped request accepted nothing; it starts the round as if it had
    accepted one row, so none of its indices leaves its own rows. An extend
    request's entry is not read."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    verified, accepts, slots, cached, seq_lens = _inputs(6, num_extends, 4, device, 1)
    accepts[:num_extends] = 0
    accepts[num_extends] = 0
    accepts[-1] = 0
    floored = accepts.clamp(min=1)

    def run(lengths):
        return prepare_draft_round(
            verified,
            lengths,
            slots,
            cached,
            seq_lens,
            num_extends=num_extends,
            rows_per_request=4,
            num_prefill_rows=7,
            window=4,
        )

    expected = _expected(
        (verified, floored, slots, cached, seq_lens), num_extends, 4, 7, 4
    )
    for lengths in (accepts, floored):
        next_tokens, frontier, gather_ids = run(lengths)
        assert next_tokens.tolist() == expected[0]
        assert frontier.tolist() == expected[1]
        assert gather_ids.tolist() == expected[2]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_round_fills_a_slice_of_a_fixed_window_and_reads_int64(device):
    """A captured graph's window is a slice of a larger buffer; the rows past
    the batch stay as they were."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    inputs = _inputs(6, 1, 4, device, 0, id_dtype=torch.int64)
    inputs = (inputs[0], inputs[1].long(), *inputs[2:])
    tokens, frontier, gather = _expected(inputs, 1, 4, 5, 4)
    buffer = torch.full((9, 4), -7, dtype=torch.int32, device=device)

    next_tokens, accepted, gather_ids = prepare_draft_round(
        *inputs,
        num_extends=1,
        rows_per_request=4,
        num_prefill_rows=5,
        window=4,
        next_tokens_out=buffer[:6],
    )

    assert next_tokens.data_ptr() == buffer.data_ptr()
    assert buffer[:6].tolist() == tokens and (buffer[6:] == -7).all()
    assert accepted.tolist() == frontier and gather_ids.tolist() == gather


def test_round_compiles_once_across_batches():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def run(batch, num_extends):
        prepare_draft_round(
            *_inputs(batch, num_extends, 4, "cuda", batch),
            num_extends=num_extends,
            rows_per_request=4,
            num_prefill_rows=num_extends,
            window=4,
        )

    run(2, 0)
    with assert_no_triton_compile(_prepare_draft_round_kernel):
        for batch, num_extends in ((1, 0), (3, 1), (16, 0), (37, 37), (64, 5)):
            run(batch, num_extends)


def test_round_rejects_layouts_it_cannot_index():
    inputs = _inputs(4, 1, 4, "cpu", 0)
    kwargs = dict(num_extends=1, rows_per_request=4, num_prefill_rows=0, window=4)
    with pytest.raises(ValueError, match="num_extends"):
        prepare_draft_round(*inputs, **(kwargs | {"num_extends": 5}))
    with pytest.raises(ValueError, match="shorter"):
        prepare_draft_round(inputs[0][:-1], *inputs[1:], **kwargs)
    with pytest.raises(ValueError, match="accept_lengths"):
        prepare_draft_round(inputs[0], inputs[1].float(), *inputs[2:], **kwargs)
    with pytest.raises(ValueError, match="req_pool_indices"):
        prepare_draft_round(*inputs[:2], inputs[2].int(), *inputs[3:], **kwargs)
    with pytest.raises(ValueError, match="next_tokens_out"):
        prepare_draft_round(
            *inputs, **kwargs, next_tokens_out=torch.empty(4, 3, dtype=torch.int32)
        )
