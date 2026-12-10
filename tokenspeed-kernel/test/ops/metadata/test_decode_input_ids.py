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

"""Gathering a decode forward's bounded input tokens from the per-slot window."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import gather_decode_input_ids
from tokenspeed_kernel.ops.metadata.decode_input_ids import (
    _gather_decode_input_ids_kernel,
)
from utils import assert_no_triton_compile

_INPUT_VOCAB, _VOCAB = 1000, 900


def _expected(window, slots, first_token_limit, candidate_limit):
    """Request r's row is its slot's window: column 0 bounded by the input
    vocabulary, the other columns by the candidates' vocabulary; a limit of
    None keeps the tokens as written."""

    def bound(token, limit):
        return token if limit is None else min(max(token, 0), limit - 1)

    rows = []
    for slot in slots.tolist():
        row = window[slot].tolist()
        rows.append(
            [bound(row[0], first_token_limit)]
            + [bound(token, candidate_limit) for token in row[1:]]
        )
    return torch.tensor(rows, dtype=torch.int32).reshape(len(rows), window.shape[1])


def _inputs(pool, width, batch, device, seed):
    generator = torch.Generator().manual_seed(seed)
    # In range, below zero, between the two vocabularies and past both.
    window = torch.randint(
        -50, _INPUT_VOCAB + 50, (pool, width), generator=generator, dtype=torch.int32
    )
    slots = torch.randperm(pool, generator=generator)[:batch]
    return window.to(device), slots.to(device)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("pool", "width", "batch"), ((9, 4, 1), (65, 4, 8), (300, 1, 64), (300, 8, 257))
)
def test_gather_bounds_each_requests_window(device, pool, width, batch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    window, slots = _inputs(pool, width, batch, device, pool + batch)
    source = window.clone()
    out = torch.full((batch, width), -7, dtype=torch.int32, device=device)

    gather_decode_input_ids(
        window, slots, out, first_token_limit=_INPUT_VOCAB, candidate_limit=_VOCAB
    )

    assert torch.equal(out.cpu(), _expected(source.cpu(), slots, _INPUT_VOCAB, _VOCAB))
    assert torch.equal(window, source)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("first_token_limit", "candidate_limit"),
    ((None, None), (None, _VOCAB), (_INPUT_VOCAB, None)),
)
def test_gather_keeps_unbounded_columns_as_written(
    device, first_token_limit, candidate_limit
):
    """A caller that still reads the tokens raw (the n-gram history) bounds
    them afterwards."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    window, slots = _inputs(65, 4, 8, device, 11)
    out = torch.empty((8, 4), dtype=torch.int32, device=device)

    gather_decode_input_ids(
        window,
        slots,
        out,
        first_token_limit=first_token_limit,
        candidate_limit=candidate_limit,
    )

    expected = _expected(window.cpu(), slots, first_token_limit, candidate_limit)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gather_writes_a_view_of_a_longer_buffer_and_nothing_past_it(device):
    """The runtime's destination is the live prefix of its token buffer."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    window, slots = _inputs(40, 4, 5, device, 3)
    buffer = torch.full((64,), -7, dtype=torch.int32, device=device)

    gather_decode_input_ids(
        window,
        slots,
        buffer[:20].view(-1, 4),
        first_token_limit=_INPUT_VOCAB,
        candidate_limit=_INPUT_VOCAB,
    )

    expected = _expected(window.cpu(), slots, _INPUT_VOCAB, _INPUT_VOCAB)
    assert torch.equal(buffer[:20].cpu(), expected.reshape(-1))
    assert (buffer[20:] == -7).all()


def test_gather_compiles_once_across_batches_and_widths():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def run(pool, width, batch, limit):
        window, slots = _inputs(pool, width, batch, "cuda", batch)
        out = torch.empty((batch, width), dtype=torch.int32, device="cuda")
        gather_decode_input_ids(
            window, slots, out, first_token_limit=limit, candidate_limit=limit - 3
        )

    run(40, 4, 2, 1000)
    with assert_no_triton_compile(_gather_decode_input_ids_kernel):
        for pool, width, batch, limit in (
            (40, 4, 1, 1000),
            (65, 4, 16, 248320),
            (300, 8, 37, 4096),
            (300, 1, 64, 77),
        ):
            run(pool, width, batch, limit)


def test_gather_reads_a_slot_past_int32_elements():
    """A slot times the window's row stride is computed in int64."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    elements = 2**31 + 64
    if torch.cuda.get_device_properties(0).total_memory < 3 * 4 * elements:
        pytest.skip("needs a GPU that holds the 8 GiB window with room to spare")
    storage = torch.empty(elements, dtype=torch.int32, device="cuda")
    stride = 2**29
    window = storage.as_strided((5, 4), (stride, 1))
    window[4] = torch.tensor([11, -3, 2000, 7], dtype=torch.int32, device="cuda")
    window[0] = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="cuda")
    slots = torch.tensor([4, 0], device="cuda")
    out = torch.empty((2, 4), dtype=torch.int32, device="cuda")

    gather_decode_input_ids(
        window, slots, out, first_token_limit=_INPUT_VOCAB, candidate_limit=_VOCAB
    )

    assert out.tolist() == [[11, 0, _VOCAB - 1, 7], [1, 2, 3, 4]]


def test_gather_rejects_layouts_it_cannot_index():
    window = torch.zeros((8, 4), dtype=torch.int32)
    slots = torch.arange(2)
    out = torch.zeros((2, 4), dtype=torch.int32)
    limits = dict(first_token_limit=10, candidate_limit=10)
    with pytest.raises(ValueError, match="window must be"):
        gather_decode_input_ids(window.long(), slots, out, **limits)
    with pytest.raises(ValueError, match="req_pool_indices must be"):
        gather_decode_input_ids(window, slots.int(), out, **limits)
    with pytest.raises(ValueError, match="out must be"):
        gather_decode_input_ids(window, slots, out[:, :3], **limits)
    with pytest.raises(ValueError, match="positive"):
        gather_decode_input_ids(
            window, slots, out, first_token_limit=10, candidate_limit=0
        )
