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

"""Resetting the padding tails of persistent buffers past the live counts."""

import pytest
import torch
from tokenspeed_kernel.ops.metadata import PaddingTails, TailLength
from tokenspeed_kernel.ops.metadata.padding_tails import _padding_tails_kernel
from utils import assert_no_triton_compile

DEVICES = ["cpu", "cuda"]


def _device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return device


def _buffers(device):
    """Token- and request-length buffers of both widths, as a step leaves them."""
    return {
        "ids": torch.full((5000,), -7, dtype=torch.int32, device=device),
        "positions": torch.full((5000,), -7, dtype=torch.int64, device=device),
        "lengths": torch.full((5000,), -7, dtype=torch.int32, device=device),
        "slots": torch.full((300,), -7, dtype=torch.int64, device=device),
        "seq_lens": torch.full((300,), -7, dtype=torch.int32, device=device),
    }


def _tails(buffers, device):
    tails = PaddingTails(device)
    tails.add(buffers["ids"], TailLength.TOKENS, 1)
    tails.add(buffers["positions"], TailLength.TOKENS, 0)
    tails.add(buffers["lengths"], TailLength.REQUESTS, 0)
    tails.add(buffers["slots"], TailLength.REQUESTS, 2**40 + 5)
    tails.add(buffers["seq_lens"], TailLength.REQUESTS, -3)
    tails.finalize()
    return tails


VALUES = {
    "ids": (TailLength.TOKENS, 1),
    "positions": (TailLength.TOKENS, 0),
    "lengths": (TailLength.REQUESTS, 0),
    "slots": (TailLength.REQUESTS, 2**40 + 5),
    "seq_lens": (TailLength.REQUESTS, -3),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("tokens", "requests"),
    ((0, 0), (1, 1), (17, 3), (1023, 64), (1024, 256), (1025, 299), (4999, 300)),
)
def test_fill_resets_each_buffer_past_its_live_count(device, tokens, requests):
    device = _device(device)
    buffers = _buffers(device)

    _tails(buffers, device).fill(tokens, requests)

    for name, buffer in buffers.items():
        start, value = VALUES[name]
        live = tokens if start is TailLength.TOKENS else requests
        assert buffer[:live].eq(-7).all(), name
        assert buffer[live:].eq(value).all(), name


@pytest.mark.parametrize("device", DEVICES)
def test_fill_leaves_a_full_buffer_alone(device):
    device = _device(device)
    buffers = _buffers(device)

    _tails(buffers, device).fill(5000, 5000)

    for name, buffer in buffers.items():
        assert buffer.eq(-7).all(), name


@pytest.mark.parametrize("device", DEVICES)
def test_rows_of_a_table_are_tails_of_their_own(device):
    device = _device(device)
    table = torch.full((3, 40), -7, dtype=torch.int64, device=device)
    tails = PaddingTails(device)
    for row in table:
        tails.add(row, TailLength.TOKENS, 0)
    tails.finalize()

    tails.fill(11, 2)

    assert table[:, :11].eq(-7).all()
    assert not table[:, 11:].any()


def test_fill_is_one_launch_and_uploads_nothing():
    """The live counts are launch arguments: no copy precedes the launch."""
    device = _device("cuda")
    tails = _tails(_buffers(device), device)
    tails.fill(4, 2)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        tails.fill(9, 3)
        torch.cuda.synchronize()
    work = [e.name for e in profile.events() if getattr(e, "device_time", 0) > 0]

    assert len(work) == 1, work
    assert not work[0].startswith(("Memcpy", "Memset")), work


def test_live_counts_and_buffer_sets_share_one_binary():
    device = _device("cuda")
    tails = _tails(_buffers(device), device)
    tails.fill(4, 2)
    other = PaddingTails(device)
    other.add(torch.zeros(77, dtype=torch.int32, device=device), TailLength.TOKENS, 9)
    other.finalize()

    with assert_no_triton_compile(_padding_tails_kernel):
        tails.fill(4000, 250)
        tails.fill(0, 0)
        other.fill(3, 1)


@pytest.mark.parametrize(
    ("buffer", "error"),
    (
        (torch.zeros(8, dtype=torch.int16), TypeError),
        (torch.zeros(2, 8, dtype=torch.int32), ValueError),
        (torch.zeros(16, dtype=torch.int32)[::2], ValueError),
    ),
)
def test_add_rejects_buffers_it_cannot_address(buffer, error):
    with pytest.raises(error):
        PaddingTails("cpu").add(buffer, TailLength.TOKENS, 0)


def test_the_set_is_closed_once():
    tails = PaddingTails("cpu")
    with pytest.raises(RuntimeError, match="finalize"):
        tails.fill(0, 0)
    tails.finalize()
    with pytest.raises(RuntimeError, match="finalized"):
        tails.add(torch.zeros(4, dtype=torch.int32), TailLength.TOKENS, 0)
    with pytest.raises(RuntimeError, match="finalized"):
        tails.finalize()
