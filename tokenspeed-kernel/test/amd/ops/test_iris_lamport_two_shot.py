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

"""A CDNA5 TP8 group moves BF16 payloads from the Lamport one-shot to the
two-shot only past an opt-in byte threshold and inside the one-shot's window."""

import types

import pytest
import torch

# The Iris protocols ship only with AMD's communication stack.
pytest.importorskip("iris")

from tokenspeed_kernel.ops.communication import iris as iris_ops  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import all_reduce as ar  # noqa: E402

TwoShot = ar.ProducerLamportTwoShot
# Kimi K3's paired MoE payload per row: hidden plus routed latent.
ROW = 7168 + 3584
WINDOW = ar.ProducerLamport.ALL_REDUCE_MAX_NUMEL


def _platform(monkeypatch, *, cdna5: bool) -> None:
    platform = types.SimpleNamespace(is_cdna4=not cdna5, is_cdna5=cdna5)
    monkeypatch.setattr(ar, "current_platform", lambda: platform)


@pytest.fixture
def cdna5(monkeypatch) -> None:
    _platform(monkeypatch, cdna5=True)


@pytest.mark.parametrize("value", [None, "", "0"])
def test_the_two_shot_is_opt_in(cdna5, monkeypatch, value) -> None:
    if value is None:
        monkeypatch.delenv(TwoShot.MIN_BYTES_ENV, raising=False)
    else:
        monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, value)
    assert TwoShot.min_numel(8, torch.bfloat16) == 0
    assert TwoShot.all_reduce_numel(WINDOW, 8, torch.bfloat16) == 0


def test_the_threshold_rounds_up_to_whole_elements(cdna5, monkeypatch) -> None:
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "1000001")
    assert TwoShot.min_numel(8, torch.bfloat16) == 500001


@pytest.mark.parametrize(
    "world_size, dtype", [(4, torch.bfloat16), (2, torch.bfloat16), (8, torch.float16)]
)
def test_only_tp8_bf16_takes_the_two_shot(
    cdna5, monkeypatch, world_size, dtype
) -> None:
    """At TP4 the two-shot's pairwise sum would change the one-shot's bits."""
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "1")
    assert TwoShot.min_numel(world_size, dtype) == 0


def test_cdna4_keeps_its_own_protocols(monkeypatch) -> None:
    _platform(monkeypatch, cdna5=False)
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "1")
    assert TwoShot.min_numel(8, torch.bfloat16) == 0


def test_the_capacity_stays_inside_the_one_shot_window(cdna5, monkeypatch) -> None:
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, str(2 * 48 * ROW))
    # Whole one-shot tiles, but not whole two-shot tiles.
    window = 101 * ROW
    assert TwoShot.all_reduce_numel(window, 8, torch.bfloat16) == window - 512
    # A threshold past the window leaves every payload on the one-shot.
    assert TwoShot.all_reduce_numel(40 * ROW, 8, torch.bfloat16) == 0


def test_the_heap_grows_by_the_two_shot_mailboxes(cdna5, monkeypatch) -> None:
    monkeypatch.delenv(TwoShot.MIN_BYTES_ENV, raising=False)
    base = ar.all_reduce_heap_bytes(WINDOW, WINDOW, 8, torch.bfloat16)
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "1")
    grown = ar.all_reduce_heap_bytes(WINDOW, WINDOW, 8, torch.bfloat16)
    assert grown - base == TwoShot.heap_bytes(WINDOW, 8)


@pytest.mark.parametrize(
    "rows, protocol",
    [
        (8, "one-shot"),
        (46, "one-shot"),
        (48, "two-shot"),
        # A whole one-shot tile but not a whole two-shot tile.
        (49, "one-shot"),
        (128, "two-shot"),
        (130, None),
    ],
)
def test_payload_size_alone_picks_the_protocol(rows, protocol) -> None:
    one_shot = object.__new__(ar.ProducerLamport)
    one_shot.max_numel = WINDOW
    two_shot = object.__new__(TwoShot)
    two_shot.min_numel = 48 * ROW
    two_shot.max_numel = WINDOW
    state = object.__new__(iris_ops.IrisAllReduce)
    state.lamport = one_shot
    state.lamport_two_shot = two_shot
    runs = {"one-shot": one_shot.run, "two-shot": two_shot.run, None: None}
    assert state._lamport_run(rows * ROW) == runs[protocol]


def test_without_the_two_shot_the_one_shot_serves_its_window() -> None:
    one_shot = object.__new__(ar.ProducerLamport)
    one_shot.max_numel = WINDOW
    state = object.__new__(iris_ops.IrisAllReduce)
    state.lamport = one_shot
    state.lamport_two_shot = None
    assert state._lamport_run(128 * ROW) == one_shot.run
