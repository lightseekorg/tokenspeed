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
two-shot only past an opt-in byte threshold, up to Kimi K3.1's c48 decode
MoE payload, past the one-shot's window."""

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
# A K3 group's staged capacity: 512 KiB of BF16.
STAGED = 262144


def _platform(monkeypatch, *, cdna5: bool) -> None:
    platform = types.SimpleNamespace(is_cdna4=not cdna5, is_cdna5=cdna5)
    monkeypatch.setattr(ar, "current_platform", lambda: platform)


@pytest.fixture
def cdna5(monkeypatch) -> None:
    _platform(monkeypatch, cdna5=True)


@pytest.mark.parametrize("value", [None, ""])
def test_the_two_shot_is_on_from_512_kib_by_default(cdna5, monkeypatch, value) -> None:
    if value is None:
        monkeypatch.delenv(TwoShot.MIN_BYTES_ENV, raising=False)
    else:
        monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, value)
    assert TwoShot.min_numel(8, torch.bfloat16) == (512 << 10) // 2


def test_zero_turns_the_two_shot_off(cdna5, monkeypatch) -> None:
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "0")
    assert TwoShot.min_numel(8, torch.bfloat16) == 0
    assert TwoShot.all_reduce_numel(STAGED, 8192 * ROW, 8, torch.bfloat16) == 0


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


def test_the_capacity_reaches_past_the_one_shot_window(cdna5, monkeypatch) -> None:
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, str(2 * 48 * ROW))
    # The larger request in whole two-shot tiles: 101 rows end mid-tile.
    assert TwoShot.all_reduce_numel(STAGED, 101 * ROW, 8, torch.bfloat16) == (
        101 * ROW - 512
    )
    # Clamped to c48's 288-row payload, past the one-shot's 128 rows.
    assert TwoShot.all_reduce_numel(STAGED, 8192 * ROW, 8, torch.bfloat16) == (
        288 * ROW
    )
    # A threshold past the capacity leaves every payload on the one-shot.
    assert TwoShot.all_reduce_numel(0, 40 * ROW, 8, torch.bfloat16) == 0


def test_the_heap_grows_by_the_two_shot_mailboxes(cdna5, monkeypatch) -> None:
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "0")
    # The Lamport mailboxes are sized on top of the heap floor (head's
    # all_reduce_lamport_heap_bytes), two-shot mailboxes included.
    base = ar.all_reduce_lamport_heap_bytes(STAGED, 8192 * ROW, 8, torch.bfloat16)
    monkeypatch.setenv(TwoShot.MIN_BYTES_ENV, "1")
    grown = ar.all_reduce_lamport_heap_bytes(STAGED, 8192 * ROW, 8, torch.bfloat16)
    assert grown - base == TwoShot.heap_bytes(288 * ROW, 8)


def _state(two_shot_max_rows: int | None) -> tuple:
    one_shot = object.__new__(ar.ProducerLamport)
    one_shot.max_numel = WINDOW
    two_shot = None
    if two_shot_max_rows is not None:
        two_shot = object.__new__(TwoShot)
        two_shot.min_numel = 48 * ROW
        two_shot.max_numel = two_shot_max_rows * ROW
    state = object.__new__(iris_ops.IrisAllReduce)
    state.lamport = one_shot
    state.lamport_two_shot = two_shot
    return state, one_shot, two_shot


@pytest.mark.parametrize(
    "rows, protocol",
    [
        (8, "one-shot"),
        (46, "one-shot"),
        (48, "two-shot"),
        # A whole one-shot tile but not a whole two-shot tile.
        (49, "one-shot"),
        (128, "two-shot"),
        # Past the one-shot's window only whole two-shot tiles reduce here.
        (130, "two-shot"),
        (131, None),
        (288, "two-shot"),
        (290, None),
    ],
)
def test_payload_size_alone_picks_the_protocol(rows, protocol) -> None:
    state, one_shot, two_shot = _state(288)
    runs = {"one-shot": one_shot.run, "two-shot": two_shot.run, None: None}
    assert state._lamport_run(rows * ROW) == runs[protocol]
    assert state.lamport_serves(rows * ROW) == (protocol is not None)


def test_without_the_two_shot_the_one_shot_serves_its_window() -> None:
    state, one_shot, _ = _state(None)
    assert state._lamport_run(128 * ROW) == one_shot.run
    assert not state.lamport_serves(130 * ROW)
