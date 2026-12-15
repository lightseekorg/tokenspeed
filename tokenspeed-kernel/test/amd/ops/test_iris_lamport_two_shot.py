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

import pytest

# The Iris protocols ship only with AMD's communication stack.
pytest.importorskip("iris")

from tokenspeed_kernel.ops.communication import iris as iris_ops  # noqa: E402
from tokenspeed_kernel.ops.communication._iris import all_reduce as ar  # noqa: E402

TwoShot = ar.ProducerLamportTwoShotTP8
# Kimi K3's paired MoE payload per row: hidden plus routed latent.
ROW = 7168 + 3584
WINDOW = ar.ProducerLamport.ALL_REDUCE_MAX_NUMEL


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
    state.lamport_two_shot_tp8 = two_shot
    return state, one_shot, two_shot


@pytest.mark.parametrize(
    "rows, protocol",
    [
        (8, "one-shot"),
        (48, "two-shot"),
        # A whole one-shot tile but not a whole two-shot tile.
        (49, "one-shot"),
        # Past the one-shot's window only whole two-shot tiles reduce here.
        (131, None),
        (288, "two-shot"),
    ],
)
def test_payload_size_alone_picks_the_protocol(rows, protocol) -> None:
    state, one_shot, two_shot = _state(288)
    runs = {"one-shot": one_shot.run, "two-shot": two_shot.run, None: None}
    assert state._lamport_run(rows * ROW) == runs[protocol]
    assert state.lamport_serves(rows * ROW) == (protocol is not None)
