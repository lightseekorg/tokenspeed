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

"""Independent small-vocabulary cases, with no device or model dependency."""

import math
import random
import struct
from collections import Counter
from test.truncated_reference import distribution, draw, pack, replay, verify

import pytest


@pytest.mark.parametrize(
    "k,p,expected",
    [
        (1, 0.97, 1),
        (127, 0.97, 124),
        (128, 0.97, 125),
        (128, 1.0, 128),
        (4, 0.5, 2),
        (4, math.nextafter(0.5, 1), 3),
        (4, math.nextafter(0.5, 0), 2),
    ],
)
def test_ties_and_boundary(k, p, expected):
    ids, logq = distribution([0.0] * 256, k, p)
    assert ids == list(range(expected))
    assert logq == [-math.log(expected)] * expected


def test_top_k_precedes_nucleus_and_replay():
    logits = [math.log(x) for x in (1, 2, 3, 4)]
    ids, logs = distribution(logits, 3, 0.75)
    assert ids == [3, 2]
    assert list(map(math.exp, logs)) == pytest.approx([4 / 7, 3 / 7])
    assert replay([100, 100, logits[2], logits[3]], ids + [-1]) == logs
    row = pack(ids, logs, 2, 128)
    assert len(row) == 1032
    assert struct.unpack_from("<ifiii", row) == (2, -math.inf, 3, 2, -1)
    assert struct.unpack_from("<fff", row, 520) == pytest.approx([*logs, -math.inf])
    with pytest.raises(ValueError):
        pack(ids, logs, 1, 128)


def test_rejection_and_bonus_scores_use_target():
    target = ([1, 0], [math.log(0.75), math.log(0.25)])
    draft = [0.5, 0.25, 0.25]
    high, low = target[1]
    assert verify([target] * 3, [draft] * 2, [1, 0], [0.2, 0.9], 0.1) == [
        (1, high),
        (1, high),
    ]
    assert verify([target] * 2, [draft], [2], [0.0], 0.2) == [(1, high)]
    assert verify([target] * 2, [draft], [1], [0.1], 0.9) == [(1, high), (0, low)]


@pytest.mark.parametrize("draft", [[0.25, 0.75, 0.0], [0.6, 0.1, 0.3], [0, 0, 1]])
def test_rejection_sampling_preserves_target(draft):
    rng = random.Random(17)
    target = ([1, 0], [math.log(0.75), math.log(0.25)])
    counts = Counter()
    for _ in range(20000):
        candidate = draw(range(3), draft, rng.random())
        result = verify(
            [target, target], [draft], [candidate], [rng.random()], rng.random()
        )
        counts[result[0][0]] += 1
    assert counts[2] == 0
    assert abs(counts[1] - 15000) < 6 * math.sqrt(20000 * 0.75 * 0.25)
