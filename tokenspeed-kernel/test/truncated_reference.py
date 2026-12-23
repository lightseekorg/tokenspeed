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

"""Scalar FP64 oracle for one-step sampling and fixed-width chain verification.

Use full sorts, explicit candidate IDs and externally supplied coins. Neither
the production selector nor the device reductions are used by this oracle.
"""

import math
import struct


def replay(logits, ids):
    """Normalize only the indicated valid candidates, in replay order."""
    scores = [float(logits[i]) for i in ids if i >= 0]
    maximum = max(scores)
    shifted = [v - maximum for v in scores]
    log_z = math.log(math.fsum(map(math.exp, shifted)))
    return [x - log_z for x in shifted]


def distribution(logits, k, p):
    """Return the shortest prefix reaching p after the first k-way normalization."""
    if not 1 <= k <= len(logits) or not 0 < p <= 1:
        raise ValueError("invalid truncation parameters")
    ids = sorted(range(len(logits)), key=lambda i: (-float(logits[i]), i))[:k]
    weights = [math.exp(float(logits[i]) - float(logits[ids[0]])) for i in ids]
    if p < 1:
        threshold = math.fsum(weights) * p
        for end in range(1, k + 1):
            if math.fsum(weights[:end]) >= threshold:
                ids = ids[:end]
                break
    return ids, replay(logits, ids)


def draw(ids, weights, coin):
    """Inverse CDF, including for an unnormalized residual."""
    total = math.fsum(weights)
    if not 0 <= coin < 1 or total <= 0:
        raise ValueError("invalid draw")
    mass = 0.0
    for token, weight in zip(ids, weights, strict=True):
        mass += weight
        if mass > coin * total:
            return token
    raise ArithmeticError("CDF did not cover the draw")


def verify(targets, drafts, proposals, coins, final_coin):
    """Return emitted (ID, target logprob) pairs through rejection or bonus."""
    emitted = []
    for target, draft, token, coin in zip(
        targets[:-1], drafts, proposals, coins, strict=True
    ):
        ids, logq = target
        log_by_id = dict(zip(ids, logq, strict=True))
        if coin * draft[token] >= math.exp(log_by_id.get(token, -math.inf)):
            residual = [max(math.exp(log_by_id[i]) - draft[i], 0) for i in ids]
            replacement = draw(ids, residual, final_coin)
            return emitted + [(replacement, log_by_id[replacement])]
        emitted.append((token, log_by_id[token]))
    ids, logq = targets[-1]
    bonus = draw(ids, list(map(math.exp, logq)), final_coin)
    return emitted + [(bonus, logq[ids.index(bonus)])]


def pack(ids, logq, sampled, width):
    """Little-endian row with no private D2H column."""
    if sampled not in ids or not len(ids) == len(logq) <= width:
        raise ValueError("invalid row")
    pad = width - len(ids)
    return struct.pack(
        f"<if{width}i{width}f",
        sampled,
        -math.inf,
        *ids,
        *([-1] * pad),
        *logq,
        *([-math.inf] * pad),
    )
