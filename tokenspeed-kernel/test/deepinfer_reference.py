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

"""Independent integer reference, with the complete padded interval tree."""

import math


def _philox(seed, seq, counter):
    mask = (1 << 32) - 1
    c0, c1, c2, c3 = counter & mask, counter >> 32, seq & mask, seq >> 32
    k0, k1 = seed & mask, (seed >> 32) & mask
    for _ in range(10):
        a, b = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = (b >> 32) ^ c1 ^ k0, b & mask, (a >> 32) ^ c3 ^ k1, a & mask
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    return c0, c1, c2, c3


def _draw(seed, pos, mass, wide):
    maximum = (1 << (64 if wide else 32)) - 1
    cutoff = maximum // mass * mass
    for counter in range(100):
        words = _philox(seed, pos * 3 + (2 if wide else 0), counter)
        draws = (
            [(words[0] << 32) | words[1], (words[2] << 32) | words[3]]
            if wide
            else words
        )
        for draw in draws:
            if draw < cutoff:
                return draw % mass
    raise AssertionError("RNG exhausted")


def _expected(probs, seeds, positions, q=None, candidates=None):
    vocab = probs.shape[1]
    groups = 2048 if vocab >= 8192 else 1 << (vocab - 1).bit_length()
    slots = 1 << (((vocab + groups - 1) // groups) - 1).bit_length()
    size = groups * slots
    results = []
    accepted = []
    for row, values in enumerate(probs.tolist()):
        p = [min(math.floor(v * 2**31), 2**31 - 1) for v in values] + [0] * (
            size - vocab
        )
        order = [g + s * groups for g in range(groups) for s in range(slots)]
        if q is None:
            draw = _draw(seeds[row], positions[row], sum(p), False)
            total = 0
            for i in order:
                total += p[i]
                if total > draw:
                    results.append(i)
                    break
        else:
            weights = [
                min(math.floor(v * 2**31), 2**31 - 1) for v in q[row].tolist()
            ] + [0] * (size - vocab)
            zp, zq = sum(p), sum(weights)
            x = candidates[row]
            ps, qs = zq * p[x], zp * weights[x]
            s = _draw(seeds[row], positions[row], qs, True)
            accept = s < ps
            accepted.append(accept)
            if accept:
                results.append(x)
                continue
            heights = [0]
            for i in order:
                heights.append(heights[-1] + zq * p[i] - zp * weights[i])
            leaf = (x % groups) * slots + x // groups
            h = heights[leaf + 1] + s - ps
            for level in range(size.bit_length() - 1):
                width = 1 << level
                left = leaf // (2 * width) * (2 * width)
                is_left = not (leaf & width)
                endpoint = heights[left + 2 * width if is_left else left]
                if (endpoint > h) if is_left else (endpoint <= h):
                    lo, hi = (
                        (left + width, left + 2 * width)
                        if is_left
                        else (left, left + width)
                    )
                    break
            else:
                raise AssertionError("unpaired interval")
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if heights[mid] > h:
                    hi = mid
                else:
                    lo = mid
            results.append(order[lo])
    return results, accepted
