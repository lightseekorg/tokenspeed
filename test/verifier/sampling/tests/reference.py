"""Small CPU replay for the binary32 sampling specification."""

from __future__ import annotations

import struct
from fractions import Fraction


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def replay(xs: list[int], tile: int, bits: int, k: int) -> dict[str, int | bool]:
    """Replay rounded tiled sampling and compare it with exact prefixes."""
    if not isinstance(bits, int) or isinstance(bits, bool) or not 24 <= bits <= 40:
        raise ValueError("bits must be an integer in [24, 40]")
    if not isinstance(xs, (list, tuple)) or not xs:
        raise ValueError("xs must be a non-empty sequence")
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in xs):
        raise ValueError("weights must be non-negative integers")
    if (
        not isinstance(tile, int)
        or isinstance(tile, bool)
        or tile < 1
        or tile & (tile - 1)
    ):
        raise ValueError("tile must be a positive power of two")
    if len(xs) % tile:
        raise ValueError("tile must divide the row length")
    if sum(xs) != 1 << bits:
        raise ValueError("weights must sum exactly to one")
    if any(
        Fraction.from_float(_f32(x / (1 << bits))) != Fraction(x, 1 << bits) for x in xs
    ):
        raise ValueError("every weight must be exactly representable in binary32")
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k < 1 << 24:
        raise ValueError("k must be in [1, 2^24)")

    weights = [_f32(x / (1 << bits)) for x in xs]
    blocks = []
    for start in range(0, len(xs), tile):
        level = weights[start : start + tile]
        while len(level) > 1:
            level = [_f32(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
        blocks.append(level[0])

    rounded_total = _f32(0.0)
    for block_sum in blocks:
        rounded_total = _f32(rounded_total + block_sum)
    if rounded_total != 1.0:
        raise ValueError("rounded block total must equal one")

    coin = _f32(k / (1 << 24))
    before = _f32(0.0)
    selected_block = len(blocks) - 1
    for block_index, block_sum in enumerate(blocks):
        after = _f32(before + block_sum)
        if after > coin:
            selected_block = block_index
            break
        before = after

    local_coin = _f32(coin - before)
    start = selected_block * tile
    prefix = _f32(0.0)
    last_positive = start
    lost = False
    observed = start
    found = False
    for index in range(start, start + tile):
        weight = weights[index]
        if weight > 0:
            last_positive = index
        after = _f32(prefix + weight)
        if weight > 0 and after == prefix:
            lost = True
        prefix = after
        if after > local_coin:
            observed = index
            found = True
            break
    fallback = not found
    if fallback:
        observed = last_positive

    exact_before = 0
    reference = len(xs) - 1
    for index, weight in enumerate(xs):
        exact_before += weight
        if exact_before * (1 << 24) > k * (1 << bits):
            reference = index
            break

    exact_lo = sum(xs[:observed])
    exact_hi = exact_lo + xs[observed]
    gap = max(
        0,
        _ceil_div(exact_lo * (1 << 24), 1 << bits) - k,
        k + 1 - _ceil_div(exact_hi * (1 << 24), 1 << bits),
    )
    return {
        "observed": observed,
        "reference": reference,
        "gap": gap,
        "fallback": fallback,
        "lost": lost,
    }
