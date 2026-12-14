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

"""Build length-limited canonical Huffman tables for byte-valued Host KV."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import merge
from pathlib import Path

import numpy as np

# A decoder can resolve one symbol with a single 2**11-entry lookup.
MAX_BITS = 11
_SYMBOLS = 256
_FORMAT = 1


def _lengths(counts: np.ndarray) -> np.ndarray:
    """Binary package-merge, including one pseudocount for every unseen byte."""
    leaves = sorted((int(n) + 1, (i,)) for i, n in enumerate(counts))
    level = leaves
    for _ in range(MAX_BITS - 1):
        # Two adjacent items at this depth cost one item at the next depth.
        pairs = (
            (a[0] + b[0], a[1] + b[1])
            for a, b in zip(level[::2], level[1::2], strict=False)
        )
        level = list(merge(leaves, pairs, key=lambda item: item[0]))
    symbols = [s for _, package in level[: 2 * _SYMBOLS - 2] for s in package]
    return np.bincount(symbols, minlength=_SYMBOLS).astype(np.uint8)


def _cluster(hist: np.ndarray, groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Group channels by the cost of coding their bytes under a shared model."""
    # Seed with equal-sized bands of entropy. Stable order resolves ties.
    counts = hist.reshape(-1, _SYMBOLS).astype(np.float64)
    freq = counts + 1
    prob = freq / freq.sum(axis=1, keepdims=True)
    entropy = -(prob * np.log2(prob)).sum(axis=1)
    ids = np.empty(len(counts), dtype=np.intp)
    ids[entropy.argsort(kind="stable")] = np.arange(len(counts)) * groups // len(counts)
    for _ in range(16):
        totals = np.stack([counts[ids == g].sum(axis=0) for g in range(groups)]) + 1
        cost = -np.log2(totals / totals.sum(axis=1, keepdims=True))
        updated = (counts @ cost.T).argmin(axis=1)
        if np.array_equal(ids, updated):
            break
        ids = updated
    lengths = np.stack([_lengths(counts[ids == g].sum(axis=0)) for g in range(groups)])
    return ids.reshape(hist.shape[:-1]), lengths


@dataclass(frozen=True, slots=True)
class HuffmanTables:
    """K then V, each with a separate group assignment per layer and byte channel."""

    groups: np.ndarray
    lengths: np.ndarray

    def __post_init__(self) -> None:
        groups, lengths = self.groups, self.lengths
        if (
            groups.dtype != np.uint8
            or groups.ndim != 3
            or groups.shape[0] != 2
            or not groups.size
        ):
            raise ValueError("expected uint8 groups [2, layers, channels]")
        if (
            lengths.dtype != np.uint8
            or lengths.ndim != 2
            or lengths.shape[1] != _SYMBOLS
            or not 0 < len(lengths) <= 256
            or len(lengths) % 2
        ):
            raise ValueError(
                "expected an equal number of K and V codebooks of 256 bytes"
            )
        split = len(lengths) // 2
        if (
            groups[0].max() >= split
            or groups[1].min() < split
            or groups[1].max() >= len(lengths)
        ):
            raise ValueError("invalid K or V group")
        if lengths.min() < 1 or lengths.max() > MAX_BITS:
            raise ValueError("invalid code length")
        # Kraft equality means every decoder entry is covered exactly once.
        if np.any(
            (1 << (MAX_BITS - lengths.astype(np.int32))).sum(axis=1) != 1 << MAX_BITS
        ):
            raise ValueError("incomplete or oversubscribed codebook")
        groups.flags.writeable = lengths.flags.writeable = False

    def codes(self) -> np.ndarray:
        """Return right-aligned canonical codes indexed by group and byte."""
        out = np.empty_like(self.lengths, dtype=np.uint16)
        for dst, widths in zip(out, self.lengths, strict=True):
            code = previous = 0
            for symbol in widths.argsort(kind="stable"):
                width = int(widths[symbol])
                code <<= width - previous
                dst[symbol] = code
                code += 1
                previous = width
        return out

    def save(self, path: Path) -> None:
        with path.open("xb") as file:
            np.savez(file, version=_FORMAT, groups=self.groups, lengths=self.lengths)

    @classmethod
    def load(cls, path: Path, *, layers: int, channels: int) -> HuffmanTables:
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != _FORMAT:
                raise ValueError("unsupported Host KV table format")
            if data["groups"].shape != (2, layers, channels):
                raise ValueError("KV table layout mismatch")
            return cls(data["groups"], data["lengths"])


class KVCalibrator:
    """Accumulate write-back histograms, then publish one table for this pool."""

    def __init__(
        self, *, layers: int, channels: int, groups_per_kind: int, target_pages: int
    ):
        if layers < 1 or channels < 1 or target_pages < 1:
            raise ValueError("expected positive dimensions and page count")
        if not 1 <= groups_per_kind <= min(layers * channels, 128):
            raise ValueError("K and V group IDs must fit in one byte")
        self.groups_per_kind = groups_per_kind
        self.target_pages = target_pages
        self.pages_seen = 0
        self.tables: HuffmanTables | None = None
        self._counts: np.ndarray | None = np.zeros(
            (2, layers, channels, _SYMBOLS), dtype=np.int64
        )
        self._tokens_per_page: int | None = None

    def observe(
        self, counts: np.ndarray, *, pages: int, tokens_per_page: int
    ) -> HuffmanTables | None:
        """Consume a completed batch of [K/V, layer, channel, byte] counts."""
        if self.tables is not None:
            return self.tables
        hist = self._counts
        assert hist is not None
        if counts.shape != hist.shape or counts.dtype.kind not in "iu":
            raise ValueError("invalid histogram shape or type")
        if (
            pages <= 0
            or tokens_per_page <= 0
            or self._tokens_per_page not in (None, tokens_per_page)
        ):
            raise ValueError("invalid or inconsistent page geometry")
        samples = int(pages) * int(tokens_per_page)
        if (self.pages_seen + int(pages)) * int(tokens_per_page) > np.iinfo(
            np.int64
        ).max // _SYMBOLS:
            raise OverflowError("histogram too large")
        if (
            int(counts.min()) < 0
            or int(counts.max()) > samples
            or np.any(counts.sum(axis=-1, dtype=np.int64) != samples)
        ):
            raise ValueError("inconsistent byte counts")
        hist += counts.astype(np.int64, copy=False)
        self.pages_seen += int(pages)
        self._tokens_per_page = int(tokens_per_page)
        if self.pages_seen < self.target_pages:
            return None
        k, v = (_cluster(h, self.groups_per_kind) for h in hist)
        self.tables = HuffmanTables(
            np.stack((k[0], v[0] + self.groups_per_kind)).astype(np.uint8),
            np.concatenate((k[1], v[1])),
        )
        self._counts = None
        return self.tables


def calibrate(pages: np.ndarray, *, groups_per_kind: int) -> HuffmanTables:
    """Aggregate byte counts without staging the full dump in memory."""
    if (
        pages.ndim != 5
        or pages.shape[1] != 2
        or not pages.size
        or pages.dtype != np.uint8
    ):
        raise ValueError("expected uint8 [pages, 2, layers, tokens, channels]")
    n, _, layers, tokens, channels = pages.shape
    builder = KVCalibrator(
        layers=layers,
        channels=channels,
        groups_per_kind=groups_per_kind,
        target_pages=n,
    )
    offsets = np.arange(channels, dtype=np.int64) * 256
    counts = np.zeros((2, layers, channels, 256), dtype=np.int64)
    for page in pages:
        for kind, layer in np.ndindex(2, layers):
            symbols = page[kind, layer] + offsets
            counts[kind, layer] += np.bincount(
                symbols.ravel(), minlength=channels * 256
            ).reshape(channels, 256)
    table = builder.observe(counts, pages=n, tokens_per_page=tokens)
    assert table is not None
    return table
