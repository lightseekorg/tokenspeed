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

"""Behavioral tests for the Host KV byte model."""

from pathlib import Path

import numpy as np
import pytest

from tokenspeed.runtime.cache.l2.calibrate_kv import calibrate
from tokenspeed.runtime.cache.l2.huffman import MAX_BITS, HuffmanTables, KVCalibrator


def histogram(pages: np.ndarray) -> np.ndarray:
    return np.stack(
        [(pages == value).sum(axis=(0, 3)) for value in range(256)], axis=-1
    )


def test_runtime_and_offline_agree_across_batch_boundaries(tmp_path: Path):
    pages = np.random.default_rng(4).integers(0, 20, (7, 2, 3, 9, 5), dtype=np.uint8)
    pages[:, 0, :, :, 0] = 0
    pages[:, 1, :, :, 0] = 255
    builder = KVCalibrator(layers=3, channels=5, groups_per_kind=3, target_pages=6)
    first = histogram(pages[:2])
    assert builder.observe(first, pages=2, tokens_per_page=9) is None
    first.fill(0)
    result = builder.observe(histogram(pages[2:]), pages=5, tokens_per_page=9)
    assert result is not None
    assert builder.pages_seen == 7
    assert builder.observe(histogram(pages), pages=7, tokens_per_page=9) is result
    assert builder.pages_seen == 7
    offline = calibrate(pages, groups_per_kind=3)
    file = tmp_path / "table.npz"
    offline.save(file)
    loaded = HuffmanTables.load(file, layers=3, channels=5)
    np.testing.assert_array_equal(result.groups, loaded.groups)
    np.testing.assert_array_equal(result.lengths, loaded.lengths)
    np.testing.assert_array_equal(result.codes(), loaded.codes())
    with pytest.raises(ValueError, match="layout"):
        HuffmanTables.load(file, layers=5, channels=3)


def test_distinct_kv_distributions_and_unseen_bytes():
    pages = np.zeros((1, 2, 1, 512, 1), dtype=np.uint8)
    pages[:, 1] = 255
    table = calibrate(pages, groups_per_kind=1)
    k, v = table.groups[:, 0, 0]
    assert table.lengths[k, 0] < table.lengths[k, 255]
    assert table.lengths[v, 255] < table.lengths[v, 0]
    # Decode a stream that includes all bytes absent from the calibration data.
    payload = bytes(range(256)) + bytes(reversed(range(256)))
    for codes, widths in zip(table.codes(), table.lengths, strict=True):
        words = [
            format(int(code), f"0{width}b")
            for code, width in zip(codes, widths, strict=True)
        ]
        lookup = {word: i for i, word in enumerate(words)}
        encoded = "".join(words[b] for b in payload)
        recovered = bytearray()
        prefix = ""
        for bit in encoded:
            prefix += bit
            if prefix in lookup:
                recovered.append(lookup[prefix])
                prefix = ""
        assert not prefix and recovered == payload


def test_length_limit_under_extreme_skew():
    counts = np.zeros((2, 1, 1, 256), dtype=np.int64)
    counts[..., :34] = 1 << np.arange(34, dtype=np.int64)
    n = int(counts[0].sum())
    builder = KVCalibrator(layers=1, channels=1, groups_per_kind=1, target_pages=1)
    result = builder.observe(counts, pages=n, tokens_per_page=1)
    assert result is not None
    assert result.lengths.max() == MAX_BITS
    assert result.lengths.min() < 8
    assert np.all(result.codes() < (1 << result.lengths.astype(np.int32)))


def test_uniform_distribution():
    counts = np.ones((2, 1, 1, 256), dtype=np.uint32)
    result = KVCalibrator(
        layers=1, channels=1, groups_per_kind=1, target_pages=1
    ).observe(counts, pages=1, tokens_per_page=256)
    assert result is not None
    assert np.all(result.lengths == 8)
    np.testing.assert_array_equal(result.codes()[0], np.arange(256))


def test_invalid_batch_does_not_advance_calibration():
    counts = np.ones((2, 1, 1, 256), dtype=np.int64)
    builder = KVCalibrator(layers=1, channels=1, groups_per_kind=1, target_pages=2)
    assert builder.observe(counts, pages=1, tokens_per_page=256) is None
    with pytest.raises(ValueError, match="geometry"):
        builder.observe(counts, pages=2, tokens_per_page=128)
    with pytest.raises(ValueError, match="counts"):
        builder.observe(2 * counts, pages=1, tokens_per_page=256)
    with pytest.raises(OverflowError):
        builder.observe(counts, pages=2**62, tokens_per_page=256)
    assert builder.pages_seen == 1
    assert builder.observe(counts, pages=1, tokens_per_page=256) is not None


@pytest.mark.parametrize("width", [0, 7, 9, MAX_BITS + 1])
def test_reject_corrupt_tables(tmp_path: Path, width: int):
    groups = np.array([[[0]], [[1]]], dtype=np.uint8)
    path = tmp_path / "bad.npz"
    np.savez(
        path, version=1, groups=groups, lengths=np.full((2, 256), width, dtype=np.uint8)
    )
    with pytest.raises(ValueError, match="code"):
        HuffmanTables.load(path, layers=1, channels=1)
