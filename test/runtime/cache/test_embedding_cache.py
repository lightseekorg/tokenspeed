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

"""Tensor and Host page lifetime under ordered encoder cache plans."""

import sys
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.cache.embedding_cache import (
    EmbeddingStorage,
    encoder_host_cache_enabled,
)
from tokenspeed.runtime.cache.l2 import embedding
from tokenspeed.runtime.cache.l2.embedding import PAGE_BYTES
from tokenspeed.runtime.utils.env import envs

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.version.cuda is None,
                reason="needs NVIDIA CUDA",
            ),
        ),
    ]
)
def device(request):
    return request.param


def test_capacity_is_whole_pages():
    cpu = torch.device("cpu")
    assert EmbeddingStorage(128, 0, cpu).host is None
    assert EmbeddingStorage(0, 8 << 20, cpu).host is None
    for mib, pages in [(1, 1), (2, 1), (3, 1), (4, 2)]:
        storage = EmbeddingStorage(128, mib << 20, cpu)
        assert storage.host.page_count == pages
        assert storage.host.buffer.nbytes == pages * PAGE_BYTES


@pytest.mark.parametrize("device_mb, host_mb", [(8, 2), (8, 0), (0, 2)])
@pytest.mark.parametrize("mode", ["encode", "prefill", "null"])
def test_encoder_host_cache_enabled_matches_the_encode_ranks_storage(
    monkeypatch, device_mb, host_mb, mode
):
    # The launcher reads it to choose how ROCm pins Host memory, before any
    # encode rank builds its storage from the same budgets.
    monkeypatch.setenv(envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB.name, str(device_mb))
    monkeypatch.setenv(
        envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB.name, str(host_mb)
    )
    storage = EmbeddingStorage(device_mb << 20, host_mb << 20, torch.device("cpu"))
    assert encoder_host_cache_enabled(mode) == (
        mode == "encode" and storage.host is not None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned memory")
def test_pinned_l2_fits_its_budget_after_allocator_rounding():
    from tokenspeed.runtime.cache.transfer.lanes import pinned_host_bytes

    budget = 3 * PAGE_BYTES
    buffer = embedding._allocate_pinned(budget)
    assert buffer.is_pinned()
    assert buffer.nbytes > 0 and buffer.nbytes % PAGE_BYTES == 0
    assert pinned_host_bytes(buffer.nbytes) <= budget
    assert pinned_host_bytes(buffer.nbytes + PAGE_BYTES) > budget


def test_minimum_host_cache_can_evict_and_reload_the_same_hit(device):
    value = torch.arange(16, dtype=torch.float32, device=device)
    other = value + 1
    storage = EmbeddingStorage(value.nbytes, 1 << 20, torch.device(device))
    storage.stage(1, (value, None))
    storage.apply([], [], (1, 7), [], [])
    storage.stage(2, (other, None))
    if device == "cuda":
        torch.cuda.synchronize()  # The send-slot event fences the outputs in serving.
    storage.apply([], [], (2, 8), [(7, [0])], [])
    # Both hits need to survive even though only one fits in L1.
    hits = storage.apply([(7, [0])], [(3, 7), (4, 8)], None, [(7, [0])], [])
    assert torch.equal(hits[0][1][0], value)
    assert torch.equal(hits[1][1][0], other)
    [(_, (restored, _))] = storage.apply([(7, [0])], [(5, 7)], None, [(8, [0])], [])
    assert torch.equal(restored, value)


@pytest.mark.parametrize("deepstack", [False, True])
def test_one_cached_item_does_not_retain_the_packed_tower_output(device, deepstack):
    packed = torch.arange(64, dtype=torch.float32, device=device).reshape(8, 8)
    row = packed[3:4]
    # Even a column slice is contiguous for a single token.
    main, deep = (row[:, :2], row[:, 2:]) if deepstack else (row, None)
    storage = EmbeddingStorage(row.nbytes, 0, torch.device(device))
    storage.stage(1, (main, deep))
    storage.apply([], [], (1, 42), [], [])
    [(_, cached)] = storage.apply([], [(2, 42)], None, [], [])
    for actual, expected in zip(cached, (main, deep), strict=True):
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual, expected)
            assert actual.untyped_storage().nbytes() == expected.nbytes


def test_admitted_tensors_survive_a_same_key_replacement():
    storage = EmbeddingStorage(32, 0, torch.device("cpu"))
    first = torch.arange(8, dtype=torch.int32)
    second = first + 10
    storage.stage(1, (first, None))
    storage.apply([], [], (1, 0), [], [])
    [(_, (previous, _))] = storage.apply([], [(22, 0)], None, [], [])
    storage.stage(2, (second, None))
    storage.apply([], [], (2, 0), [], [])
    [(_, (current, _))] = storage.apply([], [(23, 0)], None, [], [])
    assert torch.equal(previous, first)
    assert torch.equal(current, second)


def test_load_before_reusing_pages_with_deepstack(device, monkeypatch):
    # Force separate registrations for adjacent pages without allocating GiBs.
    monkeypatch.setattr(embedding, "_REGISTER_CHUNK_BYTES", PAGE_BYTES)
    storage = EmbeddingStorage(3 * PAGE_BYTES, 3 * PAGE_BYTES, torch.device(device))
    rows = PAGE_BYTES // 4 + 8
    first = (
        torch.arange(rows, device=device, dtype=torch.float32).reshape(-1, 4),
        torch.full((rows, 3), -2, device=device, dtype=torch.float16),
    )
    second = (torch.full((rows, 2), 9, device=device, dtype=torch.float32), None)
    storage.stage(1, first)
    storage.stage(2, second)
    storage.apply([], [], (1, 1), [], [])
    if device == "cuda":
        assert storage.host.buffer.is_pinned()
        torch.cuda.synchronize()
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
    try:
        storage.apply([], [], (2, 2), [(1, [2, 0, 1])], [])
        restored = storage.apply(
            [(1, [2, 0, 1])], [(3, 1), (4, 1)], None, [(2, [1, 2, 0])], []
        )
        again = storage.apply([(2, [1, 2, 0])], [(5, 2)], None, [(1, [2, 1, 0])], [])
    finally:
        if device == "cuda":
            torch.cuda.set_sync_debug_mode(previous)
    for _, (main, deep) in restored:
        assert torch.equal(main, first[0])
        assert torch.equal(deep, first[1])
    assert torch.equal(again[0][1][0], second[0])
    assert again[0][1][1] is None


def test_storage_fence_covers_split_main_and_deepstack(device):
    storage = EmbeddingStorage(2 * PAGE_BYTES, 4 * PAGE_BYTES, torch.device(device))
    rows = PAGE_BYTES // 16 + 1
    main = torch.ones((rows, 2), dtype=torch.float32, device=device)
    deep = torch.full_like(main, -3)
    storage.stage(1, (main, deep))
    storage.apply([], [], (1, 5), [], [])
    if device == "cuda":
        torch.cuda.synchronize()
    storage.host.buffer.fill_(0xAB)
    storage.publish(5, [3, 0])
    event = storage.host.record_event()
    if event is not None:
        event.synchronize()
    # The last 16 bytes of the embedding occupy the start of page 0.
    # No CPU write or DMA should touch the unused part of the page.
    assert torch.all(storage.host.buffer[16:PAGE_BYTES] == 0xAB)
    storage.host.restore(6, rows, (2, 2), main.dtype)
    recovered = storage.host.load(6, [3, 0])
    assert torch.equal(recovered[0], main)
    assert torch.equal(recovered[1], deep)
    storage.host.synchronize()
