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

"""Contract for physical cache-page sanitization.

``ModelExecutor.zero_cache_pages`` runs the scheduler's page-reuse list through
the target pool and any stateful draft pool. Pools that alias recurrent state
and KV bytes need it to keep state clean; MHA pools need it so a reused page's
tail past its new owner's length holds no NaN from the previous owner. Pools
without a sanitizer ignore the page list instead of crashing at startup.
"""

from __future__ import annotations

import os
import sys
import types
from contextlib import contextmanager

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups  # noqa: E402

from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)

register_cuda_ci(est_time=15, suite="runtime-1gpu")


class _Stream:
    """Records the streams it was asked to wait on, in call order."""

    def __init__(self, trace, *, idle):
        self._trace = trace
        self._idle = idle

    def query(self):
        return self._idle

    def wait_stream(self, stream):
        self._trace.append(("wait", self, stream))


def _as_lists(pages):
    """Translated pages arrive as per-group arrays; compare them as lists."""
    return {group: list(map(int, ids)) for group, ids in pages.items()}


class TestZeroCachePagesContractTest:
    # Group-keyed requests are translated from scheduler (virtual) IDs before
    # any pool sees them; every group here is replicated, so the translation
    # only drops the reserved null block 0.
    _GROUPS = ("full", "state", "history", "target_only")

    @classmethod
    def _fake(cls, pool, draft_pool, trace, *, default_idle=True):
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        @contextmanager
        def on_stream(stream):
            trace.append(("on", stream))
            yield

        fake = ModelExecutor.__new__(ModelExecutor)
        fake.token_to_kv_pool = pool
        fake.draft_token_to_kv_pool = draft_pool
        fake.device = "cpu"
        fake.device_module = types.SimpleNamespace(stream=on_stream)
        fake.default_stream = _Stream(trace, idle=default_idle)
        fake.execution_stream = _Stream(trace, idle=False)
        fake._cache_runtime_contract = types.SimpleNamespace(
            group_specs=tuple(
                types.SimpleNamespace(group_id=group_id, shard_count=1)
                for group_id in cls._GROUPS
            ),
            virtual_block_counts={group_id: 64 for group_id in cls._GROUPS},
        )
        fake._cache_kvp_rank = 0
        return fake

    @classmethod
    def _call(cls, pool, page_ids, draft_pool=None):
        fake = cls._fake(pool, draft_pool, trace=[])
        return fake.zero_cache_pages(page_ids, stream=fake.default_stream)

    def test_empty_page_list_is_a_noop(self):
        trace = []
        fake = self._fake(types.SimpleNamespace(), None, trace)
        assert (fake.zero_cache_pages([], stream=fake.default_stream)) is None
        assert (trace) == ([]), "an empty list places no fence either"

    @pytest.mark.parametrize("default_idle", [True, False])
    @pytest.mark.parametrize("on_default", [True, False])
    def test_zeroing_orders_itself_behind_both_streams(self, on_default, default_idle):
        # The pages' previous owner may still be writing them from a forward
        # in flight on the execution stream, and a store pending on the
        # default stream may still be reading them. The function places the
        # wait for the other stream itself, before the pool touches a byte; an
        # idle default stream leaves nothing to wait for.
        trace = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_pages=lambda page_ids: trace.append(("zero", list(page_ids))),
        )
        fake = self._fake(pool, None, trace, default_idle=default_idle)
        default, execution = fake.default_stream, fake.execution_stream
        stream = default if on_default else execution
        assert (fake.zero_cache_pages([4, 5], stream=stream)) is None
        if on_default:
            waits = [("wait", default, execution)]
        else:
            waits = [] if default_idle else [("wait", execution, default)]
        assert (trace) == ([*waits, ("on", stream), ("zero", [4, 5])])

    def test_ascend_waits_even_when_the_default_stream_looks_idle(self):
        # Its query may miss a stream that holds only an event wait.
        trace = []
        fake = self._fake(types.SimpleNamespace(), None, trace, default_idle=True)
        fake.device = "npu"
        default, execution = fake.default_stream, fake.execution_stream
        fake.zero_cache_pages([4], stream=execution)
        assert trace == [("wait", execution, default), ("on", execution)]

    def test_another_stream_is_rejected(self):
        trace = []
        fake = self._fake(types.SimpleNamespace(), None, trace)
        with pytest.raises(ValueError, match="default or the execution stream"):
            fake.zero_cache_pages([4], stream=_Stream(trace, idle=True))
        assert trace == []

    def test_pure_attention_pool_ignores_page_reuse_list(self):
        # No zero_pages and not flagged as state-aliasing -> skip, no raise.
        pool = types.SimpleNamespace(requires_page_zeroing=False)
        assert (self._call(pool, [1, 2, 3])) is None

    def test_missing_flag_defaults_to_skip(self):
        pool = types.SimpleNamespace()  # attribute absent entirely
        assert (self._call(pool, [1, 2, 3])) is None

    def test_state_aliasing_pool_without_impl_fails_loudly(self):
        # Declares it needs zeroing but forgot to implement it -> tripwire.
        pool = types.SimpleNamespace(requires_page_zeroing=True)
        with pytest.raises((RuntimeError)):
            self._call(pool, [1, 2, 3])

    def test_pool_with_impl_is_invoked(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_pages=lambda page_ids: seen.append(list(page_ids)),
        )
        # device="cpu" -> returns None after invoking zero_pages.
        assert (self._call(pool, [4, 5])) is None
        assert (seen) == ([[4, 5]])

    def test_group_aware_pool_is_invoked(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: seen.append(_as_lists(pages)),
        )
        pages = {"full": [4, 5], "state": [9]}
        assert (self._call(pool, pages)) is None
        assert (seen) == ([pages])

    def test_group_aware_pool_never_sees_the_null_block(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: seen.append(_as_lists(pages)),
        )
        assert (self._call(pool, {"full": [0, 4], "state": [0]})) is None
        assert (seen) == ([{"full": [4], "state": []}])

    def test_group_aware_pool_rejects_out_of_range_virtual_blocks(self):
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: None,
        )
        with pytest.raises((IndexError)):
            self._call(pool, {"full": [64]})

    def test_stateful_draft_pool_zeros_its_group_subset(self):
        target_seen = []
        draft_seen = []
        # The draft has its own arena, so the target's zeroing does not
        # reach its pages.
        target = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=types.SimpleNamespace(),
            zero_new_blocks=lambda pages: target_seen.append(_as_lists(pages)),
        )
        draft = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=types.SimpleNamespace(
                cache_group_specs=(
                    types.SimpleNamespace(group_id="history"),
                    types.SimpleNamespace(group_id="state"),
                ),
            ),
            zero_new_blocks=lambda pages: draft_seen.append(_as_lists(pages)),
        )
        pages = {"history": [4], "state": [9], "target_only": [12]}

        assert (self._call(target, pages, draft)) is None
        assert (target_seen) == ([pages])
        assert (draft_seen) == ([{"history": [4], "state": [9]}])

    def test_draft_view_over_target_arena_is_cleared_once(self):
        """A draft view over the target's arena is cleared only once.

        The target's zero_new_blocks clears every field of the pages in the
        shared arena; zeroing the draft again would repeat the upload and the
        launch.
        """
        arena = object()
        target_seen = []
        draft_seen = []
        target = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=arena,
            zero_new_blocks=lambda pages: target_seen.append(_as_lists(pages)),
        )
        draft = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=arena,
            zero_new_blocks=lambda pages: draft_seen.append(_as_lists(pages)),
        )
        pages = {"history": [4], "state": [9]}

        assert (self._call(target, pages, draft)) is None
        assert (target_seen) == ([pages])
        assert (draft_seen) == ([])

    def test_draft_on_shared_arena_is_zeroed_when_target_used_zero_pages(self):
        """The skip relies on the target's zero_new_blocks, not arena sharing.

        A target that zeroes through zero_pages does not clear the arena's
        other fields, so a draft view over the same arena still zeroes its
        groups.
        """
        arena = types.SimpleNamespace(
            cache_group_specs=(types.SimpleNamespace(group_id="history"),),
        )
        target_seen = []
        draft_seen = []
        target = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=arena,
            zero_pages=lambda page_ids: target_seen.append(list(page_ids)),
        )
        draft = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=arena,
            zero_new_blocks=lambda pages: draft_seen.append(_as_lists(pages)),
        )
        pages = {"history": [4], "state": [9]}

        assert (self._call(target, pages, draft)) is None
        assert (target_seen) == ([[4, 9]])
        assert (draft_seen) == ([{"history": [4]}])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="zero_blocks is a GPU kernel")
def test_mha_pool_zeroes_reused_pages_in_every_field():
    """Reused MHA pages come back zeroed in K and V.

    A page freed with NaN in it (its owner failed the NaN guard) is zeroed
    when the scheduler grants it again, so attention's P = 0 x V past the new
    owner's length stays 0. Other pages keep their bytes.
    """
    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=16,
        entry_stride_tokens=1,
        replayable=False,
    )
    pool = make_mha_pool_for_groups((group,), device="cuda")
    assert pool.requires_page_zeroing
    key, value = pool.get_key_buffer(0), pool.get_value_buffer(0)
    pages = key.shape[0] // 16
    for buffer in (key, value):
        buffer.view(pages, 16, -1).fill_(float("nan"))

    pool.zero_new_blocks({"full_attention": np.array([2, 5], dtype=np.int64)})

    for buffer in (key, value):
        view = buffer.view(pages, 16, -1)
        assert torch.equal(view[[2, 5]], torch.zeros_like(view[[2, 5]]))
        assert torch.isnan(view[[0, 1, 3, 4]]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="orders real GPU streams")
def test_zeroing_waits_for_a_store_the_default_stream_only_fences():
    """An event wait alone makes the default stream busy, and zeroing sees it.

    A store reads the pages on its own stream, and the default stream holds
    nothing but a wait for that store's event. Zeroing on the execution stream
    has to run after the store.
    """
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=16,
        entry_stride_tokens=1,
        replayable=False,
    )
    pool = make_mha_pool_for_groups((group,), device="cuda")
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cuda"
    executor.device_module = torch.cuda
    executor.default_stream = torch.cuda.default_stream()
    executor.execution_stream = torch.cuda.Stream()
    executor.token_to_kv_pool = pool
    executor.draft_token_to_kv_pool = None
    executor._cache_runtime_contract = types.SimpleNamespace(
        group_specs=(types.SimpleNamespace(group_id="full_attention", shard_count=1),),
        virtual_block_counts={"full_attention": 32},
    )
    executor._cache_kvp_rank = 0
    pages = {"full_attention": [2, 5]}
    # Compile the zeroing kernel now, so that the launch below is quick, and
    # let it finish before the fill below writes the same pages.
    executor.zero_cache_pages(pages, stream=executor.execution_stream)
    torch.cuda.synchronize()

    key = pool.get_key_buffer(0)
    key.fill_(7)
    stored = torch.zeros_like(key)
    busy = torch.full((4096, 4096), 1e-4, device="cuda")
    product = torch.empty_like(busy)
    torch.cuda.synchronize()
    assert executor.default_stream.query()

    store_stream = torch.cuda.Stream()
    with torch.cuda.stream(store_stream):
        for _ in range(200):
            torch.mm(busy, busy, out=product)
        stored.copy_(key)
    store_done = store_stream.record_event()
    executor.default_stream.wait_event(store_done)
    default_idle = executor.default_stream.query()
    executor.zero_cache_pages(pages, stream=executor.execution_stream)
    assert not store_done.query(), "the store ended too early to test the order"
    assert not default_idle

    torch.cuda.synchronize()
    assert torch.equal(stored, torch.full_like(stored, 7))
    view = key.view(key.shape[0] // 16, 16, -1)
    assert torch.equal(view[[2, 5]], torch.zeros_like(view[[2, 5]]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
