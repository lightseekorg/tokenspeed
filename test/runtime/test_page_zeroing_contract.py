"""Contract for physical cache-page sanitization.

``ModelExecutor.zero_cache_pages`` runs the scheduler's page-reuse list through
the target pool and any stateful draft pool. Pools that alias recurrent state
and KV bytes need it to keep state clean; MHA pools need it so a reused page's
tail past its new owner's length holds no NaN from the previous owner. Pools
without a sanitizer ignore the page list instead of crashing at startup.

On a device the zeroing runs on the executor's execution stream, behind the
work in flight on both of its streams, and the default stream does not wait
for it.
"""

from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups  # noqa: E402

from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.execution.model_executor import ModelExecutor  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.arena import (  # noqa: E402
    CacheArena,
)
from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_mha import (  # noqa: E402
    HybridMHATokenToKVPool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (  # noqa: E402
    CacheFieldSpec,
    pack,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)

register_cuda_ci(est_time=15, suite="runtime-1gpu")

# Scheduler blocks 0..6 of each group; block 0 is the reserved null block.
_BLOCKS = 7


def _arena(device: str) -> CacheArena:
    """A two-layer arena: a recurrent-state layer and an attention layer, each
    in its own unsharded group of ``_BLOCKS`` blocks. Unsharded, a scheduler
    block's id is its local page's."""
    history = CacheGroupSpec("history", "full_history", 4, 1, replayable=False)
    state = CacheGroupSpec("state", "state", None, None, replayable=False)
    layout = pack(
        (
            (
                history,
                tuple(
                    CacheFieldSpec(
                        f"layer.1.{name}", f"layer.1.{name}", (4, 1, 8), "bfloat16"
                    )
                    for name in ("k", "v")
                ),
            ),
            (
                state,
                (
                    CacheFieldSpec("layer.0.conv", "layer.0.conv", (16,), "bfloat16"),
                    CacheFieldSpec("layer.0.ssm", "layer.0.ssm", (48,), "bfloat16"),
                ),
            ),
        ),
        prefix_granularity=4,
        cache_blocks_per_lcm_block={"history": 1, "state": 1},
        max_padding_fraction=1.0,
    )
    return CacheArena(
        layout.bind(_BLOCKS - 1), device, cache_group_specs=(history, state)
    )


def _state_pool(device: str) -> HybridMHATokenToKVPool:
    """A pool whose recurrent state shares the buffer with its KV: it zeroes
    the pages it is granted."""
    return HybridMHATokenToKVPool(
        arena=_arena(device),
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        layer_num=2,
        rank=0,
        layer_types=("linear_attention", "full_attention"),
    )


def _executor(pool, draft_pool=None, *, arena: CacheArena | None = None):
    """A ``ModelExecutor`` with the stream pair and the cache wiring that its
    constructor gives it, and nothing else: the zeroing reads no model, and a
    whole executor needs model weights.

    Args:
        pool: The target pool.
        draft_pool: The draft pool, if any.
        arena: The arena whose contract translates scheduler blocks, for a
            ``pool`` that is a stand-in without one.
    """
    arena = pool.arena if arena is None else arena
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = arena.buffer.device.type
    executor.device_module = torch.get_device_module(executor.device)
    if executor.device == "cuda":
        executor.default_stream = torch.cuda.default_stream()
        executor.execution_stream = torch.cuda.Stream()
    else:
        executor.default_stream = torch.cpu.Stream()
        executor.execution_stream = torch.cpu.Stream()
    executor.token_to_kv_pool = pool
    executor.draft_token_to_kv_pool = draft_pool
    executor._cache_runtime_contract = arena.runtime_contract
    executor._cache_kvp_rank = 0
    return executor


class _PlainPool(CachePool):
    """A pool with no page sanitizer; its buffers are not exercised."""

    layer_num = 0

    def get_key_buffer(self, layer_id):
        raise AssertionError("not exercised")

    def get_value_buffer(self, layer_id):
        raise AssertionError("not exercised")

    def get_kv_buffer(self, layer_id):
        raise AssertionError("not exercised")

    def set_kv_buffer(self, layer, loc, cache_k, cache_v):
        raise AssertionError("not exercised")


def _as_lists(pages):
    """Translated pages arrive as per-group arrays; compare them as lists."""
    return {group: list(map(int, ids)) for group, ids in pages.items()}


class TestZeroCachePagesContractTest:
    """Which pools get which pages. Zeroing needs a GPU, so where a test is
    about the pages a pool is handed, the pool is a stand-in that records
    them. Group-keyed requests are translated from scheduler block ids with
    the contract of a real arena first."""

    @staticmethod
    def _call(pool, page_ids, draft_pool=None):
        return _executor(pool, draft_pool, arena=_arena("cpu")).zero_cache_pages(
            page_ids
        )

    @pytest.mark.parametrize("pages", [[], {}])
    def test_empty_page_list_is_a_noop(self, pages):
        pool = _state_pool("cpu")
        pool.arena.buffer.fill_(7)
        assert _executor(pool).zero_cache_pages(pages) is None
        assert bool((pool.arena.buffer == 7).all())

    def test_pool_without_sanitizer_ignores_page_reuse_list(self):
        # A pool that does not ask for zeroing and has no sanitizer skips the
        # list instead of raising.
        pool = _PlainPool(_arena("cpu"), torch.bfloat16, rank=0)
        pool.arena.buffer.fill_(7)
        executor = _executor(pool)
        assert not pool.requires_page_zeroing
        assert executor.zero_cache_pages({"history": [1, 2, 3]}) is None
        assert executor.zero_cache_pages([1, 2, 3]) is None
        assert bool((pool.arena.buffer == 7).all())

    def test_missing_flag_defaults_to_skip(self):
        pool = types.SimpleNamespace()  # attribute absent entirely
        assert (self._call(pool, [1, 2, 3])) is None

    def test_state_aliasing_pool_without_impl_fails_loudly(self):
        # Declares it needs zeroing but forgot to implement it -> tripwire.
        class _Forgetful(_PlainPool):
            requires_page_zeroing = True

        pool = _Forgetful(_arena("cpu"), torch.bfloat16, rank=0)
        with pytest.raises((RuntimeError)):
            _executor(pool).zero_cache_pages([1, 2, 3])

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
        pages = {"history": [4, 5], "state": [6]}
        assert (self._call(pool, pages)) is None
        assert (seen) == ([pages])

    def test_group_aware_pool_never_sees_the_null_block(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: seen.append(_as_lists(pages)),
        )
        assert (self._call(pool, {"history": [0, 4], "state": [0]})) is None
        assert (seen) == ([{"history": [4], "state": []}])

    def test_group_aware_pool_rejects_out_of_range_virtual_blocks(self):
        pool = _state_pool("cpu")
        pool.arena.buffer.fill_(7)
        with pytest.raises((IndexError)):
            _executor(pool).zero_cache_pages({"history": [_BLOCKS]})
        assert bool((pool.arena.buffer == 7).all())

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
        # The draft's arena holds the state group only.
        draft = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=types.SimpleNamespace(
                cache_group_specs=tuple(
                    spec
                    for spec in _arena("cpu").cache_group_specs
                    if spec.group_id == "state"
                ),
            ),
            zero_new_blocks=lambda pages: draft_seen.append(_as_lists(pages)),
        )
        pages = {"history": [4], "state": [6]}

        assert (self._call(target, pages, draft)) is None
        assert (target_seen) == ([pages])
        assert (draft_seen) == ([{"state": [6]}])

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
        pages = {"history": [4], "state": [6]}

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
        pages = {"history": [4], "state": [6]}

        assert (self._call(target, pages, draft)) is None
        assert (target_seen) == ([[4, 6]])
        assert (draft_seen) == ([{"history": [4]}])


def _queue_long_work(stream: torch.cuda.Stream) -> torch.cuda.Event:
    """Queue GPU work on ``stream`` that outlasts by far the host's next few
    calls (hundreds of passes over 256 MB), without waiting for it.

    Returns:
        An event recorded on ``stream`` behind that work.
    """
    with torch.cuda.stream(stream):
        work = torch.zeros(1 << 26, device="cuda")
        for _ in range(400):
            work.sin_()
        finished = torch.cuda.Event()
        finished.record()
    return finished


def _expected_bytes(arena: CacheArena, zeroed: dict[str, list[int]]) -> torch.Tensor:
    """The arena's bytes when all are 7 but the ``zeroed`` blocks."""
    expected = torch.full_like(arena.buffer, 7, device="cpu")
    for group_id, blocks in zeroed.items():
        for offset, size in arena.block_byte_segments(group_id, blocks):
            expected[offset : offset + size] = 0
    return expected


def _fill_block(arena: CacheArena, group_id: str, block: int, value: int) -> None:
    """Write ``value`` over a block's bytes on the current stream."""
    for offset, size in arena.block_byte_segments(group_id, [block]):
        arena.buffer[offset : offset + size].fill_(value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
class TestZeroCachePagesOnDeviceTest:
    """The zeroing of a real pool through the executor's two streams. The
    forward thread calls ``zero_cache_pages`` with the default stream
    current, as these tests do."""

    @staticmethod
    def _warmed_up():
        """An executor over a pool filled with 7s, its zeroing kernel
        compiled, with nothing in flight. Block 1 of the history group is
        zeroed by the warm-up."""
        pool = _state_pool("cuda")
        executor = _executor(pool)
        pool.arena.buffer.fill_(7)
        executor.zero_cache_pages({"history": [1]}).synchronize()
        torch.cuda.synchronize()
        return executor, pool.arena

    def test_zeroes_the_granted_blocks_and_never_the_null_block(self):
        pool = _state_pool("cuda")
        arena = pool.arena
        executor = _executor(pool)
        arena.buffer.fill_(7)

        done = executor.zero_cache_pages({"history": [0, 4], "state": [0, 2, 5]})

        # The returned event covers the zeroing.
        done.synchronize()
        torch.testing.assert_close(
            arena.buffer.cpu(),
            _expected_bytes(arena, {"history": [4], "state": [2, 5]}),
            rtol=0,
            atol=0,
        )

    def test_zeroing_follows_the_forward_in_flight_and_the_default_stream_runs_on(
        self,
    ):
        executor, arena = self._warmed_up()
        # A forward in flight on the execution stream: the block's previous
        # owner writes it at the end of a long forward.
        forward_done = _queue_long_work(executor.execution_stream)
        with torch.cuda.stream(executor.execution_stream):
            _fill_block(arena, "history", 3, 9)

        done = executor.zero_cache_pages({"history": [3]})

        assert torch.cuda.current_stream() == executor.default_stream
        # Work queued on the default stream after the call finishes while the
        # forward still runs: the default stream waits for neither the
        # forward nor the zeroing behind it.
        after_call = torch.cuda.Event()
        after_call.record(executor.default_stream)
        after_call.synchronize()
        assert not forward_done.query()
        assert not done.query()
        # The zeroing ran after the forward's write, and the returned event
        # covers it.
        done.synchronize()
        assert forward_done.query()
        torch.testing.assert_close(
            arena.buffer.cpu(),
            _expected_bytes(arena, {"history": [1, 3]}),
            rtol=0,
            atol=0,
        )

    def test_zeroing_follows_the_work_in_flight_on_the_default_stream(self):
        executor, arena = self._warmed_up()
        # The plan's earlier work on the default stream (a store's fence, a
        # block copy) still touches the block when the zeroing is requested.
        _queue_long_work(executor.default_stream)
        _fill_block(arena, "history", 3, 9)

        done = executor.zero_cache_pages({"history": [3]})

        done.synchronize()
        torch.testing.assert_close(
            arena.buffer.cpu(),
            _expected_bytes(arena, {"history": [1, 3]}),
            rtol=0,
            atol=0,
        )

    @pytest.mark.parametrize("pages", [[], {}])
    def test_an_empty_page_list_makes_neither_stream_wait(self, pages):
        executor, arena = self._warmed_up()
        default_done = _queue_long_work(executor.default_stream)

        assert executor.zero_cache_pages(pages) is None

        # Work queued on the execution stream after the call finishes while
        # the default stream is still busy.
        after_call = torch.cuda.Event()
        after_call.record(executor.execution_stream)
        after_call.synchronize()
        assert not default_done.query()
        default_done.synchronize()
        execution_done = _queue_long_work(executor.execution_stream)
        assert executor.zero_cache_pages(pages) is None
        after_call = torch.cuda.Event()
        after_call.record(executor.default_stream)
        after_call.synchronize()
        assert not execution_done.query()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            arena.buffer.cpu(),
            _expected_bytes(arena, {"history": [1]}),
            rtol=0,
            atol=0,
        )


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
