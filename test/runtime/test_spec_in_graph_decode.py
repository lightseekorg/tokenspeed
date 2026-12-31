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

"""Speculative in-graph decode metadata refresh, target+draft slot tables,
block-decode paged leaves, drafter opt-ins, and DecodeGraphOverlap composition."""

from __future__ import annotations

import os
import sys
from types import MappingProxyType

import numpy as np
import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups  # noqa: E402
from test.runtime.drafter_prefill_graph_test_utils import (  # noqa: E402
    ToySplitDraftModel,
    bind_greedy_backend,
    make_eagle,
)
from test.runtime.test_draft_overlap_runner import (  # noqa: E402
    ENV as DRAFT_OVERLAP_ENV,
)
from test.runtime.test_draft_overlap_runner import (  # noqa: E402
    _config as _runner_config,
)
from test.runtime.test_mla_dsa_in_graph_decode import (  # noqa: E402
    _attn_config,
    _dynamic_steps,
    _mla_spec,
    _MLAPool,
    _single_group_specs,
)
from test.runtime.test_router_slot_tables import (  # noqa: E402
    FULL,
    SWA,
    _contract_for,
    _make_router,
    _SlotForwardOp,
    _StubLeaf,
    _StubPool,
    _two_group_specs,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.execution.cache_loc_kernel import (  # noqa: E402
    fused_decode_input_prep_padded,
    fused_decode_input_prep_padded_kernel,
    gather_decode_input_ids,
    gather_decode_input_ids_kernel,
)
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.drafter.base import BaseDrafter  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash import DFlash  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash2_domino import (  # noqa: E402
    DFlash2Domino,
)
from tokenspeed.runtime.execution.drafter.eagle import Eagle  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner  # noqa: E402
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.model_executor import (  # noqa: E402
    ModelExecutor,
    _cache_pool_group_ids,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (  # noqa: E402
    CacheBatchMetadata,
)
from tokenspeed.runtime.layers.attention.backends.paged.flashmla import (  # noqa: E402
    FlashMLABackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.mha import (  # noqa: E402
    MHAAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import (  # noqa: E402
    CacheGroupRouter,
)
from tokenspeed.runtime.layers.attention.backends.paged.trtllm import (  # noqa: E402
    TRTLLMMHAAttnBackend,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.mha import (  # noqa: E402
    MHATokenToKVPool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)
from tokenspeed.runtime.layers.moe import utils as moe_utils  # noqa: E402

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    exclusive_gpu="verifies speculative target+draft in-graph decode refresh and overlap composition",
)

_KERNEL_TEST_DIR = os.path.join(os.path.dirname(_TEST_DIR), "tokenspeed-kernel", "test")
if _KERNEL_TEST_DIR not in sys.path:
    sys.path.insert(0, _KERNEL_TEST_DIR)

DRAFT_ONLY = "draft_full"


def _mha_spec(backend_name: str) -> MHAConfig:
    return MHAConfig(
        backend_name=backend_name,
        num_attention_heads=16,
        num_kv_heads=4,
        head_dim=128,
        attn_tp_size=1,
    )


def _mha_attn_config(
    backend_name: str,
    *,
    device: str = "cuda",
    context_len: int = 2048,
    max_bs: int = 16,
    spec_num_tokens: int = 4,
    is_draft: bool = False,
    draft_block_decode: bool = False,
    draft_block_causal: bool = False,
    kernel_page_size: int = 16,
) -> AttnConfig:
    return AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kernel_page_size=kernel_page_size,
        context_len=context_len,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        kv_cache_quant_method="none",
        speculative_num_draft_tokens=spec_num_tokens,
        is_draft=is_draft,
        draft_block_decode=draft_block_decode,
        draft_block_causal=draft_block_causal,
        kvp_size=1,
        kvp_rank=0,
        kvp_group=(0,),
        components=(_mha_spec(backend_name),),
    )


def _make_mha_router(
    leaf_cls,
    *,
    backend_name: str,
    max_bs: int = 16,
    num_slots: int = 32,
    spec_num_tokens: int = 4,
    is_draft: bool = False,
    draft_block_decode: bool = False,
    draft_block_causal: bool = False,
    block_granularity: int = 16,
    kernel_page_size: int = 16,
    device: str = "cuda",
):
    specs = _single_group_specs(block_granularity=block_granularity)
    pool = _MLAPool(specs, {FULL: 1})
    cfg = _mha_attn_config(
        backend_name,
        device=device,
        max_bs=max_bs,
        spec_num_tokens=spec_num_tokens,
        is_draft=is_draft,
        draft_block_decode=draft_block_decode,
        draft_block_causal=draft_block_causal,
        kernel_page_size=kernel_page_size,
    )
    router = CacheGroupRouter(
        lambda gid, gran: leaf_cls(
            cfg, cfg.components[0], kernel_page_size=kernel_page_size
        ),
        is_draft=is_draft,
        spec_num_tokens=spec_num_tokens,
        device=device,
        consumed_group_ids=(FULL,),
    )
    router.set_cache_pool(pool)
    router.init_cuda_graph_state(
        max_bs,
        incremental_slot_count=num_slots,
        max_tokens_per_req=spec_num_tokens,
        overlap_schedule_depth=1,
    )
    return router, pool, specs


def _make_stub_executor(
    *,
    attn_backend,
    draft_attn_backend,
    published_group_ids: tuple[str, ...],
    target_group_ids: frozenset[str],
    draft_group_ids: frozenset[str],
) -> ModelExecutor:
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.attn_backend = attn_backend
    executor.draft_attn_backend = draft_attn_backend
    executor._published_group_ids = published_group_ids
    executor._target_group_ids = target_group_ids
    executor._draft_group_ids = draft_group_ids
    executor._batch_state_epoch = 0
    executor._steady_decode_key = None
    executor._cached_slot_tables_src = None
    executor._cached_slot_block_tables = None
    executor._cached_merged_target_slots_src = None
    executor._cached_merged_draft_slots_src = None
    executor._cached_merged_slot_tables = None
    return executor


# ---------------------------------------------------------------------------
# 1. Target + Draft persistent slot table merging & identity caching
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_incremental_decode_slot_tables_target_and_draft_merge_and_cache():
    """Distinct target and draft routers both update persistent slot tables;
    a group is slot-ready iff every owner returned it, and steady steps reuse
    one cached MappingProxyType without reallocating."""
    three_specs = (
        *_two_group_specs(),
        CacheGroupSpec(
            group_id=DRAFT_ONLY,
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
    )
    target_pool = _StubPool(three_specs[:2], {FULL: 2, SWA: 1})
    target_router = CacheGroupRouter(
        lambda gid, gran: _StubLeaf(
            kernel_page_size=4 if gid == FULL else 2, max_num_pages=64, device="cuda"
        ),
        is_draft=False,
        spec_num_tokens=2,
        device="cuda",
        consumed_group_ids=(FULL, SWA),
    )
    target_router.set_cache_pool(target_pool)
    target_router.init_cuda_graph_state(
        8, incremental_slot_count=16, max_tokens_per_req=2, overlap_schedule_depth=1
    )

    draft_specs = (three_specs[0], three_specs[2])
    draft_pool = _StubPool(draft_specs, {FULL: 2, DRAFT_ONLY: 2})
    draft_router = CacheGroupRouter(
        lambda gid, gran: _StubLeaf(
            kernel_page_size=4, max_num_pages=64, device="cuda"
        ),
        is_draft=True,
        spec_num_tokens=2,
        device="cuda",
        consumed_group_ids=(FULL, DRAFT_ONLY),
    )
    draft_router.set_cache_pool(draft_pool)
    draft_router.init_cuda_graph_state(
        8, incremental_slot_count=16, max_tokens_per_req=2, overlap_schedule_depth=1
    )

    executor = _make_stub_executor(
        attn_backend=target_router,
        draft_attn_backend=draft_router,
        published_group_ids=(FULL, SWA, DRAFT_ONLY),
        target_group_ids=frozenset({FULL, SWA}),
        draft_group_ids=frozenset({FULL, DRAFT_ONLY}),
    )

    op = _SlotForwardOp(
        slots=[2, 5],
        windows={
            FULL: (np.array([[10, 11], [20, 21]], dtype=np.int32), 2),
            SWA: (np.array([[30, 31], [40, 41]], dtype=np.int32), 2),
            DRAFT_ONLY: (np.array([[50, 51], [60, 61]], dtype=np.int32), 2),
        },
        spans={
            FULL: np.array([[0, 2], [0, 2]], dtype=np.int32),
            SWA: np.array([[0, 2], [0, 2]], dtype=np.int32),
            DRAFT_ONLY: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )

    merged1 = executor._incremental_decode_slot_tables(op, (100, 101))
    assert isinstance(merged1, MappingProxyType)
    assert set(merged1.keys()) == {FULL, SWA, DRAFT_ONLY}

    # Steady-state second step hits the 2-tuple identity cache and returns the
    # exact same MappingProxyType object.
    merged2 = executor._incremental_decode_slot_tables(op, (100, 101))
    assert merged2 is merged1

    # Invalidation drops the cached merged proxy.
    executor._invalidate_steady_decode_state(drop_slot_table_cache=True)
    merged3 = executor._incremental_decode_slot_tables(op, (100, 101))
    assert isinstance(merged3, MappingProxyType)
    assert merged3 is not merged1
    assert set(merged3.keys()) == {FULL, SWA, DRAFT_ONLY}

    # If the draft router does NOT have incremental tables, shared FULL must be
    # excluded (needs both owners) while target-only SWA remains slot-indexed.
    draft_no_slots = CacheGroupRouter(
        lambda gid, gran: _StubLeaf(
            kernel_page_size=4, max_num_pages=64, device="cuda"
        ),
        is_draft=True,
        spec_num_tokens=2,
        device="cuda",
        consumed_group_ids=(FULL, DRAFT_ONLY),
    )
    draft_no_slots.set_cache_pool(draft_pool)
    draft_no_slots.init_cuda_graph_state(
        8, incremental_slot_count=0, max_tokens_per_req=2, overlap_schedule_depth=1
    )
    partial_exec = _make_stub_executor(
        attn_backend=target_router,
        draft_attn_backend=draft_no_slots,
        published_group_ids=(FULL, SWA, DRAFT_ONLY),
        target_group_ids=frozenset({FULL, SWA}),
        draft_group_ids=frozenset({FULL, DRAFT_ONLY}),
    )
    partial = partial_exec._incremental_decode_slot_tables(op, (100, 101))
    assert set(partial.keys()) == {SWA}

    # When every target group is shared with a draft backend that produces no
    # slot tables, short-circuit before calling target prep so target host
    # mirrors are untouched and no wasted delta H2D runs.
    fresh_target_router = CacheGroupRouter(
        lambda gid, gran: _StubLeaf(
            kernel_page_size=4, max_num_pages=64, device="cuda"
        ),
        is_draft=False,
        spec_num_tokens=2,
        device="cuda",
        consumed_group_ids=(FULL,),
    )
    fresh_target_router.set_cache_pool(target_pool)
    fresh_target_router.init_cuda_graph_state(
        8, incremental_slot_count=16, max_tokens_per_req=2, overlap_schedule_depth=1
    )
    shared_only_exec = _make_stub_executor(
        attn_backend=fresh_target_router,
        draft_attn_backend=draft_no_slots,
        published_group_ids=(FULL, DRAFT_ONLY),
        target_group_ids=frozenset({FULL}),
        draft_group_ids=frozenset({FULL, DRAFT_ONLY}),
    )
    assert shared_only_exec._incremental_decode_slot_tables(op, (100, 101)) is None
    assert (fresh_target_router._slot_table_adm == -1).all()


def _separate_target_draft_pools() -> tuple[MHATokenToKVPool, MHATokenToKVPool]:
    """Build a single shared CacheArena with target layer 0 in g0 and
    draft layer 1 in g1, matching real speculative cache views."""
    group_specs = tuple(
        CacheGroupSpec(
            group_id=f"g{i}",
            attn_kind="full_history",
            rows_per_page=128,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        )
        for i in range(2)
    )
    arena = make_mha_pool_for_groups(group_specs, device="cuda").arena
    target = MHATokenToKVPool(
        arena=arena,
        dtype=torch.float16,
        layer_num=1,
        head_num=1,
        head_dim=1,
        rank=0,
        field_layer_offset=0,
    )
    draft = MHATokenToKVPool(
        arena=arena,
        dtype=torch.float16,
        layer_num=1,
        head_num=1,
        head_dim=1,
        rank=0,
        field_layer_offset=1,
    )
    return target, draft


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cache_pool_group_ids_separates_target_and_draft_views():
    """_cache_pool_group_ids resolves each view's layer window from arena.plan."""
    target_pool, draft_pool = _separate_target_draft_pools()
    published = tuple(str(s.group_id) for s in target_pool.arena.cache_group_specs)
    target_groups = _cache_pool_group_ids(target_pool, published)
    draft_groups = _cache_pool_group_ids(draft_pool, published)
    assert target_groups == frozenset({"g0"})
    assert draft_groups == frozenset({"g1"})
    assert target_groups == frozenset(target_pool.paged_group_ids)
    assert draft_groups == frozenset(draft_pool.paged_group_ids)
    assert target_groups.isdisjoint(draft_groups)


# ---------------------------------------------------------------------------
# 2. Drafter capability opt-ins & DFlash._draft_native eager parity
# ---------------------------------------------------------------------------


def test_drafter_in_graph_and_concurrent_commit_opt_ins():
    """Only exact audited Eagle, DFlash, and DFlash2 opt into in-graph decode
    refresh and concurrent state commit; BaseDrafter and subclasses stay off."""

    class _BaseStub(BaseDrafter):
        pass

    class _EagleSub(Eagle):
        pass

    class _DFlashSub(DFlash):
        pass

    base = _BaseStub.__new__(_BaseStub)
    assert base.supports_in_graph_decode_refresh is False
    assert base.supports_concurrent_state_commit is False

    eagle = Eagle.__new__(Eagle)
    assert eagle.supports_in_graph_decode_refresh is True
    assert eagle.supports_concurrent_state_commit is True

    eagle_sub = _EagleSub.__new__(_EagleSub)
    assert eagle_sub.supports_in_graph_decode_refresh is False
    assert eagle_sub.supports_concurrent_state_commit is False

    dflash = DFlash.__new__(DFlash)
    dflash._adaptive_verify = None
    assert dflash.supports_in_graph_decode_refresh is True
    assert dflash.supports_concurrent_state_commit is True

    dflash2 = DFlash2.__new__(DFlash2)
    dflash2._adaptive_verify = None
    assert dflash2.supports_in_graph_decode_refresh is True
    assert dflash2.supports_concurrent_state_commit is True

    domino = DFlash2Domino.__new__(DFlash2Domino)
    assert domino.supports_in_graph_decode_refresh is False
    assert domino.supports_concurrent_state_commit is False

    dflash_sub = _DFlashSub.__new__(_DFlashSub)
    assert dflash_sub.supports_in_graph_decode_refresh is False
    assert dflash_sub.supports_concurrent_state_commit is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_dflash_draft_native_eager_parity_with_in_graph_refresh():
    """When base_ctx.in_graph_decode_refresh is True outside graph capture,
    DFlash._draft_native updates block-end seq_lens via fill_block_decode_seq_lens
    instead of calling refresh_decode_metadata with round_block_tables."""

    class _RecordingBackend:
        def __init__(self) -> None:
            self.fill_calls: list[tuple[int, list[int]]] = []
            self.refresh_calls: int = 0
            self.publish_calls: list[tuple[list[int], int]] = []

        def fill_block_decode_seq_lens(self, bs: int, seq_lens: torch.Tensor) -> None:
            self.fill_calls.append((bs, seq_lens.tolist()))

        def refresh_decode_metadata(self, *args, **kwargs) -> None:
            self.refresh_calls += 1

        def publish_draft_step_locations(
            self, *, cache_start: torch.Tensor, num_tokens: int
        ) -> None:
            self.publish_calls.append((cache_start.tolist(), num_tokens))

    class _StopAfterMeta(RuntimeError):
        pass

    class _RecordingDFlash(DFlash):
        def _block_num_extends(self, bs: int) -> int:
            return 0

        def _block_context(self, bs: int, num_extends: int):
            raise _StopAfterMeta()

    backend = _RecordingBackend()
    drafter = _RecordingDFlash.__new__(_RecordingDFlash)
    drafter.attn_backend = backend
    drafter.draft_query_width = 4
    drafter.round_block_tables = None
    drafter.input_buffers = InputBuffers(
        max_bs=4,
        max_num_tokens=16,
        state_write_padding_pool_index=7,
        device="cuda",
    )
    drafter.draft_seq_lens_buf = torch.tensor(
        [10, 20, 0, 0], dtype=torch.int32, device="cuda"
    )
    drafter.draft_block_end_lens_buf = torch.zeros(4, dtype=torch.int32, device="cuda")
    drafter.block_ids_buf = torch.zeros((4, 4), dtype=torch.int32, device="cuda")
    drafter.block_positions_buf = torch.zeros((4, 4), dtype=torch.int32, device="cuda")
    drafter.block_offsets = torch.arange(4, dtype=torch.int32, device="cuda").unsqueeze(
        0
    )

    current_tokens = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    ctx_in_graph = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 2, 4),
        in_graph_decode_refresh=True,
    )
    with pytest.raises(_StopAfterMeta):
        drafter._draft_native(current_tokens, prepared=False, base_ctx=ctx_in_graph)

    assert backend.refresh_calls == 0
    assert backend.fill_calls == [(2, [14, 24])]
    assert backend.publish_calls == [([10, 20], 4)]

    # Without in_graph_decode_refresh, eager decode still refreshes metadata.
    ctx_eager = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 2, 4),
        in_graph_decode_refresh=False,
    )
    with pytest.raises(_StopAfterMeta):
        drafter._draft_native(current_tokens, prepared=False, base_ctx=ctx_eager)

    assert backend.refresh_calls == 1
    assert len(backend.fill_calls) == 1


# ---------------------------------------------------------------------------
# 3. DFlash2 block-decode paged leaves (MHA & TRTLLM) + target_repeats
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("leaf_cls", "backend_name"),
    [
        (MHAAttnBackend, "triton"),
        (TRTLLMMHAAttnBackend, "trtllm"),
    ],
)
def test_block_decode_leaf_targets_and_target_repeats_forwarding(
    leaf_cls, backend_name
):
    """Causal block decode (expansion=1) advertises copy-only decode targets
    with repeat=1 and floor=spec_num_tokens; bidirectional block decode
    (expansion=spec_num_tokens) advertises repeat=spec_num_tokens and forwards
    target_repeats through CacheGroupRouter."""
    width = 4
    bs = 3

    # Causal DFlash2 (expansion == 1)
    causal_router, _, _ = _make_mha_router(
        leaf_cls,
        backend_name=backend_name,
        max_bs=8,
        num_slots=16,
        spec_num_tokens=width,
        is_draft=True,
        draft_block_decode=True,
        draft_block_causal=True,
    )
    causal_leaf = causal_router.leaves[FULL]
    assert causal_leaf.block_decode_active is True
    assert causal_leaf.decode_buffer_repeat == 1
    assert causal_leaf.decode_seq_lens_floor == width
    targets = causal_leaf.decode_buffer_targets(bs)
    assert targets is not None
    assert targets[0].shape == (bs,)
    assert targets[1].shape[0] == bs
    assert causal_router.supports_in_graph_decode_refresh() is True

    # Bidirectional DFlash (expansion == width)
    bidir_router, _, _ = _make_mha_router(
        leaf_cls,
        backend_name=backend_name,
        max_bs=8,
        num_slots=16,
        spec_num_tokens=width,
        is_draft=True,
        draft_block_decode=True,
        draft_block_causal=False,
    )
    bidir_leaf = bidir_router.leaves[FULL]
    assert bidir_leaf.block_decode_active is True
    assert bidir_leaf.decode_buffer_repeat == width
    assert bidir_leaf.decode_seq_lens_floor == width
    bidir_targets = bidir_leaf.decode_buffer_targets(bs)
    assert bidir_targets is not None
    assert bidir_targets[0].shape == (bs * width,)
    assert bidir_targets[1].shape[0] == bs * width
    assert bidir_router.supports_in_graph_decode_refresh() is True

    # Verify target_repeats forwarding on CacheGroupRouter (omitted for
    # expansion=1, passed as target_repeats=(width,) for expansion>1).
    recorded_in_graph: list[dict] = []
    recorded_dense: list[dict] = []
    orig_in_graph = bidir_router.stacks.fill_decode_from_slot_tables
    orig_dense = bidir_router.stacks.fill_decode

    def _spy_in_graph(*args, **kwargs):
        recorded_in_graph.append(kwargs)

    def _spy_dense(*args, **kwargs):
        recorded_dense.append(kwargs)

    bidir_router.stacks.fill_decode_from_slot_tables = _spy_in_graph
    bidir_router.stacks.fill_decode = _spy_dense
    try:
        actual_bs_dev = torch.tensor([bs], dtype=torch.int32, device="cuda")
        req_slots = torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda")
        seq_lens = torch.tensor([12, 16, 20], dtype=torch.int32, device="cuda")
        bidir_router.refresh_decode_metadata_in_graph(
            padded_bs=bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
        )
        bidir_router.refresh_decode_metadata(
            bs,
            bs,
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables={FULL: torch.zeros((bs, 4), dtype=torch.int32, device="cuda")},
        )
    finally:
        bidir_router.stacks.fill_decode_from_slot_tables = orig_in_graph
        bidir_router.stacks.fill_decode = orig_dense

    assert recorded_in_graph[-1]["target_repeats"] == (width,)
    assert recorded_dense[-1]["target_repeats"] == (width,)

    # Causal expansion=1 omits target_repeats so GroupTableStacks stays on its
    # unrepeated path.
    causal_recorded: list[dict] = []
    orig_causal = causal_router.stacks.fill_decode_from_slot_tables
    causal_router.stacks.fill_decode_from_slot_tables = (
        lambda *args, **kwargs: causal_recorded.append(kwargs)
    )
    try:
        causal_router.refresh_decode_metadata_in_graph(
            padded_bs=bs,
            actual_bs_dev=torch.tensor([bs], dtype=torch.int32, device="cuda"),
            req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32, device="cuda"),
            seq_lens=torch.tensor([12, 16, 20], dtype=torch.int32, device="cuda"),
        )
    finally:
        causal_router.stacks.fill_decode_from_slot_tables = orig_causal
    assert "target_repeats" not in causal_recorded[-1]


# ---------------------------------------------------------------------------
# 4. End-to-end CUDA Graph capture + dynamic actual_bs replay (Target + Draft)
# ---------------------------------------------------------------------------


def _run_target_draft_graph_parity_test(
    *,
    target_router: CacheGroupRouter,
    draft_router: CacheGroupRouter,
    ref_target: CacheGroupRouter,
    ref_draft: CacheGroupRouter,
    specs: tuple[CacheGroupSpec, ...],
    width: int,
    padded_bs: int = 8,
    max_bs: int = 16,
    num_slots: int = 32,
) -> None:
    from tokenspeed_kernel.ops.metadata.decode_tables import (
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
    )
    from utils import assert_no_triton_compile

    contract = _contract_for(specs)
    pad_slot = num_slots - 1
    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_bs * width,
        state_write_padding_pool_index=pad_slot,
        device="cuda",
    )
    states = RuntimeStates(
        req_pool_size=pad_slot,
        input_vocab_size=256,
        vocab_size=128,
        output_length=width,
        device="cuda",
    )
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")

    ib.warmup_kernels(states.valid_cache_lengths)
    target_router.warmup_decode_kernels()
    draft_router.warmup_decode_kernels()

    for s in range(1, pad_slot):
        states.valid_cache_lengths[s] = 16 + s * 2
        for col in range(width):
            states.future_input_map[s, col] = (s * 7 + col * 11) % 128

    def in_graph_prologue():
        fused_decode_input_prep_padded(
            req_pool_indices=ib.req_pool_indices_buf,
            valid_cache_lengths=states.valid_cache_lengths,
            positions=ib.positions_buf,
            seq_lens=ib.seq_lens_buf,
            state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
            input_lengths=ib.input_lengths_buf,
            input_ids=ib.input_ids_buf,
            mrope_positions=ib.mrope_positions_buf,
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            padded_bs=padded_bs,
            clear_bs=ib.max_bs,
            clear_tokens=ib.max_num_tokens,
            clear_input_lengths=ib.max_num_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=0,
            state_write_padding_slot=pad_slot,
        )
        target_router.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=ib.req_pool_indices_buf[:padded_bs],
            seq_lens=ib.seq_lens_buf[:padded_bs],
            stopped=states.stopped,
        )
        draft_router.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=ib.req_pool_indices_buf[:padded_bs],
            seq_lens=ib.seq_lens_buf[:padded_bs],
            stopped=states.stopped,
        )
        gather_decode_input_ids(
            states.future_input_map,
            ib.state_write_req_pool_indices_buf[:padded_bs],
            ib.input_ids_buf[: padded_bs * width],
            input_vocab_size=states.input_vocab_size,
            vocab_size=states.vocab_size,
            padding_index=pad_slot,
        )

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with assert_no_triton_compile(
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
        fused_decode_input_prep_padded_kernel,
        gather_decode_input_ids_kernel,
    ):
        with torch.cuda.stream(cap_stream):
            actual_bs_dev.zero_()
            in_graph_prologue()
        cap_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(graph, stream=cap_stream):
                in_graph_prologue()
        cap_stream.synchronize()

    for actual_bs, slots, adms, windows, spans in _dynamic_steps():
        with assert_no_triton_compile(
            _decode_tables_kernel,
            _update_slot_block_tables_kernel,
            fused_decode_input_prep_padded_kernel,
            gather_decode_input_ids_kernel,
        ):
            if actual_bs > 0:
                op = _SlotForwardOp(slots, windows, spans)
                t_slots = target_router.prepare_incremental_decode_tables(
                    op, tuple(adms)
                )
                d_slots = draft_router.prepare_incremental_decode_tables(
                    op, tuple(adms)
                )
                assert FULL in t_slots and FULL in d_slots
                ib.req_pool_indices_buf[:actual_bs].copy_(
                    torch.tensor(slots, dtype=torch.int32, device="cuda")
                )
            actual_bs_dev.fill_(actual_bs)
            graph.replay()
            torch.cuda.synchronize()

        if actual_bs > 0:
            dense_meta = CacheBatchMetadata.from_forward_op(
                op,
                device="cuda",
                contract=contract,
                num_requests=actual_bs,
                validate_page_ids=False,
                host_tables=False,
            )
            dense_tables = dense_meta.tables(active_forward_op=op)
            ref_target.refresh_decode_metadata(
                padded_bs,
                actual_bs,
                ib.req_pool_indices_buf[:padded_bs],
                ib.seq_lens_buf[:padded_bs],
                forward_mode=ForwardMode.DECODE,
                block_tables=dense_tables,
                for_graph_replay=True,
            )
            ref_draft.refresh_decode_metadata(
                padded_bs,
                actual_bs,
                ib.req_pool_indices_buf[:padded_bs],
                ib.seq_lens_buf[:padded_bs],
                forward_mode=ForwardMode.DECODE,
                block_tables=dense_tables,
                for_graph_replay=True,
            )
            torch.cuda.synchronize()

            for live_router, ref_router in (
                (target_router, ref_target),
                (draft_router, ref_draft),
            ):
                torch.testing.assert_close(
                    live_router.stacks.table(FULL, padded_bs)[:actual_bs],
                    ref_router.stacks.table(FULL, padded_bs)[:actual_bs],
                )
                torch.testing.assert_close(
                    live_router.stacks.decode_locs[0, : actual_bs * width],
                    ref_router.stacks.decode_locs[0, : actual_bs * width],
                )
                live_leaf = live_router.leaves[FULL]
                ref_leaf = ref_router.leaves[FULL]
                if (
                    live_leaf.seq_lens_buf is not None
                    and ref_leaf.seq_lens_buf is not None
                ):
                    torch.testing.assert_close(
                        live_leaf.seq_lens_buf[:padded_bs],
                        ref_leaf.seq_lens_buf[:padded_bs],
                    )
                if (
                    live_leaf.page_table_buf is not None
                    and ref_leaf.page_table_buf is not None
                ):
                    torch.testing.assert_close(
                        live_leaf.page_table_buf[:actual_bs],
                        ref_leaf.page_table_buf[:actual_bs],
                    )
        else:
            # Idle step (actual_bs == 0): both target and draft keep valid
            # padding floors on all rows (max of uniform width and floor).
            for live_router in (target_router, draft_router):
                live_leaf = live_router.leaves[FULL]
                if live_leaf.seq_lens_buf is not None:
                    expected_idle = max(width, live_leaf.decode_seq_lens_floor)
                    assert torch.all(
                        live_leaf.seq_lens_buf[:padded_bs] == expected_idle
                    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_target_and_draft_mla_mtp_in_graph_decode_parity_and_zero_jits():
    """DeepSeek-V3 MTP shape: FlashMLA target + distinct FlashMLA draft router
    refresh in one captured CUDA graph across dynamic actual_bs with 0 JITs."""
    width = 2
    max_bs = 16
    num_slots = 32
    specs = _single_group_specs(block_granularity=64)
    pool = _MLAPool(specs, {FULL: 1})

    def _build_mla_router(*, is_draft: bool, slots: int) -> CacheGroupRouter:
        cfg = _attn_config(
            _mla_spec("flashmla"),
            max_bs=max_bs,
            spec_num_tokens=width,
            is_draft=is_draft,
        )
        r = CacheGroupRouter(
            lambda gid, gran: FlashMLABackend(
                cfg, cfg.components[0], kernel_page_size=64
            ),
            is_draft=is_draft,
            spec_num_tokens=width,
            device="cuda",
            consumed_group_ids=(FULL,),
        )
        r.set_cache_pool(pool)
        r.init_cuda_graph_state(
            max_bs,
            incremental_slot_count=slots,
            max_tokens_per_req=width,
            overlap_schedule_depth=1,
        )
        return r

    target_router = _build_mla_router(is_draft=False, slots=num_slots)
    draft_router = _build_mla_router(is_draft=True, slots=num_slots)
    ref_target = _build_mla_router(is_draft=False, slots=0)
    ref_draft = _build_mla_router(is_draft=True, slots=0)
    assert target_router.supports_in_graph_decode_refresh() is True
    assert draft_router.supports_in_graph_decode_refresh() is True

    _run_target_draft_graph_parity_test(
        target_router=target_router,
        draft_router=draft_router,
        ref_target=ref_target,
        ref_draft=ref_draft,
        specs=specs,
        width=width,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("leaf_cls", "backend_name"),
    [
        (MHAAttnBackend, "triton"),
        (TRTLLMMHAAttnBackend, "trtllm"),
    ],
)
@torch.inference_mode()
def test_target_and_causal_dflash2_in_graph_decode_parity_and_zero_jits(
    leaf_cls, backend_name
):
    """Causal DFlash2 shape: MHA/TRTLLM target + causal block-decode draft
    router refresh in one captured CUDA graph across dynamic actual_bs with 0 JITs."""
    width = 4
    max_bs = 16
    num_slots = 32
    target_router, _, specs = _make_mha_router(
        leaf_cls,
        backend_name=backend_name,
        max_bs=max_bs,
        num_slots=num_slots,
        spec_num_tokens=width,
        is_draft=False,
        draft_block_decode=False,
    )
    draft_router, _, _ = _make_mha_router(
        leaf_cls,
        backend_name=backend_name,
        max_bs=max_bs,
        num_slots=num_slots,
        spec_num_tokens=width,
        is_draft=True,
        draft_block_decode=True,
        draft_block_causal=True,
    )
    ref_target, _, _ = _make_mha_router(
        leaf_cls,
        backend_name=backend_name,
        max_bs=max_bs,
        num_slots=0,
        spec_num_tokens=width,
        is_draft=False,
        draft_block_decode=False,
    )
    ref_draft, _, _ = _make_mha_router(
        leaf_cls,
        backend_name=backend_name,
        max_bs=max_bs,
        num_slots=0,
        spec_num_tokens=width,
        is_draft=True,
        draft_block_decode=True,
        draft_block_causal=True,
    )

    _run_target_draft_graph_parity_test(
        target_router=target_router,
        draft_router=draft_router,
        ref_target=ref_target,
        ref_draft=ref_draft,
        specs=specs,
        width=width,
    )

    # Also verify fill_block_decode_seq_lens + publish_draft_step_locations
    # after in-graph refresh (DFlash2's exact in-graph drafting sequence).
    prefix_lens = torch.tensor([12, 20, 28], dtype=torch.int32, device="cuda")
    block_end = prefix_lens + width
    draft_router.fill_block_decode_seq_lens(3, block_end)
    draft_router.publish_draft_step_locations(cache_start=prefix_lens, num_tokens=width)
    torch.testing.assert_close(draft_router.leaves[FULL].seq_lens_buf[:3], block_end)


# ---------------------------------------------------------------------------
# 5. DecodeGraphOverlap auto-supersede vs explicit env override
# ---------------------------------------------------------------------------


class _OverlapEligibleDraft(ToySplitDraftModel):
    def __init__(self) -> None:
        super().__init__("cuda")
        self.supports_draft_overlap = True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(torch.version.hip is not None, reason="NVIDIA CUDA graph overlap")
def test_forward_step_runner_auto_supersedes_draft_overlap_but_honors_explicit_env(
    monkeypatch,
):
    """When target+draft+drafter all support full in-graph zero-gap decode:
    - unset TOKENSPEED_DRAFT_GRAPH_OVERLAP skips DecodeGraphOverlap (unified zero-gap);
    - TOKENSPEED_DRAFT_GRAPH_OVERLAP=1 explicitly honors DecodeGraphOverlap;
    - TOKENSPEED_DRAFT_GRAPH_OVERLAP=0 keeps DecodeGraphOverlap off;
    - when target lacks in-graph refresh, unset still auto-enables DecodeGraphOverlap.
    """
    monkeypatch.setattr(moe_utils, "moe_live_requests", lambda backend, device: None)

    target_pool, draft_pool = _separate_target_draft_pools()
    target_groups = target_pool.paged_group_ids
    draft_groups = draft_pool.paged_group_ids

    def _make_routed_backend(pool, group_ids, *, is_draft: bool, copy_only: bool):
        def _leaf(gid, gran):
            leaf = _StubLeaf(kernel_page_size=16, max_num_pages=64, device="cuda")
            if not copy_only:
                leaf.decode_buffer_targets = lambda bs: None
            return leaf

        router = CacheGroupRouter(
            _leaf,
            is_draft=is_draft,
            spec_num_tokens=4,
            device="cuda",
            consumed_group_ids=group_ids,
        )
        router.set_cache_pool(pool)
        return router

    def _build_runner(*, env_val: str | None, target_in_graph: bool):
        if env_val is None:
            monkeypatch.delenv(DRAFT_OVERLAP_ENV, raising=False)
        else:
            monkeypatch.setenv(DRAFT_OVERLAP_ENV, env_val)
        cfg = _runner_config(max_req_pool_size=8, max_cudagraph_capture_size=4)
        ib = InputBuffers(
            max_bs=4,
            max_num_tokens=16,
            state_write_padding_pool_index=8,
            device="cuda",
        )
        states = RuntimeStates(
            req_pool_size=8,
            input_vocab_size=32,
            vocab_size=32,
            output_length=4,
            device="cuda",
        )
        drafter, _ = make_eagle(
            device="cuda",
            spec_num_steps=3,
            model=_OverlapEligibleDraft(),
        )
        bind_greedy_backend(drafter, cfg)
        target_backend = _make_routed_backend(
            target_pool, target_groups, is_draft=False, copy_only=target_in_graph
        )
        draft_backend = _make_routed_backend(
            draft_pool, draft_groups, is_draft=True, copy_only=True
        )
        runner = ForwardStepRunner(
            forward_func=lambda *args, **kwargs: None,
            attn_backend=target_backend,
            token_to_kv_pool=target_pool,
            input_buffers=ib,
            config=cfg,
            drafter=drafter,
            draft_attn_backend=draft_backend,
            draft_token_to_kv_pool=draft_pool,
            sampling_backend=None,
            runtime_states=states,
            decode_graph_supported=True,
        )
        return runner, target_backend, draft_backend

    # Unset + full in-graph zero-gap -> auto-supersedes DecodeGraphOverlap.
    r_auto, t_auto, d_auto = _build_runner(env_val=None, target_in_graph=True)
    assert t_auto.supports_in_graph_decode_refresh() is True
    assert d_auto.supports_in_graph_decode_refresh() is True
    assert r_auto.draft_overlap is None

    # Explicit =1 -> honors DecodeGraphOverlap.
    r_explicit, _, _ = _build_runner(env_val="1", target_in_graph=True)
    assert r_explicit.draft_overlap is not None

    # Explicit =0 -> keeps DecodeGraphOverlap off.
    r_off, _, _ = _build_runner(env_val="0", target_in_graph=True)
    assert r_off.draft_overlap is None

    # Unset + target lacks in-graph refresh -> auto-enables DecodeGraphOverlap.
    r_fallback, t_fb, _ = _build_runner(env_val=None, target_in_graph=False)
    assert t_fb.supports_in_graph_decode_refresh() is False
    assert r_fallback.draft_overlap is not None
