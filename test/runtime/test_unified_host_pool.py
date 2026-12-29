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

"""Core runtime, storage, PD, and CUDA tests for the unified Host pool."""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
import http.client
import json
import math
import mmap
import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import psutil
import pytest
import tokenspeed_kernel.ops.kvcache as kvcache_ops
import torch
from tokenspeed_kernel import host_memory

from tokenspeed.runtime.cache import host_allocation as ha_mod
from tokenspeed.runtime.cache import host_storage as hs_mod
from tokenspeed.runtime.cache.l2 import executor as l2_mod
from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
from tokenspeed.runtime.cache.transfer import lanes as lanes_mod
from tokenspeed.runtime.cache.transfer import layout as lay_mod
from tokenspeed.runtime.cache.transfer.ops import (
    CacheTransfer,
    HostTier,
    RestoreOp,
    SnapshotOp,
)
from tokenspeed.runtime.engine.scheduler_utils import make_config
from tokenspeed.runtime.execution import device as dev_mod
from tokenspeed.runtime.execution import model_executor as me_mod
from tokenspeed.runtime.execution.slot_state import slot_state_image_bytes
from tokenspeed.runtime.layers.attention.kv_cache import arena as arena_mod
from tokenspeed.runtime.layers.attention.kv_cache.offload import SparseKVOffload
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import (
    KVOffloadConfig,
    KVOffloadPolicy,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes import plan as plan_mod
from tokenspeed.runtime.layers.attention.kv_cache.recipes import (
    scheduler_bridge as sb_mod,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes import storage as st_mod
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    CacheRuntimeContract,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.pd import cache_protocol as pd_proto
from tokenspeed.runtime.pd.factory import get_kv_args
from tokenspeed.runtime.utils.server_args import ServerArgs
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

register_cuda_ci(est_time=60, suite="runtime-1gpu")

CUDA_AVAILABLE = torch.cuda.is_available() and torch.version.cuda is not None
NO_SNAP = RetractionPoolRequest(0.0, 0.0, 0, 0)


def _is_hopper_plus() -> bool:
    if not CUDA_AVAILABLE:
        return False
    from tokenspeed_kernel.platform import current_platform

    return current_platform().is_hopper_plus


@contextmanager
def _no_host_sync():
    if not CUDA_AVAILABLE:
        yield
        return
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def _spec(gid: str, kind: str, rows: int = 16, window: int = 128, **kw):
    if kind == "state":
        kw.setdefault("transfer_policy", "latest_snapshot")
        return CacheGroupSpec(group_id=gid, attn_kind="state", replayable=False, **kw)
    kw.setdefault("transfer_policy", "full_suffix")
    kw.setdefault("replayable", False)
    if kind == "sliding_window":
        kw["sliding_window_tokens"] = window
    return CacheGroupSpec(
        group_id=gid, attn_kind=kind, rows_per_page=rows, entry_stride_tokens=1, **kw
    )


def _tlayout(gdefs, *, n=4, pack=None, bufs=None, cons=None):
    pk = pack or (1,) * len(gdefs)
    bs = bufs if bufs is not None else (torch.empty(1, dtype=torch.uint8),)
    gs, ac = [], []
    for (gid, fdefs), pn in zip(gdefs, pk, strict=True):
        fs, off = [], 0
        for it in fdefs:
            if len(it) == 2:
                fid, pay = it
                bi, fo, st, off = 0, off, pay, off + pay
            elif len(it) == 3:
                fid, bi, pay = it
                fo, st = 0, pay
            else:
                fid, bi, fo, st, pay = it
            fs.append(lay_mod.CacheField(fid, bi, fo, st, pay))
            ac.append((fid,))
        gs.append(lay_mod.CacheGroupLayout(gid, pn, tuple(fs)))
    return lay_mod.CacheTransferLayout(
        n, tuple(gs), bs, tuple(ac) if cons is None else cons
    )


def _stub_pool(layout, specs):
    vc = {
        g.group_id: 1 + layout.num_lcm_blocks * g.cache_blocks_per_lcm_block
        for g in layout.groups
    }
    rc = SimpleNamespace(
        group_specs=tuple(specs),
        virtual_block_counts=vc,
        num_lcm_blocks=layout.num_lcm_blocks,
        token_capacity=64,
    )
    ar = SimpleNamespace(
        cache_group_specs=tuple(specs),
        runtime_contract=rc,
        memory_saver_adapter=TorchMemorySaverAdapter.create(enable=False, device="cpu"),
    )
    p = SimpleNamespace(
        arena=ar, cache_transfer_layout=lambda: layout, load_tracker=None
    )
    p.register_layerwise_load_tracker = lambda t: setattr(p, "load_tracker", t)
    return p


class _ArenaPoolView:
    def __init__(self, arena: arena_mod.CacheArena) -> None:
        self.arena, self.load_trackers = arena, []

    def cache_transfer_layout(self):
        return lay_mod.layout_from_storage_regions(
            self.arena.plan,
            self.arena.storage_plan,
            self.arena.regions,
            consumers=tuple((f.field_id,) for f in self.arena.plan.fields),
            group_ids=tuple(s.group_id for s in self.arena.cache_group_specs),
        )

    def register_layerwise_load_tracker(self, t) -> None:
        self.load_trackers.append(t)


@contextmanager
def _mock_alloc(*, zero: bool = False):
    fn = torch.zeros if zero else torch.empty
    with (
        patch.object(
            ha_mod,
            "allocate_host_buffer_with_backing",
            side_effect=lambda n, **_k: (fn(n, dtype=torch.uint8), None),
        ),
        patch.object(torch.Tensor, "is_pinned", return_value=True),
    ):
        yield


def _mock_st(layout, specs, **kw) -> hs_mod.HostCacheStorage:
    d = dict(
        group_specs=tuple(specs),
        num_host_lcm_blocks=3,
        block_alignment=4096,
        align_host_buffer=True,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
        host_primary_group_ids=(),
    )
    with _mock_alloc():
        return hs_mod.HostCacheStorage(layout, **{**d, **kw})


@contextmanager
def _cuda_st(layout, specs, *, device, num_parents, chunk_bytes, **kw):
    numa = host_memory.host_numa_node(torch.device(device).index or 0)
    alloc = ha_mod.HostDramAllocator(
        device=device,
        numa_node=numa,
        register_chunk_bytes=chunk_bytes,
        register_serialize=False,
    )
    d = dict(
        group_specs=tuple(specs),
        num_host_lcm_blocks=num_parents,
        block_alignment=4096,
        align_host_buffer=True,
        register_chunk_bytes=chunk_bytes,
        register_serialize=False,
        numa_node=numa,
        allocator=alloc,
        host_primary_group_ids=(),
    )
    st = hs_mod.HostCacheStorage(layout, **{**d, **kw})
    try:
        yield st
    finally:
        st.discard(synchronized=False)


def _make_ex(pool, **kw) -> l2_mod.HostCacheExecutor:
    d = dict(
        l2_tier=True,
        host_ratio=0.0,
        host_size_gb=0.0,
        host_register_chunk_bytes=0,
        host_register_serialize=False,
        release_host_cache_on_sleep=False,
        release_snapshot_on_sleep=False,
        host_l2_allocator=None,
        host_headroom_bytes=0,
        snapshot_pool=NO_SNAP,
        slot_state_exporters=None,
        io_backend="direct",
        huffman_config=None,
        block_alignment=4096,
        attn_tp_rank=0,
        kvp_rank=0,
        nprocs_per_node=1,
        world_cpu_group=None,
        unified_snapshot_storage=False,
    )
    return l2_mod.HostCacheExecutor(pool, **{**d, **kw})


@contextmanager
def _fake_exec_env():
    noop = lambda *_a, **_kw: None
    st = lambda: SimpleNamespace(wait_stream=noop, wait_event=noop, synchronize=noop)
    ev = lambda: SimpleNamespace(
        record=noop, wait=noop, query=lambda: True, synchronize=noop
    )
    dev = SimpleNamespace(
        __name__="fake_cuda",
        Event=ev,
        Stream=st,
        stream=lambda _s: contextmanager(lambda: (yield))(),
        current_stream=lambda *_a: st(),
        synchronize=noop,
    )
    with (
        patch.object(l2_mod, "device_module", dev),
        patch.object(lanes_mod, "device_module", dev),
        patch("tokenspeed.runtime.cache.l2.layerwise_load.device_module", dev),
        patch.object(lanes_mod, "transfer_cache_blocks", noop),
        patch("tokenspeed.runtime.cache.l2.prefix.transfer_cache_blocks", noop),
        patch.object(l2_mod, "new_cache_stream", side_effect=lambda _p: st()),
        patch.object(
            torch,
            "empty",
            side_effect=lambda sz, **k: torch.zeros(
                sz, dtype=k.get("dtype", torch.float32)
            ),
        ),
    ):
        yield st, noop


@contextmanager
def _hybrid_arena(*, enable_memory_saver: bool = False):
    P, D = 64, 576
    kda, full, swa = (
        _spec("kda_state", "state"),
        _spec("full_attention", "full_history", P),
        _spec("draft_swa", "sliding_window", P, 128),
    )
    specs = (kda, full, swa)
    fids = ("layer.1.latent_kv", "layer.2.latent_kv")
    layout = plan_mod.pack(
        (
            (
                kda,
                (
                    plan_mod.CacheFieldSpec(
                        "layer.0.recurrent_state", "shared", (1, D, 128), "bfloat16"
                    ),
                ),
            ),
            (
                full,
                tuple(
                    plan_mod.CacheFieldSpec(
                        f, f"host.{f}", (P, D), "bfloat16", exact_page_stride=True
                    )
                    for f in fids
                ),
            ),
            (
                swa,
                (
                    plan_mod.CacheFieldSpec(
                        "layer.3.swa_kv", "shared", (P, D), "bfloat16"
                    ),
                ),
            ),
        ),
        prefix_granularity=P,
        cache_blocks_per_lcm_block={
            "kda_state": 1,
            "full_attention": 1,
            "draft_swa": 2,
        },
        max_padding_fraction=2.0,
    )
    off = KVOffloadPolicy(
        field_ids=fids,
        hot_tokens=128,
        reserved_tokens=16,
        topk=64,
        queries=1,
        host_budget_bytes=32 << 20,
        overlap=False,
        cyclic_tokens=16,
        selection_consumers=tuple((f, f) for f in fids),
        independent_group_ids=("full_attention",),
        require_registered_host=True,
    ).bind(request_slots=10, device_rows=1440, require_registered_host=True)
    indep = st_mod.independent_offload_page_counts(layout, off)
    _, bound = st_mod.compute_offload_capacity(
        layout,
        specs,
        offload=off,
        device_budget_bytes=256 << 20,
        max_lcm_blocks=4,
        probe_lcm_blocks=4,
        device="cuda:0",
        independent_group_page_counts=indep,
    )
    plan = layout.bind(4, independent_group_page_counts=indep)
    arena = arena_mod.CacheArena(
        plan,
        "cuda:0",
        cache_group_specs=specs,
        enable_memory_saver=enable_memory_saver,
        storage_plan=st_mod.plan_cache_storage(
            plan, specs, offload=bound, device="cuda:0"
        ),
    )
    try:
        yield arena
    finally:
        arena.release_probe_storage()


class _TraceStream:
    def __init__(self, name: str, trace: list) -> None:
        self.name, self.trace = name, trace

    def synchronize(self) -> None:
        self.trace.append(f"{self.name}.synchronize")

    def wait_stream(self, other) -> None:
        self.trace.append(f"{self.name}.wait_stream({getattr(other, 'name', other)})")


class _StubPeer:
    mode = "decode"

    def __init__(self, trace: list) -> None:
        self._trace = trace

    def execute(self, *a, **kw) -> None:
        pass

    def release_cache_registration(self) -> None:
        self._trace.append("peer.deregister")

    def restore_cache_registration(self) -> None:
        self._trace.append("peer.register")


class _CpuOffStub:
    def __init__(self, arena, _cfg, *, workspaces, host_storage=None):
        self.device_nbytes = arena.storage_plan.persistent_workspace_bytes
        self.write_stream = self.prefetch_stream = None

    def synchronize(self) -> None:
        pass


class _FakeWOp:
    def __init__(self, op_id, g, s, d, *, pinned=False) -> None:
        self.op_ids, self.group_ids = [op_id], [list(g)]
        self.src_pages, self.dst_pages, self.source_pinned = (
            [list(s)],
            [list(d)],
            [pinned],
        )
        self.content_hashes, self.page_offsets = [[""] * len(g)], [[0] * len(g)]


class _FakeLOp:
    def __init__(self, op_id, g, s, d) -> None:
        self.op_ids, self.group_ids, self.src_pages, self.dst_pages = (
            [op_id],
            [list(g)],
            [list(s)],
            [list(d)],
        )


class _SlotExp:
    token_derived_slot_state = constant_slot_state = ()

    def __init__(self) -> None:
        self.rows = torch.zeros((4, 4), dtype=torch.int32)

    def slot_state_rows(self, slot: int):
        return [self.rows[slot]]

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(self, slot, out, stream, *, admission_id) -> None:
        del admission_id, stream
        out.copy_(self.rows[slot].view(torch.uint8))

    def import_slot_state(self, slot, src, stream, *, admission_id) -> None:
        del admission_id, stream
        self.rows[slot].view(torch.uint8).copy_(src)


def _stub_plan(**kw):
    return SimpleNamespace(
        pages_to_copy_arrays=lambda: kw.get("pages_to_copy") or {},
        host_compacted_request_slots=kw.get("host_compacted_request_slots") or (),
        pages_to_zero=kw.get("pages_to_zero") or {},
        state_folds_arrays=lambda: kw.get("state_folds") or {},
        state_commit_fence=kw.get("state_commit_fence"),
        remote_prefill=kw.get("remote_prefill"),
    )


def _stub_l2(**attrs) -> l2_mod.HostCacheExecutor:
    obj = l2_mod.HostCacheExecutor.__new__(l2_mod.HostCacheExecutor)
    defaults = dict(
        l2_tier_enabled=False,
        release_host_cache_on_sleep=False,
        unified_snapshot_storage=False,
        host_primary_group_ids=frozenset(),
        host_storage=None,
        layout=SimpleNamespace(groups=()),
        write_stream=None,
        load_stream=None,
    )
    for k, v in {**defaults, **attrs}.items():
        setattr(obj, k, v)
    return obj


def _stub_arena(**attrs) -> arena_mod.CacheArena:
    obj = arena_mod.CacheArena.__new__(arena_mod.CacheArena)
    defaults = dict(
        offload=None,
        unified_host_storage=None,
        _host_cache_executor_ref=None,
    )
    for k, v in {**defaults, **attrs}.items():
        setattr(obj, k, v)
    return obj


def _stub_handle(
    trace, *, device="cpu", l2=None, kv_transfer=None, offload=None, pool=None, **kw
):
    @contextmanager
    def _scm(s):
        trace.append(f"with_stream({s.name})")
        yield

    class _Ev:
        record = lambda self, s=None: trace.append(
            f"event.record({getattr(s, 'name', s)})"
        )
        query = lambda self: True

    ar = _stub_arena(
        offload=offload,
        synchronize=lambda: trace.append("arena.synchronize"),
        release_host_storage=lambda *, synchronized=False: trace.append(
            ("arena.release_host_storage", synchronized)
        ),
    )
    ex = SimpleNamespace(
        device=device,
        device_module=SimpleNamespace(
            Event=_Ev,
            synchronize=lambda: trace.append("device.synchronize"),
            stream=_scm,
        ),
        execution_stream=_TraceStream("execution_stream", trace),
        default_stream=_TraceStream("default_stream", trace),
        token_to_kv_pool=pool if pool is not None else SimpleNamespace(arena=ar),
        attn_backend=None,
        draft_attn_backend=None,
        model_runner=SimpleNamespace(model=SimpleNamespace(modules=lambda: ())),
        draft_model_runner=None,
        complete_pending_drafting=lambda: None,
        copy_cache_pages=lambda c: trace.append(("copy_cache_pages", sorted(c))),
        zero_cache_pages=lambda p: trace.append(("zero_cache_pages", sorted(p))),
    )
    kw.setdefault("fence_l2_transfers_before_forward", False)
    return dev_mod.DeviceHandle(
        ex, host_cache_executor=l2, kv_transfer=kv_transfer, **kw
    )


def _sched_kw(**ov):
    base = dict(
        num_device_pages=33,
        max_scheduled_tokens=128,
        max_batch_size=8,
        max_resident_requests=8,
        prefix_granularity=16,
        num_host_pages=65,
        disable_l2_cache=False,
        enable_l3_storage=False,
        role="null",
        prefix_cache_evict_policy="lru",
        evict_host_tail_checkpoints_first=False,
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        num_snapshot_pages=1,
        host_group_packing=(1,),
        max_retracted_requests=8,
        storage_config=None,
        num_disk_pages=0,
        disk_config=None,
        host_write_policy="write_through",
        host_store_hold_max_plans=0,
        host_store_hold_max_blocks=0,
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
    )
    return {**base, **ov}


def _move_pages_node(addr: int) -> int:
    lib = ctypes.util.find_library("numa")
    if lib is None:
        return -1
    numa = ctypes.CDLL(lib, use_errno=True)
    numa.move_pages.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
    ]
    pg, st = (ctypes.c_void_p * 1)(addr & ~(mmap.PAGESIZE - 1)), (ctypes.c_int * 1)(-1)
    return int(st[0]) if numa.move_pages(0, 1, pg, None, st, 0) == 0 else -1


# 1. AoS HostCacheStorage: tiling, Parent 0 views, alignment, cycle copy, chunked NUMA


def test_aos_host_storage_tiling_views_alignment_and_cycle_copy() -> None:
    dl = 128 * 576 * 2
    lite_lay = _tlayout(
        [
            ("kda", [("kda_state", 141_250 * 1024)]),
            *(
                (f"dsa_{g}", [(f"dsa_g{g}_l{l}", dl) for l in range(6)])
                for g in range(4)
            ),
            ("draft_swa", [("draft_kv", 192 * 1024)]),
        ]
    )
    lite_sp = (
        _spec("kda", "state"),
        *(_spec(f"dsa_{g}", "full_history", 128) for g in range(4)),
        _spec("draft_swa", "sliding_window", 128, 128, replayable=True),
    )
    hp = ("dsa_0", "dsa_1", "dsa_2", "dsa_3")
    kw = dict(group_specs=lite_sp, block_alignment=4096, host_primary_group_ids=hp)
    assert hs_mod.compute_host_lcm_block_bytes(lite_lay, **kw) == 164 * 6 * dl
    assert hs_mod.compute_host_group_packing(lite_lay, **kw) == (
        1,
        164,
        164,
        164,
        164,
        738,
    )

    # Multi-primary LCM rounding, 4 KiB block alignment, and sub-16B field alignment.
    ml = _tlayout(
        [
            ("s", [("s", 20 * 4096)]),
            ("a", [("a0", 3 * 4096)]),
            ("b", [("b0", 4 * 4096)]),
        ]
    )
    ms = (_spec("s", "state"), _spec("a", "full_history"), _spec("b", "full_history"))
    assert (
        hs_mod.compute_host_lcm_block_bytes(
            ml, group_specs=ms, block_alignment=4096, host_primary_group_ids=("a", "b")
        )
        == 24 * 4096
    )
    aligned_4k = _mock_st(
        _tlayout([("full", [(f"l.{i}", 27_808) for i in range(30)])], n=2),
        (_spec("full", "full_history", 64),),
        num_host_lcm_blocks=2,
        block_alignment=1,
        register_chunk_bytes=128 << 20,
        host_primary_group_ids=("full",),
    )
    assert (
        aligned_4k.host_lcm_block_bytes == 835_584
        and aligned_4k.register_chunk_bytes % 835_584 == 0
    )
    sub16 = _mock_st(
        _tlayout(
            [
                ("hp", [("m0", 10), ("k0", 64), ("m1", 5), ("k1", 128)]),
                ("dev", [("dm0", 10), ("dk0", 64), ("dm1", 5), ("dk1", 128)]),
            ],
            n=2,
        ),
        (_spec("hp", "full_history", 8), _spec("dev", "state")),
        num_host_lcm_blocks=2,
        block_alignment=1,
        host_primary_group_ids=("hp",),
    )
    assert sub16.host_field_offsets == ((0, 16, 80, 96), (0, 10, 74, 79))
    assert sub16.host_cache_block_bytes == (224, 207)

    # Parent 0 sentinel + 3D strided view address parity + zero_blocks.
    sl = 16 * 64 * 2
    sb = 4 * sl
    st = _mock_st(
        _tlayout(
            [
                ("kda", [("kda_state", 3 * sb - 1024)]),
                ("dsa", [(f"dsa_l{i}", sl) for i in range(4)]),
                ("draft", [("draft_kv", 4096)]),
            ]
        ),
        (
            _spec("kda", "state"),
            _spec("dsa", "full_history", 16),
            _spec("draft", "sliding_window", 16, 16),
        ),
        num_host_lcm_blocks=3,
        host_primary_group_ids=("dsa",),
    )
    assert st.has_null_parent and st.group_packing == (1, 3, 6)
    bp = st.host_buffer.data_ptr()
    for i in range(4):
        v = st.bind_field_pages_view(
            "dsa", f"dsa_l{i}", page_tokens=16, row_shape=(1, 64), dtype=torch.bfloat16
        )
        assert v.shape == (10, 16, 1, 64) and v.stride(0) * 2 == sb and v[0].eq(0).all()
        assert all(
            v[b].data_ptr() == bp + st.host_field_offset(1, b, i) for b in range(1, 10)
        )
    st.field("dsa_l0")[2].fill_(5.0)
    st.zero_blocks({"dsa": [2]})
    assert st.field("dsa_l0")[2].eq(0).all()

    # Cycle-safe multi-group copy_blocks (6-copy cycle).
    cyc = _mock_st(
        _tlayout([("g0", [("g0_f", 8192)]), ("g1", [("g1_f", 4096)])]),
        (_spec("g0", "state"), _spec("g1", "full_history")),
        num_host_lcm_blocks=6,
    )
    orig = torch.randint(
        0,
        256,
        (cyc.host_buffer.numel(),),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(2026),
    )
    cyc.host_buffer.copy_(orig)
    pairs = {"g0": [(1, 2), (3, 4), (4, 5)], "g1": [(3, 1), (4, 5), (9, 6)]}
    exp = orig.clone()
    for gid, pl in pairs.items():
        gi = 0 if gid == "g0" else 1
        nb = cyc.host_cache_block_bytes[gi]
        for s, d in pl:
            o_d, o_s = cyc.host_block_offset(gi, d), cyc.host_block_offset(gi, s)
            exp[o_d : o_d + nb] = orig[o_s : o_s + nb]
    cyc.copy_blocks(pairs)
    assert torch.equal(cyc.host_buffer, exp)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
def test_chunked_registration_numa_and_va_invariant_sleep_wake() -> None:
    dev = torch.device("cuda:0")
    numa = host_memory.host_numa_node(0)
    lb = 128 * 576 * 2
    sb = 4 * 6 * lb
    lay = _tlayout(
        [("kda", [("kda_state", sb)]), ("dsa", [(f"dsa_l{i}", lb) for i in range(6)])]
    )
    with _cuda_st(
        lay,
        (_spec("kda", "state"), _spec("dsa", "full_history", 128)),
        device=dev,
        num_parents=8,
        chunk_bytes=2 * sb,
        host_primary_group_ids=("dsa",),
    ) as st:
        chunks = st.cuda_registration_chunks()
        assert len(chunks) >= 2
        base = st._full_buffer.data_ptr()
        for p in range(9):
            p0 = base + p * st.host_lcm_block_bytes
            assert (
                sum(
                    1
                    for a, s in chunks
                    if a <= p0 and p0 + st.host_lcm_block_bytes <= a + s
                )
                == 1
            )
        if (
            numa is not None
            and (obs := _move_pages_node(st.host_buffer.data_ptr())) >= 0
        ):
            assert obs == numa
        v = st.bind_field_pages_view(
            "dsa", "dsa_l2", page_tokens=128, row_shape=(1, 576), dtype=torch.bfloat16
        )
        ptrs = (st._full_buffer.data_ptr(), st.host_buffer.data_ptr(), v.data_ptr())
        proc = psutil.Process(os.getpid())
        for c in range(2):
            v[1 + c].fill_(3.0 + c)
            rss = proc.memory_info().rss
            assert (
                st.release_physical_pages(synchronized=False)
                and st.cuda_registration_chunks() == ()
            )
            assert proc.memory_info().rss < rss and st.restore_physical_pages()
            assert (
                st._full_buffer.data_ptr(),
                st.host_buffer.data_ptr(),
                v.data_ptr(),
            ) == ptrs
            assert st.host_buffer.is_pinned() and v.is_pinned() and v[0].eq(0).all()
            assert len(st.cuda_registration_chunks()) == len(chunks)


def test_allocator_numa_ranks_rdma_chunks_and_kvstore_warning() -> None:
    tot, avail = 100 << 30, 80 << 30
    alloc = ha_mod.HostDramAllocator(
        device="cpu",
        numa_node=0,
        nprocs_per_node=8,
        ranks_per_numa_node=4,
        register_chunk_bytes=0,
        register_serialize=False,
    )
    with (
        patch.object(ha_mod, "_numa_node_memory_bytes", return_value=(tot, avail)),
        patch.object(ha_mod, "_cgroup_hard_memory_bytes", return_value=None),
    ):
        got, scope = alloc.available_rank_bytes(headroom_bytes=2 << 30)
    assert scope == "NUMA node 0" and got == (
        avail - ha_mod._prefault_reserve_bytes(tot)
    ) // 4 - (2 << 30)
    assert (
        ha_mod.ranks_on_numa_node(0, 4, None) == 4
        and ha_mod.ranks_on_numa_node(0, 1, object()) == 1
    )

    pb, base = 56 << 20, 0x7F00_0000_0000
    assert arena_mod._host_rdma_registration_chunks(base, 10 * pb, pb) == (
        (base, 10 * pb),
    )
    ch = arena_mod._host_rdma_registration_chunks(base, 4000 * pb, pb)
    assert len(ch) > 1 and sum(s for _, s in ch) == 4000 * pb
    assert all(
        0 < s <= (4 << 30) and s % pb == 0 and s % mmap.PAGESIZE == 0 for _, s in ch
    )

    with patch.object(dev_mod.logger, "warning") as warn:
        for sz, rt, src, st_obj in (
            (0, ServerArgs.kvstore_ratio, None, object()),
            (0, 4.0, None, None),
            (0, 4.0, None, object()),
            (128, ServerArgs.kvstore_ratio, None, object()),
            (128, ServerArgs.kvstore_ratio, "kvstore_size", object()),
        ):
            dev_mod._warn_if_unified_host_kvstore_sizing_ignored(
                SimpleNamespace(
                    kvstore_size=sz,
                    kvstore_ratio=rt,
                    _kv_offload_host_gb_source=src,
                ),
                unified_host_storage=st_obj,
            )
    assert warn.call_count == 2
    assert all("Unified Host pool" in c.args[0] for c in warn.call_args_list)
    assert [c.args[1:] for c in warn.call_args_list] == [
        (0, 4.0),
        (128, ServerArgs.kvstore_ratio),
    ]

    # Size-only --kvstore-size normalization is idempotent and emits no ignored-sizing warning.
    size_only_args = ServerArgs(
        model="x",
        enable_kvstore=True,
        kvstore_size=4,
        kv_offload_config=dict(layers=[1], hot_tokens=64, overlap=False),
    )
    expected_gb = 4.0 * 1e9 / float(1 << 30)
    assert math.isclose(size_only_args.kv_offload_config["host_gb"], expected_gb)
    size_only_args.resolve_kv_offload()
    assert math.isclose(size_only_args.kv_offload_config["host_gb"], expected_gb)
    with patch.object(dev_mod.logger, "warning") as warn2:
        dev_mod._warn_if_unified_host_kvstore_sizing_ignored(
            size_only_args, unified_host_storage=object()
        )
    assert warn2.call_count == 0
    with pytest.raises(ValueError, match="Conflicting Host DRAM budgets"):
        ServerArgs(
            model="x",
            enable_kvstore=True,
            kvstore_size=4,
            kv_offload_config=dict(
                layers=[1], hot_tokens=64, host_gb=2.0, overlap=False
            ),
        )


# 2. device.py ordering (#5065 fence, copy partition, async host zero, RestoreOp reset, warmup)


def test_device_ordering_copy_partition_zero_restore_reset_and_warmup() -> None:
    trace, resets = [], []
    pinned_flag = [True]
    l2 = _stub_l2(
        host_primary_group_ids=frozenset({"full_attention"}),
        host_storage=SimpleNamespace(
            host_buffer=SimpleNamespace(is_pinned=lambda: pinned_flag[0]),
            copy_blocks=lambda p: trace.append(("copy_blocks", sorted(p))),
            copy_byte_range_waves=lambda p: (
                trace.append(("copy_byte_range_waves", sorted(p))),
                ([[(0, 32, 16)]], False),
            )[1],
            zero_blocks=lambda i: trace.append(("zero_blocks", sorted(i))),
            block_byte_ranges=lambda i: (
                trace.append(("block_byte_ranges", sorted(i))),
                [(16, 32)],
            )[1],
        ),
        write_stream=_TraceStream("l2.write_stream", trace),
        load_stream=_TraceStream("l2.load_stream", trace),
        submit_write_backs=lambda ops, **kw: trace.append("l2.submit_write_backs"),
        submit_load_backs=lambda ops, **kw: trace.append("l2.submit_load_backs"),
        poll_results=lambda: [],
    )
    off = SimpleNamespace(
        write_stream=_TraceStream("offload.write_stream", trace),
        prefetch_stream=_TraceStream("offload.prefetch_stream", trace),
        reset_requests=lambda s, *, stream=None: (
            trace.append(("offload.reset_requests", s.device.type)),
            resets.append((s, stream)),
        ),
    )
    h = _stub_handle(trace, device="cuda:0", l2=l2, offload=off)
    pz = _stub_plan(pages_to_zero={"full_attention": np.array([1, 2], dtype=np.int32)})

    # Zeroing delegates uniformly through executor.zero_cache_pages -> CacheArena.zero_blocks.
    h.execute(pz, planned=None, cache_ops=())
    assert trace == [
        ("zero_cache_pages", ["full_attention"]),
        "l2.submit_load_backs",
    ]

    # Shared run_unified_host_byte_op: pinned GPU kernel orders companion streams; unpinned or
    # unsupported platform drains GPU and runs CPU fallback.
    op_stream = _TraceStream("default_stream", trace)
    companion = (
        _TraceStream("offload.write_stream", trace),
        _TraceStream("offload.prefetch_stream", trace),
        _TraceStream("l2.write_stream", trace),
        _TraceStream("l2.load_stream", trace),
    )
    ctx_cls = type(
        "_StreamCtx",
        (),
        {
            "__init__": lambda self, s: setattr(self, "s", s),
            "__enter__": lambda self: trace.append(f"with_stream({self.s.name})"),
            "__exit__": lambda self, *a: False,
        },
    )
    trace.clear()
    with (
        _no_host_sync(),
        patch.object(arena_mod, "supports_host_byte_ops", return_value=True),
    ):
        arena_mod.run_unified_host_byte_op(
            l2.host_storage,
            device="cuda:0",
            op_stream=op_stream,
            companion_streams=companion,
            drain_cpu=lambda: trace.append("drain_cpu"),
            gpu_plan=lambda: [(l2.host_storage.host_buffer, [(16, 32)])],
            gpu_apply=lambda _b, r: trace.append(("zero_byte_ranges", r)),
            cpu_apply=lambda: trace.append("cpu_apply"),
            stream_context=ctx_cls,
        )
    assert trace == [
        *[f"default_stream.wait_stream({s.name})" for s in companion],
        "with_stream(default_stream)",
        ("zero_byte_ranges", [(16, 32)]),
        *[f"{s.name}.wait_stream(default_stream)" for s in companion],
    ]
    for supported, is_pinned in ((False, True), (True, False)):
        trace.clear()
        pinned_flag[0] = is_pinned
        with patch.object(arena_mod, "supports_host_byte_ops", return_value=supported):
            arena_mod.run_unified_host_byte_op(
                l2.host_storage,
                device="cuda:0",
                op_stream=op_stream,
                companion_streams=companion,
                drain_cpu=lambda: trace.append("drain_cpu"),
                gpu_plan=lambda: [(l2.host_storage.host_buffer, [(16, 32)])],
                gpu_apply=lambda _b, _r: (_ for _ in ()).throw(
                    AssertionError("must use CPU")
                ),
                cpu_apply=lambda: trace.append("cpu_apply"),
                stream_context=ctx_cls,
            )
        assert trace == ["drain_cpu", "cpu_apply"]
    pinned_flag[0] = True

    # Without cache_ops, mixed Host-primary and Device copies/zeroes delegate in one call each.
    trace.clear()
    pmix = _stub_plan(
        pages_to_copy={
            "kda": np.array([[1, 2]], dtype=np.int32),
            "full_attention": np.array([[1, 2]], dtype=np.int32),
        },
        pages_to_zero={
            "kda": np.array([3], dtype=np.int32),
            "full_attention": np.array([4], dtype=np.int32),
        },
        state_commit_fence=99,
    )
    h.execute(pmix, planned=None, cache_ops=())
    assert trace == [
        ("copy_cache_pages", ["full_attention", "kda"]),
        "event.record(execution_stream)",
        ("zero_cache_pages", ["full_attention", "kda"]),
        "l2.submit_load_backs",
    ]

    # With cache_ops: Host-primary copies precede write-backs so L2 stores cannot overwrite a copy source.
    trace.clear()
    restore = RestoreOp(
        102, "r", 2, 3, 2, (CacheTransfer(0, 2, 2, "", 0),), (HostTier.SNAPSHOT_POOL,)
    )
    h_cpu = _stub_handle(trace, device="cpu", l2=l2, offload=off)
    h_cpu.execute(pmix, planned=None, cache_ops=(restore,))
    assert trace == [
        ("copy_cache_pages", ["full_attention"]),
        "l2.submit_write_backs",
        ("copy_cache_pages", ["kda"]),
        "event.record(execution_stream)",
        ("zero_cache_pages", ["full_attention", "kda"]),
        ("offload.reset_requests", "cpu"),
        "default_stream.wait_stream(execution_stream)",
        "l2.submit_load_backs",
    ]
    assert [int(e.op_id) for e in h_cpu.poll_cache_results()] == [99] and resets[0][
        0
    ].tolist() == [3]

    # host_compacted_request_slots triggers offload.reset_requests even without RestoreOp.
    resets.clear()
    trace.clear()
    h_cpu.execute(
        _stub_plan(host_compacted_request_slots=(4, 0, 2, 4)),
        planned=None,
        cache_ops=(),
    )
    assert [r[0].tolist() for r in resets] == [[2, 4]]

    # With SnapshotOp cache_ops: Host-primary copies precede write-backs and Device copies follow.
    snap = SnapshotOp(
        101, "r", 2, 3, 2, (CacheTransfer(0, 1, 1, "", 0),), source_pinned=False
    )
    pcopy = _stub_plan(
        pages_to_copy={
            "kda": np.array([[1, 2]], dtype=np.int32),
            "full_attention": np.array([[1, 2]], dtype=np.int32),
        },
        state_commit_fence=77,
    )
    trace.clear()
    h.execute(pcopy, planned=None, cache_ops=(snap,))
    assert trace[:3] == [
        ("copy_cache_pages", ["full_attention"]),
        "l2.submit_write_backs",
        ("copy_cache_pages", ["kda"]),
    ]

    # Registry-backed platform gating respects Platform.override (cache keyed on PlatformInfo).
    from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo

    def _plat(vendor: str, major: int, minor: int) -> PlatformInfo:
        return PlatformInfo(
            vendor=vendor,
            arch_version=ArchVersion(major, minor),
            device_name=f"{vendor}-{major}.{minor}",
            device_count=1,
            total_memory=1 << 30,
            memory_bandwidth=1000.0,
            sm_count=132,
            max_threads_per_sm=2048,
            max_shared_memory_per_sm=228 * 1024,
        )

    assert not kvcache_ops.supports_host_byte_ops("cpu")
    try:
        for plat, exp in (
            (_plat("nvidia", 9, 0), True),
            (_plat("amd", 9, 5), False),
            (_plat("nvidia", 8, 0), False),
        ):
            Platform.override(plat)
            assert kvcache_ops.supports_host_byte_ops("cuda:0") is exp
    finally:
        Platform.reset()

    # Pinned non-blocking RestoreOp offload.reset_requests under strict_no_host_sync on CUDA.
    if CUDA_AVAILABLE:
        torch.tensor([0, 1], dtype=torch.int64, pin_memory=True).to(
            "cuda:0", non_blocking=True
        )
        torch.cuda.synchronize()
        cap, es = [], torch.cuda.Stream()
        off_c = SimpleNamespace(
            write_stream=torch.cuda.Stream(),
            prefetch_stream=torch.cuda.Stream(),
            reset_requests=lambda s, *, stream=None: (
                cap.append(s) if stream is es and s.device.type == "cuda" else None
            ),
        )
        ex_c = SimpleNamespace(
            device="cuda:0",
            device_module=torch.cuda,
            execution_stream=es,
            default_stream=torch.cuda.Stream(),
            token_to_kv_pool=SimpleNamespace(arena=_stub_arena(offload=off_c)),
            attn_backend=None,
            complete_pending_drafting=lambda: None,
            copy_cache_pages=lambda _c: None,
            zero_cache_pages=lambda _p: None,
        )
        l2_c = _stub_l2(
            submit_write_backs=lambda *a, **k: None,
            submit_load_backs=lambda *a, **k: None,
        )
        with _no_host_sync():
            dev_mod.DeviceHandle(
                ex_c, host_cache_executor=l2_c, fence_l2_transfers_before_forward=False
            ).execute(_stub_plan(), planned=None, cache_ops=(restore,))
        torch.cuda.synchronize()
        assert len(cap) == 1 and cap[0].cpu().tolist() == [3]

    # ModelExecutor warmup delegates Parent-0 host byte-op warmup to HostCacheStorage.
    calls, noop = [], lambda *a, **kw: None
    w_storage = SimpleNamespace(
        host_primary_group_ids=("full_attention",),
        has_null_parent=True,
        _full_buffer=SimpleNamespace(is_pinned=lambda: True, data_ptr=lambda: 0x100000),
        host_buffer=SimpleNamespace(data_ptr=lambda: 0x104000),
        host_lcm_block_bytes=16384,
        host_cache_block_bytes=(4096, 1024),
    )
    w_storage.warmup_host_byte_ops = lambda device: (
        hs_mod.HostCacheStorage.warmup_host_byte_ops(w_storage, device)
    )
    w_ar = _stub_arena(
        unified_host_storage=w_storage,
        runtime_contract=SimpleNamespace(
            group_page_counts={"dsa_index": 8, "full_attention": 32},
            group_specs=(
                SimpleNamespace(group_id="dsa_index"),
                SimpleNamespace(group_id="full_attention"),
            ),
        ),
        copy_blocks=lambda p: calls.append(("copy", sorted(p))),
        zero_blocks=lambda p: calls.append(("zero", sorted(p))),
    )
    st_ex = SimpleNamespace(
        device="cuda:0",
        config=SimpleNamespace(decode_only_attention=True, prefill_only=True),
        token_to_kv_pool=SimpleNamespace(arena=w_ar),
        draft_token_to_kv_pool=None,
        drafter=None,
        input_buffers=SimpleNamespace(
            state_write_padding_pool_index=0, input_lengths_buf=[0], warmup_kernels=noop
        ),
        runtime_states=SimpleNamespace(
            valid_cache_lengths=None,
            ngram_accepted_tokens=None,
            warmup_admission_kernels=noop,
            apply_stop_conditions=noop,
        ),
        sampling_backend=SimpleNamespace(warmup_sampling_offsets=noop),
    )
    with (
        patch.object(kvcache_ops, "supports_host_byte_ops", return_value=True),
        patch.object(
            kvcache_ops,
            "zero_byte_ranges",
            side_effect=lambda _b, r, *, device: calls.append(
                ("zero_byte_ranges", r, device)
            ),
        ),
        patch.object(
            kvcache_ops,
            "copy_byte_ranges",
            side_effect=lambda _b, r, *, device: calls.append(
                ("copy_byte_ranges", r, device)
            ),
        ),
        patch.object(me_mod, "expand_block_table_rows", noop),
        patch.object(me_mod, "advance_accepted_frontier", noop),
        patch.object(torch, "tensor", return_value=SimpleNamespace()),
        patch.object(torch, "zeros", return_value=SimpleNamespace()),
        patch.object(
            torch, "ones", return_value=SimpleNamespace(clone=lambda: SimpleNamespace())
        ),
        patch.object(torch, "full", return_value=SimpleNamespace()),
    ):
        me_mod.ModelExecutor._warmup_runtime_and_scheduler_kernels(st_ex)
    assert calls == [
        ("copy", ["dsa_index"]),
        ("zero", ["dsa_index"]),
        ("copy_byte_ranges", [(0, 16, 16)], "cuda:0"),
        ("zero_byte_ranges", [(0, 16384)], "cuda:0"),
    ]
    calls.clear()
    with (
        patch.object(kvcache_ops, "supports_host_byte_ops", return_value=True),
        patch.object(
            kvcache_ops,
            "zero_byte_ranges",
            side_effect=lambda _b, r, *, device: calls.append(
                ("zero_byte_ranges", r, device)
            ),
        ),
        patch.object(
            kvcache_ops,
            "copy_byte_ranges",
            side_effect=lambda _b, r, *, device: calls.append(
                ("copy_byte_ranges", r, device)
            ),
        ),
    ):
        me_mod.ModelExecutor.warm_unified_host_zero_kernel(st_ex)
    assert calls == [
        ("copy_byte_ranges", [(0, 16, 16)], "cuda:0"),
        ("zero_byte_ranges", [(0, 16384)], "cuda:0"),
    ]


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_cuda_real_async_host_zero_and_arena_block_partition() -> None:
    with _hybrid_arena() as arena:
        st = arena.unified_host_storage
        assert st is not None
        kf, f1, f2 = (
            arena.field("layer.0.recurrent_state"),
            st.field("layer.1.latent_kv"),
            st.field("layer.2.latent_kv"),
        )
        kf[1].fill_(3.0)
        kf[2].fill_(5.0)
        f1[1].fill_(1.5)
        f2[1].fill_(2.5)
        f1[2].fill_(7.5)
        f2[2].fill_(8.5)
        torch.cuda.synchronize()
        ds = torch.cuda.default_stream("cuda:0")
        l2 = _stub_l2(
            host_primary_group_ids=frozenset({"full_attention"}),
            host_storage=st,
            write_stream=torch.cuda.Stream(),
            load_stream=torch.cuda.Stream(),
            submit_write_backs=lambda *a, **k: None,
            submit_load_backs=lambda *a, **k: None,
        )
        arena.bind_host_cache_executor(l2)
        es = torch.cuda.Stream()
        ex = SimpleNamespace(
            device="cuda:0",
            device_module=torch.cuda,
            execution_stream=es,
            default_stream=ds,
            token_to_kv_pool=SimpleNamespace(arena=arena),
            attn_backend=None,
            complete_pending_drafting=lambda: None,
            copy_cache_pages=lambda c: (
                ds.wait_stream(es),
                arena.copy_blocks(c),
                es.wait_stream(ds),
            ),
            zero_cache_pages=lambda p: (ds.wait_stream(es), arena.zero_blocks(p)),
        )
        dh = dev_mod.DeviceHandle(
            ex, host_cache_executor=l2, fence_l2_transfers_before_forward=False
        )
        dh.execute(
            _stub_plan(pages_to_zero={"full_attention": np.array([4], dtype=np.int32)}),
            planned=None,
            cache_ops=(),
        )
        ds.synchronize()
        with _no_host_sync():
            dh.execute(
                _stub_plan(
                    pages_to_zero={"full_attention": np.array([1], dtype=np.int32)}
                ),
                planned=None,
                cache_ops=(),
            )
        ds.synchronize()
        assert f1[1].eq(0).all() and f2[1].eq(0).all() and f1[2].eq(7.5).all()

        arena.zero_blocks({"kda_state": np.array([1], dtype=np.int32)})
        arena.copy_blocks({"full_attention": np.array([[2, 3]], dtype=np.int32)})
        arena.copy_blocks({"full_attention": np.array([[2, 0]], dtype=np.int32)})
        torch.cuda.synchronize()
        assert (
            kf[1].eq(0).all()
            and f1[3].eq(7.5).all()
            and f2[3].eq(8.5).all()
            and f1[0].eq(7.5).all()
        )
        arena.zero_blocks(
            {
                "kda_state": np.array([2], dtype=np.int32),
                "full_attention": np.array([0, 3], dtype=np.int32),
            }
        )
        torch.cuda.synchronize()
        assert (
            kf[2].eq(0).all()
            and f1[0].eq(0).all()
            and f1[3].eq(0).all()
            and f1[2].eq(7.5).all()
        )


# 3. CacheArena: sleep/wake ownership, memory saver guard, cross-stream sync, int32 cap


def test_unified_host_sleep_wake_ownership_and_memory_saver_guard() -> None:
    def _harness(*, l2_on: bool, rel_sleep: bool):
        tr, st = [], {"rel": False}

        class _FakeBacking:
            def __init__(self) -> None:
                self._state = "pinned"

            def release(self, *, synchronized=False) -> bool:
                if st["rel"]:
                    return False
                st["rel"] = True
                self._state = "released"
                tr.append(("backing.release", synchronized))
                return True

            def restore(self) -> bool:
                if not st["rel"]:
                    return False
                st["rel"] = False
                self._state = "pinned"
                tr.append("backing.restore")
                return True

        backing = _FakeBacking()

        class _FakeSleep:
            def release(self) -> None:
                backing.release(synchronized=True)

            def restore(self) -> None:
                backing.restore()

        def _rel(*, synchronized=False):
            st["rel"] = True
            backing._state = "released"
            tr.append(("arena.release_host_storage", synchronized))

        def _res():
            if st["rel"]:
                st["rel"] = False
                backing._state = "pinned"
                return {"unified_host_storage"}
            return set()

        ar = _stub_arena(
            offload=None,
            unified_host_storage=SimpleNamespace(_registered_backing=backing),
            synchronize=lambda: tr.append("arena.synchronize"),
            release_host_storage=_rel,
            restore_host_storage=_res,
        )
        pl = SimpleNamespace(
            arena=ar,
            clear_kv_buffers=lambda *, freshly_restored_host_regions=frozenset(): (
                tr.append(("pool.clear", sorted(freshly_restored_host_regions)))
            ),
        )
        l2 = _stub_l2(
            l2_tier_enabled=l2_on,
            release_host_cache_on_sleep=rel_sleep,
            write_stream=_TraceStream("l2.write_stream", tr),
            load_stream=_TraceStream("l2.load_stream", tr),
        )
        h = _stub_handle(
            tr,
            l2=l2,
            host_cache_sleep=_FakeSleep() if rel_sleep else None,
            kv_transfer=_StubPeer(tr),
            pool=pl,
        )
        h._external_weight_controllers = lambda: [
            SimpleNamespace(
                release_storage=lambda *, backup: tr.append(("wc.release", backup)),
                resume_storage=lambda *, backup: tr.append(("wc.resume", backup)),
            )
        ]
        ad = SimpleNamespace(
            pause=lambda *, tag: tr.append(("pause", tag)),
            resume=lambda *, tag: tr.append(("resume", tag)),
        )
        return h, st, ad, tr

    for rf in (False, True):
        h, st, _, tr = _harness(l2_on=True, rel_sleep=rf)
        h.prepare_kv_release()
        assert not st["rel"] and h.before_kv_resume() == set()
        h.rollback_kv_resume_host()
        assert not st["rel"]
        h.finish_kv_resume(
            synchronize_before_registration=False, freshly_restored_host_regions=set()
        )
        assert ("pool.clear", ["unified_host_storage"]) in tr

    h, st, ad, tr = _harness(l2_on=True, rel_sleep=True)
    h.prepare_kv_release()
    h.release_weights(ad)
    assert st["rel"] and tr.index("peer.deregister") < tr.index(
        ("backing.release", True)
    ) < tr.index(("wc.release", True))
    h.resume_weights(ad)
    assert not st["rel"] and tr.index(("wc.resume", True)) < tr.index("backing.restore")
    assert h.before_kv_resume() == set()
    h.finish_kv_resume(
        synchronize_before_registration=False, freshly_restored_host_regions=set()
    )
    assert ("pool.clear", ["unified_host_storage"]) in tr

    h, st, _, tr = _harness(l2_on=False, rel_sleep=False)
    h.prepare_kv_release()
    assert st["rel"] and tr.index("l2.write_stream.synchronize") < tr.index(
        "peer.deregister"
    ) < tr.index(("arena.release_host_storage", True))
    assert h.before_kv_resume() == {"unified_host_storage"} and not st["rel"]
    h.rollback_kv_resume_host()
    assert st["rel"] and h.before_kv_resume() == {"unified_host_storage"}

    # HostCacheExecutor tracks pre-allocated registered host_storage in sleep_buffers.
    lay, sp = (
        _tlayout([("kda", [("l0.kda", 0, 4096)])], n=4),
        (_spec("kda", "state", 16),),
    )
    ust = _mock_st(lay, sp, num_host_lcm_blocks=3, reserve_null_parent=True)
    sentinel_backing = SimpleNamespace(_state="pinned")
    ust._registered_backing = sentinel_backing
    with _fake_exec_env():
        ex_sleep = _make_ex(
            _stub_pool(lay, sp),
            l2_tier=True,
            host_storage=ust,
            release_host_cache_on_sleep=True,
            unified_snapshot_storage=False,
        )
    assert ex_sleep.sleep_buffers is not None and ex_sleep.sleep_buffers._buffers == [
        sentinel_backing
    ]

    common = dict(
        model="x",
        disaggregation_mode="null",
        enable_memory_saver=True,
        weight_memory_policy="cpu_backup",
        enable_kvstore=True,
        kv_offload_config=dict(
            layers=[1, 3], hot_tokens=4096, host_gb=1.5, overlap=True
        ),
    )
    with pytest.raises(ValueError, match="kvstore-storage-backend"):
        ServerArgs(**common, kvstore_storage_backend="mooncake")
    assert ServerArgs(**common).enable_memory_saver

    # Weights-only sleep fails closed when PD transfer is live and unified HostPool
    # is tracked in HostCacheSleep before KV release.
    class _WeightMemStub:
        policy = "cpu_backup"

        def __init__(self, *, kv_released: bool) -> None:
            self.kv_released = kv_released

        def mark_kv_released(self) -> None:
            self.kv_released = True

        def release(self, op) -> None:
            op()

    class _TrackedBacking:
        def __init__(self) -> None:
            self._state = "pinned"
            self.released = False

        def release(self, *, synchronized: bool = False) -> bool:
            del synchronized
            self.released = True
            self._state = "released"
            return True

    class _UnifiedStorageHolder:
        def __init__(self, backing) -> None:
            self._registered_backing = backing

    class _AdapterStub:
        def pause(self, *, tag: str) -> None:
            del tag

        def resume(self, *, tag: str) -> None:
            del tag

    class _PoolHolder:
        def __init__(self, arena) -> None:
            self.arena = arena

    pd_trace: list = []
    tracked_backing = _TrackedBacking()
    sleep_mgr = ha_mod.HostCacheSleep(None)
    sleep_mgr.track(tracked_backing)
    assert sleep_mgr.tracks(tracked_backing)
    guard_arena = _stub_arena(
        unified_host_storage=_UnifiedStorageHolder(tracked_backing),
        synchronize=lambda: None,
        release_host_storage=lambda *, synchronized=False: None,
    )
    weight_mem = _WeightMemStub(kv_released=False)
    pd_handle = _stub_handle(
        pd_trace,
        l2=_stub_l2(
            l2_tier_enabled=True,
            release_host_cache_on_sleep=True,
            write_stream=_TraceStream("l2.w", pd_trace),
            load_stream=_TraceStream("l2.l", pd_trace),
        ),
        host_cache_sleep=sleep_mgr,
        kv_transfer=_StubPeer(pd_trace),
        pool=_PoolHolder(guard_arena),
        weight_memory=weight_mem,
    )
    with pytest.raises(RuntimeError, match="Release KV before releasing weights"):
        pd_handle.release_weights(_AdapterStub())
    assert not tracked_backing.released
    pd_handle.prepare_kv_release()
    assert weight_mem.kv_released
    pd_handle.release_weights(_AdapterStub())
    assert tracked_backing.released

    # ServerArgs exclusivity for unified HostPool and non-retracting role reset.
    uhp_base = dict(
        model="x",
        enable_kvstore=True,
        kv_offload_config=dict(
            layers=[1],
            hot_tokens=64,
            host_gb=1.0,
            overlap=False,
            independent_host_groups=True,
        ),
    )
    with pytest.raises(ValueError, match="--kvstore-huffman-config"):
        ServerArgs(**uhp_base, kvstore_huffman_config="{}")
    with pytest.raises(ValueError, match="--prefix-cache-evict-policy gds"):
        ServerArgs(
            **uhp_base,
            prefix_cache_evict_policy="gds",
            prefix_cache_gds_prefill_cost=[1.0, 0.0],
        )
    with pytest.raises(ValueError, match="--kvstore-evict-tail-checkpoints-first"):
        ServerArgs(
            **uhp_base,
            kvstore_write_policy="write_back",
            kvstore_evict_tail_checkpoints_first=True,
        )
    prefill_args = ServerArgs(
        model="x",
        disaggregation_mode="prefill",
        retraction_snapshot_max_requests=4,
    )
    assert (
        prefill_args.retraction_snapshot_max_requests == 0
        and prefill_args._retraction_snapshot_max_requests_explicit is False
    )


def test_arena_cross_stream_sync_numa_ranks_and_int32_clamping() -> None:
    tr = []
    cur = _TraceStream("cur", tr)

    class _L2Stub:
        def __init__(self) -> None:
            self.write_stream, self.load_stream = (
                _TraceStream("l2.w", tr),
                _TraceStream("l2.l", tr),
            )

    st = SimpleNamespace(
        has_null_parent=True,
        host_lcm_block_bytes=64,
        host_cache_block_bytes=(64,),
        _group_index_by_id={"full": 0},
        host_buffer=SimpleNamespace(is_pinned=lambda: True),
        _full_buffer=SimpleNamespace(is_pinned=lambda: True),
        block_byte_ranges=lambda _b: [(64, 64)],
        copy_byte_range_waves=lambda _p: ([[(64, 128, 64)]], False),
        zero_blocks=lambda b: tr.append(("cpu.zero", list(b))),
        copy_blocks=lambda p: tr.append(("cpu.copy", list(p))),
    )
    ar = arena_mod.CacheArena.__new__(arena_mod.CacheArena)
    ar.device, ar.unified_host_storage, ar._host_cache_executor_ref = "cuda:0", st, None
    ow, op = _TraceStream("off.w", tr), _TraceStream("off.p", tr)
    ar.offload = SimpleNamespace(
        write_stream=ow,
        prefetch_stream=op,
        synchronize=lambda: (ow.synchronize(), op.synchronize()),
    )
    l2 = _L2Stub()
    ar.bind_host_cache_executor(l2)
    streams = ("off.w", "off.p", "l2.w", "l2.l")
    drains = ["cur.synchronize", *(f"{s}.synchronize" for s in streams)]

    with (
        patch.object(arena_mod, "supports_host_byte_ops", return_value=True),
        patch.object(torch.cuda, "current_stream", return_value=cur),
        patch.object(
            arena_mod,
            "zero_byte_ranges",
            side_effect=lambda _b, r, *, device: tr.append(("cute.zero", r, device)),
        ),
        patch.object(
            arena_mod,
            "copy_byte_ranges",
            side_effect=lambda _b, w, *, device: tr.append(("cute.copy", w, device)),
        ),
    ):
        ar._zero_unified_host_blocks(st, {"full": np.array([2], dtype=np.int32)})
        assert tr == [
            *[f"cur.wait_stream({s})" for s in streams],
            ("cute.zero", [(64, 64)], "cuda:0"),
            *[f"{s}.wait_stream(cur)" for s in streams],
        ]
        tr.clear()
        ar._zero_unified_host_blocks(
            st, {"full": np.array([2], dtype=np.int32)}, sync_l2_streams=False
        )
        assert tr == [
            "cur.wait_stream(off.w)",
            "cur.wait_stream(off.p)",
            ("cute.zero", [(64, 64)], "cuda:0"),
            "off.w.wait_stream(cur)",
            "off.p.wait_stream(cur)",
            "l2.w.wait_stream(cur)",
        ]
        tr.clear()
        ar._copy_unified_host_blocks(st, {"full": np.array([[1, 2]], dtype=np.int32)})
        assert tr == [
            *[f"cur.wait_stream({s})" for s in streams],
            ("cute.copy", [(64, 128, 64)], "cuda:0"),
            *[f"{s}.wait_stream(cur)" for s in streams],
        ]
    with (
        patch.object(arena_mod, "supports_host_byte_ops", return_value=False),
        patch.object(torch.cuda, "current_stream", return_value=cur),
    ):
        tr.clear()
        ar._zero_unified_host_blocks(st, {"full": np.array([2], dtype=np.int32)})
        assert tr == [*drains, ("cpu.zero", ["full"])]
        tr.clear()
        ar._zero_unified_host_blocks(
            st, {"full": np.array([2], dtype=np.int32)}, sync_l2_streams=False
        )
        assert tr == [
            "cur.synchronize",
            "off.w.synchronize",
            "off.p.synchronize",
            ("cpu.zero", ["full"]),
        ]
        tr.clear()
        ar._copy_unified_host_blocks(st, {"full": np.array([[1, 2]], dtype=np.int32)})
        assert tr == [*drains, ("cpu.copy", ["full"])]
    del l2
    gc.collect()
    assert ar._bound_host_cache_executor() is None

    # ModelExecutor.zero_cache_pages forwards sync_l2_streams=False to real CachePool.
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool

    recorded_zero: list[tuple[dict[str, list[int]], bool]] = []

    class _RecordingCachePool(CachePool):
        requires_page_zeroing = True

        def __init__(self) -> None:
            self.arena = ar

        def zero_new_blocks(
            self,
            new_page_ids,
            *,
            sync_l2_streams: bool = True,
        ) -> None:
            recorded_zero.append(
                (
                    {k: [int(x) for x in v] for k, v in new_page_ids.items()},
                    sync_l2_streams,
                )
            )

        def get_key_buffer(self, layer_id: int) -> torch.Tensor:
            raise NotImplementedError

        def get_value_buffer(self, layer_id: int) -> torch.Tensor:
            raise NotImplementedError

        def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
            raise NotImplementedError

        def set_kv_buffer(self, layer, loc, cache_k, cache_v) -> None:
            raise NotImplementedError

    class _GroupSpecStub:
        def __init__(self, group_id: str) -> None:
            self.group_id = group_id
            self.shard_count = 1

    class _ContractStub:
        def __init__(self) -> None:
            self.group_specs = (_GroupSpecStub("full"),)
            self.virtual_block_counts = {"full": 16}

    class _NullStream:
        def wait_stream(self, _other) -> None:
            pass

    class _ZeroExecutorStub:
        def __init__(self) -> None:
            self.token_to_kv_pool = _RecordingCachePool()
            self.draft_token_to_kv_pool = None
            self.device = "cpu"
            self.default_stream = _NullStream()
            self.execution_stream = _NullStream()
            self._cache_runtime_contract = _ContractStub()
            self._cache_kvp_rank = 0

    me_mod.ModelExecutor.zero_cache_pages(_ZeroExecutorStub(), {"full": [2, 5]})
    assert recorded_zero == [({"full": [2, 5]}, False)]

    # Non-CPU HostDramAllocator with register_chunk_bytes=0 accounts for pinned_host_bytes.
    gpu_alloc = ha_mod.HostDramAllocator(
        device="cuda:0",
        numa_node=None,
        register_chunk_bytes=0,
        register_serialize=False,
    )
    with (
        patch.object(
            gpu_alloc, "available_rank_bytes", return_value=(16 << 20, "host")
        ),
        patch.object(lanes_mod, "_pinned_rounding_limit_bytes", return_value=None),
    ):
        # 6 MiB budget with 512 KiB blocks: power-of-two pinned rounding caps total
        # (including 4095 B alignment padding) at 4 MiB -> 7 total = 6 live parents.
        pinned_budget = gpu_alloc.resolve_num_lcm_blocks(
            lcm_block_bytes=512 << 10,
            explicit_budget_bytes=6 << 20,
            headroom_bytes=0,
            reserve_null_parent=True,
            max_packing=1,
        )
        assert pinned_budget.num_host_lcm_blocks == 6
        assert pinned_budget.allocated_bytes == 4 << 20

    # int32 max_packing cap + shard_count packing + ranks_per_numa + token_capacity clamp.
    alloc = ha_mod.HostDramAllocator(
        device="cpu", numa_node=None, register_chunk_bytes=0, register_serialize=False
    )
    with patch.object(alloc, "available_rank_bytes", return_value=(1 << 50, "host")):
        for mp_v in (1, 7, 164):
            b = alloc.resolve_num_lcm_blocks(
                lcm_block_bytes=4096,
                explicit_budget_bytes=1 << 48,
                headroom_bytes=0,
                reserve_null_parent=True,
                max_packing=mp_v,
            )
            assert b.num_host_lcm_blocks == ((1 << 31) - 2) // mp_v
    P = 64
    page_bytes = max(8192, mmap.PAGESIZE)
    cols = page_bytes // (P * 2)
    idx_cols = cols // 4
    specs = (
        _spec("full_attention", "full_history", P),
        _spec("sharded_index", "sliding_window", P, 128, shard_count=8),
    )
    plan = plan_mod.pack(
        (
            (
                specs[0],
                (
                    plan_mod.CacheFieldSpec(
                        "layer.0.kv",
                        "host.layer.0.kv",
                        (P, cols),
                        "bfloat16",
                        exact_page_stride=True,
                    ),
                ),
            ),
            (
                specs[1],
                (
                    plan_mod.CacheFieldSpec(
                        "layer.1.idx", "shared", (P, idx_cols), "bfloat16"
                    ),
                ),
            ),
        ),
        prefix_granularity=P,
        cache_blocks_per_lcm_block={"full_attention": 1, "sharded_index": 4},
        max_padding_fraction=2.0,
    ).bind(20, independent_group_page_counts={"full_attention": 3})
    off = KVOffloadPolicy(
        field_ids=("layer.0.kv",),
        hot_tokens=64,
        reserved_tokens=16,
        topk=32,
        queries=1,
        host_budget_bytes=3 * page_bytes,
        overlap=False,
        cyclic_tokens=16,
        selection_consumers=(("layer.0.kv", "layer.0.kv"),),
        independent_group_ids=("full_attention",),
        require_registered_host=False,
    ).bind(request_slots=4, device_rows=320, require_registered_host=False)
    rec, orig_r = [], ha_mod.HostDramAllocator.resolve_num_lcm_blocks
    with (
        patch.object(ha_mod, "ranks_on_numa_node", return_value=4) as mr,
        patch.object(
            ha_mod.HostDramAllocator,
            "resolve_num_lcm_blocks",
            lambda s, **kw: (
                rec.append((kw["max_packing"], s.ranks_per_numa_node)),
                orig_r(s, **kw),
            )[1],
        ),
        patch.object(arena_mod, "SparseKVOffload", _CpuOffStub),
        _mock_alloc(zero=True),
    ):
        a = arena_mod.CacheArena(
            plan,
            "cpu",
            cache_group_specs=specs,
            token_capacity=32768,
            storage_plan=st_mod.plan_cache_storage(
                plan, specs, offload=off, device="cpu"
            ),
            host_headroom_bytes=0,
            nprocs_per_node=8,
        )
    assert (
        mr.call_count == 1
        and rec == [(32, 4)]
        and a.unified_host_storage.num_host_lcm_blocks == 2
        and a.runtime_contract.token_capacity == 128
    )


# 4. layout.py & l2/executor.py contracts, reserves, pure-DMA fencing, round-trip


def test_layout_combine_coupled_rejection_and_all_independent_zero_reserve() -> None:
    b0, b1, b2 = object(), object(), object()
    tl = _tlayout(
        [
            ("kda", [("l0.kda", 0, 128, 4096, 4096)]),
            ("dsa", [("l1.dsa", 1, 256, 1024, 1024)]),
        ],
        n=8,
        pack=(1, 4),
        bufs=(b0, b1),
    )
    dl = _tlayout(
        [("swa", [("l2.k", 0, 512, 2048, 2048), ("l2.v", 1, 0, 2048, 2048)])],
        n=8,
        pack=(2,),
        bufs=(b1, b2),
        cons=(("l2.k", "l2.v"),),
    )
    comb = lay_mod.combine_cache_transfer_layouts(
        tl, dl, group_ids=("kda", "dsa", "swa")
    )
    assert comb.buffers == (b0, b1, b2) and [
        f.device_buffer_index for g in comb.groups for f in g.fields
    ] == [0, 1, 1, 2]
    with pytest.raises(ValueError, match="share one arena"):
        lay_mod.combine_cache_transfer_layouts(
            tl,
            _tlayout([("swa", [("l2.k", 0, 2048)])], n=8, pack=(2,), bufs=(object(),)),
        )

    # Coupled offload mixed-storage fail-fast + default snapshots off.
    sp = _spec("full_attention", "full_history", 16)
    cp = plan_mod.pack(
        (
            (
                sp,
                (
                    plan_mod.CacheFieldSpec("l0", "shared", (16, 64), "bfloat16"),
                    plan_mod.CacheFieldSpec(
                        "l1", "host.l1", (16, 64), "bfloat16", exact_page_stride=True
                    ),
                ),
            ),
        ),
        prefix_granularity=16,
    ).bind(4)
    co = KVOffloadPolicy(
        field_ids=("l1",),
        hot_tokens=64,
        reserved_tokens=8,
        topk=16,
        queries=1,
        host_budget_bytes=1 << 20,
        overlap=False,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=(),
        require_registered_host=False,
    ).bind(request_slots=4, device_rows=288, require_registered_host=False)
    csp = st_mod.plan_cache_storage(cp, (sp,), offload=co, device="cpu")
    dr = next(r for r in csp.regions if r.placement == "device")
    with pytest.raises(
        ValueError, match="coupled offload group 'full_attention' mixes"
    ):
        lay_mod.layout_from_storage_regions(
            cp,
            csp,
            {dr.region_id: torch.zeros(dr.size_bytes, dtype=torch.uint8)},
            consumers=(("l0",), ("l1",)),
            group_ids=("full_attention",),
        )
    assert ServerArgs(
        model="x",
        disaggregation_mode="decode",
        enable_kvstore=False,
        kv_offload_config=dict(layers=[1], hot_tokens=64, host_gb=1.0, overlap=False),
    ).retraction_snapshot_pool_disabled

    # All-independent zero-Device-history recipe: buffers=(), allocates unified Host storage cleanly & reserve == 0.
    isp = _spec("full_attention", "full_history", 64)
    page_bytes = max(8192, mmap.PAGESIZE)
    cols = page_bytes // (64 * 2)
    ip = plan_mod.pack(
        (
            (
                isp,
                (
                    plan_mod.CacheFieldSpec(
                        "l0", "host.l0", (64, cols), "bfloat16", exact_page_stride=True
                    ),
                ),
            ),
        ),
        prefix_granularity=64,
    ).bind(4, independent_group_page_counts={"full_attention": 5})
    ioff = KVOffloadPolicy(
        field_ids=("l0",),
        hot_tokens=64,
        reserved_tokens=16,
        topk=16,
        queries=1,
        host_budget_bytes=5 * page_bytes,
        overlap=False,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=("full_attention",),
        require_registered_host=False,
    ).bind(request_slots=4, device_rows=320, require_registered_host=False)
    isp_plan = st_mod.plan_cache_storage(ip, (isp,), offload=ioff, device="cpu")
    assert isp_plan.device_history_bytes == 0
    with (
        patch.object(arena_mod, "SparseKVOffload", _CpuOffStub),
        _mock_alloc(zero=True),
    ):
        ar = arena_mod.CacheArena(
            ip,
            "cpu",
            cache_group_specs=(isp,),
            storage_plan=isp_plan,
            host_headroom_bytes=0,
        )
    assert ar.regions == {} and ar.unified_host_storage.num_host_lcm_blocks == 4
    pv = _ArenaPoolView(ar)
    lay = pv.cache_transfer_layout()
    assert lay.buffers == () and lay.groups[0].host_primary is True
    with pytest.raises(ValueError, match="at least one device buffer"):
        lanes_mod.build_transfer_geometry(
            lay, ar.unified_host_storage, io_backend="direct"
        )
    sreq = RetractionPoolRequest(0.0, None, 4, 0)
    with _fake_exec_env():
        ex = _make_ex(
            pv,
            l2_tier=False,
            snapshot_pool=sreq,
            slot_state_exporters=(_SlotExp(),),
            host_storage=ar.unified_host_storage,
            unified_snapshot_storage=True,
        )
    assert (
        ex.host_primary_group_ids == frozenset({"full_attention"})
        and ex._transfer_geometry is None
    )
    assert all(
        dev_mod._compute_retraction_parent_reserve(
            host_cache_executor=ex, snapshot_pool=sreq, l2_tier=f
        )
        == 0
        for f in (False, True)
    )

    # Recipe returning empty independent_group_ids disables derived snapshots,
    # while rejecting explicit --retraction-snapshot-max-requests or forced retraction.
    coupled_contract = SimpleNamespace(
        group_specs=(isp,),
        prefix_granularity=64,
        independent_group_ids=frozenset(),
    )
    coupled_kw = dict(
        host_group_packing={},
        max_batch_size=4,
        max_resident_requests=4,
        max_context_len=256,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        has_unified_host_storage=False,
    )
    derived_args = ServerArgs(
        model="x",
        disaggregation_mode="decode",
        max_num_seqs=4,
        enable_kvstore=False,
        kv_offload_config=dict(
            layers=[1],
            hot_tokens=64,
            host_gb=1.0,
            overlap=False,
            independent_host_groups=True,
        ),
    )
    assert (
        not derived_args._retraction_snapshot_max_requests_explicit
        and derived_args.retraction_snapshot_max_requests > 0
    )
    coupled_req = dev_mod._retraction_pool_request(
        derived_args, coupled_contract, **coupled_kw
    )
    assert coupled_req.disabled and coupled_req.max_retracted_requests == 0

    explicit_args = ServerArgs(
        model="x",
        disaggregation_mode="decode",
        max_num_seqs=4,
        enable_kvstore=False,
        retraction_snapshot_max_requests=4,
        kv_offload_config=dict(
            layers=[1],
            hot_tokens=64,
            host_gb=1.0,
            overlap=False,
            independent_host_groups=True,
        ),
    )
    assert explicit_args._retraction_snapshot_max_requests_explicit is True
    with pytest.raises(ValueError, match="coupled KV offloading"):
        dev_mod._retraction_pool_request(explicit_args, coupled_contract, **coupled_kw)

    derived_args.debug_force_retraction_interval = 2
    with pytest.raises(ValueError, match="coupled KV offloading"):
        dev_mod._retraction_pool_request(derived_args, coupled_contract, **coupled_kw)


def _cuda_address_mapped(address: int) -> bool:
    from cuda.bindings import driver

    location = driver.CUmemLocation()
    location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    location.id = torch.cuda.current_device()
    status, flags = driver.cuMemGetAccess(location, address)
    if status == driver.CUresult.CUDA_ERROR_INVALID_VALUE:
        return False
    assert status == driver.CUresult.CUDA_SUCCESS, (status, flags)
    return flags == driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE


def _check_cuda_real_unified_sleep_wake_repeated_cycles() -> None:
    class _EmptyModel:
        def modules(self):
            return ()

    class _ModelRunnerStub:
        def __init__(self) -> None:
            self.model = _EmptyModel()

    class _ModelExecStub:
        def __init__(self, *, pool, arena, default_stream, execution_stream) -> None:
            self.device = "cuda:0"
            self.device_module = torch.cuda
            self.execution_stream = execution_stream
            self.default_stream = default_stream
            self.token_to_kv_pool = pool
            self.draft_token_to_kv_pool = None
            self.attn_backend = None
            self.model_runner = _ModelRunnerStub()
            self.draft_model_runner = None
            self._arena = arena

        def complete_pending_drafting(self) -> None:
            pass

        def release_attention_forward_caches(self) -> None:
            pass

        def synchronize(self) -> None:
            self.execution_stream.synchronize()
            self.default_stream.synchronize()
            self._arena.synchronize()

    def _run_cycles(*, l2_on: bool, rel_sleep: bool, full_sleep: bool) -> None:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        with _hybrid_arena(enable_memory_saver=True) as arena:
            st = arena.unified_host_storage
            assert st is not None and st._registered_backing is not None
            saver = arena.memory_saver_adapter
            pool = _ArenaPoolView(arena)
            pool.clear_kv_buffers = (
                lambda *, freshly_restored_host_regions=frozenset(): arena.clear(
                    freshly_restored_host_regions=freshly_restored_host_regions
                )
            )
            ex = _make_ex(
                pool,
                l2_tier=l2_on,
                release_host_cache_on_sleep=rel_sleep,
                release_snapshot_on_sleep=False,
                snapshot_pool=RetractionPoolRequest(0.0, None, 4, 1),
                slot_state_exporters=(_SlotExp(),),
                block_alignment=1,
                host_storage=st,
                unified_snapshot_storage=True,
                host_primary_group_ids=("full_attention",),
            )
            assert arena._bound_host_cache_executor() is ex
            ds = torch.cuda.default_stream("cuda:0")
            exec_stream = torch.cuda.Stream()
            model_ex = _ModelExecStub(
                pool=pool,
                arena=arena,
                default_stream=ds,
                execution_stream=exec_stream,
            )
            dh = dev_mod.DeviceHandle(
                model_ex,
                host_cache_executor=ex,
                host_cache_sleep=ex.sleep_buffers,
                fence_l2_transfers_before_forward=False,
            )
            kf = arena.field("layer.0.recurrent_state")
            f1 = st.field("layer.1.latent_kv")
            device_tensors = [
                *arena.regions.values(),
                *(
                    buf
                    for state in arena.offload.fields.values()
                    for buf in state.device_buffers
                    if buf.numel() > 0
                ),
            ]
            device_addresses = [t.data_ptr() for t in device_tensors]
            assert device_addresses and all(
                _cuda_address_mapped(addr) for addr in device_addresses
            )
            orig_ptrs = (
                st._full_buffer.data_ptr(),
                st.host_buffer.data_ptr(),
                f1.data_ptr(),
            )
            orig_chunks = len(st.cuda_registration_chunks())
            assert orig_chunks > 0 and st.host_buffer.is_pinned()
            gc.collect()
            torch.cuda.empty_cache()
            base_alloc = torch.cuda.memory_allocated("cuda:0")

            try:
                for cycle in range(2):
                    sentinel = 2.5 + cycle
                    kf[1].fill_(sentinel)
                    f1[1].fill_(sentinel)
                    torch.cuda.synchronize()

                    dh.prepare_kv_release()
                    expect_released_in_kv = not l2_on
                    if expect_released_in_kv:
                        assert (
                            not st.host_buffer.is_pinned()
                            and st.cuda_registration_chunks() == ()
                        )
                    else:
                        assert (
                            st.host_buffer.is_pinned()
                            and len(st.cuda_registration_chunks()) == orig_chunks
                        )

                    weights_paused = False
                    saver.pause(tag="kv_cache")
                    try:
                        if full_sleep:
                            dh.release_weights(saver)
                            weights_paused = True
                            if l2_on and rel_sleep:
                                assert (
                                    not st.host_buffer.is_pinned()
                                    and st.cuda_registration_chunks() == ()
                                )
                            elif l2_on and not rel_sleep:
                                assert (
                                    st.host_buffer.is_pinned()
                                    and len(st.cuda_registration_chunks())
                                    == orig_chunks
                                )

                        gc.collect()
                        torch.cuda.empty_cache()
                        ordinary_bytes = sum(
                            seg["total_size"]
                            for seg in torch.cuda.memory_snapshot()
                            if seg["device"] == torch.cuda.current_device()
                            and tuple(seg["segment_pool_id"]) == (0, 0)
                        )
                        assert (
                            ordinary_bytes == 0
                        ), f"cycle {cycle}: ordinary bytes={ordinary_bytes}"
                        assert not any(
                            _cuda_address_mapped(addr) for addr in device_addresses
                        ), f"cycle {cycle}: kv_cache device region remained mapped"

                        if full_sleep:
                            dh.resume_weights(saver)
                            weights_paused = False
                            if l2_on and rel_sleep:
                                assert (
                                    st.host_buffer.is_pinned()
                                    and len(st.cuda_registration_chunks())
                                    == orig_chunks
                                )

                        restored = dh.before_kv_resume()
                        assert restored == (
                            {"unified_host_storage"} if expect_released_in_kv else set()
                        )
                        assert (
                            st._full_buffer.data_ptr(),
                            st.host_buffer.data_ptr(),
                            f1.data_ptr(),
                        ) == orig_ptrs
                        assert (
                            st.host_buffer.is_pinned()
                            and len(st.cuda_registration_chunks()) == orig_chunks
                        )
                    finally:
                        if weights_paused:
                            dh.resume_weights(saver)
                        saver.resume(tag="kv_cache")

                    assert [t.data_ptr() for t in device_tensors] == device_addresses
                    assert all(_cuda_address_mapped(addr) for addr in device_addresses)

                    dh.finish_kv_resume(
                        synchronize_before_registration=True,
                        freshly_restored_host_regions=restored,
                    )
                    torch.cuda.synchronize()
                    assert kf[1].eq(0).all() and f1[0].eq(0).all()
                    if l2_on and not (full_sleep and rel_sleep):
                        assert f1[1].eq(sentinel).all()
                    else:
                        assert f1[1].eq(0).all()
                    gc.collect()
                    torch.cuda.empty_cache()
                    assert torch.cuda.memory_allocated("cuda:0") == base_alloc
            finally:
                ex.shutdown()

    _run_cycles(l2_on=False, rel_sleep=False, full_sleep=False)
    _run_cycles(l2_on=True, rel_sleep=False, full_sleep=False)
    _run_cycles(l2_on=True, rel_sleep=True, full_sleep=True)


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_cuda_real_unified_sleep_wake_repeated_cycles() -> None:
    """Real CacheArena + HostCacheExecutor + DeviceHandle repeated KV-only and full sleep/wake."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_unified_host_pool import "
                "_check_cuda_real_unified_sleep_wake_repeated_cycles; "
                "_check_cuda_real_unified_sleep_wake_repeated_cycles()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )


def test_unified_snapshots_decode_reserve_and_pure_dma_fencing() -> None:
    der = RetractionPoolRequest(0.0, None, 8, 2)
    bkw = dict(
        unified_host_storage=None,
        enable_kvstore=True,
        snapshot_pool=der,
        huffman_config=None,
        shared_l2_config=None,
        release_snapshot_on_sleep=False,
        release_host_cache_on_sleep=False,
        prefix_cache_evict_policy="lru",
        evict_host_tail_checkpoints_first=False,
    )
    assert dev_mod._use_unified_snapshot_storage(**bkw)
    shared_rejects = (
        dict(snapshot_pool=NO_SNAP),
        dict(huffman_config=object()),
        dict(shared_l2_config="{}"),
        dict(release_snapshot_on_sleep=True, release_host_cache_on_sleep=False),
        dict(prefix_cache_evict_policy="gds"),
        dict(evict_host_tail_checkpoints_first=True),
    )
    for ov in (
        dict(snapshot_pool=RetractionPoolRequest(2.0, None, 8, 0)),
        *shared_rejects,
    ):
        assert not dev_mod._use_unified_snapshot_storage(**{**bkw, **ov})
    uhp_bkw = {**bkw, "unified_host_storage": object(), "enable_kvstore": False}
    assert dev_mod._use_unified_snapshot_storage(**uhp_bkw)
    for ov in shared_rejects:
        assert not dev_mod._use_unified_snapshot_storage(**{**uhp_bkw, **ov})
    assert (
        dev_mod._compute_retraction_parent_reserve(
            host_cache_executor=_stub_l2(
                unified_snapshot_storage=True,
                host_storage=SimpleNamespace(
                    num_host_lcm_blocks=64,
                    host_primary_group_ids=frozenset(),
                    group_ids=("full",),
                ),
            ),
            snapshot_pool=der,
            l2_tier=True,
        )
        == 2
    )
    assert (
        dev_mod._compute_retraction_parent_reserve(
            host_cache_executor=SimpleNamespace(unified_snapshot_storage=True),
            snapshot_pool=der,
            l2_tier=True,
        )
        == 0
    )

    cfg = make_config(**_sched_kw(), retraction_parent_reserve=2)
    assert (cfg.num_snapshot_pages, cfg.max_retracted_requests, cfg.num_host_pages) == (
        1,
        8,
        65,
    )
    with pytest.raises(ValueError, match="slot-state rows go together"):
        make_config(**_sched_kw(disable_l2_cache=True))

    specs = (
        _spec("full_attention", "full_history"),
        _spec("dsa_index", "full_history"),
        _spec("linear_attention", "state"),
    )
    pk = {"full_attention": 8, "dsa_index": 16, "linear_attention": 1}
    req = dev_mod._retraction_pool_request(
        SimpleNamespace(
            kv_offload_config=None,
            enable_kvstore=False,
            retraction_snapshot_host_gb=0.0,
            retraction_snapshot_ratio=None,
            retraction_snapshot_max_requests=8,
            disaggregation_mode="decode",
            chunked_prefill_size=2048,
            enable_prefix_caching=True,
        ),
        CacheRuntimeContract(
            prefix_granularity=16,
            num_lcm_blocks=64,
            token_capacity=8192,
            group_specs=specs,
            group_page_counts={s.group_id: 1 + 64 * pk[s.group_id] for s in specs},
            group_packing=pk,
            independent_group_ids=frozenset({"full_attention"}),
        ),
        host_group_packing=pk,
        max_batch_size=8,
        max_resident_requests=8,
        max_context_len=8192,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        has_unified_host_storage=True,
    )
    model = sb_mod.capacity_model(
        specs,
        prefix_granularity=16,
        virtual_packing=pk,
        limits=sb_mod.SchedulerLimits(
            role=sb_mod.scheduler_role("decode"),
            max_batch_size=8,
            max_resident_requests=8,
            max_scheduled_tokens=2048,
            max_context_len=8192,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
            disable_prefix_cache=False,
        ),
        independent_group_ids=("full_attention",),
    )
    exp = int(
        model.lcm_blocks_needed_for(
            [max(1, int(p)) for p in model.single_request_group_pages(8192)]
        )
    )
    assert exp > 1 and req.tail_lcm_blocks_per_request == exp
    assert (
        dev_mod._compute_retraction_parent_reserve(
            host_cache_executor=_stub_l2(
                unified_snapshot_storage=True,
                host_storage=SimpleNamespace(
                    num_host_lcm_blocks=512,
                    host_primary_group_ids=frozenset(),
                    group_ids=("full_attention", "dsa_index", "linear_attention"),
                ),
            ),
            snapshot_pool=req,
            l2_tier=False,
        )
        == exp
    )

    # Pure-DMA skips fences on CUDA & ROCm; minimal SlotState conservatively fences.
    lay = _tlayout(
        [("full", [("layer.0.k", 0, 16)])], bufs=(torch.arange(128, dtype=torch.uint8),)
    )
    with _fake_exec_env() as (st_fn, noop), _mock_alloc(zero=True):
        ex = _make_ex(
            _stub_pool(lay, (_spec("full", "full_history"),)),
            host_ratio=1.0,
            snapshot_pool=RetractionPoolRequest(0.0, 1.0, 2, 1),
            slot_state_exporters=(_SlotExp(),),
            block_alignment=1,
        )
        prereq, fence = st_fn(), st_fn()
        for hip in (None, "6.3.42131"):
            with (
                patch.object(torch.version, "hip", hip),
                patch.object(l2_mod.Cache, "WriteBackOp", _FakeWOp, create=True),
                patch.object(l2_mod.Cache, "LoadBackOp", _FakeLOp, create=True),
            ):
                ex.submit_write_backs(
                    [_FakeWOp(1 if hip is None else 11, [0], [1], [1], pinned=True)],
                    prerequisite_stream=prereq,
                    fence_stream=fence,
                )
                assert ex._unretired_write_event is None
                ex.submit_load_backs(
                    [_FakeLOp(3, [0], [1], [2])], prerequisite_stream=prereq
                )
                assert ex._unretired_load_event is None
        from unittest.mock import Mock

        from tokenspeed.runtime.execution.slot_state import SlotStateLayout

        class _ZeroByteExp:
            token_derived_slot_state = constant_slot_state = ()

            def slot_state_bytes(self) -> int:
                return 0

            def export_slot_state(self, slot, out, stream, *, admission_id) -> None:
                del slot, out, stream, admission_id

            def import_slot_state(self, slot, src, stream, *, admission_id) -> None:
                del slot, src, stream, admission_id

        # Zero-byte exporter (like DFlash) still fences pre-DMA slot-state work on RestoreOp.
        ex._slot_state = SlotStateLayout([_ZeroByteExp()])
        ex.blob_bytes = 0
        ex.submit_load_backs(
            [
                RestoreOp(
                    4,
                    "r2",
                    2,
                    2,
                    1,
                    (CacheTransfer(0, 1, 2, "", 0),),
                    (HostTier.SNAPSHOT_POOL,),
                )
            ],
            prerequisite_stream=prereq,
        )
        coop = Mock()
        ex.fence_pending_transfers(coop)
        assert coop.wait_event.call_count == 1
        ex.fence_pending_transfers(coop)
        assert coop.wait_event.call_count == 1


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("io_backend", ["direct", "kernel", "hybrid"])
def test_host_cache_executor_unified_round_trip_and_guards(io_backend) -> None:
    dev = torch.device("cuda:0")
    # kda (256 KiB -> DMA under hybrid), meta (4 KiB -> Triton under hybrid), dsa (Host-primary).
    P, kb, mb, lb = 16, 256 * 1024, 4096, 16 * 64 * 2
    kda_d = torch.zeros((3, kb), dtype=torch.uint8, device=dev)
    meta_d = torch.zeros((5, mb), dtype=torch.uint8, device=dev)
    d0, d1 = (
        torch.zeros((5, lb), dtype=torch.uint8, device=dev),
        torch.zeros((5, lb), dtype=torch.uint8, device=dev),
    )
    kda_d[1].fill_(0x5A)
    meta_d[1].fill_(0x7E)
    lay = _tlayout(
        [
            ("kda", [("l0.kda", 0, kb)]),
            ("meta", [("l0.meta", 1, mb)]),
            ("dsa", [("l0.dsa", 2, lb), ("l1.dsa", 3, lb)]),
        ],
        n=2,
        pack=(1, 2, 2),
        bufs=(kda_d, meta_d, d0, d1),
        cons=(("l0.kda", "l0.meta", "l0.dsa"), ("l1.dsa",)),
    )
    specs = (
        _spec("kda", "state"),
        _spec("meta", "full_history", P),
        _spec("dsa", "full_history", P),
    )
    pool, stream = _stub_pool(lay, specs), torch.cuda.current_stream(dev)
    with _cuda_st(
        lay,
        specs,
        device=dev,
        num_parents=4,
        chunk_bytes=max(2 * kb, math.lcm(kb, mmap.PAGESIZE)),
        host_primary_group_ids=("dsa",),
    ) as st:
        with pytest.raises(ValueError, match="Huffman"):
            _make_ex(
                pool,
                io_backend="kernel",
                host_storage=st,
                huffman_config=SimpleNamespace(),
            )
        ex = _make_ex(pool, io_backend=io_backend, host_storage=st)
        if io_backend == "hybrid":
            assert ex._transfer_geometry.hybrid_dma_group_ids == frozenset({0})
        v0 = st.field_pages_view(
            "dsa", "l0.dsa", page_tokens=P, row_shape=(1, 64), dtype=torch.bfloat16
        )
        # Keep group 0 (parent 1), group 1 (parent 2), group 2 (parent 3) on distinct Host parents.
        meta_h = st.group_packing[1] + 1
        dsa_h = 2 * st.group_packing[2] + 1
        v0[dsa_h].view(torch.uint8).fill_(0x3C)
        with (
            patch.object(l2_mod.Cache, "WriteBackOp", _FakeWOp),
            patch.object(l2_mod.Cache, "LoadBackOp", _FakeLOp),
        ):
            with pytest.raises(ValueError, match="primary_tier=Host group 'dsa'"):
                ex.submit_write_backs(
                    [_FakeWOp(9, [0, 2], [1, 1], [1, dsa_h])],
                    prerequisite_stream=stream,
                    fence_stream=stream,
                )
            ex.submit_write_backs(
                [_FakeWOp(10, [0, 1], [1, 1], [1, meta_h])],
                prerequisite_stream=stream,
                fence_stream=stream,
            )
            ex.submit_load_backs(
                [_FakeLOp(11, [0, 1], [1, meta_h], [2, 2])], prerequisite_stream=stream
            )
            torch.cuda.synchronize()
            assert sorted(int(e.op_id) for e in ex.poll_results()) == [10, 11]
        assert (
            kda_d[2].eq(0x5A).all()
            and meta_d[2].eq(0x7E).all()
            and v0[dsa_h].view(torch.uint8).eq(0x3C).all()
            and v0[0].eq(0).all()
        )


# 5. Disk & L3 host_block_capacity subtracting retraction_parent_reserve


def test_disk_and_l3_host_credits_subtract_retraction_parent_reserve() -> None:
    from tokenspeed_engine.scheduler import (
        AttnKind,
        CacheGroupConfig,
        CacheTier,
        Scheduler,
    )

    from tokenspeed.runtime.cache.disk import DiskTierTuning, disk_scheduler_config
    from tokenspeed.runtime.cache.l3 import factory as l3_mod

    st = SimpleNamespace(
        num_host_lcm_blocks=10,
        group_packing=(1,),
        host_cache_block_bytes=(4096,),
        host_lcm_block_bytes=4096,
        host_buffer=torch.zeros(40960, dtype=torch.uint8),
        host_buffer_bytes=40960,
    )
    assert hs_mod.host_block_capacity(st, (1,), retraction_parent_reserve=0) == 10
    assert hs_mod.host_block_capacity(st, (1,), retraction_parent_reserve=1) == 9
    assert hs_mod.host_block_capacity(st, (1,), retraction_parent_reserve=12) == 0
    with pytest.raises(ValueError, match="non-negative integer"):
        hs_mod.host_block_capacity(st, (1,), retraction_parent_reserve=-1)

    t = DiskTierTuning(host_blocks_fraction=1.0)
    d9 = disk_scheduler_config(
        t,
        num_host_blocks=hs_mod.host_block_capacity(
            st, (1,), retraction_parent_reserve=1
        ),
    )
    d10 = disk_scheduler_config(
        t,
        num_host_blocks=hs_mod.host_block_capacity(
            st, (1,), retraction_parent_reserve=0
        ),
    )
    bkw = _sched_kw(
        num_host_pages=11,
        max_retracted_requests=2,
        retraction_parent_reserve=1,
        cache_groups=[
            CacheGroupConfig(
                group_id="full",
                block_granularity=16,
                total_pages=17,
                attn_kind=AttnKind.Full,
                cache_blocks_per_lcm_block=1,
                primary_tier=CacheTier.Device,
            )
        ],
    )
    Scheduler(
        make_config(
            **{
                **bkw,
                "host_write_policy": "write_back",
                "num_disk_pages": 17,
                "disk_config": d9,
            }
        )
    )
    with pytest.raises(Exception, match="host|credit|capacity|max_host_blocks"):
        Scheduler(
            make_config(
                **{
                    **bkw,
                    "host_write_policy": "write_back",
                    "num_disk_pages": 17,
                    "disk_config": d10,
                }
            )
        )

    sp = _spec("full", "full_history", 16)
    pl = plan_mod.pack(
        (
            (
                sp,
                (
                    plan_mod.CacheFieldSpec(
                        "layer.0.kv", "shared", (16, 128), "bfloat16"
                    ),
                ),
            ),
        ),
        prefix_granularity=16,
    ).bind(4)
    hc = hs_mod.HostCacheResources(
        storage=st,
        ownership=SimpleNamespace(shard_counts=(1,), rank=0, degree=1),
        host_tails=None,
        groups=_tlayout([("full", [("layer.0.kv", 4096)])]).groups,
        memory_plan=pl,
        attention_backend_name="fa3",
        draft_attention_backend_name=None,
        checkpoint_granularities=(),
    )

    def _l3_args(mb):
        a = ServerArgs(
            model="x",
            enable_kvstore=True,
            kvstore_storage_backend="memory",
            kvstore_storage_backend_extra_config=json.dumps(
                {"async": {"max_host_blocks": mb}}
            ),
        )
        a.mapping.rank = 0
        return a

    mc = SimpleNamespace(
        model_path="x",
        hf_text_config=SimpleNamespace(),
        hf_config=SimpleNamespace(),
        num_attention_layers=1,
        num_key_value_heads=1,
        dtype=torch.bfloat16,
        runtime_config=None,
    )
    with patch.object(l3_mod, "cache_deployment_id", return_value="test-dep"):
        l3_9 = l3_mod.l3_settings(
            _l3_args(9),
            mc,
            None,
            host_cache=hc,
            world_cpu_group=None,
            retraction_parent_reserve=1,
        )
        assert l3_9 is not None and l3_9.runtime.scheduler.max_host_blocks == 9
        Scheduler(
            make_config(
                **{
                    **bkw,
                    "enable_l3_storage": True,
                    "storage_config": l3_9.runtime.scheduler,
                }
            )
        )
        with pytest.raises(ValueError, match="exceeds the Host pool's blocks"):
            l3_mod.l3_settings(
                _l3_args(10),
                mc,
                None,
                host_cache=hc,
                world_cpu_group=None,
                retraction_parent_reserve=1,
            )


# 6. PD BootstrapServer / cache_protocol unified HostPool RDMA contract


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_unified_host_pd_contract_and_rust_bootstrap_validation() -> None:
    from tokenspeed_engine import BootstrapServer

    def _route(wire: bytes, *, world: int, pp: int, port: int, stages: list):
        srv = BootstrapServer(0, cache_layouts=True)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
            try:
                body = json.dumps(
                    dict(
                        role="Prefill",
                        world_size=world,
                        dp_size=1,
                        pp_size=pp,
                        rank_ip="127.0.0.1",
                        rank_port=port,
                        engine_rank=0,
                        cache_layout=wire.decode("ascii"),
                        cache_fields_by_stage=stages,
                    )
                ).encode()
                conn.request(
                    "PUT",
                    "/route",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                assert r.status == 200, f"ts-pd rejected: {r.status} {r.read()!r}"
            finally:
                conn.close()
        finally:
            srv.close()

    with _hybrid_arena() as arena:
        st = arena.unified_host_storage
        assert st is not None
        dev_r, all_r = arena.device_registration_regions(), arena.registration_regions()
        assert all_r[: len(dev_r)] == dev_r and all_r[-1] == (
            st._full_buffer.data_ptr(),
            st._full_buffer.nbytes,
        )
        ct, base_addr = pd_proto.build_arena_cache_transfer_contract(arena)
        assert base_addr == dev_r[0][0]
        gi = st._group_index_by_id["full_attention"]
        ep = st.num_host_lcm_blocks * st.group_packing[gi] + 1
        assert (
            ct.plan.group("full_attention").page_count == ep
            and not ct.plan.group("full_attention").independent
        )
        for fi, fid in enumerate(("layer.1.latent_kv", "layer.2.latent_kv")):
            f = ct.plan.field(fid)
            assert (
                f.plane_id == "unified_host.full_attention"
                and f.page_stride_bytes == st.host_cache_block_bytes[gi]
            )
            for pid in range(1, ep):
                addr = st.host_buffer.data_ptr() + st.host_field_offset(gi, pid, fi)
                assert (
                    ct.field_addresses[fid] + pid * f.page_stride_bytes
                    == addr
                    == arena.field(fid)[pid].data_ptr()
                )

        probe = torch.arange(64 * 576, dtype=torch.bfloat16).view(64, 576)
        ctypes.memmove(
            ct.field_addresses["layer.2.latent_kv"]
            + 5 * ct.plan.field("layer.2.latent_kv").page_stride_bytes,
            probe.data_ptr(),
            probe.nbytes,
        )
        assert (
            torch.equal(st.field("layer.2.latent_kv")[5], probe)
            and arena.field("layer.1.latent_kv")[5].eq(0).all()
        )

        af = tuple(f.field_id for f in arena.plan.fields)
        kva = get_kv_args(
            engine_rank=0,
            gpu_id=0,
            ib_device="mlx5_0",
            token_to_kv_pool=SimpleNamespace(arena=arena),
            model_config=SimpleNamespace(
                num_attention_layers=4,
                num_key_value_heads=8,
                hf_text_config=SimpleNamespace(),
            ),
            draft_model_config=None,
            cache_fields_by_stage=(af,),
            producer_fields_by_step=tuple((f,) for f in af),
            logical_plan=arena.plan,
        )
        assert kva.kv_data_ptr == base_addr and kva.registration_regions == all_r
        _route(
            kva.wire_layout.to_wire_bytes(),
            world=1,
            pp=1,
            port=19000,
            stages=[list(af)],
        )

        pb = 64 * 576 * 2
        pp = arena.pd_memory_plan(
            replace(
                arena.plan,
                lcm_block_bytes=arena.plan.lcm_block_bytes + pb * 2,
                planes=(
                    *arena.plan.planes,
                    plan_mod.CachePlaneLayout(
                        "offstage.swa", pb * 2, arena.plan.arena_bytes, 0
                    ),
                ),
                fields=(
                    *arena.plan.fields,
                    plan_mod.CacheFieldLayout(
                        "draft_swa",
                        "layer.9.swa_kv",
                        "offstage.swa",
                        (64, 576),
                        "bfloat16",
                        0,
                        pb,
                    ),
                ),
            )
        )
        _route(
            pd_proto.CacheTransferContract(
                plan=pp, group_specs=arena.cache_group_specs
            ).to_wire_bytes(),
            world=2,
            pp=2,
            port=19001,
            stages=[list(af), ["layer.9.swa_kv"]],
        )
        with pytest.raises(ValueError, match="missing from unified_host_storage"):
            arena.pd_memory_plan(
                replace(
                    arena.plan,
                    planes=(
                        *arena.plan.planes,
                        plan_mod.CachePlaneLayout(
                            "host.l9",
                            0,
                            arena.plan.arena_bytes,
                            arena.plan.group("full_attention").page_count * pb,
                        ),
                    ),
                    fields=(
                        *arena.plan.fields,
                        plan_mod.CacheFieldLayout(
                            "full_attention",
                            "layer.9.latent_kv",
                            "host.l9",
                            (64, 576),
                            "bfloat16",
                            0,
                            pb,
                        ),
                    ),
                )
            )


# 7. Strided 3D SparseKVOffload E2E (SM90+ guarded for AMD MI350 clean skip)


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_sparse_kv_offload_e2e_on_strided_aos_host_storage() -> None:
    dev, P, rs = torch.device("cuda:0"), 128, (1, 576)
    lb = P * 576 * 2
    pb = 2 * 4 * lb
    lay = _tlayout(
        [("kda", [("kda_state", pb)]), ("dsa", [(f"dsa_l{i}", lb) for i in range(4)])]
    )
    with _cuda_st(
        lay,
        (_spec("kda", "state"), _spec("dsa", "full_history", P)),
        device=dev,
        num_parents=4,
        chunk_bytes=2 * pb,
        host_primary_group_ids=("dsa",),
    ) as st:
        views = [
            st.bind_field_pages_view(
                "dsa", f"dsa_l{i}", page_tokens=P, row_shape=rs, dtype=torch.bfloat16
            )
            for i in range(4)
        ]
        for li, v in enumerate(views):
            for p in range(1, 9):
                v[p].copy_(
                    torch.arange(P * 576, dtype=torch.int32)
                    .add(li * 1000 + p * 17)
                    .remainder(251)
                    .to(torch.bfloat16)
                    .view(P, *rs)
                )
        c0, c3 = views[0].clone(), views[3].clone()
        cfg = KVOffloadConfig(
            field_ids=("dsa_l1", "dsa_l2"),
            hot_tokens=64,
            reserved_tokens=8,
            topk=16,
            queries=1,
            host_budget_bytes=16 << 20,
            overlap=True,
            cyclic_tokens=0,
            selection_consumers=(),
            request_slots=4,
            device_rows=288,
        )
        meta = tuple(cfg.metadata_counts(device=dev).items())
        ws = tuple(
            SimpleNamespace(
                field_id=f, device_rows=cfg.device_rows, row_shape=rs, metadata=meta
            )
            for f in ("dsa_l1", "dsa_l2")
        )
        off = SparseKVOffload(
            SimpleNamespace(device=dev, memory_saver_adapter=None),
            cfg,
            workspaces=ws,
            host_storage=st,
        )
        stream = torch.cuda.current_stream(dev)
        off.begin(
            torch.tensor([1, 2], dtype=torch.int32, device=dev),
            num_extends=0,
            stream=stream,
        )
        sh = torch.tensor(
            [[P + i for i in range(16)], [6 * P + i for i in range(16)]],
            dtype=torch.int64,
            device=dev,
        )
        so = torch.tensor(
            [
                [cfg.buffer_tokens + i for i in range(16)],
                [2 * cfg.buffer_tokens + i for i in range(16)],
            ],
            dtype=torch.int64,
            device=dev,
        )
        for fid in ("dsa_l1", "dsa_l2"):
            off.seed(fid, sh, so)
        tk = torch.tensor(
            [
                [(1 + (i % 4)) * P + (i * 5) % P for i in range(16)],
                [(5 + (i % 4)) * P + (i * 7) % P for i in range(16)],
            ],
            dtype=torch.int32,
            device=dev,
        )
        pos = torch.tensor([20, 20], dtype=torch.int32, device=dev)
        cf = torch.tensor([3 * P + 5, 8 * P + 127], dtype=torch.int64, device=dev)
        off.prefetch("dsa_l1", tk, pos, cf)
        idx1, hot1 = off.resolve("dsa_l1", tk, pos, cf)
        idx2, hot2 = off.resolve("dsa_l2", tk, pos, cf)
        stream.synchronize()
        for nm, vw, ix, ht in (
            ("dsa_l1", views[1], idx1, hot1),
            ("dsa_l2", views[2], idx2, hot2),
        ):
            dt = off.fields[nm].device
            for b in range(2):
                for j in range(16):
                    p, t = divmod(int(tk[b, j].item()), P)
                    assert torch.equal(dt[int(ix[b, j].item())].cpu(), vw[p, t])
            nv = torch.full((2, *rs), 42.5, dtype=torch.bfloat16, device=dev)
            nv[1].fill_(-13.25)
            dt[ht.long()] = nv
        off.commit(torch.tensor([1, 1], dtype=torch.int32, device=dev))
        stream.synchronize()
        assert all(
            v[3, 5].eq(42.5).all() and v[8, 127].eq(-13.25).all()
            for v in (views[1], views[2])
        )
        assert (
            torch.equal(views[0], c0)
            and torch.equal(views[3], c3)
            and all(v[0].eq(0).all() for v in views)
        )


def test_explicit_unified_host_storage_and_fail_closed_guards(monkeypatch) -> None:
    """Non-probe independent Host offload allocates unified storage; probe skips it."""
    from tokenspeed.runtime.layers.attention.kv_cache import offload as offload_mod

    host_spec = CacheGroupSpec("full_attention", "full_history", 8, 1, replayable=False)
    dev_spec = CacheGroupSpec("dev_kv", "full_history", 8, 1, replayable=False)
    specs = (host_spec, dev_spec)
    layout = plan_mod.pack(
        (
            (host_spec, (plan_mod.CacheFieldSpec("h0", "h0", (8, 4), "bfloat16"),)),
            (dev_spec, (plan_mod.CacheFieldSpec("d0", "d0", (8, 4), "bfloat16"),)),
        ),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={"full_attention": 1, "dev_kv": 1},
        alignment=1,
        max_padding_fraction=float("inf"),
    )
    cfg = KVOffloadPolicy(
        field_ids=("h0",),
        hot_tokens=16,
        reserved_tokens=8,
        topk=8,
        queries=1,
        host_budget_bytes=max(64 << 10, mmap.PAGESIZE),
        overlap=False,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=("full_attention",),
    ).bind(request_slots=3, device_rows=128, require_registered_host=False)
    plan = layout.bind(4, independent_group_page_counts={"full_attention": 4})
    storage = st_mod.plan_cache_storage(plan, specs, offload=cfg, device="cpu")
    plain_group = CacheGroupSpec("kv", "full_history", 8, 1, replayable=False)
    plain_layout = plan_mod.pack(
        ((plain_group, (plan_mod.CacheFieldSpec("k", "k", (8, 4), "bfloat16"),)),),
        prefix_granularity=8,
        cache_blocks_per_lcm_block={"kv": 1},
        alignment=1,
        max_padding_fraction=float("inf"),
    )
    plain_plan = plain_layout.bind(2)
    with pytest.raises(ValueError, match="requires an active offload_config"):
        arena_mod.CacheArena(
            plain_plan,
            "cpu",
            cache_group_specs=(plain_group,),
            unified_host_storage=object(),
        )
    plain_arena = arena_mod.CacheArena(
        plain_plan, "cpu", cache_group_specs=(plain_group,)
    )
    assert plain_arena.unified_host_storage is None

    zeros = torch.zeros
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda *size, pin_memory=False, **kwargs: zeros(*size, **kwargs),
    )
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: object())
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(offload_mod, "reset_lru", lambda *args, **kwargs: None)
    probe = arena_mod.CacheArena.for_probe(
        plan,
        "cpu",
        cache_group_specs=specs,
        storage_plan=storage,
    )
    assert probe.unified_host_storage is None
    with _mock_alloc(zero=True):
        live = arena_mod.CacheArena(
            plan,
            "cpu",
            cache_group_specs=specs,
            storage_plan=storage,
        )
    assert live.unified_host_storage is not None


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_cuda_admission_host_zero_does_not_wait_on_unrelated_l2_write() -> None:
    """Admission zeroing (sync_l2_streams=False) overlaps unrelated pinned L2 writes."""
    with _hybrid_arena() as arena:
        st = arena.unified_host_storage
        assert st is not None
        pool = _ArenaPoolView(arena)
        ex = _make_ex(
            pool,
            l2_tier=True,
            release_host_cache_on_sleep=False,
            release_snapshot_on_sleep=False,
            snapshot_pool=NO_SNAP,
            slot_state_exporters=None,
            block_alignment=1,
            host_storage=st,
            unified_snapshot_storage=False,
            host_primary_group_ids=("full_attention",),
        )
        try:
            assert arena._bound_host_cache_executor() is ex
            f1 = st.field("layer.1.latent_kv")
            f2 = st.field("layer.2.latent_kv")
            f1[2].fill_(6.25)
            f2[2].fill_(7.25)
            ds = torch.cuda.default_stream("cuda:0")
            with patch.object(l2_mod.Cache, "WriteBackOp", _FakeWOp):
                # Warm both the pinned write lane and CuTeDSL zero kernel so
                # neither triggers a device sync during the overlap window.
                ex.submit_write_backs(
                    [_FakeWOp(1, [0], [1], [1], pinned=True)],
                    prerequisite_stream=ds,
                    fence_stream=ds,
                )
                with torch.cuda.stream(ds):
                    arena.zero_blocks(
                        {"full_attention": np.asarray([3], dtype=np.int32)},
                        sync_l2_streams=False,
                    )
                torch.cuda.synchronize()
                assert [int(e.op_id) for e in ex.poll_results()] == [1]

                l2_sleep_done = torch.cuda.Event()
                with torch.cuda.stream(ex.write_stream):
                    torch.cuda._sleep(400_000_000)
                ex.submit_write_backs(
                    [_FakeWOp(2, [0], [1], [1], pinned=True)],
                    prerequisite_stream=ds,
                    fence_stream=ds,
                )
                l2_sleep_done.record(ex.write_stream)

                zero_done = torch.cuda.Event()
                with torch.cuda.stream(ds):
                    arena.zero_blocks(
                        {"full_attention": np.asarray([2], dtype=np.int32)},
                        sync_l2_streams=False,
                    )
                    zero_done.record(ds)
                zero_done.synchronize()
                assert l2_sleep_done.query() is False
                assert f1[2].eq(0).all() and f2[2].eq(0).all()
                ex.write_stream.synchronize()
                assert l2_sleep_done.query() is True
                assert [int(e.op_id) for e in ex.poll_results()] == [2]
        finally:
            ex.shutdown()


def test_all_independent_serving_arena_respects_max_total_tokens_cap() -> None:
    """All-Host unified pool honors recipe --max-total-tokens across arena, L2 & C++ Scheduler."""
    from tokenspeed_engine.scheduler import (
        ExecutionEvent,
        ForwardEvent,
        RequestSpec,
        Scheduler,
    )

    from tokenspeed.runtime.engine.scheduler_utils import (
        pool_to_cache_groups,
        scheduler_cache_geometry_from_pool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe

    class _MappingStub:
        has_pp = False
        pp_size = 1

    class _ServerArgsStub:
        def __init__(self, *, max_total_tokens: int) -> None:
            self.disaggregation_mode = "null"
            self.chunked_prefill_size = 512
            self.enable_prefix_caching = True
            self.enable_qsa_prefill_bf16_scratch = False
            self.max_total_tokens = max_total_tokens
            self.enable_memory_saver = False
            self.mapping = _MappingStub()

    class _ModelConfigStub:
        num_attention_layers = 1

    class _AttnConfigStub:
        device = "cpu"
        max_bs = 4
        max_resident_requests = 4
        context_len = 512

    group = _spec("full_attention", "full_history", 64)
    policy = KVOffloadPolicy(
        field_ids=("layer.0.kv",),
        hot_tokens=64,
        reserved_tokens=8,
        topk=16,
        queries=1,
        host_budget_bytes=max(8192, 2 * mmap.PAGESIZE),
        overlap=False,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=("full_attention",),
        require_registered_host=False,
    )

    class _AllIndependentRecipe(CacheRecipe):
        family = "all_indep_cap"
        max_padding_fraction = 1.0

        @property
        def layer_types(self) -> tuple[str, ...]:
            return ("full_attention",)

        @property
        def prefix_granularity(self) -> int:
            return 64

        def groups(self):
            return (
                (
                    group,
                    (
                        plan_mod.CacheFieldSpec(
                            "layer.0.kv",
                            "host.layer.0.kv",
                            (64, 4),
                            "bfloat16",
                            exact_page_stride=True,
                        ),
                    ),
                ),
            )

        def packing(self, groups):
            del groups
            return {"full_attention": 1}

        def offload_policy(self):
            return policy

    setup = _AllIndependentRecipe(
        server_args=_ServerArgsStub(max_total_tokens=256),
        model_config=_ModelConfigStub(),
        attn_config=_AttnConfigStub(),
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=1 << 24,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        probe_batch_rows=None,
    ).setup()
    spec = setup.spec
    assert spec.memory_plan.group("full_attention").page_count == 5

    with patch.object(arena_mod, "SparseKVOffload", _CpuOffStub):
        arena = arena_mod.CacheArena(
            spec.memory_plan,
            "cpu",
            cache_group_specs=spec.cache_group_specs,
            token_capacity=spec.token_capacity,
            storage_plan=spec.storage_plan,
            host_headroom_bytes=0,
        )
    assert arena.unified_host_storage is not None
    assert arena.unified_host_storage.num_host_lcm_blocks == 4
    assert arena.runtime_contract.group_page_counts["full_attention"] == 5
    assert arena.runtime_contract.token_capacity == 256

    pool = _ArenaPoolView(arena)
    with _fake_exec_env():
        ex = _make_ex(
            pool,
            l2_tier=False,
            snapshot_pool=NO_SNAP,
            slot_state_exporters=None,
            block_alignment=1,
            host_storage=arena.unified_host_storage,
            unified_snapshot_storage=False,
            host_primary_group_ids=("full_attention",),
        )
    assert ex.num_host_pages == 5

    geom = scheduler_cache_geometry_from_pool(pool)
    sched_cfg = make_config(
        **_sched_kw(
            num_device_pages=geom.num_device_pages,
            max_scheduled_tokens=512,
            max_batch_size=4,
            max_resident_requests=4,
            prefix_granularity=64,
            num_host_pages=ex.num_host_pages,
            disable_l2_cache=True,
            num_snapshot_pages=1,
            max_retracted_requests=0,
            host_group_packing=ex.host_group_packing,
            cache_groups=pool_to_cache_groups(pool),
        )
    )
    scheduler = Scheduler(sched_cfg)
    assert scheduler.host_pool_total_blocks() == 4
    assert scheduler.cache_group_total_pages("full_attention") == 5
    assert scheduler.cache_group_available_pages("full_attention") == 4
    assert scheduler.max_single_request_tokens() == 128

    req_over = RequestSpec()
    req_over.request_id = "r_over"
    req_over.tokens = list(range(1, 192))
    req_over.max_new_tokens = 1
    with pytest.raises(ValueError, match="exceeds cache capacity"):
        scheduler.submit_requests([req_over])

    reqs = []
    for idx, base in enumerate((1, 1001, 2001), start=1):
        req = RequestSpec()
        req.request_id = f"r{idx}"
        req.tokens = list(range(base, base + 127))  # 2 pages each; 3 reqs = 6 > 4 live
        req.max_new_tokens = 1
        reqs.append(req)
    scheduler.submit_requests(reqs)

    first = scheduler.next_execution_plan()
    first_ids = list(first.forward[0].request_ids)
    assert 1 <= len(first_ids) <= 2
    assert "r3" not in first_ids
    ev = ExecutionEvent()
    for rid in first_ids:
        done = ForwardEvent.ExtendResult()
        done.request_id = rid
        done.tokens = [999]
        ev.add_event(done)
        fin = ForwardEvent.Finish()
        fin.request_id = rid
        ev.add_event(fin)
    scheduler.advance(ev)

    seen = set(first_ids)
    for _ in range(3):
        plan = scheduler.next_execution_plan()
        if not plan.forward:
            break
        batch_ids = list(plan.forward[0].request_ids)
        seen.update(batch_ids)
        ev = ExecutionEvent()
        for rid in batch_ids:
            done = ForwardEvent.ExtendResult()
            done.request_id = rid
            done.tokens = [999]
            ev.add_event(done)
            fin = ForwardEvent.Finish()
            fin.request_id = rid
            ev.add_event(fin)
        scheduler.advance(ev)
    assert seen == {"r1", "r2", "r3"}

    # Prefix spanning multiple physical blocks (prefix=128, block=64, packing=1,
    # max_total_tokens=512 -> 4 prefixes = 8 live pages, NOT 4 live pages).
    class _MultiBlockPrefixAllIndependentRecipe(_AllIndependentRecipe):
        family = "all_indep_multi_block_cap"

        @property
        def prefix_granularity(self) -> int:
            return 128

    multi_setup = _MultiBlockPrefixAllIndependentRecipe(
        server_args=_ServerArgsStub(max_total_tokens=512),
        model_config=_ModelConfigStub(),
        attn_config=_AttnConfigStub(),
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=1 << 24,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        probe_batch_rows=None,
    ).setup()
    multi_spec = multi_setup.spec
    assert multi_spec.memory_plan.num_lcm_blocks == 4
    assert multi_spec.token_capacity == 512
    assert multi_spec.memory_plan.group("full_attention").page_count == 9

    with patch.object(arena_mod, "SparseKVOffload", _CpuOffStub):
        multi_arena = arena_mod.CacheArena(
            multi_spec.memory_plan,
            "cpu",
            cache_group_specs=multi_spec.cache_group_specs,
            token_capacity=multi_spec.token_capacity,
            storage_plan=multi_spec.storage_plan,
            host_headroom_bytes=0,
        )
    assert multi_arena.unified_host_storage is not None
    assert multi_arena.unified_host_storage.num_host_lcm_blocks == 8
    assert multi_arena.runtime_contract.group_page_counts["full_attention"] == 9
    assert multi_arena.runtime_contract.token_capacity == 512

    multi_pool = _ArenaPoolView(multi_arena)
    with _fake_exec_env():
        multi_ex = _make_ex(
            multi_pool,
            l2_tier=False,
            snapshot_pool=NO_SNAP,
            slot_state_exporters=None,
            block_alignment=1,
            host_storage=multi_arena.unified_host_storage,
            unified_snapshot_storage=False,
            host_primary_group_ids=("full_attention",),
        )
    assert multi_ex.num_host_pages == 9

    multi_geom = scheduler_cache_geometry_from_pool(multi_pool)
    multi_sched_cfg = make_config(
        **_sched_kw(
            num_device_pages=multi_geom.num_device_pages,
            max_scheduled_tokens=512,
            max_batch_size=4,
            max_resident_requests=4,
            prefix_granularity=128,
            num_host_pages=multi_ex.num_host_pages,
            disable_l2_cache=True,
            num_snapshot_pages=1,
            max_retracted_requests=0,
            host_group_packing=multi_ex.host_group_packing,
            cache_groups=pool_to_cache_groups(multi_pool),
        )
    )
    multi_sched = Scheduler(multi_sched_cfg)
    assert multi_sched.host_pool_total_blocks() == 8
    assert multi_sched.cache_group_total_pages("full_attention") == 9
    assert multi_sched.cache_group_available_pages("full_attention") == 8
    # 8 live pages - 2 handover - 2 copy-in = 4 pages = 256 tokens (positive).
    assert multi_sched.max_single_request_tokens() == 256


def test_cpu_unpinned_storage_blob_arena_and_init_rollback_guards() -> None:
    """CPU backend allocates unpinned Host storage/blobs cleanly; init failures roll back."""
    spec = _spec("full_attention", "full_history", 16)
    layout = _tlayout([("full_attention", [("l0", 16 * 32 * 2)])], n=2)
    cpu_storage = hs_mod.HostCacheStorage(
        layout,
        group_specs=(spec,),
        num_host_lcm_blocks=2,
        block_alignment=1,
        align_host_buffer=True,
        register_chunk_bytes=0,
        register_serialize=False,
        numa_node=None,
        host_primary_group_ids=("full_attention",),
        device="cpu",
    )
    assert cpu_storage.host_buffer.device.type == "cpu"
    assert not cpu_storage.host_buffer.is_pinned()
    blob = l2_mod.allocate_blob_arena(3, 64, numa_node=None, device="cpu")
    assert blob.shape == (3, 64) and blob.device.type == "cpu" and not blob.is_pinned()

    # CacheArena.__init__ discards owned unified_host_storage if contract setup raises.
    plan = plan_mod.pack(
        (
            (
                spec,
                (
                    plan_mod.CacheFieldSpec(
                        "l0", "host.l0", (16, 32), "bfloat16", exact_page_stride=True
                    ),
                ),
            ),
        ),
        prefix_granularity=16,
    ).bind(2, independent_group_page_counts={"full_attention": 3})
    off = KVOffloadPolicy(
        field_ids=("l0",),
        hot_tokens=32,
        reserved_tokens=8,
        topk=8,
        queries=1,
        host_budget_bytes=max(4096, mmap.PAGESIZE),
        overlap=False,
        cyclic_tokens=0,
        selection_consumers=(),
        independent_group_ids=("full_attention",),
        require_registered_host=False,
    ).bind(request_slots=3, device_rows=128, require_registered_host=False)
    sp = st_mod.plan_cache_storage(plan, (spec,), offload=off, device="cpu")
    discarded: list[bool] = []
    orig_discard = hs_mod.HostCacheStorage.discard

    def _track_discard(self, *, synchronized: bool = False) -> None:
        discarded.append(True)
        orig_discard(self, synchronized=synchronized)

    with (
        patch.object(arena_mod, "SparseKVOffload", _CpuOffStub),
        patch.object(hs_mod.HostCacheStorage, "discard", _track_discard),
        patch.object(
            arena_mod, "CacheRuntimeContract", side_effect=RuntimeError("boom")
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        arena_mod.CacheArena(plan, "cpu", cache_group_specs=(spec,), storage_plan=sp)
    assert discarded == [True]

    # HostCacheExecutor defers arena.bind_host_cache_executor until init succeeds.
    dev_spec = _spec("kda", "state")
    mix_specs = (dev_spec, spec)
    mix_plan = plan_mod.pack(
        (
            (
                dev_spec,
                (plan_mod.CacheFieldSpec("k0", "shared", (1, 16, 16), "bfloat16"),),
            ),
            (
                spec,
                (
                    plan_mod.CacheFieldSpec(
                        "l0", "host.l0", (16, 32), "bfloat16", exact_page_stride=True
                    ),
                ),
            ),
        ),
        prefix_granularity=16,
        cache_blocks_per_lcm_block={"kda": 1, "full_attention": 1},
        max_padding_fraction=2.0,
    ).bind(2, independent_group_page_counts={"full_attention": 3})
    mix_sp = st_mod.plan_cache_storage(mix_plan, mix_specs, offload=off, device="cpu")
    with patch.object(arena_mod, "SparseKVOffload", _CpuOffStub):
        mix_arena = arena_mod.CacheArena(
            mix_plan, "cpu", cache_group_specs=mix_specs, storage_plan=mix_sp
        )
    assert mix_arena._bound_host_cache_executor() is None
    with (
        _fake_exec_env(),
        patch.object(l2_mod, "HostTransferLane", side_effect=RuntimeError("lane fail")),
        pytest.raises(RuntimeError, match="lane fail"),
    ):
        _make_ex(
            _ArenaPoolView(mix_arena),
            l2_tier=True,
            block_alignment=1,
            host_storage=mix_arena.unified_host_storage,
            host_primary_group_ids=("full_attention",),
        )
    assert mix_arena._bound_host_cache_executor() is None


def test_non_power_of_two_rows_per_page_cpu_views_arena_and_layout() -> None:
    """rows_per_page=96 works on CPU for both single-field contiguous and multi-field strided."""
    from tokenspeed_kernel.ops.kvcache.cute_dsl import _host_row_layout

    from tokenspeed.runtime.layers.attention.kv_cache.offload import (
        _validate_offload_host_tensor,
    )

    page_tokens = 96
    row_shape = (1, 64)
    row_bytes = 64 * 2
    field_bytes = page_tokens * row_bytes
    spec = _spec("full_attention", "full_history", page_tokens)

    for num_fields in (1, 2):
        fids = tuple(f"layer.{i}.kv" for i in range(num_fields))
        plan = plan_mod.pack(
            (
                (
                    spec,
                    tuple(
                        plan_mod.CacheFieldSpec(
                            fid,
                            f"host.{fid}",
                            (page_tokens, *row_shape),
                            "bfloat16",
                            exact_page_stride=True,
                        )
                        for fid in fids
                    ),
                ),
            ),
            prefix_granularity=page_tokens,
        ).bind(3, independent_group_page_counts={"full_attention": 4})
        off = KVOffloadPolicy(
            field_ids=fids,
            hot_tokens=64,
            reserved_tokens=8,
            topk=16,
            queries=1,
            host_budget_bytes=num_fields
            * ha_mod.registered_host_bytes(4 * field_bytes),
            overlap=False,
            cyclic_tokens=0,
            selection_consumers=(),
            independent_group_ids=("full_attention",),
            require_registered_host=False,
        ).bind(request_slots=3, device_rows=256, require_registered_host=False)
        sp = st_mod.plan_cache_storage(plan, (spec,), offload=off, device="cpu")
        with patch.object(arena_mod, "SparseKVOffload", _CpuOffStub):
            arena = arena_mod.CacheArena(
                plan, "cpu", cache_group_specs=(spec,), storage_plan=sp
            )
        st = arena.unified_host_storage
        assert st is not None and st.num_host_lcm_blocks == 3
        dev_ref = torch.empty((8, *row_shape), dtype=torch.bfloat16)
        bp = st.host_buffer.data_ptr()
        for fi, fid in enumerate(fids):
            view = arena.field(fid)
            assert view.shape == (4, page_tokens, *row_shape)
            assert view[0].eq(0).all()
            assert all(
                view[b].data_ptr() == bp + st.host_field_offset(0, b, fi)
                for b in range(1, 4)
            )
            _validate_offload_host_tensor(view, row_shape, require_pinned=False)
            layout_info = _host_row_layout(view, dev_ref)
            if num_fields == 1:
                assert layout_info == (row_bytes, 1, 0, 0, row_bytes)
            else:
                assert layout_info == (
                    row_bytes,
                    page_tokens,
                    0,
                    0,
                    num_fields * field_bytes,
                )


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
@pytest.mark.parametrize("num_fields", [1, 2], ids=["contiguous", "strided"])
def test_cuda_non_power_of_two_rows_per_page_round_trip(num_fields: int) -> None:
    """Bit-exact seed_rows and copy_rows H2D/D2H round-trip across rows_per_page=96 boundaries."""
    from tokenspeed_kernel.ops.kvcache.offload import copy_rows, seed_rows

    dev = torch.device("cuda:0")
    page_tokens = 96
    row_shape = (1, 64)
    row_elems = 64
    field_bytes = page_tokens * row_elems * 2
    fids = tuple(f"layer.{i}.kv" for i in range(num_fields))
    lay = _tlayout([("full_attention", [(fid, field_bytes) for fid in fids])], n=4)
    specs = (_spec("full_attention", "full_history", page_tokens),)
    block_bytes = num_fields * field_bytes
    with _cuda_st(
        lay,
        specs,
        device=dev,
        num_parents=4,
        chunk_bytes=max(2 * block_bytes, math.lcm(block_bytes, mmap.PAGESIZE)),
        host_primary_group_ids=("full_attention",),
    ) as st:
        views = [
            st.bind_field_pages_view(
                "full_attention",
                fid,
                page_tokens=page_tokens,
                row_shape=row_shape,
                dtype=torch.bfloat16,
            )
            for fid in fids
        ]
        for fi, view in enumerate(views):
            for p in range(5):
                view[p].copy_(
                    torch.arange(page_tokens * row_elems, dtype=torch.int32)
                    .add(fi * 500 + p * 23)
                    .remainder(251)
                    .to(torch.bfloat16)
                    .view(page_tokens, *row_shape)
                )
        sibling_before = views[1].clone() if num_fields > 1 else None
        host = views[0]
        device = torch.zeros((32, *row_shape), dtype=torch.bfloat16, device=dev)
        boundary_rows = [95, 96, 191, 192, 287, 288]
        full_ids = torch.tensor(boundary_rows, dtype=torch.int64, device=dev)
        hot_ids = torch.tensor([1, 3, 5, 7, 9, 11], dtype=torch.int64, device=dev)

        # H2D via seed_rows
        keys = torch.full((32,), -1, dtype=torch.int64, device=dev)
        seeded = torch.zeros((2,), dtype=torch.int32, device=dev)
        rids = torch.tensor([1], dtype=torch.int32, device=dev)
        seed_rows(
            host,
            device,
            keys,
            seeded,
            rids,
            full_ids.view(1, -1),
            hot_ids.view(1, -1),
        )
        torch.cuda.synchronize()
        for g, h in zip(boundary_rows, hot_ids.tolist(), strict=True):
            p, t = divmod(g, page_tokens)
            assert torch.equal(device[h].cpu(), host[p, t])
        assert torch.equal(keys[hot_ids].cpu(), full_ids.cpu())

        # H2D via copy_rows
        device.zero_()
        copy_rows(host, device, full_ids, hot_ids, writeback=False)
        torch.cuda.synchronize()
        for g, h in zip(boundary_rows, hot_ids.tolist(), strict=True):
            p, t = divmod(g, page_tokens)
            assert torch.equal(device[h].cpu(), host[p, t])

        # D2H writeback via copy_rows without corrupting neighbors or sibling fields
        untouched_neighbors = {
            g: host[g // page_tokens, g % page_tokens].clone()
            for g in (94, 97, 190, 193, 286, 289)
        }
        updated = (
            torch.arange(len(boundary_rows) * row_elems, dtype=torch.int32)
            .add(101)
            .remainder(251)
            .to(torch.bfloat16)
            .view(len(boundary_rows), *row_shape)
            .to(dev)
        )
        device[hot_ids] = updated
        copy_rows(host, device, full_ids, hot_ids, writeback=True)
        torch.cuda.synchronize()
        for idx, g in enumerate(boundary_rows):
            p, t = divmod(g, page_tokens)
            assert torch.equal(host[p, t], updated[idx].cpu())
        for g, expected in untouched_neighbors.items():
            assert torch.equal(host[g // page_tokens, g % page_tokens], expected)
        if sibling_before is not None:
            assert torch.equal(views[1], sibling_before)


def test_host_chunk_boundaries_live_registered_chunks_and_null_parent(
    monkeypatch,
) -> None:
    """HostCacheStorage.host_chunk_boundaries() reads live registration chunks."""
    parent = mmap.PAGESIZE
    st = _mock_st(
        _tlayout([("full", [("layer.0.k", 0, parent)])], n=4),
        (_spec("full", "full_history", 16),),
        num_host_lcm_blocks=4,
        reserve_null_parent=True,
        block_alignment=1,
    )
    full_base = st._full_buffer.data_ptr()
    assert st.host_buffer.data_ptr() - full_base == parent
    chunks = [
        (full_base, 2 * parent),
        (full_base + 2 * parent, parent),
        (full_base + 3 * parent, 2 * parent),
    ]
    monkeypatch.setattr(st, "cuda_registration_chunks", lambda: tuple(chunks))
    assert st.host_chunk_boundaries() == (parent, 2 * parent)
    chunks[:] = [(full_base, 3 * parent), (full_base + 3 * parent, 2 * parent)]
    assert st.host_chunk_boundaries() == (2 * parent,)
    chunks.clear()
    assert st.host_chunk_boundaries() == ()


def test_raw_prefix_prepare_load_hybrid_routing(monkeypatch) -> None:
    """RawPrefix.prepare_load routes hybrid DMA-only, kernel-only, and mixed batches."""
    from tokenspeed_kernel.ops.kvcache import host_transfer as ht_mod

    from tokenspeed.runtime.cache.l2.prefix import RawPrefix

    large, small = ht_mod.HYBRID_DMA_FIELD_BYTES_THRESHOLD * 2, 4096
    geometry = ht_mod.build_host_transfer_geometry(
        rows=(
            (0, 0, 0, large, large, 0, 1, large),
            (1, 1, 0, small, small, 0, 2, small),
        ),
        layer_slices=((0, 1), (1, 1)),
        group_packing=(1, 2),
        host_group_packing=(1, 2),
        host_lcm_block_bytes=large,
        num_host_lcm_blocks=4,
        num_device_lcm_blocks=4,
        num_device_buffers=2,
    ).bind(torch.device("cpu"), non_blocking=False)
    dev_bufs = (
        torch.zeros(5 * large, dtype=torch.uint8),
        torch.zeros(9 * small, dtype=torch.uint8),
    )
    prefix = RawPrefix(
        SimpleNamespace(buffers=dev_bufs),
        SimpleNamespace(host_buffer=torch.zeros(4 * large, dtype=torch.uint8)),
        geometry=geometry,
        backend="hybrid",
    )
    ws, commits = ht_mod.HostTransferWorkspace(), []
    ws.bind_addresses = lambda _d, _h: torch.zeros(3, dtype=torch.uint64)
    orig_commit = ws.commit_block_transfers
    monkeypatch.setattr(
        ws,
        "commit_block_transfers",
        lambda n, d, *, non_blocking: (
            commits.append(n),
            orig_commit(n, d, non_blocking=non_blocking),
        )[1],
    )
    monkeypatch.setattr(ht_mod, "layer_ready_ptx_supported", lambda: True)
    lane = SimpleNamespace(workspace=ws)

    dma = prefix.prepare_load([(0, 1, 1)], lane, stream=None)
    assert (dma.backend, dma.uses_kernel, dma.flags) == (
        "dma",
        False,
        None,
    ) and commits == []
    small_only = prefix.prepare_load([(1, 2, 2)], lane, stream=None)
    assert (small_only.backend, small_only.uses_kernel) == (
        "triton",
        True,
    ) and commits == [1]
    mixed = prefix.prepare_load([(0, 1, 1), (1, 2, 2)], lane, stream=None)
    assert (mixed.backend, mixed.uses_kernel, mixed.flags) == (
        "hybrid",
        True,
        None,
    ) and commits == [1, 2]


@pytest.mark.parametrize(
    "arg_name,flag,bad_values",
    [
        (
            "async_retract_device_headroom_parents",
            "async-retract-device-headroom-parents",
            (-1, True, 2**31),
        ),
        (
            "host_affinity_threshold_pages",
            "host-affinity-threshold-pages",
            (0, -1, True, 2**31),
        ),
    ],
)
def test_server_args_and_make_config_int32_validation(
    arg_name: str, flag: str, bad_values: tuple
) -> None:
    for bad in bad_values:
        with pytest.raises(ValueError, match=flag):
            ServerArgs(model="x", **{arg_name: bad})
        with pytest.raises(ValueError, match=arg_name):
            make_config(**_sched_kw(**{arg_name: bad}))


def test_server_args_io_backend_and_coupled_offload_headroom_guard() -> None:
    with pytest.raises(ValueError, match="kvstore-io-backend"):
        ServerArgs(model="x", kvstore_io_backend="invalid")
    for valid_io in ("direct", "kernel", "hybrid"):
        assert (
            ServerArgs(model="x", kvstore_io_backend=valid_io).kvstore_io_backend
            == valid_io
        )
    coupled = dict(
        layers=[0],
        hot_tokens=64,
        host_gb=1.0,
        overlap=False,
        independent_host_groups=False,
    )
    with pytest.raises(ValueError, match="async-retract-device-headroom-parents"):
        ServerArgs(
            model="x",
            kv_offload_config=coupled,
            async_retract_device_headroom_parents=4,
        )
    args_coupled = ServerArgs(model="x", kv_offload_config=coupled)
    args_coupled.async_retract_device_headroom_parents = 4
    contract = SimpleNamespace(
        group_specs=(_spec("full", "full_history", 16),),
        prefix_granularity=16,
        independent_group_ids=frozenset(),
    )
    with pytest.raises(ValueError, match="async-retract-device-headroom-parents"):
        dev_mod._retraction_pool_request(
            args_coupled,
            contract,
            max_context_len=128,
            max_batch_size=4,
            max_resident_requests=4,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
            host_group_packing={},
            has_unified_host_storage=False,
        )


def _check_hybrid_executor_release_resume() -> None:
    """Subprocess body for real CUDA VMM release/resume with io_backend='hybrid'."""
    from tokenspeed_kernel.ops.kvcache.host_transfer import (
        HYBRID_DMA_FIELD_BYTES_THRESHOLD,
    )

    dev = torch.device("cuda:0")
    adapter = TorchMemorySaverAdapter.create(enable=True, device="cuda:0")
    large, small = HYBRID_DMA_FIELD_BYTES_THRESHOLD * 2, 4096
    with adapter.region(tag="kv_cache", enable_cpu_backup=False):
        dev_large = torch.zeros((4, large), dtype=torch.uint8, device=dev)
        dev_small = torch.zeros((8, small), dtype=torch.uint8, device=dev)
    dev_large[1].fill_(0x6B)
    dev_small[2].fill_(0x9D)
    lay = _tlayout(
        [("kda", [("l0.kda", 0, large)]), ("meta", [("l0.meta", 1, small)])],
        n=3,
        pack=(1, 2),
        bufs=(dev_large, dev_small),
        cons=(("l0.kda", "l0.meta"),),
    )
    specs = (_spec("kda", "state"), _spec("meta", "full_history", 16))
    pool = _stub_pool(lay, specs)
    pool.arena.memory_saver_adapter = adapter
    stream = torch.cuda.current_stream(dev)
    with _cuda_st(lay, specs, device=dev, num_parents=4, chunk_bytes=2 * large) as st:
        ex = _make_ex(pool, io_backend="hybrid", host_storage=st)
        try:
            assert ex._transfer_geometry.hybrid_dma_group_ids == frozenset({0})
            rows_dev = ex._transfer_geometry.device_rows
            assert rows_dev is not None
            rows_ptr, rows_snap = rows_dev.data_ptr(), rows_dev.view(torch.uint8).cpu()
            meta_host = st.group_packing[1] + 1
            with (
                patch.object(l2_mod.Cache, "WriteBackOp", _FakeWOp),
                patch.object(l2_mod.Cache, "LoadBackOp", _FakeLOp),
            ):
                ex.submit_write_backs(
                    [_FakeWOp(1, [0, 1], [1, 2], [1, meta_host])],
                    prerequisite_stream=stream,
                    fence_stream=stream,
                )
                torch.cuda.synchronize()
                assert [int(e.op_id) for e in ex.poll_results()] == [1]

            ex.write_stream.synchronize()
            ex.load_stream.synchronize()
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            adapter.pause()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                seg["total_size"]
                for seg in torch.cuda.memory_snapshot()
                if seg["device"] == torch.cuda.current_device()
                and tuple(seg["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes

            adapter.resume()
            assert ex._transfer_geometry.device_rows.data_ptr() == rows_ptr
            assert torch.equal(
                ex._transfer_geometry.device_rows.view(torch.uint8).cpu(), rows_snap
            )
            dev_large.zero_()
            dev_small.zero_()
            with patch.object(l2_mod.Cache, "LoadBackOp", _FakeLOp):
                ex.submit_load_backs(
                    [_FakeLOp(2, [0, 1], [1, meta_host], [2, 3])],
                    prerequisite_stream=stream,
                )
                torch.cuda.synchronize()
                assert [int(e.op_id) for e in ex.poll_results()] == [2]
            assert dev_large[2].eq(0x6B).all() and dev_small[3].eq(0x9D).all()
        finally:
            ex.shutdown()


@pytest.mark.skipif(
    not CUDA_AVAILABLE or torch.version.hip is not None,
    reason="requires native NVIDIA CUDA VMM memory-saver hooks",
)
def test_hybrid_executor_release_resume_zero_ordinary_gpu_occupancy() -> None:
    """Hybrid HostCacheExecutor keeps all device tables inside the memory-saver
    cache_transfer region (zero ordinary CUDA allocator leak on release)."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_unified_host_pool import "
                "_check_hybrid_executor_release_resume; "
                "_check_hybrid_executor_release_resume()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
