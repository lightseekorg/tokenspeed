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

"""Shared fixtures and builders for unified HostPool runtime tests."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tokenspeed.runtime.cache.host_allocation import (
    HostDramAllocator,
    resolve_host_numa_node,
)
from tokenspeed.runtime.cache.host_storage import HostCacheStorage
from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
from tokenspeed.runtime.cache.transfer.layout import (
    CacheField,
    CacheGroupLayout,
    CacheTransferLayout,
    layout_from_storage_regions,
)
from tokenspeed.runtime.cache.transfer.ops import (
    CacheTransfer,
    RestoreOp,
    SnapshotOp,
)
from tokenspeed.runtime.execution.device import DeviceHandle
from tokenspeed.runtime.execution.slot_state import (
    pack_slot_rows,
    slot_state_image_bytes,
    unpack_slot_rows,
)
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import KVOffloadPolicy
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    pack,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (
    SchedulerLimits,
    capacity_model,
    scheduler_role,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    compute_offload_capacity,
    independent_offload_page_counts,
    plan_cache_storage,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

CUDA_AVAILABLE = torch.cuda.is_available() and torch.version.cuda is not None
DISABLED_SNAPSHOT_POOL = RetractionPoolRequest(0.0, 0.0, 0, 0)


def is_hopper_plus() -> bool:
    if not CUDA_AVAILABLE:
        return False
    from tokenspeed_kernel.platform import current_platform

    return current_platform().is_hopper_plus


@contextmanager
def strict_no_host_sync():
    if not torch.cuda.is_available():
        yield
        return
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


def state_spec(gid: str, **kw) -> CacheGroupSpec:
    kw.setdefault("transfer_policy", "latest_snapshot")
    kw.setdefault("replayable", False)
    return CacheGroupSpec(group_id=gid, attn_kind="state", **kw)


def full_spec(gid: str, rows: int = 16, **kw) -> CacheGroupSpec:
    kw.setdefault("transfer_policy", "full_suffix")
    kw.setdefault("replayable", False)
    return CacheGroupSpec(
        group_id=gid,
        attn_kind="full_history",
        rows_per_page=rows,
        entry_stride_tokens=1,
        **kw,
    )


def swa_spec(gid: str, rows: int = 16, window: int = 128, **kw) -> CacheGroupSpec:
    kw.setdefault("transfer_policy", "full_suffix")
    kw.setdefault("replayable", False)
    return CacheGroupSpec(
        group_id=gid,
        attn_kind="sliding_window",
        rows_per_page=rows,
        entry_stride_tokens=1,
        sliding_window_tokens=window,
        **kw,
    )


def make_transfer_layout(
    group_defs: Sequence[tuple[str, Sequence[tuple]]],
    *,
    num_lcm_blocks: int = 4,
    group_packing: Sequence[int] | None = None,
    buffers: tuple | None = None,
    consumers: tuple[tuple[str, ...], ...] | None = None,
) -> CacheTransferLayout:
    """Build CacheTransferLayout from ``(group_id, fields)`` tuples.

    Each field is ``(fid, payload)``, ``(fid, buf_idx, payload)``, or
    ``(fid, buf_idx, offset, stride, payload)``.
    """
    packing = group_packing or (1,) * len(group_defs)
    bufs = buffers if buffers is not None else (torch.empty(1, dtype=torch.uint8),)
    groups, auto_consumers = [], []
    for (gid, field_defs), pack_count in zip(group_defs, packing, strict=True):
        fields, offset = [], 0
        for item in field_defs:
            if len(item) == 2:
                fid, payload = item
                buf_idx, field_off, stride = 0, offset, payload
                offset += payload
            elif len(item) == 3:
                fid, buf_idx, payload = item
                field_off, stride = 0, payload
            else:
                fid, buf_idx, field_off, stride, payload = item
            fields.append(CacheField(fid, buf_idx, field_off, stride, payload))
            auto_consumers.append((fid,))
        groups.append(CacheGroupLayout(gid, pack_count, tuple(fields)))
    return CacheTransferLayout(
        num_lcm_blocks=num_lcm_blocks,
        groups=tuple(groups),
        buffers=bufs,
        consumers=consumers if consumers is not None else tuple(auto_consumers),
    )


def make_stub_pool(
    layout: CacheTransferLayout,
    specs: Sequence[CacheGroupSpec],
    *,
    token_capacity: int = 64,
) -> SimpleNamespace:
    counts = {
        g.group_id: 1 + layout.num_lcm_blocks * g.cache_blocks_per_lcm_block
        for g in layout.groups
    }
    contract = SimpleNamespace(
        group_specs=tuple(specs),
        virtual_block_counts=counts,
        num_lcm_blocks=layout.num_lcm_blocks,
        token_capacity=token_capacity,
    )
    adapter = TorchMemorySaverAdapter.create(enable=False, device="cpu")
    arena = SimpleNamespace(
        cache_group_specs=tuple(specs),
        runtime_contract=contract,
        memory_saver_adapter=adapter,
    )
    pool = SimpleNamespace(
        arena=arena, cache_transfer_layout=lambda: layout, load_tracker=None
    )
    pool.register_layerwise_load_tracker = lambda t: setattr(pool, "load_tracker", t)
    return pool


class ArenaPoolView:
    """Minimal compute view over CacheArena exposing cache_transfer_layout()."""

    def __init__(self, arena: CacheArena) -> None:
        self.arena = arena
        self.load_trackers: list = []

    def cache_transfer_layout(self) -> CacheTransferLayout:
        return layout_from_storage_regions(
            self.arena.plan,
            self.arena.storage_plan,
            self.arena.regions,
            consumers=tuple((f.field_id,) for f in self.arena.plan.fields),
            group_ids=tuple(s.group_id for s in self.arena.cache_group_specs),
        )

    def register_layerwise_load_tracker(self, tracker) -> None:
        self.load_trackers.append(tracker)


@contextmanager
def hybrid_unified_arena(
    *,
    num_device_lcm: int = 4,
    host_budget_bytes: int = 32 << 20,
    max_resident_requests: int = 8,
    enable_memory_saver: bool = False,
):
    """Build a hybrid KDA (Device) + Full-Attn (Host offload) + SWA (Device) arena."""
    P, D = 64, 576
    kda, full, swa = (
        state_spec("kda_state"),
        full_spec("full_attention", P),
        swa_spec("draft_swa", P, 128),
    )
    specs = (kda, full, swa)
    f_kda = CacheFieldSpec(
        "layer.0.recurrent_state",
        "shared",
        (1, D, 128),
        "bfloat16",
        exact_page_stride=False,
    )
    f_full = tuple(
        CacheFieldSpec(
            f"layer.{i}.latent_kv",
            f"host.layer.{i}.latent_kv",
            (P, D),
            "bfloat16",
            exact_page_stride=True,
        )
        for i in (1, 2)
    )
    f_swa = CacheFieldSpec(
        "layer.3.swa_kv", "shared", (P, D), "bfloat16", exact_page_stride=False
    )
    layout = pack(
        ((kda, (f_kda,)), (full, f_full), (swa, (f_swa,))),
        prefix_granularity=P,
        cache_blocks_per_lcm_block={
            "kda_state": 1,
            "full_attention": 1,
            "draft_swa": 2,
        },
        max_padding_fraction=2.0,
    )
    fids = ("layer.1.latent_kv", "layer.2.latent_kv")
    policy = KVOffloadPolicy(
        field_ids=fids,
        hot_tokens=128,
        reserved_tokens=16,
        topk=64,
        queries=1,
        host_budget_bytes=host_budget_bytes,
        overlap=False,
        cyclic_tokens=16,
        selection_consumers=tuple((f, f) for f in fids),
        independent_group_ids=("full_attention",),
        require_registered_host=True,
    )
    slots = max_resident_requests + 2
    offload = policy.bind(
        request_slots=slots,
        device_rows=slots * (policy.hot_tokens + policy.reserved_tokens),
        require_registered_host=True,
    )
    indep = independent_offload_page_counts(layout, offload)
    _, bound = compute_offload_capacity(
        layout,
        specs,
        offload=offload,
        device_budget_bytes=256 << 20,
        max_lcm_blocks=num_device_lcm,
        probe_lcm_blocks=num_device_lcm,
        device="cuda:0",
        independent_group_page_counts=indep,
    )
    plan = layout.bind(num_device_lcm, independent_group_page_counts=indep)
    splan = plan_cache_storage(plan, specs, offload=bound, device="cuda:0")
    arena = CacheArena(
        plan,
        "cuda:0",
        cache_group_specs=specs,
        enable_memory_saver=enable_memory_saver,
        storage_plan=splan,
        use_unified_host_storage=True,
    )
    try:
        yield arena
    finally:
        arena.release_probe_storage()


def snapshot_pool_req(
    host_gb: float = 0.0,
    ratio: float | None = None,
    max_retracted: int = 2,
    tail: int = 0,
) -> RetractionPoolRequest:
    return RetractionPoolRequest(host_gb, ratio, max_retracted, tail)


@contextmanager
def mock_host_alloc(*, zero: bool = False):
    fn = torch.zeros if zero else torch.empty
    with (
        patch(
            "tokenspeed.runtime.cache.host_allocation.allocate_host_buffer",
            side_effect=lambda nbytes, **_kw: fn(nbytes, dtype=torch.uint8),
        ),
        patch.object(torch.Tensor, "is_pinned", return_value=True),
    ):
        yield


_STORAGE_DEFAULTS = dict(
    block_alignment=4096,
    align_host_buffer=True,
    register_chunk_bytes=0,
    register_serialize=False,
    numa_node=None,
    host_primary_group_ids=(),
)


def make_mock_host_storage(layout, specs, **overrides) -> HostCacheStorage:
    kw = {**_STORAGE_DEFAULTS, "group_specs": tuple(specs), "num_host_lcm_blocks": 3}
    kw.update(overrides)
    with mock_host_alloc():
        return HostCacheStorage(layout, **kw)


@contextmanager
def cuda_host_storage(
    layout, specs, *, device, num_parents: int, chunk_bytes: int, **overrides
):
    alloc = HostDramAllocator(
        device=device,
        numa_node=resolve_host_numa_node(device),
        register_chunk_bytes=chunk_bytes,
        register_serialize=False,
    )
    kw = {
        **_STORAGE_DEFAULTS,
        "group_specs": tuple(specs),
        "num_host_lcm_blocks": num_parents,
        "register_chunk_bytes": chunk_bytes,
        "numa_node": alloc.numa_node,
        "allocator": alloc,
        **overrides,
    }
    storage = HostCacheStorage(layout, **kw)
    try:
        yield storage
    finally:
        storage.discard(synchronized=False)


def make_host_cache_executor(pool, **overrides) -> HostCacheExecutor:
    kw = dict(
        l2_tier=True,
        host_ratio=0.0,
        host_size_gb=0.0,
        host_register_chunk_bytes=0,
        host_register_serialize=False,
        host_headroom_bytes=0,
        snapshot_pool=DISABLED_SNAPSHOT_POOL,
        slot_state_exporters=None,
        io_backend="direct",
        block_alignment=4096,
        attn_tp_rank=0,
        kvp_rank=0,
        nprocs_per_node=1,
        world_cpu_group=None,
    )
    kw.update(overrides)
    return HostCacheExecutor(pool, **kw)


class DmaSlotStateExporter:
    """Contiguous row-table SlotStateExporter for CUDA DMA or CPU tests."""

    token_derived_slot_state: tuple[str, ...] = ()
    constant_slot_state: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        device: str = "cuda",
        rows: int = 4,
        cols: int = 4,
        tensor: torch.Tensor | None = None,
    ) -> None:
        self.rows = (
            tensor
            if tensor is not None
            else torch.zeros((rows, cols), dtype=torch.int32, device=device)
        )
        self._cpu = self.rows.device.type == "cpu"

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        return [self.rows[slot]]

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(self, slot, out, stream, *, admission_id) -> None:
        del admission_id
        if self._cpu:
            out.copy_(self.rows[slot].view(torch.uint8))
        else:
            pack_slot_rows(self.slot_state_rows(slot), out, stream)

    def import_slot_state(self, slot, src, stream, *, admission_id) -> None:
        del admission_id
        if self._cpu:
            self.rows[slot].view(torch.uint8).copy_(src)
        else:
            unpack_slot_rows(self.slot_state_rows(slot), src, stream)


class FakeWriteBackOp:
    def __init__(self, op_id, groups, srcs, dsts, *, pinned: bool = False) -> None:
        self.op_ids, self.group_ids = [op_id], [list(groups)]
        self.src_pages, self.dst_pages = [list(srcs)], [list(dsts)]
        self.source_pinned = [pinned]
        self.content_hashes = [[""] * len(groups)]
        self.page_offsets = [[0] * len(groups)]


class FakeLoadBackOp:
    def __init__(self, op_id, groups, srcs, dsts) -> None:
        self.op_ids, self.group_ids = [op_id], [list(groups)]
        self.src_pages, self.dst_pages = [list(srcs)], [list(dsts)]


def _to_transfers(rows) -> tuple[CacheTransfer, ...]:
    return tuple(
        r if isinstance(r, CacheTransfer) else CacheTransfer(r[0], r[1], r[2], "", 0)
        for r in rows
    )


def make_snapshot_op(
    op_id: int,
    transfers,
    *,
    pool_index: int = 1,
    snapshot_slot: int = 1,
    source_pinned: bool = False,
    request_id: str | None = None,
    admission_id: int | None = None,
) -> SnapshotOp:
    return SnapshotOp(
        op_id=op_id,
        request_id=request_id or f"r{op_id}",
        admission_id=op_id if admission_id is None else admission_id,
        request_pool_index=pool_index,
        snapshot_slot=snapshot_slot,
        transfers=_to_transfers(transfers),
        source_pinned=source_pinned,
    )


def make_restore_op(
    op_id: int,
    transfers,
    source_tier,
    *,
    pool_index: int = 1,
    snapshot_slot: int = 1,
    request_id: str | None = None,
    admission_id: int | None = None,
) -> RestoreOp:
    return RestoreOp(
        op_id=op_id,
        request_id=request_id or f"r{op_id}",
        admission_id=op_id if admission_id is None else admission_id,
        request_pool_index=pool_index,
        snapshot_slot=snapshot_slot,
        transfers=_to_transfers(transfers),
        source_tier=tuple(source_tier),
    )


class TraceStream:
    def __init__(self, name: str, trace: list) -> None:
        self.name, self.trace = name, trace

    def synchronize(self) -> None:
        self.trace.append(f"{self.name}.synchronize")

    def wait_stream(self, other) -> None:
        self.trace.append(
            f"{self.name}.wait_stream({getattr(other, 'name', str(other))})"
        )


class StubDecodePeer:
    mode = "decode"

    def __init__(self, trace: list) -> None:
        self._trace = trace

    def execute(self, op, *, landing_fences, fence_device=None) -> None:
        del op, landing_fences, fence_device

    def release_cache_registration(self) -> None:
        self._trace.append("peer.deregister")

    def restore_cache_registration(self) -> None:
        self._trace.append("peer.register")


def make_stub_plan(**kw) -> SimpleNamespace:
    return SimpleNamespace(
        pages_to_copy_arrays=lambda: kw.get("pages_to_copy") or {},
        host_pages_to_copy_arrays=lambda: kw.get("host_copies") or {},
        host_compacted_request_slots=kw.get("host_compacted_request_slots", ()),
        pages_to_zero=kw.get("pages_to_zero") or {},
        state_folds_arrays=lambda: kw.get("state_folds") or {},
        state_commit_fence=kw.get("state_commit_fence"),
        remote_prefill=kw.get("remote_prefill"),
    )


def make_stub_device_handle(
    trace: list,
    *,
    device: str = "cpu",
    l2=None,
    kv_transfer=None,
    offload=None,
    pool=None,
    **kw,
) -> DeviceHandle:
    @contextmanager
    def _stream_cm(s):
        trace.append(f"with_stream({s.name})")
        yield

    class _Event:
        def record(self, s=None):
            trace.append(f"event.record({getattr(s, 'name', str(s))})")

        def query(self):
            return True

    arena = SimpleNamespace(
        offload=offload,
        synchronize=lambda: trace.append("arena.synchronize"),
        release_host_storage=lambda *, synchronized=False: trace.append(
            ("arena.release_host_storage", synchronized)
        ),
    )
    dev_mod = SimpleNamespace(
        Event=_Event,
        synchronize=lambda: trace.append("device.synchronize"),
        stream=_stream_cm,
    )
    executor = SimpleNamespace(
        device=device,
        device_module=dev_mod,
        execution_stream=TraceStream("execution_stream", trace),
        default_stream=TraceStream("default_stream", trace),
        token_to_kv_pool=pool if pool is not None else SimpleNamespace(arena=arena),
        attn_backend=None,
        draft_attn_backend=None,
        model_runner=SimpleNamespace(model=SimpleNamespace(modules=lambda: ())),
        draft_model_runner=None,
        complete_pending_drafting=lambda: None,
        copy_cache_pages=lambda c: trace.append(("copy_cache_pages", sorted(c))),
        zero_cache_pages=lambda p: trace.append(("zero_cache_pages", sorted(p))),
    )
    kw.setdefault("fence_l2_transfers_before_forward", False)
    return DeviceHandle(executor, host_cache_executor=l2, kv_transfer=kv_transfer, **kw)


def make_cuda_device_handle(
    *,
    arena,
    l2=None,
    default_stream=None,
    exec_stream=None,
    device: str = "cuda:0",
    **kw,
) -> tuple[DeviceHandle, torch.cuda.Stream, torch.cuda.Stream]:
    d_stream = default_stream or torch.cuda.default_stream(device)
    e_stream = exec_stream or torch.cuda.Stream(device=device)
    executor = SimpleNamespace(
        device=device,
        device_module=torch.cuda,
        execution_stream=e_stream,
        default_stream=d_stream,
        token_to_kv_pool=SimpleNamespace(arena=arena),
        attn_backend=None,
        complete_pending_drafting=lambda: None,
        copy_cache_pages=lambda _c: None,
        zero_cache_pages=lambda _p: None,
    )
    kw.setdefault("fence_l2_transfers_before_forward", False)
    return DeviceHandle(executor, host_cache_executor=l2, **kw), d_stream, e_stream


def seed_offload_pages(
    offload,
    field_ids: Sequence[str],
    *,
    req_slot: int,
    page_id: int,
    stream,
    page_tokens: int = 64,
    num_rows: int = 16,
) -> torch.Tensor:
    offload.begin(
        torch.tensor([req_slot], dtype=torch.int32, device="cuda:0"),
        num_extends=0,
        stream=stream,
    )
    h0 = page_id * page_tokens
    hot0 = req_slot * offload.config.buffer_tokens + offload.config.hot_tokens
    hist_rows = torch.arange(
        h0, h0 + num_rows, dtype=torch.int64, device="cuda:0"
    ).unsqueeze(0)
    hot_rows = torch.arange(
        hot0, hot0 + num_rows, dtype=torch.int64, device="cuda:0"
    ).unsqueeze(0)
    for fid in field_ids:
        offload.seed(fid, hist_rows, hot_rows)
    stream.synchronize()
    return hot_rows


def make_capacity_model(
    specs,
    packing,
    *,
    prefix_granularity: int,
    max_bs: int,
    max_tokens: int,
    max_ctx: int,
):
    return capacity_model(
        specs,
        prefix_granularity=prefix_granularity,
        virtual_packing=packing,
        limits=SchedulerLimits(
            role=scheduler_role("decode"),
            max_batch_size=max_bs,
            max_resident_requests=max_bs,
            max_scheduled_tokens=max_tokens,
            max_context_len=max_ctx,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
            disable_prefix_cache=False,
        ),
        independent_group_ids=("full_attention",),
    )


def make_scheduler_config_kwargs(**overrides) -> dict:
    kw = dict(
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
    kw.update(overrides)
    return kw
