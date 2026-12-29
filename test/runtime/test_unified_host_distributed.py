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

"""Distributed Gloo budget agreement and E2E retract/restore tests for Unified HostPool."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_engine.scheduler import (
    AttnKind,
    Cache,
    CacheGroupConfig,
    CacheTier,
    ExecutionEvent,
    ForwardEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)

from tokenspeed.runtime.cache.host_allocation import HostDramAllocator
from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
from tokenspeed.runtime.cache.transfer.layout import layout_from_storage_regions
from tokenspeed.runtime.cache.transfer.ops import (
    CacheTransfer,
    HostTier,
    RestoreOp,
    SnapshotOp,
)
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
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    compute_offload_capacity,
    independent_offload_page_counts,
    plan_cache_storage,
)

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    exclusive_group="process-groups",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="SM90+ sparse offload and process-group unified host tests",
)


def _is_hopper_plus() -> bool:
    if not (torch.cuda.is_available() and torch.version.cuda is not None):
        return False
    from tokenspeed_kernel.platform import current_platform

    return current_platform().is_hopper_plus


def _gloo_budget_worker(rank: int, world_size: int, rendezvous: str, out_dir: str):
    dist.init_process_group(
        backend="gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    try:
        alloc = HostDramAllocator(
            device=torch.device("cpu"),
            numa_node=None,
            nprocs_per_node=1,
            register_chunk_bytes=0,
            register_serialize=False,
        )
        with patch.object(
            alloc,
            "available_rank_bytes",
            return_value=((100 if rank == 0 else 40) << 20, "fake"),
        ):
            kw = dict(
                lcm_block_bytes=8 << 20,
                headroom_bytes=0,
                reserve_null_parent=True,
                world_cpu_group=dist.group.WORLD,
            )
            agreed = alloc.resolve_num_lcm_blocks(
                explicit_budget_bytes=None, **kw
            ).num_host_lcm_blocks
            failed = False
            try:
                alloc.resolve_num_lcm_blocks(explicit_budget_bytes=80 << 20, **kw)
            except MemoryError:
                failed = True
        Path(out_dir, f"rank_{rank}.json").write_text(
            json.dumps({"agreed": agreed, "failed": failed})
        )
    finally:
        dist.destroy_process_group()


def test_gloo_two_rank_budget_min_and_fail_fast(tmp_path) -> None:
    mp.spawn(
        _gloo_budget_worker,
        args=(2, (tmp_path / "rv").as_uri(), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    for r in range(2):
        item = json.loads(Path(tmp_path, f"rank_{r}.json").read_text())
        assert item["agreed"] == 4 and item["failed"] is True


class _ArenaPoolView:
    def __init__(self, arena: CacheArena) -> None:
        self.arena, self.load_trackers = arena, []

    def cache_transfer_layout(self):
        return layout_from_storage_regions(
            self.arena.plan,
            self.arena.storage_plan,
            self.arena.regions,
            consumers=tuple((f.field_id,) for f in self.arena.plan.fields),
            group_ids=tuple(s.group_id for s in self.arena.cache_group_specs),
        )

    def register_layerwise_load_tracker(self, t) -> None:
        self.load_trackers.append(t)


class _TensorSlotExporter:
    token_derived_slot_state = constant_slot_state = ()

    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows

    def slot_state_rows(self, slot: int):
        return [self.rows[slot]]

    def slot_state_bytes(self) -> int:
        return slot_state_image_bytes(self.slot_state_rows(0))

    def export_slot_state(self, slot, out, stream, *, admission_id) -> None:
        del admission_id
        pack_slot_rows(self.slot_state_rows(slot), out, stream)

    def import_slot_state(self, slot, src, stream, *, admission_id) -> None:
        del admission_id
        unpack_slot_rows(self.slot_state_rows(slot), src, stream)


@contextmanager
def _hybrid_arena():
    P, D = 64, 576
    kda = CacheGroupSpec(
        group_id="kda_state",
        attn_kind="state",
        transfer_policy="latest_snapshot",
        replayable=False,
    )
    full = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=P,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    swa = CacheGroupSpec(
        group_id="draft_swa",
        attn_kind="sliding_window",
        rows_per_page=P,
        entry_stride_tokens=1,
        sliding_window_tokens=128,
        transfer_policy="full_suffix",
        replayable=False,
    )
    specs, fids = (kda, full, swa), ("layer.1.latent_kv", "layer.2.latent_kv")
    layout = pack(
        (
            (
                kda,
                (
                    CacheFieldSpec(
                        "layer.0.recurrent_state", "shared", (1, D, 128), "bfloat16"
                    ),
                ),
            ),
            (
                full,
                tuple(
                    CacheFieldSpec(
                        f, f"host.{f}", (P, D), "bfloat16", exact_page_stride=True
                    )
                    for f in fids
                ),
            ),
            (swa, (CacheFieldSpec("layer.3.swa_kv", "shared", (P, D), "bfloat16"),)),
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
    indep = independent_offload_page_counts(layout, off)
    _, bound = compute_offload_capacity(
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
    arena = CacheArena(
        plan,
        "cuda:0",
        cache_group_specs=specs,
        enable_memory_saver=False,
        storage_plan=plan_cache_storage(plan, specs, offload=bound, device="cuda:0"),
    )
    try:
        yield arena
    finally:
        arena.release_probe_storage()


def _seed(offload, req_slot: int, page_id: int, stream):
    offload.begin(
        torch.tensor([req_slot], dtype=torch.int32, device="cuda:0"),
        num_extends=0,
        stream=stream,
    )
    h0, hot0 = (
        page_id * 64,
        req_slot * offload.config.buffer_tokens + offload.config.hot_tokens,
    )
    hr = torch.arange(h0, h0 + 16, dtype=torch.int64, device="cuda:0").unsqueeze(0)
    ho = torch.arange(hot0, hot0 + 16, dtype=torch.int64, device="cuda:0").unsqueeze(0)
    for fid in ("layer.1.latent_kv", "layer.2.latent_kv"):
        offload.seed(fid, hr, ho)
    stream.synchronize()
    return ho


@pytest.mark.skipif(not _is_hopper_plus(), reason="requires NVIDIA SM90+ CUDA")
def test_unified_retract_restore_e2e_zero_ulp_parity() -> None:
    """Real C++ Scheduler + shared HostCacheStorage + HostCacheExecutor + SparseKVOffload."""
    with _hybrid_arena() as arena:
        st, offload = arena.unified_host_storage, arena.offload
        assert st is not None and offload is not None
        slot_state = torch.zeros((10, 128), dtype=torch.bfloat16, device="cuda:0")
        ex_kw = dict(
            l2_tier=False,
            host_ratio=0.0,
            host_size_gb=0.0,
            host_register_chunk_bytes=0,
            host_register_serialize=False,
            release_host_cache_on_sleep=False,
            release_snapshot_on_sleep=False,
            host_l2_allocator=None,
            host_headroom_bytes=0,
            snapshot_pool=RetractionPoolRequest(0.0, None, 4, 1),
            slot_state_exporters=[_TensorSlotExporter(slot_state)],
            io_backend="direct",
            huffman_config=None,
            block_alignment=1,
            attn_tp_rank=0,
            kvp_rank=0,
            nprocs_per_node=1,
            world_cpu_group=None,
            host_storage=st,
            unified_snapshot_storage=True,
            host_primary_group_ids=("full_attention",),
        )
        ex = HostCacheExecutor(_ArenaPoolView(arena), **ex_kw)
        assert (
            ex.snapshot_storage is ex.host_storage is st and ex.num_snapshot_pages == 1
        )

        cfg = SchedulerConfig()
        vc = arena.runtime_contract.virtual_block_counts
        for k, v in dict(
            role=SchedulerConfig.Role.Fused,
            prefix_granularity=64,
            disable_l2_cache=True,
            num_device_pages=arena.plan.num_lcm_blocks + 1,
            num_host_pages=ex.num_host_pages,
            num_snapshot_pages=1,
            max_retracted_requests=ex.max_retracted_requests,
            retraction_parent_reserve=1,
            max_scheduled_tokens=256,
            max_batch_size=4,
            max_resident_requests=4,
            decode_input_tokens=1,
            host_group_packing=list(ex.host_group_packing),
            debug_force_retraction_interval=2,
            debug_force_retraction_max_per_request=1,
            cache_groups=[
                CacheGroupConfig(
                    group_id="kda_state",
                    block_granularity=0,
                    total_pages=vc["kda_state"],
                    attn_kind=AttnKind.State,
                    cache_blocks_per_lcm_block=1,
                    primary_tier=CacheTier.Device,
                ),
                CacheGroupConfig(
                    group_id="full_attention",
                    block_granularity=64,
                    total_pages=vc["full_attention"],
                    attn_kind=AttnKind.Full,
                    cache_blocks_per_lcm_block=ex.host_group_packing[1],
                    primary_tier=CacheTier.Host,
                ),
                CacheGroupConfig(
                    group_id="draft_swa",
                    block_granularity=64,
                    total_pages=vc["draft_swa"],
                    attn_kind=AttnKind.SlidingWindow,
                    sliding_window_tokens=128,
                    cache_blocks_per_lcm_block=2,
                    primary_tier=CacheTier.Device,
                ),
            ],
        ).items():
            setattr(cfg, k, v)
        sched, req = Scheduler(cfg), RequestSpec()
        req.request_id, req.tokens, req.max_new_tokens = (
            "decode-req",
            list(range(100, 196)),
            4,
        )
        sched.submit_requests([req])

        torch.manual_seed(123)
        kda_d, swa_d = (
            arena.field("layer.0.recurrent_state"),
            arena.field("layer.3.swa_kv"),
        )
        fl1, fl2 = st.field("layer.1.latent_kv"), st.field("layer.2.latent_kv")
        ek, es = (
            torch.randn_like(kda_d[1]),
            torch.randn((2, 64, 576), dtype=swa_d.dtype, device="cuda:0"),
        )
        eb = torch.randn((128,), dtype=torch.bfloat16, device="cuda:0")
        el1, el2 = (
            torch.randn((96, 576), dtype=torch.bfloat16),
            torch.randn((96, 576), dtype=torch.bfloat16),
        )
        stream = torch.cuda.current_stream("cuda:0")

        init = saw_snap = saw_rest = verified = False
        ntok = 9000
        for _ in range(25):
            plan = sched.next_execution_plan()
            for gid, pairs in plan.pages_to_copy_arrays().items():
                if not len(pairs):
                    continue
                if gid == "full_attention":
                    stream.synchronize()
                    st.copy_blocks({"full_attention": pairs})
                else:
                    for s, d in pairs:
                        if gid == "kda_state":
                            kda_d[int(d)].copy_(kda_d[int(s)])
                        elif gid == "draft_swa":
                            swa_d[int(d) * 64 : (int(d) + 1) * 64].copy_(
                                swa_d[int(s) * 64 : (int(s) + 1) * 64]
                            )

            ops = []
            for op in plan.cache:
                is_s = isinstance(op, Cache.SnapshotOp)
                if not (is_s or isinstance(op, Cache.RestoreOp)):
                    continue
                saw_snap |= is_s
                saw_rest |= not is_s
                for i, oid in enumerate(op.op_ids):
                    gids = list(op.group_ids[i])
                    assert 1 not in gids  # ZERO full_attention D2H/H2D transfers.
                    rows = tuple(
                        CacheTransfer(int(g), int(s), int(d), "", 0)
                        for g, s, d in zip(
                            gids, op.src_pages[i], op.dst_pages[i], strict=True
                        )
                    )
                    cm = dict(
                        op_id=int(oid),
                        request_id=str(op.request_ids[i]),
                        admission_id=0,
                        request_pool_index=int(op.request_pool_indices[i]),
                        snapshot_slot=int(op.snapshot_slots[i]),
                        transfers=rows,
                    )
                    ops.append(
                        SnapshotOp(source_pinned=bool(op.source_pinned[i]), **cm)
                        if is_s
                        else RestoreOp(
                            source_tier=tuple(
                                HostTier(int(t)) for t in op.source_tiers[i]
                            ),
                            **cm,
                        )
                    )

            if ops:
                ex.submit_write_backs(
                    ops, prerequisite_stream=stream, fence_stream=stream
                )
                ex.submit_load_backs(ops, prerequisite_stream=stream)
                rslots = [o.request_pool_index for o in ops if isinstance(o, RestoreOp)]
                if rslots:
                    offload.reset_requests(
                        torch.tensor(rslots, dtype=torch.int64, device="cuda:0"),
                        stream=stream,
                    )
                ex.write_stream.synchronize()
                ex.load_stream.synchronize()
                if any(isinstance(o, SnapshotOp) for o in ops):
                    kda_d.zero_()
                    swa_d.zero_()
                    slot_state.zero_()
                    stream.synchronize()
                aev, has_a = ExecutionEvent(), False
                for ack in ex.poll_results():
                    cls = (
                        Cache.SnapshotDoneEvent
                        if "Snapshot" in type(ack).__name__
                        else (
                            Cache.RestoreDoneEvent
                            if "Restore" in type(ack).__name__
                            else None
                        )
                    )
                    if cls and hasattr(ack, "op_id"):
                        dn = cls()
                        dn.op_id = int(ack.op_id)
                        aev.add_event(dn)
                        has_a = True
                if has_a:
                    sched.advance(aev)

            if plan.state_commit_fence is not None:
                fev, dn = ExecutionEvent(), Cache.StateCommitDoneEvent()
                dn.op_id = int(plan.state_commit_fence)
                fev.add_event(dn)
                sched.advance(fev)

            if plan.forward and plan.forward[0].request_ids:
                fwd = plan.forward[0]
                slot, bt = int(fwd.request_pool_indices[0]), dict(fwd.block_tables)
                kr = [int(p) for p in bt["kda_state"][0]]
                kp, fp, sp = (
                    [p for p in kr if p > 0],
                    [int(p) for p in bt["full_attention"][0] if int(p) > 0],
                    [int(p) for p in bt["draft_swa"][0] if int(p) > 0],
                )
                if not init:
                    kda_d[kp[-1]].copy_(ek)
                    slot_state[slot].copy_(eb)
                    for ix in (0, 1):
                        swa_d[sp[ix] * 64 : (sp[ix] + 1) * 64].copy_(es[ix])
                    for hf, e in ((fl1, el1), (fl2, el2)):
                        hf[fp[0]].copy_(e[:64])
                        hf[fp[1], :32].copy_(e[64:96])
                    _seed(offload, slot, fp[0], stream)
                    init = True
                elif not saw_rest:
                    if len(kr) >= 2 and kr[0] > 0 and kr[1] > 0:
                        kda_d[kr[1]].copy_(kda_d[kr[0]])
                elif not verified:
                    assert torch.equal(kda_d[kp[-1]], ek) and torch.equal(
                        slot_state[slot], eb
                    )
                    assert all(
                        torch.equal(swa_d[sp[ix] * 64 : (sp[ix] + 1) * 64], es[ix])
                        for ix in (0, 1)
                    )
                    assert all(
                        torch.equal(hf[fp[0]], e[:64])
                        and torch.equal(hf[fp[1], :32], e[64:96])
                        for hf, e in ((fl1, el1), (fl2, el2))
                    )
                    assert (
                        int(offload.fields["layer.1.latent_kv"].seeded[slot].item())
                        == 0
                    )
                    hr = _seed(offload, slot, fp[0], stream)
                    assert torch.equal(
                        offload.fields["layer.1.latent_kv"].device[hr[0]].cpu(),
                        el1[:16],
                    )
                    assert torch.equal(
                        offload.fields["layer.2.latent_kv"].device[hr[0]].cpu(),
                        el2[:16],
                    )
                    verified = True

                fev, ev = ExecutionEvent(), ForwardEvent.ExtendResult()
                ev.request_id, ev.tokens = "decode-req", [ntok]
                ntok += 1
                fev.add_event(ev)
                if verified:
                    fin = ForwardEvent.Finish()
                    fin.request_id = "decode-req"
                    fev.add_event(fin)
                sched.advance(fev)
                if verified:
                    break

        assert saw_snap and saw_rest and verified and sched.clear_cache()
        assert (
            sched.host_pool_free_blocks() == st.num_host_lcm_blocks
            and sched.empty_lcm_blocks() == arena.plan.num_lcm_blocks
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
