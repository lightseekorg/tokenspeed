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

"""Scenario 1 end-to-end GPU tests (RFC 0008 M3):

Unified single AoS HostCacheStorage feeding BOTH SparseKVOffload (primary_tier=Host)
and HostCacheExecutor (unified retraction snapshots, zero duplicate CPU DRAM),
AoS HostCompact CPU memcpy 0-ULP + SparseKVOffload reset, and forced retract/restore
0-ULP decode parity on CUDA.
"""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.unified_host_test_utils import (
    ArenaPoolView,
    DmaSlotStateExporter,
    hybrid_unified_arena,
    make_host_cache_executor,
    make_restore_op,
    make_snapshot_op,
    seed_offload_pages,
    snapshot_pool_req,
)

import numpy as np
import pytest
import torch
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

from tokenspeed.runtime.cache.transfer.ops import HostTier, RestoreOp, SnapshotOp

register_cuda_ci(est_time=30, suite="runtime-1gpu")


def _make_scenario1_executor(arena, slot_state: torch.Tensor):
    return make_host_cache_executor(
        ArenaPoolView(arena),
        l2_tier=False,
        snapshot_pool=snapshot_pool_req(max_retracted=4, tail=1),
        slot_state_exporters=[DmaSlotStateExporter(tensor=slot_state)],
        block_alignment=1,
        host_storage=arena.unified_host_storage,
        unified_snapshot_storage=True,
        host_primary_group_ids=("full_attention",),
    )


def _adapt_retraction_ops(plan) -> tuple[list, bool, bool]:
    exec_ops, saw_snap, saw_rest = [], False, False
    for op in plan.cache:
        is_snap = isinstance(op, Cache.SnapshotOp)
        if not (is_snap or isinstance(op, Cache.RestoreOp)):
            continue
        saw_snap |= is_snap
        saw_rest |= not is_snap
        for i, op_id in enumerate(op.op_ids):
            gids = list(op.group_ids[i])
            assert (
                1 not in gids
            )  # ZERO full_attention blocks in SnapshotOp / RestoreOp!
            rows = [
                (int(g), int(s), int(d))
                for g, s, d in zip(gids, op.src_pages[i], op.dst_pages[i], strict=True)
            ]
            common = dict(
                request_id=str(op.request_ids[i]),
                admission_id=0,
                pool_index=int(op.request_pool_indices[i]),
                snapshot_slot=int(op.snapshot_slots[i]),
            )
            if is_snap:
                exec_ops.append(make_snapshot_op(int(op_id), rows, **common))
            else:
                tiers = [HostTier(int(t)) for t in op.source_tiers[i]]
                exec_ops.append(make_restore_op(int(op_id), rows, tiers, **common))
    return exec_ops, saw_snap, saw_rest


def _ack_done_events(sched, executor) -> None:
    ack_ev, has_ack = ExecutionEvent(), False
    for ack in executor.poll_results():
        if not hasattr(ack, "op_id"):
            continue
        name = type(ack).__name__
        ev_cls = (
            Cache.SnapshotDoneEvent
            if "Snapshot" in name
            else Cache.RestoreDoneEvent if "Restore" in name else None
        )
        if ev_cls is not None:
            done = ev_cls()
            done.op_id = int(ack.op_id)
            ack_ev.add_event(done)
            has_ack = True
    if has_ack:
        sched.advance(ack_ev)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_shared_single_host_storage_zero_duplicate_dram():
    with hybrid_unified_arena() as arena:
        storage = arena.unified_host_storage
        assert storage is not None and storage.has_null_parent
        assert "full_attention" in storage.host_primary_group_ids
        assert storage.num_host_lcm_blocks >= 4

        buf_start = storage._full_buffer.data_ptr()
        buf_end = buf_start + storage._full_buffer.numel()
        for fid in ("layer.1.latent_kv", "layer.2.latent_kv"):
            host_view = arena.offload.fields[fid].host
            assert host_view.is_pinned() and host_view.ndim == 3
            assert buf_start <= host_view.data_ptr() < buf_end
            assert host_view.data_ptr() == arena.field(fid).data_ptr()

        slot_state = torch.zeros((10, 64), dtype=torch.bfloat16, device="cuda:0")
        executor = _make_scenario1_executor(arena, slot_state)
        assert executor.host_storage is storage and executor.snapshot_storage is storage
        assert executor.num_host_pages == storage.num_host_lcm_blocks + 1
        assert executor.num_snapshot_pages == 1 and executor.max_retracted_requests == 4
        assert executor.blob_arena is not None

        va_before = {
            fid: arena.offload.fields[fid].host.data_ptr()
            for fid in ("layer.1.latent_kv", "layer.2.latent_kv")
        }
        arena.release_host_storage()
        assert arena.restore_host_storage() == {"unified_host_storage"}
        for fid, ptr in va_before.items():
            assert arena.offload.fields[fid].host.data_ptr() == ptr
            assert arena.offload.fields[fid].host.is_pinned()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_aos_host_compact_cpu_memcpy_zero_ulp_and_offload_reset():
    with hybrid_unified_arena() as arena:
        storage, offload = arena.unified_host_storage, arena.offload
        assert storage is not None and offload is not None
        f1, f2 = storage.field("layer.1.latent_kv"), storage.field("layer.2.latent_kv")
        torch.manual_seed(42)
        src1_f1, src1_f2 = torch.randn_like(f1[1]), torch.randn_like(f2[1])
        src2_f1, src2_f2 = torch.randn_like(f1[2]), torch.randn_like(f2[2])
        f1[1].copy_(src1_f1)
        f2[1].copy_(src1_f2)
        f1[2].copy_(src2_f1)
        f2[2].copy_(src2_f2)

        stream = torch.cuda.current_stream("cuda:0")
        hot_rows = seed_offload_pages(
            offload, ("layer.1.latent_kv",), req_slot=1, page_id=1, stream=stream
        )
        assert int(offload.fields["layer.1.latent_kv"].seeded[1].item()) == 1

        storage.copy_blocks(
            {"full_attention": np.array([[1, 5], [2, 6]], dtype=np.int32)}
        )
        assert torch.equal(f1[5], src1_f1) and torch.equal(f2[5], src1_f2)
        assert torch.equal(f1[6], src2_f1) and torch.equal(f2[6], src2_f2)

        # Cycle-safe swap 5 <-> 6 preserves 0-ULP bytes.
        storage.copy_blocks(
            {"full_attention": np.array([[5, 6], [6, 5]], dtype=np.int32)}
        )
        assert torch.equal(f1[6], src1_f1) and torch.equal(f2[6], src1_f2)
        assert torch.equal(f1[5], src2_f1) and torch.equal(f2[5], src2_f2)

        storage.zero_blocks({"full_attention": np.array([1, 2], dtype=np.int32)})
        assert torch.count_nonzero(f1[1]) == 0 and torch.count_nonzero(f2[2]) == 0
        assert torch.equal(f1[6], src1_f1) and torch.equal(f1[5], src2_f1)

        offload.reset_requests(
            torch.tensor([1], dtype=torch.int64, device="cuda:0"), stream=stream
        )
        stream.synchronize()
        assert int(offload.fields["layer.1.latent_kv"].seeded[1].item()) == 0

        seed_offload_pages(
            offload, ("layer.1.latent_kv",), req_slot=1, page_id=6, stream=stream
        )
        assert int(offload.fields["layer.1.latent_kv"].seeded[1].item()) == 1
        assert torch.equal(
            offload.fields["layer.1.latent_kv"].device[hot_rows[0]].cpu(), src1_f1[:16]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scenario1_gpu_forced_retract_restore_zero_ulp_decode_parity():
    """Real C++ Scheduler + single shared HostCacheStorage + HostCacheExecutor + SparseKVOffload."""
    with hybrid_unified_arena() as arena:
        storage, offload = arena.unified_host_storage, arena.offload
        assert storage is not None and offload is not None
        slot_state = torch.zeros((10, 128), dtype=torch.bfloat16, device="cuda:0")
        executor = _make_scenario1_executor(arena, slot_state)
        assert executor.snapshot_storage is executor.host_storage is storage

        cfg = SchedulerConfig()
        cfg.role = SchedulerConfig.Role.Fused
        cfg.prefix_granularity = 64
        cfg.num_device_pages = arena.plan.num_lcm_blocks + 1
        cfg.num_host_pages = executor.num_host_pages
        cfg.num_snapshot_pages = executor.num_snapshot_pages
        cfg.max_retracted_requests = executor.max_retracted_requests
        cfg.retraction_parent_reserve = 1
        cfg.disable_l2_cache = True
        if hasattr(cfg, "host_store_hold_max_plans"):
            cfg.host_store_hold_max_plans = cfg.host_store_hold_max_blocks = 0
        cfg.max_scheduled_tokens = 256
        cfg.max_batch_size = cfg.max_resident_requests = 4
        cfg.decode_input_tokens = 1
        cfg.host_group_packing = list(executor.host_group_packing)
        cfg.debug_force_retraction_interval = 2
        cfg.debug_force_retraction_max_per_request = 1
        vc = arena.runtime_contract.virtual_block_counts
        cfg.cache_groups = [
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
                cache_blocks_per_lcm_block=executor.host_group_packing[1],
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
        ]
        sched = Scheduler(cfg)
        req = RequestSpec()
        req.request_id, req.tokens, req.max_new_tokens = (
            "decode-req",
            list(range(100, 196)),
            4,
        )
        sched.submit_requests([req])

        torch.manual_seed(123)
        kda_dev = arena.field("layer.0.recurrent_state")
        swa_dev = arena.field("layer.3.swa_kv")
        full_l1, full_l2 = storage.field("layer.1.latent_kv"), storage.field(
            "layer.2.latent_kv"
        )
        exp_kda = torch.randn_like(kda_dev[1])
        exp_swa = torch.randn((2, 64, 576), dtype=swa_dev.dtype, device="cuda:0")
        exp_blob = torch.randn((128,), dtype=torch.bfloat16, device="cuda:0")
        exp_l1, exp_l2 = torch.randn((96, 576), dtype=torch.bfloat16), torch.randn(
            (96, 576), dtype=torch.bfloat16
        )
        stream = torch.cuda.current_stream("cuda:0")

        initialized = saw_snap = saw_rest = verified = False
        next_tok = 9000
        for _ in range(25):
            plan = sched.next_execution_plan()
            host_copies = {
                g: p for g, p in plan.host_pages_to_copy_arrays().items() if len(p)
            }
            if host_copies:
                stream.synchronize()
                storage.copy_blocks(host_copies)
            for gid, pairs in plan.pages_to_copy_arrays().items():
                for src_p, dst_p in pairs:
                    if gid == "kda_state":
                        kda_dev[int(dst_p)].copy_(kda_dev[int(src_p)])
                    elif gid == "draft_swa":
                        s0, d0 = int(src_p) * 64, int(dst_p) * 64
                        swa_dev[d0 : d0 + 64].copy_(swa_dev[s0 : s0 + 64])

            exec_ops, snap_hit, rest_hit = _adapt_retraction_ops(plan)
            saw_snap |= snap_hit
            saw_rest |= rest_hit
            if exec_ops:
                executor.submit_write_backs(
                    exec_ops, prerequisite_stream=stream, fence_stream=stream
                )
                executor.submit_load_backs(exec_ops, prerequisite_stream=stream)
                restore_slots = [
                    o.request_pool_index for o in exec_ops if isinstance(o, RestoreOp)
                ]
                if restore_slots:
                    offload.reset_requests(
                        torch.tensor(restore_slots, dtype=torch.int64, device="cuda:0"),
                        stream=stream,
                    )
                executor.write_stream.synchronize()
                executor.load_stream.synchronize()
                if any(isinstance(o, SnapshotOp) for o in exec_ops):
                    kda_dev.zero_()
                    swa_dev.zero_()
                    slot_state.zero_()
                    stream.synchronize()
                _ack_done_events(sched, executor)

            if plan.state_commit_fence is not None:
                fev, done = ExecutionEvent(), Cache.StateCommitDoneEvent()
                done.op_id = int(plan.state_commit_fence)
                fev.add_event(done)
                sched.advance(fev)

            if plan.forward and plan.forward[0].request_ids:
                fwd = plan.forward[0]
                slot_idx = int(fwd.request_pool_indices[0])
                bt = dict(fwd.block_tables)
                kda_row = [int(p) for p in bt["kda_state"][0]]
                kda_pages = [p for p in kda_row if p > 0]
                full_pages = [int(p) for p in bt["full_attention"][0] if int(p) > 0]
                swa_pages = [int(p) for p in bt["draft_swa"][0] if int(p) > 0]

                if not initialized:
                    kda_dev[kda_pages[-1]].copy_(exp_kda)
                    for idx in (0, 1):
                        p = swa_pages[idx]
                        swa_dev[p * 64 : (p + 1) * 64].copy_(exp_swa[idx])
                    slot_state[slot_idx].copy_(exp_blob)
                    for hf, exp in ((full_l1, exp_l1), (full_l2, exp_l2)):
                        hf[full_pages[0]].copy_(exp[:64])
                        hf[full_pages[1], :32].copy_(exp[64:96])
                    seed_offload_pages(
                        offload,
                        ("layer.1.latent_kv", "layer.2.latent_kv"),
                        req_slot=slot_idx,
                        page_id=full_pages[0],
                        stream=stream,
                    )
                    assert (
                        int(offload.fields["layer.1.latent_kv"].seeded[slot_idx].item())
                        == 1
                    )
                    initialized = True
                elif not saw_rest:
                    if len(kda_row) >= 2 and kda_row[0] > 0 and kda_row[1] > 0:
                        kda_dev[kda_row[1]].copy_(kda_dev[kda_row[0]])
                elif saw_rest and not verified:
                    assert torch.equal(kda_dev[kda_pages[-1]], exp_kda)
                    for idx in (0, 1):
                        p = swa_pages[idx]
                        assert torch.equal(swa_dev[p * 64 : (p + 1) * 64], exp_swa[idx])
                    assert torch.equal(slot_state[slot_idx], exp_blob)
                    for hf, exp in ((full_l1, exp_l1), (full_l2, exp_l2)):
                        assert torch.equal(hf[full_pages[0]], exp[:64])
                        assert torch.equal(hf[full_pages[1], :32], exp[64:96])
                    assert (
                        int(offload.fields["layer.1.latent_kv"].seeded[slot_idx].item())
                        == 0
                    )
                    hot_rows = seed_offload_pages(
                        offload,
                        ("layer.1.latent_kv", "layer.2.latent_kv"),
                        req_slot=slot_idx,
                        page_id=full_pages[0],
                        stream=stream,
                    )
                    assert torch.equal(
                        offload.fields["layer.1.latent_kv"].device[hot_rows[0]].cpu(),
                        exp_l1[:16],
                    )
                    assert torch.equal(
                        offload.fields["layer.2.latent_kv"].device[hot_rows[0]].cpu(),
                        exp_l2[:16],
                    )
                    verified = True

                fwd_ev, ev = ExecutionEvent(), ForwardEvent.ExtendResult()
                ev.request_id, ev.tokens = "decode-req", [next_tok]
                next_tok += 1
                fwd_ev.add_event(ev)
                if verified:
                    fin = ForwardEvent.Finish()
                    fin.request_id = "decode-req"
                    fwd_ev.add_event(fin)
                sched.advance(fwd_ev)
                if verified:
                    break

        assert saw_snap and saw_rest and verified
        assert sched.clear_cache()
        assert sched.host_pool_free_blocks() == storage.num_host_lcm_blocks
        assert sched.empty_lcm_blocks() == arena.plan.num_lcm_blocks
