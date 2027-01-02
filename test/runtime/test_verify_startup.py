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

"""Startup profiling must never alias cache parents or exceed the arena."""

import json
import os
from contextlib import nullcontext
from test.ci_system.ci_register import register_cuda_ci
from time import sleep

import pytest
import torch

from tokenspeed.runtime.execution.drafter.verify_calibration import (
    VerifyCalibration,
    VerifyCalibrationCache,
)
from tokenspeed.runtime.execution.drafter.verify_startup import (
    agree_startup_profile,
    measure_checked_startup_graph,
    measure_startup_graph,
    plan_profile_cache,
    preserve_profile_tensors,
    profile_context_endpoints,
    profile_decode_context,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

register_cuda_ci(est_time=10, suite="runtime-1gpu", exclusive_group="process-groups")


def groups():
    return (
        CacheGroupSpec(
            "history",
            "full_history",
            rows_per_page=16,
            entry_stride_tokens=4,
            replayable=False,
        ),
        CacheGroupSpec(
            "swa",
            "sliding_window",
            rows_per_page=16,
            entry_stride_tokens=1,
            sliding_window_tokens=32,
            replayable=False,
        ),
        CacheGroupSpec("state", "state", replayable=False),
    )


def plan(counts):
    return plan_profile_cache(
        groups(),
        virtual_packing={"history": 2, "swa": 4, "state": 1},
        page_counts=counts,
        batch_size=2,
        context_length=128,
        verify_width=6,
        overlap_schedule_depth=1,
    )


def test_disjoint_requests_and_physical_parents():
    packing = {"history": 2, "swa": 4, "state": 1}
    result = plan({s.group_id: 1000 for s in groups()})
    assert result is not None
    parents = set()
    for group in result:
        pages = list(range(group.first_page, group.page_stop))
        owned = {(p - 1) // packing[group.group_id] for p in pages}
        assert not parents.intersection(owned)
        parents.update(owned)
        rows = group.block_tables()
        live = [{p for p in row if p} for row in rows]
        assert not live[0].intersection(live[1])
        assert set.union(*live) == set(pages)
    assert result[0].pages_per_request == 3
    assert result[1].pages_per_request == 4
    assert result[2].pages_per_request == 2


def test_exact_capacity_and_one_page_short():
    generous = plan({s.group_id: 1000 for s in groups()})
    exact = {g.group_id: g.page_stop for g in generous}
    assert plan(exact) == generous
    for group in generous:
        short = dict(exact)
        short[group.group_id] -= 1
        assert plan(short) is None


def test_profile_clips_context_to_disjoint_hybrid_cache_capacity():
    # 512 parents, 12 attention children and two state groups per parent.
    specs = (
        CacheGroupSpec(
            "attention",
            "full_history",
            rows_per_page=128,
            entry_stride_tokens=1,
            replayable=False,
        ),
        CacheGroupSpec("state0", "state", replayable=False),
        CacheGroupSpec("state1", "state", replayable=False),
    )
    packing = {"attention": 12, "state0": 1, "state1": 1}
    counts = {name: 512 * n + 1 for name, n in packing.items()}

    def endpoints(bs, page_counts):
        def fits(context):
            return (
                plan_profile_cache(
                    specs,
                    virtual_packing=packing,
                    page_counts=page_counts,
                    batch_size=bs,
                    context_length=context,
                    verify_width=8,
                    overlap_schedule_depth=1,
                )
                is not None
            )

        return profile_context_endpoints(
            (8192, 16384),
            max_positions=16384,
            verify_width=8,
            draft_width=8,
            fits=fits,
            host_group=None,
        )

    assert endpoints(32, counts) == (8192, 16384)
    assert endpoints(48, counts) == (8192, 10224)
    assert endpoints(63, counts) == (6256,)
    assert endpoints(64, counts) == (6128,)
    assert endpoints(64, {name: 1 for name in counts}) == ()


def test_sharded_cache_is_not_silently_profiled():
    spec = CacheGroupSpec(
        "kv",
        "full_history",
        rows_per_page=16,
        entry_stride_tokens=1,
        replayable=False,
        shard_count=2,
    )
    assert (
        plan_profile_cache(
            [spec],
            virtual_packing={"kv": 2},
            page_counts={"kv": 100},
            batch_size=1,
            context_length=16,
            verify_width=6,
            overlap_schedule_depth=0,
        )
        is None
    )


def test_invalid_dimensions():
    with pytest.raises(ValueError, match="positive"):
        plan_profile_cache(
            groups(),
            virtual_packing={},
            page_counts={},
            batch_size=0,
            context_length=128,
            verify_width=6,
            overlap_schedule_depth=0,
        )


@pytest.mark.parametrize("fail", [False, True])
def test_profile_state_restores_contents_and_addresses(fail):
    storage = torch.arange(16).reshape(4, 4)
    row = storage[1]
    scalar = torch.tensor(7)
    original = storage.clone()
    address = row.data_ptr()
    try:
        with preserve_profile_tensors([row, scalar]):
            row.fill_(-1)
            scalar.zero_()
            if fail:
                raise RuntimeError("profile failed")
    except RuntimeError as error:
        assert fail and str(error) == "profile failed"
    assert row.data_ptr() == address
    assert torch.equal(storage, original)
    assert scalar.item() == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_startup_graph_measurement_replays_and_restores():
    device = torch.device("cuda", torch.cuda.current_device())
    value = torch.zeros(1024, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        value.add_(1)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        value.add_(1)
    torch.cuda.synchronize()
    value.zero_()
    calls = []

    def prepare():
        calls.append(1)
        value.zero_()

    with preserve_profile_tensors([value]):
        times = measure_startup_graph(
            graph.replay,
            prepare,
            device=device,
            host_group=None,
            warmup=2,
            samples=3,
        )
        assert torch.equal(value, torch.ones_like(value))
    assert len(calls) == 5
    assert len(times) == 3 and all(t > 0 for t in times)
    assert torch.equal(value, torch.zeros_like(value))


@pytest.mark.parametrize("failure", [0, 1, None])
def test_startup_checks_every_replay(monkeypatch, failure):
    from tokenspeed.runtime.execution.nan_guard import NanGuard

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    guard = NanGuard.create(True, 2, "cpu")
    replays = iter(range(3))

    def replay():
        guard.clear_flags()
        if next(replays) == failure:
            guard.flags[1] = 1

    times, valid = measure_checked_startup_graph(
        replay,
        lambda: None,
        nan_guard=guard,
        batch_size=2,
        device=torch.device("cuda"),
        host_group=None,
        warmup=1,
        samples=2,
    )
    assert len(times) == 2
    assert valid == (failure is None)
    assert not guard.flags.any()


def test_startup_measurement_includes_host_budget_time(monkeypatch):
    # This host-only test substitutes the unavailable GPU clock and device.
    # A fixed device duration must not hide the host budget delay.
    class DeviceEvent:
        def __init__(self, *, enable_timing):
            pass

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 0.1

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Event", DeviceEvent)
    value = torch.zeros(())

    def replay():
        sleep(0.01)
        value.add_(1)

    times = measure_startup_graph(
        replay,
        value.zero_,
        device=torch.device("cuda"),
        host_group=None,
        warmup=1,
        samples=2,
    )
    assert value.item() == 1
    assert len(times) == 2 and all(t >= 10 for t in times)


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2, reason="requires torchrun"
)
def test_startup_admission_agrees_across_real_ranks():
    import torch.distributed as dist

    if not dist.is_initialized():
        dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    group = dist.group.WORLD
    for available, bs, capacities, expected in (
        (True, 4, (4, 8, 24), True),
        (rank != world - 1, 4, (4, 8, 24), False),
        (True, 8 if rank == world - 1 else 4, (4, 8, 24), False),
        (True, 4, (4, 12, 24) if rank == world - 1 else (4, 8, 24), False),
    ):
        assert (
            agree_startup_profile(
                available=available,
                batch_size=bs,
                context_length=8192,
                capacities=capacities,
                host_group=group,
            )
            is expected
        )
    dist.barrier()


@pytest.mark.parametrize("limit", [64, 1048576])
def test_profile_reserves_draft_positions(limit):
    width, draft = 6, 5
    context = profile_decode_context(
        limit, max_positions=limit, verify_width=width, draft_width=draft
    )
    positions = torch.arange(context - width, context)
    for accepted in range(1, width + 1):
        draft_positions = positions[accepted - 1] + 1 + torch.arange(draft)
        assert draft_positions.min() >= 0
        assert draft_positions.max() < limit
    assert context == limit - draft
    assert (
        profile_decode_context(
            limit - 10, max_positions=limit, verify_width=width, draft_width=draft
        )
        == limit - 10
    )


def test_profile_rejects_insufficient_position_capacity():
    with pytest.raises(ValueError, match="cannot fit"):
        profile_decode_context(10, max_positions=10, verify_width=6, draft_width=5)


def profile():
    return VerifyCalibration.measure(
        batch_size=32,
        min_context=131072,
        max_context=132096,
        verify_width=6,
        native_samples=[20.0, 21.0, 19.0],
        adaptive_samples={128: [14.0, 13.0, 15.0], 160: [17.0, 16.0, 18.0]},
        minimum_samples=3,
    )


def test_measure_and_context_coverage():
    value = profile()
    assert value.native_step_ms == 20.0
    assert value.adaptive_step_ms == ((128, 14.0), (160, 17.0))
    assert value.sample_count == 3
    assert value.covers(batch_size=32, min_context=131072, max_context=132096)
    assert not value.covers(batch_size=31, min_context=131072, max_context=132096)
    assert not value.covers(batch_size=32, min_context=131071, max_context=132096)
    assert not value.covers(batch_size=32, min_context=131072, max_context=132097)


def test_cache_roundtrip_and_configuration_change(tmp_path):
    cache = VerifyCalibrationCache(
        tmp_path, identity={"device": "test", "revision": "a"}
    )
    assert cache.load() is None
    cache.save([profile()])
    assert cache.load() == (profile(),)
    changed = VerifyCalibrationCache(
        tmp_path, identity={"device": "test", "revision": "b"}
    )
    assert changed.load() is None
    # A copied file must not defeat identity validation.
    changed.path.write_bytes(cache.path.read_bytes())
    assert changed.load() is None
    assert not list(tmp_path.glob(".verify-*"))


def test_cache_identity_values_are_private_and_order_independent(tmp_path):
    sentinel = "synthetic-value-for-cache-privacy-test"
    identity = {
        "environment": {
            "TOKENSPEED_TEST_SECRET": sentinel,
            "CUDA_VISIBLE_DEVICES": "0",
        },
        "runtime": {"api_key": sentinel},
    }
    cache = VerifyCalibrationCache(tmp_path, identity=identity)
    cache.save([profile()])
    assert sentinel not in cache.path.read_text()
    assert "TOKENSPEED_TEST_SECRET" not in cache.path.read_text()
    assert cache.load() == (profile(),)
    reordered = VerifyCalibrationCache(
        tmp_path,
        identity={
            "runtime": {"api_key": sentinel},
            "environment": {
                "CUDA_VISIBLE_DEVICES": "0",
                "TOKENSPEED_TEST_SECRET": sentinel,
            },
        },
    )
    assert reordered.load() == (profile(),)


@pytest.mark.parametrize("change", ["name", "value", "add", "remove"])
def test_cache_environment_changes_invalidate_identity(tmp_path, change):
    environment = {"CUDA_A": "one", "NCCL_B": "two"}
    cache = VerifyCalibrationCache(tmp_path, identity={"environment": environment})
    cache.save([profile()])
    environment = dict(environment)
    if change == "name":
        environment["CUDA_NEW"] = environment.pop("CUDA_A")
    elif change == "value":
        environment["CUDA_A"] = "different"
    elif change == "add":
        environment["TOKENSPEED_C"] = "three"
    else:
        del environment["NCCL_B"]
    changed = VerifyCalibrationCache(tmp_path, identity={"environment": environment})
    assert changed.load() is None
    changed.path.write_bytes(cache.path.read_bytes())
    assert changed.load() is None


def test_cache_identity_encoding_preserves_environment_boundaries(tmp_path):
    cache = VerifyCalibrationCache(
        tmp_path, identity={"environment": {"CUDA_A": "x\nNCCL_B=y"}}
    )
    cache.save([profile()])
    separated = VerifyCalibrationCache(
        tmp_path, identity={"environment": {"CUDA_A": "x", "NCCL_B": "y"}}
    )
    assert separated.load() is None


def test_legacy_raw_identity_cache_is_a_miss(tmp_path):
    identity = {"environment": {"TOKENSPEED_TEST_SECRET": "synthetic-old-value"}}
    cache = VerifyCalibrationCache(tmp_path, identity=identity)
    cache.save([profile()])
    payload = json.loads(cache.path.read_text())
    legacy = {"version": 1, "identity": identity, "profiles": payload["profiles"]}
    cache.path.write_text(json.dumps(legacy))
    assert cache.load() is None
    assert json.loads(cache.path.read_text()) == legacy


@pytest.mark.parametrize("payload", ["{", "null", "[]", '{"version": 1}'])
def test_corrupt_cache_is_a_miss(tmp_path, payload):
    cache = VerifyCalibrationCache(tmp_path, identity={"test": 1})
    cache.path.write_text(payload)
    assert cache.load() is None


def test_invalid_cached_profile_and_version_are_misses(tmp_path):
    cache = VerifyCalibrationCache(tmp_path, identity={"test": 1})
    cache.save([profile()])
    raw = json.loads(cache.path.read_text())
    raw["profiles"][0]["native_step_ms"] = -1
    cache.path.write_text(json.dumps(raw))
    assert cache.load() is None
    cache.save([profile()])
    raw = json.loads(cache.path.read_text())
    raw["version"] = cache.VERSION + 1
    cache.path.write_text(json.dumps(raw))
    assert cache.load() is None


def test_insufficient_measurements_rejected():
    with pytest.raises(ValueError, match="insufficient"):
        VerifyCalibration.measure(
            batch_size=1,
            min_context=1,
            max_context=1,
            verify_width=6,
            native_samples=[1.0],
            adaptive_samples={2: [0.5]},
            minimum_samples=3,
        )


def test_ambiguous_context_profiles_rejected(tmp_path):
    cache = VerifyCalibrationCache(tmp_path, identity={"test": 1})
    with pytest.raises(ValueError, match="overlapping"):
        cache.save([profile(), profile()])


def test_calibration_source_fingerprint_tracks_editable_changes(tmp_path):
    from tokenspeed.runtime.execution.drafter.verify_calibration import (
        calibration_source_fingerprint,
    )

    source = tmp_path / "operator.py"
    source.write_text("value = 1\n")
    first = calibration_source_fingerprint([tmp_path])
    assert calibration_source_fingerprint([tmp_path]) == first
    source.write_text("value = 2\n")
    second = calibration_source_fingerprint([tmp_path])
    assert second != first
    native = tmp_path / "native.so"
    native.write_bytes(b"build one")
    third = calibration_source_fingerprint([tmp_path])
    assert third != second
    native.write_bytes(b"build two with changed size")
    assert calibration_source_fingerprint([tmp_path]) != third
    with pytest.raises(ValueError, match="does not exist"):
        calibration_source_fingerprint([tmp_path / "missing"])


def _hybrid_sink_swa_cache_specs():
    specs = (
        CacheGroupSpec(
            "full_attention",
            "full_history",
            rows_per_page=128,
            entry_stride_tokens=1,
            replayable=False,
        ),
        *(
            CacheGroupSpec(f"linear_attention_{i}", "state", replayable=False)
            for i in range(7)
        ),
        CacheGroupSpec(
            "draft_swa",
            "sliding_window",
            rows_per_page=128,
            entry_stride_tokens=1,
            sliding_window_tokens=2048,
            sink_tokens=16,
            replayable=False,
        ),
        CacheGroupSpec(
            "dsa_index_k",
            "full_history",
            rows_per_page=128,
            entry_stride_tokens=1,
            replayable=False,
        ),
        CacheGroupSpec(
            "tls_pooling_mean",
            "full_history",
            rows_per_page=8,
            entry_stride_tokens=16,
            replayable=False,
        ),
        CacheGroupSpec(
            "tls_index_tail",
            "full_history",
            rows_per_page=32,
            entry_stride_tokens=4,
            replayable=False,
        ),
    )
    packing = {
        "full_attention": 30,
        **{f"linear_attention_{i}": 1 for i in range(7)},
        "draft_swa": 8,
        "dsa_index_k": 135,
        "tls_pooling_mean": 1080,
        "tls_index_tail": 1080,
    }
    return specs, packing


def test_sink_swa_sparse_profile_table_preserves_absolute_columns_and_disjoint_parents():
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        compute_max_logical_pages_for_capture,
    )

    specs, packing = _hybrid_sink_swa_cache_specs()
    counts = {gid: 1000 * pack + 1 for gid, pack in packing.items()}
    ctx, width, overlap = 53240, 8, 1
    result = plan_profile_cache(
        specs,
        virtual_packing=packing,
        page_counts=counts,
        batch_size=8,
        context_length=ctx,
        verify_width=width,
        overlap_schedule_depth=overlap,
    )
    assert result is not None
    spec_by_id = {spec.group_id: spec for spec in specs}
    used_parents = set()
    for group in result:
        spec = spec_by_id[group.group_id]
        pages = list(range(group.first_page, group.page_stop))
        assert min(pages) >= 1 and max(pages) < counts[group.group_id]
        owned = {(p - 1) // packing[group.group_id] for p in pages}
        assert not used_parents.intersection(owned)
        used_parents.update(owned)
        rows = group.block_tables()
        expected_width = compute_max_logical_pages_for_capture(
            spec,
            max_context_len=ctx,
            max_tokens_per_req=width,
            overlap_schedule_depth=overlap,
        )
        assert len(rows) == 8
        assert all(len(row) == expected_width for row in rows)
        live_sets = [{p for p in row if p} for row in rows]
        for i in range(len(live_sets)):
            for j in range(i + 1, len(live_sets)):
                assert not live_sets[i].intersection(live_sets[j])
        assert set.union(*live_sets) == set(pages)

    swa = next(g for g in result if g.group_id == "draft_swa")
    # 53240 + 16 = 53256 -> 417 absolute columns, 1 sink + 18 tail = 19 physical pages/req.
    assert swa.table_width == 417
    assert swa.head_pages == 1
    assert swa.pages_per_request == 19
    swa_rows = swa.block_tables()
    # Every visible sink token [0, 16) and visible window + draft token [first_visible, ctx + 16)
    # must land on a positive, disjoint physical page; middle expired slots must be null (0).
    first_visible_page = (ctx - width + 1 - 2048) // 128
    for row in swa_rows:
        assert row[0] > 0
        assert all(row[col] == 0 for col in range(1, 417 - 18))
        assert all(row[col] > 0 for col in range(first_visible_page, 417))

    # Short context (no expired gap between sink and window) stays fully dense with zero holes.
    short = plan_profile_cache(
        specs,
        virtual_packing=packing,
        page_counts=counts,
        batch_size=8,
        context_length=2048,
        verify_width=width,
        overlap_schedule_depth=overlap,
    )
    assert short is not None
    short_swa = next(g for g in short if g.group_id == "draft_swa")
    assert short_swa.table_width is None
    assert all(p > 0 for row in short_swa.block_tables() for p in row)


def test_sink_swa_profile_cache_hybrid_capacity_monotonic():
    specs, packing = _hybrid_sink_swa_cache_specs()

    def endpoints(num_parents: int, max_positions: int, ladder=(8192, 32768, 131072)):
        counts = {gid: num_parents * pack + 1 for gid, pack in packing.items()}

        def fits(context: int) -> bool:
            return (
                plan_profile_cache(
                    specs,
                    virtual_packing=packing,
                    page_counts=counts,
                    batch_size=8,
                    context_length=context,
                    verify_width=8,
                    overlap_schedule_depth=1,
                )
                is not None
            )

        return profile_context_endpoints(
            ladder,
            max_positions=max_positions,
            verify_width=8,
            draft_width=8,
            fits=fits,
            host_group=None,
        )

    # Disjoint hybrid parent budgets with sink-bearing SWA (packing=8, window=2048, sink=16):
    # 244 parents fit up to 41,712 tokens; 543 parents fit up to 154,480 tokens.
    assert endpoints(244, 53248) == (8192, 32768, 41712)
    assert endpoints(543, 53248) == (8192, 32768, 53248)
    assert endpoints(543, 131072) == (8192, 32768, 131072)
    assert endpoints(543, 262144, ladder=(8192, 32768, 131072, 262144)) == (
        8192,
        32768,
        131072,
        154480,
    )

    # Verify strict monotonicity of allocated pages across all page-boundary alignments.
    generous = {gid: 2000 * pack + 1 for gid, pack in packing.items()}
    prev_swa_pages = 0
    for ctx in range(8, 8192, 17):
        res = plan_profile_cache(
            specs,
            virtual_packing=packing,
            page_counts=generous,
            batch_size=8,
            context_length=ctx,
            verify_width=8,
            overlap_schedule_depth=1,
        )
        assert res is not None
        swa = next(g for g in res if g.group_id == "draft_swa")
        assert swa.pages_per_request >= prev_swa_pages
        prev_swa_pages = swa.pages_per_request

    # Negative validation: invalid ProfileCacheGroup geometry is rejected.
    from tokenspeed.runtime.execution.drafter.verify_startup import ProfileCacheGroup

    with pytest.raises(ValueError, match="table_width"):
        ProfileCacheGroup("swa", 1, 10, 2, table_width=9, head_pages=1)
    with pytest.raises(ValueError, match="head_pages"):
        ProfileCacheGroup("swa", 1, 10, 2, table_width=20, head_pages=11)
