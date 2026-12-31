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

"""A PD rank's cache arena comes from a pool its RDMA NICs register at a single
charge where ordinary device memory is charged twice, and gives the pool's
memory back with its storage."""

from __future__ import annotations

import os
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.cache_pool_test_utils import make_arena, make_mha_memory_plan

import pytest
import torch
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.rdma import device_registration_charges_memory

from tokenspeed.runtime.pd.host_peer import cache_arena_pool, mooncake_library

register_cuda_ci(
    est_time=5,
    suite="runtime-1gpu",
    exclusive_gpu="reads device-wide free memory",
)

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)

# Large enough that a second charge cannot hide in allocator rounding.
_ARENA_TOKENS = 1 << 18


def _arena_plan():
    return make_mha_memory_plan(
        size=_ARENA_TOKENS,
        prefix_granularity=64,
        layer_num=4,
        kv_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
    )


def _rdma_devices() -> list[str]:
    root = "/sys/class/infiniband"
    return sorted(os.listdir(root)) if os.path.isdir(root) else []


def test_a_rank_outside_pd_allocates_its_arena_from_the_ordinary_allocator() -> None:
    assert (
        cache_arena_pool(
            disaggregation_mode="null",
            ib_device="",
            enable_memory_saver=True,
            device="cuda:0",
        )
        is None
    )


@requires_gpu
def test_the_arena_takes_its_device_regions_from_the_pool_and_returns_them() -> None:
    device = f"cuda:{torch.cuda.current_device()}"
    plan = _arena_plan()
    pool = torch.cuda.MemPool()
    arena = make_arena(plan, device, device_pool=pool)
    segments = pool.snapshot()
    assert sum(segment["total_size"] for segment in segments) >= plan.arena_bytes
    assert {start for start, _ in arena.registration_regions()} <= {
        segment["address"] for segment in segments
    }
    del pool
    torch.cuda.synchronize()
    reserved = torch.cuda.memory_reserved()
    # A probe arena's release leaves the replacement all of its memory.
    arena.release_probe_storage()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() <= reserved - plan.arena_bytes


@requires_gpu
def test_the_arena_refuses_a_pool_under_the_memory_saver() -> None:
    device = f"cuda:{torch.cuda.current_device()}"
    with pytest.raises(ValueError, match="memory saver"):
        make_arena(
            _arena_plan(),
            device,
            device_pool=torch.cuda.MemPool(),
            enable_memory_saver=True,
        )


@requires_gpu
def test_a_charged_rank_registers_its_arena_through_the_host_at_one_charge() -> None:
    devices = _rdma_devices()
    current = torch.cuda.current_device()
    if not current_platform().is_amd or not devices:
        pytest.skip("requires an AMD GPU and an RDMA device")
    # Build the arena on a non-current device when another is visible.
    index = next(
        (
            candidate
            for candidate in range(torch.cuda.device_count())
            if candidate != current
        ),
        current,
    )
    if not device_registration_charges_memory(index, devices[:1]):
        pytest.skip("this driver charges RDMA registration once")
    tokenspeed_engine = pytest.importorskip("tokenspeed_engine")
    device = f"cuda:{index}"
    with pytest.raises(ValueError, match="memory-saver"):
        cache_arena_pool(
            disaggregation_mode="decode",
            ib_device=devices[0],
            enable_memory_saver=True,
            device=device,
        )
    plan = _arena_plan()
    free_before = torch.cuda.mem_get_info(index)[0]
    pool = cache_arena_pool(
        disaggregation_mode="prefill",
        ib_device=devices[0],
        enable_memory_saver=False,
        device=device,
    )
    assert pool is not None
    assert pool.allocator_device == index
    arena = make_arena(plan, device, device_pool=pool)
    # The Rust host's own load of the TokenSpeed entry points and its
    # registration call (ts_mooncake_register).
    engine = tokenspeed_engine.TransferEngine(
        library=mooncake_library(),
        hostname="127.0.0.1",
        protocol="rdma",
        device_filter=devices[0],
    )
    for start, length in arena.registration_regions():
        engine.register(start, length)
    charged = free_before - torch.cuda.mem_get_info(index)[0]
    assert plan.arena_bytes // 2 <= charged <= plan.arena_bytes * 3 // 2, charged
    for start, _ in arena.registration_regions():
        engine.unregister(start)
    del engine
    arena.release_probe_storage()
    torch.cuda.synchronize()
    assert torch.cuda.mem_get_info(index)[0] >= free_before - (64 << 20)
