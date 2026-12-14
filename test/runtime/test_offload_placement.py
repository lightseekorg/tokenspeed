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

"""The PD contract must name the allocation actually read by attention."""

import ctypes
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=30,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="sparse KV offload CuTe kernels require NVIDIA SM90+",
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_hopper_plus,
    reason="sparse KV offload CuTe kernels require NVIDIA SM90+",
)
from tokenspeed.runtime.engine.scheduler_utils import _kv_pool_bytes
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.offload_config import KVOffloadConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    pack,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    plan_cache_storage,
)
from tokenspeed.runtime.pd.cache_protocol import build_arena_cache_transfer_contract


def _mixed_arena(prefix_granularity):
    group = CacheGroupSpec(
        group_id="full_attention",
        attn_kind="full_history",
        rows_per_page=8,
        entry_stride_tokens=1,
        transfer_policy="full_suffix",
        replayable=False,
    )
    names = ("layer.0.latent_kv", "layer.1.latent_kv")
    layout = pack(
        ((group, tuple(CacheFieldSpec(n, n, (8, 1, 32), "bfloat16") for n in names)),),
        prefix_granularity=prefix_granularity,
        cache_blocks_per_lcm_block={"full_attention": prefix_granularity // 8},
        alignment=256,
        max_padding_fraction=0.25,
    )
    config = KVOffloadConfig(
        field_ids=(names[1],),
        hot_tokens=32,
        reserved_tokens=8,
        request_slots=3,
        topk=16,
        queries=1,
        host_budget_bytes=1 << 20,
        overlap=True,
        cyclic_tokens=0,
        selection_consumers=(),
        device_rows=512,
    )
    arena = CacheArena(
        layout.bind(16),
        "cuda",
        cache_group_specs=(group,),
        storage_plan=plan_cache_storage(layout.bind(16), (group,), offload=config),
    )
    return arena, names


@pytest.mark.parametrize("prefix_granularity", [8, 16])
def test_segmented_host_device_contract_and_budget(prefix_granularity):
    arena, names = _mixed_arena(prefix_granularity)
    assert arena.field(names[0]).is_cuda
    assert arena.field(names[1]).is_pinned()
    contract, _ = build_arena_cache_transfer_contract(arena)
    for name in names:
        assert contract.field_addresses[name] == arena.field(name).data_ptr()
    # A PD writer uses the advertised landing address, not the hot device view.
    source = torch.arange(32, dtype=torch.bfloat16)
    destination = contract.field_addresses[names[1]] + 8 * 32 * 2
    ctypes.memmove(destination, source.data_ptr(), source.numel() * 2)
    assert torch.equal(arena.field(names[1])[8, 0], source)
    # Sixteen LCM blocks plus the group's dummy page share the flat row view.
    assert arena.field(names[1]).shape == (16 * prefix_granularity + 8, 1, 32)
    assert arena.compute_field(names[1]).is_cuda
    assert (
        arena.compute_field(names[1]).shape[0]
        == arena.storage_plan.workspaces[0].device_rows
    )
    assert sum(n for _, n in arena.registration_regions()) == arena.plan.arena_bytes
    assert arena.allocated_device_bytes == (
        arena.storage_plan.device_history_bytes
        + arena.storage_plan.persistent_workspace_bytes
    )
    assert arena.allocated_host_bytes == arena.storage_plan.host_bytes
    # A compute view can omit layers and cannot count authoritative host
    # history as device memory. The arena counts its regions/workspace once.
    from types import SimpleNamespace

    target = SimpleNamespace(arena=arena)
    draft = SimpleNamespace(arena=arena)
    assert _kv_pool_bytes(target, draft) == arena.allocated_device_bytes
    # Region-bound zeroing must honor stream ordering for pinned host too.
    arena.zero_blocks({"full_attention": np.array([1], dtype=np.int32)})
    torch.cuda.synchronize()
    assert arena.field(names[1])[8:16].eq(0).all()
    device_pages = arena.field(names[0]).view(-1, 8, 1, 32)
    assert device_pages[1].eq(0).all()
    with pytest.raises(ValueError, match="complete plan"):
        replace(contract, field_addresses={names[1]: destination})


@pytest.mark.parametrize("warmed", [False, True])
def test_probe_release_discards_offload_storage_with_retained_views(warmed):
    for _ in range(2):
        probe, names = _mixed_arena(8)
        if warmed:
            probe.offload.begin(
                torch.tensor([1], dtype=torch.int32, device="cuda"),
                num_extends=0,
                stream=torch.cuda.current_stream(),
            )
        buffers = list(probe.regions.values())
        for state in probe.offload.fields.values():
            buffers.extend(
                value
                for field in fields(state)
                if isinstance(value := getattr(state, field.name), torch.Tensor)
            )
        buffers.extend(
            tensor
            for tensor in (probe.offload.requests, probe.offload.valid_requests)
            if tensor is not None
        )
        retained_views = [tensor.view(-1) for tensor in buffers if tensor.numel()]
        assert all(view.untyped_storage().nbytes() > 0 for view in retained_views)

        # The startup caller drains every stream and destroys graphs before release.
        torch.cuda.synchronize()
        probe.release_probe_storage()
        probe.release_probe_storage()
        assert all(view.untyped_storage().nbytes() == 0 for view in retained_views)

        serving, _ = _mixed_arena(8)
        for name in names:
            serving.field(name).fill_(7)
            serving.compute_field(name).fill_(3)
        torch.cuda.synchronize()
        assert serving.field(names[1]).eq(7).all()
        assert all(serving.compute_field(name).eq(3).all() for name in names)


def test_hybrid_kda_pool_kv_size_uses_allocated_device_bytes():
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
        HybridKDATokenToKVPool,
    )

    arena, _ = _mixed_arena(8)
    pool = HybridKDATokenToKVPool(
        arena=arena,
        dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        quant_method=None,
        kv_lora_rank=24,
        qk_rope_head_dim=8,
        layer_num=2,
        rank=0,
        layer_types=("full_attention", "full_attention"),
    )
    assert pool.get_kv_size_bytes() == arena.allocated_device_bytes
    assert pool.get_key_buffer(1).is_cuda
    assert (
        pool.get_key_buffer(1).data_ptr()
        == arena.compute_field("layer.1.latent_kv").data_ptr()
    )
