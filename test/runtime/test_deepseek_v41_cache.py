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

import os
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Timer
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41 import _metadata as dsv41_metadata
from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.forward_step import ForwardStepRunner
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41 import (
    V41_INDEXER_MAX_QUERY_CHUNK,
    DeepseekV41AttentionBackend,
    V41CompressorPlan,
    V41PrefillSpan,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import DeepseekV41Config
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_CACHE_FORMATS,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_COMPRESSOR_TAIL_GROUP_ID as TAIL,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_GLOBAL_R1_GROUP_ID as R1,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_GLOBAL_R2_GROUP_ID as R2,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_GROUP_GEOMETRY,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    V41_SWA_GROUP_ID as SWA,
)
from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
    v41_layer_mapping,
    v41_table_widths,
)
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.deepseek_v41 import (
    DeepseekV41CachePool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.deepseek_v41 import (
    DeepseekV41Recipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import pack
from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import cache_recipe
from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

RATIOS = (0, 0) + (2,) * 18 + (1,) * 20
OWNERS = (2, 8, 14, 20)
SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)


def _config(device, *, role="null"):
    owners, sources = v41_layer_mapping(RATIOS, OWNERS, SOURCES, 20)
    spec = DeepseekV41Config(
        backend_name="deepseek_v41",
        disaggregation_mode=role,
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=512,
        attn_tp_size=1,
        attention_query_swa_min_tokens=4096,
        attention_query_min_tokens=1024,
        attention_query_rank=0,
        attention_query_group=(0,),
        indexer_query_rank=0,
        indexer_query_group=(0,),
        cache_layer_types=("sliding_attention",) * 40,
        sliding_window_tokens=128,
        compress_ratios=RATIOS,
        kv_owners=owners,
        index_sources=sources,
        candidate_source=20,
        index_topk=4,
        index_n_heads=32,
        candidate_topk=2,
        candidate_block_size=8,
        max_query_tokens=514,
        # The geometry assertions in this file pin the checkpoint's own rows,
        # so CPU fixtures stay on them; a test that runs real kernels has to
        # store the rows this GPU's FlashMLA can actually read.
        cache_format=(
            "v4" if device != "cpu" and current_platform().is_hopper else "v41"
        ),
    )
    return AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.uint8,
        kv_cache_quant_method="none",
        kv_cache_mxfp8=False,
        kernel_page_size=64,
        context_len=512,
        max_bs=2,
        max_resident_requests=2,
        pd_disaggregation_enabled=role != "null",
        speculative_num_steps=0,
        speculative_num_draft_tokens=1,
        is_draft=False,
        draft_block_decode=False,
        components=(spec,),
    )


def _recipe(device, *, role="null"):
    return cache_recipe(
        "deepseek_v41",
        server_args=SimpleNamespace(
            kv_offload_config=None,
            pipeline_parallel_size=1,
            chunked_prefill_size=512,
            max_num_seqs=2,
            max_total_tokens=1024,
            disaggregation_mode=role,
            enable_prefix_caching=True,
            speculative_algorithm=None,
        ),
        model_config=SimpleNamespace(
            num_attention_layers=40,
            hf_config=SimpleNamespace(
                compress_ratios=RATIOS + (0, 0, 0),
                kv_source_layers=OWNERS,
                index_source_layers=SOURCES,
                candidate_source_layer=20,
                head_dim=512,
                index_head_dim=128,
                index_n_heads=32,
                sliding_window=128,
            ),
        ),
        attn_config=_config(device, role=role),
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=256 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=1,
    )


def _layout(recipe):
    groups = recipe.groups()
    return pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
        alignment=recipe.alignment,
        max_padding_fraction=recipe.max_padding_fraction,
    )


def _backend(device, max_bs):
    return _verify_backend(device, max_bs, 1)


def _pool(recipe, device, *, enable_memory_saver=False):
    arena = CacheArena(
        _layout(recipe).bind(16),
        device,
        cache_group_specs=tuple(s for s, _ in recipe.groups()),
        token_capacity=1024,
        enable_memory_saver=enable_memory_saver,
        backup_device_kv=False,
    )
    return DeepseekV41CachePool(arena, layer_num=40, rank=0, field_layer_offset=0)


def _verify_backend(device, max_bs, verify_width):
    recipe = _recipe(device)
    recipe.decode_input_tokens = verify_width
    recipe.attn_config = replace(
        recipe.attn_config,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        speculative_num_draft_tokens=verify_width,
        components=(
            replace(
                recipe.attn_config.component(DeepseekV41Config),
                max_query_tokens=max(
                    recipe.server_args.chunked_prefill_size, max_bs * verify_width
                ),
            ),
        ),
    )
    pool = _pool(recipe, device)
    config = recipe.attn_config
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    backend.set_cache_pool(pool)
    backend.init_cuda_graph_state(
        max_bs, max_tokens_per_req=verify_width, overlap_schedule_depth=1
    )
    return backend


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
def test_prefill_kv_workspace_on_pool_bind_and_rebind(role):
    recipe = _recipe("cpu", role=role)
    config = recipe.attn_config
    spec = config.component(DeepseekV41Config)
    backend = DeepseekV41AttentionBackend(config, spec)
    for _ in range(2):
        backend.set_cache_pool(_pool(recipe, "cpu"))
        workspace = backend._prefill_kv
        if role == "decode":
            assert workspace is None
        else:
            rows = 4 * (config.context_len + 128 + spec.max_query_tokens)
            assert workspace.shape == (rows, 512)
            assert workspace.dtype == torch.bfloat16


def test_rebinding_cache_pool_drops_pool_derived_state():
    backend = _backend("cpu", 2)
    old_buffers = backend._decode_buffers
    backend.forward_metadata = backend._decode_view(1)
    backend.forward_prefill_metadata = backend.forward_metadata
    backend.forward_decode_metadata = backend.forward_metadata
    backend._swa_plans[ForwardMode.DECODE] = object()
    backend._prefill_spans = ((0, 0, 0, 1),)
    backend._decode_schedule_keepalive.append(torch.empty(1))
    backend._decode_schedules[(0, 0)] = (torch.empty(1), None, object())
    backend._prepared_selections[()] = ()
    backend.begin_indexer_forward()
    backend._index_geometry[()] = object()

    new_pool = _pool(_recipe("cpu"), "cpu")
    backend.set_cache_pool(new_pool)

    assert backend.cache_pool is new_pool
    assert backend.forward_metadata is None
    assert backend.forward_prefill_metadata is None
    assert backend.forward_decode_metadata is None
    assert not backend._decode_views_by_shape
    assert backend._decode_buffers is None
    assert backend._max_decode_bs == 0
    assert not backend._swa_plans
    assert not backend._prefill_spans
    assert not backend._decode_schedule_keepalive
    assert not backend._decode_schedules
    assert not backend._prepared_selections
    assert not backend._index_geometry
    backend.end_indexer_forward()
    backend.init_cuda_graph_state(2, max_tokens_per_req=1, overlap_schedule_depth=1)
    assert backend._decode_buffers is not old_buffers


def _refresh_decode(backend, tables, actual, seq_lens):
    backend.refresh_decode_metadata(
        2,
        actual,
        torch.tensor([0, 1]),
        torch.tensor(seq_lens),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=True,
    )
    return backend.query_metadata(ForwardMode.DECODE)


@pytest.mark.parametrize("rope", [False, True])
def test_decode_swa_written_early_is_the_attention_write(monkeypatch, rope):
    """write_decode_swa is forward_v41's own decode SWA write, issued earlier.

    The cache bytes and the attention inputs match a plain forward_v41 bit
    for bit, the write runs once, and forward_v41 skips it after an early one.
    """
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    cache_bytes = backend.cache_pool.arena.buffer
    writes = []

    def scatter(values, cache, slots, positions):
        writes.append((values, slots, positions))
        live = slots >= 0
        rows = slots[live].long()
        # A deterministic stand-in for the quantizing writers.
        cache[rows // 64, rows % 64, :16] = (
            values[live, :16].float().mul(7).round().to(torch.int64) % 251
        ).to(torch.uint8)

    monkeypatch.setattr(
        dsv41,
        "cache_scatter",
        lambda values, cache, slots, fmt: scatter(values, cache, slots, None),
    )
    monkeypatch.setattr(
        dsv41,
        "swa_rope_scatter",
        lambda values, positions, rope_table, cache, slots, fmt, out, weight, eps: (
            scatter(values, cache, slots, positions)
        ),
    )
    attended = []

    def fused_attention(q, cache, *args, positions_nonnegative, out=None):
        # Decode positions carry negative graph padding the kernel clamps.
        assert positions_nonnegative is False
        # Read the SWA field the way attention would: after the write.
        attended.append((cache.clone(), args[0], args[1]))
        return (q, q) if out is None else out

    def attention(q, cache, *args, lse):
        attended.append((cache.clone(), args[0], args[1]))
        return q

    monkeypatch.setattr(dsv41, "selected_attention_fp8", fused_attention)
    monkeypatch.setattr(dsv41, "selected_attention", attention)
    meta = _refresh_decode(backend, tables, 2, [9, 70])
    n = meta.positions.numel()
    torch.manual_seed(7)
    q = torch.randn(n, 64, 512).to(torch.bfloat16)
    swa = torch.randn(n, 512).to(torch.bfloat16)
    rope_table = torch.zeros(256, 64) if rope else None
    norm_weight = torch.ones(512, dtype=torch.bfloat16) if rope else None

    def forward(early):
        cache_bytes.zero_()
        writes.clear()
        attended.clear()
        backend.begin_indexer_forward()
        if early:
            backend.write_decode_swa(
                1,
                swa,
                meta.positions,
                meta.request_indices,
                ForwardMode.DECODE,
                swa_rope_cache=rope_table,
                swa_norm_weight=norm_weight,
                swa_norm_eps=1e-6,
            )
            # Written now, before the attention call.
            assert len(writes) == 1
        backend.forward_v41(
            q,
            swa,
            layer_id=1,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=ForwardMode.DECODE,
            index_q=None,
            index_weights=None,
            attn_sink=torch.zeros(64),
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=rope_table,
            swa_norm_weight=norm_weight,
            swa_norm_eps=1e-6,
            # Only the fused path takes the deferred-RoPE SWA rows.
            fused_decode_groups=8 if rope else None,
            key_rows=None,
        )
        backend.end_indexer_forward()
        assert len(writes) == 1 and len(attended) == 1
        assert not backend._prepared_swa_writes
        return cache_bytes.clone(), list(writes[0]), attended[0]

    plain_bytes, plain_write, plain_attended = forward(False)
    early_bytes, early_write, early_attended = forward(True)
    assert plain_bytes.any() and torch.equal(early_bytes, plain_bytes)
    values, slots, positions = early_write
    assert values is swa and slots is meta.swa_write_slots
    assert positions is (meta.positions if rope else None)
    assert plain_write[0] is swa and plain_write[1] is slots
    for got, want in zip(early_attended, plain_attended, strict=True):
        assert torch.equal(got, want)

    common = dict(swa_rope_cache=rope_table, swa_norm_weight=norm_weight)
    write = (1, swa, meta.positions, meta.request_indices, ForwardMode.DECODE)
    with pytest.raises(ValueError, match="decode rows only"):
        backend.write_decode_swa(
            *write[:4], ForwardMode.EXTEND, **common, swa_norm_eps=1e-6
        )
    # Rows outside the refreshed decode window are left to forward_v41.
    writes.clear()
    assert not backend.write_decode_swa(
        1,
        swa,
        meta.positions.clone(),
        meta.request_indices,
        ForwardMode.DECODE,
        **common,
        swa_norm_eps=1e-6,
    )
    assert not writes and not backend._prepared_swa_writes
    assert backend.write_decode_swa(*write, **common, swa_norm_eps=1e-6)
    with pytest.raises(RuntimeError, match="already wrote"):
        backend.write_decode_swa(*write, **common, swa_norm_eps=1e-6)
    # The attention must consume the rows it wrote.
    with pytest.raises(RuntimeError, match="other SWA rows"):
        backend.forward_v41(
            q,
            swa.clone(),
            layer_id=1,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=ForwardMode.DECODE,
            index_q=None,
            index_weights=None,
            attn_sink=torch.zeros(64),
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=rope_table,
            swa_norm_weight=norm_weight,
            swa_norm_eps=1e-6,
            fused_decode_groups=8 if rope else None,
            key_rows=None,
        )
    # A refresh drops a write no attention consumed.
    backend.write_decode_swa(*write, **common, swa_norm_eps=1e-6)
    assert backend._prepared_swa_writes
    _refresh_decode(backend, tables, 2, [9, 70])
    assert not backend._prepared_swa_writes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_write_decode_swa_with_q_norm_matches_separate_fused_decode(monkeypatch):
    """write_decode_swa_with_q_norm writes the decode SWA rows for fused decode.

    The returned q-latent quantization and SWA cache bytes match separate
    rmsnorm_quantize_fp8_group32 and forward_v41 bit for bit, and forward_v41
    consumes the prepared write without scattering SWA rows again.
    """
    device = torch.device("cuda:0")
    probe = torch.empty((1, 1280), dtype=torch.bfloat16, device=device)
    if not dsv41.has_rmsnorm_quantize_fp8_group32_swa_scatter(probe):
        pytest.skip("fused q-norm + SWA scatter kernel is not registered here")

    backend = _backend(device, 2)
    tables = _tables(device)
    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([9, 70], dtype=torch.int32, device=device),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=True,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    n = meta.positions.numel()
    torch.manual_seed(19)
    qkv = torch.randn(n, 1280 + 512, dtype=torch.bfloat16, device=device)
    qr, swa = qkv.split((1280, 512), dim=-1)
    q_weight = torch.randn(1280, dtype=torch.bfloat16, device=device)
    swa_weight = torch.randn(512, dtype=torch.bfloat16, device=device)
    q = torch.randn(n, 64, 512, dtype=torch.bfloat16, device=device)
    rope_table = torch.randn(256, 64, dtype=torch.float32, device=device)
    sink = torch.zeros(64, dtype=torch.float32, device=device)

    monkeypatch.setattr(
        dsv41,
        "selected_attention_fp8",
        lambda q_in, *args, out=None, **kwargs: (q_in, q_in) if out is None else out,
    )

    # Separate baseline: rmsnorm_quantize_fp8_group32 + forward_v41 scatter.
    backend.cache_pool.arena.buffer.zero_()
    backend.begin_indexer_forward()
    want_norm, want_codes, want_scales = rmsnorm_quantize_fp8_group32(
        qr,
        q_weight,
        1e-6,
        scale_layout="packed",
        return_normalized=False,
        override=None,
        solution="triton",
    )
    backend.forward_v41(
        q,
        swa,
        layer_id=1,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=rope_table,
        swa_norm_weight=swa_weight,
        swa_norm_eps=1e-6,
        fused_decode_groups=8,
        key_rows=None,
    )
    backend.end_indexer_forward()
    want_cache = backend.cache_pool.swa(1).clone()

    # Fused path: write_decode_swa_with_q_norm + forward_v41 (no second write).
    backend.cache_pool.arena.buffer.zero_()
    backend.begin_indexer_forward()
    fused = backend.write_decode_swa_with_q_norm(
        1,
        swa,
        qr,
        q_weight,
        1e-6,
        "packed",
        False,
        meta.positions,
        meta.request_indices,
        ForwardMode.DECODE,
        swa_rope_cache=rope_table,
        swa_norm_weight=swa_weight,
        swa_norm_eps=1e-6,
    )
    assert fused is not None
    got_norm, got_codes, got_scales = fused
    assert torch.equal(backend.cache_pool.swa(1), want_cache)
    # Overwrite swa in place before forward_v41: if forward_v41 scattered again,
    # the cached bytes would change away from want_cache.
    swa.zero_()
    backend.forward_v41(
        q,
        swa,
        layer_id=1,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=rope_table,
        swa_norm_weight=swa_weight,
        swa_norm_eps=1e-6,
        fused_decode_groups=8,
        key_rows=None,
    )
    backend.end_indexer_forward()
    assert not backend._prepared_swa_writes
    assert got_norm is None and want_norm is None
    assert torch.equal(got_codes.view(torch.uint8), want_codes.view(torch.uint8))
    assert torch.equal(got_scales.contiguous(), want_scales.contiguous())
    assert torch.equal(backend.cache_pool.swa(1), want_cache)
    assert want_cache.any()


def _tables(device):
    packing = _config(device).component(DeepseekV41Config).row_layout().group_packing
    return _tables_with_packing(device, packing)


def _extend(
    backend, tables, lengths, prefixes, replays, prompt_lens, *, query_shard=None
):
    """One EXTEND batch; ``prefixes`` are the extend starts (replay rows
    included), ``replays`` the leading rows re-fed inside a prefix hit and
    ``prompt_lens`` the full prompt lengths deciding which spans complete."""
    device = backend.device
    counts = torch.tensor(lengths, dtype=torch.int32)
    prefix = torch.tensor(prefixes, dtype=torch.int32)
    backend.init_forward_metadata(
        len(lengths),
        len(lengths),
        torch.arange(len(lengths), device=device),
        (counts + prefix).to(device),
        ForwardMode.EXTEND,
        block_tables=tables,
        block_tables_cpu={gid: table.cpu() for gid, table in tables.items()},
        extend_seq_lens=counts.to(device),
        extend_seq_lens_cpu=counts,
        extend_prefix_lens=prefix.to(device),
        extend_prefix_lens_cpu=prefix,
        extend_replay_lens_cpu=torch.tensor(replays, dtype=torch.int32),
        extend_prompt_lens_cpu=torch.tensor(prompt_lens, dtype=torch.int32),
        extend_with_prefix=any(prefixes),
        query_shard=query_shard,
    )
    return backend.query_metadata(ForwardMode.EXTEND)


def _final(lengths, prefixes):
    """Prompt lengths for spans whose chunk completes the prompt."""
    return [p + n for p, n in zip(prefixes, lengths)]


@pytest.mark.parametrize("verify_width", [1, 3, 5, 6])
@pytest.mark.parametrize("for_graph_replay", [False, True])
def test_packed_refresh_positions_padding_and_token_count(
    verify_width, for_graph_replay
):
    backend = _verify_backend("cpu", 3, verify_width)
    tables = _tables("cpu")
    backend.init_forward_metadata_capture_cuda_graph(
        3,
        torch.zeros(3, dtype=torch.int64),
        torch.ones(3, dtype=torch.int32),
        ForwardMode.DECODE,
        block_tables=tables,
        num_tokens=3 * verify_width,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    tensors = list(meta.block_tables.values()) + [
        meta.positions,
        meta.request_indices,
        meta.request_pool_indices,
        meta.seq_lens,
        meta.swa_write_slots,
        meta.swa_read_slots,
        meta.swa_read_lens,
        *meta.compressor,
    ]
    assert all(tensor.shape == (3 * verify_width,) for tensor in meta.compressor)
    pointers = [tensor.data_ptr() for tensor in tensors]
    runner = SimpleNamespace(
        attn_backend=backend, draft_attn_backend=None, max_tokens_per_req=verify_width
    )
    for actual in (2, 1, 0, 2):
        ForwardStepRunner._prepare_decode_metadata(
            runner,
            3,
            actual,
            torch.tensor([19, 7]),
            torch.tensor([129 + verify_width, 3 + verify_width]),
            ForwardMode.DECODE,
            use_graph=for_graph_replay,
            settle=lambda: None,
            block_tables=tables,
        )
        assert backend.query_metadata(ForwardMode.DECODE) is meta
        assert [tensor.data_ptr() for tensor in tensors] == pointers
        expected = list(range(129, 129 + verify_width)) + list(
            range(3, 3 + verify_width)
        )
        assert meta.positions.tolist() == expected[: actual * verify_width] + [-1] * (
            (3 - actual) * verify_width
        )
        assert meta.request_indices.tolist() == [
            r for r in range(actual) for _ in range(verify_width)
        ] + [-1] * ((3 - actual) * verify_width)
        assert meta.seq_lens.shape == meta.request_pool_indices.shape == (3,)
        assert all(
            table.shape[0] == 3 and not table[actual:].any()
            for table in meta.block_tables.values()
        )
        assert (meta.swa_write_slots[actual * verify_width :] == -1).all()
        assert not meta.compressor.active[actual * verify_width :].any()
        for tensor in meta.compressor[1:]:
            assert (tensor[actual * verify_width :] == -1).all()
        assert meta.swa_read_slots.shape == (3 * verify_width, 128)
        assert meta.swa_read_lens.shape == (3 * verify_width,)
        assert meta.swa_read_slots.dtype == meta.swa_read_lens.dtype == torch.int32
        assert (meta.swa_read_slots[actual * verify_width :] == -1).all()
        torch.testing.assert_close(
            meta.swa_read_lens, (meta.positions + 1).clamp(0, 128).int()
        )
        torch.testing.assert_close(
            meta.swa_write_slots,
            backend.cache_slots(
                SWA, meta.positions, meta.request_indices, ForwardMode.DECODE
            ),
        )
    with pytest.raises(ValueError, match="num_tokens"):
        backend.refresh_decode_metadata(
            3,
            0,
            torch.empty(0),
            torch.empty(0),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            num_extends=0,
            num_tokens=3 * verify_width - 1,
            for_graph_replay=for_graph_replay,
        )
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([7]),
        torch.tensor([0]),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        num_tokens=verify_width,
        for_graph_replay=for_graph_replay,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    assert meta.positions.tolist() == list(range(verify_width))
    assert meta.seq_lens.tolist() == [verify_width]


@pytest.mark.parametrize("verify_width", [1, 3, 5])
def test_packed_mixed_metadata_and_count_validation(verify_width):
    backend = _verify_backend("cpu", 2, verify_width)
    tables = _tables("cpu")
    kwargs = dict(
        block_tables=tables,
        extend_seq_lens=torch.tensor([3]),
        extend_seq_lens_cpu=torch.tensor([3]),
        extend_prefix_lens=torch.tensor([2]),
        extend_prefix_lens_cpu=torch.tensor([2]),
        extend_replay_lens_cpu=torch.tensor([0]),
        extend_prompt_lens_cpu=torch.tensor([5]),
        extend_with_prefix=True,
        query_shard=None,
        num_tokens=3 + verify_width,
    )
    backend.init_forward_metadata(
        2,
        1,
        torch.tensor([23, 17]),
        torch.tensor([5, 129 + verify_width]),
        ForwardMode.MIXED,
        **kwargs,
    )
    prefill = backend.query_metadata(ForwardMode.EXTEND)
    decode = backend.query_metadata(ForwardMode.DECODE)
    assert prefill.positions.tolist() == [2, 3, 4]
    assert decode.positions.tolist() == list(range(129, 129 + verify_width))
    assert decode.request_indices.tolist() == [1] * verify_width
    assert (
        backend.query_metadata(ForwardMode.MIXED).positions.numel() == 3 + verify_width
    )
    assert backend.write_locations(None, ForwardMode.DECODE).shape == (verify_width,)
    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([23, 17]),
        torch.tensor([5, 129 + verify_width]),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=1,
        num_tokens=2 * verify_width,
        for_graph_replay=False,
    )
    assert backend.query_metadata(ForwardMode.EXTEND) is prefill
    assert backend.query_metadata(ForwardMode.DECODE).positions.tolist() == [
        -1
    ] * verify_width + list(range(129, 129 + verify_width))
    kwargs["num_tokens"] += 1
    with pytest.raises(ValueError, match="num_tokens"):
        backend.init_forward_metadata(
            2,
            1,
            torch.tensor([23, 17]),
            torch.tensor([5, 129 + verify_width]),
            ForwardMode.MIXED,
            **kwargs,
        )


def test_full_scan_is_bounded_by_table_and_physical_capacity():
    pool = _backend("cpu", 2).cache_pool
    config = replace(_config("cpu"), context_len=1 << 20)
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    backend.set_cache_pool(pool)
    backend.init_cuda_graph_state(2, max_tokens_per_req=1, overlap_schedule_depth=1)
    backend.refresh_decode_metadata(
        2,
        1,
        torch.tensor([0]),
        torch.tensor([1]),
        forward_mode=ForwardMode.DECODE,
        block_tables=_tables("cpu"),
        num_extends=0,
        for_graph_replay=False,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    with patch("tokenspeed_kernel.ops.attention.dsv41.index_topk") as topk:
        for layer in (2, 20):
            backend.select_global(
                layer,
                torch.zeros(2, 2, 128, dtype=torch.bfloat16),
                torch.zeros(2, 2, dtype=torch.bfloat16),
                meta.positions,
                meta.request_indices,
                ForwardMode.DECODE,
                None,
                query_shard=None,
            )
            assert topk.call_args.args[3].shape[1] == pool.index_k(layer).shape[0] - 1


def test_replay_span_truncates_swa_prefix_and_validates_lengths():
    """Rows re-fed inside a prefix hit start their SWA window at the replay
    start: the plan carries no retained-prefix slots for them, while an
    ordinary chunk at the same offset looks back into its own rows."""
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [131], [64], [0], [195])
    plain = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    assert plain.requests[0].prefix_slots.numel() == 64
    meta = _extend(backend, tables, [131], [64], [128], [195])
    replay = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    assert replay.requests[0].prefix_slots.numel() == 0
    assert meta.global_write_floor.tolist() == [192]
    assert backend.query_metadata(ForwardMode.DECODE).global_write_floor is None
    for lengths, prefixes, replays, prompts in (
        ([3], [4], [5], [7]),  # replay longer than the chunk
        ([3], [4], [-1], [7]),
        ([3], [4], [0], [6]),  # chunk runs past its prompt
    ):
        with pytest.raises(ValueError, match="replay/prompt"):
            _extend(backend, tables, lengths, prefixes, replays, prompts)


@pytest.mark.parametrize("shard_rank", [None, 3])
def test_batched_prefill_swa_indices_respect_each_requests_visible_prefix(shard_rank):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    backend = _backend("cpu", 2)
    # Both requests start at position 127. The first continues from its own
    # cached prefix; the second rebuilds the window from its first replay row.
    lengths = [3, 129]
    shard = (
        None
        if shard_rank is None
        else QueryShardPlan.from_forward(
            total_tokens=sum(lengths),
            input_lengths=lengths,
            size=4,
            rank=shard_rank,
            device="cpu",
        )
    )
    meta = _extend(
        backend,
        _tables("cpu"),
        lengths,
        [127, 127],
        [0, 128],
        [130, 256],
        query_shard=shard,
    )
    plan = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=shard
    )
    # The complete replay window begins with padding and slides past row 0
    # at the last query. Sharded queries must address the same KV rows.
    replay_keys = torch.cat(
        (
            torch.full((127,), -1, dtype=torch.int32),
            torch.arange(129, dtype=torch.int32),
        )
    )
    keys = [torch.arange(130, dtype=torch.int32), replay_keys]
    query_rows = torch.arange(sum(lengths)) if shard is None else shard.local_row_ids
    assert [request.request for request in plan.requests] == [0, 1]
    batch = backend._prefill_layout(plan, -1, ForwardMode.EXTEND).batches[0]
    start = 0
    for request, available in zip(plan.requests, keys, strict=True):
        owned = query_rows[meta.request_indices[query_rows] == request.request]
        expected = available.unfold(0, 128, 1)[meta.positions[owned] - 127]
        if owned.numel():
            actual = batch.swa_indices[request.rows]
            expected = torch.where(expected >= 0, expected + start, expected)
            torch.testing.assert_close(actual, expected)
            start += request.prefix_slots.numel() + lengths[request.request]


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires the Ascend memory saver and an exclusively assigned NPU",
)
def test_prefill_swa_workspace_rows_survive_weight_release():
    pytest.importorskip("torch_npu")
    pytest.importorskip("torch_npu_memory_saver")
    torch.npu.set_device(0)
    device = "npu"
    recipe = _recipe(device)
    pool = _pool(recipe, device, enable_memory_saver=True)
    config = recipe.attn_config
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    backend.set_cache_pool(pool)
    tables = _tables(device)
    saver = pool.arena.memory_saver_adapter
    with saver.named_region("attention_state"):
        backend.init_cuda_graph_state(
            2, max_tokens_per_req=backend.spec_num_tokens, overlap_schedule_depth=1
        )
        decode_positions = backend._decode_view(2).rope_positions
    for count in (2, 129):
        meta = _extend(backend, tables, [1, count], [0, 2], [0, 0], [1, 2 + count])
        plan = backend._swa_query_plan(
            meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
        )
        layout = backend._prefill_layout(plan, 2, ForwardMode.EXTEND)
        batch = layout.batches[0]
        # Direct prefix reads and the gathered workspace must populate the same rows.
        direct = torch.full((batch.kv_rows,), -1, dtype=torch.int64)
        for slots, start, stop in batch.prefix_spans:
            direct[start:stop] = slots.cpu()
        gathered = torch.full_like(direct, -1)
        gathered[batch.swa_offset + batch.prefix_target.cpu()] = (
            plan.prefix_slots.cpu()[batch.prefix_source.cpu()].to(torch.int64)
        )
        torch.testing.assert_close(direct, gathered)
        views = [
            decode_positions.fill_(count),
            batch.swa_indices,
            batch.history_spans,
            batch.history_base,
            batch.prefix_source,
            batch.prefix_target,
            batch.current_source,
            batch.current_target,
        ]
        snapshots = [(view, view.data_ptr(), view.cpu()) for view in views]
        try:
            for _ in range(2):
                saver.pause("weights")
                for _, address, _ in snapshots:
                    (block,) = (
                        block
                        for block in saver.stats()["blocks"]
                        if 0 <= address - int(block["ptr"], 16) < block["aligned_bytes"]
                    )
                    assert block["backup_valid"] and not block["physical_live"]
                saver.resume("weights")
                for view, address, expected in snapshots:
                    assert view.data_ptr() == address
                    torch.testing.assert_close(view.cpu(), expected, atol=0, rtol=0)
        finally:
            saver.resume()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM",
)
def test_cuda_prefill_workspace_survives_lazy_growth_and_weight_release():
    import subprocess
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_deepseek_v41_cache import _check_cuda_workspace_release; _check_cuda_workspace_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )


def _check_cuda_workspace_release():
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    # The E4M3 twin of the prefill workspace exists only where a kernel reads
    # it (gfx950, which this native-CUDA check does not run on): stand in for
    # that kernel so the backend allocates the twin here too.
    dsv41.supports_e4m3_prefill_workspace = lambda heads: True
    os.environ["TOKENSPEED_DSV41_PREFILL_FP8"] = "1"
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    recipe = _recipe("cuda")
    pool = _pool(recipe, "cuda", enable_memory_saver=True)
    with saver.named_region("attention_state"):
        backend = DeepseekV41AttentionBackend(
            recipe.attn_config, recipe.attn_config.component(DeepseekV41Config)
        )
        backend.set_cache_pool(pool)
        backend.init_cuda_graph_state(
            2, max_tokens_per_req=backend.spec_num_tokens, overlap_schedule_depth=1
        )
        decode_positions = backend._decode_view(2).rope_positions
        tables = _tables("cuda")
    for count in (2, 129):
        # The executor builds the forward metadata in its named attention region;
        # the plan and workspace themselves grow later in an ordinary forward.
        with saver.named_region("attention_state"):
            meta = _extend(backend, tables, [1, count], [0, 2], [0, 0], [1, 2 + count])
        plan = backend._swa_query_plan(
            meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
        )
        batch = backend._prefill_layout(plan, 2, ForwardMode.EXTEND).batches[0]
        # Contiguous row maps are Python slices. Only tensor maps have
        # storage to release, alongside the workspace and index tensors.
        workspace = backend._prefill_kv[: batch.kv_rows]
        workspace.fill_(count)
        twin = backend._prefill_kv_fp8[: batch.kv_rows].view(torch.uint8)
        twin.fill_(count)
        views = [
            workspace,
            twin,
            batch.swa_indices,
            batch.history_base,
            decode_positions.fill_(count),
        ]
        for rows in (
            plan.prefix_slots,
            plan.clamped_positions_i32,
            batch.history_spans,
            batch.query_rows,
            batch.prefix_source,
            batch.prefix_target,
            batch.current_source,
            batch.current_target,
        ):
            if isinstance(rows, torch.Tensor):
                views.append(rows)
        views.extend(slots for slots, _, _ in batch.prefix_spans)
        snapshots = [(view, view.data_ptr(), view.cpu()) for view in views]
        for _ in range(2):
            torch.cuda.synchronize()
            saver.pause("weights")
            try:
                torch.cuda.empty_cache()
                ordinary_bytes = sum(
                    segment["total_size"]
                    for segment in torch.cuda.memory_snapshot()
                    if segment["device"] == torch.cuda.current_device()
                    and tuple(segment["segment_pool_id"]) == (0, 0)
                )
                assert ordinary_bytes == 0
            finally:
                saver.resume("weights")
            for view, address, expected in snapshots:
                assert view.data_ptr() == address
                torch.testing.assert_close(view.cpu(), expected, atol=0, rtol=0)


def test_write_global_masks_rows_below_the_replay_floor(monkeypatch):
    """A replayed row's global/index rows already sit in the pages the hit
    claimed: the owner's scatter gets slot -1 for every compression group
    whose last position lies below the request's floor, for both ratios."""
    from tokenspeed_kernel.ops.attention import dsv41

    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    # Request 0 replays [4, 8) of a hit at 8 and adds [8, 12); request 1 is a
    # plain chunk with no floor above its own prefix.
    meta = _extend(backend, tables, [8, 3], [4, 2], [4, 0], [12, 5])
    assert meta.global_write_floor.tolist() == [8, 2]
    seen = {}
    monkeypatch.setattr(
        dsv41,
        "cache_scatter",
        lambda rows, cache, slots, fmt: seen.__setitem__(fmt, slots.clone()),
    )
    rows = meta.positions.numel()
    backend.write_global(
        20,
        torch.zeros(rows, 512),
        torch.zeros(rows, 128),
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        main_rope_cache=None,
    )
    unmasked = backend.cache_slots(
        R1, meta.positions, meta.request_indices, ForwardMode.EXTEND
    )
    masked = (meta.positions < meta.global_write_floor[meta.request_indices]).tolist()
    assert masked == [True] * 4 + [False] * 4 + [False] * 3
    for fmt in ("global", "index"):
        assert torch.equal(seen[fmt], unmasked.masked_fill(torch.tensor(masked), -1))
    # Ratio 2: pair starts at 4 and 6 end below the floor of 8; the pair at 8
    # is the first the request may write. Request 1's pair at 2 is its own.
    pairs = torch.tensor([4, 6, 8, 10, 2])
    requests = torch.tensor([0, 0, 0, 0, 1])
    backend.write_global(
        2,
        torch.zeros(5, 512),
        torch.zeros(5, 128),
        pairs,
        requests,
        ForwardMode.EXTEND,
        main_rope_cache=None,
    )
    unmasked = backend.cache_slots(R2, pairs, requests, ForwardMode.EXTEND)
    expected = unmasked.masked_fill(torch.tensor([True, True, False, False, False]), -1)
    assert torch.equal(seen["global"], expected)
    # Padding rows keep their negative slot and never index the floor.
    backend.write_global(
        20,
        torch.zeros(1, 512),
        torch.zeros(1, 128),
        torch.tensor([-1]),
        torch.tensor([-1]),
        ForwardMode.EXTEND,
        main_rope_cache=None,
    )
    assert seen["global"].tolist() == [-1]


def test_decoder_view_is_the_identity_for_decode_and_complete_short_chunks():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [5, 3], [0, 0], [0, 0], [5, 3])
    view = backend.decoder_view()
    assert view.keep_rows is None and view.logits_rows is None
    assert view.metadata is meta and view.prefill is meta
    assert [(s.request, s.offset, s.prefix, s.count) for s in view.spans] == [
        (0, 0, 0, 5),
        (1, 5, 0, 3),
    ]
    # Keeping every query row does not make an older SWA prefix visible.
    meta = _extend(backend, tables, [5, 3], [0, 2], [0, 0], [5, 5])
    view = backend.decoder_view()
    assert view.keep_rows.tolist() == list(range(8))
    assert view.logits_rows.tolist() == [4, 7]
    assert view.metadata is not meta
    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([0, 1]),
        torch.tensor([23, 17]),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=False,
    )
    view = backend.decoder_view()
    assert view.keep_rows is None and view.logits_rows is None
    assert view.metadata is backend.query_metadata(ForwardMode.DECODE)
    assert view.prefill is None and view.spans == ()
    # Graph replay at the same batch size refreshes the captured decode
    # window in place: the view names that same metadata and no tensors.
    backend.refresh_decode_metadata(
        2,
        1,
        torch.tensor([0]),
        torch.tensor([24]),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=True,
    )
    assert backend.decoder_view().metadata is view.metadata
    assert backend.decoder_view()[1:] == (None, (), None, None, None)


@pytest.mark.parametrize("open_count", [1, 17])
def test_decoder_view_preserves_compute_rows_without_open_chunk_logits(open_count):
    backend = _verify_backend("cpu", 2, 1)
    _extend(
        backend,
        _tables("cpu"),
        [128, open_count],
        [0, 0],
        [0, 0],
        [128, 256],
    )
    view = backend.decoder_view()
    # Dropping the last row changes the GEMM shape seen by the completing
    # request. Keep that computation, but never sample the open request.
    assert view.keep_rows.tolist() == list(range(128)) + [127 + open_count]
    assert view.metadata.request_indices.tolist() == [0] * 128 + [1]
    assert view.logits_rows.tolist() == [127]


def test_decoder_view_keeps_compute_rows_and_selects_only_valid_logits():
    """The CED decoder runs on each prompt-completing chunk's last window
    (the whole chunk when shorter), on one numerical-shape row of an open
    chunk, and on every decode row; open chunks have no sampled row."""
    backend = _verify_backend("cpu", 3, 2)
    tables = _tables("cpu")
    tables = {gid: torch.cat((t, t[:1])) for gid, t in tables.items()}
    backend.init_forward_metadata(
        3,
        2,
        torch.tensor([0, 1, 2]),
        torch.tensor([9, 5, 9]),
        ForwardMode.MIXED,
        block_tables=tables,
        extend_seq_lens=torch.tensor([5, 3]),
        extend_seq_lens_cpu=torch.tensor([5, 3]),
        extend_prefix_lens=torch.tensor([4, 2]),
        extend_prefix_lens_cpu=torch.tensor([4, 2]),
        extend_replay_lens_cpu=torch.tensor([4, 0]),
        extend_prompt_lens_cpu=torch.tensor([9, 12]),
        extend_with_prefix=True,
        query_shard=None,
    )
    full = backend.query_metadata(ForwardMode.MIXED)
    view = backend.decoder_view()
    # Keep the open request's last compute row, but omit it from logits.
    assert view.keep_rows.tolist() == [0, 1, 2, 3, 4, 7, 8, 9]
    assert view.metadata.positions.tolist() == [4, 5, 6, 7, 8, 4, 7, 8]
    assert view.metadata.request_indices.tolist() == [0, 0, 0, 0, 0, 1, 2, 2]
    assert view.logits_rows.tolist() == [4, 6, 7]
    assert view.spans == (
        V41PrefillSpan(0, 0, 4, 5, 4),
        V41PrefillSpan(1, 5, 4, 1, 4),
    )
    assert view.prefill.positions.tolist() == [4, 5, 6, 7, 8, 4]
    assert torch.equal(
        view.metadata.swa_write_slots, full.swa_write_slots[view.keep_rows]
    )
    assert view.metadata.global_write_floor is full.global_write_floor
    # The view's prefill rows are a canonical window: planning them uses the
    # host spans (no device snapshot) and each row's SWA starts at its span.
    assert backend._window(
        view.prefill.positions, view.prefill.request_indices, ForwardMode.EXTEND
    ) == (view.prefill, view.spans)
    plan = backend._swa_query_plan(
        view.prefill.positions,
        view.prefill.request_indices,
        ForwardMode.EXTEND,
        query_shard=None,
    )
    assert [r.prefix_slots.numel() for r in plan.requests] == [0, 0]
    # A completing chunk longer than the window keeps exactly the window.
    # Without decode rows the view is its own prefill window, so the rows
    # the decoder layers hand back are recognized as canonical.
    meta = _extend(backend, tables, [140], [0], [0], [140])
    view = backend.decoder_view()
    assert view.keep_rows.tolist() == list(range(12, 140))
    assert view.spans == (V41PrefillSpan(0, 0, 12, 128, 12),)
    assert view.logits_rows.tolist() == [127]
    assert view.prefill is view.metadata
    assert view.metadata.positions.tolist() == meta.positions[12:].tolist()
    assert backend._window(
        view.metadata.positions, view.metadata.request_indices, ForwardMode.EXTEND
    ) == (view.metadata, view.spans)


def _decode_compute(backend, inputs, bs, early_swa=False):
    backend.begin_indexer_stage()
    content, scores, q, swa, iq, iw, sink = inputs
    mode = ForwardMode.DECODE
    meta = backend.query_metadata(mode)
    pos, req = meta.positions, meta.request_indices
    pooled, pair_pos, pair_req = backend.compress(
        2, content[:bs], scores[:bs], mode, norm_weight=None, norm_eps=0.0
    )
    latent = torch.nn.functional.rms_norm(
        pooled.to(torch.bfloat16), (512,), weight=None, eps=1e-6
    )
    backend.write_global(
        2, latent, latent[:, :128], pair_pos, pair_req, mode, main_rope_cache=None
    )
    backend.write_global(20, swa[:bs], iq[:bs, 0], pos, req, mode, main_rope_cache=None)
    outputs = [pooled, pair_pos, pair_req]
    query_q, query_swa, query_iq, query_iw = q[:bs], swa[:bs], iq[:bs], iw[:bs]
    for layer in (2, 3, 20, 24, 25):
        if layer == 24:
            order = torch.arange(bs - 1, -1, -2, device=backend.device)
            pos, req = pos[order], req[order]
            query_q, query_swa = query_q[order], query_swa[order]
            query_iq, query_iw = query_iq[order], query_iw[order]
        source = layer in (2, 20, 24)
        if early_swa:
            # As an index-source layer writes its SWA rows inside its fork.
            # From layer 24 the rows are reordered, not the refreshed window,
            # so the write declines and forward_v41 writes them.
            backend.write_decode_swa(
                layer,
                query_swa,
                pos,
                req,
                mode,
                swa_rope_cache=None,
                swa_norm_weight=None,
                swa_norm_eps=0.0,
            )
        outputs.append(
            backend.forward_v41(
                query_q,
                query_swa,
                layer_id=layer,
                positions=pos,
                request_indices=req,
                forward_mode=mode,
                index_q=query_iq if source else None,
                index_weights=query_iw if source else None,
                attn_sink=sink,
                softmax_scale=512**-0.5,
                index_process_group=None,
                swa_rope_cache=None,
                swa_norm_weight=None,
                swa_norm_eps=0.0,
                fused_decode_groups=None,
                key_rows=None,
            )
        )
        if layer == 20 and bs:
            candidates = backend.sparse_topk.decode.candidates
            outputs.extend((candidates.block_ids, candidates.lengths))
            # Reordered/subset consumers use absolute request/position lookup,
            # even when a formerly live row becomes graph padding on replay.
            order = torch.arange(bs - 1, -1, -2, device=backend.device)
            outputs.extend(
                backend.select_global(
                    21,
                    None,
                    None,
                    pos[order],
                    req[order],
                    mode,
                    None,
                    query_shard=None,
                )
            )
    return outputs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shared_pool", [False, True])
@pytest.mark.parametrize("verify_width", [1, 3, 5])
def test_gpu_backend_decode_capture_replay_and_above_ladder(shared_pool, verify_width):
    from tokenspeed_kernel.ops.attention import dsv41

    assert DeepseekV41AttentionBackend.cuda_graph_support.decode_graph
    # Decoder narrowing makes the prefill row count depend on prompt
    # completion, not on the token bucket; the prefill graph captures the
    # encoder and decoder stages separately around it (NarrowingPrefillModel).
    assert DeepseekV41AttentionBackend.cuda_graph_support.prefill_graph
    torch.manual_seed(42)
    backend = _verify_backend("cuda", 5, verify_width)
    backend.cache_pool.arena.buffer.zero_()
    tables = _tables("cuda")
    capacity = 5 * verify_width
    inputs = (
        torch.randn(capacity, 512, device="cuda"),
        torch.randn(capacity, 512, device="cuda"),
        torch.randn(capacity, 2, 512, device="cuda", dtype=torch.bfloat16),
        torch.randn(capacity, 512, device="cuda", dtype=torch.bfloat16),
        torch.randn(capacity, 2, 128, device="cuda", dtype=torch.bfloat16),
        torch.rand(capacity, 2, device="cuda", dtype=torch.bfloat16),
        torch.zeros(2, device="cuda"),
    )
    meta = _extend(backend, tables, [12, 12], [0, 0], [0, 0], _final([12, 12], [0, 0]))
    history = torch.randn(24, 512, device="cuda", dtype=torch.bfloat16)
    for layer in (2, 3, 20, 24, 25):
        dsv41.cache_scatter(
            history,
            backend.cache_pool.swa(layer),
            meta.swa_write_slots,
            backend.swa_format,
        )
    backend.write_global(
        20,
        history,
        history[:, :128],
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        main_rope_cache=None,
    )
    pooled, pos, req = backend.compress(
        2,
        history.float(),
        torch.randn(24, 512, device="cuda"),
        ForwardMode.EXTEND,
        norm_weight=None,
        norm_eps=0.0,
    )
    backend.write_global(
        2, pooled, pooled[:, :128], pos, req, ForwardMode.EXTEND, main_rope_cache=None
    )

    captures = {}
    pool = torch.cuda.graph_pool_handle() if shared_pool else None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for bs in (2, 1):
            for _ in range(2):
                backend.init_forward_metadata_capture_cuda_graph(
                    bs,
                    torch.zeros(bs, device="cuda", dtype=torch.int64),
                    torch.ones(bs, device="cuda", dtype=torch.int32),
                    ForwardMode.DECODE,
                    block_tables=tables,
                    num_tokens=bs * verify_width,
                )
                _decode_compute(backend, inputs, bs * verify_width)
            # Warmup has already prepared native scheduler metadata. Actual
            # capture must obtain fresh producer state even without another
            # refresh of these identical input buffers.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                output = _decode_compute(backend, inputs, bs * verify_width)
            captures[bs] = graph, output
    torch.cuda.current_stream().wait_stream(stream)
    arena = backend.cache_pool.arena.buffer
    pointers = {
        bs: tuple(
            t.data_ptr()
            for t in (
                backend._decode_view(bs).positions,
                *backend._decode_view(bs).compressor,
            )
        )
        for bs in (1, 2)
    }
    # Alternate captures with shared or private pools and intervening eager work.
    for step, (bs, actual, lengths) in enumerate(
        (
            (2, 2, [8, 5]),
            (1, 1, [9]),
            (2, 1, [10]),
            (2, 0, []),
            (2, 2, [11, 6]),
            (1, 1, [12]),
        )
    ):
        for tensor in inputs[:-1]:
            tensor.normal_()
        live_tables = {
            gid: table.flip(0) if step % 2 else table for gid, table in tables.items()
        }
        lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        requests = torch.arange(actual, device="cuda", dtype=torch.int64) + step * 7
        before = arena.clone()
        backend.refresh_decode_metadata(
            bs,
            actual,
            requests,
            lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=live_tables,
            num_extends=0,
            num_tokens=bs * verify_width,
            for_graph_replay=False,
        )
        expected = [
            tensor.clone()
            for tensor in _decode_compute(backend, inputs, bs * verify_width)
        ]
        expected_cache = arena.clone()
        arena.copy_(before)
        backend.refresh_decode_metadata(
            bs,
            actual,
            requests,
            lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=live_tables,
            num_extends=0,
            num_tokens=bs * verify_width,
            for_graph_replay=True,
        )
        graph, output = captures[bs]
        graph.replay()
        for got, want in zip(output, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert torch.equal(arena, expected_cache)
        assert (
            tuple(
                t.data_ptr()
                for t in (
                    backend.query_metadata(ForwardMode.DECODE).positions,
                    *backend.query_metadata(ForwardMode.DECODE).compressor,
                )
            )
            == pointers[bs]
        )
        meta = backend.query_metadata(ForwardMode.DECODE)
        for tensor in (meta.positions, meta.request_indices, meta.swa_write_slots):
            assert (tensor[actual * verify_width :] == -1).all()
        if actual == 0:
            assert torch.equal(arena, before)
        assert not bool(backend.cache_pool.swa(2)[0].any())
        assert not bool(backend.cache_pool.global_kv(2)[0].any())
        assert not bool(backend.cache_pool.compressor_tail(2)[0].any())

    # Capacity is five, capture ladder ends at two; run the identical forward.
    wide_tables = {
        gid: torch.zeros(5, t.shape[1], device="cuda", dtype=torch.int32)
        for gid, t in tables.items()
    }
    for r in range(5):
        wide_tables[SWA][r, 0] = r + 1
        wide_tables[R1][r, 0] = 541 + r
        wide_tables[R2][r, 0] = 161 + r
        tail_pages = (verify_width + 1) // 2
        wide_tables[TAIL][r, :tail_pages] = torch.arange(
            541 + r * tail_pages, 541 + (r + 1) * tail_pages, device="cuda"
        )
    for bs in (5, 0):
        backend.refresh_decode_metadata(
            bs,
            bs,
            torch.arange(bs, device="cuda"),
            torch.ones(bs, device="cuda", dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=wide_tables,
            num_extends=0,
            num_tokens=bs * verify_width,
            for_graph_replay=False,
        )
        output = _decode_compute(backend, inputs, bs * verify_width)
        assert output[0].shape == (bs * verify_width, 512)
        assert output[3].shape == (bs * verify_width, 2, 512)
    meta = backend.query_metadata(ForwardMode.DECODE)
    for layer in (20, 24, 25):
        source = layer != 25
        slots, lens = backend.select_global(
            layer,
            inputs[4][:0] if source else None,
            inputs[5][:0] if source else None,
            meta.positions,
            meta.request_indices,
            ForwardMode.DECODE,
            None,
            query_shard=None,
        )
        assert slots.shape == (0, backend.spec.index_topk) and lens.shape == (0,)
    torch.cuda.synchronize()


def _seed_decode_history(backend, tables):
    """Write a 12-token prefill history for the decode compute layers."""
    meta = _extend(backend, tables, [12, 12], [0, 0], [0, 0], _final([12, 12], [0, 0]))
    history = torch.randn(24, 512, device="cuda", dtype=torch.bfloat16)
    for layer in (2, 3, 20, 24, 25):
        dsv41.cache_scatter(
            history,
            backend.cache_pool.swa(layer),
            meta.swa_write_slots,
            backend.swa_format,
        )
    backend.write_global(
        20,
        history,
        history[:, :128],
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        main_rope_cache=None,
    )
    pooled, pos, req = backend.compress(
        2,
        history.float(),
        torch.randn(24, 512, device="cuda"),
        ForwardMode.EXTEND,
        norm_weight=None,
        norm_eps=0.0,
    )
    backend.write_global(
        2, pooled, pooled[:, :128], pos, req, ForwardMode.EXTEND, main_rope_cache=None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_early_swa_write_replays_like_the_attention_write():
    """A captured decode whose layers write SWA rows before forward_v41
    (write_decode_swa) replays bit for bit like eager forward_v41 writes."""
    torch.manual_seed(44)
    width = 3
    backend = _verify_backend("cuda", 2, width)
    backend.cache_pool.arena.buffer.zero_()
    tables = _tables("cuda")
    inputs = (
        torch.randn(2 * width, 512, device="cuda"),
        torch.randn(2 * width, 512, device="cuda"),
        torch.randn(2 * width, 2, 512, device="cuda", dtype=torch.bfloat16),
        torch.randn(2 * width, 512, device="cuda", dtype=torch.bfloat16),
        torch.randn(2 * width, 2, 128, device="cuda", dtype=torch.bfloat16),
        torch.rand(2 * width, 2, device="cuda", dtype=torch.bfloat16),
        torch.zeros(2, device="cuda"),
    )
    _seed_decode_history(backend, tables)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            backend.init_forward_metadata_capture_cuda_graph(
                2,
                torch.zeros(2, device="cuda", dtype=torch.int64),
                torch.ones(2, device="cuda", dtype=torch.int32),
                ForwardMode.DECODE,
                block_tables=tables,
                num_tokens=2 * width,
            )
            _decode_compute(backend, inputs, 2 * width, early_swa=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = _decode_compute(backend, inputs, 2 * width, early_swa=True)
    torch.cuda.current_stream().wait_stream(stream)
    arena = backend.cache_pool.arena.buffer
    for step, (actual, lengths) in enumerate(((2, [8, 5]), (1, [10]), (2, [11, 6]))):
        for tensor in inputs[:-1]:
            tensor.normal_()
        live_tables = {
            gid: table.flip(0) if step % 2 else table for gid, table in tables.items()
        }
        refresh = dict(
            forward_mode=ForwardMode.DECODE,
            block_tables=live_tables,
            num_extends=0,
            num_tokens=2 * width,
        )
        requests = torch.arange(actual, device="cuda", dtype=torch.int64) + step * 7
        lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        before = arena.clone()
        backend.refresh_decode_metadata(
            2, actual, requests, lens, for_graph_replay=False, **refresh
        )
        expected = [t.clone() for t in _decode_compute(backend, inputs, 2 * width)]
        expected_cache = arena.clone()
        arena.copy_(before)
        backend.refresh_decode_metadata(
            2, actual, requests, lens, for_graph_replay=True, **refresh
        )
        graph.replay()
        for got, want in zip(output, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert torch.equal(arena, expected_cache)
    torch.cuda.synchronize()


@pytest.mark.parametrize("verify_width", [1, 3, 6, 8])
@pytest.mark.parametrize("overlap_depth", [0, 1])
@pytest.mark.parametrize("batched_indexer", [False, True])
def test_packed_config_and_recipe_capacity(
    monkeypatch, verify_width, overlap_depth, batched_indexer
):
    monkeypatch.setattr(
        dsv41, "prefill_indexer_batching_supported", lambda _: batched_indexer
    )
    recipe = _recipe("cpu")
    hf = recipe.model_config.hf_config
    hf.candidate_topk_blocks, hf.candidate_block_size, hf.index_topk = 2, 8, 4
    args = ServerArgs(
        model="x",
        device="cpu",
        attn_tp_size=1,
        deepseek_v41_attention_query_swa_min_tokens=4096,
        deepseek_v41_attention_query_min_tokens=1024,
        deepseek_v41_attention_query_parallel_size=1,
        deepseek_v41_indexer_query_parallel_size=1,
        data_parallel_size=2,
        max_num_seqs=4,
        chunked_prefill_size=3,
        max_total_tokens=1024,
        kv_cache_quant_method="none",
        disaggregation_mode="null",
        disaggregation_layerwise_interval=1,
        pipeline_parallel_size=1,
        # spec_context_pad is derived (3 * draft tokens); a width-1 DSPARK
        # keeps context_len in the 576-score-column bucket the workspace
        # arithmetic below pins, which no real no-spec config can reach.
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=verify_width,
        speculative_num_steps=verify_width - 1,
    )
    args.mapping.rank = 0
    model = SimpleNamespace(
        hf_config=hf,
        num_attention_layers=40,
        num_attention_heads=2,
        dtype=torch.bfloat16,
        context_len=512,
    )
    config = DeepseekV41Config.generate(args, model, False)
    spec = config.component(DeepseekV41Config)
    assert spec.cache_format in V41_CACHE_FORMATS
    config = replace(config, components=(replace(spec, cache_format="v41"),))
    assert config.speculative_num_draft_tokens == verify_width
    assert config.max_bs == 2
    assert config.context_len == 512 + args.spec_context_pad
    queries = max(3, 2 * verify_width)
    assert config.component(DeepseekV41Config).max_query_tokens == queries
    recipe.server_args, recipe.attn_config = args, config
    recipe.decode_input_tokens, recipe.overlap_schedule_depth = (
        verify_width,
        overlap_depth,
    )
    layout = _layout(recipe)
    assert layout.lcm_block_bytes == 1_382_400 and len(layout.fields) == 51
    specs = {spec.group_id: spec for spec, _ in recipe.groups()}
    horizon = (1 + overlap_depth) * verify_width
    # Retention is the attention window (or the pair) whatever the verify
    # width or schedule depth: the scheduled rows are reserved, not retained.
    assert specs[SWA].sliding_window_tokens == 128
    assert specs[TAIL].sliding_window_tokens == 2
    tables = (
        4 * config.max_bs * sum(v41_table_widths(config.context_len, horizon).values())
    )
    # These small shapes fit one query tile. Portable TopK scratch dominates
    # with 576 score columns and block_k=128; no fixed 64-MiB fallback remains.
    assert recipe.workspace_bytes() == (
        2 * (tables + config.max_bs * 32 + queries * (64 + 128 * 4 + 4) + 4)
        + queries * ((2048 + 2 * 512 + 128) * 8 + 528)
        + queries * 512 * 4
        + 2 * queries * 64 * 512 * 2
        + queries * 2 * 512 * 2
        # Batched prefill KV workspace: four worst-case ratio-1 requests.
        + 4 * (config.context_len + 128 + queries) * 512 * 2
        + queries * (512 * 2 + (128 + 512) * 4)
        + queries * 32 * (128 * 2 + 68)
        + queries * 24 * (512 + 128) * 12
        # One packed index history per request in a batched prefill call.
        + (config.max_bs if batched_indexer else 1) * 576 * 68
    )
    with pytest.raises(NotImplementedError, match="target attention"):
        DeepseekV41Config.generate(args, model, True)
    # A PD role must transfer the cache once per prompt, not per layer.
    args.disaggregation_mode = "prefill"
    with pytest.raises(NotImplementedError, match="layerwise-interval 0"):
        DeepseekV41Config.generate(args, model, False)
    args.disaggregation_layerwise_interval = 0
    assert DeepseekV41Config.generate(args, model, False).pd_disaggregation_enabled
    args.disaggregation_mode = "null"
    args.pipeline_parallel_size = 2
    with pytest.raises(NotImplementedError, match="PP=1"):
        recipe.groups()
    args.pipeline_parallel_size = 1
    recipe.attn_config = replace(config, pd_disaggregation_enabled=True)
    pd_specs = {spec.group_id: spec for spec, _ in recipe.groups()}
    assert set(pd_specs) == set(specs)
    assert all(spec.transfer_policy == "full_suffix" for spec in pd_specs.values())
    assert all(spec.transfer_policy is None for spec in specs.values())


@pytest.mark.parametrize("chunk", [4096, 32768])
@pytest.mark.parametrize("overlap_depth", [0, 1])
def test_workspace_reserves_full_paged_decode_scores(chunk, overlap_depth):
    recipe = _recipe("cpu")
    max_bs, verify_width, context = 1024, 4, 1 << 20
    config = recipe.attn_config
    spec = config.component(DeepseekV41Config)
    recipe.attn_config = replace(
        config,
        context_len=context,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        speculative_num_draft_tokens=verify_width,
        components=(replace(spec, max_query_tokens=max(chunk, max_bs * verify_width)),),
    )
    recipe.decode_input_tokens = verify_width
    recipe.overlap_schedule_depth = overlap_depth
    columns = v41_table_widths(context, (1 + overlap_depth) * verify_width)[R1] * 64
    # An exact-page context still needs another page for in-flight tokens.
    assert columns > context
    # Native BF16 logits and the cleaned scores are simultaneously live.
    score_bytes = max_bs * verify_width * columns * 2
    assert recipe.workspace_bytes() >= 2 * score_bytes


def test_workspace_reserves_windowless_paged_prefill_scores():
    recipe = _recipe("cpu")
    context = 1 << 20
    config = replace(
        recipe.attn_config, context_len=context, max_bs=1, max_resident_requests=1
    )
    spec = config.component(DeepseekV41Config)

    def workspace(queries):
        recipe.attn_config = replace(
            config, components=(replace(spec, max_query_tokens=queries),)
        )
        return recipe.workspace_bytes()

    # Both tiles exceed the dense score cap. Compare their budgets so the
    # context-sized KV workspace cannot hide a missing paged prefill reserve.
    extra_score_bytes = (256 - 128) * context * 2
    assert workspace(256) - workspace(128) >= 2 * extra_score_bytes


@pytest.mark.parametrize("kernel", [True, False])
def test_workspace_reserves_the_e4m3_prefill_twin(monkeypatch, kernel):
    # TOKENSPEED_DSV41_PREFILL_FP8 keeps a one-byte E4M3 copy of every row of
    # the persistent BF16 prefill KV workspace (512 channels a row) beside it,
    # where a kernel takes the rank's query heads over E4M3 rows (gfx950).
    asked = []

    def supports(heads):
        asked.append(heads)
        return kernel

    monkeypatch.setattr(dsv41, "supports_e4m3_prefill_workspace", supports)
    recipe = _recipe("cpu")
    spec = recipe.attn_config.component(DeepseekV41Config)
    rows = spec.prefill_kv_workspace_rows(recipe.attn_config.context_len)
    assert rows > 0
    monkeypatch.setenv("TOKENSPEED_DSV41_PREFILL_FP8", "0")
    bf16_only = recipe.workspace_bytes()
    assert not asked
    monkeypatch.setenv("TOKENSPEED_DSV41_PREFILL_FP8", "1")
    assert recipe.workspace_bytes() - bf16_only == (rows * 512 if kernel else 0)
    # Prefill attention takes the rank's own heads, unpadded.
    assert set(asked) == {spec.num_attention_heads // spec.attn_tp_size}


def test_pool_reports_the_whole_arena_as_kv_bytes():
    # The startup memory summary reads this; without it the arena is
    # misattributed to activations and the KV row prints 0.
    pool = _pool(_recipe("cpu"), "cpu")
    assert pool.get_kv_size_bytes() == pool.arena.buffer.nbytes > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dspark", [False, True])
def test_pool_zeroes_fresh_pages_per_group(dspark):
    recipe = _dspark_recipe("cuda") if dspark else _recipe("cuda")
    pool = _pool(recipe, "cuda")
    assert pool.requires_page_zeroing
    pool.arena.buffer.fill_(1)
    r2_packing = pool.arena.plan.group(R2).cache_blocks_per_lcm_block
    r2_page = 2 * r2_packing + 1
    # SWA uses parent 1 and R2 uses parent 3. Clearing a fresh page must
    # preserve its neighbor, including when two SWA pages share a parent.
    pool.zero_new_blocks({SWA: np.asarray([1]), R2: np.asarray([r2_page])})
    assert pool.swa(3)[1].count_nonzero() == 0 and pool.swa(3)[2].count_nonzero() > 0
    assert pool.global_kv(8)[r2_page].count_nonzero() == 0
    assert pool.global_kv(8)[r2_page + 1].count_nonzero() > 0
    if dspark:
        for stage in range(3):
            assert pool.dspark_kv(stage)[1].count_nonzero() == 0
            assert pool.dspark_kv(stage)[2].count_nonzero() > 0


def test_dspark_windows_join_the_swa_group():
    recipe = _dspark_recipe("cpu")
    assert recipe.dspark_stages() == 3
    groups = dict(recipe.groups())
    assert {s.group_id for s in groups} == set(V41_GROUP_GEOMETRY)
    spec = next(s for s in groups if s.group_id == SWA)
    fields = {f.field_id: f for f in groups[spec]}
    assert len(fields) == 43
    for stage in range(3):
        field = fields[f"layer.39.dspark_kv{stage}"]
        assert field.shape == (64, 512) and field.dtype == "bfloat16"
    # The three stage rows enlarge each SWA page. Two fit in a parent while
    # all groups meet the index alignment and stay inside the padding budget.
    layout = _layout(recipe)
    assert layout.lcm_block_bytes == 3_225_600
    assert dict(layout.group_packing) == {SWA: 2, R2: 45, R1: 140, TAIL: 126}
    recipe.check_layout(layout)
    setup = recipe.setup()
    assert setup.spec.token_capacity == 1024
    assert (
        setup.spec.memory_plan.arena_bytes + setup.fixed_workspace_bytes
        <= recipe.cache_budget_bytes
    )
    pool = _pool(recipe, "cpu")
    assert pool.dspark_kv(2).shape[1:] == (64, 512)
    assert pool.dspark_kv(2).dtype == torch.bfloat16
    recipe.attn_config = replace(recipe.attn_config, pd_disaggregation_enabled=True)
    from tokenspeed.runtime.pd.cache_protocol import (
        build_arena_cache_transfer_contract,
    )

    contract, _ = build_arena_cache_transfer_contract(_pool(recipe, "cpu").arena)
    assert _group_fields(contract, SWA) >= {
        f"layer.39.dspark_kv{stage}" for stage in range(3)
    }
    recipe.server_args.speculative_algorithm = None
    assert recipe.dspark_stages() == 0
    assert _layout(recipe).lcm_block_bytes == 1_382_400
    recipe.server_args.speculative_algorithm = "DSPARK"
    recipe.draft_model_config.hf_config.dspark_num_stages = 0
    with pytest.raises(ValueError, match="positive stage count"):
        recipe.groups()


def _group_fields(contract, group_id: str) -> set[str]:
    return {
        field.field_id for field in contract.plan.fields if field.group_id == group_id
    }


@pytest.mark.parametrize("dspark", [False, True])
def test_pd_contract_describes_every_group_and_field(dspark):
    """The contract a V4.1 rank publishes: the engine host plans its routes,
    manifests and copies (``ts-pd``, whose planning fixtures include this
    contract's)."""
    from tokenspeed.runtime.pd.cache_protocol import (
        build_arena_cache_transfer_contract,
    )

    recipe = _dspark_recipe("cpu") if dspark else _recipe("cpu")
    recipe.attn_config = replace(recipe.attn_config, pd_disaggregation_enabled=True)
    pool = _pool(recipe, "cpu")
    assert pool.arena.supports_disaggregation is True
    contract, base_addr = build_arena_cache_transfer_contract(pool.arena)
    assert base_addr == pool.arena.buffer.data_ptr()
    assert [spec.group_id for spec in contract.group_specs] == [SWA, R2, R1, TAIL]
    # The replayable groups keep their declaration under PD (a peer that
    # cached them would disagree on what a hit means) and travel as ordinary
    # sliding windows: the whole retained tail ships, the replay regenerates
    # exactly that window, and nothing is re-fed on the decode side.
    specs_by_id = {spec.group_id: spec for spec in contract.group_specs}
    for gid in (SWA, TAIL):
        assert specs_by_id[gid].replayable
    assert all(spec.transfer_policy == "full_suffix" for spec in contract.group_specs)
    swa_fields = {f"layer.{i}.swa" for i in range(40)}
    if dspark:
        swa_fields.update(f"layer.39.dspark_kv{stage}" for stage in range(3))
    assert _group_fields(contract, SWA) == swa_fields
    assert _group_fields(contract, R2) == {
        f"layer.{o}.{name}" for o in (2, 8, 14) for name in ("global_kv", "index_k")
    }
    assert _group_fields(contract, TAIL) == {
        f"layer.{o}.compressor_tail" for o in (2, 8, 14)
    }


@pytest.mark.parametrize("cache_format", ["v41", "v4"])
@pytest.mark.parametrize("dspark", [False, True])
def test_every_cache_format_packs_to_the_plane_it_declares(cache_format, dspark):
    """Each format's frozen packing must be what the planner derives from it."""
    rows = V41_CACHE_FORMATS[cache_format]
    recipe = _recipe("cpu")
    spec = recipe.attn_config.component(DeepseekV41Config)
    recipe.attn_config = replace(
        recipe.attn_config, components=(replace(spec, cache_format=cache_format),)
    )
    if dspark:
        recipe.server_args.speculative_algorithm = "DSPARK"
        recipe.draft_model_config = SimpleNamespace(
            hf_config=SimpleNamespace(dspark_num_stages=3)
        )
    expected_packing = rows.dspark_group_packing if dspark else rows.group_packing
    expected_plane = rows.dspark_lcm_block_bytes if dspark else rows.lcm_block_bytes
    layout = _layout(recipe)
    recipe.check_layout(layout)
    assert layout.lcm_block_bytes == expected_plane
    assert layout.plane_bytes == (("flatkv", expected_plane),)
    assert dict(layout.group_packing) == dict(expected_packing)
    widths = {f.field_id.split(".")[-1]: f.shape[-1] for f in layout.fields}
    assert widths["swa"] == rows.swa_row_bytes
    assert widths["global_kv"] == rows.global_row_bytes
    assert widths["index_k"] == rows.index_row_bytes
    if cache_format == "v41":
        # Native sparse index scoring reads both ordinary and DSpark arenas.
        assert all(
            f.page_stride_bytes % 512 == 0
            for f in layout.fields
            if f.field_id.endswith(".index_k")
        )


def test_recipe_exact_geometry_capacity_and_dispatch():
    recipe = _recipe("cpu")
    layout = _layout(recipe)
    recipe.check_layout(layout)
    assert layout.lcm_block_bytes == 1_382_400
    assert layout.plane_bytes == (("flatkv", 1_382_400),)
    assert dict(layout.group_packing) == dict(V41_CACHE_FORMATS["v41"].group_packing)
    specs = {s.group_id: s for s, _ in recipe.groups()}
    assert [specs[g].block_granularity for g in V41_GROUP_GEOMETRY] == [64, 128, 64, 2]
    assert all(s.attn_kind != "state" for s in specs.values())
    assert specs[SWA].sliding_window_tokens == 128
    assert specs[TAIL].sliding_window_tokens == 2
    payload = {
        gid: sum(f.payload_bytes for f in fields)
        for (spec, fields) in recipe.groups()
        for gid in (spec.group_id,)
    }
    assert payload == {SWA: 1_351_680, R2: 68_352, R1: 22_784, TAIL: 24_576}
    assert len(layout.fields) == 51
    assert all(f.page_stride_bytes % 256 == 0 for f in layout.fields)
    setup = recipe.setup()
    assert setup.spec.token_capacity == 1024
    assert (
        setup.spec.memory_plan.arena_bytes + setup.fixed_workspace_bytes
        <= recipe.cache_budget_bytes
    )
    from tokenspeed.runtime.configs.model_config import AttentionArch
    from tokenspeed.runtime.layers.attention.registry import (
        _create_attn_backend,
        _resolve_attn_side,
        _resolve_cache_family,
    )

    assert isinstance(recipe, DeepseekV41Recipe)
    assert isinstance(
        _create_attn_backend(AttentionArch.MLA, recipe.attn_config),
        DeepseekV41AttentionBackend,
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41_text"),
        model_profile=None,
    )
    profile = _resolve_attn_side(model, requested_backend=None)
    assert _resolve_cache_family(profile, recipe.attn_config) == "deepseek_v41"


def test_recipe_declares_the_private_groups_replayable():
    """The SWA and compressor-tail groups leave prefix caching: the recipe
    marks them replayable, the scheduler bridge forwards the flag, and the
    backend refuses a pool that would share them through a hit."""
    from tokenspeed.runtime.engine.scheduler_utils import pool_to_cache_groups

    recipe = _recipe("cpu")
    specs = {s.group_id: s for s, _ in recipe.groups()}
    expected = {SWA: True, R2: False, R1: False, TAIL: True}
    assert {gid: s.replayable for gid, s in specs.items()} == expected
    # What a hit re-feeds is the whole retention window: the attention window
    # or the pair, with no second number to declare.
    assert {gid: s.sliding_window_tokens for gid, s in specs.items()} == {
        SWA: 128,
        R2: None,
        R1: None,
        TAIL: 2,
    }
    backend = _backend("cpu", 2)
    groups = {g.group_id: g for g in pool_to_cache_groups(backend.cache_pool)}
    assert {gid: g.replayable for gid, g in groups.items()} == expected
    with pytest.raises(ValueError, match="sliding-window"):
        replace(specs[R1], replayable=True)
    cached_swa = tuple(
        replace(spec, replayable=False) if spec.group_id == SWA else spec
        for spec, _ in recipe.groups()
    )
    arena = CacheArena(
        _layout(recipe).bind(16),
        "cpu",
        cache_group_specs=cached_swa,
        token_capacity=1024,
        enable_memory_saver=False,
    )
    pool = DeepseekV41CachePool(arena, layer_num=40, rank=0, field_layer_offset=0)
    with pytest.raises(ValueError, match="must be a replayable group"):
        backend.set_cache_pool(pool)


def test_owner_topology_and_reject_invalid_recipes():
    owners, sources = v41_layer_mapping(RATIOS, OWNERS, SOURCES, 20)
    assert owners == (-1, -1) + (2,) * 6 + (8,) * 6 + (14,) * 6 + (20,) * 20
    assert sources[20:] == (20,) * 4 + (24,) * 4 + (28,) * 4 + (32,) * 4 + (36,) * 4
    with pytest.raises(ValueError):
        v41_layer_mapping(RATIOS, OWNERS, SOURCES, 14)
    with pytest.raises(ValueError):
        v41_layer_mapping((0, 1), (1,), (0, 1), 1)
    config = _config("cpu")
    with pytest.raises(ValueError, match="capacities"):
        DeepseekV41AttentionBackend(
            config, replace(config.component(DeepseekV41Config), index_topk=513)
        )
    recipe = _recipe("cpu")
    recipe.draft_attn_config = recipe.attn_config
    recipe.draft_model_config = SimpleNamespace(num_attention_layers=3)
    with pytest.raises(NotImplementedError, match="target layers only"):
        recipe.groups()


def test_pool_strides_owner_fences_and_no_redundant_fields():
    backend = _backend("cpu", 2)
    pool = backend.cache_pool
    waited: list[int] = []

    class _Tracker:
        """Records the layer index each cache-pool accessor waits on."""

        def wait_for_layer(self, layer_index: int) -> None:
            waited.append(layer_index)

    pool.layerwise_load_tracker = _Tracker()
    for get_view, shape, stride, owner in (
        (lambda: pool.swa(7), (64, 528), 1_382_400, 7),
        (lambda: pool.global_kv(8), (64, 288), 69_120, 8),
        (lambda: pool.index_k(20), (64, 68), 23_040, 20),
        (lambda: pool.compressor_tail(14), (2, 2, 512), 25_600, 14),
    ):
        view = get_view()
        assert tuple(view.shape[1:]) == shape
        assert view.stride(0) * view.element_size() == stride
        assert (
            view.untyped_storage().data_ptr()
            == pool.arena.buffer.untyped_storage().data_ptr()
        )
        assert waited[-1] == owner
    assert waited == [7, 8, 20, 14]
    waited.clear()
    pool.get_key_buffer(3)
    pool.get_value_buffer(5)
    pool.get_kv_buffer(9)
    assert waited == [3, 5, 9]
    with pytest.raises(ValueError, match="not planned"):
        pool.global_kv(24)
    assert pool.history_group_by_layer() == {layer: SWA for layer in range(40)}

    dspark_pool = _pool(_dspark_recipe("cpu"), "cpu")
    dspark_waited: list[int] = []

    class _DsparkTracker:
        """Records the layer index each DSpark accessor waits on."""

        def wait_for_layer(self, layer_index: int) -> None:
            dspark_waited.append(layer_index)

    dspark_pool.layerwise_load_tracker = _DsparkTracker()
    dspark_pool.dspark_kv(0)
    dspark_pool.dspark_kv(2)
    assert dspark_waited == [39, 39]


class _UndeclaredV41Pool(DeepseekV41CachePool):
    """Subclass omitting ``layer_accesses_wait_for_load``."""


class _GlobalWriteInnerModel(torch.nn.Module):
    """Minimal inner model executing a global KV write inside graph capture."""

    def __init__(self, device: str) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(2, 4, device=device)
        self.write_step: Callable[[], None] | None = None

    def forward(self, input_ids, positions, ctx, *, input_embeds=None):
        """Run the configured KV write step and return scaled embeddings."""
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        if self.write_step is not None:
            self.write_step()
        return input_embeds * 2, None


class _PassThroughLogits(torch.nn.Module):
    """Logits processor returning hidden states unchanged for replay checks."""

    def forward(self, input_ids, hidden, lm_head, metadata, aux):
        """Return the replayed hidden states unchanged as the logits."""
        return hidden


@dataclass
class _ReplayModelConfig:
    """Minimal model config fields read by PrefillGraph.__init__."""

    requires_request_token_history: bool = False
    is_multimodal_active: bool = False


@dataclass
class _ReplayModelRunner:
    """Minimal model runner collaborator passed to PrefillGraph.__init__."""

    model: torch.nn.Module
    model_config: _ReplayModelConfig
    is_generation: bool = True
    is_multimodal: bool = False


@dataclass
class _ReplayDeviceExecutor:
    """Executor collaborator exposing streams and pool to DeviceHandle."""

    device: str
    device_module: Any
    default_stream: Any
    execution_stream: Any
    token_to_kv_pool: DeepseekV41CachePool
    draft_token_to_kv_pool: Any
    _cache_runtime_contract: Any
    _cache_kvp_rank: int
    drafter: Any

    def complete_pending_drafting(self) -> None:
        """No-op settle hook called by DeviceHandle.execute."""


class _V41ReplayHarness(NamedTuple):
    """CUDA backend, executor, handle, context, and PrefillGraph for replay."""

    backend: DeepseekV41AttentionBackend
    pool: DeepseekV41CachePool
    executor: Any
    handle: Any
    r1_group: int
    ctx: Any
    owner: Any
    inner_model: _GlobalWriteInnerModel


class _StagedGlobalPage(NamedTuple):
    """Staged Host-L2 global page fields and expected hit/tail tensors."""

    raw_global: torch.Tensor
    raw_index: torch.Tensor
    new_main: torch.Tensor
    new_index: torch.Tensor
    expected_hit_main: torch.Tensor
    expected_hit_index: torch.Tensor
    expected_tail_main: torch.Tensor
    expected_tail_index: torch.Tensor


class _ScheduledReplayOps(NamedTuple):
    """Real scheduler WriteBackOp and LoadBackOp instances for replay tests."""

    write_back: Any
    warmup_load: Any
    replay_load: Any
    src_page: int
    dst_page: int


def _advance_scheduler_plan(ts, scheduler, plan) -> None:
    """Finish every forward and acknowledge every cache op emitted in plan."""
    events = ts.ExecutionEvent()
    count = 0
    for forward in plan.forward:
        for req_id in forward.request_ids:
            ext = ts.ForwardEvent.ExtendResult()
            ext.request_id = req_id
            ext.tokens = [9001]
            events.add_event(ext)
            fin = ts.ForwardEvent.Finish()
            fin.request_id = req_id
            events.add_event(fin)
            count += 2
    for op in plan.cache:
        if isinstance(op, ts.Cache.WriteBackOp):
            for op_id in op.op_ids:
                done = ts.Cache.WriteBackDoneEvent()
                done.op_id = op_id
                events.add_event(done)
                count += 1
        elif isinstance(op, ts.Cache.LoadBackOp):
            for op_id in op.op_ids:
                done = ts.Cache.LoadBackDoneEvent()
                done.op_id = op_id
                events.add_event(done)
                count += 1
    if count:
        scheduler.advance(events)


def _build_v41_scheduler_cache_ops(
    ts, pool: DeepseekV41CachePool, executor, r1_group: int
) -> _ScheduledReplayOps:
    """Emit real scheduler WriteBackOp and LoadBackOp batches for the pool."""
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (
        cache_group_config,
    )

    arena = pool.arena
    contract = arena.runtime_contract
    cfg = ts.SchedulerConfig()
    cfg.num_device_pages = contract.num_lcm_blocks + 1
    cfg.num_host_pages = executor.num_host_pages
    cfg.num_snapshot_pages = 1
    cfg.disable_l2_cache = False
    cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteThrough
    cfg.host_store_hold_max_plans = 0
    cfg.host_store_hold_max_blocks = 0
    cfg.enable_l3_storage = False
    cfg.max_scheduled_tokens = 2048
    cfg.max_batch_size = 2
    cfg.max_resident_requests = 2
    cfg.prefix_granularity = arena.prefix_granularity
    cfg.decode_input_tokens = 1
    cfg.overlap_schedule_depth = 0
    cfg.role = ts.SchedulerConfig.Role.Fused
    cfg.disable_prefix_cache = False
    cfg.cache_groups = [
        cache_group_config(
            spec,
            total_pages=contract.group_page_counts[spec.group_id],
            cache_blocks_per_lcm_block=contract.virtual_packing[spec.group_id],
        )
        for spec in arena.cache_group_specs
    ]
    cfg.host_group_packing = list(executor.host_group_packing)
    scheduler = ts.Scheduler(cfg)

    prefix = list(range(10, 10 + arena.prefix_granularity))
    req = ts.RequestSpec()
    req.request_id = "seed"
    req.tokens = prefix
    scheduler.submit_requests([req])
    _advance_scheduler_plan(ts, scheduler, scheduler.next_execution_plan())
    wb_plan = scheduler.next_execution_plan()
    write_back = next(
        op for op in wb_plan.cache if isinstance(op, ts.Cache.WriteBackOp)
    )
    _advance_scheduler_plan(ts, scheduler, wb_plan)

    assert scheduler.clear_l1_cache()
    warm_req = ts.RequestSpec()
    warm_req.request_id = "warm"
    warm_req.tokens = prefix + list(range(5000, 5032))
    scheduler.submit_requests([warm_req])
    warm_plan = scheduler.next_execution_plan()
    warmup_load = next(
        op for op in warm_plan.cache if isinstance(op, ts.Cache.LoadBackOp)
    )
    _advance_scheduler_plan(ts, scheduler, warm_plan)
    _advance_scheduler_plan(ts, scheduler, scheduler.next_execution_plan())

    assert scheduler.clear_l1_cache()
    replay_req = ts.RequestSpec()
    replay_req.request_id = "replay"
    replay_req.tokens = prefix + list(range(6000, 6032))
    scheduler.submit_requests([replay_req])
    replay_plan = scheduler.next_execution_plan()
    replay_load = next(
        op for op in replay_plan.cache if isinstance(op, ts.Cache.LoadBackOp)
    )

    src_page, host_page = next(
        (int(src), int(dst))
        for gid, src, dst in zip(
            write_back.group_ids[0],
            write_back.src_pages[0],
            write_back.dst_pages[0],
            strict=True,
        )
        if gid == r1_group
    )
    dst_page = next(
        int(dst)
        for gid, src, dst in zip(
            replay_load.group_ids[0],
            replay_load.src_pages[0],
            replay_load.dst_pages[0],
            strict=True,
        )
        if gid == r1_group and int(src) == host_page
    )
    return _ScheduledReplayOps(
        write_back=write_back,
        warmup_load=warmup_load,
        replay_load=replay_load,
        src_page=src_page,
        dst_page=dst_page,
    )


def _build_replay_causal_lm(
    device: str,
) -> tuple[torch.nn.Module, _GlobalWriteInnerModel]:
    """Construct a real BaseCausalLM wrapper around _GlobalWriteInnerModel."""
    from transformers import PretrainedConfig

    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM

    inner = _GlobalWriteInnerModel(device)

    class _ReplayCausalLM(BaseCausalLM):
        """BaseCausalLM test wrapper binding the local inner model."""

        def resolve_model(self, config, mapping, quant_config, prefix):
            """Return the global-write inner model under test."""
            return inner

        def resolve_lm_head(self, config, quant_config, prefix):
            """Return an identity LM head so outputs stay hidden states."""
            return torch.nn.Identity()

        def resolve_logits_processor(self, config):
            """Return the pass-through logits processor for replay checks."""
            return _PassThroughLogits()

    return _ReplayCausalLM(PretrainedConfig(), Mapping(rank=0, world_size=1)), inner


def _build_v41_replay_harness(*, declared: bool, bucket: int) -> _V41ReplayHarness:
    """Build CUDA backend, HostCacheExecutor, DeviceHandle, and PrefillGraph."""
    from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
    from tokenspeed.runtime.cache.l2.sizing import RetractionPoolRequest
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    backend = _backend("cuda", 2)
    pool = backend.cache_pool
    if not declared:
        pool = _UndeclaredV41Pool(
            pool.arena,
            layer_num=pool.layer_num,
            rank=pool.rank,
            field_layer_offset=pool.field_layer_range.start,
        )
        backend.set_cache_pool(pool)
        backend.init_cuda_graph_state(2, max_tokens_per_req=1, overlap_schedule_depth=1)
    executor = HostCacheExecutor(
        pool,
        host_register_chunk_bytes=0,
        host_register_serialize=False,
        host_l2_allocator=None,
        release_host_cache_on_sleep=False,
        release_snapshot_on_sleep=False,
        draft_pool=None,
        l2_tier=True,
        host_ratio=1.0,
        host_size_gb=0,
        snapshot_pool=RetractionPoolRequest(
            host_gb=0.0,
            ratio=0.0,
            max_retracted_requests=0,
            tail_lcm_blocks_per_request=0,
        ),
        slot_state_exporters=None,
        io_backend="kernel",
        huffman_config=None,
        attn_tp_rank=0,
        kvp_rank=0,
        nprocs_per_node=1,
        world_cpu_group=None,
        block_alignment=1,
    )
    device_executor = _ReplayDeviceExecutor(
        device="cuda",
        device_module=torch.cuda,
        default_stream=torch.cuda.default_stream(),
        execution_stream=torch.cuda.Stream(),
        token_to_kv_pool=pool,
        draft_token_to_kv_pool=None,
        _cache_runtime_contract=pool.arena.runtime_contract,
        _cache_kvp_rank=0,
        drafter=None,
    )
    handle = DeviceHandle(
        device_executor,
        host_cache_executor=executor,
        fence_l2_transfers_before_forward=False,
    )
    handle.bind_device_thread()

    groups = [group.group_id for group in executor.layout.groups]
    r1_group = groups.index(R1)
    text_model, inner_model = _build_replay_causal_lm("cuda")
    config = ModelExecutorConfig(
        max_req_pool_size=2,
        output_length=1,
        enforce_eager=False,
        acl_graph_memory_policy="discard",
        enable_dp_local_cuda_graph=False,
        prefix_granularity=pool.arena.prefix_granularity,
        max_num_seqs=1,
        chunked_prefill_size=bucket,
        vocab_size=2,
        input_vocab_size=2,
        context_len=backend.context_len,
        physical_context_len=backend.context_len,
        device="cuda",
        gpu_id=torch.cuda.current_device(),
        global_rank=0,
        cudagraph_capture_sizes=[1],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=1,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        full_vocab_top_k=0,
        input_logprob_chunk_tokens=bucket,
        enable_adaptive_verify=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        disable_prefill_graph=False,
        prefill_graph_max_tokens=bucket,
        prefill_graph_capture_sizes=[bucket],
        disable_autotune=True,
    )
    input_buffers = InputBuffers(1, bucket, 2, device="cuda")
    owner = PrefillGraph(
        _ReplayModelRunner(model=text_model, model_config=_ReplayModelConfig()),
        backend,
        pool,
        input_buffers,
        config,
        TorchMemorySaverAdapter.create(enable=False, device="cpu"),
        num_warmup=1,
    )
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=1,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        input_num_tokens=bucket,
        forward_mode=ForwardMode.EXTEND,
    )
    return _V41ReplayHarness(
        backend=backend,
        pool=pool,
        executor=executor,
        handle=handle,
        r1_group=r1_group,
        ctx=ctx,
        owner=owner,
        inner_model=inner_model,
    )


def _stage_host_global_page_and_tail(
    harness, ts, ops: _ScheduledReplayOps, *, owner_layer: int, hit: int
):
    """Warm layer waiters, write source page to L2, and build expected data."""
    backend = harness.backend
    pool = harness.pool
    handle = harness.handle

    # Warm the transfer table and waiter kernels for every layer (both
    # owner_layer and the whole-load fallback layer_num - 1) before holding
    # back the load stream below.
    handle.execute(ts.ExecutionPlan(), None, cache_ops=[ops.warmup_load])
    for layer_id in range(pool.layer_num):
        pool.layerwise_load_tracker.wait_for_layer(layer_id)

    torch.manual_seed(37)
    src_slots = torch.arange(
        ops.src_page * 64, (ops.src_page + 1) * 64, dtype=torch.int32, device="cuda"
    )
    raw_global = pool.arena.field(f"layer.{owner_layer}.global_kv")
    raw_index = pool.arena.field(f"layer.{owner_layer}.index_k")

    new_main = torch.randn(hit, 512, dtype=torch.bfloat16, device="cuda") + 2.0
    new_index = torch.randn(hit, 128, dtype=torch.bfloat16, device="cuda") - 2.0
    dsv41.cache_scatter(new_main, raw_global, src_slots[:hit], backend.global_format)
    dsv41.cache_scatter(new_index, raw_index, src_slots[:hit], backend.index_format)
    expected_tail_main = dsv41.cache_gather(
        raw_global, src_slots[:hit], backend.global_format, None
    )
    expected_tail_index = dsv41.cache_gather(
        raw_index, src_slots[:hit], backend.index_format, None
    )

    host_main_in = torch.randn(64, 512, dtype=torch.bfloat16, device="cuda")
    host_index_in = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    dsv41.cache_scatter(host_main_in, raw_global, src_slots, backend.global_format)
    dsv41.cache_scatter(host_index_in, raw_index, src_slots, backend.index_format)
    expected_hit_main = dsv41.cache_gather(
        raw_global, src_slots[:hit], backend.global_format, None
    )
    expected_hit_index = dsv41.cache_gather(
        raw_index, src_slots[:hit], backend.index_format, None
    )
    torch.cuda.synchronize()

    handle.execute(ts.ExecutionPlan(), None, cache_ops=[ops.write_back])
    torch.cuda.synchronize()
    expected_acks = sorted(
        int(op_id) for op_id in (*ops.warmup_load.op_ids, *ops.write_back.op_ids)
    )
    assert sorted(int(ack.op_id) for ack in handle.poll_cache_results()) == (
        expected_acks
    )
    return _StagedGlobalPage(
        raw_global=raw_global,
        raw_index=raw_index,
        new_main=new_main,
        new_index=new_index,
        expected_hit_main=expected_hit_main,
        expected_hit_index=expected_hit_index,
        expected_tail_main=expected_tail_main,
        expected_tail_index=expected_tail_index,
    )


def _assert_global_page_contents(
    backend, staged, *, page: int, hit: int, tail_slots: torch.Tensor
) -> None:
    """Assert hit prefix rows and replayed tail rows both survived Host H2D."""
    hit_slots = torch.arange(
        page * 64, page * 64 + hit, dtype=torch.int32, device="cuda"
    )
    assert torch.equal(
        dsv41.cache_gather(staged.raw_global, hit_slots, backend.global_format, None),
        staged.expected_hit_main,
    )
    assert torch.equal(
        dsv41.cache_gather(staged.raw_global, tail_slots, backend.global_format, None),
        staged.expected_tail_main,
    )
    assert torch.equal(
        dsv41.cache_gather(staged.raw_index, hit_slots, backend.index_format, None),
        staged.expected_hit_index,
    )
    assert torch.equal(
        dsv41.cache_gather(staged.raw_index, tail_slots, backend.index_format, None),
        staged.expected_tail_index,
    )


@triton.jit
def _wait_for_host_release(flag):
    while tl.load(flag, volatile=True) == 0:
        pass


@contextmanager
def _hold_load_stream(stream):
    """Keep the stream pending until the host has submitted or observed replay."""
    # Mapped host memory lets the host release even a stalled device stream.
    flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    with torch.cuda.stream(stream):
        _wait_for_host_release[(1,)](flag, num_warps=1)
    # A replay that incorrectly blocks on the held load must fail and drain.
    watchdog = Timer(30, flag.fill_, args=(1,))
    watchdog.start()
    try:
        yield
        assert flag.item() == 0, "replay blocked on the held load stream"
    finally:
        watchdog.cancel()
        watchdog.join()
        flag.fill_(1)
        stream.synchronize()


def _assert_replay_wait_scope(
    harness: _V41ReplayHarness,
    replay_ids: torch.Tensor,
    expected_result: torch.Tensor,
    *,
    bucket: int,
    per_layer: bool,
) -> None:
    """Distinguish per-layer from whole-load replay waits via stream progress.

    Releases every layer before the last immediately while holding back the
    unrelated final layer on the load stream. A per-layer wait completes replay
    before the final layer finishes; a whole-load wait stalls until it does.
    """
    from tokenspeed.runtime.utils.common import maybe_inference_mode

    tracker = harness.pool.layerwise_load_tracker
    load = tracker.begin_load()
    events = tracker.event_sets[load]
    events.layer_ready_flags = None
    events.wait_layer_ready = None
    events.layer_done_events = [
        torch.cuda.Event() for _ in range(harness.pool.layer_num)
    ]
    load_stream = harness.executor.load_stream
    replay_stream = torch.cuda.Stream()
    load_stream.wait_stream(torch.cuda.current_stream())
    replay_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(load_stream):
        for event in events.layer_done_events[:-1]:
            event.record()
    late_done = torch.cuda.Event(enable_timing=True)
    events.layer_done_events[-1] = late_done
    replay_done = torch.cuda.Event(enable_timing=True)
    tracker.set_consumers(load)
    with _hold_load_stream(load_stream):
        late_done.record(load_stream)
        with torch.cuda.stream(replay_stream), maybe_inference_mode():
            result = harness.owner.replay(
                harness.ctx,
                replay_ids,
                buckets=(bucket, None),
            )
            replay_done.record(replay_stream)
        if per_layer:
            # Replay only reads ready layers and must finish with the gate closed.
            replay_done.synchronize()
            assert not late_done.query()
    replay_done.synchronize()
    if not per_layer:
        # Both timestamps are recorded on the device, independent of host polling.
        assert late_done.elapsed_time(replay_done) >= 0
    assert torch.equal(result, expected_result)


@pytest.mark.parametrize(
    ("tracker_at_capture", "declared"), [(True, True), (False, True), (True, False)]
)
def test_prefill_graph_replay_writes_loaded_global_page_after_host_load(
    tracker_at_capture, declared
):
    """Replay waits for a delayed Host load before writing a global page.

    A Host tail hit loads the global R1 block into page 2 while a captured
    prefill segment writes new rows into its upper half via ``write_global``.
    With the H2D held back on the load stream, the replay must wait before the
    segment (using a per-layer wait when declared and captured with the
    tracker, or a whole-load wait otherwise) so the late H2D never overwrites
    the written rows.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    ts = pytest.importorskip("tokenspeed_engine.scheduler")

    from tokenspeed.runtime.execution.memory_delta import (
        NULL_MEMORY_DELTA_OBSERVER,
    )
    from tokenspeed.runtime.utils.common import maybe_inference_mode

    owner_layer = 20
    hit, bucket = 32, 32
    harness = _build_v41_replay_harness(declared=declared, bucket=bucket)
    backend = harness.backend
    pool = harness.pool
    handle = harness.handle
    owner = harness.owner

    try:
        ops = _build_v41_scheduler_cache_ops(
            ts, pool, harness.executor, harness.r1_group
        )
        page = ops.dst_page
        staged = _stage_host_global_page_and_tail(
            harness, ts, ops, owner_layer=owner_layer, hit=hit
        )
        tables = _tables("cuda")
        tables[R1][0, 0] = page
        meta = _extend(backend, tables, [hit], [hit], [0], [64])
        tail_slots = backend.cache_slots(
            R1, meta.positions, meta.request_indices, ForwardMode.EXTEND
        )

        def write_step() -> None:
            if declared:
                backend.write_global_slots(
                    owner_layer,
                    staged.new_main,
                    staged.new_index,
                    meta.positions,
                    tail_slots,
                    main_rope_cache=None,
                )
            else:
                # Bypass the fence, as an undeclared pool accessor may.
                dsv41.cache_scatter(
                    staged.new_main,
                    staged.raw_global,
                    tail_slots,
                    backend.global_format,
                )
                dsv41.cache_scatter(
                    staged.new_index,
                    staged.raw_index,
                    tail_slots,
                    backend.index_format,
                )

        harness.inner_model.write_step = write_step
        with patch.object(
            pool,
            "layerwise_load_tracker",
            pool.layerwise_load_tracker if tracker_at_capture else None,
        ):
            owner.capture(None, entries=None, observer=NULL_MEMORY_DELTA_OBSERVER)

        pool.arena.zero_blocks({R1: np.asarray([page])})
        replay_ids = torch.ones(bucket, dtype=torch.int64, device="cuda")
        expected_result = harness.inner_model.embed_tokens(replay_ids) * 2
        with _hold_load_stream(harness.executor.load_stream):
            handle.execute(ts.ExecutionPlan(), None, cache_ops=[ops.replay_load])
            with maybe_inference_mode():
                result = owner.replay(
                    harness.ctx,
                    replay_ids,
                    buckets=(bucket, None),
                )
            assert not harness.executor.load_stream.query()
        torch.cuda.synchronize()
        assert [int(ack.op_id) for ack in handle.poll_cache_results()] == [
            int(op_id) for op_id in ops.replay_load.op_ids
        ]
        assert torch.equal(result, expected_result)
        _assert_global_page_contents(
            backend, staged, page=page, hit=hit, tail_slots=tail_slots
        )
        _assert_replay_wait_scope(
            harness,
            replay_ids,
            expected_result,
            bucket=bucket,
            per_layer=tracker_at_capture and declared,
        )
        assert pool.layerwise_load_tracker.consumer_indices
        handle.execute(ts.ExecutionPlan(), None, cache_ops=[])
        assert pool.layerwise_load_tracker.consumer_indices == ()
    finally:
        owner.release_graphs()
        handle.shutdown_cache()


def test_refresh_pointer_stability_padding_and_mapping():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    for actual in (2, 1, 0, 2):
        backend.refresh_decode_metadata(
            2,
            actual,
            torch.tensor([19, 7]),
            torch.tensor([129, 4]),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            num_extends=0,
            for_graph_replay=False,
        )
        meta = backend.query_metadata(ForwardMode.DECODE)
        pointers = [t.data_ptr() for t in meta.block_tables.values()] + [
            meta.positions.data_ptr(),
            backend.write_locations(None, ForwardMode.DECODE).data_ptr(),
        ]
        if actual == 2 and not hasattr(backend, "test_pointers"):
            backend.test_pointers = pointers
        assert pointers == backend.test_pointers
        assert meta.positions.tolist() == [128, 3][:actual] + [-1] * (2 - actual)
        assert all(not bool(t[actual:].any()) for t in meta.block_tables.values())
        slots = backend.cache_slots(
            SWA, meta.positions, meta.request_indices, ForwardMode.DECODE
        )
        assert (slots[actual:] == -1).all()
    rows = torch.tensor([[0, 63, 64, 65, -1]])
    slots = backend.global_read_slots(
        2, rows, torch.tensor([129]), torch.tensor([0]), ForwardMode.DECODE
    )
    assert slots.tolist() == [[161 * 64, 161 * 64 + 63, 162 * 64, -1, -1]]
    tables[SWA][0, 2] = 0
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([1]),
        torch.tensor([129]),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=False,
    )
    assert backend.write_locations(None, ForwardMode.DECODE).tolist() == [-1]
    assert (
        DeepseekV41AttentionBackend.init_forward_metadata_capture_cuda_graph
        is AttentionBackend.init_forward_metadata_capture_cuda_graph
    )
    backend.init_forward_metadata_capture_cuda_graph(
        1, torch.tensor([0]), torch.tensor([1]), ForwardMode.DECODE, block_tables=tables
    )
    assert backend.query_metadata(ForwardMode.DECODE).positions.tolist() == [-1]
    with pytest.raises(ValueError, match="missing cache block table"):
        backend.refresh_decode_metadata(
            1,
            1,
            torch.tensor([0]),
            torch.tensor([1]),
            forward_mode=ForwardMode.DECODE,
            block_tables={},
            num_extends=0,
            for_graph_replay=False,
        )


def test_target_runner_refresh_omits_num_extends_after_mixed_metadata():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    req_pool_indices = torch.tensor([19, 7], dtype=torch.int64, device="cpu")
    seq_lens = torch.tensor([129, 4], dtype=torch.int32, device="cpu")
    backend.refresh_decode_metadata(
        2,
        2,
        req_pool_indices,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=1,
        for_graph_replay=False,
    )
    assert backend.query_metadata(ForwardMode.DECODE).positions.tolist() == [-1, 3]
    # Exercise the real runner call site without constructing a model or graphs.
    runner = SimpleNamespace(
        attn_backend=backend, draft_attn_backend=None, max_tokens_per_req=1
    )
    for actual_bs in (2, 1, 0):
        ForwardStepRunner._prepare_decode_metadata(
            runner,
            2,
            actual_bs,
            req_pool_indices,
            seq_lens,
            ForwardMode.DECODE,
            use_graph=False,
            settle=lambda: None,
            block_tables=tables,
        )
        meta = backend.query_metadata(ForwardMode.DECODE)
        assert meta.num_extends == 0
        assert meta.positions.tolist() == [128, 3][:actual_bs] + [-1] * (2 - actual_bs)
        assert backend.write_locations(None, ForwardMode.DECODE).tolist() == (
            [192, 323][:actual_bs] + [-1] * (2 - actual_bs)
        )


@pytest.mark.parametrize("prefix", [127, 128])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4, 5])
def test_packed_compressor_rejected_suffix_every_acceptance(prefix, accepted):
    width = 5
    backend = _verify_backend("cpu", 1, width)
    tables = _tables("cpu")
    torch.manual_seed(41)
    content, scores = torch.randn(2, prefix + width, 512)
    new_content, new_scores = torch.randn(2, width, 512)
    meta = _extend(backend, tables, [prefix], [0], [0], _final([prefix], [0]))
    backend.compress(
        2,
        content[:prefix],
        scores[:prefix],
        ForwardMode.EXTEND,
        norm_weight=None,
        norm_eps=0.0,
    )
    for start, values, gates in (
        (prefix, content[prefix:], scores[prefix:]),
        (prefix + accepted, new_content, new_scores),
    ):
        backend.refresh_decode_metadata(
            1,
            1,
            torch.tensor([19]),
            torch.tensor([start + width]),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            num_extends=0,
            num_tokens=width,
            for_graph_replay=False,
        )
        meta = backend.query_metadata(ForwardMode.DECODE)
        pooled, positions, _ = backend.compress(
            2,
            values,
            gates,
            ForwardMode.DECODE,
            norm_weight=None,
            norm_eps=0.0,
        )
    # The rejected branch is never restored or zeroed. New odd positions pair
    # with either retained accepted inputs or an input in the replacement window.
    full_content = torch.cat((content[: prefix + accepted], new_content))
    full_scores = torch.cat((scores[: prefix + accepted], new_scores))
    live = positions >= 0
    pair = positions[live, None] + torch.arange(2)
    expected = (full_content[pair] * full_scores[pair].softmax(1)).sum(1)
    # CPU float32 kernels round differently across vector widths (one ulp on
    # some hosts), so compare at float32 precision rather than bit for bit.
    torch.testing.assert_close(pooled[live], expected, rtol=1.3e-6, atol=1e-6)
    assert not pooled[~live].any()
    assert not backend.cache_pool.compressor_tail(2)[0].any()


def test_compressor_odd_chunks_arbitrary_requests_and_rejected_suffix():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    torch.manual_seed(5)
    content, scores = torch.randn(7, 512), torch.randn(7, 512)
    expected = (
        content[:6].view(3, 2, 512) * scores[:6].view(3, 2, 512).softmax(1)
    ).sum(1)
    parts = []
    for prefix, count in ((0, 3), (3, 2), (5, 2)):
        meta = _extend(
            backend, tables, [count], [prefix], [0], _final([count], [prefix])
        )
        pooled, pos, req = backend.compress(
            2,
            content[prefix : prefix + count],
            scores[prefix : prefix + count],
            ForwardMode.EXTEND,
            norm_weight=None,
            norm_eps=0.0,
        )
        assert pooled.shape == (count, 512)
        active = pos >= 0
        parts.append(pooled[active])
        assert (pos[active] % 2 == 0).all() and (req[active] == 0).all()
        assert not bool(pooled[~active].any())
        assert (req[~active] == -1).all()
    torch.testing.assert_close(torch.cat(parts), expected)
    # Position-addressed history survives an uncommitted suffix; this is not
    # a claim that the gated speculative scheduler/commit path is supported.
    meta = _extend(backend, tables, [2], [7], [0], _final([2], [7]))
    backend.compress(
        2,
        torch.randn(2, 512),
        torch.randn(2, 512),
        ForwardMode.EXTEND,
        norm_weight=None,
        norm_eps=0.0,
    )
    # Reject that suffix logically, then complete a different token7.
    meta = _extend(backend, tables, [1], [7], [0], _final([1], [7]))
    new_content, new_scores = torch.randn(1, 512), torch.randn(1, 512)
    pooled, _, _ = backend.compress(
        2,
        new_content,
        new_scores,
        ForwardMode.EXTEND,
        norm_weight=None,
        norm_eps=0.0,
    )
    want = (
        torch.stack((content[6], new_content[0]))
        * torch.stack((scores[6], new_scores[0])).softmax(0)
    ).sum(0)
    torch.testing.assert_close(pooled[0], want)
    lookup = backend._lookup_rows(
        torch.tensor([4, 2, 4]),
        torch.tensor([1, 0, 0]),
        torch.tensor([4, 4, 3]),
        torch.tensor([0, 1, 0]),
    )
    assert lookup.tolist() == [2, 0, -1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_quantized_joint_attention_and_reindex_reuse():
    from tokenspeed_kernel.ops.attention import dsv41

    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    meta = _extend(backend, tables, [17, 3], [0, 0], [0, 0], _final([17, 3], [0, 0]))
    torch.manual_seed(7)
    n = meta.positions.numel()
    main = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
    index = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16)
    backend.write_global(
        20,
        main,
        index,
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        main_rope_cache=None,
    )
    q = torch.randn(n, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
    iq = torch.randn(n, 2, 128, device="cuda", dtype=torch.bfloat16)
    iw = torch.rand(n, 2, device="cuda", dtype=torch.bfloat16)
    sink = torch.tensor([0.3, -0.7], device="cuda", dtype=torch.float32)
    out = backend.forward_v41(
        q,
        swa,
        layer_id=20,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.EXTEND,
        index_q=iq,
        index_weights=iw,
        attn_sink=sink,
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=None,
        key_rows=None,
    )
    record = backend.sparse_topk.prefill
    swa_fmt, global_fmt = backend.swa_format, backend.global_format
    dq_swa = dsv41.cache_unpack(dsv41.cache_pack(swa, swa_fmt, None), swa_fmt, None)
    dq_main = dsv41.cache_unpack(
        dsv41.cache_pack(main, global_fmt, None), global_fmt, None
    )
    expected = []
    for i in range(n):
        p, r = int(meta.positions[i]), int(meta.request_indices[i])
        req_rows = torch.where(meta.request_indices == r)[0]
        sw = dq_swa[req_rows[max(0, p - 127) : p + 1]]
        ids = record.logical_rows[i, : int(record.lengths[i])].long()
        kv = torch.cat((sw, dq_main[req_rows[ids]]))
        logits = q[i].float() @ kv.float().T * 512**-0.5
        probs = torch.cat((logits, sink[:, None]), 1).softmax(1)[:, :-1]
        expected.append((probs @ kv.float()).to(torch.bfloat16))
    torch.testing.assert_close(out, torch.stack(expected), rtol=0.02, atol=0.02)
    candidates = record.candidates
    assert candidates is not None
    # Different query order/subset, then another reindex: candidates must not
    # be replaced by layer24's TopK or interpreted as tensor row numbers.
    pick = torch.tensor([18, 16, 4], device="cuda")
    positions, requests = meta.positions[pick], meta.request_indices[pick]
    reuse, _ = backend.select_global(
        21,
        None,
        None,
        positions,
        requests,
        ForwardMode.EXTEND,
        None,
        query_shard=None,
    )
    want = backend.global_read_slots(
        20, record.logical_rows[pick], positions, requests, ForwardMode.EXTEND
    )
    torch.testing.assert_close(reuse, want)
    for layer in (24, 28):
        slots, lengths = backend.select_global(
            layer,
            iq[pick],
            iw[pick],
            positions,
            requests,
            ForwardMode.EXTEND,
            None,
            query_shard=None,
        )
        assert backend.sparse_topk.prefill.candidates is candidates
        assert (lengths > 0).all() and (slots[:, 0] >= 0).all()
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([0], device="cuda"),
        torch.tensor([18], device="cuda"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=False,
    )
    assert backend.sparse_topk.prefill is None and backend.sparse_topk.decode is None
    torch.cuda.synchronize()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_cdna4,
    reason="the E4M3 prefill workspace's kernel is gfx950 only",
)
@pytest.mark.parametrize("query_group", [(0,), (0, 1)], ids=["one-rank", "two-rank"])
@pytest.mark.parametrize("layer", [0, 20])
def test_gpu_prefill_fp8_workspace_matches_reference(monkeypatch, layer, query_group):
    """At 64 query heads on gfx950 the backend gathers histories to E4M3,
    casts the SWA keys into the E4M3 workspace and runs the FP8-dot kernel;
    the output agrees with the torch reference over the cached values within
    E4M3 rounding of q, K, V and P (each at most 2**-4 relative): the worst
    cosine similarity per token and head measured 0.9967 on layer 20 (gfx950,
    first run), so the check is at least 0.99, about three times that
    deviation. Layer 0 is SWA-only; layer 20 owns the ratio-1 history, whose
    compressed rows are the tokens' own (the reference indexes them so). A
    two-rank query group holding 64 heads a rank cannot exchange heads, so it
    keeps the E4M3 workspace."""
    monkeypatch.setenv("TOKENSPEED_DSV41_PREFILL_FP8", "1")
    heads = 64
    recipe = _recipe("cuda")
    spec = replace(
        recipe.attn_config.component(DeepseekV41Config),
        num_attention_heads=heads,
        attention_query_group=query_group,
    )
    recipe.attn_config = replace(recipe.attn_config, components=(spec,))
    backend = DeepseekV41AttentionBackend(recipe.attn_config, spec)
    backend.set_cache_pool(_pool(recipe, "cuda"))
    backend.init_cuda_graph_state(2, max_tokens_per_req=1, overlap_schedule_depth=1)
    assert backend._prefill_kv_fp8 is not None
    tables = _tables("cuda")
    meta = _extend(backend, tables, [150, 3], [0, 0], [0, 0], _final([150, 3], [0, 0]))
    torch.manual_seed(11)
    n = meta.positions.numel()
    main = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
    index = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16)
    owner = backend.spec.kv_owners[layer]
    if owner >= 0:
        backend.write_global(
            owner,
            main,
            index,
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            main_rope_cache=None,
        )
    q = torch.randn(n, heads, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
    iq = torch.randn(n, 2, 128, device="cuda", dtype=torch.bfloat16)
    iw = torch.rand(n, 2, device="cuda", dtype=torch.bfloat16)
    sink = torch.linspace(-2, 2, heads, device="cuda", dtype=torch.float32)
    out = backend.forward_v41(
        q,
        swa,
        layer_id=layer,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.EXTEND,
        index_q=iq if owner >= 0 else None,
        index_weights=iw if owner >= 0 else None,
        attn_sink=sink,
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=None,
        key_rows=None,
    )
    # The batch read the E4M3 workspace, which only the FP8-dot kernel takes.
    assert backend._prefill_kv_held_fp8
    swa_fmt, global_fmt = backend.swa_format, backend.global_format
    dq_swa = dsv41.cache_unpack(dsv41.cache_pack(swa, swa_fmt, None), swa_fmt, None)
    dq_main = dsv41.cache_unpack(
        dsv41.cache_pack(main, global_fmt, None), global_fmt, None
    )
    record = backend.sparse_topk.prefill if owner >= 0 else None
    expected = []
    for i in range(n):
        p, r = int(meta.positions[i]), int(meta.request_indices[i])
        req_rows = torch.where(meta.request_indices == r)[0]
        kv = dq_swa[req_rows[max(0, p - 127) : p + 1]]
        if record is not None:
            ids = record.logical_rows[i, : int(record.lengths[i])].long()
            kv = torch.cat((kv, dq_main[req_rows[ids]]))
        logits = q[i].float() @ kv.float().T * 512**-0.5
        probs = torch.cat((logits, sink[:, None]), 1).softmax(1)[:, :-1]
        expected.append(probs @ kv.float())
    expected = torch.stack(expected)
    cos = torch.nn.functional.cosine_similarity(out.float(), expected, dim=-1)
    assert cos.min().item() >= 0.99, cos.min().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batched_prefill_attention_matches_per_request_batches(monkeypatch):
    from tokenspeed_kernel.ops.attention import dsv41

    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    meta = _extend(backend, tables, [17, 3], [0, 0], [0, 0], _final([17, 3], [0, 0]))
    torch.manual_seed(13)
    n = meta.positions.numel()
    for owner in (2, 20):
        main = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
        backend.write_global(
            owner,
            main,
            torch.randn(n, 128, device="cuda", dtype=torch.bfloat16),
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            main_rope_cache=None,
        )
    iq = torch.randn(n, 2, 128, device="cuda", dtype=torch.bfloat16)
    iw = torch.rand(n, 2, device="cuda", dtype=torch.bfloat16)
    sink = torch.tensor([0.3, -0.7], device="cuda", dtype=torch.float32)
    # Layer 21 reads a reordered row subset of layer 20's selection.
    pick = torch.tensor([18, 16, 4], device="cuda")
    layers = ((0, None), (20, None), (21, pick))
    q = {
        i: torch.randn(n, 2, 512, device="cuda", dtype=torch.bfloat16)
        for i, _ in layers
    }
    swa = {
        i: torch.randn(n, 512, device="cuda", dtype=torch.bfloat16) for i, _ in layers
    }
    calls = []
    real = dsv41.selected_attention

    def counting(*args, **kwargs):
        calls.append(args[0].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(dsv41, "selected_attention", counting)

    def run(rows_budget):
        backend._prefill_kv_rows = rows_budget
        backend._prefill_layouts.clear()
        calls.clear()
        outs = []
        for layer, rows in layers:
            rows = slice(None) if rows is None else rows
            outs.append(
                backend.forward_v41(
                    q[layer][rows],
                    swa[layer][rows],
                    layer_id=layer,
                    positions=meta.positions[rows],
                    request_indices=meta.request_indices[rows],
                    forward_mode=ForwardMode.EXTEND,
                    index_q=iq if layer == 20 else None,
                    index_weights=iw if layer == 20 else None,
                    attn_sink=sink,
                    softmax_scale=512**-0.5,
                    index_process_group=None,
                    swa_rope_cache=None,
                    swa_norm_weight=None,
                    swa_norm_eps=0.0,
                    fused_decode_groups=None,
                    key_rows=None,
                )
            )
        return outs, list(calls)

    # Layer 0 (SWA only) needs 17 + 3 rows. Layer 20: request 0 needs 17
    # history + 17 SWA rows, request 1 needs 3 + 3. Layer 21's subset holds
    # request 1 (row 18: 2 history + 2 SWA) then request 0 (rows 16 and 4:
    # 17 history + 15 old + 2 step SWA). 34 rows split layers 20 and 21 per
    # request; 40 rows run every layer as one batch.
    separate, separate_calls = run(34)
    together, together_calls = run(40)
    assert separate_calls == [20, 17, 3, 1, 2]
    assert together_calls == [20, 20, 3]
    for got, want in zip(together, separate, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batched_prefill_reuses_owner_history_until_global_write():
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    meta = _extend(backend, tables, [17, 3], [0, 0], [0, 0], _final([17, 3], [0, 0]))
    torch.manual_seed(17)
    n = meta.positions.numel()

    def write(seed):
        torch.manual_seed(seed)
        main = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
        backend.write_global(
            20,
            main,
            torch.randn(n, 128, device="cuda", dtype=torch.bfloat16),
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            main_rope_cache=None,
        )

    iq = torch.randn(n, 2, 128, device="cuda", dtype=torch.bfloat16)
    iw = torch.rand(n, 2, device="cuda", dtype=torch.bfloat16)
    sink = torch.tensor([0.3, -0.7], device="cuda", dtype=torch.float32)
    q = {
        i: torch.randn(n, 2, 512, device="cuda", dtype=torch.bfloat16) for i in (20, 21)
    }
    swa = {
        i: torch.randn(n, 512, device="cuda", dtype=torch.bfloat16) for i in (20, 21)
    }

    def run(layer):
        return backend.forward_v41(
            q[layer],
            swa[layer],
            layer_id=layer,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=ForwardMode.EXTEND,
            index_q=iq if layer == 20 else None,
            index_weights=iw if layer == 20 else None,
            attn_sink=sink,
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=None,
            swa_norm_weight=None,
            swa_norm_eps=0.0,
            fused_decode_groups=None,
            key_rows=None,
        )

    write(1)
    run(20)
    reused = run(21)
    # Layer 21 reads layer 20's history from the workspace, not the cache:
    # clobbering the cache behind the backend's back leaves it unchanged,
    # while a forced gather sees the clobbered rows.
    saved = backend.cache_pool.global_kv(20).clone()
    backend.cache_pool.global_kv(20).zero_()
    torch.testing.assert_close(run(21), reused, rtol=0, atol=0)
    backend._prefill_kv_batch = None
    assert not torch.equal(run(21), reused)
    backend.cache_pool.global_kv(20).copy_(saved)
    backend._prefill_kv_batch = None
    torch.testing.assert_close(run(21), reused, rtol=0, atol=0)
    # A global write makes the held history stale: the next layer gathers
    # the new rows, matching a forced gather.
    write(2)
    rewritten = run(21)
    backend._prefill_kv_batch = None
    torch.testing.assert_close(run(21), rewritten, rtol=0, atol=0)
    assert not torch.equal(rewritten, reused)
    torch.cuda.synchronize()


def test_mixed_metadata_query_windows_and_capacity():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    backend.init_forward_metadata(
        2,
        1,
        torch.tensor([23, 17]),
        torch.tensor([5, 9]),
        ForwardMode.MIXED,
        block_tables=tables,
        extend_seq_lens=torch.tensor([3]),
        extend_seq_lens_cpu=torch.tensor([3]),
        extend_prefix_lens=torch.tensor([2]),
        extend_prefix_lens_cpu=torch.tensor([2]),
        extend_replay_lens_cpu=torch.tensor([0]),
        extend_prompt_lens_cpu=torch.tensor([5]),
        extend_with_prefix=True,
        query_shard=None,
    )
    assert backend.query_metadata(ForwardMode.MIXED).positions.tolist() == [2, 3, 4, 8]
    assert backend.query_metadata(ForwardMode.EXTEND).request_indices.tolist() == [
        0,
        0,
        0,
    ]
    assert backend.query_metadata(ForwardMode.DECODE).request_indices.tolist() == [1]
    assert backend.query_metadata(ForwardMode.DECODE).request_pool_indices.tolist() == [
        23,
        17,
    ]
    assert backend.write_locations(None, ForwardMode.DECODE).tolist() == [5 * 64 + 8]
    with pytest.raises(ValueError, match="capacity"):
        backend.refresh_decode_metadata(
            3,
            0,
            torch.empty(0),
            torch.empty(0),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            num_extends=0,
            for_graph_replay=False,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_ratio2_prefill_to_decode_including_empty_compressor_step():
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    torch.manual_seed(11)
    content = torch.randn(10, 512, device="cuda", dtype=torch.float32)
    scores = torch.randn_like(content)
    q = torch.randn(10, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(10, 512, device="cuda", dtype=torch.bfloat16)
    iq = torch.randn(10, 2, 128, device="cuda", dtype=torch.bfloat16)
    iw = torch.rand(10, 2, device="cuda", dtype=torch.bfloat16)
    sink = torch.zeros(2, device="cuda", dtype=torch.float32)

    def run(prefix, count, mode):
        if mode.is_decode():
            backend.refresh_decode_metadata(
                1,
                1,
                torch.tensor([0], device="cuda"),
                torch.tensor([prefix + 1], device="cuda"),
                forward_mode=mode,
                block_tables=tables,
                num_extends=0,
                for_graph_replay=False,
            )
            meta = backend.query_metadata(mode)
        else:
            meta = _extend(
                backend, tables, [count], [prefix], [0], _final([count], [prefix])
            )
        stop = prefix + count
        pooled, pos, req = backend.compress(
            2,
            content[prefix:stop],
            scores[prefix:stop],
            mode,
            norm_weight=None,
            norm_eps=0.0,
        )
        latent = torch.nn.functional.rms_norm(
            pooled.to(torch.bfloat16), (512,), weight=None, eps=1e-6
        )
        backend.write_global(
            2,
            latent,
            latent[:, :128].contiguous(),
            pos,
            req,
            mode,
            main_rope_cache=None,
        )
        return backend.forward_v41(
            q[prefix:stop],
            swa[prefix:stop],
            layer_id=2,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=mode,
            index_q=iq[prefix:stop],
            index_weights=iw[prefix:stop],
            attn_sink=sink,
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=None,
            swa_norm_weight=None,
            swa_norm_eps=0.0,
            fused_decode_groups=None,
            key_rows=None,
        )

    full = run(0, 10, ForwardMode.EXTEND)
    backend.cache_pool.arena.buffer.zero_()
    parts = [run(0, 3, ForwardMode.EXTEND), run(3, 4, ForwardMode.EXTEND)]
    parts.extend(run(p, 1, ForwardMode.DECODE) for p in (7, 8, 9))
    # Prefill and decode may run different attention kernels over the same
    # dequantized rows, so their reductions agree only to one BF16 ulp of the
    # row's largest entries, which near-zero entries see as an absolute error.
    torch.testing.assert_close(torch.cat(parts), full, rtol=2**-7, atol=2**-8)
    torch.cuda.synchronize()


def test_deferred_swa_norm_without_rope_cache_is_refused():
    # Only the fused RoPE writers apply a deferred SWA norm; without them the
    # norm would be silently dropped.
    backend = _backend("cpu", 2)
    meta = _extend(backend, _tables("cpu"), [4], [0], [0], _final([4], [0]))
    with pytest.raises(ValueError, match="requires the SWA RoPE cache"):
        backend.forward_v41(
            torch.randn(4, 2, 512, dtype=torch.bfloat16),
            torch.randn(4, 512, dtype=torch.bfloat16),
            layer_id=0,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=ForwardMode.EXTEND,
            index_q=None,
            index_weights=None,
            attn_sink=torch.zeros(2, dtype=torch.float32),
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=None,
            swa_norm_weight=torch.ones(512, dtype=torch.bfloat16),
            swa_norm_eps=1e-6,
            fused_decode_groups=None,
            key_rows=None,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_swa_prefill_cross_chunk_matches_full_and_null_is_untouched():
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    torch.manual_seed(8)
    q = torch.randn(140, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(140, 512, device="cuda", dtype=torch.bfloat16)
    sink = torch.zeros(2, device="cuda", dtype=torch.float32)
    meta = _extend(backend, tables, [140], [0], [0], _final([140], [0]))
    full = backend.forward_v41(
        q,
        swa,
        layer_id=0,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.EXTEND,
        index_q=None,
        index_weights=None,
        attn_sink=sink,
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=None,
        key_rows=None,
    )
    backend.cache_pool.arena.buffer.zero_()
    chunks = []
    for prefix, count in ((0, 3), (3, 64), (67, 73)):
        meta = _extend(
            backend, tables, [count], [prefix], [0], _final([count], [prefix])
        )
        chunks.append(
            backend.forward_v41(
                q[prefix : prefix + count],
                swa[prefix : prefix + count],
                layer_id=0,
                positions=meta.positions,
                request_indices=meta.request_indices,
                forward_mode=ForwardMode.EXTEND,
                index_q=None,
                index_weights=None,
                attn_sink=sink,
                softmax_scale=512**-0.5,
                index_process_group=None,
                swa_rope_cache=None,
                swa_norm_weight=None,
                swa_norm_eps=0.0,
                fused_decode_groups=None,
                key_rows=None,
            )
        )
    torch.testing.assert_close(torch.cat(chunks), full, rtol=0, atol=0)
    assert not bool(backend.cache_pool.swa(0)[0].any())
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("canonical", [False, True])
def test_gpu_mixed_swa_matches_separate_extend_and_decode(canonical):
    _check_mixed_swa_matches_separate(
        _backend("cuda", 2), _tables("cuda"), layer=0, rope=None, canonical=canonical
    )


def _check_mixed_swa_matches_separate(backend, tables, *, layer, rope, canonical):
    """Compare mixed attention and cache writes with separate extend and decode."""
    heads = backend.spec.num_attention_heads
    torch.manual_seed(9)
    sink = torch.zeros(heads, device="cuda", dtype=torch.float32)

    def attend(q, swa, meta, mode):
        return backend.forward_v41(
            q,
            swa,
            layer_id=layer,
            positions=(
                meta.positions.clone()
                if mode.is_mixed() and not canonical
                else meta.positions
            ),
            request_indices=(
                meta.request_indices.clone()
                if mode.is_mixed() and not canonical
                else meta.request_indices
            ),
            forward_mode=mode,
            index_q=None,
            index_weights=None,
            attn_sink=sink,
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=rope,
            swa_norm_weight=None,
            swa_norm_eps=0.0,
            fused_decode_groups=heads // 8 if rope is not None else None,
            key_rows=None,
        )

    # Request 0 has two prompt rows cached; request 1 a 129-row history.
    meta = _extend(backend, tables, [2, 129], [0, 0], [0, 0], [5, 200])
    attend(
        torch.randn(131, heads, 512, device="cuda", dtype=torch.bfloat16),
        torch.randn(131, 512, device="cuda", dtype=torch.bfloat16),
        meta,
        ForwardMode.EXTEND,
    )
    q = torch.randn(4, heads, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
    before = backend.cache_pool.arena.buffer.clone()
    backend.init_forward_metadata(
        2,
        1,
        torch.tensor([0, 1], device="cuda"),
        torch.tensor([5, 130], dtype=torch.int32, device="cuda"),
        ForwardMode.MIXED,
        block_tables=tables,
        extend_seq_lens=torch.tensor([3], dtype=torch.int32, device="cuda"),
        extend_seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([2], dtype=torch.int32, device="cuda"),
        extend_prefix_lens_cpu=torch.tensor([2], dtype=torch.int32),
        extend_replay_lens_cpu=torch.tensor([0], dtype=torch.int32),
        extend_prompt_lens_cpu=torch.tensor([5], dtype=torch.int32),
        extend_with_prefix=True,
        query_shard=None,
    )
    mixed = attend(q, swa, backend.query_metadata(ForwardMode.MIXED), ForwardMode.MIXED)
    mixed_cache = backend.cache_pool.arena.buffer.clone()

    backend.cache_pool.arena.buffer.copy_(before)
    meta = _extend(backend, tables, [3], [2], [0], [5])
    extend = attend(q[:3], swa[:3], meta, ForwardMode.EXTEND)
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([1], device="cuda"),
        torch.tensor([130], dtype=torch.int32, device="cuda"),
        forward_mode=ForwardMode.DECODE,
        block_tables={gid: table[1:2] for gid, table in tables.items()},
        for_graph_replay=False,
    )
    decode = attend(
        q[3:], swa[3:], backend.query_metadata(ForwardMode.DECODE), ForwardMode.DECODE
    )
    if rope is not None:
        torch.testing.assert_close(
            mixed[0].view(torch.uint8),
            torch.cat((extend[0].view(torch.uint8), decode[0].view(torch.uint8))),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            mixed[1], torch.cat((extend[1], decode[1])), rtol=0, atol=0
        )
    else:
        torch.testing.assert_close(mixed, torch.cat((extend, decode)), rtol=0, atol=0)
    torch.testing.assert_close(
        backend.cache_pool.arena.buffer, mixed_cache, rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_replayed_rows_attend_from_the_window_start_only():
    """Bounded replay truncates SWA at the replay start: a chunk re-feeding
    [64, 128) before 12 new rows attends exactly like a fresh 76-row prompt
    (RoPE is applied by the model, so only the window shape matters here),
    not like the same rows inside the full prompt."""
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    torch.manual_seed(9)
    q = torch.randn(140, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(140, 512, device="cuda", dtype=torch.bfloat16)
    sink = torch.zeros(2, device="cuda", dtype=torch.float32)

    def attend(meta, rows):
        return backend.forward_v41(
            q[rows],
            swa[rows],
            layer_id=0,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=ForwardMode.EXTEND,
            index_q=None,
            index_weights=None,
            attn_sink=sink,
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=None,
            swa_norm_weight=None,
            swa_norm_eps=0.0,
            fused_decode_groups=None,
            key_rows=None,
        )

    full = attend(_extend(backend, tables, [140], [0], [0], [140]), slice(0, 140))
    backend.cache_pool.arena.buffer.zero_()
    replayed = attend(_extend(backend, tables, [76], [64], [64], [140]), slice(64, 140))
    backend.cache_pool.arena.buffer.zero_()
    fresh = attend(_extend(backend, tables, [76], [0], [0], [76]), slice(64, 140))
    torch.testing.assert_close(replayed, fresh, rtol=0, atol=0)
    assert not torch.equal(replayed, full[64:])
    torch.cuda.synchronize()


def test_same_ratio_owners_share_prefill_addresses():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [3], [128], [0], _final([3], [128]))
    plan = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    layout = backend._prefill_layout(plan, 2, ForwardMode.EXTEND)
    other = backend._prefill_layout(plan, 8, ForwardMode.EXTEND)
    first, second = layout.batches[0], other.batches[0]
    assert first.swa_indices.data_ptr() == second.swa_indices.data_ptr()
    # One request has 65 global rows, 127 SWA prefix rows and three new rows.
    for batch in (first, second):
        swa_rows = torch.arange(batch.swa_offset, batch.kv_rows)
        assert swa_rows[batch.current_target].tolist() == [192, 193, 194]
    assert second.history_rows == 65
    assert (
        backend._prefill_layout(plan, 20, ForwardMode.EXTEND).batches[0].history_rows
        == 131
    )


_PREFILL_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="requires a GPU"
        ),
    ),
    pytest.param(
        "npu",
        marks=pytest.mark.skipif(
            not current_platform().is_ascend_950, reason="requires Ascend 950"
        ),
    ),
]


@pytest.mark.parametrize("device", _PREFILL_DEVICES)
def test_prefill_workspace_addresses_across_ratios_and_batch_splits(device):
    backend = _backend(device, 2)
    # Ratio 2 and SWA-only fit both requests; ratio 1 splits them.
    backend._prefill_kv_rows = 50
    counts, prefixes = [3, 4], [8, 16]
    meta = _extend(backend, _tables(device), counts, prefixes, [0, 0], [11, 20])
    plan = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    for owner, ratio, groups in (
        (-1, 0, ((0, 1),)),
        (2, 2, ((0, 1),)),
        (20, 1, ((0,), (1,))),
    ):
        layout = backend._prefill_layout(plan, owner, ForwardMode.EXTEND)
        assert len(layout.batches) == len(groups)
        for batch, requests in zip(layout.batches, groups, strict=True):
            swa_offset = (
                sum((counts[r] + prefixes[r]) // ratio for r in requests)
                if ratio
                else 0
            )
            assert batch.history_rows == swa_offset
            # Construct the expected workspace directly from the two requests.
            # A request's row value encodes its identity and absolute position.
            workspace = [-1] * swa_offset + [
                1000 * r + pos
                for r in requests
                for pos in range(prefixes[r] + counts[r])
            ]
            all_prefix = [1000 * r + pos for r in (0, 1) for pos in range(prefixes[r])]
            all_current = [
                1000 * r + p
                for r in (0, 1)
                for p in range(prefixes[r], prefixes[r] + counts[r])
            ]
            device_workspace = torch.full(
                (batch.kv_rows, 8), -1, dtype=torch.int32, device=device
            )
            for values, sources, targets in (
                (all_prefix, batch.prefix_source, batch.prefix_target),
                (all_current, batch.current_source, batch.current_target),
            ):
                rows = torch.tensor(values, dtype=torch.int32, device=device)
                batch.copy_swa_rows(
                    device_workspace, rows[:, None].repeat(1, 8), sources, targets
                )
            assert device_workspace.cpu().tolist() == [[v] * 8 for v in workspace]
            history_base, query = 0, 0
            for r in requests:
                for p in range(prefixes[r], prefixes[r] + counts[r]):
                    actual = [
                        workspace[batch.swa_offset + x] if x >= 0 else -1
                        for x in batch.swa_indices[query].tolist()
                    ]
                    assert actual == [-1] * (127 - p) + list(
                        range(1000 * r, 1000 * r + p + 1)
                    )
                    assert batch.history_base[query].item() == history_base
                    query += 1
                if ratio:
                    history_base += (counts[r] + prefixes[r]) // ratio


@pytest.mark.parametrize("device", _PREFILL_DEVICES)
def test_prefill_plan_reuses_addresses_and_refresh_rechecks_pages(device):
    backend = _backend(device, 2)
    tables = _tables(device)
    meta = _extend(backend, tables, [3], [128], [0], _final([3], [128]))
    first = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    assert (
        backend._swa_query_plan(
            meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
        )
        is first
    )
    assert first.requests[0].prefix_slots.numel() == 127
    old_slots = first.requests[0].prefix_slots.clone()
    tables[SWA][0, :2] = torch.tensor([3, 4], device=device)
    meta = _extend(backend, tables, [3], [128], [0], _final([3], [128]))
    second = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    assert second is not first
    assert not torch.equal(old_slots, second.requests[0].prefix_slots)
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([0], device=device),
        torch.tensor([131], device=device),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    assert not backend._swa_plans


@pytest.mark.parametrize("device", _PREFILL_DEVICES)
def test_prefill_plan_distinguishes_reordered_subset_and_checks_dependencies(device):
    backend = _backend(device, 2)
    tables = _tables(device)
    meta = _extend(backend, tables, [4], [128], [0], _final([4], [128]))
    full = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    pick = torch.tensor([3, 1], device=device)
    positions, requests = meta.positions[pick], meta.request_indices[pick]
    subset = backend._swa_query_plan(
        positions, requests, ForwardMode.EXTEND, query_shard=None
    )
    assert subset is not full
    assert (
        backend._swa_query_plan(
            positions, requests, ForwardMode.EXTEND, query_shard=None
        )
        is subset
    )
    request = subset.requests[0]
    # Tables initially map logical rows P to physical slots P+64.
    workspace_positions = torch.cat(
        (request.prefix_slots - 64, positions[request.rows])
    )
    wanted = positions[:, None] - torch.arange(127, -1, -1, device=device)
    actual = workspace_positions[request.swa_indices.long()]
    torch.testing.assert_close(actual, wanted)
    # A changed table must resolve to a new plan, not the cached one.
    backend._swa_plans.clear()
    tables[SWA][0, 0] = 1
    assert backend._swa_query_plan(
        positions, requests, ForwardMode.EXTEND, query_shard=None
    ).requests


@pytest.mark.parametrize("position", [0, 126, 127, 128, None])
def test_native_decode_receives_compact_window_and_real_lengths(monkeypatch, position):
    from tokenspeed_kernel.ops.attention import dsv41

    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    backend.refresh_decode_metadata(
        1,
        0 if position is None else 1,
        torch.tensor([0]),
        torch.tensor([0 if position is None else position + 1]),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    monkeypatch.setattr(dsv41, "cache_scatter", lambda *args: None)
    monkeypatch.setattr(dsv41, "new_attention_schedule", object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    captured = []

    def selected(*args, lse):
        assert lse is None
        captured.append(args)
        return torch.zeros_like(args[0])

    monkeypatch.setattr(dsv41, "selected_attention", selected)
    meta = backend.forward_decode_metadata
    backend.forward_v41(
        torch.zeros(1, 2, 512, dtype=torch.bfloat16),
        torch.zeros(1, 512, dtype=torch.bfloat16),
        layer_id=0,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.DECODE,
        index_q=None,
        index_weights=None,
        attn_sink=torch.zeros(2),
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=None,
        key_rows=None,
    )
    slots, lengths = captured[0][2:4]
    count = 0 if position is None else min(position + 1, 128)
    assert lengths.tolist() == [count]
    assert (slots[:, count:] == -1).all()
    if count:
        expected = torch.arange(position - count + 1, position + 1) + 64
        torch.testing.assert_close(slots[0, :count], expected.int())


def test_native_decode_schedule_shared_per_length_pair_within_a_forward(
    monkeypatch,
):
    from tokenspeed_kernel.ops.attention import dsv41

    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    produced = []
    monkeypatch.setattr(
        dsv41,
        "new_attention_schedule",
        lambda: produced.append(object()) or produced[-1],
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def refresh():
        backend.refresh_decode_metadata(
            1,
            1,
            torch.tensor([0]),
            torch.tensor([6]),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            for_graph_replay=False,
        )

    refresh()
    swa_lens = backend.forward_decode_metadata.swa_read_lens
    global_lens = torch.tensor([512])
    # Every layer that reads the same length tensors gets the same producer;
    # SWA-only layers (no global lengths) form their own group.
    shared = backend._decode_schedule(swa_lens, global_lens)
    assert backend._decode_schedule(swa_lens, global_lens) is shared
    swa_only = backend._decode_schedule(swa_lens, None)
    assert swa_only is not shared
    assert backend._decode_schedule(swa_lens, None) is swa_only
    assert backend._decode_schedule(swa_lens, torch.tensor([512])) is not shared
    assert len(produced) == 3
    # The next forward's refreshed lengths must not reuse an initialized producer.
    refresh()
    assert backend._decode_schedule(swa_lens, global_lens) is not shared
    assert len(produced) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("count", [0, 17, 385])
def test_gpu_compressor_pool_preserves_fp32_math_and_dynamic_graph_inputs(count):
    from tokenspeed_kernel.ops.attention import dsv41

    torch.manual_seed(112)
    fused = torch.randn(count, 1024, device="cuda")
    content, scores = fused.split(512, dim=-1)
    storage = torch.randn(8, 3, 2, 512, device="cuda")
    tail = storage[:, :2]
    previous = torch.arange(count, device="cuda") - 1
    previous[::3] = -1
    slots = torch.randint(2, 16, (count,), device="cuda")
    active = torch.rand(count, device="cuda") > 0.2
    previous[~active], slots[~active] = -1, -1

    def reference():
        if not count:
            return torch.empty_like(content)
        missing = previous < 0
        history = tail[slots.clamp_min(1) // 2, slots.clamp_min(1) % 2]
        old = content[previous.clamp_min(0)]
        gates = scores[previous.clamp_min(0)]
        old = torch.where(missing[:, None], history[:, 0], old)
        gates = torch.where(missing[:, None], history[:, 1], gates)
        weights = torch.stack((gates, scores), dim=1).softmax(1)
        return (weights[:, 0] * old + weights[:, 1] * content).masked_fill(
            ~active[:, None], 0
        )

    before = storage.clone()
    out = dsv41.compressor_pool(
        content,
        scores,
        previous,
        tail,
        slots,
        active,
        None,
        norm_weight=None,
        norm_eps=0.0,
    )
    torch.testing.assert_close(out, reference(), rtol=0, atol=0)
    torch.testing.assert_close(storage, before, rtol=0, atol=0)
    if count == 17:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dsv41.compressor_pool(
                content,
                scores,
                previous,
                tail,
                slots,
                active,
                out,
                norm_weight=None,
                norm_eps=0.0,
            )
        for _ in range(3):
            fused.mul_(0.7)
            previous.copy_(previous.roll(1))
            active.logical_not_()
            slots.fill_(3)
            graph.replay()
            torch.testing.assert_close(out, reference(), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compressor_plan_shared_owners_and_reused_tail_page(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tokenspeed_kernel.ops.attention import dsv41

    backend = _backend(device, 2)
    tables = _tables(device)
    # The first completed pair needs token2 before token4 reuses its tail slot.
    tables[TAIL][0, 2] = tables[TAIL][0, 1]
    calls = []
    prepare = dsv41.compressor_metadata

    def counted(*args):
        calls.append(args)
        return prepare(*args)

    monkeypatch.setattr(dsv41, "compressor_metadata", counted)
    meta = _extend(backend, tables, [4, 3], [3, 0], [0, 0], _final([4, 3], [3, 0]))
    assert len(calls) == 1
    assert meta.compressor.previous.tolist() == [-1, -1, 1, -1, -1, 4, -1]
    before = tuple(t.clone() for t in meta.compressor)
    torch.manual_seed(61)
    for owner in (2, 8, 14):
        content = torch.randn(7, 512, device=device)
        scores = torch.randn_like(content)
        tail = backend.cache_pool.compressor_tail(owner)
        tail.normal_()
        old_tail = tail.clone()
        expected = torch.zeros_like(content)
        # Independent pair lookup, including the cross-chunk tail read.
        coords = list(
            zip(meta.positions.tolist(), meta.request_indices.tolist(), strict=True)
        )
        for i, (position, request) in enumerate(coords):
            if position % 2 != 1:
                continue
            if (position - 1, request) in coords:
                prior = coords.index((position - 1, request))
                c, s = content[prior], scores[prior]
            else:
                page = tables[TAIL][request, (position - 1) // 2]
                c, s = old_tail[page, (position - 1) % 2]
            weights = torch.stack((s, scores[i])).softmax(0)
            expected[i] = weights[0] * c + weights[1] * content[i]
        got, positions, requests = backend.compress(
            owner, content, scores, ForwardMode.EXTEND, None, 0.0
        )
        torch.testing.assert_close(got, expected)
        assert positions is meta.compressor.pair_positions
        assert requests is meta.compressor.pair_requests
        for original, value in zip(before, meta.compressor, strict=True):
            torch.testing.assert_close(original, value, rtol=0, atol=0)
    assert len(calls) == 1
    # The canonical compressor entry point rejects a partial projection window.
    with pytest.raises(ValueError, match="content/scores"):
        backend.compress(2, content[:2], scores[:2], ForwardMode.EXTEND, None, 0.0)
    # Preparing a new forward must resolve the changed LCM assignment again.
    tables[TAIL][0, 1] = 0
    _extend(backend, tables, [4, 3], [3, 0], [0, 0], _final([4, 3], [3, 0]))
    assert len(calls) == 2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("verify_width", [1, 3, 5, 6])
@pytest.mark.parametrize("decode_prefix", [8, 9])
def test_mixed_compressor_plan_windows_match_combined_pooling(
    device, verify_width, decode_prefix
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    backend = _verify_backend(device, 2, verify_width)
    backend.init_forward_metadata(
        2,
        1,
        torch.tensor([23, 17], device=device),
        torch.tensor([5, decode_prefix + verify_width], device=device),
        ForwardMode.MIXED,
        block_tables=_tables(device),
        extend_seq_lens=torch.tensor([3], device=device),
        extend_seq_lens_cpu=torch.tensor([3]),
        extend_prefix_lens=torch.tensor([2], device=device),
        extend_prefix_lens_cpu=torch.tensor([2]),
        extend_replay_lens_cpu=torch.tensor([0]),
        extend_prompt_lens_cpu=torch.tensor([5]),
        extend_with_prefix=True,
        query_shard=None,
    )
    full = backend.query_metadata(ForwardMode.MIXED).compressor
    extend = backend.query_metadata(ForwardMode.EXTEND).compressor
    decode = backend.query_metadata(ForwardMode.DECODE).compressor
    expected_previous = [
        i - 1 if i > 0 and (decode_prefix + i) % 2 else -1 for i in range(verify_width)
    ]
    assert decode.previous.tolist() == expected_previous
    assert full.previous.tolist() == [-1, 0, -1] + [
        previous + 3 if previous >= 0 else -1 for previous in expected_previous
    ]
    for name, all_rows, leading, trailing in zip(
        full._fields, full, extend, decode, strict=True
    ):
        assert leading.data_ptr() == all_rows.data_ptr()
        if name != "previous":
            assert trailing.data_ptr() == all_rows[3:].data_ptr()
    before = tuple(tensor.clone() for tensor in full)
    torch.manual_seed(62)
    content = torch.randn(3 + verify_width, 512, device=device)
    # Isolate address rebasing from CPU softmax's batch-size-dependent rounding.
    # Equal scores give exact 0.5 weights while random content exposes wrong rows.
    scores = torch.zeros_like(content)
    backend.cache_pool.arena.buffer.zero_()
    expected = backend.compress(2, content, scores, ForwardMode.MIXED, None, 0.0)
    backend.cache_pool.arena.buffer.zero_()
    leading = backend.compress(
        2, content[:3], scores[:3], ForwardMode.EXTEND, None, 0.0
    )
    trailing = backend.compress(
        2, content[3:], scores[3:], ForwardMode.DECODE, None, 0.0
    )
    for got, left, right in zip(expected, leading, trailing, strict=True):
        torch.testing.assert_close(got, torch.cat((left, right)), rtol=0, atol=0)
    for original, value in zip(before, full, strict=True):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compressor_plan_ragged_windows_rebase_only_predecessors(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tokenspeed_kernel.ops.attention import dsv41

    positions = torch.tensor([2, 3, 4, 10, 11, 12, 7, 8, 9, 10], device=device)
    requests = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 2], device=device)
    table = torch.ones((3, 8), dtype=torch.int32, device=device)
    full = V41CompressorPlan.allocate(positions.numel(), torch.device(device))
    dsv41.compressor_metadata(positions, requests, table, 2, *full)
    before = tuple(tensor.clone() for tensor in full)
    for start, stop in ((0, 3), (3, 10), (6, 10), (4, 8), (6, 6), (0, 0)):
        window = full.window(start, stop)
        expected = V41CompressorPlan.allocate(stop - start, torch.device(device))
        dsv41.compressor_metadata(
            positions[start:stop], requests[start:stop], table, 2, *expected
        )
        for name, parent, got, want in zip(
            full._fields, full, window, expected, strict=True
        ):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            if start == 0 or name != "previous":
                assert got.data_ptr() == parent[start:stop].data_ptr()
    for original, value in zip(before, full, strict=True):
        torch.testing.assert_close(value, original, rtol=0, atol=0)


def test_open_prefill_chunk_has_no_decoder_or_logits_rows():
    backend = _verify_backend("cpu", 1, 1)
    _extend(backend, _tables("cpu"), [8], [0], [0], [64])
    view = backend.decoder_view()
    assert view.keep_rows.numel() == 0
    assert view.logits_rows.numel() == 0
    assert view.metadata.positions.numel() == 0
    assert view.prefill.positions.numel() == 0
    assert view.spans == ()


def _global_rope_table():
    angles = (
        torch.arange(512, device="cuda")[:, None].float()
        * torch.exp(-torch.arange(32, device="cuda").float() / 4)[None, :]
    )
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def _global_write_reference(
    main, index, positions, rope_cache, main_cache, index_cache, slots
):
    expected_main = main_cache.clone()
    expected_index = index_cache.clone()
    rotated = dsv41.rope_inplace(main.clone(), positions, rope_cache, None)
    dsv41.cache_scatter(rotated, expected_main, slots, "global")
    if isinstance(index, dsv41.IndexKeyInput):
        index = dsv41.index_key_norm_rope(
            index.values,
            index.norm_weight,
            positions,
            index.cos_sin_cache,
            index.norm_eps,
        )
    dsv41.cache_scatter(index, expected_index, slots, "index")
    return expected_main, expected_index


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires Blackwell global FP4 cache",
)
@pytest.mark.parametrize("owner,ratio,group", [(20, 1, R1), (2, 2, R2)])
@pytest.mark.parametrize("deferred", [False, True])
@torch.inference_mode()
def test_global_rope_write_preserves_replayed_shared_pages_and_null_page(
    owner, ratio, group, deferred
):
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    # Another request aliases the immutable first page. No global row below
    # the prefix-hit floor may overwrite it while the SWA history is replayed.
    tables[group][1, 0] = tables[group][0, 0]
    tables[group][0, 256 // (ratio * 64)] = 0
    meta = _extend(backend, tables, [130], [0], [128], [130])
    assert meta.global_write_floor.tolist() == [128]
    positions = torch.cat(
        (
            torch.arange(0, 130, ratio, device="cuda"),
            torch.tensor([-1, 256], device="cuda"),
        )
    )
    requests = torch.zeros_like(positions)
    requests[-2] = -1
    slots = backend.cache_slots(group, positions, requests, ForwardMode.EXTEND)
    expected_slots = slots.masked_fill(
        (positions >= 0) & (positions + ratio - 1 < 128), -1
    )
    assert slots[-2:].tolist() == [-1, -1]
    assert (expected_slots >= 0).sum().item() == (2 if ratio == 1 else 1)
    torch.manual_seed(101 + owner)
    main = torch.randn(positions.numel(), 512, device="cuda", dtype=torch.bfloat16)
    index = torch.randn(positions.numel(), 128, device="cuda", dtype=torch.bfloat16)
    main_before, index_before = main.clone(), index.clone()
    rope_cache = _global_rope_table()
    norm_weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    index_input = (
        dsv41.IndexKeyInput(index, norm_weight, rope_cache, 1e-6) if deferred else index
    )
    main_cache = backend.cache_pool.global_kv(owner)
    index_cache = backend.cache_pool.index_k(owner)
    main_cache.fill_(165)
    index_cache.fill_(165)
    shared_page = int(tables[group][1, 0])
    main_alias = main_cache[shared_page]
    index_alias = index_cache[shared_page]
    expected_main, expected_index = _global_write_reference(
        main,
        index_input,
        positions,
        rope_cache,
        main_cache,
        index_cache,
        expected_slots,
    )
    backend.write_global(
        owner,
        main,
        index_input,
        positions,
        requests,
        ForwardMode.EXTEND,
        main_rope_cache=rope_cache,
    )
    torch.testing.assert_close(main_cache, expected_main, rtol=0, atol=0)
    torch.testing.assert_close(index_cache, expected_index, rtol=0, atol=0)
    torch.testing.assert_close(main, main_before, rtol=0, atol=0)
    torch.testing.assert_close(index, index_before, rtol=0, atol=0)
    assert torch.all(main_alias == 165) and torch.all(index_alias == 165)
    assert torch.all(main_cache[0] == 165) and torch.all(index_cache[0] == 165)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="requires Blackwell global FP4 cache",
)
@pytest.mark.parametrize("owner,group", [(20, R1), (2, R2)])
@pytest.mark.parametrize("deferred", [False, True])
@torch.inference_mode()
def test_global_rope_write_graph_refreshes_positions_slots_and_padding(
    owner, group, deferred
):
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    rope_cache = _global_rope_table()
    main = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16)
    index = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    norm_weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    index_input = (
        dsv41.IndexKeyInput(index, norm_weight, rope_cache, 1e-6) if deferred else index
    )

    def refresh(lengths, live_tables):
        backend.refresh_decode_metadata(
            2,
            len(lengths),
            torch.arange(len(lengths), device="cuda"),
            torch.tensor(lengths, device="cuda", dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=live_tables,
            num_extends=0,
            for_graph_replay=True,
        )

    refresh([64, 128], tables)
    meta = backend.query_metadata(ForwardMode.DECODE)
    positions = meta.positions if owner == 20 else meta.compressor.pair_positions
    requests = meta.request_indices if owner == 20 else meta.compressor.pair_requests
    main_cache = backend.cache_pool.global_kv(owner)
    index_cache = backend.cache_pool.index_k(owner)

    def run():
        backend.write_global(
            owner,
            main,
            index_input,
            positions,
            requests,
            ForwardMode.DECODE,
            main_rope_cache=rope_cache,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    addresses = [positions.data_ptr(), requests.data_ptr(), main_cache.data_ptr()]
    for step, lengths in enumerate(([64, 128], [65], [130, 66], [], [192, 193])):
        main.normal_()
        index.normal_()
        norm_weight.normal_()
        main_before, index_before = main.clone(), index.clone()
        live_tables = {
            gid: table.flip(0) if step % 2 else table for gid, table in tables.items()
        }
        refresh(lengths, live_tables)
        slots = backend.cache_slots(group, positions, requests, ForwardMode.DECODE)
        main_cache.fill_(165)
        index_cache.fill_(165)
        expected_main, expected_index = _global_write_reference(
            main, index_input, positions, rope_cache, main_cache, index_cache, slots
        )
        graph.replay()
        torch.testing.assert_close(main_cache, expected_main, rtol=0, atol=0)
        torch.testing.assert_close(index_cache, expected_index, rtol=0, atol=0)
        torch.testing.assert_close(main, main_before, rtol=0, atol=0)
        torch.testing.assert_close(index, index_before, rtol=0, atol=0)
        assert [
            positions.data_ptr(),
            requests.data_ptr(),
            main_cache.data_ptr(),
        ] == addresses
        assert torch.all(main_cache[0] == 165) and torch.all(index_cache[0] == 165)


def _dspark_recipe(device):
    recipe = _recipe(device)
    recipe.server_args.speculative_algorithm = "DSPARK"
    recipe.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(dspark_num_stages=3)
    )
    return recipe


def _tables_with_packing(device, packing):
    widths = v41_table_widths(512, 0)
    tables = {
        gid: torch.zeros((2, width), dtype=torch.int32, device=device)
        for gid, width in widths.items()
    }
    # Disjoint parent assignments: SWA fits in parents 1..8, R2 starts at 9,
    # R1 at 10 and tails at 11. Groups are mutually exclusive tenants. Each
    # group numbers its own pages with page 0 reserved, so parent n begins at
    # packing * (n - 1) + 1. Derive the IDs from the pool's packing so DSpark
    # can put multiple SWA pages in one parent.
    used = {SWA: 4, R2: widths[R2], R1: widths[R1], TAIL: 100}
    for gid, parent in ((R2, 8), (R1, 9), (TAIL, 10)):
        first = packing[gid] * parent + 1
        assert (
            first + 2 * used[gid] <= packing[gid] * 16
        ), f"{gid} needs {2 * used[gid]} pages from parent {parent}"
    for req in range(2):
        tables[SWA][req, :4] = torch.arange(1 + req * 4, 5 + req * 4, device=device)
        for gid, parent in ((R2, 8), (R1, 9), (TAIL, 10)):
            start = packing[gid] * parent + 1 + req * used[gid]
            tables[gid][req, : used[gid]] = torch.arange(
                start, start + used[gid], device=device
            )
    return tables


@pytest.mark.parametrize(
    "bound, kinds",
    [
        (512, ("all", "all", "all")),
        (513, ("all", "full", "full")),
        (1024, ("all", "full", "full")),
        (1026, ("full", "full", "full")),
        (16384, ("full", "full", "full")),
        (16385, ("full", "full", "candidates")),
        (None, ("full", "full", "candidates")),
    ],
)
def test_index_selection_follows_model_coverage(bound, kinds):
    config = _config("cpu")
    spec = replace(
        config.component(DeepseekV41Config), index_topk=512, candidate_topk=2048
    )
    backend = DeepseekV41AttentionBackend(config, spec)
    assert (
        tuple(backend._index_selection_kind(layer, bound) for layer in (2, 20, 24))
        == kinds
    )


@pytest.mark.parametrize("length", [0, 1, 4, 5, 16, 17])
def test_prefill_selection_skips_only_redundant_work(length):
    backend = _backend("cpu", 2)
    meta = _extend(
        backend, _tables("cpu"), [max(length, 1)], [0], [0], [max(length, 1)]
    )
    if length == 0:
        meta.positions.fill_(-1)
    q = torch.zeros(max(length, 1), 2, 128, dtype=torch.bfloat16)
    weights = torch.ones(max(length, 1), 2, dtype=torch.bfloat16)

    def scored(
        q,
        weights,
        cache,
        table,
        visible,
        candidates,
        topk,
        candidate_topk,
        block_size,
        query_chunk,
        score_chunk,
        group,
        out,
        solution,
        index_metadata,
    ):
        for ids, counts, stride in ((out[0], out[1], 1), (out[2], out[3], 8)):
            values = torch.arange(ids.shape[1]).expand_as(ids)
            ids.copy_(values.masked_fill(values * stride >= visible[:, None], -1))
            counts.copy_((ids >= 0).sum(dim=1))
        return out

    with patch.object(dsv41, "index_topk", side_effect=scored) as topk:
        for layer in (20, 24):
            needs_scores = backend.indexer_needs_scores(
                layer, meta.positions, meta.request_indices, ForwardMode.EXTEND
            )
            assert needs_scores == (length > 4)
            backend.select_global(
                layer,
                q if needs_scores else None,
                weights if needs_scores else None,
                meta.positions,
                meta.request_indices,
                ForwardMode.EXTEND,
                None,
                query_shard=None,
            )
        if length <= 4:
            topk.assert_not_called()
        else:
            assert topk.call_count == 2
            assert topk.call_args_list[0].args[5] is None
            assert (topk.call_args_list[1].args[5] is None) == (length <= 16)
    record = backend.sparse_topk.prefill
    assert record.candidates.lengths[-1].item() == min((length + 7) // 8, 2)
    assert record.lengths[-1].item() == min(length, 4)
    slots, lengths = backend.select_global(
        25,
        None,
        None,
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        None,
        query_shard=None,
    )
    assert slots is record.physical_slots and lengths is record.lengths


def test_canonical_prefill_batches_full_requests_into_one_index_topk(monkeypatch):
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: True)
    backend = _backend("cpu", 4)
    meta = _extend(backend, _tables("cpu"), [8, 8], [16, 16], [0, 0], [24, 24])
    q = torch.zeros(16, 2, 128, dtype=torch.bfloat16)
    weights = torch.ones(16, 2, dtype=torch.bfloat16)

    def scored(
        q,
        weights,
        cache,
        table,
        visible,
        candidates,
        topk,
        candidate_topk,
        block_size,
        query_chunk,
        score_chunk,
        group,
        out,
        solution,
        index_metadata,
    ):
        for ids, counts, stride in ((out[0], out[1], 1), (out[2], out[3], 8)):
            values = torch.arange(ids.shape[1]).expand_as(ids)
            ids.copy_(values.masked_fill(values * stride >= visible[:, None], -1))
            counts.copy_((ids >= 0).sum(dim=1))
        return out

    with patch.object(dsv41, "index_topk", side_effect=scored) as topk:
        backend.select_global(
            2,
            q,
            weights,
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            None,
            query_shard=None,
        )
    assert topk.call_count == 1
    args, kwargs = topk.call_args
    assert args[0].shape[0] == 16
    query_chunk = kwargs.get("query_chunk_size", args[9] if len(args) > 9 else None)
    assert query_chunk == 16


def test_full_prefill_packs_one_history_for_multiple_logits_tiles(monkeypatch):
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: True)
    backend = _backend("cpu", 1)
    span = V41PrefillSpan(0, 0, 2_000_000, 12_000, 0)
    width = backend._index_columns(span, 2)
    monkeypatch.setattr(dsv41_metadata, "INDEX_LOGIT_BYTES", 5000 * width * 2)
    windows = [(0, 12_000, span)]
    assert backend._split_index_windows(windows, 2) == [
        (0, 5000, span),
        (5000, 10_000, span),
        (10_000, 12_000, span),
    ]
    assert backend._merge_index_windows(windows, 2, False) == [
        (0, 12_000, ((span, 12_000),))
    ]


def test_full_prefill_tiles_one_history_without_changing_a_mixed_tail(monkeypatch):
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: True)
    backend = _backend("cpu", 2)
    # Four queries fit at the rounded width of 64. The last two queries
    # share the final window with the next request.
    monkeypatch.setattr(dsv41_metadata, "INDEX_LOGIT_BYTES", 4 * 64 * 2)
    first = V41PrefillSpan(0, 0, 32, 10, 0)
    second = V41PrefillSpan(1, 10, 32, 2, 0)
    windows = [(0, 10, first), (10, 12, second)]
    assert backend._merge_index_windows(windows, 2, False) == [
        (0, 8, ((first, 8),)),
        (8, 12, ((first, 2), (second, 2))),
    ]
    assert backend._merge_index_windows(windows, 2, True) == [
        (0, 12, ((first, 10), (second, 2)))
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_full_prefill_merged_window_respects_logits_budget(monkeypatch):
    if not dsv41.prefill_indexer_batching_supported(68):
        pytest.skip("requires native indexer dependencies")
    backend = _backend("cuda", 2)
    monkeypatch.setattr(dsv41_metadata, "INDEX_LOGIT_BYTES", 4 * 64 * 2)
    # Exercise the actual query chunk passed to the scorer, which rejects
    # an over-budget tile. Give layer 2 valid packed index keys on both pages.
    meta = _extend(backend, _tables("cuda"), [10, 2], [32, 32], [0, 0], [42, 34])
    cache = backend.cache_pool.index_k(2)
    cache.zero_()
    q = torch.ones((12, 32, 128), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones_like(q[..., 0])
    slots, lengths = backend.select_global(
        2,
        q,
        weights,
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        None,
        query_shard=None,
    )
    assert (lengths == backend.spec.index_topk).all()
    assert (slots >= 0).all()


def test_split_index_windows_uses_page_table_columns(monkeypatch):
    backend = _backend("cpu", 1)
    # 1,000 history rows score against a 1,024-column page table: 300 rows
    # fit this budget, while the unrounded history would admit 307.
    monkeypatch.setattr(dsv41_metadata, "INDEX_LOGIT_BYTES", 300 * 1024 * 2)
    span = V41PrefillSpan(0, 0, 0, 1000, 0)
    empty = V41PrefillSpan(1, 1000, 0, 0, 0)
    windows = [(0, 1000, span), (1000, 1000, empty), (1000, 1003, None)]
    assert backend._split_index_windows(windows, 1) == [
        (0, 300, span),
        (300, 600, span),
        (600, 900, span),
        (900, 1000, span),
        (1000, 1000, empty),
        (1000, 1003, None),
    ]


def _index_scratch_recipe(*, role="null", **changes):
    recipe = _recipe("cpu", role=role)
    spec = recipe.attn_config.component(DeepseekV41Config)
    recipe.attn_config = replace(
        recipe.attn_config, components=(replace(spec, **changes),)
    )
    return recipe


def test_index_scratch_charges_only_the_scorers_a_role_runs(monkeypatch):
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: True)
    # 65,536 prefill rows over 512 columns: dense BF16 logits outgrow the
    # portable TopK scratch, and only a role that prefills charges them with
    # one packed history per request.
    workspace = {}
    for role in ("null", "prefill", "decode"):
        recipe = _index_scratch_recipe(role=role, max_query_tokens=65536)
        workspace[role] = recipe.workspace_bytes()
    dense = 65536 * 512 * 2
    portable = 256 * 24 * (512 + 64) * 12
    packed_histories = 2 * 512 * 68
    prefill_kv = 4 * (512 + 128 + 65536) * 512 * 2
    assert workspace["prefill"] == workspace["null"]
    assert workspace["null"] - workspace["decode"] == (
        dense - portable + packed_histories + prefill_kv
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_ascend_reindex_budget_covers_batched_decode_candidate_keys():
    def workspace(role, candidate_blocks):
        recipe = _recipe("npu", role=role)
        spec = recipe.attn_config.component(DeepseekV41Config)
        recipe.attn_config = replace(
            recipe.attn_config,
            max_bs=256,
            max_resident_requests=256,
            components=(
                replace(spec, candidate_topk=candidate_blocks, max_query_tokens=256),
            ),
        )
        return recipe.workspace_bytes()

    # At this short context the dense scorer is small. 256 independent
    # queries still fill one sparse tile at the checkpoint's candidate width.
    packed_keys = 256 * 2048 * 8 * 68
    assert workspace("decode", 2048) >= workspace("decode", 0) + packed_keys
    assert workspace("prefill", 2048) == workspace("prefill", 0)


def test_cdna4_index_scratch_reserves_one_tiled_logits_tile(monkeypatch):
    # CDNA4 Gluon scores 65,536 prefill rows over 512 columns in FP32 tiles of
    # TOKENSPEED_PREFILL_INDEX_LOGITS_MB, with 8-row block maxima beside them.
    recipe = _index_scratch_recipe(role="prefill", max_query_tokens=65536)

    def workspace(budget_mb):
        monkeypatch.setattr(dsv41_metadata, "TILED_INDEX_LOGIT_BYTES", budget_mb << 20)
        return recipe.workspace_bytes()

    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: False)
    monkeypatch.setattr(dsv41, "tiled_index_logits_supported", lambda _: True)
    # A 64-MiB tile already outgrows every other scorer's scratch here; the
    # whole 128-MiB call fits the larger budget.
    assert workspace(128) - workspace(64) == (64 << 20) * 9 // 8
    assert workspace(1024) == workspace(128)
    # Other platforms never run the tiled scorer and reserve nothing for it.
    monkeypatch.setattr(dsv41, "tiled_index_logits_supported", lambda _: False)
    assert workspace(128) == workspace(64)


def test_index_scratch_charges_candidate_scoring_only_with_reindex_layers():
    # 2**20 candidate blocks make candidate-only scoring outgrow the portable
    # scratch; a model whose index sources are its KV owners has no Reindex.
    reindex = _index_scratch_recipe(candidate_topk=1 << 20)
    owners = reindex.attn_config.component(DeepseekV41Config).kv_owners
    no_reindex = _index_scratch_recipe(candidate_topk=1 << 20, index_sources=owners)
    sparse = 514 * (1 << 20) * (8 * 2 + 2 * 4)
    portable = 256 * 24 * (512 + 64) * 12
    assert reindex.workspace_bytes() - no_reindex.workspace_bytes() == (
        sparse - portable
    )


def test_free_query_window_does_not_inherit_canonical_prefill_length():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [1], [0], [0], [1])
    assert not backend.indexer_needs_scores(
        20, meta.positions, meta.request_indices, ForwardMode.EXTEND
    )
    assert backend.indexer_needs_scores(
        20, torch.tensor([100]), torch.tensor([0]), ForwardMode.EXTEND
    )
    assert (
        backend._index_history_bound(
            torch.tensor([100]), torch.tensor([0]), ForwardMode.EXTEND
        )
        == tables[R1].shape[1] * 64
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "verify_width,dspark,deferred",
    [(1, False, True), (5, True, True), (5, False, False)],
)
def test_one_index_graph_crosses_coverage_limits_with_padding(
    verify_width, dspark, deferred, monkeypatch
):
    backend = _verify_backend("cuda", 2, verify_width)
    if dspark:
        backend.set_cache_pool(_pool(_dspark_recipe("cuda"), "cuda"))
        backend.init_cuda_graph_state(
            2, max_tokens_per_req=verify_width, overlap_schedule_depth=1
        )
    backend.spec = replace(backend.spec, index_topk=64, candidate_topk=16)
    packing = {
        group.group_id: group.cache_blocks_per_lcm_block
        for group in backend.cache_pool.arena.plan.groups
    }
    tables = _tables_with_packing("cuda", packing)
    sparse_scores = None
    if current_platform().is_blackwell:
        from tokenspeed_kernel.ops.attention.dsv41 import deep_gemm

        sparse_scores = Mock(wraps=deep_gemm._sparse_candidate_logits)
        monkeypatch.setattr(deep_gemm, "_sparse_candidate_logits", sparse_scores)
    cache = backend.cache_pool.index_k(20)
    logical = torch.arange(256, device="cuda")
    slots = tables[R1][0, logical // 64].long() * 64 + logical % 64
    torch.manual_seed(304)
    dsv41.cache_scatter(
        torch.randn(256, 128, device="cuda", dtype=torch.bfloat16),
        cache,
        slots,
        backend.index_format,
    )
    index_heads = 32 if current_platform().is_blackwell else 2
    q = torch.randn(
        2 * verify_width, index_heads, 128, device="cuda", dtype=torch.bfloat16
    )
    weights = torch.rand(
        2 * verify_width, index_heads, device="cuda", dtype=torch.bfloat16
    )
    req = torch.zeros(2, dtype=torch.int64, device="cuda")
    seq = torch.zeros(2, dtype=torch.int32, device="cuda")
    rope_cache = _global_rope_table()

    def refresh(length, use_graph):
        seq.fill_(length)
        incoming = dict(tables)
        incoming[R1] = tables[R1][:1, : max(1, (length + 63) // 64)]
        backend.refresh_decode_metadata(
            2,
            int(length > 0),
            req,
            seq,
            forward_mode=ForwardMode.DECODE,
            block_tables=incoming,
            for_graph_replay=use_graph,
        )

    def run():
        backend.begin_indexer_stage()
        meta = backend.query_metadata(ForwardMode.DECODE)
        query = (
            dsv41.IndexQueryInput(q, meta.positions, rope_cache, 0.023456789)
            if deferred
            else q
        )
        for layer in (20, 24, 28):
            assert backend.indexer_needs_scores(
                layer, meta.positions, meta.request_indices, ForwardMode.DECODE
            )
            backend.select_global(
                layer,
                query,
                weights,
                meta.positions,
                meta.request_indices,
                ForwardMode.DECODE,
                None,
                query_shard=None,
            )
        record = backend.sparse_topk.decode
        return (
            record.logical_rows,
            record.lengths,
            record.candidates.block_ids,
            record.candidates.lengths,
        )

    refresh(0, True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
    torch.cuda.current_stream().wait_stream(stream)
    for length in (1, 64, 65, 128, 129, 191, 0, 1):
        refresh(length, True)
        graph.replay()
        captured = tuple(t.clone() for t in outputs)
        refresh(length, False)
        for actual, wanted in zip(captured, run(), strict=True):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
        end = max(length, verify_width)
        live_lengths = (
            [min(i, 64) for i in range(end - verify_width + 1, end + 1)]
            if length
            else [0] * verify_width
        )
        assert captured[1].tolist() == live_lengths + [0] * verify_width
        padding = verify_width if length else 0
        for ids, counts in ((captured[0], captured[1]), (captured[2], captured[3])):
            assert (ids[padding:] == -1).all() and (counts[padding:] == 0).all()
    if sparse_scores is not None:
        assert sparse_scores.call_count > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_index_query_preparation_follows_layer_and_scorer():
    from tokenspeed_kernel.selection import kernel_override

    if (
        not dsv41.prefill_indexer_batching_supported(68)
        or current_platform().arch_version.minor > 3
    ):
        pytest.skip("requires the native Blackwell indexer")
    backend = _backend("cuda", 1)
    q = torch.ones((1, 32, 128), dtype=torch.bfloat16, device="cuda")
    weights = torch.ones_like(q[..., 0])
    query = dsv41.IndexQueryInput(
        q, torch.ones(1, dtype=torch.int64, device="cuda"), _global_rope_table(), 0.25
    )
    for layer, dtype in ((20, torch.float32), (24, torch.bfloat16)):
        packed, scaled = backend.prepare_index_query(layer, query, weights)
        assert isinstance(packed, dsv41.PreparedIndexQuery)
        torch.testing.assert_close(scaled, (weights * query.weight_scale).to(dtype))
    expected = dsv41.index_query_rope_weights(
        q.clone(), weights, query.positions, query.cos_sin_cache, query.weight_scale
    )
    with kernel_override("attention", "dsv41_index_topk", "triton"):
        actual = backend.prepare_index_query(24, query, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_blackwell
    or current_platform().arch_version.minor > 3,
    reason="requires the SM100-SM103 native paged indexer",
)
def test_reordered_decode_index_topk_across_kv_split():
    from tokenspeed_kernel.thirdparty.deep_select import is_deep_select_available

    pytest.importorskip("deep_gemm")
    if not is_deep_select_available():
        pytest.skip("requires DeepSelect")
    config = replace(_config("cuda"), context_len=4160, speculative_num_draft_tokens=2)
    spec = replace(config.component(DeepseekV41Config), index_topk=1)
    backend = DeepseekV41AttentionBackend(config, spec)
    backend.set_cache_pool(_pool(_recipe("cuda"), "cuda"))
    backend.init_cuda_graph_state(1, max_tokens_per_req=2, overlap_schedule_depth=1)

    tables = _tables("cuda")
    tables[R1] = torch.arange(1, 66, device="cuda", dtype=torch.int32)[None, :]
    backend.refresh_decode_metadata(
        1,
        1,
        torch.tensor([0], device="cuda"),
        torch.tensor([4097], device="cuda"),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )

    # The shorter query must select row 0. Only the longer query can see
    # row 4096, the unique maximum in the next 256-token KV split.
    keys = torch.zeros(4097, 128, device="cuda", dtype=torch.bfloat16)
    keys[0].fill_(1)
    keys[4096].fill_(2)
    slots = torch.arange(64, 64 + 4097, device="cuda", dtype=torch.int32)
    dsv41.cache_scatter(
        keys, backend.cache_pool.index_k(20), slots, backend.index_format
    )
    queries = torch.ones(2, 32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.ones(2, 32, device="cuda", dtype=torch.float32)
    meta = backend.query_metadata(ForwardMode.DECODE)
    for positions, requests, expected in (
        (meta.positions, meta.request_indices, [[0], [4096]]),
        (meta.positions.flip(0), meta.request_indices.flip(0), [[4096], [0]]),
    ):
        backend.select_global(
            20,
            queries,
            weights,
            positions,
            requests,
            ForwardMode.DECODE,
            None,
            query_shard=None,
        )
        assert backend.sparse_topk.decode.logical_rows.tolist() == expected


def test_decode_index_call_resolves_its_slots():
    """Each decode source's one index_topk call also resolves its rows'
    physical slots, which select_global returns instead of running
    global_read_slots; they equal global_read_slots of the selected rows."""
    backend = _backend("cpu", 2)
    backend.refresh_decode_metadata(
        2,
        2,
        torch.tensor([0, 1]),
        torch.tensor([300, 77]),
        forward_mode=ForwardMode.DECODE,
        block_tables=_tables("cpu"),
        num_extends=0,
        for_graph_replay=True,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    q = torch.zeros(2, 2, 128, dtype=torch.bfloat16)
    weights = torch.ones(2, 2, dtype=torch.bfloat16)

    def scored(*args, **kwargs):
        visible, out = args[4], args[12]
        # Rows spaced 70 apart, back from the newest, span several pages. The
        # first future row tests the slots' causality bound.
        for ids, counts, stride in ((out[0], out[1], 70), (out[2], out[3], 3)):
            values = (visible[:, None] - 1) // (8 if stride == 3 else 1)
            values = values - torch.arange(ids.shape[1]) * stride
            ids.copy_(values.masked_fill(values < 0, -1))
            counts.copy_((ids >= 0).sum(dim=1))
        out[0][:, -1] = visible
        request = kwargs.get("slots")
        if request is not None:
            # The index_topk contract: global_slots of the selected rows.
            request.out.copy_(
                dsv41.global_slots(
                    out[0],
                    request.positions,
                    request.requests,
                    request.table,
                    request.ratio,
                    request.pages,
                )
            )
        return out

    layers = (2, 3, 20, 24, 25)
    results = []
    with patch.object(dsv41, "index_topk", side_effect=scored) as topk:
        for layer in layers:
            source = layer in (2, 20, 24)
            slots, lengths = backend.select_global(
                layer,
                q if source else None,
                weights if source else None,
                meta.positions,
                meta.request_indices,
                ForwardMode.DECODE,
                None,
                query_shard=None,
            )
            record = backend.sparse_topk.decode
            results.append((slots, lengths, record.logical_rows, record.owner))
    calls = topk.call_args_list
    assert len(calls) == 3
    # Sources return the slots their index call wrote; Reuse layers share them.
    for (slots, _, _, _), call in zip((results[0], results[2], results[3]), calls):
        assert slots is call.kwargs["slots"].out
    assert results[1][0] is results[0][0] and results[4][0] is results[3][0]
    for slots, _, rows, owner in results:
        expected = backend.global_read_slots(
            owner, rows, meta.positions, meta.request_indices, ForwardMode.DECODE
        )
        torch.testing.assert_close(slots, expected, rtol=0, atol=0)
    slots, _, rows, _ = results[0]
    resolved = slots >= 0
    assert resolved[:, :-1].equal(rows[:, :-1] >= 0) and resolved.sum() > 2
    assert not resolved[:, -1].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_decode_graph_slots_match_global_read_slots():
    """A captured decode graph, whose index calls resolve their slots, replays
    the slots, rows, lengths and candidates of an eager selection that
    resolves slots with global_read_slots after selecting.

    Blackwell runs the native fused kernel (32 index heads); other GPUs keep
    their selection and resolve the requested slots after it.
    """
    verify_width = 3
    backend = _verify_backend("cuda", 2, verify_width)
    packing = {
        group.group_id: group.cache_blocks_per_lcm_block
        for group in backend.cache_pool.arena.plan.groups
    }
    tables = _tables_with_packing("cuda", packing)
    backend.cache_pool.arena.buffer.zero_()
    torch.manual_seed(1110)
    for owner, group in ((2, R2), (8, R2), (20, R1)):
        logical = torch.arange(tables[group].shape[1] * 64, device="cuda")
        for request in range(2):
            slots = tables[group][request, logical // 64].long() * 64 + logical % 64
            dsv41.cache_scatter(
                torch.randn(logical.numel(), 128, device="cuda", dtype=torch.bfloat16),
                backend.cache_pool.index_k(owner),
                slots,
                backend.index_format,
            )
    heads = 32 if current_platform().is_blackwell else 2
    q = torch.randn(2 * verify_width, heads, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(2 * verify_width, heads, device="cuda", dtype=torch.bfloat16)
    requests = torch.arange(2, device="cuda")
    seq_lens = torch.zeros(2, dtype=torch.int32, device="cuda")

    def refresh(lengths, use_graph):
        seq_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
        backend.refresh_decode_metadata(
            2,
            sum(length > 0 for length in lengths),
            requests,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            for_graph_replay=use_graph,
        )

    def run():
        backend.begin_indexer_stage()
        meta = backend.query_metadata(ForwardMode.DECODE)
        outputs = []
        for layer in (2, 3, 8, 20, 24, 28):
            source = layer != 3
            outputs.extend(
                backend.select_global(
                    layer,
                    q if source else None,
                    weights if source else None,
                    meta.positions,
                    meta.request_indices,
                    ForwardMode.DECODE,
                    None,
                    query_shard=None,
                )
            )
        record = backend.sparse_topk.decode
        candidates = record.candidates
        return outputs + [record.logical_rows, candidates.block_ids, candidates.lengths]

    refresh([300, 120], True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
    torch.cuda.current_stream().wait_stream(stream)
    for lengths in ([300, 120], [1, 65], [509, 0], [129, 257]):
        refresh(lengths, True)
        graph.replay()
        fused = [tensor.clone() for tensor in captured]
        refresh(lengths, False)
        # Without a slot request the backend selects first and resolves the
        # rows with global_read_slots, the path the request replaces.
        with patch.object(dsv41, "SelectionSlots", return_value=None):
            unfused = run()
        for got, want in zip(fused, unfused, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_index_geometry_reuse_and_forward_lifetime():
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    positions = torch.tensor([127, 255])
    requests = torch.tensor([0, 1])

    def prepare(pos, req, group, ratio):
        table = tables[group]
        return backend._selection_geometry(
            pos, req, table, table, ratio, 0, 2, None, ForwardMode.DECODE
        )

    previous = prepare(positions, requests, R2, 2)
    backend.begin_indexer_forward()
    first = prepare(positions, requests, R2, 2)
    assert first is not previous
    assert prepare(positions.clone(), requests, R2, 2) is not first
    assert prepare(positions, requests.flip(0), R2, 2) is not first
    assert prepare(positions, requests, R1, 1) is not first
    for _ in range(3):
        backend.begin_indexer_stage()
        assert prepare(positions, requests, R2, 2) is first
    # Refresh invalidates scratch even inside a full-forward scope.
    backend.refresh_decode_metadata(
        2,
        2,
        requests,
        (positions + 1).to(torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    assert not backend._index_geometry
    prepare(positions, requests, R2, 2)
    backend.end_indexer_forward()
    assert not backend._index_geometry
    assert not backend._in_model_forward
    for _ in range(2):
        previous = prepare(positions, requests, R2, 2)
        positions.sub_(32)
        backend.begin_indexer_stage()
        refreshed = prepare(positions, requests, R2, 2)
        assert refreshed is not previous
        torch.testing.assert_close(refreshed.lengths, previous.lengths - 16)


def _score_own_history(
    q,
    weights,
    cache,
    table,
    visible,
    candidates,
    topk,
    candidate_topk,
    block_size,
    query_chunk,
    score_chunk,
    group,
    out,
    solution,
    index_metadata,
):
    """index_topk stand-in: as in dense scoring, a row reads only [0, visible)
    of its own table row and scores it against its own query."""
    columns = torch.arange(table.shape[1] * 64)
    slots = table.long().repeat_interleave(64, dim=1) * 64 + columns % 64
    scores = torch.sin(slots * 0.7 + q.float().sum(dim=(1, 2))[:, None])
    scores = scores.masked_fill((columns >= visible[:, None]) | (slots < 0), -torch.inf)
    for ids, counts, k, width in (
        (out[0], out[1], topk, 1),
        (out[2], out[3], candidate_topk, 8),
    ):
        best = scores.view(len(scores), -1, width).amax(dim=2).topk(k, dim=1)
        picked = best.indices.masked_fill(best.values == -torch.inf, 1 << 30)
        picked = picked.sort(dim=1).values
        ids.copy_(picked.masked_fill(picked == 1 << 30, -1))
        counts.copy_((ids >= 0).sum(dim=1))
    return out


def test_early_decode_index_geometry_is_what_the_layers_build(monkeypatch):
    """The decode prebuilds build the selection
    geometry the index sources would build inside select_global, and prepare
    index_topk with exactly the inputs those layers then score: selections
    match bit for bit, and no layer builds a selection table itself."""
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    seen, prepared = [], []

    def scored(*args, slots=None):
        q, _, cache, table, visible, candidates, topk = args[:7]
        seen.append((cache, table, visible, candidates, args[7], args[9], args[14]))
        if candidates is None:
            out = _score_own_history(*args)
        else:
            # Reindex: the first rows of each query's visible candidate blocks.
            out = args[12]
            rows = candidates.clamp_min(0).long()[:, :, None] * 8 + torch.arange(8)
            rows = rows.flatten(1)
            hidden = (candidates < 0).repeat_interleave(8, dim=1)
            rows = rows.masked_fill(hidden | (rows >= visible[:, None]), 1 << 30)
            picked = rows.sort(dim=1).values[:, :topk]
            out[0].copy_(picked.masked_fill(picked == 1 << 30, -1))
            out[1].copy_((out[0] >= 0).sum(dim=1))
        if slots is not None:
            # Decode asks for the index_topk contract's slots: global_slots of
            # the selected rows.
            slots.out.copy_(
                dsv41.global_slots(
                    out[0],
                    slots.positions,
                    slots.requests,
                    slots.table,
                    slots.ratio,
                    slots.pages,
                )
            )
        return out

    def prepare(*args):
        prepared.append(args)
        return True

    monkeypatch.setattr(dsv41, "index_topk", scored)
    monkeypatch.setattr(dsv41, "prepare_index_topk", prepare)
    selection_table = Mock(wraps=dsv41.selection_table)
    monkeypatch.setattr(dsv41, "selection_table", selection_table)
    torch.manual_seed(12)
    q = torch.randn(2, 32, 128, dtype=torch.bfloat16)
    weights = torch.rand(2, 32, dtype=torch.bfloat16)
    sources = (2, 8, 14, 20, 24, 28, 32, 36)

    def forward(early):
        meta = _refresh_decode(backend, tables, 2, [300, 140])
        backend.begin_indexer_forward()
        seen.clear()
        prepared.clear()
        selection_table.reset_mock()
        if early:
            backend.prepare_decode_index_geometry(ForwardMode.DECODE, index_heads=32)
            # One table per owner group (ratio 2 and ratio 1), before any layer.
            assert selection_table.call_count == 2
            selection_table.reset_mock()
        outputs = []
        for layer in sources:
            if early and layer == 24:
                backend.prepare_reindex_index_geometry(
                    ForwardMode.DECODE, index_heads=32
                )
            outputs.extend(
                backend.select_global(
                    layer,
                    q,
                    weights,
                    meta.positions,
                    meta.request_indices,
                    ForwardMode.DECODE,
                    None,
                    query_shard=None,
                )
            )
            if layer == 20:
                candidates = backend.sparse_topk.decode.candidates
                outputs.extend((candidates.block_ids, candidates.lengths))
        built_in_layers = selection_table.call_count
        backend.end_indexer_forward()
        return [t.clone() for t in outputs], built_in_layers, list(seen), list(prepared)

    expected, plain_tables, _, plain_prepared = forward(False)
    actual, early_tables, layers, early_prepared = forward(True)
    assert plain_tables == 2 and early_tables == 0 and not plain_prepared
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    # Every source's index_topk call finds the geometry prepared for it.
    assert len(early_prepared) == len(layers) == len(sources)
    for args, (cache, table, visible, candidates, wanted, chunk, metadata) in zip(
        early_prepared, layers, strict=True
    ):
        assert args[1] is table and args[2] is visible and args[9] is metadata
        assert (args[4], args[5], args[6], args[7], args[8]) == (
            backend.spec.index_topk,
            wanted,
            32,
            torch.bfloat16,
            chunk,
        )
        for got, want in ((args[0], cache), (args[3], candidates)):
            assert (got is None) == (want is None)
            if got is not None:
                assert (got.data_ptr(), got.shape, got.stride()) == (
                    want.data_ptr(),
                    want.shape,
                    want.stride(),
                )
    assert [args[3] is None for args in early_prepared] == [True] * 4 + [False] * 4
    # Outside replicated-cache decode the prebuilds do nothing.
    prepared.clear()
    selection_table.reset_mock()
    backend.begin_indexer_forward()
    backend.prepare_decode_index_geometry(ForwardMode.EXTEND, index_heads=32)
    backend.end_indexer_forward()
    assert not prepared and not selection_table.called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_index_geometry_scope_preserves_all_indexer_selections_in_graph(monkeypatch):
    backend = _backend("cuda", 2)
    backend.cache_pool.arena.buffer.zero_()
    tables = _tables("cuda")
    requests = torch.tensor([0, 1], device="cuda")
    lengths = torch.tensor([128, 256], device="cuda", dtype=torch.int32)
    backend.refresh_decode_metadata(
        2,
        2,
        requests,
        lengths,
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    index_q = torch.randn(2, 2, 128, device="cuda", dtype=torch.bfloat16)
    index_weights = torch.rand(2, 2, device="cuda", dtype=torch.bfloat16)
    selection_table = Mock(wraps=dsv41.selection_table)
    monkeypatch.setattr(dsv41, "selection_table", selection_table)

    def forward(shared):
        outputs = []
        if shared:
            backend.begin_indexer_forward()
        for stage in ((2, 8, 14), (20,), (24, 28, 32, 36)):
            backend.begin_indexer_stage()
            for layer in stage:
                if not shared:
                    backend.begin_indexer_stage()
                outputs.extend(
                    backend.select_global(
                        layer,
                        index_q,
                        index_weights,
                        meta.positions,
                        meta.request_indices,
                        ForwardMode.DECODE,
                        None,
                        query_shard=None,
                    )
                )
        if shared:
            backend.end_indexer_forward()
            assert not backend._index_geometry
        return outputs

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(True)
        selection_table.reset_mock()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = forward(True)
        assert selection_table.call_count == 2
    torch.cuda.current_stream().wait_stream(stream)
    for live, seq_lens in ((2, [129, 257]), (1, [320]), (0, []), (2, [32, 512])):
        index_q.normal_()
        index_weights.uniform_()
        for group in (R2, R1):
            tables[group].copy_(tables[group].roll(1, dims=1))
            tables[group][:, 0] = 0
        backend.refresh_decode_metadata(
            2,
            live,
            requests[:live],
            torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={group: table.flip(0) for group, table in tables.items()},
            for_graph_replay=True,
        )
        selection_table.reset_mock()
        expected = forward(False)
        assert selection_table.call_count == 8
        graph.replay()
        for got, want in zip(captured, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_early_index_geometry_replays_like_in_layer_builds(monkeypatch):
    """Index geometry prebuilt on the index stream at forward start and after
    the candidate source replays, captured,
    bit for bit like eager layers building their own; no layer builds any."""
    backend = _backend("cuda", 2)
    backend.spec = replace(backend.spec, index_topk=64, candidate_topk=16)
    backend.cache_pool.arena.buffer.zero_()
    tables = _tables("cuda")
    torch.manual_seed(305)
    for owner, group in ((2, R2), (8, R2), (14, R2), (20, R1)):
        rows = tables[group].shape[1] * 64
        logical = torch.arange(rows, device="cuda")
        for request in range(2):
            slots = tables[group][request, logical // 64].long() * 64 + logical % 64
            dsv41.cache_scatter(
                torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16),
                backend.cache_pool.index_k(owner),
                slots,
                backend.index_format,
            )
    requests = torch.tensor([0, 1], device="cuda")
    backend.refresh_decode_metadata(
        2,
        2,
        requests,
        torch.tensor([300, 140], device="cuda", dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        for_graph_replay=False,
    )
    meta = backend.query_metadata(ForwardMode.DECODE)
    heads = 32 if current_platform().is_blackwell else 2
    index_q = torch.randn(2, heads, 128, device="cuda", dtype=torch.bfloat16)
    index_weights = torch.rand(2, heads, device="cuda", dtype=torch.bfloat16)
    selection_table = Mock(wraps=dsv41.selection_table)
    monkeypatch.setattr(dsv41, "selection_table", selection_table)
    aux = torch.cuda.Stream()

    def on_aux(work):
        main = torch.cuda.current_stream()
        fork = torch.cuda.Event()
        fork.record(main)
        with torch.cuda.stream(aux):
            aux.wait_event(fork)
            result = work()
            done = torch.cuda.Event()
            done.record(aux)
        main.wait_event(done)
        return result

    def forward(early):
        backend.begin_indexer_forward()
        if early:
            on_aux(
                lambda: backend.prepare_decode_index_geometry(
                    ForwardMode.DECODE, index_heads=heads
                )
            )
        selection_table.reset_mock()
        outputs = []
        for layer in (2, 8, 14, 20, 24, 28, 32, 36):
            if early and layer == 24:
                on_aux(
                    lambda: backend.prepare_reindex_index_geometry(
                        ForwardMode.DECODE, index_heads=heads
                    )
                )
            outputs.extend(
                on_aux(
                    lambda layer=layer: backend.select_global(
                        layer,
                        index_q,
                        index_weights,
                        meta.positions,
                        meta.request_indices,
                        ForwardMode.DECODE,
                        None,
                        query_shard=None,
                    )
                )
            )
        candidates = backend.sparse_topk.decode.candidates
        outputs.extend((candidates.block_ids, candidates.lengths))
        backend.end_indexer_forward()
        return outputs, selection_table.call_count

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured, built_in_layers = forward(True)
        assert built_in_layers == 0
    torch.cuda.current_stream().wait_stream(stream)
    for live, seq_lens in ((2, [301, 142]), (1, [320]), (2, [64, 512])):
        index_q.normal_()
        index_weights.uniform_()
        for group in (R2, R1):
            tables[group].copy_(tables[group].roll(1, dims=1))
        backend.refresh_decode_metadata(
            2,
            live,
            requests[:live],
            torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables={group: table.flip(0) for group, table in tables.items()},
            for_graph_replay=True,
        )
        expected, built_in_layers = forward(False)
        assert built_in_layers == 2
        expected = [t.clone() for t in expected]
        graph.replay()
        for got, want in zip(captured, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "mode,layer,total,history,head_group,cdna4,expected",
    [
        (ForwardMode.EXTEND, 2, 8192, 65536, None, False, True),
        (ForwardMode.EXTEND, 8, 8192, 65536, None, False, True),
        (ForwardMode.EXTEND, 14, 8192, 65536, None, False, True),
        (ForwardMode.EXTEND, 2, 4095, 65536, None, False, False),
        (ForwardMode.EXTEND, 2, 4096, 65536, None, False, True),
        (ForwardMode.EXTEND, 2, 255, 65536, None, True, False),
        (ForwardMode.EXTEND, 2, 256, 65536, None, True, True),
        (ForwardMode.EXTEND, 2, 8192, 4096, None, False, False),
        (ForwardMode.EXTEND, 3, 8192, 65536, None, False, False),
        (ForwardMode.EXTEND, 20, 8192, 65536, None, False, False),
        (ForwardMode.EXTEND, 24, 8192, 65536, None, False, False),
        (ForwardMode.DECODE, 2, 8192, 65536, None, False, False),
        (ForwardMode.MIXED, 2, 8192, 65536, None, False, False),
        (ForwardMode.EXTEND, 2, 8192, 65536, object(), False, False),
    ],
)
def test_indexer_projection_plan_preserves_execution_boundaries(
    mode, layer, total, history, head_group, cdna4, expected
):
    backend = _backend("cpu", 2)
    backend.spec = replace(
        backend.spec, indexer_query_rank=3, indexer_query_group=tuple(range(8))
    )
    # The planner uses host metadata only; no CUDA runtime is needed here.
    positions = SimpleNamespace(is_cuda=True, numel=lambda: total)
    spans = (SimpleNamespace(prefix=history * 2 - total, count=total),)
    with (
        patch.object(backend, "_window", return_value=(None, spans)),
        patch(
            "tokenspeed_kernel.platform.current_platform",
            return_value=SimpleNamespace(is_cdna4=cdna4),
        ),
    ):
        plan = backend.plan_indexer_queries(layer, positions, None, mode, head_group)
    assert (plan is not None) == expected
    if expected:
        assert plan.local_rows == total // 8
        assert plan.local_slice == slice(3, total, 8)


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("deferred", [False, True])
def test_projected_indexer_queries_are_not_sliced_twice(projected, deferred):
    from tokenspeed.runtime.layers.attention.query_partition import InterleavedQueryPlan

    backend = _backend("cpu", 2)
    _extend(backend, _tables("cpu"), [5, 4], [20, 20], [0, 0], [25, 24])
    meta = backend.query_metadata(ForwardMode.EXTEND)
    plan = InterleavedQueryPlan(total_rows=9, rank=1, size=2)
    backend.spec = replace(
        backend.spec, indexer_query_rank=1, indexer_query_group=(0, 1)
    )
    q = torch.arange(9, dtype=torch.bfloat16).reshape(9, 1, 1).expand(9, 2, 128)
    weights = torch.ones(9, 2, dtype=torch.bfloat16)
    seen = []

    if deferred:
        q = dsv41.IndexQueryInput(
            q, meta.positions, torch.zeros(25, 64), weight_scale=0.25
        )

    def score(*args):
        query = args[0]
        values = query.values if deferred else query
        seen.extend(values[:, 0, 0].tolist())
        if deferred:
            expected_positions = meta.positions[values[:, 0, 0].long()]
            torch.testing.assert_close(query.positions, expected_positions)
            assert query.weight_scale == 0.25
        rows, lengths, _, _ = args[12]
        rows.fill_(0)
        lengths.fill_(1)

    def gather(self, rows, lengths, group):
        assert self == plan and group == (0, 1)
        assert rows.shape[0] == 4 and lengths.tolist() == [1] * 4
        return torch.zeros(9, rows.shape[1], dtype=torch.int32), torch.ones(
            9, dtype=torch.int32
        )

    with (
        patch.object(backend, "plan_indexer_queries", return_value=plan),
        patch("tokenspeed_kernel.ops.attention.dsv41.index_topk", side_effect=score),
        patch.object(InterleavedQueryPlan, "gather_selection", new=gather),
    ):
        slots, lengths = backend.prepare_global_selection(
            2,
            q[plan.local_slice] if projected else q,
            weights[plan.local_slice] if projected else weights,
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            None,
            projected_partition=plan if projected else None,
        )
    assert seen == [1, 3, 5, 7]
    assert slots.shape[0] == 9 and lengths.shape == (9,)
    record = backend.sparse_topk.prefill
    assert record.positions is meta.positions
    assert record.request_indices is meta.request_indices


@pytest.mark.parametrize("size", [1, 4, 8])
@pytest.mark.parametrize(
    "lengths,prefixes,replays,prompts",
    [
        ([257], [3], [0], [260]),
        ([129, 7], [3, 7], [0, 0], [132, 512]),
        ([7, 2], [0, 0], [0, 0], [512, 512]),
        ([1, 2], [0, 0], [0, 0], [1, 2]),
        ([128, 128], [64, 0], [64, 0], [192, 128]),
    ],
)
def test_prefill_query_shards_preserve_ced_rows(
    size, lengths, prefixes, replays, prompts
):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    backend = _backend("cpu", 2)
    total = sum(lengths)
    ends = torch.tensor(lengths).cumsum(0) - 1
    completes = torch.tensor(
        [p + n == end for p, n, end in zip(prefixes, lengths, prompts)]
    )
    samples = ends[completes]
    actual_rows = []
    actual_positions = []
    actual_requests = []
    actual_samples = []
    counts = None
    for rank in range(size):
        plan = QueryShardPlan.from_forward(
            total_tokens=total,
            input_lengths=lengths,
            size=size,
            rank=rank,
            device="cpu",
        )
        meta = _extend(
            backend,
            _tables("cpu"),
            lengths,
            prefixes,
            replays,
            prompts,
            query_shard=plan,
        )
        view = backend.decoder_view()
        expected_rows = (
            torch.arange(total) if view.keep_rows is None else view.keep_rows
        )
        local = backend.prefill_query_shard()
        rows = plan.local_row_ids[local.keep_rows]
        actual_rows.append(rows)
        positions = meta.positions[plan.local_row_ids][local.keep_rows]
        requests = meta.request_indices[plan.local_row_ids][local.keep_rows]
        torch.testing.assert_close(
            positions, view.metadata.positions[local.decoder_plan.local_row_ids]
        )
        torch.testing.assert_close(
            requests, view.metadata.request_indices[local.decoder_plan.local_row_ids]
        )
        actual_positions.append(positions)
        actual_requests.append(requests)
        # Sampled rows are the view's logits rows, in the view's layout.
        sample_indices = torch.searchsorted(expected_rows, samples)
        torch.testing.assert_close(local.sampled_rows, sample_indices)
        local_sample_ids = local.decoder_plan.local_sampled_index
        actual_samples.append(rows[local_sample_ids])
        assert local.decoder_plan.rows_for_collective(None) == (
            local.decoder_plan.row_counts
        )
        if counts is not None:
            assert local.decoder_plan.row_counts == counts
        counts = local.decoder_plan.row_counts
    torch.testing.assert_close(
        local.decoder_plan.to_span_order(torch.cat(actual_rows)), expected_rows
    )
    torch.testing.assert_close(
        local.decoder_plan.to_span_order(torch.cat(actual_positions)),
        view.metadata.positions,
    )
    torch.testing.assert_close(
        local.decoder_plan.to_span_order(torch.cat(actual_requests)),
        view.metadata.request_indices,
    )
    torch.testing.assert_close(
        torch.cat(actual_samples)[local.decoder_plan.sampled_to_request], samples
    )


def test_prefill_query_shard_is_planned_per_forward():
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    backend = _backend("cpu", 2)
    plan = QueryShardPlan.from_forward(
        total_tokens=257, input_lengths=[257], size=4, rank=3, device="cpu"
    )
    _extend(backend, _tables("cpu"), [257], [0], [0], [257], query_shard=plan)
    local = backend.prefill_query_shard()
    # Each rank retains its late segment; rank 0 owns the sampled row.
    assert local.decoder_plan.row_counts == (32, 32, 32, 32)
    assert local.decoder_plan.sampled_rows_per_rank == (1, 0, 0, 0)
    assert local.sampled_rows.tolist() == [127]
    _extend(backend, _tables("cpu"), [257], [0], [0], [257])
    with pytest.raises(RuntimeError, match="not prepared with a query shard"):
        backend.prefill_query_shard()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefill_query_shard_planning_does_not_sync_the_host():
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    # Metadata preparation runs on the forward thread; a pageable upload of
    # the row maps would wait for the round in flight.
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    lengths = torch.tensor([257, 3], dtype=torch.int32)
    zeros = torch.zeros(2, dtype=torch.int32)
    device_lengths = lengths.cuda()
    device_zeros = zeros.cuda()
    pool_indices = torch.arange(2, device="cuda")
    tables_cpu = {gid: table.cpu() for gid, table in tables.items()}
    plan = QueryShardPlan.from_forward(
        total_tokens=260, input_lengths=[257, 3], size=4, rank=3, device="cuda"
    )
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        backend.init_forward_metadata(
            2,
            2,
            pool_indices,
            device_lengths,
            ForwardMode.EXTEND,
            block_tables=tables,
            block_tables_cpu=tables_cpu,
            extend_seq_lens=device_lengths,
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=device_zeros,
            extend_prefix_lens_cpu=zeros,
            extend_replay_lens_cpu=zeros,
            extend_prompt_lens_cpu=torch.tensor([257, 99], dtype=torch.int32),
            extend_with_prefix=False,
            query_shard=plan,
        )
        local = backend.prefill_query_shard()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    # Every rank retains 32 rows of the completed request's tail window.
    # Request 1 rotates by 1, so rank 3 also keeps its final row; rank 0 samples.
    assert local.decoder_plan.row_counts == (32, 32, 32, 33)
    assert local.decoder_plan.sampled_rows_per_rank == (1, 0, 0, 0)
    assert local.keep_rows.tolist() == list(range(32, 65))
    assert local.sampled_rows.tolist() == [127]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", ["prefix", "replay", "empty_rank", "ced"])
@pytest.mark.parametrize("fused_rope", [False, True])
def test_gpu_sharded_swa_preserves_output_and_cache(monkeypatch, case, fused_rope):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.backends.specific import (
        deepseek_v41 as impl,
    )
    from tokenspeed.runtime.layers.paged_attention import QueryShardGather

    torch.manual_seed(833)
    reference = _backend("cuda", 2)
    tables = _tables("cuda")
    sink = torch.zeros(2, device="cuda", dtype=torch.float32)
    rope = None
    norm = None
    if fused_rope:
        rope = torch.cat((torch.ones(512, 32), torch.zeros(512, 32)), dim=1).cuda()
        norm = torch.ones(512, device="cuda", dtype=torch.bfloat16)

    def attend(backend, meta, q, swa, key_rows=None):
        return backend.forward_v41(
            q,
            swa,
            layer_id=0,
            positions=meta.positions,
            request_indices=meta.request_indices,
            forward_mode=ForwardMode.EXTEND,
            index_q=None,
            index_weights=None,
            attn_sink=sink,
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=rope,
            swa_norm_weight=norm,
            swa_norm_eps=1e-6 if fused_rope else 0.0,
            fused_decode_groups=None,
            key_rows=key_rows,
        )

    if case in ("prefix", "replay"):
        warm = _extend(reference, tables, [64], [0], [0], [256])
        attend(
            reference,
            warm,
            torch.randn(64, 2, 512, device="cuda", dtype=torch.bfloat16),
            torch.randn(64, 512, device="cuda", dtype=torch.bfloat16),
        )
        lengths = [140 if case == "prefix" else 76, 3]
        prefixes = [64, 0]
        replays = [64 if case == "replay" else 0, 0]
    else:
        lengths = [1, 2] if case == "empty_rank" else [140, 3]
        prefixes = replays = [0, 0]
    prompts = [p + n for p, n in zip(prefixes, lengths)]

    def prepare(backend):
        meta = _extend(backend, tables, lengths, prefixes, replays, prompts)
        return backend.decoder_view().metadata if case == "ced" else meta

    before = reference.cache_pool.arena.buffer.clone()
    meta = prepare(reference)
    query_lengths = [min(n, 128) for n in lengths] if case == "ced" else lengths
    total = sum(query_lengths)
    q = torch.randn(total, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(total, 512, device="cuda", dtype=torch.bfloat16)
    expected = attend(reference, meta, q, swa)
    pieces = []
    for rank in range(4):
        backend = _backend("cuda", 2)
        backend.cache_pool.arena.buffer.copy_(before)
        local_meta = prepare(backend)
        plan = QueryShardPlan.from_forward(
            total_tokens=total,
            input_lengths=query_lengths,
            size=4,
            rank=rank,
            device="cuda",
        )
        calls = []

        def gather(value, group, counts):
            assert group == (0, 1, 2, 3)
            assert counts == list(plan.row_counts)
            torch.testing.assert_close(value, swa[plan.local_row_ids], rtol=0, atol=0)
            calls.append(value.shape[0])
            return plan.to_gather_order(swa)

        monkeypatch.setattr(impl, "token_all_gather", gather)
        pieces.append(
            attend(
                backend,
                local_meta,
                q[plan.local_row_ids],
                swa[plan.local_row_ids],
                QueryShardGather(plan, (0, 1, 2, 3)),
            )
        )
        assert calls == [plan.local_rows]
        torch.testing.assert_close(
            backend.cache_pool.arena.buffer,
            reference.cache_pool.arena.buffer,
            rtol=0,
            atol=0,
        )
        assert not bool(backend.cache_pool.swa(0)[0].any())
    torch.testing.assert_close(
        plan.to_span_order(torch.cat(pieces)), expected, rtol=0, atol=0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ced", [False, True])
@pytest.mark.parametrize(
    "lengths,prefixes,complete",
    [
        ([140, 3], [64, 0], [True, True]),
        ([1, 2], [0, 0], [True, True]),
        ([257, 3], [0, 0], [True, False]),
        ([7, 2], [0, 0], [False, False]),
    ],
)
def test_gpu_model_qcp_preserves_global_selections(
    monkeypatch, ced, lengths, prefixes, complete
):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan
    from tokenspeed.runtime.layers.attention.backends.specific import (
        deepseek_v41 as impl,
    )
    from tokenspeed.runtime.layers.paged_attention import QueryShardGather

    torch.manual_seed(834)
    reference = _backend("cuda", 2)
    tables = _tables("cuda")
    ends = [p + n for p, n in zip(prefixes, lengths)]
    prompts = [end if done else end + 64 for end, done in zip(ends, complete)]
    meta = _extend(reference, tables, lengths, prefixes, [0, 0], prompts)
    for owner in OWNERS:
        ratio = RATIOS[owner]
        for request, end in enumerate(ends):
            logical = torch.arange(end // ratio, device="cuda")
            group = R1 if ratio == 1 else R2
            slots = tables[group][request, logical // 64].long() * 64 + logical % 64
            dsv41.cache_scatter(
                torch.randn(logical.numel(), 128, device="cuda", dtype=torch.bfloat16),
                reference.cache_pool.index_k(owner),
                slots,
                reference.index_format,
            )
            dsv41.cache_scatter(
                torch.randn(logical.numel(), 512, device="cuda", dtype=torch.bfloat16),
                reference.cache_pool.global_kv(owner),
                slots,
                reference.global_format,
            )
    before = reference.cache_pool.arena.buffer.clone()
    total = sum(lengths)
    heads = 32 if current_platform().is_blackwell else 2
    q = torch.randn(total, heads, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(total, heads, device="cuda", dtype=torch.bfloat16)
    layers = (2, 3, 20, 24, 25, 28)
    attention_q = torch.randn(total, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.randn(total, 512, device="cuda", dtype=torch.bfloat16)
    sink = torch.zeros(2, device="cuda", dtype=torch.float32)

    def stage(backend, metadata, layer, plan=None):
        ids = torch.arange(total, device="cuda")
        if ced and layer >= backend.spec.candidate_source:
            view = backend.decoder_view()
            metadata = view.metadata
            if view.keep_rows is not None:
                ids = ids[view.keep_rows]
            if plan is not None:
                plan = backend.prefill_query_shard().decoder_plan
        return metadata, ids, plan

    def attend(backend, metadata, layer, ids, plan=None):
        rows = ids if plan is None else ids[plan.local_row_ids]
        source = backend.spec.index_sources[layer] == layer
        if plan is not None:

            def gather(value, group, counts):
                assert group == (0, 1, 2, 3)
                assert counts == list(plan.row_counts)
                torch.testing.assert_close(value, swa[rows], rtol=0, atol=0)
                return plan.to_gather_order(swa[ids])

            monkeypatch.setattr(impl, "token_all_gather", gather)
        return backend.forward_v41(
            attention_q[rows],
            swa[rows],
            layer_id=layer,
            positions=metadata.positions,
            request_indices=metadata.request_indices,
            forward_mode=ForwardMode.EXTEND,
            index_q=q[rows] if source else None,
            index_weights=weights[rows] if source else None,
            attn_sink=sink,
            softmax_scale=512**-0.5,
            index_process_group=None,
            swa_rope_cache=None,
            swa_norm_weight=None,
            swa_norm_eps=0.0,
            fused_decode_groups=None,
            key_rows=None if plan is None else QueryShardGather(plan, (0, 1, 2, 3)),
        )

    expected = {}
    attention_outputs = {}
    for layer in layers:
        source = reference.spec.index_sources[layer] == layer
        metadata, ids, _ = stage(reference, meta, layer)
        result = reference.select_global(
            layer,
            q[ids] if source else None,
            weights[ids] if source else None,
            metadata.positions,
            metadata.request_indices,
            ForwardMode.EXTEND,
            None,
            query_shard=None,
        )
        record = reference.sparse_topk.prefill
        expected[layer] = (
            tuple(t.clone() for t in result),
            record.logical_rows.clone(),
            (
                None
                if record.candidates is None
                else (
                    record.candidates.block_ids.clone(),
                    record.candidates.lengths.clone(),
                )
            ),
        )
        attention_outputs[layer] = attend(reference, metadata, layer, ids)
    for rank in range(4):
        backend = _backend("cuda", 2)
        backend.cache_pool.arena.buffer.copy_(before)
        plan = QueryShardPlan.from_forward(
            total_tokens=total, input_lengths=lengths, size=4, rank=rank, device="cuda"
        )
        local_meta = _extend(
            backend, tables, lengths, prefixes, [0, 0], prompts, query_shard=plan
        )
        for layer in layers:
            source = backend.spec.index_sources[layer] == layer
            metadata, ids, stage_plan = stage(backend, local_meta, layer, plan)
            local_rows = ids[stage_plan.local_row_ids]
            result = backend.select_global(
                layer,
                q[local_rows] if source else None,
                weights[local_rows] if source else None,
                metadata.positions,
                metadata.request_indices,
                ForwardMode.EXTEND,
                None,
                query_shard=stage_plan,
            )
            want, logical, candidates = expected[layer]
            for got, full in zip(result, want, strict=True):
                torch.testing.assert_close(
                    got, full[stage_plan.local_row_ids], rtol=0, atol=0
                )
            record = backend.sparse_topk.prefill
            torch.testing.assert_close(
                record.logical_rows, logical[stage_plan.local_row_ids], rtol=0, atol=0
            )
            if candidates is not None:
                torch.testing.assert_close(
                    record.candidates.block_ids,
                    candidates[0][stage_plan.local_row_ids],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    record.candidates.lengths,
                    candidates[1][stage_plan.local_row_ids],
                    rtol=0,
                    atol=0,
                )
            actual = attend(backend, metadata, layer, ids, stage_plan)
            torch.testing.assert_close(
                actual,
                attention_outputs[layer][stage_plan.local_row_ids],
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            backend.cache_pool.arena.buffer,
            reference.cache_pool.arena.buffer,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_model_qcp_metadata_keeps_full_cache_coordinates(rank):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    backend = _backend("cpu", 2)
    lengths = [257, 3]
    plan = QueryShardPlan.from_forward(
        total_tokens=sum(lengths),
        input_lengths=lengths,
        size=4,
        rank=rank,
        device="cpu",
    )
    meta = _extend(
        backend,
        _tables("cpu"),
        lengths,
        [0, 0],
        [0, 0],
        [257, 99],
        query_shard=plan,
    )
    assert meta.positions.numel() == 260
    assert meta.positions[:257].tolist() == list(range(257))
    shard = backend.prefill_query_shard()
    assert shard.keep_rows.numel() == shard.decoder_plan.local_rows
    assert shard.decoder_plan.sampled_rows_total == 1
    with pytest.raises(ValueError, match="full prefill span"):
        _extend(
            backend,
            _tables("cpu"),
            [1, 1],
            [0, 0],
            [0, 0],
            [1, 1],
            query_shard=plan,
        )


@pytest.mark.parametrize("kvp_size", [1, 4])
def test_model_qcp_prefill_config(kvp_size):
    recipe = _recipe("cpu")
    hf = recipe.model_config.hf_config
    hf.index_topk, hf.candidate_topk_blocks, hf.candidate_block_size = 4, 2, 8
    args = ServerArgs(
        model="x",
        device="cuda",
        attn_tp_size=4,
        query_context_parallel_size=4,
        kv_parallel_size=kvp_size,
        ep_size=4,
        disaggregation_mode="prefill",
        disaggregation_layerwise_interval=0,
        disable_prefill_graph=True,
        max_num_seqs=4,
        chunked_prefill_size=256,
        max_total_tokens=1024,
        kv_cache_quant_method="none",
    )
    args.mapping.rank = 0
    model = SimpleNamespace(
        hf_config=recipe.model_config.hf_config,
        num_attention_layers=40,
        num_attention_heads=4,
        dtype=torch.bfloat16,
        context_len=512,
    )
    config = DeepseekV41Config.generate(args, model, False)
    assert config.qcp_size == 4
    assert config.kvp_size == kvp_size
    assert config.component(DeepseekV41Config).attn_tp_size == 1
    args.deepseek_v41_indexer_query_parallel_size = 4
    with pytest.raises(ValueError, match="cannot combine with operator-level QCP"):
        DeepseekV41Config.generate(args, model, False)
    args.deepseek_v41_indexer_query_parallel_size = 1
    args.deepseek_v41_attention_query_parallel_size = 4
    with pytest.raises(ValueError, match="cannot combine with operator-level QCP"):
        DeepseekV41Config.generate(args, model, False)
    args.deepseek_v41_attention_query_parallel_size = 1
    args.speculative_algorithm = "DSPARK"
    args.speculative_num_draft_tokens = 5
    args.speculative_num_steps = 4
    assert DeepseekV41Config.generate(args, model, False).qcp_size == 4
    args.disaggregation_mode = "decode"
    with pytest.raises(ValueError, match="PD prefill role"):
        DeepseekV41Config.generate(args, model, False)


def test_model_qcp_workspace_shards_per_query_buffers():
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    recipe = _recipe("cpu", role="prefill")
    spec = recipe.attn_config.component(DeepseekV41Config)
    # Full 64-head V4.1 QCP8 prefill shape (context=270k, chunk=32768).
    base_spec = replace(
        spec,
        num_attention_heads=64,
        attn_tp_size=1,
        max_query_tokens=32768,
        candidate_topk=2048,
        candidate_block_size=8,
    )
    base_config = replace(
        recipe.attn_config,
        device="cuda",
        context_len=270_000,
        max_bs=128,
        max_resident_requests=128,
        components=(base_spec,),
    )
    recipe.attn_config = replace(base_config, qcp_size=1)
    qcp1_bytes = recipe.workspace_bytes()
    recipe.attn_config = replace(base_config, qcp_size=8)
    qcp8_bytes = recipe.workspace_bytes()
    # Sharding per-local-query buffers over QCP8 reclaims > 5 GiB/rank.
    assert qcp1_bytes - qcp8_bytes > 5 << 30

    # Rotated multi-request zigzag spreads the 127 +1 remainders across all 8
    # ranks (127 = 15 * 8 + 7), giving max 4,080 rows/rank. Both 64- and
    # 128-head configs are unpadded, so only real_output + native_attention
    # scale with num_attention_heads; dividing the delta recovers recipe's
    # local_queries.
    lengths = [257] * 127
    plan = QueryShardPlan.from_forward(
        total_tokens=sum(lengths),
        input_lengths=lengths,
        size=8,
        rank=0,
        device="cpu",
    )
    max_local_rows = max(plan.row_counts)
    assert max_local_rows == 4080
    recipe.attn_config = replace(
        base_config,
        qcp_size=8,
        components=(replace(base_spec, num_attention_heads=128),),
    )
    qcp8_128h_bytes = recipe.workspace_bytes()
    per_row_delta = 2 * 64 * 512 * 2
    assert (qcp8_128h_bytes - qcp8_bytes) % per_row_delta == 0
    reserved_local_rows = (qcp8_128h_bytes - qcp8_bytes) // per_row_delta
    assert reserved_local_rows >= max_local_rows


def test_v41_rejects_attention_head_tp():
    # V4.1 has no head/token exchange: sharding its heads over ranks that hold
    # different rows (here the query shards) would mix rows in o_proj.
    recipe = _recipe("cpu")
    hf = recipe.model_config.hf_config
    hf.index_topk, hf.candidate_topk_blocks, hf.candidate_block_size = 4, 2, 8
    args = ServerArgs(
        model="x",
        device="cuda",
        attn_tp_size=4,
        attn_head_tp_size=4,
        query_context_parallel_size=4,
        kv_parallel_size=4,
        ep_size=4,
        disaggregation_mode="prefill",
        disaggregation_layerwise_interval=0,
        disable_prefill_graph=True,
        max_num_seqs=4,
        chunked_prefill_size=256,
        max_total_tokens=1024,
        kv_cache_quant_method="none",
    )
    args.mapping.rank = 0
    assert args.mapping.attn.has_head_tp
    model = SimpleNamespace(
        hf_config=hf,
        num_attention_layers=40,
        num_attention_heads=4,
        dtype=torch.bfloat16,
        context_len=512,
    )
    with pytest.raises(ValueError, match="does not support --attn-head-tp-size"):
        DeepseekV41Config.generate(args, model, False)


@pytest.mark.parametrize("dspark", [False, True])
@pytest.mark.parametrize("prefill_kvp", [1, 4])
def test_pd_prefill_to_sharded_decode_contract(dspark, prefill_kvp):
    from tokenspeed.runtime.pd.cache_protocol import build_arena_cache_transfer_contract

    recipe = _dspark_recipe if dspark else _recipe
    source_recipe, destination_recipe = recipe("cpu"), recipe("cpu")
    source_recipe.attn_config = replace(
        source_recipe.attn_config,
        pd_disaggregation_enabled=True,
        kvp_size=prefill_kvp,
        kvp_rank=0,
        kvp_group=tuple(range(prefill_kvp)),
    )
    destination_recipe.attn_config = replace(
        destination_recipe.attn_config,
        pd_disaggregation_enabled=True,
        kvp_size=4,
        kvp_rank=0,
        kvp_group=(0, 1, 2, 3),
    )
    source_pool, destination_pool = (
        _pool(source_recipe, "cpu"),
        _pool(destination_recipe, "cpu"),
    )
    source, _ = build_arena_cache_transfer_contract(source_pool.arena)
    destination, _ = build_arena_cache_transfer_contract(destination_pool.arena)
    # Python publishes the contract; page routing is tested against the Rust
    # planner in ts-pd/tests/planning.rs.
    for contract, kvp in ((source, prefill_kvp), (destination, 4)):
        groups = {group.group_id: group for group in contract.group_specs}
        assert set(groups) == {SWA, R1, R2, TAIL}
        for group_id, group in groups.items():
            assert group.shard_count == (kvp if group_id in (R1, R2) else 1)
            assert group.transfer_policy is not None
        fields = {field.field_id: field for field in contract.plan.fields}
        assert fields
        assert set(contract.field_addresses) == set(fields)
        for name, field in fields.items():
            if name.endswith((".global_kv", ".index_k")):
                assert field.group_id in (R1, R2)
            elif ".dspark_kv" in name or name.endswith(".swa"):
                assert field.group_id == SWA
            elif name.endswith(".compressor_tail"):
                assert field.group_id == TAIL
        assert any(".dspark_kv" in name for name in fields) == dspark
        # This is the wire representation consumed by the Rust planner.
        assert contract.to_wire_bytes()
    assert {field.field_id for field in source.plan.fields} == {
        field.field_id for field in destination.plan.fields
    }


@pytest.mark.parametrize("size", [2, 4, 8])
def test_pd_kvp_decode_config(size):
    recipe = _recipe("cpu")
    hf = recipe.model_config.hf_config
    hf.index_topk, hf.candidate_topk_blocks, hf.candidate_block_size = 4, 2, 8
    args = ServerArgs(
        model="x",
        device="cuda",
        attn_tp_size=size,
        ep_size=size,
        kv_parallel_size=size,
        decode_context_parallel_size=size,
        disaggregation_mode="decode",
        disaggregation_layerwise_interval=0,
        disable_prefill_graph=True,
        enforce_eager=True,
        max_num_seqs=4,
        chunked_prefill_size=256,
        max_total_tokens=1024,
        kv_cache_quant_method="none",
    )
    args.mapping.rank = 0
    model = SimpleNamespace(
        hf_config=hf,
        num_attention_layers=40,
        num_attention_heads=64,
        dtype=torch.bfloat16,
        context_len=512,
    )
    config = DeepseekV41Config.generate(args, model, False)
    assert config.kvp_size == size and config.pd_disaggregation_enabled
    assert config.qcp_size == 1
    assert config.component(DeepseekV41Config).prefill_kv_workspace_rows(1 << 20) == 0
    args.speculative_algorithm = "DSPARK"
    args.speculative_num_draft_tokens = 5
    args.speculative_num_steps = 4
    config = DeepseekV41Config.generate(args, model, False)
    assert config.kvp_size == size and config.qcp_size == 1
    args.speculative_algorithm = "EAGLE"
    with pytest.raises(ValueError, match="DSpark speculation only"):
        DeepseekV41Config.generate(args, model, False)


@pytest.mark.parametrize("reindex", [False, True])
def test_unbatched_indexer_preserves_request_windows(monkeypatch, reindex):
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: False)
    backend = _backend("cpu", 1)
    first = V41PrefillSpan(0, 0, 200_000, 8_000, 0)
    second = V41PrefillSpan(1, 8_000, 200_000, 8_000, 0)
    windows = [(0, 8_000, first), (8_000, 16_000, second)]
    assert backend._merge_index_windows(windows, 1, reindex) == windows


def test_unbatched_indexer_reserves_one_history(monkeypatch):
    recipe = _index_scratch_recipe(role="prefill", max_query_tokens=256)
    recipe.attn_config = replace(
        recipe.attn_config,
        max_bs=256,
        max_resident_requests=256,
        context_len=1 << 20,
    )
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: False)
    single = recipe.workspace_bytes()
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: True)
    batched = recipe.workspace_bytes()
    # Paged logits dominate for this shape; only the history packing changes.
    assert batched - single == 255 * (1 << 20) * 68


def test_prefill_indexer_batching_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not dsv41.prefill_indexer_batching_supported(68)
    assert _index_scratch_recipe().workspace_bytes() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA platform required")
@pytest.mark.parametrize(
    "major,minor,expected",
    [(9, 0, False), (10, 0, True), (10, 3, True), (10, 7, True), (12, 0, False)],
)
def test_prefill_indexer_native_architecture(monkeypatch, major, minor, expected):
    from tokenspeed_kernel.ops.attention.dsv41 import deep_gemm
    from tokenspeed_kernel.platform import ArchVersion
    from tokenspeed_kernel.thirdparty import deep_select

    platform = replace(
        current_platform(), vendor="nvidia", arch_version=ArchVersion(major, minor)
    )
    monkeypatch.setattr(deep_gemm, "platform", platform)
    monkeypatch.setattr(deep_gemm, "has_optional_package", lambda _: True)
    monkeypatch.setattr(deep_select, "is_deep_select_available", lambda: True)
    deep_gemm.is_native_indexer_available.cache_clear()
    try:
        assert deep_gemm.is_native_indexer_available() is expected
        assert dsv41.prefill_indexer_batching_supported(68) is expected
        assert not dsv41.prefill_indexer_batching_supported(132)
    finally:
        deep_gemm.is_native_indexer_available.cache_clear()


def _meta_read_capacity_pool(recipe, parents, *, packing_overrides=None):
    declarations = recipe.groups()
    packing = {group.group_id: 1 for group, _ in declarations}
    packing.update(packing_overrides or {})
    layout = pack(
        declarations,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=packing,
        alignment=recipe.alignment,
        max_padding_fraction=float("inf"),
    )
    arena = CacheArena(
        layout.bind(parents),
        "meta",
        cache_group_specs=tuple(group for group, _ in declarations),
    )
    return DeepseekV41CachePool(arena, layer_num=40, rank=0, field_layer_offset=0)


@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("overflow", [False, True])
def test_v41_read_range_checks_raw_stored_rows(degree, overflow):
    recipe = _recipe("cpu")
    recipe.attn_config = replace(
        recipe.attn_config, kvp_size=degree, kvp_group=tuple(range(degree))
    )
    parents = ((1 << 31) // 64 - 1) // degree + int(overflow)
    pool = _meta_read_capacity_pool(recipe, parents)
    config = recipe.attn_config
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    if overflow:
        with pytest.raises(
            ValueError, match="V4.1 .* attention read slot .* exceeds int32"
        ):
            backend.validate_cache_pool(pool)
    else:
        # R2 spans 128 logical tokens per page, but the reader addresses 64 rows.
        backend.validate_cache_pool(pool)


def test_v41_read_range_leaves_wide_compressor_tail_writes_available():
    recipe = _recipe("cpu")
    pool = _meta_read_capacity_pool(recipe, 2, packing_overrides={TAIL: 1 << 29})
    config = recipe.attn_config
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    assert (
        pool.arena.cache_group_page_counts[TAIL] * V41_GROUP_GEOMETRY[TAIL][0] > 1 << 31
    )
    backend.validate_cache_pool(pool)


def test_v41_read_range_ignores_global_groups_outside_the_layer_view():
    recipe = _recipe("cpu")
    pool = _meta_read_capacity_pool(recipe, 2, packing_overrides={R2: 1 << 24})
    # The first two layers use only SWA; their view owns no compressed KV.
    view = DeepseekV41CachePool(pool.arena, layer_num=2, rank=0, field_layer_offset=0)
    config = recipe.attn_config
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    backend.validate_cache_pool(view)
    with pytest.raises(ValueError, match="V4.1 v41.global_r2 attention read slot"):
        backend.validate_cache_pool(pool)


def _reference_swa_plan_sort(backend, positions, spans, forward_mode):
    """Per-request sort/searchsorted reference for canonical SWA query plans."""
    plans = []
    for span in spans:
        if not span.count:
            continue
        rows = slice(span.offset, span.offset + span.count)
        current_positions = positions[rows]
        prefix_positions = torch.arange(
            span.swa_prefix_begin, span.prefix, device=backend.device
        )
        prefix_slots = backend.cache_slots(
            SWA,
            prefix_positions,
            torch.full_like(prefix_positions, span.request),
            forward_mode,
        )
        keys, order = torch.cat((prefix_positions, current_positions)).sort()
        wanted = current_positions[:, None] - torch.arange(
            127, -1, -1, device=backend.device
        )
        lookup = torch.searchsorted(keys, wanted.contiguous()).clamp_max(
            keys.numel() - 1
        )
        indices = (
            order[lookup]
            .masked_fill((wanted < 0) | (keys[lookup] != wanted), -1)
            .to(torch.int32)
        )
        plans.append(
            (span.request, rows, span.prefix + span.count - 1, prefix_slots, indices)
        )
    return plans


class _ReferenceBatch(NamedTuple):
    """Per-request arange reference of one V41PrefillBatch."""

    kv_rows: int
    history_rows: int
    query_rows: torch.Tensor
    prefix_source: torch.Tensor
    prefix_target: torch.Tensor
    current_source: torch.Tensor
    current_target: torch.Tensor
    swa_indices: torch.Tensor
    history_base: torch.Tensor
    history_slots: torch.Tensor | None


def _reference_prefill_batches(backend, ref_plans, owner, forward_mode):
    """Per-request arange reference for _prefill_layout's batches."""
    ratio = backend.spec.compress_ratios[owner] if owner >= 0 else 0
    groups, pending, used_rows, prefix_offset = [], [], 0, 0
    for request, rows, last, prefix_slots, local_swa in ref_plans:
        history = (last + 1) // ratio if owner >= 0 else 0
        need = history + prefix_slots.numel() + rows.stop - rows.start
        if pending and used_rows + need > backend._prefill_kv_rows:
            groups.append(pending)
            pending, used_rows = [], 0
        pending.append((request, rows, last, prefix_slots, local_swa, prefix_offset))
        used_rows += need
        prefix_offset += prefix_slots.numel()
    if pending:
        groups.append(pending)

    batches = []
    empty = torch.empty(0, dtype=torch.int64)
    for entries in groups:
        histories = [
            (last + 1) // ratio if owner >= 0 else 0 for _, _, last, _, _, _ in entries
        ]
        history_start, swa_start = 0, sum(histories)
        parts = {name: [] for name in _ReferenceBatch._fields[2:]}
        for (request, rows, last, prefix_slots, local_swa, offset), history in zip(
            entries, histories, strict=True
        ):
            if owner >= 0:
                history_positions = torch.arange(history) * ratio
                parts["history_slots"].append(
                    backend.cache_slots(
                        backend._owner_group(owner),
                        history_positions,
                        torch.full_like(history_positions, request),
                        forward_mode,
                    )
                )
            prefix_count = prefix_slots.numel()
            current = torch.arange(rows.start, rows.stop)
            swa_count = prefix_count + current.numel()
            parts["query_rows"].append(current)
            parts["prefix_source"].append(torch.arange(offset, offset + prefix_count))
            parts["prefix_target"].append(
                torch.arange(swa_start, swa_start + prefix_count)
            )
            parts["current_source"].append(current)
            parts["current_target"].append(
                torch.arange(swa_start + prefix_count, swa_start + swa_count)
            )
            parts["swa_indices"].append(
                torch.where(local_swa >= 0, local_swa + swa_start, local_swa)
            )
            parts["history_base"].append(
                torch.full((current.numel(),), history_start, dtype=torch.int32)
            )
            swa_start += swa_count
            history_start += history
        batches.append(
            _ReferenceBatch(
                swa_start,
                sum(histories),
                *(
                    torch.cat(parts[name]) if parts[name] else empty
                    for name in _ReferenceBatch._fields[2:-1]
                ),
                torch.cat(parts["history_slots"]) if owner >= 0 else None,
            )
        )
    return batches


def _workspace_rows(kv_rows, prefix_rows, current_rows, batch):
    """Apply a batch's prefix and step-row copy maps to distinct row values."""
    workspace = torch.full((kv_rows,), -1, dtype=torch.int64)
    prefixes = torch.arange(10_000, 10_000 + prefix_rows, dtype=torch.int64)
    current = torch.arange(20_000, 20_000 + current_rows, dtype=torch.int64)
    if batch.prefix_target is not None:
        workspace[batch.prefix_target] = prefixes[batch.prefix_source]
    if batch.current_target is not None:
        workspace[batch.current_target] = current[batch.current_source]
    return workspace


def _multi_request_tables(device, num_reqs):
    """Page tables with unique positive IDs per group, request and column."""
    tables = {}
    for index, (gid, width) in enumerate(v41_table_widths(512, 0).items()):
        base = 1 + index * 1000
        tables[gid] = torch.arange(
            base, base + num_reqs * width, dtype=torch.int32, device=device
        ).view(num_reqs, width)
    return tables


def _random_prefill_spans(rng, seed, num_extends, budget):
    """Random extend spans mixing fresh, replay, partial and full prefixes."""
    lengths, prefixes, replays, prompt_lens = [], [], [], []
    for index in range(num_extends):
        max_len = min(140, budget - (num_extends - index - 1))
        kind = (seed + index) % 5
        if kind == 0:  # Fresh prompt: no old SWA prefix.
            prefix, replay = 0, 0
            count = rng.randint(1, max_len)
        elif kind == 1:  # Replay: the window starts at the prefix.
            prefix = rng.choice([1, 37, 64, 127, 128, 192])
            count = rng.randint(1, min(max_len, 512 - prefix))
            replay = rng.randint(1, count)
        elif kind == 2:  # Partial old prefix, fewer than 127 keys.
            prefix, replay = rng.randint(1, 126), 0
            count = rng.randint(1, min(max_len, 512 - prefix))
        elif kind == 3:  # Full 127-key old prefix.
            prefix, replay = rng.randint(127, 360), 0
            count = rng.randint(1, min(max_len, 512 - prefix))
        else:  # Boundary prefixes, with or without replay.
            prefix = rng.choice([0, 1, 63, 64, 126, 127, 128, 129, 255])
            count = rng.randint(1, min(max_len, 512 - prefix))
            replay = rng.choice([0, min(count, 64)])
        budget -= count
        complete = rng.random() < 0.6
        lengths.append(count)
        prefixes.append(prefix)
        replays.append(replay)
        prompt_lens.append(
            prefix + count
            if complete
            else min(512, prefix + count + rng.randint(1, 64))
        )
    return lengths, prefixes, replays, prompt_lens


def _assert_layouts_match_reference(backend, plan, ref_plans, positions, mode):
    """Every owner kind and workspace budget packs like the reference."""
    budget = backend._prefill_kv_rows
    for owner in (-1, 2, 20):
        ratio = backend.spec.compress_ratios[owner] if owner >= 0 else 0
        budgets = [budget]
        if len(ref_plans) > 1:
            # The largest single request: forces one batch per request.
            budgets.append(
                max(
                    ((last + 1) // ratio if owner >= 0 else 0)
                    + prefix_slots.numel()
                    + rows.stop
                    - rows.start
                    for _, rows, last, prefix_slots, _ in ref_plans
                )
            )
        for kv_rows in budgets:
            backend._prefill_kv_rows = kv_rows
            backend._prefill_layouts.clear()
            layout = backend._prefill_layout(plan, owner, mode)
            reference = _reference_prefill_batches(backend, ref_plans, owner, mode)
            assert len(layout.batches) == len(reference)
            for batch, history_slots, expected in zip(
                layout.batches, layout.history_slots, reference, strict=True
            ):
                assert batch.kv_rows == expected.kv_rows, (owner, kv_rows)
                assert batch.history_rows == expected.history_rows
                assert torch.equal(batch.swa_indices, expected.swa_indices)
                assert torch.equal(batch.history_base, expected.history_base)
                assert torch.equal(
                    backend._prefill_rows(batch.query_rows), expected.query_rows
                )
                if expected.history_slots is None:
                    assert history_slots is None
                else:
                    assert torch.equal(history_slots, expected.history_slots)
                prefix_rows = plan.prefix_slots.numel()
                assert torch.equal(
                    _workspace_rows(
                        batch.kv_rows, prefix_rows, positions.numel(), batch
                    ),
                    _workspace_rows(
                        expected.kv_rows, prefix_rows, positions.numel(), expected
                    ),
                )
    backend._prefill_kv_rows = budget
    backend._prefill_layouts.clear()


def test_canonical_swa_plan_and_prefill_batch_match_sort_reference():
    """Vectorized SWA plans and prefill batches match per-request references.

    Random batches mix fresh, replayed, partial-prefix and full-prefix spans in
    EXTEND and MIXED windows and the CED decoder view. Plans must match a
    sort/searchsorted reference, including the batched old-prefix slots, and
    layouts must pack like per-request aranges for SWA-only, ratio-2 and
    ratio-1 owners under the full workspace and one request per batch.
    """
    backend = _verify_backend("cpu", 6, 1)
    tables = _multi_request_tables("cpu", 6)
    for seed in range(24):
        rng = random.Random(2026 + seed)
        num_extends = rng.randint(1, 4)
        num_decodes = rng.randint(1, 2) if seed % 3 == 0 else 0
        bs = num_extends + num_decodes
        mode = ForwardMode.MIXED if num_decodes else ForwardMode.EXTEND
        lengths, prefixes, replays, prompt_lens = _random_prefill_spans(
            rng, seed, num_extends, 512 - num_decodes
        )
        decode_seq_lens = [rng.randint(2, 200) for _ in range(num_decodes)]
        request_rows = list(range(bs))
        rng.shuffle(request_rows)
        counts = torch.tensor(lengths, dtype=torch.int32)
        prefix_lens = torch.tensor(prefixes, dtype=torch.int32)
        backend.init_forward_metadata(
            bs,
            num_extends,
            torch.tensor(request_rows, dtype=torch.int64),
            torch.tensor(
                [p + c for p, c in zip(prefixes, lengths, strict=True)]
                + decode_seq_lens,
                dtype=torch.int32,
            ),
            mode,
            block_tables=tables,
            block_tables_cpu=tables,
            extend_seq_lens=counts,
            extend_seq_lens_cpu=counts,
            extend_prefix_lens=prefix_lens,
            extend_prefix_lens_cpu=prefix_lens,
            extend_replay_lens_cpu=torch.tensor(replays, dtype=torch.int32),
            extend_prompt_lens_cpu=torch.tensor(prompt_lens, dtype=torch.int32),
            extend_with_prefix=any(prefixes),
            query_shard=None,
        )
        meta = backend.query_metadata(mode)
        views = [(meta.positions, meta.request_indices, mode, backend._prefill_spans)]
        decoder = backend.decoder_view()
        if decoder.prefill is not None and decoder.prefill.positions.numel():
            views.append(
                (
                    decoder.prefill.positions,
                    decoder.prefill.request_indices,
                    ForwardMode.EXTEND,
                    decoder.spans,
                )
            )
        for positions, requests, view_mode, spans in views:
            plan = backend._swa_query_plan(
                positions, requests, view_mode, query_shard=None
            )
            reference = _reference_swa_plan_sort(backend, positions, spans, view_mode)
            assert len(plan.requests) == len(reference)
            for actual, (request, rows, last, prefix_slots, indices) in zip(
                plan.requests, reference, strict=True
            ):
                assert (actual.request, actual.rows) == (request, rows)
                assert actual.last_position == last
                assert torch.equal(actual.prefix_slots, prefix_slots)
                assert torch.equal(actual.swa_indices, indices)
            assert torch.equal(
                plan.prefix_slots,
                (
                    torch.cat([p[3] for p in reference])
                    if reference
                    else torch.empty(0, dtype=torch.int64)
                ),
            )
            assert torch.equal(
                plan.clamped_positions_i32, positions.clamp_min(0).to(torch.int32)
            )
            _assert_layouts_match_reference(
                backend, plan, reference, positions, view_mode
            )


def test_canonical_swa_plan_batches_prefix_cache_slots(monkeypatch):
    """Skip empty SWA prefix lookups and batch mixed prefixes in one call."""
    backend = _backend("cpu", 4)
    tables = _multi_request_tables("cpu", 4)
    cache_slots = backend.cache_slots
    calls = []

    def tracked_cache_slots(group_id, positions, request_indices, forward_mode):
        calls.append((group_id, positions.numel()))
        return cache_slots(group_id, positions, request_indices, forward_mode)

    monkeypatch.setattr(backend, "cache_slots", tracked_cache_slots)

    # Replay-only spans have no old SWA prefix, so planning skips cache_slots.
    replay_meta = _extend(backend, tables, [16, 12], [128, 64], [16, 8], [144, 76])
    calls.clear()
    replay_plan = backend._swa_query_plan(
        replay_meta.positions,
        replay_meta.request_indices,
        ForwardMode.EXTEND,
        query_shard=None,
    )
    assert calls == []
    assert replay_plan.prefix_slots.numel() == 0

    # Fresh, replay, partial and full prefixes resolve in one batched lookup.
    mixed_meta = _extend(
        backend,
        tables,
        [8, 16, 10, 12],
        [0, 128, 40, 200],
        [0, 16, 0, 0],
        [8, 144, 50, 212],
    )
    calls.clear()
    mixed_plan = backend._swa_query_plan(
        mixed_meta.positions,
        mixed_meta.request_indices,
        ForwardMode.EXTEND,
        query_shard=None,
    )
    assert calls == [(SWA, 40 + 127)]
    assert [req.prefix_slots.numel() for req in mixed_plan.requests] == [0, 0, 40, 127]
    expected = torch.cat(
        [
            entry[3]
            for entry in _reference_swa_plan_sort(
                backend,
                mixed_meta.positions,
                backend._prefill_spans,
                ForwardMode.EXTEND,
            )
        ]
    )
    assert torch.equal(mixed_plan.prefix_slots, expected)


def _install_cpu_v41_prefill_kernels(monkeypatch):
    """Deterministic CPU stand-ins for the GPU-only V4.1 prefill kernels."""

    def pack(rows, fmt, out):
        dst = (
            torch.empty((rows.shape[0], 1024), dtype=torch.uint8)
            if out is None
            else out
        )
        dst.copy_(rows.contiguous().view(torch.uint8))
        return dst

    def unpack(packed, fmt, out):
        values = packed.contiguous().view(torch.bfloat16)
        if out is None:
            return values.clone()
        return out.copy_(values)

    def scatter(rows, cache, slots, fmt):
        live = slots >= 0
        index = slots[live].long()
        # The first 16 BF16 values fit every field's row bytes.
        cache[index // 64, index % 64, :32] = (
            rows[live, :16].contiguous().view(torch.uint8)
        )

    def gather(cache, slots, fmt, out):
        dst = (
            torch.zeros((*slots.shape, 512), dtype=torch.bfloat16)
            if out is None
            else out
        )
        dst.zero_()
        live = slots >= 0
        if live.any():
            index = slots[live].long()
            dst[live, :16] = (
                cache[index // 64, index % 64, :32].contiguous().view(torch.bfloat16)
            )
        return dst

    def prefill_indices(
        swa_indices, logical_rows, global_slots, rows, history_base, *, swa_offset
    ):
        swa_indices = torch.where(swa_indices >= 0, swa_indices + swa_offset, -1)
        selected = logical_rows[rows]
        valid = (selected >= 0) & (global_slots[rows] >= 0)
        shifted = torch.where(valid, selected + history_base[:, None], -1)
        return torch.cat((swa_indices, shifted.to(torch.int32)), dim=1)

    def attention(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        out,
        query_chunk,
        schedule,
        prefill_kv,
        prefill_indices,
        *,
        lse,
    ):
        # Each query's output is the mean of the workspace rows it selects.
        kv = prefill_kv[:, 0, :]
        result = torch.zeros_like(q) if out is None else out
        for row in range(q.shape[0]):
            index = prefill_indices[row]
            index = index[index >= 0].long()
            result[row] = (
                kv[index].float().mean(dim=0).to(q.dtype) if index.numel() else 0
            )
        return result

    monkeypatch.setattr(dsv41, "cache_pack", pack)
    monkeypatch.setattr(dsv41, "cache_unpack", unpack)
    monkeypatch.setattr(dsv41, "cache_scatter", scatter)
    monkeypatch.setattr(dsv41, "cache_gather", gather)
    monkeypatch.setattr(dsv41, "prefill_indices", prefill_indices)
    monkeypatch.setattr(dsv41, "selected_attention", attention)
    return gather, prefill_indices


def _prefill_layer(backend, meta, layer_id, q, swa, **overrides):
    """Run one BF16 prefill layer through forward_v41 on CPU."""
    kwargs = dict(
        layer_id=layer_id,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.EXTEND,
        index_q=None,
        index_weights=None,
        attn_sink=torch.zeros(q.shape[1], dtype=torch.float32),
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
        fused_decode_groups=None,
        key_rows=None,
    )
    kwargs.update(overrides)
    return backend.forward_v41(q, swa, **kwargs)


def test_prefill_layout_shares_ratio_isolates_owner_workspace_and_reuses_indices(
    monkeypatch,
):
    """Owners of one ratio share a layout but never reuse workspace histories.

    Owners 2 and 8 (both ratio 2) hold different global KV. Their layers use
    one prefill layout; owner 8 still gathers its own histories, and each
    owner's Reuse layer reuses the workspace histories and attention indices
    of its source until the forward's index scratch is released.
    """
    gather, prefill_indices = _install_cpu_v41_prefill_kernels(monkeypatch)
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [72, 70], [64, 64], [64, 64], [136, 134])
    n = meta.positions.numel()
    for owner, value in ((2, 1.5), (8, -2.5)):
        for request in range(2):
            positions = torch.arange(0, 140, 2, dtype=torch.int64)
            dsv41.cache_scatter(
                torch.full((70, 512), value, dtype=torch.bfloat16),
                backend.cache_pool.global_kv(owner),
                backend.cache_slots(
                    R2,
                    positions,
                    torch.full_like(positions, request),
                    ForwardMode.EXTEND,
                ),
                backend.global_format,
            )
    gathered, built = [], []

    def tracked_gather(cache, slots, fmt, out):
        gathered.append(cache.data_ptr())
        return gather(cache, slots, fmt, out)

    def tracked_indices(*args, swa_offset):
        built.append(args)
        return prefill_indices(*args, swa_offset=swa_offset)

    def select_first_two_rows(*args):
        rows, lengths, blocks, block_lengths = args[12]
        rows.fill_(-1)
        rows[:, :2] = torch.tensor([0, 1], dtype=rows.dtype)
        lengths.fill_(2)
        blocks.fill_(-1)
        block_lengths.zero_()

    monkeypatch.setattr(dsv41, "cache_gather", tracked_gather)
    monkeypatch.setattr(dsv41, "prefill_indices", tracked_indices)
    monkeypatch.setattr(dsv41, "index_topk", select_first_two_rows)
    q = torch.ones((n, 2, 512), dtype=torch.bfloat16)
    swa = torch.zeros((n, 512), dtype=torch.bfloat16)
    index = dict(
        index_q=torch.ones((n, 2, 128), dtype=torch.bfloat16),
        index_weights=torch.ones((n, 2), dtype=torch.bfloat16),
    )

    backend.begin_indexer_forward()
    # Replayed prefixes have no old SWA keys: only owner 2's histories gather.
    out_2 = _prefill_layer(backend, meta, 2, q, swa, **index)
    assert gathered == [backend.cache_pool.global_kv(2).data_ptr()]
    assert len(built) == 1
    out_3 = _prefill_layer(backend, meta, 3, q, swa)
    assert len(gathered) == 1 and len(built) == 1
    torch.testing.assert_close(out_3, out_2, rtol=0, atol=0)

    plan = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=None
    )
    layout = backend._prefill_layouts[(id(plan), 2)]
    out_8 = _prefill_layer(backend, meta, 8, q, swa, **index)
    assert len(backend._prefill_layouts) == 1
    assert backend._prefill_layouts[(id(plan), 2)] is layout
    assert gathered[1:] == [backend.cache_pool.global_kv(8).data_ptr()]
    assert len(built) == 2
    assert out_2[..., :16].mean() > 0 > out_8[..., :16].mean()
    out_9 = _prefill_layer(backend, meta, 9, q, swa)
    assert len(gathered) == 2 and len(built) == 2
    torch.testing.assert_close(out_9, out_8, rtol=0, atol=0)

    assert backend._prefill_indices
    backend.end_indexer_forward()
    assert not backend._prefill_indices


def test_direct_swa_prefill_matches_copied_workspace(monkeypatch):
    """Step rows written straight into the workspace match copied ones."""
    _install_cpu_v41_prefill_kernels(monkeypatch)
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [6, 5], [0, 0], [0, 0], [6, 5])
    n = meta.positions.numel()
    torch.manual_seed(17)
    q = torch.randn((n, 2, 512), dtype=torch.bfloat16)
    swa = torch.randn((n, 512), dtype=torch.bfloat16)
    direct = _prefill_layer(backend, meta, 0, q, swa)
    # A 7-row workspace splits the requests, so step rows are copied.
    budget = backend._prefill_kv_rows
    backend._prefill_kv_rows = 7
    backend._prefill_layouts.clear()
    try:
        copied = _prefill_layer(backend, meta, 0, q, swa)
    finally:
        backend._prefill_kv_rows = budget
        backend._prefill_layouts.clear()
    torch.testing.assert_close(direct, copied, rtol=0, atol=0)


def test_selection_geometry_multi_member_matches_per_member():
    """A merged index window repeats each member's page row for its rows."""
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [5, 7], [128, 64], [0, 0], [133, 71])
    source_table = meta.block_tables[R2]
    table = source_table[:, :4]
    spans = backend._prefill_spans
    geometry = backend._selection_geometry(
        meta.positions,
        meta.request_indices,
        source_table,
        table,
        2,
        0,
        12,
        ((spans[0], 5), (spans[0], 0), (spans[1], 7)),
        ForwardMode.EXTEND,
    )
    assert geometry.kernel_metadata.history_rows == (5, 7)
    width = max(1, max((s.prefix + s.count) // 2 + 63 for s in spans) // 64)
    rows = table[:, :width].masked_fill(table[:, :width] <= 0, -1)
    expected = torch.cat((rows[0:1].expand(5, -1), rows[1:2].expand(7, -1)))
    assert torch.equal(geometry.table, expected)


def test_fused_prefill_reads_plan_clamped_positions(monkeypatch):
    """Fused prefill layers read the plan's contiguous int32 positions."""
    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    meta = _extend(backend, tables, [4, 3], [0, 0], [0, 0], [4, 3])
    n = meta.positions.numel()
    seen = []

    def swa_rope_scatter(
        values,
        positions,
        rope,
        cache,
        slots,
        fmt,
        out,
        norm_weight,
        norm_eps,
        *,
        out_rows,
    ):
        if out_rows is None:
            out.copy_(values)
        else:
            source, target = out_rows
            out[target] = values[source]

    def fused(q, *args, positions_nonnegative):
        positions, num_groups = args[8], args[10]
        seen.append((positions, positions_nonnegative))
        width = q.shape[1] * q.shape[2] // num_groups
        return (
            torch.zeros((q.shape[0], num_groups, width), dtype=torch.float8_e4m3fn),
            torch.zeros((q.shape[0], num_groups, width // 128), dtype=torch.int32),
        )

    monkeypatch.setattr(dsv41, "swa_rope_scatter", swa_rope_scatter)
    monkeypatch.setattr(dsv41, "selected_attention_fp8", fused)
    q = torch.zeros((n, 64, 512), dtype=torch.bfloat16)
    swa = torch.zeros((n, 512), dtype=torch.bfloat16)
    for layer_id in (0, 1):
        _prefill_layer(
            backend,
            meta,
            layer_id,
            q,
            swa,
            swa_rope_cache=torch.zeros((256, 64), dtype=torch.float32),
            fused_decode_groups=8,
        )
    assert [nonnegative for _, nonnegative in seen] == [True, True]
    first, second = (positions for positions, _ in seen)
    assert first.dtype == torch.int32 and first.is_contiguous()
    assert first.data_ptr() == second.data_ptr()
    assert torch.equal(first, meta.positions.clamp_min(0).to(torch.int32))


def test_select_global_and_prepare_decode_cap_indexer_query_chunk_at_8192(
    monkeypatch,
):
    """Caps indexer query chunks at 8192 in extend and decode."""
    monkeypatch.setattr(dsv41, "prefill_indexer_batching_supported", lambda _: True)
    seen_chunks = []

    def spy_topk(
        q,
        weights,
        cache,
        table,
        visible,
        candidates,
        topk,
        candidate_topk,
        block_size,
        query_chunk,
        score_chunk,
        group,
        out,
        solution,
        index_metadata,
        *,
        slots=None,
    ):
        del q, weights, cache, table, visible, candidates
        del (
            topk,
            candidate_topk,
            block_size,
            score_chunk,
            group,
            solution,
            index_metadata,
        )
        seen_chunks.append(query_chunk)
        for tensor in out[:2]:
            tensor.zero_()
        out[2].zero_()
        out[3].zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return out

    monkeypatch.setattr(dsv41, "index_topk", spy_topk)
    recipe = _recipe("cpu")
    recipe.server_args.chunked_prefill_size = 16_384
    spec = replace(
        recipe.attn_config.component(DeepseekV41Config),
        max_query_tokens=16_384,
        candidate_topk=4,
    )
    recipe.attn_config = replace(
        recipe.attn_config,
        context_len=16_384,
        max_bs=1,
        max_resident_requests=1,
        components=(spec,),
    )
    pool = _pool(recipe, "cpu")
    backend = DeepseekV41AttentionBackend(recipe.attn_config, spec)
    backend.set_cache_pool(pool)
    widths = v41_table_widths(16_384, 0)
    tables = {
        gid: torch.ones((1, width), dtype=torch.int32) for gid, width in widths.items()
    }
    for tokens, expected_chunk in (
        (9_000, V41_INDEXER_MAX_QUERY_CHUNK),
        (5_000, 5_000),
    ):
        seen_chunks.clear()
        meta = _extend(backend, tables, [tokens], [64], [0], [64 + tokens])
        q = torch.zeros(tokens, 2, 128, dtype=torch.bfloat16)
        weights = torch.ones(tokens, 2, dtype=torch.bfloat16)
        # Candidate source layer (layer 20, dense Full) and Reindex (layer 24).
        backend.select_global(
            20,
            q,
            weights,
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            None,
            query_shard=None,
        )
        backend.select_global(
            24,
            q,
            weights,
            meta.positions,
            meta.request_indices,
            ForwardMode.EXTEND,
            None,
            query_shard=None,
        )
        assert seen_chunks == [expected_chunk, expected_chunk]

    # Decode selection and preparation both cap query chunks at 8192.
    meta = _extend(backend, tables, [9_000], [64], [0], [9_064])
    backend.forward_decode_metadata = meta
    seen_chunks.clear()
    backend.select_global(
        20,
        torch.zeros(9_000, 2, 128, dtype=torch.bfloat16),
        torch.ones(9_000, 2, dtype=torch.bfloat16),
        meta.positions,
        meta.request_indices,
        ForwardMode.DECODE,
        None,
        query_shard=None,
    )
    assert seen_chunks == [V41_INDEXER_MAX_QUERY_CHUNK]

    decode_chunks = []
    monkeypatch.setattr(
        dsv41,
        "prepare_index_topk",
        lambda *_args: decode_chunks.append(_args[8]),
    )
    backend.begin_indexer_forward()
    backend._prepare_decode_index(2, ForwardMode.DECODE, None, 32)
    assert decode_chunks == [V41_INDEXER_MAX_QUERY_CHUNK]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_prefill_kernel_warmup_writes_no_cache_bytes():
    """Prefill warmup leaves all cache arena bytes untouched.

    The warmup gathers invalid slots and scores zeroed scratch pages, including
    for a spec without global KV owners.
    """
    backend = _backend("cuda", 2)
    arena = backend.cache_pool.arena.buffer
    arena.fill_(0x5A)
    backend.warmup_prefill_kernels()
    recipe = _recipe("cuda")
    swa_only = DeepseekV41AttentionBackend(
        recipe.attn_config,
        replace(backend.spec, kv_owners=(-1,) * len(backend.spec.kv_owners)),
    )
    swa_only.set_cache_pool(backend.cache_pool)
    swa_only.warmup_prefill_kernels()
    torch.cuda.synchronize()
    assert not arena.ne(0x5A).any()


def _run_swa_prefill_layer0(
    backend,
    q,
    swa,
    meta,
    *,
    swa_rope_cache,
    swa_norm_weight,
    swa_norm_eps,
):
    """Run layer-0 SWA prefill forward_v41 for direct vs. indirect parity."""
    return backend.forward_v41(
        q,
        swa,
        layer_id=0,
        positions=meta.positions,
        request_indices=meta.request_indices,
        forward_mode=ForwardMode.EXTEND,
        index_q=None,
        index_weights=None,
        attn_sink=torch.zeros(2, device="cuda", dtype=torch.float32),
        softmax_scale=512**-0.5,
        index_process_group=None,
        swa_rope_cache=swa_rope_cache,
        swa_norm_weight=swa_norm_weight,
        swa_norm_eps=swa_norm_eps,
        fused_decode_groups=None,
        key_rows=None,
    )


# Exactly representable in BF16 and far outside the quantized key range, so a
# workspace row still holding it was not written by the forward.
_PREFILL_WORKSPACE_SENTINEL = 2.0**14


def _sorted_rows(rows):
    raw = rows.contiguous().view(torch.uint8).reshape(rows.shape[0], -1).cpu()
    return sorted(row.numpy().tobytes() for row in raw)


def _assert_prefill_workspace_holds(backend, expected):
    """Assert the forward wrote exactly ``expected`` key rows, in any order.

    The caller fills the workspace with the sentinel before the forward.
    """
    workspace = backend._prefill_kv
    written = workspace[workspace.ne(_PREFILL_WORKSPACE_SENTINEL).any(dim=1)]
    assert written.shape[0] == expected.shape[0]
    assert _sorted_rows(written) == _sorted_rows(expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prefill_direct_prefix_and_current_match_indirect_gathering():
    """Single-batch prefix/current direct writes match indirect gather."""
    backend = _backend("cuda", 2)
    tables = _tables("cuda")
    torch.manual_seed(71)
    fmt = backend.swa_format

    def stored(rows):
        # Keys as the cache stores and attention reads them.
        return dsv41.cache_unpack(dsv41.cache_pack(rows, fmt, None), fmt, None)

    # First populate caches with initial chunk [9, 5] (no prefixes).
    init_meta = _extend(backend, tables, [9, 5], [0, 0], [0, 0], [17, 11])
    q_init = torch.randn(14, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa_init = torch.randn(14, 512, device="cuda", dtype=torch.bfloat16)
    _run_swa_prefill_layer0(
        backend,
        q_init,
        swa_init,
        init_meta,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
    )

    # Continue both requests with prefixes [9, 5] and new lengths [8, 6].
    cont_meta = _extend(backend, tables, [8, 6], [9, 5], [0, 0], _final([8, 6], [9, 5]))
    q_cont = torch.randn(14, 2, 512, device="cuda", dtype=torch.bfloat16)
    swa_cont = torch.randn(14, 512, device="cuda", dtype=torch.bfloat16)
    stored_init, stored_cont = stored(swa_init), stored(swa_cont)

    # Compare the single-batch direct prefix gather against a forced
    # multi-batch indirect gather.
    saved_swa = backend.cache_pool.swa(0).clone()
    orig_rows = backend._prefill_kv_rows
    assert orig_rows >= 28
    backend._prefill_layouts.clear()
    backend._prefill_kv.fill_(_PREFILL_WORKSPACE_SENTINEL)
    direct_out = _run_swa_prefill_layer0(
        backend,
        q_cont,
        swa_cont,
        cont_meta,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
    )
    # The workspace holds every request's old prefix keys, read from the cache
    # before this step's rows were scattered, plus this step's keys.
    _assert_prefill_workspace_holds(backend, torch.cat((stored_init, stored_cont)))

    backend.cache_pool.swa(0).copy_(saved_swa)
    backend._prefill_layouts.clear()
    backend._prefill_kv_rows = 20  # Forces 2 batches -> generic indirect gather.
    indirect_out = _run_swa_prefill_layer0(
        backend,
        q_cont,
        swa_cont,
        cont_meta,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
    )
    torch.testing.assert_close(direct_out, indirect_out, rtol=0, atol=0)

    # A single-request continuation reads its prefix and writes its current
    # keys straight into the workspace.
    backend.cache_pool.swa(0).copy_(saved_swa)
    backend._prefill_layouts.clear()
    backend._prefill_kv_rows = orig_rows
    single_meta = _extend(backend, tables, [8], [9], [0], [17])
    backend._prefill_kv.fill_(_PREFILL_WORKSPACE_SENTINEL)
    direct_single = _run_swa_prefill_layer0(
        backend,
        q_cont[:8],
        swa_cont[:8],
        single_meta,
        swa_rope_cache=None,
        swa_norm_weight=None,
        swa_norm_eps=0.0,
    )
    _assert_prefill_workspace_holds(
        backend, torch.cat((stored_init[:9], stored_cont[:8]))
    )
    torch.testing.assert_close(direct_single, indirect_out[:8], rtol=0, atol=0)

    # Also cover swa_rope_scatter(..., direct_current_slice) with direct prefix.
    rope_cache = torch.cat(
        (torch.ones(64, 32, device="cuda"), torch.zeros(64, 32, device="cuda")), dim=1
    )
    norm_weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    backend.cache_pool.swa(0).copy_(saved_swa)
    backend._prefill_layouts.clear()
    backend._prefill_kv_rows = orig_rows
    direct_rope_out = _run_swa_prefill_layer0(
        backend,
        q_cont[:8],
        swa_cont[:8],
        single_meta,
        swa_rope_cache=rope_cache,
        swa_norm_weight=norm_weight,
        swa_norm_eps=1e-6,
    )
    direct_rope_swa = backend.cache_pool.swa(0).clone()

    backend.cache_pool.swa(0).copy_(saved_swa)
    backend._prefill_layouts.clear()
    backend._prefill_kv_rows = (
        18  # Two-request batch forces multi-batch indirect gather.
    )
    indirect_rope_meta = _extend(
        backend, tables, [8, 1], [9, 1], [0, 0], _final([8, 1], [9, 1])
    )
    indirect_rope_out = _run_swa_prefill_layer0(
        backend,
        torch.cat((q_cont[:8], q_cont[8:9]), dim=0),
        torch.cat((swa_cont[:8], swa_cont[8:9]), dim=0),
        indirect_rope_meta,
        swa_rope_cache=rope_cache,
        swa_norm_weight=norm_weight,
        swa_norm_eps=1e-6,
    )
    torch.testing.assert_close(direct_rope_out, indirect_rope_out[:8], rtol=0, atol=0)
    torch.testing.assert_close(
        backend.cache_pool.swa(0)[1:5], direct_rope_swa[1:5], rtol=0, atol=0
    )
    torch.testing.assert_close(direct_rope_swa[:1], saved_swa[:1], rtol=0, atol=0)
    torch.testing.assert_close(direct_rope_swa[5:], saved_swa[5:], rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform().is_ascend_950
    or os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires an exclusively assigned Ascend 950 memory saver",
)
def test_native_reindex_releases_forward_scratch_and_replays_after_resume():
    import gc
    import weakref

    pytest.importorskip("torch_npu_memory_saver")
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(True, device="npu")
    config = _config("npu", role="decode")
    backend = DeepseekV41AttentionBackend(config, config.component(DeepseekV41Config))
    generator = torch.Generator().manual_seed(89011)
    n, blocks = 4, 120

    def sample(*shape):
        return torch.randn(shape, generator=generator).bfloat16().npu()

    with saver.region("weights", enable_cpu_backup=True):
        cache = torch.empty((18, 64, 68), dtype=torch.uint8, device="npu")
        slots = torch.arange(18 * 64, device="npu")
        table = torch.arange(1, 17, dtype=torch.int32, device="npu").repeat(n, 1)
        positions = torch.empty(n, dtype=torch.int64, device="npu")
        requests = torch.arange(n, dtype=torch.int64, device="npu")
        candidates = torch.arange(blocks, dtype=torch.int32, device="npu").repeat(n, 1)
        queries = [sample(n, 32, 128) for _ in range(4)]
        weights = [sample(n, 32) for _ in queries]

    def update_history(cycle):
        dsv41.cache_scatter(sample(18 * 64, 128), cache, slots, "index")
        ends = ([1023, 954, 734, -1], [900, -1, 12, 620], [32, 799, -1, 121])
        positions.copy_(torch.tensor(ends[cycle]))
        if cycle:
            table[:, cycle::4] = -1
            candidates[:, cycle::5] = -1

    def select(immutable_cache):
        backend.begin_indexer_forward()
        try:
            geometry = backend._selection_geometry(
                positions,
                requests,
                table,
                table,
                1,
                0,
                n,
                None,
                ForwardMode.DECODE,
                immutable_index_k=immutable_cache,
            )
            metadata = geometry.kernel_metadata
            snapshot = weakref.ref(metadata)
            outputs = [
                dsv41.index_topk(
                    q,
                    w,
                    cache,
                    geometry.table,
                    geometry.lengths,
                    candidates,
                    32,
                    0,
                    8,
                    n,
                    64,
                    None,
                    None,
                    "deep_gemm",
                    metadata,
                )[:2]
                for q, w in zip(queries, weights, strict=True)
            ]
            del geometry, metadata
        finally:
            backend.end_indexer_forward()
        assert snapshot() is None
        return outputs

    def host(outputs):
        return tuple(t.cpu() for layer in outputs for t in layer)

    def ordinary_segments():
        gc.collect()
        torch.npu.empty_cache()
        # PTA includes managed pools in its snapshot. VMM addresses stay reserved
        # while the tags sleep, so match those segments against the saver inventory.
        blocks = [
            (int(b["ptr"], 16), int(b["ptr"], 16) + b["aligned_bytes"])
            for b in saver.stats()["blocks"]
        ]
        return [
            s
            for s in torch.npu.memory_snapshot()
            if not any(start <= s["address"] < end for start, end in blocks)
        ]

    update_history(0)
    expected = host(select(None))
    torch.testing.assert_close(host(select(cache)), expected, rtol=0, atol=0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with saver.npu_graph(
        graph,
        pool=None,
        stream=torch.npu.Stream(),
        tag="acl_graph",
        policy="discard",
        pool_scope="decode",
        auto_dispatch_capture=True,
    ):
        result = select(cache)
    addresses = [t.data_ptr() for layer in result for t in layer]
    graph.replay()
    torch.testing.assert_close(host(result), expected, rtol=0, atol=0)

    try:
        for cycle in (1, 2):
            update_history(cycle)
            expected = host(select(None))
            torch.npu.synchronize()
            saver.pause("weights")
            saver.pause("acl_graph")
            stats = saver.stats()
            assert stats["physical_bytes"] == 0
            assert not ordinary_segments()
            saver.resume()
            graph.replay()
            assert [t.data_ptr() for layer in result for t in layer] == addresses
            torch.testing.assert_close(host(result), expected, rtol=0, atol=0)
    finally:
        saver.resume()


def test_refresh_decode_metadata_dirty_block_table_tracking():
    """Incremental block-table copies keep everything outside the live region zero."""
    backend = _backend("cpu", 4)

    def make_tables(rows, r1_cols, r2_cols, swa_cols, fill):
        return {
            R1: torch.full((rows, r1_cols), fill, dtype=torch.int32),
            R2: torch.full((rows, r2_cols), fill + 1, dtype=torch.int32),
            SWA: torch.full((rows, swa_cols), fill + 2, dtype=torch.int32),
            TAIL: torch.full((rows, swa_cols), fill + 3, dtype=torch.int32),
        }

    def check_tables(bs, actual_bs, tables):
        meta = backend.query_metadata(ForwardMode.DECODE)
        for group_id, src in tables.items():
            dst = meta.block_tables[group_id]
            assert dst.shape[0] == bs
            src_cols = src.shape[1]
            if actual_bs > 0 and src_cols > 0:
                torch.testing.assert_close(
                    dst[:actual_bs, :src_cols], src[:actual_bs], rtol=0, atol=0
                )
            if src_cols < dst.shape[1]:
                assert (dst[:, src_cols:] == 0).all()
            if actual_bs < dst.shape[0]:
                assert (dst[actual_bs:, :] == 0).all()

    steps = [
        # Grow rows and columns.
        (2, 2, (4, 3, 2), 11),
        (4, 4, (6, 5, 3), 21),
        # Shrink both rows and columns (stale tail rows and columns must clear).
        (2, 1, (2, 1, 1), 31),
        # Idle refresh (actual_bs == 0 must zero previously dirty rows/cols).
        (2, 0, (1, 1, 1), 41),
        # Grow again with narrower columns than step 2 (stale cols in rows 2..3 must clear).
        (4, 3, (5, 4, 2), 51),
    ]
    for bs, actual, (c1, c2, c3), fill in steps:
        tables = make_tables(max(actual, 1), c1, c2, c3, fill)
        backend.refresh_decode_metadata(
            bs,
            actual,
            torch.arange(bs, dtype=torch.int64),
            torch.full((bs,), 64, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
            num_extends=0,
            for_graph_replay=True,
        )
        check_tables(bs, actual, tables)

    # Republishing the cache pool resets dirty tracking and reallocates clean buffers.
    backend.set_cache_pool(_pool(_recipe("cpu"), "cpu"))
    assert backend._block_table_dirty_cols == {}
    assert backend._block_table_dirty_rows == {}
    backend.init_cuda_graph_state(4, max_tokens_per_req=1, overlap_schedule_depth=1)
    tables = make_tables(2, 3, 2, 1, 71)
    backend.refresh_decode_metadata(
        2,
        2,
        torch.arange(2, dtype=torch.int64),
        torch.full((2,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables,
        num_extends=0,
        for_graph_replay=True,
    )
    check_tables(2, 2, tables)


def test_refresh_decode_metadata_compact_windowed_tracking():
    """Compact windowed decode refresh matches dense copies across transitions.

    Covers window slides, batch shrinks and grows, dense/idle transitions,
    self-alias refreshes, and cache-pool rebinds.
    """
    from tokenspeed.runtime.engine.scheduler_utils import CompactWindowTable
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        BatchBlockTables,
    )

    backend = _backend("cpu", 4)
    assert backend.compact_decode_block_table_groups() == frozenset({SWA, TAIL})
    backend.warmup_decode_kernels()

    def make_compact(rows, r1_cols, r2_cols, swa_starts, tail_starts, width, fill):
        dense = {
            R1: torch.full((rows, r1_cols), fill, dtype=torch.int32),
            R2: torch.full((rows, r2_cols), fill + 1, dtype=torch.int32),
        }
        swa_win = torch.full((rows, width), fill + 2, dtype=torch.int32)
        tail_win = torch.full((rows, width), fill + 3, dtype=torch.int32)
        swa_fc = torch.tensor(swa_starts, dtype=torch.int32)
        tail_fc = torch.tensor(tail_starts, dtype=torch.int32)
        compact = {
            SWA: CompactWindowTable(
                windows=swa_win,
                first_cols=swa_fc,
                columns=max(swa_starts) + width if swa_starts else width,
            ),
            TAIL: CompactWindowTable(
                windows=tail_win,
                first_cols=tail_fc,
                columns=max(tail_starts) + width if tail_starts else width,
            ),
        }
        spans = {
            gid: np.zeros((rows, 2), dtype=np.int32) for gid in (R1, R2, SWA, TAIL)
        }
        return BatchBlockTables(dense, spans, compact)

    def check_compact(bs, actual_bs, bt):
        meta = backend.query_metadata(ForwardMode.DECODE)
        for gid in (R1, R2):
            dst = meta.block_tables[gid]
            src = bt[gid]
            assert dst.shape[0] == bs
            if actual_bs > 0:
                torch.testing.assert_close(
                    dst[:actual_bs, : src.shape[1]], src[:actual_bs], rtol=0, atol=0
                )
            if src.shape[1] < dst.shape[1]:
                assert (dst[:, src.shape[1] :] == 0).all()
            if actual_bs < bs:
                assert (dst[actual_bs:, :] == 0).all()
        for gid in (SWA, TAIL):
            dst = meta.block_tables[gid]
            cw = bt.compact_windows[gid]
            expected = torch.zeros_like(dst)
            for r in range(actual_bs):
                s = int(cw.first_cols[r].item())
                w = cw.windows.shape[1]
                expected[r, s : s + w] = cw.windows[r]
            torch.testing.assert_close(dst, expected, rtol=0, atol=0)

    # 1. Compact write at high columns for 4 rows.
    bt1 = make_compact(4, 3, 2, [1, 2, 4, 5], [10, 40, 80, 120], 3, 11)
    backend.refresh_decode_metadata(
        4,
        4,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=bt1,
        num_extends=0,
        for_graph_replay=True,
    )
    check_compact(4, 4, bt1)

    # 2. Shrink bs to 2 and slide windows; rows 2..3 keep tracked dirty spans.
    bt2 = make_compact(2, 2, 1, [3, 6], [12, 50], 2, 21)
    backend.refresh_decode_metadata(
        2,
        1,
        torch.arange(2, dtype=torch.int64),
        torch.full((2,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=bt2,
        num_extends=0,
        for_graph_replay=True,
    )
    check_compact(2, 1, bt2)

    # 3. Grow bs back to 4; stale high columns from step 1 in rows 2..3 clear.
    bt3 = make_compact(4, 2, 2, [0, 1, 2, 3], [0, 4, 8, 12], 2, 31)
    backend.refresh_decode_metadata(
        4,
        3,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=bt3,
        num_extends=0,
        for_graph_replay=True,
    )
    check_compact(4, 3, bt3)

    # 4. Self-alias refresh (packed target) preserves compact rows.
    meta_before = {
        gid: t.clone()
        for gid, t in backend.query_metadata(ForwardMode.DECODE).block_tables.items()
    }
    backend.refresh_decode_metadata(
        4,
        4,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=backend.query_metadata(ForwardMode.DECODE).block_tables,
        num_extends=0,
        for_graph_replay=True,
    )
    for gid, expected in meta_before.items():
        torch.testing.assert_close(
            backend.query_metadata(ForwardMode.DECODE).block_tables[gid],
            expected,
            rtol=0,
            atol=0,
        )

    # 5. Transition compact -> dense idle clears all tracked spans.
    dense_idle = {
        gid: torch.zeros((4, 1), dtype=torch.int32) for gid in (R1, R2, SWA, TAIL)
    }
    backend.refresh_decode_metadata(
        4,
        0,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=dense_idle,
        num_extends=0,
        for_graph_replay=True,
    )
    for gid in (R1, R2, SWA, TAIL):
        assert (backend.query_metadata(ForwardMode.DECODE).block_tables[gid] == 0).all()

    # 6. Transition dense (live) -> compact clears dense rectangle first.
    dense_live = {
        gid: torch.full((4, 5), 77, dtype=torch.int32) for gid in (R1, R2, SWA, TAIL)
    }
    backend.refresh_decode_metadata(
        4,
        4,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=dense_live,
        num_extends=0,
        for_graph_replay=True,
    )
    bt6 = make_compact(4, 2, 2, [2, 3, 4, 5], [20, 30, 40, 50], 2, 51)
    backend.refresh_decode_metadata(
        4,
        4,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 64, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=bt6,
        num_extends=0,
        for_graph_replay=True,
    )
    check_compact(4, 4, bt6)

    # 6b. A partial alias of the persistent decode table is rejected explicitly.
    partial_alias = {
        gid: tbl[:2] for gid, tbl in backend._decode_buffers.block_tables.items()
    }
    with pytest.raises(ValueError, match="aliases persistent decode storage"):
        backend.refresh_decode_metadata(
            4,
            2,
            torch.arange(4, dtype=torch.int64),
            torch.full((4,), 64, dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            block_tables=partial_alias,
            num_extends=0,
            for_graph_replay=True,
        )

    # 7. Pool rebind clears windowed dirty tracking cleanly.
    backend.set_cache_pool(_pool(_recipe("cpu"), "cpu"))
    assert backend._windowed_dirty_spans == {}
    assert backend._windowed_dirty == {}


@pytest.mark.parametrize("rank", [0, 1, 7])
def test_sharded_prefill_plan_retains_identity_and_refreshes_addresses(rank):
    from tokenspeed.runtime.execution.query_shard import QueryShardPlan

    backend = _backend("cpu", 2)
    tables = _tables("cpu")
    shard = QueryShardPlan.from_forward(
        total_tokens=4, input_lengths=[4], size=8, rank=rank, device="cpu"
    )
    meta = _extend(backend, tables, [4], [128], [0], [132])
    first = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=shard
    )
    assert (
        backend._swa_query_plan(
            meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=shard
        )
        is first
    )
    torch.testing.assert_close(first.positions, meta.positions[shard.local_row_ids])
    # Empty owners retain request histories so all ranks join KVP collectives.
    assert len(first.requests) == 1
    assert first.requests[0].current_rows == slice(0, 4)
    other_shard = QueryShardPlan.from_forward(
        total_tokens=4, input_lengths=[4], size=8, rank=(rank + 1) % 8, device="cpu"
    )
    other = backend._swa_query_plan(
        meta.positions,
        meta.request_indices,
        ForwardMode.EXTEND,
        query_shard=other_shard,
    )
    assert other is not first
    torch.testing.assert_close(
        other.positions, meta.positions[other_shard.local_row_ids]
    )
    old_slots = first.requests[0].prefix_slots.clone()
    tables[SWA][0, :2] = torch.tensor([3, 4])
    meta = _extend(backend, tables, [4], [128], [0], [132])
    refreshed = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=shard
    )
    assert refreshed is not first
    assert not torch.equal(old_slots, refreshed.requests[0].prefix_slots)
    backend.end_indexer_forward()
    assert not backend._sharded_swa_plans
    after_end = backend._swa_query_plan(
        meta.positions, meta.request_indices, ForwardMode.EXTEND, query_shard=shard
    )
    assert after_end is not refreshed


class _SlotForwardOp:
    """Minimal forward-op stand-in for incremental slot-table tests."""

    def __init__(self, slots, windows, spans) -> None:
        self.request_pool_indices = slots
        self._windows = windows
        self._spans = spans

    def block_table_windows(self):
        return self._windows

    def block_table_spans(self):
        return self._spans


def test_refresh_decode_metadata_incremental_slot_tables():
    """Verify incremental slot-indexed global tables match dense copies.

    Covers initial uploads, steady-state appends, CoW mutation of the last
    page, slot reuse under a new admission, retraction restore with replaced
    pages, batch shrink/idle/regrow transitions, and cache-pool rebinds.
    """
    from tokenspeed.runtime.engine.scheduler_utils import CompactWindowTable
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        BatchBlockTables,
    )

    backend = _backend("cpu", 4)
    backend.init_incremental_slot_tables(12)
    backend.warmup_decode_kernels()

    def run_step(bs, slots, adms, r1_rows, r1_pages, r2_rows, r2_pages):
        actual_bs = len(slots)
        r1_arr = np.asarray(r1_rows, dtype=np.int32)
        r2_arr = np.asarray(r2_rows, dtype=np.int32)
        op = _SlotForwardOp(
            slots=slots,
            windows={
                R1: (r1_arr, r1_arr.shape[1]),
                R2: (r2_arr, r2_arr.shape[1]),
            },
            spans={
                R1: np.stack(
                    (
                        np.zeros(actual_bs, dtype=np.int32),
                        np.asarray(r1_pages, np.int32),
                    ),
                    axis=1,
                ),
                R2: np.stack(
                    (
                        np.zeros(actual_bs, dtype=np.int32),
                        np.asarray(r2_pages, np.int32),
                    ),
                    axis=1,
                ),
            },
        )
        slot_tables = backend.prepare_incremental_decode_tables(op, adms)
        compact = {
            SWA: CompactWindowTable(
                windows=torch.ones((actual_bs, 2), dtype=torch.int32),
                first_cols=torch.zeros((actual_bs,), dtype=torch.int32),
                columns=2,
            ),
            TAIL: CompactWindowTable(
                windows=torch.ones((actual_bs, 2), dtype=torch.int32),
                first_cols=torch.zeros((actual_bs,), dtype=torch.int32),
                columns=2,
            ),
        }
        spans = {
            gid: np.zeros((actual_bs, 2), dtype=np.int32) for gid in (R1, R2, SWA, TAIL)
        }
        bt = BatchBlockTables({}, spans, compact, slot_tables)
        req_slots = torch.tensor(
            list(slots) + [0] * (bs - actual_bs), dtype=torch.int64
        )
        seq_lens = torch.full((bs,), 64, dtype=torch.int32)
        backend.refresh_decode_metadata(
            bs,
            actual_bs,
            req_slots,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=bt,
            num_extends=0,
            for_graph_replay=True,
        )
        meta = backend.query_metadata(ForwardMode.DECODE)
        for gid, arr, pages in (
            (R1, r1_arr, r1_pages),
            (R2, r2_arr, r2_pages),
        ):
            dst = meta.block_tables[gid]
            expected = torch.zeros_like(dst)
            for r in range(actual_bs):
                p = pages[r]
                if p > 0:
                    expected[r, :p] = torch.from_numpy(arr[r, :p])
                if p < arr.shape[1]:
                    expected[r, p : arr.shape[1]] = -1
            torch.testing.assert_close(dst, expected, rtol=0, atol=0)

    # 1. Initial upload for 3 slots with ragged lengths.
    run_step(
        bs=4,
        slots=[2, 7, 5],
        adms=[10, 11, 12],
        r1_rows=[[1, 2, 3, -1], [4, 5, 6, 7], [8, 9, -1, -1]],
        r1_pages=[3, 4, 2],
        r2_rows=[[21, 22, -1], [23, 24, 25], [26, -1, -1]],
        r2_pages=[2, 3, 1],
    )

    # 2. Steady-state decode: slot 2 appends a page, slot 7 mutates its last
    # page via CoW split, slot 5 is unchanged.
    run_step(
        bs=4,
        slots=[2, 7, 5],
        adms=[10, 11, 12],
        r1_rows=[[1, 2, 3, 30], [4, 5, 6, 70], [8, 9, -1, -1]],
        r1_pages=[4, 4, 2],
        r2_rows=[[21, 22, 29], [23, 24, 250], [26, -1, -1]],
        r2_pages=[3, 3, 1],
    )

    # 2b. Interior page relocation (e.g., compaction SwapInFreshBlock) with
    # unchanged admission_id and unchanged first/last pages must re-upload
    # from the first differing interior column without import_slot_state.
    run_step(
        bs=4,
        slots=[2, 7, 5],
        adms=[10, 11, 12],
        r1_rows=[[1, 200, 3, 30], [4, 5, 600, 70], [8, 9, -1, -1]],
        r1_pages=[4, 4, 2],
        r2_rows=[[21, 222, 29], [23, 240, 250], [26, -1, -1]],
        r2_pages=[3, 3, 1],
    )

    # 3. Reuse slot 5 under a new admission (full upload) and shrink bs=2.
    run_step(
        bs=2,
        slots=[5, 2],
        adms=[99, 10],
        r1_rows=[[50, 51, 52, -1], [1, 200, 3, 30]],
        r1_pages=[3, 4],
        r2_rows=[[60, 61, -1], [21, 222, 29]],
        r2_pages=[2, 3],
    )

    # 4. Retraction restore on slot 2 with the same admission_id but freshly
    # allocated pages: import_slot_state forces a full re-upload.
    backend.import_slot_state(
        2, torch.empty((0,), dtype=torch.uint8), None, admission_id=10
    )
    run_step(
        bs=4,
        slots=[2],
        adms=[10],
        r1_rows=[[1, 200, 300, 30]],
        r1_pages=[4],
        r2_rows=[[21, 220, 29]],
        r2_pages=[3],
    )

    # 5. Cache-pool rebind clears slot tables and host mirrors cleanly.
    backend.set_cache_pool(_pool(_recipe("cpu"), "cpu"))
    op_after_rebind = _SlotForwardOp(
        slots=[2],
        windows={
            R1: (np.array([[1, 2]], dtype=np.int32), 2),
            R2: (np.array([[3, 4]], dtype=np.int32), 2),
        },
        spans={
            R1: np.array([[0, 2]], dtype=np.int32),
            R2: np.array([[0, 2]], dtype=np.int32),
        },
    )
    assert backend.prepare_incremental_decode_tables(op_after_rebind, [10]) == {}


def test_executor_incremental_slot_table_wiring_and_draft_guard():
    """Verify ModelExecutor slot-table wiring and distinct-drafter guard."""
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
    from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
        build_managed_cache_metadata,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    backend = _backend("cpu", 4)
    backend.init_incremental_slot_tables(12)

    contract = backend.cache_pool.arena.runtime_contract
    memory_saver = TorchMemorySaverAdapter.create(False, device="cpu")

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.attn_backend = backend
    executor.draft_attn_backend = None
    executor._cache_runtime_contract = contract

    r1_arr = np.array([[1, 2, 3, -1], [4, 5, 6, 7]], dtype=np.int32)
    r2_arr = np.array([[11, 12, -1], [13, 14, 15]], dtype=np.int32)
    swa_arr = np.array([[21, 22], [23, 24]], dtype=np.int32)
    tail_arr = np.array([[31, 32], [33, 34]], dtype=np.int32)
    op = _SlotForwardOp(
        slots=[2, 5],
        windows={
            R1: (r1_arr, 4),
            R2: (r2_arr, 3),
            SWA: (swa_arr, 2),
            TAIL: (tail_arr, 2),
        },
        spans={
            R1: np.array([[0, 3], [0, 4]], dtype=np.int32),
            R2: np.array([[0, 2], [0, 3]], dtype=np.int32),
            SWA: np.array([[0, 2], [0, 2]], dtype=np.int32),
            TAIL: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )

    # Distinct draft backend returns before touching host mirrors and falls
    # back to dense tables for global groups.
    executor.draft_attn_backend = CachePoolBinding()
    assert executor._incremental_decode_slot_tables(op, (10, 11)) is None
    for gid in (R1, R2):
        assert backend._slot_table_adm[gid][2] == -1
        assert backend._slot_table_adm[gid][5] == -1
    dense_meta = build_managed_cache_metadata(
        op,
        memory_saver_adapter=memory_saver,
        device="cpu",
        contract=contract,
        num_requests=2,
        validate_page_ids=False,
        host_tables=False,
        compact_group_ids=executor._compact_decode_group_ids(),
        slot_tables=None,
    )
    dense_bt = dense_meta.tables(active_forward_op=op)
    assert set(dense_bt) == {R1, R2, SWA, TAIL}
    assert not dense_bt.slot_tables

    # Shared or absent draft backend routes global groups to slot tables
    # and skips dense uploads for them while keeping SWA/tail compact.
    executor.draft_attn_backend = backend
    slot_tables = executor._incremental_decode_slot_tables(op, (10, 11))
    assert slot_tables is not None
    assert set(slot_tables) == {R1, R2}
    slot_meta = build_managed_cache_metadata(
        op,
        memory_saver_adapter=memory_saver,
        device="cpu",
        contract=contract,
        num_requests=2,
        validate_page_ids=False,
        host_tables=False,
        compact_group_ids=executor._compact_decode_group_ids(),
        slot_tables=slot_tables,
    )
    slot_bt = slot_meta.tables(active_forward_op=op)
    assert set(slot_bt.slot_tables) == {R1, R2}
    assert set(slot_bt.compact_windows) == {SWA, TAIL}
    assert not set(slot_bt)
    torch.testing.assert_close(
        slot_bt.slot_tables[R1].slot_table[2, :3],
        torch.tensor([1, 2, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        slot_bt.slot_tables[R2].slot_table[5, :3],
        torch.tensor([13, 14, 15], dtype=torch.int32),
    )
