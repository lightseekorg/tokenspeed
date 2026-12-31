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

"""KV cache recipe, hybrid pool, router, and dense context slot tests for Hy4-flash."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed.runtime.configs.hy4_flash_config import (  # noqa: E402
    INDEXED_ATTENTION,
    SLIDING_ATTENTION,
    HYV4FlashTextConfig,
)
from tokenspeed.runtime.execution.drafter.dfly import (  # noqa: E402
    materialize_dense_context_slots,
)
from tokenspeed.runtime.layers.attention.backends.hy4_flash import (  # noqa: E402
    Hy4FlashCacheGroupRouter,
    Hy4FlashDSABackend,
)
from tokenspeed.runtime.layers.attention.configs.hy4_flash import (  # noqa: E402
    Hy4FlashAttentionConfig,
)
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_hy4_flash import (  # noqa: E402
    HybridHy4FlashTokenToKVPool,
    _Hy4KPoolTailWorkspace,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.hy4_flash import (  # noqa: E402
    HY4_FLASH_LOGICAL_BLOCK_TOKENS,
    Hy4FlashPoolOptions,
)


def test_hy4_flash_attention_config_groups_dsa_and_swa_layers():
    cfg = HYV4FlashTextConfig(
        num_hidden_layers=6,
        num_attention_heads=32,
        swa_num_attention_heads=64,
        sliding_window=512,
        layer_types=[
            INDEXED_ATTENTION,
            INDEXED_ATTENTION,
            SLIDING_ATTENTION,
            SLIDING_ATTENTION,
            SLIDING_ATTENTION,
            INDEXED_ATTENTION,
        ],
    )
    assert cfg.dsa_layer_ids == (0, 1, 5)
    assert cfg.swa_layer_ids == (2, 3, 4)
    assert HY4_FLASH_LOGICAL_BLOCK_TOKENS == 64
    assert HY4_FLASH_LOGICAL_BLOCK_TOKENS // cfg.index_kpool == 16
    assert Hy4FlashAttentionConfig is not None


def test_hybrid_hy4_pool_index_k_views_and_tail_state():
    pool = HybridHy4FlashTokenToKVPool.__new__(HybridHy4FlashTokenToKVPool)
    pool.layer_num = 2
    pool.index_head_dim = 128
    pool.index_kpool = 4
    pool._index_k_page_size = 16
    pool._field_layer_offset = 0
    pool.layerwise_load_tracker = None

    # Layout per page: 16 rows * 128 FP8 bytes + 16 rows * 4 scale bytes = 2112 bytes
    row_bytes = 16 * 128 + 16 * 4
    buf = torch.zeros((4, 16, row_bytes // 16), dtype=torch.uint8)
    pool._index_k = [buf, None]
    pool._hy4_kpool_tail_workspace = _Hy4KPoolTailWorkspace(
        options=Hy4FlashPoolOptions(
            index_kpool=4,
            tail_extra_slots=0,
            index_head_dim=128,
            num_request_slots=8,
            dsa_layer_ids=(0,),
        ),
        token_keys=torch.randn((1, 8, 4, 128), dtype=torch.bfloat16),
        group_pos0=torch.randint(0, 100, (1, 8, 4, 3), dtype=torch.int64),
        row_by_layer={0: 0},
    )

    values, scales = pool.index_k_block_views(buf)
    assert values.shape == (4, 16, 128)
    assert values.dtype == torch.float8_e4m3fn
    assert scales.shape == (4, 16, 1)

    idx_buf, tail_keys, pos0 = pool.get_hy4_kpool_buffers(0)
    assert idx_buf is buf
    assert tail_keys.shape == (8, 4, 128)
    assert pos0.shape == (8, 4, 3)

    # SWA layer must raise loudly if index_k is requested
    with pytest.raises(ValueError, match="SWA layer 1"):
        pool.get_index_k_buffer(1)

    rows = pool.kpool_tail_slot_rows(3)
    assert len(rows) == 2
    assert rows[0].shape == (1, 4, 128)
    assert rows[1].shape == (1, 4, 3)


def test_hy4_router_shared_topk_slots_lifecycle():
    from types import SimpleNamespace

    router = Hy4FlashCacheGroupRouter.__new__(Hy4FlashCacheGroupRouter)
    router.leaves = {}
    router._hy4_shared_topk_layers = frozenset()
    router._hy4_shared_topk_slots = {}
    router._hy4_shared_prefill_topk_slots = {}
    router._offload_adapter = None
    router._sparse_topk = SimpleNamespace(write_slots={})

    t25 = torch.tensor([[0, 1, 2, -1]], dtype=torch.int32)
    p25 = torch.tensor([[3, 4, 5, -1]], dtype=torch.int32)

    # Disabled by default when DFLY is inactive: nothing is retained.
    router.record_shared_topk_slots(25, t25)
    router.record_shared_prefill_topk_slots(25, p25)
    assert router.get_shared_topk_slots(25) is None
    assert router.get_shared_prefill_topk_slots(25) is None

    # Only configured DFLY target index layers are recorded.
    router.enable_shared_topk_for_layers((25, 33))
    router.record_shared_topk_slots(25, t25)
    router.record_shared_prefill_topk_slots(25, p25)
    router.record_shared_prefill_topk_slots(29, p25)
    assert router.get_shared_topk_slots(25) is t25
    assert router.get_shared_prefill_topk_slots(25) is p25
    assert router.get_shared_topk_slots(29) is None
    assert router.get_shared_prefill_topk_slots(29) is None

    # KV release drops transient prefill tensors while keeping decode views.
    router.prepare_kv_release()
    assert router.get_shared_prefill_topk_slots(25) is None
    assert router.get_shared_topk_slots(25) is t25

    router.record_shared_prefill_topk_slots(33, p25)
    assert router.get_shared_prefill_topk_slots(33) is p25
    router.clear_shared_prefill_topk_slots_for_layer(33)
    assert router.get_shared_prefill_topk_slots(33) is None


def test_materialize_dense_context_slots_across_pages():
    page_table = torch.tensor([[3, 1, 7], [0, 5, 2]], dtype=torch.int32)
    ctx_lens = torch.tensor([6, 2], dtype=torch.int32)
    slots = materialize_dense_context_slots(
        page_table, ctx_lens, page_size=4, max_ctx_len=6
    )
    expected = torch.tensor(
        [[12, 13, 14, 15, 4, 5], [0, 1, -1, -1, -1, -1]], dtype=torch.int32
    )
    assert torch.equal(slots, expected)

    empty = materialize_dense_context_slots(
        page_table, torch.tensor([0, 0], dtype=torch.int32), page_size=4, max_ctx_len=0
    )
    assert empty.shape == (2, 0)


def test_hy4_decode_workspace_retires_and_uses_memory_saver_region():
    from contextlib import contextmanager

    from tokenspeed.runtime.models.hy4_flash import HYV4FlashCompressedIndexer

    entered: list[str] = []

    class _RecorderAdapter:
        @contextmanager
        def named_region(self, name: str):
            entered.append(name)
            yield

    indexer = HYV4FlashCompressedIndexer.__new__(HYV4FlashCompressedIndexer)
    indexer._decode_topk_workspace = None
    indexer._decode_topk_lens_workspace = None
    indexer._decode_workspace_captured = False
    indexer._retired_decode_workspaces = []

    adapter = _RecorderAdapter()
    slots4, lens4 = indexer._get_decode_workspaces(
        4, 16, torch.device("cpu"), memory_saver_adapter=adapter
    )
    assert slots4.shape == (4, 16)
    assert lens4.shape == (4,)
    assert entered == ["workspace"]
    assert indexer._retired_decode_workspaces == []

    # Shrinking must slice the existing buffer without reallocating.
    slots2, lens2 = indexer._get_decode_workspaces(
        2, 16, torch.device("cpu"), memory_saver_adapter=adapter
    )
    assert slots2.shape == (2, 16)
    assert slots2.data_ptr() == slots4.data_ptr()
    assert lens2.data_ptr() == lens4.data_ptr()
    assert entered == ["workspace"]

    # Eager growth rounds up to powers of two (5 -> capacity 8) without retaining
    # uncaptured prior buffers; 6, 7, 8 reuse that single allocation.
    slots5, lens5 = indexer._get_decode_workspaces(
        5, 16, torch.device("cpu"), memory_saver_adapter=adapter
    )
    assert slots5.shape == (5, 16)
    assert lens5.shape == (5,)
    assert entered == ["workspace", "workspace"]
    assert indexer._retired_decode_workspaces == []

    for req_tokens in (6, 7, 8):
        slots_n, lens_n = indexer._get_decode_workspaces(
            req_tokens, 16, torch.device("cpu"), memory_saver_adapter=adapter
        )
        assert slots_n.shape == (req_tokens, 16)
        assert slots_n.data_ptr() == slots5.data_ptr()
        assert lens_n.data_ptr() == lens5.data_ptr()
    assert entered == ["workspace", "workspace"]

    # Once a buffer has been referenced by a captured CUDA graph, growing must
    # retire it so graph replay pointers stay alive.
    indexer._decode_workspace_captured = True
    slots16, lens16 = indexer._get_decode_workspaces(
        9, 16, torch.device("cpu"), memory_saver_adapter=adapter
    )
    assert slots16.shape == (9, 16)
    assert lens16.shape == (9,)
    assert indexer._decode_topk_workspace.shape == (16, 16)
    assert entered == ["workspace", "workspace", "workspace"]
    assert len(indexer._retired_decode_workspaces) == 2
    assert not indexer._decode_workspace_captured


def test_dsa_validate_dense_context_uses_host_max_seq_len():
    import pytest

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    dsa = DSABackend.__new__(DSABackend)
    dsa.index_topk = 2048

    # Host-known bound avoids touching seq_lens.
    dsa._validate_dense_context(None, 2, max_seq_len=2048)
    with pytest.raises(NotImplementedError, match="index_topk"):
        dsa._validate_dense_context(None, 2, max_seq_len=2049)


def test_fp8_kv_attention_allocates_bf16_output_buffers(monkeypatch):
    """FP8 KV caches pass FP8 queries to attention kernels that return BF16 outputs."""
    from types import SimpleNamespace

    import tokenspeed.runtime.models.hy4_flash as hy4_mod

    recorded_out_dtypes: dict[str, torch.dtype] = {}

    def fake_mla_project_value(attention, weight, *, gate, out):
        assert out.dtype == attention.dtype == torch.bfloat16
        recorded_out_dtypes["mla_project_value"] = out.dtype
        return out

    monkeypatch.setattr(hy4_mod, "mla_project_value", fake_mla_project_value)
    monkeypatch.setattr(
        hy4_mod, "apply_attention_sink", lambda out, lse, sinks, inplace=True: out
    )

    attn = hy4_mod.HYV4FlashAttention.__new__(hy4_mod.HYV4FlashAttention)
    attn.layer_id = 1
    attn.num_local_heads = 2
    attn.kv_lora_rank = 4
    attn.v_head_dim = 4
    attn.qk_nope_head_dim = 4
    attn.qk_rope_head_dim = 2
    attn.qk_head_dim = 6
    attn.scaling = 0.5
    attn.learnable_sink_param = torch.zeros(2, dtype=torch.bfloat16)
    attn.w_vc = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
    attn.kv_b_proj = lambda x: (torch.zeros((x.shape[0], 16), dtype=torch.bfloat16),)
    attn.is_indexed = False
    attn.compressed_indexer = None
    attn._absorb_query = lambda q: (q, q)

    fp8_q = torch.zeros((3, 2, 6), dtype=torch.float8_e4m3fn)
    bf16_latent = torch.zeros((3, 2, 4), dtype=torch.bfloat16)
    attn.attn_mha = SimpleNamespace(
        logit_cap=0.0,
        latent_prologue=lambda *a, **kw: SimpleNamespace(
            query=fp8_q, key=fp8_q, value=fp8_q
        ),
    )
    attn.attn_mqa = SimpleNamespace(
        latent_prologue=lambda *a, **kw: SimpleNamespace(query=fp8_q),
    )

    # 1) Dense prefill allocates BF16 output even when expanded.query is FP8.
    # Mirror TRTLLMMLAChunkedPrefillMetadata (uses chunked_loop_num, not max_extend_prefix_len).
    chunk_meta = SimpleNamespace(
        cum_extend_seq_lens=torch.tensor([0, 3], dtype=torch.int32),
        max_extend_seq_len=3,
        extend_seq_lens=torch.tensor([3], dtype=torch.int32),
        chunked_loop_num=0,
    )

    class _FakeDenseLeaf:
        chunked_prefill_metadata = chunk_meta

        def forward_extend_chunked(self, *args, out, **kwargs):
            recorded_out_dtypes["dense_prefill"] = out.dtype
            return out, torch.zeros((3, 2), dtype=torch.float32)

    ctx = SimpleNamespace(bs=1, token_to_kv_pool=None, attn_backend=None)
    dense_out = attn._forward_dense_prefill(
        q=torch.zeros((3, 2, 6), dtype=torch.bfloat16),
        latent_cache=torch.zeros((3, 6), dtype=torch.bfloat16),
        positions=torch.arange(3, dtype=torch.int64),
        ctx=ctx,
        leaf=_FakeDenseLeaf(),
        slots=torch.arange(3, dtype=torch.int64),
        window_left=-1,
    )
    assert recorded_out_dtypes["dense_prefill"] == torch.bfloat16
    assert dense_out.dtype == torch.bfloat16

    # 2) Absorbed decode allocates BF16 output matching attn_latent.dtype.
    class _FakeDecodeLeaf:
        def forward_decode(self, *args, **kwargs):
            return bf16_latent

    dec_out = attn._forward_decode(
        hidden_states=torch.zeros((3, 8), dtype=torch.bfloat16),
        q_resid=torch.zeros((3, 8), dtype=torch.bfloat16),
        q=torch.zeros((3, 2, 6), dtype=torch.bfloat16),
        latent_cache=torch.zeros((3, 6), dtype=torch.bfloat16),
        positions=torch.arange(3, dtype=torch.int64),
        positions_3d=torch.zeros((3, 3), dtype=torch.int64),
        ctx=ctx,
        leaf=_FakeDecodeLeaf(),
        slots=torch.arange(3, dtype=torch.int64),
    )
    assert recorded_out_dtypes["mla_project_value"] == torch.bfloat16
    assert dec_out.dtype == torch.bfloat16

    # 3) Sparse DSA prefill allocates BF16 output matching attn_latent.dtype.
    attn.is_indexed = True
    attn.compressed_indexer = SimpleNamespace(
        select_prefill=lambda **kw: (
            torch.zeros((3, 2), dtype=torch.int32),
            torch.full((3,), 2, dtype=torch.int32),
            torch.full((1,), 3, dtype=torch.int32),
            3,
        )
    )

    class _FakeSparseLeaf:
        def forward_sparse_prefill(self, **kw):
            return bf16_latent

    sparse_out = attn._forward_dsa_prefill(
        hidden_states=torch.zeros((3, 8), dtype=torch.bfloat16),
        q_resid=torch.zeros((3, 8), dtype=torch.bfloat16),
        q=torch.zeros((3, 2, 6), dtype=torch.bfloat16),
        latent_cache=torch.zeros((3, 6), dtype=torch.bfloat16),
        positions=torch.arange(3, dtype=torch.int64),
        positions_3d=torch.zeros((3, 3), dtype=torch.int64),
        ctx=ctx,
        leaf=_FakeSparseLeaf(),
        slots=torch.arange(3, dtype=torch.int64),
    )
    assert sparse_out.dtype == torch.bfloat16


def test_hy4_pool_options_workspace_bytes_includes_per_layer_ring_pos0():
    opts = Hy4FlashPoolOptions(
        index_kpool=4,
        tail_extra_slots=6,
        index_head_dim=128,
        num_request_slots=10,
        dsa_layer_ids=(0, 3, 7),
    )
    assert opts.tail_width == 10
    expected_keys = 3 * 10 * 10 * 128 * torch.bfloat16.itemsize
    expected_pos0 = 3 * 10 * 10 * 3 * torch.int64.itemsize
    assert opts.workspace_bytes == expected_keys + expected_pos0


def test_dfly_mixed_batch_context_slot_resolution():
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.drafter.dfly import DFly

    router = Hy4FlashCacheGroupRouter.__new__(Hy4FlashCacheGroupRouter)
    router._hy4_shared_topk_layers = frozenset({0})
    router._hy4_shared_topk_slots = {}
    router._hy4_shared_prefill_topk_slots = {}

    # 1 extend (5 prefill tokens, last_row=4) + 1 decode (verify_width=2, global rows 5..6, last_row=6).
    prefill_slots = torch.arange(5 * 4, dtype=torch.int32).view(5, 4)
    decode_slots = torch.tensor([[100, 101, -1], [200, 201, 202]], dtype=torch.int32)
    router.record_shared_prefill_topk_slots(0, prefill_slots)
    router.record_shared_topk_slots(0, decode_slots)

    drafter = DFly.__new__(DFly)
    drafter.verify_width = 2
    drafter.target_index_layers = (0,)
    drafter.target_index_topk = 4

    base_ctx = SimpleNamespace(
        attn_backend=router,
        bs=2,
        num_extends=1,
        input_num_tokens=7,
        output_layout=SimpleNamespace(num_prefill_outputs=1),
    )
    last_rows = torch.tensor([4, 6], dtype=torch.int64)
    ctx_lens = torch.tensor([5, 10], dtype=torch.int32)

    slots_list, lens_list = drafter._resolve_context_slots_per_layer(
        base_ctx, last_rows, ctx_lens
    )
    assert len(slots_list) == 1
    assert slots_list[0].shape == (2, 4)
    assert torch.equal(slots_list[0][0], prefill_slots[4])
    assert torch.equal(
        slots_list[0][1], torch.tensor([200, 201, 202, -1], dtype=torch.int32)
    )
    assert torch.equal(lens_list[0], torch.tensor([4, 3], dtype=torch.int32))
    # Transient prefill top-k slots are cleared immediately after consumption.
    assert router.get_shared_prefill_topk_slots(0) is None
    assert router.get_shared_topk_slots(0) is decode_slots


def test_engram_inputs_normalize_hash_multimodal_pad_values():
    from types import SimpleNamespace

    from tokenspeed.runtime.models.hy4_flash_engram import build_hy4_engram_inputs
    from tokenspeed.runtime.multimodal.inputs import (
        _MM_PAD_BASE,
        _MM_PAD_HASH_SLOTS,
    )

    cfg = SimpleNamespace(
        engram_pad_id=0,
        engram_max_ngram_size=3,
        image_token_id=120120,
        video_token_id=120122,
    )
    img_hash = _MM_PAD_BASE + 123
    vid_hash = _MM_PAD_BASE + _MM_PAD_HASH_SLOTS + 456
    audio_hash = _MM_PAD_BASE + 2 * _MM_PAD_HASH_SLOTS + 789
    raw_ids = torch.tensor(
        [10, img_hash, 11, vid_hash, 12, audio_hash], dtype=torch.int64
    )
    positions = torch.arange(raw_ids.shape[0], dtype=torch.int64)

    ngram_tokens, engram_mask = build_hy4_engram_inputs(raw_ids, positions, config=cfg)
    assert engram_mask.tolist() == [True, False, True, False, True, False]
    # Caller input_ids is untouched; n-gram lookbacks see canonical HF placeholder IDs.
    assert raw_ids[1].item() == img_hash
    assert ngram_tokens[2].tolist() == [11, 120120, 10]
    assert ngram_tokens[4].tolist() == [12, 120122, 11]


def test_hybrid_hy4_pool_splits_unequal_dsa_and_swa_rope_widths_at_kv_lora_rank():
    from types import SimpleNamespace

    pool = HybridHy4FlashTokenToKVPool.__new__(HybridHy4FlashTokenToKVPool)
    pool.kv_lora_rank = 512
    pool.qk_rope_head_dim = 64
    pool.dtype = torch.bfloat16
    pool.store_dtype = torch.bfloat16
    pool.quant_method = "none"
    pool.layerwise_load_tracker = None
    pool.kv_buffer = [
        torch.zeros((2, 4, 512 + 64), dtype=torch.bfloat16),
        torch.zeros((2, 4, 512 + 128), dtype=torch.bfloat16),
    ]

    loc = torch.tensor([1, 5], dtype=torch.int64)
    dsa_rows = torch.randn(2, 576, dtype=torch.bfloat16)
    swa_rows = torch.randn(2, 640, dtype=torch.bfloat16)
    dsa_layer = SimpleNamespace(layer_id=0)
    swa_layer = SimpleNamespace(layer_id=1)

    pool.set_kv_buffer(dsa_layer, loc, dsa_rows, dsa_rows)
    pool.set_kv_buffer(swa_layer, loc, swa_rows, swa_rows)

    assert pool.get_value_buffer(0).shape == (2, 4, 512)
    assert pool.get_value_buffer(1).shape == (2, 4, 512)

    dsa_nope, dsa_rope = pool.get_mla_kv_buffer(dsa_layer, loc)
    swa_nope, swa_rope = pool.get_mla_kv_buffer(swa_layer, loc)
    assert (dsa_nope.shape, dsa_rope.shape) == ((2, 1, 512), (2, 1, 64))
    assert (swa_nope.shape, swa_rope.shape) == ((2, 1, 512), (2, 1, 128))
    torch.testing.assert_close(dsa_nope.squeeze(1), dsa_rows[:, :512])
    torch.testing.assert_close(dsa_rope.squeeze(1), dsa_rows[:, 512:])
    torch.testing.assert_close(swa_nope.squeeze(1), swa_rows[:, :512])
    torch.testing.assert_close(swa_rope.squeeze(1), swa_rows[:, 512:])


def test_hy4_kpool_sparse_selection_reserves_current_group_and_caps_at_index_topk():
    from tokenspeed_kernel.ops.attention.kpool.hy4_compress import (
        hy4_expand_511_plus_current,
        hy4_kpool_decode_topk,
        hy4_quantize_and_store_index_k,
    )

    pool_size = 4
    group_topk = 512
    index_topk = group_topk * pool_size
    index_page_size = 16
    kv_page_size = 64
    num_pools = 520
    num_index_pages = (num_pools + index_page_size - 1) // index_page_size
    num_kv_pages = (num_pools * pool_size + kv_page_size - 1) // kv_page_size

    # Allocate packed FP8+scale index cache: 16 * 128 FP8 bytes + 16 * 4 scale bytes per page.
    page_bytes = index_page_size * 128 + index_page_size * 4
    pooled_k_cache = torch.zeros(
        (num_index_pages, index_page_size, page_bytes // index_page_size),
        dtype=torch.uint8,
    )
    values_view = torch.as_strided(
        pooled_k_cache,
        (num_index_pages, index_page_size, 128),
        (page_bytes, 128, 1),
    ).view(torch.float8_e4m3fn)
    scales_view = torch.as_strided(
        pooled_k_cache,
        (num_index_pages, index_page_size, 4),
        (page_bytes, 4, 1),
        index_page_size * 128,
    ).view(torch.int32)

    # Strictly decreasing positive scores across pools 0..519 so later groups
    # (including the query's own group 512 at ctx=2052) rank worst historically.
    group_keys = torch.zeros((num_pools, 128), dtype=torch.float32)
    group_keys[:, 0] = torch.linspace(10.0, 0.1, steps=num_pools)
    hy4_quantize_and_store_index_k(
        group_keys,
        torch.arange(num_pools, dtype=torch.int64),
        values_view,
        scales_view,
    )

    index_table = torch.arange(num_index_pages, dtype=torch.int32).unsqueeze(0)
    kv_table = torch.arange(num_kv_pages, dtype=torch.int32).unsqueeze(0)
    q = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
    q[:, :, 0] = 1.0
    weights = torch.ones((1, 2), dtype=torch.float32)

    expected_counts = {2048: 2048, 2049: 2045, 2051: 2047, 2052: 2048, 2056: 2048}
    for ctx_len, expected_len in expected_counts.items():
        slots, lens = hy4_kpool_decode_topk(
            q,
            pooled_k_cache,
            weights,
            torch.tensor([ctx_len], dtype=torch.int32),
            index_table,
            kv_table,
            pool_size=pool_size,
            page_size=index_page_size,
            kv_page_size=kv_page_size,
            topk_pools=group_topk,
            softmax_scale=1.0,
        )
        assert slots.shape == (1, index_topk)
        assert int(lens[0].item()) == expected_len
        valid_slots = set(slots[0, :expected_len].tolist())
        assert (slots[0, expected_len:] == -1).all()
        # Query's own group [g_q * 4, ctx_len) must always be recalled unconditionally.
        g_q = (ctx_len - 1) // pool_size
        own_group_slots = set(range(g_q * pool_size, ctx_len))
        assert own_group_slots.issubset(valid_slots)
        if ctx_len > index_topk:
            # Top-511 historical pools are pools 0..510 -> raw slots 0..2043.
            assert valid_slots == set(range(2044)) | own_group_slots

    # Also verify two-stage drop-worst compaction from an unordered 512-pool candidate list.
    shuffled_cands = torch.randperm(512, dtype=torch.int32).unsqueeze(0)
    slots_2056, lens_2056 = hy4_expand_511_plus_current(
        q,
        pooled_k_cache,
        weights,
        shuffled_cands,
        torch.tensor([2056], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        index_table,
        kv_table,
        pool_size=pool_size,
        page_size=index_page_size,
        kv_page_size=kv_page_size,
        group_topk=group_topk,
    )
    assert int(lens_2056[0].item()) == 2048
    assert set(slots_2056[0].tolist()) == set(range(2044)) | set(range(2052, 2056))

    # Increasing scores where the highest-scoring closed pools lie beyond pool 511
    # (pools 512 and 513 at ctx=2060 -> hist_pools=514; pool 0 ranks lowest and drops).
    inc_keys = torch.zeros((num_pools, 128), dtype=torch.float32)
    inc_keys[:, 0] = torch.linspace(0.1, 10.0, steps=num_pools)
    hy4_quantize_and_store_index_k(
        inc_keys,
        torch.arange(num_pools, dtype=torch.int64),
        values_view,
        scales_view,
    )
    slots_inc, lens_inc = hy4_expand_511_plus_current(
        q,
        pooled_k_cache,
        weights,
        None,
        torch.tensor([2060], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        index_table,
        kv_table,
        pool_size=pool_size,
        page_size=index_page_size,
        kv_page_size=kv_page_size,
        group_topk=group_topk,
    )
    assert int(lens_inc[0].item()) == 2048
    # Pools 0..2 drop (lowest 3 of 0..513); pools 3..513 (raw slots 12..2055) plus
    # current group 514 (raw slots 2056..2059) are all recalled -> 12..2059.
    assert set(slots_inc[0].tolist()) == set(range(12, 2060))

    # Non-unit column stride on out or non-unit stride on lens_out must be rejected.
    strided_out = torch.empty((1, index_topk * 2), dtype=torch.int32)[:, ::2]
    with pytest.raises(ValueError, match="row-contiguous"):
        hy4_expand_511_plus_current(
            q,
            pooled_k_cache,
            weights,
            None,
            torch.tensor([2060], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            index_table,
            kv_table,
            pool_size=pool_size,
            page_size=index_page_size,
            kv_page_size=kv_page_size,
            group_topk=group_topk,
            out=strided_out,
        )
    strided_lens = torch.empty((2,), dtype=torch.int32)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        hy4_expand_511_plus_current(
            q,
            pooled_k_cache,
            weights,
            None,
            torch.tensor([2060], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            index_table,
            kv_table,
            pool_size=pool_size,
            page_size=index_page_size,
            kv_page_size=kv_page_size,
            group_topk=group_topk,
            lens_out=strided_lens,
        )

    if torch.cuda.is_available():
        q_cuda = q.cuda()
        cache_cuda = pooled_k_cache.cuda()
        weights_cuda = weights.cuda()
        causal_cuda = torch.tensor([2060], dtype=torch.int32, device="cuda")
        req_cuda = torch.tensor([0], dtype=torch.int32, device="cuda")
        index_table_cuda = index_table.cuda()
        kv_table_cuda = kv_table.cuda()
        out_cuda = torch.empty((1, index_topk), dtype=torch.int32, device="cuda")
        lens_cuda = torch.empty((1,), dtype=torch.int32, device="cuda")

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            hy4_expand_511_plus_current(
                q_cuda,
                cache_cuda,
                weights_cuda,
                None,
                causal_cuda,
                req_cuda,
                index_table_cuda,
                kv_table_cuda,
                pool_size=pool_size,
                page_size=index_page_size,
                kv_page_size=kv_page_size,
                group_topk=group_topk,
                out=out_cuda,
                lens_out=lens_cuda,
            )
        capture_stream.synchronize()
        assert int(lens_cuda[0].item()) == 2048
        assert set(out_cuda[0].tolist()) == set(range(12, 2060))

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            hy4_expand_511_plus_current(
                q_cuda,
                cache_cuda,
                weights_cuda,
                None,
                causal_cuda,
                req_cuda,
                index_table_cuda,
                kv_table_cuda,
                pool_size=pool_size,
                page_size=index_page_size,
                kv_page_size=kv_page_size,
                group_topk=group_topk,
                out=out_cuda,
                lens_out=lens_cuda,
            )
        with torch.cuda.stream(capture_stream):
            out_cuda.fill_(-1)
            lens_cuda.zero_()
            graph.replay()
        capture_stream.synchronize()
        assert int(lens_cuda[0].item()) == 2048
        assert set(out_cuda[0].tolist()) == set(range(12, 2060))


def test_hy4_dsa_backend_skips_live_seq_len_sync_when_bounded_topk_active(monkeypatch):
    from types import SimpleNamespace

    from tokenspeed_kernel.ops.attention.dsa import cuda as dsa_cuda
    from tokenspeed_kernel.ops.attention.dsa import gvr_topk
    from tokenspeed_kernel.ops.attention.kpool import hy4_compress

    from tokenspeed.runtime.layers.attention import backends as attn_backends
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    monkeypatch.setattr(gvr_topk, "has_gvr_topk", lambda: True)
    monkeypatch.setattr(dsa_cuda, "has_ragged_decode_topk", lambda: False)
    assert hy4_compress.hy4_decode_uses_bounded_topk(512) is True
    assert hy4_compress.hy4_decode_uses_bounded_topk(510) is False

    monkeypatch.setattr(gvr_topk, "has_gvr_topk", lambda: False)
    monkeypatch.setattr(dsa_cuda, "has_ragged_decode_topk", lambda: True)
    monkeypatch.setattr(
        hy4_compress,
        "_hy4_decode_selector",
        lambda pools: "persistent" if pools == 512 else "torch",
    )
    assert hy4_compress.hy4_decode_uses_bounded_topk(512) is True
    assert hy4_compress.hy4_decode_uses_bounded_topk(510) is False

    monkeypatch.setattr(
        DSABackend,
        "__init__",
        lambda self, *a, **kw: setattr(self, "kernel_solution", None),
    )
    monkeypatch.setattr(
        DSABackend, "init_forward_metadata", lambda self, *a, **kw: None
    )
    monkeypatch.setattr(
        DSABackend, "refresh_decode_metadata", lambda self, *a, **kw: None
    )

    class _NoSyncSeqLens:
        is_cuda = False

        def __getitem__(self, item):
            raise AssertionError(
                "seq_lens must not be sliced or synced when GVR is active"
            )

    spec = SimpleNamespace(index_topk=2048, index_kpool=4)
    monkeypatch.setattr(
        attn_backends.hy4_flash, "hy4_decode_uses_bounded_topk", lambda pools: True
    )
    gvr_leaf = Hy4FlashDSABackend(config=None, spec=spec, kernel_page_size=64)
    assert gvr_leaf._decode_uses_live_seq_bound is False

    mixed_mode = SimpleNamespace(is_mixed=lambda: True)
    gvr_leaf.decode_live_max_seq_len = 123
    gvr_leaf.init_forward_metadata(
        bs=3,
        num_extends=1,
        seq_lens=_NoSyncSeqLens(),
        page_table=torch.zeros((3, 1), dtype=torch.int32),
        forward_mode=mixed_mode,
    )
    assert gvr_leaf.decode_live_max_seq_len is None

    gvr_leaf.decode_live_max_seq_len = 123
    gvr_leaf.refresh_decode_metadata(
        bs=2,
        actual_bs=2,
        seq_lens=_NoSyncSeqLens(),
        page_table=torch.zeros((2, 1), dtype=torch.int32),
        for_graph_replay=False,
    )
    assert gvr_leaf.decode_live_max_seq_len is None

    monkeypatch.setattr(
        attn_backends.hy4_flash, "hy4_decode_uses_bounded_topk", lambda pools: False
    )
    eager_leaf = Hy4FlashDSABackend(config=None, spec=spec, kernel_page_size=64)
    assert eager_leaf._decode_uses_live_seq_bound is True

    seq_lens = torch.tensor([16, 4096, 8192], dtype=torch.int32)
    eager_leaf.init_forward_metadata(
        bs=3,
        num_extends=1,
        seq_lens=seq_lens,
        page_table=torch.zeros((3, 1), dtype=torch.int32),
        forward_mode=mixed_mode,
    )
    assert eager_leaf.decode_live_max_seq_len == 8192

    eager_leaf.refresh_decode_metadata(
        bs=3,
        actual_bs=2,
        seq_lens=seq_lens,
        page_table=torch.zeros((3, 1), dtype=torch.int32),
        num_extends=1,
        for_graph_replay=False,
    )
    assert eager_leaf.decode_live_max_seq_len == 4096

    eager_leaf.refresh_decode_metadata(
        bs=3,
        actual_bs=2,
        seq_lens=seq_lens,
        page_table=torch.zeros((3, 1), dtype=torch.int32),
        num_extends=1,
        for_graph_replay=True,
    )
    assert eager_leaf.decode_live_max_seq_len is None
    assert eager_leaf.kernel_solution == "triton"


def test_strided_two_page_cpu_mla_kv_buffer_roundtrip_and_pool_indices_validation():
    from types import SimpleNamespace

    from tokenspeed_kernel.ops.attention.kpool.hy4_compress import (
        hy4_expand_511_plus_current,
    )

    # 1) Multi-page strided CPU arena with non-contiguous page gap preserves writes.
    pool = HybridHy4FlashTokenToKVPool.__new__(HybridHy4FlashTokenToKVPool)
    pool.kv_lora_rank = 6
    pool.qk_rope_head_dim = 2
    pool.dtype = torch.bfloat16
    pool.store_dtype = torch.bfloat16
    pool.quant_method = "none"
    pool.layerwise_load_tracker = None

    # 2 pages, page_size=4, dim=8 (4*8=32 elements/page), embedded in 128-element pages.
    backing = torch.full((2, 128), -5.0, dtype=torch.bfloat16)
    strided_layer = backing[:, :32].as_strided((2, 4, 1, 8), (128, 8, 8, 1))
    assert not strided_layer.is_contiguous()
    pool.kv_buffer = [strided_layer]

    layer = SimpleNamespace(layer_id=0)
    # Slot 1 -> (page 0, off 1); slot 5 -> (page 1, off 1) [masked out]; slot 7 -> (page 1, off 3).
    loc = torch.tensor([1, 5, 7], dtype=torch.int32)
    k_nope = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
            [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        ],
        dtype=torch.bfloat16,
    ).unsqueeze(1)
    k_rope = torch.tensor(
        [[0.5, 1.5], [8.5, 8.5], [2.5, 3.5]], dtype=torch.bfloat16
    ).unsqueeze(1)
    mask = torch.tensor([True, False, True])

    pool.set_mla_kv_buffer(layer, loc, k_nope, k_rope, write_mask=mask)

    # Masked-out slot 5 and inter-page padding [:, 32:] remain untouched (-5.0).
    assert torch.all(strided_layer[1, 1, 0] == -5.0)
    assert torch.all(backing[:, 32:] == -5.0)

    read_nope, read_rope = pool.get_mla_kv_buffer(
        layer, torch.tensor([1, 7], dtype=torch.int32)
    )
    assert torch.equal(read_nope, k_nope[[0, 2]])
    assert torch.equal(read_rope, k_rope[[0, 2]])
    read_nope_f32, read_rope_f32 = pool.read_latent_rows(
        strided_layer, torch.tensor([1, 7], dtype=torch.int32), torch.float32
    )
    assert read_nope_f32.dtype == torch.float32
    assert torch.equal(read_nope_f32, k_nope[[0, 2]].float())
    assert torch.equal(read_rope_f32, k_rope[[0, 2]].float())

    # 2) hy4_expand_511_plus_current rejects malformed caller-supplied pool_indices.
    q = torch.zeros((2, 4, 128), dtype=torch.bfloat16)
    cache = torch.zeros((2, 16, 132), dtype=torch.uint8)
    weights = torch.ones((2, 4), dtype=torch.float32)
    causal = torch.tensor([2060, 2060], dtype=torch.int32)
    reqs = torch.tensor([0, 0], dtype=torch.int32)
    table = torch.tensor([[0, 1]], dtype=torch.int32)

    for bad_candidates in (
        torch.zeros((512,), dtype=torch.int32),  # 1D
        torch.zeros((1, 512), dtype=torch.int32),  # wrong row count
        torch.zeros((2, 511), dtype=torch.int32),  # fewer than group_topk=512 cols
    ):
        with pytest.raises(ValueError, match="pool_indices"):
            hy4_expand_511_plus_current(
                q,
                cache,
                weights,
                bad_candidates,
                causal,
                reqs,
                table,
                table,
                pool_size=4,
                page_size=16,
                kv_page_size=64,
                group_topk=512,
            )


def test_dfly_prepare_absorbed_mla_weights_uses_quant_method_block_size():
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
    from tokenspeed.runtime.models.hy4_flash_dfly import HYV4FlashDFlyAttention

    attn = HYV4FlashDFlyAttention.__new__(HYV4FlashDFlyAttention)
    torch.nn.Module.__init__(attn)
    attn.num_local_heads = 2
    attn.qk_nope_head_dim = 32
    attn.v_head_dim = 32
    attn.kv_lora_rank = 128
    attn.w_kc = None
    attn.w_vc = None

    # 2 * (32 + 32) = 128 rows, 128 cols; use 64x128 block scales so rows 0..63 and
    # rows 64..127 get distinct scale factors (2.0 vs 4.0).
    raw_fp8 = torch.ones((128, 128), dtype=torch.float32).to(torch.float8_e4m3fn)
    scale_inv = torch.tensor([[2.0], [4.0]], dtype=torch.float32)

    fp8_method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    fp8_method.block_quant = True
    fp8_method.quant_config = SimpleNamespace(weight_block_size=[64, 128])

    attn.kv_b_proj = SimpleNamespace(
        weight=raw_fp8,
        weight_scale_inv=scale_inv,
        quant_method=fp8_method,
        orig_dtype=torch.bfloat16,
    )
    attn.prepare_absorbed_mla_weights()
    assert attn.w_kc is not None and attn.w_vc is not None
    # Head 0 occupies rows 0..63 (scale 2.0), head 1 occupies rows 64..127 (scale 4.0).
    assert torch.allclose(attn.w_kc[0].float(), torch.full((32, 128), 2.0), atol=1e-2)
    assert torch.allclose(attn.w_kc[1].float(), torch.full((32, 128), 4.0), atol=1e-2)
    assert torch.allclose(attn.w_vc[1].float(), torch.full((32, 128), 4.0), atol=1e-2)

    # Unscaled or non-block FP8 kv_b_proj must raise NotImplementedError instead of
    # silently casting raw FP8 values.
    attn.kv_b_proj = SimpleNamespace(
        weight=raw_fp8,
        weight_scale_inv=None,
        quant_method=None,
        orig_dtype=torch.bfloat16,
    )
    with pytest.raises(NotImplementedError, match="block-FP8 kv_b_proj"):
        attn.prepare_absorbed_mla_weights()


def test_compressed_indexer_select_prefill_uses_sparse_path_for_cached_prefixes():
    """Short cached prefills must not take the dense shortcut (no prefix loops)."""
    from types import SimpleNamespace

    from tokenspeed.runtime.models.hy4_flash import HYV4FlashCompressedIndexer

    indexer = HYV4FlashCompressedIndexer.__new__(HYV4FlashCompressedIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.layer_id = 0
    indexer.index_topk = 2048
    indexer.index_kpool = 4
    indexer.group_topk = 512
    indexer._project_token_keys = lambda h: h
    indexer.write_prefill_cache = lambda **kw: None
    indexer._project_queries_and_weights = lambda h, q_resid, pos: (
        torch.zeros((h.shape[0], 4, 128), dtype=torch.bfloat16),
        torch.ones((h.shape[0], 4), dtype=torch.float32),
    )

    hidden = torch.zeros((1, 16), dtype=torch.bfloat16)
    positions_3d = torch.zeros((3, 1), dtype=torch.int64)
    index_cache = torch.zeros((4, 16, 132), dtype=torch.uint8)
    history_table = torch.tensor([[3, 1]], dtype=torch.int32)
    ctx = SimpleNamespace(
        num_extends=1,
        token_to_kv_pool=SimpleNamespace(
            arena=SimpleNamespace(kv_page_size=64),
            get_index_k_buffer=lambda layer_id: index_cache,
        ),
    )

    # 1) Uncached short prefill (prefix=0, extend=65 <= 2048) takes dense shortcut.
    uncached_leaf = SimpleNamespace(
        chunked_prefill_metadata=SimpleNamespace(
            extend_prefix_lens_cpu=torch.tensor([0], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([65], dtype=torch.int32),
        ),
    )
    assert (
        indexer.select_prefill(
            hidden_states=hidden,
            q_resid=hidden,
            positions_3d=positions_3d,
            ctx=ctx,
            dsa_leaf=uncached_leaf,
        )
        is None
    )

    # 2) Cached short prefill (prefix=64, extend=1 => total 65 <= 2048) must stay
    # on the sparse path so all 64 cached prefix slots plus the new token are read.
    shared_plan = SimpleNamespace(
        req_ids=torch.tensor([0], dtype=torch.int32),
        causal_lens=torch.tensor([65], dtype=torch.int32),
        pool_workspace_slots=torch.zeros((1, 2), dtype=torch.int32),
        row_starts=torch.tensor([0], dtype=torch.int32),
    )
    cached_leaf = SimpleNamespace(
        chunked_prefill_metadata=SimpleNamespace(
            extend_prefix_lens_cpu=torch.tensor([64], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([1], dtype=torch.int32),
        ),
        require_kpool_runtime=lambda: SimpleNamespace(prefill_plan=shared_plan),
        kpool_prefill_page_table=lambda num_extends: history_table,
    )
    result = indexer.select_prefill(
        hidden_states=hidden,
        q_resid=hidden,
        positions_3d=positions_3d,
        ctx=ctx,
        dsa_leaf=cached_leaf,
    )
    assert result is not None
    selected_slots, selected_lens, kv_seq_lens, max_seq_len = result
    assert max_seq_len == 65
    assert int(kv_seq_lens[0].item()) == 65
    assert int(selected_lens[0].item()) == 65
    expected_slots = list(range(3 * 64, 4 * 64)) + [1 * 64]
    assert selected_slots[0, :65].tolist() == expected_slots


def test_dsa_row_sharded_prefill_rejects_attention_sinks():
    """Shared DSA sparse prefill must reject sinks on the unsupported row-sharded path."""
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    backend = DSABackend.__new__(DSABackend)
    backend.query_shard_metadata = None
    backend.history_prefill = SimpleNamespace(rows=torch.tensor([0]), groups=())
    backend._history_rows_sharded = True
    with pytest.raises(NotImplementedError, match="attention sinks"):
        backend.forward_sparse_prefill(
            q=torch.zeros((1, 4, 16)),
            layer=SimpleNamespace(logit_cap=0.0, head_dim=16, v_head_dim=16),
            token_to_kv_pool=SimpleNamespace(),
            topk_slots=torch.zeros((1, 4), dtype=torch.int32),
            topk_lens=torch.ones((1,), dtype=torch.int32),
            kv_seq_lens=None,
            max_seq_len=1,
            sinks=torch.zeros((4,)),
        )


def test_dfly_bind_target_attn_backend_configures_router_and_rejects_other_backends():
    """DFly binds shared top-k layers directly without ModelExecutor duck typing."""
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.drafter.dfly import DFly

    drafter = DFly.__new__(DFly)
    drafter.target_index_layers = (3, 7, 11)

    router = Hy4FlashCacheGroupRouter.__new__(Hy4FlashCacheGroupRouter)
    router._hy4_shared_topk_layers = frozenset()
    drafter.bind_target_attn_backend(router)
    assert router._hy4_shared_topk_layers == frozenset({3, 7, 11})

    with pytest.raises(TypeError, match="Hy4FlashCacheGroupRouter"):
        drafter.bind_target_attn_backend(SimpleNamespace())


def test_weights_only_release_forward_caches_clears_kpool_and_swa_prefill_state():
    """release_forward_caches() clears transient KPool and SWA prefill state for weights-only sleep."""
    from types import SimpleNamespace

    from tokenspeed.runtime.layers.attention.backends.hy4_flash import (
        Hy4FlashDSABackend,
        Hy4FlashSWABackend,
    )

    reset_calls = 0

    class _FakeKPoolRuntime:
        prefill_plan = object()

        def reset_forward(self) -> None:
            nonlocal reset_calls
            reset_calls += 1
            self.prefill_plan = None

    dsa_leaf = Hy4FlashDSABackend.__new__(Hy4FlashDSABackend)
    dsa_leaf.kpool_runtime = _FakeKPoolRuntime()
    dsa_leaf.release_forward_caches = lambda: None

    swa_leaf = Hy4FlashSWABackend.__new__(Hy4FlashSWABackend)
    swa_leaf.forward_prefill_metadata = SimpleNamespace(tag="prefill")
    swa_leaf.chunked_prefill_metadata = SimpleNamespace(tag="chunked")
    swa_leaf.release_forward_caches = lambda: None

    router = Hy4FlashCacheGroupRouter.__new__(Hy4FlashCacheGroupRouter)
    router.leaves = {"dsa": dsa_leaf, "swa": swa_leaf}
    router._sparse_topk = {}
    router._hy4_shared_prefill_topk_slots = {3: torch.zeros((2, 4), dtype=torch.int32)}

    router.release_forward_caches()
    assert reset_calls == 1
    assert dsa_leaf.kpool_runtime.prefill_plan is None
    assert router._hy4_shared_prefill_topk_slots == {}
    assert swa_leaf.forward_prefill_metadata is None
    assert swa_leaf.chunked_prefill_metadata is None
