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

"""NemoChonk sparse MQA kernels: packed FP8 KV prologue, 4/8-head indexer, and attention."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode_topk,
    dsa_index_candidates,
    dsa_prefill_topk,
    dsa_sparse_mqa_decode,
    dsa_sparse_mqa_prefill,
)
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    _quantize_index_query_weights_pow2_kernel,
    prefill_topk_to_global_slots,
    quantize_index_query_weights_pow2,
)
from tokenspeed_kernel.ops.attention.prologue import (
    LatentKVCache,
    PackedFP8Rows,
    latent_store,
    mla_prologue,
    packed_fp8_row_bytes,
)
from tokenspeed_kernel.ops.kvcache._triton.fp8_packed_latent import (
    _store_fp8_packed_latent_kernel,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    decode_index_k_scale,
    index_k_scale_ue8m0,
)
from tokenspeed_kernel.ops.kvcache.triton import index_k_layernorm_fp8_scatter
from utils import assert_no_triton_compile

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_HEAD_DIM = 256
_GROUP = 128
_ROW_BYTES = 528


def _ceil_pow2_f32(scale: torch.Tensor) -> torch.Tensor:
    """Plain-PyTorch ceil-pow2 of a positive FP32 tensor."""
    bits = scale.to(torch.float32).view(torch.int32)
    rounded = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    return rounded


def _reference_pack_fp8_kv(kv: torch.Tensor, *, scale_floor: float) -> torch.Tensor:
    """Plain-PyTorch packed FP8 sparse-MQA cache writer."""
    tokens, width = kv.shape
    num_groups = width // _GROUP
    x = kv.float().reshape(tokens, num_groups, _GROUP)
    amax = x.abs().amax(dim=-1).clamp_min(448.0 * float(scale_floor))
    scale = _ceil_pow2_f32(amax / 448.0)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    quant = (x * quant_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    out = torch.empty(
        (tokens, packed_fp8_row_bytes(width)), dtype=torch.uint8, device=kv.device
    )
    out[:, :width] = quant.reshape(tokens, width).view(torch.uint8)
    out[:, width:] = scale.view(torch.uint8).reshape(tokens, num_groups * 4)
    return out


def _reference_dequant_fp8_kv(
    packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode flat ``[slots, 528]`` uint8 rows into FP32 ``(K, V)`` ``[slots, 256]``."""
    slots = packed.shape[0]
    codes = packed[:, :512].view(torch.float8_e4m3fn).float().reshape(slots, 4, 128)
    scales = packed[:, 512:].view(torch.float32).reshape(slots, 4, 1)
    kv = (codes * scales).reshape(slots, 512)
    return kv[:, :256], kv[:, 256:]


def _reference_sparse_mqa_attention(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain-PyTorch FP32 sparse MQA reference over selected slots."""
    tokens, heads, head_dim = q.shape
    out = torch.zeros((tokens, heads, head_dim), dtype=torch.float32, device=q.device)
    lse = torch.full(
        (tokens, heads), -float("inf"), dtype=torch.float32, device=q.device
    )
    q_f32 = q.float()
    k_f32 = k_all.float()
    v_f32 = v_all.float()
    for t in range(tokens):
        length = int(topk_lens[t].item())
        if length <= 0:
            continue
        slots = topk_slots[t, :length]
        valid = slots >= 0
        if not valid.any():
            continue
        slots = slots[valid].long()
        k_sel = k_f32[slots]  # [S, D]
        v_sel = v_f32[slots]  # [S, D]
        logits = torch.matmul(q_f32[t], k_sel.T) * softmax_scale  # [H, S]
        lse[t] = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        out[t] = torch.matmul(probs, v_sel)
    return out.to(q.dtype), lse


def _reference_indexer_q_quant_pow2(
    q: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    amax_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain-PyTorch NemoChonk indexer query quantization."""
    vals = q.float()
    amax = vals.abs().amax(dim=-1).clamp_min(float(amax_floor))
    scale = _ceil_pow2_f32(amax / _FP8_MAX)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    q_fp8 = (
        (vals * quant_scale.unsqueeze(-1))
        .clamp(-_FP8_MAX, _FP8_MAX)
        .to(torch.float8_e4m3fn)
    )
    w_out = weights.float() * scale * float(softmax_scale)
    return q_fp8, w_out


def _reference_indexer_scores(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    index_k_cache: torch.Tensor,
    slots: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    """Reference ``sum_h w_h * relu(q_h . k)`` over packed FP8 index-K pages."""
    pages = index_k_cache.view(-1, page_size * 132)
    page_ids = slots // page_size
    offs = slots % page_size
    k_codes = pages[page_ids, : page_size * 128].view(-1, page_size, 128)[
        torch.arange(slots.numel(), device=slots.device), offs
    ]
    k_scale_words = (
        pages[page_ids, page_size * 128 :]
        .view(torch.int32)
        .view(-1, page_size)[torch.arange(slots.numel(), device=slots.device), offs]
    )
    k_scales = decode_index_k_scale(k_scale_words).float()
    k_deq = k_codes.view(torch.float8_e4m3fn).float() * k_scales.unsqueeze(-1)
    q_f32 = q_fp8.float()
    # [T, H, 128] x [K, 128]^T -> [T, H, K]
    dots = torch.einsum("thd,kd->thk", q_f32, k_deq)
    return torch.einsum("th,thk->tk", w_scaled.float(), F.relu(dots))


# ---------------------------------------------------------------------------
# 1. Packed FP8 KV writer & BF16 MTP writer through attention prologue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_floor", [0.0, 1e-6])
@pytest.mark.parametrize("paged", [False, True])
def test_packed_fp8_kv_writer_bit_exact(scale_floor: float, paged: bool) -> None:
    torch.manual_seed(7)
    device = "cuda"
    page_size = 64
    num_pages = 4
    total_slots = num_pages * page_size
    num_tokens = 19

    # Simulate a strided QKV slice: kv = qkv[:, q_size:] with q_size = 16 * 256.
    q_size = 16 * _HEAD_DIM
    qkv = torch.randn(num_tokens, q_size + 512, dtype=torch.bfloat16, device=device)
    kv = qkv[:, q_size:]
    # Edge cases: all zeros, tiny values, negative zeros, mixed magnitudes.
    kv[0].zero_()
    kv[1, :128] = 1e-7
    kv[1, 128:256] = -1e-7
    kv[2, 256:384] = -0.0
    kv[3] *= 1e3

    slots = torch.tensor(
        [
            0,
            5,
            63,
            64,
            65,
            127,
            128,
            190,
            255,
            12,
            77,
            140,
            200,
            3,
            99,
            155,
            222,
            8,
            191,
        ],
        dtype=torch.int64,
        device=device,
    )
    mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
    mask[[4, 9, 15]] = False

    sentinel = 0xA5
    if paged:
        # Non-contiguous outer page stride to test page-strided arena views.
        page_stride = page_size * _ROW_BYTES + 64
        backing = torch.full(
            (num_pages, page_stride), sentinel, dtype=torch.uint8, device=device
        )
        cache = backing[:, : page_size * _ROW_BYTES].view(
            num_pages, page_size, 1, _ROW_BYTES
        )
    else:
        backing = torch.full(
            (total_slots, 1, _ROW_BYTES), sentinel, dtype=torch.uint8, device=device
        )
        cache = backing

    target = LatentKVCache(
        kv_cache=PackedFP8Rows(cache, scale_floor=scale_floor),
        sanitize=False,
        slots=slots,
        write_mask=mask,
    )
    latent_store(kv, kv_lora_rank=512, cache=target)

    expected_rows = _reference_pack_fp8_kv(kv, scale_floor=scale_floor)
    for t in range(num_tokens):
        s = int(slots[t].item())
        actual = cache[s // page_size, s % page_size, 0] if paged else cache[s, 0]
        if mask[t]:
            assert torch.equal(actual, expected_rows[t]), f"mismatch at token {t}"
        else:
            assert torch.all(actual == sentinel), f"masked token {t} modified cache"


def test_packed_fp8_kv_writer_mla_prologue_and_no_recompile() -> None:
    torch.manual_seed(11)
    device = "cuda"
    cache = torch.full((128, 1, _ROW_BYTES), 0x5A, dtype=torch.uint8, device=device)
    q = torch.randn(32, 16, 512, dtype=torch.bfloat16, device=device)
    q_pe = q[..., 512:]
    latent = torch.randn(32, 512, dtype=torch.bfloat16, device=device)
    slots = torch.arange(32, dtype=torch.int64, device=device)

    out = mla_prologue(
        q,
        q_pe,
        latent,
        expanded=None,
        rotary=None,
        cache=LatentKVCache(PackedFP8Rows(cache, scale_floor=0.0), False, slots, None),
        solution=None,
        override=None,
    )
    assert out.query.data_ptr() == q.data_ptr()
    assert torch.equal(cache[:32, 0], _reference_pack_fp8_kv(latent, scale_floor=0.0))

    # Varying token counts and scale_floor must not recompile Triton.
    with assert_no_triton_compile(_store_fp8_packed_latent_kernel):
        for count, floor in ((1, 0.0), (5, 1e-6), (17, 0.0), (31, 1e-5)):
            latent_store(
                latent[:count],
                kv_lora_rank=512,
                cache=LatentKVCache(
                    PackedFP8Rows(cache, scale_floor=floor),
                    False,
                    slots[:count],
                    None,
                ),
            )

    # CUDA graph replay check.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph_slots = torch.arange(32, 64, dtype=torch.int64, device=device)
    graph_target = LatentKVCache(
        PackedFP8Rows(cache, scale_floor=0.0), False, graph_slots, None
    )
    with torch.cuda.stream(stream):
        for _ in range(2):
            latent_store(latent, kv_lora_rank=512, cache=graph_target)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        latent_store(latent, kv_lora_rank=512, cache=graph_target)
    latent.normal_()
    graph_slots.add_(32)
    expected = _reference_pack_fp8_kv(latent, scale_floor=0.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cache[64:96, 0], expected)


def test_packed_fp8_kv_writer_past_int32_byte_offsets() -> None:
    """Slot * 528 exceeds 2^31 bytes; int32 wrap would clobber the guard prefix."""
    torch.manual_seed(13)
    device = "cuda"
    guard = 2**31
    first_slot = (2**31 + _ROW_BYTES - 1) // _ROW_BYTES + 3
    capacity = first_slot + 3
    storage = torch.empty(
        guard + capacity * _ROW_BYTES, dtype=torch.uint8, device=device
    )
    cache = storage[guard:].view(capacity, 1, _ROW_BYTES)
    wrapped = guard + first_slot * _ROW_BYTES - 2**32
    guard_rows = storage[wrapped : wrapped + 3 * _ROW_BYTES].view(3, 1, _ROW_BYTES)
    guard_rows.fill_(0x5A)
    cache[first_slot - 1 :].fill_(0x5A)

    latent = torch.randn(3, 512, dtype=torch.bfloat16, device=device)
    slots = torch.arange(first_slot, capacity, dtype=torch.int64, device=device)
    mask = torch.tensor([True, False, True], device=device)
    target = LatentKVCache(PackedFP8Rows(cache, scale_floor=0.0), False, slots, mask)
    expected = _reference_pack_fp8_kv(latent, scale_floor=0.0)

    latent_store(latent, kv_lora_rank=512, cache=target)
    torch.cuda.synchronize()
    assert torch.equal(cache[first_slot, 0], expected[0])
    assert torch.all(cache[first_slot + 1, 0] == 0x5A)
    assert torch.equal(cache[first_slot + 2, 0], expected[2])
    assert torch.all(cache[first_slot - 1, 0] == 0x5A)
    assert torch.all(guard_rows == 0x5A)


def test_bf16_mtp_kv_writer_via_latent_store() -> None:
    torch.manual_seed(17)
    device = "cuda"
    cache = torch.zeros((64, 1, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn(11, 512, dtype=torch.bfloat16, device=device)
    slots = torch.tensor(
        [3, 7, 15, 31, 63, 0, 2, 4, 8, 16, 32], dtype=torch.int64, device=device
    )
    mask = torch.ones(11, dtype=torch.bool, device=device)
    mask[5] = False
    latent_store(
        kv,
        kv_lora_rank=512,
        cache=LatentKVCache(cache, False, slots, mask),
    )
    for t in range(11):
        s = int(slots[t].item())
        if mask[t]:
            assert torch.equal(cache[s, 0], kv[t])
        else:
            assert torch.all(cache[s, 0] == 0)


# ---------------------------------------------------------------------------
# 2. Indexer: pow2 query quant, index-K scatter, and 4/8-head DeepGEMM top-k
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pow2", [True, False])
def test_quantize_index_query_weights_head_offsets_past_int32(pow2: bool) -> None:
    """A query view with a 2**30-element head stride puts head 2 past 2**31
    elements; it quantizes as its contiguous copy does."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        quantize_index_query_weights,
    )

    device = "cuda"
    head_stride = 2**30
    storage = torch.empty(2 * head_stride + 128, dtype=torch.bfloat16, device=device)
    q = storage.as_strided((1, 3, 128), (128, head_stride, 1))
    q.copy_(torch.randn(1, 3, 128, device=device).to(torch.bfloat16))
    weights = torch.rand(1, 3, device=device)

    def quantize(query):
        if pow2:
            return quantize_index_query_weights_pow2(
                query, weights, 0.125, amax_floor=1e-4
            )
        return quantize_index_query_weights(query, weights, 0.125)

    q_fp8, scaled = quantize(q)
    want_fp8, want_scaled = quantize(q.contiguous())
    assert torch.equal(q_fp8.view(torch.uint8), want_fp8.view(torch.uint8))
    assert torch.equal(scaled, want_scaled)


@pytest.mark.parametrize("index_heads", [4, 8])
@pytest.mark.parametrize("amax_floor", [0.0, 1e-10])
def test_quantize_index_query_weights_pow2_bit_exact(
    index_heads: int, amax_floor: float
) -> None:
    torch.manual_seed(23)
    device = "cuda"
    q = torch.randn(17, index_heads, 128, dtype=torch.bfloat16, device=device)
    q[0, 0].zero_()
    q[1, 1] *= 1e-5
    weights = torch.randn(17, index_heads, dtype=torch.bfloat16, device=device)
    scale = (128**-0.5) * (index_heads**-0.5)

    q_fp8, w_out = quantize_index_query_weights_pow2(
        q, weights, scale, amax_floor=amax_floor
    )
    ref_q, ref_w = _reference_indexer_q_quant_pow2(q, weights, scale, amax_floor)
    assert torch.equal(q_fp8.view(torch.uint8), ref_q.view(torch.uint8))
    torch.testing.assert_close(w_out, ref_w, rtol=0, atol=0)

    # Varying token count, heads, and amax_floor must not recompile.
    with assert_no_triton_compile(_quantize_index_query_weights_pow2_kernel):
        for n in (1, 4, 9, 17):
            quantize_index_query_weights_pow2(
                q[:n], weights[:n], scale, amax_floor=amax_floor
            )


@pytest.mark.parametrize("index_heads", [4, 8])
@pytest.mark.parametrize("q_len_per_req", [1, 4])
def test_indexer_decode_and_prefill_topk_vs_reference(
    index_heads: int, q_len_per_req: int
) -> None:
    torch.manual_seed(31 + index_heads + q_len_per_req)
    device = "cuda"
    page_size = 64
    topk = 2048
    # Request lengths spanning shorter than topk (130) and longer than topk (2300).
    seq_lens_list = [130, 2300]
    num_reqs = len(seq_lens_list)
    max_pages = math.ceil(max(seq_lens_list) / page_size)
    # Allocate shuffled physical pages so block_table indirection is exercised.
    total_pages = sum(math.ceil(s / page_size) for s in seq_lens_list) + 4
    index_k_cache = torch.zeros(
        (total_pages * page_size, 132), dtype=torch.uint8, device=device
    )

    perm = torch.randperm(total_pages - 1, device=device, dtype=torch.int32) + 1
    block_table = torch.zeros((num_reqs, max_pages), dtype=torch.int32, device=device)
    all_slots: list[torch.Tensor] = []
    cursor = 0
    for r, sl in enumerate(seq_lens_list):
        n_pages = math.ceil(sl / page_size)
        pages = perm[cursor : cursor + n_pages]
        cursor += n_pages
        block_table[r, :n_pages] = pages
        pos = torch.arange(sl, device=device, dtype=torch.int64)
        all_slots.append(pages[pos // page_size].long() * page_size + (pos % page_size))

    workspace_slots = torch.cat(all_slots, dim=0)
    raw_k = torch.randn(
        workspace_slots.numel(), 128, dtype=torch.bfloat16, device=device
    )
    ln_w = torch.randn(128, dtype=torch.bfloat16, device=device)
    ln_b = torch.randn(128, dtype=torch.bfloat16, device=device)
    index_k_layernorm_fp8_scatter(
        index_k_cache,
        raw_k,
        ln_w,
        ln_b,
        workspace_slots,
        eps=1e-6,
        page_size=page_size,
        group_size=128,
        write_mask=None,
        scale_pow2=True,
    )
    # NemoChonk's keys use ceil power-of-two scales in every scale-word encoding:
    # each page holds page_size * 128 code bytes, then one scale word per row.
    scale_words = (
        index_k_cache.view(-1, page_size * 132)[:, page_size * 128 :]
        .contiguous()
        .view(torch.int32)
        .reshape(-1)
    )
    scales = decode_index_k_scale(scale_words[workspace_slots])
    assert torch.all((scales.view(torch.int32) & 0x7FFFFF) == 0)
    # DeepGEMM's 4/8-head scorer reads Blackwell's UE8M0 words; elsewhere the
    # registry picks the portable scorer.
    solution = "deep_gemm" if index_k_scale_ue8m0() else None

    # Decode top-k test.
    num_tokens = num_reqs * q_len_per_req
    q_bf16 = torch.randn(
        num_tokens, index_heads, 128, dtype=torch.bfloat16, device=device
    )
    weights = torch.randn(num_tokens, index_heads, dtype=torch.bfloat16, device=device)
    scale = (128**-0.5) * (index_heads**-0.5)
    q_fp8, w_scaled = quantize_index_query_weights_pow2(
        q_bf16, weights, scale, amax_floor=0.0
    )

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    seq_lens_2d = seq_lens.unsqueeze(1).expand(-1, q_len_per_req).contiguous()
    # As the DSA backend plans: the indexer's dtypes before folding, then
    # folded E4M3 queries with FP32 weights at the call.
    plan = make_dsa_decode_plan(
        q_bf16,
        weights,
        seq_lens,
        index_k_cache,
        page_size=page_size,
        topk=topk,
        batch_invariant=False,
        slot_order="selection",
        logits_dtype=torch.float32,
        q_len_per_req=q_len_per_req,
        solution=solution,
    )
    assert plan.accepts_folded_fp8

    # Pad block_table columns to cover topk (DeepGEMM requires capacity >= topk).
    table_cols = max(max_pages, topk // page_size)
    padded_table = torch.zeros((num_reqs, table_cols), dtype=torch.int32, device=device)
    padded_table[:, :max_pages] = block_table

    got_slots, got_lens = dsa_decode_topk(
        q_fp8,
        w_scaled,
        seq_lens,
        padded_table,
        plan=plan,
        softmax_scale=1.0,
        index_k_cache=index_k_cache,
        seq_lens_2d=seq_lens_2d,
    )

    for r, sl in enumerate(seq_lens_list):
        req_slots = all_slots[r]
        ref_scores = _reference_indexer_scores(
            q_fp8[r * q_len_per_req : (r + 1) * q_len_per_req],
            w_scaled[r * q_len_per_req : (r + 1) * q_len_per_req],
            index_k_cache,
            req_slots,
            page_size,
        )
        for j in range(q_len_per_req):
            row = r * q_len_per_req + j
            causal_len = sl - (q_len_per_req - 1) + j
            expected_count = min(causal_len, topk)
            assert int(got_lens[row].item()) == expected_count
            valid = got_slots[row][got_slots[row] >= 0]
            assert valid.numel() == expected_count
            if causal_len <= topk:
                assert torch.equal(
                    valid.sort().values,
                    req_slots[:causal_len].to(torch.int32).sort().values,
                )
            else:
                # Compare top-k overlap & minimum selected score against FP32 reference.
                scores_row = ref_scores[j, :causal_len]
                ref_vals, ref_idx = scores_row.topk(topk)
                ref_slot_set = set(req_slots[ref_idx].tolist())
                got_slot_set = set(valid.tolist())
                overlap = len(ref_slot_set & got_slot_set) / topk
                assert overlap >= 0.995, f"low decode topk overlap {overlap:.4f}"

    # Prefill top-k test (1 query per request at tail of each request).
    if q_len_per_req == 1:
        row_starts = torch.tensor(
            [0, seq_lens_list[0]], dtype=torch.int32, device=device
        )
        row_ends = torch.tensor(
            [seq_lens_list[0], sum(seq_lens_list)], dtype=torch.int32, device=device
        )
        got_ws, got_ws_lens = dsa_prefill_topk(
            q_fp8,
            w_scaled,
            workspace_slots,
            row_starts,
            row_ends,
            logits_dtype=torch.float32,
            topk=topk,
            softmax_scale=1.0,
            batch_invariant=False,
            index_k_cache=index_k_cache,
            page_size=page_size,
            slot_order="selection",
            solution=solution,
        )
        # dsa_prefill_topk returns request-relative positions.
        for r, sl in enumerate(seq_lens_list):
            expected_count = min(sl, topk)
            assert int(got_ws_lens[r].item()) == expected_count
            valid = got_ws[r][got_ws[r] >= 0]
            assert valid.numel() == expected_count
            if sl <= topk:
                assert torch.equal(
                    valid.sort().values,
                    torch.arange(sl, dtype=torch.int32, device=device),
                )
            else:
                ref_scores = _reference_indexer_scores(
                    q_fp8[r : r + 1],
                    w_scaled[r : r + 1],
                    index_k_cache,
                    all_slots[r],
                    page_size,
                )[0]
                _, ref_idx = ref_scores.topk(topk)
                ref_set = set(ref_idx.tolist())
                got_set = set(valid.tolist())
                overlap = len(ref_set & got_set) / topk
                assert overlap >= 0.995, f"low prefill topk overlap {overlap:.4f}"

        # Also exercise dsa_index_candidates with 4/8 heads (for KVP / DCP).
        query_requests = torch.arange(num_reqs, dtype=torch.int32, device=device)
        pos_out, scores_out = dsa_index_candidates(
            q_fp8,
            w_scaled,
            index_k_cache,
            padded_table,
            query_requests,
            seq_lens,
            logits_dtype=torch.float32,
            page_size=page_size,
            topk=topk,
            softmax_scale=1.0,
            initial_tokens=0,
            local_tokens=0,
            solution=solution,
        )
        for r, sl in enumerate(seq_lens_list):
            valid = pos_out[r][pos_out[r] >= 0]
            assert valid.numel() == min(sl, topk)


# ---------------------------------------------------------------------------
# 3. Sparse MQA attention (packed FP8 target + BF16 MTP) vs plain PyTorch
# ---------------------------------------------------------------------------


def test_prefill_positions_map_through_the_page_table_without_a_workspace() -> None:
    """KVP prefill maps each row's request-relative positions through its
    request's page-table row, with no workspace and no per-token table copy."""
    device = "cuda"
    page_size, topk = 64, 2048
    page_table = torch.tensor(
        [[7, 3, 9, 0], [2, 8, 5, 6]], dtype=torch.int32, device=device
    )
    row_requests = torch.tensor([1, 0, 1], dtype=torch.int32, device=device)
    positions = torch.full((3, topk), -1, dtype=torch.int32, device=device)
    positions[0, :3] = torch.tensor([0, 65, 200], dtype=torch.int32)
    positions[1, :2] = torch.tensor([130, 1], dtype=torch.int32)
    positions[2, :1] = torch.tensor([255], dtype=torch.int32)
    slots = prefill_topk_to_global_slots(
        positions=positions,
        kv_workspace_slots=None,
        row_starts=None,
        page_table=page_table,
        page_size=page_size,
        row_requests=row_requests,
    )
    expected = torch.full_like(positions, -1)
    expected[0, :3] = torch.tensor([2 * 64, 8 * 64 + 1, 6 * 64 + 8], dtype=torch.int32)
    expected[1, :2] = torch.tensor([9 * 64 + 2, 7 * 64 + 1], dtype=torch.int32)
    expected[2, :1] = torch.tensor([6 * 64 + 63], dtype=torch.int32)
    assert torch.equal(slots, expected)
    # A top-k too narrow for the paged path still needs the workspace.
    with pytest.raises(ValueError, match="kv_workspace_slots and row_starts"):
        prefill_topk_to_global_slots(
            positions=positions[:, :48].contiguous(),
            kv_workspace_slots=None,
            row_starts=None,
            page_table=page_table,
            page_size=page_size,
            row_requests=row_requests,
        )


@pytest.mark.parametrize(
    "shape,strides,expected",
    [
        ((10, 528), None, (528, 528, 1)),
        ((10, 1, 528), None, (528, 528, 1)),
        ((2, 64, 528), (64 * 528 + 64, 528, 1), (64 * 528 + 64, 528, 64)),
        ((2, 64, 1, 528), (64 * 528 + 64, 528, 528, 1), (64 * 528 + 64, 528, 64)),
    ],
)
def test_packed_kv_layout_reads_pages_of_rank_3_and_4_views(
    shape, strides, expected
) -> None:
    from tokenspeed_kernel.ops.attention.dsa.triton import _packed_kv_layout

    if strides is None:
        cache = torch.empty(shape, dtype=torch.uint8)
    else:
        backing = torch.empty(shape[0] * strides[0], dtype=torch.uint8)
        cache = backing.as_strided(shape, strides)
    _, layout = _packed_kv_layout(cache)
    assert layout == expected


def test_packed_kv_layout_copies_rows_its_dtype_views_cannot_read() -> None:
    """656-byte rows sliced from a 657-byte row stride cannot be viewed as
    FP32 in place, so the layout reads a contiguous copy."""
    from tokenspeed_kernel.ops.attention.dsa.triton import _packed_kv_layout

    backing = torch.arange(10 * 657, dtype=torch.int64).to(torch.uint8).view(10, 657)
    cache = backing[:, :656]
    view, layout = _packed_kv_layout(cache)
    assert layout == (656, 656, 1)
    assert view.is_contiguous() and torch.equal(view, cache)
    view.view(torch.float32)


def test_packed_kv_layout_copies_contiguous_rows_at_a_misaligned_offset() -> None:
    """A contiguous view two bytes into its storage cannot be viewed as FP32
    either; contiguous() would hand it back unchanged."""
    from tokenspeed_kernel.ops.attention.dsa.triton import _packed_kv_layout

    backing = torch.arange(2 + 10 * 528, dtype=torch.int64).to(torch.uint8)
    cache = backing[2:].view(10, 528)
    assert cache.is_contiguous() and cache.storage_offset() == 2
    view, layout = _packed_kv_layout(cache)
    assert layout == (528, 528, 1)
    assert view.storage_offset() == 0 and torch.equal(view, cache)
    view.view(torch.float32)


@pytest.mark.parametrize("num_heads", [8, 16, 32])
@pytest.mark.parametrize("is_fp8", [True, False])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("cache_rank", [4, 3])
def test_sparse_mqa_attention_vs_reference(
    num_heads: int, is_fp8: bool, return_lse: bool, mode: str, cache_rank: int
) -> None:
    torch.manual_seed(41 + num_heads + int(is_fp8) * 10 + int(return_lse) * 100)
    device = "cuda"
    page_size = 64
    num_pages = 40
    total_slots = num_pages * page_size
    topk = 2048
    tokens = 6
    softmax_scale = _HEAD_DIM**-0.5

    q = torch.randn(tokens, num_heads, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    kv_raw = torch.randn(total_slots, 512, dtype=torch.bfloat16, device=device)
    all_slots = torch.arange(total_slots, dtype=torch.int64, device=device)

    if is_fp8:
        # Use a page-strided 4-D cache view to verify zero-copy paged reads too.
        page_stride = page_size * _ROW_BYTES + 64
        backing = torch.zeros(
            (num_pages, page_stride), dtype=torch.uint8, device=device
        )
        kv_cache = backing[:, : page_size * _ROW_BYTES].view(
            num_pages, page_size, 1, _ROW_BYTES
        )
        latent_store(
            kv_raw,
            kv_lora_rank=512,
            cache=LatentKVCache(
                PackedFP8Rows(kv_cache, scale_floor=0.0), False, all_slots, None
            ),
        )
        flat_packed = torch.cat([kv_cache[p, :, 0] for p in range(num_pages)], dim=0)
        k_ref, v_ref = _reference_dequant_fp8_kv(flat_packed)
    else:
        kv_cache = torch.zeros(
            (num_pages, page_size, 1, 512), dtype=torch.bfloat16, device=device
        )
        latent_store(
            kv_raw,
            kv_lora_rank=512,
            cache=LatentKVCache(kv_cache, False, all_slots, None),
        )
        k_ref, v_ref = kv_raw[:, :256], kv_raw[:, 256:]

    # Mix empty (0), short (17), medium (300), and full (2048) selections, plus -1 holes.
    lens_list = [0, 17, 65, 300, 1024, 2048]
    topk_lens = torch.tensor(lens_list, dtype=torch.int32, device=device)
    topk_slots = torch.full((tokens, topk), -1, dtype=torch.int32, device=device)
    for t, length in enumerate(lens_list):
        if length > 0:
            chosen = torch.randperm(total_slots, device=device, dtype=torch.int32)[
                :length
            ]
            topk_slots[t, :length] = chosen
            if length > 10:
                topk_slots[t, 3] = -1  # internal -1 hole must be ignored

    # A rank-3 view drops the head dim: [pages, page_size, row].
    if cache_rank == 3:
        kv_cache = kv_cache.squeeze(2)
    fn = dsa_sparse_mqa_decode if mode == "decode" else dsa_sparse_mqa_prefill
    got = fn(
        q=q,
        kv_cache=None if is_fp8 else kv_cache,
        sparse_kv_cache=kv_cache if is_fp8 else None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=total_slots,
        qk_nope_head_dim=_HEAD_DIM,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=softmax_scale,
        page_size=page_size,
        return_lse=return_lse,
        slot_order="selection",
    )
    if return_lse:
        got_out, got_lse = got
    else:
        got_out, got_lse = got, None

    ref_out, ref_lse = _reference_sparse_mqa_attention(
        q, k_ref, v_ref, topk_slots, topk_lens, softmax_scale
    )
    assert got_out.shape == (tokens, num_heads, _HEAD_DIM)
    assert got_out.dtype == torch.bfloat16
    # Row 0 has empty selection: must be exact zero and -inf LSE.
    assert torch.all(got_out[0] == 0)
    torch.testing.assert_close(got_out, ref_out, rtol=1e-2, atol=1e-2)
    if return_lse:
        assert got_lse is not None
        assert torch.all(got_lse[0] == -float("inf"))
        torch.testing.assert_close(got_lse[1:], ref_lse[1:], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    "name",
    [
        "triton_dsa_decode_topk_fp8_narrow",
        "triton_dsa_prefill_topk_fp8",
        "deep_gemm_dsa_decode_topk_narrow",
        "deep_gemm_dsa_prefill_topk",
        "deep_gemm_dsa_index_candidates",
    ],
)
def test_e4m3_index_queries_need_fp32_folded_weights(name: str) -> None:
    """The paged scorers this change opens to E4M3 queries serve them with
    scales folded into FP32 weights, never E4M3 with BF16 weights, which a
    model probes for when it decides whether to quantize its own index
    queries. (The sharded index-candidate scorer keeps main's signatures.)"""
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    spec = KernelRegistry.get().get_by_name(name)
    if spec is None:
        pytest.skip(f"{name} is not registered on this platform")
    e4m3 = dense_tensor_format(torch.float8_e4m3fn)
    assert spec.supports_format_signature(
        format_signature(q=e4m3, weights=dense_tensor_format(torch.float32))
    )
    assert not spec.supports_format_signature(
        format_signature(q=e4m3, weights=dense_tensor_format(torch.bfloat16))
    )


@pytest.mark.parametrize(
    "name", ["triton_dsa_decode_topk_fp8", "deep_gemm_dsa_decode_topk"]
)
def test_wide_decode_scorers_keep_bf16_queries(name: str) -> None:
    """Only the 4/8-head decode scorers accept folded E4M3 queries: a plan
    for a wider indexer never lets its model swap BF16 index queries for
    writer-quantized ones, and the 4/8-head registrations win for 4 and 8
    heads."""
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    registry = KernelRegistry.get()
    wide, narrow = registry.get_by_name(name), registry.get_by_name(f"{name}_narrow")
    if wide is None:
        pytest.skip(f"{name} is not registered on this platform")
    assert "folded_query_weights" not in wide.features
    assert not wide.supports_format_signature(
        format_signature(
            q=dense_tensor_format(torch.float8_e4m3fn),
            weights=dense_tensor_format(torch.float32),
        )
    )
    assert "folded_query_weights" in narrow.features
    assert narrow.traits["index_heads"] == frozenset({4, 8})
    assert not wide.traits.get("index_heads", frozenset()) & {4, 8}
    if "index_heads" not in wide.traits:
        assert narrow.priority > wide.priority
