from __future__ import annotations

import math
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.mha import torch_dense_attention
from tokenspeed_kernel.numerics.torch.attention.mla import (
    torch_mla_paged_attention,
)
from tokenspeed_kernel.ops.attention.mla import (
    mla_decode_with_kvcache,
    mla_extend_with_kvcache,
    mla_prefill,
    mla_project_value,
    supports_mla_decode_query_blocks,
)
from tokenspeed_kernel.platform import current_platform

platform = current_platform()
torch.manual_seed(42)

_FP8_DTYPES = frozenset({torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz})


@pytest.mark.parametrize("num_heads", [12, 128])
@pytest.mark.parametrize(
    "dtype,qk_head_dim,v_head_dim",
    [
        pytest.param(torch.float16, 192, 128, id="fp16"),
        pytest.param(torch.bfloat16, 192, 128, id="bf16"),
        pytest.param(torch.float8_e4m3fn, 192, 128, id="fp8-e4m3"),
        pytest.param(torch.float8_e5m2, 192, 128, id="fp8-e5m2"),
    ],
)
@pytest.mark.parametrize("solution", ["triton", "gluon"])
@pytest.mark.parametrize("is_causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        pytest.param((853, 1045), (853, 1045), id="ragged-self"),
        pytest.param(
            (1, 127, 128, 129, 255, 256, 257),
            (65, 191, 256, 385, 511, 640, 769),
            id="query-tile-tails-with-prefix",
        ),
    ],
)
def test_mla_prefill(
    device: str,
    solution: str,
    is_causal: bool,
    dtype: torch.dtype,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    q_lens: tuple[int, ...],
    kv_lens: tuple[int, ...],
    require,
) -> None:
    require("attention", "mla_prefill", solution, dtype, "q")

    cu_seqlens_q = torch.tensor(
        [0, *accumulate(q_lens)], device=device, dtype=torch.int32
    )
    cu_seqlens_kv = torch.tensor(
        [0, *accumulate(kv_lens)], device=device, dtype=torch.int32
    )
    init_dtype = torch.bfloat16 if dtype in _FP8_DTYPES else dtype
    q = torch.randn(
        sum(q_lens), num_heads, qk_head_dim, device=device, dtype=init_dtype
    )
    k = torch.randn(
        sum(kv_lens), num_heads, qk_head_dim, device=device, dtype=init_dtype
    )
    v = torch.randn(
        sum(kv_lens), num_heads, v_head_dim, device=device, dtype=init_dtype
    )
    if dtype != init_dtype:
        q = q.to(dtype)
        k = k.to(dtype)
        v = v.to(dtype)
    softmax_scale = 1.0 / math.sqrt(qk_head_dim)

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=max(q_lens),
        max_seqlen_kv=max(kv_lens),
        softmax_scale=softmax_scale,
        is_causal=is_causal,
        return_lse=True,
        solution=solution,
    )
    out, lse = mla_prefill(**kwargs)

    refs = []
    ref_lses = []
    q_offset = 0
    kv_offset = 0
    for q_len, kv_len in zip(q_lens, kv_lens, strict=True):
        ref, ref_lse = torch_dense_attention(
            q[q_offset : q_offset + q_len].float(),
            k[kv_offset : kv_offset + kv_len].float(),
            v[kv_offset : kv_offset + kv_len].float(),
            scale=softmax_scale,
            causal_offset=max(kv_len - q_len, 0) if is_causal else None,
            window_left=None,
            sinks=None,
        )
        refs.append(ref)
        ref_lses.append(ref_lse)
        q_offset += q_len
        kv_offset += kv_len
    out_ref = torch.cat(refs, dim=0)
    lse_ref = torch.cat(ref_lses, dim=0)

    assert out.shape == (q.shape[0], q.shape[1], v.shape[-1])
    assert lse.shape == (q.shape[0], q.shape[1])
    out_tol = 2e-1 if dtype in _FP8_DTYPES else 8e-2
    torch.testing.assert_close(out.float(), out_ref, rtol=out_tol, atol=out_tol)
    torch.testing.assert_close(lse, lse_ref, rtol=8e-2, atol=8e-2)


def _far_strided(shape: tuple[int, ...], dtype: torch.dtype, device: str):
    """View whose last row starts past 2**31 elements, over one real storage."""
    rows, row_elems = shape[0], math.prod(shape[1:])
    stride = (2**31 // (rows - 1) // row_elems + 1) * row_elems
    assert (rows - 1) * stride > 2**31
    storage = torch.empty((rows - 1) * stride + row_elems, dtype=dtype, device=device)
    inner = []
    acc = 1
    for d in reversed(shape[1:]):
        inner.append(acc)
        acc *= d
    return storage.as_strided(shape, (stride, *reversed(inner)))


def test_mla_prefill_triton_token_offsets_past_int32(device: str, require) -> None:
    """Tokens past 2**31 elements attend correctly on both loads and stores."""
    require("attention", "mla_prefill", "triton", torch.bfloat16, "q")
    num_heads, qk_head_dim, v_head_dim = 128, 192, 128
    q_lens = kv_lens = (4, 4)
    total = sum(q_lens)
    specs = [
        ((total, num_heads, qk_head_dim), torch.bfloat16),  # q
        ((total, num_heads, qk_head_dim), torch.bfloat16),  # k
        ((total, num_heads, v_head_dim), torch.bfloat16),  # v
        ((total, num_heads, v_head_dim), torch.bfloat16),  # out
    ]
    needed = 0
    for shape, dtype in specs:
        stride = (2**31 // (total - 1) // math.prod(shape[1:]) + 1) * math.prod(
            shape[1:]
        )
        needed += ((total - 1) * stride + math.prod(shape[1:])) * dtype.itemsize
    free, _ = torch.cuda.mem_get_info()
    if free < needed * 1.1:
        pytest.skip(f"needs {needed >> 30} GiB free GPU memory")

    q, k, v, out = (_far_strided(shape, dtype, device) for shape, dtype in specs)
    q.normal_()
    k.normal_()
    v.normal_()
    cu_seqlens = torch.tensor(
        [0, *accumulate(q_lens)], device=device, dtype=torch.int32
    )
    softmax_scale = 1.0 / math.sqrt(qk_head_dim)

    out_result, lse = mla_prefill(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max(q_lens),
        max_seqlen_kv=max(kv_lens),
        softmax_scale=softmax_scale,
        is_causal=True,
        return_lse=True,
        solution="triton",
    )

    refs = []
    for i, seq_len in enumerate(q_lens):
        lo = sum(q_lens[:i])
        ref, _ = torch_dense_attention(
            q[lo : lo + seq_len].float(),
            k[lo : lo + seq_len].float(),
            v[lo : lo + seq_len].float(),
            scale=softmax_scale,
            causal_offset=0,
            window_left=None,
            sinks=None,
        )
        refs.append(ref)
    out_ref = torch.cat(refs, dim=0)
    torch.testing.assert_close(out_result.float(), out_ref, rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize(
    "solution,q_dtype,kv_dtype,num_heads,kv_lora_rank,qk_rope_head_dim,batch_size,page_size",
    [
        pytest.param(
            "triton",
            torch.bfloat16,
            torch.bfloat16,
            128,
            512,
            64,
            2,
            4,
            id="triton-bf16",
        ),
        pytest.param(
            "triton",
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            128,
            512,
            64,
            2,
            4,
            id="triton-fp8",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.bfloat16,
            16,
            512,
            64,
            4,
            64,
            id="gluon-bh16bn64",
        ),
        pytest.param(
            "gluon",
            torch.float16,
            torch.float16,
            16,
            512,
            64,
            4,
            64,
            id="gluon-gfx1250-fp16",
        ),
        pytest.param(
            "gluon",
            torch.float8_e5m2,
            torch.float8_e5m2,
            16,
            512,
            64,
            4,
            64,
            id="gluon-gfx1250-fp8-e5m2",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            1,
            64,
            id="gluon-fp8-bh16bn128-k3",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            8,
            64,
            id="gluon-bf16q-fp8kv-bh16bn128-k3-batch8",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            32,
            64,
            id="gluon-bf16q-fp8kv-bh16bn128-k3-batch32",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            64,
            64,
            id="gluon-bf16q-fp8kv-bh16bn128-k3-batch64",
        ),
        pytest.param(
            "gluon",
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            1,
            64,
            id="gluon-native-fp8q-fp8kv-bh16bn128-k3",
        ),
        pytest.param(
            "gluon",
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            8,
            64,
            id="gluon-native-fp8q-fp8kv-bh16bn128-k3-batch8",
        ),
        pytest.param(
            "gluon",
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            32,
            64,
            id="gluon-native-fp8q-fp8kv-bh16bn128-k3-batch32",
        ),
        pytest.param(
            "gluon",
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            12,
            512,
            64,
            64,
            64,
            id="gluon-native-fp8q-fp8kv-bh16bn128-k3-batch64",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.float8_e5m2,
            12,
            512,
            64,
            1,
            64,
            id="gluon-fp8-e5m2-bh16bn128-k3",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.bfloat16,
            128,
            512,
            64,
            64,
            64,
            id="gluon-bh64",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.bfloat16,
            64,
            512,
            64,
            1,
            64,
            id="gluon-h64-small-b1",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.bfloat16,
            64,
            512,
            64,
            2,
            64,
            id="gluon-h64-small-b2",
        ),
        pytest.param(
            "gluon",
            torch.bfloat16,
            torch.bfloat16,
            64,
            512,
            64,
            4,
            64,
            id="gluon-h64-small-b4",
        ),
    ],
)
def test_mla_decode_with_kvcache(
    device: str,
    solution: str,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    num_heads: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    batch_size: int,
    page_size: int,
    require,
) -> None:
    require("attention", "mla_decode_with_kvcache", solution, q_dtype, "q")
    if q_dtype != kv_dtype and not platform.is_cdna4:
        pytest.skip("only test mixed query/cache dtypes on gfx950")

    q_len = 1
    qk_nope_head_dim = 128
    qk_head_dim = kv_lora_rank + qk_rope_head_dim

    # Runtime seqlens cycled across the batch, spanning sub-page to multi-page
    # relative to page_size (this also leaves some trailing split-K tiles empty).
    seqlen_cycle = [page_size + 1, page_size, 2 * page_size + 1, 1]
    cache_seqlens_list = [
        seqlen_cycle[i % len(seqlen_cycle)] for i in range(batch_size)
    ]
    visible_max_seqlen_k = max(cache_seqlens_list)
    max_seqlen_k = visible_max_seqlen_k
    if solution == "gluon" and kv_dtype in _FP8_DTYPES:
        # K3 reserves a 300K context even when the visible cache is short. This
        # selects 256 split-K workgroups and exercises the empty-split
        # sanitization used by production long-context decode.
        max_seqlen_k = 300_000
    elif (
        solution == "gluon"
        and q_dtype == torch.bfloat16
        and kv_dtype == torch.bfloat16
        and num_heads == 64
        and batch_size in (1, 2, 4)
    ):
        max_seqlen_k = 80_000
    max_pages = (visible_max_seqlen_k + page_size - 1) // page_size
    num_pages = batch_size * max_pages

    q_init_dtype = torch.bfloat16 if q_dtype in _FP8_DTYPES else q_dtype
    kv_init_dtype = torch.bfloat16 if kv_dtype in _FP8_DTYPES else kv_dtype
    q = torch.randn(
        batch_size,
        q_len,
        num_heads,
        qk_head_dim,
        device=device,
        dtype=q_init_dtype,
    )
    kv_cache = torch.randn(
        num_pages,
        page_size,
        1,
        qk_head_dim,
        device=device,
        dtype=kv_init_dtype,
    )
    if q_dtype != q_init_dtype:
        q = q.to(q_dtype)
    if kv_dtype != kv_init_dtype:
        kv_cache = kv_cache.to(kv_dtype)

    cache_seqlens = torch.tensor(cache_seqlens_list, device=device, dtype=torch.int32)
    page_table = torch.arange(num_pages, device=device, dtype=torch.int32).reshape(
        batch_size, max_pages
    )
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)

    out, lse = mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        return_lse=True,
        solution=solution,
    )

    out_ref, lse_ref = torch_mla_paged_attention(
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        kv_lora_rank=kv_lora_rank,
        softmax_scale=softmax_scale,
    )

    assert out.shape == (batch_size, q_len, num_heads, kv_lora_rank)
    if q_dtype in _FP8_DTYPES:
        assert out.dtype == torch.bfloat16
    assert lse.shape == (batch_size, q_len, num_heads)
    out_tol = 1e-1 if q_dtype in _FP8_DTYPES or kv_dtype in _FP8_DTYPES else 8e-2
    torch.testing.assert_close(out.float(), out_ref, rtol=out_tol, atol=out_tol)
    torch.testing.assert_close(lse, lse_ref, rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize(
    "window_left,kv_lora_rank,qk_rope_head_dim,qk_nope_head_dim",
    [(129, 8, 4, 4), (-1, 512, 64, 128)],
    ids=["windowed", "full-attention"],
)
def test_mla_decode_noncausal_block_matches_reference_and_captures(
    device: str,
    window_left: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    qk_nope_head_dim: int,
) -> None:
    torch.manual_seed(91)
    block_size = 8
    context_len = 177
    cache_len = context_len + block_size
    page_size = 64
    num_heads = 2
    qk_head_dim = kv_lora_rank + qk_rope_head_dim
    max_pages = math.ceil(cache_len / page_size)

    q = torch.randn(
        block_size,
        1,
        num_heads,
        qk_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.randn(
        max_pages,
        page_size,
        1,
        qk_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    page_table = torch.arange(max_pages, device=device, dtype=torch.int32).repeat(
        block_size, 1
    )
    cache_seqlens = torch.full(
        (block_size,), cache_len, device=device, dtype=torch.int32
    )
    softmax_scale = 1.0 / math.sqrt(qk_head_dim)

    def run(query: torch.Tensor) -> torch.Tensor:
        return mla_decode_with_kvcache(
            q=query,
            kv_cache=kv_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=cache_len,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            window_left=window_left,
            noncausal_block_size=block_size,
        )

    output = run(q)
    dense_kv = kv_cache.reshape(-1, qk_head_dim)[:cache_len].float()
    expected = []
    for block_position in range(block_size):
        start = (
            max(0, context_len - window_left + block_position)
            if window_left >= 0
            else 0
        )
        visible = dense_kv[start:cache_len]
        scores = torch.einsum("hd,kd->hk", q[block_position, 0].float(), visible)
        probs = torch.softmax(scores * softmax_scale, dim=-1)
        expected.append(torch.matmul(probs, visible[:, :kv_lora_rank]))
    expected_output = torch.stack(expected).unsqueeze(1)
    torch.testing.assert_close(output.float(), expected_output, rtol=8e-2, atol=8e-2)

    graph_output = torch.empty_like(output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output.copy_(run(q))
    eager_output = output.clone()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graph_output, eager_output, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float16, id="fp16"),
        pytest.param(torch.bfloat16, id="bf16"),
        pytest.param(torch.float8_e4m3fn, id="fp8-e4m3"),
        pytest.param(torch.float8_e5m2, id="fp8-e5m2"),
    ],
)
def test_mla_extend_with_kvcache(device: str, dtype: torch.dtype, require) -> None:
    require(
        "attention",
        "mla_extend_with_kvcache",
        "gluon",
        dtype,
        "q",
    )

    torch.manual_seed(1)
    num_heads = 24
    kv_lora_rank = 512
    rope_dim = 64
    qk_dim = kv_lora_rank + rope_dim
    page_size = 64
    query_lens = [3, 2]
    prefix_lens = [0, 5]
    cache_lens = [
        q_len + prefix for q_len, prefix in zip(query_lens, prefix_lens, strict=True)
    ]
    total_q = sum(query_lens)

    q = torch.randn(
        total_q,
        num_heads,
        qk_dim,
        device=device,
        dtype=torch.bfloat16,
    ).to(dtype)
    kv_cache = torch.randn(
        len(query_lens),
        page_size,
        1,
        qk_dim,
        device=device,
        dtype=torch.bfloat16,
    ).to(dtype)
    page_table = torch.arange(
        len(query_lens), device=device, dtype=torch.int32
    ).unsqueeze(1)
    cache_seqlens = torch.tensor(cache_lens, device=device, dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 3, 5], device=device, dtype=torch.int32)
    cu_seqlens_kv = torch.tensor([0, 3, 10], device=device, dtype=torch.int32)
    softmax_scale = 1.0 / math.sqrt(128 + rope_dim)

    out = mla_extend_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=max(query_lens),
        max_seqlen_k=max(cache_lens),
        qk_nope_head_dim=128,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=rope_dim,
        softmax_scale=softmax_scale,
        is_causal=True,
        solution="gluon",
    )
    assert out.dtype == torch.bfloat16

    refs = []
    q_start = 0
    for batch_idx, (q_len, prefix_len) in enumerate(
        zip(query_lens, prefix_lens, strict=True)
    ):
        kv = kv_cache[batch_idx, : cache_lens[batch_idx], 0].float()
        for query_idx in range(q_len):
            visible_kv = kv[: prefix_len + query_idx + 1]
            scores = torch.einsum(
                "hd,kd->hk", q[q_start + query_idx].float(), visible_kv
            )
            scores *= softmax_scale
            probs = torch.softmax(scores, dim=-1)
            refs.append(torch.matmul(probs, visible_kv[:, :kv_lora_rank]))
        q_start += q_len

    tol = 1.5e-1 if dtype in _FP8_DTYPES else 8e-2
    torch.testing.assert_close(out.float(), torch.stack(refs), rtol=tol, atol=tol)


def _run_fixed_bf16_mla_decode_case(
    *,
    device: str,
    override: str,
    cache_seqlens_list: list[int],
    return_lse: bool,
    comparison_override: str | None = None,
    use_out: bool = False,
) -> None:
    batch_size = len(cache_seqlens_list)
    num_heads = 64
    page_size = 64
    max_seqlen_k = 80_000
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    qk_head_dim = kv_lora_rank + qk_rope_head_dim
    live_max_seqlen_k = max(cache_seqlens_list)
    live_max_pages = (live_max_seqlen_k + page_size - 1) // page_size

    q = torch.randn(
        batch_size,
        1,
        num_heads,
        qk_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.randn(
        batch_size * live_max_pages,
        page_size,
        1,
        qk_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    cache_seqlens = torch.tensor(
        cache_seqlens_list,
        device=device,
        dtype=torch.int32,
    )
    page_table = torch.zeros(
        batch_size,
        (max_seqlen_k + page_size - 1) // page_size,
        device=device,
        dtype=torch.int32,
    )
    for batch_idx, seqlen in enumerate(cache_seqlens_list):
        page_count = (seqlen + page_size - 1) // page_size
        page_start = batch_idx * live_max_pages
        page_table[batch_idx, :page_count] = torch.arange(
            page_start,
            page_start + page_count,
            device=device,
            dtype=torch.int32,
        )
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    out_buffer = None
    if use_out:
        out_buffer = torch.full(
            (batch_size, 1, num_heads, kv_lora_rank),
            float("nan"),
            device=device,
            dtype=torch.bfloat16,
        )

    result = mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=max_seqlen_k,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
        out=out_buffer,
        override=override,
    )
    if return_lse:
        out, lse = result
    else:
        assert isinstance(result, torch.Tensor)
        out = result
        lse = None
    if out_buffer is not None:
        assert out is out_buffer

    if comparison_override is not None:
        comparison = mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=qk_nope_head_dim,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            softmax_scale=softmax_scale,
            return_lse=return_lse,
            override=comparison_override,
        )
        if return_lse:
            comparison_out, comparison_lse = comparison
        else:
            assert isinstance(comparison, torch.Tensor)
            comparison_out = comparison
            comparison_lse = None
        torch.testing.assert_close(
            comparison_out.float(),
            out.float(),
            rtol=2e-2,
            atol=2e-2,
        )
        if return_lse:
            assert lse is not None
            assert comparison_lse is not None
            torch.testing.assert_close(
                comparison_lse,
                lse,
                rtol=2e-2,
                atol=2e-2,
            )

    out_ref, lse_ref = torch_mla_paged_attention(
        q,
        kv_cache,
        page_table,
        cache_seqlens,
        kv_lora_rank=kv_lora_rank,
        softmax_scale=softmax_scale,
    )

    assert out.shape == (batch_size, 1, num_heads, kv_lora_rank)
    torch.testing.assert_close(out.float(), out_ref, rtol=8e-2, atol=8e-2)
    if return_lse:
        assert lse is not None
        assert lse.shape == (batch_size, 1, num_heads)
        torch.testing.assert_close(lse, lse_ref, rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize(
    "override",
    [
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
            id="bh16-multiblock",
        ),
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
            id="bh64-small",
        ),
    ],
)
@pytest.mark.parametrize(
    "cache_seqlens_list",
    [
        pytest.param([64], id="b1"),
        pytest.param([63, 65], id="b2"),
        pytest.param([1, 64, 65, 129], id="b4"),
    ],
)
@pytest.mark.parametrize("return_lse", [False, True], ids=["output", "lse"])
def test_mla_decode_small_batch_fixed_entrypoints_match_reference(
    device: str,
    override: str,
    cache_seqlens_list: list[int],
    return_lse: bool,
    require,
) -> None:
    if not platform.is_cdna4:
        pytest.skip("fixed gfx950 MLA decode entrypoints require CDNA4")
    require(
        "attention",
        "mla_decode_with_kvcache",
        "gluon",
        torch.bfloat16,
        "q",
    )
    _run_fixed_bf16_mla_decode_case(
        device=device,
        override=override,
        cache_seqlens_list=cache_seqlens_list,
        return_lse=return_lse,
    )


@pytest.mark.parametrize(
    "cache_seqlens_list",
    [
        pytest.param([64], id="b1"),
        pytest.param([63, 65], id="b2"),
        pytest.param([1, 64, 65, 129], id="b4"),
    ],
)
def test_mla_decode_small_batch_fixed_entrypoints_match_each_other(
    device: str,
    cache_seqlens_list: list[int],
    require,
) -> None:
    if not platform.is_cdna4:
        pytest.skip("fixed gfx950 MLA decode entrypoints require CDNA4")
    require(
        "attention",
        "mla_decode_with_kvcache",
        "gluon",
        torch.bfloat16,
        "q",
    )
    _run_fixed_bf16_mla_decode_case(
        device=device,
        override="gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
        comparison_override="gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
        cache_seqlens_list=cache_seqlens_list,
        return_lse=True,
    )


@pytest.mark.parametrize(
    "override",
    [
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
            id="bh16-multiblock",
        ),
        pytest.param(
            "gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
            id="bh64-small",
        ),
    ],
)
def test_mla_decode_small_batch_fixed_entrypoints_use_out(
    device: str,
    override: str,
    require,
) -> None:
    if not platform.is_cdna4:
        pytest.skip("fixed gfx950 MLA decode entrypoints require CDNA4")
    require(
        "attention",
        "mla_decode_with_kvcache",
        "gluon",
        torch.bfloat16,
        "q",
    )
    _run_fixed_bf16_mla_decode_case(
        device=device,
        override=override,
        cache_seqlens_list=[63, 65],
        return_lse=True,
        use_out=True,
    )


@pytest.mark.parametrize("batch", [1, 4, 8])
def test_mla_decode_with_kvcache_projected_value_matches_split(
    device: str,
    batch: int,
) -> None:
    if not (platform.is_cdna4 or platform.is_cdna5):
        pytest.skip("K3 fused MLA epilogue requires CDNA4 or CDNA5")
    if platform.is_cdna4 and batch > 4:
        pytest.skip("gfx950 projected MLA is restricted to batch <= 4")

    torch.manual_seed(67)
    q = torch.randn(batch, 1, 12, 576, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    kv_cache = torch.randn(
        batch * 64,
        64,
        1,
        576,
        device=device,
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    page_table = torch.arange(
        batch * 64,
        device=device,
        dtype=torch.int32,
    ).view(batch, 64)
    cache_seqlens = torch.tensor(
        [4096 - 64 * (index % 4) for index in range(batch)],
        device=device,
        dtype=torch.int32,
    )
    weight = torch.randn(12, 512, 128, device=device, dtype=torch.bfloat16)
    gate_storage = torch.randn(
        batch,
        3648,
        device=device,
        dtype=torch.bfloat16,
    )
    gate = gate_storage[:, -1536:]
    output = torch.empty_like(gate)
    attention = mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=8192,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0 / math.sqrt(192),
        solution="gluon",
    )
    projected = torch.bmm(
        attention.reshape(batch, 12, 512).transpose(0, 1).contiguous(),
        weight,
    )
    expected = projected.transpose(0, 1).contiguous().reshape_as(output)
    expected = (expected.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

    mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=8192,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0 / math.sqrt(192),
        value_weight=weight,
        gate=gate,
        out=output,
    )
    eager_output = output.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        returned = mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=8192,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=1.0 / math.sqrt(192),
            value_weight=weight,
            gate=gate,
            out=output,
        )
    assert returned.data_ptr() == output.data_ptr()
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, eager_output, atol=0, rtol=0)
    # Different split partitions are bitwise identical when matched, but can
    # cross a BF16 rounding boundary when the optimized and composed paths use
    # different split counts.
    torch.testing.assert_close(output, expected, atol=0.25, rtol=0.05)


@pytest.mark.parametrize("use_gate", [False, True])
@pytest.mark.parametrize(
    "q_len,window_left,block_size",
    [(1, -1, 1), (1, -1, 2), (1, 3, 2), (2, -1, 2), (2, 3, 2)],
    ids=["plain", "flat-block", "flat-window", "query-block", "query-window"],
)
def test_mla_decode_with_kvcache_composes_projected_value_fallback(
    monkeypatch: pytest.MonkeyPatch,
    use_gate: bool,
    q_len: int,
    window_left: int,
    block_size: int,
) -> None:
    import tokenspeed_kernel.ops.attention.mla as attention_ops
    from tokenspeed_kernel.selection import NoKernelFoundError

    latent = torch.arange(24 * q_len, dtype=torch.float32).reshape(2, q_len, 3, 4) / 16
    q = torch.empty(2, q_len, 3, 6)
    kv_cache = torch.empty(1, 8, 1, 6)
    page_table = torch.zeros(2, 1, dtype=torch.int32)
    cache_seqlens = torch.ones(2, dtype=torch.int32)
    weight = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2) / 32
    raw_gate = torch.linspace(-1, 1, 12 * q_len).reshape(2 * q_len, 6)
    gate = raw_gate if use_gate else None
    output = torch.empty_like(raw_gate)

    def select_decode_kernel(*args, **kwargs):
        if args[1] == "mla_project_value":
            raise NoKernelFoundError
        if args[1] == "mla_decode_projected_value":
            assert kwargs["traits"]["logit_cap"] is True
            raise NoKernelFoundError
        assert args[1] == "mla_decode_with_kvcache"
        # Unwindowed flattened rows carry block-end cache lengths, so the
        # projected-value fallback selects ordinary single-query decode.
        expected_block_size = block_size if window_left >= 0 or q_len > 1 else 1
        assert kwargs["traits"]["noncausal_block_size"] == expected_block_size
        assert kwargs["traits"]["sliding_window"] == (window_left >= 0)
        assert kwargs["traits"]["q_len"] == q_len
        split_decode.name = "split_decode"
        return split_decode

    def split_decode(**kwargs):
        assert kwargs["kv_lora_rank"] == 4
        assert kwargs["qk_rope_head_dim"] == 2
        assert kwargs["logit_cap"] == 2.5
        assert kwargs["softmax_scale"] == 0.75
        assert kwargs["out"] is None
        if window_left >= 0 or q_len > 1:
            assert kwargs["window_left"] == window_left
            assert kwargs["noncausal_block_size"] == block_size
        return latent

    monkeypatch.setattr(attention_ops, "select_kernel", select_decode_kernel)

    returned = attention_ops.mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=8,
        qk_nope_head_dim=2,
        kv_lora_rank=4,
        qk_rope_head_dim=2,
        softmax_scale=0.75,
        window_left=window_left,
        noncausal_block_size=block_size,
        value_weight=weight,
        gate=gate,
        out=output,
        logit_cap=2.5,
    )
    expected = torch.bmm(
        latent.reshape(2 * q_len, 3, 4).transpose(0, 1).contiguous(),
        weight,
    )
    expected = expected.transpose(0, 1).reshape_as(output)
    if gate is not None:
        expected = expected * torch.sigmoid(gate)
    assert returned.data_ptr() == output.data_ptr()
    torch.testing.assert_close(output, expected)


def test_mla_decode_with_kvcache_rejects_invalid_projected_out() -> None:
    q = torch.empty(2, 1, 3, 6)
    kv_cache = torch.empty(1, 8, 1, 6)
    page_table = torch.zeros(2, 1, dtype=torch.int32)
    cache_seqlens = torch.ones(2, dtype=torch.int32)
    weight = torch.empty(3, 4, 2)

    def call(out: torch.Tensor) -> None:
        mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=8,
            qk_nope_head_dim=2,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            softmax_scale=1.0,
            value_weight=weight,
            out=out,
        )

    with pytest.raises(ValueError, match="be contiguous"):
        call(torch.empty(2, 12)[:, ::2])
    with pytest.raises(ValueError, match="match value_weight dtype"):
        call(torch.empty(2, 6, dtype=torch.float64))

    with pytest.raises(ValueError, match="gate requires value_weight"):
        mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=8,
            qk_nope_head_dim=2,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            softmax_scale=1.0,
            gate=torch.empty(2, 6),
        )
    with pytest.raises(ValueError, match="does not support return_lse"):
        mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=8,
            qk_nope_head_dim=2,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            softmax_scale=1.0,
            return_lse=True,
            value_weight=weight,
            out=torch.empty(2, 6),
        )


def test_mla_project_value_fallback_preserves_fp32_gate_math(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.attention.mla as attention_ops
    from tokenspeed_kernel.selection import NoKernelFoundError

    def no_kernel(*args, **kwargs):
        raise NoKernelFoundError

    monkeypatch.setattr(attention_ops, "select_kernel", no_kernel)
    attention = torch.tensor([[[-3.109375]]], dtype=torch.bfloat16)
    weight = torch.ones(1, 1, 1, dtype=torch.bfloat16)
    gate = torch.tensor([[6.21875]], dtype=torch.bfloat16)

    output = attention_ops.mla_project_value(attention, weight, gate=gate)
    expected = (attention.float().reshape(1, 1) * gate.float().sigmoid()).to(
        torch.bfloat16
    )

    torch.testing.assert_close(output, expected, atol=0, rtol=0)
    assert not torch.equal(output, attention.reshape(1, 1) * gate.sigmoid())


@pytest.mark.parametrize("k_major", [False, True], ids=["latent-major", "k-major"])
@pytest.mark.parametrize("batch", [1, 8, 128])
def test_mla_project_value_amd_batches(
    device: str,
    batch: int,
    k_major: bool,
) -> None:
    if not (platform.is_cdna4 or platform.is_cdna5):
        pytest.skip("batched MLA value projection requires CDNA4 or CDNA5")
    if platform.is_cdna4 and (k_major or batch not in {1, 2, 4}):
        pytest.skip("gfx950 MLA value projection takes contiguous batches 1, 2, 4")
    if not k_major and batch > 8:
        pytest.skip("gfx1250 latent-major value projection takes batches up to 8")

    torch.manual_seed(73 + batch)
    attention = torch.randn(batch, 12, 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(12, 512, 128, device=device, dtype=torch.bfloat16)
    contiguous_weight = weight
    if k_major:
        weight = weight.transpose(1, 2).contiguous().transpose(1, 2)
    gate_storage = torch.randn(
        batch,
        3648,
        device=device,
        dtype=torch.bfloat16,
    )
    gate = gate_storage[:, -1536:]
    out = torch.empty(batch, 1536, device=device, dtype=torch.bfloat16)
    expected = torch.einsum("bhl,hlv->bhv", attention, weight).reshape_as(out)
    expected = (expected.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

    if k_major:
        override = "gluon_mla_project_value_k_major_gfx1250"
    elif platform.is_cdna5:
        override = "gluon_mla_project_value_gfx1250"
    else:
        override = "gluon_mla_project_value_gfx950"
    returned = mla_project_value(
        attention,
        weight,
        gate=gate,
        out=out,
        override=override,
    )

    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, expected, atol=0.125, rtol=0.05)
    if k_major and batch <= 8:
        latent_major = mla_project_value(
            attention,
            contiguous_weight,
            gate=gate,
            override="gluon_mla_project_value_gfx1250",
        )
        torch.testing.assert_close(out, latent_major, atol=0, rtol=0)


@pytest.mark.parametrize("heads", [8, 16])
def test_mla_project_value_amd_projects_token_major_rows_in_place(
    device: str, heads: int
) -> None:
    """GLM-5.3's value heads (256 wide, which no registered kernel serves)
    project a prefill chunk's token-major latents straight into the
    token-major output through the batched GEMM's strided views."""
    if not platform.is_amd:
        pytest.skip("the strided batched-GEMM projection is AMD's")
    torch.manual_seed(91 + heads)
    tokens = 777
    attention = torch.randn(tokens, heads, 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(heads, 512, 256, device=device, dtype=torch.bfloat16) / 16
    out = torch.empty(tokens, heads * 256, device=device, dtype=torch.bfloat16)
    expected = torch.einsum("bhl,hlv->bhv", attention.float(), weight.float())

    returned = mla_project_value(attention, weight, out=out)

    assert returned.data_ptr() == out.data_ptr()
    torch.testing.assert_close(
        out.float().view(tokens, heads, 256), expected, rtol=2**-7, atol=2**-7
    )


@pytest.mark.parametrize("batch", [129, 2048])
def test_mla_project_value_cdna5_prefill_fallback_keeps_contiguous_bits(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    batch: int,
) -> None:
    if not platform.is_cdna5:
        pytest.skip("the strided prefill fallback is CDNA5's")
    import tokenspeed_kernel.ops.attention.mla as attention_ops
    from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
    from tokenspeed_kernel.selection import NoKernelFoundError

    def no_kernel(*args, **kwargs):
        raise NoKernelFoundError

    monkeypatch.setattr(attention_ops, "select_kernel", no_kernel)
    torch.manual_seed(97 + batch)
    attention = torch.randn(batch, 12, 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(12, 128, 512, device=device, dtype=torch.bfloat16)
    weight = weight.transpose(1, 2)
    gate = torch.randn(batch, 3648, device=device, dtype=torch.bfloat16)[:, -1536:]

    out = attention_ops.mla_project_value(attention, weight, gate=gate)

    expected = torch.bmm(attention.transpose(0, 1).contiguous(), weight)
    expected = expected.transpose(0, 1).reshape(batch, 1536).contiguous()
    sigmoid_mul(expected, gate)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("gated", [False, True], ids=["no-gate", "strided-gate"])
@pytest.mark.parametrize(
    ("heads", "batch"),
    [(12, 1), (12, 8), (12, 48), (12, 129), (12, 288), (12, 2048)]
    + [(96, 6), (96, 192), (96, 288)],
)
def test_mla_project_value_cdna5_grouped_k_major(
    device: str,
    heads: int,
    batch: int,
    gated: bool,
) -> None:
    if not platform.is_cdna5:
        pytest.skip("the grouped WMMA value projection is CDNA5's")

    torch.manual_seed(131 + batch + heads)
    width = heads * 128
    attention = torch.randn(batch, heads, 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(heads, 128, 512, device=device, dtype=torch.bfloat16)
    weight = weight.transpose(1, 2)
    gate = None
    if gated:
        gate = torch.randn(batch, 2 * width + 576, device=device, dtype=torch.bfloat16)
        gate = gate[:, -width:]
    out = torch.empty(batch, width, device=device, dtype=torch.bfloat16)
    kernel = "gluon_grouped_mla_project_value_gfx1250"

    returned = mla_project_value(attention, weight, gate=gate, out=out, override=kernel)
    first_row = mla_project_value(
        attention[:1],
        weight,
        gate=None if gate is None else gate[:1],
        override=kernel,
    )

    assert returned.data_ptr() == out.data_ptr()
    expected = torch.einsum("bhl,hlv->bhv", attention.float(), weight.float())
    expected = expected.reshape(batch, width).to(torch.bfloat16)
    if gate is not None:
        expected = expected.float() * torch.sigmoid(gate.float())
    torch.testing.assert_close(out.float(), expected.float(), atol=0.125, rtol=0.016)
    # Each row tile accumulates K in the same order, whatever the batch.
    assert torch.equal(out[:1], first_row)


@pytest.mark.parametrize("batch", [2049, 8192])
def test_mla_project_value_cdna5_large_ungated_keeps_contiguous_bits(
    device: str,
    batch: int,
) -> None:
    if not platform.is_cdna5:
        pytest.skip("the grouped WMMA value projection is CDNA5's")

    torch.manual_seed(151 + batch)
    attention = torch.randn(batch, 12, 512, device=device, dtype=torch.bfloat16)
    weight = torch.randn(12, 128, 512, device=device, dtype=torch.bfloat16)
    weight = weight.transpose(1, 2)

    out = mla_project_value(attention, weight)

    expected = torch.bmm(attention.transpose(0, 1).contiguous(), weight)
    expected = expected.transpose(0, 1).reshape(batch, 1536)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("arch", ["nvidia", "cdna5"])
def test_mla_project_value_fallback_writes_projection_directly(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
) -> None:
    import tokenspeed_kernel.ops.attention.mla as attention_ops
    from tokenspeed_kernel.selection import NoKernelFoundError

    def no_kernel(*args, **kwargs):
        raise NoKernelFoundError

    original_bmm = torch.bmm
    bmm_out = None

    def record_bmm(
        input: torch.Tensor,
        mat2: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nonlocal bmm_out
        bmm_out = out
        return original_bmm(input, mat2, out=out)

    monkeypatch.setattr(attention_ops, "select_kernel", no_kernel)
    monkeypatch.setattr(
        attention_ops,
        "current_platform",
        lambda: SimpleNamespace(is_nvidia=arch == "nvidia", is_cdna5=arch == "cdna5"),
    )
    monkeypatch.setattr(torch, "bmm", record_bmm)
    attention = torch.randn(2, 3, 4)
    weight = torch.randn(3, 4, 5)
    expected = torch.einsum("bhl,hlv->bhv", attention, weight).reshape(2, 15)

    output = attention_ops.mla_project_value(attention, weight)

    assert bmm_out is not None
    torch.testing.assert_close(output, expected)


def test_mla_normalize_project_query_cuda_fallback(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.attention.mla as attention_ops
    from tokenspeed_kernel.selection import NoKernelFoundError

    def no_kernel(*args, **kwargs):
        raise NoKernelFoundError

    monkeypatch.setattr(attention_ops, "select_kernel", no_kernel)
    query = torch.randn(2, 64, device=device, dtype=torch.bfloat16)
    kv = torch.randn(2, 32, device=device, dtype=torch.bfloat16)
    query_weight = torch.randn(64, device=device, dtype=torch.bfloat16)
    kv_weight = torch.randn(32, device=device, dtype=torch.bfloat16)
    projection_weight = torch.randn(48, 64, device=device, dtype=torch.bfloat16)
    eps = 1e-6
    query_fp32 = query.float()
    expected_query = (
        query_fp32
        * torch.rsqrt(query_fp32.square().mean(dim=-1, keepdim=True) + eps)
        * query_weight.float()
    ).to(torch.bfloat16)
    kv_fp32 = kv.float()
    expected_kv = (
        kv_fp32
        * torch.rsqrt(kv_fp32.square().mean(dim=-1, keepdim=True) + eps)
        * kv_weight.float()
    ).to(torch.bfloat16)
    expected_output = expected_query @ projection_weight.t()

    returned_query, absorbed_query = attention_ops.mla_normalize_project_query(
        query,
        kv,
        query_weight,
        kv_weight,
        projection_weight,
        eps=eps,
        prepare_absorbed_query=True,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
    )

    assert absorbed_query is None
    torch.testing.assert_close(kv, expected_kv, atol=0, rtol=0)
    torch.testing.assert_close(returned_query, expected_output, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads", [12, 16])
def test_mla_normalize_project_query_split_output(
    device: str,
    require,
    heads: int,
) -> None:
    import tokenspeed_kernel.ops.attention.mla as attention_ops

    require(
        "attention",
        "mla_normalize_project_query",
        "gluon",
        torch.bfloat16,
        "query",
    )
    query = torch.randn(1, 1536, device=device, dtype=torch.bfloat16)
    kv = torch.randn(1, 512, device=device, dtype=torch.bfloat16)
    query_weight = torch.randn(1536, device=device, dtype=torch.bfloat16)
    kv_weight = torch.randn(512, device=device, dtype=torch.bfloat16)
    projection_weight = torch.randn(
        heads * 192, 1536, device=device, dtype=torch.bfloat16
    )
    expected_kv = kv.clone()
    eps = 1e-6

    returned_query, absorbed_query = attention_ops.mla_normalize_project_query(
        query,
        kv,
        query_weight,
        kv_weight,
        projection_weight,
        eps=eps,
        prepare_absorbed_query=True,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        solution="gluon",
    )

    query_fp32 = query.float()
    normalized_query = (
        query_fp32
        * torch.rsqrt(query_fp32.square().mean(dim=-1, keepdim=True) + eps)
        * query_weight.float()
    ).to(torch.bfloat16)
    projected = (normalized_query.float() @ projection_weight.float().t()).to(
        torch.bfloat16
    )
    projected = projected.view(1, heads, 192)
    kv_fp32 = expected_kv.float()
    expected_kv = (
        kv_fp32
        * torch.rsqrt(kv_fp32.square().mean(dim=-1, keepdim=True) + eps)
        * kv_weight.float()
    ).to(torch.bfloat16)

    assert absorbed_query is not None
    torch.testing.assert_close(
        returned_query, projected[..., :128], atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        absorbed_query[..., 512:],
        projected[..., 128:],
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(kv, expected_kv, atol=0, rtol=0)


def test_gfx1250_projected_decode_split_policy() -> None:
    if not current_platform().is_cdna5:
        pytest.skip("K3 projected MLA split policy targets CDNA5")
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (
        _select_projected_value_num_kv_splits,
    )

    def select(batch_size: int, max_seqlen_k: int) -> int:
        return _select_projected_value_num_kv_splits(
            batch_size=batch_size,
            num_sms=256,
            num_q_programs=batch_size,
            max_seqlen_k=max_seqlen_k,
            tile_size=64,
        )

    assert select(1, 64) == 1
    assert select(1, 4097) == 16
    assert select(2, 4097) == 8
    assert select(8, 16384) == 16
    assert select(16, 16384) == 16
    assert select(16, 32768) == 32
    assert select(8, 32769) == 64
    assert select(16, 32769) == 32


def test_gfx950_k3_decode_split_policy() -> None:
    """Bound K3's 16K-capacity BF16-Q decode; fill three waves when a
    long-context drafter folds rows onto the batch."""
    if not current_platform().is_cdna4:
        pytest.skip("K3 FP8 MLA split policy targets CDNA4")
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        _select_num_kv_splits_bh16bn128,
    )

    def select(batch: int, max_seqlen_k: int) -> int:
        return _select_num_kv_splits_bh16bn128(
            batch=batch, max_seqlen_k=max_seqlen_k, block_n=128
        )

    assert select(1, 16_384) == 16
    assert select(1, 300_000) == 128
    # DSpark at KVP8: 4 block positions x 6 head groups per request.
    assert select(24, 262_144) == 32
    assert select(4, 262_144) == 32
    # A 16K-capacity server keeps the half-wave target.
    assert select(64, 16_384) == 2


# Real MLA widths: the fast windowed kernel is registered for these alone.
_QUERY_BLOCK_DIMS = dict(kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128)


def _windowed_decode(q, kv_cache, page_table, cache_seqlens, cache_len, window, block):
    return mla_decode_with_kvcache(
        q=q,
        kv_cache=kv_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=cache_len,
        softmax_scale=(_QUERY_BLOCK_DIMS["kv_lora_rank"] + 64) ** -0.5,
        window_left=window,
        noncausal_block_size=block,
        **_QUERY_BLOCK_DIMS,
    )


@pytest.mark.skipif(
    not platform.is_blackwell_plus,
    reason="the query-axis block MLA decode is a Blackwell CuteDSL kernel",
)
@pytest.mark.parametrize("window", [129, -1], ids=["windowed", "full-attention"])
def test_mla_block_decode_agrees_across_both_block_layouts(
    device: str, window: int
) -> None:
    """One flattened row per block position, or the block on the query axis.

    The two spell the same mask and dispatch to different kernels, so agreeing
    is what makes the layout a caller's choice rather than a semantic one. A
    draft mixes windowed and full-attention layers, so both masks have to hold.
    """
    torch.manual_seed(91)
    block, context_len, page_size, heads = 8, 177, 64, 8
    cache_len = context_len + block
    qk_head_dim = (
        _QUERY_BLOCK_DIMS["kv_lora_rank"] + _QUERY_BLOCK_DIMS["qk_rope_head_dim"]
    )
    pages = math.ceil(cache_len / page_size)

    assert supports_mla_decode_query_blocks(
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        page_size=page_size,
        num_q_heads=heads,
        q_len=block,
        kv_lora_rank=_QUERY_BLOCK_DIMS["kv_lora_rank"],
        qk_rope_head_dim=_QUERY_BLOCK_DIMS["qk_rope_head_dim"],
        sliding_window=window >= 0,
        noncausal_block_size=block,
    )

    q = torch.randn(block, heads, qk_head_dim, device=device, dtype=torch.bfloat16) / 8
    kv_cache = (
        torch.randn(
            pages, page_size, 1, qk_head_dim, device=device, dtype=torch.bfloat16
        )
        / 8
    )
    table = torch.arange(pages, device=device, dtype=torch.int32)
    lens = torch.full((1,), cache_len, device=device, dtype=torch.int32)

    flattened = _windowed_decode(
        q.unsqueeze(1),
        kv_cache,
        table.repeat(block, 1),
        lens.repeat(block),
        cache_len,
        window,
        block,
    )
    query_axis = _windowed_decode(
        q.unsqueeze(0),
        kv_cache,
        table.unsqueeze(0),
        lens,
        cache_len,
        window,
        block,
    )
    torch.testing.assert_close(
        query_axis.reshape(block, heads, -1).float(),
        flattened.reshape(block, heads, -1).float(),
        rtol=2e-2,
        atol=2e-2,
    )


def test_query_block_support_declines_what_the_fast_kernel_never_declared() -> None:
    """A caller that gets False keeps the flattened form the portable kernel reads."""
    probe = dict(
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        page_size=64,
        num_q_heads=8,
        q_len=8,
        sliding_window=True,
        noncausal_block_size=8,
        **{k: v for k, v in _QUERY_BLOCK_DIMS.items() if k != "qk_nope_head_dim"},
    )
    assert not supports_mla_decode_query_blocks(**{**probe, "page_size": 128})
    assert not supports_mla_decode_query_blocks(**{**probe, "kv_lora_rank": 8})
    assert not supports_mla_decode_query_blocks(**{**probe, "solution": "triton"})
    # A block of one is ordinary decode or target verify, never a proposal.
    assert not supports_mla_decode_query_blocks(**{**probe, "q_len": 1})


def test_query_block_support_distinguishes_causal_fp8_from_other_masks() -> None:
    if not current_platform().is_cdna4:
        pytest.skip("causal FP8 query blocks target CDNA4")
    probe = dict(
        q_dtype=torch.float8_e4m3fn,
        kv_dtype=torch.float8_e4m3fn,
        page_size=64,
        num_q_heads=12,
        q_len=4,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        sliding_window=False,
        noncausal_block_size=1,
        solution="gluon",
    )
    assert supports_mla_decode_query_blocks(**probe)
    # Ordinary decode, non-causal draft blocks, windows and BF16 queries keep
    # their existing kernels and flattened rows.
    assert not supports_mla_decode_query_blocks(**{**probe, "q_len": 1})
    assert not supports_mla_decode_query_blocks(**{**probe, "noncausal_block_size": 4})
    assert not supports_mla_decode_query_blocks(**{**probe, "sliding_window": True})
    assert not supports_mla_decode_query_blocks(**{**probe, "q_dtype": torch.bfloat16})


@pytest.mark.parametrize("solution", [None, "triton"])
def test_fp8_swa_latent_1024_with_strided_pages(solution):
    torch.manual_seed(194)
    lengths = [31, 32, 33, 512, 513, 514, 1050]
    batch, heads, page_size, width = len(lengths), 8, 32, 1088
    pages_per_request = math.ceil(max(lengths) / page_size)
    pages = batch * pages_per_request
    storage = (torch.randn(pages, page_size + 3, 1, width, device="cuda") / 4).to(
        torch.float8_e4m3fn
    )
    cache = storage[:, :page_size]
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(
        batch, pages_per_request
    )
    query = (torch.randn(batch, 1, heads, width, device="cuda") / 4).to(
        torch.float8_e4m3fn
    )
    out, lse = mla_decode_with_kvcache(
        q=query,
        kv_cache=cache,
        page_table=table,
        cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        max_seqlen_k=max(lengths),
        qk_nope_head_dim=192,
        kv_lora_rank=1024,
        qk_rope_head_dim=64,
        softmax_scale=256**-0.5,
        window_left=512,
        return_lse=True,
        solution=solution,
    )
    for row, length in enumerate(lengths):
        positions = torch.arange(max(0, length - 513), length, device="cuda")
        keys = cache[
            table[row, positions // page_size], positions % page_size, 0
        ].float()
        logits = query[row, 0].float() @ keys.T * (256**-0.5)
        ref = logits.softmax(-1) @ keys[:, :1024]
        torch.testing.assert_close(out[row, 0].float(), ref, atol=0.01, rtol=0.01)
        torch.testing.assert_close(
            lse[row, 0], logits.logsumexp(-1), atol=1e-4, rtol=1e-4
        )


@pytest.mark.skipif(
    not (platform.is_cdna4 or platform.is_cdna5),
    reason="the split window MLA decode targets CDNA4 and CDNA5",
)
@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.float8_e4m3fn, torch.float8_e4m3fn),
    ],
    ids=["bf16", "fp8"],
)
@pytest.mark.parametrize(
    "block,heads,window,lengths",
    [
        # A padded request (no keys), contexts shorter than the window, and
        # windows cut mid-page or spread over several programs.
        (6, 12, 1023, [0, 7, 300, 1029, 1030, 40_000]),
        # All heads of a request on each rank, as KVP8 runs the draft: enough
        # programs that each row reads its window in one pass.
        (8, 96, 1023, [8, 9, 64, 65, 100, 1000, 1031, 1500, 2048, 3000, 5000]),
        (1, 20, 127, [1, 128, 129, 4096]),
    ],
    ids=["dflash-block", "kvp8-heads", "decode-window"],
)
@pytest.mark.parametrize("return_lse", [False, True], ids=["output", "lse"])
def test_mla_window_decode_matches_reference_and_captures(
    device: str,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    block: int,
    heads: int,
    window: int,
    lengths: list[int],
    return_lse: bool,
) -> None:
    torch.manual_seed(7)
    page_size, requests = 64, len(lengths)
    pages_per_request = max(math.ceil(max(lengths) / page_size), 1)
    pages = requests * pages_per_request
    kv_cache = (torch.randn(pages, page_size, 1, 576, device=device) / 2).to(kv_dtype)
    table = torch.randperm(pages, device=device, dtype=torch.int32).view(requests, -1)
    table = table.repeat_interleave(block, 0)
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    lens = lens.repeat_interleave(block)
    q = (torch.randn(requests * block, 1, heads, 576, device=device) / 4).to(q_dtype)
    scale = 192**-0.5
    out = torch.empty(q.shape[:-1] + (512,), device=device, dtype=torch.bfloat16)

    def run() -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=table,
            cache_seqlens=lens,
            max_seqlen_k=max(lengths),
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=scale,
            return_lse=return_lse,
            out=out,
            window_left=window,
            noncausal_block_size=block,
            override=(
                "triton_mla_window_decode_with_kvcache"
                if platform.is_cdna4
                else "triton_mla_window_decode_with_kvcache_gfx1250"
            ),
        )

    result = run()
    output, lse = result if return_lse else (result, None)
    assert output.data_ptr() == out.data_ptr()

    expected = torch.zeros(q.shape[:-1] + (512,), device=device)
    expected_lse = torch.full(q.shape[:-1], float("-inf"), device=device)
    for row in range(q.shape[0]):
        length = int(lens[row])
        start = max(0, length - block - window + row % block)
        positions = torch.arange(start, length, device=device)
        if positions.numel() == 0:
            continue
        keys = kv_cache[
            table[row, positions // page_size].long(), positions % page_size, 0
        ].float()
        logits = q[row, 0].float() @ keys.T * scale
        expected[row, 0] = logits.softmax(-1) @ keys[:, :512]
        expected_lse[row, 0] = logits.logsumexp(-1)
    torch.testing.assert_close(output.float(), expected, atol=1e-2, rtol=1e-2)
    if return_lse:
        torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=1e-4)

    eager = output.clone()
    out.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)


@pytest.mark.skipif(
    not platform.is_cdna5,
    reason="the windowed query-block MLA decode targets CDNA5",
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize(
    "block,heads,window,lengths",
    [
        # A padded request (no keys), contexts shorter than the window, and
        # windows cut mid-page or spread over several splits.
        (6, 12, 1023, [0, 7, 300, 1029, 1030, 40_000]),
        (8, 12, 1023, [8, 9, 64, 65, 100, 1000, 1031, 1500, 2048, 3000, 5000]),
        (16, 12, 1023, [16, 1039, 5000]),
        (5, 16, 127, [5, 128, 129, 4096]),
        # More block queries than CUs, so each program holds two queries.
        (6, 12, 1023, [0] + [6 + 97 * i for i in range(47)]),
    ],
    ids=["dflash-block6", "dflash-block8", "block16", "short-window", "two-per-program"],
)
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "whole-block"])
@pytest.mark.parametrize("return_lse", [False, True], ids=["output", "lse"])
def test_mla_window_decode_query_blocks_match_reference_and_capture(
    device: str,
    dtype: torch.dtype,
    block: int,
    heads: int,
    window: int,
    lengths: list[int],
    causal: bool,
    return_lse: bool,
) -> None:
    torch.manual_seed(7)
    page_size, requests = 64, len(lengths)
    pages_per_request = max(math.ceil(max(lengths) / page_size), 1)
    pages = requests * pages_per_request
    kv_cache = (torch.randn(pages, page_size, 1, 576, device=device) / 2).to(dtype)
    table = torch.randperm(pages, device=device, dtype=torch.int32).view(requests, -1)
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    q = (torch.randn(requests, block, heads, 576, device=device) / 4).to(dtype)
    scale = 192**-0.5
    out = torch.empty(q.shape[:-1] + (512,), device=device, dtype=torch.bfloat16)

    def run() -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=table,
            cache_seqlens=lens,
            max_seqlen_k=max(lengths),
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=scale,
            return_lse=return_lse,
            out=out,
            window_left=window,
            noncausal_block_size=1 if causal else block,
            override="gluon_mla_window_decode_query_blocks_gfx1250",
        )

    result = run()
    output, lse = result if return_lse else (result, None)
    assert output.data_ptr() == out.data_ptr()

    expected = torch.zeros(q.shape[:-1] + (512,), device=device)
    expected_lse = torch.full(q.shape[:-1], float("-inf"), device=device)
    for request, length in enumerate(lengths):
        for query in range(block):
            # Query j sits at key length - block + j and sees the window
            # before it, up to itself or to the block's end.
            start = max(0, length - block - window + query)
            end = length - block + query + 1 if causal else length
            positions = torch.arange(start, max(start, end), device=device)
            if positions.numel() == 0:
                continue
            keys = kv_cache[
                table[request, positions // page_size].long(), positions % page_size, 0
            ].float()
            logits = q[request, query].float() @ keys.T * scale
            expected[request, query] = logits.softmax(-1) @ keys[:, :512]
            expected_lse[request, query] = logits.logsumexp(-1)
    torch.testing.assert_close(output.float(), expected, atol=1e-2, rtol=1e-2)
    if return_lse:
        torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=1e-4)

    eager = output.clone()
    out.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)
