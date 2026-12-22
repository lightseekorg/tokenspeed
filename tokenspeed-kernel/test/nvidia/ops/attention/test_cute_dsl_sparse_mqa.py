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

"""Blackwell SM100/SM103 CuTe DSL Sparse-MQA kernel tests (selection, numerics, no-recompile, >2^31 offsets, CUDA graph)."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_sparse_mqa_decode,
    dsa_sparse_mqa_prefill,
)
from tokenspeed_kernel.ops.attention.prologue import (
    LatentKVCache,
    PackedFP8Rows,
    latent_store,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_cute_compile

_PLATFORM = current_platform()
_IS_SM100_OR_SM103 = _PLATFORM.is_nvidia and _PLATFORM.arch_version in (
    ArchVersion(10, 0),
    ArchVersion(10, 3),
)
pytestmark = pytest.mark.skipif(
    not _IS_SM100_OR_SM103,
    reason="CuTe DSL Sparse-MQA kernel targets NVIDIA SM100/SM103",
)

_HEAD_DIM = 256
_ROW_BYTES = 528


def _dequant_fp8_rows(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    slots = packed.shape[0]
    codes = packed[:, :512].view(torch.float8_e4m3fn).float().reshape(slots, 4, 128)
    scales = packed[:, 512:].view(torch.float32).reshape(slots, 4, 1)
    kv = (codes * scales).reshape(slots, 512)
    return kv[:, :256], kv[:, 256:]


def _reference_mqa(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads, dim = q.shape
    out = torch.zeros((tokens, heads, dim), dtype=torch.float32, device=q.device)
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
        logits = torch.matmul(q_f32[t], k_f32[slots].T) * scale
        lse[t] = torch.logsumexp(logits, dim=-1)
        out[t] = torch.matmul(torch.softmax(logits, dim=-1), v_f32[slots])
    return out.to(q.dtype), lse


@pytest.mark.parametrize("mode", ["dsa_decode", "dsa_prefill"])
@pytest.mark.parametrize("num_heads", [8, 16, 32])
@pytest.mark.parametrize("is_fp8", [True, False])
@pytest.mark.parametrize("return_lse", [False, True])
def test_cute_dsl_sparse_mqa_is_selected_over_triton(
    mode: str, num_heads: int, is_fp8: bool, return_lse: bool
) -> None:
    sig = format_signature(q=dense_tensor_format(torch.bfloat16))
    traits = {
        "num_heads": num_heads,
        "head_dim": _HEAD_DIM,
        "qk_nope_head_dim": 512,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 0,
        "page_size": 64,
        "topk": 2048,
        "has_kv_cache": not is_fp8,
        "has_sparse_kv_cache": is_fp8,
        "topk_layout": "global_slots",
        "logit_cap": False,
        "return_lse": return_lse,
        "q_len": 1,
        "sparse_mqa": True,
    }
    kernel = select_kernel(
        "attention",
        mode,
        sig,
        traits=traits,
        features=frozenset({"sparse_mqa"}),
    )
    expected = (
        "cute_dsl_dsa_sparse_mqa_decode"
        if mode == "dsa_decode"
        else "cute_dsl_dsa_sparse_mqa_prefill"
    )
    assert kernel.name == expected


@pytest.mark.parametrize("tokens", [1, 7, 160])  # split-KV (1, 7) and unsplit (160)
@pytest.mark.parametrize("num_heads", [8, 16, 32])
@pytest.mark.parametrize("is_fp8", [True, False])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("cache_rank", [4, 3])
def test_cute_dsl_sparse_mqa_split_and_unsplit_vs_reference(
    tokens: int, num_heads: int, is_fp8: bool, return_lse: bool, cache_rank: int
) -> None:
    torch.manual_seed(200 + tokens + num_heads + int(is_fp8) * 17)
    device = "cuda"
    page_size = 64
    num_pages = 40
    total_slots = num_pages * page_size
    topk = 2048
    scale = _HEAD_DIM**-0.5

    q = torch.randn(tokens, num_heads, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    kv_raw = torch.randn(total_slots, 512, dtype=torch.bfloat16, device=device)
    all_slots = torch.arange(total_slots, dtype=torch.int64, device=device)

    if is_fp8:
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
        k_ref, v_ref = _dequant_fp8_rows(flat_packed)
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

    topk_slots = torch.full((tokens, topk), -1, dtype=torch.int32, device=device)
    topk_lens = torch.empty((tokens,), dtype=torch.int32, device=device)
    for t in range(tokens):
        length = [0, 13, 129, 513, 1024, 2048][t % 6]
        topk_lens[t] = length
        if length > 0:
            topk_slots[t, :length] = torch.randperm(
                total_slots, device=device, dtype=torch.int32
            )[:length]
            if length > 10:
                topk_slots[t, 5] = -1

    # A rank-3 view drops the head dim: [pages, page_size, row].
    if cache_rank == 3:
        kv_cache = kv_cache.squeeze(2)
    fn = dsa_sparse_mqa_decode if tokens < 64 else dsa_sparse_mqa_prefill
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
        softmax_scale=scale,
        page_size=page_size,
        return_lse=return_lse,
        slot_order="selection",
        solution="cute_dsl",
    )
    if return_lse:
        got_out, got_lse = got
    else:
        got_out, got_lse = got, None

    # Compare against both Triton fallback and FP32 PyTorch reference on sampled rows.
    trit = fn(
        q=q,
        kv_cache=None if is_fp8 else kv_cache,
        sparse_kv_cache=kv_cache if is_fp8 else None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=total_slots,
        qk_nope_head_dim=_HEAD_DIM,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=scale,
        page_size=page_size,
        return_lse=return_lse,
        slot_order="selection",
        solution="triton",
    )
    trit_out, trit_lse = trit if return_lse else (trit, None)
    torch.testing.assert_close(got_out, trit_out, rtol=1e-2, atol=1e-2)
    if return_lse:
        assert got_lse is not None and trit_lse is not None
        finite = torch.isfinite(trit_lse)
        assert torch.equal(torch.isfinite(got_lse), finite)
        if finite.any():
            torch.testing.assert_close(
                got_lse[finite], trit_lse[finite], rtol=1e-3, atol=1e-3
            )

    check_rows = min(tokens, 6)
    ref_out, ref_lse = _reference_mqa(
        q[:check_rows],
        k_ref,
        v_ref,
        topk_slots[:check_rows],
        topk_lens[:check_rows],
        scale,
    )
    torch.testing.assert_close(got_out[:check_rows], ref_out, rtol=1e-2, atol=1e-2)
    if return_lse:
        assert got_lse is not None
        finite = torch.isfinite(ref_lse)
        assert torch.equal(torch.isfinite(got_lse[:check_rows]), finite)
        if finite.any():
            torch.testing.assert_close(
                got_lse[:check_rows][finite], ref_lse[finite], rtol=1e-3, atol=1e-3
            )


def test_cute_dsl_sparse_mqa_no_recompile_and_cuda_graph() -> None:
    """Runtime token counts, head counts sharing tile_n, topk widths, and strides must not recompile."""
    torch.manual_seed(303)
    device = "cuda"
    kv_fp8 = torch.zeros((32, 64, 1, _ROW_BYTES), dtype=torch.uint8, device=device)
    kv_raw = torch.randn(32 * 64, 512, dtype=torch.bfloat16, device=device)
    latent_store(
        kv_raw,
        kv_lora_rank=512,
        cache=LatentKVCache(
            PackedFP8Rows(kv_fp8, scale_floor=0.0),
            False,
            torch.arange(32 * 64, dtype=torch.int64, device=device),
            None,
        ),
    )

    def run(tokens: int, heads: int, topk: int, scale: float):
        q = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16, device=device)
        slots = torch.randint(
            0, 32 * 64, (tokens, topk), dtype=torch.int32, device=device
        )
        lens = torch.full((tokens,), topk, dtype=torch.int32, device=device)
        fn = dsa_sparse_mqa_decode if tokens < 160 else dsa_sparse_mqa_prefill
        return fn(
            q=q,
            kv_cache=None,
            sparse_kv_cache=kv_fp8,
            topk_slots=slots,
            topk_lens=lens,
            max_seqlen_k=32 * 64,
            qk_nope_head_dim=_HEAD_DIM,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            softmax_scale=scale,
            page_size=64,
            slot_order="selection",
            solution="cute_dsl",
        )

    # Warm split (tokens=4) and unsplit (tokens=200) for tile_n=16.
    _ = run(4, 16, 2048, 256**-0.5)
    _ = run(200, 16, 2048, 256**-0.5)

    with assert_no_cute_compile():
        for tokens, heads, topk, scale in (
            (1, 8, 512, 256**-0.5),
            (3, 16, 1024, 0.05),
            (9, 8, 2048, 256**-0.5),
            (180, 8, 512, 0.08),
            (256, 16, 2048, 256**-0.5),
        ):
            _ = run(tokens, heads, topk, scale)

    # CUDA graph replay for decode (split-KV) with live input mutation.
    q_g = torch.randn(4, 16, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    slots_g = torch.randint(0, 32 * 64, (4, 2048), dtype=torch.int32, device=device)
    lens_g = torch.tensor([128, 512, 1024, 2048], dtype=torch.int32, device=device)
    out_g = torch.empty_like(q_g)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            dsa_sparse_mqa_decode(
                q=q_g,
                kv_cache=None,
                sparse_kv_cache=kv_fp8,
                topk_slots=slots_g,
                topk_lens=lens_g,
                max_seqlen_k=32 * 64,
                qk_nope_head_dim=_HEAD_DIM,
                kv_lora_rank=512,
                qk_rope_head_dim=0,
                softmax_scale=256**-0.5,
                page_size=64,
                out=out_g,
                slot_order="selection",
                solution="cute_dsl",
            )
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        dsa_sparse_mqa_decode(
            q=q_g,
            kv_cache=None,
            sparse_kv_cache=kv_fp8,
            topk_slots=slots_g,
            topk_lens=lens_g,
            max_seqlen_k=32 * 64,
            qk_nope_head_dim=_HEAD_DIM,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            softmax_scale=256**-0.5,
            page_size=64,
            out=out_g,
            slot_order="selection",
            solution="cute_dsl",
        )
    q_g.normal_()
    expected = dsa_sparse_mqa_decode(
        q=q_g,
        kv_cache=None,
        sparse_kv_cache=kv_fp8,
        topk_slots=slots_g,
        topk_lens=lens_g,
        max_seqlen_k=32 * 64,
        qk_nope_head_dim=_HEAD_DIM,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=256**-0.5,
        page_size=64,
        slot_order="selection",
        solution="triton",
    )
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_g, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("is_fp8", [True, False])
def test_cute_dsl_sparse_mqa_past_int32_byte_offsets(is_fp8: bool) -> None:
    """Far-end cache slots whose byte offset exceeds 2^31 must not wrap in int32."""
    torch.manual_seed(404 + int(is_fp8))
    device = "cuda"
    row_bytes = _ROW_BYTES if is_fp8 else 512 * 2
    first_slot = (2**31 + row_bytes - 1) // row_bytes + 4
    num_live = 16
    capacity = first_slot + num_live
    live_slots = torch.arange(first_slot, capacity, dtype=torch.int64, device=device)
    kv_live = torch.randn(num_live, 512, dtype=torch.bfloat16, device=device)

    if is_fp8:
        kv_cache = torch.zeros(
            (capacity, 1, _ROW_BYTES), dtype=torch.uint8, device=device
        )
        latent_store(
            kv_live,
            kv_lora_rank=512,
            cache=LatentKVCache(
                PackedFP8Rows(kv_cache, scale_floor=0.0), False, live_slots, None
            ),
        )
        k_live, v_live = _dequant_fp8_rows(kv_cache[first_slot:, 0])
    else:
        kv_cache = torch.zeros((capacity, 1, 512), dtype=torch.bfloat16, device=device)
        latent_store(
            kv_live,
            kv_lora_rank=512,
            cache=LatentKVCache(kv_cache, False, live_slots, None),
        )
        k_live, v_live = kv_live[:, :256], kv_live[:, 256:]

    q = torch.randn(2, 16, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    topk_slots = torch.full((2, 512), -1, dtype=torch.int32, device=device)
    topk_slots[:, :num_live] = live_slots.to(torch.int32).unsqueeze(0)
    topk_lens = torch.full((2,), num_live, dtype=torch.int32, device=device)
    scale = _HEAD_DIM**-0.5

    got = dsa_sparse_mqa_decode(
        q=q,
        kv_cache=None if is_fp8 else kv_cache,
        sparse_kv_cache=kv_cache if is_fp8 else None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=capacity,
        qk_nope_head_dim=_HEAD_DIM,
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        softmax_scale=scale,
        page_size=64,
        slot_order="selection",
        solution="cute_dsl",
    )
    local_slots = (
        torch.arange(num_live, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(2, -1)
    )
    ref, _ = _reference_mqa(q, k_live, v_live, local_slots, topk_lens, scale)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


def test_cute_dsl_sparse_mqa_misaligned_q_strides_and_strided_out() -> None:
    """A q view whose base or row/head strides are not 16-byte aligned matches
    the aligned result; an out or KV cache the kernel cannot address is
    rejected rather than copied."""
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl.sparse_mqa import (
        launch_cute_dsl_sparse_mqa,
    )

    torch.manual_seed(511)
    device = "cuda"
    page_size, num_pages, topk, tokens, num_heads = 64, 8, 64, 5, 8
    total_slots = page_size * num_pages
    kv_cache = torch.randn(
        (num_pages, page_size, 1, 512), dtype=torch.bfloat16, device=device
    )
    topk_slots = torch.randint(
        0, total_slots, (tokens, topk), dtype=torch.int32, device=device
    )
    topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device=device)
    q = torch.randn(tokens, num_heads, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    # Pad each head and each row by one element: strides 257 and 8 * 257 + 1.
    wide = torch.zeros(
        tokens, num_heads * (_HEAD_DIM + 1) + 1, dtype=torch.bfloat16, device=device
    )
    q_odd = wide[:, : num_heads * (_HEAD_DIM + 1)].view(
        tokens, num_heads, _HEAD_DIM + 1
    )[:, :, :_HEAD_DIM]
    q_odd.copy_(q)
    assert q_odd.stride(0) % 8 != 0 and q_odd.stride(1) % 8 != 0

    def run(query, out=None):
        return launch_cute_dsl_sparse_mqa(
            query,
            kv_cache,
            None,
            topk_slots,
            topk_lens,
            softmax_scale=_HEAD_DIM**-0.5,
            k_scale=1.0,
            return_lse=False,
            out=out,
            enable_pdl=False,
        )

    torch.testing.assert_close(run(q_odd), run(q), rtol=0, atol=0)
    # Contiguous but two bytes past a 16-byte boundary.
    flat = torch.zeros(q.numel() + 1, dtype=torch.bfloat16, device=device)
    q_offset = flat[1:].view(tokens, num_heads, _HEAD_DIM)
    q_offset.copy_(q)
    assert q_offset.is_contiguous() and q_offset.data_ptr() % 16 != 0
    torch.testing.assert_close(run(q_offset), run(q), rtol=0, atol=0)

    strided_out = torch.empty(
        num_heads, tokens, _HEAD_DIM, dtype=torch.bfloat16, device=device
    ).transpose(0, 1)
    fp32_out = torch.empty(tokens, num_heads, _HEAD_DIM, device=device)
    offset_out = torch.empty(
        tokens * num_heads * _HEAD_DIM + 1, dtype=torch.bfloat16, device=device
    )[1:].view(tokens, num_heads, _HEAD_DIM)
    for bad_out in (strided_out, fp32_out, offset_out):
        with pytest.raises(ValueError, match="16-byte aligned out"):
            run(q, out=bad_out)
    # An override bypasses signature matching; an aligned E4M3 query would
    # otherwise be read, and its result written, through BF16 pointers.
    for out in (None, torch.empty_like(q, dtype=torch.float8_e4m3fn)):
        with pytest.raises(ValueError, match="requires bfloat16 q"):
            run(q.to(torch.float8_e4m3fn), out=out)

    # A packed FP8 cache view four bytes into its storage.
    packed = torch.zeros(
        total_slots * _ROW_BYTES + 4, dtype=torch.uint8, device=device
    )[4:].view(total_slots, 1, _ROW_BYTES)
    # BF16 rows whose 512 channels sit every other element of 1024.
    strided_bf16 = torch.zeros(
        total_slots, 1, 1024, dtype=torch.bfloat16, device=device
    )[..., ::2]
    with pytest.raises(ValueError, match="unit channel stride"):
        launch_cute_dsl_sparse_mqa(
            q,
            strided_bf16,
            None,
            topk_slots,
            topk_lens,
            softmax_scale=_HEAD_DIM**-0.5,
            k_scale=1.0,
            return_lse=False,
            out=None,
            enable_pdl=False,
        )
    with pytest.raises(ValueError, match="16-byte aligned base"):
        launch_cute_dsl_sparse_mqa(
            q,
            None,
            packed,
            topk_slots,
            topk_lens,
            softmax_scale=_HEAD_DIM**-0.5,
            k_scale=1.0,
            return_lse=False,
            out=None,
            enable_pdl=False,
        )


@pytest.mark.parametrize("batch", [2, 0])
def test_cute_dsl_and_triton_return_token_major_outputs(batch: int) -> None:
    """A [batch, q_len, heads, 256] query returns [batch * q_len, heads, 256]
    from both the CuTe DSL and the Triton core, empty input included."""
    torch.manual_seed(611)
    device = "cuda"
    # topk is one the CuTe DSL registration serves.
    page_size, num_pages, topk, q_len, num_heads = 64, 8, 512, 3, 8
    total_slots = page_size * num_pages
    tokens = batch * q_len
    kv_cache = torch.randn(
        (num_pages, page_size, 1, 512), dtype=torch.bfloat16, device=device
    )
    q = torch.randn(
        batch, q_len, num_heads, _HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    topk_slots = torch.randint(
        0, total_slots, (tokens, topk), dtype=torch.int32, device=device
    )
    topk_lens = torch.full((tokens,), topk, dtype=torch.int32, device=device)

    def run(solution):
        return dsa_sparse_mqa_decode(
            q=q,
            kv_cache=kv_cache,
            sparse_kv_cache=None,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            max_seqlen_k=total_slots,
            qk_nope_head_dim=_HEAD_DIM,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            softmax_scale=_HEAD_DIM**-0.5,
            page_size=page_size,
            return_lse=False,
            slot_order="selection",
            solution=solution,
        )

    cute, triton_out = run("cute_dsl"), run("triton")
    assert cute.shape == triton_out.shape == (tokens, num_heads, _HEAD_DIM)
    torch.testing.assert_close(cute, triton_out, rtol=1e-2, atol=1e-2)
