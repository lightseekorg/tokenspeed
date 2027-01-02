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

from __future__ import annotations

import math

import pytest
import torch
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.numerics.torch.attention.dsa import (
    dsa_pack_fp8_sparse_kv,
    torch_dsa_compact_index_pages,
    torch_dsa_logits_topk,
    torch_dsa_sparse_attention,
)
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode,
    dsa_decode_topk,
    dsa_prefill,
    dsa_prefill_dcp_records,
    dsa_prefill_dcp_records_supported,
    dsa_prefill_topk,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    prefill_topk_to_global_slots as dsa_prefill_topk_to_global_slots,
)
from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
    dispatch_dcp_attention_partials,
)
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    encode_index_k_scale,
    index_k_scale_dtype,
    index_k_scale_ue8m0,
    round_index_k_scale,
)
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError

torch.manual_seed(42)


def _pack_index_k_cache(
    index_k: torch.Tensor,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = index_k.shape[1]
    num_groups = head_dim // 128
    row_bytes = head_dim + num_groups * 4
    num_slots = index_k.shape[0]
    num_pages = num_slots // page_size
    packed = torch.empty(
        (num_slots, row_bytes),
        device=index_k.device,
        dtype=torch.uint8,
    )
    x = index_k.float().reshape(num_slots, num_groups, 128)
    # The scale as the plane stores it (rounded up to a power of two on Blackwell).
    scale = round_index_k_scale(
        x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-6) / 448.0
    )
    x_fp8 = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    flat = packed.reshape(-1)
    page_bytes = page_size * row_bytes
    fp8_view = torch.as_strided(
        flat.view(torch.float8_e4m3fn),
        (num_pages, page_size, head_dim),
        (page_bytes, head_dim, 1),
    )
    scale_view = torch.as_strided(
        flat.view(index_k_scale_dtype()),
        (num_pages, page_size, num_groups),
        (page_bytes // 4, num_groups, 1),
        (page_size * head_dim) // 4,
    )
    fp8_view.copy_(x_fp8.reshape(num_pages, page_size, head_dim))
    scale_view.copy_(
        encode_index_k_scale(scale).reshape(num_pages, page_size, num_groups)
    )
    return packed, (x_fp8.float() * scale).reshape_as(index_k)


def _assert_topk_sets_match(
    actual: torch.Tensor,
    actual_lens: torch.Tensor,
    expected: torch.Tensor,
    expected_lens: torch.Tensor,
) -> None:
    torch.testing.assert_close(actual_lens.cpu(), expected_lens.cpu())
    for row in range(actual.shape[0]):
        count = int(expected_lens[row].item())
        assert set(actual[row, :count].tolist()) == set(expected[row, :count].tolist())
        assert (actual[row, count:] == -1).all()


def test_dsa_decode_topk_fp8(device: str, require) -> None:
    require("attention", "dsa_decode_topk", "triton", torch.bfloat16, "q")

    page_size = 64
    topk = 512
    q = torch.randn((3, 2, 128), device=device, dtype=torch.bfloat16)
    weights = torch.randn((3, 2), device=device, dtype=torch.float32)
    packed_index_k, index_k = _pack_index_k_cache(
        torch.randn((4 * page_size, 128), device=device, dtype=torch.bfloat16),
        page_size,
    )
    seq_lens = torch.tensor([20, 65, 3], device=device, dtype=torch.int32)
    block_table = torch.tensor(
        [[1, 3], [0, 2], [2, 1]], device=device, dtype=torch.int32
    )

    plan = make_dsa_decode_plan(
        q,
        weights,
        seq_lens,
        packed_index_k,
        page_size=page_size,
        topk=topk,
        batch_invariant=False,
        solution="triton",
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    topk_slots, topk_lens = dsa_decode_topk(
        q,
        weights,
        seq_lens,
        block_table,
        plan=plan,
        index_k_cache=packed_index_k,
        softmax_scale=128 ** (-0.5),
    )

    expected = torch.full_like(topk_slots, -1)
    expected_lens = torch.minimum(seq_lens, torch.full_like(seq_lens, topk))
    for token in range(q.shape[0]):
        scores = []
        slots = []
        for offset in range(int(seq_lens[token].item())):
            page = int(block_table[token, offset // page_size].item())
            slot = page * page_size + offset % page_size
            per_head = (q[token].float() * index_k[slot].float()).sum(dim=-1)
            scores.append((per_head.relu() * weights[token]).sum() * (128**-0.5))
            slots.append(slot)
        local = torch.topk(
            torch.stack(scores), int(expected_lens[token].item())
        ).indices
        expected[token, : local.numel()] = torch.tensor(
            [slots[int(i)] for i in local.tolist()], device=device, dtype=torch.int32
        )

    _assert_topk_sets_match(topk_slots, topk_lens, expected, expected_lens)


@pytest.mark.parametrize("q_len_per_req", [2, 4, 7, 8])
def test_dsa_decode_topk_fp8_mtp(device: str, q_len_per_req: int, require) -> None:
    """Per-request (MTP) decode: seq_lens/block_table are per-request and the
    kernel derives each token's causal bound seq_lens[req] - (q-1) + j."""
    require("attention", "dsa_decode_topk", "triton", torch.bfloat16, "q")

    page_size = 64
    topk = 512
    num_reqs = 2
    pages = 8  # capacity 8*64=512 >= topk
    tokens = num_reqs * q_len_per_req
    q = torch.randn((tokens, 2, 128), device=device, dtype=torch.bfloat16)
    weights = torch.randn((tokens, 2), device=device, dtype=torch.float32)
    packed_index_k, index_k = _pack_index_k_cache(
        torch.randn((pages * page_size, 128), device=device, dtype=torch.bfloat16),
        page_size,
    )
    seq_lens = torch.tensor([200, 130], device=device, dtype=torch.int32)  # per-req
    block_table = (
        torch.arange(pages, device=device, dtype=torch.int32)
        .view(1, -1)
        .repeat(num_reqs, 1)
    )

    plan = make_dsa_decode_plan(
        q,
        weights,
        seq_lens,
        packed_index_k,
        page_size=page_size,
        topk=topk,
        batch_invariant=False,
        q_len_per_req=q_len_per_req,
        solution="triton",
        slot_order="selection",
        logits_dtype=torch.float32,
    )
    topk_slots, topk_lens = dsa_decode_topk(
        q,
        weights,
        seq_lens,
        block_table,
        plan=plan,
        index_k_cache=packed_index_k,
        softmax_scale=128 ** (-0.5),
    )

    for r in range(num_reqs):
        for jj in range(q_len_per_req):
            token = r * q_len_per_req + jj
            causal_len = int(seq_lens[r].item()) - (q_len_per_req - 1) + jj
            scores = []
            slots = []
            for off in range(causal_len):
                page = int(block_table[r, off // page_size].item())
                slot = page * page_size + off % page_size
                per_head = (q[token].float() * index_k[slot].float()).sum(dim=-1)
                scores.append((per_head.relu() * weights[token]).sum() * (128**-0.5))
                slots.append(slot)
            k = min(causal_len, topk)
            local = torch.topk(torch.stack(scores), k).indices
            ref = {slots[int(i)] for i in local.tolist()}
            got = {int(x) for x in topk_slots[token, :k].tolist() if x >= 0}
            assert int(topk_lens[token].item()) == k, (token, topk_lens[token], k)
            assert ref == got, f"token {token}: {len(ref ^ got)} slots differ"


def test_dsa_prefill_topk_fp8(device: str, require) -> None:
    require("attention", "dsa_prefill_topk", "triton", torch.bfloat16, "q")

    page_size = 64
    topk = 512
    q = torch.randn((3, 2, 128), device=device, dtype=torch.bfloat16)
    weights = torch.randn((3, 2), device=device, dtype=torch.float32)
    packed_index_k, index_k = _pack_index_k_cache(
        torch.randn((4 * page_size, 128), device=device, dtype=torch.bfloat16),
        page_size,
    )
    kv_workspace_slots = torch.arange(85, device=device, dtype=torch.int64) + 17
    row_starts = torch.tensor([0, 10, 70], device=device, dtype=torch.int32)
    row_ends = torch.tensor([20, 75, 85], device=device, dtype=torch.int32)

    positions, topk_lens = dsa_prefill_topk(
        q,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        topk=topk,
        softmax_scale=128**-0.5,
        batch_invariant=False,
        index_k_cache=packed_index_k,
        page_size=page_size,
        solution="triton",
        slot_order="selection",
        logits_dtype=torch.float32,
    )

    expected = torch.full_like(positions, -1)
    expected_lens = torch.minimum(
        row_ends - row_starts, torch.full_like(row_ends, topk)
    )
    for token in range(q.shape[0]):
        scores = []
        for row in range(int(row_starts[token].item()), int(row_ends[token].item())):
            slot = int(kv_workspace_slots[row].item())
            per_head = (q[token].float() * index_k[slot].float()).sum(dim=-1)
            scores.append((per_head.relu() * weights[token]).sum() * (128**-0.5))
        local = torch.topk(
            torch.stack(scores), int(expected_lens[token].item())
        ).indices
        expected[token, : local.numel()] = local.to(torch.int32)

    _assert_topk_sets_match(
        positions,
        topk_lens,
        expected,
        expected_lens,
    )


def test_dsa_prefill_topk_to_global_slots(device: str) -> None:
    positions = torch.tensor(
        [[2, -1, 0], [0, 2, -1]],
        device=device,
        dtype=torch.int32,
    )
    kv_workspace_slots = torch.tensor(
        [10, 20, 30, 40],
        device=device,
        dtype=torch.int64,
    )
    out = torch.empty_like(positions)

    slots = dsa_prefill_topk_to_global_slots(
        positions=positions,
        row_starts=torch.tensor([0, 1], device=device, dtype=torch.int32),
        kv_workspace_slots=kv_workspace_slots,
        out=out,
    )

    expected = torch.tensor(
        [[30, -1, 10], [20, 40, -1]],
        device=device,
        dtype=torch.int32,
    )
    assert slots.data_ptr() == out.data_ptr()
    torch.testing.assert_close(slots.cpu(), expected.cpu())


def test_dsa_prefill_conversion_reads_unsigned_int16_indices(device: str) -> None:
    start = 70000
    rows = start + 65535
    kv_workspace_slots = torch.arange(rows, device=device, dtype=torch.int64) * 7 + 3
    indices = torch.tensor(
        [[0, 1, 32767, 32768, 40000, 65534, -1]], device=device, dtype=torch.int32
    )

    actual = dsa_prefill_topk_to_global_slots(
        positions=indices.to(torch.int16),
        row_starts=torch.tensor([start], device=device, dtype=torch.int32),
        kv_workspace_slots=kv_workspace_slots,
    )

    expected = kv_workspace_slots[start + indices.clamp_min(0).long()].to(torch.int32)
    expected.masked_fill_(indices < 0, -1)
    assert actual.dtype == torch.int32
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("topk", [2048, 100])
def test_dsa_prefill_conversion_reads_the_page_table(device: str, topk: int) -> None:
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as kernels
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_no_triton_compile

    # Unaligned requests in a page table wider than they need; topk=100
    # rows take the per-row map instead.
    page_size = 64
    seq_lens = torch.tensor([3000, 1, 777, 40000])
    seq_starts = torch.cumsum(seq_lens, 0) - seq_lens
    gen = torch.Generator().manual_seed(7)
    page_table = torch.randperm(4 * 640, generator=gen).view(4, 640)
    page_table = page_table.to(device=device, dtype=torch.int32)
    positions = torch.cat([torch.arange(int(n)) for n in seq_lens])
    requests = torch.repeat_interleave(torch.arange(4), seq_lens)
    kv_workspace_slots = (
        page_table.cpu().long()[requests, positions // page_size] * page_size
        + positions % page_size
    ).to(device)
    row_requests = torch.tensor([0, 3, 1, 2, 3, 0, 2])
    lengths = seq_lens[row_requests]
    indices = (
        torch.rand(row_requests.numel(), topk, generator=gen) * lengths[:, None]
    ).long()
    indices[torch.rand(indices.shape, generator=gen) < 0.1] = -1
    indices[1, -50:] = -1
    # Above signed int16's positive range, through the paged and slot-map paths.
    indices[1, 0] = 39999

    rows = indices.clamp_min(0) + seq_starts[row_requests][:, None]
    expected = kv_workspace_slots.cpu()[rows].to(torch.int32)
    expected.masked_fill_(indices < 0, -1)

    row_starts = seq_starts[row_requests].to(device=device, dtype=torch.int32)
    row_requests = row_requests.to(device=device, dtype=torch.int32)

    def convert(dtype, first, size=page_size):
        return dsa_prefill_topk_to_global_slots(
            positions=indices[first:].to(device=device, dtype=dtype),
            kv_workspace_slots=kv_workspace_slots,
            page_table=page_table,
            page_size=size,
            row_starts=row_starts[first:],
            row_requests=row_requests[first:],
        )

    with kernel_warmup(enabled=True):
        torch.testing.assert_close(convert(torch.int32, first=0).cpu(), expected)
    with assert_no_triton_compile(
        kernels._prefill_topk_to_paged_slots_kernel,
        kernels._prefill_topk_to_global_slots_kernel,
    ):
        for dtype in (torch.int16, torch.int32):
            torch.testing.assert_close(convert(dtype, first=1).cpu(), expected[1:])
    if topk == 2048:
        with pytest.raises(ValueError, match="positive page_size"):
            convert(torch.int32, first=0, size=0)


@pytest.mark.parametrize("total", [1, 255, 256, 257, 513])
def test_dsa_prefill_conversion_tracks_runtime_total(device: str, total: int) -> None:
    storage = torch.arange(total * 2, device=device, dtype=torch.int32).view(1, -1)
    storage.remainder_(97)
    positions = storage[:, ::2]
    positions[:, ::11] = -1
    output_storage = torch.empty((1, total * 2), device=device, dtype=torch.int32)
    out = output_storage[:, ::2]
    kv_workspace_slots = torch.arange(97, device=device, dtype=torch.int64) * 3 + 5
    if total > 1:
        assert not positions.is_contiguous()
        assert not out.is_contiguous()

    actual = dsa_prefill_topk_to_global_slots(
        positions=positions,
        row_starts=torch.zeros(1, device=device, dtype=torch.int32),
        kv_workspace_slots=kv_workspace_slots,
        out=out,
    )
    safe_indices = positions.clamp_min(0).long()
    expected = kv_workspace_slots[safe_indices].to(torch.int32)
    expected.masked_fill_(positions < 0, -1)

    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, expected)


def test_dsa_prefill_conversion_empty_and_error_contracts() -> None:
    positions = torch.empty((0, 3), dtype=torch.int32)
    kv_workspace_slots = torch.empty(4, dtype=torch.int64)
    row_starts = torch.empty(0, dtype=torch.int32)
    out = torch.empty_like(positions)

    actual = dsa_prefill_topk_to_global_slots(
        positions=positions,
        row_starts=row_starts,
        kv_workspace_slots=kv_workspace_slots,
        out=out,
    )

    assert actual is out
    with pytest.raises(TypeError, match="must be int32"):
        dsa_prefill_topk_to_global_slots(
            positions=positions.float(),
            row_starts=row_starts,
            kv_workspace_slots=kv_workspace_slots,
        )
    with pytest.raises(ValueError, match=r"\[tokens, topk\]"):
        dsa_prefill_topk_to_global_slots(
            positions=torch.empty(0, dtype=torch.int32),
            row_starts=row_starts,
            kv_workspace_slots=kv_workspace_slots,
        )
    with pytest.raises(ValueError, match="must be 1-D"):
        dsa_prefill_topk_to_global_slots(
            positions=positions,
            row_starts=row_starts,
            kv_workspace_slots=kv_workspace_slots.view(2, 2),
        )


def test_dsa_prefill_conversion_graph_replay(device: str) -> None:
    total = 257
    positions = torch.arange(total, device=device, dtype=torch.int32).view(1, total)
    positions.remainder_(97)
    row_starts = torch.zeros(1, device=device, dtype=torch.int32)
    kv_workspace_slots = torch.arange(98, device=device, dtype=torch.int64) * 7 + 11
    out = torch.empty_like(positions)

    def run() -> torch.Tensor:
        return dsa_prefill_topk_to_global_slots(
            positions=positions,
            row_starts=row_starts,
            kv_workspace_slots=kv_workspace_slots,
            out=out,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()

    positions.copy_(
        torch.arange(total - 1, -1, -1, device=device, dtype=torch.int32).view(1, total)
        % 97
    )
    positions[:, ::13] = -1
    row_starts.fill_(1)
    graph.replay()
    torch.cuda.synchronize()

    safe_indices = positions.clamp_min(0).long()
    expected = kv_workspace_slots[1 + safe_indices].to(torch.int32)
    expected.masked_fill_(positions < 0, -1)
    assert captured is out
    torch.testing.assert_close(captured, expected)


@pytest.mark.parametrize(
    "mode,api_name",
    [
        pytest.param("decode", "dsa_decode", id="decode"),
        pytest.param("prefill", "dsa_prefill", id="prefill"),
    ],
)
@pytest.mark.parametrize("solution", ["triton"])
@pytest.mark.parametrize(
    "q_dtype",
    [
        pytest.param(torch.bfloat16, id="q_bf16"),
        pytest.param(torch.float8_e4m3fn, id="q_fp8"),
    ],
)
def test_dsa_with_kvcache(
    device: str,
    mode: str,
    api_name: str,
    solution: str,
    q_dtype: torch.dtype,
    require,
) -> None:
    require("attention", api_name, solution, q_dtype, "q")

    tokens = 3
    num_heads = 2
    num_slots = 16
    topk = 512
    kv_lora_rank = 128
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    q_bf16 = torch.randn(
        tokens,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    q = q_bf16.to(q_dtype)
    latent = torch.randn(num_slots, kv_lora_rank, device=device, dtype=torch.bfloat16)
    rope = torch.randn(num_slots, qk_rope_head_dim, device=device, dtype=torch.bfloat16)
    sparse_kv, dequant_latent = dsa_pack_fp8_sparse_kv(latent, rope)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor([5, 7, 4], device=device, dtype=torch.int32)
    for token in range(tokens):
        count = int(topk_lens[token].item())
        topk_slots[token, :count] = torch.randperm(num_slots, device=device)[:count]

    api = dsa_decode if mode == "decode" else dsa_prefill
    out = api(
        q=q,
        kv_cache=None,
        sparse_kv_cache=sparse_kv,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
        solution=solution,
        slot_order="selection",
    )

    ref = torch_dsa_sparse_attention(
        q,
        dequant_latent,
        rope,
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize(
    "q_dtype",
    [
        pytest.param(torch.bfloat16, id="q_bf16"),
        pytest.param(torch.float8_e4m3fn, id="q_fp8"),
    ],
)
def test_dsa_decode_dense_kvcache(device: str, q_dtype: torch.dtype, require) -> None:
    require("attention", "dsa_decode", "triton", q_dtype, "q")

    tokens = 3
    num_heads = 2
    num_slots = 16
    topk = 512
    kv_lora_rank = 128
    qk_rope_head_dim = 64
    qk_nope_head_dim = 128
    softmax_scale = 1.0 / math.sqrt(qk_nope_head_dim + qk_rope_head_dim)
    q_bf16 = torch.randn(
        tokens,
        num_heads,
        kv_lora_rank + qk_rope_head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    q = q_bf16.to(q_dtype)
    latent = torch.randn(num_slots, kv_lora_rank, device=device, dtype=torch.bfloat16)
    rope = torch.randn(num_slots, qk_rope_head_dim, device=device, dtype=torch.bfloat16)
    kv_cache = torch.cat([latent, rope], dim=-1).to(q_dtype)
    dequant_latent = kv_cache[:, :kv_lora_rank].float().to(torch.bfloat16)
    dequant_rope = kv_cache[:, kv_lora_rank:].float().to(torch.bfloat16)
    topk_slots = torch.full((tokens, topk), -1, device=device, dtype=torch.int32)
    topk_lens = torch.tensor([5, 7, 4], device=device, dtype=torch.int32)
    for token in range(tokens):
        count = int(topk_lens[token].item())
        topk_slots[token, :count] = torch.randperm(num_slots, device=device)[:count]

    out = dsa_decode(
        q=q,
        kv_cache=kv_cache,
        sparse_kv_cache=None,
        topk_slots=topk_slots,
        topk_lens=topk_lens,
        max_seqlen_k=num_slots,
        qk_nope_head_dim=qk_nope_head_dim,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        softmax_scale=softmax_scale,
        page_size=64,
        solution="triton",
        slot_order="selection",
    )

    ref = torch_dsa_sparse_attention(
        q,
        dequant_latent,
        dequant_rope,
        topk_slots,
        topk_lens,
        softmax_scale,
    )
    assert out.shape == (tokens, num_heads, kv_lora_rank)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=8e-2, atol=8e-2)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_dsa_lse_partials_reconstruct_full_attention(packed, degree):
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    torch.manual_seed(17)
    latent = torch.randn((256, 512), device="cuda", dtype=torch.bfloat16)
    rope = torch.randn((256, 64), device="cuda", dtype=torch.bfloat16)
    query = torch.randn((3, 4, 576), device="cuda", dtype=torch.bfloat16)
    dense = torch.cat((latent, rope), dim=-1)
    sparse, reference_latent = (
        dsa_pack_fp8_sparse_kv(latent, rope) if packed else (None, latent)
    )
    slots = torch.full((3, 512), -1, device="cuda", dtype=torch.int32)
    slots[0, :4] = torch.tensor([64, 65, 128, 193], device="cuda")
    slots[1, :1] = 70
    # Third row and some ranks have no candidates.
    kwargs = dict(
        q=query,
        kv_cache=None if packed else dense,
        sparse_kv_cache=sparse,
        topk_lens=None,
        max_seqlen_k=256,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=576**-0.5,
        page_size=64,
        return_lse=True,
        solution="triton",
        slot_order="selection",
    )
    reference, ref_lse = dsa_decode(topk_slots=slots, **kwargs)
    assert reference.dtype == query.dtype
    complete = dsa_decode(topk_slots=slots, **dict(kwargs, return_lse=False))
    assert complete.dtype == query.dtype
    torch.testing.assert_close(complete, reference)
    reference_kv = torch.cat((reference_latent.float(), rope.float()), dim=-1)
    scores = (
        torch.einsum(
            "thd,tkd->thk", query.float(), reference_kv[slots.clamp_min(0).long()]
        )
        * 576**-0.5
    )
    expected_lse = torch.logsumexp(
        scores.masked_fill((slots < 0)[:, None, :], -float("inf")), dim=-1
    )
    torch.testing.assert_close(ref_lse, expected_lse, atol=1e-5, rtol=1e-5)
    supplied_out = torch.empty_like(reference)
    returned_out, _ = dsa_decode(topk_slots=slots, out=supplied_out, **kwargs)
    assert returned_out is supplied_out
    torch.testing.assert_close(returned_out, reference)

    outputs, lses = [], []
    for rank in range(degree):
        owned = (slots >= 64) & ((slots // 64 - 1) % degree == rank)
        out, lse = dsa_decode(topk_slots=torch.where(owned, slots, -1), **kwargs)
        outputs.append(out.float())
        lses.append(lse)
    lses = torch.stack(lses)
    merged_lse = torch.logsumexp(lses, dim=0)
    weights = torch.where(torch.isfinite(lses), (lses - merged_lse).exp(), 0.0)
    merged = (torch.stack(outputs) * weights[..., None]).sum(0)
    # Local outputs are rounded to BF16 before the FP32 cross-shard merge.
    tolerance = 0.015
    torch.testing.assert_close(
        merged, reference.float(), atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(merged_lse, ref_lse, atol=1e-5, rtol=1e-5)
    assert not reference[2].any()
    assert torch.isneginf(ref_lse[2]).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = dsa_decode(topk_slots=slots, **kwargs)
    slots.fill_(-1)
    graph.replay()
    assert not graph_out.any()
    assert torch.isneginf(graph_lse).all()


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_dsa_sharded_index_candidates_global_windows(device, degree):
    from tokenspeed_kernel.ops.attention.dsa import dsa_index_candidates
    from tokenspeed_kernel.ops.attention.dsa.triton import triton_dsa_index_candidates

    torch.manual_seed(821)
    page_size, heads, dim, topk = 64, 16, 128, 512
    # Page order is deliberately unrelated to rank order; include a partial tail.
    table = torch.tensor(
        [[5, 2, 8, 1, 6, 3, 4, 7, 9]], device=device, dtype=torch.int32
    )
    query_requests = torch.zeros(3, device=device, dtype=torch.int32)
    causal_lens = torch.tensor([13, 527, 573], device=device, dtype=torch.int32)
    q = torch.randn(3, heads, dim, device=device, dtype=torch.bfloat16)
    weights = torch.randn(3, heads, device=device)
    full, dequant = _pack_index_k_cache(
        torch.randn(10 * page_size, dim, device=device), page_size
    )
    logical_k = dequant.reshape(10, page_size, dim)[table[0].long()].reshape(-1, dim)
    reference = torch.einsum("thd,sd->ths", q.float(), logical_k).relu()
    reference = (reference * weights.unsqueeze(-1)).sum(1) * 0.1
    positions = torch.arange(logical_k.shape[0], device=device)
    reference.masked_fill_(
        (positions < 4) | (positions >= causal_lens[:, None] - 8), float("inf")
    )
    reference.masked_fill_(positions >= causal_lens[:, None], -float("inf"))
    all_offsets, all_scores = [], []
    for rank in range(degree):
        local_pages = [0] + list(range(rank + 1, 10, degree))
        local = (
            full.reshape(10, page_size, -1)[local_pages]
            .reshape(-1, full.shape[-1])
            .contiguous()
        )
        owned = (table - 1) % degree == rank
        local_table = torch.where(owned, (table - 1) // degree + 1, -1)
        args = (q, weights, local, local_table, query_requests, causal_lens)
        kwargs = dict(
            page_size=page_size,
            topk=topk,
            softmax_scale=0.1,
            initial_tokens=4,
            local_tokens=8,
        )
        offsets, scores = triton_dsa_index_candidates(*args, **kwargs)
        valid = offsets >= 0
        assert not valid.all()
        expected_scores = reference.gather(1, offsets.clamp_min(0).long())
        torch.testing.assert_close(
            scores[valid], expected_scores[valid], rtol=2e-4, atol=2e-4
        )
        assert torch.all(scores[~valid] == -float("inf"))

        # The portable leaf does not declare INDEX_CANDIDATE_SCORES_OUT_FEATURE:
        # the facade fills a send buffer's rows, wider than the scores.
        leaf_offsets, leaf_scores = _by_offset(
            dsa_index_candidates(
                *args, solution="triton", **kwargs, logits_dtype=torch.float32
            )
        )
        buffer = torch.full((3, topk + 2), 11.0, device=device)
        sent = dsa_index_candidates(
            *args,
            solution="triton",
            scores_out=buffer[:, 1:-1],
            **kwargs,
            logits_dtype=torch.float32,
        )
        assert sent[1].data_ptr() == buffer[:, 1:-1].data_ptr()
        sent_offsets, sent_scores = _by_offset(sent)
        assert torch.equal(sent_offsets, leaf_offsets)
        assert torch.equal(
            sent_scores, torch.where(leaf_offsets >= 0, leaf_scores, -float("inf"))
        )
        assert (buffer[:, [0, -1]] == 11.0).all()
        with pytest.raises(ValueError, match=r"FP32 \[rows, topk\] output"):
            dsa_index_candidates(
                *args,
                solution="triton",
                scores_out=torch.empty((3, topk - 1), device=device),
                **kwargs,
                logits_dtype=torch.float32,
            )
        all_offsets.append(offsets)
        all_scores.append(scores)
    offsets, scores = torch.cat(all_offsets, 1), torch.cat(all_scores, 1)
    order = torch.argsort(scores, descending=True, stable=True)[:, :topk]
    selected = offsets.gather(1, order)
    for row in range(3):
        count = min(topk, int(causal_lens[row]))
        actual = set(selected[row, :count].tolist())
        expected = set(
            torch.argsort(reference[row], descending=True, stable=True)[:count].tolist()
        )
        assert actual == expected


@pytest.mark.parametrize("explicit_rows", [False, True])
@pytest.mark.parametrize("page_size", [32, 128])
def test_dsa_fp8_logits_empty_tiles_graph_replay(device, explicit_rows, page_size):
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _dsa_decode_logits_fp8_kernel,
    )

    # A 32-token page shares a tile with its neighbour; a 128-token page spans
    # two tiles. Both must retain partial tiles and skip wholly absent ones.
    rows, heads, dim, columns = 4, 2, 128, 8
    width = columns * page_size
    q = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)
    weights = torch.randn(rows, heads, device=device)
    packed, dequant = _pack_index_k_cache(
        torch.randn(5 * page_size, dim, device=device), page_size
    )
    table = torch.tensor(
        [
            [3, -1, 0, 2, -1, 1, 4, -1],
            [-1] * columns,
            [1, 2, 3, 4, 0, 1, 2, 3],
            [4, -1, 3, -1, 2, -1, 1, -1],
        ],
        device=device,
        dtype=torch.int32,
    )
    requests = torch.tensor([3, 0, 1, 2], device=device, dtype=torch.int32)
    lengths = torch.tensor(
        (
            [page_size * 5 + 9, page_size * 3 + 13, width, 0]
            if explicit_rows
            else [page_size * 3 + 13, 0]
        ),
        device=device,
        dtype=torch.int32,
    )
    initial, local = (4, 8) if explicit_rows else (0, 0)
    logits = torch.empty(rows, width, device=device)

    def launch():
        _dsa_decode_logits_fp8_kernel[(rows, (width + 63) // 64)](
            q,
            packed.view(torch.float8_e4m3fn),
            packed.view(torch.int32),
            weights,
            lengths,
            table,
            logits,
            table.stride(0),
            logits.stride(0),
            requests if explicit_rows else None,
            EXPLICIT_ROWS=explicit_rows,
            INITIAL_TOKENS=initial,
            LOCAL_TOKENS=local,
            page_size=page_size,
            row_bytes=dim + 4,
            page_stride_bytes=page_size * (dim + 4),
            max_seq_len=width,
            block_base=0,
            num_heads=heads,
            head_dim=dim,
            UE8M0=index_k_scale_ue8m0(),
            num_groups=1,
            softmax_scale=0.1,
            q_len_per_req=2,
            BLOCK_N=64,
            BLOCK_D=64,
            ENABLE_PDL=False,
            num_warps=4,
            num_stages=1,
        )

    def check():
        positions = torch.arange(width, device=device)
        for row in range(rows):
            req = int(requests[row]) if explicit_rows else row // 2
            length = (
                int(lengths[row])
                if explicit_rows
                else max(int(lengths[req]) - 1 + row % 2, 0)
            )
            pages = table[req, positions // page_size]
            slots = pages.clamp_min(0).long() * page_size + positions % page_size
            expected = torch.einsum("hd,sd->hs", q[row].float(), dequant[slots]).relu()
            expected = (expected * weights[row, :, None]).sum(0) * 0.1
            expected.masked_fill_(
                (positions < initial) | (positions >= length - local), float("inf")
            )
            expected.masked_fill_(
                (pages < 0) | (positions >= length) | torch.isnan(expected),
                -float("inf"),
            )
            torch.testing.assert_close(logits[row], expected, rtol=2e-4, atol=2e-4)

    launch()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for state in ("empty", "refill"):
        if state == "empty":
            table.fill_(-1)
        else:
            table.fill_(0)
            lengths.fill_(width - 7)
            requests.copy_(requests.roll(1))
            q.normal_()
            q[0, 0, 0] = float("nan")
        # Poison every output so a skipped store cannot pass by retaining a
        # previous replay's padding. Empty forced windows must stay -inf.
        logits.fill_(123.0)
        graph.replay()
        check()


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_deep_gemm_sharded_index_candidates_global_windows(device, degree):
    from tokenspeed_kernel.ops.attention.dsa import dsa_index_candidates
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_hopper_plus:
        pytest.skip("DeepGEMM requires Hopper or newer")

    torch.manual_seed(821)
    page_size, heads, dim, topk = 64, 16, 128, 512
    # Page order is deliberately unrelated to rank order; include a partial tail.
    table = torch.tensor(
        [[5, 2, 8, 1, 6, 3, 4, 7, 9]], device=device, dtype=torch.int32
    )
    query_requests = torch.zeros(3, device=device, dtype=torch.int32)
    causal_lens = torch.tensor([13, 527, 573], device=device, dtype=torch.int32)
    q = torch.randn(3, heads, dim, device=device, dtype=torch.bfloat16)
    weights = torch.randn(3, heads, device=device)
    full, dequant = _pack_index_k_cache(
        torch.randn(10 * page_size, dim, device=device), page_size
    )
    logical_k = dequant.reshape(10, page_size, dim)[table[0].long()].reshape(-1, dim)
    quantized, scales = quantize_fp8(
        q.reshape(-1, dim),
        granularity="token_group",
        group_size=128,
        scale_encoding="float32",
    )
    dequant_q = quantized.float().reshape_as(q) * scales[: 3 * heads].reshape(
        3, heads, 1
    )
    reference = torch.einsum("thd,sd->ths", dequant_q, logical_k).relu()
    reference = (reference * weights.unsqueeze(-1)).sum(1) * 0.1
    positions = torch.arange(logical_k.shape[0], device=device)
    reference.masked_fill_(
        (positions < 4) | (positions >= causal_lens[:, None] - 8), float("inf")
    )
    reference.masked_fill_(positions >= causal_lens[:, None], -float("inf"))
    # Compare sharding against the same full-context DeepGEMM scoring path:
    # Tensor Core scoring need not match the torch FP32 reduction bitwise.
    full_offsets, full_scores = dsa_index_candidates(
        q,
        weights,
        full,
        table,
        query_requests,
        causal_lens,
        page_size=page_size,
        topk=1024,
        softmax_scale=0.1,
        initial_tokens=4,
        local_tokens=8,
        solution="deep_gemm",
        logits_dtype=torch.float32,
    )
    deep_reference = torch.full_like(reference, -float("inf"))
    for row in range(q.shape[0]):
        valid = full_offsets[row] >= 0
        deep_reference[row, full_offsets[row, valid].long()] = full_scores[row, valid]
    # A separate dequantized oracle catches scale/layout mistakes.
    torch.testing.assert_close(deep_reference, reference, rtol=2e-3, atol=2e-3)
    reference = deep_reference
    all_offsets, all_scores = [], []
    for rank in range(degree):
        local_pages = [0] + list(range(rank + 1, 10, degree))
        local = (
            full.reshape(10, page_size, -1)[local_pages]
            .reshape(-1, full.shape[-1])
            .contiguous()
        )
        owned = (table - 1) % degree == rank
        local_table = torch.where(owned, (table - 1) // degree + 1, -1)
        offsets, scores = dsa_index_candidates(
            q,
            weights,
            local,
            local_table,
            query_requests,
            causal_lens,
            page_size=page_size,
            topk=topk,
            softmax_scale=0.1,
            initial_tokens=4,
            local_tokens=8,
            solution="deep_gemm",
            logits_dtype=torch.float32,
        )
        valid = offsets >= 0
        expected_scores = reference.gather(1, offsets.clamp_min(0).long())
        torch.testing.assert_close(
            scores[valid], expected_scores[valid], rtol=2e-4, atol=2e-4
        )
        assert torch.all(scores[~valid] == -float("inf"))
        all_offsets.append(offsets)
        all_scores.append(scores)
    offsets, scores = torch.cat(all_offsets, 1), torch.cat(all_scores, 1)
    order = torch.argsort(scores, descending=True, stable=True)[:, :topk]
    selected = offsets.gather(1, order)
    for row in range(3):
        count = min(topk, int(causal_lens[row]))
        actual = set(selected[row, :count].tolist())
        expected = set(
            torch.argsort(reference[row], descending=True, stable=True)[:count].tolist()
        )
        assert actual == expected


@pytest.mark.parametrize("causal_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page", [16, 64])
def test_dsa_compact_index_pages_mixed_rows_graph_replay(device, page, causal_dtype):
    """Decode's full-width compaction matches the reference on mixed rows.

    One batch of very different rows is checked on eager calls with new lengths
    and on a captured graph replaying them: each row's bound is read on the device.
    """
    from tokenspeed_kernel.ops.attention.dsa._triton import index_candidates
    from utils import assert_no_triton_compile

    # Absent (-1) and null (0) pages, a mapped last column, request 3 unmapped.
    generator = torch.Generator().manual_seed(page)
    cols = 4099
    table = torch.randint(1, 1 << 20, (4, cols), generator=generator)
    absent = torch.rand((4, cols), generator=generator)
    table[absent < 0.4] = -1
    table[(absent >= 0.4) & (absent < 0.45)] = 0
    table[0, -1] = 77
    table[3] = -1
    table = table.to(device=device, dtype=torch.int32)
    width = cols * page
    rows = [
        (0, width),  # reaches the table's last column
        (0, width + 999),  # past the table
        (1, 1),
        (2, page + 1),
        (1, 6000),
        (-1, width),
        (4, width),  # past the table's requests
        (2, 0),
        (3, width),
        (2, width // 2 + 3),
    ]
    requests = torch.tensor([r for r, _ in rows], dtype=torch.int32, device=device)
    causal = torch.tensor([n for _, n in rows], dtype=causal_dtype, device=device)

    def check(actual):
        expected = torch_dsa_compact_index_pages(
            table.cpu(), requests.cpu(), causal.cpu(), page
        )
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0)

    def run():
        return index_candidates.compact_index_pages(
            table, requests, causal, page, query_group_size=1
        )

    check(run())
    full = causal.clone()
    with assert_no_triton_compile(index_candidates._compact_bounded):
        for scale in (7, 300, 1, 4096):
            causal.copy_(torch.minimum(full, full // scale + scale))
            check(run())

    causal.copy_(full)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    causal.copy_(full.flip(0))
    graph.replay()
    torch.cuda.synchronize()
    check(captured)


@pytest.mark.parametrize("heads", [16, 32, 64])
def test_deep_gemm_index_candidates_graph_and_empty_rows(device, heads):
    from tokenspeed_kernel.ops.attention.dsa import dsa_index_candidates
    from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
        compact_index_pages,
    )
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_hopper_plus:
        pytest.skip("DeepGEMM requires Hopper or newer")
    table = torch.tensor(
        [[3, -1, 1, 2], [-1, -1, -1, -1]], dtype=torch.int32, device=device
    )
    requests = torch.tensor([0, 1, -1, 9, 0], dtype=torch.int32, device=device)
    lens = torch.tensor([193, 80, 15, 15, 0], dtype=torch.int32, device=device)
    pages, positions, lengths = compact_index_pages(
        table, requests, lens, 64, query_group_size=1
    )
    assert pages[0, :3].tolist() == [3, 1, 2]
    assert positions[0, :3].tolist() == [0, 2, 3]
    assert lengths.flatten().tolist() == [129, 0, 0, 0, 0]
    q = torch.randn(5, heads, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(5, heads, device=device)
    cache, _ = _pack_index_k_cache(torch.randn(256, 128, device=device), 64)

    def run():
        return dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            lens,
            page_size=64,
            topk=512,
            softmax_scale=0.1,
            initial_tokens=4,
            local_tokens=8,
            solution="deep_gemm",
            logits_dtype=torch.float32,
        )

    offsets, scores = run()
    selected_offsets, selected_scores = dsa_index_candidates(
        q,
        weights,
        cache,
        table,
        requests,
        lens,
        page_size=64,
        topk=512,
        softmax_scale=0.1,
        initial_tokens=4,
        local_tokens=8,
        solution=None,
        logits_dtype=torch.float32,
    )
    torch.testing.assert_close(selected_offsets, offsets)
    torch.testing.assert_close(selected_scores, scores)
    assert set(offsets[0][offsets[0] >= 0].tolist()) == set(range(64)) | set(
        range(128, 193)
    )
    assert (offsets[1:] == -1).all()
    assert torch.isneginf(scores[1:]).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_offsets, captured_scores = run()
    graph.replay()
    torch.testing.assert_close(captured_offsets, offsets)
    torch.testing.assert_close(captured_scores, scores)
    lens.zero_()
    graph.replay()
    assert (captured_offsets == -1).all()
    assert torch.isneginf(captured_scores).all()


@pytest.mark.parametrize("tokens", [256, 8192])
def test_deep_gemm_index_candidates_empty_shard_large_batch(device, tokens):
    from tokenspeed_kernel.ops.attention.dsa import dsa_index_candidates
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_hopper_plus:
        pytest.skip("DeepGEMM requires Hopper or newer")
    q = torch.zeros(tokens, 16, 128, device=device, dtype=torch.bfloat16)
    weights = torch.ones(tokens, 16, device=device)
    cache = torch.zeros(64, 132, device=device, dtype=torch.uint8)
    table = torch.full((1, 1), -1, device=device, dtype=torch.int32)
    requests = torch.zeros(tokens, device=device, dtype=torch.int32)
    lengths = torch.ones_like(requests)
    offsets, scores = dsa_index_candidates(
        q,
        weights,
        cache,
        table,
        requests,
        lengths,
        page_size=64,
        topk=512,
        softmax_scale=0.1,
        initial_tokens=4,
        local_tokens=8,
        solution="deep_gemm",
        logits_dtype=torch.float32,
    )
    assert (offsets == -1).all()
    assert torch.isneginf(scores).all()


def _by_offset(
    candidates: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    # Candidate order is unspecified; offsets are unique but -1 padding, scored -inf.
    offsets, scores = candidates
    order = offsets.argsort(dim=1, stable=True)
    return offsets.gather(1, order), scores.gather(1, order)


def test_deep_gemm_index_candidates_precomputed_pages(device):
    from tokenspeed_kernel.ops.attention.dsa import (
        DSAIndexCandidatePages,
        dsa_index_candidates,
        plan_dsa_index_candidates,
    )
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or not current_platform().is_hopper_plus:
        pytest.skip("DeepGEMM requires Hopper or newer")
    torch.manual_seed(829)
    heads, page_size = 32, 64
    # Scrambled page order, absent pages, partial tails, unknown request, empty row.
    table = torch.tensor(
        [[5, -1, 8, 1, 6, 3, 4, -1, 9, 2], [7, 10, -1, -1, -1, -1, -1, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    requests = torch.tensor(
        [0, 0, 0, 1, 1, -1, 0, 1, 0], dtype=torch.int32, device=device
    )
    lens = torch.tensor(
        [640, 13, 575, 128, 70, 64, 0, 1, 600], dtype=torch.int32, device=device
    )
    rows = requests.numel()
    q = torch.randn(rows, heads, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(rows, heads, device=device)
    cache, _ = _pack_index_k_cache(
        torch.randn(11 * page_size, 128, device=device), page_size
    )
    kwargs = dict(
        page_size=page_size,
        topk=512,
        softmax_scale=0.1,
        initial_tokens=4,
        local_tokens=8,
        solution=None,
    )

    def plan():
        return plan_dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            lens,
            page_size=page_size,
            logits_dtype=torch.float32,
            query_group_size=None,
        )

    def candidates(start, end, pages=None):
        return dsa_index_candidates(
            q[start:end],
            weights[start:end],
            cache,
            table,
            requests[start:end],
            lens[start:end],
            pages=None if pages is None else pages.rows(start, end),
            **kwargs,
            logits_dtype=torch.float32,
        )

    # The portable leaf compacts per call and declares no pages.
    assert (
        plan_dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            lens,
            page_size=64,
            solution="triton",
            logits_dtype=torch.float32,
            query_group_size=None,
        )
        is None
    )
    tiles = ((0, rows), (0, 4), (4, rows))
    pages = plan()
    assert pages is not None and pages.kernel == "deep_gemm_dsa_index_candidates"
    assert pages.pages.shape == pages.positions.shape == (rows, table.shape[1])
    for start, end in tiles:
        planned = _by_offset(candidates(start, end, pages))
        inline = _by_offset(candidates(start, end))
        for actual, expected in zip(planned, inline, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    foreign = DSAIndexCandidatePages(
        "triton_dsa_sharded_index_candidates",
        pages.pages,
        pages.positions,
        pages.lengths,
        query_group_size=1,
    )
    with pytest.raises(ValueError, match="planned for"):
        dsa_index_candidates(
            q,
            weights,
            cache,
            table,
            requests,
            lens,
            pages=foreign,
            **kwargs,
            logits_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="rows x columns"):
        dsa_index_candidates(
            q[:4],
            weights[:4],
            cache,
            table,
            requests[:4],
            lens[:4],
            pages=pages.rows(0, 5),
            **kwargs,
            logits_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="rows x columns"):
        dsa_index_candidates(
            q,
            weights,
            cache,
            torch.nn.functional.pad(table, (0, 1), value=-1),
            requests,
            lens,
            pages=pages,
            **kwargs,
            logits_dtype=torch.float32,
        )

    # Two calls read one captured plan, like decode indexer layers; replay refreshes it.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = plan()
        first = candidates(*tiles[1], captured)
        second = candidates(*tiles[2], captured)
    lens.copy_(torch.tensor([129, 600, 0, 70, 128, 1, 13, 64, 575], dtype=torch.int32))
    table[0].copy_(table[0].flip(0))
    table[1, 2] = 3
    graph.replay()
    eager = plan()
    for (start, end), captured_tile in zip(tiles[1:], (first, second), strict=True):
        expected = _by_offset(candidates(start, end))
        for actual, reference in zip(_by_offset(captured_tile), expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(
            captured.rows(start, end).lengths, eager.rows(start, end).lengths
        )


def test_gather_index_candidates_matches_tensor_reference(device):
    from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
        gather_index_candidates,
    )

    logits = torch.randn(3, 256, device=device)
    logits[:, 130:] = -float("inf")
    logits[:, :4] = float("inf")
    positions = torch.tensor([[5, 1, 7, 2]] * 3, device=device, dtype=torch.int32)
    offsets = torch.arange(-1, 256, device=device, dtype=torch.int32).repeat(3, 1)
    logical, scores = gather_index_candidates(offsets, logits, positions, 64)
    safe = offsets.clamp_min(0).long()
    expected_scores = logits.gather(1, safe)
    expected_logical = positions.gather(1, safe // 64) * 64 + safe % 64
    valid = (offsets >= 0) & (expected_scores > -float("inf"))
    torch.testing.assert_close(logical, torch.where(valid, expected_logical, -1).int())
    torch.testing.assert_close(
        scores, torch.where(valid, expected_scores, -float("inf"))
    )


@pytest.mark.parametrize(
    "num_splits,packed,cache_dtype,q_dtype,rank,rope_dim",
    [
        (4, False, torch.float16, torch.bfloat16, 128, 64),
        (1, True, torch.bfloat16, torch.float8_e4m3fn, 512, 0),
    ],
)
def test_dsa_tensor_core_tiles(
    device, monkeypatch, num_splits, packed, cache_dtype, q_dtype, rank, rope_dim
):
    from tokenspeed_kernel.ops.attention.dsa import triton as dsa_triton

    # Exercise both launch geometries independently of the device's SM count.
    monkeypatch.setattr(dsa_triton, "_num_kv_splits", lambda *_: num_splits)
    torch.manual_seed(1780)
    tokens, heads, width = 4, 17, 2051
    latent = torch.randn(width, rank, device=device, dtype=cache_dtype)
    rope = torch.randn(width, rope_dim, device=device, dtype=cache_dtype)
    query = torch.randn(
        tokens, heads, rank + rope_dim, device=device, dtype=torch.bfloat16
    ).to(q_dtype)
    sparse, reference_latent = (
        dsa_pack_fp8_sparse_kv(latent, rope) if packed else (None, latent)
    )
    slots = torch.randperm(width, device=device).int().repeat(tokens, 1)
    slots[:, 11::17] = -1
    lengths = torch.tensor([0, 33, width, 60], device=device, dtype=torch.int32)
    # An all-invalid row can have a positive live length.
    slots[3].fill_(-1)
    scale = (rank + rope_dim) ** -0.5
    kwargs = dict(
        q=query,
        kv_cache=None if packed else torch.cat((latent, rope), dim=-1),
        sparse_kv_cache=sparse,
        topk_slots=slots,
        topk_lens=lengths,
        max_seqlen_k=width,
        qk_nope_head_dim=128,
        kv_lora_rank=rank,
        qk_rope_head_dim=rope_dim,
        softmax_scale=scale,
        k_scale=0.7,
        page_size=64,
        return_lse=True,
        solution="triton",
        slot_order="selection",
    )
    supplied_out = torch.empty(
        heads, tokens, rank, device=device, dtype=torch.bfloat16
    ).transpose(0, 1)

    def check(output, lse):
        keys = torch.cat((reference_latent.float(), rope.float()), dim=-1)
        selected = keys[slots.clamp_min(0).long()]
        scores = torch.einsum("thd,tkd->thk", query.float(), selected) * (scale * 0.7)
        valid = (slots >= 0) & (
            torch.arange(width, device=device)[None, :] < lengths[:, None]
        )
        scores.masked_fill_(~valid[:, None, :], -float("inf"))
        expected_lse = scores.logsumexp(-1)
        probabilities = torch.where(
            valid[:, None, :],
            (scores - expected_lse[:, :, None]).exp(),
            0.0,
        )
        expected = torch.einsum("thk,tkd->thd", probabilities, selected[:, :, :rank])
        torch.testing.assert_close(output.float(), expected, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(lse, expected_lse, atol=1e-5, rtol=1e-5)
        assert not output[[0, 3]].any()
        assert torch.isneginf(lse[[0, 3]]).all()

    output, lse = dsa_decode(out=supplied_out, **kwargs)
    assert output is supplied_out
    check(output, lse)
    prefill, prefill_lse = dsa_prefill(**kwargs)
    check(prefill, prefill_lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = dsa_decode(**kwargs)
    lengths.copy_(torch.tensor([-1, width + 7, 65, 60], device=device))
    graph.replay()
    check(graph_out, graph_lse)


@pytest.mark.parametrize("packed", [False, True])
def test_dsa_batch_shapes_reuse_compilation(device, packed):
    from tokenspeed_kernel.ops.attention.dsa import triton as dsa_triton
    from utils import assert_no_triton_compile

    latent = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
    rope = torch.empty(64, 0, device=device, dtype=torch.bfloat16)
    sparse = dsa_pack_fp8_sparse_kv(latent, rope)[0] if packed else None
    query = torch.randn(1024, 2, 128, device=device, dtype=torch.bfloat16)
    slots = torch.full((1024, 512), -1, device=device, dtype=torch.int32)
    slots[:, :64] = torch.arange(64, device=device)
    lengths = torch.full((1024,), 64, device=device, dtype=torch.int32)

    def run(tokens):
        return dsa_decode(
            q=query[:tokens],
            kv_cache=None if packed else latent,
            sparse_kv_cache=sparse,
            topk_slots=slots[:tokens],
            topk_lens=lengths[:tokens],
            max_seqlen_k=64,
            qk_nope_head_dim=128,
            kv_lora_rank=128,
            qk_rope_head_dim=0,
            softmax_scale=128**-0.5,
            page_size=64,
            return_lse=True,
            solution="triton",
            slot_order="selection",
        )

    # Warm the bounded power-of-two split variants, then vary batch sizes
    # without changing model geometry or recompiling either launch stage.
    for power in range(11):
        run(1 << power)
    kernel = (
        dsa_triton._dsa_packed_kv_kernel if packed else dsa_triton._dsa_dense_kv_kernel
    )
    with (
        assert_no_triton_compile(kernel),
        assert_no_triton_compile(dsa_triton._dsa_merge_splits_kernel),
    ):
        for tokens in (3, 5, 7, 17, 33, 65, 129, 257, 513):
            run(tokens)
    torch.cuda.synchronize()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("channel_stride", [1, 2])
def test_dsa_strided_pages_are_read_in_place(dtype, channel_stride, monkeypatch):
    import tokenspeed_kernel.ops.attention.dsa.triton as dsa_triton
    from utils import assert_no_triton_compile

    torch.manual_seed(193)
    page_size, rank, rope = 64, 512, 64
    storage = torch.randn(
        4, page_size + 7, 1, (rank + rope) * channel_stride, device="cuda"
    ).to(dtype)
    cache = storage[:, :page_size, :, ::channel_stride]
    q = torch.randn(3, 2, rank + rope, device="cuda").to(dtype)
    slots = torch.tensor(
        [[0, 63, 64, 129, 250, -1], [130, 195, 66, -1, -1, -1], [-1] * 6],
        device="cuda",
        dtype=torch.int32,
    )
    slots = torch.nn.functional.pad(slots, (0, 512 - slots.shape[1]), value=-1)
    lens = torch.tensor([5, 3, 0], device="cuda", dtype=torch.int32)
    run_dense = dsa_triton._run_dense_kv

    def require_original_storage(q, kv_cache, *args, **kwargs):
        assert kv_cache.data_ptr() == cache.data_ptr()
        return run_dense(q, kv_cache, *args, **kwargs)

    monkeypatch.setattr(dsa_triton, "_run_dense_kv", require_original_storage)

    def run():
        return dsa_decode(
            q=q,
            kv_cache=cache,
            sparse_kv_cache=None,
            topk_slots=slots,
            topk_lens=lens,
            max_seqlen_k=256,
            qk_nope_head_dim=128,
            kv_lora_rank=rank,
            qk_rope_head_dim=rope,
            softmax_scale=192**-0.5,
            page_size=page_size,
            solution="triton",
            slot_order="selection",
            return_lse=True,
        )

    out, lse = run()
    with assert_no_triton_compile(dsa_triton._dsa_dense_kv_kernel):
        out2, lse2 = run()
    flat = cache.float().reshape(-1, rank + rope)
    for row, count in enumerate(lens.tolist()):
        if not count:
            assert torch.count_nonzero(out[row]) == 0
            assert torch.isneginf(lse[row]).all()
            continue
        selected = flat[slots[row, :count]]
        logits = q[row].float() @ selected.T * (192**-0.5)
        ref = logits.softmax(-1) @ selected[:, :rank]
        torch.testing.assert_close(out[row].float(), ref, atol=0.03, rtol=0.03)
        torch.testing.assert_close(lse[row], logits.logsumexp(-1), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out, out2)
    torch.testing.assert_close(lse, lse2)


# K3.1 under KVP: FP8 576-wide rows on 64-token pages; a rank owns ~256 of 2048 slots.
_RECORDS_PAGES = 64
_RECORDS_TOPK = 2048
_RECORDS_SCALE = 192**-0.5


def _records_inputs(tokens, degree, local_heads, *, seed):
    """Every rank's FP8 query heads ``[degree, tokens, local_heads, 576]``, a
    paged FP8 cache and one rank's compacted selection: an empty row, an
    all-invalid live row, a full-width row, a NaN query head, ``-1`` holes
    inside live prefixes and stale slots past every length."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    slots_count = _RECORDS_PAGES * 64
    cache = torch.randn(
        (_RECORDS_PAGES, 64, 1, 576),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    q = torch.randn(
        (degree, tokens, local_heads, 576),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    # FP8 E4M3 NaN: every key of that head scores NaN.
    q.view(torch.uint8)[degree - 1, 3, local_heads - 1, 7] = 0x7F
    slots = torch.randint(
        0,
        slots_count,
        (tokens, _RECORDS_TOPK),
        device="cuda",
        dtype=torch.int32,
        generator=generator,
    )
    lengths = torch.randint(
        0, 320, (tokens,), device="cuda", dtype=torch.int32, generator=generator
    )
    lengths[:4] = torch.tensor([0, 5, _RECORDS_TOPK, 64], device="cuda")
    slots[1, :5] = -1
    slots[4::7, ::5] = -1
    return q, cache, slots, lengths


def _token_major(q):
    """The rank-major gather as ``gather_query_heads`` lays it out: head
    ``r * local_heads + h`` of every token. Copied as bytes."""
    degree, tokens, local_heads, dim = q.shape
    return (
        q.view(torch.uint8)
        .permute(1, 0, 2, 3)
        .reshape(tokens, degree * local_heads, dim)
        .view(q.dtype)
    )


def _records_kwargs(cache, slots, lengths):
    return dict(
        kv_cache=cache,
        topk_slots=slots,
        topk_lens=lengths,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=_RECORDS_SCALE,
        page_size=64,
        solution="triton",
        slot_order="selection",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize(
    "tokens,degree,local_heads",
    [
        *[
            (tokens, degree, local_heads)
            for tokens in (1024, 1037)
            for degree in (2, 8)
            for local_heads in (8, 12, 16)
        ],
        # A full K3.1 prefill chunk at TP8 / KVP8.
        (16384, 8, 12),
    ],
)
def test_dsa_prefill_dcp_records_match_dispatch(tokens, degree, local_heads):
    q, cache, slots, lengths = _records_inputs(
        tokens, degree, local_heads, seed=tokens + 31 * degree + local_heads
    )
    heads = degree * local_heads
    assert dsa_prefill_dcp_records_supported(
        tokens=tokens, heads=heads, topk=_RECORDS_TOPK, q_dtype=q.dtype
    )
    kwargs = _records_kwargs(cache, slots, lengths)
    # Reference: head-sharded prefill with LSE, repacked into the all-to-all records.
    out, lse = dsa_prefill(
        q=_token_major(q),
        sparse_kv_cache=None,
        max_seqlen_k=_RECORDS_PAGES * 64,
        return_lse=True,
        **kwargs,
    )
    expected = dispatch_dcp_attention_partials(out, lse, degree=degree)
    records = dsa_prefill_dcp_records(q=q, **kwargs)
    assert records.dtype == torch.int32 and records.is_contiguous()
    assert records.shape == (degree, tokens, local_heads, 257)
    assert torch.equal(records, expected)
    # Empty and all-invalid rows give zero output and -inf LSE, as the combine expects.
    empty = records[:, :2]
    assert not empty[..., :256].any()
    neg_inf_bits = torch.tensor(-torch.inf).view(torch.int32).item()
    assert (empty[..., 256] == neg_inf_bits).all()
    assert torch.isfinite(records[..., 2, :, 256].view(torch.float32)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_dsa_prefill_dcp_records_refuse_split_launches():
    # Under one program per SM, dsa_prefill splits keys and the records would differ.
    sm_count = current_platform().sm_count

    def supported(tokens, heads):
        return dsa_prefill_dcp_records_supported(
            tokens=tokens, heads=heads, topk=2048, q_dtype=torch.float8_e4m3fn
        )

    assert not supported(0, 16)
    assert not supported(1, 16)
    assert not supported(sm_count, 16)
    assert supported(sm_count + 1, 16)
    # Heads past one 16-head block double the programs per token.
    assert supported(sm_count // 2 + 1, 17)
    q, cache, slots, lengths = _records_inputs(8, 2, 8, seed=5)
    with pytest.raises(NoKernelFoundError, match="dsa_prefill_dcp_records"):
        dsa_prefill_dcp_records(q=q, **_records_kwargs(cache, slots, lengths))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_dsa_prefill_dcp_records_compile_once_across_tokens():
    from tokenspeed_kernel.ops.attention.dsa import triton as dsa_triton
    from utils import assert_no_triton_compile

    degree, local_heads, most = 2, 12, 4099
    q, cache, slots, lengths = _records_inputs(most, degree, local_heads, seed=7)

    def run(tokens):
        rows = q.view(torch.uint8)[:, :tokens].contiguous().view(q.dtype)
        return dsa_prefill_dcp_records(
            q=rows, **_records_kwargs(cache, slots[:tokens], lengths[:tokens])
        )

    # Token count is not integer-specialized: one binary serves every prefill size.
    run(1024)
    with assert_no_triton_compile(dsa_triton._dsa_dense_kv_dcp_records_kernel):
        for tokens in (1025, 1040, 1999, 2048, most):
            run(tokens)
    torch.cuda.synchronize()


@pytest.mark.parametrize("cols", [32759, 32763, 32768, 32768 + 64])
def test_large_padded_topk_uses_bounded_compilation(monkeypatch, cols):
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as impl

    logits = torch.empty(1, cols)
    result = torch.empty(1, 2048, dtype=torch.int32)

    class RejectUnrolledKernel:
        def __getitem__(self, grid):
            raise AssertionError("large padded top-k must not unroll the full sort")

    monkeypatch.setattr(impl, "_dsa_logits_topk_kernel", RejectUnrolledKernel())
    monkeypatch.setattr(
        impl, "_radix_topk", lambda x, k, *, seq_lens, enable_pdl: result
    )
    assert (
        impl._topk_with_padding(logits, 2048, seq_lens=None, enable_pdl=False) is result
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("cols", [32759, 32763, 32768, 32768 + 64, 32768 + 128])
def test_topk_with_speculative_context_padding(cols):
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import triton_topk_from_logits

    torch.manual_seed(7)
    logits = torch.randint(-100, 100, (2, cols), device="cuda").float()
    actual = triton_topk_from_logits(logits, 2048, seq_lens=None, enable_pdl=False)
    expected = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :2048]
    torch.testing.assert_close(actual, expected.to(torch.int32), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize(
    ("cols", "topk"), [(73, 128), (4099, 64), (32759, 2048), (65537, 512)]
)
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
def test_triton_topk_reads_only_valid_prefixes(device, cols, topk, length_dtype):
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import triton_topk_from_logits

    lengths = [-3, 0, 1, topk - 1, topk, topk + 1, cols - 3, cols, cols + 7]
    rows = len(lengths)
    seq_lens = torch.empty(rows * 2, device=device, dtype=length_dtype)[::2]
    seq_lens.copy_(torch.tensor(lengths, device=device, dtype=length_dtype))
    logits = torch.empty(rows, cols * 2, device=device)[:, ::2]
    values = torch.randint(-4, 5, logits.shape, device=device).float()
    values[2].fill_(-float("inf"))
    valid = (
        torch.arange(cols, device=device)[None, :] < seq_lens.clamp(0, cols)[:, None]
    )
    # Poison the unwritten tail with values that would win an unmasked top-k.
    poison = torch.where(
        torch.arange(rows, device=device)[:, None] % 2 == 0,
        float("nan"),
        float("inf"),
    )
    logits.copy_(torch.where(valid, values, poison))
    expected = torch_dsa_logits_topk(logits, seq_lens, topk, 1)
    actual = triton_topk_from_logits(logits, topk, seq_lens=seq_lens, enable_pdl=False)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    masked = logits.masked_fill(~valid, -float("inf"))
    full_width = triton_topk_from_logits(masked, topk, seq_lens=None, enable_pdl=False)
    torch.testing.assert_close(full_width, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("cols", [4099, 65537])
def test_triton_topk_seq_lens_refresh_during_graph_replay(device, cols):
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import triton_topk_from_logits

    rows, topk = 4, 64
    logits = torch.randn(rows, cols, device=device)
    seq_lens = torch.full((rows,), cols, device=device, dtype=torch.int32)

    def forward():
        return triton_topk_from_logits(
            logits, topk, seq_lens=seq_lens, enable_pdl=False
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    for lengths in ([0, 1, topk - 1, topk + 1], [cols, 0, 8193, 17], [0] * rows):
        seq_lens.copy_(torch.tensor(lengths, device=device, dtype=torch.int32))
        values = torch.randint(-4, 5, logits.shape, device=device).float()
        valid = torch.arange(cols, device=device)[None, :] < seq_lens[:, None]
        logits.copy_(torch.where(valid, values, float("nan")))
        graph.replay()
        expected = torch_dsa_logits_topk(logits, seq_lens, topk, 1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("cols", [4099, 65537])
def test_triton_topk_lengths_and_strides_do_not_recompile(device, cols):
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as impl
    from utils import assert_no_triton_compile

    topk = 64

    def run(width, rows, column_stride, length_stride):
        logits = torch.randn(rows, width * column_stride, device=device)[
            :, ::column_stride
        ]
        seq_lens = torch.empty(rows * length_stride, device=device, dtype=torch.int32)[
            ::length_stride
        ]
        seq_lens.copy_(
            torch.arange(rows, device=device, dtype=torch.int32) * (width // rows)
        )
        actual = impl.triton_topk_from_logits(
            logits, topk, seq_lens=seq_lens, enable_pdl=False
        )
        expected = torch_dsa_logits_topk(logits, seq_lens, topk, 1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    run(cols, 2, 1, 1)
    widths = [5003, 6151, 8173] if cols == 4099 else [66003, 69635, 73711]
    with assert_no_triton_compile(
        impl._dsa_logits_topk_kernel,
        impl._dsa_radix_hist_kernel,
        impl._dsa_radix_update_kernel,
        impl._dsa_radix_scatter_kernel,
        impl._dsa_radix_sort_selected_kernel,
    ):
        for width, rows in zip(widths, (5, 3, 7), strict=True):
            run(width, rows, 2, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_triton_fp8_prefill_topk_scores_keys_past_the_grid_y_limit() -> None:
    """A workspace of more than 65,535 key blocks of 64 still scores every
    key: the best key sits in the last block."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import dsa_prefill_topk_fp8

    device, page_size = "cuda", 64
    index_k = torch.zeros(2 * page_size, 128, device=device)
    index_k[page_size] = 1.0
    packed, _ = _pack_index_k_cache(index_k, page_size)
    keys = 65_536 * 64 + 7
    slots = torch.zeros(keys, dtype=torch.int64, device=device)
    slots[-1] = page_size
    q = torch.ones(1, 4, 128, dtype=torch.bfloat16, device=device)
    positions, lens = dsa_prefill_topk_fp8(
        q,
        packed,
        torch.ones(1, 4, device=device),
        slots,
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.full((1,), keys, dtype=torch.int32, device=device),
        page_size=page_size,
        topk=1,
        softmax_scale=1.0,
    )
    assert lens.tolist() == [1]
    assert positions.tolist() == [[keys - 1]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("cols", [64, 32_768])
def test_triton_topk_rows_past_int32_element_offsets(cols: int) -> None:
    """Row 2 of the FP32 logits starts at element 2**31; both the sort
    (narrow) and radix (wide) selections, and the forced-candidate marking,
    read and write it where it is.

    The 2**30 row stride fits int32, as serving strides do, so row 2's offset
    overflows unless the kernels widen the row index. FP32 is the only logits
    dtype they take, so the span is 8 GB; only its three rows are touched,
    and it is returned to the device before the test ends so no worker keeps
    it cached.
    """
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _topk_with_padding,
        mark_forced_initial_local_logits,
    )

    rows, row_stride, topk = 3, 2**30, 4
    storage = torch.empty((rows - 1) * row_stride + cols, device="cuda")
    logits = storage.as_strided((rows, cols), (row_stride, 1))
    generator = torch.Generator(device="cuda").manual_seed(cols)
    logits.copy_(
        torch.rand(rows, cols, generator=generator, device="cuda")
        .argsort(dim=1)
        .float()
    )
    selected = _topk_with_padding(logits, topk, seq_lens=None, enable_pdl=False)
    expected = logits.topk(topk, dim=1).indices.int()
    assert torch.equal(selected.sort(dim=1).values, expected.sort(dim=1).values)
    mark_forced_initial_local_logits(
        logits,
        torch.full((rows,), cols, dtype=torch.int32, device="cuda"),
        initial_tokens=1,
        local_tokens=1,
    )
    assert torch.isinf(logits[:, [0, -1]]).all()
    torch.cuda.synchronize()
    del storage, logits
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_triton_radix_sort_rows_past_int32_element_offsets() -> None:
    """The radix selection's final sort reads and writes row 2 at element
    2**31, as it does at row 2**20 of a topk-2048 decode batch.

    Its selected values and indices share one row stride; here both live in
    one 8 GB int32 span, the values at a row's start and the indices just
    after, and the sort writes its output over the indices. Only the three
    rows are touched, and the span is returned to the device before the test
    ends so no worker keeps it cached.
    """
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as impl

    rows, stride, topk, cols = 3, 2**30, 4, 8
    storage = torch.empty(
        (rows - 1) * stride + 2 * topk, dtype=torch.int32, device="cuda"
    )
    values = storage.view(torch.float32).as_strided((rows, topk), (stride, 1))
    indices = storage.as_strided((rows, topk), (stride, 1), topk)
    generator = torch.Generator(device="cuda").manual_seed(5)
    expected_values = torch.rand(rows, topk, device="cuda", generator=generator)
    selected = torch.rand(rows, cols, device="cuda", generator=generator).argsort(dim=1)
    selected = selected[:, :topk].int()
    values.copy_(expected_values)
    indices.copy_(selected)
    impl._dsa_radix_sort_selected_kernel[(rows,)](
        values,
        indices,
        indices,
        stride,
        n_cols_padded=cols,
        topk=topk,
        ENABLE_PDL=False,
        num_warps=1,
    )
    order = expected_values.argsort(dim=1, descending=True)
    assert torch.equal(indices, selected.gather(1, order))
    torch.cuda.synchronize()
    del storage, values, indices
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_triton_fp8_decode_topk_queries_past_int32_element_offsets() -> None:
    """With 64 heads of 128 channels, query row 262144 starts at element
    2**31; its scores read that row, as a batch of only that row does.

    The query is 4 GB of BF16 with only its last row nonzero, and it is
    returned to the device before the test ends.
    """
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import dsa_decode_topk_fp8

    device, heads, dim, page_size, topk = "cuda", 64, 128, 64, 4
    tokens = (1 << 31) // (heads * dim) + 1
    q = torch.zeros((tokens, heads, dim), device=device, dtype=torch.bfloat16)
    generator = torch.Generator(device=device).manual_seed(7)
    q[-1] = torch.randn((heads, dim), device=device, generator=generator).to(q.dtype)
    weights = torch.rand((tokens, heads), device=device, generator=generator)
    packed, _ = _pack_index_k_cache(
        torch.randn((page_size, dim), device=device, generator=generator).to(
            torch.bfloat16
        ),
        page_size,
    )
    seq_lens = torch.zeros(tokens, device=device, dtype=torch.int32)
    seq_lens[-1] = page_size
    block_table = torch.zeros((tokens, 1), device=device, dtype=torch.int32)

    def topk_of(rows: slice, q, weights):
        slots, lens = dsa_decode_topk_fp8(
            q[rows],
            packed,
            weights[rows],
            seq_lens[rows],
            block_table[rows],
            page_size=page_size,
            topk=topk,
            softmax_scale=dim**-0.5,
        )
        return slots[-1].sort().values, lens[-1]

    expected = topk_of(slice(tokens - 1, tokens), q, weights)
    actual = topk_of(slice(0, tokens), q, weights)
    torch.cuda.synchronize()
    assert int(actual[1]) == topk
    assert torch.equal(actual[0], expected[0])
    del q, weights
    torch.cuda.empty_cache()


def _big_offset_device() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory >= 40 << 30
    )


@pytest.mark.skipif(not _big_offset_device(), reason="needs a 40 GB GPU")
def test_local_topk_to_global_slots_rows_past_int32_offsets() -> None:
    """Local top-k row 2, 2**30 int32 entries apart (an int32 row stride),
    starts at element 2**31; its slots convert as a batch of that row alone.
    Only the three rows are touched; the 8 GB span is freed on return."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        local_topk_to_global_slots,
    )

    rows, stride, topk = 3, 2**30, 4
    storage = torch.full(
        ((rows - 1) * stride + topk,), -1, dtype=torch.int32, device="cuda"
    )
    local = storage.as_strided((rows, topk), (stride, 1))
    local.copy_(torch.tensor([[0, 1, 2, 3]] * rows, dtype=torch.int32))
    block_table = torch.tensor([[5], [6], [7]], dtype=torch.int32, device="cuda")
    slots, lens = local_topk_to_global_slots(
        local_topk_offsets=local, block_table=block_table, block_size=64
    )
    alone, _ = local_topk_to_global_slots(
        local_topk_offsets=local[2:].contiguous(),
        block_table=block_table[2:],
        block_size=64,
    )
    torch.cuda.synchronize()
    assert torch.equal(slots[2], alone[0])
    assert slots[2].tolist() == [7 * 64 + i for i in range(topk)]
    assert lens.tolist() == [topk] * rows
    del storage, local
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _big_offset_device(), reason="needs a 40 GB GPU")
def test_fp8_decode_topk_page_table_rows_past_int32_offsets() -> None:
    """Request 32768 of a page table with an int32 row stride of 65536 starts
    at element 2**31; its keys are scored from that row, as a batch of that
    request alone does. A one-column view keeps the launch to one key block;
    the 8 GB span is freed on return."""
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import dsa_decode_topk_fp8

    device, heads, dim, page_size, topk = "cuda", 8, 128, 64, 4
    rows, row_stride = 32769, 65536
    storage = torch.empty(
        ((rows - 1) * row_stride + 1,), dtype=torch.int32, device=device
    )
    table = storage.as_strided((rows, 1), (row_stride, 1))
    table[-1, 0] = 0
    q = torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device=device)
    generator = torch.Generator(device=device).manual_seed(9)
    q[-1] = torch.randn((heads, dim), device=device, generator=generator).to(q.dtype)
    weights = torch.rand((rows, heads), device=device, generator=generator)
    packed, _ = _pack_index_k_cache(
        torch.randn((page_size, dim), device=device, generator=generator).to(
            torch.bfloat16
        ),
        page_size,
    )
    seq_lens = torch.zeros(rows, dtype=torch.int32, device=device)
    seq_lens[-1] = page_size

    def topk_of(sl: slice, q, weights, table):
        slots, _ = dsa_decode_topk_fp8(
            q[sl],
            packed,
            weights[sl],
            seq_lens[sl],
            table[sl],
            page_size=page_size,
            topk=topk,
            softmax_scale=dim**-0.5,
        )
        return slots[-1].sort().values

    expected = topk_of(slice(rows - 1, rows), q, weights, table)
    actual = topk_of(slice(0, rows), q, weights, table)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    del storage, table, q, weights
    torch.cuda.empty_cache()
