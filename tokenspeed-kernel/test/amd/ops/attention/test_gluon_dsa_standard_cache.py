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

"""GFX950/GFX1250 integration coverage for the standard block-split DSA cache."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.dsa import (
    dsa_index_scores,
    torch_dsa_paged_index_topk,
    torch_dsa_workspace_index_topk,
)
from utils import assert_no_triton_compile, is_cdna4, is_cdna5

if not (is_cdna4() or is_cdna5()):
    pytest.skip(
        "AMD GFX950 or GFX1250 is required for standard-cache Gluon DSA tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.kvcache.triton import (  # isort: skip
    index_k_block_split_scatter,
)

if is_cdna4():
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (  # isort: skip
        launch_gluon_dsa_decode_topk_standard_gfx950 as _decode_topk_gfx950,
        launch_gluon_dsa_prefill_topk_standard_gfx950 as _prefill_topk_gfx950,
    )

    # The shared tests check the selection itself, in either order.
    _decode_topk = partial(_decode_topk_gfx950, slot_order="selection")
    _prefill_topk = partial(_prefill_topk_gfx950, slot_order="selection")
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.standard_cache_logits import (  # isort: skip
        gluon_dsa_decode_topk_standard_gfx950 as _decode_logits_kernel,
    )
else:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.sparse_mla import (  # isort: skip
        launch_gluon_dsa_decode_topk_standard_gfx1250 as _decode_topk,
        launch_gluon_dsa_prefill_topk_standard_gfx1250 as _prefill_topk,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.standard_cache_logits import (  # isort: skip
        gluon_dsa_decode_topk_standard_gfx1250 as _decode_logits_kernel,
    )

_DEVICE = "cuda"
_PAGE_SIZE = 64
_HEAD_DIM = 128
_TOPK = 512
_SOFTMAX_SCALE = _HEAD_DIM**-0.5


@dataclass(frozen=True)
class _DecodeCase:
    q_len: int
    heads: int
    q_dtype: torch.dtype
    weight_dtype: torch.dtype


_DECODE_CASES = (
    _DecodeCase(1, 32, torch.bfloat16, torch.bfloat16),
    _DecodeCase(2, 64, torch.bfloat16, torch.float32),
    _DecodeCase(3, 32, torch.float8_e4m3fn, torch.bfloat16),
    _DecodeCase(4, 64, torch.float8_e4m3fn, torch.float32),
    _DecodeCase(5, 32, torch.bfloat16, torch.float32),
    _DecodeCase(6, 64, torch.float8_e4m3fn, torch.bfloat16),
    _DecodeCase(7, 32, torch.bfloat16, torch.bfloat16),
    _DecodeCase(8, 64, torch.float8_e4m3fn, torch.float32),
)


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device=_DEVICE)
    generator.manual_seed(seed)
    return generator


def _prepared_query(
    tokens: int,
    heads: int,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    values = (
        torch.randn(
            (tokens, heads, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * 0.15
    )
    if dtype == torch.bfloat16:
        query = values.to(torch.bfloat16)
        return query, None, query.float()

    scales = (
        torch.rand(
            (tokens, heads), device=_DEVICE, dtype=torch.float32, generator=generator
        )
        * 0.02
        + 0.01
    )
    query = (values / scales[..., None]).clamp(-448.0, 448.0).to(dtype)
    return query, scales.contiguous(), query.float() * scales[..., None]


def _noncompact_weights(
    tokens: int,
    heads: int,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    row_stride = 128 + heads
    backing = torch.empty((tokens, row_stride), device=_DEVICE, dtype=dtype)
    weights = backing[:, 128:]
    values = torch.randn(
        (tokens, heads), device=_DEVICE, dtype=torch.float32, generator=generator
    )
    values[:, 0] = values[:, 0].abs() + 0.1
    values[:, 1] = -(values[:, 1].abs() + 0.1)
    weights.copy_(values.to(dtype))
    assert weights.stride() == (row_stride, 1)
    assert weights.storage_offset() == 128
    return weights


def _pack_standard_cache(
    keys: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create the page-major FP8-plus-scale layout without scorer helpers."""
    assert keys.shape[0] % _PAGE_SIZE == 0
    num_slots = keys.shape[0]
    num_pages = num_slots // _PAGE_SIZE
    values = keys.float()
    scales = values.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-6) / 448.0
    key_fp8 = (values / scales).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    reference = key_fp8.float() * scales
    packed = torch.zeros((num_slots, 132), device=_DEVICE, dtype=torch.uint8)
    flat = packed.reshape(-1)
    page_bytes = _PAGE_SIZE * 132
    fp8_pages = torch.as_strided(
        flat.view(torch.float8_e4m3fn),
        (num_pages, _PAGE_SIZE, _HEAD_DIM),
        (page_bytes, _HEAD_DIM, 1),
    )
    scale_pages = torch.as_strided(
        flat.view(torch.float32),
        (num_pages, _PAGE_SIZE, 1),
        (page_bytes // 4, 1, 1),
        (_PAGE_SIZE * _HEAD_DIM) // 4,
    )
    fp8_pages.copy_(key_fp8.reshape(num_pages, _PAGE_SIZE, _HEAD_DIM))
    scale_pages.copy_(scales.reshape(num_pages, _PAGE_SIZE, 1))
    return packed, reference, key_fp8, scales


def _weighted_relu_scores(
    query: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
) -> torch.Tensor:
    return dsa_index_scores(query, weights, keys, _SOFTMAX_SCALE)


def _expected_decode(
    query: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    q_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected, expected_lens, _ = torch_dsa_paged_index_topk(
        query,
        weights,
        keys,
        seq_lens,
        block_table,
        page_size=_PAGE_SIZE,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
        q_len_per_req=q_len,
    )
    return expected, expected_lens


def _expected_prefill(
    query: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected, expected_lens, _ = torch_dsa_workspace_index_topk(
        query,
        weights,
        keys,
        workspace_slots,
        row_starts,
        row_ends,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
    )
    return expected, expected_lens


def _assert_topk(
    actual: torch.Tensor,
    actual_lens: torch.Tensor,
    expected: torch.Tensor,
    expected_lens: torch.Tensor,
) -> None:
    torch.testing.assert_close(actual_lens.cpu(), expected_lens.cpu())
    for row, count_tensor in enumerate(expected_lens):
        count = int(count_tensor.item())
        torch.testing.assert_close(
            torch.sort(actual[row, :count].cpu()).values,
            torch.sort(expected[row, :count].cpu()).values,
        )
        assert (actual[row, count:] == -1).all()


@pytest.mark.parametrize(
    "case",
    _DECODE_CASES,
    ids=lambda case: (
        f"q{case.q_len}-h{case.heads}-"
        f"{str(case.q_dtype).removeprefix('torch.')}-"
        f"w{str(case.weight_dtype).removeprefix('torch.')}"
    ),
)
def test_standard_cache_decode_matches_weighted_relu_oracle(case: _DecodeCase) -> None:
    generator = _generator(100 + case.q_len)
    seq_lens = torch.tensor((515, 641), device=_DEVICE, dtype=torch.int32)
    page_count = 11
    block_table = torch.tensor(
        (
            (17, 3, 20, 1, 14, 7, 10, 5, 21, 0, 12),
            (9, 18, 2, 16, 6, 13, 4, 19, 8, 15, 11),
        ),
        device=_DEVICE,
        dtype=torch.int32,
    )
    assert block_table.shape == (2, page_count)
    keys = (
        torch.randn(
            (block_table.numel() * _PAGE_SIZE, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * 0.15
    )
    cache, key_reference, _, _ = _pack_standard_cache(keys)
    query, q_scales, query_reference = _prepared_query(
        2 * case.q_len, case.heads, case.q_dtype, generator
    )
    weights = _noncompact_weights(
        2 * case.q_len, case.heads, case.weight_dtype, generator
    )
    if case.heads == 64:
        weights[:, :32].zero_()

    actual, actual_lens = _decode_topk(
        query,
        weights,
        seq_lens,
        block_table,
        page_size=_PAGE_SIZE,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
        q_len_per_req=case.q_len,
        index_k_cache=cache,
        q_scales=q_scales,
    )
    expected, expected_lens = _expected_decode(
        query_reference,
        weights,
        key_reference,
        seq_lens,
        block_table,
        case.q_len,
    )

    _assert_topk(actual, actual_lens, expected, expected_lens)


@pytest.mark.parametrize(
    ("heads", "q_dtype", "weight_dtype"),
    (
        (32, torch.bfloat16, torch.float32),
        (64, torch.float8_e4m3fn, torch.bfloat16),
        (32, torch.float8_e4m3fn, torch.float32),
        (32, torch.float8_e4m3fn, torch.bfloat16),
    ),
)
def test_standard_cache_prefill_uses_workspace_rows_not_global_slots(
    heads: int,
    q_dtype: torch.dtype,
    weight_dtype: torch.dtype,
) -> None:
    generator = _generator(200 + heads)
    num_slots = 22 * _PAGE_SIZE
    keys = (
        torch.randn(
            (num_slots, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * 0.15
    )
    cache, key_reference, _, _ = _pack_standard_cache(keys)
    workspace_rows = 704
    workspace_slots = (
        torch.arange(workspace_rows, device=_DEVICE) * 37 + 41
    ) % num_slots
    workspace_slots[96:160] = workspace_slots[11:75]
    workspace_slots = workspace_slots.to(torch.int64).contiguous()
    assert not torch.equal(
        workspace_slots, torch.arange(workspace_rows, device=_DEVICE)
    )
    assert workspace_slots.unique().numel() < workspace_slots.numel()
    row_starts = torch.tensor((7, 130, 260, 0, 530), device=_DEVICE, dtype=torch.int32)
    row_ends = torch.tensor(
        (535, 642, 600, 503, 530), device=_DEVICE, dtype=torch.int32
    )
    query, q_scales, query_reference = _prepared_query(
        row_starts.numel(), heads, q_dtype, generator
    )
    weights = _noncompact_weights(row_starts.numel(), heads, weight_dtype, generator)

    actual, actual_lens = _prefill_topk(
        query,
        weights,
        workspace_slots,
        row_starts,
        row_ends,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
        index_k_cache=cache,
        page_size=_PAGE_SIZE,
        q_scales=q_scales,
        max_logits_bytes=workspace_rows * 4 * 2,
    )
    expected, expected_lens = _expected_prefill(
        query_reference,
        weights,
        key_reference,
        workspace_slots,
        row_starts,
        row_ends,
    )

    _assert_topk(actual, actual_lens, expected, expected_lens)
    assert (actual[-1] == -1).all()


def _assert_same_selection_ascending(
    selection: torch.Tensor,
    selection_lens: torch.Tensor,
    ordered: torch.Tensor,
    ordered_lens: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """``ordered`` holds each row of ``selection`` with ``positions`` (each
    emitted id's token position, row by row) strictly ascending."""
    assert torch.equal(ordered_lens, selection_lens)
    for row, count in enumerate(selection_lens.tolist()):
        assert torch.equal(
            torch.sort(ordered[row, :count]).values,
            torch.sort(selection[row, :count]).values,
        )
        assert (positions[row, :count].diff() > 0).all()
        assert (ordered[row, count:] == -1).all()


@pytest.mark.skipif(not is_cdna4(), reason="slot_order='sorted' is gfx950's")
def test_standard_cache_sorted_slot_order_reorders_the_same_selection() -> None:
    # Decode emits global slots by ascending token position, prefill its
    # workspace rows ascending, over the same selection as "selection".
    generator = _generator(377)
    q_len = 4
    seq_lens = torch.tensor((515, 641), device=_DEVICE, dtype=torch.int32)
    block_table = torch.randperm(22, device=_DEVICE, generator=generator)
    block_table = block_table.reshape(2, 11).to(torch.int32)
    keys = (
        torch.randn(
            (22 * _PAGE_SIZE, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * 0.15
    )
    cache, _, _, _ = _pack_standard_cache(keys)
    query, _, _ = _prepared_query(2 * q_len, 32, torch.bfloat16, generator)
    weights = _noncompact_weights(2 * q_len, 32, torch.float32, generator)
    decode = {
        order: _decode_topk_gfx950(
            query,
            weights,
            seq_lens,
            block_table,
            page_size=_PAGE_SIZE,
            topk=_TOPK,
            softmax_scale=_SOFTMAX_SCALE,
            q_len_per_req=q_len,
            index_k_cache=cache,
            slot_order=order,
        )
        for order in ("selection", "sorted")
    }
    ordered = decode["sorted"][0]
    # A slot's position: its page's index in the request's table, then offset.
    page_index = torch.empty(22, device=_DEVICE, dtype=torch.int64)
    for req in range(2):
        page_index[block_table[req].long()] = torch.arange(11, device=_DEVICE)
    positions = page_index[ordered.long().clamp(min=0) // _PAGE_SIZE] * _PAGE_SIZE
    positions += ordered.long().clamp(min=0) % _PAGE_SIZE
    _assert_same_selection_ascending(*decode["selection"], *decode["sorted"], positions)

    workspace_slots = torch.randperm(704, device=_DEVICE, generator=generator)
    workspace_slots = workspace_slots.to(torch.int64) % (22 * _PAGE_SIZE)
    row_starts = torch.tensor((7, 130, 0, 530), device=_DEVICE, dtype=torch.int32)
    row_ends = torch.tensor((535, 642, 503, 530), device=_DEVICE, dtype=torch.int32)
    prefill = {
        order: _prefill_topk_gfx950(
            query[:4],
            weights[:4],
            workspace_slots,
            row_starts,
            row_ends,
            topk=_TOPK,
            softmax_scale=_SOFTMAX_SCALE,
            index_k_cache=cache,
            page_size=_PAGE_SIZE,
            slot_order=order,
        )
        for order in ("selection", "sorted")
    }
    _assert_same_selection_ascending(
        *prefill["selection"], *prefill["sorted"], prefill["sorted"][0]
    )


def test_standard_cache_decode_accepts_block_split_writer_output() -> None:
    generator = _generator(301)
    num_slots = 11 * _PAGE_SIZE
    source_keys = (
        torch.randn(
            (num_slots, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * 0.15
    )
    _, source_reference, key_fp8, key_scales = _pack_standard_cache(source_keys)
    cache = torch.zeros((num_slots, 132), device=_DEVICE, dtype=torch.uint8)
    locations = torch.randperm(num_slots, device=_DEVICE, generator=generator)
    index_k_block_split_scatter(
        cache,
        key_fp8,
        key_scales,
        locations,
        page_size=_PAGE_SIZE,
        head_dim=_HEAD_DIM,
        group_size=_HEAD_DIM,
        write_mask=None,
    )
    key_reference = torch.empty_like(source_reference)
    key_reference[locations] = source_reference
    seq_lens = torch.tensor((515,), device=_DEVICE, dtype=torch.int32)
    block_table = torch.randperm(11, device=_DEVICE, generator=generator).reshape(1, 11)
    block_table = block_table.to(torch.int32)
    query, _, query_reference = _prepared_query(1, 32, torch.bfloat16, generator)
    weights = _noncompact_weights(1, 32, torch.float32, generator)

    actual, actual_lens = _decode_topk(
        query,
        weights,
        seq_lens,
        block_table,
        page_size=_PAGE_SIZE,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
        index_k_cache=cache,
    )
    expected, expected_lens = _expected_decode(
        query_reference,
        weights,
        key_reference,
        seq_lens,
        block_table,
        1,
    )

    _assert_topk(actual, actual_lens, expected, expected_lens)


def test_standard_cache_decode_returns_empty_result_for_zero_pages() -> None:
    generator = _generator(349)
    query, _, _ = _prepared_query(1, 32, torch.bfloat16, generator)
    weights = _noncompact_weights(1, 32, torch.float32, generator)
    seq_lens = torch.zeros((1,), device=_DEVICE, dtype=torch.int32)
    block_table = torch.empty((1, 0), device=_DEVICE, dtype=torch.int32)
    cache = torch.empty((0, 132), device=_DEVICE, dtype=torch.uint8)
    out = torch.zeros((1, _TOPK), device=_DEVICE, dtype=torch.int32)
    lens_out = torch.full((1,), -1, device=_DEVICE, dtype=torch.int32)

    actual, actual_lens = _decode_topk(
        query,
        weights,
        seq_lens,
        block_table,
        page_size=_PAGE_SIZE,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
        index_k_cache=cache,
        out=out,
        lens_out=lens_out,
    )

    assert actual.data_ptr() == out.data_ptr()
    assert actual_lens.data_ptr() == lens_out.data_ptr()
    assert (actual == -1).all()
    assert (actual_lens == 0).all()


def test_standard_cache_decode_logits_cover_empty_and_short_spans() -> None:
    generator = _generator(350)
    seq_lens = torch.tensor((0, 1, 63, 64, 65), device=_DEVICE, dtype=torch.int32)
    block_table = torch.tensor(
        ((0, 1), (1, 0), (0, 1), (1, 0), (0, 1)),
        device=_DEVICE,
        dtype=torch.int32,
    )
    keys = torch.randn(
        (2 * _PAGE_SIZE, _HEAD_DIM),
        device=_DEVICE,
        dtype=torch.float32,
        generator=generator,
    )
    cache, key_reference, _, _ = _pack_standard_cache(keys)
    query, _, query_reference = _prepared_query(
        seq_lens.numel(), 32, torch.bfloat16, generator
    )
    weights = _noncompact_weights(seq_lens.numel(), 32, torch.float32, generator)
    logits = torch.full(
        (seq_lens.numel(), 2 * _PAGE_SIZE),
        float("nan"),
        device=_DEVICE,
        dtype=torch.float32,
    )

    if is_cdna4():
        # The gfx950 scorer splits the batch's pages over a GPU-sized grid.
        from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import sparse_mla

        shape = sparse_mla._standard_decode_shape(1, False)
        _decode_logits_kernel[(3,)](
            query,
            weights,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.float32),
            weights,
            seq_lens,
            block_table,
            logits,
            seq_lens.numel(),
            query.stride(0),
            query.stride(1),
            query.stride(2),
            weights.stride(0),
            weights.stride(1),
            weights.stride(0),
            weights.stride(1),
            block_table.stride(0),
            logits.stride(0),
            _SOFTMAX_SCALE,
            logits.shape[1],
            1,
            PAGE_SIZE=_PAGE_SIZE,
            PAGE_STRIDE_BYTES=_PAGE_SIZE * cache.stride(0),
            NUM_HEADS=32,
            HEAD_DIM=_HEAD_DIM,
            ROWS=1,
            WARPS_M=shape.warps_m,
            WARPS_N=shape.warps_n,
            NUM_STAGES=sparse_mla._STANDARD_DECODE_NUM_STAGES,
            RUN_PAGES=sparse_mla._STANDARD_DECODE_RUN_PAGES,
            BATCH_PAD=64,
            Q_IS_FP8=False,
            USE_BUFFER_STORE=True,
            num_warps=shape.warps_m * shape.warps_n,
            waves_per_eu=shape.waves_per_eu,
        )
    else:
        _decode_logits_kernel[(seq_lens.numel(), 1)](
            query,
            weights,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.float32),
            weights,
            seq_lens,
            block_table,
            logits,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            weights.stride(0),
            weights.stride(1),
            weights.stride(0),
            weights.stride(1),
            block_table.stride(0),
            logits.stride(0),
            _SOFTMAX_SCALE,
            logits.shape[1],
            1,
            PAGE_SIZE=_PAGE_SIZE,
            PAGE_STRIDE_BYTES=_PAGE_SIZE * cache.stride(0),
            NUM_HEADS=32,
            HEAD_DIM=_HEAD_DIM,
            BLOCK_N=64,
            CHUNK_N=256,
            NUM_WARPS=2,
            Q_IS_FP8=False,
            USE_BUFFER_LOAD=True,
            USE_BUFFER_STORE=True,
            num_warps=2,
            waves_per_eu=4,
        )
    torch.cuda.synchronize()

    assert logits[0].isnan().all()
    for row, length_tensor in enumerate(seq_lens[1:], start=1):
        length = int(length_tensor.item())
        positions = torch.arange(length, device=_DEVICE)
        pages = block_table[row, positions // _PAGE_SIZE].long()
        slots = pages * _PAGE_SIZE + positions.remainder(_PAGE_SIZE)
        expected = _weighted_relu_scores(
            query_reference[row], weights[row], key_reference[slots]
        )
        torch.testing.assert_close(
            logits[row, :length], expected, rtol=2.0e-2, atol=2.0e-2
        )
        assert logits[row, length:].isnan().all()


# The decode oracle test covers every specialization eagerly. Replay refreshes
# a BF16 query and weights (q_len 1) and an FP8 query, its scales and FP32
# weights over 64 heads (q_len 4).
@pytest.mark.parametrize("q_len", (1, 4))
def test_standard_cache_decode_cuda_graph_replays_changed_inputs(q_len: int) -> None:
    generator = _generator(400 + q_len)
    heads = 32 if q_len % 2 else 64
    q_dtype = torch.bfloat16 if q_len in (1, 2, 5) else torch.float8_e4m3fn
    weight_dtype = torch.bfloat16 if q_len in (1, 3, 6) else torch.float32
    seq_lens = torch.tensor((515,), device=_DEVICE, dtype=torch.int32)
    block_table = torch.randperm(11, device=_DEVICE, generator=generator).reshape(1, 11)
    block_table = block_table.to(torch.int32)
    keys = (
        torch.randn(
            (11 * _PAGE_SIZE, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=generator,
        )
        * 0.15
    )
    cache, _, _, _ = _pack_standard_cache(keys)
    query, q_scales, _ = _prepared_query(q_len, heads, q_dtype, generator)
    weights = _noncompact_weights(q_len, heads, weight_dtype, generator)
    out = torch.empty((q_len, _TOPK), device=_DEVICE, dtype=torch.int32)
    lens_out = torch.empty((q_len,), device=_DEVICE, dtype=torch.int32)

    def invoke() -> None:
        _decode_topk(
            query,
            weights,
            seq_lens,
            block_table,
            page_size=_PAGE_SIZE,
            topk=_TOPK,
            softmax_scale=_SOFTMAX_SCALE,
            q_len_per_req=q_len,
            index_k_cache=cache,
            q_scales=q_scales,
            out=out,
            lens_out=lens_out,
        )

    invoke()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()

    replacement_query, replacement_scales, replacement_reference = _prepared_query(
        q_len, heads, q_dtype, _generator(500 + q_len)
    )
    replacement_weights = _noncompact_weights(
        q_len, heads, weight_dtype, _generator(600 + q_len)
    )
    replacement_keys = (
        torch.randn(
            (11 * _PAGE_SIZE, _HEAD_DIM),
            device=_DEVICE,
            dtype=torch.float32,
            generator=_generator(700 + q_len),
        )
        * 0.15
    )
    replacement_cache, replacement_key_reference, _, _ = _pack_standard_cache(
        replacement_keys
    )
    query.copy_(replacement_query)
    weights.copy_(replacement_weights)
    if q_scales is not None:
        assert replacement_scales is not None
        q_scales.copy_(replacement_scales)
    cache.copy_(replacement_cache)
    seq_lens.fill_(509)
    block_table.copy_(torch.roll(block_table, shifts=3, dims=1))
    graph.replay()
    torch.cuda.synchronize()
    expected, expected_lens = _expected_decode(
        replacement_reference,
        weights,
        replacement_key_reference,
        seq_lens,
        block_table,
        q_len,
    )

    _assert_topk(out, lens_out, expected, expected_lens)


def _standard_prefill_logits_gfx1250(
    query: torch.Tensor,
    scales: torch.Tensor | None,
    cache: torch.Tensor,
    weights: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    logits: torch.Tensor,
    *,
    softmax_scale: float,
    use_buffer: bool,
) -> None:
    """Launch the GFX1250 prefill scorer with the launcher's tile constants."""
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa import sparse_mla
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.standard_cache_logits import (
        gluon_dsa_prefill_topk_standard_gfx1250,
    )

    scale_arg = scales if scales is not None else weights
    rows, columns = logits.shape
    block_n = sparse_mla._STANDARD_PREFILL_BLOCK_N
    split_cols = sparse_mla._score_split_cols(rows, columns, block_n, query.device)
    num_warps = sparse_mla._STANDARD_PREFILL_NUM_WARPS
    gluon_dsa_prefill_topk_standard_gfx1250[(rows, -(-columns // split_cols))](
        query,
        scale_arg,
        cache.view(torch.float8_e4m3fn),
        cache.view(torch.float32),
        weights,
        slots,
        starts,
        ends,
        starts,
        logits,
        *query.stride(),
        *scale_arg.stride(),
        *weights.stride(),
        logits.stride(0),
        softmax_scale,
        columns,
        split_cols,
        PAGE_SIZE=_PAGE_SIZE,
        PAGE_STRIDE_BYTES=_PAGE_SIZE * cache.stride(0),
        NUM_HEADS=query.shape[1],
        HEAD_DIM=_HEAD_DIM,
        BLOCK_N=block_n,
        NUM_WARPS=num_warps,
        Q_IS_FP8=scales is not None,
        USE_BUFFER_LOAD=use_buffer,
        USE_BUFFER_STORE=use_buffer,
        num_warps=num_warps,
        waves_per_eu=sparse_mla._STANDARD_PREFILL_WAVES_PER_EU,
    )


@pytest.mark.skipif(not is_cdna5(), reason="GFX1250 logical head fold")
def test_standard_prefill_logits_fold_64_heads_in_logical_order() -> None:
    # Heads 30..33 straddle the two 32-head WMMA groups. A sequential FP32 sum
    # absorbs the first +1 into 1e8 and keeps the last one; summing each group
    # first absorbs both and returns zero.
    heads, rows, width = 64, 1, _PAGE_SIZE
    query = torch.zeros((rows, heads, _HEAD_DIM), device=_DEVICE)
    query[:, :, 0] = 1.0
    query = query.to(torch.bfloat16)
    weights = torch.zeros((rows, heads), device=_DEVICE)
    weights[0, 30:34] = torch.tensor((1.0e8, 1.0, -1.0e8, 1.0), device=_DEVICE)
    keys = torch.zeros((width, _HEAD_DIM), device=_DEVICE)
    keys[:, 0] = 1.0
    cache, _, key_fp8, key_scales = _pack_standard_cache(keys)
    slots = torch.arange(width, device=_DEVICE, dtype=torch.int64)
    starts = torch.zeros((rows,), device=_DEVICE, dtype=torch.int32)
    ends = torch.full((rows,), width, device=_DEVICE, dtype=torch.int32)
    logits = torch.empty((rows, width), device=_DEVICE)

    _standard_prefill_logits_gfx1250(
        query,
        None,
        cache,
        weights,
        slots,
        starts,
        ends,
        logits,
        softmax_scale=1.0,
        use_buffer=True,
    )

    head_score = key_fp8[:, 0].float()
    expected = torch.zeros((width,), device=_DEVICE)
    for head in range(heads):
        expected += head_score * weights[0, head]
    expected = expected * key_scales[:, 0]
    torch.testing.assert_close(logits[0], expected, atol=0, rtol=0)
    assert (expected > 0).all()


# Launcher-level tests cover head counts and query dtypes on the buffer path.
# This one adds the global-memory path, which only very large caches select,
# and graph replay with refreshed inputs. 64 FP8 heads exercise both head
# groups and the query scales.
@pytest.mark.skipif(not is_cdna5(), reason="GFX1250 memory paths")
@pytest.mark.parametrize("use_buffer", (False, True))
def test_standard_prefill_graph_replay_on_buffer_and_global_paths(
    use_buffer: bool,
) -> None:
    generator = _generator(885)
    rows, heads, width = 4, 64, 641
    keys = torch.randn((704, _HEAD_DIM), device=_DEVICE, generator=generator) * 0.15
    cache, _, _, _ = _pack_standard_cache(keys)
    query, scales, _ = _prepared_query(rows, heads, torch.float8_e4m3fn, generator)
    weights = _noncompact_weights(rows, heads, torch.float32, generator)
    slots = ((torch.arange(width, device=_DEVICE) * 37 + 41) % 704).long()
    starts = torch.tensor((0, 7, 63, 64), device=_DEVICE, dtype=torch.int32)
    ends = torch.tensor((641, 529, 64, 64), device=_DEVICE, dtype=torch.int32)
    logits = torch.empty((rows, width), device=_DEVICE, dtype=torch.float32)

    def invoke() -> None:
        _standard_prefill_logits_gfx1250(
            query,
            scales,
            cache,
            weights,
            slots,
            starts,
            ends,
            logits,
            softmax_scale=_SOFTMAX_SCALE,
            use_buffer=use_buffer,
        )

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        invoke()
    # Refresh every input in place; the replay must read the new values.
    replacement, replacement_scales, query_reference = _prepared_query(
        rows, heads, torch.float8_e4m3fn, _generator(1985)
    )
    query.copy_(replacement)
    scales.copy_(replacement_scales)
    weights.mul_(-0.75)
    slots.copy_(slots.flip(0))
    ends.copy_(torch.maximum(starts, ends - 13))
    replacement_keys = (
        torch.randn((704, _HEAD_DIM), device=_DEVICE, generator=generator) * 0.15
    )
    replacement_cache, key_reference, _, _ = _pack_standard_cache(replacement_keys)
    cache.copy_(replacement_cache)
    logits.fill_(float("nan"))
    graph.replay()
    observed = logits.clone()
    invoke()

    for row in range(rows):
        start, end = int(starts[row]), int(ends[row])
        expected = _weighted_relu_scores(
            query_reference[row], weights[row], key_reference[slots[start:end]]
        )
        assert torch.equal(observed[row, start:end], logits[row, start:end])
        torch.testing.assert_close(
            observed[row, start:end], expected, atol=0.02, rtol=0.02
        )
        assert observed[row, :start].isnan().all()
        assert observed[row, end:].isnan().all()


@pytest.mark.skipif(not is_cdna5(), reason="GFX1250 column splits")
def test_standard_prefill_column_splits_follow_rows_without_recompiling() -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.standard_cache_logits import (
        gluon_dsa_prefill_topk_standard_gfx1250,
    )

    generator = _generator(1301)
    width, max_rows = 8192, 1024
    keys = torch.randn((width, _HEAD_DIM), device=_DEVICE, generator=generator) * 0.15
    cache, key_reference, _, _ = _pack_standard_cache(keys)
    query, _, query_reference = _prepared_query(max_rows, 64, torch.bfloat16, generator)
    weights = _noncompact_weights(max_rows, 64, torch.float32, generator)
    slots = torch.randperm(width, device=_DEVICE, generator=generator)
    starts = torch.randint(
        0, width // 2, (max_rows,), device=_DEVICE, generator=generator
    ).int()
    ends = starts + width // 2

    def run(rows: int) -> torch.Tensor:
        return _prefill_topk(
            query[:rows],
            weights[:rows],
            slots,
            starts[:rows],
            ends[:rows],
            topk=_TOPK,
            softmax_scale=_SOFTMAX_SCALE,
            index_k_cache=cache,
            page_size=_PAGE_SIZE,
        )

    run(1)
    # Short batches split each row over more programs; the split span is a
    # runtime argument, so it must not add kernel specializations.
    with assert_no_triton_compile(gluon_dsa_prefill_topk_standard_gfx1250):
        for rows in (3, 64, max_rows):
            actual, lens = run(rows)
    checked = slice(max_rows - 2, max_rows)
    expected, expected_lens = _expected_prefill(
        query_reference[checked],
        weights[checked],
        key_reference,
        slots,
        starts[checked],
        ends[checked],
    )
    _assert_topk(actual[checked], lens[checked], expected, expected_lens)


@pytest.mark.skipif(not is_cdna5(), reason="GFX1250 grouped prefill scorer")
@pytest.mark.parametrize("rows", (1, 37, 160))
def test_standard_prefill_grouped_rows_match_oracle_on_ragged_ranges(
    rows: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.attention.dsa.owned_rows_logits import (
        prefill_rows_logits_supported,
    )

    generator = _generator(1400 + rows)
    num_slots, width = 48 * _PAGE_SIZE, 2600
    keys = (
        torch.randn((num_slots, _HEAD_DIM), device=_DEVICE, generator=generator) * 0.15
    )
    cache, key_reference, _, _ = _pack_standard_cache(keys)
    slots = torch.randperm(num_slots, device=_DEVICE, generator=generator)[:width]
    ends = torch.randint(
        1, width + 1, (rows,), device=_DEVICE, generator=generator
    ).int()
    starts = (
        torch.rand((rows,), device=_DEVICE, generator=generator) * ends * 0.6
    ).int()
    starts[0] = ends[0]
    query, q_scales, query_reference = _prepared_query(
        rows, 32, torch.float8_e4m3fn, generator
    )
    weights = _noncompact_weights(rows, 32, torch.float32, generator)
    assert prefill_rows_logits_supported(
        query,
        q_scales,
        weights,
        cache,
        slots,
        page_size=_PAGE_SIZE,
        logits_rows=rows,
    )

    actual, actual_lens = _prefill_topk(
        query,
        weights,
        slots,
        starts,
        ends,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
        index_k_cache=cache,
        page_size=_PAGE_SIZE,
        q_scales=q_scales,
    )
    _, expected_lens, candidates = torch_dsa_workspace_index_topk(
        query_reference,
        weights,
        key_reference,
        slots,
        starts,
        ends,
        topk=_TOPK,
        softmax_scale=_SOFTMAX_SCALE,
    )
    torch.testing.assert_close(actual_lens.cpu(), expected_lens.cpu())
    # Scores this close to the k-th may swap across it.
    for row, (ids, scores) in enumerate(candidates):
        count = int(expected_lens[row])
        assert (actual[row, count:] == -1).all()
        if count == 0:
            continue
        selected = actual[row, :count].long()
        assert selected.unique().numel() == count
        assert ((selected >= ids[0]) & (selected <= ids[-1])).all()
        chosen = torch.zeros_like(scores, dtype=torch.bool)
        chosen[selected - ids[0]] = True
        tolerance = 1.0e-4 * scores.abs().max()
        if count < scores.numel():
            kth = scores.sort(descending=True).values[count - 1]
            assert scores[chosen].min() >= kth - tolerance
            assert scores[~chosen].max() <= kth + tolerance
