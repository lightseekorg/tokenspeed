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

from dataclasses import replace

import pytest
import tokenspeed_kernel.ops.attention.qsa as qsa_api
import tokenspeed_kernel.ops.attention.qsa.triton as qsa_ops
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.numerics.torch.attention.qsa import (
    qsa_logits_topk_ids,
    qsa_stream_topk_ids,
    torch_qsa_paged_block_scores,
    torch_qwen4_exp_qsa_pool_compress,
    torch_qwen4_exp_qsa_recent_rows,
    torch_qwen4_exp_qsa_rope,
)
from tokenspeed_kernel.ops.attention.qsa import qwen4_exp_qsa_block_topk
from tokenspeed_kernel.ops.attention.qsa.triton import (
    _qwen4_exp_qsa_stream_block_topk_kernel,
    qwen4_exp_qsa_commit_verify_layers,
    qwen4_exp_qsa_compress_and_store,
    qwen4_exp_qsa_prepare_metadata,
    qwen4_exp_qsa_recent_write,
    qwen4_exp_qsa_selected_slots,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from utils import assert_no_triton_compile, assert_warmup_covers

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Qwen4-Exp QSA kernels require CUDA or ROCm",
)


@pytest.mark.parametrize(
    "seq_lengths,query_lengths",
    [((3, 14, 23), 4), ((3, 14, 23), [3, 4, 5]), ((1, 14, 23), 6)],
)
def test_qwen4_exp_qsa_prepare_metadata_matches_torch(
    device: str, query_lengths: int | list[int], seq_lengths: tuple[int, ...]
) -> None:
    seq_lens = torch.tensor(seq_lengths, device=device, dtype=torch.int32)
    if not isinstance(query_lengths, int):
        query_lengths = torch.tensor(query_lengths, device=device, dtype=torch.int64)
    total_tokens = (
        query_lengths * seq_lens.shape[0]
        if isinstance(query_lengths, int)
        else int(query_lengths.sum())
    )
    ratio = 4
    qsa_page_size = 8
    recent_page_size = 4
    qsa_table = torch.tensor(
        [[2, 3, 4], [5, 6, 7], [8, 9, 10]], device=device, dtype=torch.int32
    )
    recent_table = torch.arange(2, 2 + 3 * 6, device=device, dtype=torch.int32).reshape(
        3, 6
    )
    draft_tags = torch.arange(3 * ratio, device=device, dtype=torch.int64).reshape(
        3, ratio
    )

    actual = qwen4_exp_qsa_prepare_metadata(
        seq_lens,
        query_lengths,
        total_tokens,
        qsa_table,
        qsa_page_size,
        recent_table,
        recent_page_size,
        ratio,
        enable_pdl=False,
        draft_logical_positions=draft_tags,
    )
    lengths = (
        torch.full_like(seq_lens, query_lengths, dtype=torch.int64)
        if isinstance(query_lengths, int)
        else query_lengths
    )
    request_ids = torch.arange(seq_lens.shape[0], dtype=torch.int32, device=device)
    expected_requests = torch.repeat_interleave(
        request_ids, lengths, output_size=total_tokens
    )
    cumulative = torch.cumsum(lengths, dim=0)
    row_starts = torch.repeat_interleave(
        cumulative - lengths, lengths, output_size=total_tokens
    )
    row_offsets = torch.arange(total_tokens, device=device) - row_starts
    expected_positions = (seq_lens.long() - lengths)[expected_requests] + row_offsets
    safe_positions = expected_positions.clamp_min(0)
    qsa_pages = qsa_table[expected_requests, safe_positions // qsa_page_size].long()
    expected_qsa = qsa_pages * qsa_page_size + safe_positions % qsa_page_size
    expected_qsa = torch.where(
        (expected_positions >= 0) & (qsa_pages > 0), expected_qsa, 0
    )
    recent_pages = recent_table[
        expected_requests, safe_positions // recent_page_size
    ].long()
    expected_recent = (
        recent_pages * recent_page_size + safe_positions % recent_page_size
    )
    expected_recent = torch.where(
        (expected_positions >= 0) & (recent_pages > 0), expected_recent, 0
    )
    expected_blocks = ((expected_positions + 1).clamp_min(0) // ratio).to(torch.int32)

    references = (
        expected_positions,
        expected_requests,
        expected_qsa,
        expected_recent,
        expected_blocks,
    )
    for value, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(value, reference)
    torch.testing.assert_close(
        draft_tags,
        torch.full_like(draft_tags, torch.iinfo(torch.int64).min),
    )


@pytest.mark.parametrize("uniform", [False, True])
def test_qwen4_exp_qsa_prepare_metadata_marks_padding_rows(
    device: str, uniform: bool
) -> None:
    """Rows past the requests' rows become padding in place, live rows unchanged."""
    seq_lens = torch.tensor([10, 7], device=device, dtype=torch.int32)
    lengths = 3 if uniform else torch.tensor([6, 3], device=device, dtype=torch.int32)
    live = 6 if uniform else 9
    tables = [
        torch.arange(1, 9, device=device, dtype=torch.int32).reshape(2, 4)
        for _ in range(2)
    ]
    args = (tables[0], 256, tables[1], 64, 4)
    unpadded = qwen4_exp_qsa_prepare_metadata(
        seq_lens, lengths, live, *args, enable_pdl=False
    )
    dtypes = [tensor.dtype for tensor in unpadded]
    for rows in (live + 1, 37):
        # Stale contents, as fixed buffers hold the previous forward's rows.
        out = tuple(
            torch.full((rows,), 99, device=device, dtype=dtype) for dtype in dtypes
        )
        padded = qwen4_exp_qsa_prepare_metadata(
            seq_lens, lengths, rows, *args, enable_pdl=False, out=out
        )
        for value, buffer, reference, pad in zip(
            padded, out, unpadded, (-1, 0, 0, 0, 0), strict=True
        ):
            assert value is buffer
            assert torch.equal(value[:live], reference)
            assert torch.equal(value[live:], torch.full_like(value[live:], pad))


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_qwen4_exp_qsa_prepare_metadata_marks_every_row_of_an_empty_batch(
    device: str, uniform: bool, masked: bool
) -> None:
    """With no request, every row of the padded extent becomes padding."""
    rows = 37
    seq_lens = torch.empty(0, device=device, dtype=torch.int32)
    lengths = 3 if uniform else torch.empty(0, device=device, dtype=torch.int32)
    table = torch.empty((0, 4), device=device, dtype=torch.int32)
    dtypes = (torch.int64, torch.int32, torch.int64, torch.int64, torch.int32)
    # Stale contents, as fixed buffers hold the previous forward's rows.
    out = tuple(torch.full((rows,), 99, device=device, dtype=dtype) for dtype in dtypes)
    mask = torch.ones(rows, device=device, dtype=torch.bool)
    accepted = (
        {"accepted_seq_lens": seq_lens, "num_extends": 0, "accepted_write_mask": mask}
        if masked
        else {}
    )
    padded = qwen4_exp_qsa_prepare_metadata(
        seq_lens,
        lengths,
        rows,
        table,
        256,
        table,
        64,
        4,
        enable_pdl=False,
        out=out,
        **accepted,
    )
    for value, buffer, pad in zip(padded, out, (-1, 0, 0, 0, 0), strict=True):
        assert value is buffer
        assert torch.equal(value, torch.full_like(value, pad))
    assert mask.any() != masked


def test_qwen4_exp_qsa_prepare_metadata_rejects_mismatched_outputs(
    device: str,
) -> None:
    seq_lens = torch.tensor([4], device=device, dtype=torch.int32)
    table = torch.ones((1, 1), device=device, dtype=torch.int32)
    out = tuple(
        torch.empty(8, device=device, dtype=dtype)
        for dtype in (torch.int64, torch.int32, torch.int64, torch.int64, torch.int64)
    )
    with pytest.raises(ValueError, match="invalid shapes or dtypes"):
        qwen4_exp_qsa_prepare_metadata(
            seq_lens, 4, 8, table, 256, table, 64, 4, enable_pdl=False, out=out
        )


def test_qwen4_exp_qsa_prepare_metadata_padding_reuses_one_binary(
    device: str,
) -> None:
    """Request and row counts vary per forward without new specializations."""
    table = torch.ones((16, 4), device=device, dtype=torch.int32)

    def run(batch: int, rows: int) -> None:
        seq_lens = torch.full((batch,), 5, device=device, dtype=torch.int32)
        lengths = torch.ones(batch, device=device, dtype=torch.int32)
        qwen4_exp_qsa_prepare_metadata(
            seq_lens, lengths, rows, table, 256, table, 64, 4, enable_pdl=False
        )

    run(1, 1)
    with assert_no_triton_compile(qsa_ops._qwen4_exp_qsa_prepare_metadata_kernel):
        for batch, rows in ((2, 16), (3, 17), (16, 48), (5, 112)):
            run(batch, rows)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("num_extends", [0, 1, 3])
@pytest.mark.parametrize("accepted_dtype", [torch.int32, torch.int64])
def test_qwen4_exp_qsa_prepare_metadata_masks_rows_past_the_accepted_lengths(
    device: str, uniform: bool, num_extends: int, accepted_dtype: torch.dtype
) -> None:
    """A draft's first step writes extend rows and each decode request's
    rows below its accepted length, where the row has a recent-cache slot."""
    seq_lens = torch.tensor([9, 14, 23], device=device, dtype=torch.int32)
    # Request 1 accepts nothing of its window, request 2 all of it.
    accepted = torch.tensor([7, 10, 23], device=device, dtype=accepted_dtype)
    lengths = 4 if uniform else torch.tensor([2, 4, 5], device=device)
    live_rows = 12 if uniform else 11
    total_tokens = live_rows + 3
    qsa_table = torch.ones((3, 3), device=device, dtype=torch.int32)
    # Page 0 marks a hole: rows there have no recent slot and are not written.
    recent_table = torch.tensor(
        [[2, 3, 4, 5, 6, 7], [8, 9, 10, 0, 11, 12], [13, 14, 15, 16, 17, 0]],
        device=device,
        dtype=torch.int32,
    )
    mask = torch.ones(total_tokens, device=device, dtype=torch.bool)

    logical, requests, _, recent_locs, _ = qwen4_exp_qsa_prepare_metadata(
        seq_lens,
        lengths,
        total_tokens,
        qsa_table,
        8,
        recent_table,
        4,
        4,
        enable_pdl=False,
        accepted_seq_lens=accepted,
        num_extends=num_extends,
        accepted_write_mask=mask,
    )

    frontier = accepted.to(torch.int64)[requests.long()]
    expected = (recent_locs > 0) & ((requests < num_extends) | (logical < frontier))
    assert torch.equal(mask, expected)
    assert not mask[live_rows:].any()
    # The table hole and the rejected tail are both exercised.
    assert (recent_locs[:live_rows] == 0).any()
    assert not expected[:live_rows].all() and expected[:live_rows].any()
    # The other outputs do not depend on the mask.
    plain = qwen4_exp_qsa_prepare_metadata(
        seq_lens,
        lengths,
        total_tokens,
        qsa_table,
        8,
        recent_table,
        4,
        4,
        enable_pdl=False,
    )
    assert torch.equal(plain[0], logical) and torch.equal(plain[3], recent_locs)


def test_qwen4_exp_qsa_prepare_metadata_mask_needs_all_of_its_operands(
    device: str,
) -> None:
    seq_lens = torch.tensor([8, 8], device=device, dtype=torch.int32)
    table = torch.ones((2, 4), device=device, dtype=torch.int32)
    mask = torch.empty(8, device=device, dtype=torch.bool)

    def run(**kwargs) -> None:
        qwen4_exp_qsa_prepare_metadata(
            seq_lens, 4, 8, table, 256, table, 64, 4, enable_pdl=False, **kwargs
        )

    with pytest.raises(ValueError, match="together"):
        run(accepted_seq_lens=seq_lens, num_extends=0)
    with pytest.raises(ValueError, match="together"):
        run(accepted_write_mask=mask)
    with pytest.raises(ValueError, match="invalid shape or dtype"):
        run(accepted_seq_lens=seq_lens, num_extends=0, accepted_write_mask=mask[:7])
    with pytest.raises(ValueError, match="num_extends"):
        run(accepted_seq_lens=seq_lens, num_extends=3, accepted_write_mask=mask)


def test_qwen4_exp_qsa_prepare_metadata_mask_reuses_one_binary(device: str) -> None:
    """Request, row and extend counts vary per draft round."""
    table = torch.ones((16, 4), device=device, dtype=torch.int32)

    def run(batch: int, num_extends: int) -> None:
        seq_lens = torch.full((batch,), 9, device=device, dtype=torch.int32)
        qwen4_exp_qsa_prepare_metadata(
            seq_lens,
            4,
            4 * batch,
            table,
            256,
            table,
            64,
            4,
            enable_pdl=False,
            accepted_seq_lens=seq_lens - 2,
            num_extends=num_extends,
            accepted_write_mask=torch.empty(4 * batch, device=device, dtype=torch.bool),
        )

    run(1, 0)
    with assert_no_triton_compile(qsa_ops._qwen4_exp_qsa_prepare_metadata_kernel):
        for batch, num_extends in ((2, 1), (3, 0), (16, 5), (5, 5)):
            run(batch, num_extends)


def test_qwen4_exp_qsa_prepare_metadata_slots_pass_int32(device: str) -> None:
    # FlatKV atom pages times the 256-token page pass int32 on large pools.
    far_page = (1 << 23) + 5
    seq_lens = torch.tensor([300], device=device, dtype=torch.int32)
    qsa_table = torch.tensor([[7, far_page]], device=device, dtype=torch.int32)
    far_recent_page = (1 << 25) + 7
    recent_table = torch.full((1, 5), far_recent_page, device=device, dtype=torch.int32)
    _, _, qsa_locs, recent_locs, _ = qwen4_exp_qsa_prepare_metadata(
        seq_lens,
        2,
        2,
        qsa_table,
        256,
        recent_table,
        64,
        4,
        enable_pdl=False,
    )
    expected = far_page * 256 + torch.tensor([42, 43], device=device)
    assert int(expected.min()) > torch.iinfo(torch.int32).max
    torch.testing.assert_close(qsa_locs, expected)
    expected_recent = far_recent_page * 64 + torch.tensor([42, 43], device=device)
    assert int(expected_recent.min()) > torch.iinfo(torch.int32).max
    torch.testing.assert_close(recent_locs, expected_recent)


def test_qwen4_exp_qsa_compress_writes_slots_past_int32(device: str) -> None:
    torch.manual_seed(5)
    ratio, head_dim, rotary_dim = 4, 16, 8
    far_page = (1 << 23) + 1
    logical = torch.tensor([3], device=device)
    requests = torch.zeros(1, device=device, dtype=torch.long)
    token_k = torch.randn(1, 1, head_dim, device=device, dtype=torch.bfloat16)
    recent_locs = torch.tensor([67], device=device, dtype=torch.int32)
    raw = torch.randn(2, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_values = logical[:, None].expand(-1, 3)
    position_cache = torch.zeros(2, 3, device=device, dtype=torch.int64)
    norm_weight = torch.rand(head_dim, device=device) + 0.5
    cos_sin_cache = torch.randn(16, rotary_dim, device=device)

    def compress(qsa_loc: int, compressed: torch.Tensor) -> None:
        qwen4_exp_qsa_compress_and_store(
            token_k,
            logical,
            requests,
            recent_locs,
            raw,
            position_values,
            position_cache,
            norm_weight,
            1e-6,
            cos_sin_cache,
            torch.tensor([qsa_loc], device=device, dtype=torch.int64),
            compressed,
            64,
            ratio,
            256,
            stage_verify_buffers=None,
            stage_draft=False,
        )

    near = torch.zeros(2, 64, 1, head_dim, device=device, dtype=torch.bfloat16)
    compress(256 + 3, near)
    assert far_page * 256 + 3 > torch.iinfo(torch.int32).max
    # 4-element row strides put the far row's element offset past 2^31 (4 GiB buffer).
    row_stride = 4
    far_offset = far_page * 64 * row_stride
    assert far_offset > torch.iinfo(torch.int32).max
    buffer = torch.zeros(
        far_offset + 64 * row_stride + head_dim, device=device, dtype=torch.bfloat16
    )
    far = buffer.as_strided(
        (far_page + 1, 64, 1, head_dim), (64 * row_stride, row_stride, head_dim, 1)
    )
    compress(far_page * 256 + 3, far)
    torch.cuda.synchronize()
    assert torch.count_nonzero(near[1, 0]) > 0
    written = buffer[far_offset : far_offset + head_dim]
    torch.testing.assert_close(written, near[1, 0, 0], rtol=0, atol=0)
    assert torch.count_nonzero(buffer) == torch.count_nonzero(written)


@pytest.mark.parametrize("stage", ["recent", "draft", "verify"])
@pytest.mark.parametrize("graph", [False, True])
def test_qwen4_exp_qsa_recent_write_slots_past_int32(
    device: str, stage: str, graph: bool
) -> None:
    torch.manual_seed(17)
    ratio, head_dim = 4, 16
    logical = torch.arange(ratio, device=device, dtype=torch.int64)
    requests = torch.zeros(ratio, device=device, dtype=torch.int32)
    keys = torch.randn(ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    positions = logical[:, None].expand(-1, 3).contiguous()
    weight = torch.rand(head_dim, device=device) + 0.5
    rope = torch.randn(16, 8, device=device)

    def run(page):
        recent_locs = page * 64 + logical
        qsa_locs = 256 + logical
        # Raw and position caches honor page strides. Reuse their backing page
        # to isolate recent-slot width without allocating a multi-GiB pool.
        # Compressed keys use flattened rows, so keep that cache contiguous.
        raw_storage = torch.zeros(
            1, ratio, 1, head_dim, device=device, dtype=keys.dtype
        )
        position_storage = torch.zeros(1, 3, device=device, dtype=torch.int64)
        compressed_storage = torch.zeros(
            2, 64, 1, head_dim, device=device, dtype=keys.dtype
        )
        raw = raw_storage.expand(page + 1, -1, -1, -1)
        position_cache = position_storage.expand(page + 1, -1)
        compressed = compressed_storage
        draft_raw = torch.zeros_like(raw_storage)
        draft_tags = torch.full((1, ratio), -1, device=device, dtype=torch.int64)
        draft_positions = torch.zeros_like(position_storage)
        staged_k = torch.empty(
            (1, 1, ratio, 1, head_dim), device=device, dtype=keys.dtype
        )
        staged_positions = torch.empty_like(positions)
        staged_logical = torch.empty_like(logical)
        staged_recent = torch.empty_like(recent_locs)
        raw_addresses = torch.tensor(
            [raw.data_ptr()], device=device, dtype=torch.uint64
        )
        position_addresses = torch.tensor(
            [position_cache.data_ptr()], device=device, dtype=torch.uint64
        )
        accepted = torch.tensor([ratio], device=device, dtype=torch.int32)

        def forward():
            qwen4_exp_qsa_compress_and_store(
                keys,
                logical,
                requests,
                recent_locs,
                raw,
                positions,
                position_cache,
                weight,
                1e-6,
                rope,
                qsa_locs,
                compressed,
                64,
                ratio,
                256,
                draft_raw_cache=draft_raw if stage == "draft" else None,
                draft_logical_positions=draft_tags if stage == "draft" else None,
                draft_position_cache=draft_positions if stage == "draft" else None,
                stage_verify_buffers=(
                    (staged_k[0], staged_positions, staged_logical, staged_recent)
                    if stage == "verify"
                    else None
                ),
                stage_draft=stage == "draft",
            )
            if stage == "recent":
                qwen4_exp_qsa_recent_write(
                    keys,
                    logical,
                    requests,
                    recent_locs,
                    positions,
                    raw,
                    position_cache,
                    64,
                    ratio,
                )
            elif stage == "verify":
                qwen4_exp_qsa_commit_verify_layers(
                    raw_addresses,
                    position_addresses,
                    staged_k,
                    staged_logical,
                    staged_recent,
                    staged_positions,
                    accepted,
                    raw,
                    position_cache,
                    64,
                    ratio,
                    verify_width=ratio,
                )

        forward()
        if graph:
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                forward()
            raw_storage.zero_()
            draft_raw.zero_()
            compressed_storage.zero_()
            captured.replay()
        if stage == "verify":
            torch.testing.assert_close(staged_recent, recent_locs)
        if stage == "draft":
            torch.testing.assert_close(draft_raw[0], keys, rtol=0, atol=0)
            torch.testing.assert_close(draft_tags[0], logical)
        else:
            torch.testing.assert_close(raw_storage[0], keys, rtol=0, atol=0)
        return compressed_storage.clone(), draft_raw.clone(), raw_storage.clone()

    near = run(1)
    far = run((1 << 25) + 3)
    for actual, expected in zip(far, near, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _ref_compress_pool(
    token_k,
    logical,
    requests,
    recent_locs,
    raw,
    position_values,
    position_cache,
    recent_page_size,
    ratio,
):
    return torch_qwen4_exp_qsa_pool_compress(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        recent_page_size=recent_page_size,
        ratio=ratio,
    )


def _ref_rope(tensor, positions, cos_sin_cache, rotary_dim, sections=None):
    return torch_qwen4_exp_qsa_rope(
        tensor, positions, cos_sin_cache, rotary_dim, sections
    )


def test_qwen4_exp_qsa_compress_and_store_matches_torch(device: str) -> None:
    # Rows 1 and 2 end compression groups; row 1's group spans the batch
    # start (cached fallback plus cached group-start positions), row 2 has
    # no valid compressed slot and must not write.
    _check_compress_and_store(
        device,
        seed=5,
        positions=[10, 11, 15],
        request_ids=[0, 0, 0],
        recent_slots=[130, 131, 134],
        qsa_slots=[0, 263, 0],
    )


def test_qwen4_exp_qsa_compress_and_store_keeps_requests_apart(device: str) -> None:
    # Row 5's group start and a member match under the other request; row 6's at other positions.
    _check_compress_and_store(
        device,
        seed=11,
        positions=[5, 9, 8, 7, 10, 11, 11],
        request_ids=[0, 1, 0, 0, 0, 1, 0],
        recent_slots=[133, 201, 136, 135, 138, 203, 139],
        qsa_slots=[0, 0, 0, 0, 0, 300, 263],
    )


def _check_compress_and_store(
    device: str,
    *,
    seed: int,
    positions: list[int],
    request_ids: list[int],
    recent_slots: list[int],
    qsa_slots: list[int],
) -> None:
    torch.manual_seed(seed)
    ratio, head_dim, rotary_dim, recent_page_size = 4, 16, 8, 64
    compressed_token_page_size, rows_per_page = 256, 64
    rows = len(positions)
    logical = torch.tensor(positions, device=device)
    requests = torch.tensor(request_ids, device=device)
    token_k = torch.randn(rows, 1, head_dim, device=device, dtype=torch.bfloat16)
    raw = torch.randn(4, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    # Disjoint ranges make a batch value taken for a cached one, or the reverse, visible.
    position_values = torch.randint(0, 32, (rows, 3), device=device, dtype=torch.int64)
    position_cache = torch.randint(32, 64, (4, 3), device=device, dtype=torch.int64)
    recent_locs = torch.tensor(recent_slots, device=device, dtype=torch.int32)
    qsa_locs = torch.tensor(qsa_slots, device=device, dtype=torch.int32)
    norm_weight = torch.rand(head_dim, device=device) + 0.5
    epsilon = 1e-6
    cos_sin_cache = torch.randn(64, rotary_dim, device=device)
    compressed = torch.zeros(
        4, rows_per_page, 1, head_dim, device=device, dtype=torch.bfloat16
    )

    qwen4_exp_qsa_compress_and_store(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        norm_weight,
        epsilon,
        cos_sin_cache,
        qsa_locs,
        compressed,
        recent_page_size,
        ratio,
        compressed_token_page_size,
        stage_verify_buffers=None,
        stage_draft=False,
    )

    pooled, first_positions = _ref_compress_pool(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        recent_page_size,
        ratio,
    )
    pooled = pooled.reshape(rows, head_dim).float()
    normed = (
        pooled
        * torch.rsqrt(pooled.pow(2).mean(dim=-1, keepdim=True) + epsilon)
        * norm_weight
    )
    rotated = _ref_rope(
        normed.view(rows, 1, head_dim),
        first_positions.T,
        cos_sin_cache,
        rotary_dim,
    )
    expected = torch.zeros_like(compressed).view(-1, 1, head_dim)
    boundaries = ((logical + 1) % ratio == 0) & (qsa_locs > 0) & (recent_locs > 0)
    indices = qsa_locs.long().clamp_min(0)
    locs = (indices // compressed_token_page_size) * rows_per_page + (
        indices % compressed_token_page_size
    ) // ratio
    locs = torch.where(boundaries, locs, torch.zeros_like(locs))
    expected.index_copy_(
        0,
        locs,
        torch.where(
            boundaries.view(-1, 1, 1), rotated.to(compressed.dtype), expected[0]
        ),
    )

    torch.testing.assert_close(
        compressed, expected.view_as(compressed), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    ("heads", "head_dim", "rotary_dim"),
    [(3, 16, 8), (6, 256, 64)],
)
def test_qwen4_exp_qsa_fused_query_and_verify_staging_matches_separate(
    device: str,
    heads: int,
    head_dim: int,
    rotary_dim: int,
) -> None:
    torch.manual_seed(7)
    rows, ratio = 6, 4
    section = rotary_dim // 6
    sections = (section, section, rotary_dim // 2 - 2 * section)
    wide = torch.randn(
        rows,
        heads * head_dim + head_dim + 3,
        device=device,
        dtype=torch.bfloat16,
    )
    query = wide[:, : heads * head_dim]
    token_k = wide[:, heads * head_dim : heads * head_dim + head_dim].reshape(
        rows, 1, head_dim
    )
    assert not query.is_contiguous()
    assert not token_k.is_contiguous()
    logical = torch.arange(10, 10 + rows, device=device, dtype=torch.int64)
    requests = torch.zeros(rows, device=device, dtype=torch.int64)
    recent_locs = (64 + logical).to(torch.int32)
    qsa_locs = (256 + logical).to(torch.int32)
    positions = torch.randint(0, 32, (3, rows), device=device, dtype=torch.int32)
    position_values = positions.T
    raw = torch.randn(4, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_cache = torch.randint(0, 32, (4, 3), device=device, dtype=torch.int64)
    q_weight = torch.rand(head_dim, device=device) + 0.5
    k_weight = torch.rand(head_dim, device=device) + 0.5
    cos_sin_cache = torch.randn(64, rotary_dim, device=device)
    expected_compressed = torch.zeros(
        4, 64, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    actual_compressed = torch.zeros_like(expected_compressed)

    query_heads = query.float().reshape(rows, heads, head_dim)
    normalized_query = (
        query_heads
        * torch.rsqrt(query_heads.square().mean(dim=-1, keepdim=True) + 1e-6)
        * q_weight
    )
    expected_query = _ref_rope(
        normalized_query,
        positions,
        cos_sin_cache,
        rotary_dim,
        sections,
    ).to(query.dtype)
    qwen4_exp_qsa_compress_and_store(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        k_weight,
        1e-6,
        cos_sin_cache,
        qsa_locs,
        expected_compressed,
        64,
        ratio,
        256,
        sections=sections,
        stage_verify_buffers=None,
        stage_draft=False,
    )
    staged = (
        token_k.new_empty((1, 4, 1, head_dim)),
        position_values.new_empty((1, 4, 3)),
        logical.new_empty((1, 4)),
        recent_locs.new_empty((1, 4)),
    )

    actual_query = qwen4_exp_qsa_compress_and_store(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        k_weight,
        1e-6,
        cos_sin_cache,
        qsa_locs,
        actual_compressed,
        64,
        ratio,
        256,
        sections=sections,
        query=query,
        query_norm_weight=q_weight,
        query_norm_epsilon=1e-6,
        num_query_heads=heads,
        stage_verify_buffers=staged,
        stage_draft=False,
    )

    torch.testing.assert_close(actual_query, expected_query, rtol=2e-2, atol=2e-2)
    # The query's own program must leave the compressed keys' bits unchanged.
    torch.testing.assert_close(actual_compressed, expected_compressed, rtol=0, atol=0)
    torch.testing.assert_close(staged[0], token_k[-4:].reshape_as(staged[0]))
    torch.testing.assert_close(staged[1], position_values[-4:].reshape_as(staged[1]))
    torch.testing.assert_close(staged[2], logical[-4:].reshape_as(staged[2]))
    torch.testing.assert_close(staged[3], recent_locs[-4:].reshape_as(staged[3]))


def test_qwen4_exp_qsa_fused_draft_staging_reads_old_ring_first(
    device: str,
) -> None:
    torch.manual_seed(11)
    rows, ratio, head_dim, rotary_dim = 2, 4, 16, 8
    logical = torch.tensor([3, 7], device=device, dtype=torch.int64)
    requests = torch.tensor([0, 1], device=device, dtype=torch.int64)
    recent_locs = torch.tensor([67, 135], device=device, dtype=torch.int32)
    qsa_locs = torch.tensor([259, 519], device=device, dtype=torch.int32)
    token_k = torch.randn(rows, 1, head_dim, device=device, dtype=torch.bfloat16)
    query = torch.randn(rows, head_dim, device=device, dtype=torch.bfloat16)
    position_values = logical[:, None].expand(-1, 3).clone()
    raw = torch.randn(4, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_cache = torch.zeros(4, 3, device=device, dtype=torch.int64)
    k_weight = torch.rand(head_dim, device=device) + 0.5
    q_weight = torch.rand(head_dim, device=device) + 0.5
    cos_sin_cache = torch.randn(32, rotary_dim, device=device)
    draft_raw = torch.randn(2, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    draft_positions = torch.tensor(
        [[0, 0, 0], [4, 4, 4]], device=device, dtype=torch.int64
    )
    draft_tags = torch.tensor(
        [[0, 1, 2, -1], [4, 5, 6, -1]], device=device, dtype=torch.int64
    )
    expected_scratch = (
        draft_raw.clone(),
        draft_positions.clone(),
        draft_tags.clone(),
    )
    actual_scratch = tuple(value.clone() for value in expected_scratch)
    expected_compressed = torch.zeros(
        4, 64, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    actual_compressed = torch.zeros_like(expected_compressed)

    qwen4_exp_qsa_compress_and_store(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        k_weight,
        1e-6,
        cos_sin_cache,
        qsa_locs,
        expected_compressed,
        64,
        ratio,
        256,
        draft_raw_cache=expected_scratch[0],
        draft_position_cache=expected_scratch[1],
        draft_logical_positions=expected_scratch[2],
        stage_verify_buffers=None,
        stage_draft=False,
    )
    scratch_slots = torch.remainder(logical, ratio).long()
    request_rows = requests.long()
    expected_scratch[0][request_rows, scratch_slots] = token_k
    expected_scratch[2][request_rows, scratch_slots] = logical
    starts = scratch_slots == 0
    expected_scratch[1][request_rows[starts]] = position_values[starts]
    qwen4_exp_qsa_compress_and_store(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        k_weight,
        1e-6,
        cos_sin_cache,
        qsa_locs,
        actual_compressed,
        64,
        ratio,
        256,
        draft_raw_cache=actual_scratch[0],
        draft_position_cache=actual_scratch[1],
        draft_logical_positions=actual_scratch[2],
        query=query,
        query_norm_weight=q_weight,
        query_norm_epsilon=1e-6,
        num_query_heads=1,
        stage_draft=True,
        stage_verify_buffers=None,
    )

    torch.testing.assert_close(actual_compressed, expected_compressed, rtol=0, atol=0)
    for actual, expected in zip(actual_scratch, expected_scratch, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_qwen4_exp_qsa_draft_group_start_cuda_graph(
    device: str, enable_pdl: bool
) -> None:
    torch.manual_seed(29)
    ratio, head_dim, rotary_dim = 4, 16, 8
    keys = torch.randn(4, 1, head_dim, device=device, dtype=torch.bfloat16)
    logical = torch.arange(4, 8, device=device, dtype=torch.int64)
    requests = torch.zeros(1, device=device, dtype=torch.int64)
    recent_locs = (64 + logical).to(torch.int32)
    qsa_locs = (256 + logical).to(torch.int32)
    positions = logical[:, None].expand(-1, 3).contiguous()
    raw = torch.randn(2, ratio, 1, head_dim, device=device, dtype=keys.dtype)
    raw_positions = torch.zeros(2, 3, device=device, dtype=torch.int64)
    weight = torch.rand(head_dim, device=device) + 0.5
    rope = torch.randn(32, rotary_dim, device=device)
    compressed = torch.zeros(2, 64, 1, head_dim, device=device, dtype=keys.dtype)
    draft_raw = torch.randn(1, ratio, 1, head_dim, device=device, dtype=keys.dtype)
    tags = torch.empty(1, ratio, device=device, dtype=torch.int64)
    draft_positions = torch.empty(1, 3, device=device, dtype=torch.int64)

    def reset():
        # A round starting at position 1 can stage tags 1/2/3 without writing
        # the group-start header. Position 4 must not use that header for RoPE.
        tags.copy_(torch.tensor([[-1, 1, 2, 3]], device=device))
        draft_positions.fill_(1 << 40)
        compressed.zero_()

    def forward():
        for step in range(ratio):
            qwen4_exp_qsa_compress_and_store(
                keys[step : step + 1],
                logical[step : step + 1],
                requests,
                recent_locs[step : step + 1],
                raw,
                positions[step : step + 1],
                raw_positions,
                weight,
                1e-6,
                rope,
                qsa_locs[step : step + 1],
                compressed,
                64,
                ratio,
                256,
                draft_raw_cache=draft_raw,
                draft_logical_positions=tags,
                draft_position_cache=draft_positions,
                enable_pdl=enable_pdl,
                stage_verify_buffers=None,
                stage_draft=True,
            )

    reset()
    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for _ in range(2):
        keys.normal_()
        reset()
        graph.replay()
        pooled = keys.float().mean(dim=0).squeeze(0)
        norm = pooled * torch.rsqrt(pooled.square().mean() + 1e-6) * weight
        half = rotary_dim // 2
        cos, sin = rope[4, :half], rope[4, half:]
        rotated = norm.clone()
        rotated[:half] = norm[:half] * cos - norm[half:rotary_dim] * sin
        rotated[half:rotary_dim] = norm[half:rotary_dim] * cos + norm[:half] * sin
        expected = torch.zeros_like(compressed)
        expected[1, 1, 0] = rotated.to(keys.dtype)
        torch.testing.assert_close(compressed, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(draft_raw[0], keys, rtol=0, atol=0)
        torch.testing.assert_close(tags[0], logical, rtol=0, atol=0)
        torch.testing.assert_close(draft_positions, positions[:1], rtol=0, atol=0)


def test_qwen4_exp_qsa_ignores_negative_draft_scratch_tags(device: str) -> None:
    ratio, head_dim, rotary_dim, recent_page_size = 4, 16, 8, 64
    logical = torch.tensor([2], device=device)
    requests = torch.zeros(1, device=device, dtype=torch.long)
    token_k = torch.randn(1, 1, head_dim, device=device, dtype=torch.bfloat16)
    recent_locs = torch.tensor([64], device=device, dtype=torch.int32)
    raw = torch.zeros(2, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_values = logical[:, None].expand(-1, 3)
    position_cache = torch.zeros(2, 3, device=device, dtype=torch.int64)
    norm_weight = torch.ones(head_dim, device=device)
    cos_sin_cache = torch.zeros(16, rotary_dim, device=device)
    cos_sin_cache[:, : rotary_dim // 2] = 1
    qsa_locs = torch.tensor([258], device=device, dtype=torch.int32)
    compressed = torch.zeros(2, 64, 1, head_dim, device=device, dtype=torch.bfloat16)
    draft_raw = torch.full(
        (1, ratio, 1, head_dim),
        torch.nan,
        device=device,
        dtype=torch.bfloat16,
    )
    # A legacy -1 empty tag collides with the group head expected at logical
    # position 2. Poisoning its uninitialized RoPE header makes an accidental
    # scratch hit address beyond the cos/sin table.
    draft_logical = torch.full((1, ratio), -1, device=device, dtype=torch.int64)
    draft_positions = torch.full(
        (1, 3), cos_sin_cache.shape[0] + 1024, device=device, dtype=torch.int64
    )

    qwen4_exp_qsa_compress_and_store(
        token_k,
        logical,
        requests,
        recent_locs,
        raw,
        position_values,
        position_cache,
        norm_weight,
        1e-6,
        cos_sin_cache,
        qsa_locs,
        compressed,
        recent_page_size,
        ratio,
        256,
        draft_raw_cache=draft_raw,
        draft_logical_positions=draft_logical,
        draft_position_cache=draft_positions,
        enable_pdl=True,
        stage_verify_buffers=None,
        stage_draft=False,
    )

    torch.cuda.synchronize()
    torch.testing.assert_close(compressed, torch.zeros_like(compressed))


def _ref_recent_write(
    token_k,
    logical,
    requests,
    recent_locs,
    position_values,
    raw,
    position_cache,
    recent_page_size,
    ratio,
    write_mask=None,
    request_limit=None,
):
    return torch_qwen4_exp_qsa_recent_rows(
        token_k,
        logical,
        requests,
        recent_locs,
        position_values,
        raw,
        position_cache,
        recent_page_size=recent_page_size,
        ratio=ratio,
        write_mask=write_mask,
        request_limit=request_limit,
    )


def test_qwen4_exp_qsa_recent_write_matches_torch(device: str) -> None:
    torch.manual_seed(11)
    ratio, head_dim, recent_page_size = 4, 8, 64
    # One request whose eight tokens reuse the four-slot ring twice; row 5 is
    # invalid so dedup must keep its shadowed row 1 writer.
    logical = torch.arange(8, device=device)
    requests = torch.zeros(8, device=device, dtype=torch.long)
    token_k = torch.randn(8, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_values = torch.randint(0, 64, (8, 3), device=device, dtype=torch.int64)
    recent_locs = torch.tensor(
        [64, 65, 66, 67, 68, 0, 70, 71], device=device, dtype=torch.int32
    )

    for kwargs in ({}, {"request_limit": 1}, {"request_limit": 0}):
        raw = torch.zeros(3, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
        position_cache = torch.zeros(3, 3, device=device, dtype=torch.int64)
        qwen4_exp_qsa_recent_write(
            token_k,
            logical,
            requests,
            recent_locs,
            position_values,
            raw,
            position_cache,
            recent_page_size,
            ratio,
            **kwargs,
        )
        expected_raw, expected_positions = _ref_recent_write(
            token_k,
            logical,
            requests,
            recent_locs,
            position_values,
            torch.zeros_like(raw),
            torch.zeros_like(position_cache),
            recent_page_size,
            ratio,
            **kwargs,
        )
        torch.testing.assert_close(raw, expected_raw)
        torch.testing.assert_close(position_cache, expected_positions)


@pytest.mark.parametrize("rows", [64, 67, 128, 131])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_qwen4_exp_qsa_recent_write_preserves_each_page(
    device: str, rows: int, masked: bool, enable_pdl: bool
) -> None:
    ratio, head_dim, page_size = 4, 8, 64
    logical = torch.arange(rows, device=device, dtype=torch.int64)
    requests = torch.zeros_like(logical)
    page_ids = torch.tensor([3, 1, 4], device=device, dtype=torch.int64)
    recent_locs = (page_ids[logical // page_size] * page_size + logical % page_size).to(
        torch.int32
    )
    token_k = (
        torch.arange(rows * head_dim, device=device, dtype=torch.float32)
        .reshape(rows, 1, head_dim)
        .to(torch.bfloat16)
    )
    positions = torch.stack((logical, logical + 1000, logical + 2000), dim=1)
    valid_rows = rows - 2 if masked else rows
    write_mask = logical < valid_rows if masked else None
    raw = torch.full((5, ratio, 1, head_dim), -1, device=device, dtype=torch.bfloat16)
    position_cache = torch.full((5, 3), -1, device=device, dtype=torch.int64)
    expected_raw, expected_positions = raw.clone(), position_cache.clone()
    # A later page has a separate ring. Each completed page must retain its
    # own last rows so a checkpoint at that page boundary can resume.
    for page_number, page in enumerate((3, 1, 4)):
        start = page_number * page_size
        stop = min(start + page_size, valid_rows)
        for row in range(max(start, stop - ratio), stop):
            expected_raw[page, row % ratio] = token_k[row]
            if row % ratio == 0:
                expected_positions[page] = positions[row]
    qwen4_exp_qsa_recent_write(
        token_k,
        logical,
        requests,
        recent_locs,
        positions,
        raw,
        position_cache,
        page_size,
        ratio,
        write_mask=write_mask,
        enable_pdl=enable_pdl,
    )
    torch.testing.assert_close(raw, expected_raw, atol=0, rtol=0)
    torch.testing.assert_close(position_cache, expected_positions, atol=0, rtol=0)


def test_qwen4_exp_qsa_recent_write_honors_explicit_mask(device: str) -> None:
    ratio, head_dim, recent_page_size = 4, 8, 64
    logical = torch.tensor([0, 1], device=device)
    requests = torch.tensor([0, 0], device=device)
    token_k = torch.ones(2, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_values = torch.full((2, 3), 7, device=device, dtype=torch.int64)
    recent_locs = torch.tensor([64, 65], device=device, dtype=torch.int32)
    write_mask = torch.tensor([False, True], device=device)
    raw = torch.zeros(2, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_cache = torch.zeros(2, 3, device=device, dtype=torch.int64)

    qwen4_exp_qsa_recent_write(
        token_k,
        logical,
        requests,
        recent_locs,
        position_values,
        raw,
        position_cache,
        recent_page_size,
        ratio,
        write_mask=write_mask,
    )

    assert raw[1, 0].abs().sum() == 0
    torch.testing.assert_close(
        raw[1, 1, 0], torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        position_cache[1], torch.zeros(3, device=device, dtype=torch.int64)
    )


def test_qwen4_exp_qsa_block_topk_matches_torch(device: str) -> None:
    torch.manual_seed(29)
    rows, heads, head_dim, page_size = 3, 4, 16, 64
    block_topk = 64
    pages_per_request = 6
    num_blocks = pages_per_request * page_size
    query = torch.randn(rows, heads, head_dim, device=device, dtype=torch.bfloat16)
    key_cache = torch.randn(
        4 * num_blocks, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = torch.randint(
        1,
        4 * pages_per_request,
        (rows, pages_per_request),
        device=device,
        dtype=torch.int32,
    )
    # Request 1 owns fewer blocks than block_topk, exercising the -1 padding.
    requests = torch.tensor([0, 1, 2], device=device, dtype=torch.long)
    complete_blocks = torch.tensor([200, 40, 384], device=device, dtype=torch.int32)

    actual = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        requests,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=1,
        max_partial_bytes=32 * 1024 * 1024,
        path="stream",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        enable_pdl=False,
    )

    block_ids = torch.arange(num_blocks, device=device)
    columns = block_ids // page_size
    offsets = block_ids % page_size
    for row in range(rows):
        pages = page_table[requests[row]][columns].long()
        slots = pages * page_size + offsets
        gathered = key_cache[slots, 0]
        scores = torch.relu(
            torch.einsum("hd,nd->hn", query[row].float(), gathered.float())
        ).sum(dim=0)
        valid = block_ids < complete_blocks[row]
        scores = torch.where(valid, scores, torch.tensor(-float("inf"), device=device))
        expected = set(
            torch.topk(
                scores,
                min(block_topk, int(complete_blocks[row]), num_blocks),
            ).indices.tolist()
        )
        got = [int(value) for value in actual[row] if value >= 0]
        assert len(got) == len(expected)
        assert set(got) == expected


def test_qwen4_exp_qsa_block_topk_long_stream_matches_torch(device: str) -> None:
    # A long stream retains one exact running set across every key tile.
    torch.manual_seed(31)
    rows, heads, head_dim, page_size = 2, 4, 16, 64
    block_topk = 512
    pages_per_request = 256
    num_blocks = pages_per_request * page_size
    query = torch.randn(rows, heads, head_dim, device=device, dtype=torch.bfloat16)
    key_cache = torch.randn(
        num_blocks, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = torch.randint(
        1,
        pages_per_request,
        (rows, pages_per_request),
        device=device,
        dtype=torch.int32,
    )
    requests = torch.tensor([0, 1], device=device, dtype=torch.long)
    complete_blocks = torch.tensor([num_blocks, 300], device=device, dtype=torch.int32)

    actual = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        requests,
        complete_blocks,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=1,
        max_partial_bytes=32 * 1024 * 1024,
        path="stream",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        enable_pdl=False,
    )

    block_ids = torch.arange(num_blocks, device=device)
    columns = block_ids // page_size
    offsets = block_ids % page_size
    for row in range(rows):
        pages = page_table[requests[row]][columns].long()
        slots = pages * page_size + offsets
        gathered = key_cache[slots, 0]
        scores = torch.relu(
            torch.einsum("hd,nd->hn", query[row].float(), gathered.float())
        ).sum(dim=0)
        valid = block_ids < complete_blocks[row]
        scores = torch.where(valid, scores, torch.tensor(-float("inf"), device=device))
        expected = torch.topk(
            scores,
            min(block_topk, int(complete_blocks[row]), num_blocks),
        )
        got = [int(value) for value in actual[row] if value >= 0]
        assert len(got) == len(expected.indices)
        assert len(set(got)) == len(got)
        assert all(index < int(complete_blocks[row]) for index in got)
        torch.testing.assert_close(
            scores[got].sort(descending=True).values, expected.values, rtol=0, atol=0
        )


def _block_topk_reference_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    requests: torch.Tensor,
    complete_blocks: torch.Tensor,
    page_size: int,
    num_blocks: int,
) -> list[torch.Tensor]:
    """Per-row FP32 block scores with ``-inf`` outside ``complete_blocks``."""
    table = page_table[:, : -(-num_blocks // page_size)]
    scores = torch_qsa_paged_block_scores(
        query, key_cache, table, requests, complete_blocks, page_size=page_size
    )
    return list(scores[:, :num_blocks].unbind(0))


def _expected_logits_ids(scores: torch.Tensor, k: int, n_cols_padded: int) -> list[int]:
    """Reference ids under the DSA selection kernel's tie-breaking (the
    padded width only fixes the kernel's packing)."""
    return qsa_logits_topk_ids(scores, k)


@pytest.mark.parametrize("query_group_size", [1, 4])
@pytest.mark.parametrize("tile_programs", [1, 2, 5])
@pytest.mark.parametrize("group_programs", [1, 4])
def test_qwen4_exp_qsa_scores_leave_invalid_blocks_unwritten(
    device: str, query_group_size: int, tile_programs: int, group_programs: int
) -> None:
    rows, heads, dim, page_size, columns = 4, 3, 32, 64, 9
    num_blocks = page_size * columns
    query = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)
    keys = torch.randn(
        (columns + 1) * page_size, 1, dim, device=device, dtype=query.dtype
    )
    keys[:page_size].fill_(float("nan"))
    table = torch.arange(1, columns + 1, device=device, dtype=torch.int32)[None, :]
    requests = torch.zeros(rows, device=device, dtype=torch.int64)
    complete = torch.tensor([0, 1, 129, 513], device=device, dtype=torch.int32)
    logits = torch.full((rows, num_blocks), float("nan"), device=device)
    qsa_ops._qwen4_exp_qsa_score_blocks_kernel[
        (min(rows // query_group_size, group_programs), tile_programs)
    ](
        query,
        keys,
        table,
        requests,
        complete,
        logits,
        heads,
        dim,
        num_blocks,
        rows // query_group_size,
        page_size,
        *query.stride(),
        keys.stride(0),
        keys.stride(2),
        table.stride(0),
        logits.stride(0),
        BLOCK_N=128,
        BLOCK_H=4,
        BLOCK_D=32,
        QUERY_GROUP_SIZE=query_group_size,
        LOOP_QUERY_GROUPS=group_programs < rows // query_group_size,
        ENABLE_PDL=False,
        num_warps=4,
        num_stages=2,
    )
    expected = torch.stack(
        _block_topk_reference_scores(
            query, keys, table, requests, complete, page_size, num_blocks
        )
    )
    valid = torch.arange(num_blocks, device=device)[None, :] < complete[:, None]
    torch.testing.assert_close(logits[valid], expected[valid], rtol=1e-5, atol=1e-4)
    assert torch.isnan(logits[~valid]).all()


def test_qwen4_exp_qsa_score_grid_refreshes_without_recompile(device: str) -> None:
    torch.manual_seed(149)
    batch, width, heads, dim, page_size = 3, 4, 4, 128, 64
    rows, max_columns = batch * width, 19
    query = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)
    keys = torch.randn(
        (batch * max_columns + 1) * page_size,
        1,
        dim,
        device=device,
        dtype=query.dtype,
    )
    keys[:page_size].fill_(float("nan"))
    requests = torch.arange(batch, device=device).repeat_interleave(width)
    complete = torch.zeros(rows, device=device, dtype=torch.int32)
    kernel = qsa_ops._qwen4_exp_qsa_score_blocks_kernel

    def launch(table, logits, tile_programs):
        kernel[(batch, tile_programs)](
            query,
            keys,
            table,
            requests,
            complete,
            logits,
            heads,
            dim,
            table.shape[1] * page_size,
            batch,
            page_size,
            *query.stride(),
            keys.stride(0),
            keys.stride(2),
            table.stride(0),
            logits.stride(0),
            BLOCK_N=128,
            BLOCK_H=heads,
            BLOCK_D=dim,
            QUERY_GROUP_SIZE=width,
            LOOP_QUERY_GROUPS=False,
            ENABLE_PDL=False,
            num_warps=4,
            num_stages=2,
        )

    full_table = torch.arange(
        1, batch * max_columns + 1, device=device, dtype=torch.int32
    ).reshape(batch, max_columns)
    for columns, tile_programs in ((9, 1), (16, 2), (19, 3)):
        num_blocks = columns * page_size
        # Serving shortens the view while preserving the allocation's row stride.
        table = full_table[:, :columns]
        logits = torch.empty(rows, num_blocks, device=device)
        # Width, row stride and grid changes must reuse one compiled kernel.
        if columns == 9:
            launch(table, logits, tile_programs)
            torch.cuda.synchronize()
        with assert_no_triton_compile(kernel):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(table, logits, tile_programs)
            for frontiers in (
                [num_blocks] * rows,
                [0, 1, 127, 128, 129, 511, 513, num_blocks, 0, 0, 0, 0],
                [num_blocks] * rows,
                [0] * rows,
            ):
                query.normal_()
                keys[page_size:].normal_()
                complete.copy_(
                    torch.tensor(frontiers, device=device, dtype=torch.int32)
                )
                logits.fill_(float("nan"))
                graph.replay()
                expected = torch.stack(
                    _block_topk_reference_scores(
                        query, keys, table, requests, complete, page_size, num_blocks
                    )
                )
                valid = (
                    torch.arange(num_blocks, device=device)[None, :] < complete[:, None]
                )
                torch.testing.assert_close(
                    logits[valid], expected[valid], rtol=1e-5, atol=1e-4
                )
                assert torch.isnan(logits[~valid]).all()


@pytest.mark.parametrize("queries_per_request", [None, 1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize(("heads", "head_dim"), [(3, 32), (4, 128), (6, 96)])
def test_qwen4_exp_qsa_grouped_scores_match_independent_queries(
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    queries_per_request: int | None,
    heads: int,
    head_dim: int,
) -> None:
    torch.manual_seed(113)
    widths = [1, 3, 5] if queries_per_request is None else [queries_per_request] * 3
    rows, page_size, columns, block_topk = sum(widths), 64, 9, 64
    num_blocks = page_size * columns
    # Keep the projection's strided Q view and a non-contiguous page table.
    query = torch.randn(rows, heads + 1, head_dim, device=device, dtype=torch.bfloat16)[
        :, :heads
    ]
    key_cache = torch.randn(
        (3 * columns + 1) * page_size,
        1,
        head_dim,
        device=device,
        dtype=query.dtype,
    )
    key_cache[:page_size].fill_(float("nan"))
    table = torch.empty((3, columns + 2), device=device, dtype=torch.int32)
    table[:, :columns] = (
        torch.randperm(3 * columns, device=device).reshape(3, columns) + 1
    )
    table = table[:, :columns]
    # Owning request IDs need not match the order of the uniform query runs.
    requests = torch.tensor(
        [request for request, width in zip((2, 0, 1), widths) for _ in range(width)],
        device=device,
        dtype=torch.int64,
    )
    frontiers = [0, 1, 63, 64, 127, 128, 129, 511, 513, num_blocks]
    complete = torch.tensor(
        [frontiers[row % len(frontiers)] for row in range(rows)],
        device=device,
        dtype=torch.int32,
    )
    # A padded request must select no blocks without reading page 0.
    table[1].zero_()
    complete[-widths[-1] :].zero_()
    scores = []
    select = qsa_api.qsa_block_topk_select

    def record_scores(logits, topk, **kwargs):
        assert kwargs["lengths"] is complete
        valid = torch.arange(num_blocks, device=device)[None, :] < complete[:, None]
        scores.append(logits.masked_fill(~valid, -float("inf")))
        return select(logits, topk, **kwargs)

    monkeypatch.setattr(qsa_api, "qsa_block_topk_select", record_scores)
    selected = []
    for width in (queries_per_request, None):
        selected.append(
            qwen4_exp_qsa_block_topk(
                query,
                key_cache,
                table,
                requests,
                complete,
                page_size=page_size,
                block_topk=block_topk,
                queries_per_request=width,
                max_partial_bytes=32 * 1024 * 1024,
                path="logits",
                max_logits_bytes=256 << 20,
                solution=None,
                override=None,
                enable_pdl=False,
            )
        )
    expected = torch.stack(
        _block_topk_reference_scores(
            query, key_cache, table, requests, complete, page_size, num_blocks
        )
    )
    # Grouping changes the dot/reduction layout, so FP32 scores may round
    # differently even when both layouts agree with the reference.
    torch.testing.assert_close(scores[0], scores[1], rtol=1e-5, atol=1e-4)
    n_cols_padded = 1 << (max(num_blocks, block_topk) - 1).bit_length()
    for logits, indices in zip(scores, selected):
        torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-4)
        assert torch.isneginf(logits[-widths[-1] :]).all()
        assert (indices[-widths[-1] :] == -1).all()
        # Near-ties can change membership across layouts. Each selection
        # must still match its own scores, including tie-breaking and padding.
        for row in range(rows):
            expected_ids = _expected_logits_ids(logits[row], block_topk, n_cols_padded)
            expected_ids += [-1] * (block_topk - len(expected_ids))
            assert sorted(indices[row].tolist()) == sorted(expected_ids)


def test_qwen4_exp_qsa_grouped_scores_refresh_during_graph_replay(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(127)
    # Force a bounded production grid so replay must walk multiple tiles per CTA.
    platform = replace(qsa_ops.current_platform(), sm_count=1)
    monkeypatch.setattr(qsa_ops, "current_platform", lambda: platform)
    batch, width, heads, dim, page_size, columns = 3, 4, 4, 128, 64, 19
    rows = batch * width
    query = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)
    keys = torch.randn(
        (batch * columns + 1) * page_size,
        1,
        dim,
        device=device,
        dtype=query.dtype,
    )
    table = torch.arange(
        1, batch * columns + 1, device=device, dtype=torch.int32
    ).reshape(batch, columns)
    requests = torch.arange(batch, device=device).repeat_interleave(width)
    complete = torch.full((rows,), 1216, device=device, dtype=torch.int32)

    def forward(queries_per_request):
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=page_size,
            block_topk=64,
            queries_per_request=queries_per_request,
            max_partial_bytes=32 * 1024 * 1024,
            path="logits",
            max_logits_bytes=256 << 20,
            solution=None,
            override=None,
            enable_pdl=False,
        )

    forward(width)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward(width)
    for frontiers in (
        [0, 1, 127, 128, 129, 511, 513, 1216, 0, 0, 0, 0],
        [1216, 513, 511, 129, 128, 127, 1, 0, 0, 0, 0, 0],
        [0] * rows,
    ):
        query.normal_()
        keys.normal_()
        complete.copy_(torch.tensor(frontiers, device=device, dtype=torch.int32))
        requests.copy_(torch.tensor([2, 0, 1], device=device).repeat_interleave(width))
        # Check replay refresh against the same layout; cross-layout score
        # agreement is covered separately without requiring identical top-k.
        expected = forward(width)
        graph.replay()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("width", [1024, 1056])
def test_qwen4_exp_qsa_long_query_groups_match_independent_rows(
    device: str, monkeypatch: pytest.MonkeyPatch, width: int
) -> None:
    torch.manual_seed(137)
    batch, heads, dim, page_size, columns = 2, 4, 128, 64, 9
    rows = batch * width
    query = torch.randn(rows, heads + 1, dim, device=device, dtype=torch.bfloat16)[
        :, :heads
    ]
    keys = torch.randn(
        (batch * columns + 1) * page_size,
        1,
        dim,
        device=device,
        dtype=query.dtype,
    )
    keys[:page_size].fill_(float("nan"))
    table = torch.arange(
        1, batch * columns + 1, device=device, dtype=torch.int32
    ).reshape(batch, columns)
    requests = torch.tensor([1, 0], device=device).repeat_interleave(width)
    complete = torch.arange(rows, device=device, dtype=torch.int32) % 577
    complete[width : width + 64] = 0
    scores = []
    selector = qsa_api.qsa_block_topk_select

    def record(logits, topk, **kwargs):
        assert kwargs["lengths"] is complete
        valid = (
            torch.arange(columns * page_size, device=device)[None, :]
            < complete[:, None]
        )
        scores.append(logits.masked_fill(~valid, -float("inf")))
        return selector(logits, topk, **kwargs)

    monkeypatch.setattr(qsa_api, "qsa_block_topk_select", record)
    selected = []
    for query_width in (width, None):
        selected.append(
            qwen4_exp_qsa_block_topk(
                query,
                keys,
                table,
                requests,
                complete,
                page_size=page_size,
                block_topk=64,
                queries_per_request=query_width,
                max_partial_bytes=32 * 1024 * 1024,
                path="logits",
                max_logits_bytes=256 << 20,
                solution=None,
                override=None,
                enable_pdl=False,
            )
        )
    expected = torch.stack(
        _block_topk_reference_scores(
            query, keys, table, requests, complete, page_size, columns * page_size
        )
    )
    torch.testing.assert_close(scores[0], scores[1], rtol=1e-5, atol=1e-4)
    for logits, indices in zip(scores, selected):
        torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-4)
        for row in range(rows):
            expected_ids = _expected_logits_ids(logits[row], 64, 1024)
            expected_ids += [-1] * (64 - len(expected_ids))
            assert sorted(indices[row].tolist()) == sorted(expected_ids)
    assert torch.isneginf(scores[0][width : width + 64]).all()
    assert (selected[0][width : width + 64] == -1).all()


@pytest.mark.parametrize("queries_per_request", [0, -1, 5])
def test_qwen4_exp_qsa_rejects_invalid_query_width(
    device: str, queries_per_request: int
) -> None:
    query = torch.empty((12, 4, 16), device=device, dtype=torch.bfloat16)
    keys = torch.empty((64, 1, 16), device=device, dtype=query.dtype)
    table = torch.zeros((3, 1), device=device, dtype=torch.int32)
    requests = torch.zeros(12, device=device, dtype=torch.int64)
    complete = torch.zeros(12, device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="queries_per_request"):
        qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=64,
            queries_per_request=queries_per_request,
            max_partial_bytes=32 * 1024 * 1024,
            path="logits",
            max_logits_bytes=256 << 20,
            solution=None,
            override=None,
            enable_pdl=False,
        )


def test_qwen4_exp_qsa_block_topk_logits_matches_stream(device: str) -> None:
    torch.manual_seed(41)
    rows, heads, head_dim, page_size = 3, 4, 16, 64
    block_topk = 2048
    pages_per_request = 192
    num_blocks = pages_per_request * page_size
    query = torch.randn(rows, heads, head_dim, device=device, dtype=torch.bfloat16)
    key_cache = torch.randn(
        num_blocks, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = torch.randint(
        1,
        pages_per_request,
        (rows, pages_per_request),
        device=device,
        dtype=torch.int32,
    )
    requests = torch.arange(rows, device=device, dtype=torch.long)
    complete_blocks = torch.tensor(
        [num_blocks, 9000, 300], device=device, dtype=torch.int32
    )

    kwargs = dict(
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=1,
        max_partial_bytes=32 * 1024 * 1024,
        enable_pdl=False,
    )
    stream = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        requests,
        complete_blocks,
        path="stream",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        **kwargs,
    )
    logits = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        requests,
        complete_blocks,
        path="logits",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        **kwargs,
    )

    # The two solutions break fp32 score ties in opposite directions, so
    # each output is checked against its own packed-key reference.
    scores_per_row = _block_topk_reference_scores(
        query, key_cache, page_table, requests, complete_blocks, page_size, num_blocks
    )
    n_cols_padded = 1 << (max(num_blocks, block_topk) - 1).bit_length()
    for row in range(rows):
        expected_len = min(block_topk, int(complete_blocks[row]), num_blocks)
        scores = scores_per_row[row]
        got_stream = sorted(int(v) for v in stream[row] if v >= 0)
        got_logits = sorted(int(v) for v in logits[row] if v >= 0)
        assert len(got_stream) == expected_len
        assert len(got_logits) == expected_len
        assert got_stream == sorted(qsa_stream_topk_ids(scores, expected_len))
        assert got_logits == sorted(
            _expected_logits_ids(scores, expected_len, n_cols_padded)
        )


@pytest.mark.parametrize(("cols", "topk"), [(4099, 512), (65537, 512), (65537, 2048)])
@pytest.mark.parametrize("length_dtype", [torch.int32, torch.int64])
def test_qwen4_exp_qsa_registered_selection_reads_strided_scores_and_lengths(
    device: str, cols: int, topk: int, length_dtype: torch.dtype
) -> None:
    rows = 5
    scores = torch.empty((rows, cols * 2), device=device)[:, ::2]
    lengths = torch.empty(rows * 2, device=device, dtype=length_dtype)[::2]
    lengths.copy_(torch.tensor([-1, 1, topk - 1, cols - 1, cols + 7], device=device))
    columns = torch.arange(cols, device=device)
    valid = columns[None, :] < lengths.clamp(0, cols)[:, None]
    # Repeated scores check that threshold ties retain the smaller column id.
    values = columns.remainder(257).float().expand(rows, -1)
    scores.copy_(torch.where(valid, values, float("nan")))
    selected = qsa_api.qsa_block_topk_select(
        scores,
        topk,
        lengths=lengths,
        enable_pdl=False,
        override=None,
        solution="triton",
    )
    reference = scores.masked_fill(~valid, -float("inf"))
    expected = torch.argsort(reference, dim=1, descending=True, stable=True)[:, :topk]
    expected = torch.where(torch.isfinite(reference.gather(1, expected)), expected, -1)
    torch.testing.assert_close(
        selected.sort(dim=1).values.long(), expected.sort(dim=1).values
    )


@pytest.mark.parametrize("topk", [64, 512])
def test_qwen4_exp_qsa_registered_selection_ignores_uninitialized_tails(
    device: str, topk: int
) -> None:
    rows, heads, dim, page_size, columns = 4, 4, 32, 64, 9
    query = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)
    keys = torch.randn(
        (columns + 1) * page_size, 1, dim, device=device, dtype=query.dtype
    )
    table = torch.arange(1, columns + 1, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int64)
    complete = torch.tensor([0, 1, 129, 513], device=device, dtype=torch.int32)
    scores = qsa_api.qsa_block_scores(
        query,
        keys,
        table,
        requests,
        complete,
        page_size=page_size,
        queries_per_request=rows,
        enable_pdl=False,
        override=None,
        solution="triton",
    )
    valid = torch.arange(scores.shape[1], device=device)[None, :] < complete[:, None]
    scores.masked_fill_(~valid, float("nan"))
    selected = qsa_api.qsa_block_topk_select(
        scores,
        topk,
        lengths=complete,
        enable_pdl=False,
        override=None,
        solution="triton",
    )
    reference = scores.masked_fill(~valid, -float("inf"))
    for row, count in enumerate(complete.tolist()):
        expected = torch.argsort(reference[row], descending=True, stable=True)[
            : min(topk, count)
        ]
        actual = selected[row][selected[row] >= 0]
        torch.testing.assert_close(actual.sort().values.long(), expected.sort().values)
        assert (selected[row] < 0).sum().item() == max(0, topk - count)


@pytest.mark.parametrize("columns", [1, 2, 8])
def test_qwen4_exp_qsa_compact_logits_shorter_than_topk(
    device: str, columns: int
) -> None:
    torch.manual_seed(139)
    rows, heads, dim, page_size, topk = 4, 4, 128, 64, 512
    query = torch.randn(rows, heads, dim, device=device, dtype=torch.bfloat16)
    keys = torch.randn(
        (columns + 1) * page_size, 1, dim, device=device, dtype=query.dtype
    )
    table = torch.arange(1, columns + 1, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int64)
    complete = torch.tensor(
        [0, 1, 31, columns * page_size], device=device, dtype=torch.int32
    )
    selected = qwen4_exp_qsa_block_topk(
        query,
        keys,
        table,
        requests,
        complete,
        page_size=page_size,
        block_topk=topk,
        queries_per_request=rows,
        max_partial_bytes=32 * 1024 * 1024,
        path="logits",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        enable_pdl=False,
    )
    for row, count in enumerate(complete.tolist()):
        ids = selected[row][selected[row] >= 0].sort().values
        torch.testing.assert_close(
            ids, torch.arange(count, device=device, dtype=ids.dtype)
        )
        assert int((selected[row] == -1).sum()) == topk - count


def test_qwen4_exp_qsa_block_topk_logits_long_rows_match_stream(
    device: str,
) -> None:
    # 70400 blocks exercise the Triton radix selection path. The second
    # row is shorter than top-k and verifies ragged -1 padding.
    torch.manual_seed(43)
    rows, heads, head_dim, page_size = 2, 4, 16, 64
    block_topk = 512
    pages_per_request = 1100
    num_blocks = pages_per_request * page_size
    query = torch.randn(rows, heads, head_dim, device=device, dtype=torch.bfloat16)
    key_cache = torch.randn(
        num_blocks, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = torch.randint(
        1,
        pages_per_request,
        (rows, pages_per_request),
        device=device,
        dtype=torch.int32,
    )
    requests = torch.arange(rows, device=device, dtype=torch.long)
    complete_blocks = torch.tensor([num_blocks, 300], device=device, dtype=torch.int32)

    kwargs = dict(
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=1,
        max_partial_bytes=32 * 1024 * 1024,
        enable_pdl=False,
    )
    stream = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        requests,
        complete_blocks,
        path="stream",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        **kwargs,
    )
    logits = qwen4_exp_qsa_block_topk(
        query,
        key_cache,
        page_table,
        requests,
        complete_blocks,
        path="logits",
        max_logits_bytes=256 << 20,
        solution=None,
        override=None,
        **kwargs,
    )

    scores_per_row = _block_topk_reference_scores(
        query, key_cache, page_table, requests, complete_blocks, page_size, num_blocks
    )
    for row in range(rows):
        expected_len = min(block_topk, int(complete_blocks[row]), num_blocks)
        scores = scores_per_row[row]
        got_stream = sorted(int(v) for v in stream[row] if v >= 0)
        got_logits = sorted(int(v) for v in logits[row] if v >= 0)
        assert len(got_stream) == expected_len
        assert len(got_logits) == expected_len
        # The streaming and Triton selectors may break equal-score ties
        # differently, so compare the selected score multisets.
        got_scores = sorted((float(scores[int(i)]) for i in got_stream), reverse=True)
        ref_scores = sorted(
            (float(v) for v in torch.topk(scores, expected_len).values.tolist()),
            reverse=True,
        )
        assert got_scores == ref_scores
        got_logits_scores = sorted(
            (float(scores[int(i)]) for i in got_logits), reverse=True
        )
        assert got_logits_scores == ref_scores


def test_qwen4_exp_qsa_selected_slots_matches_torch(device: str) -> None:
    ratio, block_topk = 4, 8
    token_topk = block_topk * ratio
    selected_blocks = torch.tensor(
        [[0, 5, 2, 9, 1, 3, 4, 6], [2, 0, 0, 0, 0, 0, 0, 0]],
        device=device,
        dtype=torch.int64,
    )
    selected_blocks[0, 5:] = -1
    complete_blocks = torch.tensor([6, 3], device=device, dtype=torch.int32)
    logical = torch.tensor([25, 10], device=device, dtype=torch.long)
    requests = torch.tensor([0, 1], device=device, dtype=torch.long)
    page_size = 8
    page_table = torch.tensor(
        [[2, 4, 0, 7], [9, 1, 6, 3]], device=device, dtype=torch.int32
    )

    inputs = (selected_blocks, complete_blocks, logical, requests, page_table)
    actual = qwen4_exp_qsa_selected_slots(
        *inputs, page_size, ratio, token_topk, enable_pdl=False
    )

    expected = _reference_selected_slots(*inputs, page_size, ratio, token_topk)
    torch.testing.assert_close(actual, expected)


def _selected_slot_inputs(
    device: str,
    *,
    rows: int,
    requests: int,
    block_topk: int,
    ratio: int,
    page_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    # Block ids and request indices are int32, as the indexer passes them.
    owners = torch.arange(requests, device=device, dtype=torch.int32).repeat_interleave(
        triton.cdiv(rows, requests)
    )[:rows]
    # Positions start below one compression group so early rows lack whole blocks.
    logical = torch.randint(0, 4096, (rows,), device=device, generator=generator)
    logical[:4] = torch.arange(rows, device=device)[:4]
    complete = ((logical + 1) // ratio).to(torch.int32)
    # Stale complete counts run past the row's position; padded MTP rows are negative.
    complete[4::11] += 3
    logical[5::13] = -1 - torch.arange(len(range(5, rows, 13)), device=device) % 3
    complete[5::26] = 0
    # Rows of a wider tensor: a row stride past the block count, unit column stride.
    blocks = torch.randint(
        -2,
        1100,
        (rows, block_topk + 7),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )[:, :block_topk]
    pages = triton.cdiv(4096, page_size) + 1
    table = torch.randint(
        1,
        1 << 20,
        (requests, pages + 3),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    # Zero entries are page-table holes, whose slots read as -1; page 0 stays mapped.
    table[:, 3::7] = 0
    return blocks, complete, logical, owners, table[:, :pages]


def _reference_selected_slots(
    blocks: torch.Tensor,
    complete: torch.Tensor,
    logical: torch.Tensor,
    owners: torch.Tensor,
    table: torch.Tensor,
    page_size: int,
    ratio: int,
    token_topk: int,
) -> torch.Tensor:
    rows = blocks.shape[0]
    blocks = blocks.long()
    complete = complete.long()[:, None]
    logical = logical.long()[:, None]
    columns = torch.arange(token_topk, device=blocks.device)
    block_ids = blocks[:, columns // ratio]
    tokens = torch.where(
        (block_ids >= 0) & (block_ids < complete),
        block_ids * ratio + columns % ratio,
        -1,
    )
    suffix = complete * ratio + torch.arange(ratio - 1, device=blocks.device)
    selected = torch.cat((tokens, torch.where(suffix <= logical, suffix, -1)), dim=1)
    valid = (selected >= 0) & (selected <= logical)
    safe = selected.clamp_min(0)
    page_columns = (safe // page_size).clamp(max=table.shape[1] - 1)
    pages = table.long()[owners.long()[:, None].expand_as(safe), page_columns]
    slots = pages * page_size + safe % page_size
    return torch.where(valid & (pages > 0), slots, -1).to(torch.int32)


def _first_row_program_rows(token_topk: int, ratio: int, device: str) -> int | None:
    """Fewest rows that expand with row programs, or None when the tile never does."""
    dev = torch.device(device)
    low, high = 1, 1 << 22
    if not qsa_ops._selected_slot_rows_win(high, token_topk, ratio, dev):
        return None
    while low < high:
        middle = (low + high) // 2
        if qsa_ops._selected_slot_rows_win(middle, token_topk, ratio, dev):
            high = middle
        else:
            low = middle + 1
    return low


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize(
    ("requests", "block_topk", "ratio", "token_topk", "page_size"),
    [
        (2, 512, 4, 2048, 64),
        (3, 512, 4, 2048, 1),
        (1, 8, 4, 32, 8),
        (2, 8, 3, 23, 5),
        (4, 64, 4, 254, 16),
        (2, 2048, 4, 8192, 64),
        (2, 512, 1, 512, 64),
        (2, 512, 8, 4096, 64),
        (2, 2048, 8, 16384, 64),
    ],
)
def test_qwen4_exp_qsa_selected_slots_match_torch_in_both_layouts(
    requests: int,
    block_topk: int,
    ratio: int,
    token_topk: int,
    page_size: int,
    enable_pdl: bool,
    device: str,
) -> None:
    """Below the switch and at it, column and row programs write the reference slots."""
    first = _first_row_program_rows(token_topk, ratio, device)
    for rows in (5, 600 if first is None else first):
        inputs = _selected_slot_inputs(
            device,
            rows=rows,
            requests=requests,
            block_topk=block_topk,
            ratio=ratio,
            page_size=page_size,
            seed=rows + ratio + page_size + 1000 * enable_pdl,
        )
        expected = _reference_selected_slots(*inputs, page_size, ratio, token_topk)
        actual = qwen4_exp_qsa_selected_slots(
            *inputs, page_size, ratio, token_topk, enable_pdl=enable_pdl
        )
        assert torch.equal(actual, expected), rows
        assert (expected >= 0).any() and (expected == -1).any()


def test_qwen4_exp_qsa_selected_slots_of_no_rows(device: str) -> None:
    inputs = _selected_slot_inputs(
        device, rows=0, requests=1, block_topk=512, ratio=4, page_size=64, seed=1
    )
    actual = qwen4_exp_qsa_selected_slots(*inputs, 64, 4, 2048, enable_pdl=False)
    assert actual.shape == (0, 2051) and actual.dtype == torch.int32


@pytest.mark.parametrize(
    ("ratio", "token_topk", "row_programs"),
    [(4, 2048, True), (1, 512, True), (2, 4096, False), (4, 8192, False)],
)
def test_qwen4_exp_qsa_selected_slots_take_row_programs_after_column_waves(
    ratio: int, token_topk: int, row_programs: bool, device: str
) -> None:
    """Row programs take over at four resident waves of column programs, for
    row tiles up to the measured 2048 entries; wider tiles keep columns."""
    props = torch.cuda.get_device_properties(device)
    threads = qsa_ops._SELECTED_SLOT_COLUMN_WARPS * props.warp_size
    resident = props.max_threads_per_multi_processor // threads
    waves = qsa_ops._SELECTED_SLOT_ROW_PROGRAM_MIN_COLUMN_WAVES
    floor = waves * resident * props.multi_processor_count
    first = triton.cdiv(floor, triton.cdiv(token_topk + ratio - 1, 256))
    expected = first if row_programs else None
    assert _first_row_program_rows(token_topk, ratio, device) == expected


def test_qwen4_exp_qsa_selected_slots_warmup_covers_both_layouts(device: str) -> None:
    def run(rows: int) -> None:
        inputs = _selected_slot_inputs(
            device,
            rows=rows,
            requests=3,
            block_topk=512,
            ratio=4,
            page_size=64,
            seed=rows,
        )
        qwen4_exp_qsa_selected_slots(*inputs, 64, 4, 2048, enable_pdl=False)

    def warm() -> None:
        with kernel_warmup(enabled=True):
            run(4)

    # Decode verify and draft sizes, then prefill chunks, on both sides of the switch.
    assert_warmup_covers(
        (
            qsa_ops._qwen4_exp_qsa_selected_slot_rows_kernel,
            qsa_ops._qwen4_exp_qsa_selected_slots_kernel,
        ),
        warm,
        run,
        (1, 32, 128, 384, 1000, 4097),
    )


def test_qwen4_exp_qsa_block_topk_reads_strided_inputs(device: str) -> None:
    torch.manual_seed(53)
    rows, heads, head_dim, page_size = 3, 4, 16, 64
    block_topk = 64
    pages_per_request = 6
    num_blocks = pages_per_request * page_size
    wide = torch.randn(rows, 2 * heads, head_dim, device=device, dtype=torch.bfloat16)
    query = wide[:, :heads]
    key_cache = torch.randn(
        4 * num_blocks, 1, head_dim, device=device, dtype=torch.bfloat16
    )
    page_table = torch.randint(
        1, 4 * pages_per_request, (rows, pages_per_request + 2), device=device
    )[:, :pages_per_request]
    requests = torch.arange(rows, device=device)
    complete_blocks = torch.tensor([num_blocks, 40, 200], device=device)

    for algorithm in ("stream", "logits"):
        strided = qwen4_exp_qsa_block_topk(
            query,
            key_cache,
            page_table,
            requests,
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=1,
            max_partial_bytes=32 * 1024 * 1024,
            path=algorithm,
            max_logits_bytes=256 << 20,
            solution=None,
            override=None,
            enable_pdl=False,
        )
        packed = qwen4_exp_qsa_block_topk(
            query.contiguous(),
            key_cache,
            page_table.contiguous(),
            requests.to(torch.int32),
            complete_blocks,
            page_size=page_size,
            block_topk=block_topk,
            queries_per_request=1,
            max_partial_bytes=32 * 1024 * 1024,
            path=algorithm,
            max_logits_bytes=256 << 20,
            solution=None,
            override=None,
            enable_pdl=False,
        )
        torch.testing.assert_close(strided, packed)


def test_qwen4_exp_qsa_compress_and_store_reads_strided_token_k(device: str) -> None:
    torch.manual_seed(59)
    ratio, head_dim, rotary_dim, recent_page_size = 4, 16, 8, 64
    compressed_token_page_size, rows_per_page = 256, 64
    rows = 6
    logical = torch.arange(rows, device=device) * ratio + (ratio - 1)
    requests = torch.zeros(rows, device=device, dtype=torch.long)
    # Keys sliced out of a wider QK projection view: row stride 3 * head_dim.
    qk = torch.randn(rows, 3 * head_dim, device=device, dtype=torch.bfloat16)
    token_k = qk[:, -head_dim:].reshape(rows, 1, head_dim)
    assert not token_k.is_contiguous()
    raw = torch.randn(4, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
    position_values = torch.randint(0, 48, (rows, 3), device=device, dtype=torch.int64)
    position_cache = torch.randint(0, 48, (4, 3), device=device, dtype=torch.int64)
    recent_locs = torch.arange(128, 128 + rows, device=device, dtype=torch.int32)
    qsa_locs = (torch.arange(rows, device=device, dtype=torch.int32) + 1) * ratio
    norm_weight = torch.rand(head_dim, device=device) + 0.5
    cos_sin_cache = torch.randn(64, rotary_dim, device=device)

    def run(keys: torch.Tensor, pdl: bool) -> torch.Tensor:
        compressed = torch.zeros(
            4, rows_per_page, 1, head_dim, device=device, dtype=torch.bfloat16
        )
        qwen4_exp_qsa_compress_and_store(
            keys,
            logical,
            requests,
            recent_locs,
            raw,
            position_values,
            position_cache,
            norm_weight,
            1e-6,
            cos_sin_cache,
            qsa_locs,
            compressed,
            recent_page_size,
            ratio,
            compressed_token_page_size,
            enable_pdl=pdl,
            stage_verify_buffers=None,
            stage_draft=False,
        )
        return compressed

    expected = run(token_k.contiguous(), False)
    assert expected.view(-1, head_dim).abs().sum() > 0
    torch.testing.assert_close(run(token_k, False), expected)
    # The PDL-chained launch must drain to the same compressed cache.
    torch.testing.assert_close(run(token_k, True), expected)


def test_qwen4_exp_qsa_recent_write_reads_strided_token_k(device: str) -> None:
    torch.manual_seed(61)
    ratio, head_dim, recent_page_size = 4, 8, 64
    rows = 8
    logical = torch.arange(rows, device=device)
    requests = torch.zeros(rows, device=device, dtype=torch.long)
    qk = torch.randn(rows, 2 * head_dim, device=device, dtype=torch.bfloat16)
    token_k = qk[:, -head_dim:].reshape(rows, 1, head_dim)
    assert not token_k.is_contiguous()
    position_values = torch.randint(0, 64, (rows, 3), device=device, dtype=torch.int32)
    recent_locs = torch.arange(64, 64 + rows, device=device, dtype=torch.int32)

    def run(keys: torch.Tensor, pdl: bool):
        raw = torch.zeros(3, ratio, 1, head_dim, device=device, dtype=torch.bfloat16)
        position_cache = torch.zeros(3, 3, device=device, dtype=torch.int64)
        qwen4_exp_qsa_recent_write(
            keys,
            logical,
            requests,
            recent_locs,
            position_values,
            raw,
            position_cache,
            recent_page_size,
            ratio,
            enable_pdl=pdl,
        )
        return raw, position_cache

    expected_raw, expected_positions = run(token_k.contiguous(), False)
    assert expected_raw.abs().sum() > 0
    raw, positions = run(token_k, False)
    torch.testing.assert_close(raw, expected_raw)
    torch.testing.assert_close(positions, expected_positions)
    raw, positions = run(token_k, True)
    torch.testing.assert_close(raw, expected_raw)
    torch.testing.assert_close(positions, expected_positions)


@pytest.mark.parametrize("ratio, width", [(1, 4), (4, 3), (4, 4), (4, 5), (4, 9)])
@pytest.mark.parametrize("null_pages", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_qwen4_exp_qsa_commit_verify_layers_matches_torch(
    device: str, ratio: int, width: int, null_pages: bool, dtype: torch.dtype
) -> None:
    head_dim, recent_page_size, num_layers = 8, 64, 3
    counts = [-1, 0, 1, width - 1, width, width + 1]
    bs = len(counts)
    rows = bs * width
    logical = torch.arange(40, 40 + rows, device=device, dtype=torch.int64)
    requests = torch.arange(bs, device=device).repeat_interleave(width)
    recent_locs = ((requests + 1) * recent_page_size + logical % recent_page_size).int()
    if null_pages:
        recent_locs.zero_()
    positions = torch.randint(1, 64, (rows, 3), device=device, dtype=torch.int64)
    # A spare request per layer exercises the layer stride above the live batch.
    staged = torch.randn(
        num_layers, bs + 1, width, 1, head_dim, device=device, dtype=dtype
    )
    raws = [
        torch.full(
            (bs + 1, ratio, 1, head_dim), -3.0, device=device, dtype=torch.bfloat16
        )
        for _ in range(num_layers)
    ]
    caches = [
        torch.full((bs + 1, 3), -3, device=device, dtype=torch.int64)
        for _ in range(num_layers)
    ]
    expected_raws = [raw.cpu() for raw in raws]
    expected_positions = [cache.cpu() for cache in caches]
    keys_cpu, positions_cpu = staged.cpu(), positions.cpu()
    if not null_pages:
        # Sequential accepted writes provide an independent ring-buffer reference.
        for layer in range(num_layers):
            for request, count in enumerate(counts):
                for step in range(max(0, min(count, width))):
                    row = request * width + step
                    slot = (40 + row) % ratio
                    expected_raws[layer][request + 1, slot] = keys_cpu[
                        layer, request, step
                    ]
                    if slot == 0:
                        expected_positions[layer][request + 1] = positions_cpu[row]

    qwen4_exp_qsa_commit_verify_layers(
        torch.tensor(
            [raw.data_ptr() for raw in raws], device=device, dtype=torch.uint64
        ),
        torch.tensor(
            [cache.data_ptr() for cache in caches], device=device, dtype=torch.uint64
        ),
        staged,
        logical,
        recent_locs,
        positions,
        torch.tensor(counts, device=device, dtype=torch.int64),
        raws[0],
        caches[0],
        recent_page_size,
        ratio,
        verify_width=width,
    )
    for layer in range(num_layers):
        torch.testing.assert_close(
            raws[layer].cpu(), expected_raws[layer], atol=0, rtol=0
        )
        torch.testing.assert_close(
            caches[layer].cpu(), expected_positions[layer], atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "argument, replace, error",
    [
        ("position_addresses", lambda t: t[:1], "one address per layer"),
        ("raw_addresses", lambda t: t.long(), "torch.uint64"),
        ("staged_k", lambda t: t[:1], "one layer block per address"),
        ("verify_width", lambda width: width - 1, "positive multiple of verify_width"),
        ("accepted_lengths", lambda t: t[:1], "one accepted length per request"),
        ("staged_k", lambda t: t[..., ::2], "must be contiguous"),
        ("raw_cache", lambda t: t.float(), "must be bfloat16"),
        ("position_cache", lambda t: t.int(), "must be int64"),
        ("staged_k", lambda t: t[:, :1].contiguous(), "bucket covers fewer rows"),
    ],
)
def test_qwen4_exp_qsa_commit_verify_layers_rejects_bad_args(
    device: str, argument: str, replace, error: str
) -> None:
    ratio, head_dim, recent_page_size = 4, 8, 64
    num_layers, bs, width = 2, 2, 4
    rows = bs * width
    args = dict(
        raw_addresses=torch.zeros(num_layers, device=device, dtype=torch.uint64),
        position_addresses=torch.zeros(num_layers, device=device, dtype=torch.uint64),
        staged_k=torch.zeros(
            num_layers, bs, width, 1, head_dim, device=device, dtype=torch.bfloat16
        ),
        logical_positions=torch.arange(rows, device=device, dtype=torch.int64),
        recent_locs=torch.arange(1, rows + 1, device=device, dtype=torch.int32),
        position_values=torch.zeros(rows, 3, device=device, dtype=torch.int64),
        accepted_lengths=torch.tensor([2, 3], device=device, dtype=torch.int64),
        raw_cache=torch.zeros(
            bs + 1, ratio, 1, head_dim, device=device, dtype=torch.bfloat16
        ),
        position_cache=torch.zeros(bs + 1, 3, device=device, dtype=torch.int64),
        recent_page_size=recent_page_size,
        compress_ratio=ratio,
        verify_width=width,
    )
    args[argument] = replace(args[argument])
    with pytest.raises(ValueError, match=error):
        qwen4_exp_qsa_commit_verify_layers(**args)


@pytest.mark.parametrize("budget", [0, 1 << 20])
@pytest.mark.parametrize("topk", [64, 512, 2048])
@pytest.mark.parametrize("queries_per_request", [None, 4])
def test_portable_stream_allocates_only_output_and_refreshes_graph(
    device, monkeypatch, budget, topk, queries_per_request
):
    torch.manual_seed(311)
    rows, blocks = 4, 4096
    query = torch.randn(rows, 5, 32, device=device, dtype=torch.bfloat16)[:, :4]
    keys = torch.randn(blocks, 1, 32, device=device, dtype=query.dtype)
    table = torch.arange(blocks // 64, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    complete = torch.tensor([0, 50, 513, blocks], device=device, dtype=torch.int32)

    def invoke():
        return qwen4_exp_qsa_block_topk(
            query,
            keys,
            table,
            requests,
            complete,
            page_size=64,
            block_topk=topk,
            queries_per_request=queries_per_request,
            max_partial_bytes=budget,
            max_logits_bytes=256 << 20,
            path="stream",
            enable_pdl=False,
            solution="triton",
            override=None,
        )

    invoke()
    allocations = []
    empty = torch.empty

    def record_empty(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        allocations.append(tensor.numel() * tensor.element_size())
        return tensor

    monkeypatch.setattr(torch, "empty", record_empty)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = invoke()
    assert allocations == [actual.numel() * actual.element_size()]
    for frontiers in ([0, 50, 513, blocks], [blocks, 513, 50, 0]):
        complete.copy_(torch.tensor(frontiers, device=device, dtype=torch.int32))
        query.normal_()
        keys.normal_()
        graph.replay()
        scores = _block_topk_reference_scores(
            query, keys, table, requests, complete, 64, blocks
        )
        for row, count in enumerate(frontiers):
            expected = qsa_stream_topk_ids(scores[row], min(count, topk))
            assert sorted(actual[row][actual[row] >= 0].tolist()) == sorted(expected)


@pytest.mark.parametrize("queries_per_request", [None, 4])
def test_portable_stream_reuses_compile_across_rows_capacities_and_strides(
    device, queries_per_request
):
    torch.manual_seed(317)
    query_storage = torch.randn(12, 5, 128, device=device, dtype=torch.bfloat16)
    keys = torch.randn(1024, 1, 128, device=device, dtype=query_storage.dtype)
    table_storage = torch.arange(16, device=device, dtype=torch.int32).repeat(12, 1)
    requests = torch.zeros(12, device=device, dtype=torch.int32)
    complete = torch.full_like(requests, 512)

    def invoke(rows, pages, feature_stride, width):
        return qwen4_exp_qsa_block_topk(
            (
                query_storage[:rows, :4, :64]
                if feature_stride == 1
                else query_storage[:rows, :4, :128:2]
            ),
            keys[:, :, :64] if feature_stride == 1 else keys[:, :, ::2],
            table_storage[:rows, :pages],
            requests[:rows],
            complete[:rows],
            page_size=64,
            block_topk=64,
            queries_per_request=width,
            max_partial_bytes=0,
            max_logits_bytes=256 << 20,
            path="stream",
            enable_pdl=False,
            solution="triton",
            override=None,
        )

    # Triton distinguishes unit and non-unit runtime strides; warm each class.
    first_rows = 3 if queries_per_request is None else 4
    invoke(first_rows, 8, 1, queries_per_request)
    invoke(first_rows, 8, 2, queries_per_request)
    with assert_no_triton_compile(_qwen4_exp_qsa_stream_block_topk_kernel):
        shapes = (
            ((7, 11), (9, 13), (12, 16))
            if queries_per_request is None
            else ((8, 11), (12, 13), (12, 16))
        )
        for rows, pages in shapes:
            for feature_stride in (1, 2):
                width = None if queries_per_request is None else rows
                selected = invoke(rows, pages, feature_stride, width)
                assert bool(((selected >= 0) & (selected < 512)).all())


@pytest.mark.parametrize("queries_per_request", [None, 3, 6, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_portable_stream_request_groups_and_frontiers(
    device, queries_per_request, dtype
):
    torch.manual_seed(331)
    width = queries_per_request or 8
    rows, blocks, topk = 3 * width, 4096, 512
    query = torch.randn(rows, 5, 128, device=device, dtype=dtype)[:, :4]
    keys = torch.randn(3 * blocks, 1, 128, device=device, dtype=dtype)
    # Persistent row strides and permuted physical pages exercise address
    # calculation independently of each group's request id.
    table_storage = torch.full((3, 81), -1, device=device, dtype=torch.int32)
    table = table_storage[:, : blocks // 64]
    table.copy_(torch.randperm(3 * blocks // 64, device=device).reshape_as(table))
    requests = torch.tensor([2, 0, 1], device=device, dtype=torch.int32)
    requests = requests.repeat_interleave(width)
    if queries_per_request is None:
        requests = requests[torch.randperm(rows, device=device)]
    complete = torch.tensor(
        [0, 64, 512, 575, 2049, blocks], device=device, dtype=torch.int32
    ).repeat((rows + 5) // 6)[:rows]
    actual = qwen4_exp_qsa_block_topk(
        query,
        keys,
        table,
        requests,
        complete,
        page_size=64,
        block_topk=topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=0,
        max_logits_bytes=0,
        path="stream",
        enable_pdl=False,
        solution="triton",
        override=None,
    )
    scores = _block_topk_reference_scores(
        query, keys, table, requests, complete, 64, blocks
    )
    for row in range(rows):
        ids = actual[row]
        count = min(int(complete[row]), topk)
        assert int((ids >= 0).sum()) == count
        assert torch.unique(ids[ids >= 0]).numel() == count
        selected_scores = scores[row][ids.clamp_min(0).long()].masked_fill(
            ids < 0, -float("inf")
        )
        torch.testing.assert_close(
            selected_scores.sort(descending=True).values,
            scores[row].topk(topk).values,
            rtol=1e-5,
            atol=1e-4,
        )


def test_portable_stream_preserves_ties_and_ids_above_65535(device):
    rows, blocks, topk = 8, 65664, 512
    query = torch.zeros(rows, 4, 32, device=device, dtype=torch.bfloat16)
    keys = torch.zeros(blocks, 1, 32, device=device, dtype=query.dtype)
    table = torch.arange(blocks // 64, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    frontiers = [0, 512, 513, 65535, 65536, 65537, blocks - 1, blocks]
    complete = torch.tensor(frontiers, device=device, dtype=torch.int32)
    actual = qwen4_exp_qsa_block_topk(
        query,
        keys,
        table,
        requests,
        complete,
        page_size=64,
        block_topk=topk,
        queries_per_request=8,
        max_partial_bytes=0,
        max_logits_bytes=0,
        path="stream",
        enable_pdl=False,
        solution="triton",
        override=None,
    )
    for row, frontier in enumerate(frontiers):
        count = min(frontier, topk)
        assert int((actual[row] >= 0).sum()) == count
        expected = torch.arange(frontier - count, frontier, device=device)
        torch.testing.assert_close(
            actual[row][actual[row] >= 0].long().sort().values, expected
        )


def test_portable_stream_keeps_fp32_boundary_precision(device):
    rows, blocks, topk = 4, 4096, 512
    query = torch.zeros(rows, 5, 32, device=device)[:, :4]
    query[:, 0, 0] = 1
    keys = torch.zeros(blocks, 1, 32, device=device)
    # These distinct scores share FP16/TF32 bins around the selection boundary.
    keys[:, 0, 0] = 1 + torch.arange(blocks, device=device) * 2**-22
    table = torch.arange(blocks // 64, device=device, dtype=torch.int32)[None]
    requests = torch.zeros(rows, device=device, dtype=torch.int32)
    frontiers = [600, 1024, 3073, blocks]
    complete = torch.tensor(frontiers, device=device, dtype=torch.int32)
    actual = qwen4_exp_qsa_block_topk(
        query,
        keys,
        table,
        requests,
        complete,
        page_size=64,
        block_topk=topk,
        queries_per_request=4,
        max_partial_bytes=0,
        max_logits_bytes=0,
        path="stream",
        enable_pdl=False,
        solution="triton",
        override=None,
    )
    for row, frontier in enumerate(frontiers):
        expected = torch.arange(frontier - topk, frontier, device=device)
        torch.testing.assert_close(actual[row].long().sort().values, expected)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("reset_tags", [False, True])
def test_qsa_metadata_warmup_covers_page_table_strides(
    device: str, uniform: bool, reset_tags: bool
) -> None:
    kernel = qsa_ops._qwen4_exp_qsa_prepare_metadata_kernel
    # Earlier tests must not supply the specialization this warmup missed.
    torch.cuda.synchronize()
    kernel.device_caches.clear()
    seq_lens = torch.tensor([8, 20], dtype=torch.int32, device=device)
    lengths = 4 if uniform else torch.full_like(seq_lens, 4)
    recent_table = torch.tensor([[3], [7]], dtype=torch.int32, device=device)
    tags = torch.empty((2, 4), dtype=torch.int64, device=device) if reset_tags else None
    owners = torch.arange(2, dtype=torch.int32, device=device).repeat_interleave(4)
    positions = seq_lens[owners].long() - 4 + torch.arange(4, device=device).repeat(2)

    def table(width):
        return torch.arange(1, 1 + 2 * width, dtype=torch.int32, device=device).reshape(
            2, width
        )

    def run(qsa_table):
        actual = qwen4_exp_qsa_prepare_metadata(
            seq_lens,
            lengths,
            8,
            qsa_table,
            64,
            recent_table,
            64,
            4,
            enable_pdl=False,
            draft_logical_positions=tags,
        )
        expected = (
            positions,
            owners,
            qsa_table[owners, 0].long() * 64 + positions,
            recent_table[owners, 0].long() * 64 + positions,
            ((positions + 1) // 4).int(),
        )
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference)
        if reset_tags:
            torch.testing.assert_close(
                tags, torch.full_like(tags, torch.iinfo(torch.int64).min)
            )

    with kernel_warmup(enabled=True):
        run(table(16))
    with assert_no_triton_compile(kernel):
        for width in (17, 1, 2, 16, 31, 32, 33):
            run(table(width))
        # Shortened views can also retain a persistent allocation's stride.
        storage = table(32)
        for width in (1, 17, 32):
            run(storage[:, :width])


@pytest.mark.parametrize("masked", [False, True])
def test_qsa_recent_write_warmup_covers_request_limits(
    device: str, masked: bool
) -> None:
    kernel = qsa_ops._qwen4_exp_qsa_recent_write_kernel
    torch.cuda.synchronize()
    kernel.device_caches.clear()
    batch, width, ratio, dim = 18, 6, 4, 8
    rows = batch * width
    logical = torch.arange(width, device=device).repeat(batch)
    requests = torch.arange(batch, device=device).repeat_interleave(width)
    locs = ((requests + 1) * 64 + logical).int()
    token_k = torch.randn(rows, 1, dim, dtype=torch.bfloat16, device=device)
    positions = torch.stack((logical, logical + 1000, logical + 2000), dim=1)
    write_mask = torch.arange(rows, device=device) % 5 != 0 if masked else None

    def run(limit):
        raw = torch.full(
            (batch + 1, ratio, 1, dim), 12, dtype=token_k.dtype, device=device
        )
        position_cache = torch.full(
            (batch + 1, 3), -7, dtype=torch.int64, device=device
        )
        expected_raw, expected_positions = _ref_recent_write(
            token_k,
            logical,
            requests,
            locs,
            positions,
            raw.clone(),
            position_cache.clone(),
            64,
            ratio,
            write_mask=write_mask,
            request_limit=limit,
        )
        qwen4_exp_qsa_recent_write(
            token_k,
            logical,
            requests,
            locs,
            positions,
            raw,
            position_cache,
            64,
            ratio,
            write_mask=write_mask,
            request_limit=limit,
            enable_pdl=False,
        )
        torch.testing.assert_close(raw, expected_raw)
        torch.testing.assert_close(position_cache, expected_positions)

    # Startup prefill reaches the unlimited writer. Pure target verification
    # returns before this operator when request_limit == 0.
    with kernel_warmup(enabled=True):
        run(None)
    with assert_no_triton_compile(kernel):
        for limit in (1, 17, 16, 0, 2, 31, 32, 33, None):
            run(limit)
