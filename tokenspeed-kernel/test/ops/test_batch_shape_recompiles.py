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

"""Kernels launched with batch-shaped arguments must not recompile per shape.

Each test warms a kernel on shapes covering the integer specialization classes
Triton still keys on for runtime scalars (divisible by 16 or not), then sweeps
the dimension that follows the batch -- a token or row count, a table or
score width, a split count -- inside ``assert_no_triton_compile``, and checks
the results against a reference or against an equivalent narrower launch.
"""

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.attention.dsa import (
    torch_dsa_compact_index_pages,
)
from utils import (
    assert_fp8_same_or_adjacent_at_midpoint,
    assert_no_triton_compile,
    int_specialization_class,
    warm_specialization_classes,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

DEVICE = "cuda"


def test_projection_a2a_pack_batch_shape():
    from tokenspeed_kernel.ops.communication import triton as communication

    peers, channels = 4, 16384
    shard = channels // peers

    def run(local_rows, physical_rows, row_padding, column_stride):
        inputs = torch.empty_strided(
            (local_rows, channels),
            (channels * column_stride + row_padding, column_stride),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        inputs.copy_(torch.randn_like(inputs))
        # Poison reused scratch so unwritten owner padding also fails numerics.
        workspace = torch.full(
            (peers, physical_rows, shard),
            float("nan"),
            dtype=inputs.dtype,
            device=DEVICE,
        )
        packed = communication.triton_pack_channel_shards_for_a2a(inputs, workspace)
        expected = torch.zeros_like(workspace)
        expected[:, :local_rows].copy_(
            inputs.reshape(local_rows, peers, shard).transpose(0, 1)
        )
        torch.testing.assert_close(packed.view_as(expected), expected, rtol=0, atol=0)

    # Warm the scalar alignment classes, not every token count or stride.
    run(16, 16, 0, 1)
    run(17, 32, 1, 2)
    run(17, 33, 3, 3)
    with assert_no_triton_compile(communication._pack_channel_shards_for_a2a_kernel):
        for case in (
            (32, 32, 0, 1),
            (64, 64, 0, 1),
            (128, 128, 0, 1),
            (97, 128, 3, 2),
            (129, 257, 5, 3),
            (513, 529, 7, 5),
            (0, 64, 0, 1),
        ):
            run(*case)


def test_packed_qkv_complex_rotary_token_count():
    from tokenspeed_kernel.ops.attention.mha._triton import qkv_rotary

    heads, dim = 2, 64

    def run(tokens):
        qkv = torch.randn(tokens, 3 * heads * dim, device=DEVICE, dtype=torch.bfloat16)
        angles = torch.randn(tokens, dim // 2, device=DEVICE)
        freqs = torch.polar(torch.ones_like(angles), angles)
        q, k, v = qkv_rotary.packed_qkv_complex_rotary(
            qkv, heads * dim, heads * dim, heads, dim, freqs, copy_v=True
        )
        pairs = qkv.float().view(tokens, 3, heads, dim // 2, 2)
        rotated = torch.view_as_real(
            torch.view_as_complex(pairs[:, :2].contiguous()) * freqs[:, None, None]
        ).flatten(-2)
        torch.testing.assert_close(q.float(), rotated[:, 0], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k.float(), rotated[:, 1], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(v, qkv.view(tokens, 3, heads, dim)[:, 2])

    # One warm call covers every token count, including 1 and both
    # divisibility-by-16 classes.
    run(32)
    with assert_no_triton_compile(qkv_rotary._packed_qkv_complex_rotary_kernel):
        for tokens in (1, 8, 33, 48, 97, 130, 1483):
            run(tokens)


def test_packed_qkv_neox_rotary_token_count():
    from tokenspeed_kernel.ops.attention.mha._triton import qkv_rotary

    heads, dim = 2, 64

    def run(tokens):
        qkv = torch.randn(tokens, 3 * heads * dim, device=DEVICE, dtype=torch.bfloat16)
        angles = torch.randn(tokens, dim // 2, device=DEVICE).repeat(1, 2)
        cos, sin = angles.cos(), angles.sin()
        q, k, _ = qkv_rotary.packed_qkv_neox_rotary(
            qkv, heads * dim, heads * dim, heads, dim, cos, sin
        )
        x = qkv.float().view(tokens, 3, heads, dim)[:, :2]
        half = x.chunk(2, dim=-1)
        rotated = torch.cat((-half[1], half[0]), dim=-1)
        expected = x * cos[:, None, None] + rotated * sin[:, None, None]
        torch.testing.assert_close(q.float(), expected[:, 0], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k.float(), expected[:, 1], rtol=1e-2, atol=1e-2)

    run(32)
    run(33)
    with assert_no_triton_compile(qkv_rotary._packed_qkv_neox_rotary_kernel):
        for tokens in (48, 97, 130, 1483):
            run(tokens)


def test_hadamard_row_count():
    from tokenspeed_kernel.ops.transform import triton as transform

    hadamard = torch.ones(1, 1, device=DEVICE)
    for _ in range(7):
        hadamard = torch.cat(
            (torch.cat((hadamard, hadamard), 1), torch.cat((hadamard, -hadamard), 1))
        )

    def run(rows):
        x = torch.randn(rows, 128, device=DEVICE)
        out = transform.triton_hadamard_transform_128(x, scale=0.125)
        torch.testing.assert_close(out, x @ hadamard * 0.125, rtol=1e-5, atol=1e-4)

    run(32)
    run(33)
    with assert_no_triton_compile(transform._hadamard_128_kernel):
        for rows in (48, 97, 130, 1483):
            run(rows)


def test_accumulate_counts_token_count():
    from tokenspeed_kernel.ops.sampling.triton import penalties

    vocab = 1000

    def run(tokens):
        counts = torch.zeros(4, vocab, dtype=torch.int32, device=DEVICE)
        pool_idx = torch.randint(0, 4, (tokens,), dtype=torch.int32, device=DEVICE)
        ids = torch.randint(-3, vocab + 3, (tokens,), dtype=torch.int64, device=DEVICE)
        weights = torch.randint(-2, 3, (tokens,), dtype=torch.int32, device=DEVICE)
        penalties.accumulate_counts_inplace(counts, pool_idx, ids, weights)
        valid = (ids >= 0) & (ids < vocab)
        expected = torch.zeros_like(counts).index_put_(
            (pool_idx[valid].long(), ids[valid]), weights[valid], accumulate=True
        )
        torch.testing.assert_close(counts, expected, rtol=0, atol=0)

    run(32)
    run(33)
    with assert_no_triton_compile(penalties._accumulate_counts_inplace_kernel):
        for tokens in (48, 97, 130, 1483):
            run(tokens)


def test_l2norm_row_count():
    from tokenspeed_kernel.ops.attention.gdn._triton import l2norm

    def run(tokens):
        x = torch.randn(tokens, 4, 128, device=DEVICE, dtype=torch.bfloat16)
        out = l2norm.l2norm_fwd(x, 1e-6)
        expected = x.float() * torch.rsqrt(x.float().square().sum(-1, True) + 1e-6)
        torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)

    run(8)
    run(9)
    with assert_no_triton_compile(l2norm.l2norm_fwd_kernel):
        for tokens in (12, 25, 33, 371):
            run(tokens)


def test_mxfp4_mm_row_count():
    from tokenspeed_kernel.ops.gemm._triton import mxfp4 as gemm

    n, k = 64, 256
    a = torch.randint(0, 256, (1500, k // 2), dtype=torch.uint8, device=DEVICE)
    a_scales = torch.randint(124, 130, (1500, k // 32), dtype=torch.uint8)
    b = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    b_scales = torch.randint(124, 130, (n, k // 32), dtype=torch.uint8, device=DEVICE)
    a_scales = a_scales.to(DEVICE)

    def run(rows):
        return gemm.triton_mm_mxfp4(
            a[:rows], b, a_scales[:rows], b_scales, torch.bfloat16
        )

    full = run(1500)
    run(32)
    with assert_no_triton_compile(gemm._mxfp4_mm_kernel):
        for rows in (48, 97, 130, 1483):
            # Rows are independent: a shorter batch is a prefix of the longer.
            torch.testing.assert_close(run(rows), full[:rows], rtol=0, atol=0)


def test_fp8_token_group_quantize_row_count(monkeypatch):
    from tokenspeed_kernel import compile_monitor
    from tokenspeed_kernel.ops.quantization import quantize_fp8
    from tokenspeed_kernel.ops.quantization import triton as quantization

    # Kimi K3's KDA projection quantizes 7168-wide tokens in groups of 128,
    # whose general launch tile changes above 2 and above 255 tokens. The
    # gfx950 specialization has its own 1/16-group boundary. One startup call
    # compiles every tile for the selected policy.
    x = torch.randn(4096, 7168, device=DEVICE, dtype=torch.bfloat16)
    monkeypatch.setattr(compile_monitor, "_serving", False)
    full_codes, full_scales = quantize_fp8(
        x,
        granularity="token_group",
        group_size=128,
        override="triton_quantize_fp8_with_scale",
    )
    full_reciprocal = (
        quantization._fp8_token_group_groups_per_cta(x, 128, x.numel() // 128) == 16
    )
    compile_monitor.mark_serving()
    with assert_no_triton_compile(quantization._fp8_token_group_quantize_kernel):
        for rows, columns in (
            (1, 128),
            (1, 7168),
            (2, 7168),
            (3, 7168),
            (4, 7168),
            (255, 7168),
            (256, 7168),
            (4095, 7168),
        ):
            # Groups are independent: a smaller input is a slice of the full one.
            codes, scales = quantize_fp8(
                x[:rows, :columns],
                granularity="token_group",
                group_size=128,
                override="triton_quantize_fp8_with_scale",
            )
            values = x[:rows, :columns]
            reciprocal = (
                quantization._fp8_token_group_groups_per_cta(
                    values, 128, values.numel() // 128
                )
                == 16
            )
            expected_codes = full_codes[:rows, :columns]
            if reciprocal == full_reciprocal:
                torch.testing.assert_close(
                    codes.view(torch.uint8),
                    expected_codes.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
            else:
                # Crossing the AMD normalization boundary can move only an
                # FP8 midpoint to its adjacent code; scales remain exact.
                assert_fp8_same_or_adjacent_at_midpoint(
                    values, codes, expected_codes, scales, 128
                )
            torch.testing.assert_close(
                scales, full_scales[:rows, : columns // 128], rtol=0, atol=0
            )


def test_dsa_index_candidates_table_width():
    from tokenspeed_kernel.ops.attention.dsa._triton import index_candidates as ic

    page, topk = 16, 24
    base = torch.tensor(
        [[3, 0, 5, 7, 2, 9], [4, 6, -1, 8, 1, 11], [12, 13, 14, 15, 16, 17]],
        dtype=torch.int32,
        device=DEVICE,
    )
    requests = torch.tensor([0, 2, -1, 1, 2], dtype=torch.int32, device=DEVICE)
    causal = torch.tensor([90, 40, 50, 96, 7], dtype=torch.int32, device=DEVICE)

    def run(cols, rows):
        table = torch.zeros(rows, cols, dtype=torch.int32, device=DEVICE)
        table[: base.shape[0], : base.shape[1]] = base
        pages, positions, lengths = ic.compact_index_pages(
            table, requests, causal, page, query_group_size=1
        )
        want = torch_dsa_compact_index_pages(
            table.cpu(), requests.cpu(), causal.cpu(), page
        )
        for got, expected in zip((pages, positions, lengths), want, strict=True):
            torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

        width = cols * page
        logits = torch.randn(requests.numel(), width, device=DEVICE)
        logits[0, 5] = float("nan")
        expected = logits.clone()
        ic.mask_index_scores(
            logits, positions, lengths, causal, page, 3, 5, mask_tail=True
        )
        col = torch.arange(width, device=DEVICE)
        valid = col[None] < lengths
        logical = positions.gather(
            1, (col // page)[None].expand_as(valid).clamp(max=cols - 1)
        )
        logical = logical * page + col % page
        forced = (logical < 3) | (logical >= causal[:, None] - 5)
        expected = torch.where(torch.isfinite(expected), expected, -float("inf"))
        expected = torch.where(valid & forced, float("inf"), expected)
        expected = torch.where(valid, expected, -float("inf"))
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)

        offsets = torch.randint(-1, width, (requests.numel(), topk), device=DEVICE)
        logical_out, scores = ic.gather_index_candidates(
            offsets.int(), logits, positions, page
        )
        safe = offsets.clamp(min=0)
        score = torch.where(offsets >= 0, logits.gather(1, safe), -float("inf"))
        page_ids = positions.gather(1, (safe // page).clamp(max=cols - 1))
        live = (offsets >= 0) & (score > -float("inf"))
        torch.testing.assert_close(
            logical_out,
            torch.where(live, page_ids * page + safe % page, -1).int(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            scores, torch.where(live, score, -float("inf")), rtol=0, atol=0
        )

    run(16, 3)
    run(9, 4)
    with assert_no_triton_compile(
        ic._compact_bounded, ic._mask_scores, ic._gather_candidates
    ):
        for cols, rows in ((10, 3), (11, 5), (13, 6), (15, 3), (17, 4), (33, 3)):
            run(cols, rows)
        run(1025, 5)


def test_dsa_mark_forced_logits_width():
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as dsa_topk

    def run(cols):
        logits = torch.randn(5, cols, device=DEVICE)
        causal = torch.tensor([0, 3, cols, cols - 2, 9], device=DEVICE).clamp(max=cols)
        expected = logits.clone()
        dsa_topk.mark_forced_initial_local_logits(
            logits, causal, initial_tokens=2, local_tokens=4
        )
        col = torch.arange(cols, device=DEVICE)[None]
        initial_end = causal[:, None].clamp(max=2)
        local_start = torch.maximum(initial_end, causal[:, None] - 4)
        forced = (col < initial_end) | ((col >= local_start) & (col < causal[:, None]))
        expected[forced] = float("inf")
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)

    run(256)
    run(300)
    with assert_no_triton_compile(dsa_topk._mark_forced_initial_local_logits_kernel):
        for cols in (320, 517, 1030, 4099):
            run(cols)


def test_dsa_local_topk_to_global_slots_table_width():
    from tokenspeed_kernel.ops.attention.dsa._triton import topk as dsa_topk

    block_size, topk = 64, 16

    def run(cols):
        table = torch.randint(0, 1000, (3, cols), dtype=torch.int32, device=DEVICE)
        offsets = torch.randint(
            -1, cols * block_size + 64, (3, topk), dtype=torch.int32, device=DEVICE
        )
        slots, lens = dsa_topk.local_topk_to_global_slots(
            local_topk_offsets=offsets, block_table=table, block_size=block_size
        )
        # Without seq_lens every column of the table is visible.
        valid = (offsets >= 0) & (offsets < cols * block_size)
        safe = torch.where(valid, offsets, 0).long()
        expected = table.gather(1, safe // block_size) * block_size + safe % block_size
        torch.testing.assert_close(
            slots.long(), torch.where(valid, expected, -1).long(), rtol=0, atol=0
        )
        torch.testing.assert_close(lens, valid.sum(1).int(), rtol=0, atol=0)

    run(16)
    run(3)
    kernel = dsa_topk._local_topk_to_global_slots_kernel
    with assert_no_triton_compile(kernel):
        for cols in (5, 7, 13, 37):
            run(cols)
    # A single column specializes to a compile-time 1; the value must still
    # flow through the sequence-length bound.
    run(1)


def test_dsv41_index_topk_table_width():
    from test_attention_dsv41_index_scan import _inputs
    from tokenspeed_kernel.ops.attention import dsv41
    from tokenspeed_kernel.ops.attention.dsv41 import triton as implementation

    q, w, _, cache, table, visible = _inputs(DEVICE, torch.bfloat16)
    visible.copy_(torch.tensor([65, 513, 0], device=DEVICE))

    def run(cols):
        pages = torch.full((3, 2 * cols), -1, dtype=torch.int32, device=DEVICE)
        pages = pages[:, ::2]
        pages[:, :128].copy_(table)
        return dsv41.index_topk(
            q,
            w,
            cache,
            pages,
            visible,
            None,
            65,
            17,
            8,
            2,
            64,
            None,
            None,
            solution="triton",
        )

    # The table row stride is twice the width, so both keep one divisibility
    # class per width class.
    expected = run(128)
    run(129)
    with assert_no_triton_compile(implementation._index_scan_kernel):
        for cols in (144, 131, 263, 1024):
            for got, want in zip(run(cols), expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("with_candidates", [False, True])
@pytest.mark.parametrize("sort_positions", [False, True])
def test_dsv41_finish_selection_width(with_candidates, sort_positions):
    from tokenspeed_kernel.ops.attention.dsv41 import triton as implementation

    scores = torch.ones((2, 128), device=DEVICE)
    scores[:, 3] = -torch.inf
    lengths = torch.tensor([64, 128], dtype=torch.int32, device=DEVICE)
    candidates = torch.arange(15, -1, -1, dtype=torch.int32, device=DEVICE)
    candidates = candidates.repeat(2, 1)
    candidates[:, 2] = -1

    def run(k):
        indices = torch.arange(k - 1, -1, -1, dtype=torch.int32, device=DEVICE)
        indices = indices.repeat(2, 1)
        valid = (indices < lengths[:, None]) & (indices != 3)
        positions = indices
        if with_candidates:
            blocks = candidates.gather(1, (indices // 8).long())
            positions = blocks * 8 + indices % 8
            valid &= (blocks >= 0) & (positions < 121)
        expected = torch.where(valid, positions, torch.iinfo(torch.int32).max)
        if sort_positions:
            expected = expected.sort(dim=1).values
        expected = torch.where(expected == torch.iinfo(torch.int32).max, -1, expected)
        actual = implementation.finish_selection(
            indices,
            scores,
            lengths,
            candidates if with_candidates else None,
            121,
            8,
            sort_positions,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    run(65)
    with assert_no_triton_compile(implementation._finish_selection):
        for k in (72, 80, 96, 104, 112, 127):
            run(k)


@pytest.mark.parametrize("with_candidates", [False, True])
def test_dsv41_write_selection_width(with_candidates):
    from tokenspeed_kernel.ops.attention.dsv41 import triton as implementation

    def run(k, c):
        selected = torch.arange(k, dtype=torch.int32, device=DEVICE).repeat(2, 1)
        selected[0, ::2] = -1
        selected[1, 1::3] = -1
        candidates = None
        if with_candidates:
            candidates = torch.arange(c, dtype=torch.int32, device=DEVICE)
            candidates = candidates.repeat(2, 1)
            candidates[0, ::3] = -1
            candidates[1, 1::4] = -1
        rows = torch.full((2, k), -2, dtype=torch.int32, device=DEVICE)
        lengths = torch.full((2,), -2, dtype=torch.int32, device=DEVICE)
        blocks = torch.full((2, c), -2, dtype=torch.int32, device=DEVICE)
        block_lengths = torch.full((2,), -2, dtype=torch.int32, device=DEVICE)
        implementation.write_selection(
            selected, candidates, (rows, lengths, blocks, block_lengths)
        )
        torch.testing.assert_close(rows, selected, rtol=0, atol=0)
        torch.testing.assert_close(
            lengths, (selected >= 0).sum(1).to(torch.int32), rtol=0, atol=0
        )
        if with_candidates:
            sentinel = torch.iinfo(torch.int32).max
            expected = torch.where(candidates >= 0, candidates, sentinel)
            expected = expected.sort(dim=1).values
            expected = torch.where(expected == sentinel, -1, expected)
            torch.testing.assert_close(blocks, expected, rtol=0, atol=0)
            torch.testing.assert_close(
                block_lengths,
                (candidates >= 0).sum(1).to(torch.int32),
                rtol=0,
                atol=0,
            )
        else:
            torch.testing.assert_close(
                block_lengths, torch.zeros_like(block_lengths), rtol=0, atol=0
            )

    run(65, 65 if with_candidates else 0)
    with assert_no_triton_compile(implementation._write_selection):
        for k in (72, 80, 96, 104, 112, 127):
            run(k, k if with_candidates else 0)


def test_dsv41_page_table_geometry():
    """The dsv41 address kernels take the page table's rows, columns,
    strides and pool capacity as runtime scalars. Rows follow the batch and
    columns the longest request, so a lone request (one row, which Triton
    otherwise folds into a constant) or a width crossing a multiple of 16
    must not recompile."""
    from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41
    from tokenspeed_kernel.ops.attention.mla._triton import page_table

    base = torch.tensor([3, 1, 7, 2], dtype=torch.int32, device=DEVICE)
    positions = torch.tensor([0, 5, 63, 64, 130, 255, 256, -1], device=DEVICE)
    requests = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    requests[-1] = -1
    selected = (torch.arange(48, device=DEVICE, dtype=torch.int32) * 7 % 70).view(8, 6)
    n = positions.numel()

    def run(rows, cols, col_stride, pages):
        table = torch.full(
            (rows, cols * col_stride), -1, dtype=torch.int32, device=DEVICE
        )
        table = table[:, ::col_stride]
        table[0, :4] = base
        window = (
            torch.empty(n, dtype=torch.int64, device=DEVICE),
            torch.empty((n, 128), dtype=torch.int32, device=DEVICE),
            torch.empty(n, dtype=torch.int32, device=DEVICE),
        )
        dsv41.decode_window(positions, requests, *window, table, pages)
        compressor = tuple(
            torch.empty(n, dtype=dtype, device=DEVICE)
            for dtype in (
                torch.bool,
                torch.int64,
                torch.int32,
                torch.int64,
                torch.int64,
                torch.int64,
            )
        )
        dsv41.compressor_metadata(positions, requests, table, pages, *compressor)
        selection, lengths = dsv41.selection_table(positions, requests, table, 4)
        assert (selection[:, 4:] == -1).all()
        return (
            page_table.bounded_group_slots(positions, requests, table, 64, 1, 1, pages),
            dsv41.global_slots(selected, positions, requests, table, 4, pages),
            selection[:, :4],
            lengths,
            *window,
            *compressor,
        )

    expected = run(3, 8, 1, 8)
    # Pages 3, 1, 7 hold columns 0-2; column 4 is padding and resolves to -1.
    assert expected[0][[1, 3, 4, 6]].tolist() == [197, 64, 450, -1]
    with assert_no_triton_compile(
        page_table._group_slots_kernel,
        dsv41._global_slots_kernel,
        dsv41._selection_table_kernel,
        dsv41._decode_window_kernel,
        dsv41._compressor_metadata,
    ):
        for rows, cols, col_stride, pages in (
            (1, 4, 1, 9),
            (1, 16, 1, 16),
            (2, 33, 1, 17),
            (16, 1024, 1, 32),
            (17, 129, 2, 33),
            (1, 6, 2, 1024),
        ):
            for got, want in zip(
                run(rows, cols, col_stride, pages), expected, strict=True
            ):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_dsv41_selection_table_active_only_and_safe_metadata():
    """Verify active-page selection_table and safe_metadata do not compile."""
    from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41

    def check(rows, cols, col_stride, pages):
        storage = torch.full(
            (rows + 2, cols * col_stride), -1, device=DEVICE, dtype=torch.int32
        )
        table = storage[1 : rows + 1, ::col_stride]
        base = torch.arange(cols, device=DEVICE, dtype=torch.int32)
        for r in range(rows):
            table[r] = ((base + r * 3) % (pages + 3)) - 1
        positions = torch.tensor(
            [-1, 62, 63, 64 * 2048 + 5] + [r * 97 for r in range(max(0, rows - 4))],
            device=DEVICE,
            dtype=torch.int32,
        )[:rows]
        # Group rows 1..3 under request 1 to exercise multi-token runs crossing
        # 64-token page boundaries.
        requests = torch.arange(rows, device=DEVICE, dtype=torch.int32)
        if rows >= 4:
            requests[1:4] = 1
        active_sel, active_vis = dsv41.selection_table(
            positions, requests, table, 1, active_only=True
        )
        full_sel, full_vis = dsv41.selection_table(
            positions, requests, table, 1, active_only=False
        )
        torch.testing.assert_close(active_vis, full_vis, rtol=0, atol=0)
        vis_list = active_vis.tolist()
        req_list = requests.tolist()
        for r, vis in enumerate(vis_list):
            run_max = vis
            k = r + 1
            while k < len(req_list) and req_list[k] == req_list[r]:
                run_max = max(run_max, vis_list[k])
                k += 1
            width = min(max((run_max + 63) // 64, 1), cols)
            torch.testing.assert_close(
                active_sel[r, :width], full_sel[r, :width], rtol=0, atol=0
            )

        cap = cols * 64
        safe_tbl, safe_lens = dsv41.safe_metadata(table, active_vis, pages, cap, 64)
        expected_lens = active_vis.clamp(0, cap).to(torch.int32)
        torch.testing.assert_close(safe_lens, expected_lens, rtol=0, atol=0)
        expected_tbl = table.masked_fill((table < 0) | (table >= pages), 0)
        max_width = min(max((max(expected_lens.tolist()) + 63) // 64, 1), cols)
        torch.testing.assert_close(
            safe_tbl[:, :max_width], expected_tbl[:, :max_width], rtol=0, atol=0
        )

    check(4, 300, 1, 16)
    with assert_no_triton_compile(
        dsv41._selection_table_active_kernel,
        dsv41._safe_metadata_max_pages,
        dsv41._safe_metadata,
    ):
        for rows, cols, col_stride, pages in (
            (1, 4, 1, 9),
            (5, 320, 1, 32),
            (17, 520, 2, 33),
            (32, 1024, 1, 64),
            (5, 2049, 1, 32),
        ):
            check(rows, cols, col_stride, pages)


def test_dsv41_selection_table_warmup_covers_both_kernels_and_ratios():
    """Decode active_only warmup compiles both selection_table kernels and RATIO=1."""
    from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    torch.cuda.synchronize()
    dsv41._selection_table_kernel.device_caches.clear()
    dsv41._selection_table_active_kernel.device_caches.clear()

    table = torch.arange(32, device=DEVICE, dtype=torch.int32).view(2, 16)
    positions = torch.tensor([12, 140], device=DEVICE, dtype=torch.int32)
    requests = torch.tensor([0, 1], device=DEVICE, dtype=torch.int32)

    with kernel_warmup(enabled=True):
        dsv41.selection_table(positions, requests, table, 4, active_only=True)

    with assert_no_triton_compile(
        dsv41._selection_table_kernel,
        dsv41._selection_table_active_kernel,
    ):
        for ratio in (1, 4):
            for active_only in (True, False):
                dsv41.selection_table(
                    positions, requests, table, ratio, active_only=active_only
                )


def test_dsv41_cache_pack_row_count():
    from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41

    # Packing index queries gives each row its own slot, so the slot bound is
    # the row count. Rows are independent: a shorter batch is a prefix.
    x = torch.randn(1500, 128, device=DEVICE, dtype=torch.bfloat16)
    full_packed = dsv41.cache_pack(x, "index", None)
    full_unpacked = dsv41.cache_unpack(full_packed, "index", None)

    def run(rows):
        packed = dsv41.cache_pack(x[:rows], "index", None)
        unpacked = dsv41.cache_unpack(full_packed[:rows], "index", None)
        torch.testing.assert_close(packed, full_packed[:rows], rtol=0, atol=0)
        torch.testing.assert_close(unpacked, full_unpacked[:rows], rtol=0, atol=0)

    run(32)
    run(33)
    with assert_no_triton_compile(dsv41._pack_kernel, dsv41._gather_kernel):
        for rows in (48, 97, 130, 1483):
            run(rows)


@pytest.mark.parametrize("fmt", ["index", "global", "swa"])
def test_dsv41_cache_gather_row_count(fmt):
    """Verify vectorized cache_gather does not recompile as row counts vary."""
    from tokenspeed_kernel.ops.attention.dsv41 import triton as dsv41

    dim, _, _, row_bytes, _ = dsv41._LAYOUTS[fmt]
    pages = 32
    cache = torch.randint(
        0, 256, (pages, 64, row_bytes), device=DEVICE, dtype=torch.uint8
    )
    slots = torch.arange(1500, device=DEVICE, dtype=torch.int64) % (pages * 64)
    out_buf = torch.empty((1500, dim), device=DEVICE, dtype=torch.bfloat16)

    # Offset by one BF16 element to force the byte-strided reference path.
    unaligned = torch.empty(out_buf.numel() + 1, dtype=out_buf.dtype, device=DEVICE)
    unaligned = unaligned[1:].view_as(out_buf)
    # Cross 16B-not-64B pointer alignment and non-multiple-of-16 vector page
    # stride (cp_vec) without triggering a second compiled binary.
    page_stride_16b = 64 * row_bytes + 48
    raw_16b = torch.randint(
        0, 256, (pages * page_stride_16b + 16,), device=DEVICE, dtype=torch.uint8
    )
    cache_16b = raw_16b[16:].as_strided(
        (pages, 64, row_bytes), (page_stride_16b, row_bytes, 1)
    )
    assert cache_16b.data_ptr() % 16 == 0 and cache_16b.data_ptr() % 64 != 0
    out_raw_16b = torch.empty(out_buf.numel() + 8, dtype=out_buf.dtype, device=DEVICE)
    out_16b = out_raw_16b[8:].view_as(out_buf)
    assert out_16b.data_ptr() % 16 == 0 and out_16b.data_ptr() % 64 != 0

    dsv41.cache_gather(cache, slots[:1], fmt, out_buf[:1])
    dsv41.cache_gather(cache, slots[:17], fmt, unaligned[:17])

    kernel = (
        dsv41._gather_swa_u32_kernel if fmt == "swa" else dsv41._gather_fp4_u32_kernel
    )
    with assert_no_triton_compile(kernel, dsv41._gather_kernel):
        for rows in (1, 7, 8, 9, 16, 17, 32, 33, 48, 97, 130, 1483):
            got = dsv41.cache_gather(cache, slots[:rows], fmt, out_buf[:rows])
            ref = dsv41.cache_gather(cache, slots[:rows], fmt, unaligned[:rows])
            assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))
        got_16b = dsv41.cache_gather(cache_16b, slots[:37], fmt, out_16b[:37])
        ref_16b = dsv41.cache_gather(cache_16b, slots[:37], fmt, unaligned[:37])
        assert torch.equal(got_16b.view(torch.uint16), ref_16b.view(torch.uint16))


def _capacity_sweep(max_sequences):
    """Live lengths and capacities across every batch-shaped scalar class."""
    cases = []
    for sequences in (*range(1, 18), 31, 32, 33, 47, 48, 63, 64, max_sequences):
        lengths = [1 + (7 * s) % 37 for s in range(sequences)]
        live = sum(lengths)
        # Exact fit, a multiple of 16 and an odd tail exercise all count classes.
        for capacity in (live, -(-live // 16) * 16, -(-live // 16) * 16 + 33):
            cases.append((tuple(lengths), capacity))
    cases.append(((1,), 1))
    return cases


def test_causal_conv1d_capacity_metadata_counts():
    from tokenspeed_kernel.ops.attention.gdn._triton import causal_conv1d_metadata

    block_m = 8

    def run(case):
        lengths, capacity = case
        bounds = F.pad(torch.tensor(lengths).cumsum(0), (1, 0)).int().to(DEVICE)
        metadata = causal_conv1d_metadata.build_causal_conv1d_capacity_metadata(
            bounds, capacity, block_m
        )
        requests, offsets = [], []
        for request, length in enumerate(lengths):
            count = triton_cdiv(length, block_m)
            requests += [request] * count
            offsets += list(range(count))
        pad = metadata.batch_indices.numel() - len(requests)
        assert metadata.batch_indices.tolist() == requests + [-1] * pad
        assert metadata.chunk_offsets.tolist() == offsets + [0] * pad

    # The offsets map starts ``chunks`` int32s into one allocation, so the sweep
    # also crosses its 16-byte pointer alignment.
    sweep = _capacity_sweep(70)
    run(sweep[-1])
    with assert_no_triton_compile(causal_conv1d_metadata._refresh_conv_capacity_kernel):
        for case in sweep:
            run(case)


def test_dp_sampling_kernels_bucket_size():
    from tokenspeed_kernel.ops.communication import triton as comm

    n, vocab = 4, 96

    def peers(tensor):
        return torch.tensor([tensor.data_ptr()], dtype=torch.int64, device=DEVICE)

    def run(reqs):
        logits = torch.randn(reqs * n, vocab, device=DEVICE, dtype=torch.bfloat16)
        received = torch.zeros_like(logits)
        comm._dp_sampling_swap_kernel[(reqs * n * triton_cdiv(vocab, 128),)](
            logits, peers(received), reqs, n, vocab, vocab, 0, 1, 128, 0
        )
        # One rank owns every request and the whole vocabulary: a copy.
        torch.testing.assert_close(received, logits, rtol=0, atol=0)

        predict = torch.randint(0, vocab, (reqs, n), dtype=torch.int32, device=DEVICE)
        accept = torch.randint(0, n, (reqs, n), dtype=torch.int32, device=DEVICE)
        length = torch.randint(1, n, (reqs,), dtype=torch.int32, device=DEVICE)
        outputs = [torch.zeros_like(x) for x in (predict, accept, length)]
        comm._dp_sampling_gather_kernel[(reqs,)](
            predict, accept, length, *map(peers, outputs), reqs, n, 0, 1, 4
        )
        for got, want in zip(outputs, (predict, accept, length), strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    run(16)
    run(3)
    with assert_no_triton_compile(
        comm._dp_sampling_swap_kernel, comm._dp_sampling_gather_kernel
    ):
        for reqs in (5, 6, 7, 9, 12):
            run(reqs)


def triton_cdiv(a, b):
    return (a + b - 1) // b


def test_mla_decode_table_width_and_max_seqlen():
    from tokenspeed_kernel.ops.attention.mla import mla_decode_with_kvcache
    from tokenspeed_kernel.ops.attention.mla._triton import decode

    batch, heads, rank, rope, page = 3, 16, 512, 64, 64
    q = torch.randn(batch, 1, heads, rank + rope, device=DEVICE, dtype=torch.bfloat16)
    kv_cache = torch.randn(
        batch * 3, page, 1, rank + rope, device=DEVICE, dtype=torch.bfloat16
    )
    seqlens = torch.tensor([65, 64, 129], dtype=torch.int32, device=DEVICE)
    base = torch.arange(batch * 3, dtype=torch.int32, device=DEVICE).view(batch, 3)

    def run(cols, max_seqlen_k):
        table = torch.zeros(batch, cols, dtype=torch.int32, device=DEVICE)
        table[:, :3] = base
        return mla_decode_with_kvcache(
            q=q,
            kv_cache=kv_cache,
            page_table=table,
            cache_seqlens=seqlens,
            max_seqlen_k=max_seqlen_k,
            qk_nope_head_dim=128,
            kv_lora_rank=rank,
            qk_rope_head_dim=rope,
            softmax_scale=0.07,
            solution="triton",
        )

    expected = run(3, 129)
    run(16, 1024)
    with assert_no_triton_compile(decode._mla_decode_kernel):
        for cols, max_seqlen_k in ((5, 300), (7, 131), (19, 4097), (40, 1500)):
            torch.testing.assert_close(
                run(cols, max_seqlen_k), expected, rtol=0, atol=0
            )


def _paged_kv(kv_lens, heads, dim, page):
    pages = [(length + page - 1) // page for length in kv_lens]
    k_cache = torch.randn(sum(pages) + 1, page, heads, dim, device=DEVICE)
    v_cache = torch.randn_like(k_cache)
    table = torch.zeros(len(kv_lens), max(pages), dtype=torch.int32, device=DEVICE)
    start = 1
    for row, count in enumerate(pages):
        table[row, :count] = torch.arange(start, start + count, device=DEVICE)
        start += count
    return k_cache.bfloat16(), v_cache.bfloat16(), table


def _widen(table, cols):
    wide = torch.zeros(table.shape[0], cols, dtype=table.dtype, device=DEVICE)
    wide[:, : table.shape[1]] = table
    return wide


def test_mha_decode_and_extend_table_width():
    from tokenspeed_kernel.ops.attention.mha import (
        mha_decode_with_kvcache,
        mha_extend_with_kvcache,
    )
    from tokenspeed_kernel.ops.attention.mha._triton import decode, prefill

    kv_lens = [64, 130, 17, 191]
    k_cache, v_cache, table = _paged_kv(kv_lens, 2, 64, 64)
    seqlens = torch.tensor(kv_lens, dtype=torch.int32, device=DEVICE)
    # 8 query heads over 2 KV heads fold 4 heads into a program, 2 over 2 one.
    q_grouped = torch.randn(4, 8, 64, device=DEVICE, dtype=torch.bfloat16)
    q_per_head = torch.randn(4, 2, 64, device=DEVICE, dtype=torch.bfloat16)
    q_lens = torch.tensor([1, 3, 2, 4], dtype=torch.int32, device=DEVICE)
    q_extend = torch.randn(10, 8, 64, device=DEVICE, dtype=torch.bfloat16)
    cu_q = F.pad(q_lens.cumsum(0, dtype=torch.int32), (1, 0))
    cu_kv = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))

    def run(cols):
        wide = _widen(table, cols)
        decoded = [
            mha_decode_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=wide,
                cache_seqlens=seqlens,
                max_seqlen_q=1,
                max_seqlen_k=256,
                solution="triton",
                block_draft=False,
                batch_invariant=False,
            )
            for q in (q_grouped, q_per_head)
        ]
        extended = mha_extend_with_kvcache(
            q=q_extend,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=wide,
            cache_seqlens=seqlens,
            max_seqlen_q=4,
            max_seqlen_k=191,
            solution="triton",
        )
        return *decoded, extended

    expected = run(table.shape[1])
    run(16)
    with assert_no_triton_compile(
        decode._fwd_folded_kernel_stage1,
        decode._fwd_folded_kernel_stage2,
        prefill._fwd_kernel,
    ):
        for cols in (5, 7, 19, 40):
            for got, want in zip(run(cols), expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_rel_mha_decode_table_width_and_split_count():
    from rel_mha_helpers import HEAD_DIM, NUM_KV_HEADS, NUM_Q_HEADS, build_paged
    from tokenspeed_kernel.ops.attention.rmha import (
        rel_mha_decode_with_kvcache,
    )
    from tokenspeed_kernel.ops.attention.rmha import triton as rmha

    kv_lens = [70, 300, 17]
    k_cache, v_cache, table, _, _ = build_paged(kv_lens, DEVICE, 64)
    q = torch.randn(3, NUM_Q_HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    rel_logits = torch.randn(3, NUM_Q_HEADS, 64, device=DEVICE, dtype=torch.bfloat16)
    seqlens = torch.tensor(kv_lens, dtype=torch.int32, device=DEVICE)
    cu_q = torch.arange(4, dtype=torch.int32, device=DEVICE)

    def run(cols, max_seqlen_k):
        # All query heads share the 2 KV heads (grouped kernel); the first 2
        # alone map one to one (per-head kernel).
        return [
            rel_mha_decode_with_kvcache(
                q=q[:, :heads],
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=_widen(table, cols),
                cache_seqlens=seqlens,
                max_seqlen_k=max_seqlen_k,
                rel_logits=rel_logits[:, :heads],
                cu_seqlens_q=cu_q,
                max_seqlen_q=1,
                softmax_scale=1.0 / HEAD_DIM,
                solution="triton",
                output_dtype=None,
                return_lse=False,
                gate=None,
                sink=None,
            )
            for heads in (NUM_Q_HEADS, NUM_KV_HEADS)
        ]

    expected = run(table.shape[1], 300)
    run(16, 2 * 2048)
    with assert_no_triton_compile(
        rmha._rel_mha_decode_stage1_kernel,
        rmha._rel_mha_decode_grouped_stage1_kernel,
        rmha._rel_mha_decode_stage2_kernel,
    ):
        # The longest context picks 3, 5 and 11 KV splits here.
        for cols, max_seqlen_k in ((7, 5000), (19, 9000), (40, 21000)):
            for got, want in zip(run(cols, max_seqlen_k), expected, strict=True):
                torch.testing.assert_close(got, want, rtol=1e-2, atol=1e-2)


def test_rel_mha_extend_table_width():
    from rel_mha_helpers import HEAD_DIM, NUM_Q_HEADS, build_paged
    from tokenspeed_kernel.ops.attention.rmha import rel_mha_extend_with_kvcache
    from tokenspeed_kernel.ops.attention.rmha import triton as rmha

    q_lens, kv_lens = [3, 5, 2], [70, 300, 17]
    k_cache, v_cache, table, _, _ = build_paged(kv_lens, DEVICE, 64)
    q = torch.randn(10, NUM_Q_HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    rel_logits = torch.randn(10, NUM_Q_HEADS, 64, device=DEVICE, dtype=torch.bfloat16)
    seqlens = torch.tensor(kv_lens, dtype=torch.int32, device=DEVICE)
    cu_q = F.pad(
        torch.tensor(q_lens, device=DEVICE).cumsum(0, dtype=torch.int32), (1, 0)
    )
    cu_kv = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))

    def run(cols):
        return rel_mha_extend_with_kvcache(
            q=q,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=_widen(table, cols),
            cache_seqlens=seqlens,
            max_seqlen_q=5,
            max_seqlen_k=300,
            rel_logits=rel_logits,
            softmax_scale=1.0 / HEAD_DIM,
            solution="triton",
            output_dtype=None,
        )

    expected = run(table.shape[1])
    run(16)
    with assert_no_triton_compile(rmha._rel_mha_prefill_kernel):
        for cols in (7, 19, 40):
            torch.testing.assert_close(run(cols), expected, rtol=0, atol=0)


def test_kpool_prefill_chunk_scores_table_width():
    from test_kpool_select import _DIM, _KV_PAGE, _PAGE, _POOL, _setup
    from tokenspeed_kernel.ops.attention.kpool import kpool_prefill_topk
    from tokenspeed_kernel.ops.attention.kpool._triton import score

    # Four query rows at the end of each request; both see more pools than
    # topk, so they are scored in chunked windows.
    seq_lens = [900, 1300]
    q, cache, _, weights, _, index_table, kv_table = _setup(
        seq_lens, q_len_per_req=4, seed=53
    )
    positions = torch.cat(
        [torch.arange(n - 4, n, dtype=torch.int32, device=DEVICE) for n in seq_lens]
    )
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE)

    def run(extra_cols):
        return kpool_prefill_topk(
            q,
            cache,
            weights,
            positions,
            query_start_loc,
            _widen(index_table, index_table.shape[1] + extra_cols),
            kv_table,
            pool_size=_POOL,
            page_size=_PAGE,
            kv_page_size=_KV_PAGE,
            topk_pools=64,
            softmax_scale=_DIM**-0.5,
            apply_relu=True,
            chunk_pools=128,
        )

    expected = run(0)
    run(10)
    with assert_no_triton_compile(score._kpool_score_prefill_chunk_kernel):
        for extra_cols in (1, 5, 13, 42):
            for got, want in zip(run(extra_cols), expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_kpool_dense_scores_width():
    from test_kpool_select import _DIM, _PAGE, _POOL, _setup
    from tokenspeed_kernel.ops.attention.kpool._triton import score
    from tokenspeed_kernel.ops.attention.kpool.triton import score_kpool_dense

    q, cache, _, weights, seq_lens, index_table, _ = _setup([2051, 4101], seed=47)
    req_ids = torch.arange(q.shape[0], dtype=torch.int32, device=DEVICE)
    num_pools = int((seq_lens // _POOL).max())

    def run(extra_pools, extra_cols):
        return score_kpool_dense(
            q,
            cache,
            weights,
            seq_lens,
            req_ids,
            _widen(index_table, index_table.shape[1] + extra_cols),
            pool_size=_POOL,
            page_size=_PAGE,
            softmax_scale=_DIM**-0.5,
            apply_relu=True,
            max_num_pools=num_pools + extra_pools,
        )

    expected = run(0, 0)
    run(16, 16)
    with assert_no_triton_compile(score._kpool_score_dense_mma_kernel):
        for extra_pools, extra_cols in ((3, 1), (21, 5), (130, 9)):
            got = run(extra_pools, extra_cols)
            torch.testing.assert_close(got[:, :num_pools], expected, rtol=0, atol=0)
            assert torch.all(got[:, num_pools:] == -float("inf"))


def test_kpool_decode_metadata_token_count_and_query_rows():
    from tokenspeed_kernel.ops.attention.kpool import triton as kpool_triton

    seq_lens = torch.arange(100, 100 + 300, dtype=torch.int32, device=DEVICE)

    def run(requests, q_len):
        req_ids, causal_lens = kpool_triton._prepare_kpool_decode_metadata(
            seq_lens, requests * q_len, q_len
        )
        tokens = torch.arange(requests * q_len, device=DEVICE)
        expected_reqs = tokens // q_len
        expected_lens = seq_lens[expected_reqs] - (q_len - 1) + tokens % q_len
        assert torch.equal(req_ids, expected_reqs.to(torch.int32))
        assert torch.equal(causal_lens, expected_lens.clamp_min(0).to(torch.int32))

    run(4, 4)
    # Draft (one row a request) and verify (K + 1 rows) forwards and every
    # batch size share the warmed binary.
    with assert_no_triton_compile(kpool_triton._kpool_decode_metadata_kernel):
        for requests, q_len in ((1, 1), (3, 4), (17, 6), (300, 1), (64, 8)):
            run(requests, q_len)


def test_compact_kvp_pages_table_width():
    from tokenspeed_kernel.ops.kvcache import triton_cache_placement as placement

    lengths = torch.tensor([300, 1, 129, 0], dtype=torch.int32)

    def run(cols):
        table = torch.randint(1, 40, (4, cols), dtype=torch.int32)
        outputs = []
        for device in ("cpu", DEVICE):
            out = torch.empty(4, cols, dtype=torch.int32, device=device)
            local = torch.empty(4, dtype=torch.int32, device=device)
            placement.compact_kvp_pages(
                table.to(device),
                lengths.to(device),
                page_size=64,
                block_granularity=128,
                virtual_block_count=20,
                degree=2,
                rank=1,
                out=out,
                local_lengths=local,
            )
            outputs.append((out.cpu(), local.cpu()))
        for got, want in zip(outputs[1], outputs[0], strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    # BLOCK buckets the column range to a power of two; stay in one bucket.
    run(16)
    run(9)
    with assert_no_triton_compile(placement._compact_owned_pages):
        for cols in (10, 11, 13, 15):
            run(cols)


def test_virtual_slots_to_local_slot_count():
    from tokenspeed_kernel.ops.kvcache import triton_cache_placement as placement

    geometry = dict(rows_per_page=128, virtual_block_count=40, degree=4, rank=1)

    def run(count):
        # Null and foreign blocks, a block past the capacity, and -1 holes.
        slots = torch.randint(-1, 41 * 128, (count,), dtype=torch.int32)
        want = placement.virtual_slots_to_local(slots, **geometry)
        got = placement.virtual_slots_to_local(slots.to(DEVICE), **geometry)
        for value, expected in zip(got, want, strict=True):
            torch.testing.assert_close(value.cpu(), expected, rtol=0, atol=0)

    # The count is unspecialized: one count warms 1 and multiples of 16 too.
    run(33)
    with assert_no_triton_compile(placement._translate_virtual_slots):
        for count in (1, 7, 16, 255, 256, 257, 4096, 70001):
            run(count)


def test_mhc_mixes_split_count():
    from tokenspeed_kernel.numerics.torch.residual import torch_mhc_pre
    from tokenspeed_kernel.ops.residual import triton as residual

    hidden = 4096
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    x = torch.randn(1024, 4, hidden, device=DEVICE, generator=generator)
    x = x.bfloat16()
    fn = torch.randn(24, 4 * hidden, device=DEVICE, generator=generator) * 0.01
    scale = torch.tensor([0.7, 1.1, 0.5], device=DEVICE)
    base = torch.randn(24, device=DEVICE, generator=generator)

    def run(tokens):
        args = (x[:tokens], fn, scale, base, 1e-6, 1e-5, 3)
        pre, post, comb = residual.triton_mhc_mixes(*args)
        _, post_ref, comb_ref = torch_mhc_pre(*args, None, None)
        torch.testing.assert_close(post, post_ref.squeeze(-1), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(comb, comb_ref, rtol=1e-3, atol=1e-3)
        return pre

    def key(tokens):
        splits = residual.compute_mhc_num_splits(
            x.device, 64, 4 * hidden, triton_cdiv(tokens, 64)
        )
        config = residual._mhc_prenorm_gemm_launch_config(
            tokens, 4 * hidden, 24, splits
        )
        return (
            int_specialization_class(tokens),
            int_specialization_class(splits),
            config,
        )

    # Each batch size picks its own split count from the SM count.
    sweep = (128, 192, 320, 448, 1024)
    first = run(64)
    warm_specialization_classes(run, key, sweep, range(64, 1025, 64))
    with assert_no_triton_compile(
        residual._mhc_prenorm_gemm_triton_kernel, residual._mhc_pre_mix_hc4_kernel
    ):
        for tokens in sweep:
            pre = run(tokens)
            torch.testing.assert_close(pre[:64], first, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("sm_count", "hidden", "tokens", "expected"),
    [
        # MI355: the GFX950 pre-reduce-apply kernel needs hidden_size // 64.
        (256, 7168, 64, 112),
        (256, 4096, 64, 64),
        # H20 and B200: the SM fill is rounded down before the K-tile cap.
        (78, 7168, 64, 64),
        (148, 7168, 64, 112),
        (148, 7168, 128, 64),
        (148, 7168, 1024, 8),
    ],
)
def test_mhc_split_count_rounds_the_sm_fill_before_the_k_cap(
    monkeypatch, sm_count, hidden, tokens, expected
):
    from types import SimpleNamespace

    from tokenspeed_kernel.ops.residual import triton as residual

    props = SimpleNamespace(multi_processor_count=sm_count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    splits = residual.compute_mhc_num_splits.__wrapped__(
        torch.device(DEVICE), 64, 4 * hidden, triton_cdiv(tokens, 64)
    )
    assert splits == expected


def test_mhc_pre_split_count():
    from tokenspeed_kernel.numerics.torch.residual import torch_mhc_pre
    from tokenspeed_kernel.ops.residual import triton as residual

    hidden = 4096
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    x = torch.randn(256, 4, hidden, device=DEVICE, generator=generator).bfloat16()
    fn = torch.randn(24, 4 * hidden, device=DEVICE, generator=generator) * 0.01
    scale = torch.tensor([0.7, 1.1, 0.5], device=DEVICE)
    base = torch.randn(24, device=DEVICE, generator=generator)

    def run(tokens):
        # Up to 256 tokens take the split-K GEMM and the four-stream mix kernel.
        args = (x[:tokens], fn, scale, base, 1e-6, 1e-5, 3)
        actual = residual.triton_mhc_pre(*args, norm_weight=None, norm_eps=None)
        for got, want in zip(actual, torch_mhc_pre(*args, None, None), strict=True):
            torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)

    def key(tokens):
        splits = residual.compute_mhc_num_splits(
            x.device, 64, 4 * hidden, triton_cdiv(tokens, 64)
        )
        config = residual._mhc_prenorm_gemm_launch_config(
            tokens, 4 * hidden, 24, splits
        )
        return (
            int_specialization_class(tokens),
            int_specialization_class(splits),
            config,
        )

    # Below 256 SMs, two to four token tiles pick fewer splits than one.
    sweep = (65, 130, 200, 256)
    warm_specialization_classes(run, key, sweep, range(1, 257))
    with assert_no_triton_compile(
        residual._mhc_prenorm_gemm_triton_kernel, residual._mhc_pre_mix_hc4_kernel
    ):
        for tokens in sweep:
            run(tokens)


def test_mhc_hc4_coefficients_split_count():
    from tokenspeed_kernel.ops.residual import triton as residual

    hidden, tokens = 4096, 37
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    mul = torch.randn(tokens, 24, device=DEVICE, generator=generator)
    sqrsum = torch.rand(tokens, device=DEVICE, generator=generator) * 4 * hidden
    scale = torch.tensor([0.7, 1.1, 0.5], device=DEVICE)
    base = torch.randn(24, device=DEVICE, generator=generator)

    def run(n_splits):
        # The whole projection sits in split 0 and the rest add exact zeros,
        # so every split count must reproduce the single-split result.
        gemm_mul = torch.zeros(n_splits, tokens, 24, device=DEVICE)
        gemm_sqrsum = torch.zeros(n_splits, tokens, device=DEVICE)
        gemm_mul[0], gemm_sqrsum[0] = mul, sqrsum
        pre = torch.empty(tokens, 4, device=DEVICE)
        post = torch.empty(tokens, 4, device=DEVICE)
        comb = torch.empty(tokens, 16, device=DEVICE)
        common = dict(hidden_size=hidden, rms_eps=1e-6, hc_eps=1e-5)
        common.update(n_splits=n_splits, num_tokens=tokens)
        residual.mhc_pre_only_hc4(gemm_mul, gemm_sqrsum, scale, base, pre, **common)
        residual.mhc_post_comb_hc4(
            gemm_mul, gemm_sqrsum, scale, base, post, comb, sinkhorn_iters=3, **common
        )
        return pre, post, comb

    expected = run(1)
    run(16)
    run(3)
    with assert_no_triton_compile(
        residual._mhc_pre_only_hc4_kernel, residual._mhc_post_comb_hc4_kernel
    ):
        # 112 is the split count of hidden_size 7168 on GFX950.
        for n_splits in (5, 7, 12, 64, 112):
            for got, want in zip(run(n_splits), expected, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_qrita_top_k_top_p_row_count():
    from tokenspeed_kernel.ops.sampling.triton import topk_topp

    vocab, pools = 1025, 4
    table = torch.tensor(
        topk_topp._QRITA_PERCENTILE_TO_STD_TABLE, dtype=torch.float32, device=DEVICE
    )

    def run(rows):
        logits = torch.randn(rows, vocab, device=DEVICE) * 2.0
        # Top-k of one leaves only the argmax to sample.
        got = topk_topp.gumbel_sample_top_k_top_p_qrita_from_pools(
            logits,
            torch.arange(rows, dtype=torch.int32, device=DEVICE) % pools,
            torch.ones(pools, device=DEVICE),
            torch.ones(pools, dtype=torch.int32, device=DEVICE),
            torch.ones(pools, device=DEVICE),
            torch.arange(pools, dtype=torch.int64, device=DEVICE),
            torch.zeros(pools, dtype=torch.int64, device=DEVICE),
            torch.empty(pools, vocab, dtype=torch.float32, device=DEVICE),
            table,
            torch.empty(rows, dtype=torch.int32, device=DEVICE),
            num_programs=pools,
        )
        torch.testing.assert_close(got, logits.argmax(-1).int(), rtol=0, atol=0)

    for rows in (1, 16, 3):
        run(rows)
    with assert_no_triton_compile(topk_topp._top_k_top_p_qrita_gumbel_kernel):
        for rows in (5, 6, 7, 9, 12, 130, 131):
            run(rows)


def test_top_k_top_p_gumbel_request_count_and_top_k():
    from tokenspeed_kernel.ops.sampling.triton import topk_topp

    # The serving verify layout: four rows per request, 1024-token blocks and
    # the CUDA-graph pad of 128. Each row's top_k is read from the pool.
    vocab, n, block_size, top_k_pad, pools = 5000, 4, 1024, 128, 8
    num_candidates = -(-vocab // block_size) * top_k_pad
    greedy = torch.ones(pools, dtype=torch.int32, device=DEVICE)
    mixed = torch.tensor([1, 20, 128, 1, 7, 1, 64, 1], dtype=torch.int32, device=DEVICE)

    def run(requests, top_k_pool):
        rows = requests * n
        logits = torch.randn(rows, vocab, device=DEVICE) * 2.0
        req_pool_indices = torch.arange(requests, dtype=torch.int32, device=DEVICE)
        req_pool_indices %= pools
        got = topk_topp.gumbel_sample_top_k_top_p_from_pools(
            logits,
            req_pool_indices,
            torch.ones(pools, device=DEVICE),
            top_k_pool,
            torch.ones(pools, device=DEVICE),
            torch.arange(pools, dtype=torch.int64, device=DEVICE),
            torch.zeros(pools, dtype=torch.int64, device=DEVICE),
            torch.empty(rows, num_candidates, dtype=torch.int32, device=DEVICE),
            torch.empty(rows, num_candidates, dtype=torch.float32, device=DEVICE),
            torch.empty(rows, dtype=torch.int32, device=DEVICE),
            block_size=block_size,
            top_k_pad=top_k_pad,
            num_tokens_per_req=n,
        )
        # Top-k of one leaves only the argmax to sample.
        greedy_rows = (top_k_pool[req_pool_indices.long()] == 1).repeat_interleave(n)
        torch.testing.assert_close(
            got[greedy_rows], logits.argmax(-1).int()[greedy_rows], rtol=0, atol=0
        )

    for requests in (1, 16, 3):
        run(requests, greedy)
    with assert_no_triton_compile(
        topk_topp._top_k_top_p_candidates_stage1_kernel,
        topk_topp._top_k_top_p_gumbel_stage2_kernel,
    ):
        for requests in (2, 5, 8, 9, 16, 33):
            for top_k_pool in (greedy, mixed):
                run(requests, top_k_pool)


def test_marlin_deepep_pack_global_token_count():
    import tokenspeed_kernel.ops.moe._deep_ep.layout as deepep_layout

    experts, recv_m, hidden, top_k, block_m = 4, 24, 256, 2, 16
    counts = torch.tensor([5, 0, 17, 3], dtype=torch.int32, device=DEVICE)
    recv_x = torch.randn(experts, recv_m, hidden, device=DEVICE, dtype=torch.bfloat16)

    def run(tokens):
        packed, sorted_ids, _, _, offsets = deepep_layout.pack_recv_rows(
            recv_x, counts, tokens, top_k, block_m
        )
        capacity = deepep_layout.compact_row_capacity(
            tokens, top_k, experts, recv_m, block_m
        )
        assert packed.shape[0] == capacity
        for expert, count in enumerate(counts.tolist()):
            start = int(offsets[expert])
            live = packed[start : start + count]
            torch.testing.assert_close(live, recv_x[expert, :count], rtol=0, atol=0)
            padding = sorted_ids[start + count : start + -(-count // block_m) * block_m]
            assert (padding == capacity).all()
        return capacity

    run(13)
    with assert_no_triton_compile(
        deepep_layout._layout_kernel, deepep_layout._pack_kernel
    ):
        capacities = {run(tokens) for tokens in range(14, 41)}
    # The sweep must cross several capacities, each a compile while it was constexpr.
    assert len(capacities) >= 4
