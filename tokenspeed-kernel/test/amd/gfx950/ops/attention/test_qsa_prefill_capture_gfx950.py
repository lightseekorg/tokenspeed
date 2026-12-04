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

"""GFX950 QSA prefill under a CUDA graph captured at a fixed row count."""

from __future__ import annotations

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.qsa import (  # noqa: E402
    qsa_prefill_capturable,
    qsa_sparse_attention,
    qwen4_exp_qsa_block_topk,
)
from tokenspeed_kernel.ops.attention.qsa.triton import (  # noqa: E402
    qwen4_exp_qsa_prepare_metadata,
    qwen4_exp_qsa_selected_slots,
)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qwen4_geometry_is_capturable(kv_dtype: torch.dtype) -> None:
    assert qsa_prefill_capturable(
        torch.bfloat16,
        kv_dtype,
        torch.bfloat16,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        value_head_dim=256,
    )


def test_head_dims_without_a_device_bounded_kernel_are_not_capturable() -> None:
    # The Gluon sparse attention serves 128 and 256; others fall back.
    assert not qsa_prefill_capturable(
        torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=96,
        value_head_dim=96,
    )


def test_captured_selection_and_attention_replay_any_live_rows() -> None:
    """One graph over a fixed row extent and full-width tables replays live
    batches of any request count and length, prefix included, as the
    unpadded calls on their own rows and tables compute; padding rows select
    no slot and attend to nothing."""
    device = "cuda"
    torch.manual_seed(0)
    rows, max_requests, ratio, compressed_rows = 96, 4, 4, 64
    page_tokens = compressed_rows * ratio  # one compressed page per 256 tokens
    # Up to twelve 64-token pages per request, page 0 unused.
    full_pages, full_page_size, request_pages = 1 + 4 * 12, 64, 12
    heads, kv_heads, head_dim, index_heads, index_dim = 16, 2, 128, 4, 128
    block_topk, token_topk = 64, 256
    pages = 1 + 2 * 4
    key_cache = torch.randn(
        pages * compressed_rows, 1, index_dim, device=device, dtype=torch.bfloat16
    )
    k_cache = torch.randn(
        full_pages * full_page_size, kv_heads, head_dim, device=device
    ).to(torch.bfloat16)
    v_cache = torch.randn_like(k_cache)
    qsa_table = torch.zeros(max_requests, 4, device=device, dtype=torch.int32)
    full_table = torch.zeros(max_requests, full_pages, device=device, dtype=torch.int32)
    seq_lens = torch.zeros(max_requests, device=device, dtype=torch.int32)
    lengths = torch.zeros(max_requests, device=device, dtype=torch.int32)
    fixed = tuple(
        torch.empty(rows, device=device, dtype=dtype)
        for dtype in (torch.int64, torch.int32, torch.int64, torch.int64, torch.int32)
    )
    index_q = torch.zeros(
        rows, index_heads, index_dim, device=device, dtype=torch.bfloat16
    )
    q = torch.zeros(rows, heads, head_dim, device=device, dtype=torch.bfloat16)

    def layout(batch: list[tuple[int, int]], out=None):
        """Rows of ``(prefix, new tokens)`` requests at their own pages."""
        bs = len(batch)
        qsa_table.zero_()
        full_table.zero_()
        for r, (prefix, new) in enumerate(batch):
            total = prefix + new
            qsa_table[r, : -(-total // page_tokens)] = torch.arange(
                1 + 2 * r, 1 + 2 * r + -(-total // page_tokens)
            )
            first = 1 + request_pages * r
            full_table[r, : -(-total // full_page_size)] = torch.arange(
                first, first + -(-total // full_page_size)
            )
            seq_lens[r] = total
            lengths[r] = new
        live = sum(new for _, new in batch)
        return qwen4_exp_qsa_prepare_metadata(
            seq_lens[:bs],
            lengths[:bs],
            rows if out is not None else live,
            qsa_table[:bs],
            page_tokens,
            qsa_table[:bs],
            compressed_rows,
            ratio,
            enable_pdl=False,
            out=out,
        )

    def select_and_attend(index_query, query, metadata, table_rows):
        logical, requests, _, _, complete = metadata
        blocks = qwen4_exp_qsa_block_topk(
            index_query,
            key_cache,
            qsa_table[:table_rows],
            requests,
            complete,
            page_size=compressed_rows,
            block_topk=block_topk,
            queries_per_request=None,
            max_partial_bytes=32 << 20,
            path="auto",
            max_logits_bytes=256 << 20,
            enable_pdl=False,
            solution=None,
            override=None,
        )
        slots = qwen4_exp_qsa_selected_slots(
            blocks,
            complete,
            logical,
            requests,
            full_table[:table_rows],
            full_page_size,
            ratio,
            token_topk,
            enable_pdl=False,
        )
        out = qsa_sparse_attention(
            query,
            k_cache,
            v_cache,
            slots,
            scale=head_dim**-0.5,
            max_seqlen_q=None,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
            override=None,
            solution=None,
            sparse_metadata=None,
        )
        return slots, out

    # Capture over a dummy batch that fills the extent.
    layout([(0, rows // max_requests)] * max_requests, out=fixed)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select_and_attend(index_q, q, fixed, max_requests)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_slots, captured_out = select_and_attend(
            index_q, q, fixed, max_requests
        )

    for batch in ([(0, 90)], [(300, 7), (0, 33)], [(5, 1), (700, 20), (0, 3), (64, 9)]):
        live = sum(new for _, new in batch)
        index_q.normal_()
        q.normal_()
        expected_slots, expected_out = select_and_attend(
            index_q[:live], q[:live], layout(batch), len(batch)
        )
        layout(batch, out=fixed)
        graph.replay()
        torch.cuda.synchronize()
        # The selection is a set: compare each row's sorted valid slots.
        assert torch.equal(
            captured_slots[:live].sort(dim=1).values,
            expected_slots.sort(dim=1).values,
        )
        torch.testing.assert_close(
            captured_out[:live], expected_out, rtol=1e-2, atol=1e-2
        )
        assert bool((captured_slots[live:] <= 0).all())
        assert torch.count_nonzero(captured_out[live:]) == 0
