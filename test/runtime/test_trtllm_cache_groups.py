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

"""TRTLLM MHA leaf metadata under the unified decode path.

The trtllm backend is now a pure ``PagedAttentionBackend`` leaf: the router
owns group routing and write locations, and the leaf owns only its
kernel-facing metadata. What is left to pin here is trtllm-specific: the
two metadata slots (decode vs verify) and which one a refresh publishes,
the verify slot's clamped ``spec_cache_seqlens_buf`` (padded rows replay at
seq_len 1 and would hit an empty causal span -> NaN), pointer stability of
the per-bs views, and the DFLASH block-decode row expansion. Group-routing
coverage lives in test_cache_group_router.py.
"""

from __future__ import annotations

import os
import sys

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="runtime-1gpu")


def _import_backend():
    from tokenspeed.runtime.layers.attention.backends.paged.trtllm import (
        TRTLLMMHAAttnBackend,
    )

    return TRTLLMMHAAttnBackend


class TestTRTLLMLeafMetadataTest:
    def setup_method(self):
        try:
            self.Backend = _import_backend()
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + tokenspeed_kernel: {exc}")
        import torch

        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        self.torch = torch
        self.ForwardMode = ForwardMode

    def _leaf(
        self,
        *,
        draft_causal: bool | None,
        page_size=64,
        max_num_pages=8,
        spec_num_tokens=1,
        max_bs=4,
    ):
        from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
        from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

        spec = MHAConfig(
            backend_name="trtllm",
            num_attention_heads=8,
            num_kv_heads=8,
            head_dim=128,
            attn_tp_size=1,
        )
        config = AttnConfig(
            device="cpu",
            dtype=self.torch.bfloat16,
            kv_cache_dtype=self.torch.bfloat16,
            kv_cache_quant_method="none",
            context_len=page_size * max_num_pages,
            max_bs=max_bs,
            max_resident_requests=max_bs,
            speculative_num_draft_tokens=spec_num_tokens,
            is_draft=draft_causal is not None,
            draft_block_decode=draft_causal is not None,
            draft_block_causal=draft_causal is True,
            components=(spec,),
        )
        b = self.Backend(config, spec, kernel_page_size=page_size)
        b.init_cuda_graph_state(max_bs)
        return b

    def test_plain_decode_publishes_the_single_token_slot(self):
        torch = self.torch
        b = self._leaf(draft_causal=None)
        seq_lens = torch.tensor([65, 3], dtype=torch.int32)
        page_table = torch.tensor(
            [[11, 12, 0, 0, 0, 0, 0, 0], [13, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.int32,
        )
        b.refresh_decode_metadata(2, 2, seq_lens, page_table)
        meta = b.forward_decode_metadata
        assert (meta.cache_seqlens_int32.tolist()) == ([65, 3])
        assert (meta.max_seq_len_q) == (1)
        assert (meta.cu_seqlens_q.tolist()) == ([0, 1, 2])
        # The metadata views the persistent buffers the graph records.
        assert (meta.page_table.data_ptr()) == (b.page_table_buf.data_ptr())
        assert (meta.cache_seqlens_int32.data_ptr()) == (b.seq_lens_buf.data_ptr())
        # Without speculation the verify slot stays untouched.
        assert (b.forward_prefill_metadata) is None

    def test_verify_slot_clamps_padded_rows_to_spec_floor(self):
        torch = self.torch
        b = self._leaf(draft_causal=None, spec_num_tokens=4)
        seq_lens = torch.tensor([65, 1], dtype=torch.int32)  # row 1 is padding
        page_table = torch.zeros((2, 8), dtype=torch.int32)
        b.refresh_decode_metadata(2, 1, seq_lens, page_table, for_graph_replay=True)
        # The decode slot keeps the raw lengths...
        assert (b.forward_decode_metadata.cache_seqlens_int32.tolist()) == ([65, 1])
        # ...while the verify slot reads the clamped buffer: q_len=4 against
        # seq_len 1 would be an empty causal span (NaN), so >= spec.
        meta = b.forward_prefill_metadata
        assert (meta.cache_seqlens_int32.data_ptr()) == (
            b.spec_cache_seqlens_buf.data_ptr()
        )
        assert (meta.cache_seqlens_int32.tolist()) == ([65, 4])
        assert (meta.max_seq_len_q) == (4)
        assert (meta.cu_seqlens_q.tolist()) == ([0, 4, 8])
        assert (meta.page_table.data_ptr()) == (b.page_table_buf.data_ptr())

    def test_per_bs_views_are_pointer_stable_across_refreshes(self):
        torch = self.torch
        b = self._leaf(draft_causal=None, spec_num_tokens=4)
        seq_lens = torch.tensor([65, 3], dtype=torch.int32)
        page_table = torch.zeros((2, 8), dtype=torch.int32)
        b.refresh_decode_metadata(2, 2, seq_lens, page_table)
        decode_first = b.forward_decode_metadata
        verify_first = b.forward_prefill_metadata
        b.refresh_decode_metadata(
            2,
            1,
            torch.tensor([66, 1], dtype=torch.int32),
            page_table,
            for_graph_replay=True,
        )
        # Same objects, same tensors — a captured graph replays through them.
        assert (b.forward_decode_metadata) is (decode_first)
        assert (b.forward_prefill_metadata) is (verify_first)
        assert (decode_first.cache_seqlens_int32.tolist()) == ([66, 1])
        assert (verify_first.cache_seqlens_int32.tolist()) == ([66, 4])
        # The capture seeding is the same idle refresh over the same views.
        b.init_forward_metadata_capture_cuda_graph(
            2, torch.ones(2, dtype=torch.int32), page_table
        )
        assert (b.forward_decode_metadata) is (decode_first)

    @pytest.mark.parametrize("causal", [False, True])
    def test_block_decode_packs_queries_with_the_declared_mask(self, causal):
        torch = self.torch
        spec = 4
        b = self._leaf(spec_num_tokens=spec, draft_causal=causal, max_bs=2)
        assert b.block_decode_active
        entries = 1 if causal else spec
        width = spec if causal else 1
        assert b.page_table_buf.shape[0] == 2 * entries
        page_table = torch.tensor(
            [[11, 12, 0, 0, 0, 0, 0, 0], [13, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.int32,
        )
        block_ends = torch.tensor([66, 2], dtype=torch.int32)
        b.refresh_decode_metadata(2, 2, block_ends, page_table)
        meta = b.forward_decode_metadata
        torch.testing.assert_close(
            meta.page_table, page_table.repeat_interleave(entries, dim=0)
        )
        # Causal queries share one entry. A bidirectional block puts each query
        # in its own entry at the same block-end length (clamped to >= spec).
        assert meta.cache_seqlens_int32.tolist() == [66] * entries + [4] * entries
        assert meta.max_seq_len_q == width
        assert meta.cu_seqlens_q.tolist() == list(range(0, 2 * spec + 1, width))
        # The drafter's in-graph rewrite lands in the same buffer.
        b.fill_block_decode_seq_lens(2, torch.tensor([70, 8], dtype=torch.int32))
        assert meta.cache_seqlens_int32.tolist() == [70] * entries + [8] * entries

    def test_extend_metadata_reads_the_router_expanded_table(self):
        torch = self.torch
        b = self._leaf(draft_causal=None)
        seq_lens = torch.tensor([66], dtype=torch.int32)
        page_table = torch.tensor([[5, 6, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
        b.init_forward_metadata(
            1,
            1,
            seq_lens,
            page_table,
            self.ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor([2], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([2], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([64], dtype=torch.int32),
            extend_prefix_lens_cpu=torch.tensor([64], dtype=torch.int32),
            extend_with_prefix=True,
            query_shard=None,
            page_table_cpu=None,
        )
        meta = b.forward_prefill_metadata
        assert (meta.page_table.tolist()) == (page_table.tolist())
        assert (meta.cache_seqlens_int32.tolist()) == ([66])
        assert (meta.cu_seqlens_k.tolist()) == ([0, 66])
        assert (meta.cu_seqlens_q.tolist()) == ([0, 2])
        assert (meta.max_seq_len_q) == (2)

    def test_decode_mode_init_is_a_contract_violation(self):
        torch = self.torch
        b = self._leaf(draft_causal=None)
        no_extends = torch.zeros(0, dtype=torch.int32)
        with pytest.raises((RuntimeError), match=("refresh_decode_metadata")):
            b.init_forward_metadata(
                1,
                0,
                torch.ones(1, dtype=torch.int32),
                torch.zeros((1, 8), dtype=torch.int32),
                self.ForwardMode.DECODE,
                extend_seq_lens=no_extends,
                extend_seq_lens_cpu=no_extends,
                extend_prefix_lens=no_extends,
                extend_prefix_lens_cpu=no_extends,
                extend_with_prefix=False,
                query_shard=None,
                page_table_cpu=None,
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
