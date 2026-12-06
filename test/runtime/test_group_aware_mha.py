"""Group routing over real MHA leaves.

The MHA leaf no longer routes cache groups — the ``CacheGroupRouter`` owns
routing by ``layer.group_id`` and hands each ``MHAAttnBackend`` leaf its own
kernel-page table and write locations. These tests build a router over two
real MHA leaves at different kernel page sizes and pin: per-group table
isolation in the leaves' persistent buffers, write locations landing in the
layer's own group pages, and the unknown-group KeyError (the old sole-group
fallback is gone). Layer-side binding and its retention/visibility check
live in ``test_bind_cache_groups.py``.
"""

from __future__ import annotations

import os
import sys
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

FULL = "full_attention"
SWA = "sliding_attention"


def _layer(group_id, layer_id=0):
    return SimpleNamespace(group_id=group_id, layer_id=layer_id)


class TestRouterOverMhaLeavesTest:
    """A router with two real MHAAttnBackend leaves (P=4 and P=2)."""

    def setup_method(self):
        try:
            import torch

            from tokenspeed.runtime.layers.attention.backends.paged.mha import (
                MHAAttnBackend,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + tokenspeed_kernel: {exc}")
        self.torch = torch
        self.MHAAttnBackend = MHAAttnBackend

    def _leaf(self, kernel_page_size, draft_tokens=1, block_causal=False):
        torch = self.torch
        config = SimpleNamespace(
            device="cpu",
            dtype=torch.float16,
            is_draft=block_causal,
            speculative_num_draft_tokens=draft_tokens,
            context_len=24,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_mxfp8=False,
            draft_block_decode=block_causal,
            draft_block_causal=block_causal,
            max_bs=8,
            max_resident_requests=8,
            kernel_page_size=None,
        )
        spec = SimpleNamespace(
            num_attention_heads=8,
            num_kv_heads=8,
            attn_tp_size=1,
            head_dim=16,
            backend_name="mha",
            skip_softmax_threshold=0.0,
        )
        return self.MHAAttnBackend(config, spec, kernel_page_size=kernel_page_size)

    def _router(self, group_ids=(FULL, SWA), draft_tokens=1, block_causal=False):
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )

        page_sizes = {FULL: 4, SWA: 2}
        leaves = {
            gid: self._leaf(page_sizes[gid], draft_tokens, block_causal)
            for gid in group_ids
        }
        router = CacheGroupRouter(
            lambda gid, grain: leaves[gid],
            is_draft=block_causal,
            spec_num_tokens=draft_tokens,
            device="cpu",
            consumed_group_ids=None,
        )
        router.set_cache_pool(
            make_mha_pool_for_groups(
                tuple(
                    CacheGroupSpec(gid, "full_history", 4, 1, replayable=False)
                    for gid in group_ids
                ),
                device="cpu",
            )
        )
        router.init_cuda_graph_state(4)
        return router, leaves

    def _refresh(self, router, raw_by_group, seq_lens):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        bs = seq_lens.shape[0]
        router.refresh_decode_metadata(
            bs,
            bs,
            torch.arange(bs, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=raw_by_group,
        )

    def test_each_leaf_gets_its_own_groups_kernel_page_table(self):
        torch = self.torch
        router, leaves = self._router()
        self._refresh(
            router,
            {
                FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32),
                SWA: torch.tensor([[9, 8, 3]], dtype=torch.int32),
            },
            torch.tensor([9], dtype=torch.int32),
        )
        # FULL leaf runs at the raw grain (P=4, ratio 1): pages verbatim.
        assert (leaves[FULL].page_table_buf[0].tolist()) == ([5, 6, 7, 0, 0, 0])
        # SWA leaf runs at P=2 (ratio 2): raw page p -> kernel pages 2p, 2p+1
        # of ITS group's table — never the FULL group's pages.
        assert (leaves[SWA].page_table_buf[0].tolist()) == (
            [18, 19, 16, 17, 6, 7, 0, 0, 0, 0, 0, 0]
        )
        # Each leaf's decode metadata views its own buffer, not a shared one.
        assert (leaves[FULL].forward_decode_metadata.page_table.data_ptr()) != (
            leaves[SWA].forward_decode_metadata.page_table.data_ptr()
        )

    def test_write_locations_land_in_the_layers_own_group_pages(self):
        torch = self.torch
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        router, _ = self._router()
        self._refresh(
            router,
            {
                FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32),
                SWA: torch.tensor([[9, 8, 3]], dtype=torch.int32),
            },
            torch.tensor([9], dtype=torch.int32),
        )
        # pos 8, FULL (P=4): raw page 7 slot 0 -> 28 — inside FULL's pages.
        full_locs = router.write_locations(_layer(FULL), ForwardMode.DECODE)
        assert (full_locs.tolist()) == ([28])
        # pos 8, SWA (P=2): raw page 3 -> kernel page 6 slot 0 -> 12 — SWA's
        # own table, so the two groups disagree, proving no shared table.
        swa_locs = router.write_locations(_layer(SWA), ForwardMode.DECODE)
        assert (swa_locs.tolist()) == ([12])

    def test_verify_refresh_matches_each_leafs_own_refresh(self):
        # The router fills the verify leaves in one batched copy; a padding
        # row (seq_len 1) must still present the verify floor, as the leaf's
        # own refresh writes it.
        torch = self.torch
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        router, leaves = self._router(draft_tokens=4)
        seq_lens = torch.tensor([9, 1], dtype=torch.int32)
        router.refresh_decode_metadata(
            2,
            1,
            torch.arange(2, dtype=torch.int32),
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables={
                FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32),
                SWA: torch.tensor([[9, 8, 3]], dtype=torch.int32),
            },
        )
        for gid, page_size in ((FULL, 4), (SWA, 2)):
            own = self._leaf(page_size, draft_tokens=4)
            own.init_cuda_graph_state(4)
            own.refresh_decode_metadata(2, 1, seq_lens, router.stacks.table(gid, 2))
            assert leaves[gid].seq_lens_buf[:2].tolist() == [9, 4]
            assert torch.equal(leaves[gid].seq_lens_buf, own.seq_lens_buf)
            assert torch.equal(leaves[gid].page_table_buf, own.page_table_buf)
            metadata = leaves[gid].forward_decode_metadata
            assert metadata.seq_lens.data_ptr() == leaves[gid].seq_lens_buf.data_ptr()
            assert metadata.seq_lens.shape == (2,)

    def test_a_block_draft_replay_routes_only_its_page_table(self):
        # A block draft's live replay refresh only copies its one-entry table
        # (the graph re-derives the block lengths), so the router writes the
        # table and leaves the lengths alone, as the leaf's own refresh does;
        # an eager refresh is still the leaf's own.
        torch = self.torch
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        router, leaves = self._router((FULL,), draft_tokens=4, block_causal=True)
        leaf = leaves[FULL]
        own = self._leaf(4, draft_tokens=4, block_causal=True)
        own.init_cuda_graph_state(4)
        assert leaf.decode_buffer_targets(2) is None
        lengths, table = leaf.decode_buffer_targets(2, replay=True)
        assert table.data_ptr() == leaf.page_table_buf.data_ptr()
        assert lengths.data_ptr() != leaf.seq_lens_buf.data_ptr()
        seq_lens = torch.tensor([9, 1], dtype=torch.int32)
        for replay in (True, False):
            leaf.seq_lens_buf.fill_(77)
            own.seq_lens_buf.fill_(77)
            router.refresh_decode_metadata(
                2,
                1,
                torch.arange(2, dtype=torch.int32),
                seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables={FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32)},
                for_graph_replay=replay,
            )
            own.refresh_decode_metadata(
                2, 1, seq_lens, router.stacks.table(FULL, 2), for_graph_replay=replay
            )
            assert leaf.page_table_buf[0, :3].tolist() == [5, 6, 7]
            assert torch.equal(leaf.page_table_buf, own.page_table_buf)
            assert torch.equal(leaf.seq_lens_buf, own.seq_lens_buf)
            assert leaf.seq_lens_buf[:2].tolist() == ([77, 77] if replay else [9, 4])
            metadata = leaf.forward_decode_metadata
            assert metadata.page_table.data_ptr() == leaf.page_table_buf.data_ptr()

    def test_unknown_group_id_raises_even_with_a_sole_leaf(self):
        # The old single-group fallback (empty/unknown group_id -> the only
        # entry) is gone: the router indexes leaves by group_id, full stop.
        torch = self.torch
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        router, _ = self._router(group_ids=(FULL,))
        self._refresh(
            router,
            {FULL: torch.tensor([[5, 6, 7]], dtype=torch.int32)},
            torch.tensor([9], dtype=torch.int32),
        )
        with pytest.raises((KeyError), match=("names cache group 'nope'")):
            router.write_locations(_layer("nope"), ForwardMode.DECODE)
        with pytest.raises((KeyError), match=("names cache group ''")):
            router.write_locations(_layer(""), ForwardMode.DECODE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
