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

"""MHA pools always publish their scheduler cache groups."""

from __future__ import annotations

import os
import sys

import pytest

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

GPT_OSS_LAYER_TYPES = (
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "full_attention",
)


class TestMHAPoolGroupPublicationTest:
    """Constructs a real (tiny, CPU) MHATokenToKVPool; skips without deps."""

    def setup_method(self):
        try:
            import torch

            from tokenspeed.runtime.layers.attention.kv_cache.mha import (
                MHATokenToKVPool,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            pytest.skip(f"needs torch + tokenspeed_kernel: {exc}")
        self.torch = torch
        self.MHATokenToKVPool = MHATokenToKVPool

    def _pool(self, **overrides):
        from test.runtime.cache_pool_test_utils import make_mha_memory_plan

        kwargs = {
            "size": 32,
            "dtype": self.torch.bfloat16,
            "head_num": 1,
            "head_dim": 8,
            "layer_num": 2,
            "device": "cpu",
            "enable_memory_saver": False,
            "prefix_granularity": 16,
            "rank": 0,
        }
        kwargs.update(overrides)
        from test.runtime.cache_pool_test_utils import make_layer_group_ids

        # Resolve the labels the way a recipe does: one per layer,
        # full-history when the test declares none.
        layer_types = (
            kwargs.get("layer_types") or ("full_attention",) * kwargs["layer_num"]
        )
        plan = make_mha_memory_plan(
            size=kwargs["size"],
            prefix_granularity=kwargs["prefix_granularity"],
            layer_num=kwargs["layer_num"],
            kv_heads=kwargs["head_num"],
            head_dim=kwargs["head_dim"],
            dtype=kwargs["dtype"],
            layer_types=layer_types,
            sliding_window_tokens=kwargs.get("sliding_window_tokens"),
        )
        group_ids = make_layer_group_ids(
            layer_num=kwargs["layer_num"],
            layer_types=layer_types,
            sliding_window_tokens=kwargs.get("sliding_window_tokens"),
        )
        from test.runtime.cache_pool_test_utils import specs_for_layers

        kwargs.setdefault(
            "cache_group_specs",
            specs_for_layers(
                layer_types=layer_types,
                group_ids=group_ids,
                sliding_window_tokens=kwargs.get("sliding_window_tokens"),
                prefix_granularity=kwargs["prefix_granularity"],
            ),
        )
        kwargs.pop("sliding_window_tokens", None)
        device = kwargs.pop("device")
        for owned_by_arena in ("size", "prefix_granularity", "enable_memory_saver"):
            kwargs.pop(owned_by_arena, None)
        kwargs.pop("layer_types", None)
        from test.runtime.cache_pool_test_utils import make_pool

        _, pool = make_pool(self.MHATokenToKVPool, plan, device=device, **kwargs)
        return pool

    def test_plain_no_spec_publishes_single_full_group(self):
        # The scheduler allocates pages only through configured groups, so
        # plain models keep one full-history group published.
        pool = self._pool()
        assert (len(pool.arena.cache_group_specs)) == (1)
        spec = pool.arena.cache_group_specs[0]
        assert (spec.group_id) == ("full_attention")
        assert (spec.attn_kind) == ("full_history")
        assert ("full_attention") in (pool.arena.cache_group_page_counts)
        assert (pool.arena.buffer) is not None
        assert (pool.k_buffer[0].untyped_storage().data_ptr()) == (
            pool.arena.buffer.untyped_storage().data_ptr()
        )

    def test_hybrid_no_spec_publishes_two_groups(self):
        # layer_num must match len(layer_types): the M12 slab layout's
        # pairing-completeness assert cross-checks them.
        pool = self._pool(
            layer_types=GPT_OSS_LAYER_TYPES,
            sliding_window_tokens=128,
            layer_num=len(GPT_OSS_LAYER_TYPES),
        )
        assert ({s.group_id for s in pool.arena.cache_group_specs}) == (
            {"full_attention", "sliding_attention"}
        )
        assert (set(pool.arena.cache_group_page_counts)) == (
            {"full_attention", "sliding_attention"}
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
