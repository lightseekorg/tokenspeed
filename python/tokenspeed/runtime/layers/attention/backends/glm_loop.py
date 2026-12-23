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

from dataclasses import replace

from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
from tokenspeed.runtime.layers.attention.backends.paged.mla import MLAAttnBackend
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.glm_loop import GlmLoopAttentionConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION


class GlmLoopCacheGroupRouter(CacheGroupRouter):
    def _sole_leaf(self, what: str):
        # The inherited GLM DSA calls use the full-history group. Repeat
        # visits address their own group through PagedAttention and group_view.
        return self.leaves[self.geometry.full_history_group_id]

    def forward_row_shard_prefill_pair(self, **kwargs):
        return self._sole_leaf(
            "forward_row_shard_prefill_pair"
        ).forward_row_shard_prefill_pair(**kwargs)


def create_glm_loop_router(
    config: AttnConfig, spec: GlmLoopAttentionConfig, backend_name: str | None
) -> GlmLoopCacheGroupRouter:
    def leaf_factory(group_id: str, block_granularity: int):
        if group_id == FULL_ATTENTION:
            leaf_cls, name = DSABackend, backend_name or spec.backend_name
        else:
            leaf_cls, name = MLAAttnBackend, "mla"
        page_size = leaf_cls.resolve_kernel_page_size(config, block_granularity)
        return leaf_cls(
            config, replace(spec, backend_name=name), kernel_page_size=page_size
        )

    return GlmLoopCacheGroupRouter(
        leaf_factory,
        is_draft=config.is_draft,
        spec_num_tokens=config.speculative_num_draft_tokens,
        device=config.device,
        consumed_group_ids=None,
    )
