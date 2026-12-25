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
from functools import cached_property

from typing_extensions import override

from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import (
    CacheGroupDeclaration,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    OrdinaryRecipe,
    mla_layer_fields,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import CacheLayout
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    layer_group_ids,
)


class GlmLoopRecipe(OrdinaryRecipe):
    family = "glm_loop"

    def __init__(self, **kwargs) -> None:
        super().__init__(family=self.family, **kwargs)

    @cached_property
    def group_ids(self) -> tuple[str, ...]:
        return tuple(
            layer_group_ids(
                layer_types=self.layer_types,
                sliding_window_tokens=self.sliding_window_tokens,
            )
        )

    @override
    def groups(self) -> tuple[CacheGroupDeclaration, ...]:
        # KVP shards the history. A window stays whole on every rank, so the
        # merge with the shards' partials counts its keys once.
        return tuple(
            (
                (
                    replace(spec, shard_count=self.attn_config.kvp_size)
                    if spec.group_id == FULL_ATTENTION
                    else spec
                ),
                fields,
            )
            for spec, fields in super().groups()
        )

    def fields_for_layer(self, layer_id: int, group_id: str, occurrence: int):
        if group_id == FULL_ATTENTION:
            return super().fields_for_layer(layer_id, group_id, occurrence)
        # Repeat visits read the first visit's index selection.
        return mla_layer_fields(
            self.attn_config, self.prefix_granularity, layer_id, occurrence
        )

    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
        return self.parents_needed(layout, self.token_capacity(layout, max_lcm_blocks))

    def token_capacity(self, layout: CacheLayout, num_lcm_blocks: int) -> int:
        upper_bound = super().token_capacity(layout, num_lcm_blocks)
        return self._capacity_from_parents(
            layout, num_lcm_blocks, upper_bound=upper_bound
        )
