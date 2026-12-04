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

"""A one-layer GDN backend over a real cache pool, for verify-path tests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from test.runtime.cache_pool_test_utils import one_group
from test.runtime.test_gdn_state_paging import _mamba_config_pair
from test.runtime.test_qwen35_gdn_replay import _tree_verify_inputs

import torch

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_mha import (
    HybridMHATokenToKVPool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    cache_dtype_name,
    pack,
)

_BATCH = 2
_HEADS = 2


@dataclass
class VerifyCase:
    backend: GdnAttnBackend
    pool: HybridMHATokenToKVPool
    inputs: dict[str, torch.Tensor]
    tokens: int
    head_dim: int
    value_head_dim: int
    vheads: int
    parents: list[list[int]] | None

    @property
    def state(self):
        return self.pool.get_component(0, "recurrent_state")

    def refresh(self, *, actual_bs, read_pages, for_graph_replay):
        self.backend.refresh_decode_metadata(
            _BATCH,
            actual_bs,
            torch.arange(_BATCH, device="cuda", dtype=torch.int32),
            torch.full((_BATCH,), self.tokens + 4, device="cuda", dtype=torch.int32),
            forward_mode=ForwardMode.DECODE,
            for_graph_replay=for_graph_replay,
            block_tables={
                "linear_attention": torch.tensor(
                    [[read_pages[0], 5], [read_pages[1], 6]],
                    device="cuda",
                    dtype=torch.int32,
                )
            },
        )

    def forward(self):
        return self.backend.forward_decode(
            None,
            None,
            None,
            layer=None,
            out_cache_loc=None,
            token_to_kv_pool=self.pool,
            bs=_BATCH,
            mixed_qkv=self.inputs["mixed_qkv"].clone(),
            conv_weights=self.inputs["conv_weights"],
            bias=None,
            activation="silu",
            key_dim=_HEADS * self.head_dim,
            value_dim=self.vheads * self.value_head_dim,
            attention_tp_size=1,
            head_k_dim=self.head_dim,
            head_v_dim=self.value_head_dim,
            a=self.inputs["a"],
            b=self.inputs["b"],
            A_log=self.inputs["A_log"],
            dt_bias=self.inputs["dt_bias"],
            layer_id=0,
            seq_len=_BATCH * self.tokens,
        )


def make_case(
    *,
    tokens,
    head_dim,
    value_head_dim,
    vheads,
    state_dtype,
    replay,
    tree,
    defer_recurrent_state,
):
    width = 2 * _HEADS * head_dim + vheads * value_head_dim
    group = one_group(
        "linear_attention",
        CacheFieldSpec("layer.0.conv", "conv", (width, 3), "bfloat16"),
        CacheFieldSpec(
            "layer.0.ssm",
            "ssm",
            (vheads, value_head_dim, head_dim),
            cache_dtype_name(state_dtype),
        ),
        attn_kind="state",
    )
    plan = pack((group,), prefix_granularity=64).bind(8)
    arena = CacheArena(plan, "cuda", cache_group_specs=(group[0],))
    pool = HybridMHATokenToKVPool(
        arena=arena,
        dtype=torch.bfloat16,
        head_num=_HEADS,
        head_dim=head_dim,
        layer_num=1,
        rank=0,
        layer_types=("linear_attention",),
    )
    generator = torch.Generator(device="cuda").manual_seed(8273)

    def rand(shape, dtype):
        return torch.randn(shape, device="cuda", generator=generator).to(dtype)

    conv = pool.get_component(0, "conv_state")
    state = pool.get_component(0, "recurrent_state")
    conv.copy_(rand(conv.shape, conv.dtype) * 0.02)
    state.copy_(rand(state.shape, state.dtype) * 0.02)
    conv[0].zero_()
    state[0].zero_()
    inputs = dict(
        mixed_qkv=rand((_BATCH * tokens, width), torch.bfloat16),
        a=rand((_BATCH * tokens, vheads), torch.bfloat16),
        b=rand((_BATCH * tokens, vheads), torch.bfloat16),
        conv_weights=rand((width, 4), torch.bfloat16) * 0.1,
        A_log=rand((vheads,), torch.float32) * 0.1,
        dt_bias=rand((vheads,), torch.float32) * 0.1,
    )
    config, spec = _mamba_config_pair(
        torch,
        heads=_HEADS,
        head_dim=head_dim,
        spec_tokens=tokens,
        max_bs=_BATCH,
        device="cuda",
        replay_ssm=replay,
        draft_tree=tree,
    )
    linear = replace(
        config.component(LinearAttnConfig),
        num_v_heads=vheads,
        head_v_dim=value_head_dim,
    )
    backend = GdnAttnBackend(
        replace(config, components=(spec, linear), max_resident_requests=8),
        spec,
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=defer_recurrent_state,
    )
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(_BATCH)
    backend.preallocate_verify_workspace(_BATCH, tokens)
    parents = None
    if tree:
        parents = [
            [-1] + [(i - 1) // 2 for i in range(1, tokens)],
            list(range(-1, tokens - 1)),
        ]
        backend.bind_tree_verify(_tree_verify_inputs(parents))
    return VerifyCase(
        backend, pool, inputs, tokens, head_dim, value_head_dim, vheads, parents
    )
