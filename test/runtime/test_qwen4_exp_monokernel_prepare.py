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

"""The Qwen4-Exp decode monokernel layers pack through the kernel's own
prepare: ``prepare_monokernel`` builds the tensors from the layer's modules,
and the kernel derives the layer's dimensions from them. The model's own
layer classes at Qwen3.8-Flash-Next's dimensions with BF16 experts (as its
MTP draft layer holds them) and unloaded weights. gfx950 only."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.configs import qwen4_exp_config  # noqa: E402
from tokenspeed.runtime.distributed import mapping  # noqa: E402
from tokenspeed.runtime.models import qwen4_exp  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="the Qwen4-Exp decode monokernels are gfx950 kernels",
)

# Qwen3.8-Flash-Next: hidden, hyper-connection low rank, experts, top-k,
# expert intermediate, Gated DeltaNet key / value heads (of 128), attention
# heads / KV heads (of 256), and the indexer's heads (of 128), token budget
# and compression (the top 512 blocks of 4 tokens).
HIDDEN, LOWRANK, EXPERTS, TOP_K, INTER = 2560, 320, 512, 10, 640
KEY_HEADS, VALUE_HEADS, HEADS, KV_HEADS = 16, 48, 24, 2
INDEX_HEADS, INDEX_BUDGET, INDEX_COMPRESS = 4, 2048, 4


@pytest.fixture(autouse=True)
def bf16_parameters() -> Iterator[None]:
    """The layers create their parameters in the default dtype, which the
    model loader sets to the checkpoint's BF16."""
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(default_dtype)


def _config(max_positions: int) -> qwen4_exp_config.Qwen4ExpTextConfig:
    """A Gated DeltaNet layer, then a QSA attention layer whose rotary cache
    holds ``max_positions`` positions. Every layer is a sparse MoE with a
    shared expert."""
    return qwen4_exp_config.Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=LOWRANK,
        num_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=INTER,
        shared_expert_intermediate_size=INTER,
        linear_num_key_heads=KEY_HEADS,
        linear_num_value_heads=VALUE_HEADS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=256,
        max_position_embeddings=max_positions,
        indexer_n_heads=INDEX_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=INDEX_BUDGET,
        indexer_compress_ratio=INDEX_COMPRESS,
    )


def _single_gpu() -> mapping.Mapping:
    return mapping.Mapping(rank=0, world_size=1)


def test_a_gated_deltanet_layer_packs_at_its_dimensions() -> None:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims

    with torch.device("cuda"):
        layer = qwen4_exp.Qwen4ExpMonokernelLinearDecoderLayer(
            _config(max_positions=262144),
            _single_gpu(),
            0,
            prefix="model.layers.0.linear_attn",
            enable_fp8_attn_proj=False,
        )
    assert layer.fused is None
    layer.prepare_monokernel(None)
    assert layer.fused.weights.dims == dims.DeltaDims(
        hidden=HIDDEN,
        lowrank=LOWRANK,
        experts=EXPERTS,
        top_k=TOP_K,
        inter=INTER,
        key_heads=KEY_HEADS,
        value_heads=VALUE_HEADS,
    )


@pytest.mark.parametrize("max_positions", [262144, 1048576])
def test_a_qsa_layer_packs_at_its_dimensions(max_positions: int) -> None:
    """The top-k, the indexer's selection and the rotary cache's positions
    come from the layer's modules: the kernel cannot read them from the
    weights. It packs only the selection it runs (the top 512 blocks of 4
    tokens) and sizes its block scores for the positions."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp import dims

    with torch.device("cuda"):
        layer = qwen4_exp.Qwen4ExpMonokernelAttentionDecoderLayer(
            _config(max_positions),
            _single_gpu(),
            1,
            prefix="model.layers.1.self_attn",
            enable_fp8_attn_proj=False,
        )
    assert layer.fused is None
    layer.prepare_monokernel(None)
    assert not layer.folds_final_mixer
    assert layer.fused.weights.dims == dims.QsaDims(
        hidden=HIDDEN,
        lowrank=LOWRANK,
        experts=EXPERTS,
        top_k=TOP_K,
        inter=INTER,
        heads=HEADS,
        kv_heads=KV_HEADS,
        # Both contexts are whole groups of the kernel's selection chunks.
        max_blocks=max_positions // INDEX_COMPRESS,
    )
