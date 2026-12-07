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

"""The Qwen4-Exp decode monokernel seam packs layers through the kernel's own
prepare: ``prepare_monokernel`` builds the tensors from a layer's modules,
and the kernel derives the layer's dimensions from them. Layers at
Qwen3.8-Flash-Next's dimensions with BF16 experts (as its MTP draft layer
holds them). gfx950 only."""

from __future__ import annotations

import functools
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.layers.dense import unquant  # noqa: E402
from tokenspeed.runtime.models import qwen4_exp_monokernel as seam  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="the Qwen4-Exp decode monokernels are gfx950 kernels",
)

# Qwen3.8-Flash-Next: hidden, hyper-connection low rank, experts, top-k,
# expert intermediate, Gated DeltaNet key / value heads (of 128), attention
# heads / KV heads (of 256), the rotary cache's positions, and the indexer's
# compression and top-k blocks (a 2048-token budget over blocks of 4).
HIDDEN, LOWRANK, EXPERTS, TOP_K, INTER = 2560, 320, 512, 10, 640
KEY_HEADS, VALUE_HEADS, HEADS, KV_HEADS = 16, 48, 24, 2
MAX_POSITIONS, COMPRESS, TOPK_BLOCKS = 262144, 4, 512
WIDTH = 4 * HIDDEN
QKV = (2 * KEY_HEADS + VALUE_HEADS) * 128
VALUE = VALUE_HEADS * 128


def _weight(*shape, scale=0.02, dtype=torch.bfloat16) -> torch.nn.Parameter:
    return torch.nn.Parameter(
        (torch.randn(*shape, device="cuda") * scale).to(dtype), requires_grad=False
    )


def _module(**params) -> torch.nn.Module:
    module = torch.nn.Module()
    for name, value in params.items():
        module.register_parameter(name, value)
    return module


def _linear(rows: int, cols: int) -> torch.nn.Module:
    """A BF16 linear layer as TokenSpeed holds it."""
    layer = torch.nn.Module()
    layer.quant_method = unquant.UnquantizedLinearMethod()
    with torch.device("cuda"):
        layer.quant_method.create_weights(
            layer, cols, [rows], cols, rows, torch.bfloat16, weight_loader=None
        )
    layer.weight.data.normal_(0, 0.02)
    return layer


def _hyper_connection() -> types.SimpleNamespace:
    """A ``GatedResidualSimple``: its injection rows padded to 8."""
    return types.SimpleNamespace(
        hc_norm=_module(weight=_weight(WIDTH, scale=0.1)),
        mix_inject_proj=_module(weight=_weight(LOWRANK + 8, WIDTH)),
        input_mix_weight_up=_module(weight=_weight(WIDTH, LOWRANK)),
    )


@functools.cache
def _experts() -> torch.nn.Module:
    """BF16 routed experts on the precomputed BF16 MoE apply (about 5 GB)."""
    experts = _module(
        w13_weight=_weight(EXPERTS, 2 * INTER, HIDDEN),
        w2_weight=_weight(EXPERTS, HIDDEN, INTER),
    )
    experts.plan = {"apply_kernel_name": "gluon_bf16_precomputed_moe_apply"}
    return experts


def _layer(**attrs) -> types.SimpleNamespace:
    """A decoder layer's modules as the seam reads them: a sparse MoE with a
    shared expert, attention TP 1, no expert parallelism."""
    mlp = types.SimpleNamespace(
        experts=_experts(),
        gate=_module(weight=_weight(EXPERTS, HIDDEN)),
        shared_expert_gate=_module(weight=_weight(1, HIDDEN)),
        shared_expert=types.SimpleNamespace(
            gate_up_proj=_linear(2 * INTER, HIDDEN),
            down_proj=_linear(HIDDEN, INTER),
        ),
        topk=types.SimpleNamespace(topk_config=types.SimpleNamespace(top_k=TOP_K)),
    )
    return types.SimpleNamespace(
        is_moe=True,
        mlp=mlp,
        mapping=types.SimpleNamespace(
            attn=types.SimpleNamespace(tp_size=1),
            moe=types.SimpleNamespace(world_size=1),
        ),
        attn_hyper_connection=_hyper_connection(),
        mlp_hyper_connection=_hyper_connection(),
        fused=None,
        **attrs,
    )


def _recording(monkeypatch, name: str) -> list[dict]:
    """The tensors the seam passes to the kernel's ``name`` prepare op, which
    still runs."""
    calls = []
    prepare = getattr(seam, name)

    def record(*, tensors, **kwargs):
        calls.append(tensors)
        return prepare(tensors=tensors, **kwargs)

    monkeypatch.setattr(seam, name, record)
    return calls


def test_a_gated_deltanet_layer_packs_at_its_dimensions(monkeypatch) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import DeltaDims
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.weights import (
        delta_dims,
    )

    calls = _recording(monkeypatch, "prepare_qwen4_exp_delta_layer")
    layer = _layer(
        linear_attn=types.SimpleNamespace(
            _split_in_proj=False,
            in_proj_qkvzba=_linear(QKV + VALUE + 2 * VALUE_HEADS, HIDDEN),
            out_proj=_linear(HIDDEN, VALUE),
            conv_weights=_weight(QKV, 4, scale=0.5),
            A_log=_weight(VALUE_HEADS, scale=0.5, dtype=torch.float32),
            dt_bias=_weight(VALUE_HEADS, scale=0.5, dtype=torch.float32),
            norm=_module(weight=_weight(128, scale=0.1)),
        ),
        ple=None,
    )
    seam.DeltaMonokernelLayer.prepare_monokernel(layer, None)
    assert layer.fused is not None
    (tensors,) = calls
    dims, reasons = delta_dims(tensors)
    assert reasons == []
    assert dims == DeltaDims(
        hidden=HIDDEN,
        lowrank=LOWRANK,
        experts=EXPERTS,
        top_k=TOP_K,
        inter=INTER,
        key_heads=KEY_HEADS,
        value_heads=VALUE_HEADS,
    )


def test_a_qsa_layer_packs_at_its_dimensions(monkeypatch) -> None:
    """The top-k, the indexer's selection and the rotary cache's positions
    come from the layer's modules: the kernel cannot read them from the
    weights."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.dims import QsaDims
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.qwen4_exp.weights import (
        qsa_dims,
    )

    calls = _recording(monkeypatch, "prepare_qwen4_exp_qsa_layer")
    layer = _layer(
        indexer=types.SimpleNamespace(
            index_qk_proj=_linear(640, HIDDEN),
            q_layernorm=_module(weight=_weight(128, scale=0.1)),
            k_layernorm=_module(weight=_weight(128, scale=0.1)),
            compress_ratio=COMPRESS,
            block_topk=TOPK_BLOCKS,
        ),
        attn_output_gate=True,
        rotary_emb=types.SimpleNamespace(
            cos_sin_cache=torch.zeros(MAX_POSITIONS, 64, device="cuda")
        ),
        qkv_proj=_linear((2 * HEADS + 2 * KV_HEADS) * 256, HIDDEN),
        o_proj=_linear(HIDDEN, HEADS * 256),
        q_norm=_module(weight=_weight(256, scale=0.1)),
        k_norm=_module(weight=_weight(256, scale=0.1)),
        folds_final_mixer=False,
    )
    seam.QSAMonokernelLayer.prepare_monokernel(layer, None)
    assert layer.fused is not None
    (tensors,) = calls
    assert (
        tensors["index_compress"],
        tensors["index_topk_blocks"],
        tensors["index_max_positions"],
    ) == (COMPRESS, TOPK_BLOCKS, MAX_POSITIONS)
    dims, reasons = qsa_dims(tensors)
    assert reasons == []
    assert dims == QsaDims(
        hidden=HIDDEN,
        lowrank=LOWRANK,
        experts=EXPERTS,
        top_k=TOP_K,
        inter=INTER,
        heads=HEADS,
        kv_heads=KV_HEADS,
        max_blocks=QsaDims.blocks_of(MAX_POSITIONS),
    )
