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

"""Qwen4-Exp EAGLE3/DFLASH taps: the attention input of layer ``i + 1``."""

import contextlib
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.numerics.torch.residual import (  # noqa: E402
    torch_hyperconnection_mix,
)
from transformers import PretrainedConfig  # noqa: E402

from tokenspeed.runtime.configs.qwen4_exp_config import (  # noqa: E402
    Qwen4ExpTextConfig,
)
from tokenspeed.runtime.distributed.comm_manager import CommManager  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.hyperconnection import (  # noqa: E402
    GatedResidualSimple,
    HyperConnectionConfig,
)
from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel  # noqa: E402
from tokenspeed.runtime.models.qwen4_exp import (  # noqa: E402
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpLinearDecoderLayer,
    Qwen4ExpModel,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
)

_requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)

HIDDEN = 128
HC_COUNT = 4
LOWRANK = 32
EPS = 1e-6
DTYPE = torch.bfloat16

# RadixArk/Qwen4-35B-A3B-Dflash2 config.json, as published.
_DFLASH2_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "intermediate_size": 6144,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 2048,
    "block_size": 8,
    "has_embed_tokens": False,
    "dflash_config": {
        "block_size": 8,
        "target_layer_ids": [19, 23, 27, 31, 35],
        "mask_token_id": 248077,
        "attention_mode": "gqa",
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    },
}


def _text_config(num_layers: int, **overrides) -> Qwen4ExpTextConfig:
    kwargs = {
        "vocab_size": 64,
        "hidden_size": HIDDEN,
        "intermediate_size": 2 * HIDDEN,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "layer_types": ["linear_attention", "full_attention"] * (num_layers // 2),
        "ple_layer_ids": [],
        "hc_count": HC_COUNT,
        "hc_lowrank": LOWRANK,
        "rms_norm_eps": EPS,
        "num_experts": None,
    }
    kwargs.update(overrides)
    return Qwen4ExpTextConfig(**kwargs)


@contextlib.contextmanager
def _model_dtype():
    """Build modules on the GPU in the model dtype, as model loading does."""
    default = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        with torch.device("cuda"):
            yield
    finally:
        torch.set_default_dtype(default)


def _load_hc(hc: GatedResidualSimple, generator: torch.Generator) -> dict:
    """Load random checkpoint tensors through the real loaders; return them."""
    wide = HC_COUNT * HIDDEN
    weights = {
        "norm": 0.1 * torch.randn(wide, generator=generator),
        "mix": torch.randn(LOWRANK, wide, generator=generator) / wide**0.5,
        "up": torch.randn(wide, LOWRANK, generator=generator) / LOWRANK**0.5,
        "inject": (
            torch.randn(HC_COUNT, wide, generator=generator) / wide**0.5
            if hc.use_combine
            else None
        ),
    }
    hc.hc_norm.weight.weight_loader(hc.hc_norm.weight, weights["norm"])
    proj = hc.mix_inject_proj.weight
    proj.weight_loader(proj, weights["mix"].to(DTYPE), "mix")
    if hc.use_combine:
        proj.weight_loader(proj, weights["inject"].to(DTYPE), "inject")
    up = hc.input_mix_weight_up.weight
    up.weight_loader(up, weights["up"].to(DTYPE))
    # The reference reads what the loaders stored, rounded to the model dtype.
    return {
        name: None if value is None else value.to("cuda", DTYPE).double()
        for name, value in weights.items()
    }


class _Mixer(nn.Module):
    """Stands in for the GDN / QSA mixer (they need a KV cache and a backend):
    a fixed projection that records the attention input it receives."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.inputs: list[torch.Tensor] = []

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.inputs.append(hidden_states.clone())
        return F.linear(hidden_states, self.weight)


def _init_layer(layer, config, layer_id, generator):
    nn.Module.__init__(layer)
    layer.config = config
    layer.layer_id = layer_id
    layer.is_moe = False
    layer.comm_manager = CommManager(
        mapping=Mapping(rank=0, world_size=1),
        layer_id=layer_id,
        is_moe=False,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    with _model_dtype():
        layer._init_qwen4_exp_extensions(
            config, Mapping(rank=0, world_size=1), layer_id, None, ""
        )
    layer.ref = {
        "attn": _load_hc(layer.attn_hyper_connection, generator),
        "mlp": _load_hc(layer.mlp_hyper_connection, generator),
    }
    weights = [
        torch.randn(HIDDEN, HIDDEN, generator=generator) / HIDDEN**0.5 for _ in range(2)
    ]
    layer.mixer = _Mixer(weights[0].to("cuda", DTYPE))
    layer.mlp = _Mixer(weights[1].to("cuda", DTYPE))
    layer.ref["mixer"] = layer.mixer.weight.double()
    layer.ref["mlp_proj"] = layer.mlp.weight.double()


class _LinearLayer(Qwen4ExpLinearDecoderLayer):
    def __init__(self, config, layer_id, generator):
        _init_layer(self, config, layer_id, generator)
        self.linear_attn = lambda hidden_states, _, ctx: self.mixer(hidden_states)


class _AttentionLayer(Qwen4ExpAttentionDecoderLayer):
    def __init__(self, config, layer_id, generator):
        _init_layer(self, config, layer_id, generator)
        self.indexer = None

    def self_attention(self, positions, hidden_states, ctx):
        return self.mixer(hidden_states)


def _model(num_layers: int, seed: int = 0) -> Qwen4ExpForCausalLM:
    """A Qwen4-Exp causal LM over real HC decoder layers with stand-in mixers."""
    generator = torch.Generator().manual_seed(seed)
    config = _text_config(num_layers)
    backbone = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(backbone)
    backbone.config = config
    backbone.hidden_size = HIDDEN
    backbone.layers = nn.ModuleList(
        [
            (_LinearLayer if i % 2 == 0 else _AttentionLayer)(config, i, generator)
            for i in range(num_layers)
        ]
    )
    backbone.monokernel_state = None
    backbone.layers_to_capture = set()
    backbone._dflash_capture_idx_map = {}
    with _model_dtype():
        backbone.hyper_connection_mixer = GatedResidualSimple(
            HyperConnectionConfig(
                hc_count=HC_COUNT,
                hidden_size=HIDDEN,
                hc_lowrank=LOWRANK,
                rms_norm_eps=EPS,
                params_dtype=DTYPE,
                hc_per_branch_norm=True,
            ),
            use_combine=False,
        )
    _load_hc(backbone.hyper_connection_mixer, generator)
    lm = object.__new__(Qwen4ExpForCausalLM)
    nn.Module.__init__(lm)
    lm.config = config
    lm.model = backbone
    return lm


def _reference_attention_inputs(lm, embeds: torch.Tensor) -> list[torch.Tensor]:
    """Each layer's attention input in FP64, from the checkpoint math:
    per-branch Gemma RMSNorm, the low-rank gated mean of the streams, and a
    ``2 * sigmoid`` gated injection of each sublayer output into every
    stream."""

    def norm(streams, weight):
        x = streams.unflatten(-1, (HC_COUNT, HIDDEN))
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
        return x.flatten(-2) * (1.0 + weight)

    def mix(streams, ref):
        projection = torch.cat([ref["mix"], ref["inject"]])
        return torch_hyperconnection_mix(
            norm(streams, ref["norm"]),
            projection,
            ref["up"],
            HC_COUNT,
            HIDDEN,
            LOWRANK,
            projection.shape[0],
            1.0 / HC_COUNT,
            True,
        )

    def inject(streams, output, logits):
        gated = output.unsqueeze(-2) * (2 * torch.sigmoid(logits)).unsqueeze(-1)
        return (streams.unflatten(-1, (HC_COUNT, HIDDEN)) + gated).flatten(-2)

    streams = embeds.double().repeat(1, HC_COUNT)
    inputs = []
    for layer in lm.model.layers:
        mixed, logits = mix(streams, layer.ref["attn"])
        inputs.append(mixed)
        streams = inject(streams, mixed @ layer.ref["mixer"].T, logits)
        mixed, logits = mix(streams, layer.ref["mlp"])
        streams = inject(streams, mixed @ layer.ref["mlp_proj"].T, logits)
    return inputs


class _RecordingSink:
    """A drafter's capture sink: records each tap as the target hands it over."""

    def __init__(self) -> None:
        self.taps: list[tuple[int, torch.Tensor]] = []

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        self.taps.append((capture_idx, hidden.clone()))


def _forward(lm, embeds: torch.Tensor, sink: _RecordingSink | None):
    rows = embeds.shape[0]
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        input_num_tokens=rows,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        target_capture_sink=sink,
    )
    positions = torch.arange(rows, device="cuda")
    input_ids = torch.zeros(rows, dtype=torch.long, device="cuda")
    return lm.model(input_ids, positions, ctx, input_embeds=embeds)


@_requires_cuda
@pytest.mark.parametrize("with_sink", [False, True])
def test_dflash_taps_are_the_next_layers_attention_input(with_sink: bool) -> None:
    lm = _model(num_layers=6)
    # Checkpoint ids name layer outputs; Qwen4 taps layer i + 1's attention input.
    lm.set_dflash_layers_to_capture([3, 0, 4])
    assert sorted(lm.model.layers_to_capture) == [1, 4, 5]

    embeds = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(1)).to(
        "cuda", DTYPE
    )
    sink = _RecordingSink() if with_sink else None
    hidden_states, taps = _forward(lm, embeds, sink)

    assert hidden_states.shape == (5, HIDDEN)
    assert len(taps) == 3
    reference = _reference_attention_inputs(lm, embeds)
    for tap, layer_id in zip(taps, (1, 4, 5), strict=True):
        assert tap.shape == (5, HIDDEN) and tap.dtype == DTYPE
        # Bit-identical to what the layer's mixer consumed ...
        assert torch.equal(tap, lm.model.layers[layer_id].mixer.inputs[-1])
        # ... and that input is the FP64 checkpoint math's attention input.
        torch.testing.assert_close(
            tap.double(), reference[layer_id], rtol=3e-2, atol=3e-2
        )
    if with_sink:
        # Handed over in ascending layer order, each as its layer produced it.
        assert [idx for idx, _ in sink.taps] == [0, 1, 2]
        for (_, handed), tap in zip(sink.taps, taps, strict=True):
            assert torch.equal(handed, tap)


@_requires_cuda
def test_without_taps_the_model_returns_the_mtp_hc_state() -> None:
    lm = _model(num_layers=2)
    embeds = torch.randn(3, HIDDEN).to("cuda", DTYPE)

    _, aux = _forward(lm, embeds, None)

    # The final mixer's residual streams, the MTP draft's HC-width input.
    assert len(aux) == 1 and aux[0].shape == (3, HC_COUNT * HIDDEN)


@pytest.mark.parametrize(
    "model_cls",
    [
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
        Qwen4MoeForCausalLM,
        Qwen4MoeForConditionalGeneration,
    ],
)
def test_the_dflash2_checkpoint_installs_its_taps_on_a_qwen4_target(model_cls):
    """The published Qwen4-35B-A3B DFlash2 config wires to a 40-layer target."""
    draft = object.__new__(DFlash2DraftModel)
    nn.Module.__init__(draft)
    draft.config = PretrainedConfig(**_DFLASH2_CONFIG)
    # Unquantized, without --decode-monokernel: no head copies to make.
    draft.monokernel_state = None
    draft.quant_config = None
    target = object.__new__(model_cls)
    nn.Module.__init__(target)
    target.model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(target.model)
    target.model.config = _text_config(40)
    target.model.layers = nn.ModuleList(nn.Identity() for _ in range(40))

    draft.configure_target(target, target.model.config)

    assert sorted(target.model.layers_to_capture) == [20, 24, 28, 32, 36]
    assert target.model._dflash_capture_idx_map == {
        20: 0,
        24: 1,
        28: 2,
        32: 3,
        36: 4,
    }


@pytest.mark.parametrize(
    "model_cls", [Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration]
)
def test_the_last_layer_has_no_tap(model_cls):
    target = object.__new__(model_cls)
    nn.Module.__init__(target)
    target.model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(target.model)
    target.model.config = _text_config(4)
    target.model.layers = nn.ModuleList(nn.Identity() for _ in range(4))

    with pytest.raises(ValueError, match=r"got ids \[3\]"):
        target.set_dflash_layers_to_capture([1, 3])
    with pytest.raises(ValueError, match=r"got ids \[3\]"):
        target.set_eagle3_layers_to_capture([1, 3])

    # Valid explicit EAGLE3 ids still shift onto the next layer's input.
    target.set_eagle3_layers_to_capture([0, 2])
    assert target.model.layers_to_capture == [1, 3]


@pytest.mark.parametrize(
    "model_cls", [Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration]
)
def test_capture_refuses_the_decode_monokernel(model_cls):
    target = object.__new__(model_cls)
    nn.Module.__init__(target)
    target.model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(target.model)
    target.model.config = _text_config(4, decode_monokernel=True)
    target.model.layers = nn.ModuleList(nn.Identity() for _ in range(4))

    with pytest.raises(NotImplementedError, match="--decode-monokernel"):
        target.set_dflash_layers_to_capture([1])
    with pytest.raises(NotImplementedError, match="--decode-monokernel"):
        target.set_eagle3_layers_to_capture([1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
