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

"""Aux hidden-state capture under a deferred (fused) all-reduce."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

# CPU-only test scheduled in runtime-1gpu because it imports the full runtime.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed import comm_manager  # noqa: E402
from tokenspeed.runtime.distributed.comm_manager import CommManager  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.dense.fp8 import GroupFp8Rows  # noqa: E402
from tokenspeed.runtime.models.base import BaseTransformerModel  # noqa: E402
from tokenspeed.runtime.models.base.decoder_layer import (  # noqa: E402
    capture_layer_input,
)
from tokenspeed.runtime.models.deepseek_v3 import (  # noqa: E402
    DeepseekV3DecoderLayer,
    DeepseekV3ForCausalLM,
    DeepseekV3Model,
)
from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM  # noqa: E402
from tokenspeed.runtime.models.glm5 import (  # noqa: E402
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaForCausalLM,
)
from tokenspeed.runtime.models.glm_loop import (  # noqa: E402
    GlmLoopForConditionalGeneration,
)
from tokenspeed.runtime.models.gpt_oss import GptOssForCausalLM  # noqa: E402
from tokenspeed.runtime.models.llama import LlamaForCausalLM  # noqa: E402
from tokenspeed.runtime.models.longcat_flash import (  # noqa: E402
    LongcatFlashForCausalLM,
    _RuntimeLongcatDecoderLayer,
    _RuntimeLongcatModel,
)
from tokenspeed.runtime.models.muse_spark import (  # noqa: E402
    MuseSparkForConditionalGeneration,
    MuseSparkModel,
)
from tokenspeed.runtime.models.nemotron_h import NemotronHForCausalLM  # noqa: E402
from tokenspeed.runtime.models.qwen3 import Qwen3ForCausalLM  # noqa: E402
from tokenspeed.runtime.models.qwen3_5 import (  # noqa: E402
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5LinearDecoderLayer,
    Qwen3_5MoeForCausalLM,
)

TP = 2


class _DeferredReduceLayer:
    """A TP rank whose MLP output leaves the layer un-reduced: the next layer's
    opening add reduces it, as the fused all-reduce + norm does."""

    def __init__(self):
        comm = SimpleNamespace(
            gather_residual=lambda rows, ctx: rows,
            final_norm=lambda hidden, residual, ctx, norm: (hidden, None),
        )
        self.comm_manager = comm
        self.input_stream: torch.Tensor | None = None

    def __call__(self, positions, hidden_states, ctx, residual, aux_hidden_states=None):
        stream = hidden_states * TP + (0 if residual is None else residual)
        self.input_stream = stream.clone()
        capture_layer_input(self.comm_manager, stream, None, aux_hidden_states)
        partial = stream * 0.5
        # A later norm may update the residual in place; the capture must not see it.
        stream.mul_(0.25)
        return partial, stream


@pytest.mark.parametrize(
    "model_cls", [Qwen3_5ForCausalLM, DeepseekV3Model, _RuntimeLongcatModel]
)
def test_aux_capture_is_the_reduced_layer_input(model_cls):
    layers = [_DeferredReduceLayer() for _ in range(4)]
    # The backbone without its modules: the forward reads only these.
    model = object.__new__(model_cls)
    nn.Module.__init__(model)
    model.layers = layers
    model.layers_to_capture = [1, 3]
    model._dflash_capture_idx_map = {}
    model.norm = None
    x = torch.randn(3, 8)
    ctx = SimpleNamespace(
        target_capture_sink=None,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )

    _, aux = model.forward(
        torch.zeros(3, dtype=torch.long),
        None,
        ctx,
        input_embeds=x,
    )

    assert len(aux) == 2
    for got, layer in zip(aux, (layers[1], layers[3])):
        torch.testing.assert_close(got, layer.input_stream, rtol=0, atol=0)


class _RecordingSink:
    """A DFLASH capture sink that keeps what the target hands it."""

    def __init__(self) -> None:
        self.seen: list[tuple[int, torch.Tensor]] = []

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        self.seen.append((capture_idx, hidden.clone()))


@pytest.mark.parametrize(
    "model_cls", [Qwen3_5ForCausalLM, DeepseekV3Model, _RuntimeLongcatModel]
)
def test_an_armed_sink_receives_each_tap_in_concat_order(model_cls):
    layers = [_DeferredReduceLayer() for _ in range(4)]
    # The backbone without its modules: the forward reads only these.
    model = object.__new__(model_cls)
    nn.Module.__init__(model)
    model.layers = layers
    model.layers_to_capture = [1, 3]
    model._dflash_capture_idx_map = {1: 0, 3: 1}
    model.norm = None
    sink = _RecordingSink()
    ctx = SimpleNamespace(
        target_capture_sink=sink,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
    )

    _, aux = model.forward(
        torch.zeros(3, dtype=torch.long),
        None,
        ctx,
        input_embeds=torch.randn(3, 8),
    )

    assert [capture_idx for capture_idx, _ in sink.seen] == [0, 1]
    for (_, seen), tap in zip(sink.seen, aux):
        torch.testing.assert_close(seen, tap, rtol=0, atol=0)


class _PassThroughLastLayer:
    """Keep rows unchanged through the last layer and its final norm."""

    def __init__(self, comm: CommManager):
        comm.final_norm = lambda hidden, residual, ctx, norm: (hidden, residual)
        self.comm_manager = comm

    def __call__(self, positions, hidden_states, ctx, residual, aux_hidden_states=None):
        return hidden_states, hidden_states


_PEER_ROWS = torch.full((2, 8), 7.0)
_LAST_LAYER_LAYOUTS = pytest.mark.parametrize(
    "layer_id, prev_is_moe, is_moe",
    [(3, False, True), (3, True, False), (3, True, True), (0, False, True)],
)


def _last_layer_comm(monkeypatch, layer_id, prev_is_moe, is_moe):
    """Attention TP 2 x DP 2: dense TP 2 all-reduces, MoE EP 4 scatters rows."""
    mapping = Mapping(
        rank=0,
        world_size=4,
        attn_tp_size=2,
        attn_dp_size=2,
        dense_tp_size=2,
        moe_tp_size=1,
        moe_ep_size=4,
    )
    comm = CommManager(
        mapping, layer_id, is_moe, prev_is_moe, False, query_sharded=False
    )
    monkeypatch.setattr(
        comm_manager,
        "token_all_gather",
        lambda rows, group, scattered_num_tokens: torch.cat([rows, _PEER_ROWS]),
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=2,
        input_num_tokens=2,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        global_num_tokens=[4, 4, 4, 4],
    )
    return comm, ctx


@_LAST_LAYER_LAYOUTS
def test_final_tap_gathers_where_the_last_layer_scattered(
    monkeypatch, layer_id, prev_is_moe, is_moe
):
    comm, ctx = _last_layer_comm(monkeypatch, layer_id, prev_is_moe, is_moe)
    # The backbone without its modules: the forward reads only these.
    model = object.__new__(BaseTransformerModel)
    nn.Module.__init__(model)
    model.layers = [_PassThroughLastLayer(comm)]
    model.layers_to_capture = [2]
    model._dflash_capture_idx_map = {}
    model.norm = None
    model.config = SimpleNamespace(hidden_size=8)
    x = torch.randn(2, 8)

    _, aux = model.forward(torch.zeros(2, dtype=torch.long), None, ctx, input_embeds=x)

    # The last layer's own MLP layout decides, not the previous layer's.
    expected = torch.cat([x, _PEER_ROWS]) if is_moe else x
    torch.testing.assert_close(aux[0], expected, rtol=0, atol=0)


def test_final_tap_of_a_last_layer_that_adds_its_residual(monkeypatch):
    """A launch of a whole layer returns complete rows and no residual."""

    def layer(positions, hidden_states, ctx, residual, aux_hidden_states=None):
        return hidden_states, None

    layer.comm_manager, ctx = _last_layer_comm(monkeypatch, 3, True, False)
    model = object.__new__(BaseTransformerModel)
    nn.Module.__init__(model)
    model.layers = [layer]
    model.layers_to_capture = [2]
    model._dflash_capture_idx_map = {}
    model.norm = torch.neg
    x = torch.randn(2, 8)

    hidden, aux = model.forward(
        torch.zeros(2, dtype=torch.long), None, ctx, input_embeds=x
    )

    assert torch.equal(hidden, -x)
    assert len(aux) == 1 and torch.equal(aux[0], x)


@_LAST_LAYER_LAYOUTS
def test_muse_final_tap_gathers_where_the_last_layer_scattered(
    monkeypatch, layer_id, prev_is_moe, is_moe
):
    comm, ctx = _last_layer_comm(monkeypatch, layer_id, prev_is_moe, is_moe)
    model = SimpleNamespace(
        layers=[SimpleNamespace(comm_manager=comm)],
        embed_tokens=SimpleNamespace(weight=torch.empty(0)),
    )
    x = torch.randn(2, 8)
    aux = []

    MuseSparkModel._capture(model, len(model.layers) + 1, x, None, aux, ctx)

    expected = torch.cat([x, _PEER_ROWS]) if is_moe else x
    torch.testing.assert_close(aux[0], expected, rtol=0, atol=0)


def test_capture_layer_input_gathers_and_detaches():
    gathered_from = []

    def gather_residual(rows, ctx):
        gathered_from.append(rows)
        return rows

    comm = SimpleNamespace(gather_residual=gather_residual)
    residual = torch.randn(3, 8)
    expected = residual.clone()
    aux: list[torch.Tensor] = []

    capture_layer_input(comm, residual, None, None)
    assert gathered_from == []

    capture_layer_input(comm, residual, None, aux)
    residual.mul_(0.25)

    assert gathered_from == [residual]
    torch.testing.assert_close(aux[0], expected, rtol=0, atol=0)


class _Comm:
    """A communication policy whose opening reduce + add returns a distinct
    residual, and whose later norms update that residual in place."""

    def __init__(self):
        self.mapping = SimpleNamespace(
            has_attn_tp=True, dense=SimpleNamespace(has_tp=False)
        )
        self.layer_boundary_norm = "fused"
        self.reduced: torch.Tensor | None = None
        self.gathered: list[torch.Tensor] = []

    def get_num_tokens(self, ctx):
        return 0, 0

    def input_reduce_norm(self, hidden_states, residual, *, ctx):
        self.reduced = hidden_states * TP + (0 if residual is None else residual)
        return hidden_states * 0.5, self.reduced

    def input_reduce_norm_group_fp8(self, hidden_states, residual, *, ctx):
        """The same reduce + add, also handing over the normalized rows as
        E4M3 codes and per-128-column scales."""
        hidden_states, residual = self.input_reduce_norm(
            hidden_states, residual, ctx=ctx
        )
        rows = hidden_states.shape[0]
        codes = torch.zeros(rows, 128, dtype=torch.float8_e4m3fn)
        return hidden_states, residual, (codes, torch.ones(rows, 1))

    def gather_residual(self, rows, ctx):
        self.gathered.append(rows)
        return rows

    def post_attn_reduce_norm(self, hidden_states, residual, ctx):
        residual.mul_(0.25)
        return hidden_states, residual

    def intra_layer_add_norm(self, hidden_states, residual):
        residual.mul_(0.25)
        return hidden_states, residual

    def pre_attn_comm(self, hidden_states, ctx):
        return hidden_states

    def pre_mlp_comm(self, hidden_states, ctx):
        return hidden_states

    def post_mlp_fused(self, hidden_states, residual, ctx):
        return hidden_states, residual


class _LinearAttn:
    def input_fp8_scale(self):
        return None

    def __call__(self, hidden_states, hidden_fp8, ctx):
        return hidden_states


class _Mlp:
    def nvfp4_global_scale(self):
        return None

    def __call__(self, hidden_states, fp4):
        return hidden_states


def _attn(**kwargs):
    return kwargs["hidden_states"] if kwargs else None


class _Attention:
    """An identity attention that answers GLM DSA layers' query whether its
    first projection takes the input norm's rows quantized to group FP8."""

    def __init__(self, takes_group_fp8_rows: bool):
        self.takes_group_fp8_rows = takes_group_fp8_rows
        self.hidden_fp8: GroupFp8Rows | None = None

    def input_takes_group_fp8_rows(self, rows: int) -> bool:
        return self.takes_group_fp8_rows

    def __call__(self, **kwargs):
        self.hidden_fp8 = kwargs.get("hidden_fp8")
        return kwargs["hidden_states"]


def _stub_layer(cls, takes_group_fp8_rows: bool = False):
    """A real decoder layer class whose submodules are identity stubs.

    ``takes_group_fp8_rows`` is the attention's answer to a GLM DSA layer.
    """
    layer = cls.__new__(cls)
    nn.Module.__init__(layer)
    comm = _Comm()
    if cls is _RuntimeLongcatDecoderLayer:
        layer.moe_comm = comm
        layer.branch_comm = [comm, comm]
        layer.self_attn = [_attn, _attn]
        layer._forward_moe = lambda hidden_states, residual, ctx, *_: (
            hidden_states,
            None,
        )
        layer._forward_dense_mlp = lambda i, hidden_states, residual, ctx: (
            hidden_states,
            residual,
        )
        layer._forward_idle = lambda positions, hidden_states, residual, ctx, *_: (
            hidden_states,
            residual,
        )
        return layer, comm
    layer.comm_manager = comm
    layer.input_layernorm = None
    layer.post_attention_layernorm = None
    layer.mlp = _Mlp() if cls.__name__.startswith("Qwen3_5") else (lambda h, *_: h)
    if issubclass(cls, DeepseekV3DecoderLayer):
        # A dense layer: the config routes no experts.
        layer.config = SimpleNamespace(n_routed_experts=None)
        layer.layer_id = 0
        layer.is_nextn = False
    else:
        layer.is_moe_layer = False
    layer.linear_attn = _LinearAttn()
    layer.qkv_proj = SimpleNamespace(
        quant_method=SimpleNamespace(static_fp8_input_scale=lambda proj: None)
    )
    layer.self_attention = _attn
    layer.self_attn = _Attention(takes_group_fp8_rows)
    return layer, comm


def _call(layer, hidden_states, residual, ctx, aux):
    return layer(None, hidden_states, ctx, residual, aux_hidden_states=aux)


LAYER_CLASSES = [
    Qwen3_5LinearDecoderLayer,
    Qwen3_5AttentionDecoderLayer,
    DeepseekV3DecoderLayer,
    GlmMoeDsaDecoderLayer,
    _RuntimeLongcatDecoderLayer,
]


@pytest.mark.parametrize("layer_cls", LAYER_CLASSES)
def test_layer_captures_its_reduced_input(layer_cls):
    layer, comm = _stub_layer(layer_cls)
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False), draft_narrowing=None
    )
    hidden_states, residual = torch.randn(3, 8), torch.randn(3, 8)
    expected = hidden_states * TP + residual
    aux: list[torch.Tensor] = []

    _call(layer, hidden_states, residual, ctx, aux)

    # The tap is the gathered residual right after the reduce + add, detached
    # from the in-place updates that follow it.
    assert len(comm.gathered) == 1 and comm.gathered[0] is comm.reduced
    assert len(aux) == 1
    torch.testing.assert_close(aux[0], expected, rtol=0, atol=0)


@torch.no_grad()
def test_glm_layer_captures_its_reduced_input_with_group_fp8_rows():
    """A GLM DSA layer whose attention takes group-FP8 rows opens with the
    fused norm that also quantizes them; the tap is still the reduced input."""
    layer, comm = _stub_layer(GlmMoeDsaDecoderLayer, takes_group_fp8_rows=True)
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False), draft_narrowing=None
    )
    hidden_states, residual = torch.randn(3, 8), torch.randn(3, 8)
    expected = hidden_states * TP + residual
    aux: list[torch.Tensor] = []

    _call(layer, hidden_states, residual, ctx, aux)

    assert isinstance(layer.self_attn.hidden_fp8, GroupFp8Rows)
    assert layer.self_attn.hidden_fp8.codes.shape[0] == 3
    assert len(comm.gathered) == 1 and comm.gathered[0] is comm.reduced
    assert len(aux) == 1
    torch.testing.assert_close(aux[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("layer_cls", LAYER_CLASSES)
def test_layer_skips_capture_when_not_requested(layer_cls):
    layer, comm = _stub_layer(layer_cls)
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False), draft_narrowing=None
    )

    _call(layer, torch.randn(3, 8), torch.randn(3, 8), ctx, None)

    assert comm.gathered == []


@pytest.mark.parametrize("layer_cls", LAYER_CLASSES)
def test_idle_layer_appends_one_empty_gathered_tap(layer_cls):
    layer, comm = _stub_layer(layer_cls)
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: True), draft_narrowing=None
    )
    empty = torch.empty(0, 8)
    aux: list[torch.Tensor] = []

    _call(layer, empty, None, ctx, aux)

    assert len(comm.gathered) == 1 and comm.gathered[0] is empty
    assert len(aux) == 1 and aux[0].shape == (0, 8)


@pytest.mark.parametrize(
    ("layer_cls", "attends"),
    [(DeepseekV3DecoderLayer, True), (GlmMoeDsaDecoderLayer, False)],
)
def test_idle_layer_runs_attention_only_when_it_joins_collectives(layer_cls, attends):
    layer, comm = _stub_layer(layer_cls)
    calls = []
    layer.self_attn = lambda **kwargs: calls.append(kwargs["comm_manager"])
    ctx = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: True), draft_narrowing=None
    )

    _call(layer, torch.empty(0, 8), None, ctx, None)

    # The DeepSeek-V3 attention joins its group's collectives on an idle rank.
    assert calls == ([comm] if attends else [])


def _bare(model_cls):
    """A real causal LM without its weights; the capture setters touch only ``model``."""
    lm = object.__new__(model_cls)
    nn.Module.__init__(lm)
    lm.model = nn.Module()
    return lm


@pytest.mark.parametrize(
    "model_cls",
    [
        Qwen3ForCausalLM,
        DeepseekV41ForCausalLM,
        GlmLoopForConditionalGeneration,
    ],
)
def test_capture_is_refused_where_forward_returns_no_taps(model_cls):
    lm = _bare(model_cls)

    with pytest.raises(NotImplementedError, match="does not return aux hidden"):
        lm.set_eagle3_layers_to_capture([1, 5])
    with pytest.raises(NotImplementedError, match="does not return aux hidden"):
        lm.set_dflash_layers_to_capture([1, 5])
    assert "layers_to_capture" not in vars(lm.model)


@pytest.mark.parametrize(
    "model_cls",
    [
        LlamaForCausalLM,
        GptOssForCausalLM,
        NemotronHForCausalLM,
        MuseSparkForConditionalGeneration,
    ],
)
def test_capture_is_accepted_where_forward_returns_taps(model_cls):
    lm = _bare(model_cls)
    # A backbone of the entry's class with 8 layers: the setter checks the ids.
    lm.model = object.__new__(model_cls.model_cls)
    nn.Module.__init__(lm.model)
    lm.model.layers = nn.ModuleList(nn.Identity() for _ in range(8))

    lm.set_eagle3_layers_to_capture([1, 5])

    assert lm.model.layers_to_capture == [2, 6]


@pytest.mark.parametrize(
    "model_cls",
    [
        DeepseekV3ForCausalLM,
        GlmMoeDsaForCausalLM,
        LongcatFlashForCausalLM,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5MoeForCausalLM,
    ],
)
def test_last_layer_is_tapped_at_the_final_norm(model_cls):
    # The base loop taps the last layer's output at the final norm (num_layers + 1).
    lm = _bare(model_cls)
    # A backbone of the entry's class with 4 layers: the setter checks the ids.
    lm.model = object.__new__(model_cls.model_cls)
    nn.Module.__init__(lm.model)
    lm.model.config = PretrainedConfig(decode_monokernel=False)
    lm.model.layers = nn.ModuleList(nn.Identity() for _ in range(4))

    lm.set_dflash_layers_to_capture([3, 1])

    assert lm.model.layers_to_capture == [2, 5]
    assert lm.model._dflash_capture_idx_map == {2: 0, 5: 1}

    lm.set_eagle3_layers_to_capture([3, 0])

    assert lm.model.layers_to_capture == [1, 5]


@pytest.mark.parametrize(
    "model_cls",
    [LlamaForCausalLM, NemotronHForCausalLM, Qwen3_5ForConditionalGeneration],
)
@pytest.mark.parametrize("draft", ["EAGLE3", "DFLASH"])
def test_capture_refuses_ids_no_layer_outputs(model_cls, draft):
    lm = _bare(model_cls)
    # A backbone of the entry's class with 4 layers: the setter checks the ids.
    lm.model = object.__new__(model_cls.model_cls)
    nn.Module.__init__(lm.model)
    lm.model.layers = nn.ModuleList(nn.Identity() for _ in range(4))
    set_layers = {
        "EAGLE3": lm.set_eagle3_layers_to_capture,
        "DFLASH": lm.set_dflash_layers_to_capture,
    }[draft]

    with pytest.raises(ValueError, match=rf"{draft} .*invalid ids \[-1, 4\]"):
        set_layers([-1, 0, 3, 4])
    with pytest.raises(ValueError, match=f"{draft} target layer ids must be unique"):
        set_layers([1, 1])
    assert "layers_to_capture" not in vars(lm.model)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
