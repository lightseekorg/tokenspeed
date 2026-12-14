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

"""The aux-capture mixins: tap installation, validation and hand-off."""

import os
import re
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# CPU-only test scheduled in runtime-1gpu because it imports the full runtime.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.models.base import AuxCaptureModelMixin  # noqa: E402
from tokenspeed.runtime.models.beam import BeamForCausalLM  # noqa: E402
from tokenspeed.runtime.models.deepseek_v3 import (  # noqa: E402
    DeepseekV3ForCausalLM,
    DeepseekV3Model,
)
from tokenspeed.runtime.models.dots3_note import Dots3NoteForCausalLM  # noqa: E402
from tokenspeed.runtime.models.glm5 import GlmMoeDsaForCausalLM  # noqa: E402
from tokenspeed.runtime.models.gpt_oss import GptOssForCausalLM  # noqa: E402
from tokenspeed.runtime.models.llama import (  # noqa: E402
    LlamaForCausalLM,
    LlamaModel,
)
from tokenspeed.runtime.models.longcat_flash import (  # noqa: E402
    LongcatFlashForCausalLM,
    _RuntimeLongcatModel,
)
from tokenspeed.runtime.models.minimax_m3 import (  # noqa: E402
    MiniMaxM3SparseForCausalLM,
)
from tokenspeed.runtime.models.qwen3_5 import (  # noqa: E402
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForCausalLM,
    Qwen3_5MoeForConditionalGeneration,
)

NUM_LAYERS = 8


class _NoFinalTapModel(LlamaModel):
    """A backbone whose own forward has no final-norm tap, as Qwen4-Exp's."""

    taps_final_norm_residual = False


class _NoFinalTapLM(LlamaForCausalLM):
    model_cls = _NoFinalTapModel


# Backbones built on BaseTransformerModel tap the final norm's residual, so a
# checkpoint may name their last layer; the others cannot.
_FINAL_NORM_TAP = [
    LlamaForCausalLM,
    GptOssForCausalLM,
    MiniMaxM3SparseForCausalLM,
    BeamForCausalLM,
    DeepseekV3ForCausalLM,
    GlmMoeDsaForCausalLM,
    Dots3NoteForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeForCausalLM,
    LongcatFlashForCausalLM,
]
_NO_FINAL_NORM_TAP = [_NoFinalTapLM]
_MIGRATED = _FINAL_NORM_TAP + _NO_FINAL_NORM_TAP


def _shell(cls, **attrs):
    """An instance of ``cls`` without its modules or weights."""
    obj = object.__new__(cls)
    nn.Module.__init__(obj)
    for name, value in attrs.items():
        setattr(obj, name, value)
    return obj


def _entry(model_cls, num_layers: int = NUM_LAYERS):
    """A causal LM whose backbone has ``num_layers`` stand-in layers."""
    backbone = _shell(
        model_cls.model_cls,
        layers=nn.ModuleList(nn.Identity() for _ in range(num_layers)),
    )
    backbone.init_aux_capture()
    return _shell(model_cls, model=backbone)


class _RecordingSink:
    def __init__(self) -> None:
        self.seen: list[tuple[int, torch.Tensor]] = []

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        self.seen.append((capture_idx, hidden))


def _ctx(sink=None, idle: bool = False):
    return SimpleNamespace(
        target_capture_sink=sink,
        forward_mode=SimpleNamespace(is_idle=lambda: idle),
    )


# ---------------------------------------------------------------------------
# Entry half: installing and validating taps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_cls", _MIGRATED)
def test_eagle3_ids_shift_onto_the_next_layers_input(model_cls):
    lm = _entry(model_cls)

    lm.set_eagle3_layers_to_capture([1, 5])
    assert lm.model.layers_to_capture == [2, 6]
    assert lm.capture_aux_hidden_states is True

    # Without ids: the default capture indices, as given.
    lm.set_eagle3_layers_to_capture()
    assert lm.model.layers_to_capture == [2, NUM_LAYERS // 2, NUM_LAYERS - 3]


@pytest.mark.parametrize("model_cls", _MIGRATED)
def test_dflash_ids_shift_and_sort_for_the_positional_concat(model_cls):
    lm = _entry(model_cls)

    lm.set_dflash_layers_to_capture([5, 0, 3])

    assert lm.model.layers_to_capture == [1, 4, 6]
    assert lm.model._dflash_capture_idx_map == {1: 0, 4: 1, 6: 2}
    assert lm.capture_aux_hidden_states is True


@pytest.mark.parametrize("model_cls", _FINAL_NORM_TAP)
def test_dflash_last_layer_is_the_final_norm_tap(model_cls):
    lm = _entry(model_cls)

    lm.set_dflash_layers_to_capture([NUM_LAYERS - 1, 1])

    assert lm.model.layers_to_capture == [2, NUM_LAYERS + 1]
    # EAGLE3 names the final norm's tap as id num_layers.
    lm.set_eagle3_layers_to_capture([1, NUM_LAYERS])
    assert lm.model.layers_to_capture == [2, NUM_LAYERS + 1]


@pytest.mark.parametrize("model_cls", _NO_FINAL_NORM_TAP)
def test_the_last_layer_cannot_be_named_without_a_final_norm_tap(model_cls):
    lm = _entry(model_cls)
    last = NUM_LAYERS - 1

    with pytest.raises(ValueError, match=rf"ids \[{last}\] have no tap"):
        lm.set_dflash_layers_to_capture([1, last])
    with pytest.raises(ValueError, match=rf"ids \[{last}\] have no tap"):
        lm.set_eagle3_layers_to_capture([1, last])
    assert lm.model.layers_to_capture == []


@pytest.mark.parametrize("model_cls", _MIGRATED)
def test_eagle3_ids_past_every_tap_are_refused(model_cls):
    lm = _entry(model_cls)

    # Capture index num_layers is no layer's input and not the final norm's.
    with pytest.raises(ValueError, match=rf"ids \[{NUM_LAYERS - 1}\] have no tap"):
        lm.set_eagle3_layers_to_capture([NUM_LAYERS - 1])
    with pytest.raises(ValueError, match=rf"ids \[{NUM_LAYERS + 1}\] have no tap"):
        lm.set_eagle3_layers_to_capture([NUM_LAYERS + 1])


@pytest.mark.parametrize("model_cls", _MIGRATED)
def test_dflash_ids_past_the_last_layer_are_refused(model_cls):
    lm = _entry(model_cls)

    # Not clamped onto the final norm's tap, which only the last layer names.
    with pytest.raises(ValueError, match=rf"ids \[{NUM_LAYERS}\] have no tap"):
        lm.set_dflash_layers_to_capture([1, NUM_LAYERS])
    with pytest.raises(ValueError, match=r"ids \[100\] have no tap"):
        lm.set_dflash_layers_to_capture([100])
    assert lm.model.layers_to_capture == []


@pytest.mark.parametrize("model_cls", _MIGRATED)
def test_refusals_state_the_valid_ids(model_cls):
    lm = _entry(model_cls)
    n = NUM_LAYERS
    final = model_cls in _FINAL_NORM_TAP
    eagle3 = f"-1 to {n - 2}" + (
        f", and {n} (the final norm's residual)" if final else ""
    )
    dflash = f"0 to {n - 2}" + (
        f", and {n - 1} (the final norm's residual)" if final else ""
    )

    with pytest.raises(ValueError, match=rf"valid ids are {re.escape(eagle3)}\.$"):
        lm.set_eagle3_layers_to_capture([n - 1])
    with pytest.raises(ValueError, match=rf"valid ids are {re.escape(dflash)}\.$"):
        lm.set_dflash_layers_to_capture([n])


def test_a_single_valid_layer_id_is_not_shown_as_a_range():
    # Two layers and no final-norm tap: DFLASH can only name layer 0.
    lm = _entry(LongcatFlashForCausalLM, num_layers=2)

    with pytest.raises(ValueError, match=r"valid ids are -1 to 0\.$"):
        lm.set_eagle3_layers_to_capture([1])
    with pytest.raises(ValueError, match=r"valid ids are 0\.$"):
        lm.set_dflash_layers_to_capture([1])


@pytest.mark.parametrize(
    "model_cls, num_layers, valid",
    [
        (LlamaForCausalLM, 2, "0, and 1 (the final norm's residual)"),
        (LlamaForCausalLM, 1, "0 (the final norm's residual)"),
        (LongcatFlashForCausalLM, 1, "none"),
    ],
)
def test_dflash_valid_ids_on_one_and_two_layer_models(model_cls, num_layers, valid):
    lm = _entry(model_cls, num_layers=num_layers)

    with pytest.raises(ValueError, match=rf"valid ids are {re.escape(valid)}\.$"):
        lm.set_dflash_layers_to_capture([5])


@pytest.mark.parametrize("model_cls", _MIGRATED)
def test_dflash_refuses_negative_and_repeated_ids(model_cls):
    lm = _entry(model_cls)

    with pytest.raises(ValueError, match=r"ids \[-1\] have no tap"):
        lm.set_dflash_layers_to_capture([-1, 2])
    with pytest.raises(ValueError, match="must be unique"):
        lm.set_dflash_layers_to_capture([2, 2])
    assert lm.model.layers_to_capture == []


class _MonokernelQwen3_5(Qwen3_5ForCausalLM):
    def _decode_monokernel(self) -> bool:
        return True


class _MonokernelQwen3_5LM(Qwen3_5ForConditionalGeneration):
    model_cls = _MonokernelQwen3_5


def test_capture_refuses_the_decode_monokernel():
    lm = _entry(_MonokernelQwen3_5LM)

    with pytest.raises(NotImplementedError, match="--decode-monokernel"):
        lm.set_dflash_layers_to_capture([1])
    with pytest.raises(NotImplementedError, match="--decode-monokernel"):
        lm.set_eagle3_layers_to_capture([1])
    assert lm.model.layers_to_capture == []


def test_an_entry_that_opts_out_still_refuses():
    class _OptedOut(Qwen3_5ForConditionalGeneration):
        supports_aux_capture = False

    lm = _entry(_OptedOut)

    with pytest.raises(NotImplementedError, match="does not return aux hidden"):
        lm.set_dflash_layers_to_capture([1])


# ---------------------------------------------------------------------------
# Backbone half: the forward's tap list, hand-off and return value
# ---------------------------------------------------------------------------


class _Backbone(AuxCaptureModelMixin, nn.Module):
    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Identity() for _ in range(num_layers))
        self.init_aux_capture()


def test_layer_taps_gives_the_list_only_to_capture_layers():
    model = _Backbone(4)
    model.layers_to_capture = [1, 3]
    aux: list[torch.Tensor] = []

    assert [model.layer_taps(i, aux) is aux for i in range(4)] == [
        False,
        True,
        False,
        True,
    ]
    assert model.layer_taps(0, aux) is None


def test_hand_over_tap_passes_each_new_tap_in_concat_order():
    model = _Backbone(4)
    model.layers_to_capture = [1, 3]
    model._dflash_capture_idx_map = {1: 0, 3: 1}
    sink = _RecordingSink()
    aux: list[torch.Tensor] = []

    for i in range(4):
        taps = model.layer_taps(i, aux)
        if taps is not None:
            taps.append(torch.full((2, 3), float(i)))
        model.hand_over_tap(i, taps, _ctx(sink))

    assert [idx for idx, _ in sink.seen] == [0, 1]
    assert [int(t[0, 0]) for _, t in sink.seen] == [1, 3]
    # No sink: nothing to hand over, and no error.
    model.hand_over_tap(1, aux, _ctx(None))


def test_aux_capture_output_returns_the_taps_or_none():
    model = _Backbone(2)
    tap = torch.ones(2, 3)

    assert model.aux_capture_output([tap]) == [tap]
    assert model.aux_capture_output([]) is None


class _TapLayer:
    """Appends its input stream when given the tap list; adds one.

    Returns its input as the residual, which BaseTransformerModel's forward
    (Qwen3.5's and DeepSeek-V3's) requires before the final norm.
    """

    def __init__(self) -> None:
        comm = SimpleNamespace(
            gather_residual=lambda rows, ctx: rows,
            final_norm=lambda hidden, residual, ctx, norm: (hidden, None),
        )
        self.comm_manager = comm
        self.final_norm_comm = comm

    def __call__(self, *args, aux_hidden_states=None, **kwargs):
        # Every backbone here passes (positions, hidden, ctx, residual).
        hidden_states = args[1]
        if aux_hidden_states is not None:
            aux_hidden_states.append(hidden_states.clone())
        return hidden_states + 1, hidden_states


def _backbone_shell(model_cls, layers_to_capture, idx_map=None):
    model = _shell(
        model_cls,
        layers=[_TapLayer() for _ in range(4)],
        norm=None,
        hidden_size=3,
    )
    model.layers_to_capture = layers_to_capture
    model._dflash_capture_idx_map = idx_map or {}
    return model


_BACKBONES = [Qwen3_5ForCausalLM, DeepseekV3Model, _RuntimeLongcatModel]


@pytest.mark.parametrize("model_cls", _BACKBONES)
def test_forward_taps_and_hands_over_the_capture_layers_inputs(model_cls):
    model = _backbone_shell(model_cls, [1, 3], {1: 0, 3: 1})
    sink = _RecordingSink()
    x = torch.zeros(2, 3)

    _, aux = model.forward(torch.zeros(2, dtype=torch.long), None, _ctx(sink), x)

    assert [int(t[0, 0]) for t in aux] == [1, 3]
    assert [idx for idx, _ in sink.seen] == [0, 1]
    for (_, handed), tap in zip(sink.seen, aux):
        assert handed is tap


@pytest.mark.parametrize("model_cls", _BACKBONES)
def test_forward_without_taps_returns_none(model_cls):
    model = _backbone_shell(model_cls, [])

    _, aux = model.forward(
        torch.zeros(2, dtype=torch.long), None, _ctx(), torch.zeros(2, 3)
    )

    assert aux is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
