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

"""Multimodal prefill inputs reach the shared causal-LM forward.

Qwen3.5, Qwen3-Omni and MiniMax-M3 merge media into the prefill embeddings in
``prepare_model_kwargs``; ``BaseCausalLM.forward`` then runs the text model and
the model exit as for any prompt.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.models.minimax_m3 import (
    MiniMaxM3SparseForConditionalGeneration,
)
from tokenspeed.runtime.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from tokenspeed.runtime.models.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

# Each model's multimodal embedder attribute.
MODELS = [
    (Qwen3_5ForConditionalGeneration, "vision_embedder"),
    (Qwen3OmniMoeForConditionalGeneration, "multimodal_embedder"),
    (MiniMaxM3SparseForConditionalGeneration, "multimodal_embedder"),
]


class _TextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens


class _Embedder:
    """Stands in for the vision/audio encoders, which need checkpoint weights."""

    def __init__(self, input_embeds: torch.Tensor, extra: dict):
        self.input_embeds = input_embeds
        self.extra = extra
        self.text_embeddings: list[nn.Embedding] = []

    def apply(self, *, input_ids, text_embedding, ctx, encoders, multimodal_model):
        self.text_embeddings.append(text_embedding)
        return self.input_embeds, dict(self.extra)


class _MultimodalContext:
    def has_extend_inputs(self) -> bool:
        return True


def _forward_ctx(*, decode: bool) -> SimpleNamespace:
    mode = ForwardMode.DECODE if decode else ForwardMode.EXTEND
    return SimpleNamespace(forward_mode=mode)


def _model(model_cls, embedder_attr: str, embedder: _Embedder | None):
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.model = _TextModel()
    model.is_multimodal_active = embedder is not None
    model.get_multimodal_encoder_specs = dict
    setattr(model, embedder_attr, embedder)
    return model


@pytest.mark.parametrize(("model_cls", "embedder_attr"), MODELS)
def test_multimodal_prefill_passes_merged_embeddings(model_cls, embedder_attr):
    merged = torch.randn(3, 4)
    extra = {"deepstack_input_embeds": torch.randn(2, 3, 4)}
    embedder = _Embedder(merged, extra)
    model = _model(model_cls, embedder_attr, embedder)

    kwargs = model.prepare_model_kwargs(
        _forward_ctx(decode=False),
        torch.tensor([1, 2, 3]),
        {"multimodal_context": _MultimodalContext(), "spec_step_idx": 0},
    )

    assert kwargs.keys() == {"input_embeds", "deepstack_input_embeds"}
    assert kwargs["input_embeds"] is merged
    assert kwargs["deepstack_input_embeds"] is extra["deepstack_input_embeds"]
    assert embedder.text_embeddings == [model.model.embed_tokens]


@pytest.mark.parametrize(("model_cls", "embedder_attr"), MODELS)
def test_decode_keeps_supplied_embeddings(model_cls, embedder_attr):
    embedder = _Embedder(torch.randn(3, 4), {})
    model = _model(model_cls, embedder_attr, embedder)
    supplied = torch.randn(3, 4)

    kwargs = model.prepare_model_kwargs(
        _forward_ctx(decode=True),
        torch.tensor([1, 2, 3]),
        {"multimodal_context": _MultimodalContext(), "input_embeds": supplied},
    )

    assert kwargs == {"input_embeds": supplied}
    assert embedder.text_embeddings == []


@pytest.mark.parametrize(
    ("model_cls", "embedder_attr", "message"),
    [
        (Qwen3_5ForConditionalGeneration, "vision_embedder", "disabled"),
        (Qwen3OmniMoeForConditionalGeneration, "multimodal_embedder", "disabled"),
        (MiniMaxM3SparseForConditionalGeneration, "multimodal_embedder", "only"),
    ],
)
def test_language_only_model_rejects_media(model_cls, embedder_attr, message):
    model = _model(model_cls, embedder_attr, None)

    with pytest.raises(RuntimeError, match=message):
        model.prepare_model_kwargs(
            _forward_ctx(decode=False),
            torch.tensor([1]),
            {"multimodal_context": _MultimodalContext()},
        )
