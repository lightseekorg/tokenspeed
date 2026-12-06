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


class _TextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens


class _Embedder:
    """Stands in for the vision/audio encoders, which need checkpoint weights."""

    def __init__(self, media: torch.Tensor, extra: dict[str, torch.Tensor]):
        self.media = media
        self.extra = extra

    def apply(self, *, input_ids, text_embedding, ctx, encoders, multimodal_model):
        return text_embedding(input_ids) + self.media, dict(self.extra)


class _MultimodalContext:
    def has_extend_inputs(self) -> bool:
        return True


def _forward_ctx(*, decode: bool) -> SimpleNamespace:
    mode = ForwardMode.DECODE if decode else ForwardMode.EXTEND
    return SimpleNamespace(forward_mode=mode)


def _bare_model(model_cls, embedder: _Embedder | None):
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.model = _TextModel()
    model.is_multimodal_active = embedder is not None
    model.get_multimodal_encoder_specs = dict
    return model


def _qwen3_5(embedder: _Embedder | None) -> Qwen3_5ForConditionalGeneration:
    model = _bare_model(Qwen3_5ForConditionalGeneration, embedder)
    model.vision_embedder = embedder
    return model


def _qwen3_omni(embedder: _Embedder | None) -> Qwen3OmniMoeForConditionalGeneration:
    model = _bare_model(Qwen3OmniMoeForConditionalGeneration, embedder)
    model.multimodal_embedder = embedder
    return model


def _minimax_m3(embedder: _Embedder | None) -> MiniMaxM3SparseForConditionalGeneration:
    model = _bare_model(MiniMaxM3SparseForConditionalGeneration, embedder)
    model.multimodal_embedder = embedder
    return model


MODELS = [_qwen3_5, _qwen3_omni, _minimax_m3]


@pytest.mark.parametrize("build_model", MODELS)
def test_multimodal_prefill_passes_merged_embeddings(build_model):
    input_ids = torch.tensor([1, 2, 3])
    media = torch.randn(3, 4)
    extra = {"input_deepstack_embeds": torch.randn(2, 3, 4)}
    model = build_model(_Embedder(media, extra))

    kwargs = model.prepare_model_kwargs(
        _forward_ctx(decode=False),
        input_ids,
        {"multimodal_context": _MultimodalContext(), "spec_step_idx": 0},
    )

    assert kwargs.keys() == {"input_embeds", "input_deepstack_embeds"}
    expected = model.model.embed_tokens(input_ids) + media
    assert torch.equal(kwargs["input_embeds"], expected)
    assert kwargs["input_deepstack_embeds"] is extra["input_deepstack_embeds"]


@pytest.mark.parametrize("build_model", MODELS)
def test_decode_keeps_supplied_embeddings(build_model):
    model = build_model(_Embedder(torch.randn(3, 4), {}))
    supplied = torch.randn(3, 4)

    kwargs = model.prepare_model_kwargs(
        _forward_ctx(decode=True),
        torch.tensor([1, 2, 3]),
        {"multimodal_context": _MultimodalContext(), "input_embeds": supplied},
    )

    assert kwargs == {"input_embeds": supplied}


@pytest.mark.parametrize(
    ("build_model", "message"),
    [(_qwen3_5, "disabled"), (_qwen3_omni, "disabled"), (_minimax_m3, "only")],
)
def test_language_only_model_rejects_media(build_model, message):
    model = build_model(None)

    with pytest.raises(RuntimeError, match=message):
        model.prepare_model_kwargs(
            _forward_ctx(decode=False),
            torch.tensor([1]),
            {"multimodal_context": _MultimodalContext()},
        )
