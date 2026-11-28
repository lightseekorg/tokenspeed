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

"""Dummy loading gives every parameter its value before post-processing reads
it, tells an EAGLE3 draft its embedding is initialized, and derives a wrapped
text model's weights."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# CPU-only tests scheduled in runtime-1gpu because they import the full runtime.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.configs.kimi_k25_config import KimiK25Config  # noqa: E402
from tokenspeed.runtime.configs.load_config import LoadConfig  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.model_loader import loader  # noqa: E402
from tokenspeed.runtime.model_loader.weight_utils import (  # noqa: E402
    initialize_dummy_integer_weights,
)
from tokenspeed.runtime.models import kimi_k25  # noqa: E402


class _QuantizedLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # 0xFF stands in for uninitialized memory; as an E8M0 scale it is NaN.
        self.weight = nn.Parameter(
            torch.full((4, 4), 0xFF, dtype=torch.uint8), requires_grad=False
        )
        self.bias = nn.Parameter(torch.ones(4))
        self.register_buffer("order", torch.arange(4))


def test_integer_parameters_are_zeroed_and_everything_else_kept():
    layer = _QuantizedLinear()
    initialize_dummy_integer_weights(layer)
    assert torch.all(layer.weight == 0)
    assert torch.all(layer.bias == 1)
    assert torch.equal(layer.order, torch.arange(4))


def test_the_dummy_loader_fills_integers_before_post_processing(monkeypatch):
    seen = []

    class _Model(_QuantizedLinear):
        def post_load_weights(self) -> None:
            seen.append(self.weight.clone())

    monkeypatch.setattr(loader, "_initialize_model", lambda *args: _Model())
    loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert len(seen) == 1 and torch.all(seen[0] == 0)


class _DerivedCopy(nn.Module):
    """A model whose post-processing derives a copy of its weight.

    The copy stands in for a prepared GEMV weight.
    """

    def __init__(self) -> None:
        super().__init__()
        # NaN stands in for uninitialized memory.
        self.weight = nn.Parameter(
            torch.full((4, 4), float("nan")), requires_grad=False
        )
        self.prepared: torch.Tensor | None = None

    def process_weights_after_loading(self, module: nn.Module) -> None:
        self.prepared = self.weight.detach().t().contiguous()


def test_the_dummy_loader_derives_copies_from_the_final_weights(monkeypatch):
    model = _DerivedCopy()
    monkeypatch.setattr(loader, "_initialize_model", lambda *args: model)
    loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert not torch.isnan(model.weight).any()
    assert torch.equal(model.prepared, model.weight.t())


def test_a_dummy_initializer_sets_its_parameter_before_post_processing(
    monkeypatch,
):
    seen = []

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(
                torch.full((4,), float("nan")), requires_grad=False
            )
            self.scale.dummy_initializer = lambda param, generator: param.data.fill_(
                1.0
            )

        def post_load_weights(self) -> None:
            seen.append(self.scale.clone())

    monkeypatch.setattr(loader, "_initialize_model", lambda *args: _Model())
    loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert len(seen) == 1 and torch.all(seen[0] == 1.0)


def test_the_dummy_loader_marks_the_draft_embedding_initialized(monkeypatch):
    marked = []

    class _Draft(_QuantizedLinear):
        def mark_embedding_initialized(self) -> None:
            marked.append(True)

    monkeypatch.setattr(loader, "_initialize_model", lambda *args: _Draft())
    loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert marked == [True]


def test_the_dummy_loader_derives_the_kimi_k25_text_model(monkeypatch):
    derived = []

    # The DeepSeek-V3 text model needs process groups; record its derivation.
    class _TextModel(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def post_load_weights(self) -> None:
            derived.append(True)

    monkeypatch.setattr(kimi_k25, "DeepseekV3ForCausalLM", _TextModel)
    model = kimi_k25.KimiK25ForConditionalGeneration(
        KimiK25Config(),
        mapping=Mapping(rank=0, world_size=1),
        is_multimodal_active=False,
    )
    monkeypatch.setattr(loader, "_initialize_model", lambda *args: model)
    loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    assert derived == [True]


@pytest.mark.parametrize("setting", [None, "0", "1"])
def test_dummy_finalization_preserves_codes_scales_and_derived_values(
    monkeypatch, setting
):
    if setting is None:
        monkeypatch.delenv("TOKENSPEED_ENABLE_FP8_DUMMY_INIT", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_ENABLE_FP8_DUMMY_INIT", setting)

    class QuantizedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.codes = nn.Parameter(torch.empty(4, 4), requires_grad=False)
            self.scale = nn.Parameter(torch.empty(1), requires_grad=False)
            self.prepared = None

        def finalize_dummy_weights(self):
            self.codes.data.fill_(2)
            self.scale.data.fill_(0.25)
            self.prepared = self.codes * self.scale

    model = QuantizedModel()
    # No checkpoint/model config or device is needed for this CPU loader test.
    monkeypatch.setattr(loader, "_initialize_model", lambda *args: model)
    actual = loader.DummyModelLoader(LoadConfig()).load_model(
        model_config=SimpleNamespace(dtype=torch.float32),
        device_config=SimpleNamespace(device="cpu"),
    )
    if setting != "1":
        assert actual.prepared is None
        assert (actual.codes.abs() <= 1e-3).all()
        return
    assert torch.equal(actual.codes * actual.scale, torch.full((4, 4), 0.5))
    assert torch.equal(actual.prepared, actual.codes * actual.scale)


@pytest.mark.parametrize("shape", [(), (0,), (17,), ((1 << 20) + 1,), (3, 1024, 1025)])
@pytest.mark.parametrize("strided", [False, True])
def test_fp8_dummy_fill_covers_cpu_views_deterministically(monkeypatch, shape, strided):
    monkeypatch.setenv("TOKENSPEED_ENABLE_FP8_DUMMY_INIT", "1")
    from tokenspeed.runtime.model_loader.weight_utils import initialize_dummy_weights

    # The large shapes exercise both chunk splitting and oversized-row recursion.
    storage_shape = (*shape[:-1], shape[-1] * 2) if strided and shape else shape
    backing = torch.full(storage_shape, -1.0).to(torch.float8_e4m3fn)
    view = backing[..., ::2] if strided and shape else backing
    model = nn.Module()
    model.register_parameter("weight", nn.Parameter(view, requires_grad=False))
    initialize_dummy_weights(model, low=0.125, high=0.25)
    actual = model.weight.float()
    assert torch.isfinite(actual).all()
    assert ((actual >= 0.125) & (actual <= 0.25)).all()
    if strided and shape:
        assert (backing[..., 1::2].float() == -1).all()
    first = model.weight.detach().clone()
    initialize_dummy_weights(model, low=0.125, high=0.25)
    assert torch.equal(model.weight.view(torch.uint8), first.view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocation accounting")
def test_fp8_dummy_fill_uses_bounded_temporary_storage(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_ENABLE_FP8_DUMMY_INIT", "1")
    from tokenspeed.runtime.model_loader.weight_utils import initialize_dummy_weights

    model = nn.Module()
    # A single expert exceeds the chunk limit; the live view is noncontiguous.
    backing = torch.empty((4, 2048, 2050), device="cuda", dtype=torch.float8_e4m3fn)
    model.register_parameter(
        "weight", nn.Parameter(backing[:, :, :2048], requires_grad=False)
    )
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    initialize_dummy_weights(model)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before < (8 << 20)
    first = model.weight.detach().clone()
    initialize_dummy_weights(model)
    assert torch.equal(model.weight.view(torch.uint8), first.view(torch.uint8))
    assert torch.isfinite(first.float()).all()


@pytest.mark.parametrize("setting", [None, "0"])
def test_disabled_fp8_dummy_fill_preserves_legacy_values(monkeypatch, setting):
    from tokenspeed.runtime.model_loader.weight_utils import initialize_dummy_weights

    if setting is None:
        monkeypatch.delenv("TOKENSPEED_ENABLE_FP8_DUMMY_INIT", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_ENABLE_FP8_DUMMY_INIT", setting)
    model = nn.Module()
    model.register_parameter(
        "weight",
        nn.Parameter(
            torch.empty(1024, 1025, dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    generator = torch.Generator().manual_seed(1234)
    expected = model.weight.detach().to(torch.float16)
    expected.uniform_(-1e-3, 1e-3, generator=generator)
    expected = expected.to(model.weight.dtype)
    initialize_dummy_weights(model)
    assert torch.equal(model.weight.view(torch.uint8), expected.view(torch.uint8))
