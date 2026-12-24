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

"""Fp8LinearMethod MXFP8 (1,32): canonical and prepacked weight scales."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.profiling import ShapeCapture
from tokenspeed_kernel.workspace import set_zeroed_state_region
from torch.nn.parameter import Parameter

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.weight_loader import WeightLoader
from tokenspeed.runtime.layers.dense.fp8 import (
    Fp8LinearMethod,
    prepare_fp8_linear_weight_scales,
    warmup_mxfp8_linear_decode,
)
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.model_loader import loader
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)


def _make_layer(n: int, k: int, device: str = "cuda") -> torch.nn.Module:
    torch.manual_seed(0)
    layer = torch.nn.Module()
    weight = (torch.randn(n, k, device=device) * 0.02).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 130, (n, k // 32), device=device, dtype=torch.uint8)
    layer.weight = Parameter(weight, requires_grad=False)
    layer.weight_scale_inv = Parameter(scales, requires_grad=False)
    return layer


def _config() -> Mxfp8Config:
    return Mxfp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[1, 32],
        scale_fmt="ue8m0",
    )


def _method() -> Fp8LinearMethod:
    return Fp8LinearMethod(_config())


@requires_gpu
def test_process_weights_preserves_canonical_scales() -> None:
    n, k = 256, 512
    layer = _make_layer(n, k)
    ref_weight = layer.weight.data.clone()
    ref_scales = layer.weight_scale_inv.data.clone()

    method = _method()
    method.process_weights_after_loading(layer)

    assert torch.equal(layer.weight_scale_inv, ref_scales)
    assert torch.equal(layer.weight.data, ref_weight)

    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    out = method.apply(layer, x)

    dequant = ref_weight.float() * torch.exp2(
        ref_scales.float() - 127.0
    ).repeat_interleave(32, dim=1)
    ref = x.float() @ dequant.t()
    rel = (torch.norm(out.float() - ref) / torch.norm(ref)).item()
    assert rel < 5e-2, f"rel_l2={rel}"


@requires_gpu
def test_small_layers_keep_triton_fallback() -> None:
    # N < 128 is below the flashinfer problem-size floor; the layer must
    # keep row-major scales so the Triton kernel stays selectable.
    layer = _make_layer(64, 512)
    _method().process_weights_after_loading(layer)

    assert layer.weight_scale_inv.dim() == 2

    x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    out = _method().apply(layer, x)
    assert torch.isfinite(out).all()


requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell_plus,
    reason="prepacked MXFP8 scales feed the Blackwell native GEMM",
)


@pytest.fixture
def prepacked_policy(monkeypatch):
    # prepare_mxfp8_weight_scales serves the native GEMM only with PDL on.
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    previous = pdl_enabled()
    pdl_enabled(True)
    yield
    pdl_enabled(previous)


def _loaded_linear(n: int, k: int) -> ReplicatedLinear:
    with torch.device("cuda"):
        layer = ReplicatedLinear(
            k, n, bias=False, params_dtype=torch.bfloat16, quant_config=_config()
        )
    generator = torch.Generator(device="cuda").manual_seed(n * k)
    weight = torch.randn(n, k, device="cuda", generator=generator) * 0.02
    layer.weight.data.copy_(weight.to(torch.float8_e4m3fn))
    layer.weight_scale_inv.data.copy_(
        torch.randint(
            118,
            132,
            (n, k // 32),
            device="cuda",
            dtype=torch.uint8,
            generator=generator,
        )
    )
    layer.quant_method.process_weights_after_loading(layer)
    return layer


def _canonical(layer: ReplicatedLinear, x: torch.Tensor) -> torch.Tensor:
    """The layer's output with canonical scales, swizzled inside the GEMM call."""
    codes, scales = quantize_fp8(
        x, granularity="token_group", group_size=32, scale_encoding="ue8m0"
    )
    return mm(
        codes,
        layer.weight,
        A_scales=scales,
        B_scales=layer.weight_scale_inv,
        out_dtype=x.dtype,
        quant="mxfp8",
        block_size=[1, 32],
    )


@requires_blackwell
@torch.inference_mode()
def test_prepared_scales_match_the_canonical_path(prepacked_policy) -> None:
    layer = _loaded_linear(384, 576)
    canonical_scales = layer.weight_scale_inv.data.clone()
    # Preparation is opt-in: loading alone keeps the canonical path.
    assert layer.quant_method.prepared_weight_scales is None

    prepare_fp8_linear_weight_scales(torch.nn.Sequential(layer))

    assert layer.quant_method.prepared_weight_scales is not None
    assert torch.equal(layer.weight_scale_inv, canonical_scales)
    for rows in (1, 4, 129):
        x = torch.randn(rows, 576, device="cuda", dtype=torch.bfloat16)
        out, _ = layer(x)
        assert torch.equal(out, _canonical(layer, x))
        # Pre-quantized codes with canonical scales reuse the prepared scales.
        codes, scales = quantize_fp8(
            x, granularity="token_group", group_size=32, scale_encoding="ue8m0"
        )
        shared = layer.quant_method.apply(layer, codes, None, scales, x.dtype)
        assert torch.equal(shared, out)


@pytest.mark.skipif(not current_platform().is_cdna4, reason="requires gfx950 dispatch")
@pytest.mark.parametrize(
    ("n", "k", "rows"),
    [
        (8, 512, ()),
        (256, 512, (1, 17, 33, 65, 129)),
        (2048, 2048, (1, 17, 33, 65, 129, 193)),
        (5120, 2048, (1, 17, 33, 65, 97, 129, 193, 257)),
        (1792, 5120, (1, 17, 33, 65, 129, 193, 257)),
        (1152, 5120, (1, 17, 33, 65, 129, 257)),
        (25600, 6144, (1, 17, 33)),
        (256, 160, (1, 17, 33, 65, 129, 257)),
    ],
)
def test_decode_warmup_rows(n, k, rows):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm import (
        mxfp8_decode_warmup_rows_gfx950,
    )

    assert mxfp8_decode_warmup_rows_gfx950(n, k) == rows


@pytest.mark.skipif(not current_platform().is_cdna4, reason="requires gfx950 dispatch")
def test_decode_dispatch_uses_temporary_partials_only_in_warmup(monkeypatch):
    from tokenspeed_kernel.ops.gemm import gluon
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import decode

    cached_partials = torch.empty(64, dtype=torch.float32)

    def launch(a, *args, allocate_partials, **kwargs):
        assert callable(allocate_partials)
        return allocate_partials(a.device, cached_partials.numel())

    monkeypatch.setattr(gluon, "_mm_mxfp8_decode_impl", launch)
    monkeypatch.setattr(gluon, "zeroed_state", torch.zeros)
    monkeypatch.setattr(decode, "stream_scratch", lambda *args: cached_partials)

    a = torch.empty((1, 256), dtype=torch.float8_e4m3fn)
    b = torch.empty((256, 256), dtype=torch.float8_e4m3fn)
    a_scales = torch.empty((1, 8), dtype=torch.uint8)
    b_scales = torch.empty((256, 8), dtype=torch.uint8)
    run = partial(
        gluon.gluon_mm_mxfp8_decode_gfx950,
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
    )
    assert run() is cached_partials
    with gluon.mxfp8_decode_warmup():
        first, second = run(), run()
        assert (first.shape, first.dtype) == (cached_partials.shape, torch.float32)
        assert first.data_ptr() != cached_partials.data_ptr()
        assert first.data_ptr() != second.data_ptr()
    assert run() is cached_partials


class _CheckpointLinear(ReplicatedLinear):
    def load_weights(self, weights):
        parameters = dict(self.named_parameters())
        for name, value in weights:
            parameters[name].weight_loader(parameters[name], value)


def _load_checkpoint_linear(tmp_path, monkeypatch, n, k, *, saver):
    weight = torch.full((n, k), 0.5).to(torch.float8_e4m3fn)
    scales = torch.full((n, k // 32), 127, dtype=torch.uint8)
    save_file(
        {"weight": weight, "weight_scale_inv": scales},
        str(tmp_path / "model.safetensors"),
    )
    # The checkpoint and linear are real. Supply the metadata and constructor
    # for this fixture without a model architecture.
    monkeypatch.setattr(
        loader,
        "_initialize_model",
        lambda *_: _CheckpointLinear(
            k, n, bias=False, params_dtype=torch.bfloat16, quant_config=_config()
        ),
    )
    monkeypatch.setitem(global_server_args_dict, "dense_gemm_backend", "auto")
    layer = WeightLoader.load_model(
        model_config=SimpleNamespace(
            model_path=str(tmp_path),
            revision=None,
            dtype=torch.bfloat16,
            mapping=Mapping(rank=0),
        ),
        server_args=SimpleNamespace(
            kv_cache_dtype="auto",
            load_format="safetensors",
            download_dir=None,
            model_loader_extra_config={},
            ext_yaml=None,
            weight_loader_prefetch_checkpoints=False,
            weight_loader_prefetch_num_threads=1,
            weight_memory_policy=None,
            model_update_draft_weights=None,
            enable_memory_saver=False,
            peer_prefix_port=None,
        ),
        device="cuda",
        gpu_id=torch.cuda.current_device(),
        memory_saver_adapter=saver,
        checkpoint_load_group=None,
        is_draft_worker=False,
    )
    assert torch.equal(layer.weight.view(torch.uint8).cpu(), weight.view(torch.uint8))
    assert torch.equal(layer.weight_scale_inv.cpu(), scales)
    return layer


@pytest.mark.skipif(not current_platform().is_cdna4, reason="requires gfx950")
@pytest.mark.parametrize(
    ("n", "k", "last_row"), [(2048, 2048, 256), (256, 160, 513), (256, 256, 513)]
)
@torch.inference_mode()
def test_loaded_linear_warms_all_decode_rows(tmp_path, monkeypatch, n, k, last_row):
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        gluon_mm_mxfp8_decode_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.quantization import (
        gluon_quantize_fp8_group32_ue8m0_gfx950,
    )

    path = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("kernel_test_utils", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    kernels = (gluon_mm_mxfp8_decode_gfx950, gluon_quantize_fp8_group32_ue8m0_gfx950)
    for kernel in kernels:
        kernel.device_caches.clear()

    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda")
    layer = _load_checkpoint_linear(tmp_path, monkeypatch, n, k, saver=saver)
    capture = ShapeCapture()
    capture.enabled = True
    monkeypatch.setattr(ShapeCapture, "_instance", capture)
    with helpers.assert_no_triton_compile(*kernels):
        for dtype in (torch.bfloat16, torch.float16):
            inputs = torch.ones((last_row + 1, k), device="cuda", dtype=dtype)
            codes, scales = quantize_fp8(
                inputs, granularity="token_group", group_size=32, scale_encoding="ue8m0"
            )
            for m in range(1, last_row + 1):
                y = layer.quant_method._apply_block(
                    layer, inputs[:m], None, None, dtype, None
                )
                assert capture._records[-1].kernel_name == kernels[0].__name__
                y_prequantized = layer.quant_method._apply_block(
                    layer, codes[1 : m + 1], None, scales[1 : m + 1], dtype, None
                )
                assert torch.equal(y, y_prequantized)
                assert torch.all(y == 0.5 * k)


@pytest.mark.skipif(not current_platform().is_cdna4, reason="requires gfx950")
def test_decode_warmup_releases_temporary_buffers(tmp_path, monkeypatch):
    before = torch.cuda.memory_allocated()
    saver = TorchMemorySaverAdapter.create(enable=False, device="cuda")
    layer = _load_checkpoint_linear(tmp_path, monkeypatch, 2048, 2048, saver=saver)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    allocated = torch.cuda.memory_allocated()
    assert allocated - before == sum(p.nbytes for p in layer.parameters())
    reserved = torch.cuda.memory_reserved()
    for _ in range(2):
        warmup_mxfp8_linear_decode(layer)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.cuda.memory_reserved() == reserved


def _check_decode_after_weight_release(checkpoint_dir):
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    set_zeroed_state_region(partial(saver.named_region, "workspace"))
    with pytest.MonkeyPatch.context() as monkeypatch:
        layer = _load_checkpoint_linear(
            Path(checkpoint_dir), monkeypatch, 2048, 2048, saver=saver
        )
        pointers = [tensor.data_ptr() for tensor in layer.parameters()]
        for rows in (65, 193):
            inputs = torch.ones((rows, 2048), device="cuda", dtype=torch.bfloat16)
            reference = layer(inputs)[0].cpu()
            del inputs
            torch.cuda.synchronize()
            saver.pause(tag="weights")
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                ordinary_segments = [
                    segment
                    for segment in torch.cuda.memory_snapshot()
                    if segment["device"] == torch.cuda.current_device()
                    and tuple(segment["segment_pool_id"]) == (0, 0)
                ]
                assert not ordinary_segments
            finally:
                saver.resume(tag="weights")

            assert [tensor.data_ptr() for tensor in layer.parameters()] == pointers
            inputs = torch.ones((rows, 2048), device="cuda", dtype=torch.bfloat16)
            assert torch.equal(layer(inputs)[0].cpu(), reference)
            del inputs


@pytest.mark.skipif(not current_platform().is_cdna4, reason="requires gfx950")
def test_decode_warmup_survives_weight_release(tmp_path):
    memory_saver = pytest.importorskip("torch_memory_saver")
    try:
        with memory_saver.configure_subprocess():
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys\n"
                    "from test.runtime.test_fp8_linear_mxfp8 import "
                    "_check_decode_after_weight_release\n"
                    "_check_decode_after_weight_release(sys.argv[1])",
                    str(tmp_path),
                ],
                cwd=Path(__file__).resolve().parents[2],
                check=True,
                timeout=180,
            )
    except RuntimeError as error:
        if "torch_memory_saver: could not detect CUDA runtime" not in str(error):
            raise
        pytest.skip("requires ROCm torch_memory_saver preload hooks")
