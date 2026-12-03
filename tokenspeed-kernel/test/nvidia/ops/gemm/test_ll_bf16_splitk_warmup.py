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

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    InterconnectInfo,
    Platform,
    PlatformInfo,
)
from tokenspeed_kernel.thirdparty.cute_dsl.ll_bf16 import (
    LLBf16Router,
    splitk_config_for,
    splitk_configs,
)

_BLACKWELL_PLATFORM = PlatformInfo(
    vendor="nvidia",
    arch_version=ArchVersion(10, 0),
    device_name="NVIDIA B200",
    device_count=8,
    total_memory=192 * (1024**3),
    memory_bandwidth=8000.0,
    sm_count=160,
    max_threads_per_sm=2048,
    max_shared_memory_per_sm=262144,
    sm_features=frozenset(
        {
            "tensor_core:f16",
            "tensor_core:int8",
            "tensor_core:f8",
            "tensor_core:f4",
            "memory:async_copy",
            "memory:tma",
            "compute:cluster",
        }
    ),
    runtime_features=frozenset({"runtime:cuda_graph"}),
    interconnect=InterconnectInfo(topology="nvlink_full"),
)

_CPU_PLATFORM = PlatformInfo(
    vendor="cpu",
    arch_version=ArchVersion(0, 0),
    device_name="CPU",
    device_count=0,
    total_memory=0,
    memory_bandwidth=0.0,
    sm_count=0,
    max_threads_per_sm=0,
    max_shared_memory_per_sm=0,
)


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting CUDA metadata for host-only tests."""

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)


@pytest.fixture(autouse=True)
def _ensure_platform_on_cpu_host():
    """Supply a synthetic platform on CPU-only hosts."""
    if Platform._instance is not None or torch.cuda.is_available():
        yield
        return
    Platform.override(_CPU_PLATFORM)
    try:
        yield
    finally:
        Platform.reset()


def test_splitk_configs_covers_every_m_threshold():
    """Verify splitk_configs includes every M-threshold variant."""
    configs = splitk_configs()
    assert len(configs) >= 2
    assert splitk_config_for(8) in configs
    assert splitk_config_for(16) in configs
    assert splitk_config_for(17) in configs
    assert splitk_config_for(32) in configs
    assert splitk_config_for(16) != splitk_config_for(17)


def test_supports_splitk_k_rejects_narrow_projections():
    """Verify supports_splitk_k rejects K values below the split-K floor."""
    assert not LLBf16Router.supports_splitk_k(320)
    assert not LLBf16Router.supports_splitk_k(512)
    assert LLBf16Router.supports_splitk_k(1024)
    assert LLBf16Router.supports_splitk_k(7168)


def test_warm_splitk_rejects_unsupported_out_dtype():
    """Reject output dtypes outside the router's supported set."""
    router = LLBf16Router()
    with pytest.raises(ValueError, match="out_dtype"):
        router.warm_splitk(
            torch.device("cpu"),
            out_dtype=torch.float16,
            has_bias=False,
            enable_pdl=False,
        )


def test_warm_splitk_skips_pre_hopper_and_cpu(monkeypatch):
    """Return cleanly without compiling on CPU and pre-Hopper devices."""
    router = LLBf16Router()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))

    assert (
        router.warm_splitk(
            torch.device("cpu"),
            out_dtype=torch.float32,
            has_bias=False,
            enable_pdl=False,
        )
        is None
    )
    assert (
        router.warm_splitk(
            torch.device("cuda", 0),
            out_dtype=torch.float32,
            has_bias=False,
            enable_pdl=False,
        )
        is None
    )


def test_warm_ll_bf16_splitk_is_noop_on_cpu_tensors(monkeypatch):
    """Wide CPU tensors return cleanly from warm_ll_bf16_splitk."""
    from tokenspeed_kernel.ops.gemm import cute_dsl

    monkeypatch.setattr(cute_dsl, "current_platform", lambda: _BLACKWELL_PLATFORM)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    x = torch.zeros((64, 7168), dtype=torch.bfloat16)
    w = torch.zeros((896, 7168), dtype=torch.bfloat16)
    assert (
        cute_dsl.warm_ll_bf16_splitk(
            x, w, out_dtype=torch.float32, has_bias=False, enable_pdl=False
        )
        is None
    )


def test_warm_ll_bf16_splitk_skips_narrow_weights(monkeypatch):
    """Narrow CUDA weights (K=512) return cleanly from warm_ll_bf16_splitk."""
    from tokenspeed_kernel.ops.gemm import cute_dsl

    monkeypatch.setattr(cute_dsl, "current_platform", lambda: _BLACKWELL_PLATFORM)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (10, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    x_narrow = torch.zeros((64, 512), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    w_narrow = torch.zeros((32, 512), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    assert (
        cute_dsl.warm_ll_bf16_splitk(
            x_narrow,
            w_narrow,
            out_dtype=torch.float32,
            has_bias=False,
            enable_pdl=False,
        )
        is None
    )


def test_block_scaled_router_mm_runs_under_kernel_warmup(monkeypatch):
    """Run block_scaled_router_mm under kernel_warmup and check FP32 output."""
    from tokenspeed_kernel.ops.gemm import cute_dsl
    from tokenspeed_kernel.ops.moe import block_scaled
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    monkeypatch.setattr(cute_dsl, "current_platform", lambda: _BLACKWELL_PLATFORM)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # Pin GPU fast paths off so _FakeCudaTensor cannot dispatch a real CUDA
    # kernel onto host memory on GPU runners if token thresholds change.
    monkeypatch.setattr(
        block_scaled, "skinny_mm_supported", lambda *args, **kwargs: False
    )
    monkeypatch.setattr(
        block_scaled, "ll_bf16_router_supported", lambda *args, **kwargs: False
    )
    monkeypatch.setattr(
        block_scaled,
        "mm",
        lambda a, b, *, out_dtype: torch.mm(
            a.as_subclass(torch.Tensor).float(),
            b.as_subclass(torch.Tensor).float().T,
        ).to(out_dtype),
    )

    torch.manual_seed(0)
    x = torch.randn((64, 1024), dtype=torch.bfloat16)
    w = torch.randn((32, 1024), dtype=torch.bfloat16)
    expected = torch.mm(x.float(), w.float().T)
    x_cuda = x.as_subclass(_FakeCudaTensor)
    w_cuda = w.as_subclass(_FakeCudaTensor)

    with kernel_warmup(enabled=True):
        out = block_scaled.block_scaled_router_mm(x_cuda, w_cuda, solution=None)

    assert out.shape == (64, 32)
    assert out.dtype is torch.float32
    torch.testing.assert_close(out, expected)


def test_dsv4_linear_fp32_runs_under_kernel_warmup():
    """Run dsv4_linear_fp32 under kernel_warmup and check FP32 output."""
    from tokenspeed_kernel.ops import gemm
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    previous_platform = Platform._instance
    # Override to a CPU platform so select_kernel takes the host reference path
    # on both CPU-only and GPU runners without monkeypatching dispatch.
    Platform.override(_CPU_PLATFORM)
    try:
        torch.manual_seed(1)
        x = torch.randn((64, 1024), dtype=torch.bfloat16)
        w = torch.randn((32, 1024), dtype=torch.bfloat16)
        expected = torch.mm(x.float(), w.float().T)
        with kernel_warmup(enabled=True):
            out = gemm.dsv4_linear_fp32(x, w)
    finally:
        if previous_platform is None:
            Platform.reset()
        else:
            Platform.override(previous_platform)

    assert out.shape == (64, 32)
    assert out.dtype is torch.float32
    torch.testing.assert_close(out, expected)
