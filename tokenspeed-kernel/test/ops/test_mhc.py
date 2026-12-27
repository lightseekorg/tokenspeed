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
from tokenspeed_kernel.numerics.torch.residual import torch_mhc_pre
from tokenspeed_kernel.ops.residual import mhc_init, mhc_stream_mean
from tokenspeed_kernel.ops.residual.triton import (
    _mhc_init_kernel,
    _mhc_stream_mean4_kernel,
    triton_mhc_pre,
)
from tokenspeed_kernel.selection import kernel_override
from utils import assert_no_triton_compile, recorded_triton_launches

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_tiled_hc4_prefill_matches_reference() -> None:
    generator = torch.Generator(device="cuda").manual_seed(123)
    residual = torch.randn(
        (257, 4, 64), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    fn = torch.randn((24, 256), device="cuda", dtype=torch.float32, generator=generator)
    hc_scale = torch.tensor([0.7, 1.1, 0.5], device="cuda", dtype=torch.float32)
    hc_base = torch.randn(24, device="cuda", dtype=torch.float32, generator=generator)
    args = (residual, fn, hc_scale, hc_base, 1e-6, 1e-5, 3)

    actual = triton_mhc_pre(*args, norm_weight=None, norm_eps=None)
    expected = torch_mhc_pre(*args, None, None)

    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_tensor.float(), expected_tensor.float(), rtol=2e-2, atol=2e-2
        )


def _check_mhc_init(hidden, actual, hc_mult):
    residual, pre = actual
    expected = hidden[:, None, :].repeat(1, hc_mult, 1)
    expected_pre = torch.zeros(hidden.shape[0], hc_mult, device=hidden.device)
    expected_pre[:, 0] = 1
    torch.testing.assert_close(residual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pre, expected_pre, rtol=0, atol=0)
    assert residual.is_contiguous() and pre.is_contiguous()
    # Streams must be independent, including when the source was an expanded view.
    if hidden.shape[0] and hc_mult > 1:
        untouched = residual[:, 1].clone()
        residual[:, 0].zero_()
        torch.testing.assert_close(residual[:, 1], untouched, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [0, 6, 12, 24, 48, 96, 192, 2049])
@pytest.mark.parametrize("width", [129, 5120])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("hc_mult", [1, 4])
def test_mhc_init(rows, width, dtype, hc_mult):
    hidden = torch.randn(rows, width, device="cuda", dtype=dtype)
    _check_mhc_init(hidden, mhc_init(hidden, hc_mult), hc_mult)


@pytest.mark.parametrize("layout", ["transpose", "slice", "expand"])
def test_mhc_init_strided(layout):
    if layout == "transpose":
        hidden = torch.randn(5120, 24, device="cuda", dtype=torch.bfloat16).T
    elif layout == "slice":
        hidden = torch.randn(48, 10240, device="cuda", dtype=torch.bfloat16)[::2, ::2]
    else:
        hidden = torch.randn(1, 5120, device="cuda", dtype=torch.bfloat16).expand(
            24, -1
        )
    _check_mhc_init(hidden, mhc_init(hidden, 4), 4)


def test_mhc_init_large_inner_stride():
    stride = 1 << 30
    elements = 4 * stride + 1
    needed = elements * torch.bfloat16.itemsize
    if torch.cuda.mem_get_info()[0] < needed + (256 << 20):
        pytest.skip("requires 8 GiB of free device memory")
    storage = torch.empty(elements, device="cuda", dtype=torch.bfloat16)
    # Keep wrapped addresses inside the allocation so overflow fails by value.
    storage[0] = -17
    hidden = storage.as_strided((1, 3), (0, stride), storage_offset=2 * stride)
    hidden.copy_(torch.tensor([[1, 2, 3]], device="cuda", dtype=hidden.dtype))
    _check_mhc_init(hidden, mhc_init(hidden, 4), 4)


def test_mhc_init_runtime_rows_and_strides_do_not_compile():
    # Warm once, then vary row count and both embedding strides.
    hidden = torch.randn(6, 5120, device="cuda", dtype=torch.bfloat16)
    mhc_init(hidden, 4)
    with assert_no_triton_compile(_mhc_init_kernel):
        for rows in [12, 24, 48, 96, 192]:
            hidden = torch.randn(rows * 2, 10240, device="cuda", dtype=torch.bfloat16)[
                ::2, ::2
            ]
            _check_mhc_init(hidden, mhc_init(hidden, 4), 4)


def test_mhc_init_graph_replay_then_eager():
    hidden = torch.randn(24, 5120, device="cuda", dtype=torch.bfloat16)
    mhc_init(hidden, 4)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = mhc_init(hidden, 4)
    hidden.normal_()
    graph.replay()
    # Eager outputs survive another graph replay and own independent storage.
    eager = mhc_init(hidden, 4)
    expected = hidden.clone()
    hidden.normal_()
    graph.replay()
    _check_mhc_init(expected, eager, 4)
    _check_mhc_init(hidden, captured, 4)


@pytest.mark.parametrize("rows", [0, 1, 17, 256, 1152])
@pytest.mark.parametrize("width", [96, 1024, 5120])
def test_mhc_stream_mean_matches_torch_exact(rows, width):
    """Verify 4-stream BF16 Triton mean matches PyTorch bit-for-bit."""
    generator = torch.Generator(device="cuda").manual_seed(41)
    residual = torch.randn(
        (rows, 4, width), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    with recorded_triton_launches() as launches:
        actual = mhc_stream_mean(residual)
    expected = residual.mean(dim=1)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)
    used_triton = any("_mhc_stream_mean4_kernel" in name for name in launches)
    assert used_triton == (rows > 0)


def test_mhc_stream_mean_fallback_and_strided():
    """Verify strided views use Triton and other shapes/devices fall back."""
    generator = torch.Generator(device="cuda").manual_seed(42)
    base = torch.randn(
        (40, 8, 5120), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    strided = base[1::2, 1::2, :]
    with recorded_triton_launches() as launches:
        got_strided = mhc_stream_mean(strided)
    assert any("_mhc_stream_mean4_kernel" in name for name in launches)
    assert torch.equal(got_strided, strided.mean(dim=1))

    two_stream = base[:16, :2, :]
    with recorded_triton_launches() as launches:
        got_two = mhc_stream_mean(two_stream)
    assert not any("_mhc_stream_mean4_kernel" in name for name in launches)
    assert torch.equal(got_two, two_stream.mean(dim=1))
    with kernel_override("residual", "mhc_stream_mean", "triton_mhc_stream_mean"):
        with pytest.raises(ValueError, match="4 streams"):
            mhc_stream_mean(two_stream)

    fp32_res = base[:16, :4, :].float()
    with recorded_triton_launches() as launches:
        got_fp32 = mhc_stream_mean(fp32_res)
    assert not any("_mhc_stream_mean4_kernel" in name for name in launches)
    torch.testing.assert_close(got_fp32, fp32_res.mean(dim=1), rtol=0, atol=0)

    cpu_res = base[:8, :4, :64].cpu()
    with recorded_triton_launches() as launches:
        got_cpu = mhc_stream_mean(cpu_res)
    assert not any("_mhc_stream_mean4_kernel" in name for name in launches)
    assert torch.equal(got_cpu, cpu_res.mean(dim=1))


def test_mhc_stream_mean_does_not_recompile_across_rows_and_strides():
    """Varying batch sizes and 16-aligned strides must not recompile."""
    _mhc_stream_mean4_kernel.device_caches.clear()
    warm = torch.randn((16, 4, 5120), device="cuda", dtype=torch.bfloat16)
    mhc_stream_mean(warm)
    with assert_no_triton_compile(_mhc_stream_mean4_kernel):
        for rows in (1, 15, 16, 17, 64, 193):
            contiguous = torch.randn(
                (rows, 4, 5120), device="cuda", dtype=torch.bfloat16
            )
            with recorded_triton_launches() as launches:
                got = mhc_stream_mean(contiguous)
            assert any("_mhc_stream_mean4_kernel" in name for name in launches)
            assert torch.equal(got, contiguous.mean(dim=1))
        # Padded 16-aligned stream and row strides stay on the same binary.
        strided = torch.randn((74, 4, 5136), device="cuda", dtype=torch.bfloat16)[
            ::2, :, :5120
        ]
        assert strided.data_ptr() % 16 == 0
        assert strided.stride(0) % 16 == 0 and strided.stride(1) % 16 == 0
        with recorded_triton_launches() as launches:
            got_strided = mhc_stream_mean(strided)
        assert any("_mhc_stream_mean4_kernel" in name for name in launches)
        assert torch.equal(got_strided, strided.mean(dim=1))
    # Unaligned 2-byte-shifted views also stay bit-exact.
    unaligned = torch.randn((37, 4, 5121), device="cuda", dtype=torch.bfloat16)[
        :, :, 1:
    ]
    assert unaligned.data_ptr() % 16 == 2
    assert unaligned.stride(1) % 2 == 1
    with recorded_triton_launches() as launches:
        got_unaligned = mhc_stream_mean(unaligned)
    assert any("_mhc_stream_mean4_kernel" in name for name in launches)
    assert torch.equal(got_unaligned, unaligned.mean(dim=1))


def test_mhc_stream_mean_large_offset_past_2gib():
    """Verify int64 row and stream offsets read past 2^31 elements cleanly."""
    guard = 1 << 31
    stride_m = (1 << 30) + 128
    stride_s = 3 << 28  # 3 * stride_s = 2.25 * 2^30 > 2^31 elements.
    elements = guard + max(2 * stride_m + 4 * 5120, 3 * stride_s + 5120)
    needed = elements * torch.bfloat16.itemsize
    if torch.cuda.mem_get_info()[0] < needed + (256 << 20):
        pytest.skip("requires > 9 GiB of free device memory")
    storage = torch.zeros(elements, device="cuda", dtype=torch.bfloat16)
    # Keep wrapped signed int32 addresses inside storage so overflow fails
    # by value instead of faulting.
    storage[: 4 * 5120] = -13.0
    storage[(1 << 28) : (1 << 28) + 5120] = -13.0
    generator = torch.Generator(device="cuda").manual_seed(43)
    tail = torch.randn(
        (4, 5120), device="cuda", dtype=torch.bfloat16, generator=generator
    )

    # Row offset 2 * stride_m > 2^31 elements.
    row_view = storage.as_strided(
        (3, 4, 5120), (stride_m, 5120, 1), storage_offset=guard
    )
    row_view[2].copy_(tail)
    actual_row = mhc_stream_mean(row_view)
    assert torch.equal(actual_row[2], tail.mean(dim=0))

    # Stream offset 3 * stride_s > 2^31 elements.
    stream_view = storage.as_strided(
        (1, 4, 5120), (5120, stride_s, 1), storage_offset=guard
    )
    stream_view[0].copy_(tail)
    actual_stream = mhc_stream_mean(stream_view)
    assert torch.equal(actual_stream[0], tail.mean(dim=0))
