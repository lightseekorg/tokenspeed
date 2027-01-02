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

"""Correctness, no-recompile, and int64-offset tests for wide residual kernels."""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.ops.residual import (
    wide_residual_init,
    wide_residual_read,
    wide_residual_readout,
    wide_residual_write,
    wide_residual_write_read,
)
from tokenspeed_kernel.ops.residual._triton.wide_residual import (
    _wide_residual_fused_kernel,
    _wide_residual_init_kernel,
    _wide_residual_write_kernel,
)
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

platform = current_platform()

pytestmark = pytest.mark.skipif(
    not (platform.is_nvidia or platform.is_amd),
    reason="wide residual Triton kernels require an NVIDIA or AMD GPU",
)

EPS = 1e-5
MAX_FORGET = 0.1


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-5
    if dtype == torch.float16:
        return 2e-3, 2e-3
    return 1.6e-2, 1.6e-2


def _ref_init(
    hidden_states: torch.Tensor,
    num_streams: int,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out = hidden_states if output_dtype is None else hidden_states.to(output_dtype)
    return out.repeat(*([1] * (out.ndim - 1)), num_streams)


def _ref_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    eps: float | None = None,
) -> torch.Tensor:
    num_streams = read_logit.shape[0]
    x = streams.unflatten(-1, (num_streams, -1)).float()
    factors = torch.sigmoid(read_logit.float()).view(
        *([1] * (x.ndim - 2)), num_streams, 1
    )
    mix = (factors * x).sum(dim=-2)
    if norm_weight is None:
        return mix.to(streams.dtype)
    assert eps is not None
    x_norm_in = mix.to(norm_weight.dtype).float()
    inv_rms = torch.rsqrt(x_norm_in.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_norm_in * inv_rms * norm_weight.float()).to(norm_weight.dtype)


def _ref_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    extra_update: torch.Tensor | None = None,
) -> torch.Tensor:
    num_streams = write_logit.shape[0]
    x = streams.unflatten(-1, (num_streams, -1)).float()
    u = update.float()
    if extra_update is not None:
        u = u + extra_update.float()
    shape = (*([1] * (x.ndim - 2)), num_streams, 1)
    write_scale = (2.0 * torch.sigmoid(write_logit.float())).view(shape)
    retention = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(shape)
    return (x * retention + u.unsqueeze(-2) * write_scale).to(streams.dtype).flatten(-2)


def _make_tensors(
    rows: int,
    hidden_size: int,
    num_streams: int,
    stream_dtype: torch.dtype,
    logit_dtype: torch.dtype,
    device: str,
    seed: int,
):
    g = torch.Generator(device=device).manual_seed(seed)
    streams = torch.randn(
        (rows, num_streams * hidden_size),
        device=device,
        generator=g,
        dtype=torch.float32,
    ).to(stream_dtype)
    update = torch.randn(
        (rows, hidden_size), device=device, generator=g, dtype=torch.float32
    ).to(stream_dtype)
    extra_update = torch.randn(
        (rows, hidden_size), device=device, generator=g, dtype=torch.float32
    ).to(stream_dtype)
    write_logit = torch.randn(
        (num_streams,), device=device, generator=g, dtype=torch.float32
    ).to(logit_dtype)
    retention_logit = torch.randn(
        (num_streams,), device=device, generator=g, dtype=torch.float32
    ).to(logit_dtype)
    read_logit1 = torch.randn(
        (num_streams,), device=device, generator=g, dtype=torch.float32
    ).to(logit_dtype)
    read_logit2 = torch.randn(
        (num_streams,), device=device, generator=g, dtype=torch.float32
    ).to(logit_dtype)
    norm_weight1 = (0.5 + torch.rand((hidden_size,), device=device, generator=g)).to(
        stream_dtype
    )
    norm_weight2 = (0.5 + torch.rand((hidden_size,), device=device, generator=g)).to(
        stream_dtype
    )
    return (
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        read_logit1,
        read_logit2,
        norm_weight1,
        norm_weight2,
    )


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 17, 128])
@pytest.mark.parametrize("hidden_size", [384, 3072, 5632])
@pytest.mark.parametrize("num_streams", [2, 3, 4])
@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    [
        (torch.bfloat16, None),
        (torch.float16, None),
        (torch.float32, None),
        (torch.bfloat16, torch.float32),
    ],
)
def test_wide_residual_init_matches_reference(
    num_tokens, hidden_size, num_streams, in_dtype, out_dtype, device
):
    g = torch.Generator(device=device).manual_seed(11)
    hidden = torch.randn(
        (num_tokens, hidden_size), device=device, generator=g, dtype=torch.float32
    ).to(in_dtype)
    actual = wide_residual_init(hidden, num_streams, output_dtype=out_dtype)
    expected = _ref_init(hidden, num_streams, output_dtype=out_dtype)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_tokens", [0, 1, 2, 3, 7, 16, 17, 33, 513])
@pytest.mark.parametrize("hidden_size", [384, 3072, 5632])
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("logit_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_norm", [False, True])
def test_wide_residual_read_matches_reference(
    num_tokens, hidden_size, stream_dtype, logit_dtype, with_norm, device
):
    (
        streams,
        _,
        _,
        _,
        _,
        read_logit1,
        _,
        norm_weight1,
        _,
    ) = _make_tensors(
        num_tokens, hidden_size, 3, stream_dtype, logit_dtype, device, seed=19
    )
    weight = norm_weight1 if with_norm else None
    eps = EPS if with_norm else None
    actual = wide_residual_read(streams, read_logit1, norm_weight=weight, eps=eps)
    expected = _ref_read(streams, read_logit1, norm_weight=weight, eps=eps)
    atol, rtol = _tolerances(stream_dtype)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("num_tokens", [0, 1, 3, 16, 33, 257])
@pytest.mark.parametrize("hidden_size", [384, 3072, 5632])
@pytest.mark.parametrize("num_streams", [2, 3, 4])
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("has_extra", [False, True])
def test_wide_residual_write_matches_reference(
    num_tokens, hidden_size, num_streams, stream_dtype, has_extra, device
):
    (
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        _,
        _,
        _,
        _,
    ) = _make_tensors(
        num_tokens,
        hidden_size,
        num_streams,
        stream_dtype,
        torch.float32,
        device,
        seed=23,
    )
    extra = extra_update if has_extra else None
    actual = wide_residual_write(
        streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        extra_update=extra,
    )
    expected = _ref_write(
        streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        extra_update=extra,
    )
    atol, rtol = _tolerances(stream_dtype)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_wide_residual_write_preserves_fp32_retention_near_one(device):
    """FP32 retention math must preserve small forget terms that round to 1.0 in BF16."""
    streams = torch.full((4, 3 * 256), 1024.0, dtype=torch.bfloat16, device=device)
    update = torch.zeros((4, 256), dtype=torch.bfloat16, device=device)
    write_logit = torch.zeros(3, dtype=torch.float32, device=device)
    # retention = 1 - 0.1 * sigmoid(-2.0) ~= 0.9881, so 1024 * retention ~= 1011.8 -> 1012 != 1024.
    retention_logit = torch.full((3,), 2.0, dtype=torch.float32, device=device)
    out = wide_residual_write(streams, update, write_logit, retention_logit, 0.1)
    expected = _ref_write(streams, update, write_logit, retention_logit, 0.1)
    assert torch.equal(out, expected)
    assert not torch.equal(out, streams)
    # NemoChonk init retention (~0.999 at retention_logit=4.6) rounds to 1.0 in
    # BF16. With U = -1024 and write scale 1, FP32 retention leaves about -1.02
    # where retention rounded to BF16 first would leave exactly 0.
    retention_logit_init = torch.full((3,), 4.6, dtype=torch.float32, device=device)
    update_init = torch.full((4, 256), -1024.0, dtype=torch.bfloat16, device=device)
    out_init = wide_residual_write(
        streams, update_init, write_logit, retention_logit_init, 0.1
    )
    expected_init = _ref_write(
        streams, update_init, write_logit, retention_logit_init, 0.1
    )
    assert torch.equal(out_init, expected_init)
    assert torch.all(out_init.float() < -1.0)


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 17, 64, 513])
@pytest.mark.parametrize("hidden_size", [384, 3072, 5632])
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("has_extra", [False, True])
@pytest.mark.parametrize("has_read2", [False, True])
@pytest.mark.parametrize("fused_norm", [True, False])
def test_wide_residual_write_read_matches_reference_and_unfused(
    num_tokens, hidden_size, stream_dtype, has_extra, has_read2, fused_norm, device
):
    (
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        read_logit1,
        read_logit2,
        norm_weight1,
        norm_weight2,
    ) = _make_tensors(
        num_tokens, hidden_size, 3, stream_dtype, torch.float32, device, seed=31
    )
    extra = extra_update if has_extra else None
    w1 = norm_weight1 if fused_norm else None
    e1 = EPS if fused_norm else None
    rl2 = read_logit2 if has_read2 else None
    w2 = norm_weight2 if (has_read2 and fused_norm) else None
    e2 = EPS if (has_read2 and fused_norm) else None

    new_streams, out1, out2 = wide_residual_write_read(
        streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        read_logit1,
        w1,
        e1,
        extra_update=extra,
        read_logit2=rl2,
        norm_weight2=w2,
        eps2=e2,
    )

    ref_streams = _ref_write(
        streams, update, write_logit, retention_logit, MAX_FORGET, extra_update=extra
    )
    ref_out1 = _ref_read(ref_streams, read_logit1, norm_weight=w1, eps=e1)
    atol, rtol = _tolerances(stream_dtype)
    torch.testing.assert_close(new_streams, ref_streams, atol=atol, rtol=rtol)
    torch.testing.assert_close(out1, ref_out1, atol=atol, rtol=rtol)

    # Fused write+read must also match unfused write followed by read.
    unfused_streams = wide_residual_write(
        streams, update, write_logit, retention_logit, MAX_FORGET, extra_update=extra
    )
    unfused_out1 = wide_residual_read(
        unfused_streams, read_logit1, norm_weight=w1, eps=e1
    )
    assert torch.equal(new_streams, unfused_streams)
    assert torch.equal(out1, unfused_out1)

    if has_read2:
        assert out2 is not None
        ref_out2 = _ref_read(ref_streams, read_logit2, norm_weight=w2, eps=e2)
        unfused_out2 = wide_residual_read(
            unfused_streams, read_logit2, norm_weight=w2, eps=e2
        )
        torch.testing.assert_close(out2, ref_out2, atol=atol, rtol=rtol)
        assert torch.equal(out2, unfused_out2)
    else:
        assert out2 is None


@pytest.mark.parametrize("num_tokens", [0, 1, 13, 257])
@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("stream_dtype", [torch.bfloat16, torch.float32])
def test_wide_residual_readout_matches_reference(
    num_tokens, hidden_size, stream_dtype, device
):
    (
        streams,
        _,
        _,
        _,
        _,
        read_logit1,
        _,
        norm_weight1,
        _,
    ) = _make_tensors(
        num_tokens, hidden_size, 3, stream_dtype, torch.float32, device, seed=41
    )
    weight = norm_weight1.to(torch.bfloat16)
    actual = wide_residual_readout(streams, read_logit1, weight, EPS)
    expected = _ref_read(streams, read_logit1, norm_weight=weight, eps=EPS)
    atol, rtol = _tolerances(weight.dtype)
    assert actual.shape == expected.shape
    assert actual.dtype == weight.dtype
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_3d_and_strided_2d_layouts(device):
    batch, seq, hidden, num_streams = 3, 5, 256, 3
    (
        streams_2d,
        update_2d,
        _,
        write_logit,
        retention_logit,
        read_logit1,
        _,
        norm_weight1,
        _,
    ) = _make_tensors(
        batch * seq, hidden, num_streams, torch.bfloat16, torch.float32, device, seed=51
    )
    streams_3d = streams_2d.view(batch, seq, num_streams * hidden)
    update_3d = update_2d.view(batch, seq, hidden)
    ns_3d, out_3d, _ = wide_residual_write_read(
        streams_3d,
        update_3d,
        write_logit,
        retention_logit,
        MAX_FORGET,
        read_logit1,
        norm_weight1,
        EPS,
    )
    ns_2d, out_2d, _ = wide_residual_write_read(
        streams_2d,
        update_2d,
        write_logit,
        retention_logit,
        MAX_FORGET,
        read_logit1,
        norm_weight1,
        EPS,
    )
    assert ns_3d.shape == (batch, seq, num_streams * hidden)
    assert out_3d.shape == (batch, seq, hidden)
    assert torch.equal(ns_3d.reshape(-1, num_streams * hidden), ns_2d)
    assert torch.equal(out_3d.reshape(-1, hidden), out_2d)

    # Non-contiguous strided 2D view (e.g. sliced columns of a wider buffer).
    pad = 17  # intentionally not a multiple of 16
    wide_buf = torch.randn(
        (batch * seq, num_streams * hidden + pad),
        dtype=torch.bfloat16,
        device=device,
    )
    strided_streams = wide_buf[:, : num_streams * hidden]
    assert not strided_streams.is_contiguous() and strided_streams.stride(1) == 1
    out_strided = wide_residual_read(
        strided_streams, read_logit1, norm_weight=norm_weight1, eps=EPS
    )
    out_contig = wide_residual_read(
        strided_streams.contiguous(), read_logit1, norm_weight=norm_weight1, eps=EPS
    )
    assert torch.equal(out_strided, out_contig)


def test_validation_errors(device):
    (
        streams,
        update,
        _,
        write_logit,
        retention_logit,
        read_logit1,
        read_logit2,
        norm_weight1,
        norm_weight2,
    ) = _make_tensors(4, 128, 3, torch.bfloat16, torch.float32, device, seed=61)

    with pytest.raises(ValueError, match="num_streams"):
        wide_residual_init(update, 0)
    with pytest.raises(ValueError, match="together"):
        wide_residual_read(streams, read_logit1, norm_weight=norm_weight1, eps=None)
    with pytest.raises(ValueError, match="together"):
        wide_residual_read(streams, read_logit1, norm_weight=None, eps=EPS)
    with pytest.raises(ValueError, match="eps"):
        wide_residual_read(streams, read_logit1, norm_weight=norm_weight1, eps=0.0)
    with pytest.raises(ValueError, match="max_forget"):
        wide_residual_write(streams, update, write_logit, retention_logit, -0.1)
    with pytest.raises(ValueError, match="max_forget"):
        wide_residual_write(streams, update, write_logit, retention_logit, 1.5)
    with pytest.raises(ValueError, match="max_forget"):
        wide_residual_write(streams, update, write_logit, retention_logit, math.nan)
    with pytest.raises(ValueError, match="read_logit2"):
        wide_residual_write_read(
            streams,
            update,
            write_logit,
            retention_logit,
            MAX_FORGET,
            read_logit1,
            norm_weight1,
            EPS,
            norm_weight2=norm_weight2,
            eps2=EPS,
        )


def test_no_triton_recompile_across_batch_sizes_and_strides(device):
    """Varying token counts, eps, and max_forget, and strides within an
    alignment class, must not recompile."""
    hidden_size = 3072
    num_streams = 3
    max_tokens = 257
    (
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        read_logit1,
        read_logit2,
        norm_weight1,
        norm_weight2,
    ) = _make_tensors(
        max_tokens, hidden_size, num_streams, torch.bfloat16, torch.float32, device, 71
    )

    # A padded view whose row stride is not a multiple of 16: the other
    # alignment class Triton specializes row strides on.
    def padded_view(pad: int) -> torch.Tensor:
        padded = torch.empty(
            (max_tokens, num_streams * hidden_size + pad),
            dtype=torch.bfloat16,
            device=device,
        )
        padded[:, : num_streams * hidden_size].copy_(streams)
        return padded[:, : num_streams * hidden_size]

    strided_streams = padded_view(7)
    # Unwarmed row strides, one per alignment class: only the class is keyed.
    aligned_streams, unaligned_streams = padded_view(16), padded_view(11)

    def run_all(rows: int, src: torch.Tensor, max_forget: float, eps: float) -> None:
        wide_residual_init(update[:rows], num_streams)
        wide_residual_write(
            src[:rows],
            update[:rows],
            write_logit,
            retention_logit,
            max_forget,
        )
        wide_residual_write(
            src[:rows],
            update[:rows],
            write_logit,
            retention_logit,
            max_forget,
            extra_update=extra_update[:rows],
        )
        wide_residual_read(src[:rows], read_logit1, norm_weight=norm_weight1, eps=eps)
        wide_residual_read(src[:rows], read_logit1, norm_weight=None, eps=None)
        wide_residual_readout(src[:rows], read_logit1, norm_weight1, eps)
        wide_residual_write_read(
            src[:rows],
            update[:rows],
            write_logit,
            retention_logit,
            max_forget,
            read_logit1,
            norm_weight1,
            eps,
        )
        wide_residual_write_read(
            src[:rows],
            update[:rows],
            write_logit,
            retention_logit,
            max_forget,
            read_logit1,
            norm_weight1,
            eps,
            extra_update=extra_update[:rows],
            read_logit2=read_logit2,
            norm_weight2=norm_weight2,
            eps2=eps,
        )

    # Warm once per row-stride alignment class on a single row count.
    run_all(1, streams, MAX_FORGET, EPS)
    run_all(1, strided_streams, MAX_FORGET, EPS)

    with assert_no_triton_compile(
        _wide_residual_init_kernel,
        _wide_residual_write_kernel,
        _wide_residual_fused_kernel,
    ):
        for rows in (2, 3, 15, 16, 17, 32, 65, 128, 257):
            run_all(rows, streams, 0.2, 1e-6)
            run_all(rows, strided_streams, 0.05, 1e-5)
            run_all(rows, aligned_streams, 0.1, 1e-5)
            run_all(rows, unaligned_streams, 0.15, 1e-6)


def test_int64_row_offsets_exceeding_int32_strided(device):
    """Row offsets past 2**31 elements via a large row stride must not wrap."""
    hidden_size = 256
    num_streams = 3
    width = num_streams * hidden_size
    # Stride > 2**31 in elements so row 1 starts past 2**31 elements.
    # Only row 0 and row 1 are touched; backing storage is ~4.0 GiB in BF16.
    stride = (2**31 // 128 + 2) * 128
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < (stride + width) * 2 + (512 << 20):
        pytest.skip("insufficient GPU memory for >2**31-element backing buffer")

    buf = torch.zeros(stride + width, dtype=torch.bfloat16, device=device)
    streams = buf.as_strided((2, width), (stride, 1))
    g = torch.Generator(device=device).manual_seed(81)
    row0 = torch.randn((1, width), device=device, generator=g).to(torch.bfloat16)
    row1 = torch.randn((1, width), device=device, generator=g).to(torch.bfloat16)
    streams[0].copy_(row0.squeeze(0))
    streams[1].copy_(row1.squeeze(0))
    packed_streams = torch.cat((row0, row1), dim=0)

    update = torch.randn((2, hidden_size), device=device, generator=g).to(
        torch.bfloat16
    )
    extra = torch.randn((2, hidden_size), device=device, generator=g).to(torch.bfloat16)
    write_logit = torch.randn((num_streams,), device=device, generator=g)
    retention_logit = torch.randn((num_streams,), device=device, generator=g)
    read_logit1 = torch.randn((num_streams,), device=device, generator=g)
    read_logit2 = torch.randn((num_streams,), device=device, generator=g)
    norm_weight1 = (0.5 + torch.rand((hidden_size,), device=device, generator=g)).to(
        torch.bfloat16
    )
    norm_weight2 = (0.5 + torch.rand((hidden_size,), device=device, generator=g)).to(
        torch.bfloat16
    )

    assert (streams.shape[0] - 1) * streams.stride(0) > 2**31

    out_read = wide_residual_read(
        streams, read_logit1, norm_weight=norm_weight1, eps=EPS
    )
    exp_read = wide_residual_read(
        packed_streams, read_logit1, norm_weight=norm_weight1, eps=EPS
    )
    assert torch.equal(out_read, exp_read)

    out_readout = wide_residual_readout(streams, read_logit1, norm_weight1, EPS)
    exp_readout = wide_residual_readout(packed_streams, read_logit1, norm_weight1, EPS)
    assert torch.equal(out_readout, exp_readout)

    out_write = wide_residual_write(
        streams, update, write_logit, retention_logit, MAX_FORGET, extra_update=extra
    )
    exp_write = wide_residual_write(
        packed_streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        extra_update=extra,
    )
    assert torch.equal(out_write, exp_write)

    ns, r1, r2 = wide_residual_write_read(
        streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        read_logit1,
        norm_weight1,
        EPS,
        extra_update=extra,
        read_logit2=read_logit2,
        norm_weight2=norm_weight2,
        eps2=EPS,
    )
    exp_ns, exp_r1, exp_r2 = wide_residual_write_read(
        packed_streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        read_logit1,
        norm_weight1,
        EPS,
        extra_update=extra,
        read_logit2=read_logit2,
        norm_weight2=norm_weight2,
        eps2=EPS,
    )
    assert torch.equal(ns, exp_ns)
    assert torch.equal(r1, exp_r1)
    assert r2 is not None and exp_r2 is not None and torch.equal(r2, exp_r2)

    # Also test wide_residual_init with a >2**31-element strided input.
    hidden_strided = buf.as_strided((2, hidden_size), (stride, 1))
    assert (hidden_strided.shape[0] - 1) * hidden_strided.stride(0) > 2**31
    out_init = wide_residual_init(hidden_strided, num_streams)
    exp_init = wide_residual_init(hidden_strided.contiguous(), num_streams)
    assert torch.equal(out_init, exp_init)


def test_int64_row_offsets_exceeding_int32_contiguous_product(device):
    """Both row index and row stride fit in int32, but row * stride > 2**31.

    Catches missing int64 promotion on ``tl.program_id(0)`` even when the
    row stride itself arrives as i32 from Triton.
    """
    hidden_size = 3072
    num_streams = 3
    width = num_streams * hidden_size
    rows = 2**31 // width + 2
    assert rows < 2**31 and width < 2**31 and (rows - 1) * width > 2**31

    # Peak memory: streams (4 GiB) + new_streams (4 GiB) + update/outs (~4 GiB).
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 16 << 30:
        pytest.skip("insufficient GPU memory for contiguous >2**31-element test")

    g = torch.Generator(device=device).manual_seed(91)
    write_logit = torch.randn((num_streams,), device=device, generator=g)
    retention_logit = torch.randn((num_streams,), device=device, generator=g)
    read_logit1 = torch.randn((num_streams,), device=device, generator=g)
    read_logit2 = torch.randn((num_streams,), device=device, generator=g)
    norm_weight1 = (0.5 + torch.rand((hidden_size,), device=device, generator=g)).to(
        torch.bfloat16
    )
    norm_weight2 = (0.5 + torch.rand((hidden_size,), device=device, generator=g)).to(
        torch.bfloat16
    )

    hidden = torch.zeros((rows, hidden_size), dtype=torch.bfloat16, device=device)
    hidden[0].copy_(
        torch.randn((hidden_size,), device=device, generator=g).to(torch.bfloat16)
    )
    hidden[-1].copy_(
        torch.randn((hidden_size,), device=device, generator=g).to(torch.bfloat16)
    )

    streams = wide_residual_init(hidden, num_streams)
    assert streams.numel() > 2**31
    assert torch.equal(streams[0], _ref_init(hidden[:1], num_streams).squeeze(0))
    assert torch.equal(streams[-1], _ref_init(hidden[-1:], num_streams).squeeze(0))

    update = torch.zeros((rows, hidden_size), dtype=torch.bfloat16, device=device)
    update[0].copy_(
        torch.randn((hidden_size,), device=device, generator=g).to(torch.bfloat16)
    )
    update[-1].copy_(
        torch.randn((hidden_size,), device=device, generator=g).to(torch.bfloat16)
    )

    new_streams, r1, r2 = wide_residual_write_read(
        streams,
        update,
        write_logit,
        retention_logit,
        MAX_FORGET,
        read_logit1,
        norm_weight1,
        EPS,
        read_logit2=read_logit2,
        norm_weight2=norm_weight2,
        eps2=EPS,
    )
    assert r2 is not None
    atol, rtol = _tolerances(torch.bfloat16)
    for idx in (0, rows - 1):
        ref_ns = _ref_write(
            streams[idx : idx + 1],
            update[idx : idx + 1],
            write_logit,
            retention_logit,
            MAX_FORGET,
        )
        ref_r1 = _ref_read(ref_ns, read_logit1, norm_weight=norm_weight1, eps=EPS)
        ref_r2 = _ref_read(ref_ns, read_logit2, norm_weight=norm_weight2, eps=EPS)
        torch.testing.assert_close(
            new_streams[idx : idx + 1], ref_ns, atol=atol, rtol=rtol
        )
        torch.testing.assert_close(r1[idx : idx + 1], ref_r1, atol=atol, rtol=rtol)
        torch.testing.assert_close(r2[idx : idx + 1], ref_r2, atol=atol, rtol=rtol)

    del streams, update, r1, r2
    readout_out = wide_residual_readout(new_streams, read_logit1, norm_weight1, EPS)
    for idx in (0, rows - 1):
        ref_ro = _ref_read(
            new_streams[idx : idx + 1], read_logit1, norm_weight=norm_weight1, eps=EPS
        )
        torch.testing.assert_close(
            readout_out[idx : idx + 1], ref_ro, atol=atol, rtol=rtol
        )
