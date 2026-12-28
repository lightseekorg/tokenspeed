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

"""PDL coverage for the vendored CUDA softmax's per-row temperature input."""

from __future__ import annotations

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.flashinfer import (
    softmax,
    softmax_batch_invariant,
    try_verify_softmax,
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    _triton_softmax_pass1,
    _triton_softmax_pass2,
    triton_large_vocab_softmax,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import softmax as cuda_softmax

pytestmark = pytest.mark.skipif(
    not current_platform().is_hopper_plus, reason="PDL requires NVIDIA SM90+"
)


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_batch_invariant_large_vocab_softmax(enable_pdl):
    generator = torch.Generator(device="cuda").manual_seed(42)
    logits = torch.randn(257, 32768, generator=generator, device="cuda")
    temperature = torch.linspace(0.5, 1.5, 257, device="cuda")
    expected = torch.cat(
        [
            softmax(rows, temperature=temp, enable_pdl=enable_pdl)
            for rows, temp in zip(logits.split(8), temperature.split(8), strict=True)
        ]
    )
    actual = softmax_batch_invariant(
        logits, temperature=temperature, enable_pdl=enable_pdl
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@triton.jit
def _publish_after_release(source, target, rows, BLOCK: tl.constexpr):
    # Release the softmax first, then write the temperatures after a delay.
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    start = tl.inline_asm_elementwise(
        "mov.u64 $0, %clock64;", "=l", [], dtype=tl.uint64, is_pure=False, pack=1
    )
    now = start
    while now - start < 3000000:
        now = tl.inline_asm_elementwise(
            "mov.u64 $0, %clock64;", "=l", [], dtype=tl.uint64, is_pure=False, pack=1
        )
    offsets = tl.arange(0, BLOCK)
    mask = offsets < rows
    tl.store(target + offsets, tl.load(source + offsets, mask=mask), mask=mask)


# Map-reduce needs rows <= 128 and vocab >= 24576. Otherwise the fused kernel
# caches the row in shared memory when it fits.
@pytest.mark.parametrize(
    "rows,vocab",
    [
        pytest.param(4, 4096, id="fused-cached"),
        pytest.param(129, 65536, id="fused-uncached"),
        pytest.param(4, 32768, id="map-reduce"),
        pytest.param(3, 40001, id="map-reduce-ragged"),
        # Rows that alone fill the SMs normalize whole rows.
        pytest.param(120, 40001, id="map-reduce-whole-rows"),
    ],
)
@pytest.mark.parametrize("graph_replay", [False, True])
def test_softmax_waits_for_temperature(
    rows: int, vocab: int, graph_replay: bool, device: str
) -> None:
    logits = torch.randn(rows, vocab, device=device)
    published = torch.linspace(0.5, 1.5, rows, device=device)
    expected = torch.softmax(logits / published[:, None], dim=-1)
    temperature = torch.empty_like(published)

    def run() -> torch.Tensor:
        temperature.fill_(float("nan"))  # Visible only to a read before the wait.
        _publish_after_release[(1,)](
            published,
            temperature,
            rows,
            BLOCK=triton.next_power_of_2(rows),
            launch_pdl=True,
        )
        return softmax(logits, temperature=temperature, enable_pdl=True)

    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run()  # Compile and load both kernels before the checked run.
        if graph_replay:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = run()
            graph.replay()
        else:
            actual = run()
    stream.synchronize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "rows,vocab",
    [
        pytest.param(6, 4096, id="fused-cached"),
        pytest.param(130, 65536, id="fused-uncached"),
        pytest.param(16, 151936, id="map-reduce"),
    ],
)
@pytest.mark.parametrize(
    "dtype,graph_replay", [(torch.float32, False), (torch.bfloat16, True)]
)
def test_softmax_skips_greedy_rows(
    rows: int, vocab: int, dtype: torch.dtype, graph_replay: bool, device: str
) -> None:
    """Rows whose top-k is 1 leave their output rows untouched; the others
    match the call without skips bit for bit. The top-ks are published by a
    PDL producer after the softmax has launched."""
    generator = torch.Generator(device=device).manual_seed(rows)
    logits = torch.randn(rows, vocab, device=device, generator=generator) * 3.0
    logits = logits.to(dtype)
    temperature = torch.linspace(0.5, 1.5, rows, device=device)
    published = torch.where(torch.arange(rows, device=device) % 3 == 1, 1, 20).int()
    computed = published != 1
    expected = softmax(logits, temperature=temperature)
    top_ks = torch.empty_like(published)
    out = torch.empty(rows, vocab, device=device)

    def run() -> torch.Tensor:
        top_ks.fill_(1)  # Visible only to a read before the wait: skips every row.
        out.fill_(7.0)
        _publish_after_release[(1,)](
            published,
            top_ks,
            rows,
            BLOCK=triton.next_power_of_2(rows),
            launch_pdl=True,
        )
        return softmax(
            logits,
            temperature=temperature,
            enable_pdl=True,
            skip_greedy_top_ks=top_ks,
            out=out,
        )

    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run()  # Compile and load both kernels before the checked run.
        if graph_replay:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = run()
            graph.replay()
        else:
            actual = run()
    stream.synchronize()
    assert torch.equal(actual[computed], expected[computed])
    assert (actual[~computed] == 7.0).all()


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_verify_softmax_greedy_ties_and_partial_tiles(dtype, enable_pdl, device):
    """Select the first non-NaN maximum even across tiles and padded lanes."""
    vocab = 24577
    logits = torch.full((7, vocab), -float("inf"), device=device, dtype=dtype)
    logits[0, [11, 2048, vocab - 1]] = 5
    logits[1, -1] = 2
    logits[2, :4096] = float("nan")
    logits[3].fill_(float("nan"))
    logits[4, 17] = -0.0
    logits[4, 8100] = 0.0
    logits[5, [2049, vocab - 1]] = float("inf")
    logits[6].normal_()
    top_ks = torch.tensor([1] * 6 + [50], dtype=torch.int32, device=device)
    temperatures = torch.linspace(0.5, 1.5, len(top_ks), device=device)
    actual = triton_large_vocab_softmax(
        logits,
        torch.empty_like(logits, dtype=torch.float32),
        temp_arr=temperatures,
        temp_val=0.0,
        skip_greedy_top_ks=None,
        enable_pdl=enable_pdl,
        verify_top_ks=top_ks,
    )
    expected = torch.zeros_like(actual)
    expected[[0, 1, 2, 4, 5], [11, vocab - 1, 4096, 17, 2049]] = 1
    expected[-1:] = softmax(logits[-1:], temperature=temperatures[-1:])
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("vocab", [129280, 151936])
def test_large_vocab_softmax_reuses_compilation_across_row_counts(
    vocab: int, device: str
) -> None:
    """Varying batch sizes reuse compiled kernels across even and odd tiles."""
    logits = torch.randn(257, vocab, dtype=torch.bfloat16, device=device)
    temperature = torch.linspace(0.5, 1.5, 257, device=device)
    softmax(logits[:4], temperature=temperature[:4], enable_pdl=False)
    top_ks = torch.full((257,), 50, device=device, dtype=torch.int32)
    try_verify_softmax(logits[:4], temperature[:4], top_ks[:4])
    with assert_no_triton_compile(_triton_softmax_pass1, _triton_softmax_pass2):
        for rows in (1, 16, 48, 128, 257):
            actual = softmax(
                logits[:rows], temperature=temperature[:rows], enable_pdl=False
            )
            verify = try_verify_softmax(
                logits[:rows], temperature[:rows], top_ks[:rows]
            )
            assert torch.equal(actual, verify)
            expected = torch.softmax(
                logits[:rows].float() / temperature[:rows, None], dim=-1
            )
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_large_vocab_softmax_scalar_temperature_and_all_masked_rows(
    device: str,
) -> None:
    """Scalar, zero, and nonfinite rows match Torch and register selection."""
    selected = select_kernel(
        "sampling",
        "large_vocab_softmax",
        format_signature(logits=dense_tensor_format(torch.bfloat16)),
    )
    assert selected.name == "triton_large_vocab_softmax"
    assert selected.impl is triton_large_vocab_softmax

    vocab = 32768
    logits = torch.randn(4, vocab, dtype=torch.bfloat16, device=device)
    logits[2].fill_(float("-inf"))
    logits[3, 5] = float("inf")
    actual = softmax(logits, temperature=0.8, enable_pdl=False)
    expected = torch.softmax(logits.float() / 0.8, dim=-1)
    assert torch.isnan(actual[2]).all()
    assert torch.isnan(actual[3]).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, equal_nan=True)

    # Zero temperature matches CUDA's scaled = in * 0.0 semantics: finite rows
    # become uniform and any -inf/+inf/NaN lane turns the row all-NaN.
    zero_logits = torch.randn(4, vocab, dtype=torch.bfloat16, device=device)
    zero_logits[1, 10] = float("-inf")
    zero_logits[2, 2048:4096] = float("-inf")
    zero_logits[3, 5] = float("inf")
    zero_actual = softmax(zero_logits, temperature=0.0, enable_pdl=False)
    zero_cuda = cuda_softmax(zero_logits, temperature=0.0, enable_pdl=False)
    torch.testing.assert_close(
        zero_actual[0],
        torch.full((vocab,), 1.0 / vocab, dtype=torch.float32, device=device),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.isnan(zero_actual[1:]).all()
    torch.testing.assert_close(
        zero_actual, zero_cuda, rtol=1e-5, atol=1e-6, equal_nan=True
    )

    # Non-2048-multiple vocab at zero temperature must not poison finite rows
    # from out-of-bounds padding while still propagating in-bounds -inf.
    ragged_vocab = 151936
    ragged_zero = torch.randn(2, ragged_vocab, dtype=torch.bfloat16, device=device)
    ragged_zero[1, ragged_vocab - 1] = float("-inf")
    ragged_actual = softmax(ragged_zero, temperature=0.0, enable_pdl=False)
    torch.testing.assert_close(
        ragged_actual[0],
        torch.full(
            (ragged_vocab,),
            1.0 / ragged_vocab,
            dtype=torch.float32,
            device=device,
        ),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.isnan(ragged_actual[1]).all()


def test_large_vocab_softmax_propagates_nan_in_masked_and_partial_tiles(
    device: str,
) -> None:
    """NaNs alongside -inf in partial or grammar-masked tiles poison the row."""
    vocab = 151936  # 18 full 8192-token tiles plus a 4480-token final tile.
    tail_start = 18 * 8192
    logits = torch.randn(4, vocab, dtype=torch.bfloat16, device=device)
    # Row 0: NaN inside an otherwise -inf final partial tile.
    logits[0, tail_start:] = float("-inf")
    logits[0, vocab - 1] = float("nan")
    # Row 1: NaN inside an otherwise -inf full middle tile.
    logits[1, 8192:16384] = float("-inf")
    logits[1, 10000] = float("nan")
    # Row 2: grammar-masked -inf final partial tile without NaN stays finite.
    logits[2, tail_start:] = float("-inf")
    # Row 3: all -inf except one NaN in the final partial tile.
    logits[3].fill_(float("-inf"))
    logits[3, vocab - 1] = float("nan")

    temps = torch.tensor([0.7, 1.0, 0.9, 1.2], dtype=torch.float32, device=device)
    for temp in (0.8, temps):
        actual = softmax(logits, temperature=temp, enable_pdl=False)
        scale = temp if isinstance(temp, float) else temp[:, None]
        expected = torch.softmax(logits.float() / scale, dim=-1)
        assert torch.isnan(actual[0]).all()
        assert torch.isnan(actual[1]).all()
        assert torch.isfinite(actual[2]).all()
        assert (actual[2, tail_start:] == 0.0).all()
        assert torch.isnan(actual[3]).all()
        torch.testing.assert_close(
            actual, expected, rtol=1e-5, atol=1e-6, equal_nan=True
        )


def test_large_vocab_softmax_uses_int64_row_offsets(device: str) -> None:
    """Row strides exceeding 2^31 elements address the far row without wrap."""
    stride = (1 << 31) + 2048
    vocab = 32768
    raw = torch.empty(stride + vocab, dtype=torch.bfloat16, device=device)
    logits = raw.as_strided((2, vocab), (stride, 1))
    logits[0].fill_(0.0)
    logits[1].fill_(-20.0)
    logits[1, vocab - 1] = 10.0
    out_raw = torch.empty(stride + vocab, dtype=torch.float32, device=device)
    out = out_raw.as_strided((2, vocab), (stride, 1))
    triton_large_vocab_softmax(
        logits,
        out,
        temp_arr=None,
        temp_val=1.0,
        skip_greedy_top_ks=None,
        enable_pdl=False,
    )
    assert out[1, vocab - 1].item() == pytest.approx(1.0, abs=1e-5)
    assert out[1, 0].item() < 1e-6


def test_large_vocab_softmax_rejects_mismatched_output(device: str) -> None:
    """Large-vocab dispatch validates logits and output shape, layout, dtype."""
    logits = torch.randn(4, 32768, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError):
        softmax(logits[:, :1].expand(4, 32768))
    with pytest.raises(ValueError):
        softmax(
            logits,
            out=torch.empty(4, 16384, dtype=torch.float32, device=device),
        )
    with pytest.raises(ValueError):
        softmax(
            logits,
            out=torch.empty(4, 65536, dtype=torch.float32, device=device)[:, ::2],
        )
    with pytest.raises(ValueError):
        softmax(
            logits,
            out=torch.empty(4, 32768, dtype=torch.bfloat16, device=device),
        )


def test_triton_large_vocab_softmax_validates_layout_and_padded_rows(
    device: str,
) -> None:
    """Direct kernel validates shapes/unit column strides and keeps row pad."""
    rows, vocab = 4, 32768
    padded_logits = torch.randn(rows, vocab + 256, dtype=torch.bfloat16, device=device)[
        :, :vocab
    ]
    padded_out = torch.empty(rows, vocab + 512, dtype=torch.float32, device=device)[
        :, :vocab
    ]
    actual = triton_large_vocab_softmax(
        padded_logits,
        padded_out,
        temp_arr=None,
        temp_val=0.9,
        skip_greedy_top_ks=None,
        enable_pdl=False,
    )
    expected = torch.softmax(padded_logits.float() / 0.9, dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    logits = torch.randn(rows, vocab, dtype=torch.bfloat16, device=device)
    out = torch.empty(rows, vocab, dtype=torch.float32, device=device)
    kwargs = dict(
        temp_arr=None,
        temp_val=1.0,
        skip_greedy_top_ks=None,
        enable_pdl=False,
    )
    # Transposed or non-unit column stride logits are rejected.
    with pytest.raises(ValueError, match="unit column stride"):
        triton_large_vocab_softmax(
            torch.randn(vocab, rows, dtype=torch.bfloat16, device=device).T,
            out,
            **kwargs,
        )
    with pytest.raises(ValueError, match="unit column stride"):
        triton_large_vocab_softmax(
            torch.randn(rows, vocab * 2, dtype=torch.bfloat16, device=device)[:, ::2],
            out,
            **kwargs,
        )
    # Transposed, column-strided, overlapping, or misshaped output is rejected.
    with pytest.raises(ValueError, match="unit column stride"):
        triton_large_vocab_softmax(
            logits,
            torch.empty(vocab, rows, dtype=torch.float32, device=device).T,
            **kwargs,
        )
    with pytest.raises(ValueError, match="unit column stride"):
        triton_large_vocab_softmax(
            logits,
            torch.empty(rows, vocab * 2, dtype=torch.float32, device=device)[:, ::2],
            **kwargs,
        )
    with pytest.raises(ValueError, match="non-overlapping rows"):
        triton_large_vocab_softmax(
            logits,
            torch.empty(1, vocab, dtype=torch.float32, device=device).expand(
                rows, vocab
            ),
            **kwargs,
        )
    with pytest.raises(ValueError, match="shape"):
        triton_large_vocab_softmax(
            logits,
            torch.empty(rows, vocab // 2, dtype=torch.float32, device=device),
            **kwargs,
        )
    with pytest.raises(ValueError, match="shape"):
        triton_large_vocab_softmax(
            logits[:0],
            torch.empty(1, vocab, dtype=torch.float32, device=device),
            **kwargs,
        )
    with pytest.raises(ValueError, match="2D CUDA tensor"):
        triton_large_vocab_softmax(logits.reshape(-1), out, **kwargs)
