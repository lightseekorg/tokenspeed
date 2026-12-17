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
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    _triton_softmax_pass1,
    _triton_softmax_pass2,
    triton_large_vocab_softmax,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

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


@pytest.mark.parametrize("vocab", [129280, 151936])
def test_large_vocab_softmax_reuses_compilation_across_row_counts(
    vocab: int, device: str
) -> None:
    """Varying batch sizes reuse compiled kernels across even and odd tiles."""
    logits = torch.randn(257, vocab, dtype=torch.bfloat16, device=device)
    temperature = torch.linspace(0.5, 1.5, 257, device=device)
    softmax(logits[:4], temperature=temperature[:4], enable_pdl=False)
    with assert_no_triton_compile(_triton_softmax_pass1, _triton_softmax_pass2):
        for rows in (1, 16, 48, 128, 257):
            actual = softmax(
                logits[:rows], temperature=temperature[:rows], enable_pdl=False
            )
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

    # Zero temperature matches CUDA's inv_temp = 0.0 uniform fallback.
    zero_temp = softmax(logits[:2], temperature=0.0, enable_pdl=False)
    torch.testing.assert_close(
        zero_temp,
        torch.full((2, vocab), 1.0 / vocab, dtype=torch.float32, device=device),
        rtol=1e-5,
        atol=1e-6,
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
