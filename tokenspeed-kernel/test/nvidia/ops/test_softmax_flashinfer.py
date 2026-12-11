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

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import softmax

pytestmark = pytest.mark.skipif(
    not current_platform().is_hopper_plus, reason="PDL requires NVIDIA SM90+"
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab", [40001, 163840])
@pytest.mark.parametrize("graph_replay", [False, True])
def test_softmax_batch_invariance(dtype, vocab, graph_replay):
    """Packing a row across the 128-row boundary retains its probability bits."""
    generator = torch.Generator(device="cuda").manual_seed(42)
    base = torch.randn(8, vocab, device="cuda", dtype=dtype, generator=generator)
    base_temperature = torch.linspace(0.5, 1.5, 8, device="cuda")
    base_top_ks = torch.tensor([1, -1, -1, 1, -1, -1, -1, -1], device="cuda").int()
    indices = torch.arange(257, device="cuda") % 8
    logits = base[indices].contiguous()
    temperature = base_temperature[indices]
    top_ks = base_top_ks[indices]
    out = torch.full_like(logits, 7.0, dtype=torch.float32)

    def run():
        return softmax(
            logits,
            temperature=temperature,
            skip_greedy_top_ks=top_ks,
            out=out,
            enable_pdl=False,
            batch_invariant=True,
        )

    run()
    if graph_replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        base.mul_(1.125)
        base_temperature.mul_(0.7)
        logits.copy_(base[indices])
        temperature.copy_(base_temperature[indices])
        graph.replay()
    expected = softmax(
        base,
        temperature=base_temperature,
        skip_greedy_top_ks=base_top_ks,
        out=torch.full_like(base, 7.0, dtype=torch.float32),
        enable_pdl=False,
        batch_invariant=False,
    )
    assert torch.equal(out, expected[indices])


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
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_softmax_waits_for_temperature(
    rows: int, vocab: int, graph_replay: bool, batch_invariant: bool, device: str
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
        return softmax(
            logits,
            temperature=temperature,
            enable_pdl=True,
            batch_invariant=batch_invariant,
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
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_softmax_skips_greedy_rows(
    rows: int,
    vocab: int,
    dtype: torch.dtype,
    graph_replay: bool,
    batch_invariant: bool,
    device: str,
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
    expected = softmax(logits, temperature=temperature, batch_invariant=batch_invariant)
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
            batch_invariant=batch_invariant,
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
