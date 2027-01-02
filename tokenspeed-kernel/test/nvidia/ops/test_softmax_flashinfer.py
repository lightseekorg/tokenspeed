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
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_MATERIALIZED,
    DEFERRED_TARGET_UNCUT,
    materialize_deferred_rows_torch,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (
    softmax,
    softmax_batch_invariant,
    sparse_softmax_batch_invariant,
    try_verify_softmax,
    try_verify_softmax_deferred,
    try_verify_softmax_deferred_uncut,
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    _triton_softmax_pass1,
    _triton_softmax_pass2,
    _triton_softmax_pass2_deferred,
    _triton_sparse_softmax_pass1,
    _triton_sparse_softmax_pass2,
    triton_large_vocab_softmax,
    triton_large_vocab_softmax_deferred,
    triton_large_vocab_softmax_deferred_uncut,
    triton_sparse_large_vocab_softmax,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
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

    # Zero temperature collapses finite logits uniformly to 0.0: masked -inf
    # lanes stay 0.0 while +inf and NaN lanes still poison the row to NaN.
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
    assert zero_actual[1, 10].item() == 0.0
    torch.testing.assert_close(
        zero_actual[1].sum(),
        torch.tensor(1.0, dtype=torch.float32, device=device),
        rtol=1e-5,
        atol=1e-6,
    )
    assert (zero_actual[2, 2048:4096] == 0.0).all()
    torch.testing.assert_close(
        zero_actual[2].sum(),
        torch.tensor(1.0, dtype=torch.float32, device=device),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.isnan(zero_actual[3]).all()
    torch.testing.assert_close(
        zero_actual, zero_cuda, rtol=1e-5, atol=1e-6, equal_nan=True
    )

    # Large finite spreads (e.g. 0 vs -2**126) stay exactly uniform at T=0 and
    # agree across the Triton and CUDA softmax backends.
    wide_zero = torch.zeros((2, vocab), dtype=torch.float32, device=device)
    wide_zero[:, 1::2] = -float(2**126)
    wide_zero[1, 0] = float("-inf")
    wide_actual = softmax(wide_zero, temperature=0.0, enable_pdl=False)
    wide_cuda = cuda_softmax(wide_zero, temperature=0.0, enable_pdl=False)
    torch.testing.assert_close(
        wide_actual[0],
        torch.full((vocab,), 1.0 / vocab, dtype=torch.float32, device=device),
        rtol=1e-6,
        atol=0.0,
    )
    assert wide_actual[1, 0].item() == 0.0
    torch.testing.assert_close(
        wide_actual[1, 1:],
        torch.full((vocab - 1,), 1.0 / (vocab - 1), dtype=torch.float32, device=device),
        rtol=1e-6,
        atol=0.0,
    )
    torch.testing.assert_close(wide_actual, wide_cuda, rtol=1e-6, atol=0.0)

    # Non-2048-multiple vocab at zero temperature leaves masked -inf lanes at 0.0
    # without poisoning finite rows from out-of-bounds padding.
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
    assert ragged_actual[1, ragged_vocab - 1].item() == 0.0
    torch.testing.assert_close(
        ragged_actual[1, :-1],
        torch.full(
            (ragged_vocab - 1,),
            1.0 / (ragged_vocab - 1),
            dtype=torch.float32,
            device=device,
        ),
        rtol=1e-5,
        atol=1e-6,
    )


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


@pytest.mark.parametrize(
    "vocab", [128, 1023, 1025, 4097, 16384, 24576, 24580, 40001, 163840, 294912]
)
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_sparse_softmax_batch_invariant_matches_dense(
    vocab: int, enable_pdl: bool, device: str
) -> None:
    """Sparse softmax matches dense softmax_batch_invariant bit-for-bit across both tiers."""
    generator = torch.Generator(device=device).manual_seed(vocab)
    rows, top_k = 12, 64
    ids = torch.stack(
        [
            torch.randperm(vocab, generator=generator, device=device)[:top_k]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    # Row 2 clusters all candidates in tile 0 to exercise the multi-hit tile tree.
    ids[2] = torch.arange(1, top_k + 1, dtype=torch.int32, device=device)
    scores = torch.randn(rows, top_k, generator=generator, device=device) * 3.0
    scores[0] = scores[0] * 100.0 + 1e4
    scores[1] = scores[1] * 100.0 - 1e4
    scores[2] = torch.arange(top_k, dtype=torch.float32, device=device) / 5.0
    temperature = torch.linspace(0.5, 1.5, rows, device=device)
    temperature[2] = 1.0
    dense = torch.full((rows, vocab), float("-inf"), device=device, dtype=torch.float32)
    dense.scatter_(1, ids.long(), scores)
    expected = softmax_batch_invariant(
        dense, temperature=temperature, enable_pdl=enable_pdl
    ).gather(1, ids.long())
    actual = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temperature, enable_pdl=enable_pdl
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_sparse_softmax_large_vocab_registration_and_no_recompile(device: str) -> None:
    """Large-vocab sparse softmax selects the registered Triton kernel without recompiling."""
    selected = select_kernel(
        "sampling",
        "sparse_large_vocab_softmax",
        format_signature(scores=dense_tensor_format(torch.float32)),
    )
    assert selected.name == "triton_sparse_large_vocab_softmax"
    assert selected.impl is triton_sparse_large_vocab_softmax

    vocab = 163840
    gen = torch.Generator(device=device).manual_seed(17)

    def run(rows: int, top_k: int) -> torch.Tensor:
        ids = torch.stack(
            [
                torch.randperm(vocab, generator=gen, device=device)[:top_k]
                for _ in range(rows)
            ]
        ).to(torch.int32)
        scores = torch.randn(rows, top_k, generator=gen, device=device)
        temps = torch.linspace(0.5, 1.5, rows, device=device)
        return sparse_softmax_batch_invariant(
            ids, scores, vocab_size=vocab, temperature=temps, enable_pdl=False
        )

    run(2, 16)
    with assert_no_triton_compile(
        _triton_sparse_softmax_pass1, _triton_sparse_softmax_pass2
    ):
        for rows, top_k in ((1, 16), (3, 32), (8, 64), (16, 128)):
            out = run(rows, top_k)
            assert torch.isfinite(out).all()


@pytest.mark.parametrize("vocab", [4096, 163840])
def test_sparse_softmax_batch_invariant_graph_replay(vocab: int, device: str) -> None:
    """Sparse softmax replays cleanly inside a CUDA Graph with updated inputs."""
    rows, top_k = 8, 16
    generator = torch.Generator(device=device).manual_seed(7 + vocab)
    ids = torch.stack(
        [
            torch.randperm(vocab, generator=generator, device=device)[:top_k]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    scores = torch.randn(rows, top_k, generator=generator, device=device) * 2.5
    temperature = torch.linspace(0.6, 1.4, rows, device=device)
    out = torch.empty_like(scores)

    def run() -> torch.Tensor:
        return sparse_softmax_batch_invariant(
            ids,
            scores,
            vocab_size=vocab,
            temperature=temperature,
            enable_pdl=True,
            out=out,
        )

    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    stream.synchronize()

    for step in range(3):
        new_ids = torch.stack(
            [
                torch.randperm(vocab, generator=generator, device=device)[:top_k]
                for _ in range(rows)
            ]
        ).to(torch.int32)
        new_scores = torch.randn(rows, top_k, generator=generator, device=device) * 2.5
        new_temp = torch.linspace(0.5 + 0.1 * step, 1.5, rows, device=device)
        ids.copy_(new_ids)
        scores.copy_(new_scores)
        temperature.copy_(new_temp)
        graph.replay()
        dense = torch.full(
            (rows, vocab), float("-inf"), device=device, dtype=torch.float32
        )
        dense.scatter_(1, ids.long(), scores)
        expected = softmax_batch_invariant(
            dense, temperature=temperature, enable_pdl=True
        ).gather(1, ids.long())
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("vocab", [4096, 163840])
def test_softmax_low_temperature_near_tie_shift_invariance(
    vocab: int, device: str
) -> None:
    """Keeping max in unscaled logit units preserves near-tie resolution at low T."""
    ids = torch.tensor([[0, 128, 132]], dtype=torch.int32, device=device)
    near_tie = torch.tensor(
        [[20.0, 19.999998092651367, 0.0]], dtype=torch.float32, device=device
    )
    shifted = near_tie - 20.0
    temperature = torch.tensor([1.1e-6], dtype=torch.float32, device=device)
    ref = torch.softmax((near_tie.double() - 20.0) / 1.1e-6, dim=-1).float()

    for scores in (near_tie, shifted):
        dense = torch.full(
            (1, vocab), float("-inf"), dtype=torch.float32, device=device
        )
        dense.scatter_(1, ids.long(), scores)
        got_dense = softmax_batch_invariant(dense, temperature=temperature).gather(
            1, ids.long()
        )
        got_sparse = sparse_softmax_batch_invariant(
            ids, scores, vocab_size=vocab, temperature=temperature
        )
        assert torch.equal(got_sparse.view(torch.int32), got_dense.view(torch.int32))
        torch.testing.assert_close(got_sparse, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("vocab", [4096, 163840])
def test_softmax_masked_rows_at_extreme_temperatures(vocab: int, device: str) -> None:
    """Zero or underflowed inverse temperature yields uniform mass on finite lanes."""
    temps = torch.tensor(
        [0.0, 1.0, 1e38, 0.0, float("inf")], dtype=torch.float32, device=device
    )
    ids = torch.tensor([[0, 128, vocab - 1]], dtype=torch.int32, device=device).repeat(
        5, 1
    )
    scores = torch.tensor(
        [
            [1.0, 0.0, -torch.inf],
            [1.0, 0.0, -torch.inf],
            [1.0, 0.0, -torch.inf],
            [0.0, -float(2**126), -torch.inf],
            [0.0, -float(2**126), -torch.inf],
        ],
        dtype=torch.float32,
        device=device,
    )
    dense = torch.full((5, vocab), -torch.inf, device=device)
    dense.scatter_(1, ids.long(), scores)

    got_dense = softmax_batch_invariant(dense, temperature=temps)
    got_sparse = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temps
    )
    got_cuda = cuda_softmax(dense, temperature=temps)
    expected = torch.zeros_like(dense)
    expected[:, [0, 128]] = 0.5
    expected[1] = torch.softmax(dense[1], dim=-1)
    torch.testing.assert_close(got_dense, expected, rtol=1e-6, atol=0)
    torch.testing.assert_close(got_cuda, expected, rtol=1e-6, atol=0)
    assert torch.equal(
        got_sparse.view(torch.int32), got_dense.gather(1, ids.long()).view(torch.int32)
    )


def test_cuda_sparse_softmax_tiles_large_batch_within_persistent_workspace(
    device: str,
) -> None:
    """CUDA sparse softmax tiles batches exceeding its 1 MiB persistent workspace."""
    from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import (
        sparse_softmax_batch_invariant as cuda_sparse_softmax,
    )

    vocab, rows, top_k = 163840, 7000, 8
    gen = torch.Generator(device=device).manual_seed(123)
    base = (torch.arange(rows, dtype=torch.int32, device=device) * 31)[:, None]
    offsets = (torch.arange(top_k, dtype=torch.int32, device=device) * 4097)[None, :]
    ids = (base + offsets) % vocab
    scores = torch.randn(rows, top_k, generator=gen, device=device) * 2.0
    temps = torch.linspace(0.5, 1.5, rows, device=device)
    out = torch.empty_like(scores)

    got = cuda_sparse_softmax(ids, scores, vocab_size=vocab, temperature=temps, out=out)
    assert got.data_ptr() == out.data_ptr()
    for sl in (slice(0, 8), slice(6548, 6560), slice(rows - 8, rows)):
        expected = cuda_sparse_softmax(
            ids[sl].contiguous(),
            scores[sl].contiguous(),
            vocab_size=vocab,
            temperature=temps[sl].contiguous(),
        )
        assert torch.equal(got[sl].view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_deferred_verify_softmax_matches_materialized_across_row_modes(
    dtype: torch.dtype, enable_pdl: bool, device: str
) -> None:
    """Deferred softmax skips uncut/greedy stores and matches dense verify."""
    vocab = 65539
    rows = 11
    gen = torch.Generator(device=device).manual_seed(113)
    logits = torch.randn((rows, vocab), device=device, generator=gen).to(dtype)
    # Row 0: greedy tie across tiles.
    logits[0].fill_(float("-inf"))
    logits[0, [11, 8192, vocab - 1]] = 5
    # Row 1: greedy all-NaN (winner == vocab, all zeros).
    logits[1].fill_(float("nan"))
    # Row 2: greedy -0.0 vs +0.0 tie.
    logits[2].fill_(float("-inf"))
    logits[2, 17] = -0.0
    logits[2, 8200] = 0.0
    # Row 3: uncut normal.
    # Row 4: uncut grammar-masked final partial tile.
    logits[4, 8 * 8192 :] = float("-inf")
    # Row 5: uncut NaN inside an otherwise -inf final partial tile.
    logits[5, 8 * 8192 :] = float("-inf")
    logits[5, vocab - 1] = float("nan")
    # Row 6: uncut all -inf.
    logits[6].fill_(float("-inf"))
    # Row 7: uncut zero-temperature finite (uniform).
    # Row 8: uncut zero-temperature with one -inf (uniform on finite, 0 masked).
    logits[8, vocab - 1] = float("-inf")
    # Row 9: filtered top-k=50.
    # Row 10: filtered top-p=0.95.

    top_k_off = 1 << 30
    top_ks = torch.tensor(
        [
            1,
            1,
            1,
            top_k_off,
            top_k_off,
            top_k_off,
            top_k_off,
            top_k_off,
            top_k_off,
            50,
            top_k_off,
        ],
        dtype=torch.int32,
        device=device,
    )
    top_ps = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.95],
        dtype=torch.float32,
        device=device,
    )
    temps = torch.tensor(
        [1.0, 1.0, 1.0, 0.8, 1.1, 0.9, 1.0, 0.0, 0.0, 0.7, 1.2],
        dtype=torch.float32,
        device=device,
    )

    sentinel = 7.0
    out = torch.full((rows, vocab), sentinel, dtype=torch.float32, device=device)
    actual_out, deferred = triton_large_vocab_softmax_deferred(
        logits,
        out,
        temp_arr=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=enable_pdl,
    )
    assert actual_out.data_ptr() == out.data_ptr()
    # Deferred rows (0..8) must never be written to out.
    assert (out[:9] == sentinel).all()
    assert deferred.row_state.tolist() == [
        11,
        vocab,
        17,
        DEFERRED_TARGET_UNCUT,
        DEFERRED_TARGET_UNCUT,
        DEFERRED_TARGET_UNCUT,
        DEFERRED_TARGET_UNCUT,
        DEFERRED_TARGET_UNCUT,
        DEFERRED_TARGET_UNCUT,
        DEFERRED_TARGET_MATERIALIZED,
        DEFERRED_TARGET_MATERIALIZED,
    ]

    dense_ref = triton_large_vocab_softmax(
        logits,
        torch.empty_like(out),
        temp_arr=temps,
        temp_val=0.0,
        skip_greedy_top_ks=None,
        verify_top_ks=top_ks,
        enable_pdl=enable_pdl,
    )
    assert torch.equal(out[9:], dense_ref[9:])
    reconstructed = materialize_deferred_rows_torch(out, deferred)
    torch.testing.assert_close(
        reconstructed, dense_ref, rtol=1e-6, atol=1e-7, equal_nan=True
    )


@pytest.mark.parametrize("vocab", [65536, 129280])
def test_deferred_verify_softmax_reuses_compilation_and_graph_replay(
    vocab: int, device: str
) -> None:
    """Deferred softmax compiles once across row counts and filter switches."""
    selected = select_kernel(
        "sampling",
        "large_vocab_softmax_deferred",
        format_signature(logits=dense_tensor_format(torch.bfloat16)),
    )
    assert selected.name == "triton_large_vocab_softmax_deferred"
    assert selected.impl is triton_large_vocab_softmax_deferred

    max_rows = 129
    logits = torch.randn((max_rows, vocab), dtype=torch.bfloat16, device=device)
    temps = torch.linspace(0.6, 1.4, max_rows, device=device)
    top_k_off = 1 << 30
    top_ks = torch.full((max_rows,), top_k_off, dtype=torch.int32, device=device)
    top_ps = torch.ones((max_rows,), dtype=torch.float32, device=device)
    assert (
        try_verify_softmax_deferred(logits[:4], temps[:4], top_ks[:4], top_ps[:4])
        is not None
    )
    assert (
        try_verify_softmax_deferred(
            logits[:4, :65535].contiguous(), temps[:4], top_ks[:4], top_ps[:4]
        )
        is None
    )

    with assert_no_triton_compile(
        _triton_softmax_pass1, _triton_softmax_pass2_deferred
    ):
        for rows in (1, 16, 48, 128, max_rows):
            res = try_verify_softmax_deferred(
                logits[:rows], temps[:rows], top_ks[:rows], top_ps[:rows]
            )
            assert res is not None
            out, deferred = res
            reconstructed = materialize_deferred_rows_torch(out, deferred)
            expected = try_verify_softmax(logits[:rows], temps[:rows], top_ks[:rows])
            assert expected is not None
            torch.testing.assert_close(reconstructed, expected, rtol=1e-6, atol=1e-7)

        # Replay one captured graph across open, mixed, greedy, and filtered.
        g_rows = 8
        g_logits = logits[:g_rows].clone()
        g_temps = temps[:g_rows].clone()
        g_ks = top_ks[:g_rows].clone()
        g_ps = top_ps[:g_rows].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_res = try_verify_softmax_deferred(g_logits, g_temps, g_ks, g_ps)
            assert g_res is not None
            g_out, g_deferred = g_res
        for mode in ("open", "mixed", "greedy", "top_p", "top_k", "open"):
            g_ks.fill_(top_k_off)
            g_ps.fill_(1.0)
            if mode == "mixed":
                g_ks[0] = 1
                g_ks[2:4] = 32
                g_ps[4:6] = 0.9
            elif mode == "greedy":
                g_ks.fill_(1)
            elif mode == "top_p":
                g_ps.fill_(0.95)
            elif mode == "top_k":
                g_ks.fill_(64)
            graph.replay()
            got = materialize_deferred_rows_torch(g_out, g_deferred)
            ref = try_verify_softmax(g_logits, g_temps, g_ks)
            assert ref is not None
            torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-7)
        graph.reset()


def test_deferred_verify_softmax_uses_int64_row_offsets(device: str) -> None:
    """Deferred softmax addresses row strides above 2^31 without int32 wrap."""
    stride = (1 << 31) + 2048
    vocab = 32768
    raw = torch.empty(stride + vocab, dtype=torch.bfloat16, device=device)
    logits = raw.as_strided((2, vocab), (stride, 1))
    logits[0].fill_(0.0)
    logits[1].fill_(-20.0)
    logits[1, vocab - 3] = 10.0
    out_raw = torch.empty(stride + vocab, dtype=torch.float32, device=device)
    out = out_raw.as_strided((2, vocab), (stride, 1))
    temps = torch.ones((2,), dtype=torch.float32, device=device)
    # Row 0 filtered (writes out[0]); Row 1 uncut deferred.
    top_ks = torch.tensor([50, 1 << 30], dtype=torch.int32, device=device)
    top_ps = torch.ones((2,), dtype=torch.float32, device=device)
    out[1].fill_(9.0)
    _, deferred = triton_large_vocab_softmax_deferred(
        logits,
        out,
        temp_arr=temps,
        top_ks=top_ks,
        top_ps=top_ps,
        enable_pdl=False,
    )
    assert (out[1] == 9.0).all()
    assert deferred.row_state.tolist() == [
        DEFERRED_TARGET_MATERIALIZED,
        DEFERRED_TARGET_UNCUT,
    ]
    reconstructed = materialize_deferred_rows_torch(out, deferred)
    assert reconstructed[1, vocab - 3].item() == pytest.approx(1.0, abs=1e-5)
    assert reconstructed[1, 0].item() < 1e-6
    assert out[0, 0].item() == pytest.approx(1.0 / vocab, rel=1e-4)


def test_try_verify_softmax_deferred_uncut_parity_and_graph_replay(
    device: str,
) -> None:
    """Uncut deferred softmax matches deferred softmax with zero recompiles."""
    selected = select_kernel(
        "sampling",
        "large_vocab_softmax_deferred_uncut",
        format_signature(logits=dense_tensor_format(torch.bfloat16)),
    )
    assert selected.name == "triton_large_vocab_softmax_deferred_uncut"
    assert selected.impl is triton_large_vocab_softmax_deferred_uncut

    torch.manual_seed(23)
    vocab = 129280
    max_rows = 33
    logits = torch.randn((max_rows, vocab), dtype=torch.bfloat16, device=device)
    temps = torch.linspace(0.6, 1.4, max_rows, device=device)
    top_k_off = 1 << 30
    top_ks = torch.full((max_rows,), top_k_off, dtype=torch.int32, device=device)
    top_ks[::4] = 1
    top_ps = torch.ones((max_rows,), dtype=torch.float32, device=device)

    # Warmup once; verify small-vocab rejection returns None.
    assert (
        try_verify_softmax_deferred_uncut(logits[:4], temps[:4], top_ks[:4], top_ps[:4])
        is not None
    )
    assert (
        try_verify_softmax_deferred_uncut(
            logits[:4, :65535].contiguous(), temps[:4], top_ks[:4], top_ps[:4]
        )
        is None
    )

    with assert_no_triton_compile(
        _triton_softmax_pass1, _triton_softmax_pass2_deferred
    ):
        for rows in (1, 16, max_rows):
            got_res = try_verify_softmax_deferred_uncut(
                logits[:rows], temps[:rows], top_ks[:rows], top_ps[:rows]
            )
            ref_res = try_verify_softmax_deferred(
                logits[:rows], temps[:rows], top_ks[:rows], top_ps[:rows]
            )
            assert got_res is not None and ref_res is not None
            got_out, got_def = got_res
            ref_out, ref_def = ref_res
            torch.testing.assert_close(
                got_def.row_state, ref_def.row_state, rtol=0, atol=0
            )
            uncut_mask = got_def.row_state == DEFERRED_TARGET_UNCUT
            if uncut_mask.any():
                torch.testing.assert_close(
                    got_def.row_stats[uncut_mask],
                    ref_def.row_stats[uncut_mask],
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                materialize_deferred_rows_torch(got_out, got_def),
                materialize_deferred_rows_torch(ref_out, ref_def),
                rtol=0,
                atol=0,
            )

        # Verify output buffer is left untouched under direct kernel call.
        sentinel = torch.full((4, vocab), 7.5, dtype=torch.float32, device=device)
        out_u, def_u = triton_large_vocab_softmax_deferred_uncut(
            logits[:4],
            sentinel,
            temp_arr=temps[:4],
            top_ks=top_ks[:4],
            top_ps=top_ps[:4],
            enable_pdl=pdl_enabled(),
        )
        assert (out_u == 7.5).all()
        assert int(def_u.row_state[0].item()) >= 0
        assert int(def_u.row_state[1].item()) == DEFERRED_TARGET_UNCUT

        # Replay one captured graph across open and greedy batches.
        g_rows = 8
        g_logits = logits[:g_rows].clone()
        g_temps = temps[:g_rows].clone()
        g_ks = top_ks[:g_rows].clone()
        g_ps = top_ps[:g_rows].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_res = try_verify_softmax_deferred_uncut(g_logits, g_temps, g_ks, g_ps)
            assert g_res is not None
            g_out, g_deferred = g_res
        for mode in ("open", "greedy", "mixed_uncut_greedy"):
            g_ks.fill_(top_k_off)
            g_ps.fill_(1.0)
            if mode == "greedy":
                g_ks.fill_(1)
            elif mode == "mixed_uncut_greedy":
                g_ks[::2] = 1
            graph.replay()
            got = materialize_deferred_rows_torch(g_out, g_deferred)
            ref = try_verify_softmax(g_logits, g_temps, g_ks)
            assert ref is not None
            torch.testing.assert_close(got, ref, rtol=1e-6, atol=1e-7)
        graph.reset()
