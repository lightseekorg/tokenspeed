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
from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import (
    softmax,
    softmax_batch_invariant,
    sparse_softmax_batch_invariant,
)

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


@pytest.mark.parametrize("vocab", [128, 1023, 1025, 4097, 16384, 24576, 40001, 163840])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_sparse_softmax_batch_invariant_matches_dense(
    vocab: int, enable_pdl: bool, device: str
) -> None:
    """Sparse softmax matches dense softmax_batch_invariant bit-for-bit."""
    generator = torch.Generator(device=device).manual_seed(vocab)
    rows, top_k = 12, 16
    ids = torch.stack(
        [
            torch.randperm(vocab, generator=generator, device=device)[:top_k]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    scores = torch.randn(rows, top_k, generator=generator, device=device) * 3.0
    # Include high-magnitude rows to verify max-shift stability without overflow.
    scores[0] = scores[0] * 100.0 + 1e4
    scores[1] = scores[1] * 100.0 - 1e4
    temperature = torch.linspace(0.5, 1.5, rows, device=device)
    dense = torch.full((rows, vocab), float("-inf"), device=device, dtype=torch.float32)
    dense.scatter_(1, ids.long(), scores)
    expected = softmax_batch_invariant(
        dense, temperature=temperature, enable_pdl=enable_pdl
    ).gather(1, ids.long())
    actual = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temperature, enable_pdl=enable_pdl
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("vocab", [1023, 1025])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_sparse_softmax_single_tile_scalar_rounding(
    vocab: int, enable_pdl: bool, device: str
) -> None:
    """Single-tile and multi-tile scalar widths match dense softmax_batch_invariant."""
    ids = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    scores = torch.tensor([[3.0, 2.0, 1.0]], dtype=torch.float32, device=device)
    temperature = torch.tensor([0.65], dtype=torch.float32, device=device)
    dense = torch.full((1, vocab), float("-inf"), device=device, dtype=torch.float32)
    dense.scatter_(1, ids.long(), scores)
    expected = softmax_batch_invariant(
        dense, temperature=temperature, enable_pdl=enable_pdl
    ).gather(1, ids.long())
    actual = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temperature, enable_pdl=enable_pdl
    )
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_sparse_softmax_batch_invariant_graph_replay(device: str) -> None:
    """Sparse softmax replays cleanly inside a CUDA Graph with updated inputs."""
    vocab, rows, top_k = 163840, 8, 16
    generator = torch.Generator(device=device).manual_seed(7)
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
@pytest.mark.parametrize("peak", [20.0, 18.75])
def test_softmax_low_temperature_normalization(
    vocab: int, peak: float, device: str
) -> None:
    """Pass 1 and Pass 2 use identical non-FMA rounding so low-T softmax stays normalized."""
    ids = torch.tensor([[0, 128, 132]], dtype=torch.int32, device=device)
    scores = torch.tensor([[peak, 0.0, 0.0]], dtype=torch.float32, device=device)
    temperature = torch.tensor([1.1e-6], dtype=torch.float32, device=device)

    dense = torch.full((1, vocab), float("-inf"), dtype=torch.float32, device=device)
    dense.scatter_(1, ids.long(), scores)
    dense_probs = softmax_batch_invariant(dense, temperature=temperature).gather(
        1, ids.long()
    )
    sparse_probs = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temperature
    )
    expected = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    assert torch.equal(dense_probs.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(sparse_probs.view(torch.int32), expected.view(torch.int32))

    # Also verify a non-degenerate known distribution against FP64 reference.
    known_scores = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float32, device=device)
    known_temp = torch.tensor([0.5], dtype=torch.float32, device=device)
    dense_known = torch.full(
        (1, vocab), float("-inf"), dtype=torch.float32, device=device
    )
    dense_known.scatter_(1, ids.long(), known_scores)
    ref = torch.softmax(known_scores.double() / 0.5, dim=-1).float()
    got_dense = softmax_batch_invariant(dense_known, temperature=known_temp).gather(
        1, ids.long()
    )
    got_sparse = sparse_softmax_batch_invariant(
        ids, known_scores, vocab_size=vocab, temperature=known_temp
    )
    assert torch.equal(got_sparse.view(torch.int32), got_dense.view(torch.int32))
    torch.testing.assert_close(got_sparse, ref, rtol=1e-6, atol=1e-6)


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
    """A zero or underflowed inverse temperature must leave masked tokens at zero."""
    temps = torch.tensor([0.0, 1.0, 1e38], dtype=torch.float32, device=device)
    ids = torch.tensor([[0, 128, vocab - 1]], dtype=torch.int32, device=device).repeat(
        3, 1
    )
    scores = torch.tensor([[1.0, 0.0, -torch.inf]], device=device).repeat(3, 1)
    dense = torch.full((3, vocab), -torch.inf, device=device)
    dense.scatter_(1, ids.long(), scores)

    got_dense = softmax_batch_invariant(dense, temperature=temps)
    got_sparse = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temps
    )
    expected = torch.zeros_like(dense)
    expected[:, [0, 128]] = 0.5
    expected[1] = torch.softmax(dense[1], dim=-1)
    torch.testing.assert_close(got_dense, expected, rtol=1e-6, atol=0)
    assert torch.equal(
        got_sparse.view(torch.int32), got_dense.gather(1, ids.long()).view(torch.int32)
    )


def test_sparse_softmax_tiles_large_batch_within_persistent_workspace(
    device: str,
) -> None:
    """Batches larger than the 1 MiB workspace tile rows cleanly with bit-exact parity."""
    vocab, rows, top_k = 163840, 7000, 8
    gen = torch.Generator(device=device).manual_seed(123)
    # Stride 4097 is coprime to 163840, so every row has distinct IDs across slices.
    base = (torch.arange(rows, dtype=torch.int32, device=device) * 31)[:, None]
    offsets = (torch.arange(top_k, dtype=torch.int32, device=device) * 4097)[None, :]
    ids = (base + offsets) % vocab
    scores = torch.randn(rows, top_k, generator=gen, device=device) * 2.0
    temps = torch.linspace(0.5, 1.5, rows, device=device)
    out = torch.empty_like(scores)

    got = sparse_softmax_batch_invariant(
        ids, scores, vocab_size=vocab, temperature=temps, out=out
    )
    assert got.data_ptr() == out.data_ptr()

    # Check head, workspace-tile boundary, and tail rows against single-chunk runs.
    for sl in (slice(0, 8), slice(6548, 6560), slice(rows - 8, rows)):
        expected = sparse_softmax_batch_invariant(
            ids[sl].contiguous(),
            scores[sl].contiguous(),
            vocab_size=vocab,
            temperature=temps[sl].contiguous(),
        )
        assert torch.equal(got[sl].view(torch.int32), expected.view(torch.int32))
