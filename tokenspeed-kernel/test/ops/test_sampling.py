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
from tokenspeed_kernel.numerics.torch.sampling import (
    torch_gather_and_expand_scalars,
    torch_min_p_renorm_prob,
    torch_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
    fused_topk_topp_workspace_size,
)
from tokenspeed_kernel.ops.sampling.triton import (
    gather_and_expand_scalars,
    min_p_renorm_prob,
)
from tokenspeed_kernel.platform import current_platform

# Sentinel matching tokenspeed.runtime.sampling.sampling_params._TOP_K_DISABLED.
_TOP_K_DISABLED = 1 << 30

# The fused top-k + top-p kernel ships only as a CUDA build; on ROCm the
# Python entry point resolves to a RuntimeError stub. Gate the tests instead
# of failing loudly on AMD CI.
requires_nvidia = pytest.mark.skipif(
    not current_platform().is_nvidia,
    reason="fused_topk_topp kernel is NVIDIA-only",
)


def _make_pools(pool_rows: int, device: str):
    temp = torch.linspace(0.5, 1.5, pool_rows, device=device, dtype=torch.float32)
    top_k = torch.arange(1, pool_rows + 1, device=device, dtype=torch.int32)
    top_p = torch.linspace(0.5, 1.0, pool_rows, device=device, dtype=torch.float32)
    min_p = torch.linspace(0.0, 0.2, pool_rows, device=device, dtype=torch.float32)
    seed = torch.arange(100, 100 + pool_rows, device=device, dtype=torch.int64)
    offsets = torch.arange(0, pool_rows, device=device, dtype=torch.int32) * 7
    return temp, top_k, top_p, min_p, seed, offsets


@pytest.mark.parametrize("bs", [1, 4, 7])
@pytest.mark.parametrize("n", [1, 4, 8])
def test_gather_full(bs: int, n: int, device: str) -> None:
    pool_rows = 32
    torch.manual_seed(0)
    temp_p, top_k_p, top_p_p, min_p_p, seed_p, offsets_p = _make_pools(
        pool_rows, device
    )
    index = torch.randint(0, pool_rows, (bs,), device=device, dtype=torch.int32)

    temps, top_ks, top_ps, min_ps, seeds, offsets = gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=min_p_p,
        seed=seed_p,
        offsets=offsets_p,
        n=n,
    )

    expected = torch_gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=min_p_p,
        seed=seed_p,
        offsets=offsets_p,
        n=n,
    )
    for got, want in zip(
        (temps, top_ks, top_ps, min_ps, seeds, offsets), expected, strict=True
    ):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("n", [1, 5])
def test_gather_no_min_p_no_seed(n: int, device: str) -> None:
    """Verify path: drop min_p, seed, and offsets."""
    pool_rows = 16
    temp_p, top_k_p, top_p_p, _, _, _ = _make_pools(pool_rows, device)
    index = torch.arange(8, device=device, dtype=torch.int32) % pool_rows

    temps, top_ks, top_ps, min_ps, seeds, offsets = gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        n=n,
    )

    assert min_ps is None
    assert seeds is None
    assert offsets is None
    expected = torch_gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=None,
        seed=None,
        offsets=None,
        n=n,
    )
    for got, want in zip((temps, top_ks, top_ps), expected[:3], strict=True):
        torch.testing.assert_close(got, want)


def test_gather_sample_basic(device: str) -> None:
    """flashinfer.py sample(): seed + offsets, no min_p, n=1."""
    pool_rows = 16
    temp_p, top_k_p, top_p_p, _, seed_p, offsets_p = _make_pools(pool_rows, device)
    index = torch.tensor([3, 1, 0, 2], device=device, dtype=torch.int32)

    temps, top_ks, top_ps, min_ps, seeds, offsets = gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        seed=seed_p,
        offsets=offsets_p,
        n=1,
    )

    assert min_ps is None
    assert seeds is not None
    assert offsets is not None
    expected = torch_gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=None,
        seed=seed_p,
        offsets=offsets_p,
        n=1,
    )
    torch.testing.assert_close(temps, expected[0])
    torch.testing.assert_close(seeds, expected[4])
    torch.testing.assert_close(offsets, expected[5])
    assert offsets.dtype == torch.int64


def test_gather_min_p_only(device: str) -> None:
    """flashinfer_full.py verify(): min_p yes, seed no, offsets no."""
    pool_rows = 16
    temp_p, top_k_p, top_p_p, min_p_p, _, _ = _make_pools(pool_rows, device)
    index = torch.tensor([0, 5, 3], device=device, dtype=torch.int32)

    temps, top_ks, top_ps, min_ps, seeds, offsets = gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=min_p_p,
        n=4,
    )

    assert seeds is None
    assert offsets is None
    assert min_ps is not None
    expected = torch_gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=min_p_p,
        seed=None,
        offsets=None,
        n=4,
    )
    torch.testing.assert_close(min_ps, expected[3])


@requires_nvidia
@pytest.mark.parametrize(
    "ks,ps,tag",
    [
        # Mode 3.1: top-K only (P=1.0).
        ([1, 16, 64, 128, 1, 64, 16, 128], [1.0] * 8, "topk-only"),
        # Mode 3.2: top-P only (K sentinel → radix path).
        (
            [_TOP_K_DISABLED] * 8,
            [0.5, 0.7, 0.9, 0.95, 0.99, 0.5, 0.9, 0.8],
            "topp-only",
        ),
        # Mode 3.3: top-K + top-P together.
        (
            [64, 64, 32, 128, 16, 8, 64, 128],
            [0.9, 0.5, 0.8, 0.7, 0.95, 0.6, 0.9, 0.99],
            "topk+topp",
        ),
        # Mixed batch: different rows take different paths in one launch.
        (
            [64, _TOP_K_DISABLED, 1, 128, 32, _TOP_K_DISABLED, 16, 8],
            [0.9, 0.9, 1.0, 0.7, 0.95, 0.5, 0.8, 0.99],
            "mixed",
        ),
    ],
)
def test_fused_topk_topp_matches_pipeline(
    device: str, ks: list[int], ps: list[float], tag: str
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for fused_topk_topp_renorm test")
    torch.manual_seed(0)
    bs, V = len(ks), 8192
    logits = torch.randn(bs, V, device=device, dtype=torch.float32) * 3.0
    probs = torch.softmax(logits, dim=-1)
    top_ks = torch.tensor(ks, dtype=torch.int32, device=device)
    top_ps = torch.tensor(ps, dtype=torch.float32, device=device)

    ref = torch_topk_topp_renorm(probs, top_ks, top_ps)
    ours = fused_topk_topp_renorm(
        probs.clone(), top_ks, top_ps, in_place_skip=False, conditional_body=False
    )

    # Each kept row should renormalize to 1 within fp32 ulp tolerance.
    torch.testing.assert_close(
        ours.sum(dim=-1), torch.ones(bs, device=device), atol=1e-5, rtol=1e-5
    )
    # The fused kernel must produce the same kept set on every row. Allow
    # a single position of disagreement to absorb ties at the top-p cutoff
    # (cumulative-sum rounding can include/exclude the boundary by 1 entry).
    pos_ref = ref > 0
    pos_ours = ours > 0
    pos_diff = (pos_ref != pos_ours).sum(dim=-1).max().item()
    assert pos_diff <= 1, f"[{tag}] kept-position mismatch up to {pos_diff} per row"
    # Renormalized values: sub-ulp accumulation order differs by row scale,
    # so 1e-5 is the right tolerance (matches the per-row sum bound).
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-4)


def _offset_view(t: torch.Tensor, off: int) -> torch.Tensor:
    """Return a [shape]-view of ``t``'s data whose ``data_ptr`` sits ``off``
    floats past a fresh allocation, so the row base is 4B- but not 16B-aligned.

    The copy MUST be in-place: any out-of-place op would silently reallocate a
    fresh (256B-aligned) tensor and destroy the offset under test.
    """
    flat = torch.empty(t.numel() + off, dtype=t.dtype, device=t.device)
    view = flat[off : off + t.numel()].view(t.shape)
    view.copy_(t)
    return view


@requires_nvidia
@pytest.mark.parametrize(
    "probs_off,out_off,V,tag",
    [
        (0, 0, 8192, "aligned-control"),
        # (1) probs/out are views whose data_ptr is not 16B-aligned. Any slice or
        # gather off a larger pooled buffer can produce this.
        (1, 0, 8192, "probs-view-off-4B"),
        (2, 0, 8192, "probs-view-off-8B"),
        (0, 1, 8192, "out-view-off-4B"),
        (1, 1, 8192, "both-views-off-4B"),
        # probs and out land in *different* 16B phases, so no single peel can
        # align both: the kernel keeps vectorized loads and writes kept lanes
        # scalar. Exercises that store path specifically.
        (1, 2, 8192, "views-out-of-phase"),
        # (2) vocab_size % 4 != 0 pushes every row b >= 1 off a 16B boundary even
        # when the base allocation is 256B-aligned.
        (0, 0, 8191, "odd-vocab"),
        (0, 0, 8190, "odd-vocab-2mod4"),
    ],
)
def test_fused_topk_topp_unaligned_rows(
    device: str, probs_off: int, out_off: int, V: int, tag: str
) -> None:
    """Rows that are not 16B-aligned must not fault.

    Mode 3.2 (top-p only, reached via the top-k sentinel) scans the row with
    float4 vector loads. A float4 access must be naturally aligned, so an
    unaligned row base used to abort the process with CUDA "misaligned address".
    The kernel now gates the vector path on the actual row alignment and falls
    back to the scalar loop, which must stay numerically identical.
    """

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for fused_topk_topp_renorm test")
    torch.manual_seed(0)
    bs = 4  # > 1, so the odd-V cases exercise a misaligned row b >= 1
    probs = torch.softmax(
        torch.randn(bs, V, device=device, dtype=torch.float32) * 3.0, dim=-1
    )
    # Sentinel top_k routes every row through the radix top-p path (mode 3.2).
    top_ks = torch.full((bs,), _TOP_K_DISABLED, dtype=torch.int32, device=device)
    top_ps = torch.full((bs,), 0.8, dtype=torch.float32, device=device)

    ref = torch_topk_topp_renorm(probs, top_ks, top_ps)

    probs_in = _offset_view(probs, probs_off) if probs_off else probs
    out = _offset_view(torch.empty_like(probs), out_off) if out_off else None
    if probs_off:
        assert probs_in.data_ptr() % 16 != 0, "offset lost; probs got re-aligned"

    ours = fused_topk_topp_renorm(
        probs_in, top_ks, top_ps, out=out, in_place_skip=False, conditional_body=False
    )
    torch.cuda.synchronize()  # surface an async misaligned-address fault here

    torch.testing.assert_close(
        ours.sum(dim=-1), torch.ones(bs, device=device), atol=1e-5, rtol=1e-5
    )
    pos_diff = ((ref > 0) != (ours > 0)).sum(dim=-1).max().item()
    assert pos_diff <= 1, f"[{tag}] kept-position mismatch up to {pos_diff} per row"
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-4)


@requires_nvidia
def test_fused_topk_topp_workspace_size_grows_with_batch(device: str) -> None:
    """Workspace size must grow monotonically with batch and vocab so callers
    can pre-allocate a buffer sized for ``max_bs × vocab``."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for fused_topk_topp_workspace_size test")
    V = 8192
    small = fused_topk_topp_workspace_size(1, V)
    large = fused_topk_topp_workspace_size(64, V)
    assert small > 0
    assert large > small


@requires_nvidia
def test_fused_topk_topp_external_workspace(device: str) -> None:
    """Pre-allocated workspace path must produce the same result as the
    auto-allocated one, so the runtime can hoist the alloc out of the hot
    path."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for fused_topk_topp_external_workspace test")
    torch.manual_seed(1)
    bs, V = 4, 8192
    probs = torch.softmax(
        torch.randn(bs, V, device=device, dtype=torch.float32) * 2.5, dim=-1
    )
    top_ks = torch.tensor(
        [32, _TOP_K_DISABLED, 64, 128], dtype=torch.int32, device=device
    )
    top_ps = torch.tensor([0.9, 0.85, 0.95, 0.8], dtype=torch.float32, device=device)

    auto = fused_topk_topp_renorm(
        probs, top_ks, top_ps, in_place_skip=False, conditional_body=False
    )
    ws = torch.empty(
        fused_topk_topp_workspace_size(bs, V), dtype=torch.uint8, device=device
    )
    manual = fused_topk_topp_renorm(
        probs, top_ks, top_ps, workspace=ws, in_place_skip=False, conditional_body=False
    )
    ws_no_pdl = torch.empty_like(ws)
    no_pdl = fused_topk_topp_renorm(
        probs,
        top_ks,
        top_ps,
        workspace=ws_no_pdl,
        enable_pdl=False,
        in_place_skip=False,
        conditional_body=False,
    )
    torch.testing.assert_close(auto, manual, atol=0.0, rtol=0.0)
    torch.testing.assert_close(auto, no_pdl, atol=0.0, rtol=0.0)


def _tail_probabilities(rows: int, V: int, kept: int) -> torch.Tensor:
    """Rows whose ``kept`` largest probabilities end with two values far below
    the FP32 ulp of the kept mass (about 6e-8 near 1.0).

    Every other kept value is an exact multiple of 2**-24 and the kept mass
    stays below 1.0, so every FP32 partial sum of those values is exact in any
    summation order and only the two tail values are absorbed. A cutoff scan
    that compares FP32 prefix sums against the FP32 total therefore reaches
    the total before the tail regardless of scan order; only a P >= 1
    short-circuit keeps the whole kept set. The ``V - kept`` remainder is
    distinct and strictly below the tail, so top-K = ``kept`` selects exactly
    head + regular values + tail.
    """
    assert (kept - 3) * 2.0**-20 < 2.0**-7  # kept mass < 1.0: partial sums exact
    head = torch.tensor([1.0 - 2.0**-7], dtype=torch.float64)
    regular = torch.full((kept - 3,), 2.0**-20, dtype=torch.float64)
    tail = torch.tensor([1.2e-8, 9.5e-9], dtype=torch.float64)
    rest = 9.0e-9 - torch.arange(V - kept, dtype=torch.float64) * 1e-12
    row = torch.cat((head, regular, tail, rest)).float()
    return torch.stack([row.roll(3 * index) for index in range(rows)])


@requires_nvidia
@pytest.mark.parametrize("top_k", [_TOP_K_DISABLED, 128])
def test_fused_topk_topp_keeps_sub_ulp_tail_at_top_p_one(
    device: str, top_k: int
) -> None:
    """top_p = 1.0 requests no top-p truncation: every token of the top-K set
    (the whole row for the sentinel) stays in the support even when its
    probability is below the FP32 ulp of the running total.

    The top-K prefix scan (mode 3.1) used to stop where the FP32 prefix sum
    first reached the FP32 total, and the radix top-p threshold (mode 3.2)
    used to land above the smallest probabilities; both dropped such tokens.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for fused_topk_topp_renorm test")
    bs, V = 2, 8192
    kept = min(top_k, V)
    probs = _tail_probabilities(bs, V, kept).to(device)
    top_ks = torch.full((bs,), top_k, dtype=torch.int32, device=device)
    top_ps = torch.ones(bs, dtype=torch.float32, device=device)

    ref = torch_topk_topp_renorm(probs, top_ks, top_ps)
    ours = fused_topk_topp_renorm(
        probs, top_ks, top_ps, in_place_skip=False, conditional_body=False
    )

    assert int((ours != 0).sum().item()) == bs * kept
    torch.testing.assert_close(ours, ref, atol=0.0, rtol=1e-5)


@requires_nvidia
@pytest.mark.parametrize(
    "V,probs_off,graph",
    [(8192, 0, False), (8192, 0, True), (8190, 0, False), (8192, 1, True)],
    ids=["aligned", "aligned-graph", "odd-vocab", "view-off-4B-graph"],
)
def test_fused_topk_topp_in_place_skip(
    device: str, V: int, probs_off: int, graph: bool
) -> None:
    """In-place skip mode: rows that cut come out bitwise as from the
    out-of-place call; greedy rows (top-k 1) and rows that cut nothing (top-k
    off, top-p 1) are neither read nor written."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for fused_topk_topp_renorm test")
    torch.manual_seed(2)
    ks = [1, _TOP_K_DISABLED, 20, _TOP_K_DISABLED, 127, 1, 2, _TOP_K_DISABLED, 64]
    ps = [1.0, 1.0, 0.95, 0.9, 1.0, 0.5, 0.8, 0.5, 1.0]
    bs = len(ks)
    probs = torch.softmax(
        torch.randn(bs, V, device=device, dtype=torch.float32) * 3.0, dim=-1
    )
    top_ks = torch.tensor(ks, dtype=torch.int32, device=device)
    top_ps = torch.tensor(ps, dtype=torch.float32, device=device)
    expected = fused_topk_topp_renorm(
        probs, top_ks, top_ps, in_place_skip=False, conditional_body=False
    )

    greedy = top_ks == 1
    uncut = (top_ks == _TOP_K_DISABLED) & (top_ps >= 1.0)
    cut = ~(greedy | uncut)
    inputs = probs.clone()
    inputs[greedy] = float("nan")  # never read
    buf = _offset_view(inputs, probs_off) if probs_off else inputs.clone()
    if probs_off:
        assert buf.data_ptr() % 16 != 0, "offset lost; probs got re-aligned"

    def run() -> torch.Tensor:
        return fused_topk_topp_renorm(
            buf, top_ks, top_ps, in_place_skip=True, conditional_body=False
        )

    if graph:
        fused_topk_topp_prepare(device)
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            run()  # Load the kernels before the capture.
            graph_obj = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_obj, stream=stream):
                run()
            buf.copy_(inputs)
            graph_obj.replay()
        stream.synchronize()
    else:
        run()
        torch.cuda.synchronize()

    assert torch.equal(buf[cut], expected[cut])
    assert torch.equal(buf[uncut], probs[uncut])
    assert buf[greedy].isnan().all()


def test_gather_empty_batch(device: str) -> None:
    pool_rows = 16
    temp_p, top_k_p, top_p_p, min_p_p, seed_p, offsets_p = _make_pools(
        pool_rows, device
    )
    index = torch.empty(0, device=device, dtype=torch.int32)

    temps, top_ks, top_ps, min_ps, seeds, offsets = gather_and_expand_scalars(
        index,
        temperature=temp_p,
        top_k=top_k_p,
        top_p=top_p_p,
        min_p=min_p_p,
        seed=seed_p,
        offsets=offsets_p,
        n=5,
    )

    assert temps.numel() == 0
    assert top_ks.numel() == 0
    assert top_ps.numel() == 0
    assert min_ps.numel() == 0
    assert seeds.numel() == 0
    assert offsets.numel() == 0


@pytest.mark.parametrize("rows", [1, 3, 5])
@pytest.mark.parametrize("vocab_size", [17, 257, 1025])
def test_min_p_renorm_prob(rows: int, vocab_size: int, device: str) -> None:
    torch.manual_seed(rows * 1000 + vocab_size)
    probs = torch.rand((rows, vocab_size), device=device, dtype=torch.float32)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    min_p = torch.linspace(0.0, 0.2, rows, device=device, dtype=torch.float32)

    out = min_p_renorm_prob(probs, min_p)
    ref = torch_min_p_renorm_prob(probs, min_p)

    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(out.sum(dim=-1), torch.ones(rows, device=device))


def test_min_p_renorm_prob_bf16_min_p(device: str) -> None:
    torch.manual_seed(0)
    probs = torch.rand((4, 513), device=device, dtype=torch.float32)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    min_p = torch.tensor([0.0, 0.01, 0.05, 0.2], device=device, dtype=torch.bfloat16)

    out = min_p_renorm_prob(probs, min_p)
    ref = torch_min_p_renorm_prob(probs, min_p)

    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


def test_min_p_renorm_prob_empty_batch(device: str) -> None:
    probs = torch.empty((0, 32), device=device, dtype=torch.float32)
    min_p = torch.empty((0,), device=device, dtype=torch.float32)

    out = min_p_renorm_prob(probs, min_p)

    assert out.shape == probs.shape
    assert out.dtype == probs.dtype
