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

"""GFX950 Gluon kernels behind DeepSeek V4.1's hc=4 mHC helpers."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel import workspace
from tokenspeed_kernel.numerics.torch.residual import torch_mhc_mixes
from tokenspeed_kernel.ops.residual import (
    mhc_apply_pre,
    mhc_mixes,
    mhc_post,
    prepare_mhc_shifted_weight,
    try_mhc_post_apply_pre,
    try_mhc_shifted_post_pre_norm,
    try_mhc_shifted_post_pre_norm_quantize_fp8,
)
from tokenspeed_kernel.ops.residual.triton import (
    triton_mhc_apply_pre,
    triton_mhc_mixes,
    triton_mhc_post,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required for the mHC tests", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950 import mhc  # noqa: E402

DEVICE = "cuda"
HC_EPS = 1e-6
RMS_EPS = 1e-20
SINKHORN_ITERS = 20


def _mixes_args(tokens: int, hidden: int, seed: int) -> tuple:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    residual = torch.randn(
        tokens, 4, hidden, device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    weight = torch.randn(24, 4 * hidden, device=DEVICE, generator=generator) * 0.01
    scale = torch.tensor([0.7, 1.1, 0.5], device=DEVICE)
    base = torch.randn(24, device=DEVICE, generator=generator) * 0.1
    return residual, weight, scale, base, RMS_EPS, HC_EPS, SINKHORN_ITERS


def _mixes_reference(residual, weight, scale, base, rms_eps, hc_eps, iters):
    return torch_mhc_mixes(
        residual, weight.double(), scale, base, rms_eps, hc_eps, iters
    )


@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("tokens", [1, 6, 129, 192, 641, 1025, 2049])
def test_gluon_mhc_mixes_matches_reference(tokens: int, hidden: int) -> None:
    args = _mixes_args(tokens, hidden, seed=tokens)
    actual = mhc.launch_gluon_mhc_mixes_gfx950(*args)
    expected = _mixes_reference(*args)
    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            actual_tensor.double(), expected_tensor, rtol=1e-5, atol=1e-5
        )


def test_mhc_mixes_graph_replay_matches_eager() -> None:
    args = _mixes_args(32, 5120, seed=7)
    residual = args[0]
    mhc_mixes(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outputs = mhc_mixes(*args)
    residual.copy_(torch.randn_like(residual))
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(
        graph_outputs, mhc.launch_gluon_mhc_mixes_gfx950(*args), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(graph_outputs, triton_mhc_mixes(*args), strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_gluon_mhc_mixes_no_recompile_across_batches() -> None:
    args = _mixes_args(8192, 5120, seed=3)
    residual = args[0]
    # Warm both block buckets and every reduction layout, then sweep batch
    # sizes inside them.
    for tokens in (1, 300, 2048, 8192):
        mhc.launch_gluon_mhc_mixes_gfx950(residual[:tokens], *args[1:])
    with assert_no_triton_compile(
        mhc.gluon_mhc_mixes_project_gfx950, mhc.gluon_mhc_mixes_reduce_gfx950
    ):
        for tokens in (2, 6, 17, 48, 129, 192, 256, 257, 641, 1024, 1025, 4097, 7937):
            mhc.launch_gluon_mhc_mixes_gfx950(residual[:tokens], *args[1:])


def _post_args(tokens: int, hidden: int, seed: int) -> tuple:
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    hidden_states = torch.randn(
        tokens, hidden, device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    residual = torch.randn(
        tokens, 4, hidden, device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    post = torch.rand(tokens, 4, 1, device=DEVICE, generator=generator) * 2
    comb = torch.rand(tokens, 4, 4, device=DEVICE, generator=generator)
    return hidden_states, residual, post, comb


def _assert_bf16_rounding_equivalent(actual, expected, reference, magnitude) -> None:
    # Both kernels round the same FP32 math; the RMS reduction order differs,
    # which moves a rare value by one BF16 ulp (plus FP32 rounding of the
    # summed terms, which dominates after cancellation). Neither may be
    # farther from the FP64 reference than that.
    bound = expected.double().abs() * 2**-7 + magnitude * 2**-20
    assert ((actual.double() - expected.double()).abs() <= bound).all()
    assert (actual != expected).double().mean().item() < 1e-3
    assert ((actual.double() - reference).abs() <= bound).all()


# Above 2048 tokens the post kernel streams with non-temporal accesses.
# Cached accesses up to 2048 tokens, streaming ones past them.
@pytest.mark.parametrize("tokens", [1, 641, 2049])
@pytest.mark.parametrize("hidden", [16, 4096, 5120, 7168])
def test_gluon_mhc_post_matches_triton_bitwise(tokens: int, hidden: int) -> None:
    hidden_states, residual, post, comb = _post_args(tokens, hidden, seed=tokens)
    torch.testing.assert_close(
        mhc_post(hidden_states, residual, post, comb),
        triton_mhc_post(hidden_states, residual, post, comb),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("tokens", [1, 6, 192, 641])
def test_gluon_mhc_apply_pre_matches_triton(tokens: int) -> None:
    _, residual, _, _ = _post_args(tokens, 5120, seed=tokens)
    pre = torch.rand(tokens, 4, device=DEVICE)
    weight = torch.rand(5120, device=DEVICE, dtype=torch.bfloat16)
    # The plain collapse rounds like the portable kernel, bit for bit.
    torch.testing.assert_close(
        mhc_apply_pre(residual, pre, norm_weight=None, norm_eps=None),
        triton_mhc_apply_pre(residual, pre, norm_weight=None, norm_eps=None),
        rtol=0,
        atol=0,
    )
    actual = mhc_apply_pre(residual, pre, norm_weight=weight, norm_eps=RMS_EPS)
    expected = triton_mhc_apply_pre(residual, pre, norm_weight=weight, norm_eps=RMS_EPS)
    stream_sum = (pre.unsqueeze(-1) * residual.float()).sum(1).bfloat16().double()
    reference = (
        stream_sum
        * torch.rsqrt(stream_sum.square().mean(-1, keepdim=True) + RMS_EPS)
        * weight.double()
    )
    _assert_bf16_rounding_equivalent(actual, expected, reference, reference.abs())


def test_gluon_mhc_streams_no_recompile_across_batches() -> None:
    hidden_states, residual, post, comb = _post_args(4100, 5120, seed=1)
    pre = torch.rand(4100, 4, device=DEVICE)
    weight = torch.rand(5120, device=DEVICE, dtype=torch.bfloat16)

    def run(tokens: int) -> None:
        mhc.launch_gluon_mhc_post_gfx950(
            hidden_states[:tokens], residual[:tokens], post[:tokens], comb[:tokens]
        )
        for norm_weight, norm_eps in ((None, None), (weight, RMS_EPS)):
            mhc.launch_gluon_mhc_apply_pre_gfx950(
                residual[:tokens],
                pre[:tokens],
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                quantize=False,
            )

    # Warm the cached and the streaming post variants.
    run(1)
    run(2049)
    with assert_no_triton_compile(
        mhc.gluon_mhc_post_gfx950, mhc.gluon_mhc_apply_pre_gfx950
    ):
        for tokens in (2, 6, 16, 48, 129, 192, 300, 2048, 2050, 4100):
            run(tokens)


@pytest.mark.parametrize("tokens", [1, 12, 160, 768])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_gluon_mhc_post_apply_pre_matches_unfused_bitwise(
    tokens: int, hidden: int
) -> None:
    hidden_states, residual, post, comb = _post_args(tokens, hidden, seed=tokens)
    pre = torch.rand(tokens, 4, device=DEVICE)
    weight = (torch.rand(hidden, device=DEVICE) + 0.5).to(torch.bfloat16)
    expected = mhc_apply_pre(
        mhc_post(hidden_states, residual, post, comb),
        pre,
        norm_weight=weight,
        norm_eps=1e-6,
    )
    actual = try_mhc_post_apply_pre(
        hidden_states, residual, post, comb, pre, weight, 1e-6
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gluon_mhc_post_apply_pre_reads_streams_past_2gib() -> None:
    hidden = 5120
    tokens = 2**31 // (4 * hidden * 2) + 2
    # Only the last tokens, whose streams start past 2 GiB, are compared.
    hidden_states = torch.empty(tokens, hidden, device=DEVICE, dtype=torch.bfloat16)
    residual = torch.empty(tokens, 4, hidden, device=DEVICE, dtype=torch.bfloat16)
    post = torch.empty(tokens, 4, 1, device=DEVICE)
    comb = torch.empty(tokens, 4, 4, device=DEVICE)
    pre = torch.empty(tokens, 4, device=DEVICE)
    tail = slice(tokens - 3, tokens)
    for target, value in zip(
        (hidden_states, residual, post, comb), _post_args(3, hidden, seed=7)
    ):
        target[tail] = value
    pre[tail] = torch.rand(3, 4, device=DEVICE)
    weight = (torch.rand(hidden, device=DEVICE) + 0.5).to(torch.bfloat16)
    actual = try_mhc_post_apply_pre(
        hidden_states, residual, post, comb, pre, weight, 1e-6
    )
    expected = try_mhc_post_apply_pre(
        hidden_states[tail],
        residual[tail],
        post[tail],
        comb[tail],
        pre[tail],
        weight,
        1e-6,
    )
    torch.testing.assert_close(actual[tail], expected, rtol=0, atol=0)


def _shifted_args(tokens: int, seed: int, hidden: int = 5120) -> tuple:
    hidden_states, residual, _, _ = _post_args(tokens, hidden, seed)
    weight, scale, base = _mixes_args(1, hidden, seed)[1:4]
    previous = torch.randn_like(residual)
    pre, post, comb = (
        t.contiguous()
        for t in mhc.launch_gluon_mhc_mixes_gfx950(
            previous, weight, scale, base, RMS_EPS, HC_EPS, SINKHORN_ITERS
        )
    )
    norm_weight = torch.rand(hidden, device=DEVICE, dtype=torch.bfloat16) + 0.5
    return (
        hidden_states,
        residual,
        pre,
        post,
        comb,
        weight,
        scale,
        base,
        RMS_EPS,
        HC_EPS,
        SINKHORN_ITERS,
        norm_weight,
        RMS_EPS,
    )


def _within_ulps(actual, expected, ulps: int = 1) -> None:
    bound = expected.float().abs() * (ulps * 2**-7) + 1e-6
    excess = ~((actual.float() - expected.float()).abs() <= bound)
    differing = (actual != expected).float().mean().item()
    assert not excess.any(), (excess.sum().item(), differing)
    assert differing < 1e-3, differing


# Decode-sized rows (one per mega_mhc configuration, 138 with blocks that
# share an XCD and a partial 32-row group), rows from the kernel's minimum, a
# tail of neither 32 nor 4, a split count change, and a hidden size whose last
# finish pass is partial.
@pytest.mark.parametrize(
    "tokens,hidden",
    [
        (6, 5120),
        (138, 5120),
        (384, 5120),
        (500, 5120),
        (768, 5120),
        (mhc.SHIFTED_DECODE_MAX_TOKENS, 5120),
        (mhc.SHIFTED_MIN_TOKENS, 5120),
        (4100, 5120),
        (6001, 5120),
        (4100, 1152),
    ],
)
def test_gluon_mhc_shifted_post_pre_norm_matches_unfused(
    tokens: int, hidden: int
) -> None:
    args = _shifted_args(tokens, seed=tokens, hidden=hidden)
    hidden_states, residual, pre, post, comb, weight, scale, base = args[:8]
    norm_weight = args[11]
    prepared = prepare_mhc_shifted_weight(weight)
    assert prepared is not None
    fused = (prepared, *args[6:])
    plain = try_mhc_shifted_post_pre_norm(*args[:5], *fused)
    quantized = try_mhc_shifted_post_pre_norm_quantize_fp8(*args[:5], *fused)
    new_residual = mhc.launch_gluon_mhc_post_gfx950(
        hidden_states, residual, post.unsqueeze(-1), comb
    )
    assert len(plain) == 5 and len(quantized) == 7
    for outputs in (plain, quantized):
        _within_ulps(outputs[0], new_residual)
        # The rest follows the fused kernel's own residual, so a one-ulp
        # difference of the residual does not carry into the references.
        expected_mixes = mhc.launch_gluon_mhc_mixes_gfx950(
            outputs[0], weight, scale, base, RMS_EPS, HC_EPS, SINKHORN_ITERS
        )
        expected_input, codes, scales = mhc.launch_gluon_mhc_apply_pre_gfx950(
            outputs[0], pre, norm_weight, RMS_EPS, True
        )
        # A one-ulp difference of the BF16 collapse, from the order of the
        # FP32 sum, can move the normalized input by two ulps.
        _within_ulps(outputs[1], expected_input, ulps=2)
        # Two BF16 weight terms keep 16 significant bits of the mixer; the
        # coefficients differ from the FP32 mixer's by up to 5e-4.
        for actual, expected in zip(outputs[2:5], expected_mixes, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        if len(outputs) == 7:
            assert (
                outputs[5].view(torch.uint8) != codes.view(torch.uint8)
            ).float().mean() < 1e-3
            assert (outputs[6] != scales).float().mean().item() < 1e-3


def test_gluon_mhc_shifted_post_pre_norm_declines() -> None:
    args = _shifted_args(mhc.SHIFTED_DECODE_MAX_TOKENS + 1, seed=5)
    prepared = prepare_mhc_shifted_weight(args[5])
    # Between the decode and the prefill batch sizes the unfused path serves
    # the boundary.
    assert try_mhc_shifted_post_pre_norm(*args[:5], prepared, *args[6:]) is None
    assert (
        try_mhc_shifted_post_pre_norm_quantize_fp8(*args[:5], prepared, *args[6:])
        is None
    )
    # Mixers the kernels do not serve are not prepared.
    assert prepare_mhc_shifted_weight(torch.zeros(24, 4 * 96, device=DEVICE)) is None
    assert prepare_mhc_shifted_weight(torch.zeros(23, 4 * 5120, device=DEVICE)) is None


def test_gluon_mhc_shifted_post_pre_norm_no_recompile_across_batches() -> None:
    args = list(_shifted_args(8192, seed=9))
    args[5] = prepare_mhc_shifted_weight(args[5])

    def run(tokens: int, quantize: bool) -> None:
        rows = [t[:tokens] for t in args[:5]]
        mhc.launch_gluon_mhc_shifted_post_pre_norm_gfx950(*rows, *args[5:], quantize)

    # Warm each mega_mhc configuration and the decode, cached and streaming
    # joins, with and without codes.
    for quantize in (False, True):
        for tokens in (6, 200, 384, 512, 768, 1536, 2048, 4096):
            run(tokens, quantize)
    with assert_no_triton_compile(
        mhc.gluon_mega_mhc_gfx950,
        mhc.gluon_mhc_shifted_post_pre_norm_gfx950,
        mhc.gluon_mhc_shifted_post_pre_norm_finish_gfx950,
        mhc.gluon_mhc_shifted_finish_decode_gfx950,
    ):
        counts = (1, 16, 33, 144, 250, 320, 400, 640, 1000, 1535, 2047, 4097, 4100)
        for tokens in (*counts, 6001, 8192):
            for quantize in (False, True):
                run(tokens, quantize)


def test_gluon_mega_mhc_replays_in_a_graph() -> None:
    """Repeated graph replays of mega_mhc match eager and re-arm the counters."""
    args = list(_shifted_args(768, seed=13))
    args[5] = prepare_mhc_shifted_weight(args[5])
    for tokens in (6, 300, 768):
        rows = [t[:tokens] for t in args[:5]]
        assert mhc._mega_mhc_config(tokens, 5120, True, rows[1].device) is not None
        # The eager launch allocates the arrival counters the graph reuses.
        eager = [
            t.clone()
            for t in mhc.launch_gluon_mhc_shifted_post_pre_norm_gfx950(
                *rows, *args[5:], True
            )
        ]
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = mhc.launch_gluon_mhc_shifted_post_pre_norm_gfx950(
                *rows, *args[5:], True
            )
        # Every replay leaves the counters re-armed for the next.
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            for actual, expected in zip(captured, eager, strict=True):
                assert torch.equal(actual, expected)


def test_mega_mhc_counters_stay_in_the_registered_region() -> None:
    """mega_mhc's persistent counters are allocated in the registered region."""
    device = torch.device("cuda", torch.cuda.current_device())
    pool = torch.cuda.MemPool()
    region = workspace._STATE_REGION
    cached = mhc._MEGA_MHC_COUNTERS.pop(device, None)
    workspace.set_zeroed_state_region(lambda: torch.cuda.use_mem_pool(pool))
    try:
        counters = mhc._mega_mhc_counters(device)
    finally:
        workspace.set_zeroed_state_region(region)
        mhc._MEGA_MHC_COUNTERS.pop(device, None)
        if cached is not None:
            mhc._MEGA_MHC_COUNTERS[device] = cached
    assert counters is not None
    pointer = counters.data_ptr()
    pools = {
        tuple(segment["segment_pool_id"])
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index
        and segment["address"] <= pointer < segment["address"] + segment["total_size"]
    }
    assert pools == {tuple(pool.id)}
