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

"""Qwen HC numerics, graph replay and row-count specialization."""

import pytest
import torch
from tokenspeed_kernel.ops.quantization.triton import (
    _fp8_token_quantize_kernel,
    fp8_quantize_per_token,
)
from tokenspeed_kernel.ops.residual import gated_residual_mix
from tokenspeed_kernel.ops.residual.triton import _launch_projection_epilogue
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_warmup_covers, recorded_triton_launches

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.residual import load_fused_hc
    from tokenspeed_kernel_ppu.ops.residual.ordered_projection import (
        _hc_mono_workspaces,
        _ordered_hc_epilogue,
        _projection_epilogue_kernel,
        _striped_bf16_mm,
    )

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")
requires_hc = pytest.mark.skipif(
    current_platform().is_ppu and current_platform().arch_version < ArchVersion(1, 5),
    reason="requires PPU 1.5 or newer",
)


def _hc_weights(rows, hidden, rank, inject):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(rows, 4 * hidden, **opts)
    down = (
        torch.randn(rank + 8 if inject else rank, 4 * hidden, **opts)
        / (4 * hidden) ** 0.5
    )
    up = torch.randn(4 * hidden, rank, **opts) / rank**0.5
    return x, down, up


def _hc_mix(x, down, up, scale):
    hidden, rank = x.shape[1] // 4, up.shape[1]
    return gated_residual_mix(
        x,
        down,
        up,
        4,
        hidden,
        rank,
        projection_rows=rank + 4 if down.shape[0] > rank else rank,
        projection_scale=scale,
        weights_independent=True,
        solution="ppu",
        override=None,
    )


def _hc_reference(x, down, up, scale):
    rank = up.shape[1]
    width = rank + 4 if down.shape[0] > rank else rank
    act, logits = _launch_projection_epilogue(
        torch.nn.functional.linear(x, down)[:, :width], rank, 4, scale
    )
    result = x.new_empty((x.shape[0], x.shape[1] // 4))
    load_fused_hc().hc_mix_gates(torch.nn.functional.linear(act, up), x, result)
    return result, logits


@pytest.mark.parametrize(
    "rows,inject", [(7, True), (31, True), (33, True), (32, False), (64, False)]
)
@requires_hc
def test_cooperative_hc_replay(rows, inject):
    """A single grid must consume fresh data and preserve both BF16 boundaries."""
    torch.manual_seed(5371 + rows)
    x, down, up = _hc_weights(rows, 2048, 256, inject)
    scale = 0.625
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _hc_mix(x, down, up, scale)
        _hc_reference(x, down, up, scale)
        graph = torch.cuda.CUDAGraph()
        with recorded_triton_launches() as names, torch.cuda.graph(
            graph, stream=stream
        ):
            captured = _hc_mix(x, down, up, scale)
        # A partition with too few resident blocks retains the ordered path.
        if rows in _hc_mono_workspaces(x.get_device(), inject):
            assert not names, names
        else:
            assert any("_ordered_hc_epilogue" in name for name in names)
        for step in range(4):
            x.normal_()
            if step == 2:
                down.neg_()
                up.neg_()
            graph.replay()
            torch.testing.assert_close(
                captured, _hc_reference(x, down, up, scale), rtol=0, atol=0
            )
        torch.cuda.current_stream().synchronize()


@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
@requires_hc
def test_qwen_small_hc_matches_vendor(hidden, rank, inject):
    torch.manual_seed(2609)
    x, down, up = _hc_weights(65, hidden, rank, inject)

    def run(rows):
        return _hc_mix(x[:rows], down, up, 1.0)

    def check(rows):
        expected = _hc_reference(x[:rows], down, up, 1.0)
        torch.testing.assert_close(run(rows), expected, atol=0, rtol=0)

    def warm(start_rows):
        # Simulate a single startup forward, without warming the reference.
        with kernel_warmup(enabled=True):
            run(start_rows)

    kernels = (_striped_bf16_mm, _ordered_hc_epilogue, _projection_epilogue_kernel)
    # Cover each transition into and out of the ordered and cooperative paths.
    rows = (1, 2, 3, 15, 16, 17, 23, 24, 25, 27, 28, 31, 32, 33, 63, 64, 65)
    assert_warmup_covers(kernels, lambda: warm(65), check, rows)
    assert_warmup_covers(kernels, lambda: warm(4), check, (17, 24))
    # A decode warmup can start in the ordered path instead.
    assert_warmup_covers(kernels, lambda: warm(32), check, (1, 4, 33, 64, 65))

    # Check real ordered launches as well as numerical parity.
    if (hidden, inject) not in ((2048, True), (2560, False)):
        return
    with recorded_triton_launches() as names:
        run(17 if hidden == 2048 else 4)
        torch.cuda.synchronize()

    for expected in ("_striped_bf16_mm", "_ordered_hc_epilogue"):
        assert any(expected in name for name in names), (expected, names)


@pytest.mark.parametrize("hidden,rank,wide_rows", [(2048, 256, 1024), (2560, 320, 512)])
@requires_hc
def test_native_hc_up_graph_replay(hidden, rank, wide_rows):
    """Check gate rounding and partial-tile stores across up-projection schedules."""
    torch.manual_seed(42)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    up = torch.randn((4 * hidden, rank), **opts) / rank**0.5
    native = load_fused_hc()
    # Small grids, two row blocks, wide channel tiles and paired row tiles.
    row_counts = (2, 32, 33, 64, 65, 128, 129)
    if hidden == 2048:
        # Only this shape specializes the two-row-block grid.
        row_counts += (256, 257)
    row_counts += (wide_rows - 1, wide_rows, wide_rows + 1, 1535, 1536, 1537)
    for rows in row_counts:
        activated = torch.randn((rows, rank), **opts)
        normalized = torch.randn((rows, 4 * hidden), **opts)
        storage = torch.full((rows + 128, hidden), torch.inf, **opts)
        output = storage[:rows]
        expected = torch.empty_like(output)
        native.fused_hc_up(activated, normalized, up, output)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            native.fused_hc_up(activated, normalized, up, output)
        for _ in range(2):
            activated.normal_()
            normalized.normal_()
            up.normal_(std=rank**-0.5)
            graph.replay()
            gates = torch.nn.functional.linear(activated, up)
            native.hc_mix_gates(gates, normalized, expected)
            assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
            assert torch.isposinf(storage[rows:]).all()


@pytest.mark.parametrize(
    "width,lowrank,rows",
    [(260, 256, 2), (260, 256, 17), (320, 320, 7), (324, 320, 16), (324, 320, 24)],
)
@requires_hc
def test_ordered_epilogue_matches_sequential_stripe_sum(width, lowrank, rows):
    torch.manual_seed(817)
    splits = 54 if lowrank == 320 else 43
    partial = torch.randn(splits, rows, width, device="cuda", dtype=torch.float32)
    total = torch.zeros_like(partial[0])
    for stripe in partial:
        total += stripe
    value = total.bfloat16().float() * 0.625

    def run(block):
        activated = torch.empty(rows, lowrank, device="cuda", dtype=torch.bfloat16)
        inject = torch.empty(rows, 4, device="cuda", dtype=torch.bfloat16)
        _ordered_hc_epilogue[(rows, (width + block - 1) // block)](
            partial,
            activated,
            inject,
            rows,
            0.625,
            width,
            lowrank,
            4,
            width > lowrank,
            splits,
            block,
            num_warps=4,
        )
        return activated, inject

    # Compare the unchanged transcendental implementation exactly; the separate
    # PyTorch sigmoid reference allows one BF16 rounding unit.
    old_activated, _ = run(32)
    activated, inject = run(128)
    torch.testing.assert_close(activated, old_activated, atol=0, rtol=0)
    torch.testing.assert_close(
        activated,
        (value[:, :lowrank] * torch.sigmoid(value[:, :lowrank])).bfloat16(),
        atol=1e-6,
        rtol=2**-7,
    )
    if width > lowrank:
        torch.testing.assert_close(
            inject, value[:, lowrank:].bfloat16(), atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "rows,rank",
    [
        (1, 64),
        (3, 192),
        (16, 256),
        (17, 320),
        (32, 384),
        (4097, 64),
        (4097, 320),
        (4097, 384),
    ],
)
@requires_hc
def test_native_hc_up_prefetch_panel_boundaries(rows, rank):
    """Single, odd and even K panel counts consume only initialized storage."""
    torch.manual_seed(739 + rank + rows)
    hidden = 128
    options = dict(device="cuda", dtype=torch.bfloat16)
    activated = torch.randn(rows, rank, **options) * 0.1
    normalized = torch.randn(rows, 4 * hidden, **options)
    up = torch.randn(4 * hidden, rank, **options) * 0.01
    output = torch.empty(rows, hidden, **options)
    expected = torch.empty_like(output)
    gates64 = activated.cpu().double() @ up.cpu().double().T
    gates = gates64.to(device="cuda", dtype=torch.bfloat16)
    native = load_fused_hc()
    native.hc_mix_gates(gates, normalized, expected)
    native.fused_hc_up(activated, normalized, up, output)
    # FP32 MMA and FP64 products can straddle one BF16 rounding boundary.
    torch.testing.assert_close(output, expected, atol=2**-9, rtol=2**-7)


@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
@requires_hc
def test_prefill_down_projection_matches_linear(hidden, rank):
    pytest.importorskip("deep_gemm")
    from tokenspeed_kernel.workspace import persistent_workspace_region
    from tokenspeed_kernel_ppu.ops.residual.ordered_projection import down_projection

    torch.manual_seed(573)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(4097, 4 * hidden, **opts)
    weight = torch.randn(rank + 8, 4 * hidden, **opts) * 0.01
    down_projection(x, weight, workspace_region=persistent_workspace_region)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        out = down_projection(x, weight, workspace_region=persistent_workspace_region)
    assert "aten::linear" not in {event.key for event in profile.key_averages()}
    torch.testing.assert_close(
        out, torch.nn.functional.linear(x, weight), atol=0, rtol=0
    )


def _check_boundary(kernel, run, small, large):
    def warm(rows):
        with kernel_warmup(enabled=True):
            run(rows)

    for rows in (small, large):
        assert_warmup_covers((kernel,), lambda n=rows: warm(n), run, (small, large))


def test_projection_and_quantization_warmup():
    x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    projected = x.new_empty((1024, 264)).normal_()

    def quant(n):
        return fp8_quantize_per_token(x[:n])

    def epilogue(n):
        return _launch_projection_epilogue(projected[:n, :260], 256, 4, 0.5)

    for kernel, run, small, large in (
        (_fp8_token_quantize_kernel, quant, 4095, 4096),
        (_projection_epilogue_kernel, epilogue, 1023, 1024),
    ):
        _check_boundary(kernel, run, small, large)
        # Changing the number of warps must preserve every shared row, including
        # the exact FP8 codes and FP32 scales at the dispatch boundary.
        for before, after in zip(run(small), run(large), strict=True):
            assert torch.equal(
                before.view(torch.uint8), after[:small].view(torch.uint8)
            )


def test_unaligned_contiguous_token_quantization():
    storage = torch.randn(4096 * 2048 + 1, device="cuda", dtype=torch.bfloat16)
    x = storage[1:].view(4096, 2048)
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    for ref, actual in zip(
        fp8_quantize_per_token(x.clone()), fp8_quantize_per_token(x), strict=True
    ):
        assert torch.equal(ref.view(torch.uint8), actual.view(torch.uint8))
