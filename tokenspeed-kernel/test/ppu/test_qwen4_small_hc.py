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

"""Qwen small-row HC numerics and runtime row-count specialization."""

import pytest
import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.residual import gated_residual_mix
from tokenspeed_kernel.ops.residual.triton import (
    _launch_projection_epilogue,
    _projection_epilogue_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_warmup_covers

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.gemm.striped import _striped_bf16_mm
    from tokenspeed_kernel_ppu.ops.residual import load_fused_hc
    from tokenspeed_kernel_ppu.ops.residual.ordered_projection import (
        _hc_mono_workspaces,
        _ordered_hc_epilogue,
    )

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu
    or current_platform().arch_version < ArchVersion(1, 5),
    reason="requires PPU 1.5 or newer",
)


@pytest.mark.parametrize(
    "hidden,rank,width,padded_width,rows",
    [
        (2048, 256, 260, 264, 17),
        (2048, 256, 260, 264, 24),
        (2560, 320, 320, 320, 4),
        (2560, 320, 324, 328, 16),
    ],
)
def test_small_hc_launches_ordered_projection(hidden, rank, width, padded_width, rows):
    """Numerical parity must not pass by silently keeping the vendor down GEMM."""
    torch.manual_seed(3915)
    options = dict(device="cuda", dtype=torch.bfloat16)
    normalized = torch.randn(rows, 4 * hidden, **options)
    down = torch.randn(padded_width, 4 * hidden, **options) / (4 * hidden) ** 0.5
    up = torch.randn(4 * hidden, rank, **options) / rank**0.5

    def run():
        return gated_residual_mix(
            normalized,
            down,
            up,
            4,
            hidden,
            rank,
            projection_rows=width,
            projection_scale=1.0,
            weights_independent=True,
            solution="ppu",
            override=None,
        )

    # The PPU build of torch.profiler may expose CPU events only.
    kernels = set()

    def record_launch(metadata):
        kernels.add(metadata.get()["name"])

    launches = triton.knobs.runtime.launch_enter_hook
    launches.add(record_launch)
    try:
        run()
        torch.cuda.synchronize()
    finally:
        launches.remove(record_launch)

    for expected in ("_striped_bf16_mm", "_ordered_hc_epilogue"):
        assert any(expected in kernel for kernel in kernels), (expected, kernels)


@pytest.mark.parametrize(
    "rows,inject", [(7, True), (31, True), (33, True), (32, False), (64, False)]
)
def test_cooperative_hc_replay(rows, inject):
    """A single grid must consume fresh data and preserve both BF16 boundaries."""
    torch.manual_seed(5371 + rows)
    opts = dict(dtype=torch.bfloat16, device="cuda")
    x = torch.randn(rows, 8192, **opts)
    down = torch.randn(264 if inject else 256, 8192, **opts) / 90.5
    up = torch.randn(8192, 256, **opts) / 16
    width = 260 if inject else 256
    scale = 0.625
    native = load_fused_hc()

    def run():
        return gated_residual_mix(
            x,
            down,
            up,
            4,
            2048,
            256,
            projection_rows=width,
            projection_scale=scale,
            weights_independent=True,
            solution="ppu",
            override=None,
        )

    def reference():
        act, logits = _launch_projection_epilogue(
            torch.nn.functional.linear(x, down)[:, :width], 256, 4, scale
        )
        result = x.new_empty((rows, 2048))
        native.hc_mix_gates(torch.nn.functional.linear(act, up), x, result)
        return result, logits

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        reference()
        graph = torch.cuda.CUDAGraph()
        launches = triton.knobs.runtime.launch_enter_hook
        names = set()

        def record(metadata):
            names.add(metadata.get()["name"])

        launches.add(record)
        try:
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                mixed, logits = run()
        finally:
            launches.remove(record)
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
            expected, expected_logits = reference()
            torch.testing.assert_close(mixed, expected, rtol=0, atol=0)
            if inject:
                torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
            else:
                assert logits is None
        torch.cuda.current_stream().synchronize()


@pytest.mark.parametrize("seed", [2609, 2026, 41, 83, 171, 901])
@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("hidden,rank", [(2048, 256), (2560, 320)])
def test_qwen_small_hc_matches_vendor(hidden, rank, seed, inject):
    torch.manual_seed(seed)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((65, 4 * hidden), **opts)
    down = (
        torch.randn((rank + 8 if inject else rank, 4 * hidden), **opts)
        / (4 * hidden) ** 0.5
    )
    up = torch.randn((4 * hidden, rank), **opts) / rank**0.5
    width = rank + 4 if inject else rank
    native = load_fused_hc()

    def run(rows):
        return gated_residual_mix(
            x[:rows],
            down,
            up,
            4,
            hidden,
            rank,
            projection_rows=width,
            projection_scale=1.0,
            weights_independent=True,
            solution="ppu",
            override=None,
        )

    def check(rows):
        projected = torch.nn.functional.linear(x[:rows], down)
        act, expected_inject = _launch_projection_epilogue(
            projected[:, :width], rank, 4, 1.0
        )
        gates = torch.nn.functional.linear(act, up)
        expected = torch.empty((rows, hidden), **opts)
        native.hc_mix_gates(gates, x[:rows], expected)
        actual, actual_inject = run(rows)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if inject:
            torch.testing.assert_close(actual_inject, expected_inject, atol=0, rtol=0)
        else:
            assert actual_inject is None

    def warm(start_rows):
        # Simulate a single startup forward, without warming the reference.
        with kernel_warmup(enabled=True):
            run(start_rows)

    kernels = (_striped_bf16_mm, _ordered_hc_epilogue, _projection_epilogue_kernel)
    small_rows = (1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 23, 24, 25, 27, 28)
    assert_warmup_covers(
        kernels, lambda: warm(65), check, small_rows + (31, 32, 33, 48, 63, 64, 65)
    )
    assert_warmup_covers(kernels, lambda: warm(4), check, (17, 24))
    # A decode warmup can start in the ordered path instead.
    assert_warmup_covers(kernels, lambda: warm(32), check, (1, 4, 33, 64, 65))


@pytest.mark.parametrize("hidden,rank,wide_rows", [(2048, 256, 1024), (2560, 320, 512)])
def test_native_hc_up_graph_replay(hidden, rank, wide_rows):
    """Check gate rounding and partial-tile stores across up-projection schedules."""
    torch.manual_seed(42)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    up = torch.randn((4 * hidden, rank), **opts) / rank**0.5
    native = load_fused_hc()
    # Small grids, two row blocks, wide channel tiles and paired row tiles.
    row_counts = (2, 32, 33, 64, 65, 128, 129, 256, 257, 512)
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


@pytest.mark.parametrize("width,lowrank", [(260, 256), (320, 320), (324, 320)])
@pytest.mark.parametrize("rows", [2, 7, 16, 24])
def test_ordered_epilogue_matches_sequential_stripe_sum(width, lowrank, rows):
    torch.manual_seed(817)
    splits = 54 if lowrank == 320 else 43
    partial = torch.randn(splits, rows, width, device="cuda", dtype=torch.float32)
    activated = torch.empty(rows, lowrank, device="cuda", dtype=torch.bfloat16)
    inject = torch.empty(rows, 4, device="cuda", dtype=torch.bfloat16)
    total = torch.zeros_like(partial[0])
    for stripe in partial:
        total += stripe
    value = total.bfloat16().float() * 0.625
    _ordered_hc_epilogue[(rows, (width + 127) // 128)](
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
        128,
        num_warps=4,
    )
    # Compare the unchanged transcendental implementation exactly; the separate
    # PyTorch sigmoid reference allows one BF16 rounding unit.
    old_activated, old_inject = torch.empty_like(activated), torch.empty_like(inject)
    _ordered_hc_epilogue[(rows, (width + 31) // 32)](
        partial,
        old_activated,
        old_inject,
        rows,
        0.625,
        width,
        lowrank,
        4,
        width > lowrank,
        splits,
        32,
        num_warps=4,
    )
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


@pytest.mark.parametrize("rows", [1, 3, 16, 17, 32, 4097])
@pytest.mark.parametrize("rank", [64, 192, 256, 320, 384])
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


@pytest.mark.parametrize("weight_width", [2048, 8192])
def test_ppu_hc_combine_branch_reuse(weight_width):
    from tokenspeed_kernel.ops.layernorm.triton import (
        _gated_residual_combine_norm_kernel,
        gated_residual_combine_norm,
    )

    opts = dict(device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(129, 8192, **opts)
    block = torch.randn(129, 2048, **opts)
    inject = torch.randn(129, 4, **opts)
    weight = torch.randn(weight_width, **opts)

    def run(rows):
        return gated_residual_combine_norm(
            block[:rows], residual[:rows], inject[:rows], weight, 2048, 1e-6, True
        )

    def warm():
        with kernel_warmup(enabled=True):
            run(127)

    assert_warmup_covers((_gated_residual_combine_norm_kernel,), warm, run, (128, 129))
    # A single group and a pair must round identically before normalization.
    for ref, actual in zip(run(127), run(128), strict=True):
        assert torch.equal(ref.view(torch.int16), actual[:127].view(torch.int16))
