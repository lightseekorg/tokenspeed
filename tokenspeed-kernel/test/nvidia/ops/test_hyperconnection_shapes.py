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

"""Supported model dimensions and fallback behavior share the public HC entry."""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.numerics.torch.residual import torch_hyperconnection_mix
from tokenspeed_kernel.ops.residual import (
    cute_fused,
    gated_residual_mix,
    pad_gated_residual_projection_weight,
    select_gated_residual_mix_kernel,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled
from utils import assert_no_cute_compile


@pytest.fixture(autouse=True)
def fused_device():
    if not torch.cuda.is_available() or not cute_fused.supports_fused_hc(
        torch.device("cuda")
    ):
        pytest.skip("requires supported Blackwell and CuTe DSL")
    previous = pdl_enabled()
    yield
    torch.cuda.synchronize()
    pdl_enabled(previous)


def _inputs(g, h, r, rows, dtype, inject):
    generator = torch.Generator(device="cuda").manual_seed(1729 + g + h + r)
    x = torch.randn(rows, g * h, device="cuda", dtype=dtype, generator=generator)
    projection = torch.randn(
        r + (g if inject else 0), g * h, device="cuda", dtype=dtype, generator=generator
    ) / math.sqrt(g * h)
    up = torch.randn(
        g * h, r, device="cuda", dtype=dtype, generator=generator
    ) / math.sqrt(r)
    projection = pad_gated_residual_projection_weight(
        projection, projection_rows=r + (g if inject else 0)
    )
    return x, projection, up


def _run(values, g, h, r, inject):
    return gated_residual_mix(
        *values,
        g,
        h,
        r,
        projection_rows=r + (g if inject else 0),
        projection_scale=1.0 / g,
        weights_independent=True,
        override="cute_fused_hyperconnection_mix",
        solution=None,
    )


def _check(actual, values, g, h, r, inject):
    expected = torch_hyperconnection_mix(
        *values, g, h, r, r + (g if inject else 0), 1.0 / g, True
    )
    for value, reference in zip(actual, expected):
        if reference is None:
            assert value is None
        else:
            atol, rtol = (
                (0.004, 0.01) if value.dtype == torch.bfloat16 else (0.001, 0.002)
            )
            torch.testing.assert_close(value.double(), reference, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "g,h,r,rows,inject,dtype,enable_pdl",
    [
        (4, 8192, 1024, 16, True, torch.bfloat16, True),
        (4, 8192, 1024, 64, True, torch.bfloat16, True),
        (4, 2560, 320, 17, True, torch.bfloat16, False),
        (4, 2560, 320, 97, False, torch.float16, True),
        (4, 2560, 320, 193, True, torch.bfloat16, True),
    ],
)
@torch.inference_mode()
def test_model_dimensions_and_changed_input_graph(
    g, h, r, rows, inject, dtype, enable_pdl
):
    pdl_enabled(enable_pdl)
    values = _inputs(g, h, r, rows, dtype, inject)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = _run(values, g, h, r, inject)
    stream.synchronize()
    _check(eager, values, g, h, r, inject)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = _run(values, g, h, r, inject)
    for factor in (0.75, -0.5, 1.25):
        values[0].mul_(factor)
        values[2].mul_(0.875)
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        _check(actual, values, g, h, r, inject)


def _on_architecture(monkeypatch: pytest.MonkeyPatch, version: ArchVersion) -> None:
    real = current_platform()

    class _Platform:
        # The real platform reporting another architecture.
        arch_version = version

        def __getattr__(self, name: str) -> object:
            return getattr(real, name)

    monkeypatch.setattr(cute_fused, "current_platform", lambda: _Platform())


@pytest.mark.parametrize(
    "projection_rows,capacity,rows,tactic",
    [
        # 22 eight-CTA clusters: the 212-SM part.
        (324, 22, 16, (16, 64, 16, 5)),
        (324, 22, 17, (16, 64, 32, 5)),
        (324, 22, 32, (16, 64, 32, 5)),
        (324, 22, 33, (16, 64, 64, 5)),
        (324, 22, 64, (16, 64, 64, 5)),
        (324, 22, 65, (8, 64, 64, 5)),
        (324, 22, 192, (8, 64, 64, 5)),
        (324, 22, 193, (4, 64, 64, 5)),
        (324, 22, 256, (4, 64, 64, 5)),
        (324, 22, 385, (4, 64, 64, 5)),
        (320, 22, 193, (8, 64, 64, 5)),
        (320, 22, 256, (8, 64, 64, 5)),
        (320, 22, 257, (4, 64, 64, 5)),
        # 11 clusters (a smaller context): S8 covers 64 rows at 324, 128 at 320.
        (324, 11, 65, (4, 64, 16, 5)),
        (324, 11, 97, (4, 64, 32, 5)),
        (324, 11, 193, (4, 64, 64, 5)),
        (320, 11, 128, (8, 64, 64, 5)),
        (320, 11, 129, (4, 64, 32, 5)),
    ],
)
def test_sm107_qwen_tiles_follow_one_round_capacity(
    monkeypatch, projection_rows, capacity, rows, tactic
):
    # The batched FP64 tests cover these row counts.
    _on_architecture(monkeypatch, ArchVersion(10, 7))
    # Without single-CTA residency the streaming tactic never fits one round.
    monkeypatch.setattr(
        cute_fused,
        "_cluster_capacity_hint",
        lambda index, stream, split_k: {1: 0, 8: capacity}[split_k],
    )
    split_k, m, n, _, _, stages, _ = cute_fused._model_tactic(
        rows, 4, 2560, 320, projection_rows
    )[:7]
    assert (split_k, m, n, stages) == tactic


@pytest.mark.parametrize(
    "hidden_size,lowrank,projection_rows,ctas,rows,tactic",
    [
        # 212 single CTAs: one streaming token tile takes 48 (324) or 40 (320).
        (2560, 320, 324, 212, 16, (16, 64, 16, 1)),
        (2560, 320, 324, 212, 32, (16, 64, 32, 1)),
        (2560, 320, 324, 212, 64, (16, 64, 64, 1)),
        (2560, 320, 324, 212, 65, (1, 64, 64, 16)),
        (2560, 320, 324, 212, 128, (1, 64, 64, 16)),
        (2560, 320, 324, 212, 192, (1, 64, 64, 16)),
        (2560, 320, 324, 212, 256, (1, 64, 64, 16)),
        (2560, 320, 324, 212, 257, (1, 64, 96, 16)),
        (2560, 320, 324, 212, 288, (1, 64, 96, 16)),
        (2560, 320, 324, 212, 289, (1, 64, 96, 16)),
        (2560, 320, 324, 212, 320, (1, 64, 96, 16)),
        (2560, 320, 324, 212, 321, (4, 64, 64, 1)),
        (2560, 320, 324, 212, 384, (4, 64, 64, 1)),
        # Three N96 tiles cover 288 rows, but the tuned range needs four workers.
        (2560, 320, 324, 191, 288, (4, 64, 64, 1)),
        (2560, 320, 324, 192, 288, (1, 64, 96, 16)),
        (2560, 320, 324, 192, 320, (1, 64, 96, 16)),
        (2560, 320, 324, 239, 320, (1, 64, 96, 16)),
        (2560, 320, 324, 240, 320, (1, 64, 64, 16)),
        (2560, 320, 320, 192, 288, (4, 64, 64, 1)),
        (2560, 320, 320, 212, 64, (16, 64, 64, 1)),
        (2560, 320, 320, 212, 65, (1, 64, 64, 16)),
        (2560, 320, 320, 212, 320, (1, 64, 64, 16)),
        (2560, 320, 320, 212, 321, (4, 64, 64, 1)),
        # H2048 keeps N16 through 96 rows. Injection costs one more projection tile.
        (2048, 256, 260, 212, 33, (16, 64, 64, 1)),
        (2048, 256, 260, 212, 65, (4, 64, 16, 1)),
        (2048, 256, 260, 212, 96, (4, 64, 16, 1)),
        (2048, 256, 260, 212, 97, (1, 64, 64, 16)),
        (2048, 256, 260, 212, 320, (1, 64, 64, 16)),
        (2048, 256, 260, 212, 321, (4, 64, 64, 1)),
        (2048, 256, 256, 212, 384, (1, 64, 64, 16)),
        (2048, 256, 256, 212, 385, (4, 64, 64, 1)),
        # Below the N96 range, switch to split-K when N64 needs a second round.
        (2560, 320, 324, 191, 192, (1, 64, 64, 16)),
        (2560, 320, 324, 191, 193, (4, 64, 64, 1)),
        (2560, 320, 324, 192, 193, (1, 64, 64, 16)),
        (2560, 320, 324, 95, 65, (8, 64, 64, 1)),
        (2560, 320, 324, 96, 65, (1, 64, 64, 16)),
        (2560, 320, 324, 96, 128, (1, 64, 64, 16)),
        (2560, 320, 324, 96, 129, (8, 64, 64, 1)),
        (2560, 320, 320, 79, 65, (8, 64, 64, 1)),
        (2560, 320, 320, 80, 128, (1, 64, 64, 16)),
    ],
)
def test_sm107_streaming_tile_boundaries(
    monkeypatch, hidden_size, lowrank, projection_rows, ctas, rows, tactic
):
    _on_architecture(monkeypatch, ArchVersion(10, 7))
    monkeypatch.setattr(
        cute_fused,
        "_cluster_capacity_hint",
        lambda index, stream, split_k: {1: ctas, 8: 22}[split_k],
    )
    chosen = cute_fused._model_tactic(rows, 4, hidden_size, lowrank, projection_rows)
    assert (*chosen[:3], chosen[9]) == tactic


@pytest.mark.parametrize("version", [ArchVersion(10, 0), ArchVersion(10, 3)])
def test_sm100_and_sm103_never_stream_qwen_dimensions(monkeypatch, version):
    _on_architecture(monkeypatch, version)
    monkeypatch.setattr(
        cute_fused,
        "_cluster_capacity_hint",
        lambda index, stream, split_k: {1: 212, 8: 22}[split_k],
    )
    for projection_rows in (320, 324):
        for rows in range(1, 1025):
            chosen = cute_fused._model_tactic(rows, 4, 2560, 320, projection_rows)
            assert chosen[0] > 1 and chosen[9] == 1


@pytest.mark.parametrize(
    "rows,m,n",
    [(65, 128, 96), (128, 64, 128), (193, 128, 256), (256, 128, 256)],
)
def test_sm107_wide_dimensions_keep_their_tactic(monkeypatch, rows, m, n):
    _on_architecture(monkeypatch, ArchVersion(10, 7))
    tactic = cute_fused._model_tactic(rows, 4, 8192, 1024, 1028)
    assert tactic[1:3] == (m, n)


@pytest.mark.parametrize("version", [ArchVersion(10, 0), ArchVersion(10, 3)])
def test_sm100_and_sm103_ignore_the_sm107_tiles(monkeypatch, version):
    _on_architecture(monkeypatch, version)
    cases = [(4, 2560, 320, 320), (4, 2560, 320, 324), (4, 8192, 1024, 1028)]
    chosen = {
        case: [cute_fused._model_tactic(rows, *case) for rows in range(1, 1025)]
        for case in cases
    }
    monkeypatch.setattr(cute_fused, "_SM107_HC_ROW_TILES", ())
    for case in cases:
        assert chosen[case] == [
            cute_fused._model_tactic(rows, *case) for rows in range(1, 1025)
        ]


@pytest.mark.parametrize("version", [ArchVersion(10, 0), ArchVersion(10, 3)])
@pytest.mark.parametrize("rows", [17, 33, 64])
def test_sm100_and_sm103_keep_split_k_8_at_17_to_64_rows(monkeypatch, version, rows):
    _on_architecture(monkeypatch, version)
    tactic = cute_fused._model_tactic(rows, 4, 2560, 320, 324)
    assert (tactic[0], tactic[1], tactic[2], tactic[5]) == (8, 64, 32, 5)


@torch.inference_mode()
def test_interleaved_supported_model_dimensions():
    cases = [(4, 2560, 320), (4, 8192, 1024)]
    values = [_inputs(g, h, r, 16, torch.bfloat16, False) for g, h, r in cases]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for tensors, (g, h, r) in zip(values, cases, strict=True):
            _run(tensors, g, h, r, False)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = [
            _run(tensors, g, h, r, False)
            for tensors, (g, h, r) in zip(values, cases, strict=True)
        ]
    for _ in range(4):
        for tensors in values:
            tensors[0].mul_(0.75)
        graph.replay()
        torch.cuda.synchronize()
        for result, tensors, (g, h, r) in zip(actual, values, cases, strict=True):
            _check(result, tensors, g, h, r, False)


@pytest.mark.parametrize(
    "g,h,r,rows,capture_rows,inject,dtype",
    [
        (4, 2048, 256, 1, 3, True, torch.bfloat16),
        (4, 2048, 256, 33, 35, True, torch.bfloat16),
        (4, 2048, 256, 129, 131, False, torch.bfloat16),
        (4, 2048, 8, 1, 3, True, torch.bfloat16),
        (4, 768, 72, 9, 11, False, torch.float16),
        (4, 1024, 512, 17, 19, True, torch.bfloat16),
        (9, 64, 64, 1, 3, True, torch.bfloat16),
        (2, 64, 2056, 1, 3, True, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_aligned_dimensions_dispatch_fused_and_reuse_tail_plan(
    g, h, r, rows, capture_rows, inject, dtype
):
    pdl_enabled(True)
    x, down, up = _inputs(g, h, r, capture_rows, dtype, inject)
    projection_rows = r + (g if inject else 0)
    selected, _ = select_gated_residual_mix_kernel(
        x,
        down,
        up,
        g,
        h,
        r,
        weights_independent=True,
        override=None,
        solution=None,
    )
    assert selected.name == "cute_fused_hyperconnection_mix"

    def mix(normalized):
        return gated_residual_mix(
            normalized,
            down,
            up,
            g,
            h,
            r,
            projection_rows=projection_rows,
            projection_scale=1.0 / g,
            weights_independent=True,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = mix(x[:rows])
    stream.synchronize()
    _check(actual, (x[:rows], down, up), g, h, r, inject)

    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph, stream=stream):
        actual = mix(x)
    x.mul_(-0.5)
    graph.replay()
    torch.cuda.synchronize()
    _check(actual, (x, down, up), g, h, r, inject)


def test_fused_layout_byte_limit():
    # Each BF16 projection row occupies 128 KiB at this width.
    assert cute_fused.supports_fused_hc_shape(4, 16384, 16376)
    assert not cute_fused.supports_fused_hc_shape(4, 16384, 16384)


@pytest.mark.parametrize("g,h,r", [(3, 128, 9), (2, 96, 16)])
@torch.inference_mode()
def test_unsupported_dimensions_fall_back_and_preserve_exact_override(g, h, r):
    values = _inputs(g, h, r, 7, torch.bfloat16, True)
    actual = gated_residual_mix(
        *values,
        g,
        h,
        r,
        projection_rows=r + g,
        projection_scale=1.0 / g,
        weights_independent=True,
        override=None,
        solution=None,
    )
    _check(actual, values, g, h, r, True)
    with pytest.raises(ValueError, match="H divisible by 64 and R by 8"):
        _run(values, g, h, r, True)
