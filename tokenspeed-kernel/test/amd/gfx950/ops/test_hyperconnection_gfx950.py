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

"""GFX950 Gluon Qwen4 hyper-connection kernels."""

from contextlib import contextmanager

import pytest
import torch
from tokenspeed_kernel.numerics.torch.residual import torch_hyperconnection_mix
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.residual import (  # noqa: E402
    gated_residual_mix,
    pad_gated_residual_projection_weight,
)
from tokenspeed_kernel.profiling import ShapeCapture  # noqa: E402
from tokenspeed_kernel_amd import _scratch  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950 import hyperconnection  # noqa: E402

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320
WIDE = HC_COUNT * HIDDEN_SIZE


def _inputs(rows, projection_rows, dtype, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            dtype
        )

    return (
        randn(rows, WIDE),
        randn(projection_rows, WIDE, scale=0.01),
        randn(WIDE, LOWRANK, scale=0.01),
    )


def _mix(inputs, override, projection_scale=1.0, *, padded=True):
    normalized, projection, up = inputs
    projection_rows = projection.shape[0]
    if padded:
        # Model loading stores the projection padded to eight rows.
        projection = pad_gated_residual_projection_weight(
            projection, projection_rows=projection_rows
        )
    return gated_residual_mix(
        normalized,
        projection,
        up,
        HC_COUNT,
        HIDDEN_SIZE,
        LOWRANK,
        projection_rows=projection_rows,
        weights_independent=True,
        projection_scale=projection_scale,
        override=override,
    )


def _fp64_reference(normalized, projection, up, projection_scale):
    return torch_hyperconnection_mix(
        normalized,
        projection,
        up,
        HC_COUNT,
        HIDDEN_SIZE,
        LOWRANK,
        projection.shape[0],
        projection_scale,
        True,
    )


# Up to MAX_ROWS (192) rows run the split-K pair; larger batches run the GEMM
# down projection and the pipelined up projection, including partial tiles.
def _epilogue_cases():
    """Both sides of each split-K row bucket's bound (<= 16, <= 32, up to
    MAX_ROWS), then one partial, two whole and a multi-tile partial 128-row
    tile past it, with and without the inject rows, the projection with them
    padded or not; the projection scale, a runtime multiplier, once per weight
    layout."""
    cases = []
    # Serving stores the projection padded to eight rows (324 -> 328).
    for padded in (True, False):
        for projection_rows in (LOWRANK + HC_COUNT, LOWRANK):
            if padded and projection_rows % 8 == 0:
                # Already aligned: padding returns the same weight.
                continue
            for scale, rows_list in (
                (1.0, (1, 16, 17, 32, 33, 192, 193, 256, 1000)),
                (0.25, (33,)),
            ):
                for rows in rows_list:
                    cases.append(
                        pytest.param(
                            rows,
                            projection_rows,
                            scale,
                            padded,
                            id=f"{padded}-{scale}-{projection_rows}-{rows}",
                        )
                    )
    return cases


@pytest.mark.parametrize(
    "rows,projection_rows,projection_scale,padded", _epilogue_cases()
)
def test_mix_matches_gemm_epilogue_path(
    rows, projection_rows, projection_scale, padded
):
    inputs = _inputs(rows, projection_rows, torch.bfloat16, seed=rows)
    mixed, inject = _mix(
        inputs, "gluon_hyperconnection_mix_gfx950", projection_scale, padded=padded
    )
    ref_mixed, ref_inject = _mix(
        inputs, "triton_hyperconnection_mix", projection_scale, padded=padded
    )
    # Both round the projections to BF16 like standalone GEMMs; only the FP32
    # accumulation order differs, which moves an output by at most one BF16
    # ulp.
    torch.testing.assert_close(mixed, ref_mixed, rtol=8e-3, atol=4e-3)
    if projection_rows == LOWRANK:
        assert inject is None and ref_inject is None
    else:
        torch.testing.assert_close(inject, ref_inject, rtol=8e-3, atol=1e-3)
    exact_mixed, _ = _fp64_reference(*inputs, projection_scale)
    torch.testing.assert_close(mixed.double(), exact_mixed, rtol=3e-2, atol=3e-2)


# Qwen4-35B-A3B: hidden 2048 (8192 wide, eight 1024-deep splits), rank 256.
@pytest.mark.parametrize("rows", [1, 16, 17, 32, 33, 64, 192, 193])
def test_mix_matches_gemm_epilogue_path_at_qwen4_35b_shape(rows):
    hidden_size, lowrank = 2048, 256
    wide = HC_COUNT * hidden_size
    projection_rows = lowrank + HC_COUNT
    generator = torch.Generator(device="cuda").manual_seed(rows)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            torch.bfloat16
        )

    normalized = randn(rows, wide)
    projection = pad_gated_residual_projection_weight(
        randn(projection_rows, wide, scale=0.01), projection_rows=projection_rows
    )
    up = randn(wide, lowrank, scale=0.01)

    def mix(override):
        return gated_residual_mix(
            normalized,
            projection,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            projection_rows=projection_rows,
            weights_independent=True,
            override=override,
        )

    mixed, inject = mix("gluon_hyperconnection_mix_gfx950")
    ref_mixed, ref_inject = mix("triton_hyperconnection_mix")
    torch.testing.assert_close(mixed, ref_mixed, rtol=8e-3, atol=4e-3)
    torch.testing.assert_close(inject, ref_inject, rtol=8e-3, atol=1e-3)


def test_mix_dispatch_and_float16():
    capture = ShapeCapture.get()
    previous = capture.enabled
    capture.enabled = True
    capture.clear()
    try:
        for rows in (1, 64, 192, 193, 4096):
            _mix(_inputs(rows, LOWRANK + HC_COUNT, torch.float16, seed=5), None)
        names = [record.kernel_name for record in capture._records]
    finally:
        capture.enabled = previous
        capture.clear()
    # Decode and prefill batches select the same kernel.
    assert names == ["gluon_hyperconnection_mix_gfx950"] * 5
    for rows in (48, 300):
        inputs = _inputs(rows, LOWRANK + HC_COUNT, torch.float16, seed=6)
        mixed, _ = _mix(inputs, "gluon_hyperconnection_mix_gfx950")
        exact_mixed, _ = _fp64_reference(*inputs, 1.0)
        torch.testing.assert_close(mixed.double(), exact_mixed, rtol=8e-3, atol=8e-3)


def test_mix_graph_replay_reuses_workspace():
    inputs = _inputs(64, LOWRANK + HC_COUNT, torch.bfloat16, seed=9)
    expected = _mix(inputs, "gluon_hyperconnection_mix_gfx950")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = [_mix(inputs, "gluon_hyperconnection_mix_gfx950") for _ in range(3)]
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    for actual in outputs:
        # Split partials are summed in split order, so results are bitwise
        # reproducible.
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# The aborted capture leaves an empty graph behind.
@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_mix_workspace_is_not_first_created_under_capture(monkeypatch):
    # A capture-time allocation would zero the counters only when that graph
    # replays, while other launches of the tiling would share them.
    monkeypatch.setattr(hyperconnection, "_workspaces", {})
    inputs = _inputs(64, LOWRANK + HC_COUNT, torch.bfloat16, seed=10)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="run this row count eagerly"):
        with torch.cuda.graph(graph, stream=stream):
            _mix(inputs, "gluon_hyperconnection_mix_gfx950")
    assert hyperconnection._workspaces == {}


def test_mix_workspace_is_allocated_once_in_the_scratch_region(monkeypatch):
    entries = 0

    @contextmanager
    def region():
        nonlocal entries
        entries += 1
        yield

    monkeypatch.setattr(hyperconnection, "_workspaces", {})
    monkeypatch.setattr(_scratch, "_REGION", region)
    inputs = _inputs(64, LOWRANK + HC_COUNT, torch.bfloat16, seed=12)
    for _ in range(2):
        _mix(inputs, "gluon_hyperconnection_mix_gfx950")
    assert entries == 1


# No tail (Qwen4-35B-A3B's rank 256), the largest rejected tail, the smallest
# accepted one and a full extra step.
@pytest.mark.parametrize("tail", [0, 16, 32, 256])
def test_mix_supports_rank_tails_that_fill_an_mfma_step(tail):
    lowrank = 256 + tail
    supported = tail == 0 or tail >= 32
    assert (
        hyperconnection.supports_gluon_hyperconnection_mix_gfx950(
            16, HC_COUNT, HIDDEN_SIZE, lowrank
        )
        is supported
    )
    wide = HC_COUNT * HIDDEN_SIZE
    normalized = torch.randn(16, wide, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(lowrank, wide, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(wide, lowrank, device="cuda", dtype=torch.bfloat16)
    if not supported:
        # Smaller tails cannot form an MFMA K step: reject, never miscompute.
        with pytest.raises(ValueError, match="at least 32"):
            hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
                normalized, projection, up, HC_COUNT, HIDDEN_SIZE, lowrank, lowrank, 1.0
            )
        return
    mixed, _ = hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
        normalized,
        projection * 0.02,
        up * 0.02,
        HC_COUNT,
        HIDDEN_SIZE,
        lowrank,
        lowrank,
        1.0,
    )
    expected, _ = gated_residual_mix(
        normalized,
        projection * 0.02,
        up * 0.02,
        HC_COUNT,
        HIDDEN_SIZE,
        lowrank,
        projection_rows=lowrank,
        weights_independent=True,
        override="triton_hyperconnection_mix",
    )
    torch.testing.assert_close(mixed, expected, rtol=1e-2, atol=1e-2)


def test_mix_row_count_does_not_recompile():
    inputs = _inputs(256, LOWRANK + HC_COUNT, torch.bfloat16, seed=11)

    def run(rows):
        normalized, projection, up = inputs
        return hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
            normalized[:rows],
            projection,
            up,
            HC_COUNT,
            HIDDEN_SIZE,
            LOWRANK,
            LOWRANK + HC_COUNT,
            1.0,
        )

    # Row buckets (<= 16, <= 32, larger) select the tile shape.
    for rows in (16, 32, 64):
        run(rows)
    with assert_no_triton_compile(
        hyperconnection.gluon_hyperconnection_mix_gfx950,
        hyperconnection.gluon_hyperconnection_mix_up_gfx950,
    ):
        for rows in (1, 3, 15, 17, 31, 33, 63, 65, 150, 192):
            run(rows)


def _prefill_up_inputs(rows, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    activated = (
        torch.randn(rows, LOWRANK, device="cuda", generator=generator) * 0.5
    ).to(torch.bfloat16)
    up = (torch.randn(WIDE, LOWRANK, device="cuda", generator=generator) * 0.05).to(
        torch.bfloat16
    )
    normalized = torch.randn(rows, WIDE, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    return activated, up, normalized


def _prefill_up_reference(activated, up, normalized):
    # The GEMM-plus-epilogue path: BF16 gate logits, FP32 gated sum.
    gate = torch.nn.functional.linear(activated, up).float()
    gated = torch.sigmoid(gate) * normalized.float()
    return gated.view(-1, HC_COUNT, HIDDEN_SIZE).sum(1) / HC_COUNT


@pytest.mark.parametrize("rows", [1, 127, 128, 129, 777])
def test_prefill_up_projection_matches_gemm_epilogue(rows):
    activated, up, normalized = _prefill_up_inputs(rows, seed=rows)
    # Padded row strides check that the strides, not the widths, index rows.
    activated = torch.nn.functional.pad(activated, (0, 64))[:, :LOWRANK]
    normalized = torch.nn.functional.pad(normalized, (0, 128))[:, :WIDE]
    mixed = hyperconnection.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
        activated, up, normalized, HC_COUNT, HIDDEN_SIZE, LOWRANK
    )
    expected = _prefill_up_reference(activated, up, normalized)
    # FP32 accumulation and branch-sum order differ by at most one BF16 ulp.
    torch.testing.assert_close(mixed.float(), expected, rtol=8e-3, atol=4e-3)


def test_prefill_up_projection_row_count_does_not_recompile():
    activated, up, normalized = _prefill_up_inputs(1000, seed=12)

    def run(rows):
        hyperconnection.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
            activated[:rows], up, normalized[:rows], HC_COUNT, HIDDEN_SIZE, LOWRANK
        )

    run(193)
    with assert_no_triton_compile(
        hyperconnection.gluon_hyperconnection_mix_up_prefill_gfx950
    ):
        for rows in (1, 200, 256, 511, 1000):
            run(rows)


def test_prefill_up_projection_offsets_past_int32():
    # The last row tile starts past 2**31 normalized elements; only that tile
    # is initialized and checked.
    rows = (1 << 31) // WIDE + 200
    checked = 200
    activated = torch.empty(rows, LOWRANK, device="cuda", dtype=torch.bfloat16)
    normalized = torch.empty(rows, WIDE, device="cuda", dtype=torch.bfloat16)
    tail_activated, up, tail_normalized = _prefill_up_inputs(checked, seed=13)
    activated[-checked:] = tail_activated
    normalized[-checked:] = tail_normalized
    mixed = hyperconnection.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
        activated, up, normalized, HC_COUNT, HIDDEN_SIZE, LOWRANK
    )
    expected = _prefill_up_reference(tail_activated, up, tail_normalized)
    torch.testing.assert_close(mixed[-checked:].float(), expected, rtol=8e-3, atol=4e-3)
