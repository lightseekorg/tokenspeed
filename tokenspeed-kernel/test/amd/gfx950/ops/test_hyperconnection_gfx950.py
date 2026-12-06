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

from unittest import mock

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
from tokenspeed_kernel_amd.ops.gfx950 import hyperconnection  # noqa: E402

MAX_ROWS = hyperconnection.MAX_ROWS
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


# Up to MAX_ROWS (512) rows run the split-K pair; larger batches run the GEMM
# down projection and the pipelined up projection, including partial tiles.
def _epilogue_cases():
    """Both sides of the decode up bound (16) and of the down/up row buckets,
    MAX_ROWS itself, then one partial, two whole and a multi-tile partial
    128-row tile past it, with and without the inject rows, padded or not; the
    projection scale, a runtime multiplier, once per weight layout."""
    cases = []
    # Serving stores the projection padded to eight rows (324 -> 328).
    for padded in (True, False):
        for projection_rows in (LOWRANK + HC_COUNT, LOWRANK):
            for scale, rows_list in (
                (
                    1.0,
                    (
                        1,
                        16,
                        17,
                        24,
                        25,
                        48,
                        49,
                        64,
                        65,
                        192,
                        193,
                        320,
                        321,
                        512,
                        513,
                        1000,
                    ),
                ),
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
@pytest.mark.parametrize("rows", [1, 16, 17, 32, 33, 64, 192, 193, 321, 512])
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
        for rows in (1, 64, 512, 513, 4096):
            _mix(_inputs(rows, LOWRANK + HC_COUNT, torch.float16, seed=5), None)
        names = [record.kernel_name for record in capture._records]
    finally:
        capture.enabled = previous
        capture.clear()
    # Decode and prefill batches select the same kernel.
    assert names == ["gluon_hyperconnection_mix_gfx950"] * 5
    for rows in (48, 300, 500):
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
    inputs = _inputs(MAX_ROWS, LOWRANK + HC_COUNT, torch.bfloat16, seed=11)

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

    # One representative per down bucket (<= 24, 48, 128, 192, 320, larger) and
    # up bucket (decode up <= 16, then <= 64, 192, MAX_ROWS) selects each tile
    # shape; everything else is a runtime row count.
    for rows in (16, 24, 48, 128, 192, 320, MAX_ROWS):
        run(rows)
    with assert_no_triton_compile(
        hyperconnection.gluon_hyperconnection_mix_down_gfx950,
        hyperconnection.gluon_hyperconnection_mix_up_gfx950,
        hyperconnection.gluon_hyperconnection_mix_up_prefill_gfx950,
    ):
        for rows in (1, 3, 15, 17, 31, 33, 63, 65, 150, 191, 257, 333, 511):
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

    # One row count per tile bucket (up to 64, 192 and 512 rows, and above).
    for rows in (64, 192, 512, 1000):
        run(rows)
    with assert_no_triton_compile(
        hyperconnection.gluon_hyperconnection_mix_up_prefill_gfx950
    ):
        for rows in (1, 17, 65, 200, 256, 511, 513, 777):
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


def _down_reference(normalized, projection, projection_scale, dtype):
    """FP64 projection rounded to ``dtype`` like a standalone GEMM, then
    scale, SiLU (activation) and the raw scaled inject logits."""
    value = (normalized.double() @ projection.double().T).to(dtype).float()
    value = value * projection_scale
    return torch.nn.functional.silu(value), value


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize(
    "rows",
    [1, 2, 7, 16, 17, 24, 25, 48, 49, 100, 128, 129, 192, 193, 320, 321, 500, 512],
)
def test_down_pipelined_matches_fp64_reference(rows, padded, dtype):
    projection_rows = LOWRANK + HC_COUNT
    normalized, projection, _ = _inputs(rows, projection_rows, dtype, seed=rows + 100)
    weight = (
        pad_gated_residual_projection_weight(
            projection, projection_rows=projection_rows
        )
        if padded
        else projection
    )
    scale = 0.25
    activated, inject = hyperconnection.launch_gluon_hyperconnection_mix_down_gfx950(
        normalized, weight, HC_COUNT, HIDDEN_SIZE, LOWRANK, projection_rows, scale
    )
    assert activated.shape == (rows, LOWRANK) and inject.shape == (rows, HC_COUNT)
    assert activated.dtype == dtype and inject.dtype == dtype
    silu, value = _down_reference(normalized, projection, scale, dtype)
    eps = torch.finfo(dtype).eps
    # FP32 accumulation order and the hardware reciprocal move an output by at
    # most one ulp of the input dtype.
    torch.testing.assert_close(
        activated.float(), silu[:, :LOWRANK], rtol=2 * eps, atol=eps * 1e-2
    )
    torch.testing.assert_close(
        inject.float(), value[:, LOWRANK:], rtol=2 * eps, atol=eps * 1e-2
    )
    mismatch = (activated.float() != silu[:, :LOWRANK].to(dtype).float()).float()
    assert mismatch.mean().item() < 2e-2


def test_down_pipelined_without_inject_rows():
    normalized, projection, _ = _inputs(33, LOWRANK, torch.bfloat16, seed=21)
    activated, inject = hyperconnection.launch_gluon_hyperconnection_mix_down_gfx950(
        normalized, projection, HC_COUNT, HIDDEN_SIZE, LOWRANK, LOWRANK, 1.0
    )
    assert inject is None
    silu, _ = _down_reference(normalized, projection, 1.0, torch.bfloat16)
    eps = torch.finfo(torch.bfloat16).eps
    torch.testing.assert_close(activated.float(), silu, rtol=eps, atol=eps * 1e-2)


def test_down_pipelined_is_deterministic_and_resets_counters():
    normalized, projection, _ = _inputs(100, LOWRANK + HC_COUNT, torch.bfloat16, 22)
    outputs = [
        hyperconnection.launch_gluon_hyperconnection_mix_down_gfx950(
            normalized, projection, HC_COUNT, HIDDEN_SIZE, LOWRANK, LOWRANK + 4, 1.0
        )
        for _ in range(4)
    ]
    torch.cuda.synchronize()
    for activated, inject in outputs[1:]:
        torch.testing.assert_close(activated, outputs[0][0], rtol=0, atol=0)
        torch.testing.assert_close(inject, outputs[0][1], rtol=0, atol=0)
    # The last split of every tile resets its counter.
    for _, counters in hyperconnection._workspaces.values():
        assert not counters.any()


@pytest.mark.parametrize("rows", [0, MAX_ROWS + 1])
def test_down_pipelined_rejects_unsupported_row_counts(rows):
    normalized, projection, _ = _inputs(
        max(rows, 1), LOWRANK + HC_COUNT, torch.bfloat16, seed=23
    )
    with pytest.raises(ValueError, match="rows"):
        hyperconnection.launch_gluon_hyperconnection_mix_down_gfx950(
            normalized[:rows],
            projection,
            HC_COUNT,
            HIDDEN_SIZE,
            LOWRANK,
            LOWRANK + HC_COUNT,
            1.0,
        )


@pytest.mark.parametrize(
    ("rows", "up_kernel"),
    [
        (1, "gluon_hyperconnection_mix_up_gfx950"),
        (16, "gluon_hyperconnection_mix_up_gfx950"),
        (17, "gluon_hyperconnection_mix_up_prefill_gfx950"),
        (MAX_ROWS, "gluon_hyperconnection_mix_up_prefill_gfx950"),
    ],
)
def test_mix_launches_the_pipelined_down_kernel(rows, up_kernel):
    inputs = _inputs(rows, LOWRANK + HC_COUNT, torch.bfloat16, seed=24)
    kernels = {
        name: getattr(hyperconnection, name)
        for name in ("gluon_hyperconnection_mix_down_gfx950", up_kernel)
    }
    wrapped = {
        name: mock.patch.object(kernel, "run", wraps=kernel.run)
        for name, kernel in kernels.items()
    }
    with wrapped[up_kernel] as up, wrapped[
        "gluon_hyperconnection_mix_down_gfx950"
    ] as down:
        _mix(inputs, "gluon_hyperconnection_mix_gfx950")
    assert (down.call_count, up.call_count) == (1, 1)


def test_mix_row_count_above_max_rows_uses_the_gemm_path():
    inputs = _inputs(MAX_ROWS + 1, LOWRANK + HC_COUNT, torch.bfloat16, seed=25)
    kernel = hyperconnection.gluon_hyperconnection_mix_down_gfx950
    with mock.patch.object(kernel, "run", wraps=kernel.run) as down:
        _mix(inputs, "gluon_hyperconnection_mix_gfx950")
    assert down.call_count == 0


def test_mix_rejects_ranks_the_pipelined_up_kernel_cannot_tile():
    # 288 is a valid decode up rank (256 + 32) but is not a multiple of the
    # 64-deep slices used from 17 rows on.
    lowrank = 288
    assert hyperconnection.supports_gluon_hyperconnection_mix_gfx950(
        16, HC_COUNT, HIDDEN_SIZE, lowrank
    )
    assert not hyperconnection.supports_gluon_hyperconnection_mix_gfx950(
        17, HC_COUNT, HIDDEN_SIZE, lowrank
    )
