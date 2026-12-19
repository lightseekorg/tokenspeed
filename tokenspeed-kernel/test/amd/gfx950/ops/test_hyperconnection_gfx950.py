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

import contextlib

import pytest
import torch
from tokenspeed_kernel.numerics.torch.residual import torch_hyperconnection_mix
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.residual import (  # noqa: E402
    gated_residual_mix,
    pad_gated_residual_projection_weight,
    prepare_gated_residual_up_weight,
)
from tokenspeed_kernel.profiling import ShapeCapture  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950 import hyperconnection  # noqa: E402

HC_COUNT = 4
# (hidden_size, lowrank) of Qwen4-style models. The first covers the rank with
# a 256 + 64 head and tail and splits K into ten slices of 1024. The second has
# a single 256 rank head. Its K splits into sixteen slices of 512 up to 128
# rows and into eight slices of 1024 above.
H2560_R320 = (2560, 320)
H2048_R256 = (2048, 256)
SHAPES = [
    pytest.param(H2560_R320, id="h2560-r320"),
    pytest.param(H2048_R256, id="h2048-r256"),
]
# The registration enumerates hidden sizes and ranks independently, so their
# cross products are selected too.
REGISTERED_SHAPES = [
    *SHAPES,
    pytest.param((2048, 320), id="h2048-r320"),
    pytest.param((2560, 256), id="h2560-r256"),
]


def _inputs(shape, rows, projection_rows, dtype, seed):
    hidden_size, lowrank = shape
    wide = HC_COUNT * hidden_size
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*dims, scale=1.0):
        return (torch.randn(*dims, device="cuda", generator=generator) * scale).to(
            dtype
        )

    return (
        randn(rows, wide),
        randn(projection_rows, wide, scale=0.01),
        randn(wide, lowrank, scale=0.01),
    )


def _largest_split_k_rows(shape):
    """Largest row count the split-K pair serves at this shape."""
    hidden_size, lowrank = shape
    return max(
        rows
        for rows in range(1, hyperconnection.MAX_SPLIT_K_ROWS + 1)
        if hyperconnection.supports_gluon_hyperconnection_mix_gfx950(
            rows, HC_COUNT, hidden_size, lowrank
        )
    )


def _mix(inputs, override, projection_scale=1.0, *, padded=True):
    normalized, projection, up = inputs
    lowrank = up.shape[1]
    hidden_size = up.shape[0] // HC_COUNT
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
        hidden_size,
        lowrank,
        projection_rows=projection_rows,
        weights_independent=True,
        projection_scale=projection_scale,
        override=override,
        # Model loading prepares the up weight layout the decode pair reads.
        packed_up_weight=prepare_gated_residual_up_weight(
            up, HC_COUNT, hidden_size, lowrank
        ),
    )


def _fp64_reference(normalized, projection, up, projection_scale):
    return torch_hyperconnection_mix(
        normalized,
        projection,
        up,
        HC_COUNT,
        up.shape[0] // HC_COUNT,
        up.shape[1],
        projection.shape[0],
        projection_scale,
        True,
    )


# Rows that supports_gluon_hyperconnection_mix_gfx950 accepts run the split-K
# pair. All other rows run the GEMM down projection and the pipelined up
# projection, including partial tiles.
def _epilogue_cases():
    """Both sides of every down and up tiling's row bound (<= 16, 32, 48, 64,
    96, 128, 192, up to MAX_SPLIT_K_ROWS), then one partial, two whole and a
    multi-tile partial 128-row tile past it, with and without the inject rows,
    the projection with them padded or not; the projection scale, a runtime
    multiplier, once per weight layout."""
    cases = []
    # Serving stores the projection padded to eight rows (324 -> 328).
    for padded in (True, False):
        for inject in (True, False):
            if padded and not inject:
                # Every rank in SHAPES is a multiple of eight, so the
                # projection is already aligned: padding returns the same
                # weight.
                continue
            for scale, rows_list in (
                (
                    1.0,
                    (1, 16, 17, 32, 33, 48, 49, 64, 65, 96, 97, 128, 129)
                    + (192, 193, 256, 257, 1000),
                ),
                (0.25, (33,)),
            ):
                for rows in rows_list:
                    # With the inject rows, the unpadded weight only differs
                    # in the epilogue's row stride. Without them, this is the
                    # only pass, so it keeps every row count.
                    if not padded and inject and rows not in (1, 33, 129, 257):
                        continue
                    cases.append(
                        pytest.param(
                            rows,
                            inject,
                            scale,
                            padded,
                            id=f"{padded}-{scale}-{inject}-{rows}",
                        )
                    )
    return cases


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rows,inject,projection_scale,padded", _epilogue_cases())
def test_mix_matches_gemm_epilogue_path(shape, rows, inject, projection_scale, padded):
    lowrank = shape[1]
    projection_rows = lowrank + (HC_COUNT if inject else 0)
    inputs = _inputs(shape, rows, projection_rows, torch.bfloat16, seed=rows)
    mixed, inject_logits = _mix(
        inputs, "gluon_hyperconnection_mix_gfx950", projection_scale, padded=padded
    )
    ref_mixed, ref_inject = _mix(
        inputs, "triton_hyperconnection_mix", projection_scale, padded=padded
    )
    # Both round the projections to BF16 like standalone GEMMs; only the FP32
    # accumulation order differs, which moves an output by at most one BF16
    # ulp.
    torch.testing.assert_close(mixed, ref_mixed, rtol=8e-3, atol=4e-3)
    if not inject:
        assert inject_logits is None and ref_inject is None
    else:
        torch.testing.assert_close(inject_logits, ref_inject, rtol=8e-3, atol=1e-3)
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
            packed_up_weight=prepare_gated_residual_up_weight(
                up, HC_COUNT, hidden_size, lowrank
            ),
        )

    mixed, inject = mix("gluon_hyperconnection_mix_gfx950")
    ref_mixed, ref_inject = mix("triton_hyperconnection_mix")
    torch.testing.assert_close(mixed, ref_mixed, rtol=8e-3, atol=4e-3)
    torch.testing.assert_close(inject, ref_inject, rtol=8e-3, atol=1e-3)


@pytest.mark.parametrize("shape", REGISTERED_SHAPES)
def test_mix_dispatch_and_float16(shape):
    projection_rows = shape[1] + HC_COUNT
    capture = ShapeCapture.get()
    previous = capture.enabled
    capture.enabled = True
    capture.clear()
    try:
        for rows in (1, 64, 192, 193, 256, 257, 4096):
            _mix(_inputs(shape, rows, projection_rows, torch.float16, seed=5), None)
        # The prefill projection records its own GEMM selection as well.
        names = [
            record.kernel_name
            for record in capture._records
            if record.mode == "hyperconnection_mix"
        ]
    finally:
        capture.enabled = previous
        capture.clear()
    # Decode and prefill batches select the same kernel.
    assert names == ["gluon_hyperconnection_mix_gfx950"] * 7
    for rows in (48, 224, 300):
        inputs = _inputs(shape, rows, projection_rows, torch.float16, seed=6)
        mixed, _ = _mix(inputs, "gluon_hyperconnection_mix_gfx950")
        exact_mixed, _ = _fp64_reference(*inputs, 1.0)
        torch.testing.assert_close(mixed.double(), exact_mixed, rtol=8e-3, atol=8e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_mix_graph_replay_reuses_workspace(shape):
    inputs = _inputs(shape, 64, shape[1] + HC_COUNT, torch.bfloat16, seed=9)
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
    inputs = _inputs(H2560_R320, 64, H2560_R320[1] + HC_COUNT, torch.bfloat16, seed=10)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="run this row count eagerly"):
        with torch.cuda.graph(graph, stream=stream):
            _mix(inputs, "gluon_hyperconnection_mix_gfx950")
    assert hyperconnection._workspaces == {}


@pytest.mark.parametrize("shape", SHAPES)
def test_mix_workspace_from_small_batch_serves_largest_bucket(monkeypatch, shape):
    # The first launch of a tiling sizes its workspace for the bucket's largest
    # row count, so a later full-size batch does not run past it.
    monkeypatch.setattr(hyperconnection, "_workspaces", {})
    lowrank = shape[1]
    largest = _largest_split_k_rows(shape)
    inputs = _inputs(shape, largest, lowrank + HC_COUNT, torch.bfloat16, seed=14)
    for rows in (65, largest):
        batch = (inputs[0][:rows], inputs[1], inputs[2])
        mixed, inject = _mix(batch, "gluon_hyperconnection_mix_gfx950")
        ref_mixed, ref_inject = _mix(batch, "triton_hyperconnection_mix")
        torch.testing.assert_close(mixed, ref_mixed, rtol=8e-3, atol=4e-3)
        torch.testing.assert_close(inject, ref_inject, rtol=8e-3, atol=1e-3)


# The rank is a power-of-two head (at most 256) plus an optional power-of-two
# tail; each must fill at least one 32-deep MFMA K step. Cases: no tail
# (Qwen4-35B-A3B's 256), tails of 16 (largest rejected), 32 (smallest
# accepted) and a full extra 256 step; a single head below 256 with and
# without a tail; a rank below one K step.
@pytest.mark.parametrize(
    "lowrank,supported",
    [
        (256, True),
        (272, False),
        (288, True),
        (512, True),
        (128, True),
        (160, True),
        (16, False),
    ],
)
def test_mix_supports_ranks_that_fill_mfma_steps(lowrank, supported):
    hidden_size = H2048_R256[0]
    assert (
        hyperconnection.supports_gluon_hyperconnection_mix_gfx950(
            16, HC_COUNT, hidden_size, lowrank
        )
        is supported
    )
    wide = HC_COUNT * hidden_size
    normalized = torch.randn(16, wide, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(lowrank, wide, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(wide, lowrank, device="cuda", dtype=torch.bfloat16)
    if not supported:
        # Smaller slices cannot form an MFMA K step: reject, never miscompute.
        with pytest.raises(ValueError, match="at least 32"):
            hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
                normalized,
                projection,
                up,
                HC_COUNT,
                hidden_size,
                lowrank,
                lowrank,
                1.0,
            )
        return
    up = up * 0.02

    def launch(packed_up_weight):
        return hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
            normalized,
            projection * 0.02,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            lowrank,
            1.0,
            packed_up_weight=packed_up_weight,
        )[0]

    mixed = launch(None)
    # The packed layout gives each MFMA step the same operands.
    packed = hyperconnection.pack_gluon_hyperconnection_up_weight_gfx950(
        up, HC_COUNT, hidden_size, lowrank
    )
    assert torch.equal(launch(packed), mixed)
    expected, _ = gated_residual_mix(
        normalized,
        projection * 0.02,
        up,
        HC_COUNT,
        hidden_size,
        lowrank,
        projection_rows=lowrank,
        weights_independent=True,
        override="triton_hyperconnection_mix",
    )
    torch.testing.assert_close(mixed, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("shape", SHAPES)
def test_packed_up_weight_holds_each_mfma_operand_contiguously(shape):
    hidden_size, lowrank = shape
    wide = HC_COUNT * hidden_size
    # Exact in BF16: the weight row in the high bits, the rank step slice below.
    rows = torch.arange(wide, device="cuda").view(wide, 1)
    rank = torch.arange(lowrank, device="cuda").view(1, lowrank)
    up = ((rows % 128) * 64 + rank // 8).to(torch.bfloat16)
    packed = hyperconnection.pack_gluon_hyperconnection_up_weight_gfx950(
        up, HC_COUNT, hidden_size, lowrank
    )
    assert packed.shape == up.shape and packed.dtype == up.dtype
    assert packed.is_contiguous() and packed.data_ptr() != up.data_ptr()
    # One operand: 16 weight rows by one 32-deep rank step, as 64 lanes of 8
    # elements, lane = row + 16 * (rank slice of the step).
    operands = packed.view(wide // 16, lowrank // 32, 4, 16, 8)
    for block, step in ((0, 0), (3, 1), (wide // 16 - 1, lowrank // 32 - 1)):
        expected = up[block * 16 : block * 16 + 16, step * 32 : step * 32 + 32]
        assert torch.equal(
            operands[block, step], expected.reshape(16, 4, 8).transpose(0, 1)
        )


def test_packed_up_weight_only_for_shapes_the_decode_pair_serves():
    up = torch.zeros(2 * 2048, 256, device="cuda", dtype=torch.bfloat16)
    # Two branches and FP32 weights never reach the split-K pair.
    assert (
        hyperconnection.pack_gluon_hyperconnection_up_weight_gfx950(up, 2, 2048, 256)
        is None
    )
    wide = HC_COUNT * 2048
    assert (
        hyperconnection.pack_gluon_hyperconnection_up_weight_gfx950(
            torch.zeros(wide, 256, device="cuda"), HC_COUNT, 2048, 256
        )
        is None
    )
    with pytest.raises(ValueError, match="must have shape"):
        hyperconnection.pack_gluon_hyperconnection_up_weight_gfx950(
            up, HC_COUNT, 2048, 256
        )


@pytest.mark.parametrize("shape", SHAPES)
def test_mix_without_the_prepared_up_weight_reads_the_canonical_one(shape):
    # A caller that prepares no packed weight gets the same bits: both layouts
    # give each MFMA step the same operands, whatever tiling serves the rows.
    hidden_size, lowrank = shape
    largest = _largest_split_k_rows(shape)
    normalized, projection, up = _inputs(
        shape, largest, lowrank, torch.bfloat16, seed=21
    )
    packed = prepare_gated_residual_up_weight(up, HC_COUNT, hidden_size, lowrank)

    def mix(rows, packed_up_weight):
        return gated_residual_mix(
            normalized[:rows],
            projection,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            projection_rows=lowrank,
            weights_independent=True,
            override="gluon_hyperconnection_mix_gfx950",
            packed_up_weight=packed_up_weight,
        )[0]

    # One row count per up tiling of either layout.
    for rows in (1, 32, 48, 64, 96, 128, 192, largest):
        canonical = mix(rows, None)
        assert torch.equal(canonical, mix(rows, packed))
        exact_mixed, _ = _fp64_reference(normalized[:rows], projection, up, 1.0)
        torch.testing.assert_close(
            canonical.double(), exact_mixed, rtol=3e-2, atol=3e-2
        )


@pytest.mark.parametrize("shape", SHAPES)
def test_mix_follows_refreshed_packed_up_weight_in_graph_replay(shape):
    # The model keeps the packed weight's storage across checkpoint reloads;
    # a captured graph reads the refreshed values.
    hidden_size, lowrank = shape
    normalized, projection, up = _inputs(shape, 64, lowrank, torch.bfloat16, seed=22)
    packed = prepare_gated_residual_up_weight(up, HC_COUNT, hidden_size, lowrank)

    def mix():
        return gated_residual_mix(
            normalized,
            projection,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            projection_rows=lowrank,
            weights_independent=True,
            override="gluon_hyperconnection_mix_gfx950",
            packed_up_weight=packed,
        )[0]

    mix()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        mixed = mix()
    up.copy_(torch.randn_like(up) * 0.01)
    packed.copy_(prepare_gated_residual_up_weight(up, HC_COUNT, hidden_size, lowrank))
    graph.replay()
    torch.cuda.synchronize()
    exact_mixed, _ = _fp64_reference(normalized, projection, up, 1.0)
    torch.testing.assert_close(mixed.double(), exact_mixed, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize(
    "shape,largest",
    [(H2048_R256, 256), (H2560_R320, 192)],
    ids=["h2048-r256", "h2560-r320"],
)
def test_split_k_row_bound_follows_down_launch_size(shape, largest):
    # The split-K pair serves a batch while its down launch stays under the
    # workgroup bound: 64 requests x 4 rows at Qwen4, 192 rows at Flash-Next.
    assert _largest_split_k_rows(shape) == largest


@pytest.mark.parametrize(
    "shape", [*REGISTERED_SHAPES, pytest.param((4096, 256), id="h4096-r256")]
)
def test_launcher_serves_max_rows_at_every_shape(shape):
    # A caller that selects by row count alone sends each batch of up to
    # MAX_ROWS rows to the launcher, so the workgroup bound only applies past
    # MAX_ROWS: H4096 / R256 is over that bound from 129 rows.
    hidden_size, lowrank = shape
    rows = hyperconnection.MAX_ROWS
    assert hyperconnection.supports_gluon_hyperconnection_mix_gfx950(
        rows, HC_COUNT, hidden_size, lowrank
    )
    inputs = _inputs(shape, rows, lowrank + HC_COUNT, torch.bfloat16, seed=16)
    normalized, projection, up = inputs
    mixed, inject = hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
        normalized,
        projection,
        up,
        HC_COUNT,
        hidden_size,
        lowrank,
        lowrank + HC_COUNT,
        1.0,
    )
    ref_mixed, ref_inject = _mix(inputs, "triton_hyperconnection_mix")
    torch.testing.assert_close(mixed, ref_mixed, rtol=8e-3, atol=4e-3)
    torch.testing.assert_close(inject, ref_inject, rtol=8e-3, atol=1e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_mix_leaves_tile_counters_zero(shape):
    # The last split of every tile resets its counter, which sits a cache line
    # from its neighbours, so each launch leaves the workspace ready for the
    # next, whatever tiling served it.
    hidden_size, lowrank = shape
    inputs = _inputs(shape, 256, lowrank + HC_COUNT, torch.bfloat16, seed=12)
    normalized, projection, up = inputs
    for rows in (8, 33, 100, 150, _largest_split_k_rows(shape)):
        hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
            normalized[:rows],
            projection,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            lowrank + HC_COUNT,
            1.0,
        )
    torch.cuda.synchronize()
    assert hyperconnection._workspaces
    for _, counters in hyperconnection._workspaces.values():
        assert not counters.any()


def test_mix_allocates_a_new_workspace_in_the_caller_region(monkeypatch):
    # A runtime that releases memory passes the scope that keeps the workspace.
    # The launcher enters it around each new workspace, and not for a cached
    # one.
    monkeypatch.setattr(hyperconnection, "_workspaces", {})
    hidden_size, lowrank = H2048_R256
    normalized, projection, up = _inputs(
        H2048_R256, 16, lowrank + HC_COUNT, torch.bfloat16, seed=15
    )
    allocated = []

    @contextlib.contextmanager
    def region():
        before = torch.cuda.memory_allocated()
        yield
        allocated.append(torch.cuda.memory_allocated() - before)

    for _ in range(2):
        hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
            normalized,
            projection,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            lowrank + HC_COUNT,
            1.0,
            region,
        )
    ((partial, counters),) = hyperconnection._workspaces.values()
    assert len(allocated) == 1
    assert allocated[0] >= partial.nbytes + counters.nbytes


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("packed", [False, True], ids=["canonical", "packed"])
def test_mix_row_count_does_not_recompile(shape, packed):
    hidden_size, lowrank = shape
    largest = _largest_split_k_rows(shape)
    inputs = _inputs(shape, largest, lowrank + HC_COUNT, torch.bfloat16, seed=11)
    normalized, projection, up = inputs
    packed_up = (
        hyperconnection.pack_gluon_hyperconnection_up_weight_gfx950(
            up, HC_COUNT, hidden_size, lowrank
        )
        if packed
        else None
    )

    def run(rows):
        return hyperconnection.launch_gluon_hyperconnection_mix_gfx950(
            normalized[:rows],
            projection,
            up,
            HC_COUNT,
            hidden_size,
            lowrank,
            lowrank + HC_COUNT,
            1.0,
            packed_up_weight=packed_up,
        )

    # Row buckets select the tile shape: one warm-up row per bucket of either
    # kernel at either shape.
    for rows in (16, 32, 48, 64, 96, 128, 150, 192, 256):
        if rows <= largest:
            run(rows)
    with assert_no_triton_compile(
        hyperconnection.gluon_hyperconnection_mix_gfx950,
        hyperconnection.gluon_hyperconnection_mix_up_gfx950,
    ):
        for rows in (1, 3, 15, 17, 31, 33, 47, 49, 63, 65, 95, 97, 127, 129, 150, 191):
            run(rows)
        for rows in (192, largest):
            run(rows)


def _prefill_up_inputs(shape, rows, seed):
    hidden_size, lowrank = shape
    wide = HC_COUNT * hidden_size
    generator = torch.Generator(device="cuda").manual_seed(seed)
    activated = (
        torch.randn(rows, lowrank, device="cuda", generator=generator) * 0.5
    ).to(torch.bfloat16)
    up = (torch.randn(wide, lowrank, device="cuda", generator=generator) * 0.05).to(
        torch.bfloat16
    )
    normalized = torch.randn(rows, wide, device="cuda", generator=generator).to(
        torch.bfloat16
    )
    return activated, up, normalized


def _prefill_up_reference(activated, up, normalized):
    # The GEMM-plus-epilogue path: BF16 gate logits, FP32 gated sum.
    gate = torch.nn.functional.linear(activated, up).float()
    gated = torch.sigmoid(gate) * normalized.float()
    return gated.view(-1, HC_COUNT, up.shape[0] // HC_COUNT).sum(1) / HC_COUNT


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rows", [1, 127, 128, 129, 777])
def test_prefill_up_projection_matches_gemm_epilogue(shape, rows):
    hidden_size, lowrank = shape
    activated, up, normalized = _prefill_up_inputs(shape, rows, seed=rows)
    # Padded row strides check that the strides, not the widths, index rows.
    activated = torch.nn.functional.pad(activated, (0, 64))[:, :lowrank]
    normalized = torch.nn.functional.pad(normalized, (0, 128))[
        :, : HC_COUNT * hidden_size
    ]
    mixed = hyperconnection.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
        activated, up, normalized, HC_COUNT, hidden_size, lowrank
    )
    expected = _prefill_up_reference(activated, up, normalized)
    # FP32 accumulation and branch-sum order differ by at most one BF16 ulp.
    torch.testing.assert_close(mixed.float(), expected, rtol=8e-3, atol=4e-3)


@pytest.mark.parametrize("shape", SHAPES)
def test_prefill_up_projection_row_count_does_not_recompile(shape):
    hidden_size, lowrank = shape
    activated, up, normalized = _prefill_up_inputs(shape, 1000, seed=12)

    def run(rows):
        hyperconnection.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
            activated[:rows], up, normalized[:rows], HC_COUNT, hidden_size, lowrank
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
    hidden_size, lowrank = H2560_R320
    wide = HC_COUNT * hidden_size
    rows = (1 << 31) // wide + 200
    checked = 200
    activated = torch.empty(rows, lowrank, device="cuda", dtype=torch.bfloat16)
    normalized = torch.empty(rows, wide, device="cuda", dtype=torch.bfloat16)
    tail_activated, up, tail_normalized = _prefill_up_inputs(
        H2560_R320, checked, seed=13
    )
    activated[-checked:] = tail_activated
    normalized[-checked:] = tail_normalized
    mixed = hyperconnection.launch_gluon_hyperconnection_mix_up_prefill_gfx950(
        activated, up, normalized, HC_COUNT, hidden_size, lowrank
    )
    expected = _prefill_up_reference(tail_activated, up, tail_normalized)
    torch.testing.assert_close(mixed[-checked:].float(), expected, rtol=8e-3, atol=4e-3)
