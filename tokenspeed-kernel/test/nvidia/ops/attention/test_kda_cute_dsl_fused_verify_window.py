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

"""Tests for CuTe DSL fused multi-token KDA verify window kernel over retained records and QKV ring."""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn.functional as F
from utils import assert_no_cute_compile, is_nvidia, kernel_supported

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
pytest.importorskip("quack")
import tokenspeed_kernel.ops.attention.kda  # noqa: F401

if not kernel_supported("cute_dsl_kda_fused_paged_verify_window"):
    pytest.skip("requires the CuTe DSL KDA verify window", allow_module_level=True)
from kda_fused_verify_helpers import (  # noqa: E402
    CORRECTION_FILL,
    DIM,
    HEADS,
    KEY_GATE_FILL,
    ORIGINAL_FILL,
    PROJECTION,
    RANK,
    WIDTH,
    make_output_norm,
    make_records,
    ready_records,
    run_fused,
    run_verify,
)
from kda_retained_reference import (  # noqa: E402
    prepare_history,
    publish,
    retained_slot_state,
    snapshot,
)
from tokenspeed_kernel.ops.activation.triton import (  # noqa: E402
    rmsnorm_gated_sigmoid,
)
from tokenspeed_kernel.ops.attention.kda import (  # noqa: E402
    KdaQkvRing,
    KdaRetainedHistory,
    KdaRetainedRecords,
    kda_fused_paged_verify_fuses_producers,
    kda_verify_conv_update,
)
from tokenspeed_kernel.ops.attention.kda._cute_dsl import (  # noqa: E402
    fused_verify_window as window_kernel,
)
from tokenspeed_kernel.ops.attention.kda._cute_dsl import (  # noqa: E402
    recoverssm_verify as recoverssm_kernel,
)
from tokenspeed_kernel.ops.attention.kda._triton.recurrent import (  # noqa: E402
    fused_kda_verify_conv_update,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform  # noqa: E402
from tokenspeed_kernel.registry import KernelRegistry  # noqa: E402


def _inputs(batch, window, *, seed, lower_bound=-5.0, f_a_pitch=0):
    """Request 1 has padding page 0 and request 2 page -1 (zero history)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=gen) * scale

    rows = batch * window
    projection = randn(rows, PROJECTION + f_a_pitch).bfloat16()
    pages = batch + 6
    state_indices = torch.randperm(pages - 1, device="cuda")[:batch].to(torch.int32) + 1
    if batch > 2:
        state_indices[1] = 0
        state_indices[2] = -1
    slots = batch + 2
    return dict(
        mixed_qkv=projection[:, : 3 * WIDTH],
        out_gate=projection[:, 3 * WIDTH : 4 * WIDTH],
        f_a_out=projection[:, 4 * WIDTH + f_a_pitch : 4 * WIDTH + f_a_pitch + RANK],
        beta_logits=projection[:, 4 * WIDTH + f_a_pitch + RANK :][:, :HEADS],
        conv_weights=randn(3 * WIDTH, 4, scale=0.5).bfloat16(),
        # Pages carry more channels than q|k|v, as serving pools may.
        conv_states=randn(pages, 3 * WIDTH + 64, 3).bfloat16(),
        f_b_weight=randn(WIDTH, RANK, scale=0.1).bfloat16(),
        A_log=randn(HEADS, scale=0.5),
        dt_bias=randn(HEADS * DIM, scale=0.5),
        state_pool=randn(pages, HEADS, DIM, DIM, scale=0.02),
        state_indices=state_indices,
        query_start_loc=torch.arange(
            0, rows + 1, window, device="cuda", dtype=torch.int32
        ),
        slots=slots,
        window=window,
        lower_bound=lower_bound,
    )


def _split(x, capacity, *, correction_stride=1, history_length=0):
    """The serving split producers, then the registered record verify."""
    records, buffers = make_records(
        x,
        capacity=capacity,
        correction_stride=correction_stride,
        history_length=history_length,
    )
    ready_records(x, records)
    conv_qkv = fused_kda_verify_conv_update(
        x["mixed_qkv"],
        x["conv_weights"],
        x["state_indices"],
        live_indices=records.history.live_state_indices,
        qkv_ring=records.qkv_ring,
        record_slots=records.history.record_slots,
        page_count=x["state_pool"].shape[0],
        num_heads=HEADS,
        head_dim=DIM,
        draft_token_num=x["window"],
        query_start_loc=x["query_start_loc"],
    )
    g_raw = F.linear(x["f_a_out"], x["f_b_weight"])
    records = dataclasses.replace(records, qkv_ring=None)
    out = run_verify(x, records, None, prepare=False, g_raw=g_raw, conv_qkv=conv_qkv)
    return out, buffers


def _gate_input_step(x, decays_ref):
    """The decay change one BF16 step of each gate projection can make.

    The split producers round the gate projection to BF16 in a GEMM whose
    accumulation order varies across GPUs, where the fused kernel keeps it in
    FP32. The input z = projection + dt_bias of each written decay follows
    from the reference decay, and the decay moves by about decay times the
    log-decay slope times one BF16 step of the projection.
    """
    column = torch.arange(decays_ref.shape[1], device="cuda")
    head = column // DIM % HEADS
    a = x["A_log"].float().exp()[head]
    bias = x["dt_bias"].float()[head * DIM + column % DIM]
    decay = decays_ref.clamp(min=2.0**-126, max=1.0)
    if x["lower_bound"] is None:
        # log decay = -a softplus(z); softplus(z) is its negation over a.
        softplus = -torch.log(decay) / a
        z = torch.log(torch.expm1(softplus))
        slope = a * -torch.expm1(-softplus)
    else:
        # log decay = lower_bound sigmoid(a z).
        gate = (torch.log(decay) / x["lower_bound"]).clamp(2.0**-24, 1 - 2.0**-24)
        z = torch.logit(gate) / a
        slope = -x["lower_bound"] * a * gate * (1 - gate)
    step = decay * slope * (z - bias).abs() * 2.0**-7
    written = decays_ref != KEY_GATE_FILL
    return torch.where(written, torch.nan_to_num(step, nan=0.0, posinf=0.0), 0.0)


def _takes_tensor_cores(x, capacity):
    """Whether the fused window multiplies this batch's tile on tensor cores."""
    device = torch.device("cuda", torch.cuda.current_device())
    batch, window = x["state_indices"].numel(), x["window"]
    rows = window_kernel._window_value_tile_rows(batch, HEADS, window, device)
    factored = (
        x["lower_bound"] is not None
        and window * abs(x["lower_bound"]) <= recoverssm_kernel.FACTORED_DECAY
    )
    return window_kernel._multiplies_on_tensor_cores(
        rows, window, capacity, factored, x["state_pool"].dtype
    )


def _assert_matches(x, expected, actual, capacity, tensor_cores):
    """Compare a fused launch's results with the reference ones.

    ``tensor_cores`` says whether that launch took the TF32 product, which
    loosens the correction and output tolerances.
    """
    out_ref, (corr_ref, kg_ref, kept_ref) = expected
    out, (corr, kg, kept) = actual
    assert torch.equal(kept, kept_ref)
    key_cols = torch.cat(
        [
            torch.arange(base, base + DIM)
            for base in range(0, capacity * 2 * WIDTH, 2 * DIM)
        ]
    ).cuda()
    torch.testing.assert_close(
        kg[:, key_cols], kg_ref[:, key_cols], atol=1e-7, rtol=2e-6
    )
    tail = capacity * 2 * WIDTH
    assert torch.equal(kg[:, tail:], kg_ref[:, tail:])
    gate_cols = key_cols + DIM
    gates, gates_ref = kg[:, gate_cols].float(), kg_ref[:, gate_cols].float()
    # One BF16 step of the larger gate, a floor for sums that cancel to near
    # zero, and what one BF16 step of the gate projection moves it by.
    step = torch.maximum(gates.abs(), gates_ref.abs()) * 2.0**-7
    step = step + gates_ref.abs().max() * 2.0**-16 + _gate_input_step(x, gates_ref)
    assert ((gates - gates_ref).abs() <= step).all()
    tail = capacity * WIDTH
    assert torch.equal(corr[:, tail:], corr_ref[:, tail:])
    written = corr_ref != CORRECTION_FILL
    assert torch.equal(written, corr != CORRECTION_FILL)
    scale = corr_ref[written].abs().max() if written.any() else 1.0
    # A tensor-core product rounds the checkpoint and M to TF32's 10 mantissa bits.
    assert (
        (corr - corr_ref).abs() <= (2.0**-10 if tensor_cores else 1e-4) * scale
    ).all()
    out_ref, out = out_ref.float(), out.float()
    scale = out_ref.abs().max() * (2.0**-8 if tensor_cores else 1e-3)
    assert ((out - out_ref).abs() <= scale + out_ref.abs() * 2.0**-7).all()


# Batch reaches the kernel through the value tile its pair count selects (32
# rows up to 36 pairs, 64 up to 192, 128 beyond), through the padding and
# zero-history pages that _inputs adds past two requests, and through the
# sixteen-request bound on fusing a partial head. Window sets the padded
# column count, which only 3 leaves short of a multiple of four, and above 8
# forces the 32-row tile whatever the batch. The gate kind, the state dtype
# and the retained history specialize the kernel independently of the shape,
# so each rides on the shapes that select a tile rather than crossing them
# all: a BF16 state on a 128-row tile stages the base through TMEM, and an
# FP32 one multiplies on tensor cores.
_SPLIT_PRODUCER_CASES = [
    (1, 2, -5.0, torch.float32, 0),
    (1, 16, None, torch.float32, 0),
    (2, 3, -5.0, torch.float32, 0),
    (2, 8, None, torch.float32, 0),
    (3, 2, -5.0, torch.float32, 0),
    (3, 3, -5.0, torch.bfloat16, 0),
    (3, 16, -5.0, torch.float32, 0),
    (5, 2, -5.0, torch.float32, 0),
    (5, 8, None, torch.float32, 0),
    (9, 3, -5.0, torch.bfloat16, 5),
    (9, 16, -5.0, torch.float32, 0),
    (16, 3, None, torch.float32, 0),
    (16, 8, -5.0, torch.float32, 10),
    (16, 16, None, torch.bfloat16, 0),
    (17, 2, -5.0, torch.bfloat16, 0),
    (17, 3, None, torch.bfloat16, 10),
    (17, 8, -5.0, torch.float32, 0),
    (17, 8, None, torch.bfloat16, 10),
    (17, 16, -5.0, torch.bfloat16, 0),
    (40, 3, -5.0, torch.float32, 0),
    (40, 8, -5.0, torch.bfloat16, 10),
    (40, 8, -5.0, torch.float32, 5),
    (40, 16, None, torch.float32, 0),
]


@pytest.mark.parametrize(
    ("batch", "window", "lower_bound", "state_dtype", "history_length"),
    _SPLIT_PRODUCER_CASES,
)
def test_fused_window_matches_split_producers(
    batch, window, lower_bound, state_dtype, history_length, monkeypatch
):
    x = _inputs(batch, window, seed=batch * 31 + window, lower_bound=lower_bound)
    x["state_pool"] = x["state_pool"].to(state_dtype)
    capacity = window + history_length
    state, history = x["state_pool"].clone(), x["conv_states"].clone()
    expected = _split(x, capacity, history_length=history_length)
    serves = window_kernel.fused_verify_window_serves(batch, HEADS, window)
    called = []
    if serves:
        orig_verify = window_kernel.fused_verify_window

        def tracked_verify(*args, **kwargs):
            called.append(True)
            return orig_verify(*args, **kwargs)

        monkeypatch.setattr(window_kernel, "fused_verify_window", tracked_verify)
        if batch >= 17 and window <= 8:
            assert (
                window_kernel._window_value_tile_rows(
                    batch, HEADS, window, x["state_pool"].device
                )
                == DIM
            )
    tensor_cores = serves and _takes_tensor_cores(x, capacity)
    actual = run_fused(x, capacity, history_length=history_length)
    if serves:
        assert called
    _assert_matches(x, expected, actual, capacity, tensor_cores)
    assert torch.equal(x["state_pool"], state)
    assert torch.equal(x["conv_states"], history)


@pytest.mark.parametrize("capacity", [9, 13])
def test_record_positions_wrap_the_ring(capacity):
    x = _inputs(4, 8, seed=capacity)
    tensor_cores = _takes_tensor_cores(x, capacity)
    _assert_matches(
        x, _split(x, capacity), run_fused(x, capacity), capacity, tensor_cores
    )


@pytest.mark.parametrize("tile_rows", [32, DIM])
def test_far_pages_of_a_pool_past_int32_verify_like_near_ones(tile_rows, monkeypatch):
    """Page offsets past 2**31 elements verify exactly like near pages.

    The last pages of the large pool hold the same contents as the first pages
    of a small pool, so outputs and records must be equal. Whole-head tiles of
    the FP32 pool copy the base tile for the tensor-core product.
    """
    monkeypatch.setattr(window_kernel, "_window_value_tile_rows", lambda *_: tile_rows)
    x = _inputs(2, 8, seed=70)
    if tile_rows == DIM and current_platform().is_blackwell:
        assert _takes_tensor_cores(x, 8)
    near = run_fused(x, 8)
    pages = 2**31 // (HEADS * DIM * DIM) + 2
    assert (pages - 1) * HEADS * DIM * DIM > 2**31
    far_indices = torch.arange(pages - 2, pages, device="cuda", dtype=torch.int32)
    rows = x["state_indices"].long()
    state_pool = torch.empty(pages, HEADS, DIM, DIM, device="cuda")
    state_pool[far_indices.long()] = x["state_pool"][rows]
    conv_states = torch.empty(
        pages, *x["conv_states"].shape[1:], device="cuda", dtype=torch.bfloat16
    )
    conv_states[far_indices.long()] = x["conv_states"][rows]
    far = run_fused(
        dict(
            x,
            state_pool=state_pool,
            conv_states=conv_states,
            state_indices=far_indices,
        ),
        8,
    )
    assert torch.equal(far[0], near[0])
    for got, want in zip(far[1], near[1]):
        assert torch.equal(got, want)


@pytest.mark.parametrize("layout", ["f_a rows", "conv weights", "correction channels"])
def test_strided_or_unaligned_inputs_match_split_producers(layout):
    x = _inputs(3, 8, seed=41, f_a_pitch=int(layout == "f_a rows"))
    if layout == "conv weights":
        weights = x["conv_weights"]
        shifted = torch.empty(weights.numel() + 1, device="cuda", dtype=weights.dtype)
        x["conv_weights"] = shifted[1:].view_as(weights).copy_(weights)
    correction_stride = 2 if layout == "correction channels" else 1
    expected = _split(x, 8, correction_stride=correction_stride)
    records, buffers = make_records(x, capacity=8, correction_stride=correction_stride)
    actual = run_verify(x, records, None), buffers
    # The fallback runs the reference producers, so every result is exact.
    assert torch.equal(expected[0], actual[0])
    for ref, got in zip(expected[1], actual[1]):
        assert torch.equal(ref, got)


@pytest.mark.parametrize(
    ("window", "batch", "heads", "fused"),
    [
        (2, 1, HEADS, True),
        (8, 16, HEADS, True),
        (8, 17, HEADS, True),
        (8, 40, HEADS, True),
        (8, 64, HEADS, True),
        (8, 24, 6, True),
        (16, 4, HEADS, True),
        (16, 16, HEADS, True),
        (16, 17, HEADS, False),
        (16, 40, HEADS, False),
        (16, 32, 6, True),
        (16, 48, 6, False),
        (16, 2, 96, True),
        (16, 4, 96, False),
        (17, 1, HEADS, False),
    ],
)
def test_fused_window_serves_narrow_windows_and_small_wide_grids(
    window, batch, heads, fused
):
    """Fused-window selection by batch, window and head count.

    Windows of 2 to 8 tokens fuse every batch size; windows of 9 to 16 fuse
    while batch_size * num_heads stays within 192.
    """
    assert (
        kda_fused_paged_verify_fuses_producers(
            torch.bfloat16,
            recurrent_layout="v_major",
            num_heads=heads,
            head_dim=DIM,
            draft_token_num=window,
            batch_size=batch,
        )
        is fused
    )


def _on_device(monkeypatch, sms, version):
    """Report another SM count and architecture to the value tile choice.

    Kernel selections are cached under the real device, so the spoofed one
    gets empty caches that neither answer from nor outlive the real device's.
    """

    class _Platform:
        # The platform fields the window's tile and tensor-core rules read.
        arch_version = version
        is_blackwell = version.major == 10

    floor = window_kernel._two_per_sm(torch.cuda.current_device())[1]
    monkeypatch.setattr(window_kernel, "current_platform", lambda: _Platform())
    monkeypatch.setattr(window_kernel, "_two_per_sm", lambda index: (sms, floor))
    monkeypatch.setattr(KernelRegistry.get(), "_selection_cache", {})
    monkeypatch.setattr(KernelRegistry.get(), "_missed_selections", {})


@pytest.mark.parametrize(
    ("sms", "version", "window", "tiles"),
    [
        # 32-row tiles up to two CTAs per SM, then whole heads.
        (212, ArchVersion(10, 7), 8, {32: range(1, 9), DIM: range(9, 65)}),
        (212, ArchVersion(10, 7), 3, {32: range(1, 9), DIM: range(9, 65)}),
        # Other architectures keep the batch-head table.
        (152, ArchVersion(10, 3), 8, {32: range(1, 9), DIM: range(9, 65)}),
        (
            152,
            ArchVersion(10, 3),
            3,
            {32: range(1, 4), 64: range(4, 17), DIM: range(17, 65)},
        ),
    ],
)
def test_whole_head_tiles_take_grids_of_one_cta_per_sm_that_64_row_tiles_exceed(
    sms, version, window, tiles, monkeypatch
):
    _on_device(monkeypatch, sms, version)
    device = torch.device("cuda", torch.cuda.current_device())
    for rows, batches in tiles.items():
        for batch in batches:
            assert (
                window_kernel._window_value_tile_rows(batch, HEADS, window, device)
                == rows
            )
    # Windows past 8 tokens keep 32-row tiles.
    assert window_kernel._window_value_tile_rows(12, HEADS, 16, device) == 32


def _compile_buckets(window, *, packed):
    """Batches of 1 to 64 requests by the kernel they compile on the test device.

    A compile is keyed by the value tile rows, whether the grid holds one to
    two CTAs per SM (the shared-memory floor), whether it multiplies on tensor
    cores and whether it copies records: packed records with room beside the
    window copy on 64-row grids of at most one CTA per SM; ``run_fused``'s
    interleaved records never copy.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    capacity = window + 12 if packed else window
    buckets = {}
    for batch in range(1, 65):
        rows = window_kernel._window_value_tile_rows(batch, HEADS, window, device)
        ctas = batch * HEADS * (DIM // rows)
        copies = packed and rows == 64 and ctas <= sms
        tensor_cores = window_kernel._multiplies_on_tensor_cores(
            rows, window, capacity, True, torch.float32
        )
        buckets.setdefault(
            (rows, sms < ctas <= 2 * sms, tensor_cores, copies), []
        ).append(batch)
    return buckets


@pytest.mark.parametrize("window", [3, 8])
@pytest.mark.parametrize("packed", [False, True])
def test_serving_batches_reuse_one_compiled_kernel(window, packed, monkeypatch):
    # One compile per value tile, spread on the test device's SMs and record
    # copy: the first batch of each bucket warms it and every other batch
    # reuses it. The compile cache starts empty, so no earlier test's kernel
    # can stand in for a batch's own; every launch asks for its bucket's copy.
    compile_kernel = window_kernel._compile
    compile_kernel.cache_clear()
    copy_records = []
    monkeypatch.setattr(
        window_kernel,
        "_compile",
        lambda *args: copy_records.append(args[-2]) or compile_kernel(*args),
    )
    # Window 3 exercises all three tile sizes (32, 64, 128) including 64-row record copies.
    # Window 8 exercises the tensor-core product on whole-head tiles.
    buckets = _compile_buckets(window, packed=packed)
    # SM107 keeps 64-row tiles only past one CTA per SM, so no batch copies records there.
    sm107 = torch.cuda.get_device_capability() == (10, 7)
    assert any(copies for *_, copies in buckets) == (
        packed and window == 3 and not sm107
    )

    def fused(batch, seed, copies):
        x = _inputs(batch, window, seed=seed)
        if packed:  # room for 12 records beside the window
            _fused_packed(x, window + 12, 0)
        else:
            run_fused(x, window)
        assert copy_records.pop() is copies

    for (*_, copies), batches in buckets.items():
        fused(batches[0], 50 + batches[0], copies)
    assert compile_kernel.cache_info().currsize == len(buckets)
    with assert_no_cute_compile():
        for (*_, copies), batches in buckets.items():
            for batch in batches[1:]:
                fused(batch, 60 + batch, copies)
    torch.cuda.synchronize()


def test_the_window_ctas_count_the_tiles_its_launch_compiles(monkeypatch):
    # A value-tile cluster per request and head, at the tile rows the launch compiles.
    compile_kernel, tiles = window_kernel._compile, []
    monkeypatch.setattr(
        window_kernel,
        "_compile",
        lambda *args: tiles.append(args[2]) or compile_kernel(*args),
    )
    for batch in (1, 4, 16, 24):
        run_fused(_inputs(batch, 8, seed=70 + batch), 8)
        ctas = window_kernel.fused_verify_window_ctas(batch, HEADS, 8)
        assert ctas == batch * HEADS * (DIM // tiles.pop())
    torch.cuda.synchronize()


def test_grids_of_one_to_two_ctas_per_sm_spread_over_all_sms():
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    capacity = torch.cuda.get_device_properties(0).shared_memory_per_multiprocessor
    floor = window_kernel._smem_floor(2 * sms, torch.device("cuda", 0))
    # A CTA claiming the floor plus the 1 KiB per-CTA reserve fits twice, not three times.
    assert 2 * (floor + 1024) <= capacity < 3 * (floor + 1024)
    for ctas in (sms, 2 * sms + 1):
        assert window_kernel._smem_floor(ctas, torch.device("cuda", 0)) == 0


@pytest.mark.parametrize(
    ("sms", "version"), [(212, ArchVersion(10, 7)), (152, ArchVersion(10, 3))]
)
def test_tensor_cores_take_every_whole_head_tile(sms, version, monkeypatch):
    if not current_platform().is_blackwell:
        pytest.skip("requires tcgen05")
    _on_device(monkeypatch, sms, version)
    device = torch.device("cuda", torch.cuda.current_device())
    multiplies = window_kernel._multiplies_on_tensor_cores
    for batch in range(1, 65):
        rows = window_kernel._window_value_tile_rows(batch, HEADS, 8, device)
        assert multiplies(rows, 8, 16, True, torch.float32) == (rows == DIM)
    # Windows under 4, unbounded gates, BF16 checkpoints and history past a warp's lanes keep CUDA cores.
    assert multiplies(DIM, 4, 16, True, torch.float32)
    assert not multiplies(DIM, 3, 16, True, torch.float32)
    assert not multiplies(DIM, 9, 9, True, torch.float32)
    assert not multiplies(DIM, 8, 16, False, torch.float32)
    assert not multiplies(DIM, 8, 16, True, torch.bfloat16)
    assert not multiplies(DIM, 8, 25, True, torch.float32)


@pytest.mark.parametrize(
    ("batch", "window"), [(12, 8), (18, 8), (40, 8), (64, 8), (40, 5), (64, 4)]
)
@pytest.mark.parametrize("history_length", [0, 5, 12])
def test_tensor_core_product_matches_cuda_cores(
    batch, window, history_length, monkeypatch
):
    """Whole-head tiles multiply on tensor cores in TF32.

    Against the CUDA-core product of the same launch: ring rows, decays and
    padding outputs are identical, normalized keys move by the FP32 rounding of
    their norms, and corrections and outputs by the TF32 rounding of the
    checkpoint and M.
    """
    x = _inputs(batch, window, seed=300 + batch + window + history_length)
    if not _takes_tensor_cores(x, 20):
        pytest.skip("requires tcgen05 and whole-head tiles")
    pool = x["state_pool"].clone()
    norm = make_output_norm(x, torch.bfloat16)
    tensor = _fused_packed(x, 20, history_length, norm)
    monkeypatch.setattr(window_kernel, "_multiplies_on_tensor_cores", lambda *_: False)
    cuda = _fused_packed(x, 20, history_length, norm)
    _assert_same_bytes(x["state_pool"], pool)
    out, (records, lengths, ring) = tensor
    out_ref, (records_ref, lengths_ref, ring_ref) = cuda
    assert torch.equal(ring, ring_ref)
    assert torch.equal(lengths, lengths_ref)
    corr, key, decay = records.unbind(1)
    corr_ref, key_ref, decay_ref = records_ref.unbind(1)
    assert torch.equal(decay, decay_ref)
    torch.testing.assert_close(key, key_ref, atol=1e-7, rtol=2e-6)
    written = corr_ref != CORRECTION_FILL
    assert torch.equal(written, corr != CORRECTION_FILL)
    assert torch.equal(corr[~written], corr_ref[~written])
    scale = corr_ref[written].abs().max()
    assert ((corr - corr_ref).abs() <= 2.0**-10 * scale).all()
    # Requests 1 and 2 are padding.
    assert not out[window : 3 * window].any()
    # The norm rounds the core output to BF16 and its result again: two BF16 steps.
    out, out_ref = out.float(), out_ref.float()
    scale = out_ref.abs().max()
    assert ((out - out_ref).abs() <= 2.0**-9 * scale + out_ref.abs() * 2.0**-6).all()
    assert (out != out_ref).float().mean() < 0.2


# Batch 24 takes whole-head tiles, so a BF16 state applies the norm on the
# TMEM path and an FP32 one on the shared-memory path.
@pytest.mark.parametrize(
    ("batch", "state_dtype"),
    [
        (1, torch.float32),
        (3, torch.float32),
        (8, torch.bfloat16),
        (16, torch.float32),
        (24, torch.bfloat16),
        (24, torch.float32),
    ],
)
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_fused_output_norm_matches_the_norm_kernel(batch, state_dtype, weight_dtype):
    """The epilogue stores the norm kernel's result on the BF16 output.

    Only the order of the sum of squares differs, so an element may move by one
    BF16 step; the records do not change at all.
    """
    x = _inputs(batch, 8, seed=80 + batch)
    x["state_pool"] = x["state_pool"].to(state_dtype)
    norm = make_output_norm(x, weight_dtype)
    plain, plain_records = run_fused(x, 8)
    normed, normed_records = run_fused(x, 8, output_norm=norm)
    for got, want in zip(normed_records, plain_records):
        assert torch.equal(got, want)
    rows = x["mixed_qkv"].shape[0]
    expected = rmsnorm_gated_sigmoid(
        plain.view(rows, WIDTH),
        norm.gate,
        norm.weight,
        norm.eps,
        HEADS,
        DIM,
        enable_pdl=False,
    ).float()
    normed = normed.float()
    assert normed.shape == (rows, WIDTH)
    step = expected.abs() * 2.0**-7
    assert ((normed - expected).abs() <= step).all()
    assert (normed != expected).float().mean() < 0.01
    if batch > 2:
        assert not normed[8:24].any()


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("window", [3, 8])
def test_every_value_tile_gives_the_same_bits(batch, window, monkeypatch):
    """The value tile only decides which CTAs share the producers and norm sums.

    Every tile that splits a head over a cluster must store the same outputs
    and records, padding requests included. A whole-head tile projects the
    gate on tensor cores instead (``test_fused_window_matches_split_producers``).
    """
    x = _inputs(batch, window, seed=70 + batch + window)
    norm = make_output_norm(x, torch.bfloat16)
    results = []
    for rows in (32, 64):
        monkeypatch.setattr(
            window_kernel, "_window_value_tile_rows", lambda *_, n=rows: n
        )
        results.append(run_fused(x, window, output_norm=norm))
    out, records = results[0]
    for other_out, other_records in results[1:]:
        assert torch.equal(other_out, out)
        for got, want in zip(other_records, records):
            assert torch.equal(got, want)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("history_length", [5, 12])
def test_accepted_history_gives_the_same_bits_in_every_value_tile(
    batch, history_length, monkeypatch
):
    """Accepted records reach the outputs alike however the values split.

    The fused window and the split verify share the history projection. Each
    must store the same outputs and records for every value tile that splits a
    head; the split verify also for one unclustered CTA per head, where the
    fused window projects the gate on tensor cores and must match the split.
    """
    x = _inputs(batch, 4, seed=90 + batch + history_length)
    fused, split, tensor_cores = [], [], []
    for rows in (32, 64, 128):
        monkeypatch.setattr(
            window_kernel, "_window_value_tile_rows", lambda *_, n=rows: n
        )
        monkeypatch.setattr(recoverssm_kernel, "_value_tile_rows", lambda *_, n=rows: n)
        tensor_cores.append(_takes_tensor_cores(x, 16))
        fused.append(run_fused(x, 16, history_length=history_length))
        split.append(_split(x, 16, history_length=history_length))
    for results in (fused[:2], split):
        out, records = results[0]
        for other_out, other_records in results[1:]:
            assert torch.equal(other_out, out)
            for got, want in zip(other_records, records):
                assert torch.equal(got, want)
    _assert_matches(x, split[0], fused[0], 16, tensor_cores[0])
    _assert_matches(x, split[0], fused[2], 16, tensor_cores[2])


def test_unaligned_inputs_apply_the_output_norm_after_the_split_producers():
    x = _inputs(3, 8, seed=43, f_a_pitch=1)
    norm = make_output_norm(x, torch.bfloat16)
    plain = _split(x, 8)[0]
    normed = run_fused(x, 8, output_norm=norm)[0]
    expected = rmsnorm_gated_sigmoid(
        plain.view(24, WIDTH),
        norm.gate,
        norm.weight,
        norm.eps,
        HEADS,
        DIM,
        enable_pdl=False,
    )
    assert torch.equal(normed, expected)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("raw_gate_only", [False, True])
def test_retained_prefix_append_preserves_base_and_publishes_on_commit(
    state_dtype, raw_gate_only
):
    from kda_retained_reference import check_fused_retained_append

    x = _inputs(2, 3, seed=143)
    x["state_pool"] = x["state_pool"].to(state_dtype)
    records = make_records(x, capacity=8)[0]
    expected = make_records(x, capacity=8)[0]
    check_fused_retained_append(
        x, records, expected, run_verify, width=3, raw_gate_only=raw_gate_only
    )


def test_a_page_past_the_pool_verifies_as_padding():
    """A page past the checkpoint pool is padding, exactly like page -1: its
    checkpoint and convolution history are not read, it records nothing, and
    every result matches the page -1 run bit for bit."""
    runs = []
    for past_pool in (False, True):
        # _inputs draws its pages from the global generator.
        torch.manual_seed(223)
        x = _inputs(5, 4, seed=223)
        if past_pool:
            x["state_indices"][2] = x["state_pool"].shape[0]
        state, history = x["state_pool"].clone(), x["conv_states"].clone()
        runs.append(run_fused(x, 4))
        assert torch.equal(x["state_pool"], state)
        assert torch.equal(x["conv_states"], history)
    (out, buffers), (past_out, past_buffers) = runs
    assert torch.equal(past_out, out)
    for past, padded in zip(past_buffers, buffers, strict=True):
        assert torch.equal(past, padded)


def _packed_records(x, capacity, history_length, first_slot=0):
    """Records laid out as serving allocates them: dense [slot, head, position, channel].

    Unlike ``make_records``' interleaved views, these satisfy
    ``packed_record_width``, so 64-row tiles may bulk-copy them. The requests'
    record slots start at ``first_slot``; the buffers returned are the
    storage and lengths of the ``x["slots"]`` slots from there on, which hold
    the same contents whatever ``first_slot`` is. Only those slots are
    initialized: no request addresses the slots before them.
    """
    slots = x["slots"]
    storage = torch.empty((first_slot + slots, 3, HEADS, capacity, DIM), device="cuda")
    # Each slot's count beside its ring state, which starts unseeded.
    lengths = torch.empty((first_slot + slots, 2), dtype=torch.int32, device="cuda")
    own = slice(first_slot, None)
    storage[own] = KEY_GATE_FILL
    storage[own, 0] = CORRECTION_FILL
    lengths[own, 0] = history_length
    lengths[own, 1] = 0
    requests = x["state_indices"].numel()
    history = KdaRetainedHistory(
        *storage.unbind(1),
        lengths[:, :1],
        x["state_indices"],
        torch.arange(
            first_slot, first_slot + requests, device="cuda", dtype=torch.int32
        ),
    )
    assert history.packed_record_width == DIM
    if history_length:
        gen = torch.Generator(device="cuda").manual_seed(history_length)
        shape = (slots, HEADS, history_length, DIM)
        accepted = slice(0, history_length)
        history.correction[own, :, accepted] = 0.02 * torch.randn(
            shape, device="cuda", generator=gen
        )
        history.key[own, :, accepted] = F.normalize(
            torch.randn(shape, device="cuda", generator=gen), dim=-1
        )
        history.decay[own, :, accepted] = 0.7 + 0.25 * torch.rand(
            shape, device="cuda", generator=gen
        )
    retained = torch.full(
        (first_slot + slots, x["window"] + 3, 3 * WIDTH + 8),
        ORIGINAL_FILL,
        device="cuda",
    ).bfloat16()
    records = KdaRetainedRecords(
        qkv_ring=KdaQkvRing(
            retained[..., : 3 * WIDTH], snapshot(history, requests)[:, 1]
        ),
        history=history,
        query_start_loc=x["query_start_loc"],
    )
    return records, (storage[own], history.length[own], retained[own])


def _fused_packed(x, capacity, history_length, output_norm=None, first_slot=0):
    records, buffers = _packed_records(x, capacity, history_length, first_slot)
    return run_verify(x, records, output_norm), buffers


def _assert_same_bytes(got, want):
    """Bitwise equality: unlike ``torch.equal``, -0.0 differs from 0.0."""
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(
        got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)
    )


def _copy_runs(x, runs):
    """Each run's output and buffers; the checkpoint pool must stay as it was.

    ``runs`` yields a function per run; the history the prepare readies fits
    beside the window, so neither it nor the verify writes the pool.
    """
    pool = x["state_pool"].clone()
    results = []
    for run in runs:
        results.append(run())
        _assert_same_bytes(x["state_pool"], pool)
    return results


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("window", "capacity", "history_length"),
    [
        *[
            (window, window + 12, length)
            for window in (2, 4, 8)
            for length in (0, 6, 12)
        ],
        # Records 32 on: lane 0's second copy, alone in the last group.
        (4, 37, 33),
    ],
)
def test_record_copies_give_the_same_bits_as_register_loads(
    state_dtype, window, capacity, history_length, monkeypatch
):
    """A 64-row tile that bulk-copies its records stores what one loading them does.

    Batch 4 (12 heads) runs 64-row tiles, padding requests included; the
    verify applies at most ``capacity - window`` records, which the longest
    histories fill.
    """
    assert history_length <= capacity - window
    x = _inputs(4, window, seed=300 + window + history_length)
    x["state_pool"] = x["state_pool"].to(state_dtype)
    monkeypatch.setattr(window_kernel, "_window_value_tile_rows", lambda *_: 64)
    norm = make_output_norm(x, torch.bfloat16)
    taken = []

    def verify(copies):
        monkeypatch.setattr(
            window_kernel, "_copies_records", lambda *_: taken.append(copies) or copies
        )
        return _fused_packed(x, capacity, history_length, norm)

    (out, records), (copied_out, copied_records) = _copy_runs(
        x, [lambda copies=copies: verify(copies) for copies in (False, True)]
    )
    # Both runs reached the window kernel, the second with copies.
    assert taken == [False, True]
    _assert_same_bytes(copied_out, out)
    for got, want in zip(copied_records, records, strict=True):
        _assert_same_bytes(got, want)
    # The prepare kept the history for the verify instead of folding it.
    assert (records[1] == history_length).all()


def test_far_record_slots_past_int32_copy_like_near_ones(monkeypatch):
    """Record slots whose offsets pass 2**31 elements copy like near ones.

    The slot stride fits 32 bits; the far slots' offsets do not. Both runs
    bulk-copy the same records on 64-row tiles, so every result must have
    the same bits.
    """
    window, capacity, history_length = 4, 16, 12
    stride = 3 * HEADS * capacity * DIM
    far = 2**31 // stride + 1
    assert stride < 2**31 < far * stride
    x = _inputs(4, window, seed=320)
    monkeypatch.setattr(window_kernel, "_window_value_tile_rows", lambda *_: 64)
    taken = []
    monkeypatch.setattr(
        window_kernel, "_copies_records", lambda *_: taken.append(True) or True
    )
    (near_out, near), (far_out, far_buffers) = _copy_runs(
        x,
        [
            lambda first_slot=first_slot: _fused_packed(
                x, capacity, history_length, first_slot=first_slot
            )
            for first_slot in (0, far)
        ],
    )
    assert taken == [True, True]
    _assert_same_bytes(far_out, near_out)
    for got, want in zip(far_buffers, near, strict=True):
        _assert_same_bytes(got, want)
    assert (near[1] == history_length).all()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("window", [2, 4, 8])
@pytest.mark.parametrize("full", [False, True])
def test_record_copies_read_none_of_an_overflowing_history(
    state_dtype, window, full, monkeypatch
):
    """A count past ``capacity - window`` folds into the page and copies nothing.

    The prepare applies every accepted record in the live page and leaves the
    count as it was, so the verify applies none: copying the records, loading
    them, or starting from that page with no records stores the same bits.
    """
    capacity = window + 12
    # One record past what fits beside the window, or every row.
    history_length = capacity if full else capacity - window + 1
    x = _inputs(4, window, seed=340 + window + history_length)
    x["state_pool"] = x["state_pool"].to(state_dtype)
    monkeypatch.setattr(window_kernel, "_window_value_tile_rows", lambda *_: 64)
    norm = make_output_norm(x, torch.bfloat16)
    pool = x["state_pool"].clone()
    folded = pool.clone()
    records, _ = _packed_records(dict(x, state_pool=folded), capacity, history_length)
    prepare_history(
        folded,
        records.history,
        x["state_indices"],
        x["query_start_loc"],
        draft_token_num=window,
    )
    assert not torch.equal(folded, pool)
    taken = []

    def verify(copies, start, length):
        monkeypatch.setattr(
            window_kernel, "_copies_records", lambda *_: taken.append(copies) or copies
        )
        run = dict(x, state_pool=start.clone())
        out, buffers = _fused_packed(run, capacity, length, norm)
        return out, buffers, run["state_pool"]

    loaded = verify(False, pool, history_length)
    copied = verify(True, pool, history_length)
    empty = verify(True, folded, 0)
    assert taken == [False, True, True]
    for got, want in zip(copied, loaded, strict=True):
        if isinstance(got, tuple):
            for field, peer in zip(got, want, strict=True):
                _assert_same_bytes(field, peer)
        else:
            _assert_same_bytes(got, want)
    _assert_same_bytes(copied[2], folded)
    _assert_same_bytes(copied[0], empty[0])
    _assert_same_bytes(copied[2], empty[2])
    # Live requests record the window from position 0, as without history;
    # request r owns slot r, and padding requests record nothing.
    live = (x["state_indices"] > 0).nonzero().flatten()
    assert live.numel() == 2
    window_rows = (live, slice(None), slice(None), slice(0, window))
    _assert_same_bytes(copied[1][0][window_rows], empty[1][0][window_rows])
    _assert_same_bytes(copied[1][2], empty[1][2])
    # The prepare only read the count.
    assert (copied[1][1] == history_length).all()


def test_only_grids_of_one_cta_per_sm_copy_records_on_64_row_tiles():
    """The copy region can cost a 64-row tile a CTA per SM, so only grids that
    hold one CTA per SM take it, and only for packed records with room beside
    the window whose region fits the device's opt-in shared memory."""
    device = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(device).multi_processor_count

    def copies(rows=64, ctas=sms, packed=True, window=4, capacity=16):
        return window_kernel._copies_records(
            rows, ctas, packed, HEADS, window, capacity, True, True, True, device
        )

    assert copies()
    assert copies(window=2, capacity=14) and copies(window=8, capacity=20)
    assert not copies(rows=32) and not copies(rows=128)  # 64-row tiles only
    # No records fit beside the window.
    assert not copies(capacity=4)
    assert not copies(packed=False)  # interleaved records keep register loads
    assert not copies(ctas=sms + 1)  # more than one CTA per SM
    # The region of 1020 records exceeds what a CTA may claim.
    assert not copies(capacity=1024)


@pytest.mark.parametrize(
    ("batch", "window", "override"),
    [
        (5, 1, "cute_dsl_kda_fused_paged_verify_step"),
        (5, 4, "cute_dsl_kda_fused_paged_verify_window"),
        (9, 4, "cute_dsl_kda_fused_paged_verify_window"),
    ],
)
def test_padding_rows_beside_live_slot_zero_touch_no_ring_row(batch, window, override):
    """Padding rows sharing live slot 0 read zero history and leave slot 0 and padding rings untouched."""
    capacity = window + 5
    x = _inputs(batch, window, seed=233 + batch + window)
    runs = []
    for fused in (False, True):
        records, buffers = make_records(x, capacity=capacity)
        live = records.history.live_state_indices.clone()
        live[3] = 0
        slots = records.history.record_slots.clone()
        slots[:4] = 0
        records = dataclasses.replace(
            records,
            history=dataclasses.replace(
                records.history, live_state_indices=live, record_slots=slots
            ),
        )
        ready_records(x, records)
        records.qkv_ring.heads[1:4] = 0
        if fused:
            out = run_verify(
                x,
                records,
                None,
                override=override,
                prepare=False,
            )
        else:
            conv_qkv = kda_verify_conv_update(
                x["mixed_qkv"],
                x["conv_weights"],
                x["state_indices"],
                live_indices=live,
                qkv_ring=records.qkv_ring,
                record_slots=slots,
                page_count=x["state_pool"].shape[0],
                num_heads=HEADS,
                head_dim=DIM,
                draft_token_num=window,
                query_start_loc=x["query_start_loc"],
                recurrent_layout="v_major",
                bias=None,
            )
            out = run_verify(
                x,
                dataclasses.replace(records, qkv_ring=None),
                None,
                prepare=False,
                g_raw=F.linear(x["f_a_out"], x["f_b_weight"]),
                conv_qkv=conv_qkv,
            )
        runs.append((out, buffers))
    # The split producers serve runs[0]; runs[1] is the fused launch under test.
    _assert_matches(x, *runs, capacity, _takes_tensor_cores(x, capacity))
    out, (_, _, ring) = runs[1]
    page = int(x["state_indices"][0])
    assert torch.equal(ring[0, :3, : 3 * WIDTH].T, x["conv_states"][page, : 3 * WIDTH])
    assert torch.equal(ring[0, 3 : 3 + window, : 3 * WIDTH], x["mixed_qkv"][:window])
    assert (ring[1:4] == ORIGINAL_FILL).all()
    assert torch.equal(
        ring[4, 3 : 3 + window, : 3 * WIDTH], x["mixed_qkv"][4 * window : 5 * window]
    )
    assert (out[0, window : 4 * window] == 0).all()


def _pitched_state_pool(pool, *, pad, offset):
    """Keep each value-major tile dense, with gaps between heads and pages."""
    pages, heads, values, keys = pool.shape
    head_stride = values * keys + pad
    page_stride = heads * head_stride + pad
    storage = pool.new_full((pages * page_stride + offset,), -7.0)
    view = storage.as_strided(pool.shape, (page_stride, head_stride, keys, 1), offset)
    return view.copy_(pool), storage


def test_fp32_window_replays_published_prefixes_on_pitched_pages():
    """Odd-16B pitched FP32 pages reuse one compiled kernel across CUDA Graph replays."""
    window, capacity = 6, 18

    def case(batch):
        x = _inputs(batch, window, seed=600 + batch)
        pages = x["state_pool"].shape[0]
        indices = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        indices[:5] = indices.new_tensor([pages - 1, 0, -1, pages, 1])
        x["state_indices"] = indices
        return x

    # Same whole-head grid bucket, different batch, page count and pitches.
    # Four FP32 elements give 16-byte alignment, even at odd multiples of four.
    warm = case(48)
    warm["state_pool"], _ = _pitched_state_pool(warm["state_pool"], pad=4, offset=4)
    warm_records, _ = _packed_records(warm, capacity, 0)
    run_verify(warm, warm_records, make_output_norm(warm, torch.bfloat16))

    x = case(49)
    pool, storage = _pitched_state_pool(x["state_pool"], pad=12, offset=4)
    pitched = dict(x, state_pool=pool)
    before, conv = storage.clone(), x["conv_states"].clone()
    norm = make_output_norm(x, torch.bfloat16)
    records, buffers = _packed_records(x, capacity, window)
    reference, expected = _packed_records(x, capacity, window)
    state = retained_slot_state(records.history)
    target = retained_slot_state(reference.history)
    state[::2, 0] = 0
    target.copy_(state)
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        out = run_verify(pitched, records, norm, prepare=False)

    def check_replay():
        ready_records(pitched, records)
        graph.replay()
        _assert_same_bytes(state, target)
        eager = run_verify(x, reference, norm)
        _assert_same_bytes(out, eager)
        for got, want in zip(buffers, expected, strict=True):
            _assert_same_bytes(got, want)
        _assert_same_bytes(storage, before)
        _assert_same_bytes(x["conv_states"], conv)

    check_replay()
    pages = x["state_indices"]
    take = torch.arange(pages.numel(), device="cuda", dtype=torch.int32) % window + 1
    publish(
        records.history,
        pool,
        pages,
        records.query_start_loc,
        take,
        width=window,
        qkv_ring=records.qkv_ring,
        conv=x["conv_states"],
    )
    live = ((pages > 0) & (pages < pool.shape[0])).nonzero().flatten()
    target[live, 0] += take[live]
    target[live, 1] = (3 + take[live]) % (window + 3) + 1
    _assert_same_bytes(state, target)

    x["mixed_qkv"].neg_()
    pages.copy_(pages.roll(1))
    for history in (records.history, reference.history):
        history.record_slots.copy_(history.record_slots.roll(1))
    check_replay()


def test_fp32_tensor_product_wide_outer_stride_falls_back_to_cp_async():
    """A 16B-aligned outer stride past the TMA limit uses the 4-tile cp.async fallback."""
    if not current_platform().is_blackwell:
        pytest.skip("requires Blackwell FP32 tensor-core verify path")
    device = torch.device("cuda", torch.cuda.current_device())
    window, capacity, history_length = 6, 18, 9
    # Enough single-head requests to select whole-head tiles naturally on any Blackwell SM count.
    batch = max(97, torch.cuda.get_device_properties(device).multi_processor_count + 8)
    tile = window_kernel._window_value_tile_rows(batch, 1, window, device)
    assert tile == DIM
    assert window_kernel._multiplies_on_tensor_cores(
        tile, window, capacity, True, torch.float32
    )

    gen = torch.Generator(device=device).manual_seed(618)
    dense = torch.randn(batch + 1, 1, DIM, DIM, device=device, generator=gen) * 0.03
    wide = dense.as_strided(dense.shape, (DIM * DIM, 1 << 38, DIM, 1))
    assert recoverssm_kernel._tma_s0_f32_supported(dense)
    assert not recoverssm_kernel._tma_s0_f32_supported(wide)

    pages = torch.arange(1, batch + 1, device=device, dtype=torch.int64)
    starts = torch.arange(batch + 1, device=device, dtype=torch.int32) * window
    qkv = (
        torch.randn(batch * window, 3 * DIM, device=device, generator=gen) * 0.5
    ).bfloat16()
    weights = (torch.randn(3 * DIM, 4, device=device, generator=gen) * 0.5).bfloat16()
    f_a = (
        torch.randn(batch * window, RANK, device=device, generator=gen) * 0.5
    ).bfloat16()
    f_b = (torch.randn(DIM, RANK, device=device, generator=gen) * 0.1).bfloat16()
    beta = torch.randn(batch * window, 1, device=device, generator=gen).bfloat16()
    a_log = torch.randn(1, device=device, generator=gen) * 0.5
    dt_bias = torch.randn(DIM, device=device, generator=gen) * 0.5
    init = torch.full((3, batch, 1, capacity, DIM), -7.0, device=device)
    init[0, :, :, :history_length] = (
        torch.randn(batch, 1, history_length, DIM, device=device, generator=gen) * 0.02
    )
    init[1, :, :, :history_length] = F.normalize(
        torch.randn(batch, 1, history_length, DIM, device=device, generator=gen), dim=-1
    )
    init[2, :, :, :history_length] = 0.7 + 0.25 * torch.rand(
        batch, 1, history_length, DIM, device=device, generator=gen
    )

    def run(state):
        fields = [x.clone() for x in init]
        length = torch.full(
            (batch, 1), history_length, device=device, dtype=torch.int32
        )
        hist = KdaRetainedHistory(*fields, length, pages, pages - 1)
        rows = torch.zeros(
            (batch, window + 3, 3 * DIM), device=device, dtype=torch.bfloat16
        )
        ring = KdaQkvRing(
            rows, torch.full((batch,), 3, device=device, dtype=torch.int32)
        )
        out = torch.empty((batch * window, DIM), device=device, dtype=torch.bfloat16)
        assert window_kernel.fused_verify_window_supported(
            qkv,
            weights,
            ring,
            f_a,
            f_b,
            beta,
            a_log,
            dt_bias,
            state,
            hist,
            starts,
            pages,
            1,
            DIM,
            window,
            -5.0,
        )
        window_kernel.fused_verify_window(
            qkv,
            weights,
            ring,
            f_a,
            f_b,
            beta,
            a_log,
            dt_bias,
            -5.0,
            state,
            hist,
            starts,
            pages,
            1,
            DIM,
            window,
            out,
            None,
        )
        return (out, *fields, rows)

    for got, want in zip(run(wide), run(dense), strict=True):
        _assert_same_bytes(got, want)


def test_oversized_and_malformed_page_pools_reject_cute_verify():
    """Pools with >= 2**31 pages or wrong rank reject CuTe verify and route oversized pools to Triton."""
    window, capacity, history_length = 6, 18, 6
    x = _inputs(4, window, seed=620)
    ref_pool = x["state_pool"][:2].clone()
    ref_conv = x["conv_states"][:2].clone()
    ref_x = dict(
        x,
        state_pool=ref_pool,
        conv_states=ref_conv,
        state_indices=torch.tensor([1, 0, -1, 1], device="cuda", dtype=torch.int32),
    )
    expected = _split(ref_x, capacity, history_length=history_length)

    max_pages = 1 << 31
    physical = ref_pool[1:2].clone()
    physical_before = physical.clone()
    conv_backing = ref_conv[1:2].clone()
    conv_before = conv_backing.clone()
    huge = physical.expand(max_pages, HEADS, DIM, DIM)
    huge_conv = conv_backing.expand(max_pages, *ref_conv.shape[1:])
    huge_x = dict(
        x,
        state_pool=huge,
        conv_states=huge_conv,
        state_indices=torch.tensor(
            [max_pages - 1, 0, -1, 1], device="cuda", dtype=torch.int32
        ),
    )
    records, buffers = make_records(
        huge_x, capacity=capacity, history_length=history_length
    )
    ready_records(huge_x, records)

    scalar = torch.zeros((), device="cuda", dtype=torch.float32)
    assert not recoverssm_kernel._tma_s0_f32_supported(scalar)

    base_args = (
        huge_x["mixed_qkv"],
        huge_x["conv_weights"],
        records.qkv_ring,
        huge_x["f_a_out"],
        huge_x["f_b_weight"],
        huge_x["beta_logits"],
        huge_x["A_log"],
        huge_x["dt_bias"],
    )
    tail_args = (
        records.history,
        huge_x["query_start_loc"],
        huge_x["state_indices"],
        HEADS,
        DIM,
        window,
        huge_x["lower_bound"],
    )
    assert window_kernel.fused_verify_window_supported(
        *base_args, huge[: max_pages - 1], *tail_args
    )
    assert not window_kernel.fused_verify_window_supported(*base_args, huge, *tail_args)
    assert not window_kernel.fused_verify_window_supported(
        *base_args, scalar, *tail_args
    )

    dummy = torch.zeros(1, 4 * window, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    split_head = (
        dummy,
        dummy,
        dummy,
        dummy,
        huge_x["beta_logits"],
        huge_x["A_log"],
        huge_x["dt_bias"],
    )
    split_tail = (
        records.history,
        huge_x["query_start_loc"],
        huge_x["state_indices"],
        window,
        huge_x["lower_bound"],
        dummy,
    )
    assert recoverssm_kernel.recoverssm_verify_supported(
        *split_head, huge[: max_pages - 1], *split_tail
    )
    assert not recoverssm_kernel.recoverssm_verify_supported(
        *split_head, huge, *split_tail
    )
    assert not recoverssm_kernel.recoverssm_verify_supported(
        *split_head, scalar, *split_tail
    )

    out = torch.empty((4 * window, WIDTH), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cannot address"):
        window_kernel.fused_verify_window(
            *base_args,
            huge_x["lower_bound"],
            huge,
            *tail_args[:-1],
            out,
            None,
            _validated=False,
        )

    actual_out = run_verify(huge_x, records, None, prepare=False)
    _assert_matches(huge_x, expected, (actual_out, buffers), capacity, False)
    _assert_same_bytes(physical, physical_before)
    _assert_same_bytes(conv_backing, conv_before)
