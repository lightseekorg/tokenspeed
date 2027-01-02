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

import json
import sys

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_prefill_topk,
    warmup_dsa_prefill_topk,
)
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    _gather_index_k_workspace_kernel,
    _store_throwaway_positions,
    gather_fp8_index_k_workspace,
    gather_index_k_workspace,
    gather_mxfp4_index_k_workspace,
    gather_mxfp4_index_k_workspace_into,
    store_throwaway_positions,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.profiling import start_shape_capture, stop_shape_capture
from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
    query_tile_limit,
    select_prefill_backend,
    serving_candidate_factor,
)
from utils import assert_no_cute_compile, assert_no_triton_compile


def test_invalid_prefill_backend_setting(monkeypatch):
    from tokenspeed_kernel.ops.attention.dsa import validate_prefill_throwaway_backend

    monkeypatch.setenv("TOKENSPEED_THROWAWAY_PRIMSTS", "maybe")
    with pytest.raises(ValueError, match="TOKENSPEED_THROWAWAY_PRIMSTS"):
        validate_prefill_throwaway_backend()


@pytest.mark.parametrize(
    "mxfp4,dtype,rows,keys,enabled",
    [
        (True, torch.bfloat16, 1024, 131072, "primsts"),
        (True, torch.bfloat16, 1024, 262144, "cutedsl"),
        (True, torch.bfloat16, 1024, 524288, "primsts"),
        (True, torch.bfloat16, 2048, 65536, "primsts"),
        (True, torch.bfloat16, 8192, 65536, "primsts"),
        (True, torch.bfloat16, 2048, 262144, "primsts"),
        (True, torch.bfloat16, 1216, 524288, "primsts"),
        (True, torch.bfloat16, 512, 524288, "cutedsl"),
        (False, torch.float32, 1024, 65536, "primsts"),
        (False, torch.float32, 1024, 262144, "primsts"),
        (False, torch.float32, 1024, 524288, "cutedsl"),
        (False, torch.bfloat16, 1024, 131072, "cutedsl"),
    ],
)
def test_prefill_backend_policy(mxfp4, dtype, rows, keys, enabled):
    for opt_in, expected in ((False, "cutedsl"), (True, enabled)):
        assert (
            select_prefill_backend(
                rows, keys, mxfp4=mxfp4, logits_dtype=dtype, enable_primsts=opt_in
            )
            == expected
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)},
    reason="requires Blackwell selective MQA",
)
@pytest.mark.parametrize("mxfp4", [False, True])
def test_kimi_prefill_rejects_mismatched_logits(mxfp4):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
        prepare_kimi_prefill,
    )

    device = "cuda"
    rows, keys = 8, 4096
    width = 64 if mxfp4 else 128
    dtype = torch.uint8 if mxfp4 else torch.float8_e4m3fn
    logits = torch.float32 if mxfp4 else torch.bfloat16
    q = torch.empty((rows, 32, width), device=device, dtype=dtype)
    k = torch.empty((keys, width), device=device, dtype=dtype)
    qs = torch.empty((rows, 32), device=device, dtype=torch.int32) if mxfp4 else None
    ks = (
        torch.empty((keys, 4), device=device, dtype=torch.uint8)
        if mxfp4
        else torch.empty(keys, device=device)
    )
    bounds = torch.zeros(rows, device=device, dtype=torch.int32)
    with pytest.raises(ValueError, match="BF16 logits" if mxfp4 else "FP32 logits"):
        prepare_kimi_prefill(
            q,
            k,
            ks,
            torch.zeros((rows, 32), device=device, dtype=logits),
            bounds,
            bounds,
            torch.empty((rows, 2048), device=device, dtype=torch.int32),
            query_scales=qs,
            logits_dtype=logits,
            enable_pdl=False,
            candidate_max_factor=8,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("in_place", [True, False])
def test_store_throwaway_positions_packed_offsets(in_place):
    ids = torch.tensor(
        [[0, 1, -1, -1], [5, 9, 6, 7], [-1] * 4], device="cuda", dtype=torch.int32
    )
    starts = torch.tensor([0, 5, 10], device="cuda", dtype=torch.int32)
    ends = torch.tensor([2, 10, 10], device="cuda", dtype=torch.int32)
    out = ids if in_place else torch.full_like(ids, -2)
    lens = torch.empty_like(starts)
    store_throwaway_positions(ids, starts, ends, out, lens, enable_pdl=False)
    assert out.tolist() == [[0, 1, -1, -1], [0, 4, 1, 2], [-1] * 4]
    assert lens.tolist() == [2, 4, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_mxfp4_filter_scale_layout_and_visible_range():
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._scales import (
        _prepare_filter_inputs,
        prepare_filter_inputs,
    )

    for rows, keys in ((8, 256), (1025, 16384)):
        src = torch.arange(keys, device="cuda", dtype=torch.int32)
        dst = torch.empty_like(src)
        starts = torch.arange(rows + 1, device="cuda", dtype=torch.int32)[1:]
        spans = torch.tensor(
            [0, 2047, 2048, 2049, 2176, 2177, 4096, 8192],
            dtype=torch.int32,
            device="cuda",
        ).repeat((rows + 7) // 8)[:rows]
        thresholds = torch.full((rows + 1,), 3.5, device="cuda")
        if rows == 8:
            prepare_filter_inputs(dst, src, thresholds, starts, starts + spans, 2048)
        with assert_no_triton_compile(_prepare_filter_inputs):
            prepare_filter_inputs(dst, src, thresholds, starts, starts + spans, 2048)
        assert torch.equal(dst.view(-1, 32, 4), src.view(-1, 4, 32).transpose(1, 2))
        expected = torch.where((spans > 2048) & (spans <= 2176), -torch.inf, 3.5)
        assert torch.equal(thresholds[:rows], expected)
        assert thresholds[rows].item() == 3.5


def test_filter_inputs_reject_incompatible_storage():
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._scales import (
        prepare_filter_inputs,
    )

    src = torch.arange(256, dtype=torch.int32)
    dst = torch.empty_like(src)
    bounds = torch.zeros(8, dtype=torch.int32)
    cutoffs = torch.zeros(8)
    args = dst, src, cutoffs, bounds, bounds
    for slot, invalid in (
        (0, dst[:-1]),
        (0, dst[::2]),
        (1, src.view(-1, 4, 32).transpose(1, 2)),
        (1, src.view(-1, 32, 4)),
        (2, cutoffs[:-1]),
        (3, bounds[::2]),
        (4, bounds[:-1]),
    ):
        with pytest.raises(ValueError):
            prepare_filter_inputs(*args[:slot], invalid, *args[slot + 1 :], 2048)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)},
    reason="requires Blackwell selective MQA",
)
def test_fp8_prefill_tiles_fit_frozen_workspace():
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
        MAX_KEY_ROWS,
        MIN_KEY_ROWS,
        prepare_kimi_prefill,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    for exponent in range((MIN_KEY_ROWS - 1).bit_length(), MAX_KEY_ROWS.bit_length()):
        keys = 1 << exponent
        limit = query_tile_limit(keys, torch.float32, "fp8_scaled", num_sms=num_sms)
        k = torch.empty((keys, 128), device=device, dtype=torch.float8_e4m3fn)
        scales = torch.ones(keys, device=device)
        for power in range(3, (limit - 1).bit_length() + 1):
            rows = min(1 << power, limit)
            plan = prepare_kimi_prefill(
                torch.empty((rows, 32, 128), device=device, dtype=k.dtype),
                k,
                scales,
                torch.ones((rows, 32), device=device),
                torch.zeros(rows, device=device, dtype=torch.int32),
                torch.full((rows,), keys, device=device, dtype=torch.int32),
                torch.empty((rows, 2048), device=device, dtype=torch.int32),
                logits_dtype=torch.float32,
                enable_pdl=False,
                candidate_max_factor=serving_candidate_factor(
                    rows, "fp8_scaled", torch.float32, key_capacity=keys
                ),
            )
            assert plan._candidate_arena.nbytes <= 256 << 20, (keys, rows)


@pytest.mark.parametrize("num_sms", [148, 152, 192])
@pytest.mark.parametrize("rows", [8192, 16384, 24576])
@pytest.mark.parametrize("keys", [65536, 131072, 262144, 524288, 1048576])
@pytest.mark.parametrize(
    "fmt,dtype", [("fp8_scaled", torch.float32), ("mxfp4", torch.bfloat16)]
)
def test_long_query_tiles_fit_frozen_workspace_and_chunked_topk_budget(
    rows, keys, fmt, dtype, num_sms
):
    tile = query_tile_limit(keys, dtype, fmt, num_sms=num_sms)
    assert 0 < tile <= rows and tile % 8 == 0
    if fmt == "mxfp4" and keys > 65536:
        waves = 2 if keys <= 262144 else 1
        assert (tile + 8 * num_sms - 1) // (8 * num_sms) <= waves
    # H32 K2 retains 3/16 of the key pool, at least 8 * 2048 entries.
    # BF16 scores and 16-bit IDs share one word through 64K.
    fp8 = fmt == "fp8_scaled"
    factor = serving_candidate_factor(tile, fmt, dtype, key_capacity=keys)
    if fp8 and keys > 131072:
        factor = min(factor, 10)
    records = min(factor * 2048, max(16384, 3 * keys // 16))
    record_bytes = 4 if not fp8 and keys <= 65536 else 8
    arena = tile * (records + 8) * record_bytes
    assert arena <= 256 << 20
    chunk = (512 << 20) // (keys * dtype.itemsize)
    dense_pair = (2 * keys - chunk) * chunk * dtype.itemsize
    bindings = keys * (132 if fp8 else 68) + tile * (
        8192 + 8 + 32 * (132 if fp8 else 70)
    )
    quantized = rows * 32 * 132 if fp8 else 0
    assert arena + bindings + quantized < dense_pair


@pytest.mark.parametrize("rows", [131, 1025, 8193, 16384, 24576])
def test_kimi_prefill_packed_ranges(rows, tmp_path):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {
        (10, 0),
        (10, 3),
    }:
        pytest.skip("Blackwell selective MQA")
    torch.manual_seed(43)
    device = torch.device("cuda")
    page_size = 64
    keys = 65537 if rows in (131, 1025, 24576) else 8193
    pages = (keys + page_size - 1) // page_size
    payload = torch.randn(pages, page_size, 128, device=device).to(torch.float8_e4m3fn)
    exponents = torch.randint(
        125, 130, (pages, page_size), dtype=torch.int32, device=device
    )
    scale_words = exponents * 0x01010101
    plane = torch.cat(
        (payload.view(torch.uint8).flatten(1), scale_words.view(torch.uint8)), 1
    ).view(-1, 132)
    slots = torch.randperm(pages * page_size, device=device)[:keys]
    # Exercise both projected BF16 queries and FP8 input with per-head scales.
    dtype = torch.bfloat16 if rows == 131 else torch.float8_e4m3fn
    q = torch.randn(rows, 32, 128, device=device).to(dtype)
    q_scales = torch.rand(rows, 32, device=device)
    weights = torch.randn(rows, 32, device=device)
    # Empty, short and long ranges; the second request starts inside the pool.
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    starts[rows // 2 :] = 4097
    ends = torch.cat(
        (
            torch.linspace(0, 4097, rows // 2, device=device),
            torch.linspace(4097, keys, rows - rows // 2, device=device),
        )
    ).int()

    def select(count):
        return dsa_prefill_topk(
            q[:count],
            weights[:count],
            slots,
            starts[:count],
            ends[:count],
            topk=2048,
            logits_dtype=torch.float32,
            softmax_scale=0.25,
            batch_invariant=False,
            q_scales=q_scales[:count] if dtype == torch.float8_e4m3fn else None,
            index_k_cache=plane,
            page_size=page_size,
            slot_order="selection",
            solution="flashinfer_throwaway",
        )

    trace = tmp_path / "shapes.json"
    start_shape_capture()
    try:
        if rows == 131:
            # The first scoring call after startup crosses both a query and a
            # key-capacity bucket that were only prepared, never executed.
            with kernel_warmup(enabled=True):
                warmup_dsa_prefill_topk(
                    q.device, torch.float32, "fp8_scaled", page_size=page_size
                )
            with assert_no_cute_compile(), assert_no_triton_compile(
                _gather_index_k_workspace_kernel, _store_throwaway_positions
            ):
                selected, counts = select(rows)
        else:
            selected, counts = select(rows)
    finally:
        stop_shape_capture(trace)
    records = json.loads(trace.read_text())
    assert records[-1]["kernel_name"] == "flashinfer_throwaway_dsa_prefill_topk"
    with assert_no_cute_compile():
        shorter, _ = select(rows - 1)
    assert shorter.shape == (rows - 1, 2048)
    torch.testing.assert_close(counts, (ends - starts).clamp(max=2048))
    cols = torch.arange(2048, device=device)
    valid = cols < counts[:, None]
    assert torch.equal(selected >= 0, valid)
    assert (selected[~valid] == -1).all()
    assert ((~valid) | (selected < (ends - starts)[:, None])).all()
    ordered = selected.sort(dim=1).values
    assert ((ordered[:, 1:] < 0) | (ordered[:, 1:] != ordered[:, :-1])).all()
    logits_keys = payload.view(-1, 128).float()[slots]
    scales = torch.exp2(exponents.flatten()[slots].float() - 127)
    for row in [rows // 2 - 1, rows - 1]:
        query = q[row].float()
        factors = q_scales[row]
        if dtype == torch.bfloat16:
            amax = query.abs().amax(-1)
            inv = torch.div(torch.full_like(amax, 448.0), amax)
            query = (
                (query * inv[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).float()
            )
            factors = inv.reciprocal()
        dots = (query @ logits_keys.T).relu()
        scores = (dots * (weights[row] * factors * 0.25)[:, None]).sum(0) * scales
        begin, end = starts[row].item(), ends[row].item()
        expected = scores[begin:end].topk(2048).values
        actual = scores[begin:end][selected[row].long()].sort(descending=True).values
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kimi_gather_decodes_scales_and_zeroes_padding():
    page_size = 64
    payload = torch.randint(256, (4, page_size, 128), dtype=torch.uint8, device="cuda")
    # All exponent bit patterns, including zero and infinity, in page order.
    exponents = torch.arange(256, dtype=torch.int32, device="cuda")
    scale_words = exponents * 0x01010101
    pages = torch.cat(
        (payload.flatten(1), scale_words.view(torch.uint8).reshape(4, -1)), dim=1
    )
    slots = torch.randperm(256, device="cuda")

    def check(count, capacity):
        order = slots[:count]
        codes, scales = gather_fp8_index_k_workspace(
            pages, order, page_size=page_size, capacity=capacity
        )
        assert torch.equal(
            codes[:count].view(torch.uint8), payload.flatten(0, 1)[order]
        )
        assert torch.equal(scales[:count].view(torch.int32), exponents[order] << 23)
        assert torch.count_nonzero(codes[count:].view(torch.uint8)) == 0
        assert torch.count_nonzero(scales[count:].view(torch.int32)) == 0

    # Exercise the original packed-word output as well as the FP32 path.
    codes, words = gather_index_k_workspace(
        pages, slots, page_size=page_size, code_bytes=128
    )
    assert torch.equal(words, scale_words[slots])
    assert torch.equal(codes, payload.flatten(0, 1)[slots])
    check(253, 256)
    with assert_no_triton_compile(_gather_index_k_workspace_kernel):
        check(127, 128)
        check(127, 129)
        slots = slots[1:]
        check(125, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kimi_gather_mxfp4_last_page_beyond_int32_byte_offset():
    page_size = 64
    page_bytes = page_size * (64 + 4)
    last_page = (1 << 31) // page_bytes + 1
    if torch.cuda.mem_get_info()[0] < (last_page + 1) * page_bytes + (1 << 29):
        pytest.skip("large-offset gather requires a packed index-K pool above 2 GiB")
    pages = torch.empty((last_page + 1, page_bytes), dtype=torch.uint8, device="cuda")
    first_code = (page_size - 1) * 64
    code = torch.arange(64, dtype=torch.uint8, device="cuda")
    scales = torch.tensor([124, 126, 127, 130], device="cuda", dtype=torch.uint8)
    pages[-1, first_code : first_code + 64] = code
    pages[-1, -4:] = scales
    slots = torch.tensor(
        [(last_page + 1) * page_size - 1], dtype=torch.int32, device="cuda"
    )
    gathered, words = gather_mxfp4_index_k_workspace(
        pages, slots, page_size=page_size, capacity=8
    )
    packed_codes = torch.empty_like(gathered)
    packed_scales = torch.empty_like(words)
    gather_mxfp4_index_k_workspace_into(
        pages, slots, page_size=page_size, codes=packed_codes, scales=packed_scales
    )
    assert torch.equal(packed_codes, gathered)
    assert torch.equal(packed_scales, words)
    assert torch.equal(gathered[0], code)
    assert torch.equal(words[0], scales)
    assert torch.count_nonzero(gathered[1:]) == 0
    assert torch.count_nonzero(words[1:]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("offset,extra", [(0, 0), (1, 0), (0, 1)])
def test_kimi_prepared_gather_handles_partial_pages(offset, extra):
    page_size = 64
    raw = torch.randint(256, (7, 4356), device="cuda", dtype=torch.uint8)
    pages = raw[:, offset : offset + 4352 + extra]
    codes = pages[:, :4096].reshape(-1, 64)
    scales = pages[:, 4096:4352].reshape(-1, 4)
    order = torch.randperm(len(codes), device="cuda")
    for count in (259, 127, 1):
        slots = order[1 : 1 + count]
        dst = torch.full((count + 3, 64), 255, device="cuda", dtype=torch.uint8)
        sf = torch.full((count + 3, 4), 255, device="cuda", dtype=torch.uint8)
        gather_mxfp4_index_k_workspace_into(
            pages, slots, page_size=page_size, codes=dst, scales=sf
        )
        assert torch.equal(dst[:count], codes[slots])
        assert torch.equal(sf[:count], scales[slots])
        assert not dst[count:].any() and not sf[count:].any()


def test_dispatch_bypass_only_records_metadata(tmp_path):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import MAX_KEY_ROWS
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
        record_prefill_dispatch,
    )

    (tmp_path / "collect").touch()
    record_prefill_dispatch(
        str(tmp_path),
        "deep_gemm_dsa_prefill_topk",
        torch.tensor([MAX_KEY_ROWS + 1]),
        1,
        MAX_KEY_ROWS + 1,
    )
    record = json.loads(next(tmp_path.glob("*.dispatch")).read_text())
    assert record["route"] == "workspace_capacity" and record["rows"] == 1
    assert not list(tmp_path.glob("*.pt"))


def _exercise_request_recovery(rank, folder):
    from pathlib import Path

    import torch.distributed as dist
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
        RequestRecovery,
    )

    root = Path(folder)
    dist.init_process_group(
        "gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=2
    )
    try:
        for layer, split in ((0, True), (1, True), (2, False)):
            call = RequestRecovery(
                root, {0: "severe", 8: "mild"}, layer, rank, 2, dist.group.WORLD, split
            )
            binding = object()
            q = torch.tensor([[11], [23]])
            k = torch.tensor([11] * 8 + [23] * 8)
            for tile in (0, 1):
                # Each logical request contributes one row in each rank-local tile.
                # In sharded mode: severe 2+2, mild 1+2. Replicas count once.
                counts = torch.tensor([-1, 7 if (rank or tile == 0) else 2048])
                q[0, 0] = 11 + tile
                call.add(
                    q,
                    k,
                    k,
                    q,
                    q if layer == 0 else None,
                    torch.tensor([0, 8]),
                    torch.tensor([8, 16]),
                    counts,
                    counts < 2048,
                    binding=binding,
                )
            k.zero_()
            q.zero_()
            call.finish()
    finally:
        dist.destroy_process_group()


def test_severe_recovery_is_per_request_and_call_across_tp(tmp_path):
    torch.multiprocessing.spawn(
        _exercise_request_recovery, args=(str(tmp_path),), nprocs=2
    )
    events = [
        json.loads(line)
        for p in tmp_path.glob("*.cases")
        for line in p.read_text().splitlines()
    ]
    assert len(events) == 6
    sealed = [e for e in events if e["severe"]]
    assert [(e["layer"], e["request_id"], e["fallback_rows"]) for e in sealed] == [
        (0, "severe", 4),
        (1, "severe", 4),
    ]
    mild = [e for e in events if e["request_id"] == "mild"]
    assert [e["fallback_rows"] for e in mild] == [3, 3, 1]
    assert not any(e["samples"] for e in events if not e["severe"])
    files = [name for e in sealed for name in e["samples"]]
    assert len(files) == len(set(files)) == len(list(tmp_path.glob("*.pt"))) == 8
    fp8_files = set(sealed[1]["samples"])
    for name in files:
        saved = torch.load(tmp_path / name, weights_only=True)
        assert saved["case_fallback_rows"] == 4 and saved["request_id"] == "severe"
        value = 11 + saved["original_tile_index"]
        assert saved["q"].tolist() == [[value]]
        if name in fp8_files:
            assert saved["q_scale"] is None
        else:
            assert saved["q_scale"].tolist() == [[value]]
        assert saved["k"].tolist() == [11] * 8
        assert saved["original_tile_starts"].tolist() == [0, 8]
        assert saved["original_tile_ends"].tolist() == [8, 16]
        assert (
            saved["k"].untyped_storage().nbytes()
            == saved["k"].numel() * saved["k"].element_size()
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)},
    reason="requires Blackwell selective MQA",
)
@pytest.mark.parametrize(
    "empty_padding,bind_live", [(False, False), (True, False), (False, True)]
)
def test_kimi_throwaway_recovery_captures_real_rows(tmp_path, empty_padding, bind_live):
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
        prepare_kimi_prefill,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._launch import (
        PrefillPlan,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk.diagnostics import (
        observe_requests,
        run_with_diagnostics,
    )

    (tmp_path / "collect").touch()
    rows, keys, live_rows = 16, 65536, 5 if bind_live else 13
    query = torch.ones(rows, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    key = torch.ones(keys, 128, device="cuda").to(query.dtype)
    weights = torch.ones(rows, 32, device="cuda")
    scale = torch.ones(keys, device="cuda")
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    ends = torch.full_like(starts, keys)
    indices = torch.empty(rows, 2048, device="cuda", dtype=torch.int32)
    if empty_padding:
        starts[live_rows:] = keys
    args = query, key, scale, weights, starts, ends
    plan = prepare_kimi_prefill(
        *args,
        indices,
        logits_dtype=weights.dtype,
        enable_pdl=False,
        candidate_max_factor=4
    )

    # A copied query during preparation would leave the caller's tensor unbound.
    with pytest.raises(ValueError, match="did not bind the live query tensor"):
        PrefillPlan(plan, (query.clone(), None, weights, starts, ends, indices))

    inputs = None
    if bind_live:
        inputs = query, None, weights, starts, ends, indices
        plan = PrefillPlan(plan, inputs)
        indices.fill_(-2)
    with observe_requests(
        tmp_path, {0: "req"}, 0, rank=0, size=1, group=None, split=False
    ):
        run_with_diagnostics(
            plan,
            *args,
            live_rows=live_rows,
            live_keys=keys,
            directory=str(tmp_path),
            inputs=inputs
        )
    if bind_live:
        assert torch.all(indices[live_rows:] == -2)
    row = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert row["reasons"] == {"bank_overflow": live_rows, "too_few_candidates": 0}
    assert row["padding_recovery_rows"] == (
        0 if empty_padding or bind_live else rows - live_rows
    )
    assert row["k4_tasks"] == (2 if bind_live else 4)
    case = json.loads(next(tmp_path.glob("*.cases")).read_text())
    assert case["severe"] and case["fallback_rows"] == live_rows
    captured = torch.load(tmp_path / case["samples"][0], weights_only=True)
    assert torch.equal(captured["fallback_rows"], torch.arange(live_rows))
    assert len(captured["q"]) == live_rows and captured["original_tile_rows"] == rows
    assert captured["original_live_tile_rows"] == live_rows
    assert captured["original_padding_bounds"] == (keys if empty_padding else 0, keys)
    live = indices[:live_rows]
    assert torch.all((live >= 0) & (live < keys))
    assert (live.sort(dim=1).values.diff(dim=1) > 0).all()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)},
    reason="requires Blackwell selective MQA",
)
@pytest.mark.parametrize("backend", ["cutedsl", "primsts"])
@pytest.mark.parametrize(
    "fmt,capacity,keys",
    [
        ("fp8_scaled", 1024, 131072),
        ("mxfp4", 1024, 131072),
        ("mxfp4", 2048, 65536),
        ("mxfp4", 2048, 8192),
        ("mxfp4", 2048, 8320),
    ],
)
def test_prefill_plan_reuses_capacity_for_live_rows(
    monkeypatch, fmt, capacity, keys, backend
):
    # The installed FlashInfer can lack the experimental selective top-k package.
    monkeypatch.setitem(sys.modules, "flashinfer.experimental.attn_scores", None)
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
        prepare_kimi_prefill,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._launch import (
        PrefillPlan,
    )

    monkeypatch.setenv(
        "TOKENSPEED_THROWAWAY_PRIMSTS", "1" if backend == "primsts" else "0"
    )
    topk = 2048
    device = "cuda"
    if fmt == "mxfp4":
        q = torch.full((capacity, 32, 64), 0x22, device=device, dtype=torch.uint8)
        k = torch.full((keys, 64), 0xAA, device=device, dtype=torch.uint8)
        k[:topk].fill_(0x22)
        qs = torch.full((capacity, 32), 0x7F7F7F7F, device=device, dtype=torch.int32)
        ks = torch.full((keys, 4), 127, device=device, dtype=torch.uint8)
        dtype = torch.bfloat16
    else:
        q = torch.ones(capacity, 32, 128, device=device).to(torch.float8_e4m3fn)
        k = torch.full((keys, 128), -1.0, device=device)
        k[:topk].fill_(1)
        k = k.to(q.dtype)
        qs = None
        ks = torch.ones(keys, device=device)
        dtype = torch.float32
    weights = torch.ones(capacity, 32, device=device, dtype=dtype)
    starts = torch.zeros(capacity, device=device, dtype=torch.int32)
    ends = torch.full_like(starts, keys)
    if keys == 65536:
        ends[::2] = topk + 2
    out = torch.empty((capacity, topk), device=device, dtype=torch.int32)
    prepared = prepare_kimi_prefill(
        q,
        k,
        ks,
        weights,
        starts,
        ends,
        out,
        query_scales=qs,
        logits_dtype=dtype,
        enable_pdl=False,
        candidate_max_factor=serving_candidate_factor(
            capacity, fmt, dtype, key_capacity=keys
        ),
    )
    full = q, qs, weights, starts, ends, out
    plan = PrefillPlan(prepared, full)
    assert plan.resolved_backend == backend
    for slot, tensor in enumerate(full[1:], start=1):
        if tensor is not None:
            with pytest.raises(ValueError):
                plan.run(
                    (*full[:slot], tensor[:-1], *full[slot + 1 :]), live_rows=capacity
                )
    with pytest.raises(ValueError, match="top-k"):
        plan.run((*full[:-1], out[:, :-1]), live_rows=capacity)
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._scales import (
        _prepare_filter_inputs,
    )

    expected = torch.arange(topk, device=device, dtype=torch.int32)
    plan.run(full, live_rows=capacity)
    with assert_no_cute_compile(), assert_no_triton_compile(_prepare_filter_inputs):
        for live in (capacity, 1, 8, 9, 513, 31, 32, 33, capacity):
            padded = (live + 7) // 8 * 8
            # Leave visible keys on inactive rows so an oversized grid is observable.
            result = torch.full_like(out, -2)
            inputs = tuple(
                x[:padded] if x is not None else None
                for x in (q, qs, weights, starts, ends)
            ) + (result if live % 2 else result[:live],)
            plan.run(inputs, live_rows=live)
            assert torch.equal(result[:live].sort(1).values, expected.expand(live, -1))
            assert torch.all(result[live:] == -2)


@pytest.mark.parametrize(
    "rows,workspace_keys,span",
    [
        (33, 5001, 4000),
        (513, 131073, 65536),
        (1025, 131073, 65536),
        (8201, 32769, 4000),
        (2049, 131072, 65536),
        (2433, 131072, 65536),
        (1031, 102400, 98304),
        (2441, 196608, 188416),
        (2432, 262144, 253952),
        (2049, 16384, 2050),
        (1217, 524288, 262144),
        (1024, 131072, 65536),
        (1024, 524288, 131072),
    ],
)
def test_mxfp4_selective_prefill_matches_native_bf16_scores(
    rows, workspace_keys, span, tmp_path
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {
        (10, 0),
        (10, 3),
    }:
        pytest.skip("Blackwell MXFP4 selective MQA")
    import deep_gemm
    from tokenspeed_kernel.ops.attention.dsa import dsa_quantize_index_query_mxfp4
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        gather_mxfp4_index_k_workspace,
    )

    pages, page = 83, 64
    device = "cuda"
    q, qs = dsa_quantize_index_query_mxfp4(
        torch.randn(rows, 32, 128, device=device, dtype=torch.bfloat16)
    )
    k, ks = dsa_quantize_index_query_mxfp4(
        torch.randn(pages * page, 1, 128, device=device, dtype=torch.bfloat16)
    )
    plane = torch.cat(
        (k.reshape(pages, -1), ks.view(torch.uint8).reshape(pages, -1)), dim=1
    )
    slots = torch.randint(pages * page, (workspace_keys,), device=device)
    codes, scales = gather_mxfp4_index_k_workspace(
        plane, slots, page_size=page, capacity=1 << (workspace_keys - 1).bit_length()
    )
    assert torch.equal(codes[: len(slots)], k[slots, 0])
    assert torch.equal(scales[: len(slots)].view(torch.int32), ks[slots])
    assert not codes[len(slots) :].any() and not scales[len(slots) :].any()
    weights = torch.randn(rows, 32, device=device, dtype=torch.bfloat16)
    starts = torch.arange(rows, dtype=torch.int32, device=device) * 2
    ends = starts + span
    start_shape_capture()
    try:
        import sys

        from tokenspeed_kernel.ops.attention.dsa import (
            dsa_prefill_workspaces,
        )
        from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk import (
            prepare_kimi_prefill,
        )

        def select_live_weights(span):
            return dsa_prefill_topk(
                q[span],
                weights[span],
                slots,
                starts[span],
                ends[span],
                topk=2048,
                q_scales=qs[span],
                logits_dtype=torch.bfloat16,
                index_k_format="mxfp4",
                solution="flashinfer_throwaway",
                batch_invariant=False,
                slot_order="selection",
                index_k_cache=plane.reshape(-1, 68),
                page_size=page,
                softmax_scale=1.0,
                candidate_lens_cpu=(ends[span] - starts[span]).cpu(),
            )

        plans = 0

        def count_preparations(frame, event, arg):
            nonlocal plans
            if event == "call" and frame.f_code is prepare_kimi_prefill.__code__:
                plans += 1

        profiler = sys.getprofile()
        with dsa_prefill_workspaces(enabled=True):
            try:
                sys.setprofile(count_preparations)
                if rows == 1024:
                    original = qs
                    qs = qs.t().contiguous().t()
                    with pytest.raises(
                        ValueError, match="query scales must be contiguous"
                    ):
                        select_live_weights(slice(None))
                    qs = original
                previous, _ = select_live_weights(slice(None))
                saved = previous.clone()
                q, qs = dsa_quantize_index_query_mxfp4(
                    torch.randn(rows, 32, 128, device=device, dtype=torch.bfloat16)
                )
                weights = -weights
                starts, ends = starts.clone(), ends.clone()
                selected, lengths = select_live_weights(slice(None))
                assert torch.equal(previous, saved)
            finally:
                sys.setprofile(profiler)
        assert plans == 1
        assert not torch.equal(previous.sort(1).values, selected.sort(1).values)
    finally:
        stop_shape_capture(tmp_path / "trace.json")
    assert (
        json.loads((tmp_path / "trace.json").read_text())[-1]["kernel_name"]
        == "flashinfer_throwaway_dsa_prefill_topk_mxfp4"
    )
    logits = deep_gemm.fp8_fp4_mqa_logits(
        (q.view(torch.int8), qs),
        (
            codes[: len(slots)].view(torch.int8),
            scales[: len(slots)].view(torch.int32).flatten(),
        ),
        weights,
        starts,
        ends,
        max_seqlen_k=span,
    )
    assert logits.dtype == torch.bfloat16
    offsets = selected.long()
    assert (lengths == 2048).all() and (offsets >= 0).all() and (offsets < span).all()
    assert (offsets.sort(1).values.diff(dim=1) != 0).all()
    torch.testing.assert_close(
        logits.gather(1, offsets).sort(1, descending=True).values,
        logits.topk(2048).values,
        atol=0,
        rtol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bind_mxfp4_query_workspace_refreshes_padding_and_large_strides():
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _bind_mxfp4_index_queries,
        bind_mxfp4_index_queries,
    )

    device = "cuda"
    tile, heads, width = 256, 32, 64
    qbuf = torch.empty((tile, heads, width), device=device, dtype=torch.uint8)
    sfbuf = torch.empty((tile, heads), device=device, dtype=torch.int32)
    wbuf = torch.empty((tile, heads), device=device, dtype=torch.bfloat16)
    abuf = torch.empty(tile, device=device, dtype=torch.int32)
    bbuf = torch.empty_like(abuf)
    outputs = (qbuf, sfbuf, wbuf, abuf, bbuf)

    def check(q):
        rows = len(q)
        sf = torch.arange(rows * heads, device=device, dtype=torch.int32).reshape(
            rows, heads
        )
        w = sf.to(torch.bfloat16)
        ends = torch.arange(rows, device=device, dtype=torch.int32) + 2020
        starts = torch.arange(2 * rows, device=device, dtype=torch.int32)[1::2] // 8
        bind_mxfp4_index_queries(
            q, sf, w, starts, ends, outputs=outputs, enable_pdl=False
        )
        for live, padded in ((q, qbuf), (sf, sfbuf), (w, wbuf)):
            assert torch.equal(live, padded[:rows]) and not torch.count_nonzero(
                padded[rows:]
            )
        assert torch.equal(abuf[:rows], starts) and torch.equal(bbuf[:rows], ends)
        assert (abuf[rows:] == ends[-1]).all() and (bbuf[rows:] == ends[-1]).all()

    q = (
        torch.arange(tile * heads * width, device=device, dtype=torch.int32)
        .to(torch.uint8)
        .view(tile, heads, width)
    )
    check(q[:95])
    with assert_no_triton_compile(_bind_mxfp4_index_queries):
        check(q[:173])
        check(q[:101])

    # The second row starts more than 2 GiB into this byte tensor; only
    # two rows of storage are read or initialized.
    stride = (1 << 31) + 64
    raw = torch.empty(stride + heads * width, device=device, dtype=torch.uint8)
    far = raw.as_strided((2, heads, width), (stride, width, 1))
    far[0].fill_(3)
    far[1].fill_(97)
    check(far)


@pytest.mark.parametrize(
    "rows,keys", [(8192, 32768), (513, 131072), (1024, 131072), (24, 2097216)]
)
def test_kimi_fp8_prefill_reuses_scratch_across_packed_ranges(rows, keys):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {
        (10, 0),
        (10, 3),
    }:
        pytest.skip("requires Blackwell selective MQA")

    from tokenspeed_kernel.ops.attention.dsa import dsa_prefill_workspaces

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(19)
    codes = torch.randn(keys, 128, device=device).to(torch.float8_e4m3fn)
    pages = torch.cat(
        (
            codes.view(torch.uint8).view(-1, 64 * 128),
            torch.full((keys // 64, 256), 127, device=device, dtype=torch.uint8),
        ),
        dim=1,
    )
    slots = torch.arange(keys, dtype=torch.int64, device=device)
    q = torch.randn(rows, 32, 128, device=device)
    weights = torch.randn(rows, 32, device=device)
    starts = torch.zeros(rows, device=device, dtype=torch.int32)
    span = min(65536, keys // 2)
    starts[rows // 2 :] = keys - span
    ends = starts + span
    with kernel_warmup(enabled=True):
        warmup_dsa_prefill_topk(device, torch.float32, "fp8_scaled", page_size=64)
    with dsa_prefill_workspaces(enabled=True), assert_no_cute_compile():
        for live in (rows, rows - 9, rows):
            values = q[:live].to(torch.float8_e4m3fn)
            scales = torch.rand((live, 32), device=device)
            ids, lens = dsa_prefill_topk(
                values,
                weights[:live],
                slots,
                starts[:live],
                ends[:live],
                topk=2048,
                logits_dtype=torch.float32,
                softmax_scale=1.0,
                batch_invariant=False,
                q_scales=scales,
                index_k_cache=pages.view(-1, 132),
                page_size=64,
                slot_order="selection",
                solution="flashinfer_throwaway",
            )
            assert torch.all(lens == 2048)
            assert torch.all((ids >= 0) & (ids < (ends - starts)[:live, None]))
            assert torch.all(ids.sort(1).values.diff(dim=1) > 0)
            for row in (0, rows // 2, live - 1):
                lo, hi = int(starts[row]), int(ends[row])
                dots = (values[row].float() @ codes[lo:hi].float().T).relu()
                scores = (dots * (weights[row] * scales[row])[:, None]).sum(0)
                observed = scores[ids[row].long()].sort(descending=True).values
                torch.testing.assert_close(
                    observed, scores.topk(2048).values, atol=2e-5, rtol=2e-6
                )
            q.neg_()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tile", [2368, 2432])
def test_aligned_mixed_prefill_keeps_long_run_in_one_tile(tile):
    from tokenspeed_kernel.ops.attention.dsa.flashinfer_throwaway import (
        _aligned_query_rows,
    )

    lengths = torch.cat(
        [
            torch.arange(n - m + 1, n + 1, dtype=torch.int32)
            for m, n in [(2048, 16384), (1024, 524288), (4096, 32768), (1024, 65536)]
        ]
    )
    order = _aligned_query_rows(lengths, "cuda", tile=tile, reverse_groups=True).cpu()
    assert torch.equal(order.sort().values, torch.arange(len(lengths)))
    long_rows = (order >= 2048) & (order < 3072)
    assert long_rows[:tile].sum() == 1024
    assert (order.view(-1, 8).diff(dim=1) == 1).all()
    assert (
        _aligned_query_rows(
            torch.cat(
                (lengths[2048:3072], lengths[7168:], lengths[3072:7168], lengths[:2048])
            ),
            "cuda",
            tile=tile,
            reverse_groups=True,
        )
        is None
    )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in {(10, 0), (10, 3)},
    reason="requires Blackwell selective MQA",
)
def test_mxfp4_prefill_groups_share_storage_and_reuse_plans():
    from tokenspeed_kernel.ops.attention.dsa import dsa_prefill_workspaces
    from tokenspeed_kernel.ops.attention.dsa.flashinfer_throwaway import (
        _forward_workspace,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    q = torch.full((16, 32, 64), 0x22, device=device, dtype=torch.uint8)
    scales = torch.full((16, 32), 0x7F7F7F7F, device=device, dtype=torch.int32)
    weights = torch.ones((16, 32), device=device, dtype=torch.bfloat16)
    slots = torch.arange(8192, device=device)
    pages = torch.full((128, 64 * 68), 127, dtype=torch.uint8, device=device)
    ids = torch.empty((16, 2048), dtype=torch.int32, device=device)
    lens = torch.empty(16, dtype=torch.int32, device=device)

    def score(keys, start):
        pages[:, :4096].fill_(0xAA)
        pages[start // 64 : (start + 2048) // 64, :4096].fill_(0x22)
        owner = _forward_workspace(q, keys, 2048, weights.dtype)
        owner.select(
            q,
            scales,
            weights,
            torch.zeros_like(lens),
            torch.full_like(lens, keys),
            pages,
            slots[:keys],
            64,
            ids,
            lens,
        )
        assert (lens == 2048).all()
        expected = torch.arange(start, start + 2048, device=device)
        assert torch.equal(ids.sort(1).values, expected.expand_as(ids))
        return owner

    with dsa_prefill_workspaces(enabled=True):
        large = score(8192, 6144)
        small = score(4096, 0)
        large_plan, small_plan = large.plan, small.plan
        assert large_plan is not small_plan
        assert large.k.data_ptr() == small.k.data_ptr()
        assert large.k_scales.data_ptr() == small.k_scales.data_ptr()
        assert (
            large_plan._candidate_arena.data_ptr()
            == small_plan._candidate_arena.data_ptr()
        )
        assert score(8192, 2048).plan is large_plan
        assert score(4096, 2048).plan is small_plan
    with dsa_prefill_workspaces(enabled=True):
        assert score(4096, 0).plan is not small_plan


@pytest.mark.parametrize("primsts", ["0", "1"])
@pytest.mark.parametrize(
    "histories",
    [
        (65536, 131072, 98304),
        (65537, 131135, 98304),
        (65663, 131073, 98304),
        (393216, 196608, 65536),
        (524288, 524288, 16384),
        (524352, 131072, 16384),
        (1048640, 4096, 8192),
        (2097216, 4096, 8192),
    ],
)
def test_packed_mxfp4_causal_runs_rebind_keys(monkeypatch, primsts, histories):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in {
        (10, 0),
        (10, 3),
    }:
        pytest.skip("Blackwell MXFP4 selective MQA")
    import deep_gemm
    from tokenspeed_kernel.ops.attention.dsa import (
        dsa_prefill_workspaces,
        dsa_quantize_index_query_mxfp4,
    )
    from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
        _bind_mxfp4_index_queries,
        _store_throwaway_positions,
    )

    monkeypatch.setenv("TOKENSPEED_THROWAWAY_PRIMSTS", primsts)
    torch.manual_seed(133)
    counts = (901, 789, 891)
    rows, keys = sum(counts), sum(histories)
    width = max(histories)
    slots = torch.arange(keys, dtype=torch.int64, device="cuda")
    q, qs = dsa_quantize_index_query_mxfp4(
        torch.randn(rows, 32, 128, dtype=torch.bfloat16, device="cuda")
    )
    weights = torch.randn(rows, 32, device="cuda", dtype=torch.bfloat16)

    def quantize_keys():
        return dsa_quantize_index_query_mxfp4(
            torch.randn(keys, 1, 128, dtype=torch.bfloat16, device="cuda")
        )

    def check(counts, k, ks):
        lengths = torch.cat(
            [
                torch.arange(history - count + 1, history + 1, dtype=torch.int32)
                for count, history in zip(counts, histories, strict=True)
            ]
        )
        bases = torch.tensor(histories, dtype=torch.int32).cumsum(0) - torch.tensor(
            histories
        )
        starts = bases.repeat_interleave(torch.tensor(counts)).int().cuda()
        ends = starts + lengths.cuda()

        plane = torch.cat(
            (k.reshape(-1, 64 * 64), ks.view(torch.uint8).reshape(-1, 64 * 4)), 1
        )
        ids, lens = dsa_prefill_topk(
            q,
            weights,
            slots,
            starts,
            ends,
            topk=2048,
            q_scales=qs,
            logits_dtype=torch.bfloat16,
            index_k_format="mxfp4",
            solution="flashinfer_throwaway",
            batch_invariant=False,
            slot_order="selection",
            index_k_cache=plane.view(-1, 68),
            page_size=64,
            softmax_scale=1.0,
            candidate_lens_cpu=lengths,
        )
        assert (lens == 2048).all()
        assert ((ids >= 0) & (ids < lengths.cuda()[:, None])).all()
        assert (ids.sort(1).values.diff(dim=1) != 0).all()
        for begin in range(0, rows, 512):
            span = slice(begin, begin + 512)
            logits = deep_gemm.fp8_fp4_mqa_logits(
                (q[span].view(torch.int8), qs[span]),
                (k[:, 0].view(torch.int8), ks.flatten()),
                weights[span],
                starts[span],
                ends[span],
                max_seqlen_k=width,
            )[:, :width]
            logits.masked_fill_(
                torch.arange(width, device="cuda")[None, :]
                >= lengths[span].cuda()[:, None],
                -torch.inf,
            )
            scores = logits.gather(1, ids[span].long()).sort(1, descending=True).values
            torch.testing.assert_close(scores, logits.topk(2048).values, rtol=0, atol=0)

    with dsa_prefill_workspaces(enabled=True):
        packed = quantize_keys()
        if keys > 1 << 21 and primsts == "0":
            with kernel_warmup(enabled=True):
                warmup_dsa_prefill_topk(q.device, torch.bfloat16, "mxfp4", page_size=64)
            with assert_no_cute_compile():
                check(counts, *packed)
        else:
            check(counts, *packed)
        packed = quantize_keys()
        with assert_no_triton_compile(
            _bind_mxfp4_index_queries, _store_throwaway_positions
        ), assert_no_cute_compile():
            check(counts[::-1], *packed)
