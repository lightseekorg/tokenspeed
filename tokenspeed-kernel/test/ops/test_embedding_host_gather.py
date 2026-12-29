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

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import quantize_fp8_ue8m0_groups
from tokenspeed_kernel.ops.embedding import host_gather, triton_host_gather
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile


def test_cpu_uint8_row_gather_masks_invalid_ids():
    table = torch.arange(20 * 8, dtype=torch.uint8).reshape(20, 8)
    indices = torch.tensor([[0, 3, -1, 19, 20]])
    out = host_gather.uint8_row_gather(table, indices, None)
    expected = table[indices.clamp(0, 19)]
    expected[indices < 0] = 0
    expected[indices >= 20] = 0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_host_uint8_row_gather_matches_index():
    table = torch.arange(32 * 64, dtype=torch.uint8).reshape(32, 64)
    if torch.cuda.is_available():
        table = table.pin_memory()
    indices = torch.tensor([0, 7, 31, -1, 32], device="cuda:0")
    out = host_gather.uint8_row_gather(table, indices, None)
    expected = torch.zeros(5, 64, dtype=torch.uint8, device="cuda:0")
    expected[0] = table[0]
    expected[1] = table[7]
    expected[2] = table[31]
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=0, atol=0)


def _mxfp8_table(rows: int, dim: int, generator: torch.Generator) -> torch.Tensor:
    """Packed [codes | scales] rows; scales span blocks under the 1e-4 amax floor.

    Row 0 has zero codes. With three or more rows, row 1 puts exponent byte 0
    (2^-127) under nonzero codes of both signs, and row 2 has exponent byte 1
    in its first block. These values, at most 448 * 2^-126, sit far below the
    1e-4 amax floor, so the gather and the BF16 path must both turn them into
    the same signed zero codes and the floor exponent.
    """
    codes = torch.randint(0, 256, (rows, dim), dtype=torch.uint8, generator=generator)
    # 0x7F/0xFF are E4M3 NaN.
    codes[(codes & 0x7F) == 0x7F] = 0
    scales = torch.randint(
        95, 135, (rows, dim // 32), dtype=torch.uint8, generator=generator
    )
    codes[0] = 0
    if rows > 2:
        # 1, -1, the smallest subnormals and +-448, then random nonzero codes.
        codes[1, :6] = torch.tensor([0x38, 0xB8, 0x01, 0x81, 0x7E, 0xFE])
        codes[1][codes[1] == 0] = 0x40
        scales[1] = 0
        scales[2, 0] = 1
    return torch.cat([codes, scales], dim=1)


def _quantized_rows(table: torch.Tensor, indices: torch.Tensor):
    """Reference: the BF16 path the MXFP8 rows replace.

    Dequantize as the Engram embedding does (torch's E8M0, so byte 0 is
    2^-127), round to BF16, then quantize as the 1x32 UE8M0 activation
    quantizer does (1e-4 amax floor, ceil exponent of amax * (1 / 448)).
    """
    dim = table.shape[1] // 33 * 32
    ids = indices.cpu().long()
    valid = (ids >= 0) & (ids < table.shape[0])
    rows = table[ids.clamp(0, table.shape[0] - 1)].masked_fill(~valid[..., None], 0)
    codes = rows[..., :dim].view(torch.float8_e4m3fn).float()
    scales = rows[..., dim:].view(torch.float8_e8m0fnu).float()
    values = (codes.unflatten(-1, (-1, 32)) * scales[..., None]).bfloat16().float()
    quantized, exponent = quantize_fp8_ue8m0_groups(
        values.flatten(-2), 32, min_amax=1e-4
    )
    tokens = ids.shape[0]
    return quantized.view(torch.uint8).reshape(tokens, -1), exponent.to(
        torch.uint8
    ).reshape(tokens, -1)


def _scales_as(scales: torch.Tensor, scale_layout: str) -> torch.Tensor:
    """Reference canonical uint8 [tokens, K / 32] scales in ``scale_layout``.

    Packed words hold four group exponents each, little-endian, MN-major with
    the token count padded to four, as ``fp8_projection`` reads them.
    """
    if scale_layout == "canonical":
        return scales
    tokens, groups = scales.shape
    words = scales.to(torch.int32).reshape(tokens, groups // 4, 4)
    packed = words[..., 0] | words[..., 1] << 8 | words[..., 2] << 16
    packed |= words[..., 3] << 24
    stride = (tokens + 3) // 4 * 4
    out = torch.zeros(groups // 4 * stride, dtype=torch.int32)
    out = out.as_strided((tokens, groups // 4), (1, stride))
    out.copy_(packed)
    return out


def _assert_scales(actual: torch.Tensor, expected: torch.Tensor, scale_layout: str):
    """Compare gathered scales with canonical reference bytes and layout."""
    reference = _scales_as(expected, scale_layout)
    assert actual.dtype == reference.dtype and actual.shape == reference.shape
    assert actual.stride() == reference.stride()
    assert torch.equal(actual.cpu(), reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
@pytest.mark.parametrize("dim", [64, 256])
def test_cuda_mxfp8_row_gather_matches_quantized_dequant(
    index_dtype, scale_layout, dim
):
    """Verify unsorted MXFP8 gather matches quantized dequant across layouts."""
    # D = 64 puts two lookups' exponents in one packed word.
    generator = torch.Generator().manual_seed(0)
    table = _mxfp8_table(40, dim, generator).pin_memory()
    ids = torch.randint(0, 40, (5, 3, 4), generator=generator)
    ids[0, 1, 0], ids[2, 1, 3], ids[4, 1, 1] = -1, 40, 0
    # Rows 1 and 2 hold exponent bytes 0 and 1; gather them whatever the draw.
    ids[1, 1, 0], ids[3, 1, 2] = 1, 2
    # A layer's slice of [tokens, layers, columns] ids: not contiguous.
    indices = ids.to(device="cuda:0", dtype=index_dtype)[:, 1]
    codes, scales = host_gather.mxfp8_row_gather(
        table, indices, None, None, scale_layout=scale_layout
    )
    expected_codes, expected_scales = _quantized_rows(table, indices)
    assert codes.shape == (5, 4 * dim) and codes.dtype == torch.float8_e4m3fn
    assert torch.equal(codes.view(torch.uint8).cpu(), expected_codes)
    _assert_scales(scales, expected_scales, scale_layout)
    # Most rows are re-scaled, not copied: the same values, new codes.
    assert not torch.equal(expected_scales, table[ids[:, 1].clamp(0, 39), dim:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_mxfp8_row_gather_writes_packed_scales_at_the_given_stride():
    """Verify packed gather respects a caller's wider scale word stride."""
    # A caller's packed buffer may space its word columns wider than the
    # token count needs; the gather writes at that stride and nowhere else.
    generator = torch.Generator().manual_seed(6)
    table = _mxfp8_table(40, 256, generator).pin_memory()
    indices = torch.randint(0, 40, (5, 2), generator=generator).cuda()
    codes = torch.empty(5, 512, dtype=torch.float8_e4m3fn, device="cuda:0")
    storage = torch.full((4 * 12,), -1, dtype=torch.int32, device="cuda:0")
    scales = storage.as_strided((5, 4), (1, 12))
    host_gather.mxfp8_row_gather(table, indices, codes, scales, scale_layout="packed")
    expected_codes, expected_scales = _quantized_rows(table, indices)
    assert torch.equal(codes.view(torch.uint8).cpu(), expected_codes)
    assert torch.equal(scales.cpu(), _scales_as(expected_scales, "packed"))
    untouched = storage.view(4, 12)[:, 5:]
    assert torch.equal(untouched, torch.full_like(untouched, -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_mxfp8_row_gather_reads_rows_past_2gib(scale_layout):
    """Verify unsorted MXFP8 gather addresses table rows beyond 2 GiB."""
    # Row offsets are bytes: the last rows of a 2.2 GB table lie past 2^31.
    rows = (1 << 31) // 264 + 2
    table = torch.zeros(rows, 264, dtype=torch.uint8, device="cuda:0")
    tail = _mxfp8_table(3, 256, torch.Generator().manual_seed(1))
    table[-2:] = tail[1:].cuda()
    indices = torch.tensor([[rows - 1, rows - 2]], device="cuda:0")
    codes, scales = host_gather.mxfp8_row_gather(
        table, indices, None, None, scale_layout=scale_layout
    )
    expected_codes, expected_scales = _quantized_rows(tail, torch.tensor([[2, 1]]))
    assert torch.equal(codes.view(torch.uint8).cpu(), expected_codes)
    _assert_scales(scales, expected_scales, scale_layout)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_mxfp8_row_gather_does_not_recompile_per_batch(scale_layout):
    """Verify unsorted MXFP8 gather reuses one binary across batch sizes."""
    # Packed outputs space their word columns by the padded token count.
    table = _mxfp8_table(64, 256, torch.Generator().manual_seed(2)).pin_memory()
    ids = torch.randint(0, 64, (64, 2, 24), device="cuda:0")
    host_gather.mxfp8_row_gather(
        table, ids[:3, 0], None, None, scale_layout=scale_layout
    )
    with assert_no_triton_compile(triton_host_gather._host_mxfp8_row_gather_kernel):
        for tokens in (1, 5, 16, 17, 64):
            host_gather.mxfp8_row_gather(
                table, ids[:tokens, 1], None, None, scale_layout=scale_layout
            )
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
@pytest.mark.parametrize("dim", [64, 256])
def test_cuda_mxfp8_row_gather_sorted_path_matches_with_repeated_ids(
    index_dtype, scale_layout, dim
):
    """Verify sorted duplicate-dedup MXFP8 gather across layouts and widths."""
    # Enough entries to take the sorted path; few table rows so most ids
    # repeat and each run of equal ids is read once and copied to the rest.
    # Packed duplicate copies move exponent bytes within shared words.
    generator = torch.Generator().manual_seed(3)
    table = _mxfp8_table(97, dim, generator).pin_memory()
    columns = 24
    tokens = triton_host_gather._SORT_MIN_ROWS // columns + 3
    ids = torch.randint(0, 97, (tokens, 2, columns), generator=generator)
    ids[0, 1, 0], ids[5, 1, 7], ids[tokens - 1, 1, columns - 1] = -1, 97, -5
    # Invalid run heads must also feed zero/floor rows to duplicate copies.
    ids[1, 1, 0], ids[6, 1, 7], ids[tokens - 2, 1, columns - 1] = -1, 97, -5
    indices = ids.to(device="cuda:0", dtype=index_dtype)[:, 1]
    assert indices.numel() >= triton_host_gather._SORT_MIN_ROWS
    codes, scales = host_gather.mxfp8_row_gather(
        table, indices, None, None, scale_layout=scale_layout
    )
    expected_codes, expected_scales = _quantized_rows(table, indices)
    assert torch.equal(codes.view(torch.uint8).cpu(), expected_codes)
    _assert_scales(scales, expected_scales, scale_layout)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_mxfp8_row_gather_sorted_path_reads_rows_past_2gib(scale_layout):
    """Verify sorted MXFP8 gather widens int32 ids past 2 GiB byte offsets."""
    # The sorted path widens its own id load, so it needs its own far-offset
    # case: enough entries to take it, all on the last two rows of a 2.2 GB
    # table. The duplicate-copy outputs here are small; their row offsets
    # are independent of the large host-table ids. Only int32 ids
    # exercise the widening; an int64 id tensor loads wide already. A guard
    # region of the same size precedes the table, so an offset that wrapped
    # reads its zeros inside the allocation instead of faulting.
    rows = (1 << 31) // 264 + 2
    pool = torch.zeros(2 * rows, 264, dtype=torch.uint8, device="cuda:0")
    table = pool[rows:]
    tail = _mxfp8_table(3, 256, torch.Generator().manual_seed(5))
    table[-2:] = tail[1:].cuda()
    columns = 2
    tokens = triton_host_gather._SORT_MIN_ROWS // columns + 1
    indices = torch.full(
        (tokens, columns), rows - 1, dtype=torch.int32, device="cuda:0"
    )
    indices[::3, 0] = rows - 2
    assert indices.numel() >= triton_host_gather._SORT_MIN_ROWS
    codes, scales = host_gather.mxfp8_row_gather(
        table, indices, None, None, scale_layout=scale_layout
    )
    # Table row rows - 1 holds tail row 2, and rows - 2 holds tail row 1.
    expected_codes, expected_scales = _quantized_rows(tail, indices - (rows - 3))
    assert torch.equal(codes.view(torch.uint8).cpu(), expected_codes)
    _assert_scales(scales, expected_scales, scale_layout)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_mxfp8_row_gather_sorted_path_does_not_recompile_per_batch(scale_layout):
    """Verify sorted MXFP8 gather reuses compiled binaries across batches."""
    table = _mxfp8_table(64, 256, torch.Generator().manual_seed(4)).pin_memory()
    columns = 24
    base = triton_host_gather._SORT_MIN_ROWS // columns + 1
    ids = torch.randint(0, 64, (base + 64, 2, columns), device="cuda:0")
    host_gather.mxfp8_row_gather(
        table, ids[:base, 0], None, None, scale_layout=scale_layout
    )
    with assert_no_triton_compile(
        triton_host_gather._host_mxfp8_row_gather_kernel,
        triton_host_gather._copy_duplicate_rows_kernel,
    ):
        for tokens in (base + 2, base + 17, base + 33, base + 64):
            host_gather.mxfp8_row_gather(
                table, ids[:tokens, 1], None, None, scale_layout=scale_layout
            )
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_host_uint8_row_gather_does_not_recompile_across_tables():
    """Varying row counts and strides must not recompile uint8 gather."""
    small = torch.arange(32 * 64, dtype=torch.uint8).reshape(32, 64).pin_memory()
    padded = (
        torch.arange(37 * 96, dtype=torch.uint8).reshape(37, 96).pin_memory()[:, :64]
    )
    idx = torch.tensor([0, 5, 19, -1, 36], device="cuda:0", dtype=torch.int64)
    host_gather.uint8_row_gather(small, idx[:3], None)
    with assert_no_triton_compile(triton_host_gather._host_uint8_row_gather_kernel):
        out = host_gather.uint8_row_gather(padded, idx, None)
    expected = torch.zeros(5, 64, dtype=torch.uint8, device="cuda:0")
    for slot, row_id in enumerate((0, 5, 19, -1, 36)):
        if 0 <= row_id < 37:
            expected[slot] = padded[row_id]
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_mxfp8_row_gather_warmup_covers_sorted_threshold_and_strides(
    scale_layout,
):
    """Warmup covers sorted, unsorted, and misaligned MXFP8 gather paths.

    Verifies that warming up on a small batch precompiles the unsorted,
    misaligned-slice, and sorted duplicate-fanout kernels with zero
    subsequent Triton compilations.
    """
    generator = torch.Generator().manual_seed(7)
    warm_table = _mxfp8_table(32, 256, generator).pin_memory()
    warm_ids = torch.randint(0, 32, (2, 4), device="cuda:0", dtype=torch.int64)
    with kernel_warmup(enabled=True):
        host_gather.mxfp8_row_gather(
            warm_table, warm_ids, None, None, scale_layout=scale_layout
        )

    small_table = _mxfp8_table(53, 256, generator).pin_memory()
    strided_small = torch.randint(
        0, 53, (5, 3, 6), generator=generator, dtype=torch.int64
    ).to(device="cuda:0")[:, 1]
    # Shift by one int64 element (8 bytes) so ids_ptr/dst_ptr/head_ptr are not
    # 16-byte aligned on the unsorted path.
    odd_small = strided_small[:, 1:]
    assert odd_small.data_ptr() % 16 == 8
    large_cols = 8
    large_tokens = triton_host_gather._SORT_MIN_ROWS // large_cols + 2
    large_ids = torch.randint(
        0, 53, (large_tokens, 2, large_cols), generator=generator, dtype=torch.int64
    ).to(device="cuda:0")[:, 0]

    with assert_no_triton_compile(
        triton_host_gather._host_mxfp8_row_gather_kernel,
        triton_host_gather._copy_duplicate_rows_kernel,
    ):
        small_codes, small_scales = host_gather.mxfp8_row_gather(
            small_table, strided_small, None, None, scale_layout=scale_layout
        )
        odd_codes, odd_scales = host_gather.mxfp8_row_gather(
            small_table, odd_small, None, None, scale_layout=scale_layout
        )
        large_codes, large_scales = host_gather.mxfp8_row_gather(
            small_table, large_ids, None, None, scale_layout=scale_layout
        )
    exp_small_c, exp_small_s = _quantized_rows(small_table, strided_small)
    assert torch.equal(small_codes.view(torch.uint8).cpu(), exp_small_c)
    _assert_scales(small_scales, exp_small_s, scale_layout)
    exp_odd_c, exp_odd_s = _quantized_rows(small_table, odd_small)
    assert torch.equal(odd_codes.view(torch.uint8).cpu(), exp_odd_c)
    _assert_scales(odd_scales, exp_odd_s, scale_layout)
    exp_large_c, exp_large_s = _quantized_rows(small_table, large_ids)
    assert torch.equal(large_codes.view(torch.uint8).cpu(), exp_large_c)
    _assert_scales(large_scales, exp_large_s, scale_layout)


def test_cpu_canonicalize_mxfp8_table_exhaustive_matches_reference():
    """Verify CPU MXFP8 canonicalization across all finite E4M3/E8M0 pairs.

    Checks in-place parity against the reference across exponents 0..245,
    slice-isolation guard rows outside [start_row, end_row), and idempotency.
    """
    # Cover every non-NaN E4M3 byte across every E8M0 exponent whose products
    # stay finite in FP32 (0..245: max 448 * 2^118 < FP32 max), including
    # exponent 0/1 sub-floor rows, signed zeros, and partial slices.
    valid_codes = torch.tensor(
        [b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8
    )
    # Pad to 256 elements (8 groups of 32) per row so every code appears in
    # each exponent row across all finite-product E8M0 scale exponents.
    row_codes = torch.cat([valid_codes, torch.zeros(2, dtype=torch.uint8)])
    exponents = torch.arange(246, dtype=torch.uint8)
    codes = row_codes.unsqueeze(0).expand(246, -1).clone()
    scales = exponents.unsqueeze(1).expand(-1, 8).clone()
    # Add two guard rows outside [start_row, end_row) to verify slice isolation.
    raw = torch.cat([codes, scales], dim=1)
    sentinel = torch.full((2, raw.shape[1]), 0x3C, dtype=torch.uint8)
    table = torch.cat([sentinel[:1], raw, sentinel[1:]], dim=0).contiguous()
    original_ptr = table.data_ptr()

    expected_codes, expected_scales = _quantized_rows(
        raw, torch.arange(raw.shape[0], dtype=torch.int64).unsqueeze(1)
    )
    returned = host_gather.canonicalize_mxfp8_table(
        table, start_row=1, end_row=1 + raw.shape[0], device="cpu"
    )
    assert returned is table
    assert table.data_ptr() == original_ptr
    assert torch.equal(table[0], sentinel[0])
    assert torch.equal(table[-1], sentinel[1])
    assert torch.equal(table[1:-1, :256], expected_codes)
    assert torch.equal(table[1:-1, 256:], expected_scales)

    # Idempotency: a second pass over already-canonical rows is a no-op.
    snapshot = table.clone()
    host_gather.canonicalize_mxfp8_table(
        table, start_row=1, end_row=1 + raw.shape[0], device="cpu"
    )
    assert torch.equal(table, snapshot)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dim", [96, 256])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("sorted_path", [False, True])
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_canonical_mxfp8_row_gather_matches_mxfp8_row_gather(
    dim, index_dtype, sorted_path, scale_layout
):
    """Verify canonical and on-demand MXFP8 gathers match on CUDA.

    Checks bit-for-bit parity across power-of-two and non-power-of-two widths
    (D divisible by 32), unsorted and sorted paths, int32/int64 indices, and
    both scale layouts.
    """
    generator = torch.Generator().manual_seed(11 if sorted_path else 10)
    raw = _mxfp8_table(97, dim, generator).pin_memory()
    canonical = raw.clone().pin_memory()
    ptr = canonical.data_ptr()
    host_gather.canonicalize_mxfp8_table(canonical, device="cuda:0")
    assert canonical.data_ptr() == ptr

    columns = 24
    tokens = (triton_host_gather._SORT_MIN_ROWS // columns + 3) if sorted_path else 7
    ids = torch.randint(0, 97, (tokens, 2, columns), generator=generator)
    ids[0, 1, 0], ids[1, 1, 0], ids[-1, 1, -1] = -1, -1, 97
    ids[2, 1, 3], ids[3, 1, 4], ids[4, 1, 5] = 0, 1, 2
    indices = ids.to(device="cuda:0", dtype=index_dtype)[:, 1]
    assert (indices.numel() >= triton_host_gather._SORT_MIN_ROWS) == sorted_path

    ref_codes, ref_scales = host_gather.mxfp8_row_gather(
        raw, indices, None, None, scale_layout=scale_layout
    )
    got_codes, got_scales = host_gather.canonical_mxfp8_row_gather(
        canonical, indices, None, None, scale_layout=scale_layout
    )
    assert torch.equal(got_codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert got_scales.stride() == ref_scales.stride()
    assert torch.equal(got_scales, ref_scales)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_canonicalize_and_gather_reads_rows_past_2gib(scale_layout):
    """Verify canonicalization and gather work at table offsets past 2 GiB.

    Checks canonicalizing and gathering tail rows beyond 2^31 bytes alongside
    invalid row IDs to catch int32 offset overflow.
    """
    rows = (1 << 31) // 264 + 2
    table = torch.zeros(rows, 264, dtype=torch.uint8, device="cuda:0")
    tail = _mxfp8_table(3, 256, torch.Generator().manual_seed(12))
    table[-2:] = tail[1:].cuda()
    host_gather.canonicalize_mxfp8_table(
        table, start_row=rows - 2, end_row=rows, device="cuda:0"
    )
    indices = torch.tensor([[rows - 1, rows - 2, -1, rows]], device="cuda:0")
    codes, scales = host_gather.canonical_mxfp8_row_gather(
        table, indices, None, None, scale_layout=scale_layout
    )
    expected_codes, expected_scales = _quantized_rows(
        tail, torch.tensor([[2, 1, -1, 3]])
    )
    assert torch.equal(codes.view(torch.uint8).cpu(), expected_codes)
    _assert_scales(scales, expected_scales, scale_layout)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_canonical_mxfp8_does_not_recompile_per_batch(scale_layout):
    """Verify canonicalization and gather reuse compiled Triton kernels.

    Checks that varying canonicalization row ranges and gather batch sizes
    across unsorted and sorted paths trigger no Triton recompilation.
    """
    table = _mxfp8_table(64, 256, torch.Generator().manual_seed(13)).pin_memory()
    padded_storage = torch.zeros(32, 320, dtype=torch.uint8).pin_memory()
    padded_raw = _mxfp8_table(32, 256, torch.Generator().manual_seed(15))
    padded_storage[:, :264].copy_(padded_raw)
    padded_table = padded_storage[:, :264]
    assert padded_table.stride(0) == 320
    host_gather.canonicalize_mxfp8_table(table, start_row=0, end_row=8, device="cuda:0")
    with assert_no_triton_compile(triton_host_gather._canonicalize_mxfp8_table_kernel):
        host_gather.canonicalize_mxfp8_table(
            table, start_row=8, end_row=37, device="cuda:0"
        )
        host_gather.canonicalize_mxfp8_table(
            table, start_row=37, end_row=64, device="cuda:0"
        )
        host_gather.canonicalize_mxfp8_table(
            padded_table, start_row=0, end_row=32, device="cuda:0"
        )
    torch.cuda.synchronize()
    exp_padded_c, exp_padded_s = _quantized_rows(
        padded_raw, torch.arange(32, dtype=torch.int64).unsqueeze(1)
    )
    assert torch.equal(padded_table[:, :256], exp_padded_c)
    assert torch.equal(padded_table[:, 256:], exp_padded_s)

    columns = 24
    base = triton_host_gather._SORT_MIN_ROWS // columns + 1
    ids = torch.randint(0, 64, (base + 32, 2, columns), device="cuda:0")
    for tokens in (3, base):
        host_gather.canonical_mxfp8_row_gather(
            table, ids[:tokens, 0], None, None, scale_layout=scale_layout
        )
    with assert_no_triton_compile(
        triton_host_gather._host_mxfp8_row_gather_kernel,
        triton_host_gather._copy_duplicate_rows_kernel,
    ):
        for tokens in (1, 5, 16, 64, base + 2, base + 17, base + 32):
            host_gather.canonical_mxfp8_row_gather(
                table, ids[:tokens, 1], None, None, scale_layout=scale_layout
            )
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_canonical_mxfp8_zero_ordinary_pool_occupancy(scale_layout):
    """Verify repeated canonicalization and gather leave zero pool growth.

    Checks that active bytes in ordinary CUDA allocator segments
    (segment_pool_id == (0, 0)) return to baseline after each cycle.
    """

    def _ordinary_pool_bytes() -> int:
        return sum(
            seg["active_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg.get("segment_pool_id") == (0, 0)
        )

    table = _mxfp8_table(64, 256, torch.Generator().manual_seed(14)).pin_memory()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = _ordinary_pool_bytes()

    for _ in range(3):
        host_gather.canonicalize_mxfp8_table(table, device="cuda:0")
        ids = torch.randint(0, 64, (16, 24), device="cuda:0")
        codes, scales = host_gather.canonical_mxfp8_row_gather(
            table, ids, None, None, scale_layout=scale_layout
        )
        del ids, codes, scales
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        assert _ordinary_pool_bytes() == baseline


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_layout", ["canonical", "packed"])
def test_cuda_canonical_mxfp8_vectorized_high_exponents_and_unaligned_fallback(
    scale_layout,
):
    """Verify 64-bit, 32-bit, and scalar canonical gathers match reference.

    Checks high-bit UE8M0 exponents (>= 128) across power-of-two widths
    (128 and 256), 8-byte aligned strides, 4-byte aligned strides (including
    contiguous dim=128 rows of 132 bytes and 4-byte-shifted views), odd
    unaligned strides, invalid IDs, and zero serving-time recompilation after
    warmup across all three vector widths.
    """
    generator = torch.Generator().manual_seed(19)
    for dim in (128, 256):
        raw = _mxfp8_table(48, dim, generator)
        # Exercise exponent bytes with MSB set (128..245) alongside sub-floor.
        raw[3:, dim:] = torch.randint(
            128, 246, (45, dim // 32), dtype=torch.uint8, generator=generator
        )
        canonical = raw.clone().pin_memory()
        host_gather.canonicalize_mxfp8_table(canonical, device="cuda:0")
        torch.cuda.synchronize("cuda:0")

        # Build an 8-byte-aligned table (vec_bytes=8), a 4-byte-only-aligned
        # table (vec_bytes=4; contiguous dim=128 has stride 132), and an odd
        # stride table (vec_bytes=0 scalar fallback).
        width = canonical.shape[1]
        aligned8_stride = (width + 7) // 8 * 8
        aligned8_storage = torch.zeros(
            (48, aligned8_stride), dtype=torch.uint8
        ).pin_memory()
        aligned8_storage[:, :width].copy_(canonical)
        aligned8_table = aligned8_storage[:, :width]
        assert aligned8_table.stride(0) % 8 == 0
        # Row-sliced view starts at an 8-byte (not 16-byte) aligned pointer
        # when aligned8_stride % 16 == 8 (dim=128 stride=136, dim=256
        # stride=264), verifying table_ptr is not specialized on 16-byte align.
        shifted8_table = aligned8_table[1:]
        assert shifted8_table.data_ptr() % 8 == 0
        assert shifted8_table.data_ptr() % 16 == 8

        aligned4_stride = width if width % 8 == 4 else width + 4
        aligned4_storage = torch.zeros(
            (48, aligned4_stride), dtype=torch.uint8
        ).pin_memory()
        aligned4_storage[:, :width].copy_(canonical)
        aligned4_table = aligned4_storage[:, :width]
        assert aligned4_table.stride(0) % 8 == 4
        # Row-sliced view starts at a 4-byte (not 8-byte) aligned pointer.
        shifted4_table = aligned4_table[1:]
        assert shifted4_table.data_ptr() % 8 == 4

        odd_storage = torch.zeros((48, width + 1), dtype=torch.uint8).pin_memory()
        odd_storage[:, :width].copy_(canonical)
        odd_table = odd_storage[:, :width]
        assert odd_table.stride(0) % 4 != 0

        warm_ids = torch.randint(0, 48, (2, 4), device="cuda:0", dtype=torch.int64)
        with kernel_warmup(enabled=True):
            host_gather.canonical_mxfp8_row_gather(
                aligned8_table, warm_ids, None, None, scale_layout=scale_layout
            )

        ids = torch.randint(0, 48, (9, 8), generator=generator, dtype=torch.int64)
        ids[0, 0], ids[4, 3], ids[8, 7] = -1, 48, 0
        ids_cuda = ids.to(device="cuda:0")
        shifted_ids = (ids_cuda - 1).clamp(min=-1)
        # Keep one pinned host copy alive across both asynchronous UVA gathers.
        pinned_raw = raw.pin_memory()
        ref_codes, ref_scales = host_gather.mxfp8_row_gather(
            pinned_raw, ids_cuda, None, None, scale_layout=scale_layout
        )
        ref_shifted_codes, ref_shifted_scales = host_gather.mxfp8_row_gather(
            pinned_raw[1:],
            shifted_ids,
            None,
            None,
            scale_layout=scale_layout,
        )
        with assert_no_triton_compile(
            triton_host_gather._host_mxfp8_row_gather_kernel,
            triton_host_gather._copy_duplicate_rows_kernel,
        ):
            vec8_codes, vec8_scales = host_gather.canonical_mxfp8_row_gather(
                aligned8_table, ids_cuda, None, None, scale_layout=scale_layout
            )
            shifted8_codes, shifted8_scales = host_gather.canonical_mxfp8_row_gather(
                shifted8_table, shifted_ids, None, None, scale_layout=scale_layout
            )
            vec4_codes, vec4_scales = host_gather.canonical_mxfp8_row_gather(
                aligned4_table, ids_cuda, None, None, scale_layout=scale_layout
            )
            shifted4_codes, shifted4_scales = host_gather.canonical_mxfp8_row_gather(
                shifted4_table, shifted_ids, None, None, scale_layout=scale_layout
            )
            odd_codes, odd_scales = host_gather.canonical_mxfp8_row_gather(
                odd_table, ids_cuda, None, None, scale_layout=scale_layout
            )
        platform = current_platform()
        packed = scale_layout == "packed"
        for tbl, got_codes, got_scales, expected_vec in (
            (aligned8_table, vec8_codes, vec8_scales, 8),
            (shifted8_table, shifted8_codes, shifted8_scales, 8),
            (aligned4_table, vec4_codes, vec4_scales, 4),
            (shifted4_table, shifted4_codes, shifted4_scales, 4),
            (odd_table, odd_codes, odd_scales, 0),
        ):
            assert (
                triton_host_gather._vec_gather_bytes(
                    canonical=True,
                    dim=dim,
                    block_dim=dim,
                    table_ptr=platform.device_visible_data_ptr(tbl),
                    table_stride=tbl.stride(0),
                    codes_bytes=got_codes.view(torch.uint8),
                    scales=got_scales,
                    packed_scales=packed,
                )
                == expected_vec
            )
        for got_codes, got_scales in (
            (vec8_codes, vec8_scales),
            (vec4_codes, vec4_scales),
            (odd_codes, odd_scales),
        ):
            assert torch.equal(got_codes.view(torch.uint8), ref_codes.view(torch.uint8))
            assert torch.equal(got_scales, ref_scales)
        for got_codes, got_scales in (
            (shifted8_codes, shifted8_scales),
            (shifted4_codes, shifted4_scales),
        ):
            assert torch.equal(
                got_codes.view(torch.uint8), ref_shifted_codes.view(torch.uint8)
            )
            assert torch.equal(got_scales, ref_shifted_scales)


@pytest.mark.parametrize(
    "gather",
    [host_gather.mxfp8_row_gather, host_gather.canonical_mxfp8_row_gather],
)
def test_mxfp8_row_gather_checks_scale_layout_before_launching(gather):
    """Verify scale_layout and output-stride validation runs before launch."""
    table = torch.zeros(4, 33, dtype=torch.uint8)  # D = 32
    ids = torch.zeros(2, 4, dtype=torch.int64)
    with pytest.raises(ValueError, match="scale_layout"):
        gather(table, ids, None, None, scale_layout="swizzled")
    # Packed words cover whole 128-element spans of a token's row.
    with pytest.raises(ValueError, match="divisible by 128"):
        gather(table, ids[:, :3], None, None, scale_layout="packed")
    codes = torch.empty(2, 128, dtype=torch.float8_e4m3fn)
    for scales in (
        torch.empty(2, 4, dtype=torch.uint8),  # Canonical bytes.
        torch.empty(2, 1, dtype=torch.int32),  # Word columns closer than pad4.
        torch.empty(8, dtype=torch.int32).as_strided((2, 1), (1, 6)),
    ):
        with pytest.raises(ValueError, match="MN-major"):
            gather(table, ids, codes, scales, scale_layout="packed")
    # Correctly laid-out outputs pass every check but the device's.
    packed = torch.empty(4, dtype=torch.int32).as_strided((2, 1), (1, 4))
    with pytest.raises(ValueError, match="CUDA ids"):
        gather(table, ids, codes, packed, scale_layout="packed")
