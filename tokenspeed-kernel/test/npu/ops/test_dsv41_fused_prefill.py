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


"""V4.1 fused prefill rotations, sparse attention and FP8 output on Ascend 950."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("flash_mla")
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention import dsv41
from tokenspeed_kernel.ops.attention.dsv41._triton.ascend import _swa_rstd
from tokenspeed_kernel.platform import current_platform


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("heads", [64, 128])
def test_fused_prefill_rotations_and_scale_bytes(heads):
    # A single selected row has exactly unit attention weight. Two opposed
    # keys distinguish a rotated Q from an unrotated Q in the same batch.
    positions = torch.tensor([-1, 131072, 131072, 0, 0], dtype=torch.int32)
    table = torch.zeros(131073, 64, dtype=torch.float32)
    table[:, :32] = 1
    table[-1, :32] = 0
    table[-1, 32:] = 1
    q = torch.zeros(5, heads, 512, dtype=torch.bfloat16)
    q[:, :, -64] = 16
    kv = torch.zeros(3, 1, 512, dtype=torch.bfloat16)
    kv[0, 0, -63] = 1
    kv[1, 0, -63] = -1
    kv[2, 0, 0] = 2**-26
    indices = torch.tensor(
        [[0, -1], [0, -1], [0, 1], [2, -1], [-1, -1]], dtype=torch.int32
    )
    device = torch.device("npu")
    groups = heads // 8
    assert dsv41.has_canonical_fused_prefill(device, heads, groups)
    joint = torch.full((5, heads + 8, 512), 37, dtype=q.dtype, device=device)
    main_q = joint[:, :heads]
    main_q.copy_(q)
    codes, packed = dsv41.selected_attention_fp8(
        main_q,
        None,
        None,
        None,
        None,
        None,
        None,
        torch.full((heads,), -torch.inf, device=device),
        1.0,
        positions.to(device),
        table.to(device),
        groups,
        kv.to(device),
        indices.to(device),
        positions_nonnegative=False,
    )
    assert packed.dtype == torch.int16
    exponents = packed.cpu().contiguous().view(torch.uint8).reshape(5, heads, 16)
    expected = torch.zeros(5, heads, 512)
    expected[0, :, -63] = 1
    expected[1:3, :, -64] = 1
    expected[3, :, 0] = 2**-26
    scale = torch.exp2(exponents.float() - 127)
    decoded = codes.cpu().float().reshape(5, heads, 16, 32) * scale.unsqueeze(-1)
    torch.testing.assert_close(decoded.flatten(-2), expected, rtol=0, atol=0)
    assert (exponents[:, :, 1:14] == 105).all()
    assert (exponents[3:] == 105).all()
    # Multiple workspace batches scatter their FP8 results into one output.
    dst = dsv41.allocate_fp8_output(device, groups, 7, zeroed=True)
    dsv41.scatter_attention_output_fp8(dst, slice(1, 6), (codes, packed))
    assert torch.equal(
        dst[0][1:6].view(torch.uint8).cpu(), codes.view(torch.uint8).cpu()
    )
    assert torch.equal(dst[1][1:6].cpu(), packed.cpu())


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("fmt,width", [("swa", 528), ("swa_v4", 584)])
def test_decode_swa_fused_norm_matches_device_reference(fmt, width):
    n = 4097
    gen = torch.Generator().manual_seed(192)
    x = torch.randn(n, 1792, generator=gen).bfloat16().npu()[:, 1280:]
    x[0].fill_(1e30)  # Finite BF16 values whose FP32 squares overflow.
    x[1].zero_()
    w = torch.randn(512, generator=gen).bfloat16().npu()
    positions = torch.arange(n, device="npu")
    positions[0] = -1
    table = torch.randn(n, 64, generator=gen).npu()
    slots = torch.arange(64, 64 + n, device="npu")
    slots[3:9] = -1
    slots[13] = 0
    backing = torch.full((67, 64 * width + 128), 17, device="npu", dtype=torch.uint8)
    reference = backing.clone()

    def write(values, weight, data):
        dsv41.swa_rope_scatter(
            values,
            positions,
            table,
            data[:, : 64 * width].view(67, 64, width),
            slots,
            fmt,
            None,
            weight,
            1e-6,
        )

    write(x, w, backing)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write(x, w, backing)
    for scale in (1.0, 0.0009765625):
        x.mul_(scale)
        if fmt == "swa":
            # This independent NPU RMSNorm shares the V4.1 four-chain reduction.
            from tile_kernels.quant import norm_forward

            norm, _, _ = norm_forward(x, w, 1e-6)
        else:
            raw = x.float()
            inv = torch.rsqrt(raw.square().mean(-1) + 1e-6)
            norm = (raw * inv[:, None] * w.float()).bfloat16()
        write(norm, None, reference)
        if fmt == "swa":
            # Row 0 overflows the FP32 sum of squares in both replays. The
            # fused V4.1 store encodes this NaN row as E4M3 0x7f and scale 0.
            reference[1, :512].fill_(0x7F)
            reference[1, 64 * 512 : 64 * 512 + 16].zero_()
        graph.replay()
        torch.testing.assert_close(backing.cpu(), reference.cpu(), atol=0, rtol=0)


@triton.jit
def _read_swa_rstd(X, R, M, STRIDE, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    d = tl.arange(0, 512)
    x = tl.load(X + (row * STRIDE)[:, None] + d[None, :], (row < M)[:, None], 0)
    tl.store(R + row, _swa_rstd(x.to(tl.float32), EPS), row < M)


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("fmt,width", [("swa", 528), ("swa_v4", 584)])
@pytest.mark.parametrize(
    "channel_stride,weight_dtype",
    [(1, torch.bfloat16), (2, torch.bfloat16), (1, torch.float32)],
)
def test_prefill_swa_cache_and_workspace(fmt, width, channel_stride, weight_dtype):
    # Keep the projection's row stride and the arena field's padded page stride.
    gen = torch.Generator().manual_seed(117)
    n = 4097
    rows = (
        torch.randn(n, 1280 + 512 * channel_stride, generator=gen)
        .bfloat16()
        .npu()[:, 1280::channel_stride]
    )
    rows[0].zero_()
    weight = torch.randn(512, generator=gen).bfloat16().to(weight_dtype).npu()
    positions = torch.arange(n).npu() * 241
    positions[0] = -1
    inv_freq = (10000 ** (-torch.arange(0, 64, 2).float() / 64)).npu()
    angles = torch.arange(990000, dtype=torch.float32, device="npu")[:, None] * inv_freq
    table = torch.cat((angles.cos(), angles.sin()), dim=1)
    raw = rows.float()
    # Check the device reduction against an independent FP64 oracle first.
    # With that statistic fixed, every rotary, quantized and cache byte below
    # must match the unfused reference, including near BF16 midpoints.
    if weight_dtype == torch.bfloat16:
        from tile_kernels.quant import norm_forward

        # Independent TileKernels RMSNorm has the same four FP32 accumulators.
        _, rstd, _ = norm_forward(
            rows if channel_stride == 1 else rows.contiguous(),
            weight,
            1e-6,
            with_rstd=True,
        )
        rstd = rstd.reshape(n)
    else:
        rstd = torch.empty(n, dtype=torch.float32, device=rows.device)
        _read_swa_rstd[(triton.cdiv(n, 4),)](
            rows.contiguous(), rstd, n, 512, 1e-6, enable_fp_fusion=False
        )
    ideal = (rows.cpu().double().square().mean(-1) + 1e-6).rsqrt().float()
    ulps = (rstd.cpu().view(torch.int32) - ideal.view(torch.int32)).abs()
    assert int(ulps.max()) <= 4
    norm = (raw * rstd[:, None] * weight.float()).bfloat16()
    theta = positions.clamp_min(0).float()[:, None] * inv_freq
    tail = torch.view_as_complex(norm[:, -64:].float().contiguous().view(n, 32, 2))
    rotated = torch.view_as_real(tail * torch.polar(torch.ones_like(theta), theta))
    reference = torch.cat((norm[:, :-64], rotated.flatten(1).bfloat16()), dim=1)
    slots = torch.arange(64, 64 + n, device="npu")
    # Whole tiles may have no retained slots while all their workspace rows
    # remain live. Include a partially retained tile and a masked final tile.
    slots[0] = -1
    slots[32:56] = -1
    slots[77] = 0
    expected_cache = torch.full(
        (67, 64 * width + 208), 19, dtype=torch.uint8, device="npu"
    )
    actual_cache = expected_cache.clone()

    def field(storage):
        return storage[:, : 64 * width].view(67, 64, width)

    # Mapped SWA writes leave the arena's reserved page zero untouched.
    reference_slots = slots.masked_fill(slots < 64, -1)
    dsv41.cache_scatter(reference, field(expected_cache), reference_slots, fmt)
    restored = dsv41.cache_unpack(dsv41.cache_pack(reference, fmt, None), fmt, None)
    expected_out = torch.full((n + 9, 512), -13, device="npu", dtype=torch.bfloat16)
    actual_out = expected_out.clone()
    src = torch.arange(n - 1, -1, -1, device="npu")
    dst = torch.arange(4, n + 4, device="npu")
    expected_out.index_copy_(0, dst, restored.index_select(0, src))
    dsv41.swa_rope_scatter(
        rows,
        positions,
        table,
        field(actual_cache),
        slots,
        fmt,
        actual_out,
        weight,
        1e-6,
        out_rows=(src, dst),
    )
    torch.testing.assert_close(actual_cache.cpu(), expected_cache.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(actual_out.cpu(), expected_out.cpu(), atol=0, rtol=0)


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("cache_only", [False, True], ids=["prefill", "decode"])
def test_swa_planar_page_offset_exceeds_int32(cache_only):
    device = torch.device("npu")
    page_bytes = 64 * 528
    stride = (1 << 31) + 32
    storage = torch.empty(stride + page_bytes, dtype=torch.uint8, device=device)
    cache = storage.as_strided((2, 64, 528), (stride, 528, 1))
    storage[:page_bytes].fill_(19)
    storage[stride:].fill_(19)
    x = torch.ones(1, 512, dtype=torch.bfloat16, device=device)
    pos = torch.zeros(1, dtype=torch.int32, device=device)
    table = torch.zeros(1, 64, dtype=torch.float32, device=device)
    table[:, :32] = 1
    out = None if cache_only else torch.empty_like(x)
    dsv41.swa_rope_scatter(
        x,
        pos,
        table,
        cache,
        torch.full_like(pos, 64),
        "swa",
        out,
        x[0],
        1e-6,
        out_rows=None if cache_only else (pos, pos),
    )
    if out is not None:
        torch.testing.assert_close(out, x, atol=0, rtol=0)
    assert storage[:page_bytes].eq(19).all().item()
    expected = torch.full((page_bytes,), 19, dtype=torch.uint8)
    expected[:512] = 0x78  # E4M3 encodes 256 with an exponent byte of 119.
    expected[64 * 512 : 64 * 512 + 16] = 119
    torch.testing.assert_close(storage[stride:].cpu(), expected, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("solution", ["triton", "tile_kernels"])
@pytest.mark.parametrize("layout", ["canonical", "packed_int16"])
def test_prefill_latent_norm_fp8_input(layout, solution):
    from tokenspeed_kernel.ops.gemm import quantize_grouped_fp8_projection_input
    from tokenspeed_kernel.ops.quantization import rmsnorm_quantize_fp8_group32

    if solution == "tile_kernels":
        pytest.importorskip("tile_kernels")
    rows, width = 4097, 1280
    gen = torch.Generator().manual_seed(310)
    latent = torch.randn(rows, width + 512, generator=gen).bfloat16().npu()[:, :width]
    latent[0].zero_()
    latent[1].mul_(2**-20)
    weight = torch.randn(width, generator=gen).bfloat16().npu()
    raw = latent.float()
    ref = (
        (raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-6)) * weight.float()
    ).bfloat16()
    actual, quant, sf = rmsnorm_quantize_fp8_group32(
        latent,
        weight,
        1e-6,
        scale_layout=layout,
        return_normalized=True,
        override=None,
        solution=solution,
    )
    omitted, codes_only, scales_only = rmsnorm_quantize_fp8_group32(
        latent,
        weight,
        1e-6,
        scale_layout=layout,
        return_normalized=False,
        override=None,
        solution=solution,
    )
    assert omitted is None
    torch.testing.assert_close(
        codes_only.view(torch.uint8).cpu(),
        quant.view(torch.uint8).cpu(),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(scales_only.cpu(), sf.cpu(), atol=0, rtol=0)
    if solution == "triton":
        torch.testing.assert_close(actual.cpu(), ref.cpu(), atol=0, rtol=0)
    else:
        # Independent FP32 reductions can round to adjacent BF16 values.
        # Both quantizers must still encode the rounded BF16 row exactly.
        delta = actual.cpu().view(torch.int16).int() - ref.cpu().view(torch.int16).int()
        assert delta.abs().max().item() <= 1
    codes, scales = quantize_grouped_fp8_projection_input(actual.unsqueeze(1))
    torch.testing.assert_close(
        quant.view(torch.uint8).cpu(),
        codes.squeeze(1).view(torch.uint8).cpu(),
        atol=0,
        rtol=0,
    )
    if layout == "packed_int16":
        assert sf.stride() == (1, rows)
        sf = sf.contiguous().view(torch.uint8)
    torch.testing.assert_close(
        sf.cpu(), scales.squeeze(1).view(torch.uint8).cpu(), atol=0, rtol=0
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("reordered", [False, True])
def test_prefill_history_indices(reordered):
    gen = torch.Generator().manual_seed(78)
    width = 1536
    swa = torch.randint(-1, 8192, (13, 128), generator=gen, dtype=torch.int32)
    swa[0, :2] = -1
    logical = torch.randint(-3, 1000, (21, width + 8), generator=gen, dtype=torch.int32)
    slots = torch.randint(-2, 10, logical.shape, generator=gen, dtype=torch.int64)
    offsets = (torch.arange(26) * 2048).int()
    base = offsets[::2]
    ids = torch.randint(-21, 21, (26,), generator=gen)
    rows = ids[::2] if reordered else slice(-18, -5)
    selected = logical[rows, :width]
    history = torch.where(
        (selected >= 0) & (slots[rows, :width] >= 0), selected + base[:, None], -1
    )
    positions = torch.arange(-12, 30, device="npu", dtype=torch.int64)[::2]
    result, prepared = dsv41.prefill_indices_with_positions(
        swa.npu(),
        logical.npu()[:, :width],
        slots.npu()[:, :width],
        ids.npu()[::2] if reordered else rows,
        offsets.npu()[::2],
        positions,
        swa_offset=4096,
    )
    torch.testing.assert_close(
        prepared.values.cpu(), positions.cpu()[rows].clamp_min(0).int(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        result.cpu(),
        torch.cat((torch.where(swa >= 0, swa + 4096, swa), history), dim=1),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_prefill_swa_indices_preserve_left_padding_and_runtime_row_count():
    from tokenspeed_kernel.ops.attention.dsv41.triton import _prefill_swa_indices_kernel
    from utils import assert_no_triton_compile

    # Interleaved request ids exercise independent workspace origins. Absolute
    # positions can be wide while every relative workspace row fits in int32.
    origin = 2**31 + 13
    begins = torch.tensor([200, 0, origin], dtype=torch.int64)
    req = (torch.arange(132) % 2) * 2
    pos = begins[req] + torch.arange(132)
    device_inputs = pos.npu(), req.npu(), begins.npu()
    want = torch.tensor(
        [[max(-1, q - j) for j in range(127, -1, -1)] for q in range(132)],
        dtype=torch.int32,
    )

    def run(n):
        positions, requests, starts = device_inputs
        got = dsv41.prefill_swa_indices(positions[:n], requests[:n], starts, 128)
        torch.testing.assert_close(got.cpu(), want[:n], atol=0, rtol=0)

    run(132)
    with assert_no_triton_compile(_prefill_swa_indices_kernel):
        for rows in (0, 1, 17, 129):
            run(rows)


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("large_page_stride", [False, True])
def test_fused_decode_planar_pages(compressed, large_page_stride):
    # Put the two nonzero keys at different offsets in different padded pages.
    # Opposite phases check both Q and output RoPE. Masked columns contain a
    # valid slot so accidentally ignoring the per-query length changes results.
    device = torch.device("npu")
    # The joint projection stores 32 × 128 index channels after the 64 main heads.
    joint = torch.full((4, 72, 512), -31, dtype=torch.bfloat16, device=device)
    q = joint[:, :64]
    q.zero_()
    q[:, :, -64] = torch.tensor([16, 8, -8, -16], device=device)[:, None]
    pos = torch.tensor([0, 1, 1, -1], dtype=torch.int32, device=device)
    table = torch.zeros(2, 64)
    table[0, :32] = 1
    table[1, 32:] = 1
    table = table.to(device)
    sink = torch.zeros(64, device=device)
    rows = torch.zeros(2, 512, dtype=torch.bfloat16, device=device)
    rows[0, -63] = 1
    rows[1, -63] = -1

    def field(fmt, width):
        # Slot 140 lives in page 2, beyond the signed 32-bit byte offset.
        stride = 1 << 30 if large_page_stride else 64 * width + 64
        cache = torch.empty_strided(
            (3, 64, width), (stride, width, 1), dtype=torch.uint8, device=device
        )
        slots = torch.tensor([69, 140], dtype=torch.int32, device=device)
        dsv41.cache_scatter(rows, cache, slots, fmt)
        return cache, dsv41.cache_gather(cache, slots, fmt, None)

    swa, decoded = field("swa", 528)
    idx = torch.tensor(
        [[69, 140, 69], [69, 140, 69], [192, 69, -1], [140, 69, 140]],
        dtype=torch.int32,
        device=device,
    )
    lens = torch.tensor([1, 2, 3, 0], dtype=torch.int32, device=device)
    ref_idx = torch.tensor(
        [[0, -1, -1], [0, 1, -1], [-1, 0, -1], [-1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    extra, extra_ids, extra_lens = None, None, None
    if compressed:
        extra, extra_rows = field("global", 288)
        extra_ids = torch.tensor(
            [[140], [69], [140], [69]], dtype=torch.int32, device=device
        )
        extra_lens = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device)
        ref_idx = torch.cat(
            (ref_idx, extra_ids.new_tensor([[3], [2], [-1], [-1]])), dim=1
        )
        decoded = torch.cat((decoded, extra_rows))
    actual = dsv41.selected_attention_fp8(
        q,
        swa,
        idx,
        lens,
        extra,
        extra_ids,
        extra_lens,
        sink,
        1.0,
        pos,
        table,
        8,
        None,
        None,
        positions_nonnegative=False,
    )
    expected = dsv41.selected_attention_fp8(
        q.contiguous(),
        None,
        None,
        None,
        None,
        None,
        None,
        sink,
        1.0,
        pos,
        table,
        8,
        decoded.view(-1, 1, 512),
        ref_idx,
        positions_nonnegative=False,
    )
    for value, ref in zip(actual, expected, strict=True):
        assert torch.equal(
            value.cpu().contiguous().view(torch.uint8),
            ref.cpu().contiguous().view(torch.uint8),
        )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("width", [128, 640])
@pytest.mark.parametrize("n", [8, 32, 64])
def test_fused_decode_planar_pages_random(width, n):
    # Compare native decode against the same selected, dequantized records in
    # native prefill. Random channels and page offsets exercise both codecs.
    gen = torch.Generator().manual_seed(182)
    h = 64
    q = torch.randn(n, h, 512, generator=gen).bfloat16().npu()
    sink = torch.randn(h, generator=gen).npu()
    angles = torch.randn(n, 32, generator=gen)
    table = torch.cat((angles.cos(), angles.sin()), dim=1).npu()
    pos = torch.arange(n, device="npu", dtype=torch.int32)

    def selection(fmt, row_width, k):
        rows = torch.randn(1024, 512, generator=gen).bfloat16().npu()
        pages = torch.zeros(17, 64, row_width, dtype=torch.uint8, device="npu")
        dsv41.cache_scatter(rows, pages, torch.arange(64, 1088, device="npu"), fmt)
        idx = torch.randint(64, 1088, (n, k), generator=gen, dtype=torch.int32).npu()
        lens = torch.arange(k - n + 1, k + 1, device="npu", dtype=torch.int32)
        decoded = dsv41.cache_gather(pages, idx, fmt, None)
        return pages, idx, lens, decoded

    swa, idx, lens, kv = selection("swa", 528, 128)
    parts = [kv]
    masks = [torch.arange(128, device="npu") < lens[:, None]]
    extra = extra_idx = extra_lens = None
    if width > 128:
        extra, extra_idx, extra_lens, compressed = selection("global", 288, width - 128)
        parts.append(compressed)
        masks.append(torch.arange(width - 128, device="npu") < extra_lens[:, None])
    actual = dsv41.selected_attention_fp8(
        q,
        swa,
        idx,
        lens,
        extra,
        extra_idx,
        extra_lens,
        sink,
        512**-0.5,
        pos,
        table,
        8,
        None,
        None,
        positions_nonnegative=True,
    )
    from flash_mla import fused_norm_rope_attn_rope_cast as upstream

    def interleaved(pages, data_bytes):
        # DeepInfer's standard decoder reads the scale bytes next to each KV.
        count, rows, record_bytes = pages.shape
        raw = pages.view(count, -1)
        data = raw[:, : rows * data_bytes].reshape(count, rows, data_bytes)
        scales = raw[:, rows * data_bytes :].reshape(
            count, rows, record_bytes - data_bytes
        )
        return torch.cat((data, scales), dim=-1).unsqueeze(2)

    native = upstream.decode(
        q=q,
        k_cache=interleaved(swa, 512),
        indices_in_kvcache=idx,
        topk_length=lens,
        extra_k_cache=None if extra is None else interleaved(extra, 256),
        extra_indices_in_kvcache=extra_idx,
        extra_topk_length=extra_lens,
        d_v=512,
        sm_scale=512**-0.5,
        attn_sink=sink,
        enable_q_norm=False,
        rms_norm_eps=0.0,
        token_positions=pos,
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=table,
        n_wv_group=8,
        num_per_channels=32,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
    )
    for result, reference in zip(actual, native[:2], strict=True):
        assert torch.equal(
            result.cpu().contiguous().view(torch.uint8),
            reference.cpu().contiguous().view(torch.uint8),
        )

    indices = (
        torch.arange(n * width, device="npu", dtype=torch.int32)
        .view(n, width)
        .masked_fill(~torch.cat(masks, dim=1), -1)
    )
    expected = dsv41.selected_attention_fp8(
        q,
        None,
        None,
        None,
        None,
        None,
        None,
        sink,
        512**-0.5,
        pos,
        table,
        8,
        torch.cat(parts, dim=1).view(-1, 1, 512),
        indices,
        positions_nonnegative=True,
    )

    def decode(pair):
        codes, sf = pair
        values = codes.cpu().float().reshape(n, h, 16, 32)
        scales = sf.cpu().contiguous().view(torch.uint8).reshape(n, h, 16).float()
        return (values * torch.exp2(scales - 127).unsqueeze(-1)).flatten()

    x, y = map(decode, (actual, expected))
    relative_rms = torch.linalg.vector_norm(x - y) / torch.linalg.vector_norm(y)
    assert relative_rms < 0.015, (
        width,
        relative_rms.item(),
        (x - y).abs().max().item(),
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("heads", [64, 128])
def test_decode_planar_gathers_on_graph_replay(heads):
    from flash_mla import fused_norm_rope_attn_rope_cast as native

    gen = torch.Generator().manual_seed(1211)
    n, pages, page_rows = 4, 3, 64
    capacity = pages * page_rows

    def caches(payload_bytes, scale_bytes, scale_low, scale_high):
        width = payload_bytes + scale_bytes
        record = torch.empty_strided(
            (pages, page_rows, width),
            (page_rows * width + 256, width, 1),
            dtype=torch.uint8,
            device="npu",
        )
        planar = torch.empty_strided(
            record.shape, record.stride(), dtype=record.dtype, device=record.device
        )
        record[:, :, :payload_bytes].copy_(
            torch.randint(0, 100, (pages, page_rows, payload_bytes), generator=gen)
        )
        record[:, :, payload_bytes:].copy_(
            torch.randint(
                scale_low, scale_high, (pages, page_rows, scale_bytes), generator=gen
            )
        )
        flat = planar.view(pages, page_rows * width)
        flat[:, : page_rows * payload_bytes].copy_(
            record[:, :, :payload_bytes].flatten(1)
        )
        flat[:, page_rows * payload_bytes :].copy_(
            record[:, :, payload_bytes:].flatten(1)
        )
        return record.unsqueeze(2), planar.unsqueeze(2)

    swa = caches(512, 16, 124, 129)
    extra = caches(256, 32, 48, 62)
    q = torch.randn(n, heads, 512, generator=gen).bfloat16().npu()
    angles = torch.randn(n, 32, generator=gen)
    kwargs = {
        "q": q,
        "token_positions": torch.arange(n, device="npu", dtype=torch.int32),
        "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=1).npu(),
        "attn_sink": torch.randn(heads, generator=gen).npu(),
        "sm_scale": 512**-0.5,
        "d_v": 512,
        "enable_q_norm": False,
        "rms_norm_eps": 0.0,
        "is_rope_neox_style": False,
        "rope_dim": 64,
        "n_wv_group": heads // 8,
        "num_per_channels": 32,
        "use_tma_aligned_col_major_sf": True,
        "round_sf": True,
        "use_packed_ue8m0": True,
    }
    swa_ids = torch.zeros(n, 128, dtype=torch.int32, device="npu")
    main_ids = torch.zeros(n, 512, dtype=torch.int32, device="npu")
    swa_lens = torch.full((n,), 128, dtype=torch.int32, device="npu")
    main_lens = torch.full((n,), 512, dtype=torch.int32, device="npu")

    def attention(op, layout, swa_slots, main_slots):
        return op(
            **kwargs,
            k_cache=swa[layout],
            indices_in_kvcache=swa_slots,
            topk_length=swa_lens,
            extra_k_cache=extra[layout],
            extra_indices_in_kvcache=main_slots,
            extra_topk_length=main_lens,
        )[:2]

    attention(native.decode_page_planar, 1, swa_ids, main_ids)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = attention(native.decode_page_planar, 1, swa_ids, main_ids)

    for scattered in (False, True):
        for slots, lens in ((swa_ids, swa_lens), (main_ids, main_lens)):
            width = slots.shape[1]
            # Start some runs at a page boundary and others just before it.
            ids = (
                torch.arange(width) + torch.tensor([[0], [61], [64], [127]])
            ) % capacity
            if scattered:
                ids[:, 1::8] = -1
                ids[:, 2::8] = capacity
                ids[:, 3::8] = torch.iinfo(torch.int32).max
                ids[:, 4::8] = ids[:, 5::8]
                ids[:, 6::8] = torch.iinfo(torch.int32).min
                ids = ids.flip((1,))
            slots.copy_(ids)
            lens.copy_(torch.tensor([width, width - 3, 9, 1 if scattered else 17]))
        graph.replay()
        # The native interleaved entry takes -1 as its masked physical slot.
        expected = attention(
            native.decode,
            0,
            swa_ids.masked_fill((swa_ids < 0) | (swa_ids >= capacity), -1),
            main_ids.masked_fill((main_ids < 0) | (main_ids >= capacity), -1),
        )
        for planar_out, native_out in zip(actual, expected, strict=True):
            assert torch.equal(
                planar_out.contiguous().view(torch.uint8).cpu(),
                native_out.contiguous().view(torch.uint8).cpu(),
            )
