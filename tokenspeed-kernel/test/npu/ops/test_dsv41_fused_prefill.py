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
def test_swa_prefill_planar_page_offset_exceeds_int32():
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
    out = torch.empty_like(x)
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
        out_rows=(pos, pos),
    )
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
