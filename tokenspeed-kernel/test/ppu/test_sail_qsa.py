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

"""PPU FlashAttention QSA numerics, live graph metadata, and allocation lifetime."""

import gc

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.qsa import torch_qsa_selected_attention
from tokenspeed_kernel.ops.attention.qsa import (
    qsa_sparse_attention,
    resolve_ppu_qsa_backend,
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile

if current_platform().is_ppu:
    from tokenspeed_kernel_ppu.ops.attention.qsa.metadata import (
        _prepare_qsa_metadata_kernel,
    )

pytestmark = pytest.mark.skipif(
    not current_platform().is_ppu, reason="T-HEAD PPU required"
)


def _inputs(dtype, rows, heads, kv_heads, width, strided):
    torch.manual_seed(913)
    q = torch.randn(rows, heads, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    # Strided cases also exercise the page-size-one view of an unaligned capacity.
    capacity = 131 if strided else 128
    storage = torch.randn(
        capacity, 2, kv_heads, 272 if strided else 256, device="cuda"
    ).to(dtype)
    k, v = storage[:, 0, :, :256], storage[:, 1, :, :256]
    if not strided:
        k, v = k.contiguous(), v.contiguous()
    k[0], v[0] = float("nan"), float("nan")
    backing = torch.randint(
        1, capacity, (rows, width * 2), device="cuda", dtype=torch.int64
    )
    slots = backing[:, ::2]
    slots[:, ::17] = 0
    slots[:, 7::19] = -1
    slots[-1] = -1
    return q, k, v, slots


def _reference(q, k, v, slots, k_scale, v_scale):
    if k.dtype == torch.float8_e4m3fn:
        # Native FP8 QSA rounds Q even though the family receives BF16 Q.
        q = q.to(torch.float8_e4m3fn).to(torch.bfloat16)
    return torch_qsa_selected_attention(
        q.cpu().double(),
        k.cpu().double(),
        v.cpu().double(),
        slots.cpu(),
        256**-0.5,
        k_scale or 1.0,
        v_scale or 1.0,
    ).to(torch.bfloat16)


def _run(q, k, v, slots, query_width):
    fp8 = k.dtype == torch.float8_e4m3fn
    return qsa_sparse_attention(
        q,
        k,
        v,
        slots,
        scale=256**-0.5,
        max_seqlen_q=query_width,
        metadata_capacity_rows=None,
        k_scale=0.75 if fp8 else None,
        v_scale=1.25 if fp8 else None,
        override=None,
        solution=None,
        sparse_metadata=None,
    )


@pytest.mark.parametrize(
    "dtype,rows,heads,kv_heads,width,strided,query_width",
    [
        (torch.bfloat16, 3, 6, 1, 65, False, 1),
        (torch.bfloat16, 17, 24, 2, 2051, True, None),
        (torch.bfloat16, 6, 2, 1, 2051, False, 6),
        (torch.bfloat16, 16, 4, 1, 2051, False, 16),
        (torch.bfloat16, 4, 4, 1, 4099, False, 4),
        (torch.bfloat16, 32, 2, 1, 4099, False, 16),
        (torch.bfloat16, 32, 4, 2, 4099, False, 16),
        (torch.float8_e4m3fn, 4, 6, 1, 65, True, 4),
        (torch.float8_e4m3fn, 4, 6, 1, 65, False, 4),
        (torch.float8_e4m3fn, 17, 24, 2, 2051, True, None),
    ],
)
def test_sail_qsa_numerics_and_graph(
    dtype, rows, heads, kv_heads, width, strided, query_width
):
    q, k, v, slots = _inputs(dtype, rows, heads, kv_heads, width, strided)
    fp8 = dtype == torch.float8_e4m3fn
    k_scale, v_scale = (0.75, 1.25) if fp8 else (None, None)
    selected = select_qsa_sparse_attention_kernel(
        q,
        k,
        v,
        slots,
        max_seqlen_q=query_width,
        k_scale=k_scale,
        v_scale=v_scale,
        sparse_metadata=None,
        override=None,
        solution=None,
    )
    assert selected.name == f"ppu_flash_attention_qsa_{'fp8' if fp8 else 'bf16'}"

    def check(actual):
        expected = _reference(q, k, v, slots, k_scale, v_scale)
        if fp8:
            # FP8 attention adds rounding error even with quantized inputs.
            error = actual.cpu().float() - expected.float()
            assert error.norm() <= 0.03 * expected.float().norm()
            assert error.abs().max() <= 0.04 * expected.float().abs().max()
        else:
            torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.002)
        assert torch.count_nonzero(actual[-1]) == 0

    check(_run(q, k, v, slots, query_width))
    if fp8:
        constant = _run(q, k, torch.full_like(v, 2), slots, query_width)
        torch.testing.assert_close(
            constant[:-1], torch.full_like(constant[:-1], 2.5), rtol=0, atol=0
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run(q, k, v, slots, query_width)
    q.mul_(0.75)
    slots[:, 1::3] = 1
    slots[-1] = 0
    graph.replay()
    check(captured)
    torch.testing.assert_close(
        captured, _run(q, k, v, slots, query_width), rtol=0, atol=0
    )
    slots.fill_(-1)
    graph.replay()
    torch.testing.assert_close(captured, torch.zeros_like(captured), rtol=0, atol=0)
    # The zero-budget path does not enter native FlashAttention.
    empty = _run(q, k, v, slots[:, :0], query_width)
    torch.testing.assert_close(empty, torch.zeros_like(q), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_explicit_fa3_uses_sail_without_tilelang_prepare(dtype, monkeypatch):
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang import heuristics

    def unexpected(*args):
        pytest.fail("FA3 dispatch consulted the TileLang prepare kernel")

    monkeypatch.setattr(heuristics, "fits_prepare_workspace", unexpected)
    q, k, v, slots = _inputs(dtype, 8, 16, 2, 17, False)
    with kernel_warmup(enabled=True, decode_bounds=(8, k.shape[0])):
        out = qsa_sparse_attention(
            q,
            k,
            v,
            slots,
            scale=256**-0.5,
            max_seqlen_q=1,
            metadata_capacity_rows=8,
            k_scale=None,
            v_scale=None,
            sparse_metadata=None,
            solution=None,
            override=resolve_ppu_qsa_backend("fa3", dtype),
        )
    torch.testing.assert_close(
        out.cpu(), _reference(q, k, v, slots, None, None), rtol=0.06, atol=0.04
    )


def test_sail_qsa_dynamic_rows_reuse_and_release():
    def cycle():
        for dtype, strided in (
            (torch.bfloat16, False),
            (torch.float8_e4m3fn, False),
            (torch.float8_e4m3fn, True),
        ):
            # Long sparse rows also exercise native split-K graph scratch.
            sm_count = torch.cuda.get_device_properties(0).multi_processor_count
            max_rows = 2 * sm_count + 3
            q, k, v, slots = _inputs(dtype, max_rows, 4, 1, 2051, strided)
            with kernel_warmup(enabled=True):
                _run(q[:1], k, v, slots[:1], 1)
            with assert_no_triton_compile(_prepare_qsa_metadata_kernel):
                for rows in (2, 7, 16, sm_count, sm_count + 1, max_rows):
                    _run(q[:rows], k, v, slots[:rows], 1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = _run(q, k, v, slots, 1)
            graph.replay()
            torch.cuda.synchronize()
            del result, graph, q, k, v, slots

    for _ in range(3):
        cycle()
        gc.collect()
        # Earlier reference GEMMs can retain a BLAS workspace. Match the
        # runtime's drained-eager cleanup before measuring ordinary storage.
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary


def test_sail_qsa_source_offset_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 10 * (1 << 30):
        pytest.skip("a slot table past 2**31 int32 elements needs 10 GiB free")
    q, k, v, _ = _inputs(torch.bfloat16, 3, 6, 1, 17, True)
    stride = (1 << 30) + 16
    storage = torch.empty(2 * stride + 17, device="cuda", dtype=torch.int32)
    slots = storage.as_strided((3, 17), (stride, 1))
    # Only the three short rows are touched. The stride itself still fits i32.
    slots.copy_(torch.arange(1, 18, device="cuda").expand(3, -1))
    assert 2 * slots.stride(0) > 1 << 31
    actual = _run(q, k, v, slots, 1)
    expected = _reference(q, k, v, slots, None, None)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.02, atol=0.002)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [2051, 4099, 8199])
def test_long_qsa_metadata_keeps_exact_slot_order(dtype, width):
    torch.manual_seed(8841)
    rows = 5
    source = torch.randint(-8, 129, (rows, width * 2), device="cuda", dtype=dtype)
    selected = source[:, ::2]
    selected[-1] = -1
    expected = [row[(row > 0) & (row < 128)] for row in selected.cpu()]
    for warps in (8, 16):
        slots = torch.full((rows, width), -99, device="cuda", dtype=torch.int32)
        counts = torch.empty(rows, device="cuda", dtype=torch.int32)
        cu = torch.empty(rows + 1, device="cuda", dtype=torch.int32)
        _prepare_qsa_metadata_kernel[(rows,)](
            selected,
            slots,
            counts,
            cu,
            None,
            None,
            None,
            width,
            selected.stride(0),
            selected.stride(1),
            128,
            1.0,
            1.0,
            KV_HEADS=1,
            BLOCK=1 << (width - 1).bit_length(),
            num_warps=warps,
        )
        torch.testing.assert_close(cu.cpu(), torch.arange(rows + 1, dtype=torch.int32))
        for row, reference in enumerate(expected):
            assert counts[row].item() == reference.numel()
            torch.testing.assert_close(
                slots[row, : reference.numel()].cpu(),
                reference.to(torch.int32),
                rtol=0,
                atol=0,
            )
            assert torch.all(slots[row, reference.numel() :] == -99)
