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

"""NPU grid dispatch behavior for store_kv_cache and zero_page_fields."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torch_npu")
from tokenspeed_kernel.ops.kvcache.triton import (
    _store_kv_cache_npu_kernel,
    _zero_page_fields_kernel,
    store_kv_cache,
    zero_page_fields,
)
from utils import assert_no_triton_compile


def _require_npu() -> torch.device:
    if not torch.npu.is_available():
        pytest.skip("requires NPU")
    return torch.device("npu:0")


@pytest.mark.parametrize("page_size", [None, 1, 64, 100, 128])
@pytest.mark.parametrize("n_tokens", [0, 1, 3, 48, 49, 513])
def test_store_kv_cache_npu_strided_and_paged(page_size: int | None, n_tokens: int):
    device = _require_npu()
    g = torch.Generator().manual_seed(33)
    heads, dim = 2, 128
    qkv = torch.randn(
        (n_tokens, (4 + 2 * heads) * dim), dtype=torch.bfloat16, generator=g
    ).to(device)
    _, k_flat, v_flat = qkv.split([4 * dim, heads * dim, heads * dim], dim=-1)
    k_src = k_flat.view(n_tokens, heads, dim)
    v_src = v_flat.view(n_tokens, heads, dim)

    if page_size is None:
        total_slots = max(1024, n_tokens + 16)
        k_dst = torch.zeros(
            (total_slots, heads, dim), dtype=torch.bfloat16, device=device
        )
        v_dst = torch.zeros(
            (total_slots, heads, dim), dtype=torch.bfloat16, device=device
        )
    else:
        num_pages = max(16, (n_tokens + page_size - 1) // page_size + 2)
        total_slots = num_pages * page_size
        k_dst = torch.zeros(
            (num_pages, page_size, heads, dim), dtype=torch.bfloat16, device=device
        )
        v_dst = torch.zeros(
            (num_pages, page_size, heads, dim), dtype=torch.bfloat16, device=device
        )

    loc = torch.randperm(total_slots, generator=g)[:n_tokens].to(
        dtype=torch.int64, device=device
    )
    store_kv_cache(k_src, v_src, k_dst, v_dst, loc, enable_pdl=False)
    torch.npu.synchronize()

    if n_tokens > 0:
        if page_size is None:
            torch.testing.assert_close(k_dst[loc].cpu(), k_src.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(v_dst[loc].cpu(), v_src.cpu(), rtol=0, atol=0)
        else:
            loc_cpu = loc.cpu()
            torch.testing.assert_close(
                k_dst.cpu()[loc_cpu // page_size, loc_cpu % page_size],
                k_src.cpu(),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                v_dst.cpu()[loc_cpu // page_size, loc_cpu % page_size],
                v_src.cpu(),
                rtol=0,
                atol=0,
            )


def test_store_kv_cache_npu_large_batch_and_no_recompile():
    """NPU AIV-core-bounded grid handles >65535 tokens in one launch without recompiling."""
    device = _require_npu()
    page_size = 128
    n_large = 65536
    num_pages = n_large // page_size + 4
    k_dst = torch.zeros(
        (num_pages, page_size, 1, 128), dtype=torch.bfloat16, device=device
    )
    v_dst = torch.zeros(
        (num_pages, page_size, 1, 128), dtype=torch.bfloat16, device=device
    )

    for cnt in (2, 16):
        k = torch.randn(cnt, 1, 128, dtype=torch.bfloat16, device=device)
        v = torch.randn_like(k)
        loc = torch.arange(cnt, dtype=torch.int64, device=device)
        store_kv_cache(k, v, k_dst, v_dst, loc, enable_pdl=False)

    with assert_no_triton_compile(_store_kv_cache_npu_kernel):
        for cnt in (3, 17, 49, n_large):
            k = torch.randn(cnt, 1, 128, dtype=torch.bfloat16, device=device)
            v = torch.randn_like(k)
            loc = torch.arange(cnt, dtype=torch.int64, device=device)
            store_kv_cache(k, v, k_dst, v_dst, loc, enable_pdl=False)
            torch.npu.synchronize()
            if cnt == n_large:
                torch.testing.assert_close(
                    k_dst[: n_large // page_size].reshape(n_large, 1, 128).cpu(),
                    k.cpu(),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    v_dst[: n_large // page_size].reshape(n_large, 1, 128).cpu(),
                    v.cpu(),
                    rtol=0,
                    atol=0,
                )


def test_zero_page_fields_npu_bounded_grid_and_no_recompile():
    device = _require_npu()
    fields = [(64, 4096, 48), (1_000_000, 8192, 3000), (3_000_000, 70_000, 65_537)]
    field_table = torch.tensor(fields, dtype=torch.int64, device=device)
    backing = torch.full((8_000_000,), 173, dtype=torch.uint8, device=device)

    def run(page_ids: list[int], table: torch.Tensor) -> None:
        expected = backing.cpu()
        rows = table.tolist()
        for page in page_ids:
            for base, stride, size in rows:
                expected[base + page * stride : base + page * stride + size] = 0
        zero_page_fields(
            backing,
            torch.tensor(page_ids, dtype=torch.int32, device=device),
            table,
            max_field_bytes=max(size for _, _, size in rows),
        )
        torch.npu.synchronize()
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
        backing.fill_(173)

    run([1], field_table)
    with assert_no_triton_compile(_zero_page_fields_kernel):
        run([3, 0, 3, 7], field_table)
        run(list(range(1, 60)), field_table[:2])
        run(list(range(60)), field_table.repeat(6, 1)[:16])


@pytest.mark.parametrize("page_size", [None, 4])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_store_kv_cache_npu_skips_negative_slots(
    page_size: int | None, loc_dtype: torch.dtype
):
    device = _require_npu()
    g = torch.Generator().manual_seed(77)
    heads, dim = 2, 96
    raw_slots = [4, -1, 1, -7, 3]
    n_tokens = len(raw_slots)
    k_src = torch.randn((n_tokens, heads, dim), dtype=torch.bfloat16, generator=g).to(
        device
    )
    v_src = torch.randn((n_tokens, heads, dim), dtype=torch.bfloat16, generator=g).to(
        device
    )
    loc = torch.tensor(raw_slots, dtype=loc_dtype, device=device)
    sentinel = -9.0

    if page_size is None:
        guard_rows = 8
        k_backing = torch.full(
            (guard_rows + 12, heads + 1, dim),
            sentinel,
            dtype=torch.bfloat16,
            device=device,
        )
        v_backing = torch.full(
            (guard_rows + 12, heads + 2, dim),
            sentinel,
            dtype=torch.bfloat16,
            device=device,
        )
        k_dst = k_backing[guard_rows:, :heads]
        v_dst = v_backing[guard_rows:, :heads]
        expected_k = k_backing.cpu().clone()
        expected_v = v_backing.cpu().clone()
        for row, slot in enumerate(raw_slots):
            if slot >= 0:
                expected_k[guard_rows + slot, :heads] = k_src[row].cpu()
                expected_v[guard_rows + slot, :heads] = v_src[row].cpu()
    else:
        guard_pages = 2
        k_backing = torch.full(
            (guard_pages + 4, page_size + 1, heads, dim),
            sentinel,
            dtype=torch.bfloat16,
            device=device,
        )
        v_backing = torch.full(
            (guard_pages + 4, page_size + 2, heads, dim),
            sentinel,
            dtype=torch.bfloat16,
            device=device,
        )
        k_dst = k_backing[guard_pages:, :page_size]
        v_dst = v_backing[guard_pages:, :page_size]
        expected_k = k_backing.cpu().clone()
        expected_v = v_backing.cpu().clone()
        for row, slot in enumerate(raw_slots):
            if slot >= 0:
                expected_k[guard_pages + slot // page_size, slot % page_size] = k_src[
                    row
                ].cpu()
                expected_v[guard_pages + slot // page_size, slot % page_size] = v_src[
                    row
                ].cpu()

    store_kv_cache(k_src, v_src, k_dst, v_dst, loc, enable_pdl=False)
    torch.npu.synchronize()

    torch.testing.assert_close(k_backing.cpu(), expected_k, rtol=0, atol=0)
    torch.testing.assert_close(v_backing.cpu(), expected_v, rtol=0, atol=0)
