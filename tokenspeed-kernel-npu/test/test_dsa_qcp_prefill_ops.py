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

"""Bit-exact, validation, and no-recompile tests for Ascend QCP metadata and scatter."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu")

from tokenspeed_kernel_npu.ops.dsa import (
    AscendDSAKernels,
    _qcp_prefill_metadata,
    _scatter,
)

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an Ascend NPU"
)


def _compile_test_utils():
    spec = importlib.util.spec_from_file_location(
        "dsa_qcp_prefill_test_utils",
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py",
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def _reference_qcp_metadata(
    history_table: torch.Tensor,
    extends: list[int],
    prefixes: list[int],
    *,
    first: int,
    rows: int,
    degree: int,
    page_size: int,
    current_rank_stride: int,
    history_pages: int,
    topk: int,
):
    total = sum(extends)
    cum = torch.tensor(
        [0, *torch.tensor(extends, dtype=torch.int64).cumsum(0).tolist()],
        dtype=torch.int64,
    )
    prefix = torch.tensor(prefixes, dtype=torch.int64)
    mapped = history_table.clone()
    patch_slots = torch.empty(total, dtype=torch.int64)
    direct = torch.zeros(total, dtype=torch.uint8)
    base, extra = divmod(total, degree)
    for req in range(len(extends)):

        def _location(token, req=req):
            page_start = token - (prefix[req] + token - cum[req]) % page_size
            owner = torch.where(
                page_start < (base + 1) * extra,
                page_start // (base + 1),
                extra + (page_start - (base + 1) * extra) // max(base, 1),
            )
            owner_start = owner * base + owner.clamp_max(extra)
            owner_end = owner_start + base + (owner < extra)
            alias = (
                (page_start >= cum[req])
                & (page_start + page_size <= cum[req + 1])
                & ((page_start - owner_start) % page_size == 0)
                & (page_start + page_size <= owner_end)
            )
            return owner, page_start - owner_start, alias

        page_token = (
            cum[req] + torch.arange(history_table.shape[1]) * page_size - prefix[req]
        )
        owner, offset, alias = _location(page_token)
        tail_page = history_pages + (owner * current_rank_stride + offset) // page_size
        mapped[req] = torch.where(alias, tail_page, mapped[req]).int()
        token = torch.arange(cum[req], cum[req + 1])
        pos = prefix[req] + token - cum[req]
        pg = history_table[req, pos // page_size].long()
        patch_slots[token] = torch.where(pg > 0, pg * page_size + pos % page_size, -1)
        direct[cum[req] : cum[req + 1]] = _location(token)[2].to(torch.uint8)

    ends = (first + rows - cum[:-1]).clamp_min(0).minimum(cum[1:] - cum[:-1])
    qcu = torch.cat(
        (torch.zeros(1, dtype=torch.int64), (cum[1:] - first).clamp(0, rows))
    )
    kcu = torch.cat((torch.zeros(1, dtype=torch.int64), (prefix + ends).cumsum(0)))
    tok = torch.arange(first, first + rows)
    sequence = torch.searchsorted(cum[1:], tok, right=True)
    scan = (prefix[sequence] + tok - cum[sequence] + 1).clamp_max(topk)
    active_mask = (cum[:-1] < first + rows) & (cum[1:] > first) & (cum[1:] > cum[:-1])
    mapped = mapped[active_mask]
    sequence = (active_mask.int().cumsum(0)[sequence.long()] - 1).int()
    qcu = torch.cat(
        (torch.zeros(1, dtype=torch.int64), (torch.diff(qcu)[active_mask]).cumsum(0))
    )
    kcu = torch.cat(
        (torch.zeros(1, dtype=torch.int64), (torch.diff(kcu)[active_mask]).cumsum(0))
    )
    return (
        mapped,
        qcu,
        kcu,
        sequence,
        scan.int(),
        direct,
        patch_slots,
        int(active_mask.sum().item()),
    )


@pytest.mark.parametrize(
    "prefixes,extends,degree,rank,page_size",
    [
        ([31744, 31744, 31744, 31744], [4096, 4096, 4096, 4096], 8, 0, 128),
        ([31744, 31744, 31744, 31744], [4096, 4096, 4096, 4096], 8, 5, 128),
        ([0], [4096], 8, 3, 128),
        ([31741, 31747, 0, 130], [300, 129, 0, 513], 8, 2, 128),
        ([64] * 16 + [130] * 16, [256] * 32, 8, 7, 128),
        ([125, 257], [130, 64], 4, 1, 128),
        ([125, 257], [130, 64], 6, 4, 128),  # Non-power-of-two degree <= 16
        ([125, 257], [130, 64], 16, 9, 128),
        ([125, 257], [130, 64], 8, 1, 64),  # Ascend MLA page_size=64
        ([0, 63, 129], [64, 130, 33], 1, 0, 64),
        ([128, 128], [2, 1], 8, 7, 128),  # Produces rank=7 rows=0, active=0
        ([0], [0], 8, 0, 128),  # Empty total=0 early return
    ],
)
@torch.inference_mode()
def test_qcp_prefill_metadata_exact(prefixes, extends, degree, rank, page_size):
    device = torch.device("npu:0")
    batch = len(extends)
    total = sum(extends)
    base, extra = divmod(total, degree)
    first = rank * base + min(rank, extra)
    rows = base + (1 if rank < extra else 0)
    max_len = max((p + e for p, e in zip(prefixes, extends, strict=True)), default=0)
    columns = max(max_len // page_size + 4, 32)
    history_pages = 1025
    current_rank_stride = (
        (total + degree * page_size - 1) // (degree * page_size)
    ) * page_size

    history_table = torch.zeros((batch, columns), dtype=torch.int32)
    next_pg = 1
    for r in range(batch):
        if extends[r] <= 0:
            continue
        n_pg = (prefixes[r] + extends[r] + page_size - 1) // page_size
        history_table[r, :n_pg] = (
            torch.arange(next_pg, next_pg + n_pg, dtype=torch.int32)
            % (history_pages - 1)
            + 1
        )
        next_pg += n_pg

    ref_mapped, ref_qcu, ref_kcu, ref_seq, ref_scan, ref_direct, ref_patch, active = (
        _reference_qcp_metadata(
            history_table,
            extends,
            prefixes,
            first=first,
            rows=rows,
            degree=degree,
            page_size=page_size,
            current_rank_stride=current_rank_stride,
            history_pages=history_pages,
            topk=2048,
        )
    )

    cum = torch.tensor(
        [0, *torch.tensor(extends, dtype=torch.int32).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    prefix_t = torch.tensor(prefixes, dtype=torch.int32, device=device)
    hist_npu = history_table.to(device)
    patch_slots = torch.empty(total, dtype=torch.int64, device=device)
    mapped, qcu, kcu, seq, scan, direct = AscendDSAKernels.qcp_prefill_metadata(
        hist_npu,
        cum,
        prefix_t,
        first=first,
        rows=rows,
        total=total,
        per_block=2,
        degree=degree,
        local_pages=4096,
        current_rank_stride=current_rank_stride,
        page_size=page_size,
        topk=2048,
        active_requests=active,
        history_table=hist_npu,
        patch_slots=patch_slots,
        history_pages=history_pages,
    )
    torch.npu.synchronize()

    torch.testing.assert_close(mapped.cpu(), ref_mapped, rtol=0, atol=0)
    torch.testing.assert_close(qcu.cpu(), ref_qcu, rtol=0, atol=0)
    torch.testing.assert_close(kcu.cpu(), ref_kcu, rtol=0, atol=0)
    torch.testing.assert_close(seq.cpu(), ref_seq, rtol=0, atol=0)
    torch.testing.assert_close(scan.cpu(), ref_scan, rtol=0, atol=0)
    torch.testing.assert_close(direct.cpu(), ref_direct, rtol=0, atol=0)
    torch.testing.assert_close(patch_slots.cpu(), ref_patch, rtol=0, atol=0)


@torch.inference_mode()
def test_qcp_prefill_metadata_rejects_unsupported_config():
    device = torch.device("npu:0")
    hist = torch.ones((2, 8), dtype=torch.int32, device=device)
    cum = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    prefixes = torch.zeros(2, dtype=torch.int32, device=device)
    patch = torch.empty(128, dtype=torch.int64, device=device)

    base_kwargs = {
        "first": 0,
        "rows": 16,
        "total": 128,
        "per_block": 1,
        "degree": 8,
        "local_pages": 512,
        "current_rank_stride": 128,
        "page_size": 128,
        "topk": 2048,
        "active_requests": 1,
        "history_table": hist,
        "patch_slots": patch,
        "history_pages": 16,
    }

    with pytest.raises(ValueError, match="history_table"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "history_table": None}
        )
    with pytest.raises(ValueError, match="degree"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "degree": 0}
        )
    with pytest.raises(ValueError, match="degree"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "degree": 17}
        )
    with pytest.raises(ValueError, match="page_size"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "page_size": 256}
        )
    with pytest.raises(ValueError, match="page_size"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "page_size": 32}
        )
    with pytest.raises(ValueError, match="current_rank_stride"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "current_rank_stride": 100}
        )
    with pytest.raises(ValueError, match="int32"):
        AscendDSAKernels.qcp_prefill_metadata(
            hist, cum, prefixes, **{**base_kwargs, "history_pages": 1 << 24}
        )


@torch.inference_mode()
def test_qcp_prefill_metadata_reuses_compiled_kernel():
    device = torch.device("npu:0")

    def run_case(batch, ext_per_req, *, rank=0):
        extends = [ext_per_req] * batch
        prefixes = [128] * batch
        total = sum(extends)
        columns = 256
        base, extra = divmod(total, 8)
        first = rank * base + min(rank, extra)
        rows = base + (1 if rank < extra else 0)
        active = sum(
            1
            for req in range(batch)
            if req * ext_per_req < first + rows
            and (req + 1) * ext_per_req > first
            and ext_per_req > 0
        )
        cum = torch.tensor(
            [0, *torch.tensor(extends, dtype=torch.int32).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        )
        prefix_t = torch.tensor(prefixes, dtype=torch.int32, device=device)
        hist = torch.ones((batch, columns), dtype=torch.int32, device=device)
        patch = torch.empty(total, dtype=torch.int64, device=device)
        return AscendDSAKernels.qcp_prefill_metadata(
            hist,
            cum,
            prefix_t,
            first=first,
            rows=rows,
            total=total,
            per_block=1,
            degree=8,
            local_pages=512,
            current_rank_stride=((total + 1023) // 1024) * 128,
            page_size=128,
            topk=2048,
            active_requests=active,
            history_table=hist,
            patch_slots=patch,
            history_pages=65,
        )

    run_case(2, 64)
    with _compile_test_utils().assert_no_triton_compile(_qcp_prefill_metadata):
        for b, e, r in [(1, 16, 0), (4, 128, 3), (12, 33, 7), (1, 3, 7)]:
            run_case(b, e, rank=r)


@pytest.mark.parametrize("width", [128, 576])
@pytest.mark.parametrize("rows", [0, 1, 31, 32, 33, 512, 513, 16384])
@pytest.mark.parametrize("mode", ["contiguous", "scattered", "all_invalid"])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_persistent_scatter_exact(width, rows, mode, loc_dtype):
    device = torch.device("npu:0")
    pages, page_size = 200, 128
    cap = pages * page_size
    torch.manual_seed(101)
    src = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
    cache = torch.randn((pages, page_size, width), dtype=torch.bfloat16, device=device)
    ref_cache = cache.cpu().clone().view(cap, width)

    if mode == "contiguous":
        locs_cpu = torch.arange(
            page_size, page_size + min(rows, cap - page_size), dtype=loc_dtype
        )
        if locs_cpu.numel() < rows:
            locs_cpu = torch.cat(
                [locs_cpu, torch.full((rows - locs_cpu.numel(),), -1, dtype=loc_dtype)]
            )
    elif mode == "all_invalid":
        locs_cpu = torch.full((rows,), -1, dtype=loc_dtype)
        if rows > 0:
            locs_cpu[0] = page_size - 1
            locs_cpu[-1] = cap
    else:
        locs_cpu = torch.randint(-128, cap + 128, (rows,), dtype=loc_dtype)
        seen = set()
        for i in range(rows):
            v = int(locs_cpu[i].item())
            if page_size <= v < cap:
                if v in seen:
                    locs_cpu[i] = -1
                else:
                    seen.add(v)

    valid = (locs_cpu >= page_size) & (locs_cpu < cap)
    if valid.any():
        ref_cache[locs_cpu[valid].long()] = src.cpu()[valid]

    AscendDSAKernels.scatter(src, cache, locs_cpu.to(device))
    torch.npu.synchronize()
    torch.testing.assert_close(cache.cpu().view(cap, width), ref_cache, rtol=0, atol=0)


@torch.inference_mode()
def test_persistent_scatter_rejects_noncontiguous_locations():
    device = torch.device("npu:0")
    x = torch.randn((8, 128), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((4, 128, 128), dtype=torch.bfloat16, device=device)
    locs = torch.arange(128, 144, dtype=torch.int64, device=device)[::2]
    assert not locs.is_contiguous()
    with pytest.raises(ValueError, match="locations must be contiguous"):
        AscendDSAKernels.scatter(x, cache, locs)


@torch.inference_mode()
def test_persistent_scatter_reuses_compiled_kernel():
    device = torch.device("npu:0")
    for warmup_r, followups in [
        (16, [(1, 128), (64, 128), (512, 256)]),
        (513, [(600, 128), (1024, 128), (2048, 256)]),
    ]:
        x1 = torch.randn((warmup_r, 128), dtype=torch.bfloat16, device=device)
        c1 = torch.zeros((32, 128, 128), dtype=torch.bfloat16, device=device)
        l1 = torch.arange(128, 128 + warmup_r, dtype=torch.int64, device=device)
        AscendDSAKernels.scatter(x1, c1, l1)

        with _compile_test_utils().assert_no_triton_compile(_scatter):
            for r, p in followups:
                xr = torch.randn((r, 128), dtype=torch.bfloat16, device=device)
                cr = torch.zeros((32, p, 128), dtype=torch.bfloat16, device=device)
                lr = torch.arange(p, p + r, dtype=torch.int64, device=device)
                AscendDSAKernels.scatter(xr, cr, lr)
