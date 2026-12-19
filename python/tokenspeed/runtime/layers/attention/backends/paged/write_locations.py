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

"""KV write-location math over stacked per-group kernel page tables.

One invariant, three shapes: ``slot = table[req, pos // P] * P + pos % P``
with ``P`` the group's kernel page size. Decode writes a trailing window of
``n`` positions per request (``n == 1`` plain decode, ``n == N`` target
verify or a block draft), extend writes the ``[prefix, prefix + new)`` span
per request in q/k/v token order. Null and hole pages (id <= 0) and positions
past the table route to slot 0, the zero-initialized dummy page that never
aliases a live request. Native MHA and DFlash scatter writers skip this
padding destination: distinct padded K/V rows must not race on slot 0.

Every function takes the stacked ``[G, max_bs, max_num_pages]`` table the
router fills (``group_tables.GroupTableStacks``) so all groups' locations
come from one launch. On NPU, decode distributes group/request pairs across AIV
cores and writes each request's window in contiguous tiles. CPU tensors take
the Torch path. An optional immutable host page-size mirror
avoids reading these static constants back from the device.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from tokenspeed.runtime.utils.triton import tl, triton


@lru_cache(maxsize=16)
def _npu_vector_core_count(device_index: int) -> int:
    return int(torch.npu.get_device_properties(device_index).vector_core_num)


@triton.jit(do_not_specialize=["num_tokens", "tokens_per_req", "seq_len_offset"])
def _decode_locs_kernel(
    tables_ptr,  # [G, max_bs, max_num_pages] int32
    page_sizes_ptr,  # [G] int32
    seq_lens_ptr,  # [bs] int32
    out_ptr,  # [G, cap] int64
    stride_g,
    stride_b,
    max_num_pages,
    out_stride_g,
    num_tokens,  # bs * tokens_per_req
    tokens_per_req,
    seq_len_offset,  # added to every loaded length
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1).to(tl.int64) * BLOCK
    tok = start + tl.arange(0, BLOCK)  # token-major index into out[g]
    mask = tok < num_tokens
    # Masked gathers may still form addresses. Keep both the length and
    # page-table pointers on a live request for the final partial tile.
    req = tl.where(mask, tok // tokens_per_req, 0)
    step = tok % tokens_per_req
    seq_len = tl.load(seq_lens_ptr + req, mask=mask, other=1).to(tl.int64)
    pos = tl.maximum(seq_len + seq_len_offset - tokens_per_req + step, 0)
    page_size = tl.load(page_sizes_ptr + g).to(tl.int64)
    page_idx = pos // page_size
    overflow = page_idx >= max_num_pages
    # Reuse the overflow predicate rather than mixing i64 indices and
    # a narrower table width in a signed minimum on Ascend.
    page_idx = tl.where(overflow, 0, page_idx)
    page = tl.load(
        tables_ptr + g * stride_g + req * stride_b + page_idx, mask=mask, other=0
    ).to(tl.int64)
    loc = page * page_size + pos % page_size
    loc = tl.where(overflow | (page <= 0), 0, loc)
    tl.store(out_ptr + g * out_stride_g + tok, loc, mask=mask)


@triton.jit(
    do_not_specialize=[
        "stride_g",
        "stride_b",
        "max_num_pages",
        "out_stride_g",
        "num_tasks",
        "bs",
        "tokens_per_req",
        "seq_len_offset",
    ]
)
def _decode_locs_npu_kernel(
    tables_ptr,
    page_sizes_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_g,
    stride_b,
    max_num_pages,
    out_stride_g,
    num_tasks,
    bs,
    tokens_per_req,
    seq_len_offset,
    BLOCK_TPR: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_TPR).to(tl.int64)
    for task_id in range(pid, num_tasks, num_progs):
        g = task_id // bs
        req = task_id - g * bs
        out_row = out_ptr + g * out_stride_g + req * tokens_per_req
        if max_num_pages <= 0:
            for block_start in range(0, tokens_per_req, BLOCK_TPR):
                steps = block_start + offsets
                mask = steps < tokens_per_req
                tl.store(out_row + steps, tl.zeros((BLOCK_TPR,), tl.int64), mask=mask)
        else:
            start = tl.load(seq_lens_ptr + req).to(tl.int64)
            start += seq_len_offset - tokens_per_req
            page_size = tl.load(page_sizes_ptr + g)
            page_size_i64 = page_size.to(tl.int64)
            page_mask = page_size - 1
            is_power_of_two = (page_size > 0) & ((page_size & page_mask) == 0)
            table_row = tables_ptr + g * stride_g + req * stride_b
            # Select an in-row address even for masked loads on Ascend.
            # Keep the index and its load together for BlockPtrAnalysis.
            if is_power_of_two:
                # A power of two converts exactly to float32. Its exponent
                # gives the shift without a device-to-host page-size read.
                bits = page_size.to(tl.float32).to(tl.int32, bitcast=True)
                page_shift = ((bits >> 23) - 127).to(tl.int64)
                page_mask_i64 = page_mask.to(tl.int64)
                for block_start in range(0, tokens_per_req, BLOCK_TPR):
                    steps = block_start + offsets
                    mask = steps < tokens_per_req
                    pos = tl.maximum(start + steps, 0)
                    page_idx = pos >> page_shift
                    page_off = pos & page_mask_i64
                    overflow = page_idx >= max_num_pages
                    safe_page_idx = tl.where(overflow, 0, page_idx)
                    page = tl.load(
                        table_row + safe_page_idx, mask=mask & (~overflow), other=0
                    ).to(tl.int64)
                    loc = tl.where(
                        (~overflow) & (page > 0), page * page_size_i64 + page_off, 0
                    )
                    tl.store(out_row + steps, loc, mask=mask)
            else:
                for block_start in range(0, tokens_per_req, BLOCK_TPR):
                    steps = block_start + offsets
                    mask = steps < tokens_per_req
                    pos = tl.maximum(start + steps, 0)
                    page_idx = pos // page_size_i64
                    page_off = pos - page_idx * page_size_i64
                    overflow = page_idx >= max_num_pages
                    safe_page_idx = tl.where(overflow, 0, page_idx)
                    page = tl.load(
                        table_row + safe_page_idx, mask=mask & (~overflow), other=0
                    ).to(tl.int64)
                    loc = tl.where(
                        (~overflow) & (page > 0), page * page_size_i64 + page_off, 0
                    )
                    tl.store(out_row + steps, loc, mask=mask)


@triton.jit(do_not_specialize=["max_num_pages", "out_stride_g"])
def _extend_locs_kernel(
    tables_ptr,  # [G, max_bs, max_num_pages] int32
    page_sizes_ptr,  # [G] int32
    prefix_lens_ptr,  # [bs] int32
    extend_lens_ptr,  # [bs] int32
    cu_extend_lens_ptr,  # [bs + 1] int32
    out_ptr,  # [G, total] int64
    stride_g,
    stride_b,
    max_num_pages,
    out_stride_g,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    prefix = tl.load(prefix_lens_ptr + req).to(tl.int64)
    num_new = tl.load(extend_lens_ptr + req)
    out_base = tl.load(cu_extend_lens_ptr + req).to(tl.int64)
    page_size = tl.load(page_sizes_ptr + g).to(tl.int64)
    for block_start in range(0, num_new, BLOCK):
        offs = block_start + tl.arange(0, BLOCK)
        mask = offs < num_new
        pos = prefix + offs
        page_idx = pos // page_size
        overflow = page_idx >= max_num_pages
        page_idx = tl.where(overflow, 0, page_idx)
        page = tl.load(
            tables_ptr + g * stride_g + req * stride_b + page_idx,
            mask=mask,
            other=0,
        ).to(tl.int64)
        loc = page * page_size + pos % page_size
        loc = tl.where(overflow | (page <= 0), 0, loc)
        tl.store(out_ptr + g * out_stride_g + out_base + offs, loc, mask=mask)


@triton.jit(do_not_specialize=["stride_g", "stride_b", "max_num_pages", "out_stride_g"])
def _extend_locs_npu_kernel(
    tables_ptr,  # [G, max_bs, max_num_pages] int32
    page_sizes_ptr,  # [G] int32
    prefix_lens_ptr,  # [bs] int32
    extend_lens_ptr,  # [bs] int32
    cu_extend_lens_ptr,  # [bs + 1] int32
    out_ptr,  # [G, total] int64
    stride_g,
    stride_b,
    max_num_pages,
    out_stride_g,
    BLOCK: tl.constexpr,
):
    """NPU extend write locations: 3D page-level loop avoids indirect vector gathers."""
    g = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    tile_pid = tl.program_id(2).to(tl.int64)
    num_tile_progs = tl.num_programs(2).to(tl.int64)

    prefix = tl.load(prefix_lens_ptr + req).to(tl.int64)
    num_new = tl.load(extend_lens_ptr + req).to(tl.int64)
    out_base = tl.load(cu_extend_lens_ptr + req).to(tl.int64)
    page_size = tl.load(page_sizes_ptr + g).to(tl.int64)
    table_row_ptr = tables_ptr + g * stride_g + req * stride_b
    out_req_ptr = out_ptr + g * out_stride_g + out_base

    # An empty table has no valid address to clamp a page load to.
    if max_num_pages <= 0:
        for block_start in range(tile_pid * BLOCK, num_new, num_tile_progs * BLOCK):
            offs = block_start + tl.arange(0, BLOCK)
            mask = offs < num_new
            tl.store(out_req_ptr + offs, tl.zeros((BLOCK,), tl.int64), mask=mask)
    elif page_size == 1:
        for block_start in range(tile_pid * BLOCK, num_new, num_tile_progs * BLOCK):
            offs = block_start + tl.arange(0, BLOCK)
            mask = offs < num_new
            if prefix + block_start >= max_num_pages:
                tl.store(
                    out_req_ptr + offs,
                    tl.zeros((BLOCK,), dtype=tl.int64),
                    mask=mask,
                )
            else:
                pos = prefix + offs
                overflow = pos >= max_num_pages
                safe_pos = tl.minimum(pos, max_num_pages - 1)
                page = tl.load(
                    table_row_ptr + safe_pos,
                    mask=mask & (~overflow),
                    other=0,
                ).to(tl.int64)
                loc = tl.where(overflow | (page <= 0), 0, page)
                tl.store(out_req_ptr + offs, loc, mask=mask)
    else:
        # Page-level iteration replaces indirect vector gathers with one scalar
        # page-table load per page and contiguous vector stores per segment.
        first_page = prefix // page_size
        last_page = tl.where(
            num_new > 0, (prefix + num_new - 1) // page_size + 1, first_page
        )
        for p_idx in range(first_page + tile_pid, last_page, num_tile_progs):
            overflow = p_idx >= max_num_pages
            safe_p_idx = tl.minimum(p_idx, max_num_pages - 1)
            page = tl.load(table_row_ptr + safe_p_idx).to(tl.int64)
            page_valid = (~overflow) & (page > 0)
            page_tok_start = p_idx * page_size
            seg_start = tl.maximum(page_tok_start, prefix)
            seg_end = tl.minimum(page_tok_start + page_size, prefix + num_new)
            seg_len = seg_end - seg_start
            base_slot = page * page_size + (seg_start - page_tok_start)
            seg_out_offset = seg_start - prefix
            for sub in range(0, seg_len, BLOCK):
                offs = sub + tl.arange(0, BLOCK)
                mask = offs < seg_len
                loc = tl.where(page_valid, base_slot + offs, 0)
                tl.store(out_req_ptr + seg_out_offset + offs, loc, mask=mask)


def _decode_positions(seq_lens: torch.Tensor, tokens_per_req: int) -> torch.Tensor:
    """``[bs * n]`` token-major write positions of the trailing window."""
    n = tokens_per_req
    lens = seq_lens.to(torch.int64)
    if n == 1:
        return (lens - 1).clamp_min(0)
    steps = torch.arange(n, device=seq_lens.device, dtype=torch.int64)
    return (lens.unsqueeze(1) - n + steps).clamp_min(0).reshape(-1)


def _gather_slots(
    table: torch.Tensor, req: torch.Tensor, pos: torch.Tensor, page_size: int
) -> torch.Tensor:
    """Torch reference of the slot rule for one group's
    ``[max_bs, max_num_pages]`` table."""
    max_num_pages = table.shape[1]
    if max_num_pages == 0:
        return torch.zeros(pos.shape, dtype=torch.int64, device=pos.device)
    page_idx = pos // page_size
    overflow = page_idx >= max_num_pages
    page = table[req, page_idx.masked_fill(overflow, 0)].to(torch.int64)
    loc = page * page_size + pos % page_size
    return torch.where(overflow | (page <= 0), torch.zeros_like(loc), loc)


def decode_write_locations(
    tables: torch.Tensor,
    page_sizes: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    bs: int,
    tokens_per_req: int,
    *,
    page_sizes_cpu: tuple[int, ...] | None = None,
) -> None:
    """Fill ``out[:, : bs * tokens_per_req]`` with every group's decode
    write slots.

    Args:
        tables: ``[G, max_bs >= bs, max_num_pages]`` int32 stacked kernel page
            tables.
        page_sizes: ``[G]`` int32 kernel page size per group.
        seq_lens: ``[>= bs]`` int32 lengths including the newest token(s);
            request ``b`` writes positions ``seq_lens[b] - n .. seq_lens[b] - 1``.
        out: ``[G, cap]`` int64 destination, ``cap >= bs * tokens_per_req``;
            filled token-major per request (the verify layout).
        bs: Requests to compute (padded requests read seq_len 1 and land on
            slot 0).
        tokens_per_req: Trailing window width ``n``.
        page_sizes_cpu: Optional host tuple from the same group specs as
            ``page_sizes``. Used only by the Torch fallback; absent keeps
            the original device-scalar path.
    """
    _write_locations(
        tables,
        page_sizes,
        seq_lens,
        out,
        bs,
        tokens_per_req,
        0,
        page_sizes_cpu=page_sizes_cpu,
    )


def window_write_locations(
    tables: torch.Tensor,
    page_sizes: torch.Tensor,
    window_starts: torch.Tensor,
    out: torch.Tensor,
    bs: int,
    tokens_per_req: int,
    *,
    page_sizes_cpu: tuple[int, ...] | None = None,
) -> None:
    """:func:`decode_write_locations` of the windows ``start .. start + n - 1`` for ``window_starts[:bs]``."""
    _write_locations(
        tables,
        page_sizes,
        window_starts,
        out,
        bs,
        tokens_per_req,
        tokens_per_req,
        page_sizes_cpu=page_sizes_cpu,
    )


def _validate_cpu_page_sizes(page_sizes_cpu, num_groups):
    if page_sizes_cpu is None:
        return
    if not isinstance(page_sizes_cpu, tuple) or len(page_sizes_cpu) != num_groups:
        raise ValueError("host page sizes must be a tuple matching the cache groups")
    if any(type(size) is not int or size <= 0 for size in page_sizes_cpu):
        raise ValueError("host page sizes must contain positive integers")


def _write_locations(
    tables: torch.Tensor,
    page_sizes: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    bs: int,
    tokens_per_req: int,
    seq_len_offset: int,
    *,
    page_sizes_cpu: tuple[int, ...] | None = None,
) -> None:
    if out.dtype != torch.int64:
        raise ValueError("write locations require an int64 destination")
    n = max(int(tokens_per_req), 1)
    num_tokens = bs * n
    if num_tokens == 0 or tables.shape[0] == 0:
        return
    if out.shape[1] < num_tokens:
        raise RuntimeError(
            f"decode write-location buffer holds {out.shape[1]} slots per group, "
            f"need {num_tokens} (bs={bs}, tokens_per_req={n})"
        )
    if out.device.type == "npu":
        num_tasks = tables.shape[0] * bs
        npu_cores = _npu_vector_core_count(out.device.index or 0)
        _decode_locs_npu_kernel[(min(num_tasks, npu_cores),)](
            tables,
            page_sizes,
            seq_lens,
            out,
            tables.stride(0),
            tables.stride(1),
            tables.shape[2],
            out.stride(0),
            num_tasks,
            bs,
            n,
            seq_len_offset,
            BLOCK_TPR=min(triton.next_power_of_2(n), 128),
        )
        return
    if tables.shape[2] == 0:
        # No column can be used as a safe load address.
        out[:, :num_tokens].zero_()
        return
    if tables.is_cuda:
        block = 128
        grid = (tables.shape[0], triton.cdiv(num_tokens, block))
        _decode_locs_kernel[grid](
            tables,
            page_sizes,
            seq_lens,
            out,
            tables.stride(0),
            tables.stride(1),
            tables.shape[2],
            out.stride(0),
            num_tokens,
            n,
            seq_len_offset,
            BLOCK=block,
        )
        return
    _validate_cpu_page_sizes(page_sizes_cpu, tables.shape[0])
    pos = _decode_positions(seq_lens[:bs].to(torch.int64) + seq_len_offset, n)
    req = torch.arange(bs, device=tables.device).repeat_interleave(n)
    for g in range(tables.shape[0]):
        page_size = int(page_sizes[g]) if page_sizes_cpu is None else page_sizes_cpu[g]
        out[g, :num_tokens] = _gather_slots(tables[g], req, pos, page_size)


def extend_write_locations(
    tables: torch.Tensor,
    page_sizes: torch.Tensor,
    extend_prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    total_tokens: int,
    out: torch.Tensor,
    *,
    page_sizes_cpu: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Every group's extend write slots, ``[G, total_tokens]`` in q/k/v
    token order (request-major, ``cu_extend_seq_lens`` layout), into ``out``.

    Args:
        tables: ``[G, max_bs >= bs, max_num_pages]`` int32 stacked kernel page
            tables.
        page_sizes: ``[G]`` int32 kernel page size per group.
        extend_prefix_lens: ``[bs]`` int32 cached prefix per request.
        extend_seq_lens: ``[bs]`` int32 new tokens per request.
        total_tokens: ``sum(extend_seq_lens)`` from the host mirror — no
            device sync here.
        out: ``[G, total_tokens]`` int64 rows to fill; a view of the router's
            persistent buffer, so a captured graph can record its address.

    Returns:
        ``out``. The optional ``page_sizes_cpu`` host tuple replaces only
        static page-size scalar reads on the Torch fallback.
    """
    bs = extend_seq_lens.shape[0]
    if out.dtype != torch.int64:
        raise ValueError("write locations require an int64 destination")
    if total_tokens == 0 or tables.shape[0] == 0 or bs == 0:
        return out
    if tables.device.type == "npu":
        cu_extend = torch.zeros(bs + 1, dtype=torch.int32, device=tables.device)
        torch.cumsum(extend_seq_lens, dim=0, out=cu_extend[1:])
        num_groups = tables.shape[0]
        npu_cores = _npu_vector_core_count(tables.device.index or 0)
        tiles = max(
            1,
            min(
                triton.cdiv(total_tokens, 128),
                max(1, npu_cores // max(num_groups * bs, 1)),
            ),
        )
        _extend_locs_npu_kernel[(num_groups, bs, tiles)](
            tables,
            page_sizes,
            extend_prefix_lens,
            extend_seq_lens,
            cu_extend,
            out,
            tables.stride(0),
            tables.stride(1),
            tables.shape[2],
            out.stride(0),
            BLOCK=256,
        )
        return out
    if tables.shape[2] == 0:
        # No column can be used as a safe load address.
        out[:, :total_tokens].zero_()
        return out
    cu_extend = torch.zeros(bs + 1, dtype=torch.int32, device=tables.device)
    torch.cumsum(extend_seq_lens, dim=0, out=cu_extend[1:])
    if tables.is_cuda:
        _extend_locs_kernel[(tables.shape[0], bs)](
            tables,
            page_sizes,
            extend_prefix_lens,
            extend_seq_lens,
            cu_extend,
            out,
            tables.stride(0),
            tables.stride(1),
            tables.shape[2],
            out.stride(0),
            BLOCK=128,
        )
        return out
    _validate_cpu_page_sizes(page_sizes_cpu, tables.shape[0])
    lens = extend_seq_lens.to(torch.int64)
    req = torch.arange(bs, device=tables.device).repeat_interleave(lens)
    starts = cu_extend[:-1].to(torch.int64).repeat_interleave(lens)
    pos = extend_prefix_lens.to(torch.int64)[req] + (
        torch.arange(total_tokens, device=tables.device) - starts
    )
    for g in range(tables.shape[0]):
        page_size = int(page_sizes[g]) if page_sizes_cpu is None else page_sizes_cpu[g]
        out[g, :total_tokens] = _gather_slots(tables[g], req, pos, page_size)
    return out
