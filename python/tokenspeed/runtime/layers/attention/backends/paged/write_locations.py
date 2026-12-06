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
aliases a live request.

Every function takes the stacked ``[G, max_bs, max_num_pages]`` table the
router fills (``group_tables.GroupTableStacks``) so all groups' locations
come from one launch. CUDA and NPU tensors run the triton kernels; CPU tensors take the Torch
path. An optional immutable host page-size mirror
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
    stride_page,
    stride_page_size,
    stride_seq,
    max_num_pages,
    out_stride_g,
    out_stride_tok,
    num_tokens,  # bs * tokens_per_req
    tokens_per_req,
    seq_len_offset,  # added to every loaded length
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1).to(tl.int64) * BLOCK
    tok = start + tl.arange(0, BLOCK)  # token-major index into out[g]
    mask = tok < num_tokens
    req = tok // tokens_per_req
    step = tok % tokens_per_req
    seq_len = tl.load(seq_lens_ptr + req * stride_seq, mask=mask, other=1).to(tl.int64)
    pos = tl.maximum(seq_len + seq_len_offset - tokens_per_req + step, 0)
    page_size = tl.load(page_sizes_ptr + g * stride_page_size).to(tl.int64)
    page_idx = pos // page_size
    overflow = page_idx >= max_num_pages
    page_idx = tl.minimum(page_idx, max_num_pages - 1)
    page = tl.load(
        tables_ptr + g * stride_g + req * stride_b + page_idx * stride_page,
        mask=mask,
        other=0,
    ).to(tl.int64)
    loc = page * page_size + pos % page_size
    loc = tl.where(overflow | (page <= 0), 0, loc)
    tl.store(out_ptr + g * out_stride_g + tok * out_stride_tok, loc, mask=mask)


@triton.jit(do_not_specialize=["max_num_pages", "out_stride_g"])
def _extend_locs_kernel(
    tables_ptr,  # [G, max_bs, max_num_pages] int32
    page_sizes_ptr,  # [G] int32
    prefix_lens_ptr,  # [bs] int32
    extend_lens_ptr,  # [bs] int32
    cu_extend_lens_ptr,  # [bs + 1] int64
    out_ptr,  # [G, total] int64
    stride_g,
    stride_b,
    stride_page,
    stride_page_size,
    stride_prefix,
    stride_extend,
    max_num_pages,
    out_stride_g,
    out_stride_tok,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    req = tl.program_id(1).to(tl.int64)
    prefix = tl.load(prefix_lens_ptr + req * stride_prefix).to(tl.int64)
    num_new = tl.load(extend_lens_ptr + req * stride_extend)
    out_base = tl.load(cu_extend_lens_ptr + req).to(tl.int64)
    page_size = tl.load(page_sizes_ptr + g * stride_page_size).to(tl.int64)
    for block_start in range(0, num_new, BLOCK):
        offs = block_start + tl.arange(0, BLOCK)
        mask = offs < num_new
        pos = prefix + offs
        page_idx = pos // page_size
        overflow = page_idx >= max_num_pages
        page_idx = tl.minimum(page_idx, max_num_pages - 1)
        page = tl.load(
            tables_ptr + g * stride_g + req * stride_b + page_idx * stride_page,
            mask=mask,
            other=0,
        ).to(tl.int64)
        loc = page * page_size + pos % page_size
        loc = tl.where(overflow | (page <= 0), 0, loc)
        tl.store(
            out_ptr + g * out_stride_g + (out_base + offs) * out_stride_tok,
            loc,
            mask=mask,
        )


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

    if page_size == 1:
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
                page = tl.load(
                    table_row_ptr + pos,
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
    page_idx = pos // page_size
    overflow = page_idx >= max_num_pages
    page = table[req, page_idx.clamp_max(max_num_pages - 1)].to(torch.int64)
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
    if tables.is_cuda or tables.device.type == "npu":
        block = 128
        grid = (tables.shape[0], triton.cdiv(num_tokens, block))
        _decode_locs_kernel[grid](
            tables,
            page_sizes,
            seq_lens,
            out,
            tables.stride(0),
            tables.stride(1),
            tables.stride(2),
            page_sizes.stride(0),
            seq_lens.stride(0),
            tables.shape[2],
            out.stride(0),
            out.stride(1),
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
        out: ``[G, capacity >= total_tokens]`` int64 persistent buffer. Only
            the first ``total_tokens`` slots of each row are written.

    Returns:
        ``out``. The optional ``page_sizes_cpu`` host tuple replaces only
        static page-size scalar reads on the Torch fallback.
    """
    bs = extend_seq_lens.shape[0]
    if out.dtype != torch.int64:
        raise ValueError("write locations require an int64 destination")
    if total_tokens == 0 or tables.shape[0] == 0 or bs == 0:
        return out
    if out.shape[1] < total_tokens:
        raise RuntimeError(
            f"extend write-location buffer holds {out.shape[1]} slots per group, "
            f"need {total_tokens}"
        )
    cu_extend = torch.zeros(bs + 1, dtype=torch.int64, device=tables.device)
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
            tables.stride(2),
            page_sizes.stride(0),
            extend_prefix_lens.stride(0),
            extend_seq_lens.stride(0),
            tables.shape[2],
            out.stride(0),
            out.stride(1),
            BLOCK=128,
        )
        return out
    if tables.device.type == "npu":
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
    _validate_cpu_page_sizes(page_sizes_cpu, tables.shape[0])
    lens = extend_seq_lens.to(torch.int64)
    req = torch.arange(bs, device=tables.device).repeat_interleave(lens)
    starts = cu_extend[:-1].repeat_interleave(lens)
    pos = extend_prefix_lens.to(torch.int64)[req] + (
        torch.arange(total_tokens, device=tables.device) - starts
    )
    for g in range(tables.shape[0]):
        page_size = int(page_sizes[g]) if page_sizes_cpu is None else page_sizes_cpu[g]
        out[g, :total_tokens] = _gather_slots(tables[g], req, pos, page_size)
    return out
