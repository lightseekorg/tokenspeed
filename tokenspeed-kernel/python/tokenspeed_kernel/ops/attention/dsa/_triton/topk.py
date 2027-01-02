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

from __future__ import annotations

import math

import torch
from tokenspeed_kernel._triton import cached_launch, tl, triton
from tokenspeed_kernel.ops.kvcache.index_k_scale import (
    index_k_scale_ue8m0,
    index_k_scale_value,
)
from tokenspeed_kernel.ops.kvcache.triton import (
    _index_k_layernorm_fp8_scatter_args,
    _index_k_layernorm_fp8_scatter_row,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

_is_nvidia = current_platform().is_nvidia

_RADIX_TOPK_MIN_COLS = 32768
_RADIX_TOPK_BLOCK_N = 4096
# Query heads per program of the fused index-K write; the row's key rides on the first block.
_FUSED_QUERY_HEADS_PER_PROGRAM = 8


@triton.jit
def _mark_forced_initial_local_logits_kernel(
    logits_ptr,
    logits_row_stride,
    causal_lens_ptr,
    # Candidate width follows the batch; runtime so every batch shape shares
    # one binary.
    num_cols,
    initial_tokens: tl.constexpr,
    local_tokens: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    causal_len = tl.load(causal_lens_ptr + row).to(tl.int32)
    initial_end = tl.minimum(causal_len, initial_tokens)
    local_start = tl.maximum(initial_end, causal_len - local_tokens)
    forced = (cols < initial_end) | ((cols >= local_start) & (cols < causal_len))
    tl.store(
        logits_ptr + row * logits_row_stride + cols,
        float("inf"),
        mask=(cols < num_cols) & forced,
    )


def mark_forced_initial_local_logits(
    logits: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    initial_tokens: int,
    local_tokens: int,
) -> None:
    """Force sequence-start and causal-tail candidates into the top-k.

    LongCat's DSA selection always keeps the first ``initial_tokens`` and the
    last ``local_tokens`` visible positions; marking their logits +inf makes
    any top-k over the marked logits include them.

    Args:
        logits: ``[rows, candidates]`` scores, unit column stride; mutated.
        causal_lens: ``[rows]`` visible candidate count per row.
        initial_tokens: Sequence-start candidates to force.
        local_tokens: Causal-tail candidates to force.
    """
    if logits.dim() != 2 or logits.stride(1) != 1:
        raise ValueError("logits must be a 2-D tensor with unit column stride")
    if causal_lens.shape != (logits.shape[0],):
        raise ValueError(
            f"causal_lens must have shape ({logits.shape[0]},), got "
            f"{tuple(causal_lens.shape)}"
        )
    if initial_tokens < 0 or local_tokens < 0:
        raise ValueError("initial_tokens and local_tokens must be non-negative")
    if logits.numel() == 0 or initial_tokens + local_tokens == 0:
        return
    causal_lens = causal_lens.to(device=logits.device, dtype=torch.int32).contiguous()
    block = 256
    enable_pdl = pdl_enabled()
    _mark_forced_initial_local_logits_kernel[
        (logits.shape[0], triton.cdiv(logits.shape[1], block))
    ](
        logits,
        logits.stride(0),
        causal_lens,
        num_cols=logits.shape[1],
        initial_tokens=int(initial_tokens),
        local_tokens=int(local_tokens),
        BLOCK=block,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        num_stages=1,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit
def _local_topk_to_global_slots_kernel(
    global_topk_slots_ptr,
    global_topk_slots_stride,
    topk_lens_ptr,
    local_topk_offsets_ptr,
    local_topk_offsets_stride,
    seq_lens_ptr,
    block_table_ptr,
    block_table_base_offsets_ptr,
    block_table_stride,
    # Block-table width follows the batch; runtime so every batch shape
    # shares one binary.
    block_table_cols,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    has_seq_lens: tl.constexpr,
    has_block_table_base_offsets: tl.constexpr,
    return_logical_offsets: tl.constexpr,
    q_len_per_req: tl.constexpr,
    block: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # int64: token_idx * stride (input, output, page table) can pass 2**31.
    token_idx = tl.program_id(0).to(tl.int64)
    req_idx = token_idx // q_len_per_req
    count = tl.zeros((), dtype=tl.int32)
    seq_len = tl.full((), block_table_cols * block_size, dtype=tl.int32)
    if has_seq_lens:
        base = tl.load(seq_lens_ptr + req_idx).to(tl.int32)
        seq_len = base - (q_len_per_req - 1) + (token_idx % q_len_per_req)
        seq_len = tl.maximum(seq_len, 0)

    for start in range(0, topk, block):
        offsets = start + tl.arange(0, block)
        mask = offsets < topk
        local_idx = tl.load(
            local_topk_offsets_ptr + token_idx * local_topk_offsets_stride + offsets,
            mask=mask,
            other=-1,
        )
        valid = (local_idx >= 0) & (local_idx < seq_len)
        block_idx = local_idx // block_size
        block_offset = local_idx % block_size
        valid = valid & (block_idx >= 0) & (block_idx < block_table_cols)
        if return_logical_offsets:
            base_page = tl.zeros((), dtype=tl.int64)
            if has_block_table_base_offsets:
                base_page = tl.load(block_table_base_offsets_ptr + req_idx).to(tl.int64)
            slot = local_idx.to(tl.int64) + base_page * block_size
        else:
            page = tl.load(
                block_table_ptr + req_idx * block_table_stride + block_idx,
                mask=mask & valid,
                other=0,
            )
            slot = page * block_size + block_offset
        tl.store(
            global_topk_slots_ptr + token_idx * global_topk_slots_stride + offsets,
            tl.where(valid, slot, -1),
            mask=mask,
        )
        count += tl.sum(valid.to(tl.int32), axis=0)

    tl.store(topk_lens_ptr + token_idx, count)


def local_topk_to_global_slots(
    *,
    local_topk_offsets: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    seq_lens: torch.Tensor | None = None,
    q_len_per_req: int = 1,
    topk_layout: str = "global_slots",
    block_table_base_offsets: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if local_topk_offsets.dtype != torch.int32:
        raise TypeError(
            f"local_topk_offsets must be int32, got {local_topk_offsets.dtype}"
        )
    if local_topk_offsets.dim() != 2:
        raise ValueError(
            "local_topk_offsets must be [tokens, topk], got "
            f"{tuple(local_topk_offsets.shape)}"
        )
    if block_table.dim() != 2:
        raise ValueError(
            f"block_table must be [tokens, pages], got {block_table.shape}"
        )
    if block_table.shape[1] == 0:
        raise ValueError("block_table must have at least one page column")
    num_tokens, topk = local_topk_offsets.shape
    if topk_layout not in ("global_slots", "logical_offsets"):
        raise ValueError(
            "topk_layout must be 'global_slots' or 'logical_offsets', got "
            f"{topk_layout!r}"
        )
    q_len_per_req = int(q_len_per_req)
    if q_len_per_req < 1 or num_tokens % q_len_per_req != 0:
        raise ValueError(
            f"q_len_per_req={q_len_per_req} must divide tokens={num_tokens}"
        )
    num_reqs = num_tokens // q_len_per_req
    if block_table.shape[0] < num_reqs:
        raise ValueError(
            "block_table must have at least one row per request: "
            f"rows={block_table.shape[0]}, reqs={num_reqs}"
        )
    if seq_lens is not None and seq_lens.dim() != 1:
        raise ValueError(f"seq_lens must be 1-D, got {tuple(seq_lens.shape)}")
    if seq_lens is not None and seq_lens.numel() < num_reqs:
        raise ValueError(
            "seq_lens must have at least one entry per request: "
            f"lens={seq_lens.numel()}, reqs={num_reqs}"
        )
    if block_table_base_offsets is not None and (
        block_table_base_offsets.dim() != 1
        or block_table_base_offsets.numel() < num_reqs
    ):
        raise ValueError(
            "block_table_base_offsets must have at least one entry per request"
        )

    if out is None:
        global_slots = torch.empty_like(local_topk_offsets)
    else:
        if out.shape != local_topk_offsets.shape:
            raise ValueError(
                f"out must have shape {tuple(local_topk_offsets.shape)}, "
                f"got {tuple(out.shape)}"
            )
        if out.dtype != torch.int32 or out.device != local_topk_offsets.device:
            raise TypeError(
                "out must be int32 on the same device as local_topk_offsets, "
                f"got {out.dtype} on {out.device}"
            )
        global_slots = out
    if lens_out is None:
        lens = torch.empty(
            num_tokens,
            dtype=torch.int32,
            device=local_topk_offsets.device,
        )
    else:
        if lens_out.shape != (num_tokens,):
            raise ValueError(
                f"lens_out must have shape ({num_tokens},), got {tuple(lens_out.shape)}"
            )
        if (
            lens_out.dtype != torch.int32
            or lens_out.device != local_topk_offsets.device
        ):
            raise TypeError(
                "lens_out must be int32 on the same device as local_topk_offsets, "
                f"got {lens_out.dtype} on {lens_out.device}"
            )
        lens = lens_out
    if num_tokens == 0:
        return global_slots, lens

    if not local_topk_offsets.is_cuda:
        raise RuntimeError("DSA local top-k slot conversion requires CUDA tensors.")

    block_table = block_table.to(device=local_topk_offsets.device, dtype=torch.int32)
    if seq_lens is not None:
        seq_lens = seq_lens.to(device=local_topk_offsets.device, dtype=torch.int32)
    if block_table_base_offsets is not None:
        block_table_base_offsets = block_table_base_offsets.to(
            device=local_topk_offsets.device, dtype=torch.int32
        )
    seq_lens_arg = block_table[:, 0] if seq_lens is None else seq_lens
    base_offsets_arg = (
        block_table[:, 0]
        if block_table_base_offsets is None
        else block_table_base_offsets
    )
    enable_pdl = pdl_enabled()
    _local_topk_to_global_slots_kernel[(num_tokens,)](
        global_slots,
        global_slots.stride(0),
        lens,
        local_topk_offsets,
        local_topk_offsets.stride(0),
        seq_lens_arg,
        block_table,
        base_offsets_arg,
        block_table.stride(0),
        block_table.shape[1],
        block_size=int(block_size),
        topk=topk,
        has_seq_lens=seq_lens is not None,
        has_block_table_base_offsets=block_table_base_offsets is not None,
        return_logical_offsets=topk_layout == "logical_offsets",
        q_len_per_req=q_len_per_req,
        block=1024,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return global_slots, lens


@triton.jit
def _unpack_prefill_positions(position):
    if position.dtype == tl.int16:
        position = position.to(tl.int32)
        return position & 0xFFFF, position != -1
    return position, position >= 0


# A history group's row metadata can start at any offset.
@triton.jit(
    do_not_specialize=["topk"], do_not_specialize_on_alignment=["row_starts_ptr"]
)
def _prefill_topk_to_global_slots_kernel(
    out_ptr,
    positions_ptr,
    kv_workspace_slots_ptr,
    row_starts_ptr,
    topk,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offsets = row * topk + col
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    start = tl.load(row_starts_ptr + row).to(tl.int64)
    position, valid = _unpack_prefill_positions(
        tl.load(positions_ptr + offsets, mask=col < topk, other=-1)
    )
    slots = tl.load(kv_workspace_slots_ptr + start + position, mask=valid, other=-1)
    tl.store(out_ptr + offsets, slots, mask=col < topk)


@cached_launch
@triton.jit(
    do_not_specialize=["page_table_stride"],
    do_not_specialize_on_alignment=["row_requests_ptr"],
)
def _prefill_topk_to_paged_slots_kernel(
    out_ptr,
    positions_ptr,
    row_requests_ptr,
    page_table_ptr,
    page_table_stride,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    # BLOCK divides TOPK: a program's indices share a row.
    pid = tl.program_id(0)
    row = pid // (TOPK // BLOCK)
    offsets = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    request = tl.load(row_requests_ptr + row).to(tl.int64)
    pages = page_table_ptr + request * page_table_stride
    position, valid = _unpack_prefill_positions(tl.load(positions_ptr + offsets))
    page = tl.load(pages + position // PAGE_SIZE, mask=valid, other=0)
    slots = page * PAGE_SIZE + position % PAGE_SIZE
    tl.store(out_ptr + offsets, tl.where(valid, slots, -1))


def _prefill_slot_variants(args):
    # TP can gather either width. Warmup only needs the pointer types.
    out = args["out_ptr"]
    return ({"positions_ptr": (out.view(torch.int16), out)},)


register_triton_warmup(
    _prefill_topk_to_paged_slots_kernel, variants=_prefill_slot_variants
)
register_triton_warmup(
    _prefill_topk_to_global_slots_kernel, variants=_prefill_slot_variants
)


def prefill_topk_to_global_slots(
    *,
    positions: torch.Tensor,
    kv_workspace_slots: torch.Tensor | None,
    row_starts: torch.Tensor | None,
    out: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    page_size: int = 0,
    row_requests: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map request-relative top-k positions to int32 KV slots, preserving -1.

    The page table maps positions directly. With no table or a narrow tile,
    use ``kv_workspace_slots[row_starts[i] + p]`` for position p in query row i.
    An int16 position is unsigned with 0xFFFF reserved for invalid entries.
    A caller with a page table may pass no workspace (``kv_workspace_slots``
    and ``row_starts`` None) when its top-k width admits the paged path.
    """
    if positions.dtype not in (torch.int32, torch.int16):
        raise TypeError(f"positions must be int32 or int16, got {positions.dtype}")
    if positions.dim() != 2:
        raise ValueError(
            f"positions must be [tokens, topk], got {tuple(positions.shape)}"
        )
    if kv_workspace_slots is not None and kv_workspace_slots.dim() != 1:
        raise ValueError(
            f"kv_workspace_slots must be 1-D, got {tuple(kv_workspace_slots.shape)}"
        )
    if out is None:
        out = torch.empty_like(positions, dtype=torch.int32)
    elif (
        out.shape != positions.shape
        or out.dtype != torch.int32
        or out.device != positions.device
    ):
        raise ValueError(
            "out must be int32 with shape "
            f"{tuple(positions.shape)} on {positions.device}, "
            f"got {tuple(out.shape)} {out.dtype} on {out.device}"
        )
    if positions.numel() == 0:
        return out
    if not positions.is_cuda:
        raise RuntimeError("DSA prefill top-k slot conversion requires CUDA tensors.")

    positions = positions.contiguous()
    out_view = out.contiguous() if not out.is_contiguous() else out
    rows, topk = positions.shape
    paged_block = math.gcd(topk, 1024)
    enable_pdl = pdl_enabled()
    if page_table is not None and paged_block >= 64:
        if page_table.dim() != 2 or page_table.stride(1) != 1:
            raise ValueError("page_table must be 2-D with contiguous rows")
        if page_size <= 0:
            raise ValueError(f"page_table needs a positive page_size, got {page_size}")
        if row_requests is None or row_requests.shape != (rows,):
            raise ValueError(f"page_table needs row_requests of shape [{rows}]")
        kernel_launcher(
            _prefill_topk_to_paged_slots_kernel, (rows * (topk // paged_block),)
        )(
            out_view,
            positions,
            row_requests.to(torch.int32).contiguous(),
            page_table,
            page_table.stride(0),
            TOPK=topk,
            PAGE_SIZE=page_size,
            BLOCK=paged_block,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    else:
        if kv_workspace_slots is None or row_starts is None:
            raise ValueError(
                "positions need kv_workspace_slots and row_starts unless a page "
                f"table maps them (top-k {topk} needs a paged block of 64)"
            )
        kv_workspace_slots = kv_workspace_slots.to(
            device=positions.device,
            dtype=torch.int64,
        ).contiguous()
        if row_starts.shape != (rows,):
            raise ValueError(f"row_starts must have shape [{rows}]")
        block = 256
        kernel_launcher(
            _prefill_topk_to_global_slots_kernel, (rows, triton.cdiv(topk, block))
        )(
            out_view,
            positions,
            kv_workspace_slots,
            row_starts.contiguous(),
            topk,
            BLOCK=block,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    if out_view.data_ptr() != out.data_ptr():
        out.copy_(out_view)
    return out


@triton.jit(
    do_not_specialize=[
        "num_slots",
        "capacity",
        "page_stride",
        "code_stride",
        "scale_stride",
    ],
    do_not_specialize_on_alignment=["slots_ptr"],
)
def _gather_index_k_workspace_kernel(
    pages_ptr,
    slots_ptr,
    codes_out_ptr,
    scales_out_ptr,
    num_slots,
    capacity,
    page_stride,
    code_stride,
    scale_stride,
    PAGE_SIZE: tl.constexpr,
    CODE_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Gather packed page-planar index-K codes and 4-byte scale words by slot."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < num_slots
    slot = tl.load(slots_ptr + row, mask=mask, other=0).to(tl.int64)
    page = slot // PAGE_SIZE
    offset = slot % PAGE_SIZE
    page_base = page * page_stride
    d = tl.arange(0, CODE_BYTES)
    codes = tl.load(
        pages_ptr + page_base[:, None] + offset[:, None] * CODE_BYTES + d[None, :],
        mask=mask[:, None],
        other=0,
    )
    tl.store(
        codes_out_ptr + row[:, None] * code_stride + d[None, :],
        codes,
        mask=(row < capacity)[:, None],
    )
    if scales_out_ptr.dtype.element_ty == tl.float32:
        exponent = tl.load(
            pages_ptr + page_base + PAGE_SIZE * CODE_BYTES + offset * 4,
            mask=mask,
            other=0,
        )
        scale = (exponent.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
        tl.store(scales_out_ptr + row, scale, mask=row < capacity)
    else:
        b = tl.arange(0, 4)
        sf = tl.load(
            pages_ptr
            + page_base[:, None]
            + PAGE_SIZE * CODE_BYTES
            + offset[:, None] * 4
            + b[None, :],
            mask=mask[:, None],
            other=0,
        )
        tl.store(
            scales_out_ptr + row[:, None] * scale_stride + b[None, :],
            sf,
            mask=(row < capacity)[:, None],
        )


def gather_index_k_workspace(
    pages: torch.Tensor,
    slots: torch.Tensor,
    *,
    page_size: int,
    code_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``[slots, code_bytes]`` codes and ``[slots]`` int32 scale words
    from a page-planar ``[pages, page_size * (code_bytes + 4)]`` uint8 plane in
    one launch."""
    return _gather_index_k(
        pages, slots, page_size, code_bytes, slots.numel(), torch.uint8
    )


def gather_mxfp4_index_k_workspace_into(pages, slots, *, page_size, codes, scales):
    """Gather into a prepared operator's packed [N,64] codes and [N,4] scales."""
    if (
        codes.ndim != 2
        or codes.shape[1] != 64
        or scales.shape != (len(codes), 4)
        or codes.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or codes.device != pages.device
        or scales.device != pages.device
        or not codes.is_contiguous()
        or not scales.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous MXFP4 key codes and scales on the page device"
        )
    _gather_index_k(
        pages, slots, page_size, 64, len(codes), torch.uint8, (codes, scales)
    )


@triton.jit(
    do_not_specialize=[
        "live",
        "qrow",
        "qhead",
        "qbyte",
        "srow",
        "shead",
        "wrow",
        "whead",
        "astride",
        "bstride",
    ],
    do_not_specialize_on_alignment=["starts", "ends"],
)
def _bind_mxfp4_index_queries(
    q,
    sf,
    w,
    starts,
    ends,
    oq,
    osf,
    ow,
    oa,
    ob,
    live,
    qrow,
    qhead,
    qbyte,
    srow,
    shead,
    wrow,
    whead,
    astride,
    bstride,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HEADS)
    elem = tl.arange(0, HEADS * WIDTH)
    qval = tl.load(
        q
        + row * qrow
        + (elem // WIDTH).to(tl.int64) * qhead
        + (elem % WIDTH).to(tl.int64) * qbyte,
        mask=row < live,
        other=0,
    )
    scale = tl.load(sf + row * srow + h.to(tl.int64) * shead, mask=row < live, other=0)
    weight = tl.load(w + row * wrow + h.to(tl.int64) * whead, mask=row < live, other=0)
    end = tl.load(ends + tl.minimum(row, live - 1) * bstride)
    start = tl.load(starts + row * astride, mask=row < live, other=0)
    start = tl.where(row < live, start, end)
    tl.store(oq + row * (HEADS * WIDTH) + elem, qval)
    tl.store(osf + row * HEADS + h, scale)
    tl.store(ow + row * HEADS + h, weight)
    tl.store(oa + row, start)
    tl.store(ob + row, end)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def bind_mxfp4_index_queries(q, sf, weights, starts, ends, *, outputs, enable_pdl):
    """Fill prepared query rows, giving padded rows empty KV ranges."""
    oq, osf, ow, oa, ob = outputs
    _bind_mxfp4_index_queries[(len(oq),)](
        q,
        sf,
        weights,
        starts,
        ends,
        oq,
        osf,
        ow,
        oa,
        ob,
        len(q),
        *q.stride(),
        *sf.stride(),
        *weights.stride(),
        starts.stride(0),
        ends.stride(0),
        HEADS=q.shape[1],
        WIDTH=q.shape[2],
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@triton.jit(do_not_specialize_on_alignment=["lens"])
def _store_throwaway_positions(
    ids, starts, ends, out, lens, TOPK: tl.constexpr, ENABLE_PDL: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    offsets = row * TOPK + tl.arange(0, TOPK)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    start = tl.load(starts + row)
    end = tl.load(ends + row)
    keys = tl.load(ids + offsets)
    tl.store(out + offsets, tl.where(keys >= 0, keys - start, -1))
    tl.store(lens + row, tl.minimum(TOPK, tl.maximum(0, end - start)))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def store_throwaway_positions(ids, starts, ends, out, lens, *, enable_pdl):
    """Convert packed indices to request positions while copying only live rows."""
    _store_throwaway_positions[(len(out),)](
        ids,
        starts,
        ends,
        out,
        lens,
        TOPK=out.shape[1],
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


def gather_mxfp4_index_k_workspace(
    pages: torch.Tensor, slots: torch.Tensor, *, page_size: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return padded E2M1 rows and their four contiguous UE8M0 block scales."""
    codes, words = _gather_index_k(pages, slots, page_size, 64, capacity, torch.uint8)
    return codes, words.view(torch.uint8).reshape(capacity, 4)


def gather_fp8_index_k_workspace_into(pages, slots, *, page_size, codes, scales):
    """Gather FP8 keys into a prepared plan's contiguous E4M3 and FP32 buffers."""
    if (
        codes.shape != (len(codes), 128)
        or scales.shape != (len(codes),)
        or codes.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.float32
        or codes.device != pages.device
        or scales.device != pages.device
        or not codes.is_contiguous()
        or not scales.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous FP8 key codes and FP32 scales on the page device"
        )
    _gather_index_k(
        pages,
        slots,
        page_size,
        128,
        len(codes),
        torch.float32,
        (codes.view(torch.uint8), scales),
    )


def gather_fp8_index_k_workspace(
    pages: torch.Tensor, slots: torch.Tensor, *, page_size: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather a Kimi FP8 key pool with one FP32 scale per key.

    Pages hold 128 code bytes and four identical UE8M0 bytes per slot.
    Return contiguous E4M3 codes and decoded scales, zero-padded to capacity.
    """
    codes, scales = _gather_index_k(
        pages, slots, page_size, 128, capacity, torch.float32
    )
    return codes.view(torch.float8_e4m3fn), scales


def _gather_index_k(
    pages, slots, page_size, code_bytes, capacity, scale_dtype, outputs=None
):
    if (
        pages.ndim != 2
        or pages.dtype != torch.uint8
        or pages.stride(1) != 1
        or code_bytes <= 0
        or (code_bytes & (code_bytes - 1)) != 0
        or pages.shape[1] < int(page_size) * (int(code_bytes) + 4)
    ):
        raise ValueError(
            "gather_index_k_workspace requires a 2-D uint8 page plane with "
            f"unit inner stride and power-of-two code_bytes, got shape={tuple(pages.shape)} "
            f"stride={pages.stride()} dtype={pages.dtype} code_bytes={code_bytes}"
        )
    num_slots = int(slots.numel())
    if capacity < num_slots:
        raise ValueError("key capacity must cover all workspace slots")
    packed = scale_dtype == torch.uint8
    if outputs is None:
        codes = torch.empty(
            (capacity, code_bytes), dtype=torch.uint8, device=pages.device
        )
        scales = torch.empty(
            (capacity, 4) if packed else (capacity,),
            dtype=scale_dtype,
            device=pages.device,
        )
    else:
        codes, scales = outputs
    if capacity:
        slots_flat = slots.reshape(-1)
        if not slots_flat.is_contiguous() or slots_flat.device != pages.device:
            slots_flat = slots_flat.to(device=pages.device).contiguous()
        block = 32 if code_bytes <= 64 else 16
        enable_pdl = pdl_enabled()
        _gather_index_k_workspace_kernel[(triton.cdiv(capacity, block),)](
            pages,
            slots_flat,
            codes,
            scales,
            num_slots,
            capacity,
            pages.stride(0),
            codes.stride(0),
            scales.stride(0),
            PAGE_SIZE=int(page_size),
            CODE_BYTES=int(code_bytes),
            BLOCK=block,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return codes, scales.view(torch.int32).squeeze(-1) if packed else scales


@triton.jit
def _quantize_index_query_heads(
    q_ptr,
    weights_ptr,
    q_out_ptr,
    weights_out_ptr,
    row,  # int64 token row
    head,  # [HEADS_PER_PROGRAM] head indices
    softmax_scale,
    fp8_max,
    amax_floor,
    q_row_stride,
    q_head_stride,
    weights_row_stride,
    heads,
    DIM: tl.constexpr,
):
    # int64: a strided view's head stride times the head index can pass 2**31.
    head = head.to(tl.int64)
    head_mask = head < heads
    cols = tl.arange(0, DIM)
    y = tl.load(
        q_ptr + row * q_row_stride + head[:, None] * q_head_stride + cols[None, :],
        mask=head_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    # TRT-LLM's 1x128 token-group quantizer: amax floored at 1e-10 in the input dtype, IEEE divisions.
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), amax_floor)
    y_s_inv = tl.div_rn(fp8_max, amax)
    y_s = tl.div_rn(1.0, y_s_inv)
    y_q = tl.clamp(y * y_s_inv[:, None], -fp8_max, fp8_max)
    tl.store(
        q_out_ptr + (row * heads + head[:, None]) * DIM + cols[None, :],
        y_q.to(q_out_ptr.dtype.element_ty),
        mask=head_mask[:, None],
    )
    w = tl.load(weights_ptr + row * weights_row_stride + head, mask=head_mask)
    tl.store(
        weights_out_ptr + row * heads + head,
        w.to(tl.float32) * y_s * softmax_scale,
        mask=head_mask,
    )


@triton.jit
def _quantize_index_query_weights_kernel(
    q_ptr,
    weights_ptr,
    q_out_ptr,
    weights_out_ptr,
    softmax_scale,
    fp8_max,
    amax_floor,
    q_row_stride,
    q_head_stride,
    weights_row_stride,
    heads,
    DIM: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    _quantize_index_query_heads(
        q_ptr,
        weights_ptr,
        q_out_ptr,
        weights_out_ptr,
        tl.program_id(0).to(tl.int64),
        tl.program_id(1) * HEADS_PER_PROGRAM + tl.arange(0, HEADS_PER_PROGRAM),
        softmax_scale,
        fp8_max,
        amax_floor,
        q_row_stride,
        q_head_stride,
        weights_row_stride,
        heads,
        DIM,
    )


def _quantize_index_query_weights_args(
    q: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    weights_out: torch.Tensor | None = None,
) -> tuple[tuple, torch.Tensor, torch.Tensor]:
    """Validate :func:`quantize_index_query_weights`' inputs (same arguments).

    Returns ``(args, q_fp8, folded)``: the runtime arguments
    ``_quantize_index_query_weights_kernel`` takes and its two outputs.
    """
    tokens, heads, dim = q.shape
    if dim != 128 or q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("expects [tokens, heads, 128] queries and unit-stride rows")
    if weights.shape != (tokens, heads):
        raise ValueError(f"weights must have shape {(tokens, heads)}")
    q_fp8 = torch.empty(
        (tokens, heads, dim), dtype=torch.float8_e4m3fn, device=q.device
    )
    folded = (
        torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
        if weights_out is None
        else weights_out
    )
    args = (
        q,
        weights,
        q_fp8,
        folded,
        float(softmax_scale),
        float(torch.finfo(torch.float8_e4m3fn).max),
        float(torch.tensor(1e-10, dtype=q.dtype)),
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        heads,
    )
    return args, q_fp8, folded


def quantize_index_query_weights(
    q: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    *,
    weights_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize index queries to E4M3 with one scale per (token, head) and fold
    that scale and ``softmax_scale`` into the head weights, in one launch.

    Bit-exact with NVIDIA's 1x128 token-group ``quantize_fp8`` followed by
    ``combine_topk_weights``, which it replaces on the NVIDIA scoring paths.

    Args:
        q: ``[tokens, heads, 128]`` BF16 index queries, unit stride on the last dim.
        weights: ``[tokens, heads]`` head weights, unit stride on the last dim.
        softmax_scale: Constant score scale folded into the weights.
        weights_out: Optional contiguous combined-weight output; otherwise FP32.

    Returns:
        ``[tokens, heads, 128]`` contiguous E4M3 queries and ``[tokens, heads]``
        contiguous combined weights in ``weights_out``'s dtype, or FP32.
    """
    args, q_fp8, folded = _quantize_index_query_weights_args(
        q, weights, softmax_scale, weights_out
    )
    tokens, heads = q.shape[:2]
    if tokens:
        # One head per program while the grid is small, eight once rows fill the GPU.
        per_program = 1 if tokens * heads <= 4096 else 8
        enable_pdl = pdl_enabled()
        _quantize_index_query_weights_kernel[(tokens, triton.cdiv(heads, per_program))](
            *args,
            DIM=q.shape[2],
            HEADS_PER_PROGRAM=per_program,
            ENABLE_PDL=enable_pdl,
            num_warps=1 if per_program == 1 else 4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return q_fp8, folded


@triton.jit(
    do_not_specialize=[
        "softmax_scale",
        "amax_floor",
        "q_row_stride",
        "q_head_stride",
        "weights_row_stride",
        "heads",
    ]
)
def _quantize_index_query_weights_pow2_kernel(
    q_ptr,
    weights_ptr,
    q_out_ptr,
    weights_out_ptr,
    softmax_scale,
    amax_floor,
    q_row_stride,
    q_head_stride,
    weights_row_stride,
    heads,
    DIM: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    # int64: a strided view's head stride times the head index can pass 2**31.
    head = (tl.program_id(1) * HEADS_PER_PROGRAM + tl.arange(0, HEADS_PER_PROGRAM)).to(
        tl.int64
    )
    head_mask = head < heads
    cols = tl.arange(0, DIM)
    y = tl.load(
        q_ptr + row * q_row_stride + head[:, None] * q_head_stride + cols[None, :],
        mask=head_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    # Ceil-pow2 FP32 scale per (token, head).
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), amax_floor.to(tl.float32))
    scale = amax / FP8_MAX
    tl.static_assert(scale.dtype == tl.float32)
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    y_q = tl.clamp(y * quant_scale[:, None], -FP8_MAX, FP8_MAX).to(
        q_out_ptr.dtype.element_ty
    )
    tl.store(
        q_out_ptr + (row * heads + head[:, None]) * DIM + cols[None, :],
        y_q,
        mask=head_mask[:, None],
    )
    w = tl.load(weights_ptr + row * weights_row_stride + head, mask=head_mask)
    tl.store(
        weights_out_ptr + row * heads + head,
        w.to(tl.float32) * scale * softmax_scale,
        mask=head_mask,
    )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_index_query_weights_pow2(
    q: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    *,
    amax_floor: float,
    weights_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize index queries to E4M3 with ceil-pow2 per-(token, head) scales
    and fold each scale and ``softmax_scale`` into the head weights.

    Matches the NemoChonk indexer quantization:
    ``scale = ceil_pow2(max(amax, amax_floor) / 448)``,
    ``q_fp8 = clamp(q / scale, -448, 448).to(e4m3)``, and
    ``weights_out = weights.float() * scale * softmax_scale``.

    Args:
        q: ``[tokens, heads, 128]`` BF16/FP16 index queries, unit last stride.
        weights: ``[tokens, heads]`` head weights, unit last stride.
        softmax_scale: Score scale folded into weights (``head_dim**-0.5 * heads**-0.5``).
        amax_floor: Finite non-negative floor on per-head amax.
        weights_out: Optional contiguous combined-weight output; otherwise FP32.

    Returns:
        ``[tokens, heads, 128]`` contiguous E4M3 queries and ``[tokens, heads]``
        contiguous combined weights in ``weights_out``'s dtype, or FP32.
    """
    if not (math.isfinite(amax_floor) and amax_floor >= 0.0):
        raise ValueError(
            f"amax_floor must be finite and non-negative, got {amax_floor!r}"
        )
    tokens, heads, dim = q.shape
    if dim != 128 or q.stride(-1) != 1 or weights.stride(-1) != 1:
        raise ValueError("expects [tokens, heads, 128] queries and unit-stride rows")
    if weights.shape != (tokens, heads):
        raise ValueError(f"weights must have shape {(tokens, heads)}")
    q_fp8 = torch.empty(
        (tokens, heads, dim), dtype=torch.float8_e4m3fn, device=q.device
    )
    folded = (
        torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
        if weights_out is None
        else weights_out
    )
    if tokens:
        per_program = 1 if tokens * heads <= 4096 else 8
        enable_pdl = pdl_enabled()
        _quantize_index_query_weights_pow2_kernel[
            (tokens, triton.cdiv(heads, per_program))
        ](
            q,
            weights,
            q_fp8,
            folded,
            float(softmax_scale),
            float(amax_floor),
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            heads,
            DIM=dim,
            HEADS_PER_PROGRAM=per_program,
            FP8_MAX=float(torch.finfo(torch.float8_e4m3fn).max),
            ENABLE_PDL=enable_pdl,
            num_warps=1 if per_program == 1 else 4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return q_fp8, folded


@triton.jit
def _index_k_write_quantize_query_kernel(
    fp8_buf_ptr,
    scale_buf_ptr,
    x_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    loc_ptr,
    write_mask_ptr,
    x_row_stride,
    page_bytes,
    scale_base_off,
    eps,
    q_ptr,
    weights_ptr,
    q_out_ptr,
    weights_out_ptr,
    softmax_scale,
    fp8_max,
    amax_floor,
    q_row_stride,
    q_head_stride,
    weights_row_stride,
    heads,
    HAS_WRITE_MASK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HD: tl.constexpr,
    GROUP: tl.constexpr,
    NG: tl.constexpr,
    BLOCK_NG: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MXFP4: tl.constexpr,
    UE8M0: tl.constexpr,
    DIM: tl.constexpr,
    HEADS_PER_PROGRAM: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    _quantize_index_query_heads(
        q_ptr,
        weights_ptr,
        q_out_ptr,
        weights_out_ptr,
        row,
        block * HEADS_PER_PROGRAM + tl.arange(0, HEADS_PER_PROGRAM),
        softmax_scale,
        fp8_max,
        amax_floor,
        q_row_stride,
        q_head_stride,
        weights_row_stride,
        heads,
        DIM,
    )
    # The first head block of a row also writes its key.
    if block == 0:
        _index_k_layernorm_fp8_scatter_row(
            fp8_buf_ptr,
            scale_buf_ptr,
            x_ptr,
            norm_weight_ptr,
            norm_bias_ptr,
            loc_ptr,
            write_mask_ptr,
            row,
            x_row_stride,
            page_bytes,
            scale_base_off,
            eps,
            HAS_WRITE_MASK,
            PAGE_SIZE,
            HD,
            GROUP,
            NG,
            BLOCK_NG,
            FP8_MAX,
            MXFP4,
            UE8M0,
        )


def index_k_layernorm_fp8_scatter_and_quantize_query(
    buf: torch.Tensor,
    index_k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    loc: torch.Tensor,
    q: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    eps: float,
    page_size: int,
    group_size: int,
    write_mask: torch.Tensor | None,
    softmax_scale: float,
    weights_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write index keys and quantize the same rows' index queries in one launch.

    The plane's bytes are exactly those of ``index_k_layernorm_fp8_scatter(buf,
    index_k, norm_weight, norm_bias, loc, ...)`` and the outputs exactly
    ``quantize_index_query_weights(q, head_weights, softmax_scale)``: each
    program quantizes one block of a row's query heads with that kernel's row
    function, and a row's first block also writes its key with the key
    kernel's, the LayerNorm in one warp as there. CUDA-graph safe; no
    per-batch constexpr.

    Args:
        buf: uint8 ``fp8_scaled`` index-K plane (a slot matrix or a page
            view), as for ``index_k_layernorm_fp8_scatter``.
        index_k: ``[tokens, head_dim]`` pre-norm keys with unit inner stride.
        norm_weight: ``[head_dim]`` LayerNorm weight.
        norm_bias: ``[head_dim]`` LayerNorm bias.
        loc: ``[tokens]`` non-negative integer slot indices.
        q: ``[tokens, heads, 128]`` BF16 index queries, unit last stride.
        head_weights: ``[tokens, heads]`` head weights, unit last stride.
        eps: Positive LayerNorm epsilon.
        page_size: Rows per page of the plane.
        group_size: Key elements per scale; divides ``head_dim``.
        write_mask: Optional bool ``[tokens]`` ownership mask; False rows'
            keys are not written. None writes every row.
        softmax_scale: Score scale folded into the head weights.
        weights_out: Optional contiguous BF16 or FP32 output for the scaled weights.

    Returns:
        ``[tokens, heads, 128]`` contiguous E4M3 queries and ``[tokens,
        heads]`` folded weights in ``weights_out``'s dtype, or FP32 when omitted.
        The index keys are written to ``buf`` in place.
    """
    key_args, key_constexprs = _index_k_layernorm_fp8_scatter_args(
        buf,
        index_k,
        norm_weight,
        norm_bias,
        loc,
        eps=eps,
        page_size=page_size,
        group_size=group_size,
        write_mask=write_mask,
    )
    if weights_out is not None and (
        weights_out.shape != q.shape[:2]
        or weights_out.device != q.device
        or weights_out.dtype not in (torch.bfloat16, torch.float32)
        or not weights_out.is_contiguous()
    ):
        raise ValueError(
            "weights_out must be contiguous BF16 or FP32 [tokens, heads] on the query device"
        )
    query_args, q_fp8, folded = _quantize_index_query_weights_args(
        q, head_weights, softmax_scale, weights_out
    )
    tokens, heads = q.shape[:2]
    if index_k.shape[0] != tokens:
        raise ValueError(
            f"index_k has {index_k.shape[0]} rows and q has {tokens}; the "
            "fused write quantizes the queries of its own rows"
        )
    if tokens:
        enable_pdl = pdl_enabled()
        grid = (tokens, triton.cdiv(heads, _FUSED_QUERY_HEADS_PER_PROGRAM))
        _index_k_write_quantize_query_kernel[grid](
            *key_args,
            *query_args,
            **key_constexprs,
            DIM=q.shape[2],
            HEADS_PER_PROGRAM=_FUSED_QUERY_HEADS_PER_PROGRAM,
            ENABLE_PDL=enable_pdl,
            # One warp: the key's LayerNorm sums in the order of the scatter kernel's.
            num_warps=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    return q_fp8, folded


@triton.jit
def _combine_topk_weights_kernel(
    weights_ptr,
    q_scale_ptr,
    out_ptr,
    softmax_scale,
    weights_row_stride,
    heads,
    numel,
    BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    t = offs // heads
    h = offs % heads
    w = tl.load(weights_ptr + t * weights_row_stride + h, mask=mask).to(tl.float32)
    q_scale = 1.0
    if q_scale_ptr is not None:
        q_scale = tl.load(q_scale_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, w * q_scale * softmax_scale, mask=mask)


def mxfp4_scoring_weights(
    weights: torch.Tensor,
    softmax_scale: float,
    logits_dtype: torch.dtype,
) -> torch.Tensor:
    """Return contiguous MXFP4 head weights with the softmax scale applied."""
    if (
        softmax_scale == 1.0
        and weights.dtype == logits_dtype
        and weights.is_contiguous()
    ):
        return weights
    return combine_topk_weights(
        weights,
        None,
        softmax_scale,
        out=torch.empty(weights.shape, dtype=logits_dtype, device=weights.device),
    )


def combine_topk_weights(
    weights: torch.Tensor,
    q_scale: torch.Tensor | None,
    softmax_scale: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the combined per-(token, head) weights for DSA logits scoring.

    Single-launch, bit-exact equivalent of
    ``(weights.float().unsqueeze(-1) * q_scale * float(softmax_scale)).squeeze(-1)``
    (same fp32 operation order).

    Args:
        weights: ``[tokens, heads]`` bf16/fp16/fp32 indexer weights. The
            leading axis may have any stride (e.g. a column-``split`` view of
            the fused ``wk_weights_proj`` output); only ``stride(-1) == 1``
            is required.
        q_scale: fp32 per-``(token, head)`` dequant scales with
            ``tokens * heads`` elements in row-major order (any unit-trailing
            shape such as ``[tokens * heads, 1]`` or ``[tokens, heads, 1]``),
            or None for unit query scales.
        softmax_scale: Constant score scale folded into the weights.
        out: Optional contiguous combined-weight output; otherwise FP32.

    Returns:
        ``[tokens, heads]`` contiguous combined weights in ``out``'s dtype, or FP32.
    """
    tokens, heads = weights.shape
    if weights.stride(-1) != 1:
        raise ValueError("combine_topk_weights expects unit-stride weights rows")
    if q_scale is not None and q_scale.dtype != torch.float32:
        raise TypeError(f"q_scale must be fp32, got {q_scale.dtype}")
    # The quantizer may pad the per-row scale vector (an alignment multiple of
    # its launch width); real rows lead, padding trails. 16-head indexers hit
    # this on every odd token count.
    if q_scale is not None:
        q_scale = q_scale.reshape(-1)
        if q_scale.numel() < tokens * heads:
            raise ValueError(
                f"q_scale has {q_scale.numel()} entries for {tokens * heads} rows"
            )
        q_scale = q_scale[: tokens * heads]
    if out is None:
        out = torch.empty(tokens, heads, dtype=torch.float32, device=weights.device)
    numel = tokens * heads
    if numel == 0:
        return out
    block = 1024
    enable_pdl = pdl_enabled()
    _combine_topk_weights_kernel[(triton.cdiv(numel, block),)](
        weights,
        q_scale,
        out,
        float(softmax_scale),
        weights.stride(0),
        heads,
        numel,
        BLOCK=block,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        num_stages=1,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return out


# CUDA caps grid.y at 65,535 blocks; launches step by a multiple of 16 below
# it so every block_base shares one integer specialization.
_MAX_GRID_Y_BLOCKS = 65_520


@triton.jit(
    do_not_specialize=[
        "block_table_stride",
        "logits_stride",
        "max_seq_len",
        "block_base",
    ]
)
def _dsa_decode_logits_fp8_kernel(
    q,
    index_k_fp8,
    index_k_scale,
    weights,
    seq_lens,
    block_table,
    logits,
    block_table_stride,
    logits_stride,
    query_requests,
    EXPLICIT_ROWS: tl.constexpr,
    INITIAL_TOKENS: tl.constexpr,
    LOCAL_TOKENS: tl.constexpr,
    page_size: tl.constexpr,
    row_bytes: tl.constexpr,
    page_stride_bytes: tl.constexpr,
    max_seq_len,
    # First key block of this launch (see _MAX_GRID_Y_BLOCKS).
    block_base,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    UE8M0: tl.constexpr,
    num_groups: tl.constexpr,
    softmax_scale: tl.constexpr,
    q_len_per_req: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0)
    # int64: (token * num_heads + head) * head_dim can pass 2**31.
    token_base = token.to(tl.int64) * num_heads
    block_id = block_base + tl.program_id(1)
    offsets = block_id * BLOCK_N + tl.arange(0, BLOCK_N)
    if EXPLICIT_ROWS:
        # seq_lens is per token here; indexing it by req would read past the
        # buffer whenever a request ID exceeds the query-tile length.
        req = tl.load(query_requests + token)
        seq_len = tl.load(seq_lens + token)
    else:
        req = token // q_len_per_req
        base = tl.load(seq_lens + req).to(tl.int32)
        seq_len = base - (q_len_per_req - 1) + (token % q_len_per_req)
    seq_len = tl.maximum(seq_len, 0)
    # int64: req * block_table_stride can pass 2**31 for wide page tables.
    table_row = block_table + req.to(tl.int64) * block_table_stride
    valid = offsets < seq_len
    block_idx = offsets // page_size
    block_offset = offsets - block_idx * page_size
    valid = valid & (offsets < max_seq_len)
    if page_size % BLOCK_N == 0:
        # An aligned tile fits within one page, so its ownership is uniform.
        start = block_id * BLOCK_N
        page = tl.load(
            table_row + start // page_size,
            mask=(start < seq_len) & (start < max_seq_len),
            other=-1,
        ).to(tl.int64)
        has_valid = page >= 0
    else:
        page = tl.load(
            table_row + block_idx,
            mask=valid,
            other=-1,
        ).to(tl.int64)
        has_valid = tl.max((valid & (page >= 0)).to(tl.int32), axis=0) > 0
    valid = valid & (page >= 0)
    # Foreign pages and capacity beyond the causal length can leave a whole
    # tile empty. Skip Q/K scoring, but still overwrite its logits for Top-K.
    scores = tl.full((BLOCK_N,), -float("inf"), tl.float32)
    if has_valid:
        fp8_base = page * page_stride_bytes + block_offset * head_dim
        scale_base = (
            page * (page_stride_bytes // 4)
            + (page_size * head_dim) // 4
            + block_offset * num_groups
        )
        scores = tl.zeros((BLOCK_N,), tl.float32)

        dim_offsets = tl.arange(0, BLOCK_D)
        for head in tl.static_range(0, num_heads):
            head_weight = tl.load(weights + token_base + head).to(tl.float32)
            head_score = tl.zeros((BLOCK_N,), tl.float32)
            for dim_start in tl.static_range(0, head_dim, BLOCK_D):
                dims = dim_start + dim_offsets
                q_vals = tl.load(
                    q + (token_base + head) * head_dim + dims,
                    mask=dims < head_dim,
                    other=0.0,
                ).to(tl.float32)
                k_vals = tl.load(
                    index_k_fp8 + fp8_base[:, None] + dims[None, :],
                    mask=valid[:, None] & (dims[None, :] < head_dim),
                    other=0.0,
                ).to(tl.float32)
                k_scale = index_k_scale_value(
                    tl.load(
                        index_k_scale + scale_base + dim_start // 128,
                        mask=valid,
                        other=0,
                    ),
                    UE8M0,
                )
                head_score += tl.sum(
                    k_vals * k_scale[:, None] * q_vals[None, :], axis=1
                )
            scores += (
                tl.maximum(head_score, 0.0, propagate_nan=tl.PropagateNan.ALL)
                * head_weight
            )

        scores *= softmax_scale
        forced = (offsets < INITIAL_TOKENS) | (offsets >= seq_len - LOCAL_TOKENS)
        scores = tl.where(forced, float("inf"), scores)
        scores = tl.where(valid & (scores == scores), scores, -float("inf"))
    tl.store(
        logits + token.to(tl.int64) * logits_stride + offsets,
        scores,
        mask=offsets < max_seq_len,
    )


@triton.jit
def _dsa_prefill_logits_fp8_kernel(
    q,
    index_k_fp8,
    index_k_scale,
    weights,
    kv_workspace_slots,
    row_starts,
    row_ends,
    logits,
    # Both derive from the batch's total KV length, which differs for every
    # request.  As ``tl.constexpr`` they would key the JIT cache, forcing a
    # fresh compile per prompt; they are only used for bounds masking and
    # address arithmetic, so a runtime value is equivalent.
    logits_stride,
    seq_len_sum,
    # First key block of this launch: grid.y is capped, so long workspaces
    # take several launches.
    block_base,
    page_size: tl.constexpr,
    row_bytes: tl.constexpr,
    page_stride_bytes: tl.constexpr,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    UE8M0: tl.constexpr,
    num_groups: tl.constexpr,
    softmax_scale: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0)
    block_id = block_base + tl.program_id(1)
    positions = block_id.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_start = tl.load(row_starts + token).to(tl.int64)
    row_end = tl.load(row_ends + token)
    rows = row_start + positions
    valid = (rows < row_end) & (rows < seq_len_sum)
    slots = tl.load(kv_workspace_slots + rows, mask=valid, other=0).to(tl.int64)
    page = slots // page_size
    block_offset = slots - page * page_size
    valid = valid & (page >= 0)
    fp8_base = page * page_stride_bytes + block_offset * head_dim
    scale_base = (
        page * (page_stride_bytes // 4)
        + (page_size * head_dim) // 4
        + block_offset * num_groups
    )
    scores = tl.zeros((BLOCK_N,), tl.float32)

    dim_offsets = tl.arange(0, BLOCK_D)
    token_base = token.to(tl.int64) * num_heads
    for head in tl.static_range(0, num_heads):
        head_weight = tl.load(weights + token_base + head).to(tl.float32)
        head_score = tl.zeros((BLOCK_N,), tl.float32)
        for dim_start in tl.static_range(0, head_dim, BLOCK_D):
            dims = dim_start + dim_offsets
            q_vals = tl.load(
                q + (token_base + head) * head_dim + dims,
                mask=dims < head_dim,
                other=0.0,
            ).to(tl.float32)
            k_vals = tl.load(
                index_k_fp8 + fp8_base[:, None] + dims[None, :],
                mask=valid[:, None] & (dims[None, :] < head_dim),
                other=0.0,
            ).to(tl.float32)
            k_scale = index_k_scale_value(
                tl.load(
                    index_k_scale + scale_base + dim_start // 128,
                    mask=valid,
                    other=0,
                ),
                UE8M0,
            )
            head_score += tl.sum(k_vals * k_scale[:, None] * q_vals[None, :], axis=1)
        scores += (
            tl.maximum(head_score, 0.0, propagate_nan=tl.PropagateNan.ALL) * head_weight
        )

    scores *= softmax_scale
    scores = tl.where(valid, scores, -float("inf"))
    tl.store(
        logits + token.to(tl.int64) * logits_stride + positions,
        scores,
        mask=positions < seq_len_sum,
    )


def _check_q_weights(q: torch.Tensor, weights: torch.Tensor) -> None:
    if q.dtype != torch.bfloat16:
        raise TypeError(f"DSA Triton top-k expects BF16 q, got {q.dtype}")
    if weights.dtype != torch.float32:
        raise TypeError(f"DSA Triton top-k expects FP32 weights, got {weights.dtype}")
    if q.dim() != 3:
        raise ValueError(f"q must be [tokens, heads, dim], got {tuple(q.shape)}")
    if weights.shape != q.shape[:2]:
        raise ValueError(
            "weights must be [tokens, heads] matching q, got "
            f"weights={tuple(weights.shape)}, q={tuple(q.shape)}"
        )
    if q.shape[2] % 64 != 0:
        raise ValueError(
            f"DSA Triton top-k requires dim multiple of 64, got {q.shape[2]}"
        )


def _check_packed_fp8_inputs(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    page_size: int,
) -> tuple[int, int]:
    _check_q_weights(q, weights)
    if q.shape[2] % 128 != 0:
        raise ValueError(
            f"DSA Triton FP8 top-k requires dim multiple of 128, got {q.shape[2]}"
        )
    if index_k_cache.dtype != torch.uint8:
        raise TypeError(
            "DSA Triton FP8 top-k expects uint8 packed index_k_cache, got "
            f"{index_k_cache.dtype}"
        )
    row_bytes = q.shape[2] + q.shape[2] // 128 * 4
    if index_k_cache.dim() != 2:
        raise ValueError(
            "index_k_cache must be a packed slot matrix or page-planar matrix, "
            f"got shape {tuple(index_k_cache.shape)}"
        )
    page_bytes = int(page_size) * row_bytes
    if index_k_cache.shape[1] == row_bytes:
        if not index_k_cache.is_contiguous():
            raise ValueError("packed index_k_cache must be contiguous")
        if index_k_cache.shape[0] % int(page_size) != 0:
            raise ValueError(
                "index_k_cache slot count must be divisible by page_size, got "
                f"slots={index_k_cache.shape[0]}, page_size={page_size}"
            )
        page_stride_bytes = page_bytes
    elif (
        index_k_cache.shape[1] >= page_bytes
        and index_k_cache.stride(1) == 1
        and index_k_cache.stride(0) >= page_bytes
    ):
        page_stride_bytes = index_k_cache.stride(0)
    else:
        raise ValueError(
            "index_k_cache must be contiguous [slots, row_bytes] or page-planar "
            f"[pages, at least {page_bytes} bytes], got "
            f"shape={tuple(index_k_cache.shape)}, stride={index_k_cache.stride()}"
        )
    if index_k_cache.storage_offset() % 4 or page_stride_bytes % 4:
        raise ValueError("index_k_cache page storage must be float32 aligned")
    return row_bytes, page_stride_bytes


@triton.jit
def _fp32_to_ordered_key(x):
    bits = x.to(tl.uint32, bitcast=True)
    sign = bits & 0x80000000
    return bits ^ tl.where(sign != 0, 0xFFFFFFFF, 0x80000000)


@triton.jit
def _ordered_key_to_fp32(x):
    sign = x & 0x80000000
    bits = x ^ tl.where(sign != 0, 0x80000000, 0xFFFFFFFF)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _topk_row_length(seq_lens, row, seq_lens_stride, n_cols):
    length = n_cols
    if seq_lens is not None:
        length = tl.minimum(
            tl.maximum(tl.load(seq_lens + row * seq_lens_stride), 0), n_cols
        ).to(tl.int32)
    return length


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "logits_col_stride",
        "out_stride",
        "seq_lens_stride",
        "n_cols",
    ]
)
def _dsa_logits_topk_kernel(
    logits,
    out,
    seq_lens,
    # Runtime values: these track the batch's KV length, so keying the JIT
    # cache on them recompiles per request.  ``n_cols_padded`` stays a
    # constexpr -- it is a power of two that drives the unroll below.
    logits_stride,
    logits_col_stride,
    out_stride,
    seq_lens_stride,
    n_cols,
    n_cols_padded: tl.constexpr,
    topk: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # int64: row * logits_stride can pass 2**31 for wide logits.
    row = tl.program_id(0).to(tl.int64)
    row_cols = _topk_row_length(seq_lens, row, seq_lens_stride, n_cols)
    # Valid columns have a positive index key, so zero is an invalid sentinel.
    acc = tl.zeros((1, topk), dtype=tl.uint64)
    for tile in tl.static_range(n_cols_padded // BLOCK_N - 1, -1, -1):
        if tile * BLOCK_N < row_cols:
            offsets = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            values = tl.load(
                logits + row * logits_stride + offsets * logits_col_stride,
                mask=offsets < row_cols,
                other=-float("inf"),
            )
            value_keys = _fp32_to_ordered_key(values).to(tl.uint64)
            index_keys = (n_cols_padded - offsets).to(tl.uint64)
            packed = (value_keys << 32) | index_keys
            acc = tl.bitonic_merge(acc)
            acc = tl.maximum(acc, tl.topk(packed[None, :], topk, dim=1))

    acc = tl.sort(acc, dim=1, descending=True)
    top_offsets = tl.arange(0, topk)
    packed_top = tl.reshape(acc, (topk,))
    indices = n_cols_padded - (packed_top & 0xFFFFFFFF).to(tl.int32)
    values = _ordered_key_to_fp32((packed_top >> 32).to(tl.uint32))
    valid_top = (top_offsets < row_cols) & (indices >= 0) & (indices < row_cols)
    valid_top = valid_top & (values != -float("inf"))
    tl.store(
        out + row * out_stride + top_offsets,
        tl.where(valid_top, indices, -1),
        mask=top_offsets < topk,
    )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "logits_col_stride",
        "seq_lens_stride",
        "hist_tiles",
        "n_cols",
    ]
)
def _dsa_radix_hist_kernel(
    logits,
    prefixes,
    hist,
    seq_lens,
    logits_stride,
    logits_col_stride,
    seq_lens_stride,
    hist_tiles,
    n_cols,
    shift: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # int64: row * logits_stride can pass 2**31 for wide logits.
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    row_cols = _topk_row_length(seq_lens, row, seq_lens_stride, n_cols)
    if tile * BLOCK_N < row_cols:
        offsets = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offsets < row_cols
        values = tl.load(
            logits + row * logits_stride + offsets * logits_col_stride,
            mask=mask,
            other=-float("inf"),
        )
        keys = _fp32_to_ordered_key(values)
        if shift == 28:
            prefix_match = mask
        else:
            prefix = tl.load(prefixes + row).to(tl.uint32)
            prefix_match = (keys >> (shift + 4)) == prefix
        bucket = (keys >> shift) & 0xF
        base = (row * hist_tiles + tile) * 16
        for b in tl.static_range(0, 16):
            count = tl.sum(tl.where(mask & prefix_match & (bucket == b), 1, 0))
            tl.store(hist + base + b, count)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["seq_lens_stride", "hist_tiles", "n_cols"])
def _dsa_radix_update_kernel(
    prefixes,
    remaining,
    hist,
    seq_lens,
    seq_lens_stride,
    hist_tiles,
    n_cols,
    topk: tl.constexpr,
    INITIAL_PASS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_TILES: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # int64: row * hist_tiles * 16 can pass 2**31 for many wide rows.
    row = tl.program_id(0).to(tl.int64)
    row_cols = _topk_row_length(seq_lens, row, seq_lens_stride, n_cols)
    tile_offsets = tl.arange(0, BLOCK_TILES)
    # Histogram tiles outside this row's frontier were never written.
    tile_mask = tile_offsets < tl.cdiv(row_cols, BLOCK_N)
    row_hist = hist + row * hist_tiles * 16
    if INITIAL_PASS:
        kth = tl.minimum(topk, row_cols)
        prefix = tl.full((), 0, tl.uint32)
    else:
        kth = tl.load(remaining + row).to(tl.int32)
        prefix = tl.load(prefixes + row).to(tl.uint32)
    cumulative = tl.full((), 0, dtype=tl.int32)
    selected = tl.full((), 0, dtype=tl.uint32)
    selected_remaining = kth
    found = False
    for b_desc in tl.static_range(0, 16):
        b = 15 - b_desc
        counts = tl.load(row_hist + tile_offsets * 16 + b, mask=tile_mask, other=0)
        count = tl.sum(counts).to(tl.int32)
        take = (found == False) & (kth <= cumulative + count)
        selected = tl.where(take, b, selected)
        selected_remaining = tl.where(take, kth - cumulative, selected_remaining)
        cumulative += tl.where(found == False, count, 0)
        found = found | take
    tl.store(prefixes + row, (prefix << 4) | selected)
    tl.store(remaining + row, selected_remaining)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "logits_col_stride",
        "out_stride",
        "seq_lens_stride",
        "n_cols",
    ]
)
def _dsa_radix_scatter_kernel(
    logits,
    prefixes,
    remaining,
    out_values,
    out_indices,
    seq_lens,
    logits_stride,
    logits_col_stride,
    out_stride,
    seq_lens_stride,
    n_cols,
    topk: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # int64: row * logits_stride can pass 2**31 for wide logits.
    row = tl.program_id(0).to(tl.int64)
    row_cols = _topk_row_length(seq_lens, row, seq_lens_stride, n_cols)
    top_offsets = tl.arange(0, topk)
    tl.store(out_values + row * out_stride + top_offsets, -float("inf"))
    tl.store(out_indices + row * out_stride + top_offsets, -1)

    threshold = tl.load(prefixes + row).to(tl.uint32)
    keep_equal = tl.load(remaining + row).to(tl.int32)
    count_greater = tl.minimum(topk, row_cols) - keep_equal
    num_greater = tl.full((), 0, dtype=tl.int32)
    num_equal = tl.full((), 0, dtype=tl.int32)
    for start in tl.range(0, row_cols, BLOCK_N):
        offsets = start + tl.arange(0, BLOCK_N)
        mask = offsets < row_cols
        values = tl.load(
            logits + row * logits_stride + offsets * logits_col_stride,
            mask=mask,
            other=-float("inf"),
        )
        finite = values != -float("inf")
        keys = _fp32_to_ordered_key(values)
        greater = mask & finite & (keys > threshold)
        equal = mask & finite & (keys == threshold)

        greater_pos = num_greater + tl.cumsum(greater.to(tl.int32), 0) - 1
        greater_mask = greater & (greater_pos < topk)
        tl.store(
            out_values + row * out_stride + greater_pos,
            values,
            mask=greater_mask,
        )
        tl.store(
            out_indices + row * out_stride + greater_pos,
            offsets,
            mask=greater_mask,
        )
        num_greater += tl.sum(greater.to(tl.int32))

        equal_pos = count_greater + num_equal + tl.cumsum(equal.to(tl.int32), 0) - 1
        equal_mask = (
            equal & (equal_pos < topk) & (equal_pos < count_greater + keep_equal)
        )
        tl.store(
            out_values + row * out_stride + equal_pos,
            values,
            mask=equal_mask,
        )
        tl.store(
            out_indices + row * out_stride + equal_pos,
            offsets,
            mask=equal_mask,
        )
        num_equal += tl.sum(equal.to(tl.int32))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["stride"])
def _dsa_radix_sort_selected_kernel(
    values,
    indices,
    out,
    stride,
    n_cols_padded: tl.constexpr,
    topk: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    # int64: row * stride passes 2**31 once rows * topk does (2**20 rows at
    # topk 2048).
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, topk)
    vals = tl.load(values + row * stride + offsets)
    idx = tl.load(indices + row * stride + offsets).to(tl.int32)
    valid = idx >= 0
    value_keys = _fp32_to_ordered_key(vals).to(tl.uint64)
    index_keys = (n_cols_padded - idx).to(tl.uint64)
    packed = (value_keys << 32) | index_keys
    packed = tl.where(valid, packed, tl.zeros_like(packed))
    packed = tl.sort(packed[None, :], dim=1, descending=True)
    packed = tl.reshape(packed, (topk,))
    sorted_idx = n_cols_padded - (packed & 0xFFFFFFFF).to(tl.int32)
    sorted_vals = _ordered_key_to_fp32((packed >> 32).to(tl.uint32))
    valid = (
        (sorted_idx >= 0)
        & (sorted_idx < n_cols_padded)
        & (sorted_vals != -float("inf"))
    )
    tl.store(out + row * stride + offsets, tl.where(valid, sorted_idx, -1))
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _is_power_of_2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _next_power_of_2(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (int(value) - 1).bit_length()


def _radix_topk(
    logits: torch.Tensor,
    topk: int,
    *,
    seq_lens: torch.Tensor | None,
    enable_pdl: bool,
) -> torch.Tensor:
    rows, cols = logits.shape
    block_n = _RADIX_TOPK_BLOCK_N
    tiles = triton.cdiv(cols, block_n)
    hist = torch.empty((rows, tiles, 16), dtype=torch.int32, device=logits.device)
    # The first radix pass initializes both arrays from each row's valid length.
    prefixes = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    remaining = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    out_values = torch.empty((rows, topk), dtype=torch.float32, device=logits.device)
    out_indices = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    block_tiles = _next_power_of_2(tiles)
    seq_lens_stride = 0 if seq_lens is None else seq_lens.stride(0)
    use_pdl = bool(enable_pdl and _is_nvidia)
    # Keep stage releases late to limit resource use by waiting successor CTAs.
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}

    for shift in range(28, -1, -4):
        _dsa_radix_hist_kernel[(rows, tiles)](
            logits,
            prefixes,
            hist,
            seq_lens,
            logits.stride(0),
            logits.stride(1),
            seq_lens_stride,
            tiles,
            n_cols=cols,
            shift=shift,
            BLOCK_N=block_n,
            ENABLE_PDL=use_pdl,
            num_warps=8,
            num_stages=1,
            **pdl_kwargs,
        )
        _dsa_radix_update_kernel[(rows,)](
            prefixes,
            remaining,
            hist,
            seq_lens,
            seq_lens_stride,
            hist_tiles=tiles,
            n_cols=cols,
            topk=int(topk),
            INITIAL_PASS=shift == 28,
            BLOCK_N=block_n,
            BLOCK_TILES=block_tiles,
            ENABLE_PDL=use_pdl,
            num_warps=8,
            num_stages=1,
            **pdl_kwargs,
        )

    _dsa_radix_scatter_kernel[(rows,)](
        logits,
        prefixes,
        remaining,
        out_values,
        out_indices,
        seq_lens,
        logits.stride(0),
        logits.stride(1),
        out_indices.stride(0),
        seq_lens_stride,
        n_cols=cols,
        topk=int(topk),
        BLOCK_N=block_n,
        ENABLE_PDL=use_pdl,
        num_warps=8,
        num_stages=1,
        **pdl_kwargs,
    )
    _dsa_radix_sort_selected_kernel[(rows,)](
        out_values,
        out_indices,
        out,
        out.stride(0),
        n_cols_padded=_next_power_of_2(max(cols, int(topk))),
        topk=int(topk),
        ENABLE_PDL=use_pdl,
        num_warps=8,
        num_stages=1,
        **pdl_kwargs,
    )
    return out


def _topk_with_padding(
    logits: torch.Tensor,
    topk: int,
    *,
    seq_lens: torch.Tensor | None,
    enable_pdl: bool,
) -> torch.Tensor:
    topk = int(topk)
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if not _is_power_of_2(topk):
        raise ValueError(f"DSA Triton top-k requires power-of-two topk, got {topk}")
    if logits.dim() != 2:
        raise ValueError(f"logits must be [rows, cols], got {tuple(logits.shape)}")
    if logits.dtype != torch.float32:
        raise TypeError(f"logits must be FP32, got {logits.dtype}")

    rows, cols = logits.shape
    if seq_lens is not None:
        if seq_lens.shape != (rows,):
            raise ValueError(f"seq_lens must be [{rows}], got {tuple(seq_lens.shape)}")
        if seq_lens.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"seq_lens must be int32 or int64, got {seq_lens.dtype}")
        if seq_lens.device != logits.device:
            raise ValueError("seq_lens and logits must be on the same device")
    if rows == 0 or cols == 0:
        return torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    n_cols_padded = _next_power_of_2(max(cols, topk))
    # Unrolled sort cost follows the padded width, including speculative KV padding.
    if n_cols_padded >= _RADIX_TOPK_MIN_COLS:
        return _radix_topk(logits, topk, seq_lens=seq_lens, enable_pdl=enable_pdl)
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    block_n = min(n_cols_padded, 2048)
    block_n = max(block_n, topk)
    if n_cols_padded % block_n != 0:
        raise ValueError(
            "DSA Triton top-k requires padded cols divisible by block size, got "
            f"cols={cols}, padded={n_cols_padded}, block={block_n}"
        )
    use_pdl = bool(enable_pdl and _is_nvidia)
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _dsa_logits_topk_kernel[(rows,)](
        logits,
        out,
        seq_lens,
        logits.stride(0),
        logits.stride(1),
        out.stride(0),
        0 if seq_lens is None else seq_lens.stride(0),
        n_cols=cols,
        n_cols_padded=n_cols_padded,
        topk=topk,
        BLOCK_N=block_n,
        ENABLE_PDL=use_pdl,
        num_warps=8,
        num_stages=1,
        **pdl_kwargs,
    )
    return out


def triton_topk_from_logits(
    logits: torch.Tensor,
    topk: int,
    *,
    seq_lens: torch.Tensor | None,
    enable_pdl: bool,
) -> torch.Tensor:
    """Select per-row top-k column indices from a materialized logits matrix.

    This is the selection backend behind the DSA prefill/decode top-k entry
    points, exposed for other indexers that materialize their own scores
    (e.g. the Qwen4-Exp QSA block top-k ``logits`` path). Column counts
    at or above the radix threshold switch to the radix selection pipeline
    automatically.

    Args:
        logits: FP32 scores shaped ``[rows, cols]``. Invalid entries within
            each row's valid prefix must be ``-inf``; entries after that
            prefix are never read and may be uninitialized.
        topk: Entries selected per row; must be a power of two.
        seq_lens: Int32 or int64 valid prefix lengths shaped ``[rows]`` on
            the logits device, clamped to ``[0, cols]`` in-kernel. Pass None
            to select over the full width. Strided scores and lengths are
            read directly without materializing contiguous copies.
        enable_pdl: Overlap the selection launch with the producer kernel
            on NVIDIA GPUs via programmatic dependent launch.

    Returns:
        Int32 column indices shaped ``[rows, topk]``; invalid entries are
        ``-1``.
    """

    return _topk_with_padding(logits, topk, seq_lens=seq_lens, enable_pdl=enable_pdl)


def dsa_decode_topk_fp8(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    topk_layout: str = "global_slots",
    block_table_base_offsets: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_bytes, page_stride_bytes = _check_packed_fp8_inputs(
        q, index_k_cache, weights, page_size
    )
    q_len_per_req = int(q_len_per_req)
    if q_len_per_req < 1 or q.shape[0] % q_len_per_req != 0:
        raise ValueError(
            f"q_len_per_req={q_len_per_req} must divide tokens={q.shape[0]}"
        )
    num_reqs = q.shape[0] // q_len_per_req
    if seq_lens.dim() != 1 or seq_lens.numel() != num_reqs:
        raise ValueError(
            "seq_lens must be [num_reqs], got "
            f"{tuple(seq_lens.shape)} for q={tuple(q.shape)}, "
            f"q_len_per_req={q_len_per_req}"
        )
    if block_table.dim() != 2 or block_table.shape[0] < num_reqs:
        raise ValueError(
            "block_table must have at least one row per request, got "
            f"block_table={tuple(block_table.shape)}, num_reqs={num_reqs}"
        )
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if q.shape[0] == 0:
        return (
            (
                torch.empty((0, int(topk)), dtype=torch.int32, device=q.device)
                if out is None
                else out
            ),
            (
                torch.empty((0,), dtype=torch.int32, device=q.device)
                if lens_out is None
                else lens_out
            ),
        )
    if not q.is_cuda:
        raise RuntimeError("DSA Triton FP8 decode top-k requires CUDA tensors")

    q = q.contiguous()
    weights = weights.contiguous()
    seq_lens = seq_lens.to(device=q.device, dtype=torch.int32).contiguous()
    block_table = block_table.to(device=q.device, dtype=torch.int32)
    # The kernel reads rows through stride(0) and needs only unit columns, so
    # a row-strided table (a view of a wider one) is used as is.
    if block_table.stride(1) != 1:
        block_table = block_table.contiguous()
    max_seq_len = int(block_table.shape[1]) * int(page_size)
    logits = torch.empty(
        (q.shape[0], max_seq_len), dtype=torch.float32, device=q.device
    )
    block_n = 64
    key_blocks = triton.cdiv(max_seq_len, block_n)
    enable_pdl = pdl_enabled()
    for block_base in range(0, key_blocks, _MAX_GRID_Y_BLOCKS):
        grid = (q.shape[0], min(_MAX_GRID_Y_BLOCKS, key_blocks - block_base))
        _dsa_decode_logits_fp8_kernel[grid](
            q,
            index_k_cache.view(torch.float8_e4m3fn),
            index_k_cache.view(torch.int32),
            weights,
            seq_lens,
            block_table,
            logits,
            block_table.stride(0),
            logits.stride(0),
            None,
            EXPLICIT_ROWS=False,
            INITIAL_TOKENS=0,
            LOCAL_TOKENS=0,
            page_size=int(page_size),
            row_bytes=row_bytes,
            page_stride_bytes=page_stride_bytes,
            max_seq_len=max_seq_len,
            block_base=block_base,
            num_heads=q.shape[1],
            head_dim=q.shape[2],
            UE8M0=index_k_scale_ue8m0(),
            num_groups=q.shape[2] // 128,
            softmax_scale=float(softmax_scale),
            q_len_per_req=q_len_per_req,
            BLOCK_N=block_n,
            BLOCK_D=64,
            ENABLE_PDL=enable_pdl,
            num_warps=4,
            num_stages=1,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    local_topk_offsets = _topk_with_padding(
        logits, int(topk), seq_lens=None, enable_pdl=enable_pdl
    )
    return local_topk_to_global_slots(
        local_topk_offsets=local_topk_offsets,
        block_table=block_table,
        block_size=int(page_size),
        seq_lens=seq_lens,
        q_len_per_req=q_len_per_req,
        topk_layout=topk_layout,
        block_table_base_offsets=block_table_base_offsets,
        out=out,
        lens_out=lens_out,
    )


def dsa_prefill_topk_fp8(
    q: torch.Tensor,
    index_k_cache: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_bytes, page_stride_bytes = _check_packed_fp8_inputs(
        q, index_k_cache, weights, page_size
    )
    if kv_workspace_slots.dim() != 1:
        raise ValueError(
            f"kv_workspace_slots must be 1-D, got {tuple(kv_workspace_slots.shape)}"
        )
    if row_starts.shape != (q.shape[0],) or row_ends.shape != (q.shape[0],):
        raise ValueError(
            "row_starts/row_ends must be [tokens], got "
            f"row_starts={tuple(row_starts.shape)}, row_ends={tuple(row_ends.shape)}, "
            f"q={tuple(q.shape)}"
        )
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")
    if out is None:
        out = torch.empty((q.shape[0], int(topk)), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    out.fill_(-1)
    lens_out.zero_()
    if q.shape[0] == 0:
        return out, lens_out
    if not q.is_cuda:
        raise RuntimeError("DSA Triton FP8 prefill top-k requires CUDA tensors")

    q = q.contiguous()
    weights = weights.contiguous()
    kv_workspace_slots = kv_workspace_slots.to(
        device=q.device, dtype=torch.int64
    ).contiguous()
    row_starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    row_ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    seq_len_sum = int(kv_workspace_slots.numel())
    candidate_lens = (row_ends - row_starts).clamp_min(0)
    lens_out.copy_(
        torch.minimum(candidate_lens, torch.full_like(candidate_lens, int(topk)))
    )
    if seq_len_sum == 0:
        return out, lens_out

    if max_logits_bytes is None:
        max_query_rows = q.shape[0]
    else:
        max_query_rows = max(1, int(max_logits_bytes) // (max(seq_len_sum, 1) * 4))
    block_n = 64
    enable_pdl = pdl_enabled()
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        logits = torch.empty(
            (end - start, seq_len_sum), dtype=torch.float32, device=q.device
        )
        key_blocks = triton.cdiv(seq_len_sum, block_n)
        for block_base in range(0, key_blocks, _MAX_GRID_Y_BLOCKS):
            grid = (end - start, min(_MAX_GRID_Y_BLOCKS, key_blocks - block_base))
            _dsa_prefill_logits_fp8_kernel[grid](
                q[start:end],
                index_k_cache.view(torch.float8_e4m3fn),
                index_k_cache.view(torch.int32),
                weights[start:end],
                kv_workspace_slots,
                row_starts[start:end],
                row_ends[start:end],
                logits,
                logits.stride(0),
                seq_len_sum=seq_len_sum,
                block_base=block_base,
                page_size=int(page_size),
                row_bytes=row_bytes,
                page_stride_bytes=page_stride_bytes,
                num_heads=q.shape[1],
                head_dim=q.shape[2],
                UE8M0=index_k_scale_ue8m0(),
                num_groups=q.shape[2] // 128,
                softmax_scale=float(softmax_scale),
                BLOCK_N=block_n,
                BLOCK_D=64,
                ENABLE_PDL=enable_pdl,
                num_warps=4,
                num_stages=1,
                **({"launch_pdl": True} if enable_pdl else {}),
            )
        positions = _topk_with_padding(
            logits, int(topk), seq_lens=candidate_lens[start:end], enable_pdl=enable_pdl
        )
        out[start:end].copy_(positions)
    return out, lens_out


def _triton_dsa_decode_topk_fp8_impl(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    topk_layout: str = "global_slots",
    block_table_base_offsets: torch.Tensor | None = None,
    index_k_cache: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if index_k_cache is None:
        raise RuntimeError("Triton DSA paged top-k requires packed FP8 index_k_cache")
    if weights.dtype != torch.float32:
        weights = weights.float()
    if q.dtype == torch.float8_e4m3fn:
        if q_scales is not None:
            weights = weights * q_scales.float()
        q = q.to(torch.bfloat16)
    return dsa_decode_topk_fp8(
        q,
        index_k_cache,
        weights,
        seq_lens,
        block_table,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        topk_layout=topk_layout,
        block_table_base_offsets=block_table_base_offsets,
        out=out,
        lens_out=lens_out,
    )


def _triton_dsa_prefill_topk_fp8_impl(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    softmax_scale: float,
    index_k_cache: torch.Tensor | None = None,
    page_size: int | None = None,
    q_scales: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if index_k_cache is None or page_size is None:
        raise RuntimeError(
            "Triton DSA top-k requires packed FP8 index_k_cache and page_size"
        )
    if weights.dtype != torch.float32:
        weights = weights.float()
    if q.dtype == torch.float8_e4m3fn:
        if q_scales is not None:
            weights = weights * q_scales.float()
        q = q.to(torch.bfloat16)
    return dsa_prefill_topk_fp8(
        q,
        index_k_cache,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        page_size=page_size,
        topk=topk,
        softmax_scale=softmax_scale,
        max_logits_bytes=max_logits_bytes,
        out=out,
        lens_out=lens_out,
    )


__all__ = [
    "combine_topk_weights",
    "mxfp4_scoring_weights",
    "dsa_decode_topk_fp8",
    "dsa_prefill_topk_fp8",
    "gather_fp8_index_k_workspace",
    "gather_index_k_workspace",
    "index_k_layernorm_fp8_scatter_and_quantize_query",
    "triton_topk_from_logits",
    "local_topk_to_global_slots",
    "mark_forced_initial_local_logits",
    "quantize_index_query_weights",
    "quantize_index_query_weights_pow2",
    "prefill_topk_to_global_slots",
]
