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

"""Low-level Ascend BF16 DSA operator adapters."""

from __future__ import annotations

import os

import torch
import torch_npu
from tokenspeed_kernel_npu._triton import tl, triton
from tokenspeed_kernel_npu.ops.qcp_prefill import AscendQCPPrefillTransport


@triton.jit(do_not_specialize=("rows", "cap", "page"))
def _scatter(
    X,
    Y,
    Loc,
    rows,
    cap,
    page,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_WIDTH_128: tl.constexpr,
    USE_TILE_32: tl.constexpr,
):
    # Persistent scatter: decode-sized inputs (<=512 rows) process ~4 rows per AIV
    # across up to 48 AIVs to amortize dynamic-arg block dispatch; prefill-sized
    # inputs (>512 rows) tile 32 rows per step to skip null/foreign tiles in O(1)
    # and coalesce contiguous WIDTH=128 runs.
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    lane_mask = lane < WIDTH

    if not USE_TILE_32:
        r = pid
        while r < rows:
            loc = tl.load(Loc + r).to(tl.int64)
            if (loc >= page) & (loc < cap):
                v = tl.load(X + r * WIDTH + lane, mask=lane_mask, other=0)
                tl.store(Y + loc * WIDTH + lane, v, mask=lane_mask)
            r += n_progs
    else:
        tiles = tl.cdiv(rows, 32)
        tile_off = tl.arange(0, 32)
        t = pid
        while t < tiles:
            first = t * 32
            cnt = tl.minimum(rows - first, 32)
            in_range = tile_off < cnt
            locs = tl.load(Loc + first + tile_off, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (locs >= page) & (locs < cap)
            if tl.sum(valid.to(tl.int32), 0) > 0:
                if IS_WIDTH_128:
                    l4096 = tl.arange(0, 4096)
                    loc0 = tl.load(Loc + first).to(tl.int64)
                    disc = in_range & (locs != loc0 + tile_off)
                    if (
                        (loc0 >= page)
                        & (loc0 + cnt <= cap)
                        & (tl.sum(disc.to(tl.int32), 0) == 0)
                    ):
                        rv = l4096 < cnt * 128
                        v = tl.load(X + first * 128 + l4096, mask=rv, other=0)
                        tl.store(Y + loc0 * 128 + l4096, v, mask=rv)
                    else:
                        for ro in range(32):
                            r = first + ro
                            if r < rows:
                                loc = tl.load(Loc + r).to(tl.int64)
                                if (loc >= page) & (loc < cap):
                                    v = tl.load(
                                        X + r * 128 + lane, mask=lane_mask, other=0
                                    )
                                    tl.store(Y + loc * 128 + lane, v, mask=lane_mask)
                else:
                    for ro in range(32):
                        r = first + ro
                        if r < rows:
                            loc = tl.load(Loc + r).to(tl.int64)
                            if (loc >= page) & (loc < cap):
                                v = tl.load(
                                    X + r * WIDTH + lane, mask=lane_mask, other=0
                                )
                                tl.store(Y + loc * WIDTH + lane, v, mask=lane_mask)
            t += n_progs


@triton.jit
def _owner_nodiv_i32(page_start, base, extra, DEGREE: tl.constexpr):
    """Map aligned token offsets to their QCP producer without vector division."""
    owner = tl.zeros(page_start.shape, dtype=tl.int32)
    owner_start = tl.zeros(page_start.shape, dtype=tl.int32)
    owner_end = tl.full(
        page_start.shape, base + (1 if extra > 0 else 0), dtype=tl.int32
    )
    for rank_idx in tl.static_range(1, DEGREE):
        rank_start = rank_idx * base + tl.minimum(rank_idx, extra)
        rank_end = rank_start + base + (1 if rank_idx < extra else 0)
        ge = page_start >= rank_start
        owner = tl.where(ge, rank_idx, owner)
        owner_start = tl.where(ge, rank_start, owner_start)
        owner_end = tl.where(ge, rank_end, owner_end)
    return owner, owner_start, owner_end


@triton.jit(
    do_not_specialize=[
        "batch",
        "columns",
        "first",
        "rows",
        "total",
        "base",
        "extra",
        "current_rank_stride",
        "history_pages",
        "active_requests",
    ]
)
def _qcp_prefill_metadata(
    Cum,
    Prefix,
    HistoryTable,
    OutTable,
    QCu,
    KCu,
    QuerySeq,
    Scan,
    Direct,
    PatchSlots,
    batch,
    columns,
    first,
    rows,
    total,
    base,
    extra,
    current_rank_stride,
    history_pages,
    active_requests,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    LOG2_PAGE: tl.constexpr,
    DEGREE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Persistent packed-history QCP metadata avoiding vector division and 256-lane gathers."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    off = tl.arange(0, BLOCK)
    page_mask: tl.constexpr = PAGE - 1

    stride_pages = current_rank_stride >> LOG2_PAGE

    if pid == 0:
        cu_dest = 1
        cu_key_total = tl.zeros((), dtype=tl.int64)
        for cu_req in range(batch):
            cu_start = tl.load(Cum + cu_req).to(tl.int32)
            cu_end = tl.load(Cum + cu_req + 1).to(tl.int32)
            cu_prefix = tl.load(Prefix + cu_req).to(tl.int32)
            cu_active = (
                (cu_start < first + rows) & (cu_end > first) & (cu_end > cu_start)
            )
            if cu_active:
                cu_local_end = tl.minimum(
                    tl.maximum(first + rows - cu_start, 0), cu_end - cu_start
                )
                cu_key_total += (cu_prefix + cu_local_end).to(tl.int64)
                tl.store(
                    QCu + cu_dest,
                    tl.minimum(tl.maximum(cu_end - first, 0), rows).to(tl.int64),
                )
                tl.store(KCu + cu_dest, cu_key_total)
                cu_dest += 1
        tl.store(QCu, tl.zeros((), dtype=tl.int64))
        tl.store(KCu, tl.zeros((), dtype=tl.int64))

    tiles_per_row = tl.cdiv(columns, BLOCK)
    total_table_tiles = active_requests * tiles_per_row
    t_idx = pid
    while t_idx < total_table_tiles:
        page_compact = t_idx // tiles_per_row
        col_base = (t_idx - page_compact * tiles_per_row) * BLOCK
        page_col = col_base + off
        col_valid = page_col < columns

        page_req = 0
        page_seen = 0
        for cand in range(batch):
            cs = tl.load(Cum + cand).to(tl.int32)
            ce = tl.load(Cum + cand + 1).to(tl.int32)
            act = (cs < first + rows) & (ce > first) & (ce > cs)
            page_req = tl.where(act & (page_seen == page_compact), cand, page_req)
            page_seen += act.to(tl.int32)

        row_base_off = page_req * columns + col_base
        out_base_off = page_compact * columns + col_base
        mapped = tl.load(HistoryTable + row_base_off + off, mask=col_valid, other=0)

        p_begin = tl.load(Cum + page_req).to(tl.int32)
        p_end = tl.load(Cum + page_req + 1).to(tl.int32)
        p_prefix = tl.load(Prefix + page_req).to(tl.int32)
        ext_first_col = p_prefix >> LOG2_PAGE
        ext_last_col = (p_prefix + (p_end - p_begin) + PAGE - 1) >> LOG2_PAGE

        if (col_base + BLOCK > ext_first_col) & (col_base < ext_last_col):
            page_start = p_begin + (page_col << LOG2_PAGE) - p_prefix
            owner, owner_start, owner_end = _owner_nodiv_i32(
                page_start, base, extra, DEGREE
            )
            tail_row = page_start - owner_start
            p_direct = (
                (page_start >= p_begin)
                & (page_start + PAGE <= p_end)
                & ((tail_row & page_mask) == 0)
                & (page_start + PAGE <= owner_end)
            )
            tail_page = history_pages + owner * stride_pages + (tail_row >> LOG2_PAGE)
            mapped = tl.where(p_direct, tail_page, mapped)

        tl.store(OutTable + out_base_off + off, mapped, mask=col_valid)
        t_idx += n_progs

    query_tiles = tl.cdiv(rows, BLOCK)
    q_idx = pid
    while q_idx < query_tiles:
        q_local = q_idx * BLOCK + off
        q_valid = q_local < rows
        q_tok = first + q_local
        q_req = tl.zeros((BLOCK,), dtype=tl.int32)
        q_len = tl.zeros((BLOCK,), dtype=tl.int32)
        q_seen = 0
        for seq_req in range(batch):
            ss = tl.load(Cum + seq_req).to(tl.int32)
            se = tl.load(Cum + seq_req + 1).to(tl.int32)
            sp = tl.load(Prefix + seq_req).to(tl.int32)
            match = (q_tok >= ss) & (q_tok < se)
            q_req = tl.where(match, q_seen, q_req)
            q_seen += ((ss < first + rows) & (se > first) & (se > ss)).to(tl.int32)
            q_len = tl.where(match, sp + q_tok - ss + 1, q_len)
        tl.store(QuerySeq + q_local, q_req, mask=q_valid)
        tl.store(Scan + q_local, tl.minimum(q_len, TOPK), mask=q_valid)
        q_idx += n_progs

    cur_tiles = tl.cdiv(total, BLOCK)
    c_idx = pid
    while c_idx < cur_tiles:
        tok_base = c_idx * BLOCK
        tok = tok_base + off
        tok_valid = tok < total
        tok_hi = tl.minimum(tok_base + BLOCK, total)

        can_alias = tl.zeros((BLOCK,), dtype=tl.int1)
        patch_i32 = tl.full((BLOCK,), -1, dtype=tl.int32)

        for req in range(batch):
            rs = tl.load(Cum + req).to(tl.int32)
            re = tl.load(Cum + req + 1).to(tl.int32)
            if (rs < tok_hi) & (re > tok_base):
                rp = tl.load(Prefix + req).to(tl.int32)
                hit = (tok >= rs) & (tok < re) & tok_valid
                pos = rp + tok - rs
                pos_mod = pos & page_mask
                page_start = tok - pos_mod
                owner, owner_start, owner_end = _owner_nodiv_i32(
                    page_start, base, extra, DEGREE
                )
                tail_row = page_start - owner_start
                alias_r = (
                    hit
                    & (page_start >= rs)
                    & (page_start + PAGE <= re)
                    & ((tail_row & page_mask) == 0)
                    & (page_start + PAGE <= owner_end)
                )
                can_alias = can_alias | alias_r

                t_lo = tl.maximum(tok_base, rs)
                col0 = (rp + t_lo - rs) >> LOG2_PAGE
                col = pos >> LOG2_PAGE
                row_tbl_base = req * columns
                # BLOCK <= 2 * PAGE guarantees at most 3 pages per request in a tile.
                p0 = tl.load(
                    HistoryTable + row_tbl_base + col0, mask=col0 < columns, other=0
                )
                p1 = tl.load(
                    HistoryTable + row_tbl_base + col0 + 1,
                    mask=(col0 + 1) < columns,
                    other=0,
                )
                p2 = tl.load(
                    HistoryTable + row_tbl_base + col0 + 2,
                    mask=(col0 + 2) < columns,
                    other=0,
                )
                pg = tl.where(col == col0, p0, tl.where(col == col0 + 1, p1, p2))
                patch_i32 = tl.where(
                    hit & (pg > 0), (pg << LOG2_PAGE) + pos_mod, patch_i32
                )

        tl.store(Direct + tok, can_alias.to(tl.uint8), mask=tok_valid)
        tl.store(PatchSlots + tok, patch_i32.to(tl.int64), mask=tok_valid)
        c_idx += n_progs


def interleave_rope(tensor, positions, cos_sin_cache, *, rope_dim):
    """Run the one-sided interleaved RoPE used by FluentLLM's indexer."""
    if tensor.shape[0] == 0:
        return tensor
    rotary = tensor[..., :rope_dim]
    tail = tensor[..., rope_dim:]
    cos_sin = cos_sin_cache.index_select(0, positions.flatten())
    cos, sin = cos_sin.chunk(2, dim=-1)
    cos = cos.repeat(1, 2).view(-1, 1, 1, rope_dim)
    sin = sin.repeat(1, 2).view(-1, 1, 1, rope_dim)
    rotated = torch_npu.npu_interleave_rope(
        rotary.reshape(rotary.shape[0], -1, 1, rope_dim),
        cos,
        sin,
    ).reshape_as(rotary)
    if tail.shape[-1] == 0:
        return rotated
    return torch.cat((rotated, tail), dim=-1)


class AscendDSAKernels:
    def __init__(self):

        library = os.environ.get("TOKENSPEED_LONGCAT_DSA_LIBRARY")
        if library:
            torch.ops.load_library(library)
        else:
            try:
                import flash_ops  # noqa: F401 -- registers torch.ops.custom
            except (ImportError, OSError) as exc:
                raise RuntimeError(
                    "DSA requires flash_ops or TOKENSPEED_LONGCAT_DSA_LIBRARY"
                ) from exc
        self._index = getattr(torch.ops.custom, "npu_lightning_indexer", None)
        self._attention = getattr(
            torch.ops.custom, "npu_sparse_flash_attention_decode", None
        )
        if self._index is None or self._attention is None:
            raise RuntimeError(
                "LongCatDSA needs LightningIndexer and "
                "SparseFlashAttentionDecode operators"
            )
        self._full_scan_chunks = {}

    @staticmethod
    def prepare_qcp_prefill(
        kv_cache,
        index_cache,
        *,
        ranks,
        history_group,
        layout,
    ):
        return AscendQCPPrefillTransport(
            kv_cache,
            index_cache,
            ranks=ranks,
            history_group=history_group,
            layout=layout,
        )

    @staticmethod
    def qcp_prefill_metadata(
        table,
        cumulative,
        prefixes,
        *,
        first,
        rows,
        total,
        per_block,
        degree,
        local_pages,
        current_rank_stride,
        page_size,
        topk,
        active_requests,
        history_table=None,
        patch_slots=None,
        history_pages=None,
    ):
        """Plan final history/current addresses from existing device metadata."""
        del per_block, local_pages
        batch, columns = table.shape
        if (
            history_table is None
            or history_table.shape != table.shape
            or history_table.dtype != torch.int32
            or history_table.device != table.device
            or not history_table.is_contiguous()
            or patch_slots is None
            or patch_slots.shape != (total,)
            or patch_slots.dtype != torch.int64
            or patch_slots.device != table.device
            or not patch_slots.is_contiguous()
            or history_pages is None
            or history_pages < 1
        ):
            raise ValueError(
                "Ascend QCP prefill metadata requires contiguous int32 history_table, "
                "int64 patch_slots, and history_pages >= 1"
            )
        if not 1 <= degree <= 16:
            raise ValueError(
                f"Ascend QCP prefill metadata supports 1 <= degree <= 16, got {degree}"
            )
        if page_size not in (64, 128):
            raise ValueError(
                f"Ascend QCP prefill metadata supports page_size in (64, 128), got {page_size}"
            )
        if current_rank_stride < 0 or current_rank_stride % page_size != 0:
            raise ValueError(
                "Ascend QCP prefill metadata requires nonnegative current_rank_stride "
                f"divisible by page_size={page_size}, got {current_rank_stride}"
            )
        if total < 0 or rows < 0 or active_requests < 0:
            raise ValueError("Ascend QCP prefill metadata counts must be nonnegative")
        if total > 0 and (batch == 0 or columns == 0):
            raise ValueError(
                "Ascend QCP prefill metadata with tokens requires positive batch and columns"
            )
        max_workspace_rows = (
            history_pages + degree * (current_rank_stride // page_size)
        ) * page_size
        if (
            max(total, columns * page_size + total, batch * columns, max_workspace_rows)
            >= 1 << 30
        ):
            raise ValueError(
                "Ascend QCP prefill metadata geometry exceeds int32 kernel bounds (< 2^30)"
            )
        mapped = torch.empty(
            (active_requests, columns), dtype=torch.int32, device=table.device
        )
        qcu = torch.empty(active_requests + 1, dtype=torch.int64, device=table.device)
        kcu = torch.empty_like(qcu)
        sequence = torch.empty(rows, dtype=torch.int32, device=table.device)
        scan = torch.empty_like(sequence)
        direct = torch.empty(total, dtype=torch.uint8, device=table.device)
        if total == 0:
            qcu.zero_()
            kcu.zero_()
            return mapped, qcu, kcu, sequence, scan, direct
        base, extra = divmod(total, degree)
        block = 128 if page_size == 64 else 256
        _qcp_prefill_metadata[(48,)](
            cumulative.contiguous(),
            prefixes.contiguous(),
            history_table,
            mapped if active_requests > 0 else history_table,
            qcu,
            kcu,
            sequence if rows > 0 else history_table,
            scan if rows > 0 else history_table,
            direct,
            patch_slots,
            batch,
            columns,
            first,
            rows,
            total,
            base,
            extra,
            current_rank_stride,
            history_pages,
            active_requests,
            TOPK=topk,
            PAGE=page_size,
            LOG2_PAGE=page_size.bit_length() - 1,
            DEGREE=degree,
            BLOCK=block,
        )
        return mapped, qcu, kcu, sequence, scan, direct

    def prefill_index(
        self,
        query,
        key,
        weights,
        query_cu,
        key_cu,
        table,
        topk,
        initial_tokens,
        window_tokens,
    ):
        """Index one contiguous query span per request against gathered KV pages."""
        indices, _ = torch.ops.custom.mlp_lightning_indexer(
            query.contiguous(),
            key,
            weights.float().contiguous(),
            cur_seq_lengths_query=query_cu,
            cur_seq_lengths_key=key_cu,
            block_table=table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=topk,
            kv_block_len=1,
            q_block_len=1,
            init_num=initial_tokens,
            local_num=window_tokens,
            sparse_mode=3,
            return_value=False,
        )
        return indices.reshape(query.shape[0], topk)

    def prefill_attention(
        self, query, pages, indices, scan_count, table, query_seq, scale
    ):
        """Consume packed BF16 pages and write contiguous [heads,tokens,512]."""
        return torch.ops.custom.npu_sparse_mla_attention_prefill(
            query.contiguous(),
            pages,
            indices,
            scan_count,
            table,
            query_seq,
            scale,
            True,
        )

    interleave_rope = staticmethod(interleave_rope)

    @staticmethod
    def prepare_projection_weight(value):
        """Copy a projection carrier into fresh NPU NZ29 storage.

        The returned tensor preserves the input shape, dtype and coefficients;
        it owns storage independent of the input. Internal-format allocation
        is disabled again when preparation finishes.
        """
        import torch_npu

        # Allocate a fresh 2D storage descriptor before the NZ conversion.
        plain = torch.empty(tuple(value.shape), dtype=value.dtype, device="npu")
        plain.copy_(value)
        # This TorchNPU option has a setter but no readable attribute.
        # The existing weight loader leaves it disabled after preparing NZ.
        try:
            torch.npu.config.allow_internal_format = True
            result = torch_npu.npu_format_cast(plain, 29)
            if torch_npu.get_npu_format(result) != 29:
                raise RuntimeError(
                    "DSA projection weight conversion did not produce NZ29"
                )
            return result
        finally:
            torch.npu.config.allow_internal_format = False

    def require_fused_prolog(self, *, index_heads):
        """Reject an older native ABI before preparing weights or graph buffers."""
        if index_heads not in (16, 32, 64):
            raise ValueError("Fused DSA requires Indexer16/32/64")
        try:
            scaled_prolog = torch.ops.custom.npu_dsa_prolog_fused.scaled_scores_out
        except AttributeError as error:
            raise RuntimeError(
                "Upgrade flash_ops: fused DSA requires explicit query/score scales"
            ) from error

        def meta(shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device="meta")

        hidden, heads, query_rank = (
            (2048, 32, 768) if index_heads == 16 else (4096, 64, 1536)
        )
        local_heads = heads // 8
        qb_columns = 393216 if index_heads == 16 else 1966080
        down, qb = meta((hidden, query_rank + 704)), meta((16, qb_columns))
        gq, gkv, gik = meta((query_rank,)), meta((512,)), meta((128,))
        weight, uk = meta((index_heads, hidden), torch.float32), meta((heads, 128, 512))
        window = meta((2 * 1024 * 1024,), torch.uint8)
        kv, ik = meta((1024, 576)), meta((1024, 128))
        for rows in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
            _, _, score = torch.ops.custom.npu_dsa_prolog_fused(
                meta((rows, hidden)),
                down,
                gq,
                gkv,
                gik,
                weight,
                qb,
                uk,
                window,
                kv,
                ik,
                meta((rows,), torch.int64),
                1e-5,
                1e-5,
                1e-5,
                None,
                None,
                0,
            )
            score_dtype = torch.bfloat16 if index_heads == 64 else torch.float32
            if score.dtype != score_dtype:
                raise ValueError(
                    "Upgrade flash_ops: Indexer16/32 fused score must retain FP32"
                )
            scaled_prolog(
                meta((rows, hidden)),
                down,
                gq,
                gkv,
                gik,
                weight,
                qb,
                uk,
                window,
                kv,
                ik,
                meta((rows,), torch.int64),
                1e-5,
                1e-5,
                1e-5,
                1.0,
                1.0,
                None,
                None,
                0,
                query=meta((8, rows, local_heads, 576)),
                index_query=meta((rows, index_heads, 128)),
                score=meta((rows, index_heads), score_dtype),
            )
            torch.ops.custom.npu_dsa_output_projection_partial(
                meta((local_heads, rows, 512)),
                meta((local_heads, 512, 128)),
                meta((hidden, local_heads * 128)),
            )
            self.merge_topk_fused(
                meta((rows, 1, 2048), torch.int32),
                meta((rows, 1, 2048)),
                group="tokenspeed-dsa-contract",
                rank_size=8,
            )
            self.merge_lse_direct(
                meta((heads, rows, 512), torch.float32),
                meta((1, rows, heads), torch.float32),
                meta((1, rows, heads), torch.float32),
                group="tokenspeed-dsa-contract",
                rank_size=8,
            )

    def fused_prolog(
        self,
        x,
        down,
        gamma_q,
        gamma_kv,
        gamma_index,
        score_weight,
        qb,
        uk,
        window,
        kv_cache,
        index_cache,
        slots,
        *,
        eps_q,
        eps_kv,
        eps_index,
        query_scale,
        score_scale,
        positions,
        cos_sin,
        rotary_mode,
        out,
    ):
        """Fused projections and cache writes with operator-owned workspace."""
        return torch.ops.custom.npu_dsa_prolog_fused.scaled_scores_out(
            x,
            down,
            gamma_q,
            gamma_kv,
            gamma_index,
            score_weight,
            qb,
            uk,
            window,
            kv_cache,
            index_cache,
            slots,
            eps_q,
            eps_kv,
            eps_index,
            query_scale,
            score_scale,
            positions,
            cos_sin,
            rotary_mode,
            query=out[0],
            index_query=out[1],
            score=out[2],
        )

    def select_local(self, indices, positions, rank):
        from tokenspeed_kernel_npu.ops.dcp_tensors import select_local_topk

        return select_local_topk(indices, positions, rank=rank)

    def merge_partials(self, output, lse):
        """Merge normalized O[P,N,D] with natural-log LSE[P,N].

        Callers must zero O for every empty shard (LSE=-inf) before exchange.
        All-empty rows use finite equal merge weights and return zero; other
        rows retain their LSE weights. Return BF16 output with shape [N,D].
        """
        # DSA only needs the tensor merge, independent of packed MLA graph handlers.
        from tokenspeed_kernel_npu.ops.dcp_tensors import merge_normalized_partials

        return merge_normalized_partials(output, lse)

    def merge_topk_fused(self, indices, values, *, group, rank_size):
        return torch.ops.custom.npu_dcp_merge_topk(
            indices, values, group=group, rank_size=rank_size, sorted_input=True
        )

    def merge_lse_direct(self, output, maximum, total, *, group, rank_size):
        return torch.ops.custom.npu_dsa_merge_lse_direct(
            output, maximum, total, group, rank_size
        )

    def output_projection_partial(self, output, w_vc, w_o):
        return torch.ops.custom.npu_dsa_output_projection_partial(output, w_vc, w_o)

    def require_fused_context_parallel(self, *, rank_size, num_heads):
        """Validate topology against the installed operators without device work."""
        missing = [
            name
            for name in (
                "npu_dcp_merge_topk",
                "npu_dsa_merge_lse_direct",
            )
            if getattr(torch.ops.custom, name, None) is None
        ]
        if missing:
            raise RuntimeError(
                "Ascend DSA CP requires fused operators: " + ", ".join(missing)
            )
        # Meta executes the native ABI's shape/topology checks without allocating
        # NPU buffers or touching a communicator. Keep its limits at that boundary.
        rows = 64
        group = "tokenspeed-dsa-contract"
        indices = torch.empty((rows, 1, 2048), dtype=torch.int32, device="meta")
        scores = torch.empty_like(indices, dtype=torch.bfloat16)
        output = torch.empty((num_heads, rows, 512), dtype=torch.float32, device="meta")
        statistics = torch.empty(
            (1, rows, num_heads), dtype=torch.float32, device="meta"
        )
        try:
            self.merge_topk_fused(indices, scores, group=group, rank_size=rank_size)
            self.merge_lse_direct(
                output,
                statistics,
                statistics,
                group=group,
                rank_size=rank_size,
            )
        except NotImplementedError as exc:
            raise RuntimeError(
                "Installed Ascend DSA fused operators provide no Meta "
                "implementation; upgrade the flash_ops binding"
            ) from exc
        except RuntimeError as exc:
            raise ValueError(
                f"Installed Ascend DSA fused operators reject CP{rank_size} "
                f"with {num_heads} heads: {exc}"
            ) from exc

    def _full_scan_chunk_hints(self, indices):
        """Stable scheduling hints for SFAD's full 2048-entry scan.

        LightningIndexer's second output is optional sparse values, not the
        ``valid_chunks`` emitted by FluentLLM's later KVP-local selection.
        This path has no KVP compaction and uses ``sparse_prep_mode=0``, so
        SFAD scans all entries and only needs a conservative scheduling cost.
        Cache the all-16 hint by graph shape to avoid adding a runtime kernel.
        """
        key = (indices.device, indices.shape[0])
        chunks = self._full_scan_chunks.get(key)
        if chunks is None:
            chunks = torch.full(
                (indices.shape[0],),
                indices.shape[-1] // 128,
                dtype=torch.int32,
                device=indices.device,
            )
            self._full_scan_chunks[key] = chunks
        return chunks

    @staticmethod
    def scatter(x, cache, locations):
        width = x.shape[-1]
        if x.dtype != torch.bfloat16 or cache.dtype != x.dtype:
            raise ValueError("LongCatDSA scatter requires BF16")
        if not x.is_contiguous() or not cache.is_contiguous():
            raise ValueError("LongCatDSA cache/input must be contiguous")
        if not locations.is_contiguous():
            raise ValueError("LongCatDSA write locations must be contiguous")
        if x.numel() // width != locations.numel():
            raise ValueError("LongCatDSA write locations must cover all tokens")
        rows = x.numel() // width
        if rows == 0:
            return
        use_tile_32 = rows > 512
        grid = (
            (min(48, triton.cdiv(rows, 32)),)
            if use_tile_32
            else (min(48, triton.cdiv(rows, 4)),)
        )
        _scatter[grid](
            x.view(torch.int16),
            cache.view(torch.int16),
            locations,
            rows,
            cache.numel() // width,
            cache.shape[1],
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
            IS_WIDTH_128=(width == 128),
            USE_TILE_32=use_tile_32,
        )

    def index(
        self, query, key, weights, q_ends, kv_lengths, table, topk, initial, local
    ):
        initial_tensor = torch.full_like(q_ends, initial, dtype=torch.int32)
        local_tensor = torch.full(
            (query.shape[0],), local, dtype=torch.int32, device=query.device
        )
        result, _ = self._index(
            query.contiguous(),
            key,
            weights.float().contiguous(),
            actual_seq_lengths_query=q_ends,
            actual_seq_lengths_key=kv_lengths,
            block_table=table,
            init_tensor=initial_tensor,
            local_tensor=local_tensor,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=topk,
            sparse_mode=3,
            pre_tokens=9223372036854775807,
            next_tokens=9223372036854775807,
            return_value=False,
        )
        return result, self._full_scan_chunk_hints(result)

    def index_partial(
        self,
        query,
        key,
        weights,
        q_ends,
        kv_lengths,
        table,
        topk,
        initial_counts,
        local_counts,
        *,
        sparse_mode,
        visible_lengths=None,
    ):
        optional = {}
        if visible_lengths is not None:
            optional["visible_lengths"] = visible_lengths
        result, values = self._index(
            query.contiguous(),
            key,
            weights.float().contiguous(),
            actual_seq_lengths_query=q_ends,
            actual_seq_lengths_key=kv_lengths,
            block_table=table,
            init_tensor=initial_counts,
            local_tensor=local_counts,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=topk,
            sparse_mode=sparse_mode,
            pre_tokens=9223372036854775807,
            next_tokens=9223372036854775807,
            return_value=True,
            **optional,
        )
        return result, values

    def attention(
        self,
        q,
        qr,
        key,
        indices,
        valid_chunks,
        q_ends,
        kv_lengths,
        table,
        scale,
    ):
        output, _, _ = self._attention(
            q,
            key,
            key,
            indices,
            scale,
            valid_chunks=valid_chunks,
            block_table=table,
            actual_seq_lengths_query=q_ends,
            actual_seq_lengths_kv=kv_lengths,
            query_rope=qr,
            key_rope=None,
            sparse_block_size=1,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            pre_tokens=9223372036854775807,
            next_tokens=9223372036854775807,
            attention_mode=2,
            return_softmax_lse=False,
            sparse_prep_mode=0,
        )
        return output.to(q.dtype)

    def attention_partial(
        self,
        packed_query,
        key,
        indices,
        valid_chunks,
        q_ends,
        kv_lengths,
        table,
        scale,
        *,
        sparse_mode,
        out=None,
    ):
        operation = self._attention if out is None else self._attention.out
        outputs = (
            {}
            if out is None
            else dict(out=out[0], softmax_max=out[1], softmax_sum=out[2])
        )
        output, softmax_max, softmax_sum = operation(
            packed_query,
            key,
            key,
            indices,
            scale,
            valid_chunks=valid_chunks,
            block_table=table,
            actual_seq_lengths_query=q_ends,
            actual_seq_lengths_kv=kv_lengths,
            query_rope=None,
            key_rope=None,
            sparse_block_size=1,
            layout_query="RANK_MAJOR_TND_PACKED_KVP_COMM",
            layout_kv="PA_BSND",
            sparse_mode=sparse_mode,
            pre_tokens=9223372036854775807,
            next_tokens=9223372036854775807,
            attention_mode=2,
            return_softmax_lse=True,
            sparse_prep_mode=1,
            **outputs,
        )
        return output, softmax_max, softmax_sum


def dsa_cp_metadata(
    table,
    lengths,
    *,
    page_size,
    block_granularity,
    virtual_block_count,
    degree,
    rank,
    initial_tokens,
    window_tokens,
    query_width,
    query_group_size,
    slots,
    out,
    local_lengths,
    initial_counts,
    window_counts,
    query_ends,
    index_table,
    index_lengths,
    index_initial_counts,
    index_query_ends,
    local_slots,
):
    """Write causal query metadata, grouped Indexer metadata and local slots.

    Let ``B, P = table.shape``, ``R = B * query_width`` and
    ``N = R // query_group_size``. All buffers live on ``table.device``.

    Args:
        table: INT32 kernel-page IDs, shape [B, P], with contiguous columns.
        lengths: Contiguous INT32 global sequence ends, shape [B].
        page_size: Tokens in one kernel page.
        block_granularity: Tokens in one ownership block; a positive multiple
            of page_size. Block zero is reserved and has no owner.
        virtual_block_count: Ownership-block capacity, including block zero.
        degree: Number of ranks sharing the cache.
        rank: This rank's group-relative index, in [0, degree).
        initial_tokens: Global prefix extent whose owned tokens are counted.
        window_tokens: Trailing global extent whose owned tokens are counted.
        query_width: Positive queries per request. For width W > 1, candidate i
            sees max(1, lengths[b] - W + 1 + i); width one preserves lengths.
        query_group_size: Positive contiguous query rows per Indexer group;
            must divide R. Each group takes its last row's page/length metadata.
        slots: Optional contiguous INT32/INT64 global token-slot addresses.
            Its shape is independent of the query metadata row count.
        out: INT32 [R, P] compact local page tables, with unused entries zeroed.
        local_lengths: INT32 [R] visible owned-token counts per query.
        initial_counts: INT32 [R] visible owned tokens in the initial prefix.
        window_counts: INT32 [R] visible owned tokens in the trailing window.
        query_ends: INT32 [R] cumulative query ends, 1 through R.
        index_table: INT32 [N, P] grouped local page tables.
        index_lengths: INT32 [N] grouped visible owned-token counts.
        index_initial_counts: INT32 [N] grouped initial-prefix counts.
        index_query_ends: INT32 [N] cumulative ends G, 2G, ..., R, where
            G = query_group_size.
        local_slots: Optional contiguous INT64 buffer matching slots.shape.
            Owned addresses are translated to local storage; null, invalid or
            foreign slots become -1. Pass both slot buffers as None to omit them.

    Returns:
        None. Caller-provided output buffers are overwritten in place. They
        must be contiguous, must not overlap inputs or one another, and must
        remain alive throughout any graph that captures this launch.
    """
    import flash_ops  # noqa: F401

    if page_size <= 0 or block_granularity % page_size:
        raise ValueError("DSA ownership blocks must contain whole kernel pages")
    torch.ops.custom.npu_dsa_cp_metadata.out(
        table,
        lengths,
        page_size,
        block_granularity // page_size,
        virtual_block_count,
        degree,
        rank,
        initial_tokens,
        window_tokens,
        query_width,
        query_group_size,
        slots,
        out=out,
        local_lengths=local_lengths,
        initial_counts=initial_counts,
        window_counts=window_counts,
        query_ends=query_ends,
        index_table=index_table,
        index_lengths=index_lengths,
        index_initial_counts=index_initial_counts,
        index_query_ends=index_query_ends,
        local_slots=local_slots,
    )
