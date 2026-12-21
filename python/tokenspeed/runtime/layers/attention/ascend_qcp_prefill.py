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

"""Ascend QCP Prefill metadata and per-layer KV transport from KVP owners."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.ascend_qcp_prefill_workspace import (
    AscendQCPPrefillWorkspaceLayout,
)

from tokenspeed.runtime.execution.query_shard import scatter_count
from tokenspeed.runtime.utils.host_sync import host_to_device


def _is_direct_current_page(
    cum_start: int,
    cum_end: int,
    prefix: int,
    col: int,
    page_size: int,
    base: int,
    extra: int,
    threshold: int,
) -> bool:
    """Return True when page column ``col`` aliases the padded current region."""
    page_start = cum_start + col * page_size - prefix
    if page_start < cum_start or page_start + page_size > cum_end:
        return False
    if page_start < threshold:
        owner = page_start // (base + 1)
    else:
        owner = extra + (page_start - threshold) // max(base, 1)
    owner_start = owner * base + min(owner, extra)
    owner_end = owner_start + base + (1 if owner < extra else 0)
    return (
        page_start - owner_start
    ) % page_size == 0 and page_start + page_size <= owner_end


import threading

_QCP_SEEN_LOCK = threading.Lock()
_QCP_SEEN_BUF = None
_QCP_PINNED_LOCK = threading.Lock()
_QCP_PINNED_RING: dict[tuple[str, int, torch.dtype], list] = {}
_QCP_PINNED_IDX: dict[tuple[str, int, torch.dtype], int] = {}


def _get_qcp_seen_buf(min_size: int):
    import numpy as np

    global _QCP_SEEN_BUF
    if _QCP_SEEN_BUF is None or _QCP_SEEN_BUF.size < min_size:
        cap = 1 << (min_size - 1).bit_length()
        cap = max(cap, 65536)
        _QCP_SEEN_BUF = np.full(cap, -1, dtype=np.int32)
    return _QCP_SEEN_BUF


def _get_qcp_pinned_slot_locked(target_device: torch.device, dtype: torch.dtype, rows: int, cols: int, pages_len: int):
    key = (target_device.type, int(target_device.index or 0), dtype)
    ring = _QCP_PINNED_RING.get(key)
    if ring is None:
        ring = [[None, None, None], [None, None, None]]
        _QCP_PINNED_RING[key] = ring
        _QCP_PINNED_IDX[key] = 0
    slot_idx = _QCP_PINNED_IDX[key]
    slot = ring[slot_idx]
    ev = slot[2]
    if ev is not None:
        ev.synchronize()
    t_buf, p_buf, _ = slot
    if t_buf is None or t_buf.shape[0] < rows or t_buf.shape[1] < cols:
        r_cap = max(rows, 16)
        c_cap = max(cols, 1024)
        t_buf = torch.zeros((r_cap, c_cap), dtype=dtype, pin_memory=True)
        slot[0] = t_buf
    if p_buf is None or p_buf.numel() < pages_len:
        p_cap = max(pages_len, 4096)
        p_buf = torch.empty((p_cap,), dtype=torch.int64, pin_memory=True)
        slot[1] = p_buf
    if slot[2] is None and target_device.type == "npu":
        slot[2] = torch.npu.Event()
    elif slot[2] is None and target_device.type == "cuda":
        slot[2] = torch.cuda.Event()
    return slot, slot_idx, key


def prepare_qcp_prefill_gather_metadata(
    table_cpu,
    extends,
    prefixes,
    *,
    placement,
    page_size,
    local_pages,
    degree,
    rank,
    layout,
    device,
    columns,
    skip_direct_current=False,
):
    """Plan the history gather without reading KV or issuing collectives.

    Return the compact workspace page table, this rank's owner-local source
    slots, and each rank's send row count. When ``skip_direct_current`` is
    True, complete producer-aligned current-only pages (which alias the padded
    current region directly and are never read from compact history) are
    omitted from the history gather.
    """
    import numpy as np
    from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing

    if table_cpu is None or table_cpu.device.type != "cpu":
        raise ValueError("Prefill requires the scheduler's host page table")
    if layout.null_rows % page_size or len(extends) != table_cpu.shape[0]:
        raise ValueError("Prefill page and kernel table geometry disagree")
    per_block = 1 if placement is None else placement.block_granularity // page_size
    bs = len(extends)
    counts_per_req = [
        ((p + e + page_size - 1) // page_size) if e > 0 else 0
        for p, e in zip(prefixes, extends, strict=True)
    ]
    max_count = max(counts_per_req, default=0)
    if max_count > min(int(table_cpu.shape[1]), columns):
        raise ValueError("Prefill KV length exceeds its scheduler page table")

    target_device = torch.device(device)
    async_upload = target_device.type in ("cuda", "npu")
    if async_upload and is_current_stream_capturing(target_device):
        raise RuntimeError(
            f"host_to_device cannot run under {target_device.type.upper()} graph capture"
        )
    if max_count == 0:
        if async_upload:
            return (
                torch.zeros((bs, columns), dtype=table_cpu.dtype, device=target_device),
                torch.empty((0,), dtype=torch.int64, device=target_device),
                (0,) * degree,
            )
        packed = torch.zeros((bs, columns), dtype=table_cpu.dtype)
        slots = torch.empty((0,), dtype=torch.int64)
        if target_device.type == "cpu":
            return packed, slots, (0,) * degree
        return (
            host_to_device(packed, dtype=packed.dtype, device=target_device),
            slots.to(target_device),
            (0,) * degree,
        )

    pages_sub = table_cpu[:, :max_count].numpy()
    col_idx = np.arange(max_count, dtype=np.int64)[None, :]
    counts_arr = np.asarray(counts_per_req, dtype=np.int64)[:, None]
    active_mask = col_idx < counts_arr
    blocks = pages_sub // per_block
    valid = active_mask & (blocks > 0)
    bm1 = blocks - 1
    owners_all = bm1 % degree
    locals_all = (bm1 // degree + 1) * per_block + (pages_sub % per_block)
    if valid.any() and int(locals_all[valid].max()) >= local_pages:
        raise ValueError("Prefill page lies outside its owner's cache")

    if skip_direct_current and valid.any():
        total = sum(e for e in extends if e > 0)
        base, extra = divmod(total, degree)
        threshold = (base + 1) * extra
        cum_start = 0
        for req, (prefix, extent) in enumerate(zip(prefixes, extends, strict=True)):
            if extent <= 0:
                continue
            cum_end = cum_start + extent
            c = counts_per_req[req]
            if c > 0:
                page_starts = cum_start + col_idx[0, :c] * page_size - prefix
                in_cur = (page_starts >= cum_start) & (page_starts + page_size <= cum_end)
                if in_cur.any():
                    ps = page_starts[in_cur]
                    owner_cur = np.where(
                        ps < threshold,
                        ps // (base + 1),
                        extra + (ps - threshold) // max(base, 1),
                    )
                    owner_start = owner_cur * base + np.minimum(owner_cur, extra)
                    owner_end = owner_start + base + (owner_cur < extra)
                    alias = (((ps - owner_start) % page_size) == 0) & (
                        ps + page_size <= owner_end
                    )
                    in_idx = np.nonzero(in_cur)[0][alias]
                    valid[req, in_idx] = False
            cum_start = cum_end

    v_pages = pages_sub[valid]
    if v_pages.size == 0:
        if async_upload:
            return (
                torch.zeros((bs, columns), dtype=table_cpu.dtype, device=target_device),
                torch.empty((0,), dtype=torch.int64, device=target_device),
                (0,) * degree,
            )
        packed = torch.zeros((bs, columns), dtype=table_cpu.dtype)
        slots = torch.empty((0,), dtype=torch.int64)
        if target_device.type == "cpu":
            return packed, slots, (0,) * degree
        return (
            host_to_device(packed, dtype=packed.dtype, device=target_device),
            slots.to(target_device),
            (0,) * degree,
        )

    v_owners = owners_all[valid]
    v_locals = locals_all[valid]
    max_p = int(v_pages.max())
    min_p = int(v_pages.min())
    null_pages = layout.null_rows // page_size

    packed_host = torch.zeros((bs, columns), dtype=table_cpu.dtype) if not async_upload else None

    if min_p >= 0 and max_p <= 4_000_000:
        with _QCP_SEEN_LOCK:
            seen = _get_qcp_seen_buf(max_p + 1)
            try:
                n_valid = v_pages.size
                idx_n = np.arange(n_valid, dtype=np.int32)
                seen[v_pages[::-1]] = idx_n[::-1]
                uniq_first = np.nonzero(seen[v_pages] == idx_n)[0]
                ins_pages = v_pages[uniq_first]
                ins_owners = v_owners[uniq_first]
                ins_locals = v_locals[uniq_first]

                owner_counts = np.bincount(ins_owners, minlength=degree)
                history_counts = tuple(int(c) * page_size for c in owner_counts)

                dense_ids = np.empty(ins_pages.size, dtype=pages_sub.dtype)
                off = null_pages
                for r in range(degree):
                    cnt_r = int(owner_counts[r])
                    if cnt_r:
                        dense_ids[ins_owners == r] = np.arange(
                            off, off + cnt_r, dtype=pages_sub.dtype
                        )
                        off += cnt_r
                seen[ins_pages] = dense_ids
                source_pages_np = ins_locals[ins_owners == rank].astype(np.int64, copy=False)
                if async_upload:
                    mapped_vals = seen[v_pages]
                else:
                    p_np = packed_host.numpy()
                    p_np[:, :max_count][valid] = seen[v_pages]
            finally:
                seen[v_pages] = -1
    else:
        uniq_pages, first_pos, inv = np.unique(
            v_pages, return_index=True, return_inverse=True
        )
        ins_order = np.argsort(first_pos, kind="mergesort")
        ins_owners = v_owners[first_pos[ins_order]]
        rank_order = np.argsort(ins_owners, kind="mergesort")
        final_u_idx = ins_order[rank_order]
        dense_for_uniq = np.empty(uniq_pages.shape[0], dtype=pages_sub.dtype)
        dense_for_uniq[final_u_idx] = np.arange(
            null_pages, null_pages + uniq_pages.shape[0], dtype=pages_sub.dtype
        )
        owner_counts = np.bincount(ins_owners, minlength=degree)
        history_counts = tuple(int(c) * page_size for c in owner_counts)
        final_owners = v_owners[first_pos[final_u_idx]]
        final_locals = v_locals[first_pos[final_u_idx]]
        source_pages_np = final_locals[final_owners == rank].astype(np.int64, copy=False)
        if async_upload:
            mapped_vals = dense_for_uniq[inv]
        else:
            p_np = packed_host.numpy()
            p_np[:, :max_count][valid] = dense_for_uniq[inv]

    if async_upload:
        n_sp = int(source_pages_np.size)
        stream = (
            torch.npu.current_stream(target_device)
            if target_device.type == "npu"
            else torch.cuda.current_stream(target_device)
        )
        with _QCP_PINNED_LOCK:
            slot, slot_idx, key = _get_qcp_pinned_slot_locked(
                target_device, table_cpu.dtype, bs, columns, n_sp
            )
            dma_started = False
            try:
                t_buf = slot[0][:bs, :columns]
                t_buf.zero_()
                t_buf.numpy()[:, :max_count][valid] = mapped_vals
                if n_sp > 0:
                    p_buf = slot[1][:n_sp]
                    p_buf.numpy()[:] = source_pages_np
                dma_started = True
                mapped_dev = t_buf.to(target_device, non_blocking=True)
                if n_sp == 0:
                    slots = torch.empty((0,), dtype=torch.int64, device=target_device)
                else:
                    pages_dev = p_buf.to(target_device, non_blocking=True)
                    slots = (
                        pages_dev[:, None] * page_size
                        + torch.arange(page_size, device=target_device, dtype=torch.int64)
                    ).reshape(-1)
            finally:
                if dma_started:
                    if slot[2] is not None:
                        slot[2].record(stream)
                    _QCP_PINNED_IDX[key] = slot_idx ^ 1
        return mapped_dev, slots, history_counts

    if source_pages_np.size == 0:
        slots = torch.empty((0,), dtype=torch.int64)
    else:
        offs = np.arange(page_size, dtype=np.int64)[None, :]
        slots = torch.from_numpy((source_pages_np[:, None] * page_size + offs).reshape(-1))
    if target_device.type == "cpu":
        return packed_host, slots, history_counts
    return (
        host_to_device(packed_host, dtype=packed_host.dtype, device=target_device),
        host_to_device(slots, dtype=slots.dtype, device=target_device),
        history_counts,
    )

class AscendQCPPrefillBackend:
    """Bind one recipe-sized Prefill workspace to a paged backend's cache pool."""

    @property
    def prefill_enabled(self):
        return self._prefill_layout is not None

    @property
    def prefill_needs_host_page_table(self):
        return self.prefill_enabled

    @property
    def prefill_kv_capacity(self):
        return self._prefill_layout.history_capacity if self.prefill_enabled else 0

    def preallocate_prefill_workspace(self, pool_options=None):
        if self._prefill is not None:
            return self._prefill.runtime.workspace_bytes
        if pool_options is None:
            return 0
        if not isinstance(pool_options, AscendQCPPrefillWorkspaceLayout):
            raise TypeError("Ascend Prefill requires a recipe workspace layout")
        if self.cache_pool is None:
            raise RuntimeError("Bind the cache before preparing Prefill")
        layer_id = min(self.cache_pool.history_group_by_layer())
        self._prefill = self._create_qcp_prefill(pool_options, layer_id)
        self._prefill_layout = pool_options
        return self._prefill.runtime.workspace_bytes


def prefill_history_group(ranks):
    """Create the cache-owner group on every participating rank before forward."""
    if len(ranks) == 1:
        return None
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    return process_group_manager.get_dedicated_device_group(ranks, "prefill-history")


class AscendQCPPrefill:
    """Prepare QCP/KVP metadata once per batch and reuse one transport workspace."""

    def __init__(self, *, layout, page_size, topk, runtime):
        if not 1 <= runtime.degree <= 16:
            raise ValueError(
                f"Ascend QCP Prefill supports 1 <= degree <= 16, got {runtime.degree}"
            )
        if page_size not in (64, 128):
            raise ValueError(
                f"Ascend QCP Prefill supports page_size in (64, 128), got {page_size}"
            )
        self.layout = layout
        self.page_size = page_size
        self.topk = topk
        self.runtime = runtime
        self.degree, self.rank = runtime.degree, runtime.rank
        self.placement = None
        self.row_counts = []
        self.row_start = self.row_end = 0
        self.page_table = None
        self.query_cu = self.key_cu = None
        self.query_seq = self.scan_count = None
        self.current_direct = self.patch_slots = None
        self.has_prefix_history = False
        self.key_row_count = 0
        self.key_lengths = ()
        self.history_slots = None
        self.history_counts = ()
        self.history_rows = self.current_rank_stride = 0

    def prepare_batch_metadata(
        self, metadata, placement, *, page_table_cpu, query_partition=None
    ):
        """Prepare one batch's QCP addresses and lengths for all attention layers.

        Scheduler lengths/pages -> local query span -> compact gather addresses
        -> attention metadata and current-row patch locations. No KV is moved
        here; prepare_layer_kv supplies each layer's cache to the shared runtime.
        """
        degree, rank = self.degree, self.rank
        layout, page_size, topk = self.layout, self.page_size, self.topk
        local_cache_pages = self.runtime.local_rows // page_size
        # 1. Read the scheduler's per-request current/prefix lengths. Host
        # copies and the host page table avoid a device readback during planning.
        extends = metadata.extend_seq_lens_cpu.tolist()
        prefixes = metadata.extend_prefix_lens_cpu.tolist()
        if not (len(extends) == len(prefixes) == metadata.page_table.shape[0]):
            raise ValueError("Prefill lengths must match the request page-table rows")
        if degree < 1 or not 0 <= rank < degree or local_cache_pages <= 0:
            raise ValueError("invalid Prefill context-parallel cache geometry")
        if any(n < 0 for n in extends + prefixes):
            raise ValueError("Prefill prefix and extend lengths must be nonnegative")
        if placement is not None and placement.block_granularity % page_size:
            raise ValueError("Prefill ownership blocks must contain whole kernel pages")
        # 2. Partition the flattened current tokens across QCP producers.
        # first/count select this rank's queries; counts also sizes current KV
        # all-gather. MLA may override the query span while keeping that exchange.
        rows = sum(extends)
        counts = scatter_count(rows, degree)
        first, count = sum(counts[:rank]), counts[rank]
        if query_partition is not None:
            first, count = query_partition
            if first < 0 or count < 0 or first + count > rows:
                raise ValueError("Prefill query partition exceeds current rows")
        # Each producer's current region in the attention planes starts at
        # history_rows + rank * current_rank_stride. This 128-row-aligned
        # stride is distinct from layout.gather_send_rows (buffer capacity).
        current_rank_stride = ((rows + degree * 128 - 1) // (degree * 128)) * 128
        offset = 0
        key_lengths = []
        for prefix, extent in zip(prefixes, extends, strict=True):
            if (
                count
                and offset < first + count
                and offset + extent > first
                and extent > 0
            ):
                key_lengths.append(prefix + min(extent, first + count - offset))
            offset += extent
        # 3. Plan the batch's compact history region and owner-local reads.
        # The page set includes current cache pages; their new values arrive
        # during prepare_layer_kv. Capacity is checked before building addresses.
        table = metadata.page_table
        per_block = 1 if placement is None else placement.block_granularity // page_size
        (
            history_table,
            history_slots,
            history_counts,
        ) = prepare_qcp_prefill_gather_metadata(
            table if table.device.type == "cpu" else page_table_cpu,
            extends,
            prefixes,
            placement=placement,
            page_size=page_size,
            local_pages=local_cache_pages,
            degree=degree,
            rank=rank,
            layout=layout,
            device=table.device,
            columns=table.shape[1],
            skip_direct_current=True,
        )
        if sum(history_counts) > layout.history_capacity:
            raise ValueError(
                "Prefill batch KV pages exceed the reserved workspace capacity"
            )
        history_pages = (layout.null_rows + sum(history_counts)) // page_size
        patch_slots = torch.empty(rows, dtype=torch.int64, device=table.device)
        # 4. Build attention metadata and current-row destinations. The CPU
        # branch is the reference; native and bitwise NPU paths use the same
        # device metadata kernel in the else branch.
        if table.device.type == "cpu":
            mapped = history_table.clone()
            cumulative = metadata.cum_extend_seq_lens.long()
            prefix = metadata.extend_prefix_lens.long()
            direct = torch.zeros(rows, dtype=torch.uint8)
            base, extra = divmod(rows, degree)
            # 4a. Complete, producer-aligned pages can point directly into the
            # current region. Other pages keep their compact history address;
            # store_current patches their new rows at patch_slots.
            for req in range(len(extends)):

                def location(token, req=req):
                    page_start = (
                        token - (prefix[req] + token - cumulative[req]) % page_size
                    )
                    owner = torch.where(
                        page_start < (base + 1) * extra,
                        page_start // (base + 1),
                        extra + (page_start - (base + 1) * extra) // max(base, 1),
                    )
                    owner_start = owner * base + owner.clamp_max(extra)
                    owner_end = owner_start + base + (owner < extra)
                    alias = (
                        (page_start >= cumulative[req])
                        & (page_start + page_size <= cumulative[req + 1])
                        & ((page_start - owner_start) % page_size == 0)
                        & (page_start + page_size <= owner_end)
                    )
                    return owner, page_start - owner_start, alias

                page_token = (
                    cumulative[req]
                    + torch.arange(table.shape[1]) * page_size
                    - prefix[req]
                )
                owner, offset, alias = location(page_token)
                tail_page = (
                    history_pages + (owner * current_rank_stride + offset) // page_size
                )
                mapped[req] = torch.where(alias, tail_page, mapped[req]).int()
                token = torch.arange(cumulative[req], cumulative[req + 1])
                position = prefix[req] + token - cumulative[req]
                page = history_table[req, position // page_size].long()
                patch_slots[token] = torch.where(
                    page > 0, page * page_size + position % page_size, -1
                )
                direct[cumulative[req] : cumulative[req + 1]] = location(token)[2].to(
                    torch.uint8
                )
            # 4b. Derive each request's Q count and causal KV extent for this
            # shard. qcu/kcu are cumulative boundaries consumed by Indexer.
            ends = (
                (first + count - cumulative[:-1])
                .clamp_min(0)
                .minimum(cumulative[1:] - cumulative[:-1])
            )
            qcu = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int64),
                    (cumulative[1:] - first).clamp(0, count),
                )
            )
            kcu = torch.cat(
                (torch.zeros(1, dtype=torch.int64), (prefix + ends).cumsum(0))
            )
            # SFA uses a request index and min(visible KV, topk) per local query.
            token = torch.arange(first, first + count)
            sequence = torch.searchsorted(cumulative[1:], token, right=True)
            scan = (prefix[sequence] + token - cumulative[sequence] + 1).clamp_max(topk)
            sequence, scan = sequence.int(), scan.int()
            # 4c. Keep only requests with queries on this rank. Compact their
            # table rows and Q/K boundaries together, then remap query_seq.
            active_mask = (
                (cumulative[:-1] < first + count)
                & (cumulative[1:] > first)
                & (cumulative[1:] > cumulative[:-1])
            )
            mapped = mapped[active_mask]
            sequence = (active_mask.int().cumsum(0)[sequence.long()] - 1).int()
            qcu = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int64),
                    (torch.diff(qcu)[active_mask]).cumsum(0),
                )
            )
            kcu = torch.cat(
                (
                    torch.zeros(1, dtype=torch.int64),
                    (torch.diff(kcu)[active_mask]).cumsum(0),
                )
            )

        else:
            from tokenspeed_kernel.ops.attention.dsa.ascend import (
                ascend_qcp_prefill_cache_metadata,
            )

            (
                mapped,
                qcu,
                kcu,
                sequence,
                scan,
                direct,
            ) = ascend_qcp_prefill_cache_metadata(
                table,
                metadata.cum_extend_seq_lens,
                metadata.extend_prefix_lens,
                first=first,
                rows=count,
                total=rows,
                per_block=per_block,
                degree=degree,
                local_pages=local_cache_pages,
                current_rank_stride=current_rank_stride,
                page_size=page_size,
                topk=topk,
                active_requests=len(key_lengths),
                history_table=history_table,
                patch_slots=patch_slots,
                history_pages=history_pages,
            )
        # 5. Publish batch metadata, reused unchanged by successive layers.
        # Placement and row counts drive owner writes and current all-gather.
        self.placement = placement
        self.row_counts = counts
        self.row_start, self.row_end = first, first + count
        # Indexer reads page_table/query_cu/key_cu; SFA reads the same table
        # plus query_seq/scan_count. These addresses refer to workspace planes.
        self.page_table = mapped
        self.query_cu, self.key_cu = qcu, kcu
        self.query_seq, self.scan_count = sequence, scan
        # Per-layer transport uses these to gather history, place current rows
        # and patch partial pages before attention reads the shared planes.
        self.current_direct, self.patch_slots = direct, patch_slots
        self.has_prefix_history = any(prefixes)
        self.key_lengths = tuple(key_lengths)
        self.key_row_count = sum(key_lengths)
        self.history_slots, self.history_counts = history_slots, history_counts
        self.history_rows = layout.null_rows + sum(history_counts)
        self.current_rank_stride = current_rank_stride

    def gather_layer_history(self, kv_cache, index_cache):
        """Return this layer's gathered history in the shared workspace."""
        return self.runtime.gather_history(
            kv_cache,
            index_cache,
            total_rows=sum(self.row_counts),
            has_history=self.has_prefix_history,
            history_slots=self.history_slots,
            history_counts=self.history_counts,
        )

    def stage_layer_history_send(self, kv_cache, index_cache):
        """Stage owner-local history rows into send buffers without collectives.

        With ``degree > 1``, the returned ``StagedHistory`` views the transport's
        shared ``_gather_send`` buffer; finish ``exchange_layer_kv`` before any
        indexed ``gather_current`` (or pass ``current_index=None``).
        """
        return self.runtime.stage_history_send(
            kv_cache,
            index_cache,
            total_rows=sum(self.row_counts),
            has_history=self.has_prefix_history,
            history_slots=self.history_slots,
            history_counts=self.history_counts,
        )

    def exchange_layer_kv(self, staged_history, current_kv, current_index):
        """Run history + current KV collectives, deferring store_current.

        When ``current_index is None``, ``gather_current`` reads ``current_kv``
        directly without packing, so callers must keep ``current_kv`` alive and
        unmodified until the exchange (and ``store_layer_kv`` for degree == 1)
        completes.
        """
        kv, index = self.runtime.exchange_history(staged_history)
        packet = self.runtime.gather_current(
            current_kv, current_index, row_counts=self.row_counts
        )
        return kv, index, packet

    def store_layer_kv(self, packet, kv, index, kv_cache, index_cache, slots):
        """Unpack gathered current rows into attention planes and owner caches."""
        placement = self.placement
        block_rows = (
            self.page_size if placement is None else placement.block_granularity
        )
        virtual_blocks = (
            self.runtime.local_rows // self.page_size
            if placement is None
            else placement.virtual_block_count
        )
        self.runtime.store_current(
            packet,
            kv,
            index,
            kv_cache,
            index_cache,
            slots,
            self.current_direct,
            mapped_slots=self.patch_slots,
            history_rows=self.history_rows,
            current_rank_stride=self.current_rank_stride,
            block_rows=block_rows,
            virtual_blocks=virtual_blocks,
        )

    def prepare_layer_kv(self, kv_cache, index_cache, current_kv, current_index, slots):
        """Fill shared QCP attention planes and persist this layer's current KV.

        The caller selects kv_cache/index_cache by layer_id. All layers reuse
        batch metadata and workspace addresses, but supply different cache data.
        """
        # 1. Receive owner-local history directly into the attention planes.
        kv, index = self.gather_layer_history(kv_cache, index_cache)
        # 2. Gather current projections (single-plane KV sends directly without packing).
        packet = self.runtime.gather_current(
            current_kv, current_index, row_counts=self.row_counts
        )
        # 3. Unpack into current regions, patch partial history pages, and write
        # each new token to its KVP owner's persistent cache before attention.
        self.store_layer_kv(packet, kv, index, kv_cache, index_cache, slots)
        return kv, index
