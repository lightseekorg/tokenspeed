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

"""Ascend NPU metadata preparation operators (with ``flash_ops`` native guards)."""

from __future__ import annotations

import importlib

import torch


def _native_op(name: str):
    try:
        importlib.import_module("flash_ops")
    except ModuleNotFoundError as exc:
        if exc.name != "flash_ops":
            raise
        return None
    custom_ns = getattr(torch.ops, "custom", None)
    if custom_ns is None:
        return None
    return getattr(custom_ns, name, None)


def _has_native_op(name: str) -> bool:
    return _native_op(name) is not None


def mega_interstep_decode_prep_available() -> bool:
    return _has_native_op("npu_mega_interstep_decode_prep")


def mega_decode_input_prep_available() -> bool:
    return _has_native_op("npu_mega_decode_input_prep")


def mega_decode_load_inputs_available() -> bool:
    return _has_native_op("npu_mega_decode_load_inputs")


def mega_decode_tables_and_state_available() -> bool:
    return _has_native_op("npu_mega_decode_tables_and_state")


def kda_decode_state_pages_available() -> bool:
    return _has_native_op("npu_kda_decode_state_pages")


def prepare_decode_index_slots_available() -> bool:
    return _has_native_op("npu_prepare_decode_index_slots")


def kda_pack_commit_tables_available() -> bool:
    return _has_native_op("npu_kda_pack_commit_tables")


def apply_stop_conditions_available() -> bool:
    return _has_native_op("npu_apply_stop_conditions")


def mega_interstep_decode_prep(
    *,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    input_ids: torch.Tensor,
    future_input_map: torch.Tensor | None = None,
    mrope_positions: torch.Tensor | None = None,
    execution_slots: torch.Tensor | None = None,
    fresh_execution_slots: torch.Tensor | None = None,
    state_write_req_pool_indices: torch.Tensor | None = None,
    input_lengths: torch.Tensor | None = None,
    nan_flags: torch.Tensor | None = None,
    input_start_offsets: torch.Tensor | None = None,
    active_request_mask: torch.Tensor | None = None,
    stopped: torch.Tensor | None = None,
    stacked_state_tables: torch.Tensor | None = None,
    draft_seq_lens: torch.Tensor | None = None,
    staged_req_pool_indices: torch.Tensor | None = None,
    staged_exec_slots: torch.Tensor | None = None,
    staged_fresh_slots: torch.Tensor | None = None,
    staged_decode_input_ids: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
    force_single_token_verify: torch.Tensor | None = None,
    moe_counts_dst: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    moe_counts_src: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    kda_qsl_out: torch.Tensor | None = None,
    mega_moe_live_requests: torch.Tensor | None = None,
    bs: int,
    padded_bs: int,
    uniform_input_length: int,
    total_tokens: int,
    max_bs: int,
    max_num_tokens: int,
    padding_slot: int,
    execution_slot_padding: int,
    state_write_padding_slot: int,
    fill_input_lengths: bool,
    col0_max_id: int | None = None,
    tail_max_id: int | None = None,
    history_padded_bs: int = 0,
    history_width: int = 1,
    draft_padded_bs: int = 0,
    kda_qsl_padded_bs: int = 0,
    kda_qsl_actual_bs: int = 0,
    kda_qsl_step: int = 1,
    sources: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    tables_dst: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    slots_dst: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    lengths_src: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    rows_list: list[int] | tuple[int, ...] = (),
    live_list: list[int] | tuple[int, ...] = (),
    widths: list[int] | tuple[int, ...] = (),
    ratios: list[int] | tuple[int, ...] = (),
    atoms: list[int] | tuple[int, ...] = (),
    pages_list: list[int] | tuple[int, ...] = (),
    page_sizes: list[int] | tuple[int, ...] = (),
    leaf_groups: list[int] | tuple[int, ...] = (),
    leaf_lengths: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    leaf_tables: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    floors: list[int] | tuple[int, ...] = (),
    kda_tables: torch.Tensor | None = None,
    kda_lengths: torch.Tensor | None = None,
    kda_reads: torch.Tensor | None = None,
    kda_writes: torch.Tensor | None = None,
    kda_actual_bs: int = 0,
    kda_pad_page: int = -1,
    kda_verify: bool | None = None,
    tls_seq_lens: torch.Tensor | None = None,
    tls_page_table: torch.Tensor | None = None,
    tls_lengths_out: torch.Tensor | None = None,
    tls_key_cu_out: torch.Tensor | None = None,
    tls_thr_key_cu_out: torch.Tensor | None = None,
    tls_use_tls_out: torch.Tensor | None = None,
    tls_single_lengths_out: torch.Tensor | None = None,
    tls_single_table_out: torch.Tensor | None = None,
    tls_bs: int = 0,
    tls_spec_num_tokens: int = 1,
    tls_threshold: int = 0,
    tls_group_idx: int = -1,
) -> None:
    op = _native_op("npu_mega_interstep_decode_prep")
    if op is None:
        raise RuntimeError(
            "flash_ops does not provide custom::npu_mega_interstep_decode_prep"
        )
    has_load = future_input_map is not None and int(uniform_input_length) > 0
    if has_load and (col0_max_id is None or tail_max_id is None):
        raise ValueError(
            "col0_max_id and tail_max_id must be specified explicitly when "
            "future_input_map is provided with uniform_input_length > 0"
        )
    has_kda = kda_reads is not None or kda_writes is not None
    if has_kda and kda_verify is None:
        raise ValueError(
            "kda_verify must be specified explicitly when KDA state outputs are provided"
        )
    scalar_cfg = [
        int(bs),
        int(padded_bs),
        int(uniform_input_length),
        int(total_tokens),
        int(max_bs),
        int(max_num_tokens),
        int(padding_slot),
        int(execution_slot_padding),
        int(state_write_padding_slot),
        int(col0_max_id) if col0_max_id is not None else 0,
        int(tail_max_id) if tail_max_id is not None else 0,
        int(bool(fill_input_lengths)),
        int(history_padded_bs),
        int(history_width),
        int(draft_padded_bs),
        int(kda_qsl_padded_bs),
        int(kda_qsl_actual_bs),
        int(kda_qsl_step),
        int(kda_actual_bs),
        int(kda_pad_page),
        int(bool(kda_verify)) if kda_verify is not None else 0,
        int(tls_bs),
        int(tls_spec_num_tokens),
        int(tls_threshold),
        int(tls_group_idx),
    ]
    op.default(
        positions,
        seq_lens,
        req_pool_indices,
        valid_cache_lengths,
        input_ids,
        future_input_map,
        mrope_positions,
        execution_slots,
        fresh_execution_slots,
        state_write_req_pool_indices,
        input_lengths,
        nan_flags,
        input_start_offsets,
        active_request_mask,
        stopped,
        stacked_state_tables,
        draft_seq_lens,
        staged_req_pool_indices,
        staged_exec_slots,
        staged_fresh_slots,
        staged_decode_input_ids,
        spec_candidates_ready,
        force_single_token_verify,
        list(moe_counts_dst),
        list(moe_counts_src),
        kda_qsl_out,
        mega_moe_live_requests,
        scalar_cfg,
        list(sources),
        list(tables_dst),
        list(slots_dst),
        list(lengths_src),
        [int(x) for x in rows_list],
        [int(x) for x in live_list],
        [int(x) for x in widths],
        [int(x) for x in ratios],
        [int(x) for x in atoms],
        [int(x) for x in pages_list],
        [int(x) for x in page_sizes],
        [int(x) for x in leaf_groups],
        list(leaf_lengths),
        list(leaf_tables),
        [int(x) for x in floors],
        kda_tables,
        kda_lengths,
        kda_reads,
        kda_writes,
        tls_seq_lens,
        tls_page_table,
        tls_lengths_out,
        tls_key_cu_out,
        tls_thr_key_cu_out,
        tls_use_tls_out,
        tls_single_lengths_out,
        tls_single_table_out,
    )


def mega_decode_input_prep(
    *,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    input_ids: torch.Tensor,
    mrope_positions: torch.Tensor | None = None,
    state_write_req_pool_indices: torch.Tensor | None = None,
    input_lengths: torch.Tensor | None = None,
    nan_flags: torch.Tensor | None = None,
    input_start_offsets: torch.Tensor | None = None,
    active_request_mask: torch.Tensor | None = None,
    stopped: torch.Tensor | None = None,
    stacked_state_tables: torch.Tensor | None = None,
    draft_seq_lens: torch.Tensor | None = None,
    bs: int,
    uniform_input_length: int,
    total_tokens: int,
    max_bs: int,
    max_num_tokens: int,
    state_write_padding_slot: int,
    fill_input_lengths: bool = True,
    history_padded_bs: int = 0,
    history_width: int = 1,
    draft_padded_bs: int = 0,
) -> None:
    op = _native_op("npu_mega_decode_input_prep")
    if op is None:
        raise RuntimeError(
            "flash_ops does not provide custom::npu_mega_decode_input_prep"
        )
    op.default(
        positions,
        seq_lens,
        req_pool_indices,
        valid_cache_lengths,
        input_ids,
        mrope_positions,
        state_write_req_pool_indices,
        input_lengths,
        nan_flags,
        input_start_offsets,
        active_request_mask,
        stopped,
        stacked_state_tables,
        draft_seq_lens,
        int(bs),
        int(uniform_input_length),
        int(total_tokens),
        int(max_bs),
        int(max_num_tokens),
        int(state_write_padding_slot),
        bool(fill_input_lengths),
        int(history_padded_bs),
        int(history_width),
        int(draft_padded_bs),
    )


def mega_decode_load_inputs(
    future_input_map: torch.Tensor,
    req_pool_indices: torch.Tensor,
    input_ids_out: torch.Tensor,
    col0_max_id: int,
    tail_max_id: int,
) -> None:
    op = _native_op("npu_mega_decode_load_inputs")
    if op is not None:
        op.default(
            future_input_map,
            req_pool_indices,
            input_ids_out,
            int(col0_max_id),
            int(tail_max_id),
        )
        return
    width = future_input_map.shape[1]
    gathered = future_input_map.index_select(0, req_pool_indices).clone()
    if col0_max_id > 0:
        gathered[:, :1].clamp_(min=0, max=col0_max_id)
    if tail_max_id > 0 and width > 1:
        gathered[:, 1:].clamp_(min=0, max=tail_max_id)
    input_ids_out.view(-1, width).copy_(gathered)


def kda_decode_state_pages(
    tables: torch.Tensor | None,
    lengths: torch.Tensor | None,
    reads: torch.Tensor,
    writes: torch.Tensor,
    actual_bs: int,
    pad_page: int,
    *,
    verify: bool,
) -> None:
    op = _native_op("npu_kda_decode_state_pages")
    if op is not None:
        op.default(
            tables,
            lengths,
            reads,
            writes,
            int(actual_bs),
            int(pad_page),
            bool(verify),
        )
        return
    padded_bs = int(reads.shape[0])
    if tables is None or lengths is None or actual_bs <= 0:
        reads.fill_(pad_page)
        writes.fill_(pad_page)
        return
    active = min(int(actual_bs), padded_bs)
    row_tables = tables[:active]
    row_lens = lengths[:active].to(torch.int64)
    if verify:
        writes[:active].copy_(row_tables[:, : writes.shape[1]].to(writes.dtype))
        live_idx = ((row_lens > 0).to(torch.int64) * 2).clamp(max=tables.shape[1] - 1)
        chosen = row_tables.gather(1, live_idx[:, None]).squeeze(1)
        chosen = chosen.masked_fill(row_lens < 0, pad_page)
        reads[:active].copy_(chosen.to(reads.dtype))
    else:
        pos = (row_lens > 0).to(torch.int64)
        idx_r = pos * 2
        idx_w = 1 - pos
        col0 = row_tables.gather(1, idx_r[:, None]).squeeze(1)
        col1 = row_tables.gather(1, idx_w[:, None]).squeeze(1)
        reads[:active].copy_(col0.masked_fill(row_lens < 0, pad_page).to(reads.dtype))
        writes[:active].copy_(col1.masked_fill(row_lens < 0, pad_page).to(writes.dtype))
    if active < padded_bs:
        reads[active:].fill_(pad_page)
        writes[active:].fill_(pad_page)


def mega_decode_tables_and_state(
    *,
    sources: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    tables_dst: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    slots_dst: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    lengths_src: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    rows_list: list[int] | tuple[int, ...] = (),
    live_list: list[int] | tuple[int, ...] = (),
    widths: list[int] | tuple[int, ...] = (),
    ratios: list[int] | tuple[int, ...] = (),
    atoms: list[int] | tuple[int, ...] = (),
    pages_list: list[int] | tuple[int, ...] = (),
    page_sizes: list[int] | tuple[int, ...] = (),
    leaf_groups: list[int] | tuple[int, ...] = (),
    leaf_lengths: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    leaf_tables: list[torch.Tensor] | tuple[torch.Tensor, ...] = (),
    floors: list[int] | tuple[int, ...] = (),
    kda_tables: torch.Tensor | None = None,
    kda_lengths: torch.Tensor | None = None,
    kda_reads: torch.Tensor | None = None,
    kda_writes: torch.Tensor | None = None,
    kda_actual_bs: int = 0,
    kda_pad_page: int = -1,
    kda_verify: bool | None = None,
    tls_seq_lens: torch.Tensor | None = None,
    tls_page_table: torch.Tensor | None = None,
    tls_lengths_out: torch.Tensor | None = None,
    tls_key_cu_out: torch.Tensor | None = None,
    tls_thr_key_cu_out: torch.Tensor | None = None,
    tls_use_tls_out: torch.Tensor | None = None,
    tls_single_lengths_out: torch.Tensor | None = None,
    tls_single_table_out: torch.Tensor | None = None,
    tls_bs: int = 0,
    tls_spec_num_tokens: int = 1,
    tls_threshold: int = 0,
) -> None:
    op = _native_op("npu_mega_decode_tables_and_state")
    if op is None:
        raise RuntimeError(
            "flash_ops does not provide custom::npu_mega_decode_tables_and_state"
        )
    op.default(
        list(sources),
        list(tables_dst),
        list(slots_dst),
        list(lengths_src),
        [int(x) for x in rows_list],
        [int(x) for x in live_list],
        [int(x) for x in widths],
        [int(x) for x in ratios],
        [int(x) for x in atoms],
        [int(x) for x in pages_list],
        [int(x) for x in page_sizes],
        [int(x) for x in leaf_groups],
        list(leaf_lengths),
        list(leaf_tables),
        [int(x) for x in floors],
        kda_tables,
        kda_lengths,
        kda_reads,
        kda_writes,
        int(kda_actual_bs),
        int(kda_pad_page),
        bool(kda_verify),
        tls_seq_lens,
        tls_page_table,
        tls_lengths_out,
        tls_key_cu_out,
        tls_thr_key_cu_out,
        tls_use_tls_out,
        tls_single_lengths_out,
        tls_single_table_out,
        int(tls_bs),
        int(tls_spec_num_tokens),
        int(tls_threshold),
    )


def prepare_decode_index_slots(
    locations: torch.Tensor,
    out: torch.Tensor,
    min_slot: int,
    capacity: int,
) -> None:
    op = _native_op("npu_prepare_decode_index_slots")
    if op is not None:
        op.default(locations, out, int(min_slot), int(capacity))
        return
    slots = locations.to(torch.int64)
    valid = (slots >= int(min_slot)) & (slots < int(capacity))
    out.copy_(torch.where(valid, slots, torch.zeros_like(slots)))


def kda_pack_commit_tables(
    even_cols: list[torch.Tensor] | tuple[torch.Tensor, ...],
    odd_cols: list[torch.Tensor] | tuple[torch.Tensor, ...],
    accepted: torch.Tensor,
    out: torch.Tensor,
) -> None:
    op = _native_op("npu_kda_pack_commit_tables")
    if op is not None:
        op.default(list(even_cols), list(odd_cols), accepted, out)
        return
    stacked = torch.stack(
        [torch.stack([e, o], dim=-1) for e, o in zip(even_cols, odd_cols)], dim=1
    )
    rows = stacked.shape[0]
    if accepted.shape[0] > 0:
        out[:rows].copy_(stacked)


def apply_stop_conditions(
    *args,
    **kwargs,
):
    op = _native_op("npu_apply_stop_conditions")
    if op is None:
        raise RuntimeError(
            "flash_ops does not provide custom::npu_apply_stop_conditions"
        )
    return op.default(*args, **kwargs)


__all__ = [
    "apply_stop_conditions",
    "apply_stop_conditions_available",
    "kda_decode_state_pages",
    "kda_decode_state_pages_available",
    "kda_pack_commit_tables",
    "kda_pack_commit_tables_available",
    "mega_decode_input_prep",
    "mega_decode_input_prep_available",
    "mega_decode_load_inputs",
    "mega_decode_load_inputs_available",
    "mega_decode_tables_and_state",
    "mega_decode_tables_and_state_available",
    "mega_interstep_decode_prep",
    "mega_interstep_decode_prep_available",
    "prepare_decode_index_slots",
    "prepare_decode_index_slots_available",
]
