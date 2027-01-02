# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modifications Copyright (c) 2026 LightSeek Foundation
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Blackwell QSA attention with grouped query and KV operand reuse."""

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_tensor
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.common import (
    _CONVERT_WARPGROUPS,
    _HEAD_DIM,
    _SELECTED_WIDTH,
    _SMALL_MAX_CLUSTERS,
    _can_group_six_queries,
    _head_tile_for_geometry,
)
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.common import (
    _num_splits as _num_splits,
)
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.common import (
    _scalar,
    _select_launch_config,
    _sm_count,
    _to_tvm_meta,
    _wide_cluster_capacity,
)
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.kernel import (
    ByteUnionPrefill,
    MixedInputFusedMultiHeadAttentionDecode,
    Nvfp4ByteUnionPrefill,
)
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.prefix import (
    _prepare_query_groups,
)

_COMPILED_KERNELS = {}
_BYTE_UNION_FP8_KERNELS = {}
_BYTE_UNION_NVFP4_KERNELS = {}
_WARMED = set()


def _query_group_size(
    num_rows: int,
    num_kv_heads: int,
    heads_per_kv: int,
    max_seqlen_q: int,
    bf16_kv: bool,
    sm_count: int,
) -> int:
    """Group only consecutive queries in the same uniform request."""
    output_groups = num_rows * num_kv_heads
    if (
        not bf16_kv
        or heads_per_kv not in (6, 12)
        or max_seqlen_q % 2
        or output_groups < sm_count
    ):
        return 1
    if heads_per_kv == 12 and num_kv_heads == 2:
        if max_seqlen_q % 8 == 0 and output_groups >= sm_count * 6:
            return 8
        if max_seqlen_q % 6 == 0 and _can_group_six_queries(output_groups, sm_count):
            return 6
    if max_seqlen_q % 4 == 0 and output_groups >= sm_count * 3:
        return 4
    if heads_per_kv == 6 and max_seqlen_q % 3 == 0:
        return 3
    return 2


def _query_head_tile(heads_per_kv: int, head_tile: int, bf16_kv: bool) -> int:
    # Native 48/72/96 tiles pack twelve real heads per query without padding.
    if head_tile in (48, 72, 96):
        return heads_per_kv
    return _head_tile_for_geometry(heads_per_kv, bf16_kv, 1)


def _select_head_tile(heads_per_kv: int, bf16_kv: bool, query_group: int) -> int:
    """Select the launch tile, keeping query packing independent of grid policy."""
    if not bf16_kv and heads_per_kv == 12:
        # Cover twelve heads with one gather/conversion stream: the
        # eight-column tile gathers and converts every FP8 K/V tile twice.
        return 16
    return _head_tile_for_geometry(heads_per_kv * query_group, bf16_kv, query_group)


def _fp8_tail_geometry(
    bf16_kv: bool,
    heads_per_kv: int,
    kv_heads: int,
    kv_splits: int,
    query_rows_per_cta: int,
) -> bool:
    """Whether a launch leaves its spare MMA warp free for the FP8 private tail."""
    return (
        not bf16_kv
        and heads_per_kv == 12
        and kv_heads == 2
        and kv_splits == 1
        and query_rows_per_cta == 1
    )


def _configuration(
    rows: int,
    q_heads: int,
    kv_heads: int,
    max_seqlen_q: int,
    bf16_kv: bool,
    sm_count: int,
    device: int,
    *,
    prefill: bool,
) -> tuple[int, int, int, int, int, int, bool, bool, bool]:
    heads_per_kv = q_heads // kv_heads
    query_group = _query_group_size(
        rows, kv_heads, heads_per_kv, max_seqlen_q, bf16_kv, sm_count
    )
    head_tile = _select_head_tile(heads_per_kv, bf16_kv, query_group)
    head_tiles_per_row = kv_heads * cute.ceil_div(heads_per_kv, head_tile)
    query_rows_per_cta, kv_splits, smem_slots, async_ready = _select_launch_config(
        rows,
        head_tiles_per_row,
        bf16_kv,
        sm_count,
        (
            _wide_cluster_capacity(device)
            if rows * head_tiles_per_row <= _SMALL_MAX_CLUSTERS
            else 0
        ),
        heads_per_kv=heads_per_kv,
    )
    if prefill and not _fp8_tail_geometry(
        bf16_kv, heads_per_kv, kv_heads, kv_splits, query_rows_per_cta
    ):
        raise ValueError(
            f"QSA FP8 prefill tactic has no launch for {rows} rows of {q_heads} "
            f"query and {kv_heads} {'BF16' if bf16_kv else 'FP8'} KV heads: it "
            "needs FP8 K/V, 12 query heads per KV head over 2 KV heads, and one "
            "query row and one KV split per CTA"
        )
    return (
        head_tile,
        query_group,
        kv_splits,
        query_rows_per_cta,
        2 if head_tile in (48, 64, 72, 96) else smem_slots,
        smem_slots,
        async_ready,
        heads_per_kv == 12 and kv_heads == 2 and query_group == 2 and rows > 128,
        prefill,
    )


def warmup(query, key_cache, value_cache, *, max_rows, enable_pdl):
    """Warm every launch configuration for this model's cache and row budget.

    Args:
        query: BF16 query prototype supplying device and fixed head geometry.
        key_cache: Model's BF16 or FP8 key cache; its layout stays fixed.
        value_cache: Value cache matching the key cache.
        max_rows: Largest row count whose execution configurations to warm.
        enable_pdl: Programmatic dependent launch setting to compile.

    Returns:
        None. Compiled configurations remain cached for subsequent calls.
    """
    key = (
        query.device.index,
        query.shape[1],
        key_cache.shape,
        key_cache.dtype,
        max_rows,
        enable_pdl,
    )
    if key in _WARMED:
        return
    bf16_kv = key_cache.dtype is torch.bfloat16
    sm_count = _sm_count(query.device.index)
    configurations = {}
    # These are the divisibility cases in _query_group_size: width 1 disables
    # grouping, 2/4 select pairs/quads, 6 covers groups of three/six, and 8
    # reaches the widest group. Row counts independently select launch policy.
    for rows in range(1, max_rows + 1):
        for width in (1, 2, 4, 6, 8):
            if rows % width == 0:
                config = _configuration(
                    rows,
                    query.shape[1],
                    key_cache.shape[1],
                    width,
                    bf16_kv,
                    sm_count,
                    query.device.index,
                    prefill=False,
                )
                configurations.setdefault(config, (rows, width))
    warmup_rows = max(rows for rows, _ in configurations.values())
    sample = query.new_zeros((warmup_rows, *query.shape[1:]))
    selected = torch.full(
        (warmup_rows, _SELECTED_WIDTH),
        -1,
        dtype=torch.int32,
        device=query.device,
    )
    for rows, width in configurations.values():
        kernel(
            sample[:rows],
            key_cache,
            value_cache,
            selected[:rows],
            scale=1.0,
            max_seqlen_q=width,
            k_scale=None,
            v_scale=None,
            enable_pdl=enable_pdl,
            prefill=False,
        )
    _WARMED.add(key)


def _compile_kernel(
    query: torch.Tensor,
    original_query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    output: torch.Tensor,
    kv_splits: int,
    enable_pdl: bool,
    query_rows_per_cta: int,
    bf16_smem_slots: int,
    bf16_async_ready: bool,
    head_tile: int,
    query_group: int,
    prefix_shared: torch.Tensor,
    distinct_bf16_smem_slots: int,
    prefill: bool,
):
    bf16_kv = key_cache.dtype is torch.bfloat16
    kv_heads = key_cache.shape[1]
    heads_per_kv = original_query.shape[1] // kv_heads
    query_head_tile = _query_head_tile(heads_per_kv, head_tile, bf16_kv)
    problem_shape = (
        # Tensor layouts carry rows; the remaining dimensions are model facts.
        None,
        kv_heads * query_head_tile * query_group if query_group > 1 else query.shape[1],
        kv_heads,
        key_cache.shape[0],
        _HEAD_DIM,
    )
    native_head_tile = head_tile in (48, 72, 96)
    single_softmax_g2 = head_tile == 32 and query_group == 2 and heads_per_kv == 12
    softmax_warpgroups = (
        3 if native_head_tile else 2 if head_tile == 64 or query_group in (3, 4) else 1
    )
    if heads_per_kv == 12:
        register_budget = (
            (112, 48, 80)
            if native_head_tile and kv_heads == 2
            else (
                (104, 48, 72)
                if native_head_tile
                else (
                    (168, 48, 96)
                    if head_tile == 64
                    else (208, 80, 112) if single_softmax_g2 else None
                )
            )
        )
    else:
        register_budget = None
    prefetch_fp8_tail = not prefill and _fp8_tail_geometry(
        bf16_kv, heads_per_kv, kv_heads, kv_splits, query_rows_per_cta
    )
    fmha = MixedInputFusedMultiHeadAttentionDecode(
        kv_splits,
        enable_pdl,
        query_rows_per_cta,
        bf16_smem_slots,
        bf16_async_ready,
        head_tile,
        problem_shape,
        query_group,
        heads_per_kv,
        query_group > 1,
        False,
        softmax_warpgroups,
        _sm_count(query.device.index),
        register_budget=register_budget,
        distinct_bf16_smem_slots=distinct_bf16_smem_slots,
        launch_threads_per_cta=None,
        scalar_softmax_stats=head_tile in (72, 96),
        direct_query=query_group > 1,
        bucket_prefix=False,
        leader_first=head_tile in (72, 96),
        producer_warpgroups=(
            1
            if heads_per_kv == 12
            and kv_heads == 2
            and head_tile == 16
            and query_group == 1
            and bf16_async_ready
            and bf16_smem_slots == 3
            else _CONVERT_WARPGROUPS
        ),
        private_tail_workers=(
            2
            if query_group == 1
            and heads_per_kv == 6
            and kv_heads == 1
            and bf16_kv
            and kv_splits == 1
            and bf16_async_ready
            else 0
        ),
        cached_bf16_lookahead=False,
        work_sync_threads=0,
        prefix_in_cta=prefix_shared.numel() == 0,
        large_query_grid=original_query.shape[0] > 128,
        # Unsplit FP8 tiles retain one CTA per SM. Use the spare MMA warp for
        # private K/V, and the remaining shared-memory budget for copy lookahead.
        fp8_gather_depth=4 if prefetch_fp8_tail else 3,
        prefetch_fp8_tail=prefetch_fp8_tail,
        fp8_tail_worker=prefill,
    )

    return _compile_qsa(
        fmha,
        query,
        _dynamic_rows(original_query),
        key_cache,
        value_cache,
        output,
        query_group,
        _SELECTED_WIDTH,
    )


def _dynamic_rows(tensor):
    return _to_tvm_meta(tensor, 16).mark_compact_shape_dynamic(
        mode=0, stride_order=(0, 1, 2)
    )


def _compile_qsa(
    fmha, query, source_meta, key_cache, value_cache, output, query_group, slot_width
):
    prefix_meta = make_fake_tensor(
        cutlass.Int32,
        (cute.sym_int64(),),
        stride=(cute.sym_int64(),),
        assumed_align=4,
    )
    return cute.compile(
        fmha,
        _dynamic_rows(query),
        source_meta,
        _dynamic_rows(key_cache) if fmha.inline_nvfp4 else _to_tvm_meta(key_cache, 16),
        (
            _dynamic_rows(value_cache)
            if fmha.inline_nvfp4
            else _to_tvm_meta(value_cache, 16)
        ),
        make_fake_tensor(
            cutlass.Int32,
            (cute.sym_int64(divisibility=query_group), slot_width),
            stride=(cute.sym_int64(), cute.sym_int64()),
            assumed_align=16,
        ),
        prefix_meta,
        _dynamic_rows(output),
        1.0,
        1.0,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 3",
    )


def kernel(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
    enable_pdl: bool,
    prefill: bool,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run direct-slot QSA with exact prefix reuse within uniform requests.

    Query heads form contiguous groups for each KV head. Non-positive selected
    slots are masked, and each query retains its own last three candidates.
    With an FP8 cache, each query and KV split stops its prefix loop after the
    last 128-entry tile holding a positive id (at least one tile); the skipped
    tiles hold only masked entries, so the output matches the full loop. K/V
    offsets are 64-bit. The enable_pdl flag is retained by CUDA graph capture.
    ``prefill`` selects the FP8 prefill tactic (QSA README) and raises
    ValueError for a launch configuration without one.
    Returns BF16 output with the query's shape, written into ``out`` when
    given (contiguous, the query's shape and dtype).
    """
    if query.ndim != 3 or query.shape[-1] != _HEAD_DIM:
        raise ValueError("QSA requires query shape [tokens, query_heads, 256]")
    if key_cache.ndim != 3 or key_cache.shape[-1] != _HEAD_DIM:
        raise ValueError("QSA requires key cache shape [slots, kv_heads, 256]")
    num_q_heads, num_kv_heads = query.shape[1], key_cache.shape[1]
    if num_q_heads < 1 or num_kv_heads < 1 or num_q_heads % num_kv_heads:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if num_q_heads == num_kv_heads:
        raise ValueError("QSA requires at least two query heads per KV head")
    if value_cache.shape != key_cache.shape:
        raise ValueError("QSA requires matching K/V cache shapes")
    if selected_slots.shape != (query.shape[0], _SELECTED_WIDTH):
        raise ValueError("QSA requires selected slots shape [tokens, 2051]")
    if query.dtype is not torch.bfloat16:
        raise TypeError("QSA requires BF16 query")
    if key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError("QSA requires BF16 or FP8 E4M3FN K/V cache")
    if value_cache.dtype is not key_cache.dtype:
        raise TypeError("QSA requires matching K/V cache dtypes")
    if selected_slots.dtype is not torch.int32:
        raise TypeError("QSA requires int32 selected slots")
    if max_seqlen_q < 1 or query.shape[0] % max_seqlen_q:
        raise ValueError("max_seqlen_q must be positive and divide the query rows")
    if out is not None and (
        out.shape != query.shape
        or out.dtype is not query.dtype
        or out.device != query.device
        or not out.is_contiguous()
    ):
        raise ValueError("QSA output must be a contiguous tensor like the query")
    if query.shape[0] == 0:
        return torch.empty_like(query) if out is None else out
    if not query.is_contiguous():
        query = query.contiguous()
    output = (
        torch.empty(query.shape, dtype=query.dtype, device=query.device)
        if out is None
        else out
    )
    scale_qs = float(scale) * _scalar(k_scale, 1.0)
    scale_o = _scalar(v_scale, 1.0)
    bf16_kv = key_cache.dtype is torch.bfloat16
    heads_per_kv = num_q_heads // num_kv_heads
    sm_count = _sm_count(query.device.index)
    config = _configuration(
        query.shape[0],
        num_q_heads,
        num_kv_heads,
        max_seqlen_q,
        bf16_kv,
        sm_count,
        query.device.index,
        prefill=prefill,
    )
    (
        head_tile,
        query_group,
        kv_splits,
        query_rows_per_cta,
        bf16_smem_slots,
        distinct_bf16_smem_slots,
        bf16_async_ready,
        _,
        _,
    ) = config
    query_head_tile = _query_head_tile(heads_per_kv, head_tile, bf16_kv)
    prepared_query = query
    prefix_shared = selected_slots[:, 0]
    if query_group > 1 and heads_per_kv == 12:
        if query_group == 2:
            # The empty flag selects exact detection inside the attention CTA.
            prefix_shared = (
                selected_slots[:0, 0]
                if num_kv_heads == 2
                else torch.empty((0,), dtype=torch.int32, device=query.device)
            )
        else:
            if num_kv_heads == 2 and query_head_tile == heads_per_kv:
                prepared_query = query.view(
                    query.shape[0] // query_group,
                    num_kv_heads * query_head_tile * query_group,
                    _HEAD_DIM,
                )
            prefix_shared = torch.empty(
                (query.shape[0] // query_group,), dtype=torch.int32, device=query.device
            )
            _prepare_query_groups(
                selected_slots,
                prefix_shared,
                num_kv_heads,
                query_group,
                enable_pdl,
            )
    cache_key = (
        query.device.index,
        num_q_heads,
        num_kv_heads,
        key_cache.shape[0],
        key_cache.dtype,
        config,
        enable_pdl,
    )
    compiled = _COMPILED_KERNELS.get(cache_key)
    if compiled is None:
        compiled = _compile_kernel(
            prepared_query,
            query,
            key_cache,
            value_cache,
            selected_slots,
            output,
            kv_splits,
            enable_pdl,
            query_rows_per_cta,
            bf16_smem_slots,
            bf16_async_ready,
            head_tile,
            query_group,
            prefix_shared,
            distinct_bf16_smem_slots,
            prefill,
        )
        _COMPILED_KERNELS[cache_key] = compiled
    compiled(
        prepared_query,
        query,
        key_cache.view(torch.uint8) if not bf16_kv else key_cache,
        value_cache.view(torch.uint8) if not bf16_kv else value_cache,
        selected_slots,
        prefix_shared,
        output,
        scale_qs,
        scale_o,
    )
    return output


def byte_union_fp8_direct_output_kernel(
    packed_q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    byte_words: torch.Tensor,
    meta: torch.Tensor,
    scale: float,
    out: torch.Tensor,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """Attend directly to physical FP8 slots for six adjacent queries per group.

    packed_q [groups,6*Hq,256] packs heads in KV, query, GQA-head order.
    slots [groups,capacity] and byte_words [groups,capacity/4] cover 128-token
    tiles. Each low-to-high byte in a word specifies the queries selecting
    its physical token. meta [groups,4] holds first query, query count,
    valid token count and tile count. These tensors must come from the
    matching byte-union producer. A readable padding row is required in KV.
    Returns BF16 out [rows,Hq,256] for 16 or 24 query heads.
    """
    return _byte_union_direct_output_kernel(
        packed_q,
        k,
        v,
        slots,
        byte_words,
        meta,
        scale,
        out,
        enable_pdl=enable_pdl,
        inline_nvfp4=False,
    )


def _byte_union_direct_output_kernel(
    packed_q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slots: torch.Tensor,
    byte_words: torch.Tensor,
    meta: torch.Tensor,
    scale: float,
    out: torch.Tensor,
    *,
    enable_pdl: bool,
    inline_nvfp4: bool,
) -> torch.Tensor:
    if inline_nvfp4 and out.shape[1:] != (16, _HEAD_DIM):
        raise ValueError(
            "Inline NVFP4 needs a 48-column head tile to fit shared memory"
        )
    if out.shape[1:] not in ((16, _HEAD_DIM), (24, _HEAD_DIM)):
        raise ValueError("out must have 16 or 24 query heads of dimension 256")
    query_heads = out.shape[1]
    if packed_q.shape[1:] != (6 * query_heads, _HEAD_DIM):
        raise ValueError(
            "packed_q must contain six rows of output query heads per group"
        )
    groups = packed_q.shape[0]
    if groups > 2**31 - 1:
        raise ValueError("union group count exceeds the CUDA grid.x limit")
    if (
        not groups <= out.shape[0] <= 6 * groups
        or packed_q.dtype != torch.bfloat16
        or out.dtype != packed_q.dtype
    ):
        raise ValueError(
            "Q and output must be BF16 and the union groups must cover the output rows"
        )
    cache_dtype = torch.uint8 if inline_nvfp4 else torch.float8_e4m3fn
    head_width = _HEAD_DIM // 2 + _HEAD_DIM // 16 if inline_nvfp4 else _HEAD_DIM
    if (
        k.ndim != 3
        or k.shape[1:] != (2, head_width)
        or k.shape[0] < 2
        or v.shape != k.shape
        or k.dtype != cache_dtype
        or v.dtype != k.dtype
    ):
        raise ValueError(
            f"K/V must be {cache_dtype} [physical_slots,2,{head_width}] with a readable padding slot"
        )
    if slots.ndim != 2 or slots.shape[0] != groups:
        raise ValueError("slots must have shape [groups,capacity]")
    capacity = slots.shape[1]
    # This SMEM tactic concurrently stages a complete six-query union and six
    # FP8 gather buffers. Budget for all six full-width native selections, including tails.
    max_capacity = ((6 * _SELECTED_WIDTH + 127) // 128) * 128
    if not 128 <= capacity <= max_capacity or capacity % 128:
        raise ValueError(
            f"union capacity must be a multiple of 128, up to {max_capacity}"
        )
    if byte_words.shape != (groups, capacity // 4) or meta.shape != (groups, 4):
        raise ValueError(
            "byte_words and meta must match the group count and union capacity"
        )
    if any(t.dtype != torch.int32 for t in (slots, byte_words, meta)):
        raise ValueError("union slots, byte_words and meta must be int32")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            "byte-union attention requires a finite positive softmax scale"
        )
    operands = (
        ("packed_q", packed_q, 16),
        ("k", k, 16),
        ("v", v, 16),
        ("slots", slots, 16),
        ("byte_words", byte_words, 4),
        ("meta", meta, 4),
    )
    if not out.is_cuda or any(
        t.device != out.device or not t.is_contiguous()
        for t in (packed_q, k, v, slots, byte_words, meta, out)
    ):
        raise ValueError(
            "all byte-union operands must be contiguous on one CUDA device"
        )
    if out.data_ptr() % 16:
        raise ValueError("out must be 16-byte aligned")
    for name, operand, alignment in operands:
        if operand.data_ptr() % alignment:
            raise ValueError(f"{name} must be {alignment}-byte aligned")
        if _tensor_byte_ranges_overlap(out, operand):
            raise ValueError(f"out overlaps {name}")
    if not groups:
        return out
    mask_words = byte_words.view(-1)
    # The inline reader addresses rows directly with a fixed byte stride.
    cache_slots = None if inline_nvfp4 else k.shape[0]
    kernels = _BYTE_UNION_NVFP4_KERNELS if inline_nvfp4 else _BYTE_UNION_FP8_KERNELS
    key = (out.device.index, query_heads, cache_slots, capacity, enable_pdl)
    compiled = kernels.get(key)
    if compiled is None:
        # A packed input row holds six original queries. MMA covers all their
        # heads for one KV head, while the output stays in original query order.
        kv_heads = k.shape[1]
        logical_heads_per_kv = query_heads // kv_heads
        packed_heads_per_kv = packed_q.shape[1] // kv_heads
        # The fourth SMEM slot permits three gathers in flight. Shift 16
        # registers per thread from the three softmax groups to the two
        # converters and the MMA group, keeping the CTA budget unchanged.
        separate_kv = not inline_nvfp4 and ByteUnionPrefill.separate_kv_producers(
            packed_heads_per_kv
        )
        kernel_type = Nvfp4ByteUnionPrefill if inline_nvfp4 else ByteUnionPrefill
        fmha = kernel_type(
            kv_splits=1,
            enable_pdl=enable_pdl,
            query_rows_per_cta=1,
            bf16_smem_slots=1,
            bf16_async_ready=False,
            head_tile=packed_heads_per_kv,
            problem_shape=(None, packed_q.shape[1], kv_heads, cache_slots, _HEAD_DIM),
            query_group=1,
            original_heads_per_kv=logical_heads_per_kv,
            caller_allocates_scratch=False,
            reuse_work=False,
            softmax_warpgroups=3,
            device_sm_count=_sm_count(out.device.index),
            register_budget=(
                (96, 64, 80) if inline_nvfp4 or separate_kv else (112, 48, 80)
            ),
            distinct_bf16_smem_slots=1,
            launch_threads_per_cta=None,
            scalar_softmax_stats=True,
            direct_query=False,
            bucket_prefix=False,
            leader_first=False,
            producer_warpgroups=_CONVERT_WARPGROUPS,
            private_tail_workers=0,
            cached_bf16_lookahead=False,
            work_sync_threads=0,
            prefix_in_cta=False,
            large_query_grid=False,
            fp8_gather_depth=3 if separate_kv else 2,
            prefetch_fp8_tail=False,
            fp8_tail_worker=False,
        )
        group_meta = make_fake_tensor(
            cutlass.Int32, (cute.sym_int64(), 4), stride=(4, 1), assumed_align=4
        )
        with torch.cuda.device(out.device):
            compiled = _compile_qsa(fmha, packed_q, group_meta, k, v, out, 1, capacity)
        kernels[key] = compiled
    with torch.cuda.device(out.device):
        compiled(
            packed_q,
            meta,
            k.view(torch.uint8),
            v.view(torch.uint8),
            slots,
            mask_words,
            out,
            float(scale),
            1.0,
        )
    return out


def _tensor_byte_ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Test the byte ranges occupied by two contiguous views."""
    if a.device != b.device or not a.numel() or not b.numel():
        return False
    a_ptr, b_ptr = a.data_ptr(), b.data_ptr()
    return a_ptr < b_ptr + b.nbytes and b_ptr < a_ptr + a.nbytes
