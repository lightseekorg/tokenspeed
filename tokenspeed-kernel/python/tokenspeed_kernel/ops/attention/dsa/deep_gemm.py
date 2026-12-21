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

import functools
from collections.abc import Callable

import torch
from tokenspeed_kernel._optional import has_optional_package

# The package defines its feature names before importing its leaves, so the
# partially initialized package already carries them here.
from tokenspeed_kernel.ops.attention.dsa import (
    CANDIDATE_LENS_CPU_FEATURE,
    INDEX_CANDIDATE_PAGES_FEATURE,
    INDEX_CANDIDATE_SCORES_OUT_FEATURE,
    INDEX_K_WORKSPACE_ROWS_FEATURE,
    MXFP4_INDEX_QUERY_FORMAT,
    DSAIndexCandidatePages,
)
from tokenspeed_kernel.ops.attention.dsa._triton import index_candidates
from tokenspeed_kernel.ops.attention.dsa.cuda import (
    has_ragged_decode_topk,
    ragged_decode_topk,
)
from tokenspeed_kernel.ops.attention.dsa.cute_dsl import (
    gvr_decode_topk,
    gvr_prefill_topk,
    has_gvr_topk,
)
from tokenspeed_kernel.ops.attention.dsa.flashinfer import (
    deterministic_decode_topk,
    has_deterministic_decode_topk,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    combine_topk_weights,
    gather_index_k_workspace,
    local_topk_to_global_slots,
    mark_forced_initial_local_logits,
    quantize_index_query_weights,
)
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.indexer import _mxfp4_cache_view
from tokenspeed_kernel.ops.attention.dsv41.triton import _LAYOUTS
from tokenspeed_kernel.ops.kvcache.index_k_scale import UNIT_UE8M0_X4
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.workspace import persistent_workspace_region

platform = current_platform()


_dcp_deep_select = None
if platform.is_hopper:
    try:
        from tokenspeed_kernel.ops.attention.dsa._cute_dsl import (
            deep_select as _dcp_deep_select,
        )
    except ImportError:
        pass

_LOGITS_DTYPES = (
    frozenset({torch.float32, torch.bfloat16})
    if platform.is_blackwell
    else frozenset({torch.float32})
)
# Leaves can serve a batch-invariant selection only where the lowest-index
# tie-break top-k exists.
_TOPK_FEATURES = frozenset({"forced_initial_local"}) | (
    frozenset({"batch_invariant"}) if has_deterministic_decode_topk() else frozenset()
)
# The prefill leaf sizes its chunk launches from the host mirror of each
# token's candidate count (``candidate_lens_cpu``) and scores FP8 rows handed
# to it in workspace-row order (``index_k_fp8`` + ``index_k_scale``), so it
# declares the features the facade routes those keywords by.
_PREFILL_TOPK_FEATURES = _TOPK_FEATURES | frozenset(
    {CANDIDATE_LENS_CPU_FEATURE, INDEX_K_WORKSPACE_ROWS_FEATURE}
)


def _row_invariant_topk(
    logits: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor, topk: int
) -> None:
    """Select each row's top-k over its first ``lengths`` columns, row-locally.

    Equal scores resolve toward the lowest column, so the selected set is a
    function of the row alone: batch composition, row count and tiling cannot
    change it (the cluster and ragged top-k kernels switch algorithms and
    CTA splits with the row count). Columns past a row's length come back as
    local offsets >= its length; ``logits`` is masked in place.
    """
    col_ids = torch.arange(logits.shape[1], dtype=torch.int32, device=logits.device)
    logits.masked_fill_(
        col_ids.view(1, -1) >= lengths.to(torch.int32).view(-1, 1), float("-inf")
    )
    if logits.shape[1] < int(topk):
        logits = torch.nn.functional.pad(
            logits, (0, int(topk) - logits.shape[1]), value=float("-inf")
        )
    deterministic_decode_topk(logits, out, int(topk))


def _widen_logits_rows(logits: torch.Tensor) -> torch.Tensor:
    """Widen a DeepGEMM ``[:, :cols]`` logits slice back to its padded rows.

    DeepGEMM's ``fp8_fp4_mqa_logits`` family allocates ``[rows, aligned_cols]``
    and returns the slice ``[:, :cols]``, which is non-contiguous whenever
    ``cols < aligned_cols`` and would force a copy inside kernels that
    require compact rows (e.g. the ragged CUDA top-k of the KVP candidates).
    When the input is such a row slice of one owned allocation, return the full
    ``[rows, aligned_cols]`` view — safe for length-aware consumers that never
    read a row past its seq_len bound, since the extra columns are allocation
    padding. Any other tensor is returned as is.
    """
    if logits.dim() == 2 and logits.stride(-1) == 1:
        rows, cols = logits.shape
        stride0 = logits.stride(0)
        storage_elems = logits.untyped_storage().nbytes() // logits.element_size()
        if stride0 > cols and logits.storage_offset() + rows * stride0 <= storage_elems:
            return logits.as_strided((rows, stride0), (stride0, 1))
    return logits


def _causal_row_lengths(seq_lens: torch.Tensor, q_len_per_req: int) -> torch.Tensor:
    """Per-row causal candidate counts: verify row ``j`` of a request sees
    ``seq_lens[req] - (q_len_per_req - 1) + j`` columns."""
    if q_len_per_req == 1:
        return seq_lens
    offsets = torch.arange(
        1 - q_len_per_req, 1, device=seq_lens.device, dtype=torch.int32
    )
    return (seq_lens.unsqueeze(1) + offsets).reshape(-1)


def _pad_index_heads(
    q: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adapt 16-head index scoring to DeepGEMM's 32/64-head ABI.

    Added heads carry zero queries and weights, leaving the caller's score
    scale and real-head contributions unchanged.
    """
    if q.shape[1] != 16:
        return q, weights
    padded_q = q.new_zeros((q.shape[0], 32, q.shape[2]))
    padded_weights = weights.new_zeros((weights.shape[0], 32))
    padded_q[:, :16].copy_(q)
    padded_weights[:, :16].copy_(weights)
    return padded_q, padded_weights


@functools.cache
def _warmup_dcp_topk(capacity: int, device: torch.device, enable_pdl: bool) -> None:
    # Batch geometry can choose a different cluster during capture. Compile all
    # variants of this capacity on the first eager call, as the V4.1 indexer does.
    _dcp_deep_select.warmup((capacity,), device, enable_pdl=enable_pdl)


def _dcp_topk_supports_lengths(scores: torch.Tensor, topk: int) -> bool:
    """Whether the selector can safely ignore uninitialized logits padding."""
    selector = _dcp_deep_select
    if (
        selector is None
        or not 1 <= topk <= selector.MAX_TOPK
        or scores.dtype != torch.float32
        or not scores.is_cuda
        or scores.ndim != 2
    ):
        return False

    rows, width = scores.shape
    alignment = selector.SCORE_ALIGNMENT
    padded_width = (width + alignment - 1) // alignment * alignment
    storage_end = scores.storage_offset() + (rows - 1) * scores.stride(0) + padded_width
    if (
        rows == 0
        or width == 0
        or scores.stride(1) != 1
        or scores.stride(0) < padded_width
        or scores.stride(0) % alignment
        or scores.data_ptr() % (alignment * scores.element_size())
        or storage_end * scores.element_size() > scores.untyped_storage().nbytes()
    ):
        return False

    return True


def _dcp_ragged_rows(scores: torch.Tensor, topk: int) -> torch.Tensor | None:
    """Return a row-major view of ``scores`` that persistent_topk reads in place.

    The CUDA ragged top-k strides rows by the view's column count, reads only
    each row's first ``lengths`` scores with 16-byte vector loads and offsets
    rows in 32-bit arithmetic. A contiguous matrix is used as is; DeepGEMM's
    ``[:, :width]`` slice is widened to its padded rows instead of copied.
    Tables narrower than ``topk`` keep ``torch.topk``, which is cheap there.
    """
    if (
        not has_ragged_decode_topk()
        or topk not in (512, 1024, 2048)
        or scores.dtype != torch.float32
        or not scores.is_cuda
        or scores.ndim != 2
    ):
        return None

    rows, width = scores.shape
    if rows == 0 or width < topk or scores.stride(1) != 1:
        return None
    # No scrub: the mask already cleans each valid prefix and the kernel skips the tail.
    view = _widen_logits_rows(scores)
    row_stride = view.shape[1]
    if (
        not view.is_contiguous()
        or row_stride % 4
        or view.data_ptr() % 16
        or (rows - 1) * row_stride >= 1 << 32
    ):
        return None
    return view


def _dcp_gvr_rows(scores: torch.Tensor) -> torch.Tensor | None:
    """Return a row-major view of ``scores`` GVR's prefill entry reads in place.

    GVR loads FP32 or BF16 rows with 16-byte vectors from a 16-byte aligned
    base, rows a multiple of four (FP32) or eight (BF16) elements apart. A
    contiguous matrix is used as is; DeepGEMM's ``[:, :width]`` slice is
    widened to its padded rows. Other layouts keep the remaining selectors.
    """
    if (
        not has_gvr_topk()
        or scores.dtype not in (torch.float32, torch.bfloat16)
        or not scores.is_cuda
        or scores.ndim != 2
        or scores.stride(1) != 1
    ):
        return None
    view = _widen_logits_rows(scores)
    if (
        not view.is_contiguous()
        or view.shape[1] % (16 // view.element_size())
        or view.data_ptr() % 16
    ):
        return None
    return view


def _select_dcp_index_candidates(
    scores: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    initial_tokens: int,
    local_tokens: int,
    scores_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    gvr_rows = _dcp_gvr_rows(scores)
    use_gvr = gvr_rows is not None
    deep_select = not use_gvr and _dcp_topk_supports_lengths(scores, topk)
    ragged_rows = None if use_gvr or deep_select else _dcp_ragged_rows(scores, topk)
    # Like non-DCP decode, GVR uses the row lengths and assumes finite
    # visible logits. Only forced windows need to be marked with +inf.
    if not use_gvr or initial_tokens or local_tokens:
        index_candidates.mask_index_scores(
            scores,
            positions,
            lengths,
            causal_lens,
            page_size,
            initial_tokens,
            local_tokens,
            mask_tail=not (use_gvr or deep_select) and ragged_rows is None,
        )
    values = None
    if use_gvr:
        # Each row's candidates are its [0, length) range. GVR's prefill plans
        # follow the row count's tier and a power-of-two bucket of the width,
        # all compiled under kernel warmup, so the per-forward widths of KVP
        # prefill tiles and the decode batch sizes never compile.
        row_ends = lengths.reshape(-1)
        offsets = torch.empty(
            (scores.shape[0], topk), dtype=torch.int32, device=scores.device
        )
        gvr_prefill_topk(
            gvr_rows,
            _zero_row_starts(row_ends.numel(), row_ends.device),
            row_ends,
            max_row_keys=scores.shape[1],
            out=offsets,
        )
    elif deep_select:
        selector = _dcp_deep_select
        capacity = selector.capacity_for(topk)
        _warmup_dcp_topk(capacity, scores.device, pdl_enabled())
        cluster_size = selector.choose_cluster_size(
            *scores.shape, capacity, platform.sm_count
        )
        offsets, values = selector.deepselect_topk(
            scores,
            lengths.reshape(-1),
            topk,
            capacity=capacity,
            cluster_size=cluster_size,
        )
    elif ragged_rows is not None:
        # Reads masked prefixes only and pads short rows with -1; the gather drops -inf.
        offsets = torch.empty(
            (scores.shape[0], topk), dtype=torch.int32, device=scores.device
        )
        ragged_decode_topk(
            ragged_rows,
            offsets,
            topk,
            lengths=lengths.reshape(-1),
            max_seq_len=scores.shape[1],
            q_len_per_req=1,
            enable_pdl=pdl_enabled(),
        )
    else:
        offsets = index_candidates.candidate_topk_offsets(scores, topk)

    return index_candidates.gather_index_candidates(
        offsets,
        scores,
        positions,
        page_size,
        lengths=lengths,
        selected_scores=values,
        scores_out=scores_out,
    )


def _check_out(
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
    *,
    tokens: int,
    topk: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_out = (tokens, int(topk))
    if out is None:
        out = torch.empty(expected_out, dtype=torch.int32, device=device)
    elif out.shape != expected_out or out.dtype != torch.int32 or out.device != device:
        raise ValueError(
            "out must be int32 with shape "
            f"{expected_out} on {device}, got {tuple(out.shape)} {out.dtype} {out.device}"
        )
    expected_lens = (tokens,)
    if lens_out is None:
        lens_out = torch.empty(expected_lens, dtype=torch.int32, device=device)
    elif (
        lens_out.shape != expected_lens
        or lens_out.dtype != torch.int32
        or lens_out.device != device
    ):
        raise ValueError(
            "lens_out must be int32 with shape "
            f"{expected_lens} on {device}, got "
            f"{tuple(lens_out.shape)} {lens_out.dtype} {lens_out.device}"
        )
    return out, lens_out


def _resolve_prefill_tile_max_seqlen_k(
    candidate_lens: torch.Tensor,
    candidate_lens_cpu: torch.Tensor | None,
    *,
    start: int,
    end: int,
    max_seqlen_k: int | None,
) -> int:
    if candidate_lens_cpu is not None:
        return int(candidate_lens_cpu[start:end].max().item())
    if max_seqlen_k is not None:
        return int(max_seqlen_k)
    return int(candidate_lens[start:end].max().item())


# DeepGEMM's sm100 MQA logits score block-scaled MX rows; sm90 scores FP8 rows
# with per-token FP32 scales. Head weights set the reduction and logits
# dtype (FP32, or BF16 on Blackwell). Blackwell ``fp8_scaled`` planes store
# each key's power-of-two scale as four equal UE8M0 bytes
# (``kvcache/index_k_scale.py``), read as the scales of its four groups. FP8 queries keep
# their per-(token, head) scale folded into the weights and pass unit MX
# scales, which is exact since relu commutes with a positive scale.
_MX_SCORING = platform.is_blackwell
_HAS_DEEP_GEMM = platform.is_hopper_plus and has_optional_package("deep_gemm")

# Constant sm100 inputs, grown on demand and never freed: graphs captured over
# an earlier buffer keep replaying from it.
_unit_query_scales: dict[torch.device, list[torch.Tensor]] = {}
_request_row_ids: dict[tuple[torch.device, int], list[torch.Tensor]] = {}
_row_starts: dict[torch.device, list[torch.Tensor]] = {}


def _grown_constant(
    cache: dict[object, list[torch.Tensor]],
    key: object,
    numel: int,
    make: Callable[[int], torch.Tensor],
) -> torch.Tensor:
    buffers = cache.setdefault(key, [])
    if not buffers or buffers[-1].numel() < numel:
        size = max(numel, 2 * buffers[-1].numel() if buffers else 0)
        if torch.cuda.is_current_stream_capturing():
            # Never store a graph-private pool tensor in a process-wide cache:
            # its memory can be recycled by another graph on replay.
            return make(numel)
        with persistent_workspace_region():
            buffers.append(make(size))
    return buffers[-1][:numel]


def _zero_row_starts(rows: int, device: torch.device) -> torch.Tensor:
    return _grown_constant(
        _row_starts,
        device,
        rows,
        lambda size: torch.zeros(size, dtype=torch.int32, device=device),
    )


def _query_scales(q_fp8: torch.Tensor) -> torch.Tensor | None:
    """Unit MX scale words ``[*q_fp8.shape[:-1]]`` for sm100, None for sm90."""
    if not _MX_SCORING:
        return None
    numel = q_fp8.numel() // q_fp8.shape[-1]
    words = _grown_constant(
        _unit_query_scales,
        q_fp8.device,
        numel,
        lambda size: torch.full(
            (size,), UNIT_UE8M0_X4, dtype=torch.int32, device=q_fp8.device
        ),
    )
    return words.view(q_fp8.shape[:-1])


def _request_rows(
    rows: int, device: torch.device, query_group_size: int
) -> torch.Tensor | None:
    """Contiguous request IDs for sm100's per-token paged scheduler."""
    if not _MX_SCORING:
        return None
    group = int(query_group_size)
    return _grown_constant(
        _request_row_ids,
        (device, group),
        rows,
        lambda size: (
            torch.arange(size, dtype=torch.int32, device=device)
            if group == 1
            else torch.arange(size, dtype=torch.int32, device=device).div(
                group, rounding_mode="floor"
            )
        ),
    )


def _logits_block_table(block_table: torch.Tensor, q_len_per_req: int) -> torch.Tensor:
    """Read-only page rows for DeepGEMM's paged MQA scorer."""
    if q_len_per_req == 1:
        return block_table

    # SM100PagedMQALogitsScheduler reads only the first row of each run
    # of equal request IDs. Row r * q_len_per_req must address request r.
    # The intervening rows overlap and must never be read independently.
    requests, pages = block_table.shape
    stride, remainder = divmod(block_table.stride(0), q_len_per_req)
    if _MX_SCORING and not remainder and block_table.stride(1) == 1:
        rows = requests * q_len_per_req
        end = block_table.storage_offset() + (rows - 1) * stride + pages
        if end * block_table.element_size() <= block_table.untyped_storage().nbytes():
            return block_table.as_strided((rows, pages), (stride, 1))

    # SM90 and callers without the padded backing storage need physical rows.
    return block_table.repeat_interleave(q_len_per_req, dim=0).contiguous()


# mxfp4 planes (DSV4.1's index rows, ``kvcache/triton.py``
# ``index_k_layernorm_fp8_scatter``): each 64-row page holds the rows' E2M1
# codes, 64 bytes per 128-element key, then one int32 word of four UE8M0
# scales per row. Only sm100's MQA logits score E2M1 x E2M1 with these scales.
_MXFP4_CODE_BYTES = _LAYOUTS["index"][2]
_MXFP4_ROW_BYTES = _LAYOUTS["index"][3]
_MXFP4_SCALE_BYTES = _MXFP4_ROW_BYTES - _MXFP4_CODE_BYTES
_MXFP4_SCORING_CAPABILITY = CapabilityRequirement(
    min_arch_version=ArchVersion(10, 0),
    max_arch_version=ArchVersion(10, 3),
    vendors=frozenset({"nvidia"}),
)


def _mxfp4_index_pages(index_k_cache: torch.Tensor, page_size: int) -> torch.Tensor:
    """A packed ``[slots, 68]`` mxfp4 plane as ``[pages, page_size * 68]``
    page bytes."""
    return index_k_cache.view(-1, page_size * _MXFP4_ROW_BYTES)


def _mxfp4_scoring_weights(
    weights: torch.Tensor,
    softmax_scale: float,
    logits_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Reuse pre-folded contiguous head weights in ``logits_dtype`` when
    ``softmax_scale == 1.0``; otherwise apply ``softmax_scale`` via
    ``combine_topk_weights``."""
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
        out=torch.empty(weights.shape, dtype=logits_dtype, device=device),
    )


def _fused_scoring_topk(
    q_values: torch.Tensor,
    keys: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    *,
    dense_rows: int,
    max_row_keys: int,
    ranks_every_candidate: bool,
) -> bool:
    """Select a prefill chunk's top-k with the fused scoring + top-k kernel
    where it applies and is the faster path; False leaves ``out`` untouched.

    The kernel ranks every candidate by score alone (no forced tokens) and
    takes ties at the k-th score in launch order, so it is neither the forced
    selection nor batch invariant. Its restrictions are the shapes it is built
    for; the row and key thresholds are measured.
    """
    from tokenspeed_kernel.thirdparty.cuda import fused_mqa_topk

    num_keys = keys[0].shape[0]
    if not (
        ranks_every_candidate
        and _MX_SCORING
        and weights.dtype == torch.float32
        and q_values.dtype == torch.float8_e4m3fn
        and tuple(q_values.shape[1:]) == (fused_mqa_topk.HEADS, fused_mqa_topk.HEAD_DIM)
        and out.shape[1] in fused_mqa_topk.TOPKS
        and out.is_contiguous()
        and fused_mqa_topk.available(q_values.device)
    ):
        return False
    # Built by the first chunk of any size, so the startup forward compiles it
    # rather than the first long-context request.
    fused_mqa_topk.build()
    if not fused_mqa_topk.beats_dense(
        q_values.device,
        rows=q_values.shape[0],
        dense_rows=dense_rows,
        keys=num_keys,
        max_row_keys=max_row_keys,
        topk=out.shape[1],
    ):
        return False
    fused_mqa_topk.fused_mqa_topk_prefill(
        q_values,
        keys[0],
        fused_mqa_topk.key_scales(keys[1]),
        weights.contiguous(),
        row_starts,
        row_ends,
        out,
    )
    return True


if _HAS_DEEP_GEMM:
    prepare_cuda_toolkit_env()
    import deep_gemm
    from tokenspeed_kernel.thirdparty.cuda.indexer_topk import indexer_topk_prefill

    def _deep_gemm_paged_mqa_plan(
        *,
        page_size: int,
        seq_lens_2d: torch.Tensor,
        out: object | None = None,
        operation: str,
    ) -> torch.Tensor:
        if deep_gemm.get_pdl() != pdl_enabled():
            deep_gemm.set_pdl(pdl_enabled())
        refreshed = deep_gemm.get_paged_mqa_logits_metadata(
            seq_lens_2d.reshape(-1, 1),
            page_size,
            deep_gemm.get_num_sms(),
            indices=_request_rows(
                seq_lens_2d.numel(), seq_lens_2d.device, seq_lens_2d.shape[1]
            ),
        )
        if out is None:
            with torch.inference_mode(False):
                return refreshed.clone()

        if (
            not isinstance(out, torch.Tensor)
            or out.shape != refreshed.shape
            or out.device != refreshed.device
            or out.dtype != refreshed.dtype
        ):
            actual = (
                f"{tuple(out.shape)} {out.dtype} {out.device}"
                if isinstance(out, torch.Tensor)
                else type(out).__name__
            )
            raise RuntimeError(
                f"{operation} plan changed shape during CUDA graph replay; "
                "recapture or use eager for this batch. "
                f"captured={actual}, refreshed={tuple(refreshed.shape)} "
                f"{refreshed.dtype} {refreshed.device}"
            )
        with torch.inference_mode():
            out.copy_(refreshed)
        return out

    @register_kernel(
        "attention",
        "dsa_plan",
        name="deep_gemm_dsa_plan",
        solution="deep_gemm",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset({format_signature()}),
        traits={
            "page_size": frozenset({64}),
        },
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_dsa_plan(
        *,
        page_size: int,
        seq_lens_2d: torch.Tensor,
        out: object | None = None,
    ) -> torch.Tensor:
        return _deep_gemm_paged_mqa_plan(
            page_size=page_size,
            seq_lens_2d=seq_lens_2d,
            out=out,
            operation="DSA paged top-k",
        )

    def _deep_gemm_dsa_decode_topk_impl(
        queries: tuple[torch.Tensor, torch.Tensor | None],
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        *,
        page_size: int,
        topk: int,
        q_len_per_req: int,
        seq_lens_2d: torch.Tensor | None,
        plan: object | None,
        out: torch.Tensor | None,
        lens_out: torch.Tensor | None,
        initial_tokens: int,
        local_tokens: int,
        batch_invariant: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score encoded index queries over a paged plane, then select top-k.

        The FP8 and mxfp4 decode leaves differ only in how they encode the
        queries and view the plane. ``queries`` is DeepGEMM's ``(values
        [tokens, 1, heads, ...], scale words or None)``, ``weights`` the FP32/BF16
        ``[tokens, heads]`` head weights carrying every scale the encoding
        leaves out, and ``index_k_cache`` the ``[pages, page_size, 1, row_bytes]``
        page view of the plane.
        """
        if seq_lens_2d is None or plan is None:
            raise RuntimeError(
                "DeepGEMM DSA decode top-k requires precomputed plan and "
                "seq_lens_2d (built once per forward via dsa_plan)."
            )

        max_seq_len = block_table.shape[1] * page_size
        if max_seq_len < int(topk):
            raise RuntimeError(
                "DeepGEMM DSA paged top-k requires block table capacity >= topk; "
                f"got capacity={max_seq_len}, topk={topk}"
            )

        tokens = queries[0].shape[0]
        device = queries[0].device
        out, lens_out = _check_out(
            out,
            lens_out,
            tokens=tokens,
            topk=topk,
            device=device,
        )

        logits_block_table = _logits_block_table(block_table, q_len_per_req)
        if deep_gemm.get_pdl() != pdl_enabled():
            deep_gemm.set_pdl(pdl_enabled())
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            queries,
            index_k_cache,
            weights,
            seq_lens_2d.reshape(-1, 1),
            logits_block_table,
            plan,
            max_seq_len,
            indices=_request_rows(tokens, device, q_len_per_req),
        )
        logits_full = _widen_logits_rows(logits)
        use_gvr = not batch_invariant and has_gvr_topk()
        use_ragged = (
            not (batch_invariant or use_gvr)
            and logits.dtype == torch.float32
            and has_ragged_decode_topk()
        )
        # Per-row lengths only where a consumer reads them, built once.
        row_lengths = (
            _causal_row_lengths(seq_lens, q_len_per_req)
            if initial_tokens + local_tokens > 0 or not (use_gvr or use_ragged)
            else None
        )
        if initial_tokens + local_tokens > 0:
            mark_forced_initial_local_logits(
                logits_full,
                row_lengths,
                initial_tokens=initial_tokens,
                local_tokens=local_tokens,
            )
        local_topk_offsets = torch.empty_like(out)
        if use_gvr:
            # Length-aware like the ragged path below: no pre-masking needed.
            gvr_decode_topk(
                logits,
                seq_lens,
                q_len_per_req=q_len_per_req,
                max_seq_len=max_seq_len,
                out=local_topk_offsets,
            )
        elif use_ragged:
            ragged_decode_topk(
                logits,
                local_topk_offsets,
                topk,
                lengths=seq_lens,
                q_len_per_req=q_len_per_req,
                max_seq_len=max_seq_len,
                enable_pdl=pdl_enabled(),
            )
        else:
            # Batch-invariant selection, or no ragged CUDA top-k: mask each row
            # to its causal window first.
            _row_invariant_topk(logits, row_lengths, local_topk_offsets, topk)

        return local_topk_to_global_slots(
            local_topk_offsets=local_topk_offsets,
            block_table=block_table,
            block_size=int(page_size),
            seq_lens=seq_lens,
            q_len_per_req=q_len_per_req,
            out=out,
            lens_out=lens_out,
        )

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="deep_gemm_dsa_decode_topk",
        solution="deep_gemm",
        features=_TOPK_FEATURES,
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.float32),
                ),
                # Raw indexer weights: the fused combine kernel upcasts.
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        traits={
            "logits_dtype": _LOGITS_DTYPES,
            "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            "index_heads": frozenset({16, 32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed"}),
        },
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_dsa_decode_topk(
        q: torch.Tensor,
        weights: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        page_size: int,
        topk: int,
        softmax_scale: float,
        q_len_per_req: int = 1,
        index_k_cache: torch.Tensor | None = None,
        seq_lens_2d: torch.Tensor | None = None,
        plan: object | None = None,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
        initial_tokens: int = 0,
        local_tokens: int = 0,
        batch_invariant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Dispatch selects BF16/FP32 weights; their producer supplies unit
        # inner stride, including packed projection views. Metadata buffers
        # are allocated as contiguous int32 by the backend.
        q, weights = _pad_index_heads(q, weights)
        q_fp8, scaled_weights = quantize_index_query_weights(
            q,
            weights,
            softmax_scale,
            weights_out=torch.empty(weights.shape, dtype=logits_dtype, device=q.device),
        )
        q_fp8 = q_fp8.view(q.shape[0], 1, q.shape[1], q.shape[-1])
        return _deep_gemm_dsa_decode_topk_impl(
            (q_fp8, _query_scales(q_fp8)),
            scaled_weights,
            index_k_cache.view(-1, int(page_size), 1, index_k_cache.shape[-1]),
            seq_lens,
            block_table,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            seq_lens_2d=seq_lens_2d,
            plan=plan,
            out=out,
            lens_out=lens_out,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            batch_invariant=batch_invariant,
        )

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="deep_gemm_dsa_decode_topk_mxfp4",
        solution="deep_gemm",
        features=_TOPK_FEATURES,
        capability=_MXFP4_SCORING_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    q=MXFP4_INDEX_QUERY_FORMAT,
                    weights=dense_tensor_format(weights_dtype),
                )
                for weights_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        traits={
            "logits_dtype": _LOGITS_DTYPES,
            "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed"}),
        },
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_dsa_decode_topk_mxfp4(
        q: torch.Tensor,
        weights: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        page_size: int,
        topk: int,
        softmax_scale: float,
        q_scales: torch.Tensor,
        index_k_cache: torch.Tensor,
        index_k_format: str,
        q_len_per_req: int = 1,
        seq_lens_2d: torch.Tensor | None = None,
        plan: object | None = None,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
        initial_tokens: int = 0,
        local_tokens: int = 0,
        batch_invariant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode top-k of mxfp4 queries over an mxfp4 plane.

        ``q`` holds E2M1 codes ``[tokens, heads, 64]`` and ``q_scales`` each
        head's four UE8M0 scales as one int32 word. DeepGEMM applies the
        query and key scales inside the MMA, so only ``softmax_scale`` is
        folded into the weights. ``index_k_format`` is ``"mxfp4"`` by
        selection.
        """
        return _deep_gemm_dsa_decode_topk_impl(
            (
                q.contiguous().view(torch.int8).unsqueeze(1),
                q_scales.contiguous().unsqueeze(1),
            ),
            _mxfp4_scoring_weights(weights, softmax_scale, logits_dtype, q.device),
            _mxfp4_cache_view(_mxfp4_index_pages(index_k_cache, page_size), page_size),
            seq_lens,
            block_table,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            seq_lens_2d=seq_lens_2d,
            plan=plan,
            out=out,
            lens_out=lens_out,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            batch_invariant=batch_invariant,
        )

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="deep_gemm_dsa_prefill_topk",
        solution="deep_gemm",
        features=_PREFILL_TOPK_FEATURES,
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.float32),
                ),
                # Raw indexer weights: the fused combine kernel upcasts.
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        traits={
            "logits_dtype": _LOGITS_DTYPES,
            "index_heads": frozenset({16, 32, 64}),
            "head_dim": frozenset({128}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed"}),
        },
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_dsa_prefill_topk(
        q: torch.Tensor,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        topk: int,
        softmax_scale: float,
        index_k_cache: torch.Tensor | None = None,
        page_size: int | None = None,
        index_k_fp8: torch.Tensor | None = None,
        index_k_scale: torch.Tensor | None = None,
        max_logits_bytes: int | None = None,
        candidate_lens_cpu: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
        initial_tokens: int = 0,
        local_tokens: int = 0,
        batch_invariant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        q = q.contiguous()
        q, weights = _pad_index_heads(q, weights)
        q_fp8, scaled_weights = quantize_index_query_weights(
            q,
            weights,
            softmax_scale,
            weights_out=torch.empty(weights.shape, dtype=logits_dtype, device=q.device),
        )
        if index_k_fp8 is None or index_k_scale is None:
            hd = q.shape[-1]
            if hd != 128:
                raise ValueError(
                    f"deep_gemm_dsa_prefill_topk requires head_dim == 128, got {hd}"
                )
            row_bytes = hd + 4
            pages = index_k_cache.view(-1, int(page_size) * row_bytes)
            codes, scale_words = gather_index_k_workspace(
                pages,
                kv_workspace_slots,
                page_size=int(page_size),
                code_bytes=hd,
            )
            index_k_fp8 = codes.view(q_fp8.dtype)
            index_k_scale = (
                scale_words if _MX_SCORING else scale_words.view(torch.float32)
            )
        k_fp8 = (
            index_k_fp8.view(q_fp8.dtype)
            if index_k_fp8.dtype == torch.uint8
            else index_k_fp8
        )
        return _deep_gemm_dsa_prefill_topk_impl(
            (q_fp8, None),
            scaled_weights,
            (k_fp8.contiguous(), index_k_scale.squeeze(-1).contiguous()),
            row_starts,
            row_ends,
            topk=topk,
            max_logits_bytes=max_logits_bytes,
            candidate_lens_cpu=candidate_lens_cpu,
            max_seqlen_k=max_seqlen_k,
            out=out,
            lens_out=lens_out,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            batch_invariant=batch_invariant,
        )

    @register_kernel(
        "attention",
        "dsa_prefill_topk",
        name="deep_gemm_dsa_prefill_topk_mxfp4",
        solution="deep_gemm",
        features=_TOPK_FEATURES | frozenset({CANDIDATE_LENS_CPU_FEATURE}),
        capability=_MXFP4_SCORING_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    q=MXFP4_INDEX_QUERY_FORMAT,
                    weights=dense_tensor_format(weights_dtype),
                )
                for weights_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        traits={
            "logits_dtype": _LOGITS_DTYPES,
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed"}),
        },
        priority=Priority.PERFORMANT,
    )
    def deep_gemm_dsa_prefill_topk_mxfp4(
        q: torch.Tensor,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        topk: int,
        softmax_scale: float,
        q_scales: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        index_k_format: str,
        max_logits_bytes: int | None = None,
        candidate_lens_cpu: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        out: torch.Tensor | None = None,
        lens_out: torch.Tensor | None = None,
        initial_tokens: int = 0,
        local_tokens: int = 0,
        batch_invariant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k of mxfp4 queries over an mxfp4 plane.

        The workspace rows' codes and scale words are gathered from their
        pages (codes at ``row * 64``, scales after the page's codes) and
        scored with the queries' own scales, as in
        :func:`deep_gemm_dsa_decode_topk_mxfp4`. ``index_k_format`` is
        ``"mxfp4"`` by selection.
        """
        pages = _mxfp4_index_pages(index_k_cache, page_size)
        codes, scales = gather_index_k_workspace(
            pages,
            kv_workspace_slots,
            page_size=page_size,
            code_bytes=_MXFP4_CODE_BYTES,
        )
        return _deep_gemm_dsa_prefill_topk_impl(
            (q.contiguous().view(torch.int8), q_scales.contiguous()),
            _mxfp4_scoring_weights(weights, softmax_scale, logits_dtype, q.device),
            (codes.view(torch.int8), scales),
            row_starts,
            row_ends,
            topk=topk,
            max_logits_bytes=max_logits_bytes,
            candidate_lens_cpu=candidate_lens_cpu,
            max_seqlen_k=max_seqlen_k,
            out=out,
            lens_out=lens_out,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            batch_invariant=batch_invariant,
        )

    def _deep_gemm_dsa_prefill_topk_impl(
        queries: tuple[torch.Tensor, torch.Tensor | None],
        weights: torch.Tensor,
        keys: tuple[torch.Tensor, torch.Tensor],
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        *,
        topk: int,
        max_logits_bytes: int | None,
        candidate_lens_cpu: torch.Tensor | None,
        max_seqlen_k: int | None,
        out: torch.Tensor | None,
        lens_out: torch.Tensor | None,
        initial_tokens: int,
        local_tokens: int,
        batch_invariant: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score encoded index queries over workspace-row keys, then select top-k.

        The FP8 and mxfp4 prefill leaves differ only in how they encode the
        queries and gather the keys. ``queries`` is DeepGEMM's ``(values
        [tokens, heads, ...], scale words [tokens, heads])``, or ``(values,
        None)`` for FP8 values whose scales ride in the weights: each tile
        then takes its unit scales from :func:`_query_scales`, so that
        constant grows only to a tile.
        ``weights`` the FP32/BF16 ``[tokens, heads]`` head weights carrying every
        scale the encoding leaves out, and ``keys`` the ``(values, scale
        words)`` of the workspace rows in workspace-row order.
        """
        q_values, q_scale_words = queries
        device = q_values.device
        row_starts = row_starts.to(device=device, dtype=torch.int32).contiguous()
        row_ends = row_ends.to(device=device, dtype=torch.int32).contiguous()
        tokens = q_values.shape[0]
        out, lens_out = _check_out(
            out,
            lens_out,
            tokens=tokens,
            topk=topk,
            device=device,
        )
        candidate_lens = (row_ends - row_starts).clamp_min(0)
        torch.clamp(candidate_lens, max=int(topk), out=lens_out)
        if tokens == 0:
            return out, lens_out

        max_row_keys = _resolve_prefill_tile_max_seqlen_k(
            candidate_lens,
            candidate_lens_cpu,
            start=0,
            end=tokens,
            max_seqlen_k=max_seqlen_k,
        )
        if max_logits_bytes is None:
            max_query_rows = tokens
        else:
            # Each logits row holds its own history, not the whole KV workspace.
            max_query_rows = max(
                1,
                int(max_logits_bytes)
                // (max(max_row_keys, 1) * weights.element_size()),
            )
        if _fused_scoring_topk(
            q_values,
            keys,
            weights,
            row_starts,
            row_ends,
            out,
            dense_rows=max_query_rows,
            max_row_keys=max_row_keys,
            ranks_every_candidate=(
                not batch_invariant and initial_tokens == 0 and local_tokens == 0
            ),
        ):
            return out, lens_out
        if batch_invariant:
            out.fill_(-1)
        else:
            local_starts = _zero_row_starts(min(tokens, max_query_rows), device)
        for start in range(0, tokens, max_query_rows):
            end = min(start + max_query_rows, tokens)
            tile_max_seqlen_k = _resolve_prefill_tile_max_seqlen_k(
                candidate_lens,
                candidate_lens_cpu,
                start=start,
                end=end,
                max_seqlen_k=max_seqlen_k,
            )
            if deep_gemm.get_pdl() != pdl_enabled():
                deep_gemm.set_pdl(pdl_enabled())
            tile_q = q_values[start:end].contiguous()
            logits = deep_gemm.fp8_fp4_mqa_logits(
                (
                    tile_q,
                    (
                        _query_scales(tile_q)
                        if q_scale_words is None
                        else q_scale_words[start:end].contiguous()
                    ),
                ),
                keys,
                weights[start:end].contiguous(),
                row_starts[start:end],
                row_ends[start:end],
                max_seqlen_k=max(tile_max_seqlen_k, 1),
            )
            logits = _widen_logits_rows(logits)
            tile_lens = candidate_lens[start:end]
            mark_forced_initial_local_logits(
                logits,
                tile_lens,
                initial_tokens=initial_tokens,
                local_tokens=local_tokens,
            )
            if batch_invariant:
                tile_out = out[start:end]
                _row_invariant_topk(logits, tile_lens, tile_out, topk)
                tile_out.masked_fill_(tile_out >= tile_lens.view(-1, 1), -1)
            elif has_gvr_topk():
                gvr_prefill_topk(
                    logits,
                    local_starts[: end - start],
                    tile_lens,
                    max_row_keys=tile_max_seqlen_k,
                    out=out[start:end],
                )
            else:
                indexer_topk_prefill(
                    logits,
                    local_starts[: end - start],
                    tile_lens,
                    out[start:end],
                    int(topk),
                )
        return out, lens_out


if _HAS_DEEP_GEMM:

    def _deep_gemm_dsa_index_candidates_impl(
        queries: tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        causal_lens: torch.Tensor,
        *,
        page_size: int,
        query_group_size: int,
        topk: int,
        initial_tokens: int,
        local_tokens: int,
        pages: DSAIndexCandidatePages | None,
        scores_out: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score encoded index queries over this rank's owned pages, then
        select its local candidates.

        The FP8 and mxfp4 candidate leaves differ only in how they encode the
        queries and view the plane, as the decode leaves do
        (:func:`_deep_gemm_dsa_decode_topk_impl`): ``queries`` is DeepGEMM's
        ``(values [rows, 1, heads, ...], scale words)``, ``weights`` the FP32/BF16
        ``[rows, heads]`` head weights carrying every scale the encoding
        leaves out, and ``index_k_cache`` the ``[pages, page_size, 1, row_bytes]``
        page view of the plane.
        """
        if pages is None:
            pages, positions, lengths = index_candidates.compact_index_pages(
                local_page_table,
                query_requests,
                causal_lens,
                page_size,
                query_group_size=query_group_size,
            )
            scoring_lengths = lengths.clamp_min(1)
            plan = None
        else:
            # Compacted once per forward, shared by every tile and layer.
            scoring_lengths = pages.scoring_lengths
            plan = pages.scoring_plan
            pages, positions, lengths = pages.pages, pages.positions, pages.lengths
        if deep_gemm.get_pdl() != pdl_enabled():
            deep_gemm.set_pdl(pdl_enabled())
        rows = _request_rows(queries[0].shape[0], queries[0].device, query_group_size)
        if plan is None:
            plan = deep_gemm.get_paged_mqa_logits_metadata(
                scoring_lengths, page_size, deep_gemm.get_num_sms(), indices=rows
            )
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            queries,
            index_k_cache,
            weights,
            scoring_lengths,
            pages,
            plan,
            pages.shape[1] * page_size,
            indices=rows,
        )
        return _select_dcp_index_candidates(
            logits,
            positions,
            lengths,
            causal_lens,
            page_size=page_size,
            topk=topk,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            scores_out=scores_out,
        )

    @register_kernel(
        "attention",
        "dsa_index_candidates",
        name="deep_gemm_dsa_index_candidates",
        solution="deep_gemm",
        features={INDEX_CANDIDATE_PAGES_FEATURE, INDEX_CANDIDATE_SCORES_OUT_FEATURE},
        priority=Priority.PERFORMANT,
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.bfloat16),
                    weights=dense_tensor_format(dtype),
                )
                for dtype in (torch.bfloat16, torch.float32)
            }
        ),
        traits={
            "logits_dtype": _LOGITS_DTYPES,
            "index_heads": frozenset({16, 32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "index_k_format": frozenset({"fp8_scaled"}),
            "index_k_layout": frozenset({"packed"}),
        },
    )
    def deep_gemm_dsa_index_candidates(
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        causal_lens: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        page_size: int,
        query_group_size: int,
        topk: int,
        softmax_scale: float,
        initial_tokens: int,
        local_tokens: int,
        pages: DSAIndexCandidatePages | None = None,
        scores_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The quantizer reads strided rows, as a projection's column view.
        if q.stride(-1) != 1:
            q = q.contiguous()
        q, weights = _pad_index_heads(q, weights)
        q_fp8, weights = quantize_index_query_weights(
            q,
            weights,
            softmax_scale,
            weights_out=torch.empty(weights.shape, dtype=logits_dtype, device=q.device),
        )
        q_fp8 = q_fp8.view(q.shape[0], 1, q.shape[1], q.shape[2])
        return _deep_gemm_dsa_index_candidates_impl(
            (q_fp8, _query_scales(q_fp8)),
            weights,
            index_k_cache.view(-1, page_size, 1, index_k_cache.shape[-1]),
            local_page_table,
            query_requests,
            causal_lens,
            page_size=page_size,
            query_group_size=query_group_size,
            topk=topk,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            pages=pages,
            scores_out=scores_out,
        )

    @register_kernel(
        "attention",
        "dsa_index_candidates",
        name="deep_gemm_dsa_index_candidates_mxfp4",
        solution="deep_gemm",
        features={INDEX_CANDIDATE_PAGES_FEATURE, INDEX_CANDIDATE_SCORES_OUT_FEATURE},
        priority=Priority.PERFORMANT,
        capability=_MXFP4_SCORING_CAPABILITY,
        signatures=frozenset(
            {
                format_signature(
                    q=MXFP4_INDEX_QUERY_FORMAT,
                    weights=dense_tensor_format(weights_dtype),
                )
                for weights_dtype in (torch.bfloat16, torch.float32)
            }
        ),
        traits={
            "logits_dtype": _LOGITS_DTYPES,
            "index_heads": frozenset({32, 64}),
            "head_dim": frozenset({128}),
            "page_size": frozenset({64}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed"}),
        },
    )
    def deep_gemm_dsa_index_candidates_mxfp4(
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        local_page_table: torch.Tensor,
        query_requests: torch.Tensor,
        causal_lens: torch.Tensor,
        *,
        logits_dtype: torch.dtype,
        page_size: int,
        topk: int,
        softmax_scale: float,
        initial_tokens: int,
        local_tokens: int,
        q_scales: torch.Tensor,
        query_group_size: int,
        index_k_format: str,
        pages: DSAIndexCandidatePages | None = None,
        scores_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Local candidates of mxfp4 queries over this rank's mxfp4 pages.

        ``q`` holds E2M1 codes ``[rows, heads, 64]`` and ``q_scales`` each
        head's four UE8M0 scales as one int32 word; only ``softmax_scale`` is
        folded into the weights, as in :func:`deep_gemm_dsa_decode_topk_mxfp4`.
        DeepGEMM scores every row against its own pages and causal length, so
        ``query_group_size`` (rows of one request's verify window, which a
        scorer may let share key tiles) leaves the result unchanged.
        ``index_k_format`` is ``"mxfp4"`` by selection.
        """
        return _deep_gemm_dsa_index_candidates_impl(
            (
                q.contiguous().view(torch.int8).unsqueeze(1),
                q_scales.contiguous().unsqueeze(1),
            ),
            _mxfp4_scoring_weights(weights, softmax_scale, logits_dtype, q.device),
            _mxfp4_cache_view(_mxfp4_index_pages(index_k_cache, page_size), page_size),
            local_page_table,
            query_requests,
            causal_lens,
            page_size=page_size,
            query_group_size=query_group_size,
            topk=topk,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
            pages=pages,
            scores_out=scores_out,
        )
