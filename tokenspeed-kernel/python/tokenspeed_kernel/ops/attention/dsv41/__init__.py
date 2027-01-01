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

"""DeepSeek V4.1 cache codecs, sparse attention and hierarchical selection.

Importing this family registers its Triton, AMD Gluon, and optional native
solutions.

Standalone packed rows place value bytes before scales (even FP4 element in
low nibble). Formats: global = 512D E2M1/E4M3 groups of16, 288 bytes;
index = 128D E2M1/E8M0 groups of32, 68 bytes; SWA = 512D E4M3/E8M0
 groups of32, 528 bytes -- the entire post-RoPE vector is quantized. The
swa_v4/global_v4 rows are the same 512D content in FlashMLA's V4 layout: a
576-byte data row of 448 E4M3 NoPE bytes then the 64 RoPE dims left as BF16,
and an 8-byte scale row of E8M0 per64 with a pad byte. They exist for targets
whose FlashMLA reads V4 only.

Paged fields use page-planar storage: all64 value rows, then all64 scale rows.
Their uint8 [pages,64,row_bytes] shape describes storage, not decoded row axes.
Portable codecs honor every byte stride; native kernels require contiguous
page bytes and aligned page strides. Physical slots address a particular field;
invalid slots read zero or skip writes. Callers own mapping, causal lengths,
RoPE, normalization, output buffers and cache lifetime.

The ``dspark_*`` helpers serve the checkpoint-local DSpark drafter, whose
context windows are BF16 [pages,64,512] fields of the SWA group: one launch
per stage turns projected rows into window rows (kv_norm, RoPE, the SWA
codec's quantize-dequantize round trip, masked scatter), one launch derives a
verify step's bonus tokens and anchors, and one launch expands anchors into
the block's ids, positions, HC mix and workspace addressing.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from tokenspeed_kernel import platform
from tokenspeed_kernel.ops.attention.dsv41._inputs import (
    DecodeAddressOutputs,
    IndexKeyInput,
    IndexQueryInput,
    PreparedIndexQuery,
    PreparedRoPEPositions,
    SelectionSlots,
)
from tokenspeed_kernel.ops.attention.dsv41._metadata import (
    DeferredCandidateExtraction,
    defer_candidate_extraction,
    index_logit_rows,
    tiled_index_logit_bytes,
)
from tokenspeed_kernel.ops.attention.mla._triton.page_table import bounded_group_slots
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import (
    NoKernelFoundError,
    select_kernel,
    spec_matches_traits,
)
from tokenspeed_kernel.signature import dense_format_signature

VERIFY_LAYOUT_MAX_TOKENS = 4096

__all__ = [
    "VERIFY_LAYOUT_MAX_TOKENS",
    "IndexKeyInput",
    "IndexQueryInput",
    "PreparedIndexQuery",
    "PreparedRoPEPositions",
    "prepare_index_query",
    "SelectionSlots",
    "DeferredCandidateExtraction",
    "defer_candidate_extraction",
    "decode_rows",
    "decode_window",
    "global_slots",
    "global_write_slots",
    "load_global_history",
    "load_global_histories",
    "prefill_indices",
    "prefill_swa_indices",
    "prefill_workspace_rows",
    "prefill_indices_with_positions",
    "compact_slots",
    "selection_table",
    "cache_pack",
    "cache_unpack",
    "cache_scatter",
    "cache_gather",
    "index_q_quantize",
    "index_key_norm_rope",
    "index_key_norm_rope_scatter",
    "index_query_rope_weights",
    "index_query_rope_quant",
    "dense_prefill",
    "selected_attention",
    "supports_e4m3_prefill_workspace",
    "selected_attention_fp8",
    "h16_decode",
    "can_use_h16_decode",
    "has_canonical_fused_prefill",
    "allocate_fp8_output",
    "scatter_attention_output_fp8",
    "prepare_fused_decode_weights",
    "selected_attention_rope",
    "selected_attention_rope_mxfp8",
    "selected_prefill_attention_rope",
    "new_attention_schedule",
    "index_score",
    "index_topk",
    "prefill_topk_writes_slots",
    "prepare_index_topk",
    "new_index_metadata",
    "index_logit_rows",
    "paged_decode_index_workspace_bytes",
    "tiled_index_logit_bytes",
    "tiled_index_logits_supported",
    "index_query_split_min_rows",
    "index_select_all",
    "local_index_supported",
    "index_candidates",
    "merge_index_candidates",
    "compressor_tail_scatter",
    "compressor_pool",
    "has_compressor_kernel",
    "compressor_metadata",
    "swa_rope_scatter",
    "global_rope_scatter",
    "rope_inplace",
    "rope_weights_inplace",
    "rope_pad_query",
    "rope_pad_query_swa_scatter",
    "rmsnorm_quantize_fp8_group32_swa_scatter",
    "has_rmsnorm_quantize_fp8_group32_swa_scatter",
    "rope_quantize_fp8_grouped",
    "verify_layout",
    "select_verify_budget",
    "DecodeAddressOutputs",
    "dspark_rows",
    "dspark_rows_multi",
    "dspark_anchors",
    "dspark_block",
    "dspark_workspace",
    "dspark_workspace_current",
    "dspark_workspace_history",
    "history_pack",
]


def _kernel(mode: str, x: torch.Tensor):
    return select_kernel(
        "attention",
        "dsv41_" + mode,
        dense_format_signature(("x",), (x.dtype,)),
        features=None,
        platform=None,
        traits=None,
        solution=None,
        override=None,
    )


def index_key_norm_rope(values, weight, positions, cos_sin_cache, eps):
    """Normalize BF16 [T,128] index keys and rotate their interleaved tail.

    weight is contiguous BF16 [128], positions is integer [T], cos_sin_cache
    is FP32 [max_position, rotary_dim], and eps is positive. Negative positions
    use row zero. Returns fresh contiguous BF16 [T,128] rows, preserving the
    inputs and the intermediate BF16 normalization rounding before RoPE.
    """
    return _kernel("index_key_norm_rope", values)(
        values, weight, positions, cos_sin_cache, eps
    )


def global_rope_scatter(values, positions, cos_sin_cache, cache, slots):
    """Rotate BF16 [T,512] global keys and write page-planar FP4 cache rows.

    positions and slots are integer [T]; cos_sin_cache is FP32 [max_position,64].
    cache is uint8 [pages,64,288]. Negative positions use table row zero; negative
    and out-of-range slots skip writes. Valid write slots must be unique, and
    runtime null pages must already map to -1. Returns None, preserves values,
    and retains the intermediate BF16 rounding before global E2M1/E4M3 packing.
    """
    _kernel("global_rope_scatter", values)(
        values, positions, cos_sin_cache, cache, slots
    )


def index_key_norm_rope_scatter(
    values, weight, positions, cos_sin_cache, eps, cache, slots
):
    """Normalize and rotate BF16 [T,128] keys, then store packed FP4 pages.

    weight is BF16 [128], positions and slots are integer [T], cos_sin_cache
    is FP32 [max_position, rotary_dim], and eps is positive. cache is the
    owner's uint8 [pages,64,68] field. Negative/out-of-range slots skip writes;
    valid slots must be unique and runtime null pages must map to -1. Returns
    None, preserves inputs and retains BF16 rounding after norm and RoPE.
    """
    _kernel("index_key_norm_rope_scatter", values)(
        values, weight, positions, cos_sin_cache, eps, cache, slots
    )


def index_query_rope_quant(
    query,
    head_weights,
    positions,
    cos_sin_cache,
    weight_scale,
    output_dtype,
    num_live_rows=None,
):
    """Rotate and pack BF16 [T,H,128] queries and scale BF16 [T,H] weights.

    positions is integer [T], cos_sin_cache is FP32 [max_position,64], and
    weight_scale is applied in FP32 then rounded to BF16. output_dtype selects
    BF16 or FP32 head weights for the scorer. Returns ((uint8 [T,H,64] FP4
    values, int32 [T,H] E8M0 scale words), weights [T,H]). Inputs are preserved;
    RoPE retains its BF16 rounding before quantization. Negative positions use
    table row zero. If supplied, num_live_rows is a device int64 count of the
    leading rows to pack. Remaining rows receive neutral codes, scales and weights.
    """
    return _kernel("index_query_rope_quant", query)(
        query,
        head_weights,
        positions,
        cos_sin_cache,
        weight_scale,
        output_dtype,
        num_live_rows,
    )


def index_query_rope_weights(
    query, head_weights, positions, cos_sin_cache, weight_scale
):
    """Rotate BF16 [T,H,128] queries in place and scale BF16 [T,H] weights.

    positions is integer [T] and cos_sin_cache is FP32 [max_position,64].
    weight_scale is multiplied in FP32 then rounded to BF16. Returns
    (query, scaled_weights), with fresh contiguous BF16 [T,H] weights and
    query rotated in place. Head weights are preserved; negative positions
    use table row zero.
    """
    return _kernel("index_query_rope_weights", query)(
        query, head_weights, positions, cos_sin_cache, weight_scale
    )


def cache_pack(
    rows: torch.Tensor, cache_format: str, out: torch.Tensor | None
) -> torch.Tensor:
    """Quantize BF16/FP32 ``rows[N, D]`` into packed uint8 rows.

    ``cache_format`` is 'swa', 'global', or 'index' (see module layouts).
    ``out`` is a contiguous uint8 [N, row_bytes] destination, or explicitly
    None to allocate. Returns that destination. Finite inputs in the encoding's
    scale range are required; this is activation, not checkpoint quantization.
    """
    return _kernel("cache_pack", rows)(rows, cache_format, out)


def cache_unpack(
    packed: torch.Tensor, cache_format: str, out: torch.Tensor | None
) -> torch.Tensor:
    """Decode uint8 ``packed[N, row_bytes]`` of ``cache_format``.

    ``out`` is contiguous BF16/FP32 [N, D], or None to allocate BF16. Returns
    the destination, with dequantized values rounded to its dtype. Packed input
    may be strided; scale bytes retain their format-specific interpretation.
    """
    return _kernel("cache_unpack", packed)(packed, cache_format, out)


def cache_scatter(
    rows: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    cache_format: str,
) -> None:
    """Quantize BF16/FP32 ``rows[N, D]`` into a strided paged ``cache`` field.

    ``slots[N]`` are int32/int64 physical row slots. Negative/out-of-capacity
    slots skip writes; valid slots must be unique. ``cache_format`` selects
    the module layout. Mutates cache only, returns None. Input rows and slots
    may be strided. No page-table mapping or model preprocessing is performed.
    """
    return _kernel("cache_scatter", rows)(rows, cache, slots, cache_format)


def cache_gather(
    cache: torch.Tensor,
    slots: torch.Tensor,
    cache_format: str,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Read/dequantize selected slots from a strided paged uint8 ``cache``.

    ``slots`` is an arbitrary-shaped int32/int64 tensor of physical row slots;
    invalid slots return zero without reading cache. ``cache_format`` selects
    the module layout. ``out`` is contiguous BF16/FP32 [*slots.shape, D], or
    None to allocate BF16. An E4M3 (``torch.float8_e4m3fn``) ``out`` receives
    the values rounded to nearest even and saturated at +-448 (unit scale),
    the FP8 prefill workspace's rows. Returns that destination, never the
    full history.
    """
    return _kernel("cache_gather", cache)(cache, slots, cache_format, out)


def swa_rope_scatter(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    cache_format: str,
    out: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    prefill_counts: torch.Tensor | None = None,
    *,
    out_rows: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Rotate normalized BF16 SWA rows and quantize directly into planar pages.

    values is [T,512], positions and physical slots are integer [T], and the
    FP32 RoPE table is [max_position,64]. cache is the LCM uint8 [pages,64,R]
    field with contiguous page bytes, where R is the row width ``cache_format``
    declares. Invalid/null slots skip writes. If out is supplied, write all
    quantized/dequantized BF16 [T,512] rows there, including rows outside
    persistent retention. Optional out_rows maps each source row exactly once
    to a unique workspace row as (source_indices, destination_indices).
    Read old prefixes before this operation.
    If norm_weight is supplied, normalize and round to BF16 before RoPE.
    For a padded prefill graph, prefill_counts holds [prefill_rows, live_rows]
    on device. The decode suffix writes only to cache and padding writes nothing.
    """
    _kernel("swa_rope_scatter", values)(
        values,
        positions,
        cos_sin_cache,
        cache,
        slots,
        cache_format,
        out,
        norm_weight,
        norm_eps,
        prefill_counts=prefill_counts,
        **({"out_rows": out_rows} if out_rows is not None else {}),
    )
    return out


def snapshot_swa_prefix(cache, descriptor, cache_format):
    """Gather the live SWA prefix into the caller's BF16 workspace.

    Args:
        cache: Paged uint8 field [pages, 64, row_bytes] with contiguous page bytes.
        descriptor: Six contiguous int64 words on the cache device. They hold
            pointers to the int64 slots and BF16 [capacity, 512] destination,
            the row count and capacity, then the prefill and live row counts.
        cache_format: "swa" (528 bytes per row) or "swa_v4" (584 bytes per row).

    Writes to the descriptor's destination before the in-graph cache insert
    and returns None.
    """
    _kernel("snapshot_swa_prefix", cache)(cache, descriptor, cache_format)


def has_compressor_kernel(content: torch.Tensor) -> bool:
    """Whether this device has a registered kernel for FP32 compressor inputs."""
    if content.device.type == "cpu":
        return False
    try:
        _kernel("compressor_pool", content)
    except NoKernelFoundError:
        return False
    return True


def compressor_pool(
    content: torch.Tensor,
    scores: torch.Tensor,
    previous: torch.Tensor,
    tail: torch.Tensor,
    tail_slots: torch.Tensor,
    active: torch.Tensor,
    out: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
) -> torch.Tensor:
    """Pool completed compressor pairs into FP32 [T,512] without cache writes.

    content/scores are FP32 current projections; previous[T] names each pair's
    predecessor input row, or -1 to read tail[tail_slots[T]]. tail is the LCM
    FP32 [pages,2,2,512] field. active[T] masks incomplete/padded pairs to zero.
    All arguments share a device; out is contiguous FP32 [T,512], or None to
    allocate. With norm_weight[512], preserve the BF16 pooled boundary and
    return BF16 RMS-normalized rows using norm_eps; None returns raw FP32.
    The caller validates dependencies
    and publishes tail writes only after all pooled reads are enqueued.
    """
    return _kernel("compressor_pool", content)(
        content, scores, previous, tail, tail_slots, active, out, norm_weight, norm_eps
    )


def compressor_tail_scatter(
    content: torch.Tensor,
    scores: torch.Tensor,
    tail: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Store FP32 projected compressor inputs without compacting live rows.

    ``content`` and ``scores`` are FP32 [T, 512]; ``tail`` is a strided FP32
    [pages, 2, 2, 512] field (page, token, content/score, channel). ``slots[T]``
    are int32/int64 field-relative token slots. Negative/out-of-capacity slots
    skip writes; valid slots must be unique. Page zero is not special to this
    op: the caller maps null pages to -1. All input strides are honored.
    Mutates tail and returns None. Read prior pairs BEFORE this write, since
    scheduler-reused pages may still hold inputs needed by the current chunk.
    """
    return _kernel("compressor_tail_scatter", content)(content, scores, tail, slots)


def index_q_quantize(
    q: torch.Tensor, cache_format: str, out: torch.Tensor | None
) -> torch.Tensor:
    """Quantize/dequantize BF16 index ``q[T, H, 128]`` as ``cache_format`` does.

    ``cache_format`` is 'index' (FP4 with E8M0-32 scales) or 'index_v4' (E4M3
    with one FP32 scale), matching the keys the queries will be scored against.
    ``out`` is a contiguous BF16 destination shaped like q, or None to allocate.
    Returns the dequantized destination, matching the reference's inplace
    simulation. No RoPE, RMSNorm or Hadamard is applied. Main attention queries
    must NOT pass through this helper.
    """
    return _kernel("index_q_quantize", q)(q, cache_format, out)


def new_attention_schedule() -> object | None:
    """Create an uninitialized FlashMLA schedule when the optional API is available.

    The caller retains it through capture/replay; no request state or global
    tensor cache is allocated here. Portable selected attention accepts None.
    """
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import (
        is_flash_mla_v41_available,
    )

    if not is_flash_mla_v41_available():
        return None
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import new_flashmla_schedule

    return new_flashmla_schedule()


def prepare_fused_decode_weights(
    q_weight: torch.Tensor,
    q_scales: torch.Tensor,
    output_weight: torch.Tensor,
    output_scales: torch.Tensor,
    num_heads: int,
    num_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare separate projection weights for fused V4.1 decode attention.

    Q scales are canonical uint8 UE8M0 [N,K/32]; output scales are the
    packed scales from ``prepare_grouped_fp8_projection``. Returns permuted
    Q codes/canonical scales and grouped output codes/packed scales, without
    changing the original tensors. None means this device has no fused kernel.
    """
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import (
        is_flash_mla_fused_decode_available,
    )

    if not is_flash_mla_fused_decode_available():
        return None
    try:
        kernel = _kernel("prepare_fused_decode_weights", q_weight)
    except NoKernelFoundError:
        return None
    return kernel(
        q_weight, q_scales, output_weight, output_scales, num_heads, num_groups
    )


def has_canonical_fused_prefill(device: torch.device, heads: int, groups: int) -> bool:
    """Whether the fused prefill kernel consumes the model's unpermuted weights."""
    if device.type != "npu" or heads not in (64, 128) or heads != 8 * groups:
        return False
    try:
        select_kernel(
            "attention",
            "dsv41_selected_attention_fp8",
            dense_format_signature(("x",), (torch.bfloat16,)),
            features=None,
            platform=None,
            traits=None,
            solution=None,
            override=None,
        )
    except NoKernelFoundError:
        return False
    return True


def allocate_fp8_output(
    device: torch.device, groups: int, rows: int, *, zeroed: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate E4M3 codes [rows, groups, 4096] and packed UE8M0 scales.

    Return (codes, scales) on device. Each group holds eight 512-wide heads.
    On Ascend, scales have shape [rows, groups, 64] and dtype int16, with
    capacity rounded up to 16 rows. On NVIDIA and AMD, scales have shape
    [rows, groups, 32] and dtype int32, with capacity rounded up to four rows.
    Both layouts have row stride one.
    Padding is always zero. Set zeroed=True for sparse writes. With zeroed=False
    the caller fills every logical row before projection.
    """
    ascend = device.type == "npu"
    alignment = 16 if ascend else 4
    dtype = torch.int16 if ascend else torch.int32
    aligned = (rows + alignment - 1) // alignment * alignment
    allocate = torch.zeros if zeroed else torch.empty
    # Zero codes as bytes on Ascend, whose FP8 fill is unsupported.
    codes = allocate(
        (rows, groups, 4096),
        dtype=torch.uint8 if ascend else torch.float8_e4m3fn,
        device=device,
    ).view(torch.float8_e4m3fn)
    storage = allocate(
        (groups, 128 // dtype.itemsize, aligned), dtype=dtype, device=device
    )
    if not zeroed and rows < aligned:
        storage[..., rows:].zero_()
    return codes, storage.permute(2, 0, 1)[:rows]


def scatter_attention_output_fp8(
    out: tuple[torch.Tensor, torch.Tensor],
    rows: slice | torch.Tensor,
    result: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy compact codes/scales into out at a slice, row indices or a Boolean mask.

    Each selected row occurs once. The result matches the selected rows in
    shape, order, device and dtypes. Return out with those rows updated.
    """
    # Float8 index_put is unavailable on some targets; bytes preserve the codes.
    out[0].view(torch.uint8)[rows] = result[0].view(torch.uint8)
    out[1][rows] = result[1]
    return out


def selected_attention_fp8(
    q: torch.Tensor,
    swa_cache: torch.Tensor | None,
    swa_slots: torch.Tensor | None,
    swa_lens: torch.Tensor | None,
    global_cache: torch.Tensor | None,
    global_slots: torch.Tensor | None,
    global_lens: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    positions: torch.Tensor | PreparedRoPEPositions,
    cos_sin_cache: torch.Tensor,
    num_groups: int,
    prefill_kv: torch.Tensor | None,
    prefill_indices: torch.Tensor | None,
    *,
    positions_nonnegative: bool,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q RoPE, selected attention and inverse RoPE with FP8 output.

    Args:
        q: Unrotated BF16 [T, H, 512] query from the prepared Q weight.
        swa_cache: Paged SWA cache, or None when ``prefill_kv`` is given.
        swa_slots: Paged SWA slots [T, capacity], or None with workspace.
        swa_lens: Paged SWA selection lengths [T], or None with workspace.
        global_cache: Optional paged global cache, or None.
        global_slots: Optional paged global slots [T, capacity], or None.
        global_lens: Optional paged global lengths [T], or None.
        attn_sink: Optional FP32 [H] attention sink logits.
        softmax_scale: Attention softmax scale factor.
        positions: Integer [T] token positions into ``cos_sin_cache``.
        cos_sin_cache: FP32 [max_positions, 64] RoPE cosine/sine table.
        num_groups: Output head group count (8 heads per group).
        prefill_kv: Optional BF16 [rows, 1, 512] workspace replacing cache.
        prefill_indices: Integer [T, capacity] rows into ``prefill_kv``.
        positions_nonnegative: True when ``positions`` is already contiguous
            int32 with nonnegative entries; otherwise clamped to zero first.
        out: Optional writable ``(codes, scales)`` buffer from
            ``allocate_fp8_output`` to populate instead of allocating.

    Returns:
        Tuple of E4M3 codes ``[T, groups, H / groups * 512]`` and packed
        UE8M0 int32 scales for ``grouped_fp8_projection`` (or ``out``).
    """
    result = _kernel("selected_attention_fp8", q)(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        positions,
        cos_sin_cache,
        num_groups,
        prefill_kv,
        prefill_indices,
        positions_nonnegative=positions_nonnegative,
    )
    if out is not None:
        return scatter_attention_output_fp8(out, slice(None), result)
    return result


def dense_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    lens: torch.Tensor,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None,
    lse: torch.Tensor | None,
    override: str | None,
    solution: str | None,
) -> torch.Tensor:
    """Run DeepSeek V4.1 selected attention over a dense K/V workspace.

    Args:
        q: BF16 queries shaped ``[tokens, heads, 512]``.
        kv: BF16 selected K/V workspace with rows of width 512, or E4M3 at
            unit scale where a kernel takes it (``supports_e4m3_prefill_workspace``).
        indices: Selected workspace row indices shaped ``[tokens, width]``.
            Negative entries are ignored. Nonnegative entries in each active
            prefix must be smaller than the number of rows in ``kv``.
        lens: Valid selected width for each query token.
        attn_sink: One sink logit per head, or None for a no-sink partial.
        softmax_scale: Scale applied to query-key dot products.
        out: Optional output shaped like ``q``.
        lse: Optional FP32 [tokens, heads] output for natural-log LSE.
            Partial output requires attn_sink=None; the sink is applied at merge.
        override: Exact registered kernel name, or None to select one.
        solution: Registered solution name, or None to select one.

    Returns:
        BF16 attention output shaped like ``q``.
    """
    if q.ndim != 3 or q.shape[0] < 1 or q.shape[-1] != 512:
        raise ValueError(
            f"q must have shape [tokens, heads, 512], got {tuple(q.shape)}"
        )
    if kv.ndim < 2 or kv.shape[-1] != 512:
        raise ValueError(f"kv must contain rows of width 512, got {tuple(kv.shape)}")
    tokens = int(q.shape[0])
    if indices.ndim != 2 or indices.shape[0] != tokens:
        raise ValueError("indices must have one row per query token")
    if lens.ndim != 1 or lens.numel() != tokens:
        raise ValueError("lens must have one entry per query token")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("indices must have dtype int32 or int64")
    if lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("lens must have dtype int32 or int64")
    if attn_sink is not None and attn_sink.numel() < q.shape[1]:
        raise ValueError("attn_sink must provide one value per query head")
    if any(
        tensor is not None and tensor.device != q.device
        for tensor in (kv, indices, lens, attn_sink, lse)
    ):
        raise ValueError("all selected-attention tensors must share a device")
    if out is not None and (
        out.shape != q.shape or out.dtype != q.dtype or out.device != q.device
    ):
        raise ValueError("out must match q shape, dtype, and device")

    if lse is not None:
        if attn_sink is not None:
            raise ValueError("partial attention LSE requires no sink")
        if (
            lse.shape != q.shape[:2]
            or lse.dtype != torch.float32
            or not lse.is_contiguous()
        ):
            raise ValueError("lse must be contiguous FP32 [tokens, heads]")

    signature = dense_format_signature(("q", "kv"), (q.dtype, kv.dtype))
    traits = {
        "num_q_heads": int(q.shape[1]),
        "head_dim": int(q.shape[-1]),
        "selected_width": int(indices.shape[-1]),
        "cache_layout": "dense_workspace",
        "metadata_dtypes": frozenset({indices.dtype, lens.dtype}),
        "sinks": attn_sink is not None,
    }
    if lse is not None:
        traits["return_lse"] = True
    kernel = select_kernel(
        "attention",
        "dsv41_dense_prefill",
        signature,
        traits=traits,
        solution=solution,
        override=override,
    )
    shape_params = {
        "tokens": int(q.shape[0]),
        "num_heads": int(q.shape[1]),
        "head_dim": int(q.shape[2]),
        "selected_width": int(indices.shape[-1]),
        "kv_rows": int(kv.numel() // q.shape[-1]),
    }
    ShapeCapture.get().record(
        "attention",
        "dsv41_dense_prefill",
        kernel.name,
        q.dtype,
        shape_params,
    )
    with kernel_scope(
        "attention",
        "dsv41_dense_prefill",
        q.dtype,
        kernel_name=kernel.name,
        **shape_params,
    ):
        return kernel(
            q=q,
            kv=kv,
            indices=indices,
            lens=lens,
            attn_sink=attn_sink,
            softmax_scale=softmax_scale,
            out=out,
            **({"lse": lse} if lse is not None else {}),
        )


def supports_e4m3_prefill_workspace(num_q_heads: int) -> bool:
    """Whether this platform runs prefill attention over an E4M3 workspace.

    Args:
        num_q_heads: Query heads of one prefill call, after any padding.

    Returns:
        True when plain prefill, under any kernel overrides in force, takes BF16
        q with ``num_q_heads`` heads over an E4M3 workspace at unit scale. The
        ``dsv41_selected_attention`` kernel the facade selects declares the
        solution its prefill passes to ``dsv41_dense_prefill``
        (``dense_prefill_solution``), and the dense prefill kernel selected
        within it must take that signature and head count. A kernel without
        the declaration keeps the BF16 workspace.
    """
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import (
        is_flash_mla_v41_available,
    )

    registry = KernelRegistry.get()
    signature = dense_format_signature(
        ("q", "kv"), (torch.bfloat16, torch.float8_e4m3fn)
    )
    traits = {"head_dim": 512, "num_q_heads": num_q_heads}
    try:
        # The workspace reaches selected_attention as prefill_kv, directly or
        # through the RoPE facade, whose gfx950 kernel declines E4M3 rows.
        attention = _select_selected_attention(
            torch.bfloat16, is_flash_mla_v41_available()
        )
        attention_spec = registry.get_by_name(attention.name)
        if attention_spec is None:
            return False
        solutions = attention_spec.traits.get("dense_prefill_solution")
        if not solutions:
            return False
        (solution,) = solutions
        # The selection that kernel's prefill makes; an override still wins.
        selected = select_kernel(
            "attention",
            "dsv41_dense_prefill",
            signature,
            traits=traits,
            solution=solution,
        )
    except NoKernelFoundError:
        return False
    # An override returns its kernel without matching the signature or traits.
    spec = registry.get_by_name(selected.name)
    return (
        spec is not None
        and spec.supports_format_signature(signature)
        and spec_matches_traits(spec, traits)
    )


def can_use_h16_decode(q: torch.Tensor, groups: int, selection_width: int) -> bool:
    """Select the low-row CuTe kernel for complete 16-head paged decode."""
    from tokenspeed_kernel.ops.attention.dsv41.cute_dsl import supports_h16_decode

    # Short contexts lose at the third CTA wave. Budget the full SWA and
    # selection tile counts so the decision is independent of live KV lengths.
    max_selection = 512
    tiles_per_row = (128 + max_selection) // 64
    return (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and q.shape[1:] == (16, 512)
        and 0 < q.size(0) * tiles_per_row <= 2 * current_platform().sm_count
        and groups == 2
        and 0 < selection_width <= max_selection
        and selection_width % 64 == 0
        and supports_h16_decode()
    )


def h16_decode(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor,
    swa_lens: torch.Tensor,
    global_cache: torch.Tensor,
    global_slots: torch.Tensor,
    global_lens: torch.Tensor,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    positions: torch.Tensor,
    inverse_rope: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend with 16 post-RoPE heads and produce the canonical FP8 projection input.

    Uses the page-planar SWA and global fields, lengths, physical slots, sink and
    QK scale of selected_attention. Positions index the inverse RoPE table.
    Returns the same code and packed scale layouts as rope_quantize_fp8_grouped
    with two groups of eight heads. All scratch is owned by this invocation.
    """
    _validate_rope(q, positions, inverse_rope)
    rows = q.size(0)
    if (
        not rows
        or q.shape[1:] != (16, 512)
        or q.dtype != torch.bfloat16
        or inverse_rope.size(1) != 64
    ):
        raise ValueError("H16 decode requires BF16 [T,16,512] and a 64-wide RoPE table")
    # The CuTe loader uses a 16-byte vector for Q and SWA and an
    # eight-byte vector for the packed global field.
    if q.data_ptr() % 16 or q.stride(0) % 8 or q.stride(1) % 8:
        raise ValueError("H16 query rows and heads require 16-byte alignment")
    if (
        attn_sink.device != q.device
        or attn_sink.shape != (16,)
        or attn_sink.dtype != torch.float32
        or not attn_sink.is_contiguous()
    ):
        raise ValueError("H16 decode requires FP32 [16] sink logits")
    for cache, slots, lens, width in (
        (swa_cache, swa_slots, swa_lens, 528),
        (global_cache, global_slots, global_lens, 288),
    ):
        if (
            cache is None
            or cache.ndim != 3
            or not cache.size(0)
            or cache.shape[1:] != (64, width)
            or cache.dtype != torch.uint8
            or cache.stride()[1:] != (width, 1)
            or cache.stride(0) < 64 * width
            or cache.data_ptr() % (16 if width == 528 else 8)
            or cache.stride(0) % (16 if width == 528 else 8)
        ):
            raise ValueError(f"Expected page-planar uint8 [pages,64,{width}] KV")
        if (
            slots is None
            or lens is None
            or slots.ndim != 2
            or slots.size(0) != rows
            or not slots.size(1)
            or slots.size(1) % 64
            or slots.stride(1) != 1
            or lens.shape != (rows,)
            or not lens.is_contiguous()
            or any(t.dtype not in (torch.int32, torch.int64) for t in (slots, lens))
            or any(t.device != q.device for t in (cache, slots, lens))
        ):
            raise ValueError(
                "Expected integer [T,64*k] slots and [T] lengths on the query device"
            )
    if swa_slots.size(1) + global_slots.size(1) > 32 * 64:
        raise ValueError("H16 merge requires at most one tile per lane")
    return _kernel("h16_decode", q)(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        positions,
        inverse_rope,
    )


def _select_selected_attention(q_dtype: torch.dtype, native: bool):
    """The selected-attention kernel the facade runs, which the workspace probe
    also asks for."""
    return select_kernel(
        "attention",
        "dsv41_selected_attention",
        dense_format_signature(("x",), (q_dtype,)),
        features=None,
        platform=None,
        traits={"flashmla_eligible": native},
        solution=None,
        override=None,
    )


def selected_attention(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor | None,
    swa_lens: torch.Tensor | None,
    global_cache: torch.Tensor | None,
    global_slots: torch.Tensor | None,
    global_lens: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    softmax_scale: float,
    out: torch.Tensor | None,
    query_chunk_size: int,
    schedule: object | None,
    prefill_kv: torch.Tensor | None,
    prefill_indices: torch.Tensor | None,
    *,
    lse: torch.Tensor | None,
) -> torch.Tensor:
    """Joint SWA/global softmax with one zero-valued sink, returning BF16.

    Args:
        q: Post-RoPE BF16 [T, H, 512]; used unchanged, without an added Q norm.
        swa_cache: This layer's strided uint8 [pages, 64, R] SWA field.
        swa_slots: Int32/int64 [T, W_swa] physical slots, normally W_swa=128.
        swa_lens: Int32/int64 [T] active prefix lengths; negative slots within
            each prefix are also ignored. Caller supplies causal selections.
        global_cache: Owner's uint8 [pages, 64, R] field, or None for SWA-only.
        global_slots: Int32/int64 [T, W_global], normally W_global=512; None
            iff global_cache is None. This is a separate physical address domain.
        global_lens: Int32/int64 [T] active prefix lengths, or None with no global.
        attn_sink: FP32 [H] sink logits, or a pre-padded 64/128-head vector;
            each real head includes its sink exactly once. None requests no sink.
        softmax_scale: QK multiplier; reference uses 512**-0.5.
        out: Contiguous BF16 destination shaped like q, or None to allocate.
        query_chunk_size: Positive query tile bound for gather/dequant scratch.
        schedule: Fresh caller-owned native decode schedule, or None for prefill.
            Eager refresh replaces it; graph capture records its initialization
            and replay rebuilds metadata from the live lengths.
        prefill_kv: Optional BF16 [rows,1,512] forward-owned compact workspace,
            or E4M3 at unit scale (``supports_e4m3_prefill_workspace``).
        prefill_indices: Optional int32 [T,width] indices into prefill_kv.
            With a workspace, paged slots/lengths are None. The backend gathers
            all required old prefix rows before publishing this layer's writes.

        lse: Optional contiguous FP32 [T, H] natural-log LSE destination.
            Requires attn_sink=None for distributed partial attention.

    Returns:
        Output shaped like q; all-invalid selections return zero. SWA/global
        entries are not deduplicated. Inverse RoPE remains the caller's job.

    The optional Blackwell implementation reads packed pages directly for
    decode, and tiles compact BF16 prefill workspaces. The portable implementation
    uses the same selections and bounded gather with FP32 online softmax.
    """
    from tokenspeed_kernel.ops.attention.dsv41.flash_mla import (
        is_flash_mla_v41_available,
    )

    if lse is not None:
        if attn_sink is not None:
            raise ValueError("partial attention LSE requires no sink")
        if (
            lse.shape != q.shape[:2]
            or lse.dtype != torch.float32
            or lse.device != q.device
            or not lse.is_contiguous()
        ):
            raise ValueError(
                "lse must be contiguous FP32 [tokens, heads] on the query device"
            )

    native = (
        schedule is not None or prefill_kv is not None
    ) and is_flash_mla_v41_available()
    kernel = _select_selected_attention(q.dtype, native)
    return kernel(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        out,
        query_chunk_size,
        schedule,
        prefill_kv,
        prefill_indices,
        **({"lse": lse} if lse is not None else {}),
    )


def selected_attention_rope(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor,
    swa_lens: torch.Tensor,
    global_cache: torch.Tensor | None,
    global_slots: torch.Tensor | None,
    global_lens: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    schedule: object | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    query_cos_sin: torch.Tensor | None,
) -> torch.Tensor:
    """Paged decode ``selected_attention`` followed by ``rope_inplace`` on its output.

    Arguments follow ``selected_attention`` (paged inputs, query_chunk_size 256)
    and ``rope_inplace``. A kernel that rotates the output in its epilogue is
    used when one is registered; otherwise the two ops run back to back.

    With ``query_cos_sin`` (an FP32 [positions, 64] table), q's RoPE tail is
    not yet rotated and is rotated with that table before the attention, as
    ``rope_pad_query`` would. A kernel may rotate it in its prologue and leave
    q unchanged; otherwise q's tail is rotated in place. With None, q is
    already rotated.
    """
    try:
        kernel = select_kernel(
            "attention",
            "dsv41_selected_attention_rope",
            dense_format_signature(("x",), (q.dtype,)),
            features=None,
            platform=None,
            traits={},
            solution=None,
            override=None,
        )
    except NoKernelFoundError:
        if query_cos_sin is not None:
            rope_inplace(q, positions, query_cos_sin, None)
        out = selected_attention(
            q,
            swa_cache,
            swa_slots,
            swa_lens,
            global_cache,
            global_slots,
            global_lens,
            attn_sink,
            softmax_scale,
            None,
            256,
            schedule,
            None,
            None,
            lse=None,
        )
        return rope_inplace(out, positions, cos_sin_cache, None)
    return kernel(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        schedule,
        positions,
        cos_sin_cache,
        query_cos_sin,
    )


def selected_attention_rope_mxfp8(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor,
    swa_lens: torch.Tensor,
    global_cache: torch.Tensor | None,
    global_slots: torch.Tensor | None,
    global_lens: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    schedule: object | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    query_cos_sin: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``selected_attention_rope`` with group-32 MXFP8 output.

    Arguments follow ``selected_attention_rope``.

    Returns:
        E4M3 codes ``[T, H, 512]`` and uint8 UE8M0 scales ``[T, H * 16]`` of
        the BF16 output, as ``quantize_fp8(granularity="token_group",
        group_size=32, scale_encoding="ue8m0")`` rounds them, or None when no
        kernel serves the call (nothing has run then).
    """
    try:
        kernel = select_kernel(
            "attention",
            "dsv41_selected_attention_rope_mxfp8",
            dense_format_signature(("x",), (q.dtype,)),
            features=None,
            platform=None,
            traits={},
            solution=None,
            override=None,
        )
    except NoKernelFoundError:
        return None
    return kernel(
        q,
        swa_cache,
        swa_slots,
        swa_lens,
        global_cache,
        global_slots,
        global_lens,
        attn_sink,
        softmax_scale,
        schedule,
        positions,
        cos_sin_cache,
        query_cos_sin,
    )


def selected_prefill_attention_rope(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    global_cache: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    out: torch.Tensor | None,
    query_chunk_size: int,
    prefill_kv: torch.Tensor,
    prefill_indices: torch.Tensor,
    positions: torch.Tensor,
    query_cos_sin: torch.Tensor | None,
    out_cos_sin: torch.Tensor | None,
) -> torch.Tensor:
    """Prefill selected_attention between rope_inplace on q and on out.

    A kernel that rotates q in its prologue and the output in its epilogue is
    used when one serves the shape. Otherwise the fallback runs, back to back,
    rope_inplace on q if query_cos_sin is given, selected_attention, and
    rope_inplace on the output if out_cos_sin is given. With neither table it
    is just selected_attention. The fallback rotates q's tail in place.

    Args:
        q: BF16 [T, H, 512] query. With query_cos_sin its RoPE tail is not yet
            rotated; the fused kernel leaves q unchanged, the fallback rotates
            it in place.
        swa_cache: Paged SWA cache, as in selected_attention.
        global_cache: Optional paged global cache, or None.
        attn_sink: Attention sink logits, at least one per query head.
        softmax_scale: Attention softmax scale factor.
        out: Optional BF16 [T, H, 512] output buffer to fill, or None.
        query_chunk_size: Query rows per attention chunk.
        prefill_kv: BF16 [rows, 1, 512] workspace of the selected rows, or
            E4M3 at unit scale (``supports_e4m3_prefill_workspace``).
        prefill_indices: Int32 [T, selected_width] rows into prefill_kv.
        positions: Integer [T] token positions into the tables; -1 pads.
        query_cos_sin: Optional FP32 [positions, 64] table that rotates q's
            tail before the attention, or None.
        out_cos_sin: Optional FP32 [positions, 64] table with inverse sine
            signs that rotates the output's tail after the attention, or None.

    Returns:
        The BF16 [T, H, 512] output: out when given, otherwise a new tensor.
    """
    try:
        kernel = select_kernel(
            "attention",
            "dsv41_selected_prefill_attention_rope",
            dense_format_signature(("x",), (q.dtype,)),
            features=None,
            platform=None,
            traits={},
            solution=None,
            override=None,
        )
    except NoKernelFoundError:
        kernel = None
    if kernel is not None:
        result = kernel(
            q,
            swa_cache,
            global_cache,
            attn_sink,
            softmax_scale,
            out,
            query_chunk_size,
            prefill_kv,
            prefill_indices,
            positions,
            query_cos_sin,
            out_cos_sin,
        )
        if result is not None:
            return result
    if query_cos_sin is not None:
        rope_inplace(q, positions, query_cos_sin, None)
    result = selected_attention(
        q,
        swa_cache,
        None,
        None,
        global_cache,
        None,
        None,
        attn_sink,
        softmax_scale,
        out,
        query_chunk_size,
        None,
        prefill_kv,
        prefill_indices,
        lse=None,
    )
    if out_cos_sin is not None:
        rope_inplace(result, positions, out_cos_sin, None)
    return result


def index_score(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    index_cache: torch.Tensor,
    physical_slots: torch.Tensor,
    process_group: torch.distributed.ProcessGroup | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Score one caller-bounded tile of selected index-cache rows.

    ``index_q[T, H, 128]`` is post-RoPE BF16, quantized internally to FP4/E8M0.
    ``weights[T, H]`` is BF16/FP32, already multiplied by
    128**-0.5 * total_index_heads**-0.5. ``index_cache`` is the strided uint8
    [pages, 64, 68] field; ``physical_slots[T, rows]`` selects only rows to read.
    ``process_group`` gathers Q/weights across TP heads, or None for unsharded
    heads. Every rank must use the same query/slot schedule. Each shard's head
    sum rounds to weights' dtype; shard sums accumulate in rank-order FP32,
    then round once to weights' dtype. This keeps the reference's dot/product/
    shard-sum boundaries, not NCCL's unspecified final reduction order.
    ``out`` is contiguous [T, rows] with weights' dtype, or None to allocate.

    Returns sum_h(weights_h * relu(BF16 dot(q_h, k))), with reference rounding
    at dot, multiply and head-sum boundaries. Invalid slots score -inf. For a
    history scan use index_topk instead of materializing query*history scores.
    """
    return _kernel("index_score", index_q)(
        index_q,
        weights,
        index_cache,
        physical_slots,
        process_group,
        out,
    )


def paged_decode_index_workspace_bytes(
    device: str, rows: int, columns: int, candidate_blocks: int, index_row_bytes: int
) -> int:
    """Return extra peak workspace to budget for Ascend's batched paged scorer.

    Rows are decode/verify queries and columns are the padded history width.
    Pass zero candidate blocks if the model has no sparse Reindex layers.
    Other devices and cache formats retain their existing workspace estimates.
    """
    if torch.device(device).type != "npu" or index_row_bytes != 68:
        return 0
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_ascend_950:
        return 0

    # The dense scorer and selector run sequentially with the sparse scorer.
    # The BF16 logits tile and the extra space for masking and selection.
    dense = 3 * rows * columns * 2
    if not candidate_blocks:
        return dense
    # Native sparse MQA aligns to eight blocks. Alongside the packed K
    # snapshot, allow 32 bytes/key for logical IDs, masks, logits and maps.
    keys = ((candidate_blocks + 7) // 8 * 8) * 8
    return max(dense, rows * keys * (index_row_bytes + 32))


def prefill_indexer_batching_supported(index_row_bytes: int) -> bool:
    """Return whether packed MXFP4 histories use the native batched scorer.

    Args:
        index_row_bytes: Packed index-cache row size; 68 denotes MXFP4.

    Returns:
        True for the installed Blackwell or Ascend 950 batched scorer.
    """
    from tokenspeed_kernel._optional import has_optional_package
    from tokenspeed_kernel.platform import current_platform

    if index_row_bytes != 68:
        return False
    if not torch.cuda.is_available():
        return (
            hasattr(torch, "npu")
            and torch.npu.is_available()
            and current_platform().is_ascend_950
            and has_optional_package("deep_gemm")
        )

    from tokenspeed_kernel.ops.attention.dsv41.deep_gemm import (
        is_native_indexer_available,
    )
    from tokenspeed_kernel.thirdparty.deep_select import is_deep_select_available

    return is_native_indexer_available() and is_deep_select_available()


def tiled_index_logits_supported(index_row_bytes: int) -> bool:
    """Return whether MXFP4 Full rows score in tiled_index_logit_bytes tiles.

    Args:
        index_row_bytes: Packed index-cache row size; 68 denotes MXFP4.

    Returns:
        True on CDNA4 (gfx950), whose AMD Gluon indexer bounds each FP32
        logits tile by TOKENSPEED_PREFILL_INDEX_LOGITS_MB.
    """
    from tokenspeed_kernel.platform import current_platform

    return index_row_bytes == 68 and current_platform().is_cdna4


def index_query_split_min_rows() -> int:
    """Return the fewest prefill query rows worth splitting Full scoring.

    Indexer query parallelism scores each rank's share of a prefill's query
    rows and gathers the picks; below this many rows the split is not taken.

    Returns:
        256 on CDNA4 (gfx950): on MI355X TP4 at a 131k-token prefix, 2048 new
        rows prefill 4.8 ms (8%) faster split. 4096 elsewhere.
    """
    return 256 if platform.current_platform().is_cdna4 else 4096


def index_topk(
    index_q: torch.Tensor | IndexQueryInput | PreparedIndexQuery,
    weights: torch.Tensor,
    index_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_lens: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    topk: int,
    candidate_topk: int,
    candidate_block_size: int,
    query_chunk_size: int,
    score_chunk_size: int,
    process_group: torch.distributed.ProcessGroup | None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    solution: str | None,
    index_metadata: object | None = None,
    slots: SelectionSlots | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bounded Full/Reindex scoring, Top-K rows, and optional source candidates.

    Args:
        index_q: Post-RoPE BF16 [T,H,128], IndexQueryInput for deferred RoPE
            and packing, or PreparedIndexQuery for previously packed MXFP4 rows.
        weights: BF16/FP32 [T,H], already scaled except for IndexQueryInput.
        index_cache: Owner's strided uint8 [pages, 64, 68] index field.
        page_table: Int32/int64 [T, logical_pages], a request table per query.
            Entries address this index field, not the main-KV field. Invalid
            pages are ignored; tables may be expanded/noncontiguous views.
        visible_lens: Int32/int64 [T] causal row counts: floor((position+1)/ratio).
        candidate_blocks: None for Full; otherwise int32/int64 [T, <=2048]
            request-local block IDs, padded with -1. Reindex selects only from
            these blocks, reapplying visible_lens to their rows. Blackwell
            native sparse scoring reads those blocks directly from the cache.
        topk: Row selection capacity in [1, 512]; V4.1 uses 512.
        candidate_topk: Source block capacity in [0, 2048], 2048 for candidate-source Full,
            0 for ordinary Full and Reindex. Not derived from selected Top512.
        candidate_block_size: Must be 8; each block score is its visible row max.
        query_chunk_size: Positive bound on simultaneously processed queries.
        score_chunk_size: Positive multiple of 8, bounding scored rows per tile.
        process_group: TP group or None; see index_score's numerical contract.
            One packed Q/weights all-gather per query tile, no score-tile
            collectives. All head contributions are combined before selection.
        out: Four contiguous int32 destinations ([T, topk], [T],
            [T, candidate_topk], [T]), or None to allocate them.
        solution: Optional registered implementation restriction. Pass None for
            automatic kernel selection.
        index_metadata: Object from new_index_metadata for these exact table,
            length and optional request-ID tensors, shared only within one
            invocation, or None (default). Native
            kernels reuse Full schedules and matching immutable sparse candidate
            geometry across layers. Grouped paged Full reuses KV for consecutive
            rows of one request. Table, lengths, request IDs and candidate contents must
            not change while sharing this object; graph replay refreshes the
            captured producers. A new invocation needs a fresh object.
        slots: SelectionSlots covering the T query rows, or None (default)
            for no slots. Its out then receives global_slots of the selected
            row IDs. The Blackwell native selection resolves them in its
            finishing kernel and AMD Gluon on CDNA4 writes them into out
            after selecting; other kernels run global_slots after selecting.

    Returns:
        (logical_row_ids, row_lengths, candidate_block_ids, candidate_lengths).
        IDs are position-sorted, packed into valid prefixes, then padded -1.
        Blocks include the latest visible block with valid cache rows even if
        its score is low. Missing or out-of-range pages never become candidates.
        Empty history has zero lengths. Equal-score boundary ties may select
        any equivalent subset; no cross-chunk/TP bitwise tie guarantee.

    The portable Full implementation uses16 fixed partitions bounded by device-visible
    lengths, not table capacity; Reindex scores at most 2048*8 candidate rows.
    Graph replay recomputes those loop bounds without host synchronization.
    Each partition keeps exact row/block TopK, merged once across partitions.
    Scratch is O(query_chunk_size * 16 * (rounded_topk + rounded_candidate_topk))
    plus gathered Q/weights, independent of configured or visible history.
    FP32 scores and int64 IDs use12 bytes per partial entry; capacities round
    to powers of two and at least the score tile width (at most256 lanes).
    With replicated32 heads and compatible Blackwell pages, optional DeepGEMM
    scores packed FP4 inputs with FP32 accumulation and BF16 logits, and
    DeepSelect selects rows and FP32 block maxima; on Hopper, DeepGEMM scores
    FP8 ``index_v4`` rows into FP32 logits and the in-tree CuTe DSL DeepSelect
    kernel selects. This native accumulation
    differs from the portable reference's intermediate BF16 rounding.
    Blackwell paged scoring (decode and verify) uses query_chunk_size and
    optional request IDs; invalid pages before each row's end are set to -inf
    in DeepGEMM's own rows, which TopK borrows with exclusive ends (a cleaned
    copy only when their stride misses DeepSelect's alignment). Blackwell
    dense scoring (prefill, history_rows) packs the keys once per call.
    The runtime bounds each BF16 logits tile by index_logit_rows. Full
    layers can share ranges and schedules for identical query tiles.
    DeepSelect borrows the MQA view with invalid pages masked in place.
    Candidate block reduction only writes valid blocks and the final aligned
    prefetch segment. For paged and candidate-source scoring, native logits
    and their cleaned copy can coexist. Hopper retains its 32MiB paged /
    128MiB broadcast budgets. Packed history is gathered once per call and Q
    is packed once; no payload survives the call. For unsharded
    68-byte MXFP4 caches, AMD Gluon Full caps each FP32 logits query tile
    instead of limiting history width, reusing one tile buffer per call: at
    tiled_index_logit_bytes (TOKENSPEED_PREFILL_INDEX_LOGITS_MB, 512MiB when
    unset) on CDNA4, and at 32MiB over 256-query chunks on gfx1250. Reindex
    scores only the candidate rows.
    Blackwell Reindex uses DeepGEMM's native sparse MQA scorer when the index
    page stride is a multiple of 512 bytes. It reads the owner's cache directly,
    with BF16 head weights, weighted head reduction and logits. DeepSelect
    consumes those BF16 scores directly. Tiles follow query_chunk_size, with
    at most 16384 BF16 logits per query; no candidate K payload is copied.
    This applies equally to broadcast and paged query tables, including short
    final tiles. Other page strides keep full scoring
    followed by candidate masking. The candidate selection semantics are the
    same; BF16 scores need not produce the FP32 path's exact Top-K at ties.
    The Blackwell native selection finishes each tile in one kernel: the row
    and candidate-block picks, their output tiles and the optional slots.
    Native sparse Reindex skips the candidate mask; that kernel takes a pool
    that fits topk whole, as the mask's equal scores did.
    """
    if index_metadata is not None:
        from tokenspeed_kernel.ops.attention.dsv41._metadata import IndexMetadata

        if not isinstance(index_metadata, IndexMetadata):
            raise TypeError("index_metadata must come from new_index_metadata")
        index_metadata.validate(page_table, visible_lens)

    packed = isinstance(index_q, PreparedIndexQuery)
    if packed:
        query_values = index_q.data
    else:
        query_values = (
            index_q.values if isinstance(index_q, IndexQueryInput) else index_q
        )
    query_dtype = torch.bfloat16 if packed else query_values.dtype
    if slots is not None:
        _validate_selection_slots(slots, query_values.shape[0], topk, page_table)
    kernel = select_kernel(
        "attention",
        "dsv41_index_topk",
        dense_format_signature(("x",), (query_dtype,)),
        features=None,
        platform=None,
        traits=_index_topk_traits(
            query_values.shape[1], query_values.is_cuda, index_cache, process_group
        ),
        solution=solution,
        override=None,
    )
    spec = KernelRegistry.get().get_by_name(kernel.name)
    heads = query_values.shape[1]
    if packed and not _accepts_heads(kernel, "prepared_index_query_heads", heads):
        raise ValueError("Selected scorer cannot consume prepared index queries")
    if isinstance(index_q, IndexQueryInput) and not _accepts_heads(
        kernel, "index_query_input_heads", heads
    ):
        # Kernels that take only post-RoPE Q, or not at this head count, get it
        # applied here, so every supplied preprocessing input is still honored.
        # Preserve projected Q for other query windows.
        index_q, weights = index_query_rope_weights(
            query_values.clone(),
            weights,
            index_q.positions,
            index_q.cos_sin_cache,
            index_q.weight_scale,
        )
    args = (
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
        index_metadata,
    )
    if spec is not None and True in spec.traits.get("supports_selection_slots", ()):
        return kernel(*args, slots)
    result = kernel(*args)
    if slots is not None:
        # Kernels that take no slots select first; resolve the rows they wrote.
        slots.out.copy_(
            global_slots(
                result[0],
                slots.positions,
                slots.requests,
                slots.table,
                slots.ratio,
                slots.pages,
            )
        )
    return result


def _validate_selection_slots(slots, tokens, topk, page_table):
    if not isinstance(slots, SelectionSlots):
        raise TypeError("slots must be a SelectionSlots")
    out = slots.out
    if (
        out.shape != (tokens, topk)
        or out.dtype != torch.int32
        or not out.is_contiguous()
        or out.device != page_table.device
    ):
        raise ValueError(
            "slots.out must be contiguous int32 [tokens, topk] on the table device"
        )
    for name, tensor in (("positions", slots.positions), ("requests", slots.requests)):
        if (
            tensor.shape != (tokens,)
            or tensor.dtype not in (torch.int32, torch.int64)
            or tensor.device != page_table.device
        ):
            raise ValueError(f"slots.{name} must be integer [tokens] on the device")
    if (
        slots.table.ndim != 2
        or slots.table.dtype not in (torch.int32, torch.int64)
        or slots.table.device != page_table.device
        or slots.ratio < 1
        or slots.pages < 0
    ):
        raise ValueError(
            "slots needs an integer [requests, pages] table, ratio >= 1, pages >= 0"
        )


def _accepts_heads(kernel, key, heads):
    """Whether the selected scorer's head-valued ``key`` trait lists ``heads``.

    The traits are read after selection (an override skips trait checks), and
    the local head count keys them because a scorer's fused query pack reads
    fixed-width head planes whatever the global head count.
    """
    spec = KernelRegistry.get().get_by_name(kernel.name)
    return spec is not None and heads in spec.traits.get(key, ())


def _index_topk_traits(query_heads, query_is_cuda, index_cache, process_group):
    """index_topk's selection traits for its query heads, cache and head group."""
    from tokenspeed_kernel.ops.attention.dsv41.deep_gemm import (
        is_hopper_indexer_available,
    )

    # Each target scores the index rows its own cache format stores: FP4 with
    # DeepSelect on Blackwell, FP8 with the CuTe DSL DeepSelect kernel on Hopper.
    row_bytes = index_cache.shape[2] if index_cache.ndim == 3 else 0
    shaped = (
        query_is_cuda
        and process_group is None
        and query_heads == 32
        and index_cache.ndim == 3
        and index_cache.shape[1] == 64
        and index_cache.stride(1) == row_bytes
        and index_cache.stride(2) == 1
        and index_cache.stride(0) < 2**31
        and index_cache.stride(0) % 16 == 0
        and index_cache.data_ptr() % 16 == 0
    )
    native = shaped and (
        prefill_indexer_batching_supported(row_bytes)
        or (row_bytes == 132 and is_hopper_indexer_available())
    )
    index_k_format = {
        68: "mxfp4",
        132: "fp8_scaled",
    }.get(row_bytes, "unknown")
    index_shards = 1
    index_heads = query_heads
    if process_group is not None:
        index_shards = torch.distributed.get_world_size(process_group)
        index_heads *= index_shards
    return {
        "index_heads": index_heads,
        "index_k_format": index_k_format,
        "index_shards": index_shards,
        "native_indexer": native,
    }


def prefill_topk_writes_slots(query, cache, process_group):
    """Whether the selected scorer writes global slots along with dense prefill picks."""
    if query is None or query.device.type == "cpu":
        return False
    selected = select_kernel(
        "attention",
        "dsv41_index_topk",
        dense_format_signature(("x",), (torch.bfloat16,)),
        features=None,
        platform=None,
        solution=None,
        override=None,
        traits=_index_topk_traits(query.size(1), query.is_cuda, cache, process_group),
    )
    spec = KernelRegistry.get().get_by_name(selected.name)
    return spec is not None and True in spec.traits.get(
        "writes_dense_prefill_slots", ()
    )


def prepare_index_topk(
    index_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_lens: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    topk: int,
    candidate_topk: int,
    query_heads: int,
    query_dtype: torch.dtype,
    query_chunk_size: int,
    index_metadata: object,
) -> bool:
    """Build ahead the scoring geometry a later index_topk call reuses.

    Prepares, into index_metadata, the per-tile geometry the scorer index_topk
    would select builds from page_table, visible_lens and candidate_blocks
    alone (for DeepGEMM: paged Full scoring's sanitized tables and schedules,
    or native sparse scoring's normalized candidates and schedule), so it can
    run earlier, e.g. on another stream, off the scoring call's critical path.
    The later call then finds it under the same keys instead of building it;
    consumers on other streams wait for it. The kernels and inputs are the
    same, so selections are unchanged.

    Args:
        index_cache, page_table, visible_lens, candidate_blocks, topk,
        candidate_topk, query_chunk_size: As the later index_topk call
            receives them; the table, length and candidate tensors must be
            those very tensors (or views with the same storage, shape and
            strides), unchanged until it runs.
        query_heads, query_dtype: Head count and dtype of that call's index
            query values, which has no head process group (replicated heads);
            with ``index_cache`` they select the same scorer.
        index_metadata: That call's object from new_index_metadata.

    Returns:
        True when the selected scorer has a prepare step and it ran; that step
        may still decline inputs it does not cover and build nothing. False
        when the scorer has no prepare step. Either way the call then builds
        whatever it does not find.
    """
    from tokenspeed_kernel.ops.attention.dsv41._metadata import IndexMetadata

    if not isinstance(index_metadata, IndexMetadata):
        raise TypeError("index_metadata must come from new_index_metadata")
    index_metadata.validate(page_table, visible_lens)
    signature = dense_format_signature(("x",), (query_dtype,))
    traits = _index_topk_traits(query_heads, index_cache.is_cuda, index_cache, None)
    try:
        scorer = select_kernel(
            "attention",
            "dsv41_index_topk",
            signature,
            features=None,
            platform=None,
            traits=traits,
            solution=None,
            override=None,
        )
        prepare = select_kernel(
            "attention",
            "dsv41_index_topk_prepare",
            signature,
            features=None,
            platform=None,
            traits=traits,
            solution=KernelRegistry.get().get_by_name(scorer.name).solution,
            override=None,
        )
    except NoKernelFoundError:
        return False
    prepare(
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        query_heads,
        query_chunk_size,
        index_metadata,
    )
    return True


def _validate_rope(values, positions, cos_sin_cache):
    if values.ndim not in (2, 3) or values.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            "V4.1 RoPE values must be BF16/FP16 [tokens,dim] or [tokens,heads,dim]"
        )
    if not values.is_cuda or values.stride(-1) != 1:
        raise ValueError("V4.1 RoPE requires CUDA values with contiguous head channels")
    if positions.shape != values.shape[:1] or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("RoPE positions must be int32/int64 [tokens]")
    if (
        cos_sin_cache.ndim != 2
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.shape[0] <= 0
        or cos_sin_cache.shape[1] <= 0
        or cos_sin_cache.shape[1] % 2
        or cos_sin_cache.shape[1] > values.shape[-1]
        or cos_sin_cache.stride(-1) != 1
    ):
        raise ValueError(
            "RoPE table must be FP32 [positions,even rotary_dim] within the head width"
        )
    if positions.device != values.device or cos_sin_cache.device != values.device:
        raise ValueError("RoPE tensors must share a device")


def _validate_writable_rope(values):
    if any(
        size > 1 and stride == 0
        for size, stride in zip(values.shape[:-1], values.stride()[:-1])
    ):
        raise ValueError(
            "In-place V4.1 RoPE requires non-overlapping writable rows/heads"
        )


def rope_inplace(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    solution: str | None,
) -> torch.Tensor:
    """Rotate the interleaved tail in-place, preserving non-RoPE channels.

    Args:
        values: BF16/FP16 [tokens,dim] or [tokens,heads,dim]. Writable views must
            not overlap; noncontiguous outer strides are supported. Expanded
            zero-stride rows/heads with more than one element are rejected.
        positions: Int32/int64 token positions; negative padding positions use row0.
        cos_sin_cache: FP32 [max_positions,rotary_dim], cosine then sine halves.
            Caller supplies forward or inverse sine signs. Positive out-of-range
            positions assert on device before invalid table reads.
        solution: Optional registered implementation restriction.

    Returns:
        The same values tensor. NoPE channels remain unchanged; FP32 products
        are separately rounded before the final low-precision store.
    """
    _validate_rope(values, positions, cos_sin_cache)
    _validate_writable_rope(values)
    kernel = select_kernel(
        "attention",
        "dsv41_rope_inplace",
        dense_format_signature(("values",), (values.dtype,)),
        traits={},
        solution=solution,
    )
    return kernel(values, positions, cos_sin_cache)


def rope_weights_inplace(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    weight_scale: float,
    solution: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate owned index queries and scale owned projection weights.

    Grids up to 4096 token-head pairs combine both operations in one launch.
    Larger grids retain ordinary RoPE and separately scale weights in place.

    Args:
        values: Writable BF16/FP16 [tokens,heads,dim], dense in head channels.
        positions: Int32/int64 [tokens]; negative padding positions use row0.
        cos_sin_cache: FP32 [max_positions,rotary_dim], cosine then sine halves.
        weights: Writable [tokens,heads] in values' dtype and device. Rows and
            heads may be strided, but must not overlap each other or values.
        weight_scale: FP32 scalar applied after the projection has rounded to
            weights' dtype. The product rounds once back to that dtype.
        solution: Optional registered implementation restriction.

    Returns:
        The same values and weights tensors, updated in place. Call only on
        fresh projection outputs: neither input may have other live consumers.
    """
    _validate_rope(values, positions, cos_sin_cache)
    _validate_writable_rope(values)
    if (
        values.ndim != 3
        or weights.shape != values.shape[:2]
        or weights.dtype != values.dtype
        or weights.device != values.device
    ):
        raise ValueError(
            "Indexer weights must match query tokens, heads, dtype and device"
        )
    # For two dimensions, nonoverlap follows when either axis spans the other.
    n, h = weights.shape
    w0, w1 = weights.stride()
    if (
        (n > 1 and w0 == 0)
        or (h > 1 and w1 == 0)
        or (n > 1 and h > 1 and w0 < h * w1 and w1 < n * w0)
    ):
        raise ValueError("Indexer weights require non-overlapping writable rows/heads")
    kernel = select_kernel(
        "attention",
        "dsv41_rope_weights_inplace",
        dense_format_signature(("values",), (values.dtype,)),
        traits={},
        solution=solution,
    )
    kernel(values, positions, cos_sin_cache, weights, weight_scale)
    return values, weights


def rope_pad_query(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    solution: str | None,
) -> torch.Tensor:
    """Rotate compact queries while fully writing the FlashMLA 64/128-head input.

    Args:
        values: BF16/FP16 [tokens,real_heads,512], 1..128 heads, strided rows/heads.
        positions: Int32/int64 [tokens], with negative padding positions mapped to0.
        cos_sin_cache: FP32 cosine/sine table for the interleaved head tail.
        solution: Optional registered implementation restriction.

    Returns:
        Fresh contiguous [tokens,64 or128,512] queries. Every padded head is zero;
        input storage is unchanged. This is forward/graph-owned scratch, never
        persistent KV or a request-indexed state buffer.
    """
    _validate_rope(values, positions, cos_sin_cache)
    if values.ndim != 3 or values.shape[-1] != 512 or not 1 <= values.shape[1] <= 128:
        raise ValueError("Padded V4.1 queries require [tokens,1..128 heads,512]")
    kernel = select_kernel(
        "attention",
        "dsv41_rope_pad_query",
        dense_format_signature(("values",), (values.dtype,)),
        traits={},
        solution=solution,
    )
    return kernel(values, positions, cos_sin_cache)


def rope_pad_query_swa_scatter(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    swa: torch.Tensor,
    swa_positions: torch.Tensor,
    swa_cos_sin_cache: torch.Tensor,
    swa_cache: torch.Tensor,
    slots: torch.Tensor,
    cache_format: str,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    heads_out: int | None,
    solution: str | None,
) -> torch.Tensor:
    """:func:`rope_pad_query` and :func:`swa_rope_scatter` (without ``out``)
    of the same decode tokens in one launch, each bit for bit.

    Args:
        values, positions, cos_sin_cache: As :func:`rope_pad_query`.
        swa, swa_positions, swa_cos_sin_cache, swa_cache, slots, cache_format,
        norm_weight, norm_eps: As :func:`swa_rope_scatter`'s ``values``,
            ``positions``, ``cos_sin_cache``, ``cache``, ``slots``,
            ``cache_format``, ``norm_weight`` and ``norm_eps``; a SWA row a
            query token.
        heads_out: None for :func:`rope_pad_query`'s 64 or 128 heads, or the
            heads of the output (at least the query's; past them, zeros).
        solution: Optional registered implementation restriction.

    Returns:
        :func:`rope_pad_query`'s padded queries.
    """
    _validate_rope(values, positions, cos_sin_cache)
    if values.ndim != 3 or values.shape[-1] != 512 or not 1 <= values.shape[1] <= 128:
        raise ValueError("Padded V4.1 queries require [tokens,1..128 heads,512]")
    kernel = select_kernel(
        "attention",
        "dsv41_rope_pad_query_swa_scatter",
        dense_format_signature(("values",), (values.dtype,)),
        traits={},
        solution=solution,
    )
    return kernel(
        values,
        positions,
        cos_sin_cache,
        swa,
        swa_positions,
        swa_cos_sin_cache,
        swa_cache,
        slots,
        cache_format,
        norm_weight,
        norm_eps,
        heads_out,
    )


def has_rmsnorm_quantize_fp8_group32_swa_scatter(values: torch.Tensor) -> bool:
    """Whether this device has a registered kernel for rmsnorm_quantize_fp8_group32_swa_scatter."""
    if values.device.type == "cpu":
        return False
    try:
        select_kernel(
            "attention",
            "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
            dense_format_signature(("values",), (values.dtype,)),
            traits={},
        )
    except NoKernelFoundError:
        return False
    return True


def rmsnorm_quantize_fp8_group32_swa_scatter(
    values: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale_layout: str,
    return_normalized: bool,
    swa: torch.Tensor,
    swa_positions: torch.Tensor,
    swa_cos_sin_cache: torch.Tensor,
    swa_cache: torch.Tensor,
    slots: torch.Tensor,
    cache_format: str,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    solution: str | None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """``rmsnorm_quantize_fp8_group32`` of the decode tokens' q latent and
    :func:`swa_rope_scatter` (without ``out``) of their SWA rows in one launch,
    each bit for bit its op's portable Triton kernel.

    Args:
        values, weight, eps, scale_layout, return_normalized: As
            ``rmsnorm_quantize_fp8_group32``'s ``x``, ``weight``, ``eps``,
            ``scale_layout`` and ``return_normalized``.
        swa, swa_positions, swa_cos_sin_cache, swa_cache, slots, cache_format,
        norm_weight, norm_eps: As :func:`swa_rope_scatter`'s ``values``,
            ``positions``, ``cos_sin_cache``, ``cache``, ``slots``,
            ``cache_format``, ``norm_weight`` and ``norm_eps``; each SWA row
            corresponds to a row of ``values``.
        solution: Optional registered implementation restriction.

    Returns:
        A tuple (normalized, codes, scales) returned by
        rmsnorm_quantize_fp8_group32, where normalized is the BF16 normalized
        rows or None, codes the E4M3 codes and scales the group-32 scales.
    """
    kernel = select_kernel(
        "attention",
        "dsv41_rmsnorm_quantize_fp8_group32_swa_scatter",
        dense_format_signature(("values",), (values.dtype,)),
        traits={},
        solution=solution,
    )
    return kernel(
        values,
        weight,
        eps,
        scale_layout,
        return_normalized,
        swa,
        swa_positions,
        swa_cos_sin_cache,
        swa_cache,
        slots,
        cache_format,
        norm_weight,
        norm_eps,
    )


def rope_quantize_fp8_grouped(
    values: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate each head's interleaved RoPE tail and FP8-quantize grouped heads.

    Args:
        values: BF16 [T,H,512], unit channel stride, arbitrary token/head
            strides; H divisible by groups.
        positions: Int32/int64 [T]; negative positions use table row 0.
        cos_sin_cache: FP32 [max_positions,64], cosine then sine halves, applied
            with rope_inplace's formula (pass the inverse table to undo RoPE).
        groups: Number of output head groups, each D = H/groups*512 wide.

    Returns:
        codes: FP8 E4M3 [T,groups,D], a view of contiguous [groups,T,D].
        scales: Int32 [T,groups,D/128], MN-major and TMA-aligned (strides
            (1, D/128*aligned_T, aligned_T), aligned_T = ceil(T/4)*4). Each
            element packs four UE8M0 exponents of 32-channel groups, byte j
            for group 4w+j, matching DeepGEMM's SM100 scale layout. The rotated
            values are rounded to BF16 before quantizing.
    """
    return _kernel("rope_quantize_fp8_grouped", values)(
        values, positions, cos_sin_cache, groups
    )


def dspark_rows(
    values: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    window: torch.Tensor | None,
    slots: torch.Tensor | None,
    out: torch.Tensor | None,
) -> torch.Tensor | None:
    """Produce DSpark context-window rows from projected BF16 [T,512] values.

    One launch performs the reference chain for every row: optionally the
    kv_norm RMSNorm in the eager cast order (``norm_weight`` [512] with
    ``norm_eps``; pass both or neither), optionally the interleaved-tail
    RoPE at ``positions`` from the FP32 ``cos_sin_cache`` [max_position,
    rotary_dim] (pass both or neither), then the all-channel 1x32 E4M3/E8M0
    quantize-dequantize round trip to BF16. Rows land in the BF16 paged
    ``window`` [pages,rows,512] at ``slots`` [T] (negative or out-of-field
    slots write nothing; pass both or neither) and/or in ``out`` [T,512].
    ``values`` may be a unit-column-stride slice. Returns ``out``.
    """
    _kernel("dspark_rows", values)(
        values, norm_weight, norm_eps, positions, cos_sin_cache, window, slots, out
    )
    return out


def dspark_rows_multi(
    values: torch.Tensor,
    norm_weights: Sequence[torch.Tensor] | None,
    norm_eps: float | None,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    windows: Sequence[torch.Tensor],
    slots: torch.Tensor,
) -> None:
    """Produce all DSpark stages' window rows in a fused multi-stage launch.

    Reads each token's slot, position, and RoPE cosine/sine pair once and
    applies the exact ``dspark_rows`` chain (optional ``kv_norm``, optional
    interleaved-tail RoPE, 1x32 E4M3/E8M0 round trip, and masked scatter)
    across up to four stages per launch, chunking larger stage counts.

    Args:
        values: BF16 ``[T, stages * 512]`` projected rows with unit column
            stride; stage ``s`` occupies columns ``[s * 512, (s + 1) * 512)``.
        norm_weights: Optional sequence of ``stages`` contiguous ``[512]``
            RMSNorm weights sharing dtype and device; pass with ``norm_eps``
            or pass ``None`` for both.
        norm_eps: Optional RMSNorm epsilon, supplied iff ``norm_weights`` is.
        positions: Optional integer ``[T]`` positions, supplied iff
            ``cos_sin_cache`` is.
        cos_sin_cache: Optional FP32 ``[max_positions, even rotary_dim]`` RoPE
            table shared by all stages.
        windows: Non-empty sequence of ``stages`` BF16 ``[pages, rows, 512]``
            window fields sharing shape, ``stride(0)``, ``stride(1)``, and
            unit channel stride.
        slots: Integer ``[T]`` physical SWA slots (negative or out-of-field
            slots skip writes).

    Returns:
        None; updates each window in ``windows`` in place.
    """
    _kernel("dspark_rows_multi", values)(
        values, norm_weights, norm_eps, positions, cos_sin_cache, windows, slots
    )


def dspark_workspace_history(
    window: torch.Tensor,
    page: torch.Tensor,
    row: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Copy DSpark history rows into the prefix of a preallocated workspace.

    Writes ``out[:, :history_width, :]`` in place without touching trailing
    current-block columns so callers can overlap the history gather on an
    auxiliary stream with stage projections on the main stream.

    Args:
        window: BF16 ``[pages, page_rows, 512]`` history field with unit column
            stride. Page and row strides may include other fields or padding.
        page: Integer ``[batch, history_width]`` valid history page addresses.
        row: Integer history row addresses shaped like ``page``.
        out: Caller-owned BF16 ``[batch, >= history_width, 512]`` workspace
            with contiguous rows written in place.

    Returns:
        ``out``, with its history prefix populated.
    """
    return _kernel("dspark_workspace_history", window)(window, page, row, out)


def dspark_workspace_current(
    values: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    out: torch.Tensor,
    history: int,
    block_size: int,
) -> torch.Tensor:
    """Encode current DSpark block rows into the suffix of ``out``.

    Writes ``out[:, history : history + block_size, :]`` in place, leaving the
    leading history columns untouched.

    Args:
        values: BF16 ``[batch * block_size, 512]`` current rows with unit
            column stride.
        norm_weight: Optional BF16 RMSNorm weight applied before RoPE.
        norm_eps: RMSNorm epsilon, present exactly with ``norm_weight``.
        positions: Integer current-row positions, given exactly with a RoPE
            table; negative positions use position zero.
        cos_sin_cache: Optional FP32 interleaved-tail RoPE table.
        out: Caller-owned BF16 ``[batch, >= history + block_size, 512]``
            workspace with contiguous rows written in place.
        history: Non-negative leading history column count in ``out``.
        block_size: Positive number of current rows per request.

    Returns:
        ``out``, with its current-block suffix populated.
    """
    return _kernel("dspark_workspace_current", values)(
        values,
        norm_weight,
        norm_eps,
        positions,
        cos_sin_cache,
        out,
        history,
        block_size,
    )


def dspark_workspace(
    values: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float | None,
    positions: torch.Tensor | None,
    cos_sin_cache: torch.Tensor | None,
    window: torch.Tensor,
    page: torch.Tensor,
    row: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Gather history and encode current rows directly into an attention workspace.

    Args:
        values: BF16 ``[batch * block_size, 512]`` current rows, with unit
            column stride. Optional RoPE and the same all-channel FP8 round
            trip as ``dspark_rows`` are applied before writing these rows.
        norm_weight: Optional BF16 RMSNorm weight applied before RoPE.
        norm_eps: RMSNorm epsilon, present exactly with norm_weight.
        positions: Integer current-row positions, given exactly with a RoPE
            table; negative positions use position zero.
        cos_sin_cache: Optional FP32 interleaved-tail RoPE table.
        window: BF16 ``[pages, page_rows, 512]`` history field with unit column
            stride. Page and row strides may include other fields or padding.
        page: Integer ``[batch, history_width]`` valid history page addresses.
        row: Integer history row addresses shaped like ``page``. Dummy page
            addresses are copied verbatim; attention's selection masks them.
        block_size: Positive number of current rows per request.

    Returns:
        Fresh contiguous BF16 ``[batch, history_width + block_size, 512]``.
        Each tile owns one complete output row; no temporary gather or current
        row buffers are retained or shared with another invocation.
    """
    return _kernel("dspark_workspace", values)(
        values,
        norm_weight,
        norm_eps,
        positions,
        cos_sin_cache,
        window,
        page,
        row,
        block_size,
    )


def dspark_anchors(
    output_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    positions: torch.Tensor,
    num_extends: int,
    width: int,
    next_tokens: torch.Tensor,
    start_pos: torch.Tensor,
    *,
    num_prefill_outputs: int,
    decode_query_indptr: torch.Tensor | None,
) -> None:
    """Fill each verify row's bonus token and each decode request's anchor.

    ``output_tokens`` [num_prefill_outputs + num_decodes * width] holds
    completing-prefill tokens then each decode request's verify rows.
    ``num_prefill_outputs`` is the active prefix of ``num_extends``; the
    remaining extend rows have no tokens and their destinations are untouched;
    ``accept_lengths`` [bs] counts accepted tokens (clamped to 1..width) and
    ``positions`` [num_decodes * width] are the decode rows' positions.
    With ``decode_query_indptr`` [num_decodes + 1], positions instead contains
    packed query rows and each interval must have 1..width rows. Its final
    offset equals the logical row count, which may be below positions.numel()
    when graph padding follows it. Output token storage still uses width.
    Every column of ``next_tokens`` [bs, spec] (int32) receives its row's
    bonus token, and ``start_pos`` [num_decodes] (int64) the position of the
    last accepted verify row. Only output-bearing request rows are written.
    """
    bs = accept_lengths.shape[0]
    num_decodes = bs - num_extends
    if not 0 <= num_prefill_outputs <= num_extends <= bs or width < 1:
        raise ValueError("DSpark anchors need 0 <= num_extends <= bs and width >= 1")
    if (
        output_tokens.shape != (num_prefill_outputs + num_decodes * width,)
        or positions.ndim != 1
        or (decode_query_indptr is None and positions.shape != (num_decodes * width,))
        or next_tokens.shape[:1] != (bs,)
        or next_tokens.ndim != 2
        or next_tokens.dtype != torch.int32
        or next_tokens.stride(1) != 1
        or start_pos.shape != (num_decodes,)
        or start_pos.dtype != torch.int64
    ):
        raise ValueError("DSpark anchor tensors do not match the verify layout")
    if decode_query_indptr is not None and (
        decode_query_indptr.shape != (num_decodes + 1,)
        or decode_query_indptr.dtype not in (torch.int32, torch.int64)
        or not decode_query_indptr.is_contiguous()
        or decode_query_indptr.device != positions.device
    ):
        raise ValueError("DSpark packed query boundaries do not match decode requests")
    for tensor in (output_tokens, accept_lengths, positions, start_pos):
        if tensor.dtype not in (torch.int32, torch.int64) or not tensor.is_contiguous():
            raise ValueError("DSpark anchor inputs must be contiguous integers")
    if positions.device.type == "cpu":
        rows = torch.arange(num_decodes)
        if decode_query_indptr is None:
            offsets = rows * width
            query_lengths = torch.full_like(rows, width)
        else:
            offsets = decode_query_indptr[:-1].to(torch.int64)
            query_lengths = decode_query_indptr.diff().to(torch.int64)
            if (
                decode_query_indptr[0] != 0
                or decode_query_indptr[-1] > positions.numel()
                or (query_lengths < 1).any()
                or (query_lengths > width).any()
            ):
                raise ValueError("DSpark query intervals must be nonempty prefixes")
        accepted = torch.minimum(
            accept_lengths[num_extends:].to(torch.int64).clamp_min(1), query_lengths
        )
        verify = num_prefill_outputs + rows * width + accepted - 1
        next_tokens[:num_prefill_outputs].copy_(
            output_tokens[:num_prefill_outputs, None]
        )
        next_tokens[num_extends:].copy_(output_tokens[verify, None])
        start_pos.copy_(positions[offsets + accepted - 1])
        return
    _kernel("dspark_anchors", positions)(
        output_tokens,
        accept_lengths,
        positions,
        num_extends,
        num_prefill_outputs,
        width,
        next_tokens,
        start_pos,
        decode_query_indptr,
    )


def dspark_block(
    bonus: torch.Tensor,
    start_pos: torch.Tensor,
    history_slots: torch.Tensor,
    noise_token: int,
    rows_per_page: int,
    hc_mult: int,
    block_size: int,
    *,
    rope_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Expand per-request anchors into one draft block's inputs and addressing.

    Args:
        bonus: Integer ``[n]`` per-request bonus token IDs.
        start_pos: Integer ``[n]`` per-request anchor positions.
        history_slots: Integer ``[n, window]`` context-window slots
            (negative means absent).
        noise_token: Fill token ID written to non-anchor block positions.
        rows_per_page: Number of rows per SWA page.
        hc_mult: Hyper-Connection stream count.
        block_size: Proposal block length per request.
        rope_positions: Optional contiguous int32 ``[n * block_size]``
            destination receiving ``max(position, 0)`` for reuse by fused
            attention across stages.

    Returns:
        Tuple ``(ids, positions, pre_mix, request_indices, page, row,
        indices)``: int32 ids ``[n*block]`` (bonus then ``noise_token``),
        int64 positions ``[n*block]`` (``start_pos+1..``), fp32 one-hot
        ``pre_mix`` ``[n*block, hc_mult]``, int64 ``request_indices``
        ``[n*block]``, int64 ``page``/``row`` ``[n, window]`` resolving
        clamped slots with ``rows_per_page`` rows, and int32 workspace
        ``indices`` ``[n*block, window+block]`` selecting each request's
        history rows (-1 where absent) and its own block rows.
    """
    if (
        history_slots.ndim != 2
        or bonus.shape != history_slots.shape[:1]
        or start_pos.shape != history_slots.shape[:1]
    ):
        raise ValueError("DSpark block inputs must be [n], [n] and [n, window]")
    if block_size < 1 or hc_mult < 1 or rows_per_page < 1:
        raise ValueError("DSpark block geometry must be positive")
    for tensor in (bonus, start_pos, history_slots):
        if tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError("DSpark block inputs must be int32/int64")
    if history_slots.stride(1) != 1:
        raise ValueError("DSpark history slots need a unit column stride")
    n, window = history_slots.shape
    if rope_positions is not None and (
        rope_positions.shape != (n * block_size,)
        or rope_positions.device != bonus.device
        or rope_positions.dtype != torch.int32
        or not rope_positions.is_contiguous()
    ):
        raise ValueError(
            "RoPE positions must be contiguous int32 with one entry per query"
        )
    if bonus.device.type == "cpu":
        device = bonus.device
        ids = torch.full((n, block_size), noise_token, dtype=torch.int32, device=device)
        ids[:, 0] = bonus
        positions = start_pos.to(torch.int64)[:, None] + 1 + torch.arange(block_size)
        flat_positions = positions.reshape(-1)
        if rope_positions is not None:
            rope_positions.copy_(flat_positions.clamp_min(0).to(torch.int32))
        pre_mix = torch.zeros((n * block_size, hc_mult), dtype=torch.float32)
        pre_mix[:, 0] = 1
        request_indices = torch.arange(n).repeat_interleave(block_size)
        slots = history_slots.clamp_min(0).long()
        width = window + block_size
        indices = torch.arange(n * width, dtype=torch.int32).view(n, width)
        indices[:, :window].masked_fill_(history_slots < 0, -1)
        indices = indices[:, None, :].expand(-1, block_size, -1).reshape(-1, width)
        return (
            ids.reshape(-1),
            flat_positions,
            pre_mix,
            request_indices,
            slots // rows_per_page,
            slots % rows_per_page,
            indices,
        )
    return _kernel("dspark_block", history_slots)(
        bonus,
        start_pos,
        history_slots,
        noise_token,
        rows_per_page,
        hc_mult,
        block_size,
        rope_positions=rope_positions,
    )


def decode_rows(
    seq_lens,
    request_pool_indices,
    positions,
    requests,
    lengths,
    pool_rows,
    actual_bs,
    num_extends,
    width,
    *,
    query_start_loc: torch.Tensor | None,
    cache_addresses: DecodeAddressOutputs | None = None,
):
    """Refresh request-major decode/verify metadata in place; return None.

    Contiguous integer inputs seq_lens/request_pool_indices have >= actual_bs
    entries. Outputs positions/requests are [bs * width], lengths/pool_rows
    are [bs]. Optional cache_addresses also receives SWA and compressor slots.
    Requests are batch-table rows, never request-pool indices.
    width is a positive token count; live lengths clamp to at least width.
    When query_start_loc is supplied, its [bs + 1] CSR boundaries pack only
    selected prefixes; width still denotes the reserved input window included
    in seq_lens. Returned lengths end at the selected prefix, not the reserved
    end. Live intervals must contain 1..width rows; padded intervals are empty.
    Token capacity may include trailing graph padding. Mixed input is unsupported.
    All outputs are overwritten. Padding and leading num_extends requests
    have token coordinates -1; padding also has length 0 and pool row -1.
    """
    bs = lengths.numel()
    if not isinstance(width, int) or isinstance(width, bool) or width < 1:
        raise ValueError("decode width must be a positive integer")
    if not 0 <= num_extends <= actual_bs <= bs:
        raise ValueError("invalid live/decode batch sizes")
    if (
        positions.ndim != 1
        or (query_start_loc is None and positions.shape != (bs * width,))
        or requests.shape != positions.shape
        or lengths.shape != (bs,)
        or pool_rows.shape != (bs,)
        or seq_lens.ndim != 1
        or request_pool_indices.ndim != 1
        or min(seq_lens.numel(), request_pool_indices.numel()) < actual_bs
    ):
        raise ValueError(
            "decode metadata requires request-sized and packed token vectors"
        )
    if query_start_loc is not None:
        if num_extends:
            raise ValueError("packed decode queries do not support leading extends")
        if (
            query_start_loc.shape != (bs + 1,)
            or query_start_loc.dtype not in (torch.int32, torch.int64)
            or not query_start_loc.is_contiguous()
            or query_start_loc.device != positions.device
        ):
            raise ValueError(
                "packed decode requires integer query boundaries on device"
            )
    tensors = (seq_lens, request_pool_indices, positions, requests, lengths, pool_rows)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("decode row vectors must be contiguous")
    if any(tensor.device != positions.device for tensor in tensors):
        raise ValueError("decode row vectors must share a device")
    if cache_addresses is not None:
        n = positions.numel()
        plan = cache_addresses
        vectors = (plan.swa_write, plan.swa_lens, plan.rope_positions, *plan.compressor)
        if (
            len(plan.compressor) != 6
            or plan.swa_read.shape != (n, 128)
            or any(t.shape != (n,) for t in vectors)
            or any(
                t.device != positions.device or not t.is_contiguous()
                for t in (*vectors, plan.swa_read)
            )
            or any(
                t.ndim != 2 or t.device != positions.device
                for t in (plan.swa_table, plan.tail_table)
            )
            or plan.rope_positions.dtype != torch.int32
            or plan.compressor[0].dtype != torch.bool
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (
                    plan.swa_write,
                    plan.swa_lens,
                    plan.swa_read,
                    plan.swa_table,
                    plan.tail_table,
                    *plan.compressor[1:],
                )
            )
        ):
            raise ValueError("invalid decode address tables or output buffers")
    ascend = positions.device.type == "npu" and current_platform().is_ascend_950
    # The verify-layout producer bounds the counts before publishing the CSR.
    # Inspecting its device values during capture would synchronize the stream.
    if (
        query_start_loc is not None
        and not positions.is_cuda
        and not (ascend and torch.npu.is_current_stream_capturing())
    ):
        counts = query_start_loc.diff().to(torch.int64)
        if (
            query_start_loc[0] != 0
            or query_start_loc[-1] > positions.numel()
            or (counts[:actual_bs] < 1).any()
            or (counts[:actual_bs] > width).any()
            or (counts[actual_bs:] != 0).any()
        ):
            raise ValueError("packed query intervals must be live prefixes or padding")
    if not positions.is_cuda and not ascend:
        lengths.zero_()
        lengths[:actual_bs].copy_(seq_lens[:actual_bs].clamp_min(width))
        if query_start_loc is None:
            positions.view(bs, width).copy_(
                lengths.to(torch.int64)[:, None]
                - width
                + torch.arange(width, device=positions.device)
            )
            requests.view(bs, width).copy_(
                torch.arange(bs, device=positions.device)[:, None]
            )
            for tensor in (positions, requests):
                tensor[: num_extends * width].fill_(-1)
                tensor[actual_bs * width :].fill_(-1)
        else:
            positions.fill_(-1)
            requests.fill_(-1)
            for row in range(actual_bs):
                begin, end = int(query_start_loc[row]), int(query_start_loc[row + 1])
                positions[begin:end] = (
                    lengths[row]
                    - width
                    + torch.arange(end - begin, device=positions.device)
                )
                requests[begin:end] = row
            lengths[:actual_bs] += counts[:actual_bs].to(lengths.dtype) - width
        pool_rows.fill_(-1)
        pool_rows[:actual_bs].copy_(request_pool_indices[:actual_bs])
    else:
        _kernel("decode_rows", positions)(
            seq_lens,
            request_pool_indices,
            positions,
            requests,
            lengths,
            pool_rows,
            actual_bs,
            num_extends,
            width,
            query_start_loc,
            cache_addresses=cache_addresses if ascend else None,
        )
    if cache_addresses is not None and not ascend:
        compressor_metadata(
            positions, requests, plan.tail_table, plan.tail_pages, *plan.compressor
        )
        decode_window(
            positions,
            requests,
            plan.swa_write,
            plan.swa_read,
            plan.swa_lens,
            plan.swa_table,
            plan.swa_pages,
            rope_positions=plan.rope_positions,
        )


def decode_window(
    positions,
    requests,
    write_slots,
    read_slots,
    read_lens,
    swa_table,
    swa_pages,
    *,
    rope_positions=None,
):
    """Fill SWA addresses for N logical query coordinates.

    positions/requests are integer [N] in consecutive request-major spans;
    spans may have different lengths. swa_table holds LCM group pages.
    Destinations are write_slots[N], read_slots[N,128] and read_lens[N].
    Padding rows (negative position or request) resolve to -1. Page zero and
    pages beyond swa_pages never address live cache. Whether the window's
    history is resident is the scheduler's retention contract, not checked
    here. Optional contiguous int32 rope_positions receives max(position, 0)
    for reuse by fused attention across layers. Returns None.
    """
    if rope_positions is not None and (
        rope_positions.shape != positions.shape
        or rope_positions.device != positions.device
        or rope_positions.dtype != torch.int32
        or not rope_positions.is_contiguous()
    ):
        raise ValueError(
            "RoPE positions must be contiguous int32 with one entry per query"
        )
    if not positions.is_cuda and not (
        positions.device.type == "npu" and current_platform().is_ascend_950
    ):
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            bounded_group_slots,
        )

        wanted = (positions - 127).clamp_min(0)[:, None] + torch.arange(
            128, device=positions.device
        )
        wanted.masked_fill_(wanted > positions[:, None], -1)
        slots = bounded_group_slots(
            wanted, requests[:, None].expand_as(wanted), swa_table, 64, 1, 1, swa_pages
        )
        read_slots.copy_(slots)
        read_lens.copy_((positions + 1).clamp(0, 128))
        if rope_positions is not None:
            rope_positions.copy_(positions.clamp_min(0))
        write_slots.copy_(
            bounded_group_slots(positions, requests, swa_table, 64, 1, 1, swa_pages)
        )
        return
    _kernel("decode_window", positions)(
        positions,
        requests,
        write_slots,
        read_slots,
        read_lens,
        swa_table,
        swa_pages,
        rope_positions=rope_positions,
    )


def load_global_history(cache, table, out):
    """Dequantize one request's global FP4 history into its BF16 workspace.

    `table` maps logical pages of 64 rows to the source cache. Invalid or null
    pages produce zero rows. `out` is the caller's slice for this request.
    """
    _kernel("load_global_history", cache)(cache, table, out)


def load_global_histories(cache, table, spans, out, *, max_rows):
    """Read a batch of global FP4 histories directly into a BF16 workspace.

    Each int64 span is (table row, first output row, row count). Its logical
    pages start at column zero. The caller partitions out into disjoint spans
    and supplies their largest row count. Missing pages produce zero rows.
    """
    if (
        cache.ndim != 3
        or cache.shape[1:] != (64, 288)
        or cache.dtype != torch.uint8
        or table.ndim != 2
        or table.dtype not in (torch.int32, torch.int64)
        or spans.ndim != 2
        or spans.shape[1] != 3
        or spans.dtype != torch.int64
        or not spans.is_contiguous()
        or out.ndim != 2
        or out.size(1) != 512
        or out.dtype != torch.bfloat16
        or any(t.device != cache.device for t in (table, spans, out))
        or not 0 <= max_rows <= out.size(0)
    ):
        raise ValueError(
            "Invalid global history cache, page table, request spans or output"
        )
    if not out.size(0):
        return
    if not spans.size(0) or not max_rows:
        raise ValueError("Nonempty global history requires request spans")
    compact = (
        cache.stride()[1:] == (288, 1)
        and cache.stride(0) % 32 == 0
        and cache.data_ptr() % 32 == 0
        and table.stride(1) == 1
        and out.is_contiguous()
        and out.data_ptr() % 32 == 0
    )
    kernel = select_kernel(
        "attention",
        "dsv41_load_global_histories",
        dense_format_signature(("x",), (cache.dtype,)),
        features=None,
        platform=None,
        traits={"compact_page": compact},
        solution=None,
        override=None,
    )
    kernel(cache, table, spans, out, max_rows)


def global_write_slots(positions, requests, table, ratio, pages, floor):
    """Return int64 physical write slots, skipping invalid and already cached rows.

    Positions and requests are 1-D raw-token coordinates. Each table page holds
    64 compressed rows of `ratio` tokens. Optional per-request floors give the
    first uncached token. Negative output slots leave the cache unchanged.
    """
    return _kernel("global_write_slots", positions)(
        positions, requests, table, ratio, pages, floor
    )


def global_slots(rows, positions, requests, table, ratio, pages):
    """Map integer selected rows[N,K] into int32 physical slots[N,K].

    Query coordinates [N] determine causality, ratio is raw tokens per global
    row, and pages bounds the LCM field. Invalid/null addresses resolve to -1.
    """
    from tokenspeed_kernel.platform import current_platform

    if not positions.is_cuda and not (
        positions.device.type == "npu" and current_platform().is_ascend_950
    ):
        from tokenspeed_kernel.ops.attention.mla._triton.page_table import (
            bounded_group_slots,
        )

        visible = (positions[:, None] + 1).clamp_min(0) // ratio
        selected = (rows.to(torch.int64) * ratio).masked_fill(
            (rows < 0) | (rows >= visible), -1
        )
        return bounded_group_slots(
            selected, requests[:, None].expand_as(selected), table, 64, ratio, 1, pages
        ).to(torch.int32)
    return _kernel("global_slots", positions)(
        rows, positions, requests, table, ratio, pages
    )


def prefill_workspace_rows(
    requests, spans, first_request, first_row, prefix_rows, window, *, rope_io=None
):
    """Build addresses of one unsharded group of canonical prefill requests.

    requests assigns the packed current rows to their batch request IDs.
    spans[r - first_request] gives request r's first group-local query,
    group-local prefix offset, source prefix offset and prefix count, then
    one history base per compression ratio. first_row is the group's offset
    in the forward. prefix_rows counts retained rows across the group, and
    each retained prefix is shorter than window.

    Optional rope_io pairs the absolute query positions with a contiguous int32
    output in the same row order. Padding positions map to zero.

    Return prefix and current (source, target) maps, SWA-relative indices
    [queries, window] and history bases [ratios, queries].
    """
    if (
        requests.ndim != 1
        or spans.ndim != 2
        or spans.shape[1] < 5
        or not spans.is_contiguous()
        or spans.dtype != torch.int64
        or requests.dtype not in (torch.int32, torch.int64)
        or requests.device != spans.device
        or window <= 0
        or prefix_rows < 0
    ):
        raise ValueError("invalid canonical prefill workspace geometry")
    if rope_io is not None:
        positions, out = rope_io
        if (
            positions.shape != requests.shape
            or out.shape != requests.shape
            or positions.device != requests.device
            or out.device != requests.device
            or positions.dtype not in (torch.int32, torch.int64)
            or out.dtype != torch.int32
            or not out.is_contiguous()
        ):
            raise ValueError("invalid workspace RoPE position buffers")
    if requests.device.type != "cpu":
        return _kernel("prefill_workspace_rows", requests)(
            requests,
            spans,
            first_request,
            first_row,
            prefix_rows,
            window,
            rope_io=rope_io,
        )
    if rope_io is not None:
        out.copy_(positions.clamp_min(0))
    rows = torch.arange(requests.numel(), dtype=torch.int64)
    geometry = spans[requests.long() - first_request]
    query_start, prefix_start, prefix_source, count = geometry[:, :4].unbind(1)
    target = rows + prefix_start + count
    current = torch.stack((first_row + rows, target))
    columns = torch.arange(window)
    local = (rows - query_start + count)[:, None] + columns + 1 - window
    indices = (local + (query_start + prefix_start)[:, None]).masked_fill(local < 0, -1)
    first = rows == query_start
    live = columns < count[first, None]
    source = (prefix_source[first, None] + columns)[live]
    dest = ((query_start + prefix_start)[first, None] + columns)[live]
    return (
        torch.stack((source, dest)),
        current,
        indices.int(),
        geometry[:, 4:].T.contiguous().int(),
    )


def prefill_swa_indices(positions, requests, prefix_begins, window):
    """Return int32 [queries, window] request-local KV rows, oldest first.

    positions and requests are equally sized integer vectors. prefix_begins[r]
    is the absolute position of row zero in request r's contiguous SWA
    workspace. Missing history is left-padded with -1.
    """
    if positions.ndim != 1 or requests.shape != positions.shape:
        raise ValueError("SWA positions and requests must be equally sized vectors")
    if prefix_begins.ndim != 1 or window <= 0:
        raise ValueError("SWA requires per-request beginnings and a positive window")
    if any(
        t.device != positions.device or t.dtype not in (torch.int32, torch.int64)
        for t in (positions, requests, prefix_begins)
    ):
        raise ValueError("SWA metadata must be colocated integer tensors")
    if positions.device.type == "cpu":
        end = positions.to(torch.int64) - prefix_begins[requests.long()]
        cols = torch.arange(1 - window, 1, device=positions.device)
        return (end[:, None] + cols).clamp_min_(-1).to(torch.int32)
    return _kernel("prefill_swa_indices", positions)(
        positions, requests, prefix_begins, window
    )


def prefill_indices(
    swa_indices, logical_rows, global_slots, rows, history_base, *, swa_offset
):
    """Build int32 sparse prefill attention indices into a packed KV workspace.

    Each query's indices are its SWA workspace rows followed by its selected
    compressed-history rows, shifted to where its request's history starts in
    the workspace. A selected row that is negative, or whose physical slot is
    negative, becomes -1.

    Args:
        swa_indices: Integer [Q, W] SWA workspace rows per query, -1 for none.
        logical_rows: Integer [T, K] request-local selected history rows.
        global_slots: Integer [T, K] physical slots of logical_rows; negative
            marks a row absent from the cache.
        rows: The Q query rows of logical_rows and global_slots, as a slice
            with step 1 or an integer [Q] tensor.
        history_base: Integer [Q] first workspace row of each query's history.
        swa_offset: First SWA workspace row, zero for absolute SWA indices.

    Returns:
        Contiguous int32 [Q, W + K] indices.
    """
    return _prefill_indices(
        swa_indices, logical_rows, global_slots, rows, history_base, None, swa_offset
    )


def prefill_indices_with_positions(
    swa_indices,
    logical_rows,
    global_slots,
    rows,
    history_base,
    positions,
    *,
    swa_offset,
):
    """Build the same workspace indices and nonnegative int32 RoPE positions.

    positions indexes the same source rows as logical_rows. Return indices and
    prepared positions in the order specified by rows. Pass swa_offset=0 for
    absolute SWA indices, or the workspace start row for relative indices.
    """
    if (
        positions.shape != logical_rows.shape[:1]
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.device != logical_rows.device
    ):
        raise ValueError(
            "positions must be an integer vector on the history device, one per source row"
        )
    indices, selected_positions = _prefill_indices(
        swa_indices,
        logical_rows,
        global_slots,
        rows,
        history_base,
        positions,
        swa_offset,
    )
    return indices, PreparedRoPEPositions(selected_positions)


def _prefill_indices(
    swa_indices, logical_rows, global_slots, rows, history_base, positions, swa_offset
):
    if not 0 <= swa_offset <= torch.iinfo(torch.int32).max:
        raise ValueError("SWA workspace offset must fit a nonnegative int32")
    if logical_rows.shape != global_slots.shape or logical_rows.ndim != 2:
        raise ValueError("logical_rows and global_slots must share shape [T, K]")
    if swa_indices.ndim != 2 or history_base.shape != swa_indices.shape[:1]:
        raise ValueError("swa_indices must be [Q, W] and history_base [Q]")
    if isinstance(rows, slice):
        if rows.step not in (None, 1) or rows.start is None:
            raise ValueError("rows must be a slice with an explicit start and step 1")
        if len(range(*rows.indices(logical_rows.shape[0]))) != swa_indices.shape[0]:
            raise ValueError("rows must select one logical row per query")
    elif rows.shape != history_base.shape:
        raise ValueError("rows must select one logical row per query")
    # The kernel reads every row's columns contiguously.
    swa_indices, logical_rows, global_slots = (
        x if x.stride(-1) == 1 else x.contiguous()
        for x in (swa_indices, logical_rows, global_slots)
    )
    from tokenspeed_kernel.platform import current_platform

    if not swa_indices.is_cuda and not (
        swa_indices.device.type == "npu" and current_platform().is_ascend_950
    ):
        selected, slots = logical_rows[rows], global_slots[rows]
        history = torch.where(
            (selected >= 0) & (slots >= 0),
            selected.to(torch.int64) + history_base[:, None].to(torch.int64),
            -1,
        )
        swa = swa_indices.to(torch.int64)
        if swa_offset:
            swa = torch.where(swa >= 0, swa + swa_offset, swa)
        indices = torch.cat((swa, history), dim=-1).to(torch.int32)
        if positions is not None:
            return indices, positions[rows].clamp_min(0).to(torch.int32).contiguous()
        return indices
    return _kernel("prefill_indices", logical_rows)(
        swa_indices,
        logical_rows,
        global_slots,
        rows,
        history_base,
        positions=positions,
        swa_offset=swa_offset,
    )


def selection_table(
    positions, requests, table, ratio, *, active_only: bool | None = None
):
    """Gather indexer page rows and visible lengths for logical queries [N].

    Returns int32 table[N,table_width] with null/invalid request entries -1,
    and int32 visible lengths[N]. ratio is raw tokens per global cache row.
    When active_only is True, only page columns covering [0, visible_len) are
    guaranteed to be populated.
    """
    if not positions.is_cuda and not (
        positions.device.type == "npu" and current_platform().is_ascend_950
    ):
        out = torch.full(
            (positions.numel(), table.shape[1]),
            -1,
            dtype=torch.int32,
            device=positions.device,
        )
        if table.numel():
            values = table[requests.clamp(0, table.shape[0] - 1)]
            out.copy_(
                values.masked_fill(
                    (values <= 0)
                    | (requests[:, None] < 0)
                    | (requests[:, None] >= table.shape[0]),
                    -1,
                )
            )
        return out, ((positions + 1).clamp_min(0) // ratio).to(torch.int32)
    return _kernel("selection_table", positions)(
        positions, requests, table, ratio, active_only=active_only
    )


def prefill_addresses(
    counts,
    prefixes,
    floors,
    seq_lens,
    width,
    tail_table,
    swa_table,
    tail_pages,
    swa_pages,
    compressor,
    kept_counts,
):
    """Produce V4.1 prefill token coordinates, SWA slots and per-request write floors.

    Counts cover the whole request-major batch. Prefixes and write floors cover
    its leading extend requests. Trailing verify requests use their live lengths
    minus verify width, clamped at zero. The six compressor destinations are
    filled in place. Optional kept counts select each decoder suffix; its four
    output planes are source row, position, request and SWA slot. Page tables
    may be strided and absent pages resolve to -1.
    """
    return _kernel("prefill_addresses", seq_lens)(
        counts,
        prefixes,
        floors,
        seq_lens,
        width,
        tail_table,
        swa_table,
        tail_pages,
        swa_pages,
        compressor,
        kept_counts,
    )


def compressor_metadata(
    positions,
    requests,
    table,
    pages,
    active,
    pair_positions,
    pair_requests,
    previous,
    read_slots,
    write_slots,
):
    """Fill ratio-2 pair coordinates and LCM tail addresses in O(N).

    positions/requests are integer [N] in request-major order, with consecutive
    positions within each request. Whole request spans may be reordered; arbitrary
    token permutations are unsupported. The metadata producer owns this layout.
    table is the LCM tail page table; pages bounds physical residency.

    Destinations are contiguous [N]: bool active and integer pair_positions,
    pair_requests, previous, read_slots, write_slots. previous indexes the input
    rows, or is -1 for a predecessor outside the current span. Inactive pair
    coordinates and absent addresses use -1. Every destination is overwritten
    in place, including padding, so callers can reuse storage under CUDA graphs.
    Returns None. Inputs and destinations must not alias.
    """
    from tokenspeed_kernel.platform import current_platform

    if not positions.is_cuda and not (
        positions.device.type == "npu" and current_platform().is_ascend_950
    ):
        active.copy_((positions >= 0) & (positions % 2 == 1))
        pair_positions.copy_((positions - 1).masked_fill(~active, -1))
        pair_requests.copy_(requests.masked_fill(~active, -1))
        previous.fill_(-1)
        in_batch = (
            active[1:]
            & (requests[1:] >= 0)
            & (requests[:-1] == requests[1:])
            & (positions[:-1] == pair_positions[1:])
        )
        previous[1:].copy_(
            torch.arange(
                max(positions.numel() - 1, 0), device=positions.device
            ).masked_fill(~in_batch, -1)
        )
        read_slots.copy_(
            bounded_group_slots(pair_positions, pair_requests, table, 2, 1, 1, pages)
        )
        write_slots.copy_(
            bounded_group_slots(positions, requests, table, 2, 1, 1, pages)
        )
        return
    _kernel("compressor_metadata", positions)(
        positions,
        requests,
        table,
        pages,
        active,
        pair_positions,
        pair_requests,
        previous,
        read_slots,
        write_slots,
    )


def local_index_supported(index_q, index_cache, candidates):
    """Whether local FP8 candidate scoring has a native implementation."""
    from tokenspeed_kernel.ops.attention.dsv41.deep_gemm import (
        is_hopper_indexer_available,
    )

    return (
        isinstance(index_q, torch.Tensor)
        and index_q.is_cuda
        and is_hopper_indexer_available()
        and index_cache.shape[-1] == 132
        and index_q.shape[1] % 8 == 0
        and (
            candidates is None
            or (candidates.shape[1] > 0 and candidates.shape[1] % 16 == 0)
        )
    )


def index_candidates(index_q, weights, index_cache, table, visible, candidates, topk):
    """Return local TopK as int32 [N,K,2] (logical ID, FP32 score bits).

    Table entries address local Index K pages; nonowned pages are -1.
    Candidate blocks and causal lengths retain global logical coordinates.
    candidates=None scans all locally owned visible pages for a Full pass.
    Scores are transported as raw bits, never rounded or numerically reduced.
    """
    return _kernel("index_candidates", index_q)(
        index_q, weights, index_cache, table, visible, candidates, topk
    )


def merge_index_candidates(packed, rows, lengths):
    """Select from gathered int32 [N,ranks*K,2] ID/score pairs.

    Writes sorted global logical IDs to rows [N,K], padded -1, and valid
    counts to lengths [N]. All tensors have fixed shapes for graph replay.
    """
    return _kernel("merge_index_candidates", packed)(packed, rows, lengths)


def history_pack(cache, table, visible_rows, *, virtual_block_count, degree, rank):
    """Copy this rank's packed history pages for a byte-wise MAX all-reduce.

    cache is a possibly strided uint8 [local_pages,64,row_bytes] field and
    table an integer [pages] row of virtual pages, possibly strided. Virtual
    page v > 0 lives on rank (v - 1) % degree; ids at or past
    virtual_block_count are invalid. visible_rows is an integer device
    scalar. Returns contiguous uint8 [pages+1,64,row_bytes]: a zero null page,
    then each owned, valid page that starts below visible_rows with all its
    bytes (scales included), and zeros elsewhere. A MAX all-reduce of the
    owners' results restores every visible page exactly, with shapes fixed
    for graph replay.
    """
    return _kernel("history_pack", cache)(
        cache, table, visible_rows, virtual_block_count, degree, rank
    )


# Backend registration (side-effect imports)
# isort: off
import tokenspeed_kernel.ops.attention.dsv41.triton  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41.cute_dsl  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41._triton.rope  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41._triton.kvp  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41._triton.dense_prefill  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41.gluon  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41.cute_dsl  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41.deep_select  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41.deep_gemm  # noqa: E402,F401
import tokenspeed_kernel.ops.attention.dsv41.flash_mla  # noqa: E402,F401

# isort: on


def index_select_all(page_table, visible_lens, pages, candidate_block_size, out):
    """Select every valid causal row without projections, scores or Top-K.

    Args:
        page_table: Integer [T, logical_pages] request tables; null page 0 and
            entries outside [1, pages) are ignored.
        visible_lens: Integer [T] causal row counts, bounded by out[0].shape[1].
        pages: Physical page count, including the reserved null page.
        candidate_block_size: Must be 8, as for index_topk.
        out: Contiguous int32 row IDs, lengths, block IDs, block lengths, with
            shapes [T, K], [T], [T, C], [T]. C=0 disables candidate publication.
            Otherwise C must cover every visible block.

    Returns:
        The four destinations, fully written with sorted IDs and -1 padding.
        The caller must prove that all visible rows/blocks fit these outputs;
        this helper does not score or truncate a candidate selection.
    """
    rows, lengths, blocks, block_lengths = out
    n = page_table.shape[0]
    if (
        page_table.ndim != 2
        or page_table.dtype not in (torch.int32, torch.int64)
        or visible_lens.shape != (n,)
        or visible_lens.dtype not in (torch.int32, torch.int64)
        or visible_lens.device != page_table.device
        or pages < 1
        or candidate_block_size != 8
        or rows.ndim != 2
        or blocks.ndim != 2
        or not 1 <= rows.shape[1] <= 512
        or not 0 <= blocks.shape[1] <= 2048
    ):
        raise ValueError("Invalid all-history selection geometry")
    shapes = ((n, rows.shape[1]), (n,), (n, blocks.shape[1]), (n,))
    for tensor, shape in zip(out, shapes, strict=True):
        if (
            tensor.shape != shape
            or tensor.dtype != torch.int32
            or tensor.device != page_table.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                "All-history outputs must be contiguous int32 destinations"
            )
    if page_table.is_cuda:
        return _kernel("index_select_all", page_table)(
            page_table, visible_lens, pages, candidate_block_size, out
        )
    for destination, counts, stride in ((rows, lengths, 1), (blocks, block_lengths, 8)):
        ids = torch.arange(
            destination.shape[1], dtype=torch.int32, device=page_table.device
        )
        offsets = ids * stride
        valid = offsets[None, :] < visible_lens[:, None]
        if page_table.shape[1]:
            physical = page_table[:, (offsets // 64).clamp_max(page_table.shape[1] - 1)]
            valid &= (
                (offsets[None, :] // 64 < page_table.shape[1])
                & (physical > 0)
                & (physical < pages)
            )
        else:
            valid.fill_(False)
        selected = torch.where(valid, ids[None, :], 2147483647).sort(dim=1).values
        destination.copy_(selected.masked_fill(selected == 2147483647, -1))
        counts.copy_(valid.sum(dim=1))
    return out


def new_index_metadata(
    page_table: torch.Tensor,
    visible_lens: torch.Tensor,
    request_indices: torch.Tensor | None,
    *,
    history_rows: tuple[int, ...] | None,
    immutable_index_k: torch.Tensor | None = None,
    visible_total: int | None = None,
    replicated_kv: bool | None = None,
) -> object:
    """Create invocation-owned reusable index geometry for these exact inputs.

    page_table and visible_lens have the index_topk contract. request_indices
    is contiguous int32 or int64 [queries] on the same device. Request IDs
    must fit int32. Pass None for independent rows. Equal consecutive IDs group queries of one request: their page tables
    must match and their visible lengths must be nondecreasing. Rows with a
    positive visible length must carry nonnegative IDs in that order; the values
    are not scanned here because a device-to-host check would synchronize the
    step. Rows whose visible length is 0 are relabeled with distinct negative
    IDs before the grouped call, whatever ID they carry (decode padding carries
    -1), so a padding row cannot end an active request's run. All supplied
    tensors must remain unchanged for this object's lifetime. Share it only
    between layers of one forward; create a new object for every eager
    invocation and graph capture. Replay recomputes the captured producers.
    immutable_index_k optionally binds a cache whose contents, and all supplied
    candidate-block views, stay unchanged for the rest of this forward. This
    permits same-stream sparse consumers to reuse packed candidate keys.
    Without the binding each call reads the current keys. Every call scores
    its own Q and weights. Cached geometry is retained until this object is
    released.

    history_rows selects the Blackwell Full scorer. A tuple gives the number of
    consecutive query rows that share one request history, in table order, and
    sums to the table's rows: each history is gathered once into a packed key
    buffer and scored densely (prefill). None scores every row through the
    paged page table (decode and verify). request_indices only groups paged
    scoring; dense scoring ignores it.

    replicated_kv optionally declares KV page ownership. Pass True when KV
    pages are replicated on this rank to permit eligible Blackwell GVR BF16
    decode selection. Pass False for sharded KV pages, or omit (None) when
    ownership is unspecified, to keep DeepSelect's consistent cross-rank tie
    breaking.

    visible_total is None or a host bound, valid for every replay of a captured
    graph, on the rows' summed visible lengths, each clamped to the table's
    capacity and rounded up to 64. AMD Gluon on CDNA4 packs Full logits into
    as many budget windows as that total needs instead of as capacity-wide
    rows need. A bound below the rows' actual total leaves the selections of
    the rows past it undefined (stale or uninitialized ids).
    """
    from tokenspeed_kernel.ops.attention.dsv41._metadata import IndexMetadata

    if history_rows is not None and (
        any(rows < 1 for rows in history_rows)
        or sum(history_rows) != page_table.shape[0]
    ):
        raise ValueError("history_rows must be positive and cover every query row")
    if visible_total is not None and visible_total < 0:
        raise ValueError("visible_total must be nonnegative")
    if replicated_kv is not None and not isinstance(replicated_kv, bool):
        raise TypeError("replicated_kv must be a bool or None")
    return IndexMetadata(
        page_table,
        visible_lens,
        request_indices,
        history_rows,
        immutable_index_k,
        visible_total,
        replicated_kv=bool(replicated_kv),
    )


def compact_slots(slots: torch.Tensor, lengths: torch.Tensor):
    """Stably pack valid physical slots within each row's scan length.

    Integer slots [N,K] use negative values for holes. Integer lengths [N]
    bound each row's input scan. Returns contiguous slots [N,K], padded with
    -1, and int32 valid counts [N]. Output shapes remain fixed for graph replay.
    """
    if (
        slots.ndim != 2
        or lengths.shape != slots.shape[:1]
        or slots.dtype not in (torch.int32, torch.int64)
        or lengths.dtype not in (torch.int32, torch.int64)
        or slots.device != lengths.device
    ):
        raise ValueError("Expected integer slots [N,K] and lengths [N] on one device")
    if not slots.is_cuda:
        columns = torch.arange(slots.shape[1], device=slots.device)
        valid = (slots >= 0) & (columns[None, :] < lengths[:, None])
        order = torch.where(valid, columns, columns + slots.shape[1]).argsort(dim=-1)
        packed = slots.masked_fill(~valid, -1).gather(1, order)
        return packed, valid.sum(dim=-1, dtype=torch.int32)
    return _kernel("compact_slots", slots)(slots, lengths)


def verify_layout(
    scores: torch.Tensor,
    *,
    query_capacity: int,
    rows_out: torch.Tensor,
    indptr_out: torch.Tensor,
    counts_out: torch.Tensor,
    valid_out: torch.Tensor,
    latest_scores: torch.Tensor | None,
    request_slots: torch.Tensor | None,
    active_count: torch.Tensor | None,
) -> None:
    """Allocate a shared query budget to contiguous per-request prefixes.

    FP32 scores [B,D] are conditional confidence logits for D draft tokens;
    every request receives an anchor. query_capacity is in [B,B*(D+1)].
    Int64 outputs are packed source rows [query_capacity], CSR [B+1] and
    counts [B]; valid_out is a scalar bool. Inputs and outputs share a device.
    Requires GPU scores with unit column stride and B*(D+1) <= 4096.
    Unsupported layouts raise ValueError.
    All outputs have stable caller-owned storage and no host readback is used.
    latest_scores [slots,D] and request_slots [B] select current GPU
    confidence by request; pass None for both to use the history only. A
    non-finite latest row uses the entire history row from scores. Supply both
    or neither; slot indices must address the table.

    active_count holds the live prefix length in a device scalar; pass None
    when every request is live.
    Its value must be in [0,B]. Padding retains one anchor but receives no draft
    allocation; the caller masks its state writes and discards its output.

    Non-finite rows require full width. If the budget cannot cover them,
    valid_out is false and outputs describe anchor-only verification with
    inactive padding. The caller must treat this as an invalid budget, not a
    measured successful allocation. Counts never exceed the verified prefixes.
    """
    if scores.ndim != 2 or scores.dtype != torch.float32:
        raise ValueError("verification scores must be FP32 [batch, draft width]")
    bs, draft_width = scores.shape
    if not scores.is_cuda:
        raise ValueError("verification layout requires a CUDA or ROCm GPU")
    if scores.stride(1) != 1 or (
        latest_scores is not None
        and latest_scores.ndim == 2
        and latest_scores.stride(1) != 1
    ):
        raise ValueError("verification scores require unit column stride")
    if bs * (draft_width + 1) > VERIFY_LAYOUT_MAX_TOKENS:
        raise ValueError(
            "verification layout requires batch * (draft width + 1) "
            f"<= {VERIFY_LAYOUT_MAX_TOKENS}"
        )
    if (
        bs < 1
        or draft_width < 1
        or type(query_capacity) is not int
        or not bs <= query_capacity <= bs * (draft_width + 1)
    ):
        raise ValueError("invalid verification query capacity")
    if (latest_scores is None) != (request_slots is None):
        raise ValueError(
            "latest confidence and request slots must be supplied together"
        )
    if latest_scores is not None and (
        latest_scores.ndim != 2
        or latest_scores.shape[1] != draft_width
        or latest_scores.dtype != torch.float32
        or latest_scores.device != scores.device
        or request_slots.shape != (bs,)
        or request_slots.dtype not in (torch.int32, torch.int64)
        or request_slots.device != scores.device
        or not request_slots.is_contiguous()
    ):
        raise ValueError("latest confidence must match the history and request slots")
    if active_count is not None and (
        active_count.numel() != 1
        or active_count.dtype not in (torch.float32, torch.int32, torch.int64)
        or active_count.device != scores.device
    ):
        raise ValueError("active count must be a device scalar")
    for output, shape, dtype in (
        (rows_out, (query_capacity,), torch.int64),
        (indptr_out, (bs + 1,), torch.int64),
        (counts_out, (bs,), torch.int64),
        (valid_out, (), torch.bool),
    ):
        if (
            output.shape != shape
            or output.dtype != dtype
            or output.device != scores.device
            or not output.is_contiguous()
        ):
            raise ValueError("verification output storage does not match the budget")
    implementation = _kernel("verify_layout", scores)
    implementation(
        scores,
        query_capacity,
        rows_out,
        indptr_out,
        counts_out,
        valid_out,
        latest_scores=latest_scores,
        request_slots=request_slots,
        active_count=active_count,
    )


def prepare_index_query(
    query: IndexQueryInput, weights, index_cache, *, candidate_consumer, num_live_rows
):
    """Rotate queries and scale head weights for the index scorer.

    Args:
        query: Pre-RoPE BF16 queries and their RoPE inputs.
        weights: Unscaled BF16 head weights [tokens, heads].
        index_cache: Paged index key cache used to select the scorer and layout.
        candidate_consumer: Whether the query is for sparse candidate scoring.
        num_live_rows: Optional device int64 scalar giving the live prefix length.
            The packed path writes neutral codes, scales and weights to padded
            rows when this count is supplied.

    Returns:
        (PreparedIndexQuery, scaled_weights) if the selected MXFP4 scorer
        accepts packed queries. For the native scorer, a candidate consumer
        with supported sparse page geometry gets BF16 weights and Full scoring
        uses the dtype selected by TOKENSPEED_DSV41_MQA_REDUCE_DTYPE (FP32 by
        default); other scorers (AMD Gluon) take 32-head queries with FP32
        weights. The fallback rotates query.values in place and returns
        (rotated_query, scaled_weights) with BF16 weights.
    """
    args = (
        query.values,
        weights,
        query.positions,
        query.cos_sin_cache,
        query.weight_scale,
    )
    traits = _index_topk_traits(
        query.values.shape[1], index_cache.is_cuda, index_cache, None
    )
    if traits["index_k_format"] == "mxfp4":
        try:
            kernel = select_kernel(
                "attention",
                "dsv41_index_topk",
                dense_format_signature(("x",), (torch.bfloat16,)),
                features=None,
                platform=None,
                traits=traits,
                solution=None,
                override=None,
            )
        except NoKernelFoundError:
            kernel = None
        # The scorer lists the local head counts its packed planes hold.
        if kernel is not None and _accepts_heads(
            kernel, "prepared_index_query_heads", query.values.shape[1]
        ):
            # Portable-path scorers (AMD Gluon) fold FP32 head weights.
            dtype = torch.float32
            if traits["native_indexer"]:
                from tokenspeed_kernel.ops.attention.dsv41.deep_gemm import (
                    mqa_weights_dtype,
                    sparse_candidate_pages_supported,
                )

                dtype = mqa_weights_dtype(
                    sparse=candidate_consumer
                    and sparse_candidate_pages_supported(index_cache)
                )
            (data, scales), scaled = index_query_rope_quant(*args, dtype, num_live_rows)
            return PreparedIndexQuery(data, scales), scaled
    return index_query_rope_weights(*args)


def select_verify_budget(
    latest_scores: torch.Tensor,
    *,
    request_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    profile_ranges: torch.Tensor,
    profile_native_ms: torch.Tensor,
    profile_capacities: torch.Tensor,
    profile_step_ms: torch.Tensor,
    selected_out: torch.Tensor,
    padded_bs: int,
    context_advance: int,
    min_batch_size: int,
    min_gain: float,
) -> None:
    """Select the optimal verify query budget directly on device.

    Matches ``max(seq_lens) + context_advance`` against the calibration
    profiles, evaluates expected accepted tokens per millisecond across
    candidate budgets, and writes int32 ``[selected_q, min_ctx, max_ctx]`` to
    ``selected_out``. Missing profiles, non-finite slots, non-positive context
    lengths, invalid latencies, or batches smaller than ``min_batch_size`` fall
    back to the full budget ``padded_bs * (D + 1)``.

    Args:
        latest_scores: FP32 device tensor of shape ``[slots, D]`` (unit column
            stride) holding per-slot confidence logits for each draft position.
        request_slots: Contiguous ``int32`` or ``int64`` device tensor of shape
            ``[bs]`` (``bs <= padded_bs``) mapping each live request to its row
            in ``latest_scores``.
        seq_lens: Contiguous ``int32`` or ``int64`` device tensor of shape
            ``[bs]`` giving each live request's context length in tokens.
        profile_ranges: Contiguous ``int32`` device tensor of shape ``[P, 2]``
            with inclusive ``[min_ctx, max_ctx]`` token bounds per profile; the
            first matching profile is selected.
        profile_native_ms: Contiguous FP32 device tensor of shape ``[P]``
            holding the full-budget step latency in milliseconds per profile.
        profile_capacities: Contiguous ``int32`` device tensor of shape ``[C]``
            of candidate total verification query budgets in tokens, ordered
            descending so ties favor the larger budget. Only budgets in
            ``[padded_bs, padded_bs * (D + 1))`` are eligible.
        profile_step_ms: Contiguous FP32 device tensor of shape ``[P, C]``
            giving each candidate budget's calibrated step latency in
            milliseconds (including policy overhead) for each profile.
        selected_out: Contiguous ``int32`` device tensor of shape ``[3]``
            mutated in place with ``[selected_q, min_ctx, max_ctx]`` in tokens.
        padded_bs: Positive padded graph batch size used to compute the full
            budget ``padded_bs * (D + 1)``.
        context_advance: Non-negative token offset added to ``max(seq_lens)``
            when matching ``profile_ranges``.
        min_batch_size: Minimum live request count ``bs`` (>= 1) required
            before packed budget reduction is considered.
        min_gain: Relative throughput-rate improvement threshold in ``[0, 1)``
            that the winning candidate must strictly exceed over the native
            rate ``full_reward / native_ms``.
    """
    if latest_scores.ndim != 2 or latest_scores.dtype != torch.float32:
        raise ValueError("latest verification scores must be FP32 [slots, draft width]")
    if latest_scores.stride(1) != 1:
        raise ValueError("latest verification scores require unit column stride")
    draft_width = latest_scores.shape[1]
    if draft_width < 1 or type(padded_bs) is not int or padded_bs < 1:
        raise ValueError("invalid draft width or padded batch size")
    if padded_bs * (draft_width + 1) > VERIFY_LAYOUT_MAX_TOKENS:
        raise ValueError(
            "device budget selection requires batch * (draft width + 1) "
            f"<= {VERIFY_LAYOUT_MAX_TOKENS}"
        )
    if (
        type(context_advance) is not int
        or context_advance < 0
        or type(min_batch_size) is not int
        or min_batch_size < 1
        or type(min_gain) not in (int, float)
        or not 0 <= float(min_gain) < 1
    ):
        raise ValueError("invalid adaptive verify policy threshold")
    bs = int(request_slots.shape[0])
    if (
        request_slots.ndim != 1
        or bs > padded_bs
        or request_slots.dtype not in (torch.int32, torch.int64)
        or request_slots.device != latest_scores.device
        or not request_slots.is_contiguous()
    ):
        raise ValueError("request_slots must match [<= padded_bs] on device")
    if (
        seq_lens.shape != (bs,)
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or seq_lens.device != latest_scores.device
        or not seq_lens.is_contiguous()
    ):
        raise ValueError("seq_lens must match request_slots on device")
    profiles = int(profile_ranges.shape[0])
    candidates = int(profile_capacities.shape[0])
    if profiles < 1 or candidates < 1:
        raise ValueError("calibration tables must be non-empty")
    if (
        profile_ranges.shape != (profiles, 2)
        or profile_ranges.dtype != torch.int32
        or profile_native_ms.shape != (profiles,)
        or profile_native_ms.dtype != torch.float32
        or profile_capacities.shape != (candidates,)
        or profile_capacities.dtype != torch.int32
        or profile_step_ms.shape != (profiles, candidates)
        or profile_step_ms.dtype != torch.float32
        or any(
            t.device != latest_scores.device or not t.is_contiguous()
            for t in (
                profile_ranges,
                profile_native_ms,
                profile_capacities,
                profile_step_ms,
            )
        )
    ):
        raise ValueError("calibration tables must be contiguous device tensors")
    if (
        selected_out.shape != (3,)
        or selected_out.dtype != torch.int32
        or selected_out.device != latest_scores.device
        or not selected_out.is_contiguous()
    ):
        raise ValueError("selected_out must be contiguous int32 [3] on device")
    implementation = _kernel("select_verify_budget", latest_scores)
    implementation(
        latest_scores,
        request_slots,
        seq_lens,
        profile_ranges,
        profile_native_ms,
        profile_capacities,
        profile_step_ms,
        selected_out,
        padded_bs,
        context_advance,
        min_batch_size,
        float(min_gain),
    )
