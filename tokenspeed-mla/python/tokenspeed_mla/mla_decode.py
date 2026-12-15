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

"""
CuTe DSL MLA Decode Kernel Integration
=======================================

Wraps CuTe DSL MLA decode kernels (FP16/BF16/FP8) for SM100, SM103 and SM107
and exposes them via a PyTorch API compatible with FlashInfer's MLA backend.
"""

import functools
import os
from typing import Callable, NamedTuple, Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from tokenspeed_mla._triton import tl, triton
from tokenspeed_mla.mla_decode_fp8 import BlackwellMultiHeadLatentAttentionForwardFP8
from tokenspeed_mla.mla_decode_fp8_sm107 import (
    SM107_MLA_M_TILE,
    SM107_MLA_PAIR_M_TILE,
    Sm107MultiHeadLatentAttentionForwardFP8,
)
from tokenspeed_mla.mla_decode_fp16 import BlackwellMultiHeadLatentAttentionForwardFP16
from tokenspeed_mla.mla_helpers import (
    MAX_SPLITS,
    ceil_div,
    compute_q_tile_layout,
    get_mla_decode_arch,
    get_mla_decode_fold_sq_factor,
    select_mla_decode_tilers,
)
from tokenspeed_mla.utils import (
    get_max_active_clusters,
    get_num_sm,
    torch_to_cutlass_dtype,
)

# Preserve FP32 partial outputs unless the caller opts into FP16 storage.
_FP16_PARTIALS = os.environ.get("TOKENSPEED_MLA_FP16_PARTIALS", "0") == "1"
# Keep SM107 FP8-output exp2 and row sums in FP32 to preserve softmax precision.
_SM107_FP16_SOFTMAX = False


def _get_reducer_d_tiles(
    batch_size: int,
    seq_len_q: int,
    num_heads: int,
    num_sms: int,
    split_kv: int,
) -> int:
    """Return 1 or 2 D512 bands for the real output rows and split count.

    Adapted from FlashInfer PR #4178: minimize waves per output band, keeping
    the smaller grid on ties. Full row grids avoid duplicating LSE reduction.
    """
    rows = batch_size * seq_len_q * num_heads
    if rows <= 0 or num_sms <= 0 or rows >= num_sms or split_kv <= 1:
        return 1
    # no 4 bands: that leaves one partial element per reducer thread, and those
    # single-element loads cost more than the band saves
    return 2 if ceil_div(rows * 2, num_sms) < 2 * ceil_div(rows, num_sms) else 1


def _get_reducer_max_splits(split_kv: int) -> int:
    """Covering power of two, floored at 8 so 2 to 8 splits share one binary."""
    return max(8, 1 << (split_kv - 1).bit_length())


# Grid width for per-request split counts: the most splits the automatic
# heuristic of the 2-CTA kernels ever picks.
PER_REQUEST_SPLIT_KV_CAPACITY = 32


def _per_request_split_kv_width(
    max_seq_len: int, mma_qk_tiler_mn: tuple[int, int], min_split_kv: int
) -> int:
    """Grid width with per-request split counts, without empty partitions."""
    k_tiles = ceil_div(max_seq_len, mma_qk_tiler_mn[1])
    width = max(PER_REQUEST_SPLIT_KV_CAPACITY, min_split_kv)
    return ceil_div(k_tiles, ceil_div(k_tiles, width))


def _decode_query_layout(
    H: int,
    q_len: int,
    *,
    is_fp8: bool,
    compute_capability: tuple[int, int],
    packable: bool,
) -> tuple[tuple[int, int], int, int, int, bool]:
    """Return the QK tiler, fold factor, effective heads and queries, and packing.

    ``packable`` says whether adjacent query tokens continue the head rows in
    memory (and in the output), which packing requires.
    """
    mma_qk_tiler_mn, _ = select_mla_decode_tilers(
        H,
        q_len,
        is_fp8=is_fp8,
        compute_capability=compute_capability,
    )
    mma_m_tile = mma_qk_tiler_mn[0]
    fold_sq_factor = get_mla_decode_fold_sq_factor(H, q_len, mma_m_tile)
    H_eff = H * fold_sq_factor
    q_len_eff = q_len // fold_sq_factor
    # Keep folding when packing saves no tiles, for gapped views and for M64.
    pack_q = (
        packable and mma_m_tile == 128 and ceil_div(H * q_len, mma_m_tile) < q_len_eff
    )
    if pack_q:
        _, q_len_eff, _ = compute_q_tile_layout(H, q_len, mma_m_tile)
        H_eff = mma_m_tile
        fold_sq_factor = 1
    return mma_qk_tiler_mn, fold_sq_factor, H_eff, q_len_eff, pack_q


@triton.jit
def _nearest_splits(lengths, chunk, capacity):
    """Chunks per request, rounded to the nearest count of at least one."""
    return tl.minimum(tl.maximum((lengths + chunk // 2) // chunk, 1), capacity)


@triton.jit
def _rounded_up_splits(lengths, chunk, capacity):
    """Chunks per request, rounded up from two chunks on."""
    up = tl.minimum((lengths + chunk - 1) // chunk, capacity)
    # A request shorter than two chunks gains less than its reduction costs.
    return tl.where(lengths >= 2 * chunk, up, _nearest_splits(lengths, chunk, capacity))


@triton.jit(
    do_not_specialize=[
        "num_requests",
        "total_chunks",
        "min_chunk",
        "wave",
        "capacity",
        "input_stride",
        "output_stride",
        "offset_stride",
    ],
    do_not_specialize_on_alignment=[
        "num_requests",
        "total_chunks",
        "min_chunk",
        "wave",
        "capacity",
        "input_stride",
        "output_stride",
        "offset_stride",
    ],
)
def _mla_decode_split_kvs_kernel(
    seq_lens,
    out,
    offsets,
    tasks,
    num_requests,
    total_chunks,
    min_chunk,
    wave,
    capacity,
    input_stride,
    output_stride,
    offset_stride,
):
    """Refresh the per-request split plan buffers with one launch.

    Writes each request's split count to ``out``, the exclusive split offsets
    to ``offsets`` and the packed ``(request << 32) | split`` int64 chunk map
    to ``tasks``, all in place.
    """
    # Fixed tiles keep every batch size on the same compiled kernel.
    partial = tl.full((1024,), 0, tl.int64)
    for start in range(0, num_requests, 1024):
        rows = start.to(tl.int64) + tl.arange(0, 1024)
        lengths = tl.load(seq_lens + rows * input_stride, rows < num_requests, other=0)
        partial += lengths.to(tl.int64)
    total = tl.sum(partial, 0)
    chunk = tl.maximum((total + total_chunks - 1) // total_chunks, min_chunk)
    # Rounding up only pays while the chunks still fit one wave of the grid.
    planned = tl.full((1024,), 0, tl.int64)
    for start in range(0, num_requests, 1024):
        rows = start.to(tl.int64) + tl.arange(0, 1024)
        lengths = tl.load(
            seq_lens + rows * input_stride, rows < num_requests, other=0
        ).to(tl.int64)
        splits = _rounded_up_splits(lengths, chunk, capacity)
        planned += tl.where(rows < num_requests, splits, 0)
    round_up = tl.sum(planned, 0) <= wave
    offset = tl.full((), 0, tl.int64)
    for start in range(0, num_requests, 1024):
        rows = start.to(tl.int64) + tl.arange(0, 1024)
        lengths = tl.load(
            seq_lens + rows * input_stride, rows < num_requests, other=0
        ).to(tl.int64)
        splits = tl.where(
            round_up,
            _rounded_up_splits(lengths, chunk, capacity),
            _nearest_splits(lengths, chunk, capacity),
        )
        splits = tl.where(rows < num_requests, splits, 0)
        prefix = tl.cumsum(splits)
        tl.store(
            offsets + rows * offset_stride,
            offset + prefix - splits,
            rows < num_requests,
        )
        tl.store(out + rows * output_stride, splits.to(tl.int32), rows < num_requests)
        first = offset + prefix - splits
        for split in range(tl.max(splits, 0)):
            task = (rows << 32) | split.to(tl.int64)
            tl.store(tasks + first + split, task, split < splits)
        offset += tl.sum(splits, 0)
    tl.store(offsets + num_requests.to(tl.int64) * offset_stride, offset)


def tokenspeed_mla_decode_split_kvs(
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    offsets: torch.Tensor,
    tasks: torch.Tensor,
    *,
    num_heads: int,
    q_len: int,
    max_seq_len: int,
    min_split_kv: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Write per-request KV split counts for per-request split decode.

    The counts feed ``tokenspeed_mla_decode(block_split_kvs=...)``. A uniform
    split cuts every request into the same number of chunks, so the longest
    request of a mixed batch sets the kernel time. This divides the uniform
    split's chunk budget into chunks of about the same length, at least one KV
    tile each. Counts round up while the whole plan fits one wave of the decode
    grid, or the uniform budget where that is larger, and to the nearest count
    otherwise; a request shorter than two chunks always rounds to the nearest
    count, since its reduction costs more than the split saves. For one request,
    a uniform budget of one proves there is no need for partials or reduction.
    One Triton launch refreshes counts, offsets and the chunk map in place,
    including inside a CUDA graph. The map is shared by all attention layers
    using this plan.

    Args:
        seq_lens: int32 [B] KV lengths, as passed to the decode call.
        out: int32 [B] split counts on the same device.
        offsets: int32 [B+1] exclusive split offsets, including the final total.
        tasks: contiguous int64 chunk-to-request/split map. Reserve entries with
            ``tokenspeed_mla_decode_task_capacity``; pass the same buffer to decode.
        num_heads, q_len, max_seq_len, min_split_kv: the decode call's query
            heads, query length, ``max_seq_len`` and ``min_split_kv``.
        dtype: the decode call's Q/KV dtype (FP8 E4M3, BF16 or FP16).

    Returns:
        ``out``, each entry in ``[1, the per-request split limit]``; all ones
        for one request with a uniform budget of one.
    """
    if seq_lens.dtype != torch.int32 or out.dtype != torch.int32:
        raise ValueError("seq_lens and out must be int32")
    if seq_lens.ndim != 1 or out.shape != seq_lens.shape:
        raise ValueError("seq_lens and out must be [B] tensors of the same size")
    if offsets.dtype != torch.int32 or offsets.shape != (seq_lens.numel() + 1,):
        raise ValueError("offsets must be int32 [B+1]")
    if tasks.dtype != torch.int64 or tasks.ndim != 1 or not tasks.is_contiguous():
        raise ValueError("tasks must be contiguous int64 [capacity]")
    if tasks.device != seq_lens.device:
        raise ValueError("tasks must be on the sequence lengths device")
    B = seq_lens.shape[0]
    if B == 0:
        offsets.zero_()
        return out
    compute_capability = torch.cuda.get_device_capability(seq_lens.device)
    mma_qk_tiler_mn, _, _, q_len_eff, _ = _decode_query_layout(
        num_heads,
        q_len,
        is_fp8=dtype == torch.float8_e4m3fn,
        compute_capability=compute_capability,
        packable=True,
    )
    num_sms = get_num_sm(seq_lens.device)
    uniform_split_kv = _get_split_kv(
        B,
        q_len_eff,
        num_sms,
        max_seq_len,
        dtype,
        mma_qk_tiler_mn,
        min_split_kv,
    )
    width = _per_request_split_kv_width(max_seq_len, mma_qk_tiler_mn, min_split_kv)
    # One request cannot redistribute its budget to another request. A larger
    # batch with budget one may still give its long requests multiple splits.
    if B == 1 and uniform_split_kv == 1:
        width = 1
    required = min(B * width, B * uniform_split_kv + B - 1)
    if tasks.numel() < required:
        raise ValueError(f"tasks requires at least {required} entries")
    budget = B * uniform_split_kv
    _mla_decode_split_kvs_kernel[(1,)](
        seq_lens,
        out,
        offsets,
        tasks,
        B,
        budget,
        mma_qk_tiler_mn[1],
        max(budget, _split_wave(q_len_eff, num_sms, dtype, mma_qk_tiler_mn)),
        width,
        seq_lens.stride(0),
        out.stride(0),
        offsets.stride(0),
        num_warps=4,
    )
    return out


def _split_wave(
    q_len: int,
    max_active_blocks: int,
    torch_dtype: torch.dtype,
    mma_qk_tiler_mn: tuple[int, int],
) -> int:
    """Chunks one decode grid wave holds, in ``_get_split_kv``'s units."""
    # M64 FP8 launches one CTA per query tile; the other kernels launch two.
    is_m64_fp8 = torch_dtype == torch.float8_e4m3fn and mma_qk_tiler_mn[0] == 64
    return max(1, max_active_blocks // (q_len * (1 if is_m64_fp8 else 2)))


@functools.cache
def _blackwell_split_floor(
    query_tiles: int,
    kv_tiles: int,
    active_pairs: int,
    workspace_splits: int,
) -> int:
    """Balance a long, fixed-length M128 grid across whole waves of CTA pairs.

    Both tile counts include padding. Query tiles span the batch, KV tiles
    describe one request. A floor of one leaves the one-wave heuristic alone.
    """
    if query_tiles * 2 <= active_pairs:
        return 1
    # On B200 short chunks lost the gain to the reducer. Average at least
    # 64 KV tiles per chunk and limit partial traffic to four grid waves.
    limit = min(4, kv_tiles // 64, 4 * active_pairs // query_tiles, workspace_splits)
    direct_steps = ceil_div(query_tiles, active_pairs) * kv_tiles
    best_steps, best_splits = direct_steps, 1
    for splits in range(2, limit + 1):
        waves = ceil_div(query_tiles * splits, active_pairs)
        steps = waves * ceil_div(kv_tiles, splits)
        if steps < best_steps:
            best_steps, best_splits = steps, splits
    # Leave headroom for partial stores and reduction on a nearly full grid.
    return best_splits if 4 * best_steps <= 3 * direct_steps else 1


@functools.cache
def _get_split_kv(
    B: int,
    q_len: int,
    max_active_blocks: int,
    max_seq_len: int,
    torch_dtype: torch.dtype,
    mma_qk_tiler_mn: tuple[int, int],
    min_split_kv: int,
) -> int:
    """Uniform split budget for the effective query layout."""
    is_fp8 = torch_dtype == torch.float8_e4m3fn
    if is_fp8 and mma_qk_tiler_mn[0] == 64:
        # M64 launches one CTA per M tile. Reuse the FP8 kernel's wave-aware
        # split heuristic so serving matches the standalone mla_decode_fp8.py
        # benchmark path instead of under-splitting like the 2-CTA M128 path.
        split_kv = BlackwellMultiHeadLatentAttentionForwardFP8.get_split_kv(
            B,
            q_len,
            max_seq_len,
            mma_qk_tiler_mn,
            max_active_blocks,
            1,
        )
    else:
        split_kv = BlackwellMultiHeadLatentAttentionForwardFP16.get_split_kv_simplified(
            B, q_len, max_active_blocks
        )
    split_kv = max(split_kv, min_split_kv)
    if is_fp8:
        # The occupancy candidate may contain empty final partitions (e.g.
        # 32 splits for only 8 K tiles). Preserve the uniform chunk width while
        # removing those partitions, as in FlashInfer PR #4178.
        k_tiles = ceil_div(max_seq_len, mma_qk_tiler_mn[1])
        tiles_per_split = ceil_div(k_tiles, split_kv)
        split_kv = ceil_div(k_tiles, tiles_per_split)
    return split_kv


@functools.cache
def _get_split_kv_and_workspace_size(
    B: int,
    q_len: int,
    H: int,
    kv_lora_rank: int,
    max_active_blocks: int,
    max_seq_len: int,
    torch_dtype: torch.dtype,
    mma_qk_tiler_mn: tuple[int, int],
    min_split_kv: int = 1,
) -> Tuple[int, int]:
    """Return the uniform split count and its partial-result workspace bytes."""
    split_kv = _get_split_kv(
        B,
        q_len,
        max_active_blocks,
        max_seq_len,
        torch_dtype,
        mma_qk_tiler_mn,
        min_split_kv,
    )
    workspace_size = BlackwellMultiHeadLatentAttentionForwardFP16.get_workspace_size(
        H, q_len, kv_lora_rank, B, split_kv, cutlass.Float32
    )
    if min_split_kv > 1 and workspace_size >= 1 << 31:
        raise ValueError(
            "min_split_kv requires workspace beyond the Int32 offset limit"
        )
    return split_kv, workspace_size


@functools.cache
def tokenspeed_mla_decode_task_capacity(
    max_bs: int, num_heads: int, q_len: int, min_split_kv: int, num_sms: int
) -> int:
    """Return chunk-map entries sufficient for all batches up to ``max_bs``.

    ``num_heads`` and ``q_len`` describe the planned queries, ``min_split_kv``
    the split floor, and ``num_sms`` the SM count. The bound includes rounding
    each request's split count up and also covers slices of the original plan.
    """
    width = max(PER_REQUEST_SPLIT_KV_CAPACITY, min_split_kv)
    query_tiles = ceil_div(num_heads * q_len, 128)
    # M64 can use one CTA only when all query rows fit in 64. Otherwise the
    # uniform planner budgets two SMs per query tile, including BF16/FP16.
    cluster_m = 1 if num_heads * q_len <= 64 else 2
    budget = max(max_bs * min_split_kv, num_sms // (cluster_m * query_tiles))
    return min(max_bs * width, budget + max_bs - 1)


@functools.cache
def tokenspeed_mla_decode_workspace_size(
    max_bs: int,
    num_heads: int,
    q_len: int,
    kv_lora_rank: int,
    min_split_kv: int,
    num_sms: int,
) -> int:
    """Bound compact partial-result bytes for batches up to ``max_bs``.

    Arguments describe the maximum batch and query shape, MLA latent width,
    split floor and device SM count. The returned FP32 byte capacity also
    covers FP8 kernels using FP16 partials. No device lengths are read.
    """
    # Both uniform heuristics budget at most max(B * min_split_kv, num_sms).
    width = max(PER_REQUEST_SPLIT_KV_CAPACITY, min_split_kv)
    slots = min(max_bs * width, max(max_bs * min_split_kv, num_sms) + max_bs - 1)
    rows = num_heads * q_len
    if rows > 128:
        rows = ceil_div(rows, 128) * 128
    return slots * rows * (kv_lora_rank + 1) * 4


@functools.cache
def _check_can_implement(
    torch_dtype: torch.dtype,
    page_size: int,
    num_heads: int,
    seq_len_q: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    is_persistent: bool,
    is_var_seq: bool,
    is_var_split_kv: bool,
    compute_capability: tuple[int, int],
) -> None:
    """Check if the kernel supports the given configuration (cached)."""
    is_fp8 = torch_dtype == torch.float8_e4m3fn
    mma_qk_tiler_mn, mma_pv_tiler_mn = select_mla_decode_tilers(
        num_heads,
        seq_len_q,
        is_fp8=is_fp8,
        compute_capability=compute_capability,
    )
    KernelClass = (
        BlackwellMultiHeadLatentAttentionForwardFP8
        if is_fp8
        else BlackwellMultiHeadLatentAttentionForwardFP16
    )
    cutlass_dtype = torch_to_cutlass_dtype(torch_dtype)
    if not KernelClass.can_implement(
        1,  # B (runtime, use placeholder)
        seq_len_q,
        1,  # K (runtime, use placeholder)
        num_heads,
        kv_lora_rank,
        qk_rope_head_dim,
        cutlass_dtype,
        cutlass_dtype,
        cutlass.Float32,
        cutlass.Float32,
        mma_qk_tiler_mn,
        mma_pv_tiler_mn,
        1,  # split_kv placeholder; actual value is selected at runtime
        is_persistent,
        is_var_seq,
        is_var_split_kv,
        page_size,
    ):
        raise ValueError(
            f"tokenspeed_mla_decode: unsupported configuration "
            f"(q_len={seq_len_q}, num_heads={num_heads}, page_size={page_size}, "
            f"dtype={torch_dtype})"
        )


@functools.cache
def _get_compiled_mla_kernel(
    torch_dtype: torch.dtype,
    page_size: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    is_persistent: bool,
    is_var_seq: bool,
    is_var_split_kv: bool,
    compute_capability: tuple[int, int],
    has_local_visible_lens: bool,
    skip_correction_threshold: float = 0.0,
    is_workspace_size_zero: bool = False,
    fold_sq_factor: int = 1,
    causal_mask: bool = True,
    num_heads: int = 128,
    seq_len_q: int = 1,
    window_left: int = -1,  # sliding-window span; -1 compiles the full-history kernel
    cp_world: int = 1,  # DCP world size; >1 enables strided global-coord causal masking
    cp_rank: int = 0,
    cp_interleave_size: int = 1,
    use_pdl: bool = False,
    return_lse: bool = False,  # DCP: enable LSE output
    reducer_d_tiles: int = 1,
    reducer_max_splits: int = 256,
    pack_q: bool = False,
    *,
    partial_fp16: bool,
) -> Callable:
    """Compile and cache an MLA decode kernel.

    Returns a callable that accepts (q_latent, q_rope, c_latent, c_rope,
    page_table, o, lse (None to skip), workspace, split_kv_scalar, cache_seqs,
    block_split_kvs, softmax_scale_scalar, output_scale_scalar), plus the
    trailing local_visible_lens, block_split_offsets and block_split_tasks,
    the last three passed as None when unused.

    All scalar arguments must be pre-wrapped as Int32/Float32.
    """
    is_fp8 = torch_dtype == torch.float8_e4m3fn
    mma_qk_tiler_mn, mma_pv_tiler_mn = select_mla_decode_tilers(
        num_heads,
        seq_len_q,
        is_fp8=is_fp8,
        compute_capability=compute_capability,
    )
    # 2 CTAs for M=128 path; 1 CTA for M=64 path.
    cluster_shape_mnk = (2, 1, 1) if mma_qk_tiler_mn[0] == 128 else (1, 1, 1)
    KernelClass = (
        BlackwellMultiHeadLatentAttentionForwardFP8
        if is_fp8
        else BlackwellMultiHeadLatentAttentionForwardFP16
    )
    cutlass_dtype = torch_to_cutlass_dtype(torch_dtype)
    cutlass_out_dtype = cutlass.BFloat16 if is_fp8 else cutlass_dtype

    kernel_kwargs = dict(
        compute_capability=compute_capability,
        acc_dtype=cutlass.Float32,
        lse_dtype=cutlass.Float32,
        mma_qk_tiler_mn=mma_qk_tiler_mn,
        mma_pv_tiler_mn=mma_pv_tiler_mn,
        max_active_clusters=get_max_active_clusters(
            cluster_shape_mnk[0] * cluster_shape_mnk[1]
        ),
        page_size=page_size,
        skip_correction_threshold=skip_correction_threshold,
        is_persistent=is_persistent,
        is_var_seq=is_var_seq,
        is_var_split_kv=is_var_split_kv,
        fold_sq_factor=fold_sq_factor,
    )
    # Causal masking is now supported by both the FP8 and FP16/BF16 kernels.
    kernel_kwargs["is_causal"] = causal_mask
    kernel_kwargs["num_heads"] = num_heads
    kernel_kwargs["seq_len_q"] = seq_len_q
    kernel_kwargs["window_left"] = window_left
    kernel_kwargs["pack_q"] = pack_q
    if is_fp8:
        # DCP global-coordinate causal masking is fp8-only.
        kernel_kwargs["cp_world"] = cp_world
        kernel_kwargs["cp_rank"] = cp_rank
        kernel_kwargs["cp_interleave_size"] = cp_interleave_size
        kernel_kwargs["reducer_d_tiles"] = reducer_d_tiles
        kernel_kwargs["reducer_max_splits"] = reducer_max_splits
        kernel_kwargs["partial_fp16"] = partial_fp16
    kernel_obj = KernelClass(**kernel_kwargs)

    # All dimensions as sym_int — this matches the original kernel's use of
    # mark_compact_shape_dynamic, which makes ALL shapes dynamic CuTe Integers.
    # Static Python ints would cause cute.assume() to fail with AttributeError
    # inside initialize_workspace() since it expects DSL Integer types.
    sym_heads = cute.sym_int()
    sym_latent = cute.sym_int(divisibility=16)
    sym_seq_q = cute.sym_int()
    sym_rope = cute.sym_int(divisibility=16)
    sym_batch = cute.sym_int()  # query/output batch dimension
    sym_kv_batch = cute.sym_int()  # KV cache batch dim (flat pool, =1 in paged mode)
    sym_seq_kv = cute.sym_int()
    sym_page_count = cute.sym_int()
    sym_workspace_size = cute.sym_int(width=64)

    # q_latent, q_rope, c_latent, c_rope are slices of contiguous tensors on
    # the last dim (e.g. query[..., :kv_lora_rank]), so they are NOT contiguous:
    #   stride[-2] = D_qk (original full last dim), not the sliced shape.
    # Use make_fake_tensor with fully dynamic strides so the compiled kernel
    # reads actual strides from the runtime tensor.  Last-dim stride is always 1.

    # q_latent: [batch_size, seq_len_q, num_heads, latent_dim] — non-contiguous slice
    q_latent_fake = cute.runtime.make_fake_tensor(
        cutlass_dtype,
        (sym_batch, sym_seq_q, sym_heads, sym_latent),
        stride=(cute.sym_int(), cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    # q_rope: [batch_size, seq_len_q, num_heads, rope_dim] — non-contiguous slice
    q_rope_fake = cute.runtime.make_fake_tensor(
        cutlass_dtype,
        (sym_batch, sym_seq_q, sym_heads, sym_rope),
        stride=(cute.sym_int(), cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    # c_latent: [kv_batch, seq_len_k, latent_dim] — non-contiguous slice
    # kv_batch is a separate sym_int from query batch: paged KV cache uses a flat
    # pool so kv_batch=num_pages at runtime, while query batch can be any value.
    c_latent_fake = cute.runtime.make_fake_tensor(
        cutlass_dtype,
        (sym_kv_batch, sym_seq_kv, sym_latent),
        stride=(cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    # c_rope: [kv_batch, seq_len_k, rope_dim] — non-contiguous slice
    c_rope_fake = cute.runtime.make_fake_tensor(
        cutlass_dtype,
        (sym_kv_batch, sym_seq_kv, sym_rope),
        stride=(cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    # page_table: [batch_size, page_count] — contiguous
    page_table_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (sym_batch, sym_page_count),
        stride_order=(1, 0),
        assumed_align=4,
    )
    # o: [batch_size, seq_len_q, num_heads, latent_dim] — contiguous
    o_fake = cute.runtime.make_fake_compact_tensor(
        cutlass_out_dtype,
        (sym_batch, sym_seq_q, sym_heads, sym_latent),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    if is_workspace_size_zero:
        workspace_fake = None
    else:
        # workspace: 1-D int8 buffer. 32-byte alignment because workspace stores
        # fp32 partial sums internally, requiring stricter alignment than tensors.
        workspace_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int8,
            (sym_workspace_size,),
            assumed_align=32,
        )
    # cache_seqs: [batch_size] — int32
    cache_seqs_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (sym_batch,),
        assumed_align=4,
    )
    # DCP: per-request causal bound tensor [batch] int32
    causal_seqs_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (sym_batch,),
        assumed_align=4,
    )
    # block_split_kvs: [batch_size] — int32 (only needed for is_var_split_kv=True)
    if is_var_split_kv:
        block_split_kvs_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32,
            (sym_batch,),
            assumed_align=4,
        )
    else:
        block_split_kvs_fake = None

    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    # DCP: build an lse_fake when return_lse=True so the compiled kernel
    # is shaped to emit LSE. Shape per mla_decode_fp8.py:359 = [B, q_len, H] fp32.
    if return_lse:
        lse_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32,
            (sym_batch, sym_seq_q, sym_heads),
            stride_order=(2, 1, 0),
            assumed_align=4,
        )
    else:
        lse_fake = None

    compile_args = [
        kernel_obj,
        q_latent_fake,
        q_rope_fake,
        c_latent_fake,
        c_rope_fake,
        page_table_fake,
        o_fake,
        lse_fake,
        workspace_fake,
        Int32(1),  # split_kv placeholder
        cache_seqs_fake,
    ]
    # DCP causal bound is an fp8-decode-kernel-only argument (see the call site).
    if is_fp8:
        compile_args.append(causal_seqs_fake)
    compile_args += [
        block_split_kvs_fake,
        Float32(1.0),  # softmax_scale placeholder
        Float32(1.0),  # output_scale placeholder
        stream_fake,
        use_pdl,
    ]
    compile_args.append(
        cute.runtime.make_fake_compact_tensor(
            cutlass.Int32,
            (sym_batch, sym_seq_q),
            stride_order=(1, 0),
            assumed_align=4,
        )
        if has_local_visible_lens
        else None
    )
    compile_args.append(
        cute.runtime.make_fake_compact_tensor(
            cutlass.Int32, (cute.sym_int(),), assumed_align=4
        )
        if is_var_split_kv
        else None
    )
    compile_args.append(
        cute.runtime.make_fake_compact_tensor(
            cutlass.Int64, (cute.sym_int(),), assumed_align=8
        )
        if is_var_split_kv
        else None
    )
    compiled_kernel = cute.compile(
        *compile_args,
        options=(
            "--enable-tvm-ffi --opt-level 2 "
            f"--gpu-arch={get_mla_decode_arch(compute_capability)}a"
        ),
    )

    return compiled_kernel


@functools.cache
def _get_sm107_max_active_clusters() -> int:
    """Mixed-CGA capacity in 4-CTA cluster units.

    A launch places 4-CTA clusters first and 2-CTA fallback clusters in the
    SMs left over, so count both: two fallback clusters make one unit.
    """
    return max(get_max_active_clusters(4), get_max_active_clusters(2) * 2 // 4)


def _select_sm107_m_tile(
    batch_size: int,
    query_rows: int,
    max_seq_len: int,
    output_dtype: torch.dtype,
    max_active_pairs: int,
) -> int:
    """Select the packed row count per work item before planning splits."""
    pair_tiles = ceil_div(query_rows, SM107_MLA_PAIR_M_TILE)
    if output_dtype != torch.float8_e4m3fn:
        return SM107_MLA_M_TILE
    if pair_tiles == 1:
        return SM107_MLA_PAIR_M_TILE
    # A small grid can fill a wave of pairs even with wide packed Q.
    # Once a pair walks more than 32 KV tiles, sharing K across twice
    # as many rows in the mixed grid repays its higher startup cost.
    work = batch_size * pair_tiles
    target_splits = 16
    if (
        pair_tiles > 3
        and max_active_pairs >= target_splits * work
        and 16384 <= max_seq_len <= 32 * 128 * target_splits
    ):
        return SM107_MLA_PAIR_M_TILE
    # Three M128 tiles save a quarter of the work vs two M256 tiles.
    # On short sequences, split reduction can cost more than the saving.
    if pair_tiles != 3 or max_seq_len < 16384:
        return SM107_MLA_M_TILE
    # Use pairs when we can split, or when at least 3/4 of the pair
    # slots are useful. Otherwise a sparse last wave eats up the saving.
    waves = ceil_div(work, max_active_pairs)
    if 2 * work <= max_active_pairs or 4 * work >= 3 * waves * max_active_pairs:
        return SM107_MLA_PAIR_M_TILE
    return SM107_MLA_M_TILE


@functools.cache
def _get_sm107_split_kv_and_workspace_size(
    B: int,
    q_len_eff: int,
    H_eff: int,
    kv_lora_rank: int,
    max_active_blocks: int,
    max_seq_len: int,
    min_split_kv: int,
) -> Tuple[int, int]:
    """Return the split count and bytes for the selected packed SM107 layout."""
    tile_n = 128
    split_kv = Sm107MultiHeadLatentAttentionForwardFP8.get_split_kv(
        B, q_len_eff, max_seq_len, (H_eff, tile_n), max_active_blocks
    )
    split_kv = max(split_kv, min_split_kv)
    # Drop empty trailing partitions while keeping the uniform chunk width.
    k_tiles = ceil_div(max_seq_len, tile_n)
    split_kv = ceil_div(k_tiles, ceil_div(k_tiles, split_kv))
    if split_kv > MAX_SPLITS:
        raise ValueError(f"split_kv={split_kv} exceeds MAX_SPLITS={MAX_SPLITS}")
    if split_kv > 1 and B * q_len_eff * H_eff * split_kv * (kv_lora_rank + 1) >= (
        1 << 31
    ):
        raise ValueError("split-KV workspace exceeds the Int32 offset limit")
    workspace_size = Sm107MultiHeadLatentAttentionForwardFP8.get_workspace_size(
        H_eff, q_len_eff, kv_lora_rank, B, split_kv, cutlass.Float32
    )
    return split_kv, workspace_size


def _sm107_mixed_schedule(
    batch_size: int,
    query_tiles: int,
    max_seq_len: int,
    min_split_kv: int,
    max_pairs: int,
    max_clusters: int,
) -> tuple[int, int]:
    """Return a split target and the full-cluster capacity in whole requests.

    A zero boundary means uniform splits. Work is assigned by logical
    request index, so either cluster shape can execute any work item.
    """
    capacity = max_pairs // 2
    wave = capacity - capacity // 16
    work = batch_size * query_tiles
    if max_seq_len < 65536 or work > wave:
        return min_split_kv, 0

    preferred_batches = max_clusters // query_tiles
    if min_split_kv == 1 and preferred_batches:
        # Reserve two-thirds of the remaining slots for long chunks.
        # Each other slot can process two short chunks in that time.
        prefix = preferred_batches * query_tiles
        if max_clusters < work and 3 * (work - prefix) <= 2 * (capacity - prefix):
            return 2, preferred_batches
        # Finish each full cluster's last chunk in one pass. Divide the
        # spillover between two pairs of shorter walks on the remaining SMs.
        splits = wave // work
        overflow = splits * work - prefix
        if (
            3 <= splits < 8
            and 0 < overflow < work
            and 3 * overflow <= 2 * (capacity - prefix)
        ):
            return splits + 1, (work - overflow) // query_tiles
    waves = 3 if max_seq_len >= 98304 and 4 * work >= wave else 1
    return max(min_split_kv, min(15, waves * wave // work)), 0


class _Sm107DecodePlan(NamedTuple):
    m_tile: int
    split_kv: int
    workspace_size: int
    preferred_batches: int
    partial_fp16: bool
    pair_tail: bool


def _sm107_pair_tail_splits(
    batch_size: int,
    query_rows: int,
    max_seq_len: int,
    min_split_kv: int,
    max_pairs: int,
    max_clusters: int,
) -> int:
    """Return the split count for a third M128 tile, or zero for a uniform grid."""
    # One M256 tile shares each K transfer across twice as many rows.
    # Its last M128 neighbour needs shorter walks to finish at the same time.
    pair_rows = SM107_MLA_PAIR_M_TILE
    if not (2 * pair_rows < query_rows <= 3 * pair_rows) or max_seq_len < 65536:
        return 0
    work = batch_size * 3
    waves = ceil_div(work, max_pairs)
    full_splits = max(1, max_pairs // work)
    if full_splits < min_split_kv or waves > 2 or batch_size % 2:
        return 0
    # Keep the grid close to a full wave. Budget up to three short
    # tail walks for each spare pair per wave.
    spare = waves * max_pairs - work * full_splits
    if not (batch_size <= spare * 3 * waves and 8 * spare <= waves * max_pairs):
        return 0
    if batch_size * full_splits > waves * max_clusters:
        return 0
    # A high split count pays for a second tail on long walks, provided
    # there is room for the additional full and half-length chunks.
    if 8 <= full_splits <= 14 and max_seq_len >= 98304 and 2 * spare >= 3 * batch_size:
        return ceil_div(8 * full_splits, 7)
    return ceil_div(8 * full_splits, 7) if full_splits <= 2 else 0


def _plan_sm107_decode(
    batch_size: int,
    query_rows: int,
    kv_lora_rank: int,
    max_seq_len: int,
    min_split_kv: int,
    output_dtype: torch.dtype,
) -> _Sm107DecodePlan:
    """Choose the row tile, KV partitioning and partial storage together."""
    max_pairs = get_max_active_clusters(2)
    m_tile = _select_sm107_m_tile(
        batch_size, query_rows, max_seq_len, output_dtype, max_pairs
    )
    if m_tile == SM107_MLA_PAIR_M_TILE and query_rows > SM107_MLA_M_TILE:
        max_clusters = get_max_active_clusters(4)
        tail_splits = _sm107_pair_tail_splits(
            batch_size, query_rows, max_seq_len, min_split_kv, max_pairs, max_clusters
        )
        if tail_splits:
            # With one full-width walk only the final M128 needs scratch.
            staged_rows = SM107_MLA_PAIR_M_TILE * (1 if tail_splits == 2 else 3)
            size = batch_size * staged_rows * tail_splits * (kv_lora_rank + 1) * 4
            if size // 4 >= (1 << 31):
                raise ValueError("split-KV workspace exceeds the Int32 offset limit")
            return _Sm107DecodePlan(
                SM107_MLA_M_TILE,
                tail_splits,
                size,
                min(batch_size, max_clusters),
                False,
                True,
            )
    query_tiles = ceil_div(query_rows, m_tile)
    preferred_batches = 0
    max_blocks = 2 * max_pairs
    if m_tile == SM107_MLA_M_TILE:
        max_clusters = get_max_active_clusters(4)
        max_blocks = 4 * max_clusters
        if output_dtype == torch.float8_e4m3fn:
            min_split_kv, preferred_batches = _sm107_mixed_schedule(
                batch_size,
                query_tiles,
                max_seq_len,
                min_split_kv,
                max_pairs,
                max_clusters,
            )
    split_kv, workspace_size = _get_sm107_split_kv_and_workspace_size(
        batch_size,
        query_tiles,
        m_tile,
        kv_lora_rank,
        max_blocks,
        max_seq_len,
        min_split_kv,
    )
    # The pair specialization is selected by the existing reducer bucket.
    # Neither the batch nor the sequence length becomes a JIT key.
    partial_fp16 = (
        _FP16_PARTIALS
        and m_tile == SM107_MLA_PAIR_M_TILE
        and query_tiles > 1
        and split_kv > 8
    )
    if partial_fp16:
        workspace_size = (
            batch_size * query_tiles * m_tile * split_kv * (2 * kv_lora_rank + 4)
        )
    if split_kv == 2 and preferred_batches:
        workspace_size = workspace_size // batch_size * (batch_size - preferred_batches)
    return _Sm107DecodePlan(
        m_tile, split_kv, workspace_size, preferred_batches, partial_fp16, False
    )


@functools.cache
def _get_compiled_sm107_mla_kernel(
    page_size: int,
    num_heads: int,
    seq_len_q: int,
    is_var_seq: bool,
    causal_mask: bool,
    is_workspace_size_zero: bool,
    use_pdl: bool,
    use_fp16_softmax: bool,
    reducer_max_splits: int,
    output_dtype: torch.dtype,
    m_tile: int,
    partial_fp16: bool,
    pair_tail: bool,
) -> Callable:
    """Compile and cache SM107 FP8-input decode with FP8 or BF16 output.

    Returns a callable that accepts (q_latent, q_rope, c_latent, c_rope,
    page_table, o, lse, workspace (None when split_kv == 1), split_kv,
    preferred_batches, cache_seqs, block_split_kvs (None), softmax_scale, output_scale).
    Scalars must be pre-wrapped as Int32/Float32.
    """
    if m_tile not in (SM107_MLA_PAIR_M_TILE, SM107_MLA_M_TILE):
        raise ValueError(f"Unsupported SM107 packed tile height {m_tile}")
    # Static grids avoid a CLC round trip for split pairs and preserve
    # launch order when mixed grids assign the tail to spare pairs.
    use_clc = (
        is_workspace_size_zero
        or output_dtype != torch.float8_e4m3fn
        or (m_tile == SM107_MLA_M_TILE and reducer_max_splits > 8 and not pair_tail)
    )
    kernel_obj = Sm107MultiHeadLatentAttentionForwardFP8(
        acc_dtype=cutlass.Float32,
        lse_dtype=cutlass.Float32,
        mma_qk_tiler_mn=(SM107_MLA_M_TILE, 128),
        mma_pv_tiler_mn=(SM107_MLA_M_TILE, 256),
        max_active_clusters=_get_sm107_max_active_clusters(),
        page_size=page_size,
        # Retain the normalization base for small maximum increases to skip
        # PV rescaling. Keep the tighter bound of 16 for direct output,
        # including the mixed grid that can store its M256 tile directly.
        # The remaining split grids bound P by 256 (E4M3 max is 448).
        skip_correction_threshold=(
            4.0
            if is_workspace_size_zero or (pair_tail and reducer_max_splits <= 8)
            else 8.0
        ),
        # The grid always covers every logical item at launch.
        is_persistent=False,
        is_var_seq=is_var_seq,
        is_var_split_kv=False,
        num_heads=num_heads,
        seq_len_q=seq_len_q,
        is_causal=causal_mask,
        use_fp16_softmax=use_fp16_softmax,
        # Compile the pair body alone for M128. It also handles fallback
        # pairs inside a mixed M256 launch.
        use_clc=use_clc,
        partial_fp16=partial_fp16,
        force_branch="fallback" if m_tile == SM107_MLA_PAIR_M_TILE else "auto",
        pair_tail=pair_tail,
        reducer_max_splits=reducer_max_splits,
    )
    fp8 = cutlass.Float8E4M3FN
    sym_heads = cute.sym_int()
    sym_latent = cute.sym_int(divisibility=16)
    sym_seq_q = cute.sym_int()
    sym_rope = cute.sym_int(divisibility=16)
    sym_batch = cute.sym_int()
    sym_kv_batch = cute.sym_int()
    sym_seq_kv = cute.sym_int()
    sym_page_count = cute.sym_int()
    # Q is a last-dim slice of [B, S_q, H, D_qk]; KV of [pages, page, D].
    q_latent_fake = cute.runtime.make_fake_tensor(
        fp8,
        (sym_batch, sym_seq_q, sym_heads, sym_latent),
        stride=(cute.sym_int(), cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    q_rope_fake = cute.runtime.make_fake_tensor(
        fp8,
        (sym_batch, sym_seq_q, sym_heads, sym_rope),
        stride=(cute.sym_int(), cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    c_latent_fake = cute.runtime.make_fake_tensor(
        fp8,
        (sym_kv_batch, sym_seq_kv, sym_latent),
        stride=(cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    c_rope_fake = cute.runtime.make_fake_tensor(
        fp8,
        (sym_kv_batch, sym_seq_kv, sym_rope),
        stride=(cute.sym_int(), cute.sym_int(), 1),
        assumed_align=16,
    )
    page_table_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (sym_batch, sym_page_count),
        stride_order=(1, 0),
        assumed_align=4,
    )
    o_fake = cute.runtime.make_fake_compact_tensor(
        torch_to_cutlass_dtype(output_dtype),
        (sym_batch, sym_seq_q, sym_heads, sym_latent),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    lse_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32,
        (sym_batch, sym_seq_q, sym_heads),
        stride_order=(2, 1, 0),
        assumed_align=4,
    )
    workspace_fake = (
        None
        if is_workspace_size_zero
        else cute.runtime.make_fake_compact_tensor(
            cutlass.Int8, (cute.sym_int(),), assumed_align=32
        )
    )
    cache_seqs_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (sym_batch,), assumed_align=4
    )
    return cute.compile(
        kernel_obj,
        q_latent_fake,
        q_rope_fake,
        c_latent_fake,
        c_rope_fake,
        page_table_fake,
        o_fake,
        lse_fake,
        workspace_fake,
        Int32(1),  # split_kv placeholder
        Int32(0),  # preferred_batches
        cache_seqs_fake,
        None,  # block_split_kvs
        Float32(1.0),  # softmax_scale placeholder
        Float32(1.0),  # output_scale placeholder
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        use_pdl,
        options="--enable-tvm-ffi --opt-level 2 --gpu-arch=sm_107a",
    )


def _sm107_fp8_out_decode(
    *,
    q_latent: torch.Tensor,
    q_rope: torch.Tensor,
    c_latent: torch.Tensor,
    c_rope: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    workspace_buffer: torch.Tensor,
    out: torch.Tensor,
    page_size: int,
    max_seq_len: int,
    softmax_scale: float,
    output_scale: float,
    is_var_seq: bool,
    causal_mask: bool,
    window_left: int,
    enable_pdl: bool,
    return_lse: bool,
    causal_seqs: Optional[torch.Tensor],
    cp_world: int,
    cp_rank: int,
    local_visible_lens: Optional[torch.Tensor],
    min_split_kv: int,
    compute_capability: tuple[int, int],
):
    """Launch SM107 FP8-input decode with FP8 or BF16 output.

    The public wrapper selects this entry for FP8 output. Direct callers can
    also supply BF16 output, which retains its mixed M256 grid.
    """
    B, q_len, H, kv_lora_rank = q_latent.shape
    qk_rope_head_dim = q_rope.shape[-1]
    if compute_capability != (10, 7):
        raise ValueError(
            f"This FP8-input kernel is only supported on SM107, got sm_{compute_capability[0]}"
            f"{compute_capability[1]}"
        )
    if q_latent.dtype != torch.float8_e4m3fn:
        raise ValueError(f"SM107 decode requires FP8 E4M3 Q/KV, got {q_latent.dtype}")
    if window_left != -1 or cp_world != 1 or cp_rank != 0 or causal_seqs is not None:
        raise ValueError(
            "SM107 decode does not support sliding windows or decode context parallel"
        )
    if local_visible_lens is not None:
        raise ValueError("SM107 decode does not support local_visible_lens")
    if not Sm107MultiHeadLatentAttentionForwardFP8.can_implement(
        H,
        q_len,
        kv_lora_rank,
        qk_rope_head_dim,
        cutlass.Float8E4M3FN,
        torch_to_cutlass_dtype(out.dtype),
        page_size,
        is_var_seq,
        False,
        pack_q=True,
    ):
        raise ValueError(
            f"SM107 decode: unsupported configuration (q_len={q_len}, num_heads={H}, "
            f"kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim}, "
            f"page_size={page_size}, out_dtype={out.dtype}); needs "
            f"at most 4 {SM107_MLA_M_TILE}-row tiles of num_heads * q_len rows"
        )
    # The kernel packs rows q_tok * H + head of adjacent tokens into M tiles.
    if q_latent.stride(1) != H * q_latent.stride(2) or out.stride(1) != H * out.stride(
        2
    ):
        raise ValueError("SM107 decode requires adjacent query tokens in query and out")
    if out.shape != (B, q_len, H, kv_lora_rank) or not out.is_contiguous():
        raise ValueError(
            f"out must be contiguous {(B, q_len, H, kv_lora_rank)}, got "
            f"{tuple(out.shape)}"
        )

    m_tile, split_kv, workspace_size, preferred_batches, partial_fp16, pair_tail = (
        _plan_sm107_decode(
            B, q_len * H, kv_lora_rank, max_seq_len, min_split_kv, out.dtype
        )
    )
    assert (
        workspace_buffer.dtype == torch.int8
    ), f"workspace_buffer must be torch.int8, got {workspace_buffer.dtype}"
    assert workspace_buffer.numel() >= workspace_size, (
        f"workspace_buffer too small: {workspace_buffer.numel()} bytes, "
        f"need {workspace_size} bytes"
    )
    is_workspace_size_zero = workspace_size == 0
    compiled_kernel = _get_compiled_sm107_mla_kernel(
        page_size=page_size,
        num_heads=H,
        seq_len_q=q_len,
        is_var_seq=is_var_seq,
        causal_mask=causal_mask,
        is_workspace_size_zero=is_workspace_size_zero,
        use_pdl=enable_pdl,
        use_fp16_softmax=_SM107_FP16_SOFTMAX,
        reducer_max_splits=_get_reducer_max_splits(split_kv),
        output_dtype=out.dtype,
        m_tile=m_tile,
        partial_fp16=partial_fp16,
        pair_tail=pair_tail,
    )
    # The kernel always writes LSE; it is returned only when requested.
    lse = torch.empty((B, q_len, H), dtype=torch.float32, device=q_latent.device)
    cache_seqs = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)

    import tvm_ffi

    with tvm_ffi.use_torch_stream():
        compiled_kernel(
            q_latent,
            q_rope,
            c_latent,
            c_rope,
            block_tables,
            out,
            lse,
            None if is_workspace_size_zero else workspace_buffer[:workspace_size],
            Int32(split_kv),
            Int32(preferred_batches),
            cache_seqs,
            None,
            Float32(softmax_scale),
            Float32(output_scale),
        )
    if return_lse:
        return out, lse
    return out


def tokenspeed_mla_decode(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    workspace_buffer: torch.Tensor,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    softmax_scale: float,
    output_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
    is_var_seq: bool = True,
    causal_mask: bool = True,
    window_left: int = -1,
    enable_pdl: bool = False,
    return_lse: bool = False,  # also return log-sum-exp (DCP cross-rank merge)
    causal_seqs: Optional[
        torch.Tensor
    ] = None,  # per-request global causal bound; None = local (non-DCP)
    cp_world: int = 1,  # decode-context-parallel world size (1 = no DCP)
    cp_rank: int = 0,  # this rank's index in [0, cp_world)
    cp_interleave_size: int = 1,
    *,
    min_split_kv: int = 1,
    local_visible_lens: Optional[torch.Tensor] = None,
    block_split_kvs: Optional[torch.Tensor] = None,
    block_split_offsets: Optional[torch.Tensor] = None,
    block_split_tasks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CuTe DSL MLA decode kernel for SM100, SM103 and SM107.

    M128 kernels pack adjacent query/head rows when this uses fewer tiles than
    query folding. Equal tile counts, M64 kernels and token-gapped views keep
    folding. SM107 FP8 output packs queries into 128- or 256-row tiles.

    Parameters
    ----------
    query : torch.Tensor
        [B, q_len, H, D_qk] where D_qk = kv_lora_rank + qk_rope_head_dim
    kv_cache : torch.Tensor
        [num_pages, page_size, D_ckv + D_kpe] (3D) or [num_pages, 1, page_size, D_ckv + D_kpe] (4D)
    workspace_buffer : torch.Tensor
        Pre-allocated workspace buffer (uint8). Required size depends on batch size
        and split_kv (auto-computed from B, q_len, and number of SMs):

        - Formula: ``B * H * q_len * split_kv * (kv_lora_rank + 1) * 4`` bytes
          (0 when split_kv == 1, which happens when B >= num_SMs / 2)
        - The TokenSpeed runtime backend grows this buffer from the actual
          q_len before each decode launch.
        - Packed queries use ``B * M * ceil(H*q_len/M) * split_kv *
          (kv_lora_rank + 1) * 4`` bytes (zero for split_kv=1). M is 128
          except for SM107 mixed clusters, which use 256.
    kv_lora_rank : int
        Latent dimension (e.g. 512).
    qk_rope_head_dim : int
        RoPE dimension (e.g. 64).
    block_tables : torch.Tensor
        [B, max_pages] — page table indices.
    seq_lens : torch.Tensor
        [B] — per-request KV sequence lengths.
    max_seq_len : int
        Maximum sequence length across the batch.
    softmax_scale : float
        Scale factor for QK^T before softmax.
    output_scale : float
        Scale factor applied to the output.
    out : Optional[torch.Tensor]
        Pre-allocated output tensor [B, q_len, H, kv_lora_rank]. FP8 inputs
        write BF16 unless ``out`` is ``torch.float8_e4m3fn``: FP8 output runs
        the SM107 kernel in ``mla_decode_fp8_sm107.py``, which requires SM107,
        ``ceil(H * q_len / 256) <= 4`` and no sliding window, DCP or
        ``local_visible_lens``.
    is_var_seq : bool
        Whether the sequence length is variable.
        If True, the sequence length is variable.
        Otherwise,the sequence length is fixed for all the requests in the batch.
    causal_mask : bool
        Whether to enable causal masking in the CuTe DSL kernel.
        Supported by both the FP8 and FP16/BF16 kernel paths.
    window_left : int
        Sliding-window span, or -1 (default) for full history. When
        non-negative, query row ``i`` of the ``q_len`` block attends to keys
        ``[max(0, K - q_len - window_left + i), k_bound)`` -- the whole block
        plus ``window_left`` tokens of history, which is the mask a block
        drafter's ``sliding_attention`` layers declare. Must be ``>= q_len -
        1`` when non-negative -- the block's rows are at most that far apart,
        so the window still admits every pair and the mask matches a
        per-position ``|query_pos - key_pos| <= window_left``. A narrower
        window would no longer bound the distance between the block's own
        rows, and raises ``ValueError``. The window is part of the kernel cache key
        and folds away at compile time, so ``-1`` compiles and runs exactly the
        kernel it did before this argument existed.
    enable_pdl : bool
        When True, enables Programmatic Dependent Launch (PDL) on the
        underlying CuTe DSL decode kernel. Tokenspeed callers wire this from
        ``pdl_enabled()`` so ``--disable-pdl`` propagates through to the
        kernel binary; ``use_pdl`` is part of the kernel cache key.
    return_lse : bool
        Decode-context-parallel (DCP) support. When True, also return the
        per-(B, q_len, head) log-sum-exp so callers can merge the partial
        attention each rank computes over its KV slice into the full result.
        Default False keeps the original single-tensor return and emits no
        LSE code in the compiled kernel.
    causal_seqs : Optional[torch.Tensor]
        DCP support. Per-request *global* causal bound [B] (int32) -- the full
        context length, the SAME value on every rank. The kernel maps that global
        cutoff to the local prefix using ``cp_rank`` and
        ``cp_interleave_size``. Required when ``cp_world > 1``. ``None``
        (default, non-DCP) uses the local ``seq_lens``.
    cp_world : int
        DCP world size. ``1`` (default) is the non-DCP path and compiles to the
        original masking with no extra work. ``>1`` enables DCP
        global-coordinate causal masking (``causal_seqs`` is then required).
    cp_rank : int
        This rank's index in ``[0, cp_world)``. Must be 0 when
        ``cp_world == 1``.
    cp_interleave_size : int
        Number of consecutive global KV positions assigned to each DCP rank
        before ownership advances to the next rank. ``1`` is token-striped DCP;
        values greater than one are block-interleaved DCP.
    min_split_kv : int
        Minimum number of KV splits used by the decode kernel, in [1, 256].
        The effective value is capped to avoid creating empty partitions.
        Defaults to 1, which enables automatic split selection. For fixed
        lengths, Blackwell FP8 M128 may use spare workspace for extra splits
        to balance the last wave. This can change the FP8 rounding order.
        With per-request counts, it controls the planner's chunk budget and
        grid capacity; individual requests may use fewer splits.

    block_split_kvs : torch.Tensor, optional
        Contiguous int32 [B] per-request split counts on the query device,
        each in ``[1, the per-request split limit]``.
        They must be produced by ``tokenspeed_mla_decode_split_kvs`` with the
        same arguments (or retained slices of that plan).
        The limit is ``max(32, min_split_kv)`` (fewer when ``max_seq_len`` has
        fewer K tiles). A one-entry task map proves a single request has one
        split, so no workspace or reduction is used. A retained slice keeps
        its original task capacity and can still have several splits.
        Each request otherwise uses its own count. Values are not
        copied to the CPU for validation and may be updated in place between
        CUDA graph replays. FP8 E4M3, BF16 or FP16 Q/KV with ``is_var_seq``;
        FP8 output is unsupported. Supports ``local_visible_lens`` for
        compacted KVP/DCP pages; plan from local KV lengths and the gathered
        query-head count. Cannot be combined with sliding windows or
        interleaved context-parallel metadata. None
        splits every request ``split_kv`` ways.

    block_split_offsets : torch.Tensor, optional
        Contiguous int32 [B+1] exclusive offsets from the split planner, required
        with ``block_split_kvs``. The last entry is the total split count. Size
        workspace with ``tokenspeed_mla_decode_workspace_size`` for the original
        planning batch; slices of that batch may retain nonzero starting offsets.

    block_split_tasks : torch.Tensor, optional
        Contiguous int64 chunk map produced by the split planner, required with
        per-request counts. Reserve entries with
        ``tokenspeed_mla_decode_task_capacity`` for the original planning batch
        and query shape. Keep the full map when slicing counts and offsets.
        Query tiles sharing a chunk execute in adjacent clusters; padding
        entries are not read. The original uniform path requires no map.

    local_visible_lens : torch.Tensor, optional
        Contiguous int32 [B, q_len] tensor on the query device, supported with
        BF16 or FP8 E4M3 Q/KV.
        Each value is the exclusive visible prefix length in the compact local
        page table, overriding the inferred causal bound. Callers must provide
        0 <= local_visible_lens[b, q] <= seq_lens[b]; values are not copied to
        the CPU for validation. None retains the standard causal/noncausal mask.
        Page entries must preserve logical token order. Empty local rows return
        zero output and negative-infinity LSE (base 2), with or without split-KV.
        Lengths may be updated in place between CUDA graph replays; max_seq_len
        remains a positive capacity bound. Compaction and cross-rank merging
        belong to the caller. Cannot be combined with sliding windows or
        interleaved CP metadata.

    Returns
    -------
    torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        Output tensor [B, q_len, H, kv_lora_rank]. When ``return_lse=True``,
        returns ``(output, lse)`` with ``lse`` of shape [B, q_len, H] (fp32).
    """
    if type(min_split_kv) is not int or not 1 <= min_split_kv <= 256:
        raise ValueError("min_split_kv must be an integer in [1, 256]")
    supported_dtypes = {torch.float16, torch.bfloat16, torch.float8_e4m3fn}
    assert (
        query.dtype in supported_dtypes
    ), f"tokenspeed_mla_decode only supports {supported_dtypes}, got {query.dtype}"
    assert (
        kv_cache.dtype == query.dtype
    ), f"kv_cache dtype {kv_cache.dtype} must match query dtype {query.dtype}"
    B, q_len, H, D_qk = query.shape
    assert D_qk == kv_lora_rank + qk_rope_head_dim

    if local_visible_lens is not None:
        if query.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("local_visible_lens requires BF16 or FP8 E4M3 Q and KV")
        if window_left != -1 or cp_world != 1 or causal_seqs is not None:
            raise ValueError(
                "local_visible_lens cannot be combined with a sliding window "
                "or interleaved context-parallel metadata"
            )
        if (
            local_visible_lens.shape != (B, q_len)
            or local_visible_lens.dtype != torch.int32
            or local_visible_lens.device != query.device
            or not local_visible_lens.is_contiguous()
        ):
            raise ValueError(
                "local_visible_lens must be contiguous int32 [B, q_len] "
                "on the query device"
            )

    if block_split_kvs is not None:
        if out is not None and out.dtype == torch.float8_e4m3fn:
            raise ValueError("block_split_kvs requires BF16 or FP16 output")
        if not is_var_seq:
            raise ValueError("block_split_kvs requires is_var_seq=True")
        if window_left != -1 or cp_world != 1 or causal_seqs is not None:
            raise ValueError(
                "block_split_kvs cannot be combined with a sliding window "
                "or interleaved context-parallel metadata"
            )
        if (
            block_split_kvs.shape != (B,)
            or block_split_kvs.dtype != torch.int32
            or block_split_kvs.device != query.device
            or not block_split_kvs.is_contiguous()
        ):
            raise ValueError(
                "block_split_kvs must be contiguous int32 [B] on the query device"
            )
        if (
            block_split_offsets is None
            or block_split_offsets.shape != (B + 1,)
            or block_split_offsets.dtype != torch.int32
            or block_split_offsets.device != query.device
            or not block_split_offsets.is_contiguous()
        ):
            raise ValueError(
                "block_split_offsets must be contiguous int32 [B+1] on the query device"
            )
        if (
            block_split_tasks is None
            or block_split_tasks.ndim != 1
            or block_split_tasks.dtype != torch.int64
            or block_split_tasks.device != query.device
            or not block_split_tasks.is_contiguous()
            or block_split_tasks.numel() < B
        ):
            raise ValueError(
                "block_split_tasks must be contiguous int64 [capacity] on the query device"
            )
    elif block_split_offsets is not None or block_split_tasks is not None:
        raise ValueError(
            "block_split_offsets and block_split_tasks require block_split_kvs"
        )

    q_dtype = query.dtype

    # Handle 3D vs 4D kv_cache: normalize to 3D [num_pages, page_size, D_total]
    if kv_cache.dim() == 4:
        kv_cache = kv_cache.squeeze(1)
    page_size = kv_cache.shape[1]

    # Split query into latent and rope components — keep contiguous [B, q_len, H, D].
    # The kernel's __call__ reinterprets to [H, D, q_len, B] via zero-cost make_tensor.
    q_latent_k = query[..., :kv_lora_rank]
    q_rope_k = query[..., kv_lora_rank:]

    # KV cache slices — keep contiguous [num_pages, page_size, D].
    # The kernel reinterprets to [page_size, D, num_pages] internally.
    c_latent_k = kv_cache[:, :, :kv_lora_rank]
    c_rope_k = kv_cache[:, :, kv_lora_rank:]

    # Page table: [B, max_pages]: passed directly, kernel reinterprets.
    page_table_k = block_tables

    # Runtime validation (int comparisons only, negligible overhead)
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")
    if window_left < -1:
        raise ValueError(f"window_left must be -1 or non-negative, got {window_left}")
    if 0 <= window_left < q_len - 1:
        # The block's rows are at most q_len - 1 apart, so a window that wide
        # still admits every pair and "whole block plus window_left history"
        # agrees with the per-position mask |query_pos - key_pos| <=
        # window_left. Below it row 0 would keep seeing the block's last row
        # anyway; refuse rather than serve a wider mask than the caller asked
        # for.
        raise ValueError(
            f"window_left={window_left} leaves the {q_len}-wide query block's "
            "own rows further apart than the window; this kernel keeps the "
            "whole block visible, so the window would no longer bound the "
            f"distance between block rows. Use window_left >= {q_len - 1} "
            "(HF sliding_window >= the block width) or a per-position masked "
            "kernel."
        )
    if window_left >= 0:
        # No request can read past its own window, so the split heuristic sizes
        # itself from the window rather than from the longest cached sequence.
        max_seq_len = min(max_seq_len, window_left + q_len)
    is_fp8 = q_dtype == torch.float8_e4m3fn
    compute_capability = torch.cuda.get_device_capability(query.device)
    if out is not None and out.dtype == torch.float8_e4m3fn:
        return _sm107_fp8_out_decode(
            q_latent=q_latent_k,
            q_rope=q_rope_k,
            c_latent=c_latent_k,
            c_rope=c_rope_k,
            block_tables=block_tables,
            seq_lens=seq_lens,
            workspace_buffer=workspace_buffer,
            out=out,
            page_size=page_size,
            max_seq_len=max_seq_len,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            is_var_seq=is_var_seq,
            causal_mask=causal_mask,
            window_left=window_left,
            enable_pdl=enable_pdl,
            return_lse=return_lse,
            causal_seqs=causal_seqs,
            cp_world=cp_world,
            cp_rank=cp_rank,
            local_visible_lens=local_visible_lens,
            min_split_kv=min_split_kv,
            compute_capability=compute_capability,
        )
    # A flat view requires adjacent query tokens to continue the head rows.
    mma_qk_tiler_mn, fold_sq_factor, H_eff, q_len_eff, pack_q = _decode_query_layout(
        H,
        q_len,
        is_fp8=is_fp8,
        compute_capability=compute_capability,
        packable=query.stride(1) == H * query.stride(2)
        and (out is None or out.stride(1) == H * out.stride(2)),
    )

    # Cached split_kv and workspace_size computation
    max_active_blocks = get_num_sm(query.device)
    if block_split_kvs is not None:
        uniform_split = _get_split_kv(
            B,
            q_len_eff,
            max_active_blocks,
            max_seq_len,
            q_dtype,
            mma_qk_tiler_mn,
            min_split_kv,
        )
        split_kv = _per_request_split_kv_width(
            max_seq_len, mma_qk_tiler_mn, min_split_kv
        )
        # A slice retains its original task capacity and may still have several
        # splits even when its own uniform budget is one.
        if B == 1 and uniform_split == 1 and block_split_tasks.numel() == 1:
            split_kv = 1
        workspace_size = 0
        if split_kv > 1:
            slots = min(B * split_kv, B * uniform_split + B - 1)
            if block_split_tasks.numel() < slots:
                raise ValueError(f"block_split_tasks requires at least {slots} entries")
            bytes_per_slot = H_eff * q_len_eff * (kv_lora_rank + 1) * 4
            required = slots * bytes_per_slot
            assert (
                workspace_buffer.numel() >= required
            ), f"workspace_buffer too small: {workspace_buffer.numel()} bytes, need {required} bytes"
            # The compact schedule packs chunks into the grid's Y dimension,
            # which CUDA limits to 65535.
            chunks = min(
                B * split_kv,
                block_split_tasks.numel(),
                workspace_buffer.numel() // bytes_per_slot,
            )
            if chunks > 65535:
                raise ValueError(
                    f"per-request split schedule packs {chunks} chunks into the "
                    "launch grid's Y dimension, limited to 65535"
                )
            # The kernel uses the workspace capacity as its head stride. Keep
            # the full grid (including retained slices), but exclude unused
            # capacity reserved for larger batches from the partials' layout.
            workspace_size = chunks * bytes_per_slot
    else:
        # Only fixed lengths tell us how much work each wave actually does.
        # Extra splits are optional within the caller's existing buffer.
        if (
            is_fp8
            and compute_capability in ((10, 0), (10, 3))
            and mma_qk_tiler_mn[0] == 128
            and not is_var_seq
            and min_split_kv == 1
        ):
            bytes_per_split = B * q_len_eff * H_eff * (kv_lora_rank + 1) * 4
            min_split_kv = _blackwell_split_floor(
                B * q_len_eff,
                ceil_div(max_seq_len, mma_qk_tiler_mn[1]),
                get_max_active_clusters(2),
                workspace_buffer.numel() // bytes_per_split,
            )
        split_kv, workspace_size = _get_split_kv_and_workspace_size(
            B,
            q_len_eff,
            H_eff,
            kv_lora_rank,
            max_active_blocks,
            max_seq_len,
            q_dtype,
            mma_qk_tiler_mn,
            min_split_kv,
        )

    # Prepare workspace: slice of contiguous 1D buffer is already contiguous
    assert (
        workspace_buffer.dtype == torch.int8
    ), f"workspace_buffer must be torch.int8, got {workspace_buffer.dtype}"
    assert workspace_buffer.numel() >= workspace_size, (
        f"workspace_buffer too small: {workspace_buffer.numel()} bytes, "
        f"need {workspace_size} bytes"
    )
    is_workspace_size_zero = workspace_size == 0
    if is_workspace_size_zero:
        workspace_bytes = None
    else:
        workspace_bytes = workspace_buffer[:workspace_size]
    # Output buffer: contiguous [B, q_len, H, D].
    # Kernel reinterprets to [H, D, q_len, B] internally via zero-cost make_tensor.
    # FP8 kernel writes BF16 output for better downstream precision.
    out_dtype = torch.bfloat16 if q_dtype == torch.float8_e4m3fn else q_dtype
    if out is not None:
        o_k = out
    else:
        o_k = torch.empty(
            (B, q_len, H, kv_lora_rank), dtype=out_dtype, device=query.device
        )

    # cache_seqs: per-batch sequence lengths (skip .to() if already int32)
    cache_seqs = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
    # cp_world is the DCP world size; reject non-positive values up front. Otherwise
    # cp_world=0 slips past the cp_rank check below (max(cp_world, 1) == 1) and reaches
    # the kernel, which treats cp_world != 1 as DCP and divides the causal bound by
    # self.cp_world -> div-by-zero / nonsensical local bounds deep in JIT.
    if cp_world < 1:
        raise ValueError(f"cp_world must be >= 1, got cp_world={cp_world}")
    if cp_interleave_size < 1:
        raise ValueError(
            "cp_interleave_size must be >= 1, got "
            f"cp_interleave_size={cp_interleave_size}"
        )
    # DCP (strided global-coordinate causal masking) is implemented on the fp8
    # decode kernel only; the fp16 kernel masks against the local cache length.
    is_fp8 = q_dtype == torch.float8_e4m3fn
    if not is_fp8 and (cp_world > 1 or causal_seqs is not None):
        raise ValueError(
            "decode-context-parallel (cp_world > 1 / causal_seqs) is only supported "
            f"on the fp8 decode path, got query dtype {q_dtype}"
        )
    # causal_seqs is mandatory for DCP: the kernel divides the causal bound by
    # cp_world, so falling back to the rank-local cache_seqs here would mask each
    # rank to ~1/cp_world of its slice and produce a wrong partial. Require the
    # caller to pass the global bound explicitly rather than fail silently.
    if cp_world > 1 and causal_seqs is None:
        raise ValueError(
            "causal_seqs (per-request global causal bound) is required when "
            f"cp_world > 1, got cp_world={cp_world} and causal_seqs=None"
        )
    if not 0 <= cp_rank < max(cp_world, 1):
        raise ValueError(
            f"cp_rank must be in [0, cp_world), got cp_rank={cp_rank} "
            f"cp_world={cp_world}"
        )

    if causal_seqs is None:
        causal_seqs_dev = cache_seqs
    else:
        causal_seqs_dev = (
            causal_seqs
            if causal_seqs.dtype == torch.int32
            else causal_seqs.to(torch.int32)
        )

    is_var_split_kv = block_split_kvs is not None
    # FP8: keep the row max while it grows by <= 8 log2 units (P <= 256 < 448).
    skip_correction_threshold = 8.0 if is_fp8 else 0.0

    # For fixed-length input, set is_persistent to True; otherwise, set to False.
    is_persistent = not is_var_seq

    # Validate configuration (cached, negligible overhead after first call)
    _check_can_implement(
        torch_dtype=q_dtype,
        page_size=page_size,
        num_heads=H,
        seq_len_q=q_len,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        is_persistent=is_persistent,
        is_var_seq=is_var_seq,
        is_var_split_kv=is_var_split_kv,
        compute_capability=compute_capability,
    )

    # Get compiled kernel (cached after first compile)
    # Note: when is_workspace_size_zero is True, workspace_bytes is None and it will launch one kernel without workspace.
    # Otherwise, workspace_bytes is not None and it will launch two kernels.
    compiled_kernel = _get_compiled_mla_kernel(
        torch_dtype=q_dtype,
        page_size=page_size,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        is_persistent=is_persistent,
        is_var_seq=is_var_seq,
        is_var_split_kv=is_var_split_kv,
        skip_correction_threshold=skip_correction_threshold,
        is_workspace_size_zero=is_workspace_size_zero,
        fold_sq_factor=fold_sq_factor,
        causal_mask=causal_mask,
        num_heads=H,
        seq_len_q=q_len,
        window_left=window_left,
        cp_world=cp_world,
        cp_rank=cp_rank,
        cp_interleave_size=cp_interleave_size,
        use_pdl=enable_pdl,
        return_lse=return_lse,
        compute_capability=compute_capability,
        reducer_d_tiles=(
            _get_reducer_d_tiles(B, q_len, H, max_active_blocks, split_kv)
            if is_fp8
            else 1
        ),
        # reducer capacity: the power of two covering split_kv, which already
        # includes min_split_kv (part of the compile cache key)
        reducer_max_splits=_get_reducer_max_splits(split_kv) if is_fp8 else 256,
        pack_q=pack_q,
        has_local_visible_lens=local_visible_lens is not None,
        partial_fp16=_FP16_PARTIALS,
    )

    # DCP: allocate real LSE tensor when return_lse=True (DCP path). torch.zeros
    # (not empty) so any kernel-unwritten positions are a known value, not garbage.
    if return_lse:
        lse_real = torch.zeros((B, q_len, H), dtype=torch.float32, device=query.device)
    else:
        lse_real = None

    # TVM FFI env stream must be set to PyTorch's current stream so the kernel
    # runs on the same stream as upstream PyTorch ops. CuTe tensors flow through
    # __tvm_ffi_object__ which does NOT auto-infer PyTorch's current stream;
    # use_torch_stream() binds it explicitly. Symmetric with mla_prefill.py.
    import tvm_ffi

    call_args = [
        q_latent_k,
        q_rope_k,
        c_latent_k,
        c_rope_k,
        page_table_k,
        o_k,
        lse_real,
        workspace_bytes,
        Int32(split_kv),
        cache_seqs,
    ]
    # DCP: the per-request global causal bound is an fp8-decode-kernel-only
    # argument; the fp16 kernel masks against the local cache length.
    if is_fp8:
        call_args.append(causal_seqs_dev)
    call_args += [
        block_split_kvs,
        Float32(softmax_scale),
        Float32(output_scale),
    ]
    call_args.extend((local_visible_lens, block_split_offsets, block_split_tasks))

    with tvm_ffi.use_torch_stream():
        compiled_kernel(*call_args)

    # DCP: return (o, lse) tuple when LSE was requested.
    o_result = out if out is not None else o_k
    if return_lse:
        return o_result, lse_real
    return o_result
