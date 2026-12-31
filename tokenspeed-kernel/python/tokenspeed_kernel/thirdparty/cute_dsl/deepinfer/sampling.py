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

"""Deterministic multi-CTA Split-V CuTe DSL sampling on Hopper and Blackwell.

Only vocabulary size and verification mode are static. Split count depends
strictly on vocabulary size (never batch size) for exact rl-bitwise invariance.
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Boolean, Float32, Int32, Int64, Uint32
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._draw import draw_or_verify
from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer._filter import (
    THREADS,
    norm_chunk,
    radix_hist_chunk,
    radix_reduce,
    retained_chunk,
    write_totals_chunk,
)

# Static Split-V chunk size (in 8192-element tiles, i.e. 16384 columns/split)
# and digit-0 privatized shared-memory histogram copies (16 KiB smem).
# Strictly independent of batch size so rl-bitwise invariance holds exactly.
_CHUNK_TILES = 2
_DIGIT0_PRIV_COPIES = 2


def _split_geometry(
    vocab: int, chunk_tiles: int = _CHUNK_TILES
) -> tuple[int, int, int, int]:
    """Return static (num_splits, groups, slots, hist_width) from vocab alone."""
    total_tiles = (vocab + 8191) // 8192
    num_splits = (total_tiles + chunk_tiles - 1) // chunk_tiles
    groups = 2048 if vocab >= 8192 else max(2048, 1 << (vocab - 1).bit_length())
    slots = 1 << ((vocab - 1) // groups).bit_length()
    hist_width = max(2048, groups)
    return num_splits, groups, slots, hist_width


def _row_tile_limit(num_splits: int, hist_width: int) -> int:
    """Cap ephemeral per-call workspace at ~320 MiB while keeping serving 1-shot."""
    per_row_bytes = num_splits * hist_width * 8
    return max(1, min(2048, (320 * 1024 * 1024) // max(per_row_bytes, 1)))


@cute.jit
def _launch(
    logits: cute.Tensor,
    temperatures: cute.Tensor,
    top_ps: cute.Tensor,
    top_ks: cute.Tensor,
    max_gaps: cute.Tensor,
    seeds: cute.Tensor,
    positions: cute.Tensor,
    draft_probs,
    draft_ids,
    verify,
    probs: cute.Tensor,
    ids: cute.Tensor,
    accepted,
    chunk_f32: cute.Tensor,
    chunk_u32: cute.Tensor,
    row_f32: cute.Tensor,
    row_u32: cute.Tensor,
    hist_c: cute.Tensor,
    hist_m: cute.Tensor,
    row_offset: Int32,
    chunk_rows: Int32,
    eos: Int32,
    chunk_tiles: cutlass.Constexpr,
    priv_copies: cutlass.Constexpr,
    stream: CUstream,
):
    vocab = cutlass.const_expr(logits.shape[1])
    total_tiles = cutlass.const_expr((vocab + 8191) // 8192)
    num_splits = cutlass.const_expr((total_tiles + chunk_tiles - 1) // chunk_tiles)
    groups = cutlass.const_expr(
        2048 if vocab >= 8192 else max(2048, 1 << (vocab - 1).bit_length())
    )
    slots = cutlass.const_expr(1 << ((vocab - 1) // groups).bit_length())
    hist_width = cutlass.const_expr(max(2048, groups))

    block = (THREADS, 1, 1)
    grid_split = (chunk_rows, num_splits, 1)
    grid_row = (chunk_rows, 1, 1)

    norm_chunk(
        logits,
        temperatures,
        chunk_f32,
        row_offset,
        vocab,
        num_splits,
        chunk_tiles,
    ).launch(grid=grid_split, block=block, stream=stream)

    for digit in cutlass.range_constexpr(3):
        radix_hist_chunk(
            logits,
            temperatures,
            top_ps,
            top_ks,
            max_gaps,
            chunk_f32,
            chunk_u32,
            row_f32,
            row_u32,
            hist_c,
            hist_m,
            row_offset,
            vocab,
            num_splits,
            chunk_tiles,
            hist_width,
            digit,
            priv_copies,
        ).launch(grid=grid_split, block=block, stream=stream)

        radix_reduce(
            max_gaps,
            chunk_f32,
            chunk_u32,
            row_f32,
            row_u32,
            hist_c,
            hist_m,
            row_offset,
            vocab,
            num_splits,
            hist_width,
            digit,
        ).launch(grid=grid_row, block=block, stream=stream)

    retained_chunk(
        logits,
        chunk_f32,
        chunk_u32,
        row_f32,
        row_u32,
        row_offset,
        vocab,
        num_splits,
        chunk_tiles,
    ).launch(grid=grid_split, block=block, stream=stream)

    write_totals_chunk(
        logits,
        probs,
        draft_probs,
        verify,
        chunk_f32,
        chunk_u32,
        row_f32,
        row_u32,
        hist_c,
        hist_m if verify is not None else None,
        row_offset,
        eos,
        vocab,
        num_splits,
        chunk_tiles,
        groups,
        hist_width,
    ).launch(grid=grid_split, block=block, stream=stream)

    draw_or_verify(
        probs,
        seeds,
        positions,
        draft_probs,
        draft_ids,
        verify,
        row_u32,
        hist_c,
        hist_m if verify is not None else None,
        ids,
        accepted,
        row_offset,
        eos,
        num_splits,
        groups,
        slots,
        hist_width,
    ).launch(grid=grid_row, block=block, stream=stream)


@cache
def compile_sampling(device, vocab, verify):
    total_rows = cute.sym_int()
    scratch_rows = cute.sym_int()
    num_splits, _, _, hist_width = _split_geometry(vocab, _CHUNK_TILES)

    def vector(dtype):
        return cute.runtime.make_fake_tensor(
            dtype, (total_rows,), (1,), assumed_align=max(dtype.width // 8, 1)
        )

    matrix = cute.runtime.make_fake_tensor(
        Float32,
        (total_rows, vocab),
        (vocab, 1),
        assumed_align=16 if vocab % 8192 == 0 else 4,
    )
    chunk_f32 = cute.runtime.make_fake_tensor(
        Float32,
        (scratch_rows, 4 * num_splits),
        (4 * num_splits, 1),
        assumed_align=16,
    )
    chunk_u32 = cute.runtime.make_fake_tensor(
        Uint32,
        (scratch_rows, 3 * num_splits),
        (3 * num_splits, 1),
        assumed_align=4,
    )
    row_f32 = cute.runtime.make_fake_tensor(
        Float32, (scratch_rows, 6), (6, 1), assumed_align=4
    )
    row_u32 = cute.runtime.make_fake_tensor(
        Uint32, (scratch_rows, 8), (8, 1), assumed_align=16
    )
    hist_3d = cute.runtime.make_fake_tensor(
        Uint32,
        (scratch_rows, num_splits, hist_width),
        (num_splits * hist_width, hist_width, 1),
        assumed_align=16,
    )
    flag = vector(Boolean)
    token = vector(Int32)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(
            _launch,
            matrix,
            vector(Float32),
            vector(Float32),
            token,
            vector(Float32),
            vector(Int64),
            vector(Int64),
            matrix if verify else None,
            token if verify else None,
            flag if verify else None,
            matrix,
            token,
            flag if verify else None,
            chunk_f32,
            chunk_u32,
            row_f32,
            row_u32,
            hist_3d,
            hist_3d,
            Int32(0),
            Int32(0),
            Int32(0),
            _CHUNK_TILES,
            _DIGIT0_PRIV_COPIES,
            stream,
            options="--enable-tvm-ffi",
        )


def cute_dsl_deepinfer_sample(
    logits,
    temperatures,
    top_ps,
    top_ks,
    seeds,
    positions,
    *,
    draft_probs,
    draft_ids,
    verify,
    eos_token_id,
    max_gaps=None,
):
    """Return int32 token IDs, FP32 probabilities and optional acceptance.

    CuTe checks tensor geometry and types against the compiled signature.
    Active verification requires a positive integer weight at the proposed ID
    and normalized, finite, nonnegative draft probabilities. Both quantized
    row totals must be at most 3,000,000,000 for the signed pairing products.
    Ordinary and bonus rows never read a candidate. Optional FP32
    ``max_gaps`` bounds the logit gap per row for Min-P.
    """
    if (draft_probs is None) != (verify is None) or (draft_ids is None) != (
        verify is None
    ):
        raise ValueError("draft_probs, draft_ids and verify must be supplied together")
    rows, vocab = logits.shape
    if not 0 <= eos_token_id < vocab:
        raise ValueError("EOS must be in the output vocabulary")
    if vocab % 8192 == 0 and any(
        matrix is not None and matrix.data_ptr() % 16
        for matrix in (logits, draft_probs)
    ):
        raise ValueError("DeepInfer vector loads require 16-byte aligned rows")
    ids = logits.new_empty(rows, dtype=torch.int32)
    probs = torch.empty_like(logits)
    accepted = torch.empty_like(verify) if verify is not None else None
    if rows:
        compiled = compile_sampling(logits.device.index, vocab, verify is not None)
        if max_gaps is None:
            max_gaps = torch.full_like(temperatures, float("inf"))
        num_splits, _, _, hist_width = _split_geometry(vocab, _CHUNK_TILES)
        row_tile = _row_tile_limit(num_splits, hist_width)
        scratch_rows = min(rows, row_tile)
        device = logits.device
        chunk_f32 = torch.empty(
            (scratch_rows, 4 * num_splits), dtype=torch.float32, device=device
        )
        chunk_u32 = torch.empty(
            (scratch_rows, 3 * num_splits), dtype=torch.uint32, device=device
        )
        row_f32 = torch.empty((scratch_rows, 6), dtype=torch.float32, device=device)
        row_u32 = torch.empty((scratch_rows, 8), dtype=torch.uint32, device=device)
        hist_c = torch.empty(
            (scratch_rows, num_splits, hist_width), dtype=torch.uint32, device=device
        )
        hist_m = torch.empty(
            (scratch_rows, num_splits, hist_width), dtype=torch.uint32, device=device
        )
        for row_offset in range(0, rows, row_tile):
            chunk_rows = min(row_tile, rows - row_offset)
            compiled(
                logits,
                temperatures,
                top_ps,
                top_ks,
                max_gaps,
                seeds,
                positions,
                draft_probs,
                draft_ids,
                verify,
                probs,
                ids,
                accepted,
                chunk_f32,
                chunk_u32,
                row_f32,
                row_u32,
                hist_c,
                hist_m,
                row_offset,
                chunk_rows,
                eos_token_id,
            )
    return ids, probs, accepted
