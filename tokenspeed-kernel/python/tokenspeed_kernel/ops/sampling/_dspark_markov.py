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

"""Workspace types shared by sampling dispatch and DSpark Markov kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch

_DSPARK_MARKOV_BLOCK_V: int = 2048
_DSPARK_MARKOV_DIRECT_BLOCK_V: int = 2048

__all__ = [
    "DsparkMarkovSampleWorkspace",
    "dspark_markov_sample_workspace",
]


@dataclass(frozen=True)
class DsparkMarkovSampleWorkspace:
    """Static batch-sized buffers for sampled DSpark Markov generation.

    Attributes:
        markov_embed: Per-row Markov bigram embedding rows ``(max_rows, rank)``.
        probs: FP32 proposal probability buffer ``(max_rows, vocab_size)``.
        partial_max: Per-block softmax max reductions ``(max_rows, block_p)``.
        partial_sum: Per-block softmax sum reductions ``(max_rows, block_p)``.
        partial_idx: Per-block argmax token indices ``(max_rows, block_p)``.
        temperatures: Gathered FP32 request temperatures ``(max_rows,)``.
        top_ks: Gathered int32 request top-k limits ``(max_rows,)``.
        top_ps: Gathered FP32 request top-p limits ``(max_rows,)``.
        seeds: Gathered int64 request RNG seeds ``(max_rows,)``.
        vocab_size: Active vocabulary width covered by the workspace.
        rank: Markov bigram embedding rank dimension.
        block_size_v: Vocabulary columns reduced per stage-1 block.
        block_p: Power-of-two padded block count for stage-2 reduction.
        draw_stats: Optional per-block maximum, mass and first maximum ID
            for direct recording. The ordinary scatter reuses the softmax
            partials after normalization.
        any_filtered: Optional scalar ``torch.bool`` device flag set during
            step-0 metadata gather when any row requires Top-K/Top-P filtering.
    """

    markov_embed: torch.Tensor
    probs: torch.Tensor
    partial_max: torch.Tensor
    partial_sum: torch.Tensor
    partial_idx: torch.Tensor
    temperatures: torch.Tensor
    top_ks: torch.Tensor
    top_ps: torch.Tensor
    seeds: torch.Tensor
    vocab_size: int
    rank: int
    block_size_v: int
    block_p: int
    draw_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    any_filtered: torch.Tensor | None = None


def dspark_markov_sample_workspace(
    *,
    max_rows: int,
    vocab_size: int,
    rank: int,
    embed_dtype: torch.dtype,
    device: torch.device | str,
    # Keep ordinary scatter for callers of the original public allocator.
    # Direct recording requires a filter that skips the same rows as softmax.
    record_uncut_rows: bool = False,
) -> DsparkMarkovSampleWorkspace:
    """Allocate persistent CUDA-graph-safe workspace for sampled DSpark.

    Args:
        max_rows: Maximum batch rows the workspace will serve.
        vocab_size: Active vocabulary size (must be positive).
        rank: Markov bigram embedding rank dimension (must be positive).
        embed_dtype: Storage dtype of the Markov embedding rows.
        device: Target device for all workspace buffers.
        record_uncut_rows: Allocate separate draw statistics when softmax
            records greedy and unfiltered proposals before filtering.

    Returns:
        An allocated ``DsparkMarkovSampleWorkspace`` with fixed buffer
        addresses suitable for CUDA graph capture.
    """
    if max_rows < 0 or vocab_size <= 0 or rank <= 0:
        raise ValueError(
            "dspark_markov_sample_workspace requires max_rows >= 0, vocab_size > 0, "
            f"rank > 0; got {max_rows=} {vocab_size=} {rank=}"
        )
    # Keep 2048-column tiles across both paths: on vectorized BF16/FP32 loads
    # this keeps stage-1/stage-2 register usage low (high occupancy at
    # num_warps=4) and minimizes the winning-tile scan in token selection.
    block_size_v = (
        _DSPARK_MARKOV_DIRECT_BLOCK_V if record_uncut_rows else _DSPARK_MARKOV_BLOCK_V
    )
    num_blocks = (vocab_size + block_size_v - 1) // block_size_v
    block_p = 1 << (num_blocks - 1).bit_length()
    # Stage 2 reads all softmax partials in every tile. A tile cannot
    # overwrite even its own partial until its peers have finished reading.
    draw_stats = None
    any_filtered = None
    if record_uncut_rows:
        shape = (max_rows, block_p)
        draw_stats = (
            torch.empty(shape, dtype=torch.float32, device=device),
            torch.empty(shape, dtype=torch.float32, device=device),
            torch.empty(shape, dtype=torch.int32, device=device),
        )
        any_filtered = torch.empty((), dtype=torch.bool, device=device)
    return DsparkMarkovSampleWorkspace(
        markov_embed=torch.empty((max_rows, rank), dtype=embed_dtype, device=device),
        probs=torch.empty((max_rows, vocab_size), dtype=torch.float32, device=device),
        partial_max=torch.empty(
            (max_rows, block_p), dtype=torch.float32, device=device
        ),
        partial_sum=torch.empty(
            (max_rows, block_p), dtype=torch.float32, device=device
        ),
        partial_idx=torch.empty((max_rows, block_p), dtype=torch.int32, device=device),
        temperatures=torch.empty((max_rows,), dtype=torch.float32, device=device),
        top_ks=torch.empty((max_rows,), dtype=torch.int32, device=device),
        top_ps=torch.empty((max_rows,), dtype=torch.float32, device=device),
        seeds=torch.empty((max_rows,), dtype=torch.int64, device=device),
        vocab_size=vocab_size,
        rank=rank,
        block_size_v=block_size_v,
        block_p=block_p,
        draw_stats=draw_stats,
        any_filtered=any_filtered,
    )
