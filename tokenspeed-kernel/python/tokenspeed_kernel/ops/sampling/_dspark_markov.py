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

__all__ = [
    "DsparkMarkovSampleWorkspace",
    "dspark_markov_sample_workspace",
    "dspark_markov_sample_workspace_recording_uncut",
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
        mass_sum: Per-block probability mass of each row's recorded law
            ``(max_rows, block_p)``, which the step draw reads.
        mass_max: Per-block largest recorded probability
            ``(max_rows, block_p)``.
        mass_idx: Per-block lowest index holding that probability
            ``(max_rows, block_p)``.
        temperatures: Gathered FP32 request temperatures ``(max_rows,)``.
        top_ks: Gathered int32 request top-k limits ``(max_rows,)``.
        top_ps: Gathered FP32 request top-p limits ``(max_rows,)``.
        seeds: Gathered int64 request RNG seeds ``(max_rows,)``.
        vocab_size: Active vocabulary width covered by the workspace.
        rank: Markov bigram embedding rank dimension.
        block_size_v: Vocabulary columns reduced per stage-1 block.
        block_p: Power-of-two padded block count for stage-2 reduction.
        record_uncut_rows: Whether the Top-K/Top-P renorm run between the
            softmax and the scatter neither reads nor writes greedy rows and
            rows that cut nothing (top-k above ``FUSED_TOPK_TOPP_MAX_K`` with
            top-p of at least 1), as the fused renorm's in-place skip mode
            does. The softmax then writes those rows straight into the
            proposal table along with their draw statistics, and the scatter
            skips them.
    """

    markov_embed: torch.Tensor
    probs: torch.Tensor
    partial_max: torch.Tensor
    partial_sum: torch.Tensor
    partial_idx: torch.Tensor
    mass_sum: torch.Tensor
    mass_max: torch.Tensor
    mass_idx: torch.Tensor
    temperatures: torch.Tensor
    top_ks: torch.Tensor
    top_ps: torch.Tensor
    seeds: torch.Tensor
    vocab_size: int
    rank: int
    block_size_v: int
    block_p: int
    record_uncut_rows: bool


def _allocate_dspark_markov_sample_workspace(
    *,
    max_rows: int,
    vocab_size: int,
    rank: int,
    embed_dtype: torch.dtype,
    device: torch.device | str,
    record_uncut_rows: bool,
) -> DsparkMarkovSampleWorkspace:
    """Allocate a ``DsparkMarkovSampleWorkspace`` for the chosen recording mode.

    Args:
        max_rows: Maximum batch rows the workspace will serve.
        vocab_size: Active vocabulary size (must be positive).
        rank: Markov bigram embedding rank dimension (must be positive).
        embed_dtype: Storage dtype of the Markov embedding rows.
        device: Target device for all workspace buffers.
        record_uncut_rows: Whether the softmax records greedy and uncut rows
            directly into ``draft_probs``.

    Returns:
        An allocated ``DsparkMarkovSampleWorkspace`` with fixed buffer
        addresses suitable for CUDA graph capture.
    """
    if max_rows < 0 or vocab_size <= 0 or rank <= 0:
        raise ValueError(
            "dspark_markov_sample_workspace requires max_rows >= 0, vocab_size > 0, "
            f"rank > 0; got {max_rows=} {vocab_size=} {rank=}"
        )
    num_blocks = (vocab_size + _DSPARK_MARKOV_BLOCK_V - 1) // _DSPARK_MARKOV_BLOCK_V
    block_p = 1 << (num_blocks - 1).bit_length()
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
        mass_sum=torch.empty((max_rows, block_p), dtype=torch.float32, device=device),
        mass_max=torch.empty((max_rows, block_p), dtype=torch.float32, device=device),
        mass_idx=torch.empty((max_rows, block_p), dtype=torch.int32, device=device),
        temperatures=torch.empty((max_rows,), dtype=torch.float32, device=device),
        top_ks=torch.empty((max_rows,), dtype=torch.int32, device=device),
        top_ps=torch.empty((max_rows,), dtype=torch.float32, device=device),
        seeds=torch.empty((max_rows,), dtype=torch.int64, device=device),
        vocab_size=vocab_size,
        rank=rank,
        block_size_v=_DSPARK_MARKOV_BLOCK_V,
        block_p=block_p,
        record_uncut_rows=record_uncut_rows,
    )


def dspark_markov_sample_workspace(
    *,
    max_rows: int,
    vocab_size: int,
    rank: int,
    embed_dtype: torch.dtype,
    device: torch.device | str,
) -> DsparkMarkovSampleWorkspace:
    """Allocate persistent CUDA-graph-safe workspace for sampled DSpark.

    Every row of :func:`dspark_markov_softmax` lands in ``workspace.probs``.

    Args:
        max_rows: Maximum batch rows the workspace will serve.
        vocab_size: Active vocabulary size (must be positive).
        rank: Markov bigram embedding rank dimension (must be positive).
        embed_dtype: Storage dtype of the Markov embedding rows.
        device: Target device for all workspace buffers.

    Returns:
        An allocated ``DsparkMarkovSampleWorkspace`` with fixed buffer
        addresses suitable for CUDA graph capture.
    """
    return _allocate_dspark_markov_sample_workspace(
        max_rows=max_rows,
        vocab_size=vocab_size,
        rank=rank,
        embed_dtype=embed_dtype,
        device=device,
        record_uncut_rows=False,
    )


def dspark_markov_sample_workspace_recording_uncut(
    *,
    max_rows: int,
    vocab_size: int,
    rank: int,
    embed_dtype: torch.dtype,
    device: torch.device | str,
) -> DsparkMarkovSampleWorkspace:
    """Allocate sampled DSpark workspace that records uncut rows directly.

    Pair this workspace with :func:`dspark_markov_softmax_recording_uncut` and
    a renorm that leaves greedy and uncut rows untouched.

    Args:
        max_rows: Maximum batch rows the workspace will serve.
        vocab_size: Active vocabulary size (must be positive).
        rank: Markov bigram embedding rank dimension (must be positive).
        embed_dtype: Storage dtype of the Markov embedding rows.
        device: Target device for all workspace buffers.

    Returns:
        An allocated ``DsparkMarkovSampleWorkspace`` with
        ``record_uncut_rows=True`` and fixed buffer addresses suitable for
        CUDA graph capture.
    """
    return _allocate_dspark_markov_sample_workspace(
        max_rows=max_rows,
        vocab_size=vocab_size,
        rank=rank,
        embed_dtype=embed_dtype,
        device=device,
        record_uncut_rows=True,
    )
