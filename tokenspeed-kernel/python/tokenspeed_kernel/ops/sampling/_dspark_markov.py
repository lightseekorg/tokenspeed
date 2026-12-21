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

from dataclasses import dataclass, field

import torch

_DSPARK_MARKOV_BLOCK_V: int = 2048

__all__ = [
    "DsparkMarkovSampleWorkspace",
    "dspark_markov_sample_workspace",
    "dspark_markov_uses_cuda_mm",
]


def dspark_markov_uses_cuda_mm(
    device: torch.device | str, embed_dtype: torch.dtype
) -> bool:
    """Return whether stage-1 DSpark Markov uses CUDA ``torch.mm``.

    Args:
        device: Target execution device for the DSpark Markov kernels.
        embed_dtype: Storage dtype of the Markov bigram embeddings.

    Returns:
        ``True`` for NVIDIA CUDA with BF16/FP16 embeddings, ``False`` for
        ROCm, FP32, or non-CUDA devices using the Triton-dot fallback.
    """
    return (
        torch.device(device).type == "cuda"
        and torch.version.hip is None
        and embed_dtype in (torch.bfloat16, torch.float16)
    )


@dataclass(frozen=True)
class DsparkMarkovSampleWorkspace:
    """Static batch-sized buffers for sampled DSpark Markov generation.

    Attributes:
        markov_embed: Per-row Markov bigram embedding rows ``(max_rows, rank)``.
        probs: FP32 proposal probability buffer ``(max_rows, vocab_size)``.
        partial_max: Per-block softmax max reductions ``(max_rows, block_p)``.
        partial_sum: Per-block softmax sum reductions ``(max_rows, block_p)``.
        partial_idx: Per-block argmax token indices ``(max_rows, block_p)``.
        row_max: Per-row global softmax maximum ``(max_rows,)``.
        row_inv_sum: Per-row reciprocal softmax denominator ``(max_rows,)``.
        row_win_idx: Per-row global greedy argmax token index ``(max_rows,)``.
        temperatures: Gathered FP32 request temperatures ``(max_rows,)``.
        top_ks: Gathered int32 request top-k limits ``(max_rows,)``.
        top_ps: Gathered FP32 request top-p limits ``(max_rows,)``.
        seeds: Gathered int64 request RNG seeds ``(max_rows,)``.
        vocab_size: Active vocabulary width covered by the workspace.
        rank: Markov bigram embedding rank dimension.
        block_size_v: Vocabulary columns reduced per stage-1 block.
        block_p: Power-of-two padded block count for per-row reduction and
            sampling.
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
    row_max: torch.Tensor = field(init=False)
    row_inv_sum: torch.Tensor = field(init=False)
    row_win_idx: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        max_rows = self.probs.shape[0]
        device = self.probs.device
        object.__setattr__(
            self,
            "row_max",
            torch.empty((max_rows,), dtype=torch.float32, device=device),
        )
        object.__setattr__(
            self,
            "row_inv_sum",
            torch.empty((max_rows,), dtype=torch.float32, device=device),
        )
        object.__setattr__(
            self,
            "row_win_idx",
            torch.empty((max_rows,), dtype=torch.int32, device=device),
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
    if max_rows < 0 or vocab_size <= 0 or rank <= 0:
        raise ValueError(
            "dspark_markov_sample_workspace requires max_rows >= 0, vocab_size > 0, "
            f"rank > 0; got {max_rows=} {vocab_size=} {rank=}"
        )
    block_size_v = _DSPARK_MARKOV_BLOCK_V
    num_blocks = (vocab_size + block_size_v - 1) // block_size_v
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
        temperatures=torch.empty((max_rows,), dtype=torch.float32, device=device),
        top_ks=torch.empty((max_rows,), dtype=torch.int32, device=device),
        top_ps=torch.empty((max_rows,), dtype=torch.float32, device=device),
        seeds=torch.empty((max_rows,), dtype=torch.int64, device=device),
        vocab_size=vocab_size,
        rank=rank,
        block_size_v=block_size_v,
        block_p=block_p,
    )
