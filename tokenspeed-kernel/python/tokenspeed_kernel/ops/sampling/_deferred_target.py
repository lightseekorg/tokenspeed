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

"""Shared descriptors for deferred large-vocabulary target verification."""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Per-row ``DeferredTargetProbs.row_state`` sentinel values. Nonnegative values
# encode deferred greedy rows directly as the winning token index (or
# ``vocab_size`` for an all-NaN zero-mass greedy row).
DEFERRED_TARGET_MATERIALIZED = -2
DEFERRED_TARGET_UNCUT = -1

_SUPPORTED_LOGIT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True, slots=True)
class DeferredTargetProbs:
    """Per-row deferred softmax descriptors paired with filtered target rows.

    Uncut stochastic rows (``top_k > 128`` and ``top_p >= 1.0``) and greedy
    rows (``top_k == 1``) skip writing full FP32 rows into ``target_probs``;
    downstream verification and synthetic target kernels evaluate them on
    demand from ``logits``, ``row_state``, and ``row_stats``. Filtered rows
    (``row_state == DEFERRED_TARGET_MATERIALIZED``) live in ``target_probs``
    after in-place Top-K/Top-P renormalization.

    Attributes:
        logits: 2D ``[rows, vocab]`` target logits in FP16, BF16, or FP32 with
            unit column stride.
        row_state: Contiguous 1D ``[rows]`` int32 per-row descriptor:
            ``DEFERRED_TARGET_MATERIALIZED`` (-2) reads ``target_probs``,
            ``DEFERRED_TARGET_UNCUT`` (-1) evaluates softmax from ``logits``
            and ``row_stats``, and values ``>= 0`` select a greedy one-hot
            distribution at that token ID (``vocab`` means all zeros).
        row_stats: Contiguous 2D ``[rows, 3]`` FP32 parameters
            ``(gshift, inv_t, inv_sum)`` for ``DEFERRED_TARGET_UNCUT`` rows;
            ``inv_sum`` is NaN when the row has zero or nonfinite total mass.
    """

    logits: torch.Tensor
    row_state: torch.Tensor
    row_stats: torch.Tensor


def validate_deferred_target(
    deferred: DeferredTargetProbs,
    *,
    rows: int,
    vocab_size: int,
    device: torch.device,
) -> None:
    """Validate deferred target tensors against expected flattened geometry.

    Args:
        deferred: Deferred target container to check.
        rows: Expected flattened row count (``batch_size * width``).
        vocab_size: Expected vocabulary width.
        device: Device shared with the companion ``target_probs`` tensor.
    """
    logits = deferred.logits
    if (
        logits.ndim != 2
        or logits.shape != (rows, vocab_size)
        or logits.stride(1) != 1
        or logits.dtype not in _SUPPORTED_LOGIT_DTYPES
        or logits.device != device
    ):
        raise ValueError(
            f"deferred_target.logits must be a 2D FP16/BF16/FP32 tensor of "
            f"shape {(rows, vocab_size)} with unit column stride on {device}, "
            f"got shape={tuple(logits.shape)}, dtype={logits.dtype}, "
            f"stride={logits.stride()}, device={logits.device}"
        )
    row_state = deferred.row_state
    if (
        row_state.ndim != 1
        or row_state.shape != (rows,)
        or row_state.dtype != torch.int32
        or not row_state.is_contiguous()
        or row_state.device != device
    ):
        raise ValueError(
            f"deferred_target.row_state must be a contiguous 1D int32 tensor "
            f"of shape {(rows,)} on {device}, got shape="
            f"{tuple(row_state.shape)}, dtype={row_state.dtype}, "
            f"device={row_state.device}"
        )
    row_stats = deferred.row_stats
    if (
        row_stats.ndim != 2
        or row_stats.shape != (rows, 3)
        or row_stats.dtype != torch.float32
        or not row_stats.is_contiguous()
        or row_stats.device != device
    ):
        raise ValueError(
            f"deferred_target.row_stats must be a contiguous 2D FP32 tensor "
            f"of shape {(rows, 3)} on {device}, got shape="
            f"{tuple(row_stats.shape)}, dtype={row_stats.dtype}, "
            f"device={row_stats.device}"
        )


def materialize_deferred_rows_torch(
    target_probs: torch.Tensor,
    deferred: DeferredTargetProbs,
    row_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize selected or all deferred target rows in PyTorch.

    Follows the exact arithmetic of the Triton deferred evaluation kernels:
    filtered rows copy ``target_probs``, uncut rows evaluate
    ``exp2((x - gshift) * inv_t) * inv_sum``, and greedy rows form a one-hot
    row at ``row_state`` (all zeros when ``row_state == vocab_size``).

    Args:
        target_probs: 2D ``[rows, vocab]`` or 3D ``[bs, width, vocab]`` FP32
            tensor containing materialized filtered rows.
        deferred: Deferred descriptors matching ``target_probs``'s flattened
            ``[rows, vocab]`` shape.
        row_indices: Optional 1D int64 indices into the flattened rows to
            materialize; ``None`` materializes every row.

    Returns:
        FP32 tensor of shape ``[len(row_indices), vocab]`` when
        ``row_indices`` is given, else matching ``target_probs.shape``.
    """
    orig_shape = target_probs.shape
    vocab_size = orig_shape[-1]
    flat_probs = target_probs.reshape(-1, vocab_size)
    rows = flat_probs.shape[0]
    validate_deferred_target(
        deferred, rows=rows, vocab_size=vocab_size, device=target_probs.device
    )

    if row_indices is not None:
        idx = row_indices.to(dtype=torch.int64, device=target_probs.device)
        sel_probs = flat_probs.index_select(0, idx)
        sel_logits = deferred.logits.index_select(0, idx)
        sel_state = deferred.row_state.index_select(0, idx)
        sel_stats = deferred.row_stats.index_select(0, idx)
    else:
        sel_probs = flat_probs
        sel_logits = deferred.logits
        sel_state = deferred.row_state
        sel_stats = deferred.row_stats

    out = sel_probs.clone()
    uncut = sel_state == DEFERRED_TARGET_UNCUT
    if uncut.any():
        x = sel_logits[uncut].to(torch.float32)
        stats = sel_stats[uncut]
        gshift = stats[:, 0:1]
        inv_t = stats[:, 1:2]
        inv_sum = stats[:, 2:3]
        has_mass = ~torch.isnan(inv_sum)
        zero_inv_t = inv_t == 0.0
        scaled = torch.exp2((x - gshift) * inv_t) * inv_sum
        valid_logit = (x != float("-inf")) | zero_inv_t
        probs_uncut = torch.where(
            has_mass,
            torch.where(valid_logit, scaled, torch.zeros_like(scaled)),
            torch.full_like(scaled, float("nan")),
        )
        out[uncut] = probs_uncut

    greedy = sel_state >= 0
    if greedy.any():
        greedy_rows = torch.zeros(
            (int(greedy.sum().item()), vocab_size),
            dtype=torch.float32,
            device=target_probs.device,
        )
        winners = sel_state[greedy].to(torch.int64)
        in_vocab = (winners >= 0) & (winners < vocab_size)
        if in_vocab.any():
            row_ids = torch.arange(greedy_rows.shape[0], device=target_probs.device)[
                in_vocab
            ]
            greedy_rows[row_ids, winners[in_vocab]] = 1.0
        out[greedy] = greedy_rows

    if row_indices is not None:
        return out
    return out.reshape(orig_shape)


__all__ = [
    "DEFERRED_TARGET_MATERIALIZED",
    "DEFERRED_TARGET_UNCUT",
    "DeferredTargetProbs",
    "materialize_deferred_rows_torch",
    "validate_deferred_target",
]
