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

"""AscendC decode index-slot and KDA commit-table packing wrappers."""

from __future__ import annotations

import importlib

import torch


def _native_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            importlib.import_module("flash_ops")
        except ModuleNotFoundError as exc:
            if exc.name == "flash_ops":
                raise RuntimeError(
                    "flash_ops with native metadata operators is required on Ascend"
                ) from exc
            raise
        op = getattr(torch.ops.custom, name, None)
    if op is None:
        raise RuntimeError(f"flash_ops is missing custom::{name}")
    return op


def prepare_decode_index_slots(
    locations: torch.Tensor, min_slot: int, capacity: int, out: torch.Tensor
) -> torch.Tensor:
    """Validate and copy decode index locations into ``out`` on Ascend NPU.

    Args:
        locations: 1D tensor of candidate cache slot indices.
        min_slot: Inclusive lower bound for valid slots.
        capacity: Exclusive upper bound (cache slot capacity); slots outside
            ``[min_slot, capacity)`` are mapped to the invalid sentinel by the
            native operator.
        out: Pre-allocated output buffer filled in place; left untouched when
            ``locations`` is empty.

    Returns:
        ``out`` after in-place population.
    """
    if locations.numel() > 0:
        _native_op("npu_prepare_decode_index_slots").default(
            locations, out, int(min_slot), int(capacity)
        )
    return out


def kda_pack_commit_tables(
    columns: list[torch.Tensor] | tuple[torch.Tensor, ...],
    accepted: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
):
    """Pack interleaved KDA commit table pairs into per-group ``(bs, 2)`` views.

    Args:
        columns: Non-empty even-length sequence of per-group column tensors
            ordered as interleaved ``(even, odd)`` pairs
            ``[col0_a, col0_b, col1_a, col1_b, ...]``.
        accepted: 1D tensor of per-request accepted counts (length ``bs``).
        out: Optional contiguous pre-allocated buffer of ``bs * len(columns)``
            elements filled in place.

    Returns:
        Tuple of ``len(columns) // 2`` tensors, each of shape ``(bs, 2)``,
        unbound along dimension 1 of the packed ``(bs, num_groups, 2)`` buffer.
    """
    if not columns or len(columns) % 2 != 0:
        raise ValueError(
            f"columns must be a non-empty even-length sequence, got {len(columns)}"
        )
    bs = accepted.numel()
    num_groups = len(columns) // 2
    if out is None:
        packed = accepted.new_empty((bs, len(columns)), dtype=columns[0].dtype)
    else:
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
        packed = out.view(bs, len(columns))
    if bs > 0:
        _native_op("npu_kda_pack_commit_tables").default(
            list(columns[0::2]), list(columns[1::2]), accepted, packed
        )
    return packed.view(bs, num_groups, 2).unbind(1)


__all__ = ["kda_pack_commit_tables", "prepare_decode_index_slots"]
