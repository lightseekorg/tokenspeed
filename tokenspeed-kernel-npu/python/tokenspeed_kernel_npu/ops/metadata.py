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


def _ensure_flash_ops() -> None:
    try:
        importlib.import_module("flash_ops")
    except ModuleNotFoundError as exc:
        if exc.name == "flash_ops":
            raise RuntimeError(
                "flash_ops with native metadata operators is required on Ascend"
            ) from exc
        raise


def _native_op(name: str):
    _ensure_flash_ops()
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        raise RuntimeError(f"flash_ops is missing custom::{name}")
    return op


def prepare_decode_index_slots(
    locations: torch.Tensor,
    min_slot: int,
    capacity: int,
    out: torch.Tensor,
) -> torch.Tensor:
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
    bs = accepted.numel()
    num_groups = len(columns) // 2
    even_cols = list(columns[0::2])
    odd_cols = list(columns[1::2])
    if out is None:
        packed = accepted.new_empty(
            (bs, len(columns)), dtype=columns[0].dtype
        )
    else:
        packed = out.reshape(bs, len(columns))
    if bs > 0 and num_groups > 0:
        _native_op("npu_kda_pack_commit_tables").default(
            even_cols, odd_cols, accepted, packed
        )
    return packed.view(bs, num_groups, 2).unbind(1)


__all__ = [
    "kda_pack_commit_tables",
    "prepare_decode_index_slots",
]
