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

"""AscendC OE owner-pack unpack and epilogue wrappers."""

from __future__ import annotations

import importlib

import torch


def _ensure_flash_ops() -> None:
    try:
        importlib.import_module("flash_ops")
    except ModuleNotFoundError as exc:
        if exc.name == "flash_ops":
            raise RuntimeError(
                "flash_ops with native OE decode operators is required on Ascend"
            ) from exc
        raise


def _native_op(name: str):
    _ensure_flash_ops()
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        raise RuntimeError(f"flash_ops is missing custom::{name}")
    return op


def unpack_oe_owner_gathered_npu(
    gathered: torch.Tensor, owner_history: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack gathered [rows, >=6] int32 OE payload into history, ids, and active mask."""
    if gathered.ndim != 2 or gathered.shape[1] < 6:
        raise ValueError(
            f"OE gather payload must be [rows, >=6], got {tuple(gathered.shape)}"
        )
    num_rows = gathered.shape[0]
    if (
        owner_history.ndim != 2
        or owner_history.shape[0] < num_rows
        or owner_history.shape[1] < 4
        or owner_history.stride(1) != 1
    ):
        raise ValueError(
            "OE owner history destination must be row-contiguous [>=rows, >=4]"
        )
    if gathered.stride(1) != 1:
        gathered = gathered.contiguous()
    ids_out = gathered.new_empty((num_rows,), dtype=torch.int32)
    active_out = gathered.new_empty((num_rows,), dtype=torch.bool)
    if num_rows == 0:
        return ids_out, active_out
    _native_op("npu_oe_unpack_gathered").default(
        gathered, owner_history, ids_out, active_out
    )
    return ids_out, active_out


def merge_oe_epilogue_(
    out: torch.Tensor,
    projected: torch.Tensor,
    word: torch.Tensor,
    input_ids: torch.Tensor,
    special_token_ids: torch.Tensor,
    active_request_mask: torch.Tensor,
    *,
    vocab_size: int,
) -> None:
    """Merge projected OE rows with unprojected special rows and zero inactive rows."""
    if out.numel() == 0:
        return
    _native_op("npu_oe_merge_epilogue").default(
        out,
        projected,
        word,
        input_ids,
        special_token_ids,
        active_request_mask,
        int(vocab_size),
    )


def apply_oe_epilogue_(
    out: torch.Tensor,
    word: torch.Tensor,
    input_ids: torch.Tensor,
    special_token_ids: torch.Tensor,
    active_request_mask: torch.Tensor,
    *,
    vocab_size: int,
) -> None:
    """Restore unprojected special rows and zero inactive rows in ``out``."""
    if out.numel() == 0:
        return
    _native_op("npu_oe_epilogue").default(
        out,
        word,
        input_ids,
        special_token_ids,
        active_request_mask,
        int(vocab_size),
    )


__all__ = [
    "apply_oe_epilogue_",
    "merge_oe_epilogue_",
    "unpack_oe_owner_gathered_npu",
]
