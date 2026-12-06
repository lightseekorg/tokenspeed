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

"""Optional flash_ops Ascend C decode-table preparation."""

from __future__ import annotations

import importlib

import torch


def _native_prepare_decode_tables():
    try:
        importlib.import_module("flash_ops")
    except ModuleNotFoundError as exc:
        if exc.name != "flash_ops":
            raise
        return None
    return getattr(torch.ops.custom, "npu_prepare_decode_tables", None)


def prepare_decode_tables_available() -> bool:
    """Whether ``flash_ops`` provides ``custom::npu_prepare_decode_tables``."""
    return _native_prepare_decode_tables() is not None


def prepare_decode_tables(
    sources,
    tables,
    locations,
    lengths,
    actual_bs,
    tokens_per_req,
    ratios,
    atom_pages_per_block,
    pages,
    page_sizes,
    targets,
) -> None:
    """Update stacked page tables, write slots, and optional leaf buffers in place."""
    op = _native_prepare_decode_tables()
    if op is None:
        raise RuntimeError(
            "flash_ops does not provide custom::npu_prepare_decode_tables"
        )
    leaves = [
        (group, target) for group, target in enumerate(targets) if target is not None
    ]
    op(
        sources,
        tables,
        locations,
        lengths,
        actual_bs,
        tokens_per_req,
        ratios,
        atom_pages_per_block,
        pages,
        page_sizes,
        [group for group, _ in leaves],
        [target[0] for _, target in leaves],
        [target[1] for _, target in leaves],
        [target[2] for _, target in leaves],
    )


__all__ = [
    "prepare_decode_tables",
    "prepare_decode_tables_available",
]
