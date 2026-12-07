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

"""Proton launch metadata of the gfx950 argmax kernels: each launch reports
its rows and the bytes it reads and stores (host-only)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.sampling import argmax  # noqa: E402

_VOCAB = 248320


def _meta(*shape, dtype):
    """A tensor of ``shape`` with no storage: metadata reads only its size."""
    return torch.empty(shape, dtype=dtype, device="meta")


def _kernel(fn):
    """The launch's compiled kernel as launch metadata sees it: its name."""
    # A stand-in: a real compiled kernel needs a GPU compile, and launch
    # metadata reads only its name.
    return SimpleNamespace(name=fn.__name__)


def _launches(rows, vocab, out_dtype):
    """The launcher's own grids and arguments of ``rows`` rows, by kernel."""
    logits = _meta(rows, vocab, dtype=torch.bfloat16)
    out = _meta(rows, dtype=out_dtype)
    splits = argmax._select_config(rows, vocab)
    partials = (
        _meta(rows, splits, dtype=torch.float32),
        _meta(rows, splits, dtype=torch.int32),
    )
    split = argmax.gluon_argmax_gfx950
    grid, args, kwargs = argmax._argmax_launch(logits, out, rows, partials)
    split_args = dict(zip(split.arg_names, args)) | kwargs
    reduce = argmax.gluon_argmax_reduce_gfx950
    reduce_grid, args, kwargs = argmax._reduce_launch(out, rows, partials)
    reduce_args = dict(zip(reduce.arg_names, args)) | kwargs
    return splits, (grid, split_args), (reduce_grid, reduce_args)


@pytest.mark.parametrize(("rows", "splits"), [(8, 16), (64, 8), (256, 4)])
def test_split_launch_reports_the_logits_it_reads_and_its_partials(rows, splits):
    selected, (grid, args), _ = _launches(rows, _VOCAB, torch.int32)
    assert selected == splits
    fn = argmax.gluon_argmax_gfx950
    assert fn.launch_metadata(grid, _kernel(fn), args) == {
        "name": f"gluon_argmax_gfx950 (rows={rows}, splits={splits})",
        "bytes": rows * _VOCAB * 2 + rows * splits * 8,
    }


@pytest.mark.parametrize("out_dtype", [torch.int32, torch.int64])
def test_one_split_launch_reports_the_indices_it_stores(out_dtype):
    rows, vocab = 5, 8192
    selected, (grid, args), _ = _launches(rows, vocab, out_dtype)
    assert selected == 1
    fn = argmax.gluon_argmax_gfx950
    assert fn.launch_metadata(grid, _kernel(fn), args) == {
        "name": "gluon_argmax_gfx950 (rows=5, splits=1)",
        "bytes": rows * vocab * 2 + rows * out_dtype.itemsize,
    }


@pytest.mark.parametrize(("rows", "splits"), [(8, 16), (100, 4)])
def test_reduce_launch_reports_its_rows_not_its_grid(rows, splits):
    _, _, (grid, args) = _launches(rows, _VOCAB, torch.int64)
    fn = argmax.gluon_argmax_reduce_gfx950
    assert fn.launch_metadata(grid, _kernel(fn), args) == {
        "name": f"gluon_argmax_reduce_gfx950 (rows={rows})",
        "bytes": rows * (splits * 8 + 8),
    }
