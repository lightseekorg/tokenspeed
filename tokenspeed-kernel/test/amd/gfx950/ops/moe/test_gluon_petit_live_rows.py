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

"""Gluon Petit's (live, padded) row pair is never first created under capture.

Every Petit launch reads one int32 pair per device
(``gluon_petit_live_requests``). Created by a first launch inside a CUDA graph
capture, its (1, 1) fill would only be recorded, so every eager launch after
that capture read uninitialized counts and dispatched an arbitrary row count
(the illegal memory access of the permuted-placement test when it ran alone,
its placed layer captured before any eager Petit call). The workspace build
now creates the pair eagerly, and a first request under capture raises.
"""

from __future__ import annotations

import sys

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not torch.cuda.is_available() or not is_cdna4():
    pytest.skip("requires an AMD CDNA4 GPU", allow_module_level=True)

from tokenspeed_kernel.ops.moe.gluon import (  # noqa: E402
    _import_petit_kernel,
    gluon_petit_live_requests,
)


def _pairs_module():
    # The package lib.moe.rocm.mega_moe only forwards attribute reads to the
    # module MegaMoELiveRows lives in; patch that module's cache.
    _import_petit_kernel()
    return sys.modules["lib.moe.rocm.mega_moe"]._api()


def test_live_row_pair_first_requested_under_capture_raises(monkeypatch):
    module = _pairs_module()
    monkeypatch.setattr(module, "_live_rows_pairs", {})
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    scratch = torch.zeros(4, device=device)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        scratch.add_(1)
        with pytest.raises(RuntimeError, match="inside a CUDA graph capture"):
            gluon_petit_live_requests(device)
    assert module._live_rows_pairs == {}
    pair = gluon_petit_live_requests(device)
    assert pair.dtype == torch.int32 and pair.tolist() == [1, 1]


def test_live_row_pair_created_eagerly_keeps_its_address_under_capture(monkeypatch):
    module = _pairs_module()
    monkeypatch.setattr(module, "_live_rows_pairs", {})
    device = torch.device("cuda", torch.cuda.current_device())
    pair = gluon_petit_live_requests(device)
    assert pair.tolist() == [1, 1]
    seen = torch.zeros(2, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        captured = gluon_petit_live_requests(device)
        seen.copy_(captured)
    assert captured is pair
    pair.copy_(torch.tensor([5, 16], dtype=torch.int32))
    graph.replay()
    torch.cuda.synchronize()
    assert seen.tolist() == [5, 16]
    pair.fill_(1)


@pytest.mark.parametrize("width", [5120, 6 * 5120, 1000])
def test_captured_zero_padded_rows_follows_each_replays_pair(width):
    """A captured zero_padded_rows zeroes each replay's own filler rows.

    Gluon Petit's Combine leaves a padded replay's filler rows unwritten, and
    gluon_petit_mxfp4_megamoe_apply zeroes them in the graph with this
    kernel. It reads the pair when it runs: rows before
    ``rows * live // padded`` keep their bits, the rest become zero, and
    (1, 1) zeroes none.
    """
    from tokenspeed_kernel.ops.moe._triton.row_mask import zero_padded_rows

    device = torch.device("cuda", torch.cuda.current_device())
    requests, per_request = 10, 6
    rows = requests * per_request
    pair = torch.ones(2, dtype=torch.int32, device=device)
    # A strided view, as a [rows, width] slice of a wider buffer.
    storage = torch.empty((rows, width + 64), dtype=torch.bfloat16, device=device)
    out = storage[:, :width]
    source = torch.randn((rows, width + 64), device=device).to(torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        zero_padded_rows(out, rows, pair)
    for live in (7, 1, 0, 10, 9):
        storage.copy_(source)
        pair.copy_(torch.tensor([live, requests], dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        live_rows = live * per_request
        assert torch.equal(storage[:live_rows], source[:live_rows])
        assert torch.count_nonzero(storage[live_rows:, :width]) == 0
        # The columns past the view's width are not the kernel's.
        assert torch.equal(storage[:, width:], source[:, width:])
    pair.fill_(1)
    storage.copy_(source)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(storage, source)


def test_zero_padded_rows_runtime_counts_do_not_specialize():
    """The row count and stride are runtime arguments of the zeroing kernel."""
    from tokenspeed_kernel.ops.moe._triton.row_mask import (
        _zero_padded_moe_rows_kernel,
        zero_padded_rows,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    storage = torch.zeros((256, 5120 + 64), dtype=torch.bfloat16, device=device)
    pair = torch.ones(2, dtype=torch.int32, device=device)
    zero_padded_rows(storage[:1, :5120], 1, pair)
    with assert_no_triton_compile(_zero_padded_moe_rows_kernel):
        for rows in (2, 33, 97, 160, 256):
            zero_padded_rows(storage[:rows, :5120], rows, pair)
