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

"""One device flag says whether any row's Top-K/Top-P filters change it."""

from test.utils import assert_no_triton_compile

import pytest
import torch
from tokenspeed_kernel.ops.sampling import topk_topp_filters_any
from tokenspeed_kernel.ops.sampling.triton.topk_topp_filters import (
    _topk_topp_filters_any,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)

_DISABLED = 1 << 30

# (top-k, top-p, cuts): a row cuts when its top-k is not 1 and either keeps at
# most 128 tokens or its top-p is below 1.
_ROWS = [
    (_DISABLED, 1.0, False),
    (1, 1.0, False),
    (1, 0.5, False),
    (20, 1.0, True),
    (_DISABLED, 0.9, True),
    (128, 1.0, True),
    (129, 1.0, False),
]


def _flag(top_ks, top_ps, *, include_greedy: bool) -> bool:
    """Run ``topk_topp_filters_any`` and return the flag on the host."""
    flag = torch.empty((), dtype=torch.bool, device=top_ks.device)
    topk_topp_filters_any(top_ks, top_ps, flag, include_greedy=include_greedy)
    return bool(flag.item())


@pytest.mark.parametrize("include_greedy", [False, True])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=requires_cuda)],
)
def test_each_row_kind_sets_the_flag_as_the_renorm_would(device, include_greedy):
    """Every single-row batch sets the flag exactly when that row cuts.

    Greedy rows (top-k 1) also set it under ``include_greedy``; a top-k above
    128 with top-p 1 takes the renorm's skip route and never does.
    """
    for top_k, top_p, cuts in _ROWS:
        top_ks = torch.tensor([top_k], dtype=torch.int32, device=device)
        top_ps = torch.tensor([top_p], dtype=torch.float32, device=device)
        expected = cuts or (include_greedy and top_k == 1)
        assert _flag(top_ks, top_ps, include_greedy=include_greedy) == expected


@requires_cuda
def test_row_counts_reuse_one_kernel_and_reach_the_last_row():
    """A cutting last row past one 1024-row block sets the flag.

    Batches of 0 to 3000 rows reuse one compiled kernel; an empty batch and
    a batch of uncut rows leave the flag false.
    """
    top_ks = torch.full((3000,), _DISABLED, dtype=torch.int32, device="cuda")
    top_ps = torch.ones(3000, device="cuda")
    # ``include_greedy`` is compile-time; warm both kernels so the check
    # below measures only row-count changes.
    for include_greedy in (False, True):
        _flag(top_ks, top_ps, include_greedy=include_greedy)
    with assert_no_triton_compile(_topk_topp_filters_any):
        for rows in (0, 1, 17, 1024, 3000):
            assert not _flag(top_ks[:rows], top_ps[:rows], include_greedy=True)
        top_ps[2999] = 0.5
        assert _flag(top_ks, top_ps, include_greedy=False)
        assert not _flag(top_ks[:2999], top_ps[:2999], include_greedy=False)
        top_ks[1500] = 1
        assert _flag(top_ks[:2999], top_ps[:2999], include_greedy=True)


@requires_cuda
def test_graph_replay_reads_the_current_filters():
    """A captured launch recomputes the flag from later filter values."""
    top_ks = torch.full((8,), _DISABLED, dtype=torch.int32, device="cuda")
    top_ps = torch.ones(8, device="cuda")
    flag = torch.empty((), dtype=torch.bool, device="cuda")
    topk_topp_filters_any(top_ks, top_ps, flag, include_greedy=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        topk_topp_filters_any(top_ks, top_ps, flag, include_greedy=False)
    graph.replay()
    assert not flag.item()
    top_ks[5] = 40
    graph.replay()
    assert flag.item()
