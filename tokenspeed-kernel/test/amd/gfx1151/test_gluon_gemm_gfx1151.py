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

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_warmup_covers, recorded_triton_launches

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_amd
    or current_platform().arch_version != ArchVersion(11, 5),
    reason="requires RDNA 3.5",
)
_NAME = "gluon_mm_bf16_decode_gfx1151"


def _rand(m, k):
    return torch.randn((m, k), dtype=torch.bfloat16, device="cuda")


@pytest.mark.parametrize("n", [12352, 248320])
def test_decode_bf16(n):
    from tokenspeed_kernel_amd.ops.gfx1151.gemm import gluon_mm_bf16_decode_gfx1151

    w = _rand(n, 2048)
    x = _rand(2, 2048)
    y = x.new_empty((2, n))

    def run(m):
        mm(x[:m], w, out=y[:m])

    assert_warmup_covers([gluon_mm_bf16_decode_gfx1151], lambda: run(2), run, (1,))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (2, 1):
            with recorded_triton_launches() as launches:
                actual = mm(x[:m], w)
            assert _NAME in launches
            torch.testing.assert_close(actual, x[:m] @ w.T, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run(m)
            for _ in range(3):
                x.normal_()
                graph.replay()
                torch.testing.assert_close(y[:m], x[:m] @ w.T, atol=0, rtol=0)
    torch.cuda.current_stream().wait_stream(stream)


def test_decode_launcher_rejects_unsupported_shapes():
    from tokenspeed_kernel_amd.ops.gfx1151.gemm import (
        launch_gluon_mm_bf16_decode_gfx1151,
    )

    x = _rand(3, 2048)
    w = _rand(12352, 2048)
    for a, b, out in (
        (x, w, None),
        (x[:1], w[:-1], None),
        (x[:1, :1024], w.view(-1, 1024)[:12352], None),
        (x[:1], w.view(-1, 1024)[:12352], None),
        (x[:1], w, x[:1]),
        (x[0], w, None),
        (x[:1], w.unsqueeze(0), None),
    ):
        with pytest.raises(ValueError):
            launch_gluon_mm_bf16_decode_gfx1151(a, b, out)


def test_decode_fallback():
    x = _rand(3, 2048)
    w = _rand(12352, 2048)
    offset = _rand(1, 4097)[:, 1:].view(2, 2048)
    for a, b in ((x, w), (x[:1], w[:-1]), (x[:1], w.T.contiguous().T), (offset, w)):
        with recorded_triton_launches() as launches:
            actual = mm(a, b)
        assert _NAME not in launches
        torch.testing.assert_close(actual, a @ b.T, atol=0, rtol=0)
    with pytest.raises(ValueError):
        mm(x, w, override=_NAME)


def test_decode_replay_changes(request):
    from tokenspeed_kernel.ops.gemm._hipblaslt import tuning

    x = _rand(1, 2048)
    w = _rand(12352, 2048)
    saved = tuning._replayed
    request.addfinalizer(lambda: tuning._set_replayed(saved))
    tuned = frozenset(
        {("GemmTunableOp_BFloat16_TN", "tn_12352_1_2048_ld_2048_2048_12352")}
    )
    for replay in (frozenset(), tuned, frozenset()):
        tuning._set_replayed(replay)
        with recorded_triton_launches() as launches:
            actual = mm(x, w)
        assert (_NAME in launches) == (not replay)
        torch.testing.assert_close(actual, x @ w.T, atol=0, rtol=0)
