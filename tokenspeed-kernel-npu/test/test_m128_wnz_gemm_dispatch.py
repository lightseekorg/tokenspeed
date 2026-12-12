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

"""Dispatch, fallback, and NPU graph tests for m128_wnz_shufflek_gemm."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 -- standard PyTorch alias
from tokenspeed_kernel.profiling import ShapeCapture
from torch.utils._python_dispatch import TorchDispatchMode

_ENV = "TOKENSPEED_NPU_M128_WNZ_GEMM"
_KERNEL = "npu_m128_wnz_shufflek_gemm"
_OP = f"custom::{_KERNEL}"
_REQUIRES_NPU = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an Ascend NPU",
)


@pytest.fixture
def captured_shapes(monkeypatch):
    capture = ShapeCapture()
    capture.enabled = True
    monkeypatch.setattr(ShapeCapture, "_instance", capture)
    return capture


class _RecordCustomGemm(TorchDispatchMode):
    def __init__(self):
        self.overloads: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.name() in (_OP, f"{_OP}.out"):
            self.overloads.append(func.name())
        return func(*args, **(kwargs or {}))


@pytest.fixture
def npu_mm(monkeypatch):
    from tokenspeed_kernel.ops.gemm import mm

    monkeypatch.setenv(_ENV, "1")
    pytest.importorskip("flash_ops")
    if getattr(torch.ops.custom, _KERNEL, None) is None:
        pytest.skip(f"installed flash_ops does not provide {_OP}")
    return mm


def _npu_inputs(m: int, k: int, n: int):
    import torch_npu
    from tokenspeed_kernel_npu.ops.gemm import prepare_weight_nz

    a = torch_npu.npu_format_cast(
        torch.randn((m, k), device="npu", dtype=torch.bfloat16), 2
    )
    b = torch_npu.npu_format_cast(
        torch.randn((n, k), device="npu", dtype=torch.bfloat16) * 0.05, 2
    )
    return a, b, prepare_weight_nz(b)


@_REQUIRES_NPU
@pytest.mark.parametrize(("k", "n"), [(1024, 4096), (4096, 4096)])
@pytest.mark.parametrize("with_out", [False, True])
def test_npu_dispatch_all_supported_row_counts(npu_mm, k, n, with_out):
    if with_out and getattr(getattr(torch.ops.custom, _KERNEL), "out", None) is None:
        pytest.skip(f"installed flash_ops does not provide {_OP}.out")
    a, b, weight_nz = _npu_inputs(128, k, n)
    expected = F.linear(a, b)
    dst = torch.empty((128, n), device=a.device, dtype=a.dtype) if with_out else None
    overload = f"{_OP}.out" if with_out else _OP
    with _RecordCustomGemm() as calls:
        for m in range(1, 129):
            out = dst[:m] if with_out else None
            result = npu_mm(a[:m], weight_nz, out=out)
            if with_out:
                assert result is out
            torch.testing.assert_close(result, expected[:m], atol=2e-2, rtol=2e-2)
    assert calls.overloads == [overload] * 128


@_REQUIRES_NPU
@pytest.mark.parametrize("mode", ["oversized", "nd", "disabled"])
def test_npu_dispatch_falls_back_to_torch(npu_mm, captured_shapes, monkeypatch, mode):
    a, b, weight_nz = _npu_inputs(129 if mode == "oversized" else 2, 1024, 4096)
    if mode == "disabled":
        monkeypatch.setenv(_ENV, "0")
    result = npu_mm(a, b if mode == "nd" else weight_nz)
    torch.testing.assert_close(result, F.linear(a, b), atol=2e-2, rtol=2e-2)
    assert [record.kernel_name for record in captured_shapes._records] == ["torch_mm"]


@_REQUIRES_NPU
@pytest.mark.parametrize("with_out", [False, True])
def test_npu_graph_replays_with_changed_activations(npu_mm, captured_shapes, with_out):
    if with_out and getattr(getattr(torch.ops.custom, _KERNEL), "out", None) is None:
        pytest.skip(f"installed flash_ops does not provide {_OP}.out")
    a, b, weight_nz = _npu_inputs(17, 1024, 4096)
    out = (
        torch.empty((a.shape[0], b.shape[0]), device=a.device, dtype=a.dtype)
        if with_out
        else None
    )
    npu_mm(a, weight_nz, out=out)
    torch.npu.synchronize()
    captured_shapes.clear()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream(), auto_dispatch_capture=True):
        result = npu_mm(a, weight_nz, out=out)
    assert [record.kernel_name for record in captured_shapes._records] == [_KERNEL]
    for scale in (0.0, 0.5, -1.0):
        a.copy_(torch.randn_like(a) * scale)
        expected = F.linear(a, b)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)


@_REQUIRES_NPU
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [(256, 4096, 2560), (256, 1280, 4096), (224, 4096, 20480)],
)
def test_npu_dispatch_large_m_dflash_and_lm_head_shapes(
    npu_mm, captured_shapes, m, k, n
):
    a, b, weight_nz = _npu_inputs(m, k, n)
    result = npu_mm(a, weight_nz)
    torch.testing.assert_close(result, F.linear(a, b), atol=3e-2, rtol=2e-2)
    assert [record.kernel_name for record in captured_shapes._records] == [_KERNEL]
