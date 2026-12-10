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

import sys
from dataclasses import dataclass, replace
from importlib import import_module
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.platform import (
    ArchVersion,
    Platform,
    PlatformInfo,
    current_platform,
)
from tokenspeed_kernel.profiling import ShapeCapture
from torch.utils._python_dispatch import TorchDispatchMode

_ENV = "TOKENSPEED_NPU_M128_WNZ_GEMM"
_KERNEL = "npu_m128_wnz_shufflek_gemm"
_OP = f"custom::{_KERNEL}"
_K, _N = 512, 2048
_CPU = PlatformInfo(
    vendor="cpu",
    arch_version=ArchVersion(0, 0),
    device_name="CPU",
    device_count=0,
    total_memory=0,
    memory_bandwidth=0.0,
    sm_count=0,
    max_threads_per_sm=0,
    max_shared_memory_per_sm=0,
)
_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_REQUIRES_NPU = pytest.mark.skipif(
    not (_HAS_NPU and current_platform().is_npu), reason="requires Ascend NPU"
)


@dataclass(frozen=True)
class _MockDevice:
    type: str = "npu"
    index: int = 0


class _CpuBackedNpuTensor(torch.Tensor):
    """CPU tensor with the device and storage-format metadata queried by dispatch."""

    device = _MockDevice()
    npu_format = 2


def _as_npu(tensor, *, npu_format=2, device_index=0):
    tensor = tensor.as_subclass(_CpuBackedNpuTensor)
    tensor.device = _MockDevice(index=device_index)
    tensor.npu_format = npu_format
    return tensor


def _cpu(tensor):
    return tensor.as_subclass(torch.Tensor)


def _operands(m=2, *, k=_K, n=_N):
    return torch.randn(m, k, dtype=torch.bfloat16), torch.randn(
        n, k, dtype=torch.bfloat16
    )


def _cpu_gemm(a, b, trans_b):
    assert trans_b is True
    return F.linear(_cpu(a), _cpu(b))


def _cpu_gemm_out(a, b, trans_b, out):
    _cpu(out).copy_(_cpu_gemm(a, b, trans_b))
    return out


@pytest.fixture
def captured_shapes(monkeypatch):
    capture = ShapeCapture()
    capture.enabled = True
    monkeypatch.setattr(ShapeCapture, "_instance", capture)
    return capture


@pytest.fixture
def cpu_dispatch(monkeypatch):
    # Platform detection requires an accelerator even when only torch_mm runs.
    if not (_HAS_NPU or torch.cuda.is_available()):
        monkeypatch.setattr(Platform, "_instance", _CPU)
    dispatch = import_module("tokenspeed_kernel.ops.gemm")
    monkeypatch.setattr(Platform, "_instance", _CPU)
    monkeypatch.setattr(dispatch, "_platform", replace(_CPU, vendor="ascend"))
    monkeypatch.delenv(_ENV, raising=False)

    from tokenspeed_kernel_npu import ops

    formats = ModuleType("torch_npu")
    formats.get_npu_format = lambda tensor: tensor.npu_format
    adapter_name = f"{ops.__name__}.gemm"
    if adapter_name in sys.modules:
        adapter = sys.modules[adapter_name]
    else:
        with monkeypatch.context() as importing:
            importing.setitem(sys.modules, "torch_npu", formats)
            adapter = import_module(adapter_name)
        # Make this import temporary so later hardware tests load torch_npu.
        sys.modules.pop(adapter_name)
        del ops.gemm
        monkeypatch.setitem(sys.modules, adapter_name, adapter)
        monkeypatch.setattr(ops, "gemm", adapter, raising=False)
    monkeypatch.setattr(adapter, "torch_npu", formats)
    monkeypatch.setattr(adapter, "_m128_wnz_gemm_ops", None)

    packet = ModuleType(_KERNEL)
    packet.default = Mock(side_effect=_cpu_gemm)
    packet.default.name.return_value = _OP
    packet.out = Mock(side_effect=_cpu_gemm_out)
    packet.out.name.return_value = f"{_OP}.out"
    monkeypatch.setattr(torch.ops.custom, _KERNEL, packet, raising=False)

    keys = {(op, key) for op in (_OP, f"{_OP}.out") for key in ("PrivateUse1", "Meta")}
    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key

    def has_mock_kernel(op, key):
        if op in (_OP, f"{_OP}.out"):
            return (op, key) in keys
        return has_kernel(op, key)

    monkeypatch.setattr(
        torch._C, "_dispatch_has_kernel_for_dispatch_key", has_mock_kernel
    )
    return dispatch.mm, adapter.try_npu_m128_wnz_gemm, packet, keys


@pytest.mark.parametrize(
    "destination",
    ["none", "direct", "strided", "grad", "non_nd", "shares_a", "shares_b", "no_out"],
)
def test_cpu_dispatch_writes_exact_output_and_adds_bias(
    cpu_dispatch, captured_shapes, destination
):
    mm, _, packet, keys = cpu_dispatch
    rows = {"none": 1, "direct": 128}.get(destination, 2)
    a, b = _operands(rows)
    m = a.shape[0]
    out = torch.empty(m, _N, dtype=a.dtype)
    if destination == "strided":
        out = torch.empty(m, _N + 1, dtype=a.dtype)[:, :_N]
    elif destination in ("shares_a", "shares_b"):
        source = a if destination == "shares_a" else b
        storage = torch.empty(source.numel() + out.numel(), dtype=a.dtype)
        shared = storage[: source.numel()].view_as(source).copy_(source)
        out = storage[source.numel() :].view_as(out)
        if destination == "shares_a":
            a = shared
        else:
            b = shared
    elif destination == "no_out":
        keys.remove((f"{_OP}.out", "Meta"))
    if destination == "grad":
        out.requires_grad_()
    out = (
        None
        if destination == "none"
        else _as_npu(out, npu_format=29 if destination == "non_nd" else 2)
    )
    bias = torch.randn(_N, dtype=torch.float32)
    expected = F.linear(a, b) + bias.to(a.dtype)

    with torch.no_grad():
        result = mm(_as_npu(a), _as_npu(b, npu_format=29), bias=bias, out=out)
    if out is not None:
        assert result is out
    torch.testing.assert_close(_cpu(result), expected, atol=0, rtol=0)
    assert (packet.default.call_count, packet.out.call_count) == (
        (0, 1) if destination == "direct" else (1, 0)
    )
    [record] = captured_shapes._records
    assert (record.family, record.mode, record.kernel_name, record.dtype) == (
        "gemm",
        "mm",
        _KERNEL,
        "torch.bfloat16",
    )
    assert record.shape_params == {"M": m, "N": _N, "K": _K}


@pytest.mark.parametrize(
    "mode", ["oversized", "nd", "disabled", "missing", "missing_npu", "missing_meta"]
)
def test_cpu_dispatch_falls_back_to_torch(
    cpu_dispatch, captured_shapes, monkeypatch, mode
):
    mm, _, packet, keys = cpu_dispatch
    a, b = _operands(129 if mode == "oversized" else 2)
    if mode == "disabled":
        monkeypatch.setenv(_ENV, "0")
    elif mode == "missing":
        monkeypatch.setattr(torch.ops.custom, _KERNEL, None)
    elif mode in ("missing_npu", "missing_meta"):
        keys.remove((_OP, "PrivateUse1" if mode == "missing_npu" else "Meta"))
    result = mm(_as_npu(a), _as_npu(b, npu_format=2 if mode == "nd" else 29))
    torch.testing.assert_close(_cpu(result), F.linear(a, b), atol=0, rtol=0)
    assert not packet.default.called and not packet.out.called
    assert [record.kernel_name for record in captured_shapes._records] == ["torch_mm"]


def test_cpu_dispatch_retries_missing_operator(cpu_dispatch, monkeypatch):
    mm, _, packet, _ = cpu_dispatch
    a, b = _operands()
    activation, weight = _as_npu(a), _as_npu(b, npu_format=29)
    with monkeypatch.context() as unloaded:
        unloaded.setattr(torch.ops.custom, _KERNEL, None)
        torch.testing.assert_close(_cpu(mm(activation, weight)), F.linear(a, b))
        assert not packet.default.called
    torch.testing.assert_close(mm(activation, weight), F.linear(a, b))
    assert packet.default.call_count == 1


@pytest.mark.parametrize("value", ["", "1", "yes"])
def test_cpu_dispatch_toggle(cpu_dispatch, monkeypatch, value):
    mm, _, packet, _ = cpu_dispatch
    monkeypatch.setenv(_ENV, value)
    a, b = _operands()
    activation, weight = _as_npu(a), _as_npu(b, npu_format=29)
    if value == "yes":
        with pytest.raises(ValueError, match=_ENV):
            mm(activation, weight)
        assert not packet.default.called
    else:
        torch.testing.assert_close(mm(activation, weight), F.linear(a, b))
        assert packet.default.call_count == 1


@pytest.mark.parametrize(
    "case",
    [
        "cpu",
        "other_device",
        "empty",
        "rank",
        "dtype",
        "grad",
        "k_mismatch",
        "geometry",
        "a_strided",
        "b_strided",
        "misaligned",
        "activation_nz",
    ],
)
def test_cpu_adapter_rejects_ineligible_operands(cpu_dispatch, case):
    _, try_gemm, packet, _ = cpu_dispatch
    a, b = _operands()
    if case == "empty":
        a = a[:0]
    elif case == "rank":
        b = b.unsqueeze(0)
    elif case == "dtype":
        b = b.float()
    elif case == "grad":
        a.requires_grad_()
    elif case == "k_mismatch":
        b = b[:, :-1].contiguous()
    elif case == "geometry":
        b = b[:-1]
    elif case == "a_strided":
        a = a.T.contiguous().T
    elif case == "b_strided":
        b = b.T.contiguous().T
    elif case == "misaligned":
        a = torch.empty(a.numel() + 1, dtype=a.dtype)[1:].view_as(a)
        assert a.is_contiguous() and a.data_ptr() % 32 != 0
    activation = (
        a
        if case == "cpu"
        else _as_npu(a, npu_format=29 if case == "activation_nz" else 2)
    )
    weight = _as_npu(b, npu_format=29, device_index=int(case == "other_device"))
    assert try_gemm(activation, weight) is None
    assert not packet.default.called and not packet.out.called


class _RecordCustomGemm(TorchDispatchMode):
    def __init__(self):
        self.overloads = []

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


def _npu_inputs(m, k, n):
    import torch_npu
    from tokenspeed_kernel_npu.ops.gemm import prepare_weight_nz

    a = torch.randn((m, k), device="npu", dtype=torch.bfloat16)
    b = torch.randn((n, k), device="npu", dtype=torch.bfloat16) * 0.05
    b = torch_npu.npu_format_cast(b, 2)
    return torch_npu.npu_format_cast(a, 2), b, prepare_weight_nz(b)


@_REQUIRES_NPU
@pytest.mark.parametrize(("k", "n"), [(1024, 4096), (4096, 4096)])
@pytest.mark.parametrize("with_out", [False, True])
def test_npu_dispatch_all_supported_row_counts(npu_mm, k, n, with_out):
    if with_out and getattr(getattr(torch.ops.custom, _KERNEL), "out", None) is None:
        pytest.skip(f"installed flash_ops does not provide {_OP}.out")
    a, b, weight_nz = _npu_inputs(128, k, n)
    expected = F.linear(a, b)
    destination = (
        torch.empty((128, n), device=a.device, dtype=a.dtype) if with_out else None
    )
    overload = f"{_OP}.out" if with_out else _OP
    with _RecordCustomGemm() as calls:
        for m in range(1, 129):
            out = destination[:m] if with_out else None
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
    if out is not None:
        assert result is out

    for scale in (0.0, 0.5, -1.0):
        a.copy_(torch.randn_like(a) * scale)
        expected = F.linear(a, b)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(result, expected, atol=2e-2, rtol=2e-2)
