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

"""Describe eager breaks at capture and bind them to the current worker at load."""

from __future__ import annotations

import dataclasses
import inspect
from typing import TypedDict

import torch

from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    EagerBreak,
    current_forward_ctx,
)

NCCL_SUM = "nccl.sum"
# Early TP archives used the Python method name as the communication marker.
_LEGACY_NCCL_SUM = (
    "tokenspeed.runtime.distributed.comm_backend.nccl.NcclBackend._sum_in_place"
)


def call_name(call) -> str:
    if isinstance(call, EagerBreak):
        return NCCL_SUM if call.fn is NcclBackend._sum_in_place else _name(call.fn)
    return _name(call)


def normalize_break_names(steps: list) -> None:
    for step in steps:
        breaks = step["prepared"]["breaks"]
        for i, name in enumerate(breaks):
            if name != _LEGACY_NCCL_SUM:
                continue
            call = step["calls"][i]
            check_match(call["name"], name, "legacy NCCL break")
            breaks[i] = call["name"] = NCCL_SUM


class _TensorLayout(TypedDict):
    address: int
    shape: list[int]
    stride: list[int]
    dtype: str
    device: str


def tensor_layout(t: torch.Tensor) -> _TensorLayout:
    return {
        "address": t.data_ptr(),
        "shape": list(t.shape),
        "stride": list(t.stride()),
        "dtype": str(t.dtype),
        "device": str(t.device),
    }


def _name(obj) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def check_match(actual, expected, site: str) -> None:
    if actual != expected:
        detail = ""
        if isinstance(actual, int) and isinstance(expected, int):
            detail = f" (expected {expected}, got {actual})"
        raise ValueError(f"Prefill graph archive mismatch at {site}{detail}")


def _describe(
    x, *, call: EagerBreak | None = None, module_paths: dict[int, str] | None = None
):
    # EagerBreak substitutes the live context only for direct arguments.
    if call is not None and x is not None and x is call.captured_ctx:
        return {"context": _name(type(x))}
    if isinstance(x, torch.Tensor):
        return tensor_layout(x)
    if isinstance(x, (tuple, list)):
        return [_describe(v) for v in x]
    if isinstance(x, dict):
        return {k: _describe(v) for k, v in x.items()}
    if (
        dataclasses.is_dataclass(x)
        and not isinstance(x, type)
        and x.__dataclass_params__.frozen
    ):
        return {
            "type": _name(type(x)),
            "fields": {
                f.name: _describe(getattr(x, f.name)) for f in dataclasses.fields(x)
            },
        }
    if isinstance(x, (torch.dtype, torch.device)):
        return str(x)
    if x is None or isinstance(x, (float, bool, int, str)):
        return x
    if isinstance(x, torch.nn.Module):
        if module_paths is not None and id(x) in module_paths:
            return {"module": _name(type(x)), "path": module_paths[id(x)]}
        if call is not None:
            # Non-model modules and older explicit breaks carry only the type.
            return {"module": _name(type(x))}
    if call is not None:
        if call.args and x is call.args[0] and inspect.isfunction(call.fn):
            method = inspect.getattr_static(type(x), call.fn.__name__, None)
            if inspect.unwrap(method) is call.fn:
                return {"receiver": _name(type(x))}
        from tokenspeed.runtime.distributed.comm_manager import CommManager
        from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool

        if isinstance(x, (CommManager, CachePool)):
            return {"service": _name(type(x))}
    raise ValueError(f"Unsupported prefill graph callback value {_name(type(x))}")


def _bind(
    x,
    stored,
    view,
    *,
    call: EagerBreak | None = None,
    module_paths: dict[int, str] | None = None,
):
    if call is not None and x is not None and x is call.captured_ctx:
        check_match(_describe(x, call=call), stored, "break context")
        return x
    if isinstance(x, torch.Tensor):
        address = stored["address"]
        check_match(
            {**tensor_layout(x), "address": address}, stored, "break tensor layout"
        )
        return x if x.data_ptr() == address else view(x, address)
    if isinstance(x, (tuple, list)):
        return type(x)(_bind(v, s, view) for v, s in zip(x, stored, strict=True))
    if isinstance(x, dict):
        check_match(x.keys(), stored.keys(), "break keyword arguments")
        return {k: _bind(v, stored[k], view) for k, v in x.items()}
    if dataclasses.is_dataclass(x) and x.__dataclass_params__.frozen:
        check_match(_name(type(x)), stored["type"], "break argument type")
        return dataclasses.replace(
            x,
            **{
                f.name: _bind(getattr(x, f.name), stored["fields"][f.name], view)
                for f in dataclasses.fields(x)
            },
        )
    if isinstance(x, torch.nn.Module) and "path" not in stored:
        # Explicit breaks saved before module paths were recorded.
        module_paths = None
    check_match(
        _describe(x, call=call, module_paths=module_paths), stored, "break argument"
    )
    return x


def describe_call(call, *, module_paths: dict[int, str] | None = None) -> dict:
    if isinstance(call, EagerBreak):
        return {
            "name": call_name(call),
            "args": [
                _describe(x, call=call, module_paths=module_paths) for x in call.args
            ],
            "kwargs": {
                k: _describe(v, call=call, module_paths=module_paths)
                for k, v in call.kwargs.items()
            },
            "dst": _describe(call.dst),
        }
    # Plain callbacks cannot rebind tensor addresses. Reject opaque state.
    if not inspect.isfunction(call):
        raise ValueError(
            "Prefill graph archives require a plain function or EagerBreak"
        )
    closure = inspect.getclosurevars(call)

    def describe_reference(value):
        # A prefetch callback may close over a layer and read the live batch.
        # Only registered layers have their tensors checked by the model layout.
        if value is current_forward_ctx:
            return {"function": _name(value)}
        return _describe(value, module_paths=module_paths)

    return {
        "name": _name(call),
        "nonlocals": {k: describe_reference(v) for k, v in closure.nonlocals.items()},
        "globals": {k: describe_reference(v) for k, v in closure.globals.items()},
        "defaults": _describe(call.__defaults__),
        "kwdefaults": _describe(call.__kwdefaults__),
    }


def restore_call(call, saved, view, *, module_paths: dict[int, str] | None = None):
    if not isinstance(call, EagerBreak):
        check_match(
            describe_call(call, module_paths=module_paths), saved, "eager callback"
        )
        return call
    check_match(call_name(call), saved["name"], "break function")
    check_match(_describe(call.dst), saved["dst"], "break handoff")

    check_match(call.kwargs.keys(), saved["kwargs"].keys(), "break keyword arguments")
    return dataclasses.replace(
        call,
        args=tuple(
            _bind(x, s, view, call=call, module_paths=module_paths)
            for x, s in zip(call.args, saved["args"], strict=True)
        ),
        kwargs={
            k: _bind(v, saved["kwargs"][k], view, call=call, module_paths=module_paths)
            for k, v in call.kwargs.items()
        },
    )
