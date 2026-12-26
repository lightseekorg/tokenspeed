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

"""Reuse pre-lowering MLIR for explicitly selected deterministic CuTe kernels."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import sys
import tempfile
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)


class TraceRequest(NamedTuple):
    kernel: Any
    compiler: TraceCompiler
    options: str


# Only the outer compile of the object passed by the caller can opt in. Nested
# compilations (including the DSL's own helpers) keep tracing normally.
current_request: ContextVar[TraceRequest | None] = ContextVar(
    "cute_trace_request", default=None
)


class TraceCompiler:
    """Opt in a closed set of pure, single-launch CuTe kernels at import time.

    Args:
        sources: Names of modules or packages used in tracing, including helpers.
            A package includes all submodules loaded at registration time.
            Trace results must depend only on these sources, plain kernel fields,
            arguments and DSL settings. No external state, runtime code replacement
            or trace side effects are allowed.
    """

    def __init__(self, *sources: str):
        self.sources = sources
        # A worker can still run old Python code after a source edit. Never
        # publish its trace under the new file's key while waiting for reload.
        self.imported = _snapshot(sources)

    def unchanged(self) -> bool:
        return self.imported is not None and self.imported == _snapshot(self.sources)

    def __call__(self, kernel: Any, *args: Any, options: str) -> Any:
        """Forward a fresh kernel, positional inputs and options to cute.compile."""
        from cutlass import cute

        token = current_request.set(TraceRequest(kernel, self, options))
        try:
            return cute.compile(kernel, *args, options=options)
        finally:
            current_request.reset(token)


class _Unsupported(Exception):
    """A value outside the closed set of supported static inputs."""


def _static(value: Any, modules: set[str]) -> Any:
    if value is None or type(value) in (int, bool, str):
        return value
    if isinstance(value, type) and value.__module__ == "cutlass.base_dsl.typing":
        return ("dtype", value.__qualname__)
    cls = type(value)
    if cls.__module__ not in modules or any(
        "__slots__" in vars(base) for base in cls.__mro__
    ):
        raise _Unsupported
    fields = tuple((k, _static(v, modules)) for k, v in vars(value).items())
    return cls.__module__, cls.__qualname__, fields


def _snapshot(sources: tuple[str, ...]) -> tuple | None:
    # Include helpers without importing anything on behalf of the caller.
    # A lazy import during tracing also invalidates the snapshot before save.
    names = set(sources)
    prefixes = tuple(f"{name}." for name in names)
    loaded = sys.modules.copy()
    names.update(name for name in loaded if name.startswith(prefixes))
    try:
        return tuple(_source(loaded.get(name)) for name in sorted(names))
    except (_Unsupported, OSError):
        # A sourceless installation still supports ordinary cute.compile.
        return None


def _source(module: ModuleType | None) -> tuple:
    if not isinstance(module, ModuleType):
        raise _Unsupported
    path = vars(module).get("__file__")
    if not path or not path.endswith(".py"):
        raise _Unsupported
    constants = tuple(
        (name, value)
        for name, value in vars(module).items()
        if name.isupper() and type(value) in (bool, int, float, str)
    )
    # MLIR locations carry the source path. Moving identical files can
    # change the module hash that a fresh trace would produce.
    return (
        module.__name__,
        path,
        hashlib.sha256(Path(path).read_bytes()).digest(),
        constants,
    )


def _arguments(call: dict, sources: tuple) -> tuple:
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Uint32
    from cutlass.base_dsl.runtime.jit_arg_adapters import is_argument_constexpr
    from cutlass.cute.runtime import _FakeStream, _Tensor

    func = call["funcBody"]
    modules = {name for name, *_ in sources}
    if func.__module__ not in modules or func.__closure__:
        raise _Unsupported
    arguments = []
    args, sig = call["args"], call["sig"]
    for index, (arg, param) in enumerate(
        zip(args, sig.parameters.values(), strict=True)
    ):
        if is_argument_constexpr(arg, param.annotation, param.name, index, func):
            arguments.append(("constant", _static(arg, modules)))
        elif type(arg) is _Tensor:
            arguments.append(("tensor", _static(arg.element_type, modules)))
        elif type(arg) in (_FakeStream, int, CUstream, Float32, Uint32):
            # Only the type of a runtime scalar or stream affects the IR.
            arguments.append(("runtime", type(arg).__module__, type(arg).__qualname__))
        else:
            raise _Unsupported

    return tuple(arguments)


def specialization(dsl: Any, call: dict, request: TraceRequest) -> tuple | None:
    """Identify the Python trace inputs left out of MLIR's argument types."""
    sources = request.compiler.imported
    if (
        sources is None
        or not call["args"]
        or len(call["args"]) != len(call["sig"].parameters)
        or call["args"][0] is not request.kernel
        or call["kwonlyargs"]
        or call["gpu_module_attrs"]
        or call["location"] is not None
        or dsl.num_kernels
        or dsl.kernel_info
        or dsl._trace_finalize_hooks
        or dsl._scoped_trace_finalize_hooks.get()
        or _diagnostics_enabled(dsl)
        or not request.compiler.unchanged()
    ):
        return None
    try:
        arguments = _arguments(call, sources)
    except _Unsupported:
        return None
    func = call["funcBody"]
    return (
        request.options,
        sources,
        func.__module__,
        func.__qualname__,
        call["function_name"],
        tuple(map(str, call["func_types"])),
        arguments,
    )


def _diagnostics_enabled(dsl: Any) -> bool:
    # These modes require the original Python trace or its source locations.
    env = dsl.envar
    return (
        env.enable_pyir
        or env.enable_optimization_warnings
        or env.debug
        or env.print_after_preprocessor
        or dsl.compile_options.generate_line_info
        or env.dryrun
        or env.loc_tracebacks
        or env.keep_tokens
        or env.print_ir
    )


def _path(dsl: Any, key: bytes) -> Path:
    from cutlass.base_dsl.cache_helpers import get_default_generated_ir_path

    return Path(get_default_generated_ir_path(dsl.name)) / f"trace_{key.hex()}.bin"


def load(dsl: Any, key: bytes, ir: Any, name: str) -> Any:
    path = _path(dsl, key)
    try:
        data = path.read_bytes()
        # Bind the kernel symbol and the bytecode to the requested key. A
        # misplaced but otherwise well-formed entry must also miss.
        if hashlib.sha256(key + data[32:]).digest() != data[:32]:
            raise ValueError("trace digest mismatch")
        symbol, bytecode = data[32:].split(b"\0", 1)
        kernel = symbol.decode()
        module = dsl.build_module(ir.Module.parse(bytecode), name)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        logger.warning(f"Ignoring invalid CuTe trace {path}: {error}")
        return None
    dsl.kernel_info[kernel] = {}
    dsl.num_kernels = 1
    return module


def save(dsl: Any, key: bytes, result: tuple) -> None:
    # Only a single bare launch can be reconstructed from its symbol alone.
    module, module_hash, return_value = result
    if (
        module_hash is not None
        or return_value is not None
        or dsl.launch_inner_count
        or dsl.num_kernels != 1
        or len(dsl.kernel_info) != 1
        or any(dsl.kernel_info.values())
    ):
        return
    symbol = next(iter(dsl.kernel_info))
    path = _path(dsl, key)
    buf = io.BytesIO()
    buf.write(symbol.encode() + b"\0")
    module.operation.write_bytecode(buf)
    data = buf.getvalue()
    try:
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / path.name
            tmp.write_bytes(hashlib.sha256(key + data).digest() + data)
            os.replace(tmp, path)
    except OSError as error:
        logger.warning(f"Cannot save CuTe trace {path}: {error}")
