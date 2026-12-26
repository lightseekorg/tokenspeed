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

"""Persist ``cute.compile`` binaries across processes in CuTe DSL's file cache.

cutlass-dsl keeps compiled modules in an on-disk cache (``CUTE_DSL_CACHE_DIR``),
but only for direct ``@cute.jit`` calls: ``cute.compile`` passes
``no_cache=True``, so every process recompiles every kernel it compiles ahead
of time (MLIR pipeline, ptxas). This wraps ``BaseDSL.compile_and_cache``, the
one point every compilation passes after tracing, and lets those compilations
use the same cache under a key that covers what can change the binary: the
traced module's hash (its IR, cutlass-dsl's version, the DSL's compile-affecting
environment and compile options), the source of the kernel's defining module,
the installed cutlass-dsl version, the GPU architecture, the compile options
and, with ``--enable-tvm-ffi``, the TVM-FFI argument spec. cutlass-dsl attaches
the TVM-FFI entry only after compiling, so the traced module does not see it:
an explicit stream and the TVM-FFI environment stream trace the same IR but
need different entries. A hit skips lowering and ptxas. Selected kernels also
cache the original IR before this lookup (see _cute_trace_cache).

CuTe DSL's own switches apply: ``CUTE_DSL_DISABLE_FILE_CACHING`` or
``CUTE_DSL_NO_CACHE`` turn it off (for the experimental DSL too), and keeping
PTX/CUBIN/SASS artifacts compiles afresh. Entries of every cutlass-dsl DSL go
to CuTe DSL's directory unless the DSL's own ``<NAME>_CACHE_DIR`` is set. That
directory is ``CUTE_DSL_CACHE_DIR``; when it is unset, installing the cache sets
it to ``$XDG_CACHE_HOME/tokenspeed/cute-dsl`` (``~/.cache`` without
``XDG_CACHE_HOME``), beside TokenSpeed's FlashInfer autotune cache, because
cutlass-dsl's own default under ``$TMPDIR`` starts empty in every new container.
A directory that cannot be written leaves the cache off. Like Triton's cache it
is never pruned. A cached compilation is not kept in cutlass-dsl's in-memory
cache, so callers own their compiled functions as with plain ``cute.compile``.
cutlass-dsl writes entries atomically (a temporary directory, then a rename)
and ignores, with a warning, an entry that fails its CRC or does not load; that
kernel is recompiled.
cutlass-dsl's own helpers (``HardwareInfo``) are not cached: their traces carry
process addresses, so their keys never repeat.

``compile_and_cache`` is private to cutlass-dsl. The cache installs only on the
cutlass-dsl releases it was verified against and only when the parameters it
reads are still there; otherwise it logs one warning and leaves compilation to
cutlass-dsl exactly as without the cache. On a verified release, a call whose
arguments do not look as expected, or a failure while keying, is a bug and
raises.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import inspect
import logging
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from typing import Any

from tokenspeed_kernel import _cute_trace_cache as trace_cache

__all__ = [
    "CuteCompileCacheStats",
    "cute_compile_cache_key",
    "cute_compile_cache_stats",
    "install_cute_compile_cache",
    "uninstall_cute_compile_cache",
]

logger = logging.getLogger(__name__)

# Bump when the key's composition changes, so old entries are never matched.
_KEY_SCHEMA = "tokenspeed-cute-compile-cache-v1"

# Binary caching accepts patch releases in this inclusive range. Restoring
# trace state depends on the exact DSL release (see _verified_trace).
_TESTED_CUTLASS_DSL = ((4, 8, 0), (4, 8, 1))

# The BaseDSL.compile_and_cache parameters the cache reads or sets.
_PARAMETERS = frozenset(
    {
        "module",
        "module_hash",
        "function_name",
        "sig",
        "no_cache",
        "full_args",
        "full_kwargs",
        "funcBody",
    }
)


class _ProcessSpecificError(Exception):
    """A TVM-FFI spec value whose only description names a process address."""


@dataclass(frozen=True)
class CuteCompileCacheStats:
    """``cute.compile`` calls the cache keyed, and those that were cached.

    Attributes:
        keyed: ``cute.compile`` calls the cache computed a key for.
        hits: Keyed calls whose entry was already in the on-disk cache.
        trace_hits: Calls that restored the original IR without tracing.
    """

    keyed: int
    hits: int
    trace_hits: int = 0


def cute_compile_cache_key(
    module_hash: str,
    source_digest: str,
    cutlass_dsl_version: str,
    gpu_arch: str,
    compile_options: str,
    tvm_ffi_spec: str,
) -> str:
    """The cache key of one compilation.

    Args:
        module_hash: cutlass-dsl's hash of the traced module (IR bytecode, its
            own version, compile-affecting environment, compile options).
        source_digest: Digest of the kernel's defining module source.
        cutlass_dsl_version: Installed ``nvidia-cutlass-dsl`` version.
        gpu_arch: Target and device architecture.
        compile_options: The DSL's compile options as a string.
        tvm_ffi_spec: The TVM-FFI argument spec attached after compiling, as
            text; empty without ``--enable-tvm-ffi``.

    Returns:
        A hex digest naming the cache entry.
    """
    digest = hashlib.sha256()
    for part in (
        _KEY_SCHEMA,
        module_hash,
        source_digest,
        cutlass_dsl_version,
        gpu_arch,
        compile_options,
        tvm_ffi_spec,
    ):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


class _Cache:
    """State of the installed cache wrapping the cutlass-dsl compile entry."""

    def __init__(
        self,
        previous_compile_and_cache: Any,
        previous_trace: Any,
        cutlass_dsl_version: str,
    ) -> None:
        self.previous = previous_compile_and_cache
        self.signature = inspect.signature(previous_compile_and_cache)
        self.lock = threading.Lock()
        self.keyed = 0
        self.hits = 0
        self.trace_hits = 0
        self.previous_trace = previous_trace
        self.trace_signature = (
            inspect.signature(previous_trace) if previous_trace is not None else None
        )
        self.cutlass_dsl_version = cutlass_dsl_version

    def generate_original_ir(self, dsl: Any, *args: Any, **kwargs: Any) -> Any:
        request = trace_cache.current_request.get()
        if request is None or _switch_on("TOKENSPEED_DISABLE_CUTE_TRACE_CACHE"):
            return self.previous_trace(dsl, *args, **kwargs)

        assert self.trace_signature is not None
        bound = self.trace_signature.bind(dsl, *args, **kwargs)
        bound.apply_defaults()
        call = bound.arguments
        key = self._trace_key(dsl, call, request)
        if key is None:
            return self.previous_trace(dsl, *args, **kwargs)

        module = trace_cache.load(dsl, key, call["ir"], call["function_name"])
        if module is not None:
            with self.lock:
                self.trace_hits += 1
            # Leave the module hash unset. The binary cache must still hash
            # the restored IR and check the actual arguments and environment.
            return module, None, None
        result = self.previous_trace(dsl, *args, **kwargs)
        if request.compiler.unchanged():
            trace_cache.save(dsl, key, result)
        return result

    def _trace_key(
        self, dsl: Any, call: dict[str, Any], request: trace_cache.TraceRequest
    ) -> bytes | None:
        if not _applies(dsl, call):
            return None
        specialization = trace_cache.specialization(dsl, call, request)
        if specialization is None:
            return None
        abi = _tvm_ffi_spec(
            dsl, call["function_name"], call["sig"], call["args"], call["kwonlyargs"]
        )
        if abi is None:
            return None
        inputs = (
            "tokenspeed-cute-trace-v4",
            sys.version,
            self.cutlass_dsl_version,
            dsl.get_version().hexdigest(),
            dsl.envar.cache_key_str(),
            _gpu_arch(dsl),
            dsl.compile_options.to_str(),
            specialization,
            abi,
        )
        return hashlib.sha256(repr(inputs).encode()).digest()

    def compile_and_cache(self, dsl: Any, *args: Any, **kwargs: Any) -> Any:
        keyed = self._key(dsl, args, kwargs)
        if keyed is None:
            return self.previous(dsl, *args, **kwargs)
        # Only module_hash and no_cache differ from cutlass-dsl's call: the
        # arguments of a direct @cute.jit call, which cutlass-dsl caches itself.
        bound, key, before = keyed
        result = self.previous(*bound.args, **bound.kwargs)
        # A cached call also keeps the function in cutlass-dsl's in-memory
        # cache for the life of the process; cute.compile callers own theirs.
        _forget_in_memory(dsl, key)
        # A hit leaves the entry untouched; one that failed to load is rewritten.
        hit = before is not None and before == _entry_stat(dsl, key)
        with self.lock:
            self.keyed += 1
            self.hits += int(hit)
        logger.debug(
            f"CuTe DSL compile cache {'hit' if hit else 'miss'}: "
            f"{bound.arguments['function_name']} {key}"
        )
        return result

    def _key(
        self, dsl: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[inspect.BoundArguments, str, tuple[int, int] | None] | None:
        """The call keyed for the file cache, or None where the cache does not apply."""
        bound = self.signature.bind(dsl, *args, **kwargs)
        call = bound.arguments
        no_cache = call["no_cache"]
        module_hash = call["module_hash"]
        if not isinstance(no_cache, bool) or not (
            module_hash is None or isinstance(module_hash, str)
        ):
            raise TypeError(
                "compile_and_cache called with "
                f"no_cache={no_cache!r}, module_hash={module_hash!r}"
            )
        if not _applies(dsl, call):
            return None
        tvm_ffi_spec = _tvm_ffi_spec(
            dsl,
            call["function_name"],
            call["sig"],
            call["full_args"],
            call["full_kwargs"],
        )
        if tvm_ffi_spec is None:
            # Left uncached, as cute.compile asked: its key could never repeat.
            logger.debug(
                f"CuTe DSL compile cache skips {call['function_name']}: its "
                "TVM-FFI spec names process addresses"
            )
            return None
        key = cute_compile_cache_key(
            dsl.get_module_hash(call["module"], call["function_name"]),
            _source_digest(call.get("funcBody")),
            self.cutlass_dsl_version,
            _gpu_arch(dsl),
            dsl.compile_options.to_str(),
            tvm_ffi_spec,
        )
        call["module_hash"] = key
        call["no_cache"] = False
        return bound, key, _entry_stat(dsl, key)


def _applies(dsl: Any, call: dict[str, Any]) -> bool:
    """Whether the file cache applies to this compilation."""
    # Only what cute.compile forced uncached; CUTE_DSL_* switches cover every
    # DSL. Kept PTX/CUBIN/SASS, from the environment or the compile options,
    # and remark output are files a hit would not write, so those
    # compilations run afresh.
    envar = dsl.envar
    options = dsl.compile_options
    func = call.get("funcBody")
    if (
        not call["no_cache"]
        or (func is not None and func.__module__.startswith("cutlass."))
        or call.get("module_hash") is not None
        or envar.no_cache
        or envar.disable_file_caching
        or _switch_on("CUTE_DSL_NO_CACHE")
        or _switch_on("CUTE_DSL_DISABLE_FILE_CACHING")
        or envar.keep_ptx
        or envar.keep_cubin
        or envar.keep_sass
        or options.dump_ptx_path is not None
        or options.dump_cubin_path is not None
        or options.dump_sass_path is not None
        or options.remark_output
    ):
        return False
    _share_cache_dir(dsl.name)
    return True


_cache: _Cache | None = None


def install_cute_compile_cache() -> bool:
    """Installs the cache, so ``cute.compile`` uses CuTe DSL's on-disk cache.

    Idempotent. Returns False where cutlass-dsl is missing and, with one
    warning, where it is a release the cache was not verified against or its
    compile entry changed; compilation is then unaffected.
    """
    global _cache
    if _cache is not None:
        return True
    try:
        from cutlass.base_dsl.dsl import BaseDSL
    except ImportError:
        return False
    previous = BaseDSL.compile_and_cache
    version = _cutlass_dsl_version()
    reason = _unsupported(BaseDSL, previous, version)
    if reason is None:
        reason = _prepare_cache_dir()
    if reason is not None:
        logger.warning(
            f"CuTe DSL compile cache off: {reason}; cute.compile compiles "
            "every kernel afresh"
        )
        return False
    previous_trace = _verified_trace(BaseDSL, version)
    cache = _Cache(previous, previous_trace, version)

    @functools.wraps(previous)
    def compile_and_cache(dsl: Any, *args: Any, **kwargs: Any) -> Any:
        return cache.compile_and_cache(dsl, *args, **kwargs)

    if previous_trace is not None:

        @functools.wraps(previous_trace)
        def generate_original_ir(dsl: Any, *args: Any, **kwargs: Any) -> Any:
            return cache.generate_original_ir(dsl, *args, **kwargs)

        BaseDSL.generate_original_ir = generate_original_ir

    BaseDSL.compile_and_cache = compile_and_cache
    _cache = cache
    return True


def _verified_trace(base_dsl: type, version: str) -> Any:
    # An extra input to tracing could affect the IR without entering the key.
    trace = getattr(base_dsl, "generate_original_ir", None)
    if version not in ("4.8.0", "4.8.1") or not callable(trace):
        return None
    expected = {
        "self",
        "ir",
        "func",
        "funcBody",
        "function_name",
        "func_types",
        "gpu_module_attrs",
        "args",
        "kwonlyargs",
        "sig",
        "location",
        "no_cache",
    }
    return trace if inspect.signature(trace).parameters.keys() == expected else None


def _unsupported(base_dsl: type, compile_and_cache: Any, version: str) -> str | None:
    """Why the cache cannot run on this cutlass-dsl, or None when it can."""
    low, high = _TESTED_CUTLASS_DSL
    release = _release(version)
    if release is None or not low <= release <= high:
        return (
            f"nvidia-cutlass-dsl {version} is outside the tested releases "
            f"{_dotted(low)} to {_dotted(high)}"
        )
    missing = _PARAMETERS - set(inspect.signature(compile_and_cache).parameters)
    if missing:
        return f"BaseDSL.compile_and_cache has no {', '.join(sorted(missing))}"
    if not callable(getattr(base_dsl, "get_module_hash", None)):
        return "BaseDSL.get_module_hash is missing"
    from cutlass.base_dsl import cache_helpers

    if not callable(getattr(cache_helpers, "get_default_generated_ir_path", None)):
        return "cutlass-dsl's get_default_generated_ir_path is missing"
    if not callable(getattr(cache_helpers.JitCacheDict, "delete", None)):
        return "cutlass-dsl's JitCacheDict.delete is missing"
    return None


def _release(version: str) -> tuple[int, int, int] | None:
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _dotted(release: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in release)


def uninstall_cute_compile_cache() -> None:
    """Restores cutlass-dsl's ``compile_and_cache`` (tests)."""
    global _cache
    if _cache is None:
        return
    from cutlass.base_dsl.dsl import BaseDSL

    BaseDSL.compile_and_cache = _cache.previous
    if _cache.previous_trace is not None:
        BaseDSL.generate_original_ir = _cache.previous_trace
    _cache = None
    if _default_cache_dir_set:
        os.environ.pop("CUTE_DSL_CACHE_DIR", None)
        _set_default_cache_dir(False)


def cute_compile_cache_stats() -> CuteCompileCacheStats | None:
    """This process's keyed compilations and hits, or None when not installed."""
    if _cache is None:
        return None
    with _cache.lock:
        return CuteCompileCacheStats(
            keyed=_cache.keyed, hits=_cache.hits, trace_hits=_cache.trace_hits
        )


def _switch_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# Whether installing set CUTE_DSL_CACHE_DIR, so uninstalling can unset it.
_default_cache_dir_set = False


def _set_default_cache_dir(value: bool) -> None:
    global _default_cache_dir_set
    _default_cache_dir_set = value


def _prepare_cache_dir() -> str | None:
    """Creates CuTe DSL's cache directory; returns why it is unwritable, or None.

    An unset ``CUTE_DSL_CACHE_DIR`` points beside TokenSpeed's other caches, in
    the environment so the ranks and workers this process starts share it.
    cutlass-dsl creates the directory outside its own error handling when it
    writes an entry, so an unwritable one would fail every cached compilation.
    """
    if not os.environ.get("CUTE_DSL_CACHE_DIR"):
        cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        if os.path.isabs(cache_home):
            os.environ["CUTE_DSL_CACHE_DIR"] = os.path.join(
                cache_home, "tokenspeed", "cute-dsl"
            )
            _set_default_cache_dir(True)
    from cutlass.base_dsl.cache_helpers import get_default_generated_ir_path

    path = get_default_generated_ir_path("CUTE_DSL")
    try:
        os.makedirs(path, exist_ok=True)
        # cutlass-dsl writes each entry through a temporary directory there.
        with tempfile.TemporaryDirectory(dir=path):
            pass
    except OSError as error:
        if _default_cache_dir_set:
            os.environ.pop("CUTE_DSL_CACHE_DIR", None)
            _set_default_cache_dir(False)
        return f"cache directory {path} cannot be written ({error})"
    return None


def _forget_in_memory(dsl: Any, key: str) -> None:
    """Drops ``key`` from cutlass-dsl's in-memory cache, detaching its finalizer."""
    dsl.jit_cache.delete(key)


def _tvm_ffi_spec(
    dsl: Any, function_name: str, sig: inspect.Signature, args: tuple, kwargs: dict
) -> str | None:
    """The TVM-FFI argument spec cutlass-dsl attaches after compiling, as text.

    Empty without ``--enable-tvm-ffi``; None when a spec value can only be
    described by a process address, so the call cannot be keyed.
    """
    if not dsl.compile_options.enable_tvm_ffi:
        return ""
    # The DSL normally attaches the converter after tracing. Both cache
    # lookups need the same ABI, including the stream convention.
    if dsl._tvm_ffi_args_spec_converter is None:
        from cutlass.cute._tvm_ffi_args_spec_converter import attach_args_spec_converter

        attach_args_spec_converter(dsl)
    params, _, _ = dsl._tvm_ffi_args_spec_converter(function_name, sig, args, kwargs)
    try:
        return _describe(params)
    except _ProcessSpecificError:
        return None


def _describe(value: Any) -> str:
    """Text for a TVM-FFI spec value that is the same in every process."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return f"[{','.join(_describe(item) for item in value)}]"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: repr(item[0]))
        return "{" + ",".join(f"{key!r}:{_describe(v)}" for key, v in items) + "}"
    if inspect.isfunction(value):
        cells = [cell.cell_contents for cell in value.__closure__ or ()]
        return (
            f"{value.__module__}.{value.__qualname__}"
            f"{_describe(cells)}{_describe(value.__defaults__)}"
        )
    if hasattr(value, "__dict__") and not inspect.ismethod(value):
        return f"{type(value).__qualname__}{_describe(vars(value))}"
    text = str(value)
    if " at 0x" in text:
        raise _ProcessSpecificError(text)
    return f"{type(value).__qualname__}:{text}"


def _share_cache_dir(dsl_name: str) -> None:
    """Points a DSL without its own cache directory at CuTe DSL's.

    cutlass-dsl names the directory per DSL (``<NAME>_CACHE_DIR``); the
    experimental DSL would otherwise fall back to a temporary directory.
    """
    variable = f"{dsl_name}_CACHE_DIR"
    if dsl_name == "CUTE_DSL" or os.environ.get(variable):
        return
    from cutlass.base_dsl.cache_helpers import get_default_generated_ir_path

    os.environ[variable] = get_default_generated_ir_path("CUTE_DSL")


def _cutlass_dsl_version() -> str:
    """The installed nvidia-cutlass-dsl release, or "" without package metadata."""
    try:
        return importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        # A source tree on the path: its release is unknown, so it is untested.
        return ""


@functools.lru_cache(maxsize=None)
def _file_digest(path: str) -> str:
    with open(path, "rb") as source:
        return hashlib.sha256(source.read()).hexdigest()


def _source_digest(func: Any) -> str:
    """Digest of the source file defining ``func``."""
    if func is None:
        return "no-function"
    path = inspect.getsourcefile(func)
    if path is None:
        return f"no-source:{func.__module__}.{func.__qualname__}"
    return _file_digest(path)


def _gpu_arch(dsl: Any) -> str:
    """The compile target and, where CUDA is up, the current device's capability."""
    import torch

    target = str(dsl.compile_options.gpu_arch or dsl.envar.arch or "")
    if not torch.cuda.is_available():
        return target
    major, minor = torch.cuda.get_device_capability()
    return f"{target}|sm_{major}{minor}"


def _entry_stat(dsl: Any, key: str) -> tuple[int, int] | None:
    """The entry's inode and modification time, or None when it is absent."""
    from cutlass.base_dsl.cache_helpers import get_default_generated_ir_path

    path = os.path.join(
        get_default_generated_ir_path(dsl.name), f"{dsl.name.lower()}_{key}.mlir"
    )
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns
