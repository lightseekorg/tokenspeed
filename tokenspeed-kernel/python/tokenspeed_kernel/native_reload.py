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

"""Development-only native part of the forward reload transaction."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tvm_ffi

# Compatibility for wheels built before typed metadata was enabled. New
# groups get their complete schema from the installed binary, never this list.
_LEGACY_SIGNATURES = {
    "fused_topk_topp": {
        "fused_topk_topp_workspace_size": ["int", "int", "int"],
        "fused_topk_topp_renorm": ["None", *["DLTensor*"] * 5, "int", "bool", "bool"],
    },
    "mhc_big_fuse": {
        "mhc_big_fuse": [
            "None",
            *["DLTensor*"] * 8,
            "int",
            "float",
            "float",
            "int",
            "int",
            "int",
            "DLTensor*",
            "float",
            "bool",
            "int",
            "bool",
        ],
    },
}

# These libraries own state outside the drained forward or require a separate
# preload protocol. Function types do not describe that lifetime.
_REQUIRES_RESTART = {
    "trtllm_comm",
    "trtllm_mhc",  # IPC and communication workspaces
    "attn_res",  # waiting kernels require explicit preload
    "kvcacheio",  # independent cache transfers
    "dsv3_gemm",
    "cublaslt_fp4_gemm",  # native thread-local cuBLAS handles
}

# Outside the automatically reloaded packages. Even a forced Python reload
# of this module must preserve the libraries referenced by serving graphs.
_versions: dict[tuple[str, str], tvm_ffi.Module] = globals().setdefault("_versions", {})
_selected: dict[str, str] = globals().setdefault("_selected", {})


def load_prebuilt_library(name: str) -> tvm_ffi.Module:
    """Return the active module for CUDA group `name`.

    Call at launch time. Caching the return value or one of its functions
    across forwards would bypass subsequent selections.
    """
    if name in _selected:
        return _versions[name, _selected[name]]
    return _installed(name)


@functools.cache
def _installed(group: str) -> tvm_ffi.Module:
    # Changing one group must never reopen another group's startup DSO.
    from tokenspeed_kernel.thirdparty.cuda._prebuilt import _load_installed_library

    return _load_installed_library(group)


def _schema(module: tvm_ffi.Module, name: str) -> dict:
    message = f"missing or incompatible TVM FFI signature for {name}"
    try:
        module.get_function(name)
        metadata = module.get_function_metadata(name)
        if metadata:
            schema = json.loads(metadata["type_schema"])
            if schema["type"] == "ffi.Function" and schema["args"]:
                return schema
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    raise ValueError(message)


@functools.cache
def _installed_signatures(group: str) -> dict[str, dict]:
    from tokenspeed_kernel.thirdparty.cuda._prebuilt import prebuilt_library_path

    path = prebuilt_library_path(group)
    if not path.is_file():
        raise ValueError(f"no installed CUDA group {group}")
    # TVM FFI looks up individual functions but does not enumerate them.
    # Only the first explicit reload needs binutils. Read the installed
    # library, so a candidate cannot omit an export to skip validation.
    symbols = subprocess.check_output(
        ["nm", "-D", "--defined-only", "-j", str(path)], text=True
    ).splitlines()
    names = [
        s.removeprefix("__tvm_ffi_")
        for s in symbols
        if s.startswith("__tvm_ffi_")
        and not s.startswith(("__tvm_ffi__metadata_", "__tvm_ffi__doc_"))
    ]
    legacy = _LEGACY_SIGNATURES.get(group)
    if (
        legacy
        and set(names) == legacy.keys()
        and not any(s.startswith("__tvm_ffi__metadata_") for s in symbols)
    ):
        return {
            name: {"type": "ffi.Function", "args": [{"type": t} for t in types]}
            for name, types in legacy.items()
        }
    if not names or any(f"__tvm_ffi__metadata_{name}" not in symbols for name in names):
        raise ValueError(
            f"rebuild installed {group} with TVM FFI metadata before serving"
        )
    module = _installed(group)
    return {name: _schema(module, name) for name in names}


def release_inactive_native_builds() -> None:
    """Retire old builds when no outstanding graph can replay their kernels."""
    retired = _versions.keys() - _selected.items()
    if retired:
        import torch

        # Warmup (including a failed candidate) can still have pending kernels
        # on the main and sampler side streams. dlclose unregisters their code.
        torch.cuda.synchronize()
        for key in retired:
            del _versions[key]


@dataclass(frozen=True)
class _Build:
    group: str
    image: bytes = field(repr=False)
    sha256: str

    def _load(self) -> tvm_ffi.Module:
        if hashlib.sha256(self.image).hexdigest() != self.sha256:
            raise ValueError(f"{self.group} digest mismatch")
        key = (self.group, self.sha256)
        if key in _versions:
            return _versions[key]

        # A failed dlopen builds TVM's native backtrace index on every rank.
        # Reject obvious non-libraries before that first error. The dynamic
        # loader still validates the contents of a complete ELF64 header.
        if len(self.image) < 64 or not self.image.startswith(b"\x7fELF\x02"):
            raise ValueError(f"expected an ELF64 shared library for {self.group}")

        signatures = _installed_signatures(self.group)
        import torch
        import tvm_ffi

        # dlopen can return the first mapping for a reused path. Never
        # overwrite a mapped file, even when the developer publishes in place.
        # On NFS an open mapping can prevent temporary directory removal.
        with tempfile.NamedTemporaryFile(
            prefix=f"ts-{self.group}-{self.sha256}-", suffix=".so"
        ) as library:
            library.write(self.image)
            library.flush()
            module = tvm_ffi.load_module(library.name, keep_module_alive=False)
        # Let CUDA process each library registration before another dlopen
        # or a failed type check can drop the module. Deferring this until
        # batch rollback can stall cudaLaunchKernelExC on the next warmup.
        torch.cuda.synchronize()
        for name, expected in signatures.items():
            if _schema(module, name) != expected:
                raise ValueError(
                    f"missing or incompatible TVM FFI signature for {name}"
                )
        return module


@dataclass(frozen=True)
class NativeReload:
    """Immutable native builds distributed with the Python sources."""

    builds: tuple[_Build, ...]

    @classmethod
    def read(cls) -> NativeReload | None:
        """Snapshot the planner's trusted local builds, or return None if disabled."""
        directory = os.environ.get("TOKENSPEED_RELOAD_DIR")
        paths: dict[str, Path] = {}
        for group in _LEGACY_SIGNATURES:
            value = os.environ.get(f"TOKENSPEED_RELOAD_{group.upper()}")
            if value is not None:
                paths[group] = Path(value)
        if directory is None and not paths:
            return None

        # A development shell can be shared across backends. Leave ordinary
        # Python reloads alone even when the CUDA directory is inaccessible.
        from tokenspeed_kernel.platform import current_platform

        if not current_platform().is_nvidia:
            return None

        if directory is not None:
            root = Path(directory)
            if not root.is_absolute() or not root.is_dir():
                raise ValueError(f"expected an absolute reload directory: {directory}")
            for path in sorted(root.iterdir()):
                if path.suffix != ".so" or path.name.startswith("."):
                    continue
                group = path.stem
                if not group.isidentifier():
                    raise ValueError(f"invalid CUDA group name: {group}")
                if group in _REQUIRES_RESTART:
                    raise ValueError(f"CUDA group {group} requires a restart")
                if group in paths:
                    raise ValueError(f"two reload paths configured for {group}")
                paths[group] = path

        builds = []
        for group, path in paths.items():
            if not path.is_absolute() or not path.is_file():
                raise ValueError(f"expected an absolute {group} library file: {path}")
            image = path.read_bytes()
            digest = hashlib.sha256(image).hexdigest()
            if digest != _selected.get(group) or directory is None:
                builds.append(_Build(group, image, digest))
        return cls(tuple(builds)) if builds else None

    def describe(self) -> str:
        """Identify each requested group and its exact image in the reply."""
        return ", ".join(f"{b.group} sha256={b.sha256}" for b in self.builds)

    def install(self) -> Callable[[], None]:
        """Validate the whole set before changing any caller on the drained thread."""
        # A rejected batch must leave no partially staged entries, even for
        # direct callers that retain their graphs and never request retirement.
        candidates = {(b.group, b.sha256): b._load() for b in self.builds}

        # A peer can veto after local retirement. Hold the previous modules
        # until all ranks agree, including across a failed recovery capture.
        previous = _selected.copy()
        pinned = {key: _versions[key] for key in previous.items()}

        def restore() -> None:
            _versions.update(pinned)
            _selected.clear()
            _selected.update(previous)

        _versions.update(candidates)
        _selected.update((build.group, build.sha256) for build in self.builds)
        return restore
