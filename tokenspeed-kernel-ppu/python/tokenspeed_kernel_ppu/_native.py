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

"""Compile native PPU operators and share the build cache across workers."""

import hashlib
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path


@cache
def load_hgcc(
    source: Path,
    namespace: str,
    headers: tuple[Path, ...] = (),
    *,
    defines: tuple[str, ...] = (),
):
    import torch
    import tvm_ffi
    from tvm_ffi.libinfo import (
        find_dlpack_include_path,
        find_include_path,
        find_libtvm_ffi,
    )

    library = Path(find_libtvm_ffi()).resolve()
    flags = [
        "-x",
        "hg",
        "-arch=ppu_15",
        "-O3",
        *(f"-D{name}" for name in defines),
        "-std=c++17",
        "-Xcompiler=-fPIC",
        "-shared",
        "-isystem",
        find_include_path(),
        "-isystem",
        find_dlpack_include_path(),
        # SAIL Torch extensions can introduce a Torch include into TVM-FFI headers.
        "-isystem",
        str(Path(torch.__file__).resolve().parent / "include"),
        str(source),
        f"-L{library.parent}",
        "-ltvm_ffi",
        "-Xlinker=-rpath",
        f"-Xlinker={library.parent}",
    ]
    binary = compile_hgcc(
        source, namespace, flags=flags, headers=headers, version=tvm_ffi.__version__
    )
    return tvm_ffi.load_module(str(binary))


def compile_hgcc(
    source: Path,
    namespace: str,
    *,
    flags: list[str],
    headers: tuple[Path, ...],
    version: str,
) -> Path:
    """Build a shared library once per source, headers, compiler and ABI version."""
    from filelock import FileLock

    compiler = shutil.which("hgcc")
    if compiler is None:
        raise RuntimeError("PPU native kernels require the SDK hgcc compiler on PATH")
    command = [compiler, *flags]
    key = hashlib.sha256(source.read_bytes())
    for header in headers:
        key.update(header.read_bytes())
    key.update(subprocess.check_output([compiler, "--version"]))
    key.update(repr((command, version)).encode())
    root = Path(os.environ.get("TVM_FFI_CACHE_DIR", Path.home() / ".cache" / "tvm-ffi"))
    folder = root / (namespace + key.hexdigest()[:24])
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / (source.stem + ".so")
    with FileLock(str(folder / "build.lock")):
        if not binary.is_file():
            temporary = folder / "building.so"
            subprocess.run([*command, "-o", str(temporary)], check=True)
            temporary.replace(binary)
    return binary
