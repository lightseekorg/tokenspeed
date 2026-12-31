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

"""In-tree PEP 517/660 build backend for tokenspeed_kernel.

Supplies the selected backend's native build requirements to the build frontend
through ``get_requires_for_build_wheel`` and ``get_requires_for_build_editable``
so isolated builds install them into the isolated build environment instead of
invoking a nested ``pip install`` against the caller's Python prefix.
"""

from __future__ import annotations

import ctypes
import os
import shutil
from contextlib import contextmanager
from pathlib import Path

from setuptools import build_meta as _orig
from setuptools.build_meta import (  # noqa: F401
    build_sdist,
    get_requires_for_build_sdist,
    prepare_metadata_for_build_editable,
    prepare_metadata_for_build_wheel,
)

ROOT = Path(__file__).resolve().parent
REQUIREMENTS_DIR = ROOT / "requirements"
BACKEND_ENV = "TOKENSPEED_KERNEL_BACKEND"
VALID_BACKENDS = {"cuda", "rocm", "npu", "ppu"}
SKIP_NESTED_PIP_ENV = "_TOKENSPEED_KERNEL_SKIP_NESTED_PIP"


def _is_cuda_platform() -> bool:
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = os.environ.get("FLASHINFER_NVCC", f"{cuda_home}/bin/nvcc")

    def toolkit_available() -> bool:
        if shutil.which(nvcc) is not None:
            return True
        return (Path(cuda_home) / "bin" / "nvcc").exists()

    for lib_name in ("libcuda.so.1", "libcuda.so"):
        try:
            libcuda = ctypes.CDLL(lib_name)
            break
        except OSError:
            pass
    else:
        return toolkit_available()

    try:
        if libcuda.cuInit(0) != 0:
            return toolkit_available()
        count = ctypes.c_int()
        if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return toolkit_available()
        if count.value > 0:
            return True
    except AttributeError:
        pass

    return toolkit_available()


def _is_rocm_platform() -> bool:
    rocm_env_names = (
        "ROCM_HOME",
        "ROCM_PATH",
        "ROCM_VERSION",
        "HIP_PATH",
        "HIP_PLATFORM",
    )
    if any(os.environ.get(name) for name in rocm_env_names):
        return True
    if shutil.which("hipcc") is not None:
        return True
    if Path("/dev/kfd").exists():
        return True
    return Path("/opt/rocm").exists()


def _selected_backend() -> str:
    override = os.environ.get(BACKEND_ENV, "").strip().lower()
    if override:
        if override not in VALID_BACKENDS:
            valid = ", ".join(sorted(VALID_BACKENDS))
            raise RuntimeError(f"{BACKEND_ENV} must be one of: {valid}")
        return override

    # The PPU SDK also provides CUDA compatibility tools.
    if shutil.which("hgcc") is not None:
        return "ppu"
    if _is_cuda_platform():
        return "cuda"
    if _is_rocm_platform():
        return "rocm"

    raise RuntimeError(
        "Unable to detect CUDA, ROCm, or PPU for tokenspeed_kernel dependencies. "
        f"Set {BACKEND_ENV} to one of: {', '.join(sorted(VALID_BACKENDS))}."
    )


def _read_requirements(path: Path, seen=None) -> list[str]:
    seen = seen or set()
    path = path.resolve()
    if path in seen:
        return []
    seen.add(path)

    requirements = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        include = None
        if line.startswith("-r ") or line.startswith("--requirement "):
            include = line.split(maxsplit=1)[1]
        elif line.startswith("-r") and len(line) > 2:
            include = line[2:].strip()
        elif line.startswith("--requirement="):
            include = line.split("=", maxsplit=1)[1].strip()
        if include:
            requirements.extend(_read_requirements(path.parent / include, seen))
            continue
        if line.startswith("-"):
            # Installer options such as --extra-index-url are not valid
            # project dependency metadata.
            continue
        requirements.append(line)
    return requirements


def _backend_build_requires() -> list[str]:
    backend = _selected_backend()
    if backend != "cuda":
        return []
    if os.environ.get("TOKENSPEED_KERNEL_CUDA_VARIANT") == "cu129":
        # The cu129 recipe pre-installs its CUDA 12 dependencies into the venv.
        return []
    return _read_requirements(REQUIREMENTS_DIR / "cuda.txt")


@contextmanager
def _without_nested_pip():
    previous = os.environ.get(SKIP_NESTED_PIP_ENV)
    os.environ[SKIP_NESTED_PIP_ENV] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(SKIP_NESTED_PIP_ENV, None)
        else:
            os.environ[SKIP_NESTED_PIP_ENV] = previous


def get_requires_for_build_wheel(config_settings=None) -> list[str]:
    """Return build requirements for PEP 517 wheel builds."""
    return list(
        dict.fromkeys(
            [
                *_orig.get_requires_for_build_wheel(config_settings),
                *_backend_build_requires(),
            ]
        )
    )


def get_requires_for_build_editable(config_settings=None) -> list[str]:
    """Return build requirements for PEP 660 editable wheel builds."""
    return list(
        dict.fromkeys(
            [
                *_orig.get_requires_for_build_editable(config_settings),
                *_backend_build_requires(),
            ]
        )
    )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Build a wheel without invoking nested pip installs."""
    with _without_nested_pip():
        return _orig.build_wheel(
            wheel_directory,
            config_settings=config_settings,
            metadata_directory=metadata_directory,
        )


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    """Build an editable wheel without invoking nested pip installs."""
    with _without_nested_pip():
        return _orig.build_editable(
            wheel_directory,
            config_settings=config_settings,
            metadata_directory=metadata_directory,
        )
