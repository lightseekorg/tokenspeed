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

"""
Build and package tokenspeed_kernel.

This script will automatically detect the CUDA or ROCm backend and install the
appropriate dependencies, and compile the native kernels for the selected
backend.

Dependency handling
===================

Dependencies are split by purpose:

* requirements/<backend>.txt contains core build and runtime dependencies.
* requirements/<backend>-thirdparty.txt contains external packages built for
  that backend, such as kernel libraries and Mooncake.

Both files are combined into install_requires and recorded in wheel
metadata. Isolated PEP 517 wheel and editable builds receive the selected
backend's native build requirements from ``_build_backend.py`` and skip the
nested pip install; legacy direct ``setup.py`` invocations install the CUDA
core requirements before compiling. Third-party dependencies are installed by
the outer package installer from the generated metadata. They are not optional
despite being kept in a separate file.

TOKENSPEED_KERNEL_CUDA_VARIANT=cu129 selects CUDA 12 CuTe metadata and omits
CUDA-13-only KDA AOT. The outer installer supplies these dependencies, so the
cu129 build omits them from the PEP 517 build hooks and skips the nested pip
install.

Kernel compilation
==================

Compiles .cu files into shared libraries (.so) loaded via tvm_ffi.load_module().
On systems without an NVIDIA CUDA build target, the build is skipped and the
package installs as a pure-Python stub. Cached CUDA binaries carry a toolchain
identity, so CUDA 12/13 and architecture changes invalidate them in either
direction. The cu129 source recipe always rebuilds its in-tree CUDA kernels.
"""

import importlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import site
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from setuptools import Command, find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.develop import develop
from setuptools.command.editable_wheel import editable_wheel

ROOT = Path(__file__).resolve().parent
REQUIREMENTS_DIR = ROOT / "requirements"
THIRDPARTY_DIR = ROOT / "tokenspeed_kernel" / "thirdparty"
BASE_VERSION = "0.1.5"
DEFAULT_CUDA_ARCHS = ("100a", "103a")


def _load_build_backend():
    backend_path = ROOT / "_build_backend.py"
    module = sys.modules.get("_build_backend")
    if (
        module is not None
        and getattr(module, "__file__", None) is not None
        and Path(module.__file__).resolve() == backend_path
    ):
        return module
    spec = importlib.util.spec_from_file_location(
        "_tokenspeed_kernel_build_backend", backend_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load build backend from {backend_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_build_backend = _load_build_backend()
BACKEND_ENV = _build_backend.BACKEND_ENV
VALID_BACKENDS = _build_backend.VALID_BACKENDS
SKIP_NESTED_PIP_ENV = _build_backend.SKIP_NESTED_PIP_ENV
_is_cuda_platform = _build_backend._is_cuda_platform
_is_rocm_platform = _build_backend._is_rocm_platform
_selected_backend = _build_backend._selected_backend
_read_requirements = _build_backend._read_requirements

# CUDA kernels source and output directories
CUDA_CSRC_DIR = THIRDPARTY_DIR / "cuda" / "csrc"
CUDA_OBJS_DIR = THIRDPARTY_DIR / "cuda" / "objs"

# JIT kernels source directory (no pre-compilation, just need sources available)

CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")
NVCC = os.environ.get("FLASHINFER_NVCC", f"{CUDA_HOME}/bin/nvcc")
CXX = os.environ.get("CXX", "g++")


def _version_date() -> str:
    override = os.environ.get("TOKENSPEED_KERNEL_VERSION_DATE")
    if override:
        return override

    source_date_epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if source_date_epoch:
        return datetime.fromtimestamp(int(source_date_epoch), tz=timezone.utc).strftime(
            "%Y%m%d"
        )

    return datetime.now(timezone.utc).strftime("%Y%m%d")


def _git_sha() -> str:
    override = os.environ.get("TOKENSPEED_KERNEL_GIT_SHA") or os.environ.get(
        "GIT_COMMIT"
    )
    if override:
        return override[:8].ljust(8, "0")

    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short=8", "HEAD"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()[:8]
            .ljust(8, "0")
        )
    except (OSError, subprocess.CalledProcessError):
        return "00000000"


def _git_branch() -> str:
    for env_name in (
        "TOKENSPEED_KERNEL_GIT_BRANCH",
        "GITHUB_REF_NAME",
    ):
        branch = os.environ.get(env_name)
        if branch:
            return branch.removeprefix("refs/heads/")

    github_ref = os.environ.get("GITHUB_REF")
    if github_ref:
        return github_ref.removeprefix("refs/heads/")

    try:
        return subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _nightly_release_candidate() -> str:
    """Return the release-candidate part of a manual nightly's version, or "".

    TOKENSPEED_KERNEL_RELEASE_CANDIDATE=N (or rcN) adds rcN before the nightly's
    date suffix. A release candidate sorts below every nightly with the same
    base version, so it neither collides with the scheduled nightly of its date
    nor shadows a nightly that satisfies the install.

    Raises:
        ValueError: If the value is set but is not a release-candidate number.
    """
    raw = os.environ.get("TOKENSPEED_KERNEL_RELEASE_CANDIDATE", "")
    if not raw:
        return ""
    match = re.fullmatch(r"(?:rc)?([0-9]+)", raw.strip(), flags=re.IGNORECASE)
    if match is None:
        raise ValueError(
            "Nightly release candidate must be a number such as 1 (or rc1)"
        )
    return f"rc{int(match.group(1))}"


def _package_version() -> str:
    if os.environ.get("TOKENSPEED_KERNEL_NIGHTLY") == "true":
        version_date = _version_date()
        if (
            len(version_date) != 8
            or not version_date.isascii()
            or not version_date.isdigit()
        ):
            raise ValueError("Nightly version date must be YYYYMMDD")
        datetime.strptime(version_date, "%Y%m%d")
        return f"{BASE_VERSION}{_nightly_release_candidate()}.post{version_date}"

    if os.environ.get("TOKENSPEED_KERNEL_RELEASE_CANDIDATE"):
        raise ValueError(
            "TOKENSPEED_KERNEL_RELEASE_CANDIDATE applies to nightly builds only"
        )
    if _git_branch().startswith("release/"):
        return BASE_VERSION

    return f"{BASE_VERSION}.dev{_version_date()}+git{_git_sha()}"


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
    if match is None:
        raise ValueError(f"Invalid requirement: {requirement!r}")
    return re.sub(r"[-_.]+", "-", match.group(0)).lower()


def _selected_install_requires() -> list[str]:
    backend = _selected_backend()
    requirements = _read_requirements(REQUIREMENTS_DIR / f"{backend}.txt")
    requirements.extend(
        _read_requirements(REQUIREMENTS_DIR / f"{backend}-thirdparty.txt")
    )

    # The cu129 source recipe supplies CUDA 12 dependencies before building.
    # Keep the CUDA 12-compatible Torch 2.14 stack and replace the CUDA 13
    # CuTe runtime with its CUDA 12 counterpart.
    if (
        backend == "cuda"
        and os.environ.get("TOKENSPEED_KERNEL_CUDA_VARIANT") == "cu129"
    ):
        cu129_overrides = {
            "torch": "torch==2.14.0+cu126",
            "torchvision": "torchvision==0.29.0+cu126",
            "tokenspeed-deepgemm": "tokenspeed-deepgemm==2.9.4.post20261126",
            "tokenspeed-flashmla": "tokenspeed-flashmla==1.0.0.post20260924",
            "tokenspeed-fast-hadamard-transform": "tokenspeed-fast-hadamard-transform==1.1.0.post20260920",
        }
        overridden = set()
        updated = []
        for requirement in requirements:
            name = _requirement_name(requirement)
            if name in cu129_overrides:
                updated.append(cu129_overrides[name])
                overridden.add(name)
            else:
                updated.append(requirement)
        missing = sorted(cu129_overrides.keys() - overridden)
        if missing:
            raise ValueError(
                f"cu129 requirements are missing expected packages: {', '.join(missing)}"
            )
        requirements = [
            requirement.replace(
                "nvidia-cutlass-dsl[cu13]", "nvidia-cutlass-dsl"
            ).replace("nvidia-cutlass-dsl-libs-cu13", "nvidia-cutlass-dsl-libs-cu12")
            for requirement in updated
        ]

    deduped = []
    seen = set()
    for requirement in requirements:
        if requirement not in seen:
            deduped.append(requirement)
            seen.add(requirement)
    return deduped


def _pip_verbose_args(verbose) -> list[str]:
    try:
        level = int(verbose)
    except (TypeError, ValueError):
        level = 1 if verbose else 0
    return ["-" + ("v" * min(level, 3))] if level > 0 else []


def _refresh_python_install_paths() -> None:
    """Expose packages installed by subprocess pip to this build process."""
    candidates = []
    for paths in (site.getsitepackages(), site.getusersitepackages()):
        if isinstance(paths, str):
            candidates.append(paths)
        else:
            candidates.extend(paths)

    for path in candidates:
        if path and Path(path).exists():
            site.addsitedir(str(path))

    importlib.invalidate_caches()


def _install_backend_build_requirements(verbose) -> None:
    backend = _selected_backend()
    if (
        backend == "cuda"
        and os.environ.get("TOKENSPEED_KERNEL_CUDA_VARIANT") == "cu129"
    ):
        # Nested pip would read the default CUDA 13 requirements. The cu129
        # installer already resolved the adjusted metadata into this venv.
        return
    print(f"Installing {backend} build requirements before native build")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(REQUIREMENTS_DIR / f"{backend}.txt"),
            "--no-build-isolation",
        ]
        + _pip_verbose_args(verbose)
    )

    # The same setup.py process imports build deps immediately after pip adds
    # them. If pip created user site-packages during this run, that path was not
    # present when Python started, so add site paths before resolving headers.
    _refresh_python_install_paths()


def _ensure_cuda_compiler() -> None:
    if shutil.which(NVCC) is None:
        raise RuntimeError(f"CUDA backend selected but nvcc was not found: {NVCC}")


# Groups compiled without -use_fast_math, to match torch or Python bit for bit.
PRECISE_MATH_GROUPS = frozenset(
    {"eagle_harness_tree", "eagle_harness_policy", "eagle4_candidate"}
)

# Kernel groups: each entry produces one .so file.
# Format: (name, [source_files], extra_ldflags) or
#         (name, [source_files], extra_ldflags, extra_cflags)
# The 4-tuple form lets a kernel append nvcc flags on top of the global set —
# e.g., fused_topk_topp needs ``--expt-extended-lambda`` for CUB lambdas.
KERNEL_GROUPS = [
    ("ple_host_gather", [CUDA_CSRC_DIR / "ple_host_gather.cu"], []),
    (
        "rope",
        [
            CUDA_CSRC_DIR / "rope.cu",
            CUDA_CSRC_DIR / "flashinfer_rope_binding.cu",
        ],
        [],
    ),
    (
        "dsv4_attention",
        [
            CUDA_CSRC_DIR / "dsv4_topk.cu",
            CUDA_CSRC_DIR / "dsv4_attention_binding.cu",
        ],
        [],
    ),
    (
        "dsv3_gemm",
        [
            CUDA_CSRC_DIR / "dsv3_router_gemm_float_out.cu",
            CUDA_CSRC_DIR / "dsv3_router_gemm.cu",
            CUDA_CSRC_DIR / "dsv3_router_gemm_binding.cu",
        ],
        ["-lcublas", "-lcublasLt"],
    ),
    (
        "marlin",
        [
            CUDA_CSRC_DIR / "gptq_marlin_repack.cu",
            CUDA_CSRC_DIR / "flashinfer_marlin_binding.cu",
        ],
        [],
    ),
    (
        "marlin_moe",
        [
            CUDA_CSRC_DIR / "marlin_moe" / "marlin_moe_binding.cu",
        ],
        [],
        # -I marlin_moe/include first: the vendored Marlin GEMM only needs a
        # tiny scalar_type.hpp + dtype-alias prelude (a trimmed drop-in).
        # -std=c++20 is for scalar_type's constexpr; nvcc keeps the last -std,
        # overriding the global c++17.
        [
            f"-I{CUDA_CSRC_DIR / 'marlin_moe' / 'include'}",
            "-std=c++20",
            "-Wno-deprecated-gpu-targets",
        ],
    ),
    (
        "routing",
        [
            CUDA_CSRC_DIR / "routing_flash.cu",
        ],
        [],
    ),
    (
        "sampling_chain",
        [
            CUDA_CSRC_DIR / "sampling_chain.cu",
            CUDA_CSRC_DIR / "flashinfer_sampling_chain_binding.cu",
        ],
        [],
    ),
    (
        "fused_topk_topp",
        [
            CUDA_CSRC_DIR / "fused_topk_topp" / "fused_topk_topp.cu",
            CUDA_CSRC_DIR / "fused_topk_topp" / "fused_topk_topp_binding.cu",
        ],
        [],
        # --expt-extended-lambda is required by air_topk_stable.cuh's CUB usage.
        ["--expt-extended-lambda"],
    ),
    (
        "rmsnorm_fused_parallel",
        [
            CUDA_CSRC_DIR / "rmsnorm_fused_parallel.cu",
            CUDA_CSRC_DIR / "flashinfer_rmsnorm_fused_parallel_binding.cu",
        ],
        [],
    ),
    (
        "merge_state",
        [
            CUDA_CSRC_DIR / "merge_state.cu",
        ],
        [],
    ),
    (
        "eagle_harness_tree",
        [
            CUDA_CSRC_DIR / "eagle_harness_tree.cu",
        ],
        [],
    ),
    (
        "eagle_harness_policy",
        [
            CUDA_CSRC_DIR / "eagle_harness_policy.cu",
        ],
        [],
    ),
    (
        "eagle4_candidate",
        [
            CUDA_CSRC_DIR / "eagle4_candidate.cu",
        ],
        [],
    ),
    (
        # Device-side CUDA graph launch needs relocatable device code linked with cudadevrt.
        "eagle_harness_chain",
        [
            CUDA_CSRC_DIR / "eagle_harness_chain.cu",
        ],
        ["-lcudadevrt"],
        ["-rdc=true"],
    ),
    (
        "mhc_big_fuse",
        [
            CUDA_CSRC_DIR / "mhc_big_fuse.cu",
        ],
        [],
    ),
    (
        "flashinfer_softmax",
        [
            CUDA_CSRC_DIR / "flashinfer_softmax.cu",
        ],
        [],
    ),
    (
        "silu_fuse_block_quant",
        [
            CUDA_CSRC_DIR / "silu_and_mul_fuse_block_quant.cu",
            CUDA_CSRC_DIR / "silu_and_mul_fuse_block_quant_ep.cu",
        ],
        [],
    ),
    (
        "silu_fuse_nvfp4_quant",
        [
            CUDA_CSRC_DIR / "silu_and_mul_fuse_nvfp4_quant.cu",
        ],
        [],
    ),
    (
        "moe_finalize_fuse_shared",
        [
            CUDA_CSRC_DIR / "moe_finalize_fuse_shared.cu",
        ],
        [],
    ),
    (
        "kvcacheio",
        [
            CUDA_CSRC_DIR / "kvcacheio_transfer.cu",
            CUDA_CSRC_DIR / "flashinfer_kvcacheio_binding.cu",
        ],
        [],
    ),
    (
        "lm_head_gemm",
        [
            CUDA_CSRC_DIR / "lm_head_gemm.cu",
            CUDA_CSRC_DIR / "lm_head_gemm_binding.cu",
        ],
        [],
    ),
    ("trtllm_mhc", [CUDA_CSRC_DIR / "trtllm_mnnvl_mhc.cu"], []),
    (
        "trtllm_comm",
        [
            CUDA_CSRC_DIR / "trtllm_allreduce.cu",
            CUDA_CSRC_DIR / "trtllm_allreduce_fusion.cu",
            CUDA_CSRC_DIR / "trtllm_mnnvl_allreduce_fusion.cu",
            CUDA_CSRC_DIR / "trtllm_mnnvl_sandwich_norm.cu",
            CUDA_CSRC_DIR / "trtllm_reducescatter_fusion.cu",
            CUDA_CSRC_DIR / "trtllm_allgather_fusion.cu",
        ],
        [],
    ),
    (
        "attn_res",
        [
            CUDA_CSRC_DIR / "attn_res" / "attn_res_fwd_online_v2.cu",
            CUDA_CSRC_DIR / "attn_res" / "attn_res_fwd_token.cu",
            CUDA_CSRC_DIR / "attn_res_binding.cu",
        ],
        [],
    ),
    (
        "dsv3_fused_a_gemm",
        [
            CUDA_CSRC_DIR / "dsv3_fused_a_gemm.cu",
            CUDA_CSRC_DIR / "dsv3_fused_a_gemm_binding.cu",
        ],
        [],
    ),
    (
        "indexer_topk",
        [
            CUDA_CSRC_DIR / "indexer_topk.cu",
            CUDA_CSRC_DIR / "indexer_topk_binding.cu",
        ],
        [],
    ),
    (
        "trtllm_fp8_quant",
        [
            CUDA_CSRC_DIR / "trtllm_fp8_quant.cu",
            CUDA_CSRC_DIR / "trtllm_fp8_quant_binding.cu",
        ],
        [],
    ),
    (
        "cublaslt_fp4_gemm",
        [
            CUDA_CSRC_DIR / "cublaslt_fp4_gemm.cu",
            CUDA_CSRC_DIR / "cublaslt_fp4_gemm_binding.cu",
        ],
        ["-lcublas", "-lcublasLt"],
    ),
]


class CudaKernelBuilder:
    def __init__(self, kernel_groups, verbose: bool):
        self.kernel_groups = kernel_groups
        self.verbose = verbose

    # Target GPU architectures: detect from the CUDA driver or use env var override.
    # FLASHINFER_CUDA_ARCH_LIST is accepted for compatibility, but TokenSpeed
    # docs prefer TOKENSPEED_CUDA_ARCH=100 on GB200.
    def _normalize_cuda_arch(self, arch):
        has_suffix = arch.endswith("a")
        arch_clean = arch.rstrip("a")
        if "." in arch_clean:
            major_s, minor_s = arch_clean.split(".", 1)
            major = int(major_s)
            minor = int(minor_s)
        else:
            major = int(arch_clean[:-1])
            minor = int(arch_clean[-1])
        suffix = "a" if has_suffix or major >= 9 else ""
        return f"{major}{minor}{suffix}"

    def _detect_cuda_archs(self):
        archs = set()

        arch_list = os.environ.get("FLASHINFER_CUDA_ARCH_LIST", "")
        if arch_list:
            for arch in arch_list.split():
                archs.add(self._normalize_cuda_arch(arch))
            return archs

        direct = os.environ.get("TOKENSPEED_CUDA_ARCH", "")
        if direct:
            archs.add(self._normalize_cuda_arch(direct))
            return archs

        archs.update(DEFAULT_CUDA_ARCHS)
        nvcc_version = self._nvcc_toolkit_version()
        if nvcc_version is not None and nvcc_version >= (13, 4):
            archs.add("107a")
        return archs

    def _site_paths(self):
        paths = []
        try:
            paths.extend(site.getsitepackages())
        except Exception:
            pass
        paths.extend(sys.path)

        seen = set()
        for raw_path in paths:
            if not raw_path:
                continue
            path = Path(raw_path).expanduser()
            path_str = str(path)
            if path.exists() and path_str not in seen:
                seen.add(path_str)
                yield path

    def _read_cuda_header_version(self, include_dir: Path):
        header = include_dir / "cuda_runtime_api.h"
        if not header.exists():
            return None

        try:
            for line in header.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if line.startswith("#define CUDART_VERSION"):
                    parts = line.split()
                    if len(parts) >= 3:
                        version = int(parts[2])
                        return version // 1000, (version % 1000) // 10
        except (OSError, ValueError):
            return None

        return None

    def _nvcc_toolkit_version(self):
        try:
            output = subprocess.check_output(
                [NVCC, "--version"],
                stderr=subprocess.STDOUT,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None

        marker = "release "
        for line in output.splitlines():
            if marker not in line:
                continue
            version_text = line.split(marker, 1)[1].split(",", 1)[0].strip()
            parts = version_text.split(".")
            if len(parts) >= 2:
                try:
                    return int(parts[0]), int(parts[1])
                except ValueError:
                    return None
        return None

    def _cuda_toolkit_roots(self):
        roots = [Path(CUDA_HOME)]

        seen = set()
        for root in roots:
            root_str = str(root)
            if root.exists() and root_str not in seen:
                seen.add(root_str)
                yield root

    def _resolve_include_dirs(self):
        dirs = [str(CUDA_CSRC_DIR / "include"), str(CUDA_CSRC_DIR)]
        seen = set(dirs)

        def _add_dir(path: Path) -> None:
            path_str = str(path)
            if path.exists() and path_str not in seen:
                dirs.append(path_str)
                seen.add(path_str)

        def _is_complete_cuda_include(path: Path) -> bool:
            return all(
                (path / header).exists() for header in ("cuda_runtime.h", "cublas_v2.h")
            )

        found_toolkit_headers = False
        for cuda_root in self._cuda_toolkit_roots():
            cuda_include = cuda_root / "include"
            if not _is_complete_cuda_include(cuda_include):
                continue
            _add_dir(cuda_include)
            if (cuda_include / "cccl").exists():
                _add_dir(cuda_include / "cccl")
            found_toolkit_headers = True
            break

        # Do not mix wheel CUDA headers with an available toolkit.
        if not found_toolkit_headers:
            nvcc_version = self._nvcc_toolkit_version()
            found_wheel_headers = False
            for base_path in self._site_paths():
                for candidate in sorted(
                    base_path.glob("nvidia/cu*/include"), reverse=True
                ):
                    if not _is_complete_cuda_include(candidate):
                        continue
                    # The nvidia-cuda-runtime wheels may lag the nvcc minor
                    # version. Mixing them trips CCCL's toolkit compatibility
                    # check, so only use matching fallback headers.
                    header_version = self._read_cuda_header_version(candidate)
                    if (
                        nvcc_version
                        and header_version
                        and header_version != nvcc_version
                    ):
                        if self.verbose:
                            print(
                                "Skipping CUDA include with mismatched toolkit "
                                f"version: {candidate} "
                                f"({header_version[0]}.{header_version[1]} != nvcc "
                                f"{nvcc_version[0]}.{nvcc_version[1]})"
                            )
                        continue
                    _add_dir(candidate)
                    if (candidate / "cccl").exists():
                        _add_dir(candidate / "cccl")
                    found_wheel_headers = True
                    break
                if found_wheel_headers:
                    break

        try:
            tvm_ffi = importlib.import_module("tvm_ffi")
            _add_dir(Path(tvm_ffi.__file__).parent / "include")
        except ImportError:
            pass

        # flashinfer bundles TRT-LLM internal FP4 helpers
        # (tensorrt_llm/kernels/quantization_utils.cuh: cvt_warp_fp16_to_fp4,
        # silu_and_mul, cvt_quant_to_fp4_get_sf_out_offset). Expose them so
        # our own fused silu+mul+nvfp4 kernel can reuse them.
        try:
            flashinfer = importlib.import_module("flashinfer")
            fi_root = Path(flashinfer.__file__).parent / "data"
            for sub in (
                fi_root / "csrc" / "nv_internal",
                fi_root / "csrc" / "nv_internal" / "include",
                fi_root / "include",
                fi_root / "cutlass" / "include",
            ):
                _add_dir(sub)
            spdlog = fi_root / "spdlog" / "include"
            if (spdlog / "spdlog" / "spdlog.h").exists():
                _add_dir(spdlog)
                return dirs
        except ImportError:
            pass
        if (Path("/usr/include") / "spdlog" / "spdlog.h").exists():
            _add_dir(Path("/usr/include"))

        return dirs

    def _resolve_cuda_lib_flags(self):
        cuda_home = Path(CUDA_HOME)
        lib_candidates = []
        for cuda_root in self._cuda_toolkit_roots():
            lib_candidates.extend([cuda_root / "lib64", cuda_root / "lib"])
        for base in self._site_paths():
            lib_candidates.extend(
                sorted(Path(base).glob("nvidia/cu*/lib"), reverse=True)
            )

        seen_lib_dirs = set()
        unique_lib_candidates = []
        for candidate in lib_candidates:
            candidate_str = str(candidate)
            if candidate.exists() and candidate_str not in seen_lib_dirs:
                unique_lib_candidates.append(candidate)
                seen_lib_dirs.add(candidate_str)
        lib_candidates = unique_lib_candidates
        self._cuda_library_dirs = lib_candidates

        cuda_lib_dir = lib_candidates[0] if lib_candidates else cuda_home / "lib64"
        for candidate in lib_candidates:
            if (candidate / "libcudart.so").exists() or list(
                candidate.glob("libcudart.so.*")
            ):
                cuda_lib_dir = candidate
                break

        flags = [f"-L{lib_dir}" for lib_dir in lib_candidates] or [f"-L{cuda_lib_dir}"]
        cuda_stubs_dir = cuda_lib_dir / "stubs"
        if cuda_stubs_dir.exists():
            flags.append(f"-L{cuda_stubs_dir}")

        cudart_so = cuda_lib_dir / "libcudart.so"
        cudart_versioned = sorted(cuda_lib_dir.glob("libcudart.so.*"))
        if cudart_so.exists():
            flags.append("-lcudart")
        elif cudart_versioned:
            flags.append(f"-l:{cudart_versioned[-1].name}")
        else:
            flags.append("-lcudart")

        flags.append("-lcuda")
        return flags

    def _resolve_library_ldflag(self, ldflag):
        if not ldflag.startswith("-l") or ldflag.startswith("-l:"):
            return ldflag

        lib_name = ldflag[2:]
        for lib_dir in getattr(self, "_cuda_library_dirs", []):
            if (lib_dir / f"lib{lib_name}.so").exists():
                return ldflag
            versioned = sorted(lib_dir.glob(f"lib{lib_name}.so.*"))
            if versioned:
                return f"-l:{versioned[-1].name}"
        return ldflag

    def _prepare_cuda_toolchain_env(self):
        path = os.environ.get("PATH", "")
        path_entries = [entry for entry in path.split(os.pathsep) if entry]
        candidates = [Path(NVCC).resolve().parent]

        for cuda_root in self._cuda_toolkit_roots():
            candidates.append(cuda_root / "bin")
            candidates.append(cuda_root / "nvvm" / "bin")

        for base in self._site_paths():
            for cuda_root in sorted(Path(base).glob("nvidia/cu*"), reverse=True):
                candidates.append(cuda_root / "bin")
                candidates.append(cuda_root / "nvvm" / "bin")

        for candidate in reversed(candidates):
            candidate_str = str(candidate)
            if candidate.exists() and candidate_str not in path_entries:
                path_entries.insert(0, candidate_str)
        if path_entries:
            os.environ["PATH"] = os.pathsep.join(path_entries)

    def _compile_one(self, src, obj, nvcc_flags, include_dirs, extra_cflags=()):
        include_flags = [f"-I{d}" for d in include_dirs]
        launcher = shlex.split(os.environ.get("TOKENSPEED_KERNEL_NVCC_LAUNCHER", ""))
        cmd = (
            launcher
            + [NVCC]
            + nvcc_flags
            + list(extra_cflags)
            + include_flags
            + ["-c", str(src), "-o", str(obj)]
        )
        subprocess.check_call(cmd)
        return obj

    def _build_identity(self, compile_flags, include_dirs, link_flags):
        """Identify the compiler/ABI inputs that source mtimes cannot describe."""
        version = self._nvcc_toolkit_version()
        if version is None:
            # An unusual compiler wrapper may still build successfully; never
            # trust an old artifact when its CUDA toolkit cannot be identified.
            return None
        return {
            "format": 1,
            "cuda_version": list(version),
            "nvcc": str(Path(shutil.which(NVCC) or NVCC).resolve()),
            "cxx": str(Path(shutil.which(CXX) or CXX).resolve()),
            "cuda_home": str(Path(CUDA_HOME).resolve()),
            "compile_flags": list(compile_flags),
            "include_dirs": list(include_dirs),
            "link_flags": list(link_flags),
        }

    @staticmethod
    def _matches_build_identity(path: Path, identity) -> bool:
        if identity is None:
            return False
        try:
            return json.loads(path.read_text()) == identity
        except (OSError, ValueError):
            return False

    def run(self):
        self.build_to(CUDA_OBJS_DIR)

    def build_to(self, output: Path):
        self._prepare_cuda_toolchain_env()
        max_jobs = int(os.environ.get("MAX_JOBS", min(os.cpu_count() or 1, 16)))
        total_sources = sum(len(entry[1]) for entry in self.kernel_groups)

        archs = self._detect_cuda_archs()
        gencode_flags = [
            f"-gencode=arch=compute_{a},code=sm_{a}" for a in sorted(archs)
        ]
        nvcc_flags = [
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            # Emit type schemas from the same typed exports as the launchers.
            "-DTVM_FFI_DLL_EXPORT_INCLUDE_METADATA=1",
            "-use_fast_math",
            "--expt-relaxed-constexpr",
            "--compiler-options=-fPIC",
            "-DFLASHINFER_ENABLE_BF16",
            "-DFLASHINFER_ENABLE_F16",
            "-DENABLE_BF16",
            "-DENABLE_FP8",
        ] + gencode_flags
        include_dirs = self._resolve_include_dirs()
        ldflags = ["-shared"] + self._resolve_cuda_lib_flags()
        build_identity = self._build_identity(nvcc_flags, include_dirs, ldflags)

        # Ensure output directory exists
        output.mkdir(parents=True, exist_ok=True)

        stale_groups = []
        skipped_groups = 0
        for entry in self.kernel_groups:
            name, sources, extra_ldflags = entry[0], entry[1], entry[2]
            extra_cflags = entry[3] if len(entry) > 3 else []
            out_dir = output / name
            out_dir.mkdir(parents=True, exist_ok=True)
            so_path = out_dir / f"{name}.so"
            identity_path = out_dir / "build-identity.json"
            group_identity = (
                build_identity
                | {
                    "extra_cflags": list(extra_cflags),
                    "extra_ldflags": list(extra_ldflags or []),
                    "precise_math": name in PRECISE_MATH_GROUPS,
                }
                if build_identity is not None
                else None
            )
            # The opt-in recipe deliberately rebuilds every time. Other CUDA
            # installs may use mtimes only after matching the actual toolchain:
            # returning from cu129 to cu134 must not reuse the cu129 binary.
            if (
                os.environ.get("TOKENSPEED_KERNEL_CUDA_VARIANT") != "cu129"
                and so_path.exists()
                and self._matches_build_identity(identity_path, group_identity)
                and all(
                    so_path.stat().st_mtime > src.stat().st_mtime for src in sources
                )
            ):
                skipped_groups += 1
                continue
            # A failed rebuild must invalidate the previous identity, even if
            # its old .so remains. Only a successful link publishes a new one.
            identity_path.unlink(missing_ok=True)
            stale_groups.append(
                (name, sources, extra_ldflags, extra_cflags, so_path, group_identity)
            )

        stale_sources = sum(len(srcs) for _, srcs, _, _, _, _ in stale_groups)
        print(
            f"Building {len(stale_groups)}/{len(self.kernel_groups)} kernel group(s) "
            f"({stale_sources}/{total_sources} files, {max_jobs} parallel jobs)..."
        )
        if skipped_groups and self.verbose:
            print(f"Skipped {skipped_groups} up-to-date kernel group(s)")

        if not stale_groups:
            return

        with ThreadPoolExecutor(max_workers=max_jobs) as executor:
            group_meta = []
            futures = []
            for (
                name,
                sources,
                extra_ldflags,
                extra_cflags,
                so_path,
                identity,
            ) in stale_groups:
                out_dir = so_path.parent
                objects = []
                group_nvcc_flags = (
                    [flag for flag in nvcc_flags if flag != "-use_fast_math"]
                    if name in PRECISE_MATH_GROUPS
                    else nvcc_flags
                )
                for src in sources:
                    obj = out_dir / (src.stem + ".o")
                    objects.append(obj)
                    futures.append(
                        executor.submit(
                            self._compile_one,
                            str(src),
                            str(obj),
                            group_nvcc_flags,
                            include_dirs,
                            extra_cflags,
                        )
                    )
                group_meta.append(
                    (name, objects, extra_ldflags, extra_cflags, so_path, identity)
                )

            for future in as_completed(futures):
                future.result()

        for name, objects, extra_ldflags, extra_cflags, so_path, identity in group_meta:
            if "-rdc=true" in extra_cflags:
                # Relocatable device code links its device side with nvcc first.
                dlink = so_path.parent / f"{name}_dlink.o"
                subprocess.check_call(
                    [NVCC, *gencode_flags, "--compiler-options=-fPIC", "-dlink"]
                    + [str(o) for o in objects]
                    + [*extra_ldflags, "-o", str(dlink)]
                )
                objects = [*objects, dlink]
            extra_ldflags = [
                self._resolve_library_ldflag(ldflag) for ldflag in (extra_ldflags or [])
            ]
            link_cmd = (
                [CXX]
                + [str(o) for o in objects]
                + ldflags
                + extra_ldflags
                + ["-o", str(so_path)]
            )
            subprocess.check_call(link_cmd)
            if identity is not None:
                identity_path = so_path.parent / "build-identity.json"
                temporary = identity_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(identity, sort_keys=True) + "\n")
                temporary.replace(identity_path)


class BuildKernels(build_ext):
    """Compile CUDA kernels into .so files for the CUDA backend."""

    def run(self):
        if _selected_backend() != "cuda":
            print(
                f"CUDA backend not selected; skipping CUDA kernel build. "
                f"{self.distribution.get_name()}"
            )
            return

        _ensure_cuda_compiler()
        verbose = bool(getattr(self, "verbose", False))
        CudaKernelBuilder(KERNEL_GROUPS, verbose=verbose).run()


class BuildReload(Command):
    description = "Publish selected CUDA groups for ts reload-forward"
    user_options = [("groups=", None, "Comma-separated CUDA kernel group names")]

    def initialize_options(self):
        self.groups = None

    def finalize_options(self):
        requested = {name.strip() for name in (self.groups or "").split(",")}
        unknown = requested - {entry[0] for entry in KERNEL_GROUPS}
        if unknown:
            raise ValueError(
                f"Expected --groups with known CUDA groups, got {sorted(unknown)}"
            )
        self.groups = [entry for entry in KERNEL_GROUPS if entry[0] in requested]

    def run(self):
        if _selected_backend() != "cuda":
            raise RuntimeError("build_reload requires the CUDA backend")
        root = Path(os.environ.get("TOKENSPEED_RELOAD_DIR", ""))
        if not root.is_absolute() or not root.is_dir():
            raise ValueError(
                "Set TOKENSPEED_RELOAD_DIR to an existing absolute directory"
            )
        if root.resolve().is_relative_to(CUDA_OBJS_DIR.resolve()):
            raise ValueError("Publish outside the installed CUDA library directory")
        _ensure_cuda_compiler()
        # Build from scratch (including header edits). A failed compile or
        # link leaves every published library and the installed package intact.
        with tempfile.TemporaryDirectory(dir=root) as directory:
            staging = Path(directory)
            CudaKernelBuilder(self.groups, verbose=bool(self.verbose)).build_to(staging)
            for name, *_ in self.groups:
                (staging / name / f"{name}.so").replace(root / f"{name}.so")


class BuildNative(Command):
    description = "Build CUDA kernels"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        backend = _selected_backend()
        if backend != "cuda":
            print("CUDA backend not selected; skipping CUDA kernel build")
            return
        if not os.environ.get(SKIP_NESTED_PIP_ENV):
            _install_backend_build_requirements(getattr(self, "verbose", False))

        self.run_command("build_ext")


class EditableWheelWithBuild(editable_wheel):
    """Ensure kernels are built during `pip install -e .` (PEP 660)."""

    def run(self):
        self.run_command("build_native")
        super().run()


class DevelopWithBuild(develop):
    """Ensure kernels are built during `setup.py develop`."""

    def run(self):
        self.run_command("build_native")
        super().run()


class BuildPyWithBuild(build_py):
    """Ensure kernels and vendored deps are built for regular installs."""

    def run(self):
        self.run_command("build_native")
        super().run()


setup(
    name="tokenspeed_kernel",
    version=_package_version(),
    install_requires=_selected_install_requires(),
    packages=find_packages(),
    package_data={
        "tokenspeed_kernel.ops.communication": [
            "_cuda/*.cu",
            "_cuda/*.cuh",
        ],
        # Committed TunableOp results (tuned BLAS solutions), one per GPU.
        "tokenspeed_kernel.ops.gemm": ["_cublaslt/configs/*.csv"],
        "tokenspeed_kernel.ops.gemm._hipblaslt": ["configs/*.csv"],
        "tokenspeed_kernel.thirdparty.cuda": [
            "objs/**/*.so",
            "csrc/full_vocab_scoring.cu",
            "csrc/full_vocab_scoring_topk.cuh",
            "csrc/full_vocab_scoring_LICENSE",
            "csrc/kimi3_router.cu",
            # Vendored FlashInfer/Cake Kimi-K3 front programs, JIT-built like the router.
            "csrc/kimi3_latent_front/*.cu",
            "csrc/kimi3_latent_front/*.h",
            # Vendored vLLM fused index scoring + top-k, JIT-built against DeepGEMM.
            "csrc/fused_mqa_topk/*",
            # Vendored Lamport protocol and FFI headers for the optional JIT extension.
            "csrc/tvm_ffi_utils.h",
            "csrc/pdl.cuh",
            "csrc/include/**/*.h",
            "csrc/include/**/*.cuh",
        ],
        # Vendored sonic-sampler: its license and provenance.
        "tokenspeed_kernel.thirdparty.sonic_sampler": [
            "LICENSE",
            "README.md",
        ],
        # Optional JIT adapters: fused AllGather quantization, the
        # stand-alone block-scaled batched GEMM, and the routed MXFP4 SiTU
        # MoE's stand-alone trtllm-gen FC1 (with its FC2 config queries).
        "tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor": [
            "LICENSE",
            "NOTICE",
        ],
        "tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts": [
            "prims_ts_attn_score_configs.json",
        ],
        "tokenspeed_kernel.thirdparty.flashinfer": [
            "allgather_quant.cu",
            "sm90_moe.patch",
            "trtllm_block_scaled_bmm.cu",
            "trtllm_mxfp4_situ_fc1.cu",
        ],
        # Vendored MiniMax MSA CuTe sources: cute/ has no __init__.py (it is
        # loaded via the upstream sys.path bootstrap), so ship it as data.
        "tokenspeed_kernel.thirdparty.msa": [
            "README.md",
            "cute/**/*.py",
            "cute/**/*.cu",
            "cute/README.md",
            "cute/requirements.txt",
            # nvcc-JIT FMHA sources: compiled at runtime by jit.py, so the
            # kernel sources and headers must ship with the wheel.
            "csrc/*.cu",
            "csrc/*.h",
            "csrc/*.jinja",
            "csrc/include/*",
        ],
        "tokenspeed_kernel.thirdparty.vllm_recoverssm": ["LICENSE"],
        # Petit Gluon compiles its small HIP VMM binding lazily on first use.
        "tokenspeed_kernel.thirdparty.gluon_petit": [
            "LICENSE.txt",
            "README.md",
            "lib/pybind/*.cc",
            "lib/pybind/*.h",
        ],
    },
    cmdclass={
        "build_native": BuildNative,
        "build_reload": BuildReload,
        "build_ext": BuildKernels,
        "build_py": BuildPyWithBuild,
        "editable_wheel": EditableWheelWithBuild,
        "develop": DevelopWithBuild,
    },
)
