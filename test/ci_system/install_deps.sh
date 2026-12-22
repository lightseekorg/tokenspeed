#!/bin/bash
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

set -e

# ============================================================
# Platform dispatcher
#
# AMD/ROCm runners (e.g. amd-mi350-* and amd-mi355-*) share the same
# install entry point in CI yaml configs, but need a different toolchain.
# Hand off to the ROCm-specific script when running on an AMD runner.
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${CUDA_VARIANT:-}" = "cu129" ]; then
    exec python3 "${SCRIPT_DIR}/install_deps_cu129.py"
fi
source "${SCRIPT_DIR}/package_cache.sh"
AMD_RUNNER_LABEL_PATTERNS=(*mi350* *mi355* *mi35x*)

for pat in "${AMD_RUNNER_LABEL_PATTERNS[@]}"; do
    if [[ "${CI_RUNNER_LABEL:-}" == ${pat} ]]; then
        echo "Detected AMD runner '${CI_RUNNER_LABEL}', delegating to install_deps_rocm.sh"
        exec bash "${SCRIPT_DIR}/install_deps_rocm.sh" "$@"
    fi
done

# ============================================================
# Configuration
# ============================================================
CUDA_VERSION=${CUDA_VERSION:-13.0.1}
SM=${SM:-sm100}
BUILD_AND_DOWNLOAD_PARALLEL=${BUILD_AND_DOWNLOAD_PARALLEL:-16}

export MAX_JOBS=${BUILD_AND_DOWNLOAD_PARALLEL}
export CPLUS_INCLUDE_PATH="/usr/local/cuda/include/cccl"
export C_INCLUDE_PATH="/usr/local/cuda/include/cccl"

WORKSPACE=${WORKSPACE:-$(pwd)}
CUDA_REQ="${WORKSPACE}/tokenspeed-kernel/python/requirements/cuda.txt"
configure_package_cache
configure_nvcc_cache
show_nvcc_cache_stats before

# Wrap pip install in a retry loop. PyPI's CDN occasionally returns a
# bad Content-Type for /simple/<pkg>/ pages (most recently observed for
# starlette on 2026-04-30); pip silently skips those pages, fails to
# find any version, and the resolver gives up. pip's own --retries flag
# does not retry past that warning, so we wrap the whole invocation.
pip_install_with_retry() {
    local max_attempts=5
    local attempt=1
    local delay=10
    while [ "${attempt}" -le "${max_attempts}" ]; do
        if "$@"; then
            return 0
        fi
        if [ "${attempt}" -eq "${max_attempts}" ]; then
            echo "pip install failed after ${max_attempts} attempts: $*" >&2
            return 1
        fi
        echo "pip install attempt ${attempt}/${max_attempts} failed; retrying in ${delay}s..." >&2
        sleep "${delay}"
        attempt=$((attempt + 1))
        delay=$((delay * 2))
    done
}

run_as_root() {
    if [ "$(id -u)" -eq 0 ]; then
        "$@"
    else
        sudo "$@"
    fi
}

apt_install_with_retry() {
    local max_attempts=5
    local attempt=1
    local delay=10
    while [ "${attempt}" -le "${max_attempts}" ]; do
        if run_as_root apt-get -o DPkg::Lock::Timeout=600 -o Acquire::Retries=3 update &&
            run_as_root apt-get -o DPkg::Lock::Timeout=600 -o Acquire::Retries=3 install -y "$@"; then
            return 0
        fi
        if [ "${attempt}" -eq "${max_attempts}" ]; then
            echo "apt install failed after ${max_attempts} attempts: $*" >&2
            return 1
        fi
        echo "apt install attempt ${attempt}/${max_attempts} failed; retrying in ${delay}s..." >&2
        sleep "${delay}"
        attempt=$((attempt + 1))
        delay=$((delay * 2))
    done
}

ensure_flashinfer_jit_cache() {
    # Match the Blackwell runner's preinstalled cache to the Python pin so
    # FlashInfer can use the precompiled kernels.
    if [[ "${CI_RUNNER_LABEL:-}" != gb200* && "${CI_RUNNER_LABEL:-}" != gb300* && "${CI_RUNNER_LABEL:-}" != b200* && "${CI_RUNNER_LABEL:-}" != b300* && "${CI_RUNNER_LABEL:-}" != slurm-gb200-* && "${CI_RUNNER_LABEL:-}" != slurm-gb300-* && "${CI_RUNNER_LABEL:-}" != slurm-b300-* ]]; then
        return 0
    fi

    local wheel_url
    wheel_url="$(python3 "${SCRIPT_DIR}/flashinfer_jit_cache_installer.py" \
        --requirements "${CUDA_REQ}" \
        --cuda-index "${CUINDEX}")"
    if [ -z "${wheel_url}" ]; then
        return 0
    fi

    # Since 0.7.0 the pinned wheel depends on separate architecture providers.
    local index_url="https://flashinfer.ai/whl/cu${CUINDEX}"
    if [[ "${wheel_url}" == */nightly-v* ]]; then
        index_url="https://flashinfer.ai/whl/nightly/cu${CUINDEX}"
    fi
    pip_install_with_retry pip3 install --break-system-packages \
        --force-reinstall --index-url "${index_url}" "${wheel_url}"
}

echo "=========================================="
echo "SM=${SM}, CUDA_VERSION=${CUDA_VERSION}"
echo "WORKSPACE=${WORKSPACE}"
echo "=========================================="

# ============================================================
# Step 1: Determine CUDA index and FlashInfer architecture
# ============================================================
echo "=== Step 1: Determine CUDA index and architecture ==="
TORCH_CUDA_VERSION="$(python3 -c \
    'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)"
case "${TORCH_CUDA_VERSION}" in
    12.9*) CUINDEX=129 ;;
    13.0*) CUINDEX=130 ;;
    *)
        case "${CUDA_VERSION}" in
            12.9*) CUINDEX=129 ;;
            13.0*) CUINDEX=130 ;;
            *)     CUINDEX=130 ;;
        esac
        ;;
esac
echo "PyTorch CUDA version: ${TORCH_CUDA_VERSION:-unknown}"
echo "PyTorch wheel index: cu${CUINDEX}"

case "${SM}" in
    sm103) FI_ARCH="10.3a" ;;
    sm100) FI_ARCH="10.0a" ;;
    sm90)  FI_ARCH="9.0a" ;;
    *)     echo "Unknown SM: ${SM}" && exit 1 ;;
esac
echo "FlashInfer architecture: ${FI_ARCH}"

# ============================================================
# Step 2: Upgrade base tools
# ============================================================
if ! dpkg -s openmpi-bin libopenmpi-dev libssl-dev pkg-config > /dev/null 2>&1; then
    apt_install_with_retry openmpi-bin libopenmpi-dev libssl-dev pkg-config
else
    echo "apt packages already installed, skipping apt"
fi
echo "=== Step 2: Upgrade pip/setuptools/wheel ==="
python3 -m pip install --upgrade --ignore-installed --break-system-packages \
    pip setuptools wheel

# ============================================================
# Step 3: Sync FlashInfer JIT cache on Blackwell runners
# ============================================================
echo "=== Step 3: Sync FlashInfer JIT cache on Blackwell runners ==="
ensure_flashinfer_jit_cache

# ============================================================
# Step 4: Install tokenspeed-kernel
# ============================================================
echo "=== Step 4: Install tokenspeed-kernel ==="
# Nightly flashinfer pins (X.Y.Z.devYYYYMMDD) never reach PyPI: pre-install
# the python wheel from the GitHub nightly release so tokenspeed-kernel's ==
# pin resolves against the already-installed version instead of PyPI.
FLASHINFER_PIN="$(grep -E '^flashinfer-python==' "${CUDA_REQ}" | head -n1 | tr -d '[:space:]')"
FLASHINFER_PIN_VERSION="${FLASHINFER_PIN##*==}"
if [[ "${FLASHINFER_PIN_VERSION}" =~ ^([0-9]+\.[0-9]+\.[0-9]+)\.dev([0-9]{8})$ ]]; then
    NIGHTLY_TAG="nightly-v${BASH_REMATCH[1]}-${BASH_REMATCH[2]}"
    NIGHTLY_BASE="https://github.com/flashinfer-ai/flashinfer/releases/download/${NIGHTLY_TAG}"
    NIGHTLY_WHEEL="$(cache_remote_wheel "${NIGHTLY_BASE}/flashinfer_python-${FLASHINFER_PIN_VERSION}-py3-none-any.whl")"
    # Match the cubin wheel so FlashInfer can use the precompiled kernels.
    NIGHTLY_CUBIN_WHEEL="$(cache_remote_wheel "${NIGHTLY_BASE}/flashinfer_cubin-${FLASHINFER_PIN_VERSION}-py3-none-any.whl")"
    echo "Pre-installing nightly FlashInfer Python + cubin from GitHub release: ${NIGHTLY_TAG}"
    pip_install_with_retry pip3 install --break-system-packages --no-deps \
        "${NIGHTLY_WHEEL}" "${NIGHTLY_CUBIN_WHEEL}"
fi
cd ${WORKSPACE}
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu${CUINDEX}"
pip_install_with_retry pip3 install -r "${CUDA_REQ}" --no-build-isolation
TOKENSPEED_KERNEL_BACKEND=cuda FLASHINFER_CUDA_ARCH_LIST="${FI_ARCH}" \
pip_install_with_retry pip3 install tokenspeed-kernel/python/ --no-build-isolation -v
show_nvcc_cache_stats after

# ============================================================
# Step 5: Install TokenSpeed Engine (with the C++ scheduler)
# ============================================================
echo "=== Step 5: Install TokenSpeed Engine ==="
WORKSPACE="${WORKSPACE}" bash "${SCRIPT_DIR}/install_tokenspeed_engine.sh"

# ============================================================
# Step 6: Install TokenSpeed
# ============================================================
echo "=== Step 6: Install TokenSpeed ==="
# tokenspeed-smg is pinned in python/pyproject.toml; pip resolves it
# from PyPI as part of the editable install below.
pip_install_with_retry pip3 install -e "./python" \
    --extra-index-url https://download.pytorch.org/whl/cu${CUINDEX}

# ============================================================
# Step 7: Optionally override tokenspeed-mla with in-tree source
# ============================================================
# Set by the NVIDIA PR test workflows when the diff touches
# `tokenspeed-mla/`. Without this override CI exercises whichever
# `tokenspeed-mla` version is pinned in
# `tokenspeed-kernel/python/requirements/cuda-thirdparty.txt` and the
# in-tree change is silently ignored.
if [ "${INSTALL_TOKENSPEED_MLA_FROM_SOURCE:-0}" = "1" ]; then
    echo "=== Step 7: Reinstall tokenspeed-mla from in-tree source ==="
    pip_install_with_retry pip3 install --break-system-packages \
        --force-reinstall --no-deps "${WORKSPACE}/tokenspeed-mla"
fi

# ============================================================
# Step 8: Pin critical kernel deps to exact versions
# Published packages can be reused when their pins are already satisfied.
# Source installs above still need rebuilding even without a version bump.
# ============================================================
echo "=== Step 8: Pin critical kernel deps ==="
pin_version() {
    # Extract exact-pinned package specs, including optional extras.
    local pkg="$1"
    grep -E "^${pkg}(\[[^]]+\])?==" "${CUDA_REQ}" | head -n1 | tr -d '[:space:]'
}
CUDA_MAJOR="${CUDA_VERSION%%.*}"
CUTLASS_DSL_SPEC="$(pin_version nvidia-cutlass-dsl)"
if [ -n "${CUTLASS_DSL_SPEC}" ]; then
    CUTLASS_DSL_VERSION="${CUTLASS_DSL_SPEC##*==}"
    CUTLASS_DSL_DEPS=(
        "nvidia-cutlass-dsl==${CUTLASS_DSL_VERSION}"
        "nvidia-cutlass-dsl-libs-base==${CUTLASS_DSL_VERSION}"
        "nvidia-cutlass-dsl-libs-core==${CUTLASS_DSL_VERSION}"
        "nvidia-cutlass-dsl-libs-cu${CUDA_MAJOR}==${CUTLASS_DSL_VERSION}"
    )
    echo "Ensuring pinned Cutlass DSL packages: ${CUTLASS_DSL_DEPS[*]}"
    pip_install_with_retry pip3 install --break-system-packages \
        --no-deps "${CUTLASS_DSL_DEPS[@]}"
fi

FLASHINFER_PYTHON_SPEC="$(pin_version flashinfer-python)"
if [ -n "${FLASHINFER_PYTHON_SPEC}" ]; then
    FLASHINFER_VERSION="${FLASHINFER_PYTHON_SPEC##*==}"
    case "${FLASHINFER_VERSION}" in
        0.6.18) FLASHINFER_CUBIN_SHA256="2dd65c0fcfc6bc44c67f148530de5372979c2e3d260e47935730f94156d4d873" ;;
        0.7.0) FLASHINFER_CUBIN_SHA256="f1821e11ad4ea9666a09c2b04cc16b1e34f601296dc7a7b689649281c0358a9c" ;;
        0.7.1rc2) FLASHINFER_CUBIN_SHA256="7c8e7dc24ca8d97c00bc0709fc6b0882676c8a7fd65bf2dbc8021b88f4ec3c0f" ;;
        0.7.1) FLASHINFER_CUBIN_SHA256="502eaa5f71e768950ada429618481a886388fcb34a5da6a2258979713cbaa327" ;;
        0.7.2) FLASHINFER_CUBIN_SHA256="31704fa5b2562d459d34c67cee9e80e0abb96c82f89943d542276d5a92c88079" ;;
        0.7.2.post1) FLASHINFER_CUBIN_SHA256="1998c7006bcc06ee5dd3208a682af247382c6710d6b370a961381262c04c11f0" ;;
        0.7.3) FLASHINFER_CUBIN_SHA256="115b96065fa2dcc1674c74fcb0544ec2890a6fa4a8519b2251d1f6ab3d780093" ;;
        0.7.4) FLASHINFER_CUBIN_SHA256="8af62986f52e8cd29d1eaef7ecc63c441c1c214bd33175019a8f548a128bc2e2" ;;
        0.7.5) FLASHINFER_CUBIN_SHA256="d9e45f4b025d1fd81ad99dc73a2d865e1037b1313fe7bc04de8bfb4d2612a71c" ;;
        0.7.6) FLASHINFER_CUBIN_SHA256="e96f034a667dd726f7dcd693f2cbce96ccca488e6fe6b1e4c3e249f56d0a3219" ;;
        0.7.7) FLASHINFER_CUBIN_SHA256="713a28645f6ca3a46fd7b78311a1a432aef63e80b59caf71a4c7166443be4a33" ;;
        0.7.8) FLASHINFER_CUBIN_SHA256="fafb513bf4f891ebfcafd66fda374cdd4c5ea329a9c61f5cffd392ea12ef50c9" ;;
        *) echo "No SHA256 pinned for flashinfer-cubin ${FLASHINFER_VERSION}" >&2; exit 1 ;;
    esac
    # Nightlies version as X.Y.Z.devYYYYMMDD but tag as nightly-vX.Y.Z-YYYYMMDD,
    # and never reach PyPI, so their python wheel also comes from the release.
    FLASHINFER_RELEASE_BASE="https://github.com/flashinfer-ai/flashinfer/releases/download"
    if [[ "${FLASHINFER_VERSION}" =~ ^([0-9]+\.[0-9]+\.[0-9]+)\.dev([0-9]{8})$ ]]; then
        FLASHINFER_RELEASE_TAG="nightly-v${BASH_REMATCH[1]}-${BASH_REMATCH[2]}"
        FLASHINFER_PYTHON_SPEC="$(cache_remote_wheel "${FLASHINFER_RELEASE_BASE}/${FLASHINFER_RELEASE_TAG}/flashinfer_python-${FLASHINFER_VERSION}-py3-none-any.whl")"
    else
        FLASHINFER_RELEASE_TAG="v${FLASHINFER_VERSION}"
    fi
    FLASHINFER_CUBIN_WHEEL_URL="${FLASHINFER_RELEASE_BASE}/${FLASHINFER_RELEASE_TAG}/flashinfer_cubin-${FLASHINFER_VERSION}-py3-none-any.whl"
    echo "Ensuring pinned FlashInfer Python: ${FLASHINFER_PYTHON_SPEC}"
    pip_install_with_retry pip3 install --break-system-packages \
        --no-deps "${FLASHINFER_PYTHON_SPEC}"
    if installed_wheel_matches flashinfer-cubin "${FLASHINFER_VERSION}" "${FLASHINFER_CUBIN_SHA256}"; then
        echo "Pinned FlashInfer cubin is already installed; skipping reinstall."
    else
        FLASHINFER_CUBIN_WHEEL_SOURCE="$(cache_remote_wheel "${FLASHINFER_CUBIN_WHEEL_URL}" "${FLASHINFER_CUBIN_SHA256}")"
        echo "Installing FlashInfer cubin from GitHub Release: ${FLASHINFER_CUBIN_WHEEL_URL}"
        pip_install_with_retry pip3 install --break-system-packages \
            --force-reinstall --no-deps "${FLASHINFER_CUBIN_WHEEL_SOURCE}"
    fi
else
    echo "No FlashInfer Python pin found in ${CUDA_REQ}; skipping FlashInfer installs."
fi

THIRDPARTY_REQ="${WORKSPACE}/tokenspeed-kernel/python/requirements/cuda-thirdparty.txt"
FA4_SPEC="$(grep -E '^tokenspeed-fa4(\[[^]]+\])?==' "${THIRDPARTY_REQ}" | head -n1 | tr -d '[:space:]')"
if [ -n "${FA4_SPEC}" ]; then
    echo "Ensuring pinned FA4: ${FA4_SPEC}"
    pip_install_with_retry pip3 install --break-system-packages \
        --no-deps "${FA4_SPEC}"
else
    echo "No tokenspeed-fa4 pin found in ${THIRDPARTY_REQ}; skipping FA4 reinstall."
fi

# ============================================================
# Step 9: Fix Triton ptxas (CUDA 13+ only)
# ============================================================
echo "=== Step 9: Fix Triton ptxas ==="
if [ "${CUDA_VERSION%%.*}" = "13" ]; then
    TRITON_BIN="/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/bin"
    if [ -d "${TRITON_BIN}" ]; then
        rm -f "${TRITON_BIN}/ptxas" 2>/dev/null || run_as_root rm -f "${TRITON_BIN}/ptxas" 2>/dev/null || true
        ln -sf /usr/local/cuda/bin/ptxas "${TRITON_BIN}/ptxas" 2>/dev/null || run_as_root ln -sf /usr/local/cuda/bin/ptxas "${TRITON_BIN}/ptxas" 2>/dev/null || true
    fi
fi

echo "=== Verify installed Torch and native kernel dependencies ==="
python3 - "${CUDA_REQ}" "${CUINDEX}" "${SCRIPT_DIR}" <<'PY'
import importlib.metadata
import os
import sys
from pathlib import Path

import torch
from packaging.requirements import Requirement

sys.path.insert(0, sys.argv[3])
from flashinfer_jit_cache_installer import install_url_if_needed

checked_packages = (
    "torch",
    "flashinfer-python",
    "nvidia-cudnn-frontend",
)
requirements = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith(tuple(f"{name}==" for name in checked_packages)):
        requirement = Requirement(line)
        requirements[requirement.name] = requirement
requirements["flashinfer-cubin"] = Requirement(
    f"flashinfer-cubin{requirements['flashinfer-python'].specifier}"
)
for name in (*checked_packages, "flashinfer-cubin"):
    installed = torch.__version__ if name == "torch" else importlib.metadata.version(name)
    print(f"Installed {name}=={installed}", flush=True)
    if installed not in requirements[name].specifier:
        raise SystemExit(f"Installed {name}=={installed} does not satisfy {requirements[name]}")
expected_cuda = f"{sys.argv[2][:-1]}.{sys.argv[2][-1]}"
print(f"Torch CUDA runtime: {torch.version.cuda}", flush=True)
if torch.version.cuda != expected_cuda:
    raise SystemExit(f"Expected Torch CUDA {expected_cuda}, got {torch.version.cuda}")
if os.environ.get("CI_RUNNER_LABEL", "").startswith(
    ("gb200", "gb300", "b200", "b300", "slurm-gb200-", "slurm-gb300-", "slurm-b300-")
):
    url, expected, installed = install_url_if_needed(Path(sys.argv[1]), sys.argv[2])
    print(f"Installed flashinfer-jit-cache=={installed}", flush=True)
    if url is not None:
        raise SystemExit(f"FlashInfer JIT cache or providers do not match {expected}")
PY

echo ""
echo "=========================================="
echo "Installed successfully! CUDA_VERSION=${CUDA_VERSION}, SM=${SM}"
echo "=========================================="
