#!/bin/bash
set -e

source "$(dirname "${BASH_SOURCE[0]}")/install_kernel_deps_rocm.sh"

echo "=== Step 5: Install TokenSpeed Engine ==="
WORKSPACE="${WORKSPACE}" bash "${WORKSPACE}/test/ci_system/install_tokenspeed_engine.sh"

echo "=== Step 6: Install TokenSpeed ==="
# tokenspeed-smg is pinned in python/pyproject.toml; pip resolves it
# from PyPI as part of the editable install below.
pip_install_with_retry pip3 install -e ./python --no-build-isolation
# tokenspeed-kernel's ROCm requirements install Mooncake's ROCm build,
# tokenspeed-mooncake-rocm. Fail if it is missing or the CUDA
# tokenspeed-mooncake, which installs the same mooncake package, is present.
python3 "${SCRIPT_DIR}/verify_rocm_stack.py" mooncake \
    "${WORKSPACE}/tokenspeed-kernel/python/requirements/rocm-thirdparty.txt"

echo ""
echo "=========================================="
echo "ROCm install completed (GFX_ARCH=${GFX_ARCH})"
echo "=========================================="
