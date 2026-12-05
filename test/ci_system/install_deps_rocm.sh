#!/bin/bash
set -e

source "$(dirname "${BASH_SOURCE[0]}")/install_kernel_deps_rocm.sh"

# PyPI's tokenspeed-mooncake wheels are CUDA builds. The ROCm build of the
# same post-release is published only to the lightseek ROCm nightly index,
# under a +rocm7.2 local version.
MOONCAKE_VERSION=0.3.13.post20261119+rocm7.2
MOONCAKE_INDEX_URL=https://lightseek.org/whl/nightly/rocm7.2

echo "=== Step 5: Install TokenSpeed Engine ==="
WORKSPACE="${WORKSPACE}" bash "${WORKSPACE}/test/ci_system/install_tokenspeed_engine.sh"

echo "=== Step 6: Install TokenSpeed ==="
# Install the ROCm tokenspeed-mooncake first: it satisfies the requirement in
# python/pyproject.toml, so the editable install below keeps it instead of
# resolving PyPI's CUDA wheel.
pip_install_with_retry pip3 install "tokenspeed-mooncake==${MOONCAKE_VERSION}" \
    --extra-index-url "${MOONCAKE_INDEX_URL}"
# tokenspeed-smg is pinned in python/pyproject.toml; pip resolves it
# from PyPI as part of the editable install below.
pip_install_with_retry pip3 install -e ./python --no-build-isolation
# Fail if that install replaced the ROCm build, as it does once
# python/pyproject.toml requires a newer tokenspeed-mooncake than
# MOONCAKE_VERSION.
python3 "${SCRIPT_DIR}/verify_rocm_stack.py" mooncake "${MOONCAKE_VERSION}"

echo ""
echo "=========================================="
echo "ROCm install completed (GFX_ARCH=${GFX_ARCH})"
echo "=========================================="
