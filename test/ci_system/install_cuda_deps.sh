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

# Sourced by install_deps.sh and by CPU image builds. The caller selects
# the platform and decides whether it needs a FlashInfer JIT cache.
INSTALL_CUDA_DEPS_DIR="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

cuda_wheel_index() {
    local torch_cuda="$1" toolkit="$2" expected="$3"
    if [ -n "${expected}" ]; then
        if [[ ! "${expected}" =~ ^[1-9][0-9]*\.[0-9]$ || "${torch_cuda}" != "${expected}" ]]; then
            echo "Expected Torch CUDA ${expected}, got ${torch_cuda:-unknown}" >&2
            return 1
        fi
        echo "${expected/./}"
        return
    fi

    # Keep the existing index selection for jobs without an image pin.
    # Torch 2.16 publishes cu132/cu134/cu135 wheels, but FlashInfer 0.7.8 has
    # no cu132 JIT cache and there is no cu130 Torch wheel; CUDA 13.0 and 13.2
    # images install the supported cu134 Torch and cache pair instead.
    case "${torch_cuda}" in
        12.9*) echo 129 ;;
        13.5*) echo 135 ;;
        13.*) echo 134 ;;
        *)
            case "${toolkit}" in
                12.9*) echo 129 ;;
                13.5*) echo 135 ;;
                *)     echo 134 ;;
            esac
            ;;
    esac
}

upgrade_cuda_build_tools() {
    python3 -m pip install --upgrade --ignore-installed --break-system-packages \
        pip setuptools wheel
}

# pip's own retries do not cover index pages skipped due to a bad CDN
# Content-Type. Retry the complete install when resolution fails.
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

install_flashinfer_jit_cache() {
    local requirements="$1" cuda_index="$2"
    local wheel_url
    wheel_url="$(python3 "${INSTALL_CUDA_DEPS_DIR}/flashinfer_jit_cache_installer.py" \
        --requirements "${requirements}" \
        --cuda-index "${cuda_index}")" || return
    if [ -z "${wheel_url}" ]; then
        return 0
    fi

    # Since 0.7.0 the pinned wheel depends on separate architecture providers.
    local index_url="https://flashinfer.ai/whl/cu${cuda_index}"
    if [[ "${wheel_url}" == */nightly-v* ]]; then
        index_url="https://flashinfer.ai/whl/nightly/cu${cuda_index}"
    fi
    pip_install_with_retry pip3 install --break-system-packages \
        --force-reinstall --index-url "${index_url}" "${wheel_url}"
}

install_cuda_requirements() {
    local requirements="$1" cuda_index="$2"
    shift 2
    # Subsequent source builds in this shell use the same Torch wheel index.
    export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu${cuda_index}"
    pip_install_with_retry pip3 install -r "${requirements}" --no-build-isolation "$@"
}
