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

# Build and install tokenspeed-engine (the ts-host rank binary and the
# Python binding of its frontend client) from this checkout, for ${PYTHON}
# (python3 by default). Every engine rank runs ts-host, so every serving
# install needs it.
set -euo pipefail

WORKSPACE=${WORKSPACE:-$(pwd)}
PYTHON=${PYTHON:-python3}

# The workspace's minimum Rust (`rust-version` in tokenspeed-engine/Cargo.toml).
if ! command -v cargo > /dev/null 2>&1; then
    if [ ! -x "${HOME}/.cargo/bin/cargo" ]; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
            sh -s -- -y --profile minimal --default-toolchain stable
    fi
    # Select the minimal toolchain so rustup won't fetch rustfmt and clippy for
    # the wheel. Also do this when reusing an earlier install, because the wheel
    # cache key includes this variable. Runners with cargo already on PATH must
    # keep the environment used to compute their key.
    export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-stable}"
    export PATH="${HOME}/.cargo/bin:${PATH}"
fi
cargo --version

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/package_cache.sh"
configure_package_cache
"${PYTHON}" "${SCRIPT_DIR}/engine_cache.py" --workspace "${WORKSPACE}"
