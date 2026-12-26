#!/usr/bin/env bash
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

# Install Rust with rustup. The arguments go to the rustup installer.
set -euo pipefail

# Download first: with `curl | sh` a broken transfer can run a part of the
# script. Retry in a loop: the curl of manylinux_2_28 has no
# --retry-all-errors. The installer downloads too, so retry both together.
installer="$(mktemp)"
trap 'rm -f "${installer}"' EXIT
max_attempts=5
delay=5
for ((attempt = 1; attempt <= max_attempts; attempt++)); do
    if curl --proto '=https' --tlsv1.2 -sSf --connect-timeout 30 --max-time 60 \
        --output "${installer}" https://sh.rustup.rs &&
        sh "${installer}" -y --profile minimal "$@"; then
        exit 0
    fi
    if [ "${attempt}" -lt "${max_attempts}" ]; then
        echo "rustup install attempt ${attempt}/${max_attempts} failed; retrying in ${delay}s..." >&2
        sleep "${delay}"
        delay=$((delay * 2))
    fi
done
echo "rustup install failed after ${max_attempts} attempts" >&2
exit 1
