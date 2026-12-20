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

set -euo pipefail

KIMI_CODE_VERSION=0.29.0

install_root=${KIMI_CODE_ROOT:-/cache/kimi-code/${KIMI_CODE_VERSION}}
binary=${install_root}/bin/kimi

if [[ -x "$binary" ]] && [[ $("$binary" --version) == "$KIMI_CODE_VERSION" ]]; then
  printf 'Using cached Kimi Code %s at %s\n' "$KIMI_CODE_VERSION" "$binary"
  exit 0
fi

mkdir -p "$install_root"
curl -fsSL https://code.kimi.com/kimi-code/install.sh | \
  KIMI_VERSION="$KIMI_CODE_VERSION" \
  KIMI_INSTALL_DIR="$install_root" \
  KIMI_NO_MODIFY_PATH=1 \
  bash

actual_version=$("$binary" --version)
[[ "$actual_version" == "$KIMI_CODE_VERSION" ]] || {
  echo "Expected Kimi Code $KIMI_CODE_VERSION, got $actual_version" >&2
  exit 1
}

printf 'Installed Kimi Code %s at %s\n' "$actual_version" "$binary"
