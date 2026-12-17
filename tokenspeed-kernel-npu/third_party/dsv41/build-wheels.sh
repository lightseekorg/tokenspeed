#!/usr/bin/env bash
# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash build-wheels.sh OUTPUT_DIR {syrk-with-output-dtype|syrk-without-output-dtype} [SOURCE_MIRRORS]" >&2
    exit 2
fi
case "$2" in
    syrk-with-output-dtype|syrk-without-output-dtype) ;;
    *) echo "Specify the aclnnGemmSyrkGetWorkspaceSize ABI of the active CANN headers" >&2; exit 2 ;;
esac
patch_dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
if compgen -G "$out/*.whl" > /dev/null; then
    echo "Use an output directory without existing wheels: $out" >&2
    exit 2
fi
mirror=${3:-}
if [[ -n "$mirror" ]]; then mirror=$(cd "$mirror" && pwd); fi
: "${ASCEND_HOME_PATH:?Source CANN set_env.sh before building}"
python -c 'import wheel, torch, torch_npu'
work=$(mktemp -d "$out/sources.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
build_vendor() {
    local name=$1 revision=$2 repo="https://github.com/deepseek-ai/$1.git"
    if [[ -n "$mirror" ]]; then repo="$mirror/$name"; fi
    git clone --quiet --no-checkout "$repo" "$work/$name"
    (
        cd "$work/$name"
        git -c advice.detachedHead=false checkout --quiet --detach "$revision"
        test "$(git rev-parse HEAD)" = "$revision"
        if [[ -n "$mirror" ]]; then
            # Use pinned commits from an initialized, trusted local source mirror.
            if [[ -f .gitmodules ]]; then
                while read -r key path; do
                    git config "${key%.path}.url" "$mirror/$name/$path"
                done < <(git config -f .gitmodules --get-regexp '^submodule\..*\.path$' || true)
            fi
            git -c protocol.file.allow=always submodule update --init --recursive
        else
            git submodule update --init --recursive
        fi
        case "$name" in
            DeepSelect) export DEEP_SELECT_BUILD_TARGET_PLATFORM=ASCEND ;;
            FlashMLA)
                git apply --check "$patch_dir/flashmla-page-planar.patch"
                git apply "$patch_dir/flashmla-page-planar.patch"
                export FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND
                ;;
            DeepGEMM-Ascend)
                # Keep the default kernel intact. Apply the two scheduling policies
                # as deltas against the same pinned kernel and scheduler sources.
                inc=deep_gemm/include/deep_gemm
                for policy in small bulk; do
                    for dir in "$inc" "$inc/scheduler"; do
                        cp "$dir/mega_moe.hpp" "$dir/mega_moe_urma_$policy.hpp"
                    done
                done
                git apply --check "$patch_dir/deepgemm-urma.patch"
                git apply "$patch_dir/deepgemm-urma.patch"
                if [[ "$syrk_abi" = syrk-with-output-dtype ]]; then
                    git apply --check "$patch_dir/deepgemm-syrk-output-dtype.patch"
                    git apply "$patch_dir/deepgemm-syrk-output-dtype.patch"
                fi
                ;;
        esac
        python setup.py bdist_wheel --dist-dir "$out"
    )
}
syrk_abi=$2
build_vendor DeepSelect e90f113014a2b8ad49082ecc4829c4511b1e9c13
build_vendor DeepGEMM-Ascend fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
build_vendor FlashMLA bfba1fdfafc28fd9eb9b8e91319033976339940c
