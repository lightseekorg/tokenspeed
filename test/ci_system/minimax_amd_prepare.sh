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


# The CPU-only download survives GPU jobs, which publish results promptly.
set -euo pipefail
phase=${1:?Pass prepare, kernels, conversion, stack, experts, runtime, smoke, accuracy, benchmark, paths, or profile}
[[ "$phase" == prepare || "$phase" == kernels || "$phase" == conversion || "$phase" == stack || "$phase" == experts || "$phase" == runtime || "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile ]]
stage=${2:?Pass setup or tests}
[[ "$stage" == setup || "$stage" == tests ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
image=${MINIMAX_IMAGE:-lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950}
{
    printf 'Resolving selected image: %s\n' "$image"
    if ! docker image inspect "$image" >/dev/null 2>&1; then
        # Runner image cleanup may remove a previously validated local tag.
        # Fetch the explicitly selected reference; never substitute a stack.
        timeout 1200 docker pull "$image"
    fi
    docker image inspect "$image" --format '{{.Id}} {{json .RepoDigests}}'
} 2>&1 | tee "$result_dir/image-setup.log"
image_id=$(docker image inspect "$image" --format '{{.Id}}')
docker image inspect "$image_id" --format '{{json .RepoDigests}}' > "$result_dir/base-image-digests.json"
base_image_id="$image_id"
if [[ "$phase" == runtime || "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile ]]; then
    # Add CPU build headers without replacing the selected ROCm/Torch stack.
    read -r dockerfile_hash _ < <(sha256sum test/ci_system/minimax_amd_runtime.Dockerfile)
    source_image="ts-minimax-source:${base_image_id#sha256:}"
    runtime_image="ts-minimax-runtime-base:${base_image_id#sha256:}-${dockerfile_hash:0:12}"
    if ! docker image inspect "$runtime_image" >/dev/null 2>&1; then
        docker tag "$base_image_id" "$source_image"
        docker build --pull=false --build-arg "BASE_IMAGE=$source_image" \
            --label "tokenspeed.minimax.base-image=$base_image_id" \
            --tag "$runtime_image" - < test/ci_system/minimax_amd_runtime.Dockerfile
    fi
    [[ "$(docker image inspect "$runtime_image" --format '{{index .Config.Labels "tokenspeed.minimax.base-image"}}')" == "$base_image_id" ]]
    printf '%s\n' "$base_image_id" > "$result_dir/runtime-base-image-id.txt"
    image_id=$(docker image inspect "$runtime_image" --format '{{.Id}}')
fi
docker image inspect "$image_id" --format '{{json .RepoDigests}}' > "$result_dir/image-digests.json"
printf '%s\n' "$image_id" > "$result_dir/image-id.txt"
revision=ce7f4df87d2e05262f5775f373dac4772f134041
download_name="ts-minimax-download-${revision:0:12}"
download_dir="$HF_HUB_CACHE/.tokenspeed-minimax-$revision"
kernel_name="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cleanup() {
    docker rm -f "$kernel_name" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
common=(--user "$(id -u):$(id -g)"
    --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/workspace,readonly"
    --mount "type=bind,src=$result_dir,dst=/results"
    --workdir /workspace
    -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple
    -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache
    -e XDG_CACHE_HOME=/tmp/xdg-cache)
if [[ "$stage" == setup ]]; then
    docker run --rm "${common[@]}" --entrypoint python3 "$image_id" \
        test/ci_system/minimax_amd_checkpoint.py inspect --output /results/environment.json
fi

if [[ "$phase" == stack ]]; then
    while IFS= read -r candidate; do
        short_id=${candidate#sha256:}
        docker run --rm "${common[@]}" --entrypoint python3 "$candidate" \
            test/ci_system/minimax_amd_checkpoint.py inspect \
            --output "/results/stack-${short_id:0:12}.json"
    done < <(docker image ls --filter "reference=vllm/*" --format '{{.ID}}' | sort -u)
    exit 0
fi

if [[ "$phase" == prepare && "$stage" == setup ]]; then
    if docker container inspect "$download_name" >/dev/null 2>&1; then
        owner=$(docker inspect "$download_name" --format '{{index .Config.Labels "tokenspeed.minimax.revision"}}')
        [[ "$owner" == "$revision" ]] || { echo 'Download container ownership mismatch'; exit 1; }
        state=$(docker inspect "$download_name" --format '{{.State.Status}} {{.State.ExitCode}}')
        if [[ "$state" == exited* && "$state" != 'exited 0' ]]; then
            docker logs "$download_name" > "$result_dir/previous-download.log" 2>&1
            docker rm "$download_name"
        fi
    fi
    if ! docker container inspect "$download_name" >/dev/null 2>&1; then
        mkdir -p "$download_dir"
        cp test/ci_system/minimax_amd_checkpoint.py "$download_dir/download.py"
        docker run --detach --name "$download_name" \
            --label "tokenspeed.minimax.revision=$revision" \
            --user "$(id -u):$(id -g)" \
            --mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE" \
            --workdir "$download_dir" -e HF_HUB_CACHE -e HF_HOME=/tmp/hf-metadata \
            -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple \
            -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache \
            --entrypoint timeout "$image_id" 10800 bash -ec '
            python3 -m venv --system-site-packages /tmp/download-env
            source /tmp/download-env/bin/activate
            python -m pip install "huggingface_hub>=1.0,<2"
            python download.py download --cache-dir "$HF_HUB_CACHE" --output checkpoint.json
        '
    fi
fi

download_status() {
    if docker container inspect "$download_name" >/dev/null 2>&1; then
        docker inspect "$download_name" --format '{{json .State}}' > "$result_dir/download-state.json"
        docker logs --tail 12 "$download_name" > "$result_dir/download-tail.log" 2>&1
        cat "$result_dir/download-state.json" "$result_dir/download-tail.log"
    fi
    if [[ -f "$download_dir/checkpoint.json" ]]; then
        cp "$download_dir/checkpoint.json" "$result_dir/checkpoint.json"
    fi
}

# The runtime layer adds CPU headers only; reuse its exact GPU base environment.
environment_dir="$RUNNER_WORKSPACE/.minimax-env-${base_image_id#sha256:}"
mkdir -p "$environment_dir"
source_mount=()
if [[ "$phase" == runtime || "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile ]]; then
    snapshot_dir="$environment_dir/source-$GITHUB_SHA"
    mkdir -p "$snapshot_dir"
    git archive HEAD | tar -xf - -C "$snapshot_dir"
    source_mount=(--mount "type=bind,src=$snapshot_dir,dst=/runtime-src")
fi
if [[ "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile ]]; then
    source_mount+=(--mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE,readonly")
    # The staged writable cache may retain symlinks to verified source blobs.
    if [[ "$MINIMAX_HARDWARE" == MI350X && "$HF_HUB_CACHE" != /data/hf_cache/hub ]]; then
        source_mount+=(--mount "type=bind,src=/data/hf_cache/hub,dst=/data/hf_cache/hub,readonly")
    fi
fi
groups=()
devices=()
if [[ "$stage" == tests ]]; then
    for device in /dev/kfd /dev/dri/renderD*; do
        groups+=(--group-add "$(stat -c %g "$device")")
    done
    devices=(--device /dev/kfd --device /dev/dri --shm-size 16g)
fi
log_file="$result_dir/$stage.log"
docker run --rm "${common[@]}" "${groups[@]}" --name "$kernel_name" \
    "${devices[@]}" "${source_mount[@]}" \
    --mount "type=bind,src=$environment_dir,dst=/runner-env" \
    -e BRINGUP_PHASE="$phase" -e BRINGUP_STAGE="$stage" -e GITHUB_SHA -e HF_HUB_CACHE \
    -e MINIMAX_MODEL_PATH -e MINIMAX_HARDWARE \
    -e MINIMAX_EXECUTION_MODE -e MINIMAX_BENCHMARK_CONCURRENCIES \
    -e MINIMAX_TP \
    -e AITER_JIT_DIR=/runner-env/aiter-jit \
    -e AITER_ROOT_DIR=/runner-env/aiter-cpp \
    -e FLYDSL_RUNTIME_CACHE_DIR=/runner-env/flydsl-cache \
    -e AITER_FLYDSL_FORCE_REDUCE=1 \
    -e TRITON_CACHE_DIR=/runner-env/triton-cache \
    -e TORCH_EXTENSIONS_DIR=/runner-env/torch-extensions \
    -e PYTHONPATH=/workspace/tokenspeed-kernel/python:/workspace/tokenspeed-kernel-amd/python \
    --entrypoint bash "$image_id" -ec '
    if [[ "$BRINGUP_STAGE" == setup ]]; then
        # A nested venv inherits base Python, not the image venv containing Torch.
        python3 -c "import site; print(chr(10).join(site.getsitepackages()))" > /tmp/image-sites
        if [[ ! -x /runner-env/kernel/bin/python ]]; then
            python3 -m venv --system-site-packages /runner-env/kernel
        fi
        site_dir=$(/runner-env/kernel/bin/python -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        cp /tmp/image-sites "$site_dir/image-stack.pth"
    fi
    source /runner-env/kernel/bin/activate
    python -c "import torch; print(\"Inherited Torch:\", torch.__version__, torch.version.hip)"
    if [[ "$BRINGUP_STAGE" == setup ]]; then
        export PIP_CACHE_DIR=/runner-env/pip-cache
        timeout 1200 python -m pip install "pytest>=9" packaging psutil einops \
            "tokenspeed-triton>=3.9.10.post20261028" \
            "tokenspeed-proton>=3.9.10.post20261028" \
            "tokenspeed-iris==0.0.0.post20261031"
        # PyPI wheels are CUDA builds. 0.0.10 also fixes ROCm library discovery.
        TMS_PLATFORM=hip timeout 1200 python -m pip install \
            --no-binary torch_memory_saver "torch_memory_saver==0.0.10"
        python -c "from torch_memory_saver.utils import get_binary_path_from_package; print(get_binary_path_from_package(\"torch_memory_saver_hook_mode_preload\"))"
        saver_binary=$(python -c "from torch_memory_saver.utils import get_binary_path_from_package; print(get_binary_path_from_package(\"torch_memory_saver_hook_mode_preload\"))")
        ldd "$saver_binary" > /results/memory-saver-libraries.txt
        python -m pip freeze > /results/kernel-packages.txt
        python -m pytest -q test/ci_system/test_minimax_amd_gpu_admission.py
        if [[ "$BRINGUP_PHASE" == runtime || "$BRINGUP_PHASE" == smoke || "$BRINGUP_PHASE" == accuracy || "$BRINGUP_PHASE" == benchmark || "$BRINGUP_PHASE" == paths || "$BRINGUP_PHASE" == profile ]]; then
            timeout 3000 bash test/ci_system/minimax_amd_install_runtime.sh
        fi
        if [[ "$BRINGUP_PHASE" == benchmark ]]; then
            python3 -m venv /runner-env/evalscope
            timeout 600 /runner-env/evalscope/bin/python -m pip install "evalscope[perf]==1.15.1"
            /runner-env/evalscope/bin/python -m pip freeze > /results/client-packages.txt
            /runner-env/evalscope/bin/evalscope perf --help > /results/client-help.txt
        fi
        if [[ "$BRINGUP_PHASE" == accuracy ]]; then
            timeout 1200 python -m test.ci_system.minimax_amd_accuracy --prepare --output /results
        fi
        exit 0
    fi
    python -m test.ci_system.minimax_amd_gpu_tests --output /results --phase "$BRINGUP_PHASE" --idle-wait-seconds 900
' > "$log_file" 2>&1 &
kernel_pid=$!

next_heartbeat=0
while kill -0 "$kernel_pid" 2>/dev/null; do
    if (( SECONDS >= next_heartbeat )); then
        date -u "+%Y-%m-%dT%H:%M:%SZ MiniMax $phase / $stage active"
        tail -n 8 "$log_file"
        if [[ "$stage" == tests ]]; then
            rocm-smi --showuse --showmeminfo vram --json | tee -a "$result_dir/gpu-activity.jsonl"
            for suite_log in "$result_dir"/*.log; do
                [[ "$suite_log" == "$log_file" || "$suite_log" == "$result_dir/setup.log" ]] && continue
                tail -n 3 -v "$suite_log"
            done
        fi
        download_status
        next_heartbeat=$((SECONDS + 120))
    fi
    sleep 10
done
kernel_rc=0
wait "$kernel_pid" || kernel_rc=$?
download_status
tail -n 30 "$log_file"
printf '%s_exit=%s; download readiness is recorded separately\n' "$stage" "$kernel_rc"
exit "$kernel_rc"
