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

# Run the test suite as several concurrent rocJITsu workers on one runner.
#
# A single emulator saturates about two cores, so running the suite serially
# leaves most of a 32-core runner idle. Start pytest under mirage's in-process
# mode: every xdist process inherits the emulator environment and initializes a
# private emulator without nesting rocJITsu daemons. This leaves scheduling to
# xdist, so no per-file cost table has to be kept in step with the tests.
set -uo pipefail

if [ "$#" -eq 0 ]; then
    echo "usage: $0 <pytest args...>" >&2
    exit 2
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# MI450_SIM_WORKERS is a ceiling, not a target. Cap the count at what
# this runner's CPU allocation can actually feed.
available_cores() {
    local quota period
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max
        if [ "${quota}" != "max" ] && [ "${period}" -gt 0 ]; then
            echo $((quota / period))
            return
        fi
    fi
    if [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ] \
        && [ -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]; then
        quota="$(< /sys/fs/cgroup/cpu/cpu.cfs_quota_us)"
        period="$(< /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
        if [ "${quota}" -gt 0 ] && [ "${period}" -gt 0 ]; then
            echo $((quota / period))
            return
        fi
    fi
    nproc
}

threads_per_emulator="${MI450_SIM_THREADS_PER_WORKER:-2}"
case "${threads_per_emulator}" in
    "" | *[!0-9]* | 0)
        echo "MI450_SIM_THREADS_PER_WORKER must be a positive integer" >&2
        exit 2
        ;;
esac
cores_per_emulator=$((10#${threads_per_emulator}))
cores="$(available_cores)"
if [ "${cores}" -lt 1 ]; then
    cores=1
fi
requested_workers="${MI450_SIM_WORKERS:-6}"
affordable_workers=$((cores / cores_per_emulator))
if [ "${affordable_workers}" -lt 1 ]; then
    affordable_workers=1
fi
if [ "${requested_workers}" -lt "${affordable_workers}" ]; then
    workers="${requested_workers}"
else
    workers="${affordable_workers}"
fi
echo "running ${workers} rocJITsu workers" \
    "(ceiling ${requested_workers}, CPU budget ${cores}," \
    "${cores_per_emulator} threads per worker)" >&2
test_root="${MI450_SIM_TEST_ROOT:-tokenspeed-kernel/test}"
log_dir="${RUNNER_TEMP:-/tmp}/mi450-sim"
# An emulator that aborts mid-kernel leaves its worker blocked in a HIP call
# that pytest-timeout's signal cannot interrupt, and the controller waits on
# that worker before printing anything. Bound the run so the digest below still
# gets to report what the other workers finished.
run_timeout="${MI450_SIM_RUN_TIMEOUT:-2700}"

rm -rf "${log_dir}"
mkdir -p "${log_dir}"

report_log="${log_dir}/reports.jsonl"
# One cache for all workers: a kernel compiled while one file runs is then
# reused when a later file lands on a different worker.
export TRITON_CACHE_DIR="${log_dir}/triton-cache"

# rocJITsu warns once per unsupported hardware register access, and kernels that
# poll one produce millions of identical lines: a single run reached 18 GB of log
# in ten minutes. Keep a few examples of each warning and tally the rest. The
# workers share this stream, so a warning can land mid-line on top of a test
# result; dropping such a line is safe because the digest, not the console, is
# what reports results.
collapse_emulator_warnings() {
    awk -v limit=20 '
        match($0, /\[rj warn\][[:space:]]+[A-Za-z_]+/) {
            key = substr($0, RSTART, RLENGTH)
            if (++seen[key] > limit) next
        }
        { print; fflush() }
        END {
            for (key in seen)
                if (seen[key] > limit)
                    printf "%s suppressed %d further identical warnings\n", \
                        key, seen[key] - limit
        }
    '
}

timeout -k 30 "${run_timeout}" \
    bash "${here}/run_mi450_rocjitsu.sh" python3 -m pytest \
    -p no:cacheprovider \
    --dist loadfile \
    -n "${workers}" \
    --report-log="${report_log}" \
    "${test_root}" "$@" 2>&1 | collapse_emulator_warnings
status="${PIPESTATUS[0]}"

case "${status}" in
    124 | 137)
        echo "the run was killed after ${run_timeout}s without finishing" >&2
        ;;
    5)
        echo "pytest collected no tests" >&2
        ;;
esac

echo
python3 "${here}/mi450_sim_report_digest.py" --pytest-status "${status}" "${report_log}"
digest_status="$?"

if [ "${status}" -ne 0 ] || [ "${digest_status}" -ne 0 ]; then
    exit 1
fi
