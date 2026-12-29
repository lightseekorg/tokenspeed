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

# Shared bounded shutdown for multi-worker CI launchers.

_worker_descendants() {
  local parent=$1
  local child
  while read -r child; do
    [[ -n "$child" ]] || continue
    _worker_descendants "$child"
    echo "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}

stop_worker_pids() {
  local label=$1
  local timeout=$2
  shift 2
  local -a worker_pids=("$@")
  local -a alive=()
  local -a descendants=()
  local pid
  local deadline

  ((${#worker_pids[@]})) || return 0
  echo "[$label] stopping ${#worker_pids[@]} processes"
  kill "${worker_pids[@]}" 2>/dev/null || true

  deadline=$((SECONDS + timeout))
  while ((SECONDS < deadline)); do
    alive=()
    for pid in "${worker_pids[@]}"; do
      kill -0 "$pid" 2>/dev/null && alive+=("$pid")
    done
    ((${#alive[@]})) || break
    sleep 1
  done

  alive=()
  for pid in "${worker_pids[@]}"; do
    kill -0 "$pid" 2>/dev/null && alive+=("$pid")
  done
  if ((${#alive[@]})); then
    echo "[$label] forcing ${#alive[@]} processes to stop after ${timeout}s"
    for pid in "${alive[@]}"; do
      mapfile -t descendants < <(_worker_descendants "$pid")
      kill -KILL "$pid" "${descendants[@]}" 2>/dev/null || true
    done
  fi
  wait "${worker_pids[@]}" 2>/dev/null || true
}

# After `wait -n` returns: name every worker that has exited and show the tail
# of its log, so a crash mid-run is diagnosable from the job log alone. The
# two arrays are parallel: worker_logs[i] is the log of worker_pids[i].
report_exited_workers() {
  local label=$1
  local -n _logs=$2
  local -n _pids=$3
  local i
  for i in "${!_pids[@]}"; do
    kill -0 "${_pids[$i]}" 2>/dev/null && continue
    echo "[$label] worker exited early: pid=${_pids[$i]} log=${_logs[$i]}" >&2
    tail -n 200 "${_logs[$i]}" >&2 || true
  done
}
