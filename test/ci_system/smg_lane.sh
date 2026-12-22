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

# Shared pieces of the CI launchers that serve headless TokenSpeed engines
# behind SMG's gateway on its direct ZMQ lane: the gateway binds each worker's
# sockets, and the engine's ranks dial its handshake.

# A private directory for the workers' ipc:// sockets: the gateway refuses
# to bind in a directory another user owns.
lane_socket_dir() {
  mktemp -d "${TMPDIR:-/tmp}/smg-zmq-ci.XXXXXX"
}

# The TCP handshake port the gateway derives from an ipc:// worker URL.
lane_handshake_port() {
  python3 -c 'import sys; from tokenspeed.cli._proc import zmq_handshake_port; print(zmq_handshake_port(sys.argv[1]))' "$1"
}

# The engine flags that dial a worker's handshake at host:port; the engine
# identities on a worker count from 0.
lane_dial_args() {
  local host=$1
  local port=$2
  echo --data-parallel-address "$host" --data-parallel-rpc-port "$port" --zmq-engine-index 0
}

# Wait until url answers 2xx, or fail once deadline (a SECONDS value) passes
# or any of the given processes exits.
lane_wait_http() {
  local label=$1
  local name=$2
  local url=$3
  local deadline=$4
  shift 4
  local pid
  until curl --connect-timeout 2 --max-time 5 -fsS "$url" >/dev/null 2>&1; do
    for pid in "$@"; do
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "[$label] process $pid exited before $name was ready" >&2
        return 1
      fi
    done
    if ((SECONDS >= deadline)); then
      echo "[$label] timed out waiting for $name at $url" >&2
      return 1
    fi
    sleep 5
  done
  echo "[$label] $name ready at $url"
}
