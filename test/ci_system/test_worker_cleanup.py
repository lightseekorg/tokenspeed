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

import subprocess
import time
from pathlib import Path


def test_stop_worker_pids_forces_process_that_ignores_sigterm():
    helper = Path(__file__).with_name("worker_cleanup.sh")
    script = f"""
source {helper}
bash -c 'trap "" TERM; while true; do sleep 10; done' &
worker=$!
sleep 0.1
stop_worker_pids test-cleanup 1 "$worker"
if kill -0 "$worker" 2>/dev/null; then
  exit 1
fi
"""
    started = time.monotonic()
    result = subprocess.run(
        ["bash"], input=script, text=True, capture_output=True, timeout=5
    )

    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 4
    assert "forcing 1 processes to stop after 1s" in result.stdout


def test_worker_launchers_use_bounded_cleanup():
    ci_dir = Path(__file__).parent
    for name in (
        "serve_qwen35_122b_nvfp4_epd_1e1p2d.sh",
        "serve_qwen35_397b_nvfp4_pd_1p1d.sh",
    ):
        script = (ci_dir / name).read_text()
        assert 'source "$SCRIPT_DIR/worker_cleanup.sh"' in script
        assert "stop_worker_pids" in script
        subprocess.run(["bash", "-n", ci_dir / name], check=True)
