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

import json
import subprocess
import sys
from test.weight_loading_benchmark.benchmark import (
    check_backend,
    read_weights,
    schedule,
)

import pytest


def test_each_format_runs_first_once():
    formats = ["safetensors", "futuretensor", "mooncake"]
    order = list(schedule(formats, 3))
    assert [fmt for _, fmt in order[::3]] == formats
    for number in range(1, 4):
        assert {fmt for i, fmt in order if i == number} == set(formats)


def test_load_requires_every_rank(tmp_path):
    log = tmp_path / "server.log"
    span = dict(phase="weights.target", event="end", status="ok", duration_s=1.5)
    line = f"startup_timing {json.dumps(dict(span, rank=4))}\n"
    log.write_text(line)
    with subprocess.Popen([sys.executable, "-c", "pass"]) as process:
        process.wait(timeout=10)
        with pytest.raises(RuntimeError, match="before loading all ranks"):
            read_weights(process, log, range(4, 6), 10)
        log.write_text(line + line)
        with pytest.raises(RuntimeError, match="Invalid target span"):
            read_weights(process, log, range(4, 6), 10)
        span.update(rank=5, duration_s=3.0)
        log.write_text(line + f"startup_timing {json.dumps(span)}\n")
        assert read_weights(process, log, range(4, 6), 10) == {4: 1.5, 5: 3.0}


def test_rejects_mmap_fallback(tmp_path):
    log = tmp_path / "server.log"
    log.write_text('FUTURETENSOR_LOAD {"rank": 0, "backend": "MMAP"}\n')
    with pytest.raises(RuntimeError, match="Unexpected backend"):
        check_backend(log, "futuretensor", range(1))
