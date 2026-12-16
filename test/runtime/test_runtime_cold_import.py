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

"""Exercise control-wire use in a fresh process with the frontend's import order."""

import subprocess
import sys
from pathlib import Path


def test_cold_frontend_control_roundtrip():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from tokenspeed.runtime.engine.io_struct import MsgpackEncoder, PauseSchedulerReqInput
from tokenspeed.runtime.engine import zmq_wire

encoded = MsgpackEncoder().encode(PauseSchedulerReqInput(mode="wait"))
[request] = zmq_wire.decode_request_frames([zmq_wire.REQ_TYPE_CONTROL, *encoded])
assert isinstance(request, PauseSchedulerReqInput)
assert request.mode == "wait"
print("cold frontend control roundtrip passed")
""",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.strip().endswith("cold frontend control roundtrip passed")
