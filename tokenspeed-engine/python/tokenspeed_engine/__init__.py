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

"""TokenSpeed's Rust engine: the rank launcher and a client of its ranks.

* ``host_binary()`` is ``ts-host``, the launcher for one engine rank. It
  enters the native host extension using the requested Python interpreter
  (``tokenspeed`` launches one per rank).
* ``FrontendListener`` / ``Frontend`` connect Python to the ranks over the
  msgpack ZMQ wire (``ts-client``), for tests and tools that drive an engine
  (``tokenspeed.runtime.entrypoints.wire_driver``); serving frontends (SMG,
  Dynamo) speak the wire from Rust.
* ``L3Executor`` is the L3 storage tier's executor (``ts-l3``) for callers
  outside a rank, such as tests over a data plane's Host pool; a rank's
  host runs its own.
* ``BootstrapServer`` is a disaggregated deployment's HTTP rendezvous
  (``ts-pd``), which the launcher hosts.
* ``TransferEngine`` is the Mooncake transfer engine (``ts-mooncake``) for a
  process that only hosts memory other engines read and write, such as a
  shared L2 pool's provider; a rank's host runs its own.
* ``tokenspeed_engine.scheduler`` is the C++ scheduler's Python API, from
  the build linked into the host extension.
* ``tokenspeed_engine._host.run_shared_l2_owner`` serves a shared L2 pool's
  owner in the launching interpreter, over a pool built with that API
  (``python -m tokenspeed.runtime.cache.shared_l2 owner``).
"""

from pathlib import Path

from tokenspeed_engine._native import (
    BootstrapServer,
    ControlQueueTimeout,
    ControlTimeout,
    EncoderInputTooLarge,
    EncoderOverloaded,
    EncodeSubmission,
    EngineError,
    Frontend,
    FrontendListener,
    L3Executor,
    PendingFrontend,
    RequestCancelled,
    TransferEngine,
)

__all__ = [
    "BootstrapServer",
    "ControlQueueTimeout",
    "ControlTimeout",
    "EncoderInputTooLarge",
    "EncoderOverloaded",
    "EncodeSubmission",
    "EngineError",
    "Frontend",
    "FrontendListener",
    "L3Executor",
    "PendingFrontend",
    "RequestCancelled",
    "TransferEngine",
    "host_binary",
]


def host_binary() -> Path:
    """The ``ts-host`` executable installed with this package."""
    return Path(__file__).resolve().parent / "bin" / "ts-host"
