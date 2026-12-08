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

"""GPU integration test of ``--reload-forward-keep-previous``: an edit and its revert switch between two resident graph sets."""

import importlib
import os
import sys
import time
import uuid

import pytest

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=300,
    suite="runtime-1gpu",
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)

from tokenspeed.runtime.engine.io_struct import ReloadForwardReqInput  # noqa: E402
from tokenspeed.runtime.entrypoints.wire_driver import (  # noqa: E402
    WireDriver,
    generate_request,
)

MODEL = os.environ.get("FORWARD_RELOAD_MODEL", "Qwen/Qwen3-0.6B")
MODEL_MODULE = "tokenspeed.runtime.models.qwen3"
PROMPT = "The capital of France is"
GREEDY = {"temperature": 0.0, "max_new_tokens": 16}
# Scales every layer's attention output: the greedy tokens change, and stay inside valid memory.
ORIGINAL = "output, _ = self.o_proj(attn_output)"
EDITED = "output, _ = self.o_proj(attn_output * 1.25)"


class Engine:
    """A headless engine whose reloads keep the previous version, driven over its wire."""

    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.driver = WireDriver(
            [
                "--model",
                MODEL,
                "--allow-reload-forward",
                "--reload-forward-keep-previous",
                "--disable-prefill-graph",
                "--max-model-len",
                "2048",
                "--gpu-memory-utilization",
                "0.3",
                "--cudagraph-capture-sizes",
                "1",
                "2",
                "4",
            ],
            num_engines=1,
            routing="round_robin",
            startup_timeout_s=3600,
        )

    def generate(self) -> list[int]:
        [completion] = self.driver.generate(
            [generate_request(self.tokenizer.encode(PROMPT), GREEDY)]
        )
        return completion.output_ids

    def reload(self, **fields):
        [reply] = self.driver.control(
            ReloadForwardReqInput(id=uuid.uuid4().hex, **fields)
        )
        return reply


class Source:
    """The installed model module's source file, put back as it was however the test ends."""

    def __init__(self) -> None:
        self.path = importlib.import_module(MODEL_MODULE).__file__
        with open(self.path) as handle:
            self.original = handle.read()
        assert ORIGINAL in self.original

    def write(self, text: str) -> None:
        with open(self.path, "w") as handle:
            handle.write(text)
        # Newer than the last reload's read, whatever the filesystem's clock granularity.
        stamp = time.time_ns() + 2_000_000_000
        os.utime(self.path, ns=(stamp, stamp))

    def edit(self) -> None:
        self.write(self.original.replace(ORIGINAL, EDITED))

    def restore(self) -> None:
        self.write(self.original)


@pytest.fixture(scope="module")
def engine():
    engine = Engine()
    yield engine
    engine.driver.shutdown()


@pytest.fixture
def source():
    source = Source()
    yield source
    source.restore()


def test_an_edit_and_its_revert_switch_between_resident_graphs(engine, source):
    baseline = engine.generate()
    source.edit()
    reply = engine.reload()
    assert reply.success, reply.message
    assert "stays resident" in reply.message
    edited = engine.generate()
    assert edited != baseline

    # Ends on the original code, which the source file then holds again.
    toggles = [(source.restore, baseline), (source.edit, edited)] * 2
    for write, expected in [*toggles, (source.restore, baseline)]:
        write()
        reply = engine.reload()
        assert reply.success, reply.message
        assert "switched to the previous version" in reply.message
        assert engine.generate() == expected


def test_a_forced_reload_captures_instead_of_switching(engine, source):
    baseline = engine.generate()
    reply = engine.reload(modules=[MODEL_MODULE])
    assert reply.success, reply.message
    assert "recaptured" in reply.message
    assert engine.generate() == baseline


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
