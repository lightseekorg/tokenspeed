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

"""GPU integration test of the development forward reload (``--allow-reload-forward``)."""

import os
import sys
import types
import uuid

import pytest
import torch

# CI registration (AST-parsed, runtime no-op).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=240,
    suite="runtime-1gpu",
    exclusive_gpu="starts an engine, which sizes its cache from device free memory",
)

from tokenspeed.runtime.engine.io_struct import ReloadForwardReqInput  # noqa: E402
from tokenspeed.runtime.entrypoints.wire_driver import (  # noqa: E402
    WireDriver,
    generate_request,
)

MODEL = os.environ.get("FORWARD_RELOAD_MODEL", "Qwen/Qwen3-0.6B")
MODEL_MODULE = os.environ.get(
    "FORWARD_RELOAD_MODULE", "tokenspeed.runtime.models.qwen3"
)
PROMPT = "The capital of France is"
GREEDY = {"temperature": 0.0, "max_new_tokens": 16}


def _reload_serving_buffer(rank):
    from tokenspeed.runtime.execution.forward_reload import ForwardReloader

    reloader = ForwardReloader(group=None, planner_rank=rank, is_planner=True)
    with torch.inference_mode():
        served = torch.zeros(4)
    captured = []

    def warm():
        served.copy_(torch.arange(4))

    def capture():
        captured.append(served.clone())

    success, message = reloader.reload([], warm=warm, recapture=capture)
    assert success, message
    # Graph input buffers created during capture are later filled by the owner.
    captured[0].add_(1)
    assert captured[0].tolist() == [1, 2, 3, 4]


def test_reload_warms_buffers_created_by_serving(monkeypatch):
    monkeypatch.setenv("TOKENSPEED_ENABLE_TORCH_INFERENCE_MODE", "1")
    # A real reload freezes the heap and changes the rank's compile monitor.
    torch.multiprocessing.spawn(_reload_serving_buffer, nprocs=1)


def _failed_capture_leaves_every_sm(rank: int) -> None:
    from tokenspeed_kernel.ops.gemm import gemms_beside_concurrent_work

    from tokenspeed.runtime.execution.forward_reload import ForwardReloader

    reloader = ForwardReloader(group=None, planner_rank=rank, is_planner=True)
    targets: list[str | int | None] = []

    def capture() -> None:
        if not targets:
            targets.append("failed")
            with gemms_beside_concurrent_work():
                raise RuntimeError("capture failed")
        targets.append(torch._C._get_sm_carveout_experimental())

    success, message = reloader.reload([], warm=lambda: None, recapture=capture)
    assert not success and "capture failed" in message
    # The restored code recaptures in the same process, with every SM.
    assert targets == ["failed", None]


def test_a_failed_capture_leaves_no_gemm_sm_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOKENSPEED_ENABLE_TORCH_INFERENCE_MODE", "1")
    torch.multiprocessing.spawn(_failed_capture_leaves_every_sm, nprocs=1)


def _rollback_beside_the_gemm_package(rank: int, loaded: bool) -> None:
    from tokenspeed.runtime.execution.forward_reload import ForwardReloader

    # Never loaded, the package must not be imported; loaded from an older kernel package, it lacks the reset.
    older = types.ModuleType("tokenspeed_kernel.ops.gemm")
    older.__path__ = []
    sys.modules["tokenspeed_kernel.ops.gemm"] = older if loaded else None
    reloader = ForwardReloader(group=None, planner_rank=rank, is_planner=True)
    captures: list[int] = []

    def capture() -> None:
        captures.append(len(captures))
        if captures == [0]:
            raise RuntimeError("capture failed")

    success, message = reloader.reload([], warm=lambda: None, recapture=capture)
    assert not success and "previous code serves on" in message, message
    assert captures == [0, 1]


@pytest.mark.parametrize("loaded", [False, True])
def test_a_rollback_runs_without_the_gemm_sm_budget_reset(
    monkeypatch: pytest.MonkeyPatch, loaded: bool
) -> None:
    monkeypatch.setenv("TOKENSPEED_ENABLE_TORCH_INFERENCE_MODE", "1")
    torch.multiprocessing.spawn(
        _rollback_beside_the_gemm_package, args=(loaded,), nprocs=1
    )


class Engine:
    """A headless engine with the forward reload enabled, driven over its wire."""

    def __init__(self) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.driver = WireDriver(
            [
                "--model",
                MODEL,
                "--allow-reload-forward",
                "--max-model-len",
                "2048",
                "--gpu-memory-utilization",
                "0.3",
                # The reload does not involve the Host L2; without it the
                # engine skips pinning a host cache sized from the device KV.
                "--disable-kvstore",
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


@pytest.fixture(scope="module")
def engine():
    engine = Engine()
    yield engine
    engine.driver.shutdown()


@pytest.fixture(scope="module")
def baseline(engine):
    return engine.generate()


def test_a_reload_without_edits_recaptures_and_keeps_greedy_outputs(engine, baseline):
    reply = engine.reload()
    assert reply.success, reply.message
    assert "recaptured" in reply.message
    assert engine.generate() == baseline


def test_a_forced_reload_of_the_model_module_keeps_greedy_outputs(engine, baseline):
    reply = engine.reload(modules=[MODEL_MODULE])
    assert reply.success, reply.message
    assert f"reloaded {MODEL_MODULE}" in reply.message
    assert engine.generate() == baseline


def test_a_refused_reload_leaves_the_engine_serving(engine, baseline):
    reply = engine.reload(modules=["tokenspeed.runtime.models.not_a_module"])
    assert not reply.success
    assert "not loaded" in reply.message
    assert engine.generate() == baseline


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
