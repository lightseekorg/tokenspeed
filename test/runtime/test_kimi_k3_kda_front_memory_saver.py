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

"""The Kimi-K3 KDA front's launch state across memory release.

The front's buffers (the launch's handoff mailbox and each CTA's launch count)
are allocated once, when the model prepares the front, in the kernel-state
region the model runner registers as the persistent workspace region; a launch
allocates nothing that outlives it. So after eager and graph launches a memory
release leaves no ordinary Torch allocator segment, and a resume restores the
buffers at their addresses with their contents: the next launches, eager and
replayed, equal the ones before the release bit for bit, cycle after cycle.
The memory saver's ROCm build tested here does not reclaim device memory on a
pause, so the cycles check placement, which is what a release relies on,
rather than the memory a pause frees.
"""

from __future__ import annotations

import gc
import subprocess
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(est_time=60, suite="runtime-1gpu")

# Kimi-K3.1 at TP8: 12 local heads of 128, the merged projection
# [q|k|v|g|f_a|beta|pad], and the retained records' capacity.
_HEADS, _DIM, _HIDDEN = 12, 128, 7168
_WIDTH = _HEADS * _DIM
_PROJECTION_ROWS = 4 * _WIDTH + _DIM + _HEADS + 4
_CAPACITY = 16
_LOWER_BOUND = -5.0
# (requests, verify window, accepted records) of each launch.
_STEPS = ((1, 8, 0), (1, 8, 5), (2, 4, 4))


def _ordinary_bytes() -> int:
    """Bytes held by ordinary Torch allocator segments on this device."""
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == torch.cuda.current_device()
        and tuple(segment["segment_pool_id"]) == (0, 0)
    )


@dataclass
class _Step:
    """One layer's front operands for a step.

    Attributes:
        projection: The unlaunched input projection.
        operands: The verify's operands (``kimi_k3_kda_front``).
        written: What a launch writes besides its output: the projection,
            the partials, the records and the ring.
        mutable: The verify's records and ring, which a launch both reads
            and writes, and (on the host) their contents before any launch.
        tensors: Every device tensor the step holds.
    """

    projection: object
    operands: dict
    written: tuple[torch.Tensor, ...]
    mutable: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    tensors: tuple[torch.Tensor, ...]


def _step(front, weight, *, batch: int, window: int, start: int, seed: int) -> _Step:
    from tokenspeed_kernel.ops.attention.kda import (
        KdaQkvRing,
        KdaRetainedHistory,
        KdaRetainedRecords,
    )
    from tokenspeed_kernel.ops.model.kimi_k3 import KimiK3KdaInputProjection

    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(
            dtype
        )

    def scratch():
        return (
            torch.zeros(rows, device="cuda"),
            torch.zeros(rows, device="cuda"),
            torch.zeros(rows, _HIDDEN, device="cuda"),
        )

    rows = batch * window
    slots = batch + 2
    records = torch.zeros(slots, 3, _HEADS, _CAPACITY, _DIM, device="cuda")
    correction, key, decay = records.unbind(1)
    correction.normal_(std=0.02, generator=generator)
    key.copy_(
        torch.nn.functional.normalize(
            randn(slots, _HEADS, _CAPACITY, _DIM, dtype=torch.float32), dim=-1
        )
    )
    decay.uniform_(0.7, 0.99, generator=generator)
    length = torch.zeros(slots, 1, device="cuda", dtype=torch.int32)
    length[1 : batch + 1] = start
    live = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    ring = randn(slots, window + 3, 3 * _WIDTH, scale=0.5)
    projection = KimiK3KdaInputProjection(
        front=front,
        hidden_states=randn(rows, _HIDDEN),
        weight=weight,
        blocks=randn(4, rows, _HIDDEN),
        score_weight_a=randn(_HIDDEN, scale=0.05),
        score_weight_b=randn(_HIDDEN, scale=0.05),
        scratch_a=scratch(),
        scratch_b=scratch(),
        eps=1e-6,
        out=torch.empty(rows, _PROJECTION_ROWS, device="cuda", dtype=torch.bfloat16),
    )
    history = KdaRetainedHistory(
        correction=correction,
        key=key,
        decay=decay,
        length=length,
        live_state_indices=live,
        record_slots=torch.arange(1, batch + 1, device="cuda", dtype=torch.int64),
    )
    operands = dict(
        conv_weights=randn(3 * _WIDTH, 4, scale=0.3),
        f_b_weight=randn(_WIDTH, _DIM, scale=0.05),
        A_log=randn(_HEADS, scale=0.1, dtype=torch.float32) - 1.0,
        dt_bias=randn(_WIDTH, scale=0.1, dtype=torch.float32),
        state_pool=randn(slots, _HEADS, _DIM, _DIM, scale=0.02, dtype=torch.float32),
        read_indices=live.clone(),
        num_heads=_HEADS,
        head_dim=_DIM,
        draft_token_num=window,
        lower_bound=_LOWER_BOUND,
        retained_records=KdaRetainedRecords(
            history=history,
            qkv_ring=KdaQkvRing(
                ring, torch.full((batch,), 3, device="cuda", dtype=torch.int32)
            ),
            query_start_loc=torch.arange(batch + 1, device="cuda", dtype=torch.int32)
            * window,
        ),
    )
    records_view = operands["retained_records"]
    written = (
        projection.out,
        *projection.scratch_a,
        *projection.scratch_b,
        records,
        ring,
    )
    tensors = (
        *written,
        projection.hidden_states,
        projection.blocks,
        projection.score_weight_a,
        projection.score_weight_b,
        length,
        live,
        history.record_slots,
        records_view.qkv_ring.heads,
        records_view.query_start_loc,
        *(value for value in operands.values() if isinstance(value, torch.Tensor)),
    )
    return _Step(
        projection=projection,
        operands=operands,
        written=written,
        mutable=((records, records.cpu()), (ring, ring.cpu())),
        tensors=tensors,
    )


@torch.inference_mode()
def _check_kda_front_release() -> None:
    """Verify the KDA front's buffers across repeated release cycles.

    Prepares the front with the kernel-state region registered as the
    persistent workspace region, as the model runner does, launches it
    eagerly over three steps and captures one in a CUDA graph, then runs
    three memory-saver pause/resume cycles. Each cycle asserts that the
    release leaves zero ordinary allocator bytes, that the resume preserves every buffer's address and bytes, and
    that eager launches and a graph replay match the first launches bit for
    bit.
    """
    from tokenspeed_kernel.ops.model.kimi_k3 import (
        kimi_k3_kda_front,
        prepare_kimi_k3_kda_front,
    )
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "kernel_state"))
    front = prepare_kimi_k3_kda_front(
        hidden_size=_HIDDEN, head_dim=_DIM, device=torch.device("cuda")
    )
    assert front is not None
    with saver.named_region("executor_inputs"):
        generator = torch.Generator(device="cuda").manual_seed(3)
        weight = (
            torch.randn(_PROJECTION_ROWS, _HIDDEN, device="cuda", generator=generator)
            * 0.006
        ).bfloat16()
        steps = [
            _step(front, weight, batch=batch, window=window, start=start, seed=11 + i)
            for i, (batch, window, start) in enumerate(_STEPS)
        ]
    workspace = (front.workspace.scratch, front.workspace.steps)

    def restore(step: _Step) -> None:
        for tensor, initial in step.mutable:
            tensor.copy_(initial)

    def launch(step: _Step) -> torch.Tensor:
        restore(step)
        return kimi_k3_kda_front(step.projection, **step.operands)

    def results(step: _Step, output: torch.Tensor) -> list[torch.Tensor]:
        torch.cuda.synchronize()
        return [tensor.cpu() for tensor in (output, *step.written)]

    def check(got: list[torch.Tensor], want: list[torch.Tensor]) -> None:
        for got_tensor, want_tensor in zip(got, want, strict=True):
            assert torch.equal(got_tensor, want_tensor)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = [results(step, launch(step)) for step in steps]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        launch(steps[0])
        with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
            replayed = kimi_k3_kda_front(steps[0].projection, **steps[0].operands)
    stream.synchronize()

    persistent = (weight, *workspace, *(t for step in steps for t in step.tensors))
    for cycle in range(3):
        torch.cuda.synchronize()
        retained = [
            (tensor, tensor.data_ptr(), tensor.view(torch.uint8).cpu())
            for tensor in persistent
        ]
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = _ordinary_bytes()
        assert ordinary == 0, ordinary
        saver.resume()
        for tensor, pointer, value in retained:
            assert tensor.data_ptr() == pointer
            assert torch.equal(tensor.view(torch.uint8).cpu(), value)
        with torch.cuda.stream(stream):
            for step, want in zip(steps, expected, strict=True):
                check(results(step, launch(step)), want)
            restore(steps[0])
            steps[0].projection.out.zero_()
            graph.replay()
            check(results(steps[0], replayed), expected[0])
        print(
            f"cycle {cycle + 1}: ordinary={ordinary}, buffers preserved, "
            "eager and graph launches equal",
            flush=True,
        )
    register_workspace_region(None)


def test_kda_front_buffers_survive_release() -> None:
    """Verify the KDA front's buffers survive memory-saver releases."""
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    from tokenspeed_kernel.platform import current_platform

    if not current_platform().is_cdna4:
        pytest.skip("the KDA front runs on AMD gfx950")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_kimi_k3_kda_front_memory_saver import "
                "_check_kda_front_release; _check_kda_front_release()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=600,
        )
