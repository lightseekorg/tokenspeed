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

"""CUDA tests for packed single-D2H on dedicated d2h_stream, in-graph NanGuard
clear + external WAR event fencing, ring-buffered pinned host pool,
DecodeGraphOverlap interaction, and 3-cycle memory-saver zero-occupancy."""

from __future__ import annotations

import gc
import subprocess
import sys
from collections import deque
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=45,
    suite="runtime-1gpu",
    exclusive_gpu="checks CUDA graph D2H stream overlap and VMM zero-occupancy",
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


def _make_greedy_backend(max_bs: int, max_n: int, vocab: int, pool_size: int):
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend

    return GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=max_bs,
            max_draft_tokens_per_req=max_n,
            max_req_pool_size=pool_size,
            vocab_size=vocab,
            device=torch.device("cuda"),
        )
    )


@pytest.mark.parametrize("enable_nan_guard", [True, False])
@torch.inference_mode()
def test_war_stress_512_overlapped_decode_steps_vs_eager(enable_nan_guard: bool):
    """512 back-to-back CUDA-graph decode steps with delayed side-stream D2H
    must match eager outputs bit-for-bit on tokens, lengths, request_ends, and
    nan_flags without any WAR corruption."""
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.types import StopCriteria
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    device = torch.device("cuda")
    max_bs, bs, vocab, pool_size = 8, 4, 64, 16
    backend = _make_greedy_backend(max_bs, 1, vocab, pool_size)
    states = RuntimeStates(
        req_pool_size=pool_size,
        input_vocab_size=vocab,
        vocab_size=vocab,
        output_length=1,
        device=device,
    )
    request_ends = backend.request_ends_view(max_bs)
    nan_guard = NanGuard.create(
        enable_nan_guard, max_bs, device, flags=backend.nan_flags_view(max_bs)
    )

    capture_stream = torch.cuda.Stream()
    exec_stream = torch.cuda.Stream()
    d2h_stream = torch.cuda.Stream()
    outputs_ready = torch.cuda.Event()
    d2h_done = torch.cuda.Event(external=True)
    d2h_done.record(d2h_stream)
    d2h_stream.synchronize()

    # Persistent graph inputs.
    logits_buf = torch.zeros((bs, vocab), dtype=torch.float32, device=device)
    candidates_buf = torch.zeros((bs, 1), dtype=torch.int32, device=device)
    req_slots = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    input_lens = torch.ones((bs,), dtype=torch.int32, device=device)
    empty_ext = torch.empty((0,), dtype=torch.int32, device=device)

    # Row 1 stops on token 17; row 3 has max_new_tokens=9999 (never ends).
    stop_token = 17
    states.bind_stop_criteria(
        [10, 11, 12, 13],
        [1, 2, 3, 4],
        [
            StopCriteria(stop_token_ids=(stop_token,), token_limit=10000),
            StopCriteria(stop_token_ids=(), token_limit=10000),
            StopCriteria(stop_token_ids=(stop_token,), token_limit=10000),
            StopCriteria(stop_token_ids=(), token_limit=10000),
        ],
    )
    states.stopped.zero_()

    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=bs,
        num_extends=0,
        input_num_tokens=bs,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, bs, 1),
    )
    sampling_info = SamplingBatchInfo(
        req_pool_indices=req_slots,
        valid_cache_lengths=states.valid_cache_lengths,
        vocab_size=vocab,
        device=device,
    )

    def step_body():
        # Simulate target forward ahead of the external WAR wait.
        torch.cuda._sleep(10_000)
        torch.cuda.current_stream(device).wait_event(d2h_done)
        nan_guard.clear_flags()
        logits_out = LogitsProcessorOutput(next_token_logits=logits_buf)
        nan_guard.audit_logits(logits_out, ctx)
        tokens, lengths = backend.verify(
            logits_out, sampling_info, candidates_buf, tree=None
        )
        states.apply_stop_conditions(
            req_slots,
            tokens,
            lengths,
            input_lens,
            empty_ext,
            request_ends[:bs],
            num_extends=0,
            num_prefill_outputs=0,
            decode_width=1,
            padding_index=pool_size,
        )
        nan_guard.merge_oov(tokens, ctx, vocab)
        tokens.clamp_(0, vocab - 1)
        return tokens, lengths

    # Warmup and capture on capture_stream (different from exec_stream).
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        step_body()
    capture_stream.synchronize()
    states.stopped.zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(graph, stream=capture_stream):
            g_tokens, g_lengths = step_body()
    capture_stream.synchronize()
    states.stopped.zero_()

    # Precompute 512 deterministic step patterns (varying tokens, stop hits,
    # and NaN rows) and run them back-to-back with overlapped d2h_stream.
    num_steps = 512
    in_flight: deque[
        tuple[int, object, tuple, list[int], list[int], list[int] | None]
    ] = deque()
    ring_ptrs = {slot.buf.data_ptr() for slot in backend._d2h_ring}
    ring_hits = 0

    exec_stream.wait_stream(torch.cuda.current_stream(device))
    for step in range(num_steps):
        # Reset stopped flags before each step so row 0/2 can hit stop_token repeatedly.
        step_tokens = [
            stop_token if (step % 7 == 0 and r == 0) else ((step * 5 + r * 11) % vocab)
            for r in range(bs)
        ]
        nan_row = (step % 13) if (step % 13) < bs else None
        expected_ends = [
            1 if (r in (0, 2) and step_tokens[r] == stop_token) else 0
            for r in range(bs)
        ]
        expected_nan = (
            [1 if r == nan_row else 0 for r in range(bs)] if enable_nan_guard else None
        )
        # When NaN logits are sanitized to -1e30 on a row, argmax picks col 0
        # unless another col is larger; set target col to +20 so non-NaN cols win
        # except when col == target_col is NaN (all non-NaN cols are 0 -> argmax 0).
        host_logits = torch.zeros((bs, vocab), dtype=torch.float32)
        for r in range(bs):
            host_logits[r, step_tokens[r]] = 20.0
        if nan_row is not None:
            host_logits[nan_row, step_tokens[nan_row]] = float("nan")
            expected_tokens = list(step_tokens)
            # With NanGuard enabled, NaN is replaced with -1e30 so argmax is 0
            # (or 1 if token 0 was the NaN col). With NanGuard disabled, CUDA
            # argmax on NaN is left unchecked for that row's token id.
            if enable_nan_guard:
                expected_tokens[nan_row] = 1 if step_tokens[nan_row] == 0 else 0
                if nan_row in (0, 2) and step_tokens[nan_row] == stop_token:
                    expected_ends[nan_row] = 0
        else:
            expected_tokens = list(step_tokens)

        with torch.cuda.stream(exec_stream):
            states.stopped.zero_()
            logits_buf.copy_(host_logits, non_blocking=True)
            nan_guard.set_batch_size(bs)
            graph.replay()
            outputs_ready.record(exec_stream)

        copy_event = torch.cuda.Event()
        with torch.cuda.stream(d2h_stream):
            d2h_stream.wait_event(outputs_ready)
            # Periodically delay d2h_stream far past the 10k-cycle target forward
            # to force the in-graph ExternalEventWait to actually stall Step N+1.
            if step % 16 == 0:
                torch.cuda._sleep(300_000)
            packed = backend.copy_packed_step_outputs_d2h(
                g_tokens,
                g_lengths,
                request_ends[:bs],
                nan_guard.flags_device_view(bs),
                done_event=copy_event,
            )
            assert packed is not None
            if packed[0].data_ptr() in ring_ptrs:
                ring_hits += 1
            copy_event.record(d2h_stream)
            d2h_done.record(d2h_stream)

        in_flight.append(
            (step, copy_event, packed, expected_tokens, expected_ends, expected_nan)
        )
        # Keep up to 3 steps simultaneously in-flight (mirrors overlap depth).
        if len(in_flight) >= 4:
            s_idx, ev, (t_c, l_c, e_c, f_c), exp_t, exp_e, exp_n = in_flight.popleft()
            ev.synchronize()
            assert l_c.tolist() == [1] * bs, f"step {s_idx}: lengths {l_c.tolist()}"
            assert (
                e_c.tolist() == exp_e
            ), f"step {s_idx}: ends {e_c.tolist()} != {exp_e}"
            if enable_nan_guard:
                assert (
                    t_c.tolist() == exp_t
                ), f"step {s_idx}: tokens {t_c.tolist()} != {exp_t}"
                assert (
                    f_c is not None and f_c.tolist() == exp_n
                ), f"step {s_idx}: nan {f_c.tolist()} != {exp_n}"
            else:
                assert f_c is None
                if (s_idx % 13) >= bs:
                    assert (
                        t_c.tolist() == exp_t
                    ), f"step {s_idx}: tokens {t_c.tolist()} != {exp_t}"

    while in_flight:
        s_idx, ev, (t_c, l_c, e_c, f_c), exp_t, exp_e, exp_n = in_flight.popleft()
        ev.synchronize()
        assert l_c.tolist() == [1] * bs, f"step {s_idx}: lengths {l_c.tolist()}"
        assert e_c.tolist() == exp_e, f"step {s_idx}: ends {e_c.tolist()} != {exp_e}"
        if enable_nan_guard:
            assert (
                t_c.tolist() == exp_t
            ), f"step {s_idx}: tokens {t_c.tolist()} != {exp_t}"
            assert f_c is not None and f_c.tolist() == exp_n
        else:
            assert f_c is None
            if (s_idx % 13) >= bs:
                assert t_c.tolist() == exp_t

    # Almost every step must hit the pinned ring without per-step host alloc.
    assert ring_hits == num_steps
    graph.reset()


@torch.inference_mode()
def test_d2h_stream_leaves_zero_dtoh_on_execution_stream():
    """Profiler verification: packed D2H runs strictly on d2h_stream with
    exactly 1 Memcpy DtoH per step and 0 Memcpy DtoH on execution_stream."""
    device = torch.device("cuda")
    max_bs, bs, vocab, pool_size = 8, 4, 64, 16
    backend = _make_greedy_backend(max_bs, 1, vocab, pool_size)
    request_ends = backend.request_ends_view(max_bs)
    nan_flags = backend.nan_flags_view(max_bs)

    exec_stream = torch.cuda.Stream()
    d2h_stream = torch.cuda.Stream()
    outputs_ready = torch.cuda.Event()
    d2h_done = torch.cuda.Event(external=True)
    d2h_done.record(d2h_stream)
    d2h_stream.synchronize()

    tokens_dev = backend._predict_buf[:bs]
    lengths_dev = backend._accept_length_buf[:bs]

    # Warmup ring + streams.
    with torch.cuda.stream(exec_stream):
        exec_stream.wait_event(d2h_done)
        tokens_dev.fill_(5)
        lengths_dev.fill_(1)
        request_ends[:bs].zero_()
        nan_flags[:bs].zero_()
        outputs_ready.record(exec_stream)
    ev = torch.cuda.Event()
    with torch.cuda.stream(d2h_stream):
        d2h_stream.wait_event(outputs_ready)
        _ = backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, request_ends[:bs], nan_flags[:bs], done_event=ev
        )
        ev.record(d2h_stream)
        d2h_done.record(d2h_stream)
    d2h_stream.synchronize()
    exec_stream.synchronize()

    steps = 10
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for step in range(steps):
            with torch.cuda.stream(exec_stream):
                exec_stream.wait_event(d2h_done)
                tokens_dev.fill_(step)
                outputs_ready.record(exec_stream)
            ev = torch.cuda.Event()
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(outputs_ready)
                res = backend.copy_packed_step_outputs_d2h(
                    tokens_dev,
                    lengths_dev,
                    request_ends[:bs],
                    nan_flags[:bs],
                    done_event=ev,
                )
                assert res is not None
                ev.record(d2h_stream)
                d2h_done.record(d2h_stream)
            ev.synchronize()
            assert res[0].tolist() == [step] * bs
            del res
        exec_stream.synchronize()
        d2h_stream.synchronize()

    dtoh_events = [
        e for e in prof.events() if "DtoH" in e.name or "Device to Host" in e.name
    ]
    assert (
        len(dtoh_events) == steps
    ), f"expected exactly {steps} single packed DtoH copies, got {len(dtoh_events)}"
    # Every DtoH must run on a stream distinct from execution_stream.
    exec_stream_id = exec_stream.stream_id
    for e in dtoh_events:
        assert getattr(e, "stream", None) != exec_stream_id


@torch.inference_mode()
def test_decode_graph_overlap_with_dedicated_d2h_stream():
    """DecodeGraphOverlap + packed d2h_stream + in-graph clamp_ before
    record_prefix() + external d2h_done wait produce exact results."""
    from tokenspeed.runtime.execution._draft_overlap import DecodeGraphOverlap

    device = torch.device("cuda")
    max_bs, bs, vocab, pool_size = 4, 2, 32, 8
    backend = _make_greedy_backend(max_bs, 1, vocab, pool_size)
    request_ends = backend.request_ends_view(max_bs)
    nan_flags = backend.nan_flags_view(max_bs)

    overlap = DecodeGraphOverlap()
    exec_stream = torch.cuda.Stream()
    d2h_stream = torch.cuda.Stream()
    outputs_ready = torch.cuda.Event()
    d2h_done = torch.cuda.Event(external=True)
    d2h_done.record(d2h_stream)
    d2h_stream.synchronize()

    step_in = torch.zeros(bs, dtype=torch.int32, device=device)
    tokens_dev = backend._predict_buf[:bs]
    lengths_dev = backend._accept_length_buf[:bs]
    tail_out = torch.zeros(bs, dtype=torch.int32, device=device)

    def body():
        torch.cuda.current_stream(device).wait_event(d2h_done)
        nan_flags[:bs].zero_()
        tokens_dev.copy_(step_in)
        lengths_dev.fill_(1)
        request_ends[:bs].copy_(step_in % 2)
        # Clamp BEFORE record_prefix() so execution_stream / d2h_stream always
        # read finalized clamped tokens.
        tokens_dev.clamp_(0, vocab - 1)
        saved = overlap.snapshot(tokens_dev)
        overlap.record_prefix()
        torch.cuda._sleep(80_000)
        tail_out.copy_(saved)

    with torch.cuda.stream(exec_stream):
        body()
    exec_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(exec_stream):
        with overlap.capture(graph), torch.cuda.graph(graph, stream=exec_stream):
            body()
    exec_stream.synchronize()

    for step in range(12):
        # Include an out-of-vocab value (> vocab - 1) to verify clamp_ landed
        # before record_prefix() released d2h_stream.
        raw = torch.tensor([step, vocab + step], dtype=torch.int32, device=device)
        with torch.cuda.stream(exec_stream):
            overlap.prepare_batch(((1, 1), (2, 2)), reset_state=False)
            step_in.copy_(raw)
            overlap.replay(graph, live_rows=bs)
            outputs_ready.record(exec_stream)

        copy_event = torch.cuda.Event()
        with torch.cuda.stream(d2h_stream):
            d2h_stream.wait_event(outputs_ready)
            packed = backend.copy_packed_step_outputs_d2h(
                tokens_dev,
                lengths_dev,
                request_ends[:bs],
                nan_flags[:bs],
                done_event=copy_event,
            )
            assert packed is not None
            copy_event.record(d2h_stream)
            d2h_done.record(d2h_stream)

        fence = overlap.fence_outputs(copy_event)
        fence.synchronize()
        assert packed[0].tolist() == [step, vocab - 1]
        assert packed[1].tolist() == [1, 1]
        assert packed[2].tolist() == [step % 2, (vocab + step) % 2]
        assert packed[3].tolist() == [0, 0]
        assert tail_out.cpu().tolist() == [step, vocab - 1]
        overlap.settle()
        del packed

    overlap.release()
    graph.reset()


def _check_memory_saver_zero_occupancy_on_cuda():
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    device = torch.device("cuda")
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")

    max_bs, bs, vocab, pool_size = 8, 4, 64, 16
    with saver.named_region("runtime_states"):
        backend = _make_greedy_backend(max_bs, 2, vocab, pool_size)
        request_ends = backend.request_ends_view(max_bs)
        nan_guard = NanGuard.create(
            True, max_bs, device, flags=backend.nan_flags_view(max_bs)
        )
        step_val = torch.zeros(bs, dtype=torch.int32, device=device)

    capture_stream = torch.cuda.Stream()
    exec_stream = torch.cuda.Stream()
    d2h_stream = torch.cuda.Stream()
    outputs_ready = torch.cuda.Event()
    d2h_done = torch.cuda.Event(external=True)
    d2h_done.record(d2h_stream)
    d2h_stream.synchronize()

    tokens_dev = backend._predict_buf[:bs]
    lengths_dev = backend._accept_length_buf[:bs]

    def body():
        torch.cuda.current_stream(device).wait_event(d2h_done)
        nan_guard.clear_flags()
        tokens_dev.copy_(step_val)
        lengths_dev.fill_(1)
        request_ends[:bs].copy_(step_val % 2)
        nan_guard.flags[:bs].copy_((step_val > 50).to(torch.int32))

    with torch.cuda.stream(capture_stream):
        body()
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(capture_stream):
        with saver.cuda_graph(
            graph, pool=None, stream=capture_stream, tag="cuda_graph"
        ):
            body()
    capture_stream.synchronize()

    slab_ptr = backend._output_slab_buf.data_ptr()
    nan_ptr = nan_guard.flags.data_ptr()
    ends_ptr = request_ends.data_ptr()

    # Run 3 full release/resume cycles and verify 0 bytes in ordinary CUDA
    # segments (segment_pool_id=(0, 0)), preserved addresses, and working
    # post-resume graph + d2h_stream + pinned ring execution.
    for cycle in range(3):
        torch.cuda.synchronize()
        torch._C._cuda_clearCublasWorkspaces()
        gc.collect()
        torch.cuda.empty_cache()

        saver.pause(tag="cuda_graph")
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, f"cycle {cycle}: leaked {ordinary} bytes in (0, 0) pool"

        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")

        assert backend._output_slab_buf.data_ptr() == slab_ptr
        assert nan_guard.flags.data_ptr() == nan_ptr
        assert request_ends.data_ptr() == ends_ptr

        val = 49 + cycle * 5  # cycle 0 -> 49 (no nan), cycles 1,2 -> 54,59 (nan=1)
        with torch.cuda.stream(exec_stream):
            step_val.fill_(val)
            nan_guard.set_batch_size(bs)
            graph.replay()
            outputs_ready.record(exec_stream)

        copy_event = torch.cuda.Event()
        with torch.cuda.stream(d2h_stream):
            d2h_stream.wait_event(outputs_ready)
            packed = backend.copy_packed_step_outputs_d2h(
                tokens_dev,
                lengths_dev,
                request_ends[:bs],
                nan_guard.flags_device_view(bs),
                done_event=copy_event,
            )
            assert packed is not None
            copy_event.record(d2h_stream)
            d2h_done.record(d2h_stream)

        copy_event.synchronize()
        assert packed[0].tolist() == [val] * bs
        assert packed[1].tolist() == [1] * bs
        assert packed[2].tolist() == [val % 2] * bs
        assert packed[3].tolist() == [1 if val > 50 else 0] * bs
        del packed

    d2h_stream.synchronize()
    exec_stream.synchronize()
    graph.reset()
    # Match test_torch_memory_saver_adapter.py: avoid interpreter shutdown
    # tearing down preload-backed MemPools via cuMemFree_v2.
    import os

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def test_packed_output_slab_nan_guard_d2h_stream_memory_saver_zero_occupancy():
    """Subprocess 3-cycle VMM release/resume check for _output_slab_buf,
    NanGuard.flags, request_ends, _d2h_ring, and _d2h_stream external event."""
    import torch_memory_saver

    code = (
        "from test.runtime.test_packed_d2h_stream_and_ring import "
        "_check_memory_saver_zero_occupancy_on_cuda; "
        "_check_memory_saver_zero_occupancy_on_cuda()"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", code], check=True)


@torch.inference_mode()
def test_cuda_pinned_ring_lease_survives_numpy_view_with_async_dma():
    """On CUDA, _PinnedLease preserves is_pinned() for async DMA and keeps the
    ring slot busy while only a result_buffer() NumPy view remains alive."""
    from tokenspeed.runtime.engine.result_buffers import result_buffer

    device = torch.device("cuda")
    backend = _make_greedy_backend(4, 2, 32, 8)
    tokens_dev = backend._predict_buf[:4]
    lengths_dev = backend._accept_length_buf[:2]
    ends_dev = backend.request_ends_view(4)[:2]
    flags_dev = backend.nan_flags_view(4)[:2]
    tokens_dev.copy_(torch.tensor([11, 12, 13, 14], dtype=torch.int32, device=device))
    lengths_dev.copy_(torch.tensor([2, 1], dtype=torch.int32, device=device))
    ends_dev.copy_(torch.tensor([1, 0], dtype=torch.int32, device=device))
    flags_dev.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))

    d2h_stream = torch.cuda.Stream()
    ev = torch.cuda.Event()
    d2h_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(d2h_stream):
        packed = backend.copy_packed_step_outputs_d2h(
            tokens_dev, lengths_dev, ends_dev, flags_dev, done_event=ev
        )
        assert packed is not None
        assert packed[0].is_pinned()
        ev.record(d2h_stream)
    ev.synchronize()

    slot = backend._d2h_ring[0]
    arr = result_buffer(packed[0])
    del packed
    gc.collect()
    assert not slot.is_free()
    assert arr.tolist() == [11, 12, 13, 14]

    del arr
    gc.collect()
    assert slot.is_free()


@torch.inference_mode()
def test_d2h_stream_record_stream_protects_non_slab_and_logprob_tensors():
    """Ephemeral non-slab outputs and logprobs copied on _d2h_stream must stay
    protected via record_stream() while execution_stream immediately allocates
    and overwrites matching blocks on subsequent steps."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.types import ForwardLogprobs, StopCriteria
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    device = torch.device("cuda")
    max_bs, bs = 4, 4
    backend = _make_greedy_backend(max_bs, 1, 64, 8)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cuda"
    executor.device_module = torch.cuda
    executor.default_stream = torch.cuda.default_stream(device)
    executor.execution_stream = torch.cuda.Stream()
    executor._d2h_stream = torch.cuda.Stream()
    executor._outputs_ready_event = torch.cuda.Event()
    executor._d2h_done_event = torch.cuda.Event(external=True)
    executor._d2h_done_event.record(executor._d2h_stream)
    executor._d2h_stream.synchronize()
    executor.log_step = 0
    executor._prev_decode_bs = 0
    executor._gather_decode_ids_in_forward = False
    executor._update_runtime_state_in_forward = True
    executor._active_multimodal_context = None
    executor._active_positions_override = None
    executor.config = SimpleNamespace(
        enable_adaptive_verify=False,
        output_length=1,
        query_shard_size=1,
        query_shard_rank=0,
        overlap_schedule_depth=0,
        spec_algo=None,
        spec_num_tokens=1,
        grammar_backend="none",
        pp_size=1,
    )
    executor.drafter = None
    executor.dspark_context_producer = None
    executor.tree_spec = None
    executor.grammar_runtime = None
    executor.request_ends = backend.request_ends_view(max_bs)
    executor.nan_guard = NanGuard.create(False, max_bs, device)
    executor.sampling_backend = backend
    executor.token_to_kv_pool = None
    executor.memory_saver_adapter = SimpleNamespace(
        named_region=lambda _name: nullcontext()
    )
    executor._cache_runtime_contract = SimpleNamespace(
        group_specs=(SimpleNamespace(group_id="kv", attn_kind="full"),),
        virtual_block_counts={"kv": 8},
    )
    executor._validate_page_ids = False

    class _Backend(CachePoolBinding):
        skips_incomplete_prefill_outputs = False

    executor.attn_backend = _Backend()
    executor.draft_attn_backend = None
    executor.model_runner = SimpleNamespace(
        mapping=SimpleNamespace(requires_forward_coordination=False)
    )
    executor.mm_runtime = SimpleNamespace(build_positions_override=lambda **k: None)
    executor.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.ones(8, dtype=torch.int32, device=device),
        draft_probs=None,
        future_draft_q=None,
        vocab_size=64,
        bind_stop_criteria=lambda *_a: None,
        seed_request_token_history=lambda *_a: None,
    )
    req_idx = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    executor.input_buffers = SimpleNamespace(
        req_pool_indices_buf=req_idx,
        state_write_req_pool_indices_buf=req_idx,
        input_lengths_buf=torch.ones(bs, dtype=torch.int32, device=device),
        input_ids_buf=torch.zeros(16, dtype=torch.int32, device=device),
        extend_prefix_lens_buf=torch.zeros(bs, dtype=torch.int32, device=device),
        extend_prefix_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_seq_lens_buf=torch.zeros(bs, dtype=torch.int32, device=device),
        extend_seq_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_prompt_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_state_checkpoint_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        fill_input_buffers=lambda *a, **k: None,
        fresh_execution_slots=lambda: torch.empty(0, dtype=torch.int64, device=device),
        load_round_inputs=lambda *a, **k: torch.tensor(
            [step_box[0] % 2 == 0, False, True, False],
            dtype=torch.bool,
            device=device,
        ),
        isolate_invalid_drafts=lambda *a, **k: None,
    )
    executor._reset_valid_cache_length = lambda _op: None
    executor._state_group_ids = lambda: ()
    executor._input_logprob_rows = lambda *a: None
    executor._log_dp_sampling_route = lambda *a: None
    executor._update_runtime_state = lambda **k: None
    executor.complete_pending_drafting = lambda: None

    step_box = [0]

    class _ForwardStep:
        draft_overlap = None
        last_graph_bs = None
        decode_padding_slot = 0

        def decode_padded_bs(self, n, _dp):
            return n

        def __call__(self, *, bs, settle, **_kwargs):
            settle()
            val = step_box[0]
            # Deliberately return fresh ephemeral non-slab tensors + logprobs
            # (simulating mixed batch / prompt logprobs) and delay d2h_stream
            # before allocating & clobbering same-sized tensors on execution_stream.
            toks = torch.full((bs,), val + 10, dtype=torch.int32, device=device)
            lens = torch.full((bs,), 1, dtype=torch.int32, device=device)
            lps = torch.full(
                (bs,), float(val) + 0.25, dtype=torch.float32, device=device
            )
            cprobs = torch.full(
                (bs,), float(val) + 0.5, dtype=torch.float32, device=device
            )
            in_lp = torch.full(
                (bs,), -float(val) - 0.125, dtype=torch.float32, device=device
            )
            executor.request_ends[:bs].fill_(val % 2)
            # Stall d2h_stream slightly so execution_stream races ahead to allocate
            # and poison freed blocks if record_stream() were missing.
            with torch.cuda.stream(executor._d2h_stream):
                torch.cuda._sleep(80_000)
            return (
                toks,
                lens,
                lps,
                cprobs,
                ForwardLogprobs(
                    input_token_logprobs=in_lp, input_token_ids_logprobs=in_lp - 1
                ),
            )

    executor.forward_step = _ForwardStep()

    forward_op = SimpleNamespace(
        decode_input_ids=[],
        execution_slots=list(range(1, bs + 1)),
        execution_slot_fresh=[False] * bs,
        request_ids=[f"r{i}" for i in range(bs)],
        request_pool_indices=list(range(1, bs + 1)),
        input_lengths=[1] * bs,
        extend_prefix_lens=[],
        prefill_lengths=[1] * bs,
        num_extends=lambda: 0,
        block_tables={"kv": [[1]] * bs},
        slot_tables={},
        compact_windows={},
        block_table_array=lambda gid: torch.ones((bs, 1), dtype=torch.int32).numpy(),
    )

    from tokenspeed.runtime.execution import model_executor as me_mod

    orig_build = me_mod.build_managed_cache_metadata
    me_mod.build_managed_cache_metadata = lambda *a, **k: SimpleNamespace(
        tables=lambda **_: {
            "kv": torch.ones((bs, 1), dtype=torch.int32, device=device)
        },
        tables_cpu=lambda **_: {},
    )
    try:
        pending = []
        for step in range(32):
            step_box[0] = step
            res = executor.execute_forward_op(
                forward_op,
                sampling_params_list=[],
                ngram_inputs=None,
                request_history_seeds=None,
                input_logprob_plan=None,
                sampled_top_k=0,
                stop_criteria=[StopCriteria((), 100)] * bs,
                admission_ids=list(range(1, bs + 1)),
            )
            # Immediately allocate and poison same-sized CUDA blocks on
            # execution_stream to catch any missing record_stream() UAF.
            with torch.cuda.stream(executor.execution_stream):
                for _ in range(8):
                    poison_i32 = torch.full(
                        (bs,), -999, dtype=torch.int32, device=device
                    )
                    poison_f32 = torch.full(
                        (bs,), -777.0, dtype=torch.float32, device=device
                    )
                    del poison_i32, poison_f32
            pending.append((step, res))

        for step, res in pending:
            res.sync()
            assert res.output_tokens.tolist() == [step + 10] * bs
            assert res.output_lengths.tolist() == [1] * bs
            assert res.output_request_ends.tolist() == [step % 2] * bs
            assert res.output_logprobs.tolist() == [float(step) + 0.25] * bs
            assert (
                res.output_token_cumulative_probs.tolist() == [float(step) + 0.5] * bs
            )
            assert res.input_token_logprobs.tolist() == [-float(step) - 0.125] * bs
            assert res.input_token_ids_logprobs.tolist() == [-float(step) - 1.125] * bs
            expected_inv = [2 if step % 2 == 0 else 0, 0, 2, 0]
            assert res.output_nan_flags.tolist() == expected_inv
    finally:
        me_mod.build_managed_cache_metadata = orig_build
        executor._d2h_stream.synchronize()
        executor.execution_stream.synchronize()


@torch.inference_mode()
def test_d2h_stream_records_events_on_exception():
    """If an exception occurs inside the d2h_stream block after packed DMA is
    enqueued, finally: must still record copy_event and _d2h_done_event so the
    ring slot event does not remain unrecorded (.query() == True)."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from tokenspeed.runtime.execution import model_executor as me_mod
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.types import StopCriteria
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    device = torch.device("cuda")
    max_bs, bs = 4, 2
    backend = _make_greedy_backend(max_bs, 1, 64, 8)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cuda"
    executor.device_module = torch.cuda
    executor.default_stream = torch.cuda.default_stream(device)
    executor.execution_stream = torch.cuda.Stream()
    executor._d2h_stream = torch.cuda.Stream()
    executor._outputs_ready_event = torch.cuda.Event()
    executor._d2h_done_event = torch.cuda.Event(external=True)
    executor._d2h_done_event.record(executor._d2h_stream)
    executor._d2h_stream.synchronize()
    executor.log_step = 0
    executor._prev_decode_bs = 0
    executor._gather_decode_ids_in_forward = False
    executor._update_runtime_state_in_forward = True
    executor._active_multimodal_context = None
    executor._active_positions_override = None
    executor.config = SimpleNamespace(
        enable_adaptive_verify=False,
        output_length=1,
        query_shard_size=1,
        query_shard_rank=0,
        overlap_schedule_depth=0,
        spec_algo=None,
        spec_num_tokens=1,
        grammar_backend="none",
        pp_size=1,
    )
    executor.drafter = None
    executor.dspark_context_producer = None
    executor.tree_spec = None
    executor.grammar_runtime = None
    executor.request_ends = backend.request_ends_view(max_bs)
    executor.nan_guard = NanGuard.create(
        True, max_bs, device, flags=backend.nan_flags_view(max_bs)
    )
    executor.sampling_backend = backend
    executor.token_to_kv_pool = None
    executor.memory_saver_adapter = SimpleNamespace(
        named_region=lambda _name: nullcontext()
    )
    executor._cache_runtime_contract = SimpleNamespace(
        group_specs=(SimpleNamespace(group_id="kv", attn_kind="full"),),
        virtual_block_counts={"kv": 8},
    )
    executor._validate_page_ids = False

    class _Backend(CachePoolBinding):
        skips_incomplete_prefill_outputs = False

    executor.attn_backend = _Backend()
    executor.draft_attn_backend = None
    executor.model_runner = SimpleNamespace(
        mapping=SimpleNamespace(requires_forward_coordination=False)
    )
    executor.mm_runtime = SimpleNamespace(build_positions_override=lambda **k: None)
    executor.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.ones(8, dtype=torch.int32, device=device),
        draft_probs=None,
        future_draft_q=None,
        vocab_size=64,
        bind_stop_criteria=lambda *_a: None,
        seed_request_token_history=lambda *_a: None,
    )
    req_idx = torch.arange(1, bs + 1, dtype=torch.int64, device=device)
    executor.input_buffers = SimpleNamespace(
        req_pool_indices_buf=req_idx,
        state_write_req_pool_indices_buf=req_idx,
        input_lengths_buf=torch.ones(bs, dtype=torch.int32, device=device),
        input_ids_buf=torch.zeros(16, dtype=torch.int32, device=device),
        extend_prefix_lens_buf=torch.zeros(bs, dtype=torch.int32, device=device),
        extend_prefix_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_seq_lens_buf=torch.zeros(bs, dtype=torch.int32, device=device),
        extend_seq_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_prompt_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        extend_state_checkpoint_lens_cpu=torch.zeros(bs, dtype=torch.int32),
        fill_input_buffers=lambda *a, **k: None,
        fresh_execution_slots=lambda: torch.empty(0, dtype=torch.int64, device=device),
        load_round_inputs=lambda *a, **k: None,
    )
    executor._reset_valid_cache_length = lambda _op: None
    executor._state_group_ids = lambda: ()
    executor._input_logprob_rows = lambda *a: None
    executor._log_dp_sampling_route = lambda *a: None
    executor._update_runtime_state = lambda **k: None
    executor.complete_pending_drafting = lambda: None

    class _BoomLogprobs:
        input_token_logprobs = None
        input_top_logprobs_val = None
        input_top_logprobs_idx = None
        output_top_logprobs_val = None
        output_top_logprobs_idx = None
        full_vocab_topk = None
        full_vocab_logprobs = None

        def to_host(self):
            raise RuntimeError("boom in forward_logprobs.to_host")

    class _ForwardStep:
        draft_overlap = None
        last_graph_bs = None
        decode_padding_slot = 0

        def decode_padded_bs(self, n, _dp):
            return n

        def __call__(self, *, bs, settle, **_kwargs):
            settle()
            # Keep d2h_stream busy long enough that a recorded event has
            # query() == False immediately after exception unwind.
            with torch.cuda.stream(executor._d2h_stream):
                torch.cuda._sleep(20_000_000)
            return (
                backend._predict_buf[:bs],
                backend._accept_length_buf[:bs],
                None,
                None,
                _BoomLogprobs(),
            )

    executor.forward_step = _ForwardStep()
    forward_op = SimpleNamespace(
        decode_input_ids=[],
        execution_slots=list(range(1, bs + 1)),
        execution_slot_fresh=[False] * bs,
        request_ids=["r0", "r1"],
        request_pool_indices=[1, 2],
        input_lengths=[1, 1],
        extend_prefix_lens=[],
        prefill_lengths=[1, 1],
        num_extends=lambda: 0,
    )

    orig_build = me_mod.build_managed_cache_metadata
    me_mod.build_managed_cache_metadata = lambda *a, **k: SimpleNamespace(
        tables=lambda **_: {
            "kv": torch.ones((bs, 1), dtype=torch.int32, device=device)
        },
        tables_cpu=lambda **_: {},
    )
    try:
        with pytest.raises(RuntimeError, match="boom in forward_logprobs.to_host"):
            executor.execute_forward_op(
                forward_op,
                sampling_params_list=[],
                ngram_inputs=None,
                request_history_seeds=None,
                input_logprob_plan=None,
                sampled_top_k=0,
                stop_criteria=[StopCriteria((), 100)] * bs,
                admission_ids=[1, 2],
            )
        slot = backend._d2h_ring[0]
        assert slot.done_event is not None
        # Both copy_event (slot.done_event) and _d2h_done_event were recorded on
        # d2h_stream by finally:, so their underlying CUDA events are created
        # and still pending while the sleep executes.
        assert slot.done_event.cuda_event != 0
        assert not slot.done_event.query()
        assert not executor._d2h_done_event.query()
        executor._d2h_stream.synchronize()
        assert slot.done_event.query()
        assert executor._d2h_done_event.query()
        assert slot.is_free()
    finally:
        me_mod.build_managed_cache_metadata = orig_build
        executor._d2h_stream.synchronize()
        executor.execution_stream.synchronize()


@torch.inference_mode()
def test_packed_copy_requires_event_and_fences_dropped_views():
    backend = _make_greedy_backend(4, 2, 32, 8)
    fields = (
        backend._predict_buf[:4],
        backend._accept_length_buf[:2],
        backend.request_ends_view(4)[:2],
        None,
    )
    with pytest.raises(ValueError, match="done_event"):
        backend.copy_packed_step_outputs_d2h(*fields)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    done = torch.cuda.Event()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(100_000_000)
        packed = backend.copy_packed_step_outputs_d2h(*fields, done_event=done)
        done.record()
        pointer = packed[0].data_ptr()
        del packed
        for _ in backend._d2h_ring:
            other = backend.copy_packed_step_outputs_d2h(*fields, done_event=done)
            assert other[0].data_ptr() != pointer
            del other
        assert not done.query()
    stream.synchronize()
    assert backend._d2h_ring[0].is_free()
