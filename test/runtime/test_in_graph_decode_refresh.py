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

"""In-graph paged decode metadata refresh, steady-state elision, and VMM zero-occupancy."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.test_router_slot_tables import (  # noqa: E402
    FULL,
    SWA,
    _contract_for,
    _make_router,
    _SlotForwardOp,
    _StubLeaf,
    _StubPool,
    _two_group_specs,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.execution.cache_loc_kernel import (  # noqa: E402
    fused_decode_input_prep_padded,
    fused_decode_input_prep_padded_kernel,
    gather_decode_input_ids,
    gather_decode_input_ids_kernel,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (  # noqa: E402
    CacheBatchMetadata,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import (  # noqa: E402
    CacheGroupRouter,
)

register_cuda_ci(
    est_time=45,
    suite="runtime-1gpu",
    exclusive_gpu="verifies CUDA graph in-graph decode refresh and VMM zero-occupancy",
)


class _NonCopyOnlyLeaf(_StubLeaf):
    def decode_buffer_targets(self, bs: int):
        del bs
        return None


def test_supports_in_graph_decode_refresh_gating():
    """Only CUDA routers with initialized slot tables and copy-only leaves opt in."""
    specs = _two_group_specs()
    cpu_router, _ = _make_router("cpu", max_bs=4, num_slots=16, specs=specs)
    assert cpu_router.supports_in_graph_decode_refresh() is False

    if not torch.cuda.is_available():
        return

    cuda_no_slots, _ = _make_router("cuda", max_bs=4, num_slots=0, specs=specs)
    assert cuda_no_slots.supports_in_graph_decode_refresh() is False

    cuda_router, pool = _make_router("cuda", max_bs=4, num_slots=16, specs=specs)
    assert cuda_router.supports_in_graph_decode_refresh() is True

    # Rebind clears slot tables until init_cuda_graph_state runs again.
    cuda_router.set_cache_pool(_StubPool(specs, {FULL: 2, SWA: 1}))
    assert cuda_router.supports_in_graph_decode_refresh() is False
    cuda_router.init_cuda_graph_state(
        4, incremental_slot_count=16, max_tokens_per_req=2, overlap_schedule_depth=1
    )
    assert cuda_router.supports_in_graph_decode_refresh() is True

    # A non-copy-only leaf disables in-graph refresh cleanly.
    non_copy = CacheGroupRouter(
        lambda gid, gran: _NonCopyOnlyLeaf(
            kernel_page_size=4 if gid == FULL else 2,
            max_num_pages=64,
            device="cuda",
        ),
        is_draft=False,
        spec_num_tokens=1,
        device="cuda",
        consumed_group_ids=None,
    )
    non_copy.set_cache_pool(pool)
    non_copy.init_cuda_graph_state(4, incremental_slot_count=16)
    assert non_copy.supports_in_graph_decode_refresh() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_in_graph_decode_prologue_dynamic_actual_bs_and_zero_compiles():
    """One captured graph for padded_bs runs fused_decode_input_prep_padded +
    refresh_decode_metadata_in_graph + gather_decode_input_ids for any
    0 <= actual_bs <= padded_bs, matching dense refresh bit-for-bit with 0 JITs."""
    from tokenspeed_kernel.ops.metadata.decode_tables import (
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
    )

    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    if kernel_test_dir not in sys.path:
        sys.path.insert(0, kernel_test_dir)
    from utils import assert_no_triton_compile

    specs = _two_group_specs()
    contract = _contract_for(specs)
    padded_bs = 8
    max_bs = 16
    num_slots = 32
    pad_slot = num_slots - 1
    width = 2
    max_tokens = max_bs * width

    router, _ = _make_router(
        "cuda", max_bs=max_bs, num_slots=num_slots, spec_num_tokens=width, specs=specs
    )
    ref_router, _ = _make_router(
        "cuda", max_bs=max_bs, num_slots=0, spec_num_tokens=width, specs=specs
    )
    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_tokens,
        state_write_padding_pool_index=pad_slot,
        device="cuda",
    )
    states = RuntimeStates(
        req_pool_size=pad_slot,
        input_vocab_size=256,
        vocab_size=128,
        output_length=width,
        device="cuda",
    )
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")

    # Warm all kernels up front.
    ib.warmup_kernels(states.valid_cache_lengths)
    router.warmup_decode_kernels()

    # Seed valid_cache_lengths and future_input_map for live slots.
    for s in range(1, pad_slot):
        states.valid_cache_lengths[s] = 10 + s
        states.future_input_map[s, 0] = (s * 7) % 256
        states.future_input_map[s, 1] = (s * 13) % 128

    def in_graph_prologue():
        fused_decode_input_prep_padded(
            req_pool_indices=ib.req_pool_indices_buf,
            valid_cache_lengths=states.valid_cache_lengths,
            positions=ib.positions_buf,
            seq_lens=ib.seq_lens_buf,
            state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
            input_lengths=ib.input_lengths_buf,
            input_ids=ib.input_ids_buf,
            mrope_positions=ib.mrope_positions_buf,
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            padded_bs=padded_bs,
            clear_bs=ib.max_bs,
            clear_tokens=ib.max_num_tokens,
            clear_input_lengths=ib.max_num_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=0,
            state_write_padding_slot=pad_slot,
        )
        router.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=ib.req_pool_indices_buf[:padded_bs],
            seq_lens=ib.seq_lens_buf[:padded_bs],
            stopped=states.stopped,
        )
        gather_decode_input_ids(
            states.future_input_map,
            ib.state_write_req_pool_indices_buf[:padded_bs],
            ib.input_ids_buf[: padded_bs * width],
            input_vocab_size=states.input_vocab_size,
            vocab_size=states.vocab_size,
            padding_index=pad_slot,
        )

    # Capture once with actual_bs_dev = 0 on a dedicated capture stream.
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with assert_no_triton_compile(
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
        fused_decode_input_prep_padded_kernel,
        gather_decode_input_ids_kernel,
    ):
        with torch.cuda.stream(cap_stream):
            actual_bs_dev.zero_()
            in_graph_prologue()
        cap_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(graph, stream=cap_stream):
                in_graph_prologue()
        cap_stream.synchronize()

    # Sequence of dynamic actual_bs transitions: 0 -> 3 -> 3 (steady!) ->
    # 8 (full!) -> 2 (shrink + admission reuse) -> 0 (idle).
    steps = [
        (0, [], [], None, None),
        (
            3,
            [3, 11, 20],
            [101, 102, 103],
            {
                FULL: (
                    np.array(
                        [[10, 11, 12], [20, 21, -1], [30, 31, 32]], dtype=np.int32
                    ),
                    3,
                ),
                SWA: (
                    np.array(
                        [[40, 41, 42], [50, 51, -1], [60, 61, 62]], dtype=np.int32
                    ),
                    3,
                ),
            },
            {
                FULL: np.array([[0, 3], [0, 2], [0, 3]], dtype=np.int32),
                SWA: np.array([[0, 3], [0, 2], [0, 3]], dtype=np.int32),
            },
        ),
        # Steady-state repeat (0 delta in router, 0 row-slot upload).
        (
            3,
            [3, 11, 20],
            [101, 102, 103],
            {
                FULL: (
                    np.array(
                        [[10, 11, 12], [20, 21, -1], [30, 31, 32]], dtype=np.int32
                    ),
                    3,
                ),
                SWA: (
                    np.array(
                        [[40, 41, 42], [50, 51, -1], [60, 61, 62]], dtype=np.int32
                    ),
                    3,
                ),
            },
            {
                FULL: np.array([[0, 3], [0, 2], [0, 3]], dtype=np.int32),
                SWA: np.array([[0, 3], [0, 2], [0, 3]], dtype=np.int32),
            },
        ),
        # Grow to full padded_bs=8 with page crossing on slot 3.
        (
            8,
            [3, 11, 20, 4, 5, 6, 7, 8],
            [101, 102, 103, 104, 105, 106, 107, 108],
            {
                FULL: (
                    np.array(
                        [
                            [10, 11, 12, 13],
                            [20, 21, -1, -1],
                            [30, 31, 32, -1],
                            [14, 15, -1, -1],
                            [16, 17, -1, -1],
                            [18, 19, -1, -1],
                            [22, 23, -1, -1],
                            [24, 25, -1, -1],
                        ],
                        dtype=np.int32,
                    ),
                    4,
                ),
                SWA: (
                    np.array(
                        [
                            [41, 42, 43],
                            [50, 51, -1],
                            [60, 61, 62],
                            [70, 71, -1],
                            [72, 73, -1],
                            [74, 75, -1],
                            [76, 77, -1],
                            [78, 79, -1],
                        ],
                        dtype=np.int32,
                    ),
                    4,
                ),
            },
            {
                FULL: np.array(
                    [[0, 4], [0, 2], [0, 3], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2]],
                    dtype=np.int32,
                ),
                SWA: np.array(
                    [[1, 4], [0, 2], [0, 3], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2]],
                    dtype=np.int32,
                ),
            },
        ),
        # Shrink to actual_bs=2 with slot 3 reused by new admission 201!
        (
            2,
            [3, 11],
            [201, 102],
            {
                FULL: (
                    np.array([[80, 81], [20, 99]], dtype=np.int32),
                    2,
                ),
                SWA: (
                    np.array([[82, 83], [50, 51]], dtype=np.int32),
                    2,
                ),
            },
            {
                FULL: np.array([[0, 2], [0, 2]], dtype=np.int32),
                SWA: np.array([[0, 2], [0, 2]], dtype=np.int32),
            },
        ),
        (0, [], [], None, None),
    ]

    for step_idx, (actual_bs, slots_val, adms_val, windows, spans) in enumerate(steps):
        actual_bs_dev.fill_(actual_bs)
        with assert_no_triton_compile(
            _decode_tables_kernel,
            _update_slot_block_tables_kernel,
            fused_decode_input_prep_padded_kernel,
            gather_decode_input_ids_kernel,
        ):
            if actual_bs > 0:
                op = _SlotForwardOp(slots=slots_val, windows=windows, spans=spans)
                if step_idx == 2:
                    # Steady-state step: router fast path must return the exact
                    # cached mapping without touching any H2D or scatter kernel.
                    with patch.object(
                        torch.Tensor,
                        "to",
                        side_effect=AssertionError("unexpected H2D in steady state"),
                    ):
                        st = router.prepare_incremental_decode_tables(op, adms_val)
                    assert set(st) == {FULL, SWA}
                else:
                    st = router.prepare_incremental_decode_tables(op, adms_val)
                    assert set(st) == {FULL, SWA}
                    ib.req_pool_indices_buf[:actual_bs] = torch.tensor(
                        slots_val, dtype=torch.int64, device="cuda"
                    )
            graph.replay()
            torch.cuda.synchronize()

        if actual_bs > 0:
            dense_meta = CacheBatchMetadata.from_forward_op(
                op,
                device="cuda",
                contract=contract,
                num_requests=actual_bs,
                validate_page_ids=False,
                host_tables=False,
            )
            dense_bt = dense_meta.tables(active_forward_op=op)
        else:
            dense_bt = {}

        ref_router.refresh_decode_metadata(
            padded_bs,
            actual_bs,
            ib.req_pool_indices_buf[:padded_bs],
            ib.seq_lens_buf[:padded_bs],
            forward_mode=ForwardMode.DECODE,
            block_tables=dense_bt,
            for_graph_replay=True,
        )
        torch.testing.assert_close(
            router.stacks.tables[:, :padded_bs],
            ref_router.stacks.tables[:, :padded_bs],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            router.stacks.decode_locs[:, : padded_bs * width],
            ref_router.stacks.decode_locs[:, : padded_bs * width],
            atol=0,
            rtol=0,
        )
        for gid in router.group_ids:
            torch.testing.assert_close(
                router.leaves[gid].page_table_buf[:padded_bs],
                ref_router.leaves[gid].page_table_buf[:padded_bs],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                router.leaves[gid].seq_lens_buf[:padded_bs],
                ref_router.leaves[gid].seq_lens_buf[:padded_bs],
                atol=0,
                rtol=0,
            )
        # Padded rows in [actual_bs, padded_bs) must keep seq_lens == width
        # (>= q_len_per_req) across idle (actual_bs=0) and padded spec decode,
        # while the tail [padded_bs, max_bs) scrubs to 1.
        assert ib.seq_lens_buf[:actual_bs].tolist() == [
            10 + s + width for s in slots_val
        ]
        assert ib.seq_lens_buf[actual_bs:padded_bs].tolist() == [width] * (
            padded_bs - actual_bs
        )
        assert ib.seq_lens_buf[padded_bs:max_bs].tolist() == [1] * (max_bs - padded_bs)
        # Check gathered input_ids and padding tail.
        expected_ids = []
        for r in range(padded_bs):
            if r < actual_bs:
                s = slots_val[r]
                expected_ids.extend([(s * 7) % 256, (s * 13) % 128])
            else:
                expected_ids.extend([1, 1])
        assert ib.input_ids_buf[: padded_bs * width].tolist() == expected_ids
        assert ib.input_ids_buf[padded_bs * width :].tolist() == [1] * (
            max_tokens - padded_bs * width
        )
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_steady_state_row_slots_elision_and_invalidation():
    """InputBuffers skips _stage_row_slots H2D on unchanged steady-state decode
    and immediately invalidates on membership change, fresh slot, or reset."""
    max_bs, max_tokens, pad_slot = 8, 16, 15
    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_tokens,
        state_write_padding_pool_index=pad_slot,
        device="cuda",
    )
    states = RuntimeStates(
        req_pool_size=pad_slot,
        input_vocab_size=64,
        vocab_size=64,
        output_length=1,
        device="cuda",
    )

    class _DecodeOp:
        def __init__(self, slots, exec_slots, fresh, overrides=None):
            self.request_ids = [f"r{i}" for i in range(len(slots))]
            self.request_pool_indices = list(slots)
            self.execution_slots = list(exec_slots)
            self.execution_slot_fresh = list(fresh)
            self.input_lengths = [1] * len(slots)
            self.decode_input_ids = overrides
            self.extend_prefix_lens = []
            self.prefill_lengths = [1] * len(slots)

        def num_extends(self):
            return 0

    stage_calls = 0
    orig_stage = ib._stage_row_slots

    def spy_stage(*args, **kwargs):
        nonlocal stage_calls
        stage_calls += 1
        return orig_stage(*args, **kwargs)

    with patch.object(ib, "_stage_row_slots", side_effect=spy_stage):
        op1 = _DecodeOp([3, 7], [1, 2], [True, False])
        ib.fill_input_buffers(
            op1,
            states,
            2,
            padded_bs=4,
            defer_decode_input_gather=True,
            defer_decode_input_prep=True,
            skip_row_slots_upload=False,
        )
        assert stage_calls == 1
        assert ib.fresh_execution_slots().tolist() == [1]
        assert ib.steady_row_slots_match((3, 7), (1, 2))

        # Steady-state noop fast path: 0 uploads and clears fresh slots.
        assert ib.stage_steady_decode_noop(
            req_pool_indices_host=(3, 7), execution_slots_host=(1, 2)
        )
        assert stage_calls == 1
        assert ib.fresh_execution_slots().numel() == 0

        # fill_input_buffers with skip_row_slots_upload=True also skips _stage_row_slots.
        op2 = _DecodeOp([3, 7], [1, 2], [False, False])
        ib.fill_input_buffers(
            op2,
            states,
            2,
            padded_bs=4,
            defer_decode_input_gather=True,
            defer_decode_input_prep=True,
            skip_row_slots_upload=True,
        )
        assert stage_calls == 1

        # Fresh execution slot forces re-upload even with skip_row_slots_upload=True.
        op3 = _DecodeOp([3, 7], [1, 2], [False, True])
        ib.fill_input_buffers(
            op3,
            states,
            2,
            padded_bs=4,
            defer_decode_input_gather=True,
            defer_decode_input_prep=True,
            skip_row_slots_upload=True,
        )
        assert stage_calls == 2
        assert ib.fresh_execution_slots().tolist() == [2]

        # Batch membership change forces re-upload.
        op4 = _DecodeOp([3, 9], [1, 3], [False, False])
        assert not ib.steady_row_slots_match((3, 9), (1, 3))
        ib.fill_input_buffers(
            op4,
            states,
            2,
            padded_bs=4,
            defer_decode_input_gather=True,
            defer_decode_input_prep=True,
            skip_row_slots_upload=True,
        )
        assert stage_calls == 3

        # reset_row_slots invalidates steady cache.
        ib.reset_row_slots()
        assert not ib.steady_row_slots_match((3, 9), (1, 3))
        assert not ib.stage_steady_decode_noop(
            req_pool_indices_host=(3, 9), execution_slots_host=(1, 3)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fused_decode_input_prep_padded_mrope_parity_and_no_compile():
    """In-graph M-RoPE decode prep matches eager MultimodalRuntime for text-only
    (delta=0) and multimodal (non-zero positive/negative deltas) across dynamic
    actual_bs, zeroes padded/tail rows, elides steady-state H2D, and triggers
    zero Triton recompilations."""
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.multimodal_runtime import MultimodalRuntime

    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    if kernel_test_dir not in sys.path:
        sys.path.insert(0, kernel_test_dir)
    from utils import assert_no_triton_compile

    padded_bs = 8
    max_bs = 16
    num_slots = 32
    pad_slot = num_slots - 1
    width = 2
    max_tokens = max_bs * width

    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_tokens,
        state_write_padding_pool_index=pad_slot,
        device="cuda",
    )
    ref_ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_tokens,
        state_write_padding_pool_index=pad_slot,
        device="cuda",
    )
    states = RuntimeStates(
        req_pool_size=pad_slot,
        input_vocab_size=256,
        vocab_size=128,
        output_length=width,
        device="cuda",
    )
    mm_runtime = MultimodalRuntime(
        model_is_mrope=True,
        input_buffers=ib,
        device="cuda",
        draft_uses_mrope=False,
    )
    ref_mm_runtime = MultimodalRuntime(
        model_is_mrope=True,
        input_buffers=ref_ib,
        device="cuda",
        draft_uses_mrope=False,
    )
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")

    for s in range(1, pad_slot):
        states.valid_cache_lengths[s] = 100 + s * 3

    ib.warmup_kernels(states.valid_cache_lengths)

    def in_graph_prep():
        fused_decode_input_prep_padded(
            req_pool_indices=ib.req_pool_indices_buf,
            valid_cache_lengths=states.valid_cache_lengths,
            positions=ib.positions_buf,
            seq_lens=ib.seq_lens_buf,
            state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
            input_lengths=ib.input_lengths_buf,
            input_ids=ib.input_ids_buf,
            mrope_positions=ib.mrope_positions_buf,
            mrope_position_deltas=ib.mrope_position_deltas_buf,
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            padded_bs=padded_bs,
            clear_bs=ib.max_bs,
            clear_tokens=ib.max_num_tokens,
            clear_input_lengths=ib.max_num_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=0,
            state_write_padding_slot=pad_slot,
        )

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with assert_no_triton_compile(fused_decode_input_prep_padded_kernel):
        with torch.cuda.stream(cap_stream):
            actual_bs_dev.zero_()
            in_graph_prep()
        cap_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(graph, stream=cap_stream):
                in_graph_prep()
        cap_stream.synchronize()

    class _MMContext:
        def __init__(self, mm_inputs):
            self.mm_inputs = mm_inputs

        def has_inputs(self) -> bool:
            return any(x is not None for x in self.mm_inputs)

    class _DecodeOp:
        def __init__(self, slots, exec_slots):
            self.request_ids = [f"r{i}" for i in range(len(slots))]
            self.request_pool_indices = list(slots)
            self.execution_slots = list(exec_slots)
            self.execution_slot_fresh = [False] * len(slots)
            self.input_lengths = [width] * len(slots)
            self.decode_input_ids = None
            self.extend_prefix_lens = []
            self.prefill_lengths = [width] * len(slots)

        def num_extends(self) -> int:
            return 0

    def _mm_item(delta: int):
        return SimpleNamespace(
            mrope_position_delta_scalar=delta,
            mrope_position_delta=torch.tensor([delta], dtype=torch.int64),
            mrope_positions=None,
        )

    # Dirty mrope_positions_buf as if a long prefill ran earlier; in_graph_mrope
    # must still allow steady-state elision and scrub the entire tail in-graph.
    ib.mrope_positions_buf.fill_(777)
    ib.mark_mrope_dirty(max_tokens)

    # Seed steady row-slots key and verify stage_steady_decode_noop accepts
    # dirty mrope when in_graph_mrope=True, while rejecting when False.
    init_op = _DecodeOp([3, 7, 11], [1, 2, 3])
    ib.fill_input_buffers(
        init_op,
        states,
        3 * width,
        padded_bs=padded_bs,
        defer_decode_input_gather=True,
        defer_decode_input_prep=True,
        in_graph_mrope=True,
    )
    assert not ib.stage_steady_decode_noop(
        req_pool_indices_host=(3, 7, 11),
        execution_slots_host=(1, 2, 3),
        in_graph_mrope=False,
    )
    assert ib.stage_steady_decode_noop(
        req_pool_indices_host=(3, 7, 11),
        execution_slots_host=(1, 2, 3),
        in_graph_mrope=True,
    )

    # Sequence covering:
    # 0. text-only decode (delta=0, expect 0 H2D)
    # 1. multimodal decode with negative, zero, positive deltas
    # 2. steady-state multimodal decode with identical deltas (expect 0 H2D)
    # 3. multimodal decode with changed batch size & deltas
    # 4. transition back to text-only decode (clears deltas once)
    # 5. subsequent text-only decode at different bs (expect 0 H2D & 0 zero_)
    # 6. idle replay (actual_bs=0, all mrope rows zeroed)
    scenarios = [
        ("text_0", [3, 7, 11], None, True),
        ("mm_first", [3, 7, 11, 15], [-23, 0, 17, -5], False),
        ("mm_steady", [3, 7, 11, 15], [-23, 0, 17, -5], True),
        ("mm_changed", [5, 19], [41, -12], False),
        ("text_reset", [5, 19], None, False),
        ("text_steady_new_bs", [2, 4, 6, 8, 10], None, True),
        ("idle", [], None, True),
    ]

    with assert_no_triton_compile(fused_decode_input_prep_padded_kernel):
        for name, slots, deltas, expect_zero_staging in scenarios:
            actual_bs = len(slots)
            total_tokens = actual_bs * width
            mm_ctx = (
                _MMContext([_mm_item(d) for d in deltas])
                if deltas is not None
                else None
            )
            if actual_bs > 0:
                ib.req_pool_indices_buf[:actual_bs] = torch.tensor(
                    slots, dtype=torch.int64, device="cuda"
                )
            actual_bs_dev.fill_(actual_bs)

            if expect_zero_staging:
                with (
                    patch.object(
                        torch.Tensor,
                        "copy_",
                        side_effect=AssertionError(f"{name}: unexpected delta copy_"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "zero_",
                        side_effect=AssertionError(f"{name}: unexpected delta zero_"),
                    ),
                ):
                    view = mm_runtime.stage_decode_positions_in_graph(
                        batch_size=actual_bs,
                        multimodal_context=mm_ctx,
                        total_tokens=total_tokens,
                    )
            else:
                view = mm_runtime.stage_decode_positions_in_graph(
                    batch_size=actual_bs,
                    multimodal_context=mm_ctx,
                    total_tokens=total_tokens,
                )

            if total_tokens > 0:
                assert view is not None
                assert view.data_ptr() == ib.mrope_positions_buf.data_ptr()
                assert view.shape == (3, total_tokens)
            else:
                assert view is None

            graph.replay()
            torch.cuda.synchronize()

            # Eager reference via MultimodalRuntime.build_positions_override.
            ref_ib.mrope_positions_buf.zero_()
            if actual_bs > 0:
                ref_op = _DecodeOp(slots, list(range(actual_bs)))
                ref_ib.req_pool_indices_buf[:actual_bs] = torch.tensor(
                    slots, dtype=torch.int64, device="cuda"
                )
                fused_decode_input_prep_padded(
                    req_pool_indices=ref_ib.req_pool_indices_buf,
                    valid_cache_lengths=states.valid_cache_lengths,
                    positions=ref_ib.positions_buf,
                    seq_lens=ref_ib.seq_lens_buf,
                    state_write_req_pool_indices=ref_ib.state_write_req_pool_indices_buf,
                    input_lengths=ref_ib.input_lengths_buf,
                    input_ids=ref_ib.input_ids_buf,
                    mrope_positions=ref_ib.mrope_positions_buf,
                    actual_bs=actual_bs,
                    padded_bs=padded_bs,
                    clear_bs=ref_ib.max_bs,
                    clear_tokens=ref_ib.max_num_tokens,
                    clear_input_lengths=ref_ib.max_num_tokens,
                    clear_mrope_tokens=ref_ib.max_num_tokens,
                    input_ids_clear_start=total_tokens,
                    uniform_input_length=width,
                    req_pool_padding_slot=0,
                    state_write_padding_slot=pad_slot,
                )
                ref_mm_runtime.build_positions_override(
                    forward_op=ref_op,
                    multimodal_context=mm_ctx,
                    total_tokens=total_tokens,
                )

            torch.testing.assert_close(
                ib.mrope_positions_buf,
                ref_ib.mrope_positions_buf,
                atol=0,
                rtol=0,
                msg=f"M-RoPE mismatch on scenario {name}",
            )
            # Padded and tail tokens must be identically zero across all 3 rows.
            assert torch.all(ib.mrope_positions_buf[:, total_tokens:] == 0)

    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fused_decode_input_prep_padded_mrope_int64_offsets():
    """Verify 64-bit pointer arithmetic when row 2 of mrope_positions exceeds 2^31 elements."""
    if torch.cuda.mem_get_info()[0] < 18 * (1 << 30):
        pytest.skip("needs 18 GiB free addressable device memory")
    # 2 * stride = (1 << 31) + 32 > INT32_MAX in int64 elements.
    stride = (1 << 30) + 16
    storage = torch.empty(2 * stride + 8, dtype=torch.int64, device="cuda")
    mrope_positions = storage.as_strided((3, 8), (stride, 1))
    mrope_positions.fill_(-1)

    req_pool = torch.tensor([2, 5, 0, 0], dtype=torch.int64, device="cuda")
    valid_cache = torch.tensor(
        [0, 0, 40, 0, 0, 75, 0], dtype=torch.int32, device="cuda"
    )
    positions = torch.zeros((8,), dtype=torch.int64, device="cuda")
    seq_lens = torch.zeros((4,), dtype=torch.int32, device="cuda")
    state_write = torch.zeros((4,), dtype=torch.int64, device="cuda")
    input_lengths = torch.zeros((8,), dtype=torch.int32, device="cuda")
    input_ids = torch.zeros((8,), dtype=torch.int32, device="cuda")
    deltas = torch.tensor([-11, 23, 0, 0], dtype=torch.int64, device="cuda")
    actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")

    fused_decode_input_prep_padded(
        req_pool_indices=req_pool,
        valid_cache_lengths=valid_cache,
        positions=positions,
        seq_lens=seq_lens,
        state_write_req_pool_indices=state_write,
        input_lengths=input_lengths,
        input_ids=input_ids,
        mrope_positions=mrope_positions,
        mrope_position_deltas=deltas,
        actual_bs=0,
        actual_bs_dev=actual_bs_dev,
        padded_bs=4,
        clear_bs=4,
        clear_tokens=8,
        clear_input_lengths=8,
        clear_mrope_tokens=0,
        input_ids_clear_start=8,
        uniform_input_length=2,
        req_pool_padding_slot=0,
        state_write_padding_slot=6,
    )
    torch.cuda.synchronize()

    expected = [29, 30, 98, 99, 0, 0, 0, 0]
    for dim in range(3):
        assert mrope_positions[dim].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_model_executor_enforce_eager_init_and_decode_step():
    """ModelExecutor.__init__ with enforce_eager=True initializes streams/events
    (including _d2h_done_event) before _build_graph_owners() runs
    warmup_decode_path(), and completes an eager decode step cleanly."""
    from types import SimpleNamespace

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import CaptureHiddenMode
    from tokenspeed.runtime.execution.model_executor import (
        ModelExecutor,
        ModelExecutorConfig,
    )
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    specs = _two_group_specs()
    contract = _contract_for(specs)
    router, pool = _make_router(
        "cuda", max_bs=4, num_slots=16, spec_num_tokens=1, specs=specs
    )
    pool.arena.runtime_contract = contract
    pool.arena.cache_group_page_counts = contract.group_page_counts

    vocab_size = 64
    chosen_token = 19

    class _DummyLogitsProcessor:
        tp_rank = 0
        tp_size = 1
        tp_group = None
        dp_sampling_replicated_head = False
        config = SimpleNamespace(tie_word_embeddings=False)

        def fuse_argmax(self):
            return None

        def keep_sampled_logits_vocab_sharded(self, *_args, **_kwargs):
            return False

    class _DummyModel:
        def __init__(self):
            self.logits_processor = _DummyLogitsProcessor()
            self.lm_head = None

    class _DummyModelRunner:
        def __init__(self):
            self.model = _DummyModel()
            self.model_config = SimpleNamespace(
                hf_text_config=SimpleNamespace(),
                requires_request_token_history=False,
            )
            self.mapping = SimpleNamespace(
                attn=SimpleNamespace(kvp_rank=0, dp_size=1),
                requires_forward_coordination=False,
            )
            self.encoder_graph_wrappers = {}
            self.forward_positions: list[torch.Tensor] = []

        def forward(self, ctx, input_ids, positions, **_kwargs):
            self.forward_positions.append(positions.clone())
            logits = torch.full(
                (ctx.bs, vocab_size), -10.0, dtype=torch.float32, device="cuda"
            )
            logits[:, chosen_token] = 10.0
            return LogitsProcessorOutput(next_token_logits=logits)

    config = ModelExecutorConfig(
        max_req_pool_size=15,
        output_length=1,
        enforce_eager=True,
        acl_graph_memory_policy="default",
        enable_dp_local_cuda_graph=False,
        prefix_granularity=8,
        max_num_seqs=4,
        chunked_prefill_size=16,
        vocab_size=vocab_size,
        input_vocab_size=vocab_size,
        context_len=64,
        physical_context_len=64,
        device="cuda",
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=[1, 4],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=4,
        model_is_mrope=True,
        autotune_cache_key=None,
        prefill_only=False,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        input_logprob_chunk_tokens=16,
        full_vocab_top_k=0,
        enable_adaptive_verify=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        disable_prefill_graph=True,
        overlap_schedule_depth=1,
        grammar_backend="none",
        dp_sampling=False,
    )
    sampling_backend = TritonSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=4,
            max_draft_tokens_per_req=1,
            max_req_pool_size=15,
            vocab_size=vocab_size,
            device=torch.device("cuda"),
        )
    )
    runner = _DummyModelRunner()

    with (
        patch("tokenspeed.runtime.execution.model_executor.validate_scheduler_config"),
        patch("tokenspeed.runtime.execution.model_executor.bind_cache_groups"),
        patch(
            "tokenspeed.runtime.execution.model_executor.prepare_logits_communication"
        ),
        patch("tokenspeed.runtime.execution.forward_step.dist.barrier"),
    ):
        executor = ModelExecutor(
            config=config,
            model_runner=runner,
            attn_backend=router,
            token_to_kv_pool=pool,
            sampling_backend=sampling_backend,
        )

    assert executor.forward_step.disable is True
    assert executor._in_graph_decode_refresh_enabled is True
    assert executor._d2h_done_event is not None
    assert executor.mm_runtime is not None
    # warmup_decode_path() inside _build_graph_owners() ran one decode step cleanly.
    assert len(runner.forward_positions) == 1

    # Run a live eager decode step through forward_step with in_graph_decode_refresh=True.
    executor.runtime_states.valid_cache_lengths[3] = 25
    executor.runtime_states.future_input_map[3, 0] = 7
    executor.input_buffers.req_pool_indices_buf[0] = 3
    op = _SlotForwardOp(
        slots=[3],
        windows={
            FULL: (np.array([[10, 11]], dtype=np.int32), 2),
            SWA: (np.array([[20, 21]], dtype=np.int32), 2),
        },
        spans={
            FULL: np.array([[0, 2]], dtype=np.int32),
            SWA: np.array([[0, 2]], dtype=np.int32),
        },
    )
    slot_tables = router.prepare_incremental_decode_tables(op, [101])
    bt = CacheBatchMetadata.validated_slot_block_tables(
        group_ids=executor._published_group_ids,
        slot_tables=slot_tables,
        num_requests=1,
    )
    sampling_backend.prepare_step(
        admission_ids=[101],
        request_pool_indices=[3],
        sampling_params_list=[SamplingParams(temperature=0.0)],
        num_tokens_per_req=1,
    )
    ctx = ForwardContext(
        attn_backend=router,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=0,
        input_num_tokens=1,
        forward_mode=ForwardMode.DECODE,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        output_layout=ForwardOutputLayout(0, 0, 1, 1),
    )
    sampling_info = executor._build_sampling_info(1, 0)
    empty_i32 = torch.empty(0, dtype=torch.int32, device="cuda")
    empty_cpu = torch.empty(0, dtype=torch.int32)
    out_tokens, out_lengths, _, _, _ = executor.forward_step(
        bs=1,
        ctx=ctx,
        sampling_info=sampling_info,
        extend_with_prefix=False,
        extend_prefix_lens=empty_i32,
        extend_prefix_lens_cpu=empty_cpu,
        extend_seq_lens=empty_i32,
        extend_seq_lens_cpu=empty_cpu,
        extend_replay_lens_cpu=empty_cpu,
        extend_prompt_lens_cpu=empty_cpu,
        block_tables=bt,
        block_tables_cpu={},
        settle=lambda: None,
        in_graph_decode_refresh=True,
    )
    torch.cuda.synchronize()
    assert out_tokens.tolist() == [chosen_token]
    assert out_lengths.tolist() == [1]
    assert runner.forward_positions[-1].tolist() == [[25], [25], [25]]


@torch.inference_mode()
def _check_decode_step_ctrl_and_in_graph_refresh_release() -> None:
    """Verify _decode_step_ctrl + router slot tables + captured in-graph refresh
    achieve 0 ordinary-pool occupancy across 3 VMM pause/resume cycles."""
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    specs = _two_group_specs()
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    padded_bs, max_bs, num_slots, width = 4, 8, 16, 1
    pad_slot = num_slots - 1

    with saver.named_region("runtime_states"):
        decode_step_ctrl = torch.zeros(2, dtype=torch.int32, device="cuda")
        states = RuntimeStates(
            req_pool_size=pad_slot,
            input_vocab_size=64,
            vocab_size=64,
            output_length=width,
            device="cuda",
        )
    with saver.named_region("executor_inputs"):
        ib = InputBuffers(
            max_bs=max_bs,
            max_num_tokens=max_bs * width,
            state_write_padding_pool_index=pad_slot,
            device="cuda",
        )
    with saver.named_region("attention_state"):
        router, _ = _make_router(
            "cuda",
            max_bs=max_bs,
            num_slots=num_slots,
            spec_num_tokens=width,
            specs=specs,
        )

    ib.warmup_kernels(states.valid_cache_lengths)
    router.warmup_decode_kernels()
    states.valid_cache_lengths[3] = 12
    states.valid_cache_lengths[11] = 8
    states.future_input_map[3, 0] = 42
    states.future_input_map[11, 0] = 17

    op = _SlotForwardOp(
        slots=[3, 11],
        windows={
            FULL: (np.array([[10, 11], [20, -1]], dtype=np.int32), 2),
            SWA: (np.array([[30, 31], [40, -1]], dtype=np.int32), 2),
        },
        spans={
            FULL: np.array([[0, 2], [0, 1]], dtype=np.int32),
            SWA: np.array([[0, 2], [0, 1]], dtype=np.int32),
        },
    )
    router.prepare_incremental_decode_tables(op, [101, 102])

    def prologue():
        fused_decode_input_prep_padded(
            req_pool_indices=ib.req_pool_indices_buf,
            valid_cache_lengths=states.valid_cache_lengths,
            positions=ib.positions_buf,
            seq_lens=ib.seq_lens_buf,
            state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
            input_lengths=ib.input_lengths_buf,
            input_ids=ib.input_ids_buf,
            mrope_positions=ib.mrope_positions_buf,
            actual_bs=0,
            actual_bs_dev=decode_step_ctrl[:1],
            padded_bs=padded_bs,
            clear_bs=ib.max_bs,
            clear_tokens=ib.max_num_tokens,
            clear_input_lengths=ib.max_num_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=0,
            state_write_padding_slot=pad_slot,
        )
        router.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=decode_step_ctrl[:1],
            req_pool_indices=ib.req_pool_indices_buf[:padded_bs],
            seq_lens=ib.seq_lens_buf[:padded_bs],
            stopped=states.stopped,
        )
        gather_decode_input_ids(
            states.future_input_map,
            ib.state_write_req_pool_indices_buf[:padded_bs],
            ib.input_ids_buf[: padded_bs * width],
            input_vocab_size=states.input_vocab_size,
            vocab_size=states.vocab_size,
            padding_index=pad_slot,
        )

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        decode_step_ctrl.zero_()
        prologue()
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        with saver.cuda_graph(graph, pool=None, stream=cap_stream, tag="cuda_graph"):
            prologue()
    cap_stream.synchronize()

    ctrl_ptr = decode_step_ctrl.data_ptr()
    slot_ptr = router._slot_block_tables.data_ptr()
    decode_step_ctrl.copy_(
        torch.tensor([2, padded_bs], dtype=torch.int32, pin_memory=True),
        non_blocking=True,
    )
    ib.req_pool_indices_buf[:2].copy_(
        torch.tensor([3, 11], dtype=torch.int64, pin_memory=True), non_blocking=True
    )
    graph.replay()
    torch.cuda.synchronize()
    assert ib.input_ids_buf[:padded_bs].tolist() == [42, 17, 1, 1]
    assert router.leaves[FULL].page_table_buf[0, :4].tolist() == [40, 41, 44, 45]

    for cycle in range(3):
        torch.cuda.synchronize()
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
        assert ordinary == 0, f"cycle {cycle}: leaked {ordinary} bytes in (0, 0)"
        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")
        assert decode_step_ctrl.data_ptr() == ctrl_ptr
        assert router._slot_block_tables.data_ptr() == slot_ptr
        # Verify restored ctrl [2, 4] and slot tables work immediately, then toggle actual_bs.
        graph.replay()
        torch.cuda.synchronize()
        assert ib.input_ids_buf[:padded_bs].tolist() == [42, 17, 1, 1]
        assert router.leaves[FULL].page_table_buf[0, :4].tolist() == [40, 41, 44, 45]

        # Test dynamic shrink to actual_bs=1 after resume, then restore to 2.
        decode_step_ctrl.copy_(
            torch.tensor([1, padded_bs], dtype=torch.int32, pin_memory=True),
            non_blocking=True,
        )
        graph.replay()
        torch.cuda.synchronize()
        assert ib.input_ids_buf[:padded_bs].tolist() == [42, 1, 1, 1]
        assert router.leaves[FULL].page_table_buf[1, :4].tolist() == [0, 0, 0, 0]

        decode_step_ctrl.copy_(
            torch.tensor([2, padded_bs], dtype=torch.int32, pin_memory=True),
            non_blocking=True,
        )
        ib.req_pool_indices_buf[:2].copy_(
            torch.tensor([3, 11], dtype=torch.int64, pin_memory=True),
            non_blocking=True,
        )
        graph.replay()
        torch.cuda.synchronize()
        assert ib.input_ids_buf[:padded_bs].tolist() == [42, 17, 1, 1]

    graph.reset()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_decode_step_ctrl_and_in_graph_refresh_memory_saver_zero_occupancy() -> None:
    """Subprocess 3-cycle VMM release/resume check for _decode_step_ctrl and
    in-graph decode refresh."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    repo_root = Path(__file__).resolve().parents[2]
    with memory_saver.configure_subprocess():
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo_root / "python"),
                str(repo_root / "tokenspeed-kernel" / "python"),
                str(repo_root),
            ]
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_in_graph_decode_refresh import "
                "_check_decode_step_ctrl_and_in_graph_refresh_release; "
                "_check_decode_step_ctrl_and_in_graph_refresh_release()",
            ],
            cwd=repo_root,
            env=env,
            check=True,
            timeout=300,
        )
