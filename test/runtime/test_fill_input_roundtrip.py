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

"""Real scheduler token views reach input buffers without mutating the plan.

CPU checks substitute only GPU metadata kernels and pinned allocation; CUDA
checks exercise the real fill path, including its asynchronous token uploads.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import sys

import pytest
import torch
from tokenspeed_engine.scheduler import (
    AttnKind,
    CacheGroupConfig,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)
from tokenspeed_kernel.ops.metadata.admission import (
    _bind_stop_rows,
    _prefill_input_rows,
    _reset_request_rows,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution import input_buffer
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import StopCriteria
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

VOCAB_SIZE = 128
MAX_BS, MAX_TOKENS, PAD_POOL = 8, 64, 5

pytestmark = pytest.mark.filterwarnings(
    "error:The given NumPy array is not writable:UserWarning"
)


@pytest.fixture(params=["cpu", "cuda"])
def buffers(request, monkeypatch):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "cpu":
        # The kernels the fill path launches are GPU-only; the CPU runs here
        # check the host token copies around them, so they stand in with
        # the same tensor contract.
        def bulk(self, *specs):
            return [torch.empty(n, dtype=dtype) for n, dtype in specs]

        def positions(extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum, out):
            values = [
                torch.arange(int(p), int(p + n))
                for p, n in zip(extend_prefix_lens, extend_seq_lens)
            ]
            out.copy_(torch.cat(values) if values else torch.empty(0))
            return out, None

        def decode_positions(
            positions_ptr,
            seq_lens_out_ptr,
            req_pool_indices,
            valid_cache_lengths,
            uniform_input_length,
        ):
            starts = valid_cache_lengths[req_pool_indices]
            positions_ptr.copy_(
                (starts[:, None] + torch.arange(uniform_input_length)).flatten()
            )
            seq_lens_out_ptr.copy_(starts + uniform_input_length)

        monkeypatch.setattr(InputBuffers, "_bulk_pinned", bulk)
        monkeypatch.setattr(input_buffer, "compute_position_triton", positions)
        monkeypatch.setattr(input_buffer, "fused_decode_input_prep", decode_positions)
    ib = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_TOKENS,
        state_write_padding_pool_index=PAD_POOL,
        device=device,
        reads_state_checkpoints=False,
    )
    runtime = RuntimeStates(
        req_pool_size=8,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=VOCAB_SIZE,
        output_length=1,
        device=device,
    )
    return ib, runtime


def _scheduler(*, token_budget: int, mixed: bool) -> Scheduler:
    config = SchedulerConfig()
    config.max_batch_size = PAD_POOL - 1
    config.max_resident_requests = PAD_POOL - 1
    config.max_scheduled_tokens = token_budget
    config.prefix_granularity = 4
    config.num_device_pages = 128
    config.num_snapshot_pages = 1
    config.enable_mixed_prefill_decode = mixed
    config.cache_groups = [
        CacheGroupConfig(
            group_id="full_attention",
            block_granularity=4,
            total_pages=128,
            attn_kind=AttnKind.Full,
        )
    ]
    return Scheduler(config)


def _submit(scheduler: Scheduler, rid: str, tokens: list[int]) -> None:
    spec = RequestSpec()
    spec.request_id = rid
    spec.tokens = tokens
    scheduler.submit_requests([spec])


def _fill(ib, runtime, op):
    n = op.num_extends()
    runtime.reset_states(
        torch.tensor(op.request_pool_indices[:n], dtype=torch.int64, device=ib.device),
        torch.tensor(op.extend_prefix_lens, dtype=torch.int32, device=ib.device),
    )
    total = sum(op.input_lengths)
    ib.fill_input_buffers(op, runtime, total)
    return total


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
@pytest.mark.parametrize("mixed", [False, True])
def test_packed_staging_lands_what_the_per_field_staging_does(monkeypatch, mixed):
    """One packed upload and one launch stage every buffer the per-field
    staging does, padding tails included, across chunks and mixed rounds."""
    pairs = []
    for packed in (False, True):
        ib = InputBuffers(
            max_bs=MAX_BS,
            max_num_tokens=MAX_TOKENS,
            state_write_padding_pool_index=PAD_POOL,
            device="cuda",
            reads_state_checkpoints=False,
        )
        runtime = RuntimeStates(
            req_pool_size=8,
            input_vocab_size=VOCAB_SIZE,
            vocab_size=VOCAB_SIZE,
            output_length=1,
            device="cuda",
        )
        pairs.append((ib, runtime, packed))
    scheduler = _scheduler(token_budget=8, mixed=mixed)
    _submit(scheduler, "a", list(range(40, 52)))
    ops = [scheduler.next_execution_plan().forward[0] for _ in range(2)]
    _submit(scheduler, "b", list(range(60, 76)))
    ops += [scheduler.next_execution_plan().forward[0] for _ in range(3)]
    assert any(0 < op.num_extends() < len(op.request_ids) for op in ops) == mixed
    for op in ops:
        staged = []
        for ib, runtime, packed in pairs:
            monkeypatch.setattr(
                input_buffer, "stages_packed_prefill_inputs", lambda _, p=packed: p
            )
            _fill(ib, runtime, op)
            n = op.num_extends()
            staged.append(
                [
                    tensor.cpu()
                    for tensor in (
                        ib.input_ids_buf,
                        ib.shifted_prefill_ids_buf[: sum(op.input_lengths[:n])],
                        ib.positions_buf,
                        ib.mrope_positions_buf,
                        ib.seq_lens_buf,
                        ib.input_lengths_buf,
                        ib.req_pool_indices_buf,
                        ib.state_write_req_pool_indices_buf,
                        ib.execution_slots_buf,
                        ib.fresh_execution_slots(),
                        ib.extend_prefix_lens_buf[:n],
                        ib.extend_seq_lens_buf[:n],
                        ib.extend_prompt_lens_buf[:n],
                    )
                ]
            )
        for reference, packed in zip(*staged, strict=True):
            torch.testing.assert_close(packed, reference, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
def test_startup_warmup_covers_every_served_admission_shape():
    """After the startup warmup, served extends of other shapes, slot resets,
    stop bindings of several slots and a full-slot reset compile nothing."""
    helper_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "..",
        "tokenspeed-kernel",
        "test",
        "utils.py",
    )
    spec = importlib.util.spec_from_file_location("admission_test_utils", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    ib = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_TOKENS,
        state_write_padding_pool_index=PAD_POOL,
        device="cuda",
        reads_state_checkpoints=False,
    )
    runtime = RuntimeStates(
        req_pool_size=8,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=VOCAB_SIZE,
        output_length=1,
        device="cuda",
    )
    scheduler = _scheduler(token_budget=8, mixed=True)
    _submit(scheduler, "a", list(range(40, 51)))
    ops = [scheduler.next_execution_plan().forward[0]]
    _submit(scheduler, "b", list(range(60, 66)))
    _submit(scheduler, "c", list(range(70, 73)))
    ops.append(scheduler.next_execution_plan().forward[0])
    assert [len(op.request_ids) for op in ops] != [len(ops[0].request_ids)] * 2

    def warm():
        runtime.warmup_admission_kernels(PAD_POOL)
        ib.warmup_packed_prefill(runtime)

    admission_ids = itertools.count()

    def serve(op):
        slots = op.request_pool_indices
        criteria = [StopCriteria(stop_token_ids=(7,), token_limit=99)] * len(slots)
        # Fresh admissions, so the stop binding below rebinds every slot.
        ids = [next(admission_ids) for _ in slots]
        admission = runtime.prefill_admission(list(range(len(slots))), slots, criteria)
        ib.stage_input_buffers(
            op,
            runtime,
            sum(op.input_lengths),
            last_token_rows=torch.empty(len(slots), dtype=torch.int32, device="cuda"),
            admission=admission,
        )
        n = op.num_extends()
        rows, lengths = torch.tensor(
            [slots[:n], op.prefill_lengths[:n]], dtype=torch.int64, device="cuda"
        ).unbind()
        runtime.reset_states(rows, lengths)
        runtime.bind_stop_criteria(ids, slots, criteria)
        # A weights release or reload resets every slot before its graphs.
        runtime.reset_all_slots()

    helper.assert_warmup_covers(
        (_prefill_input_rows, _reset_request_rows, _bind_stop_rows), warm, serve, ops
    )


def test_mid_chunk_predicate_tracks_prefill_completion(buffers):
    ib, runtime = buffers
    scheduler = _scheduler(token_budget=4, mixed=False)
    _submit(scheduler, "a", list(range(12)))
    for expected in (True, True, False):
        op = scheduler.next_execution_plan().forward[0]
        _fill(ib, runtime, op)
        assert ib.all_extends_mid_chunk is expected

    op = scheduler.next_execution_plan().forward[0]
    assert op.num_extends() == 0
    _fill(ib, runtime, op)
    assert ib.all_extends_mid_chunk is False


def test_mid_chunk_predicate_excludes_mixed_batches(buffers):
    ib, runtime = buffers
    scheduler = _scheduler(token_budget=8, mixed=True)
    _submit(scheduler, "a", [10, 11, 12, 13])
    _fill(ib, runtime, scheduler.next_execution_plan().forward[0])
    _submit(scheduler, "b", list(range(32, 48)))
    op = scheduler.next_execution_plan().forward[0]
    assert op.num_extends() == 1
    assert len(op.request_ids) == 2
    _fill(ib, runtime, op)
    assert ib.all_extends_mid_chunk is False
    assert list(op.execution_slot_fresh) == [True, False]
    assert ib.fresh_execution_slots().tolist() == [op.execution_slots[0]]


def test_mean_context_len_reads_the_cached_lengths(buffers):
    """The host's mean cached length of a batch (EAGLE-Harness online
    verify caps read it): an extend row's tokens through its chunk, and the decode rows'
    device lengths of the batch staged two forwards before (any staging
    counts), copied and read without a host sync (a decode staging runs
    under sync-debug ``error``, as CI serves); 0 when no drafter reads it."""
    ib, runtime = buffers
    if ib.device == "cpu":
        pytest.skip("decode rows' lengths come over a device copy")
    scheduler = _scheduler(token_budget=32, mixed=False)
    _submit(scheduler, "a", list(range(10)))
    _submit(scheduler, "b", list(range(100, 108)))
    prefill = scheduler.next_execution_plan().forward[0]
    assert prefill.num_extends() == 2
    decode = scheduler.next_execution_plan().forward[0]
    assert decode.num_extends() == 0
    slots = torch.tensor(decode.request_pool_indices, device="cuda")

    def stage(op, cached=None):
        if cached is None:
            _fill(ib, runtime, op)
            return ib.mean_context_len
        runtime.valid_cache_lengths[slots] = torch.tensor(
            cached, dtype=runtime.valid_cache_lengths.dtype, device="cuda"
        )
        # A verify of two rows per request: the copy and the event wait on
        # the copy of two stagings before pass; a host sync raises.
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            ib.fill_input_buffers(op, runtime, 2 * len(op.request_ids))
            return ib.mean_context_len
        finally:
            torch.cuda.set_sync_debug_mode(previous)

    # No drafter reads it: no estimate, and no copy for a later read.
    assert [stage(prefill), stage(decode, (30, 50))] == [0, 0]
    assert list(ib._context_copies) == [None, None]
    ib.reads_mean_context_len = True
    means = [
        stage(decode, (40, 60)),
        stage(decode, (41, 61)),
        stage(prefill),
        stage(decode, (42, 62)),
        stage(decode, (43, 63)),
        stage(decode, (44, 64)),
    ]
    # None staged two forwards before the first two decodes; the prefill's
    # rows count their tokens; a decode reads the cached lengths of the
    # decode two stagings before (seq lens less its 2 rows per request), or
    # the last it read after a prefill's staging.
    assert means == [0, 0, (10 + 8) // 2, (41 + 61) // 2, (41 + 61) // 2, 52]
    # A full batch replacement (rows at 32k tokens, then a new batch's prefill
    # and short decodes): the new batch's first two decodes still read the
    # old batch's mean, as a lagged performance hint, never a bound.
    replaced = [
        stage(decode, (32000, 32000)),
        stage(decode, (32001, 32001)),
        stage(prefill),
        stage(decode, (12, 10)),
        stage(decode, (13, 11)),
        stage(decode, (14, 12)),
    ]
    assert replaced == [53, 54, (10 + 8) // 2, 32001, 32001, (12 + 10) // 2]


def test_tokens_and_extend_facts_land_intact(buffers):
    ib, runtime = buffers
    scheduler = _scheduler(token_budget=32, mixed=False)
    tokens = {"a": [300, 301, 302, 303], "b": [128000, 128001, 128002]}
    for rid, ids in tokens.items():
        _submit(scheduler, rid, ids)
    op = scheduler.next_execution_plan().forward[0]
    assert set(op.request_ids) == set(tokens)
    expected_ids = [token for rid in op.request_ids for token in tokens[rid]]
    expected_shifted = [
        token for rid in op.request_ids for token in tokens[rid][1:] + [-1]
    ]
    total = _fill(ib, runtime, op)

    assert ib.input_ids_buf[:total].tolist() == expected_ids
    assert ib.shifted_prefill_ids_buf[:total].tolist() == expected_shifted
    assert op.input_ids.tolist() == expected_ids
    assert op.shifted_input_ids.tolist() == expected_shifted
    assert not op.input_ids.flags.writeable
    assert not op.shifted_input_ids.flags.writeable
    n = op.num_extends()
    lengths = [len(tokens[rid]) for rid in op.request_ids]
    assert ib.input_lengths_buf[:n].tolist() == lengths
    assert ib.req_pool_indices_buf[:n].tolist() == op.request_pool_indices
    assert ib.extend_prefix_lens_cpu[:n].tolist() == [0] * n
    assert ib.extend_seq_lens_cpu[:n].tolist() == lengths
    assert ib.extend_prompt_lens_cpu[:n].tolist() == lengths
    assert ib.input_ids_buf[total:].tolist() == [1] * (ib.max_num_tokens - total)


def test_draft_ids_take_media_substitutes_and_target_ids_keep_hashes(buffers):
    ib, runtime = buffers
    image = MultimodalDataItem(modality=Modality.IMAGE, hash=7)
    audio = MultimodalDataItem(modality=Modality.AUDIO, hash=8)
    image.set_pad_value()
    audio.set_pad_value()
    ib.set_mm_pad_substitute_ids(
        {Modality.IMAGE: 9, Modality.AUDIO: 10}, vocab_size=VOCAB_SIZE
    )
    scheduler = _scheduler(token_budget=32, mixed=False)
    tokens = [30, image.pad_value, image.pad_value, audio.pad_value, 31]
    _submit(scheduler, "a", tokens)
    op = scheduler.next_execution_plan().forward[0]
    total = _fill(ib, runtime, op)

    assert ib.input_ids_buf[:total].tolist() == tokens
    assert ib.shifted_prefill_ids_buf[:total].tolist() == [9, 9, 10, 31, -1]
    assert op.shifted_input_ids.tolist() == tokens[1:] + [-1]


def test_a_text_prompt_skips_the_media_substitution(buffers, monkeypatch):
    """Only a prompt with media positions pays for the draft substitution."""
    ib, runtime = buffers
    ib.set_mm_pad_substitute_ids({Modality.IMAGE: 9}, vocab_size=VOCAB_SIZE)

    def substitute(*args):
        raise AssertionError("a text prompt has no media positions")

    monkeypatch.setattr(input_buffer, "substitute_mm_pad_", substitute)
    scheduler = _scheduler(token_budget=32, mixed=False)
    _submit(scheduler, "a", [30, 31, 32])
    total = _fill(ib, runtime, scheduler.next_execution_plan().forward[0])
    assert ib.shifted_prefill_ids_buf[:total].tolist() == [31, 32, -1]


def test_shorter_chunk_clears_previous_token_tail(buffers):
    ib, runtime = buffers
    scheduler = _scheduler(token_budget=8, mixed=False)
    tokens = list(range(300, 312))
    _submit(scheduler, "a", tokens)
    first = scheduler.next_execution_plan().forward[0]
    assert _fill(ib, runtime, first) == 8
    assert ib.input_ids_buf[:8].tolist() == tokens[:8]

    last = scheduler.next_execution_plan().forward[0]
    total = _fill(ib, runtime, last)
    assert total == 4
    assert ib.input_ids_buf[:total].tolist() == tokens[8:]
    assert ib.shifted_prefill_ids_buf[:total].tolist() == tokens[9:] + [-1]
    assert ib.extend_prefix_lens_cpu[0].item() == 8
    assert ib.extend_prompt_lens_cpu[0].item() == len(tokens)
    assert ib.input_ids_buf[total:].tolist() == [1] * (ib.max_num_tokens - total)


def test_state_writes_take_the_batch_rows_then_the_sink_row(buffers):
    """A graph replays padded rows too; their state writes land on the sink
    row, whatever a previous, larger batch left in the buffer."""
    ib, runtime = buffers
    pad = ib.execution_slot_padding
    assert pad == MAX_BS + 1
    assert ib.execution_slots_buf.tolist() == [pad] * MAX_BS
    assert ib.fresh_execution_slots().numel() == 0

    scheduler = _scheduler(token_budget=32, mixed=False)
    for rid in ("a", "b"):
        _submit(scheduler, rid, [300, 301, 302, 303])
    _fill(ib, runtime, scheduler.next_execution_plan().forward[0])
    op = scheduler.next_execution_plan().forward[0]
    assert op.num_extends() == 0 and len(op.request_ids) == 2
    ib.state_write_req_pool_indices_buf.fill_(-1)
    _fill(ib, runtime, op)

    rows = ib.state_write_req_pool_indices_buf.tolist()
    assert rows[:2] == list(op.request_pool_indices)
    assert rows[2:] == [PAD_POOL] * (MAX_BS - 2)
    assert ib.execution_slots_buf.tolist() == list(op.execution_slots) + [pad] * (
        MAX_BS - 2
    )
    assert ib.req_pool_indices_buf.tolist() == list(op.request_pool_indices) + [0] * (
        MAX_BS - 2
    )
    assert ib.fresh_execution_slots().numel() == 0

    ib.fill_dummy_decode_buffers(batch_size=1, total_tokens=1)
    assert ib.execution_slots_buf.tolist() == [pad] * MAX_BS
    assert ib.req_pool_indices_buf.tolist() == [0] * MAX_BS
    assert ib.fresh_execution_slots().numel() == 0
