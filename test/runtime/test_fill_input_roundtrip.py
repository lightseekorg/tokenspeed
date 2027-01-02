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

import gc
import importlib.util
import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_engine.scheduler import (
    AttnKind,
    CacheGroupConfig,
    ExecutionEvent,
    ForwardEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)
from tokenspeed_kernel.ops.metadata import Reg
from tokenspeed_kernel.ops.metadata.admission import (
    _bind_stop_rows,
    _prefill_input_rows,
    _reset_request_rows,
)
from tokenspeed_kernel.ops.metadata.ngram import (
    NGramHashParams,
    engram_hash_reciprocals,
)
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.execution import input_buffer
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import NGramInputs, StopCriteria
from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)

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


def _commit(scheduler: Scheduler, results: dict[str, list[int]]) -> None:
    """Commit one forward's kept tokens per request; an empty list finishes it."""
    event = ExecutionEvent()
    for rid, tokens in results.items():
        if tokens:
            result = ForwardEvent.ExtendResult()
            result.request_id = rid
            result.tokens = tokens
        else:
            result = ForwardEvent.Finish()
            result.request_id = rid
        event.add_event(result)
    scheduler.advance(event)


def test_mean_context_len_reads_the_plans_lengths(buffers):
    """The host's mean context length of a batch (EAGLE-Harness online
    verify caps read it), from the plan alone: an extend row's tokens
    through its chunk, and a decode row's committed tokens, which leave out
    the forward in flight. A replaced batch reads its own rows on its first
    decode; 0 when no drafter reads it."""
    ib, runtime = buffers
    scheduler = _scheduler(token_budget=32, mixed=False)

    def stage():
        op = scheduler.next_execution_plan().forward[0]
        _fill(ib, runtime, op)
        return op, ib.mean_context_len

    _submit(scheduler, "a", list(range(10)))
    _submit(scheduler, "b", list(range(100, 108)))
    _, mean = stage()
    assert mean == 0
    ib.reads_mean_context_len = True
    # Planned before the prefill's tokens land: the prompts alone.
    first, mean = stage()
    assert (list(first.decode_context_lens), mean) == ([10, 8], 9)
    _commit(scheduler, {"a": [1], "b": [2]})
    second, mean = stage()
    assert (list(second.decode_context_lens), mean) == ([11, 9], 10)
    # A verify that keeps two tokens per request.
    _commit(scheduler, {"a": [3, 4], "b": [5, 6]})
    _, mean = stage()
    assert mean == (13 + 11) // 2
    # A full batch replacement: the new batch's first decode reads its own
    # short rows, not the old batch's.
    _commit(scheduler, {"a": [], "b": []})
    _submit(scheduler, "c", list(range(20, 23)))
    _submit(scheduler, "d", list(range(30, 35)))
    prefill, mean = stage()
    assert (prefill.num_extends(), mean) == (2, (3 + 5) // 2)
    decode, mean = stage()
    assert (list(decode.decode_context_lens), mean) == ([3, 5], 4)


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
    ib.input_lengths_buf.fill_(-1)
    _fill(ib, runtime, op)

    rows = ib.state_write_req_pool_indices_buf.tolist()
    assert rows[:2] == list(op.request_pool_indices)
    assert rows[2:] == [PAD_POOL] * (MAX_BS - 2)
    assert ib.input_lengths_buf.tolist() == list(op.input_lengths) + [0] * (
        MAX_TOKENS - 2
    )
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


@pytest.mark.parametrize("max_bs", [1, 2, 3, 8])
def test_batch_rows_start_on_16_bytes_and_keep_apart(monkeypatch, max_bs):
    """The startup warmup compiles the kernels for 16-byte aligned pointers."""
    monkeypatch.setattr(
        InputBuffers,
        "_bulk_pinned",
        lambda self, *specs: [torch.full((n,), -9, dtype=dtype) for n, dtype in specs],
    )
    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=MAX_TOKENS,
        state_write_padding_pool_index=PAD_POOL,
        device="cpu",
        reads_state_checkpoints=False,
    )
    for name in (
        "req_pool_indices_buf",
        "state_write_req_pool_indices_buf",
        "_pad_tape_regs",
        "input_lengths_buf",
    ):
        assert getattr(ib, name).data_ptr() % 16 == 0, name

    rows = list(range(1, max_bs + 1))
    slots = [10 + row for row in rows]
    lengths = [20 + row for row in rows]
    ib._stage_batch_rows(slots, slots, rows, lengths, sum(lengths))
    assert ib.fresh_execution_slots().tolist() == slots
    assert ib.execution_slots_buf.tolist() == slots
    assert ib.req_pool_indices_buf.tolist() == rows
    assert ib.state_write_req_pool_indices_buf.tolist() == rows
    assert ib._pad_tape_regs[Reg.BS] == max_bs
    assert ib._pad_tape_regs[Reg.TOKENS] == sum(lengths)
    assert ib.input_lengths_buf[:max_bs].tolist() == lengths


def _test_ngram_params(device: str) -> NGramHashParams:
    primes = torch.tensor([101, 103, 107, 109, 113, 127], device=device).reshape(
        1, 3, 2
    )
    return NGramHashParams(
        torch.arange(VOCAB_SIZE, device=device).flip(0),
        primes,
        engram_hash_reciprocals(primes),
        primes.flatten(1).cumsum(-1) - primes.flatten(1),
        torch.tensor([[13, 17, 23, 29]], device=device),
        2,
    )


def test_decode_slab_with_engram_and_dirty_tail_scrub(buffers):
    """Decode slab uploads Engram seeds and scrubs tails on batch shrink."""
    ib, runtime = buffers
    runtime.init_ngram_state(3)
    ib.init_ngram_buffers(3, _test_ngram_params(ib.device), VOCAB_SIZE)
    ib.warmup_kernels(
        runtime.valid_cache_lengths, future_input_map=runtime.future_input_map
    )

    scheduler = _scheduler(token_budget=32, mixed=False)
    for rid in ("a", "b", "c"):
        _submit(scheduler, rid, [10, 11, 12, 13])
    ext_op = scheduler.next_execution_plan().forward[0]
    _fill(ib, runtime, ext_op)

    dec_op = scheduler.next_execution_plan().forward[0]
    assert dec_op.num_extends() == 0 and len(dec_op.request_ids) == 3
    for i, slot in enumerate(dec_op.request_pool_indices):
        runtime.future_input_map[slot, 0] = VOCAB_SIZE + i if i == 2 else 20 + i
        runtime.valid_cache_lengths[slot] = 4

    ngram_inputs = NGramInputs(
        tokens=[[13, 12, 11, 10]] * 3,
        positions=[4, 4, 4],
    )
    decode_ids = ib.fill_input_buffers(dec_op, runtime, 3, ngram_inputs=ngram_inputs)
    ib.load_round_inputs(dec_op, runtime, 3, decode_ids, ngram_inputs=ngram_inputs)
    assert ib.input_ids_buf[:3].tolist() == [20, 21, VOCAB_SIZE - 1]
    assert ib.ngram_token_mask_buf[:3].tolist() == [True, True, False]
    assert ib.state_write_req_pool_indices_buf[3:].tolist() == [PAD_POOL] * (MAX_BS - 3)
    assert ib.input_lengths_buf[:MAX_BS].tolist() == [1, 1, 1] + [0] * (MAX_BS - 3)

    # Simulate a shrink after dummy decode dirties a wider prefix: tail must be
    # scrubbed back to safe padding defaults.
    ib.fill_dummy_decode_buffers(batch_size=5, total_tokens=5)
    ib.fill_input_buffers(dec_op, runtime, 3, ngram_inputs=ngram_inputs)
    assert ib.input_ids_buf[3:].tolist() == [1] * (MAX_TOKENS - 3)
    assert ib.positions_buf[3:].tolist() == [0] * (MAX_TOKENS - 3)
    assert ib.seq_lens_buf[3:].tolist() == [1] * (MAX_BS - 3)

    # Direct buffer writes (e.g. capture/warmup) flagged via mark_tails_dirty()
    # must also be scrubbed on the next pure-decode step.
    ib.positions_buf[:6].copy_(torch.arange(6, dtype=torch.int64, device=ib.device))
    ib.seq_lens_buf[:5].fill_(99)
    ib.mark_tails_dirty(num_tokens=6, bs=5)
    ib.fill_input_buffers(dec_op, runtime, 3, ngram_inputs=ngram_inputs)
    assert ib.positions_buf[3:].tolist() == [0] * (MAX_TOKENS - 3)
    assert ib.seq_lens_buf[3:].tolist() == [1] * (MAX_BS - 3)

    # Steady-size padded tree replays mutate padding-row positions on every
    # step; marking the padded token range dirty ensures each step scrubs them.
    for _ in range(3):
        ib.positions_buf[3:6].add_(2)
        ib.mark_tails_dirty(num_tokens=6)
        ib.fill_input_buffers(dec_op, runtime, 3, ngram_inputs=ngram_inputs)
        assert ib.positions_buf[3:].tolist() == [0] * (MAX_TOKENS - 3)


def test_stage_slab_subbuffers_are_16_byte_aligned_for_odd_max_bs():
    """Sub-buffers in batch-row block keep 16-byte alignment for odd max_bs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ib = InputBuffers(
        max_bs=7,
        max_num_tokens=35,
        state_write_padding_pool_index=9,
        device=device,
        reads_state_checkpoints=False,
    )
    ib.init_ngram_buffers(3, _test_ngram_params(device), VOCAB_SIZE)
    for buf in (
        ib._row_slots,
        ib.state_write_req_pool_indices_buf,
        ib._pad_tape_regs,
        ib.ngram_seed_buf,
        ib.input_lengths_buf,
    ):
        assert buf.data_ptr() % 16 == 0


def _check_stage_slab_memory_saver_on_cuda() -> None:
    """Verify InputBuffers batch-row re-layout releases to 0 ordinary bytes."""
    adapter = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with adapter.named_region("executor_inputs"):
        ib = InputBuffers(
            max_bs=MAX_BS,
            max_num_tokens=MAX_TOKENS,
            state_write_padding_pool_index=PAD_POOL,
            device="cuda",
            reads_state_checkpoints=False,
        )
        ib.init_ngram_buffers(3, _test_ngram_params("cuda"), VOCAB_SIZE)

    slab_ptr = ib._staged_batch_rows.data_ptr()
    ib.input_lengths_buf[:2].fill_(7)
    torch.cuda.synchronize()

    for _ in range(2):
        adapter.pause(tag="weights")
        gc.collect()
        torch.cuda.empty_cache()
        ordinary = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        adapter.resume(tag="weights")
        assert ib._staged_batch_rows.data_ptr() == slab_ptr
        assert ib.input_lengths_buf[:2].tolist() == [7, 7]


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_nvidia,
    reason="requires an NVIDIA GPU",
)
def test_input_buffers_stage_slab_memory_saver_zero_occupancy():
    """Batch-row re-layout stays in the named region with 0 ordinary bytes."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_fill_input_roundtrip import "
                "_check_stage_slab_memory_saver_on_cuda; "
                "_check_stage_slab_memory_saver_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=90,
        )
