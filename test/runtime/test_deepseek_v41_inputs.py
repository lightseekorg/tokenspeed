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

"""Bounded Engram inputs across physical-token request lifecycles.

CPU checks stub only CUDA metadata preparation/pinning; CUDA checks exercise the
real InputBuffers fill kernels and recorded runtime updates. Only a three-ID
accepted tail per pool slot is retained, never a checkpoint-sized model/history
cache. Run with CUDA_VISIBLE_DEVICES selecting an available GPU.
"""

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.engine.scheduler_utils import engram_context_len
from tokenspeed.runtime.execution import input_buffer, model_executor, weight_loader
from tokenspeed.runtime.execution.device import DeviceHandle
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.model_executor import (
    ModelExecutor,
    ModelExecutorConfig,
)
from tokenspeed.runtime.execution.model_runner import ModelRunner
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import (
    DpForwardMetadata,
    NGramInputs,
    PlannedForward,
)
from tokenspeed.runtime.execution.weight_loader import WeightLoader
from tokenspeed.runtime.models.deepseek_v41 import DeepseekV41ForCausalLM
from tokenspeed.runtime.multimodal.embedder import MultimodalEmbedder, pad_input_tokens
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalForwardContext,
    MultimodalInputs,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

VOCAB_SIZE = 128


def _state(prompt, output):
    return SimpleNamespace(
        prompt_input_ids=list(prompt),
        prompt_input_ids_unpadded=[99],
        output_ids=list(output),
    )


def _op(states, rids, slots, lengths, prefixes, replays, overrides):
    ids = []
    for rid, length, prefix in zip(rids, lengths, prefixes):
        state = states[rid]
        ids.extend(
            (state.prompt_input_ids + state.output_ids)[prefix : prefix + length]
        )
    input_ids = np.array(ids, dtype=np.int32)
    shifted_ids = np.array(ids[1:] + [-1] if ids else [], dtype=np.int32)
    input_ids.flags.writeable = False
    shifted_ids.flags.writeable = False
    return SimpleNamespace(
        request_ids=rids,
        request_pool_indices=slots,
        # A fused node's execution slot is the request row.
        execution_slots=slots,
        execution_slot_fresh=[i < len(prefixes) for i in range(len(rids))],
        input_lengths=lengths,
        prefill_lengths=[
            len(states[r].prompt_input_ids) + len(states[r].output_ids) for r in rids
        ],
        input_ids=input_ids,
        shifted_input_ids=shifted_ids,
        extend_prefix_lens=prefixes,
        extend_replay_lens=replays,
        decode_input_ids=overrides,
        num_extends=lambda: len(prefixes),
    )


@pytest.fixture(params=["cpu", "cuda"])
def buffers(request, monkeypatch):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "cpu":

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
        tensor = torch.tensor

        def unpinned_tensor(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return tensor(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", unpinned_tensor)
    ib = InputBuffers(
        max_bs=4, max_num_tokens=32, state_write_padding_pool_index=5, device=device
    )
    ib.init_ngram_buffers(3, _hash_params(ib.device), VOCAB_SIZE)
    runtime = RuntimeStates(
        req_pool_size=5,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=VOCAB_SIZE,
        output_length=1,
        device=device,
    )
    runtime.init_ngram_state(3)
    return ib, runtime


def _hash_params(device):
    from tokenspeed_kernel.ops.metadata.ngram import (
        NGramHashParams,
        engram_hash_reciprocals,
    )

    primes = torch.tensor([101, 103, 107, 109, 113, 127] * 2, device=device).reshape(
        2, 3, 2
    )
    return NGramHashParams(
        torch.arange(VOCAB_SIZE, device=device).flip(0),
        primes,
        engram_hash_reciprocals(primes),
        primes.flatten(1).cumsum(-1) - primes.flatten(1),
        torch.tensor([[13, 17, 23, 29], [31, 37, 41, 43]], device=device),
        2,
    )


def _ngram_inputs(forward_op, rid_to_state, context_len: int) -> NGramInputs:
    """The windows the control plane sends with a forward (``ts-control``'s
    ``ngram_windows``): per row, the token at its position and its
    ``context_len`` predecessors, newest first, -1 where the request has
    none; an extend row's position is its prefix length, a decode row's its
    newest committed token."""
    tokens, positions = [], []
    num_extends = forward_op.num_extends()
    for i, rid in enumerate(forward_op.request_ids):
        state = rid_to_state[rid]
        prompt, output = state.prompt_input_ids, state.output_ids
        total = len(prompt) + len(output)
        start = forward_op.extend_prefix_lens[i] if i < num_extends else total - 1
        tokens.append(
            tuple(
                (
                    -1
                    if p < 0 or p >= total
                    else prompt[p] if p < len(prompt) else output[p - len(prompt)]
                )
                for p in range(start, start - context_len - 1, -1)
            )
        )
        positions.append(start)
    return NGramInputs(tokens=tuple(tokens), positions=tuple(positions))


def _fill(ib, runtime, op, snapshot):
    n = op.num_extends()
    runtime.reset_states(
        torch.tensor(op.request_pool_indices[:n], dtype=torch.int64, device=ib.device),
        torch.tensor(op.extend_prefix_lens, dtype=torch.int32, device=ib.device),
    )
    total = sum(op.input_lengths)
    ids = ib.fill_input_buffers(op, runtime, total)
    ib.load_round_inputs(op, runtime, total, ids, ngram_inputs=snapshot)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda,
    reason="requires an NVIDIA GPU",
)
def test_packed_prefill_warmup_covers_engram_hash_tiles() -> None:
    """After the packed-prefill warmup, Engram prefills on either side of the
    512- and 2048-token tile boundaries compile no n-gram hash variant."""
    import importlib.util

    from tokenspeed_kernel.ops.metadata.ngram import _prepare_ngram_hash
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    helper_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "..",
        "tokenspeed-kernel",
        "test",
        "utils.py",
    )
    spec = importlib.util.spec_from_file_location("engram_test_utils", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    ib = InputBuffers(
        max_bs=4, max_num_tokens=4096, state_write_padding_pool_index=5, device="cuda"
    )
    ib.init_ngram_buffers(3, _hash_params(ib.device), VOCAB_SIZE)
    runtime = RuntimeStates(
        req_pool_size=5,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=VOCAB_SIZE,
        output_length=1,
        device="cuda",
    )
    runtime.init_ngram_state(3)

    def warm():
        with kernel_warmup(enabled=True):
            ib.warmup_packed_prefill(runtime)

    def serve(length):
        rid = f"r{length}"
        states = {rid: _state([i % 80 + 1 for i in range(length)], [])}
        op = _op(states, [rid], [length % 4], [length], [0], [0], [])
        raw_ids = torch.empty_like(ib.input_ids_buf[:length])
        ib.stage_input_buffers(
            op,
            runtime,
            length,
            last_token_rows=torch.empty(1, dtype=torch.int32, device="cuda"),
            admission=runtime.prefill_admission([], op.request_pool_indices, []),
            raw_ids=raw_ids,
        )
        ib.load_round_inputs(
            op,
            runtime,
            length,
            None,
            ngram_inputs=_ngram_inputs(op, states, 3),
            raw_ids=raw_ids,
        )

    # One tile size each: up to 512 tokens, up to 2048, and past 2048.
    helper.assert_warmup_covers((_prepare_ngram_hash,), warm, serve, (300, 1500, 3000))


def test_decode_override_clears_only_consumed_flags_without_host_sync(buffers):
    ib, runtime = buffers
    runtime.valid_cache_lengths.fill_(2)
    runtime.future_input_map.fill_(22)
    runtime.spec_candidates_ready.fill_(True)
    states = {"a": _state([10, 11, 12], []), "b": _state([20, 21, 22], [])}
    op = _op(states, ["a", "b"], [2, 4], [1, 1], [], [], [12, -1])
    snapshot = _ngram_inputs(op, states, 3)
    on_cuda = torch.device(ib.device).type == "cuda"
    previous = torch.cuda.get_sync_debug_mode() if on_cuda else None
    try:
        if on_cuda:
            torch.cuda.set_sync_debug_mode("error")
        ids = ib.fill_input_buffers(op, runtime, 2)
        ib.load_round_inputs(op, runtime, 2, ids, ngram_inputs=snapshot)
    finally:
        if on_cuda:
            torch.cuda.set_sync_debug_mode(previous)
    assert ib.input_ids_buf[:2].tolist() == [12, 22]
    assert runtime.spec_candidates_ready.tolist() == [
        i not in (2, 4) for i in range(runtime.spec_candidates_ready.numel())
    ]


def _expected(tokens, positions):
    return [
        [
            tokens[p - d] if p >= d and 0 <= tokens[p - d] < VOCAB_SIZE else -1
            for d in (1, 2, 3)
        ]
        for p in positions
    ]


def _assert_rows(ib, expected, mask):
    count = len(expected)
    kwargs = ib.ngram_model_kwargs(count)
    assert kwargs["engram_hash_ids"].dtype == torch.int64
    assert ib.ngram_previous_tokens_buf[:count].cpu().tolist() == expected
    torch.testing.assert_close(
        kwargs["engram_hash_ids"].cpu(),
        _hash_params("cpu").hash(
            ib.input_ids_buf[:count].cpu(),
            torch.tensor(expected, dtype=torch.int64).reshape(count, 3),
            torch.tensor(mask, dtype=torch.bool),
        ),
    )
    assert kwargs["engram_token_mask"].dtype == torch.bool
    assert kwargs["engram_token_mask"].cpu().tolist() == mask
    assert (ib.ngram_previous_tokens_buf[count:] == -1).all()
    assert not ib.ngram_token_mask_buf[count:].any()


def _sample(ib, runtime, ids, num_extends, accept_lengths, has_drafter):
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.drafter = object() if has_drafter else None
    executor.config = SimpleNamespace(output_length=runtime.future_input_map.shape[1])
    executor.runtime_states = runtime
    executor.input_buffers = ib
    bs = len(accept_lengths)
    ModelExecutor._update_runtime_state(
        executor,
        ib.state_write_req_pool_indices_buf[:bs],
        torch.tensor(ids, dtype=torch.int32, device=ib.device),
        torch.tensor(accept_lengths, dtype=torch.int32, device=ib.device),
        ib.input_lengths_buf[:bs],
        num_extends,
        output_layout=ForwardOutputLayout(
            num_extends, num_extends, bs - num_extends, executor.config.output_length
        ),
    )


@pytest.mark.parametrize("overlap", [False, True])
def test_chunked_prefill_and_pending_overlap_samples(buffers, overlap):
    ib, runtime = buffers
    states = {"a": _state([10, 11, 12, 13, 14], [])}
    for prefix, length in [(0, 2), (2, 3)]:
        op = _op(states, ["a"], [2], [length], [prefix], [0], [])
        _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
        _assert_rows(
            ib,
            _expected(states["a"].prompt_input_ids, range(prefix, prefix + length)),
            [True] * length,
        )
        _sample(ib, runtime, [15], 1, [1], False)

    pointer = ib.ngram_previous_tokens_buf.data_ptr()
    for current in [15, 16, 17, 18]:
        if not overlap:
            states["a"].output_ids.append(current)
        op = _op(states, ["a"], [2], [1], [], [], [-1])
        snapshot = _ngram_inputs(op, states, 3)
        if overlap:
            # Commit can mutate request state after dispatch but before the
            # forward thread consumes its frozen snapshot. The current ID is
            # still resolved from future_input_map, never from host input_ids.
            states["a"].output_ids.append(current)
        _fill(ib, runtime, op, snapshot)
        full = states["a"].prompt_input_ids + states["a"].output_ids
        assert ib.input_ids_buf[0].item() == current
        _assert_rows(ib, _expected(full, [len(full) - 1]), [True])
        assert ib.ngram_previous_tokens_buf.data_ptr() == pointer
        _sample(ib, runtime, [current + 1], 0, [1], False)
    assert not runtime.has_request_token_history
    assert runtime.ngram_accepted_tokens.shape == (6, 3)
    assert runtime.ngram_accepted_tokens[2].tolist() == [18, 17, 16]


@pytest.mark.parametrize("barrier", [-7, VOCAB_SIZE + 50])
def test_prefix_hit_mixed_reordered_requests_and_raw_barriers(buffers, barrier):
    ib, runtime = buffers
    states = {
        "prefill": _state([1, 2, 3, barrier, 5, 6, 7], []),
        "decode": _state([20, 21, 22, 23], [24]),
    }
    runtime.valid_cache_lengths[3] = 4
    runtime.future_input_map[3, 0] = 24
    op = _op(states, ["prefill", "decode"], [1, 3], [4, 1], [3], [0], [-1])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    expected = _expected(states["prefill"].prompt_input_ids, range(3, 7)) + [
        [23, 22, 21]
    ]
    _assert_rows(ib, expected, [False, True, True, True, True])
    assert ib.input_ids_buf[0].item() == min(max(barrier, 0), VOCAB_SIZE - 1)
    assert ib.positions_buf[:5].tolist() == [3, 4, 5, 6, 4]
    _sample(ib, runtime, [8, 25], 1, [1, 1], False)
    states["prefill"].output_ids.append(8)
    states["decode"].output_ids.append(25)
    op = _op(states, ["decode", "prefill"], [3, 1], [1, 1], [], [], [-1, -1])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, [[24, 23, 22], [7, 6, 5]], [True, True])


def test_replayed_prefix_hit_feeds_rows_from_the_window_start(buffers):
    """A prefix hit re-feeds the cached window: the extend starts at the
    replay start (positions, token ids and Engram history all follow it) and
    the backend-facing host mirrors carry the replay and prompt lengths."""
    ib, runtime = buffers
    states = {"a": _state([10, 11, 12, 13, 14, 15, 16, 17], [])}
    # Hit at 6, window 4: rows [2, 8) with the first four replayed.
    op = _op(states, ["a"], [2], [6], [2], [4], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.positions_buf[:6].tolist() == [2, 3, 4, 5, 6, 7]
    assert ib.input_ids_buf[:6].tolist() == [12, 13, 14, 15, 16, 17]
    _assert_rows(ib, _expected(states["a"].prompt_input_ids, range(2, 8)), [True] * 6)
    assert ib.extend_prefix_lens_cpu[:1].tolist() == [2]
    assert ib.extend_seq_lens_cpu[:1].tolist() == [6]
    assert ib.extend_replay_lens_cpu[:1].tolist() == [4]
    assert ib.extend_prompt_lens_cpu[:1].tolist() == [8]
    # Progress counts every input row: the request is fully computed.
    _sample(ib, runtime, [18], 1, [1], False)
    assert runtime.valid_cache_lengths[2].item() == 8


def test_retraction_readmission_pd_bootstrap_and_slot_reuse(buffers):
    ib, runtime = buffers
    states = {"a": _state([10, 11, 12], [13, 14, 15])}
    # Retraction turns accepted output back into a prefill suffix. Neither
    # prefix matching nor a pool-slot change changes physical token identity.
    op = _op(states, ["a"], [4], [3], [3], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, [[12, 11, 10], [13, 12, 11], [14, 13, 12]], [True] * 3)
    del states["a"]
    states["b"] = _state([30], [])
    op = _op(states, ["b"], [4], [1], [0], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, [[-1, -1, -1]], [True])

    # A PD destination need not have executed any local prefill. Its bootstrap
    # token and complete physical prompt suffice, with the existing override.
    states["pd"] = _state([40, 41, 42], [43])
    runtime.valid_cache_lengths[1] = 3
    op = _op(states, ["pd"], [1], [1], [], [], [43])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, [[42, 41, 40]], [True])
    assert ib.input_ids_buf[0].item() == 43


@pytest.mark.parametrize("destination", [1, 4])
def test_snapshot_restore_reseeds_engram_before_commit(buffers, destination):
    """Restored slot state carries the frontier; Engram comes from token history."""
    ib, runtime = buffers
    states = {"a": _state([10, 11, 12], [13, 14, 15])}
    source = 1
    runtime.valid_cache_lengths[source] = 5
    runtime.future_input_map[source, 0] = 15
    image = torch.empty(runtime.slot_state_bytes(), dtype=torch.uint8, device=ib.device)
    runtime.export_slot_state(source, image, None, admission_id=1)
    runtime.ngram_request_ids[destination] = "a"
    runtime.ngram_accepted_tokens[destination].fill_(99)
    runtime.ngram_needs_seed[destination] = False
    runtime.valid_cache_lengths[destination] = 0
    runtime.import_slot_state(destination, image, None, admission_id=1)

    # The restored request receives an explicit decode token even when its
    # pool slot did not change. This must override any stale accepted tail.
    op = _op(states, ["a"], [destination], [1], [], [], [15])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, [[14, 13, 12]], [True])
    assert runtime.ngram_accepted_tokens[destination].tolist() == [99, 99, 99]
    assert runtime.valid_cache_lengths[destination].item() == 5
    _sample(ib, runtime, [16], 0, [1], False)
    assert runtime.ngram_accepted_tokens[destination].tolist() == [15, 14, 13]
    assert runtime.valid_cache_lengths[destination].item() == 6


def test_empty_prefill_padding_and_idle_scrub(buffers):
    ib, runtime = buffers
    states = {"a": _state([1, 2, 3], [])}
    op = _op(states, ["a"], [1], [3], [0], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    pointer = ib.ngram_previous_tokens_buf.data_ptr()
    ib.fill_dummy_decode_buffers(batch_size=4, total_tokens=4)
    _assert_rows(ib, [[-1] * 3] * 4, [False] * 4)
    op = _op(states, ["a"], [1], [0], [3], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.ngram_model_kwargs(0)["engram_hash_ids"].shape == (0, 2, 6)
    assert (ib.ngram_previous_tokens_buf == -1).all()
    assert not ib.ngram_token_mask_buf.any()
    assert ib.ngram_previous_tokens_buf.data_ptr() == pointer
    assert ib.ngram_prefix_buf[0].tolist() == [3, 2, 1]
    states["a"].output_ids.append(4)
    op = _op(states, ["a"], [1], [1], [], [], [4])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, [[3, 2, 1]], [True])


def test_large_prefill_to_small_decode_keeps_graph_padding_dead(buffers):
    original, runtime = buffers
    ib = InputBuffers(
        max_bs=4,
        max_num_tokens=8192,
        state_write_padding_pool_index=5,
        device=original.device,
    )
    ib.init_ngram_buffers(3, _hash_params(ib.device), VOCAB_SIZE)
    prompt = [i % 80 + 1 for i in range(1024)]
    states = {"a": _state(prompt, [])}
    op = _op(states, ["a"], [1], [1024], [0], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(ib, _expected(prompt, range(1024)), [True] * 1024)
    _sample(ib, runtime, [81], 1, [1], False)
    states["a"].output_ids.append(81)

    history = torch.empty((4, 3), dtype=torch.int64, device=ib.device)
    mask = torch.empty(4, dtype=torch.bool, device=ib.device)

    def read_padded_inputs():
        history.copy_(ib.ngram_previous_tokens_buf[:4])
        mask.copy_(ib.ngram_model_kwargs(4)["engram_token_mask"])

    graph = None
    if ib.device == "cuda":
        read_padded_inputs()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            read_padded_inputs()
    pointers = (ib.ngram_seed_buf.data_ptr(), ib.ngram_hash_ids_buf.data_ptr())
    for next_token in [82, 83, 84]:
        op = _op(states, ["a"], [1], [1], [], [], [-1])
        _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
        full = states["a"].prompt_input_ids + states["a"].output_ids
        expected = _expected(full, [len(full) - 1])
        _assert_rows(ib, expected, [True])
        graph.replay() if graph is not None else read_padded_inputs()
        assert history.cpu().tolist() == expected + [[-1] * 3] * 3
        assert mask.cpu().tolist() == [True, False, False, False]
        assert pointers == (
            ib.ngram_seed_buf.data_ptr(),
            ib.ngram_hash_ids_buf.data_ptr(),
        )
        _sample(ib, runtime, [next_token], 0, [1], False)
        states["a"].output_ids.append(next_token)


def test_the_buffers_validate_the_windows_and_the_config_their_width(buffers):
    ib, runtime = buffers
    op = SimpleNamespace(request_ids=["a"], input_lengths=[1], num_extends=lambda: 0)
    with pytest.raises(ValueError, match="one history snapshot"):
        ib.fill_ngram_inputs(None, 1, runtime, op)
    with pytest.raises(ValueError, match="history width"):
        ib.fill_ngram_inputs(
            NGramInputs(tokens=((1, 2),), positions=(0,)), 1, runtime, op
        )
    assert (
        engram_context_len(SimpleNamespace(ple_layer_ids=[1], ngram_context_len=2)) == 0
    )
    assert (
        engram_context_len(SimpleNamespace(engram_layer_ids=[1], ngram_context_len=3))
        == 3
    )
    with pytest.raises(ValueError, match="ngram_context_len = 3"):
        engram_context_len(SimpleNamespace(engram_layer_ids=[1]))


def _spec_runtime(ib, width):
    runtime = RuntimeStates(
        req_pool_size=5,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=VOCAB_SIZE,
        output_length=width,
        device=ib.device,
    )
    runtime.init_ngram_state(3)
    return runtime


@pytest.mark.parametrize("point", [False, True])
def test_local_decode_skips_handoff_and_clears_previous_masks(buffers, point):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    if point:
        runtime.init_point_proposals(3)
    else:
        runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
        runtime.draft_probs[:, :-1] = 1.0 / VOCAB_SIZE
    runtime.valid_cache_lengths.fill_(3)
    records = {rid: _state([10, 11, 12], [5]) for rid in ("a", "b", "c")}
    slots = torch.tensor([4, 1, 3], device=ib.device)
    window = torch.tensor([[5, 6, 7], [5, 8, 9], [5, 7, 6]], device=ib.device)

    def load(overrides):
        count = len(overrides)
        op = _op(
            records,
            list(records)[:count],
            [4, 1, 3][:count],
            [3] * count,
            [],
            [],
            overrides,
        )
        ids = ib.fill_input_buffers(op, runtime, 3 * count)
        return ib.load_round_inputs(
            op, runtime, 3 * count, ids, ngram_inputs=_ngram_inputs(op, records, 3)
        )

    runtime.record_draft_samples(slots, window[:, 1:], step=0)
    runtime.publish_draft_window(slots, window, proposed=True)
    bad = load([4, 5, 4])
    assert bad.tolist() == [True, False, True]
    ib.isolate_invalid_drafts(bad, 0)
    assert ib.verify_slots(slots).tolist() == [0, 1, 0]
    for size in (1, 3):
        runtime.record_draft_samples(slots, window[:, 1:], step=0)
        runtime.publish_draft_window(slots, window, proposed=True)
        assert load([-1] * size) is None
        assert torch.equal(ib.verify_slots(slots), slots)
        assert not ib.force_single_token_verify_buf.any()
        assert torch.equal(runtime.draft_sample_ids[slots], window[:, 1:])
        assert torch.equal(ib.input_ids_buf[: 3 * size], window[:size].flatten())


@pytest.mark.parametrize("kind", ["dense", "point", "sparse", "verifier"])
def test_mixed_decode_consumes_only_explicit_proposals(buffers, kind):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    if kind == "point":
        runtime.init_point_proposals(3)
    elif kind == "sparse":
        runtime.init_draft_tree_q(num_nodes=3, num_slots=2, num_candidates=2)
        runtime.init_draft_sample_ids(3)
    elif kind == "verifier":
        mass = torch.ones(6, 2, VOCAB_SIZE, device=ib.device)
        mass[4, 1, 5] = 0
        runtime.local_draft_mass = lambda rows, tokens: mass[
            rows[:, None], torch.arange(2, device=ib.device), tokens.long()
        ]
        runtime.init_draft_sample_ids(3)
    else:
        runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    runtime.valid_cache_lengths.fill_(3)
    records = {rid: _state([10, 11, 12], [5]) for rid in ("local", "ok", "bad")}
    op = _op(records, list(records), [3, 1, 4], [3, 3, 3], [], [], [-1, 5, 5])
    slots = torch.tensor([3, 1, 4], device=ib.device)
    runtime.future_input_map.fill_(5)
    runtime.record_draft_samples(slots, runtime.future_input_map[slots, 1:], step=0)
    runtime.mark_spec_candidates_drafted(slots)
    if kind == "point":
        runtime.draft_sample_ids[4, 1] = 6
    elif kind == "sparse":
        q = runtime.future_draft_q
        q.slot[:, 1:] = torch.arange(2, device=ib.device)
        q.pos[:, 1:] = 1
        q.q_ids[:, :, 1] = 5
        q.q[:, :, 1] = 1
        q.slot[4, 2] = -1
    elif kind == "dense":
        runtime.draft_probs[slots, :-1] = 1.0 / VOCAB_SIZE
        runtime.draft_probs[4, 1, 5] = 0
    runtime.warmup_admission_kernels(ib.state_write_padding_pool_index)
    ids = ib.fill_input_buffers(op, runtime, 9)
    bad = ib.load_round_inputs(
        op, runtime, 9, ids, ngram_inputs=_ngram_inputs(op, records, 3)
    )
    assert bad.tolist() == [False, False, True]
    assert runtime.draft_sample_ids[slots].tolist() == [[5, 5], [-2, -2], [-2, -2]]
    assert runtime.spec_candidates_ready[slots].tolist() == [True, False, False]
    # A replay with identical IDs must reject the already consumed draws.
    retry = ib.load_round_inputs(
        op, runtime, 9, ids, ngram_inputs=_ngram_inputs(op, records, 3)
    )
    assert retry.tolist() == [False, True, True]
    assert runtime.spec_candidates_ready[3].item()


@pytest.mark.parametrize("nan_detection", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "stale",
        "mismatch",
        "anchor",
        "oov",
        0,
        -1,
        1.1,
        3,
        float("nan"),
        float("inf"),
    ],
)
def test_dense_proposal_failure_isolated_in_mixed_batch(buffers, nan_detection, fault):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    records = {rid: _state([10, 11, 12], [5]) for rid in ("p", "bad", "ok", "done")}
    overrides = [4 if fault == "anchor" else 5, -1, -1]
    op = _op(records, list(records), [1, 4, 2, 3], [2, 3, 3, 3], [0], [0], overrides)
    slots = torch.tensor([4, 2], device=ib.device)
    runtime.valid_cache_lengths.fill_(3)
    runtime.reset_states(
        torch.tensor([1], dtype=torch.int64, device=ib.device),
        torch.tensor([0], dtype=torch.int32, device=ib.device),
    )
    runtime.future_input_map.fill_(5)
    runtime.stopped[3] = True
    runtime.draft_probs[slots, :-1] = 1.0 / VOCAB_SIZE
    runtime.record_draft_samples(slots, runtime.future_input_map[slots, 1:], step=0)
    runtime.mark_spec_candidates_drafted(slots)
    snapshot = _ngram_inputs(op, records, 3)
    ids = ib.fill_input_buffers(op, runtime, 11)
    if fault == "stale":
        assert not ib.load_round_inputs(
            op, runtime, 11, ids, ngram_inputs=snapshot
        ).any()
        # Same IDs, old q still legal. Only one step ran for the bad row.
        runtime.record_draft_samples(slots, runtime.future_input_map[slots, 1], step=0)
        runtime.record_draft_samples(
            slots[1:], runtime.future_input_map[slots[1:], 2], step=1
        )
        runtime.mark_spec_candidates_drafted(slots)
    elif fault == "missing":
        runtime.reset_draft_candidates(slots[:1])
        runtime.spec_candidates_ready[4] = False
    elif fault in ("mismatch", "oov"):
        runtime.future_input_map[4, 2] = 6 if fault == "mismatch" else VOCAB_SIZE
    elif fault != "anchor":
        runtime.draft_probs[4, 1, 5] = fault
    bad = ib.load_round_inputs(op, runtime, 11, ids, ngram_inputs=snapshot)
    guard = NanGuard.create(nan_detection, 4, ib.device)
    guard.reset(4)
    flags = guard.flags_with_invalid_drafts(bad, 1)
    if ib.device == "cuda":
        torch.cuda.synchronize()
    assert flags.tolist() == [0, 2, 0, 0]


@pytest.mark.parametrize("overrides", [None, [5]])
def test_context_only_bootstrap_is_consumed_once(buffers, overrides):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    runtime.context_only_prefill = True
    runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    records = {"a": _state([10, 11, 12], [5])}
    slots = torch.tensor([2], device=ib.device)
    op = _op(records, ["a"], [2], [3], [], [], overrides)
    for _ in range(2):
        runtime.reset_states(
            slots, torch.tensor([3], device=ib.device, dtype=torch.int32)
        )
        runtime.future_input_map[2].fill_(5)
        for missing in (False, True):
            ids = ib.fill_input_buffers(op, runtime, 3)
            bad = ib.load_round_inputs(
                op, runtime, 3, ids, ngram_inputs=_ngram_inputs(op, records, 3)
            )
            assert bad.tolist() == [missing]
            assert ib.force_single_token_verify_buf[0].item() == (not missing)


def test_context_only_bootstrap_resets_single_step_mask(buffers):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    runtime.context_only_prefill = True
    records = {rid: _state([10, 11, 12], [5]) for rid in ("a", "b")}
    runtime.valid_cache_lengths.fill_(3)
    runtime.future_input_map.fill_(5)
    slots = torch.tensor([2, 4], device=ib.device)
    for overrides, active, forced in (
        ([5, -1], slots[1:], [True, False]),
        (None, slots, [False, False]),
    ):
        op = _op(records, list(records), [2, 4], [3, 3], [], [], overrides)
        runtime.draft_probs[active, :-1] = 1.0 / VOCAB_SIZE
        runtime.record_draft_samples(
            active, runtime.future_input_map[active, 1:], step=0
        )
        runtime.mark_spec_candidates_drafted(active)
        ids = ib.fill_input_buffers(op, runtime, 6)
        bad = ib.load_round_inputs(
            op, runtime, 6, ids, ngram_inputs=_ngram_inputs(op, records, 3)
        )
        assert not bad.any()
        assert ib.force_single_token_verify_buf[:2].tolist() == forced


def test_validate_local_drafts_preserves_local_anchor_in_mixed_decode(buffers):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    runtime.validate_local_drafts = True
    runtime.valid_cache_lengths.fill_(3)
    records = {
        "explicit": _state([10, 11, 12], [11]),
        "local_ok": _state([20, 21, 22], [12]),
        "local_bad": _state([30, 31, 32], [13]),
    }
    slots = torch.tensor([1, 2, 4], device=ib.device)
    windows = torch.tensor(
        [[11, 21, 22], [12, 23, 24], [13, 25, 26]],
        dtype=torch.int32,
        device=ib.device,
    )
    runtime.draft_probs[slots, :-1] = 1.0 / VOCAB_SIZE
    runtime.record_draft_samples(slots, windows[:, 1:], step=0)
    runtime.publish_draft_window(slots, windows, proposed=True)
    # Corrupt one local row's recorded probability mass.
    runtime.draft_probs[4, 1, 26] = 0.0
    op = _op(records, list(records), [1, 2, 4], [3, 3, 3], [], [], [11, -1, -1])
    ids = ib.fill_input_buffers(op, runtime, 9)
    bad = ib.load_round_inputs(
        op, runtime, 9, ids, ngram_inputs=_ngram_inputs(op, records, 3)
    )
    assert bad.tolist() == [False, False, True]
    assert not ib.force_single_token_verify_buf[:3].any()
    assert runtime.future_input_map[slots, 0].tolist() == [11, 12, 13]
    assert ib.input_ids_buf[:9].tolist() == [11, 21, 22, 12, 23, 24, 13, 25, 26]
    # Without context_only_prefill, an untouched local row does not bootstrap.
    runtime.reset_states(
        slots[1:2], torch.tensor([3], dtype=torch.int32, device=ib.device)
    )
    runtime.future_input_map[2] = windows[1]
    runtime.draft_probs[slots[:1], :-1] = 1.0 / VOCAB_SIZE
    runtime.record_draft_samples(slots[:1], windows[:1, 1:], step=0)
    runtime.publish_draft_window(slots[:1], windows[:1], proposed=True)
    op2 = _op(
        {"explicit": records["explicit"], "local_ok": records["local_ok"]},
        ["explicit", "local_ok"],
        [1, 2],
        [3, 3],
        [],
        [],
        [11, -1],
    )
    ids2 = ib.fill_input_buffers(op2, runtime, 6)
    bad2 = ib.load_round_inputs(
        op2,
        runtime,
        6,
        ids2,
        ngram_inputs=_ngram_inputs(
            op2, {"explicit": records["explicit"], "local_ok": records["local_ok"]}, 3
        ),
    )
    assert bad2.tolist() == [False, True]
    assert not ib.force_single_token_verify_buf[:2].any()
    assert runtime.future_input_map[2, 0].item() == 12


@pytest.mark.parametrize(
    "width,accepted", [(n, a) for n in (1, 2, 4, 8) for a in range(1, n + 1)]
)
@pytest.mark.parametrize("overlap", [False, True])
def test_verify_branch_history_all_accept_lengths(buffers, width, accepted, overlap):
    ib, _ = buffers
    runtime = _spec_runtime(ib, width)
    states = {"a": _state([10, 11, 12, 13], [])}
    prefix = states["a"].prompt_input_ids.copy()
    op = _op(states, ["a"], [2], [4], [0], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _sample(ib, runtime, [20], 1, [1], True)
    pending = [20]
    pointer = runtime.ngram_accepted_tokens.data_ptr()
    for step, count in enumerate((accepted, width + 1 - accepted, width)):
        branch = [pending[-1]] + list(range(30 + step * 10, 30 + step * 10 + width - 1))
        runtime.future_input_map[2] = torch.tensor(branch, device=ib.device)
        if not overlap:
            states["a"].output_ids.extend(pending)
        op = _op(states, ["a"], [2], [width], [], [], [-1])
        snapshot = _ngram_inputs(op, states, 3)
        assert len(snapshot.tokens) == 1
        if overlap:
            # The snapshot predates a whole verify commit, not just one ID.
            states["a"].output_ids.extend(pending)
        _fill(ib, runtime, op, snapshot)
        _assert_rows(
            ib,
            _expected(prefix + branch, range(len(prefix), len(prefix) + width)),
            [True] * width,
        )
        bonus = 90 + step
        pending = branch[1:count] + [bonus]
        _sample(ib, runtime, pending + [127] * (width - count), 0, [count], True)
        prefix.extend(branch[:count])
        assert runtime.valid_cache_lengths[2].item() == len(prefix)
        assert runtime.ngram_accepted_tokens[2].tolist() == prefix[-3:][::-1]
        assert runtime.ngram_accepted_tokens.data_ptr() == pointer


@pytest.mark.parametrize("barrier", [-7, VOCAB_SIZE + 50])
@pytest.mark.parametrize("barrier_row", range(4))
@pytest.mark.parametrize("accepted", range(1, 5))
def test_verify_raw_barriers_survive_clamp_and_acceptance(
    buffers, barrier, barrier_row, accepted
):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 4)
    states = {"a": _state([10, 11, barrier], [])}
    runtime.valid_cache_lengths[2] = 3
    branch = [20, 21, 22, 23]
    branch[barrier_row] = barrier
    runtime.future_input_map[2] = torch.tensor(branch, device=ib.device)
    op = _op(states, ["a"], [2], [4], [], [], [-1])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    full = states["a"].prompt_input_ids + branch
    _assert_rows(ib, _expected(full, range(3, 7)), [t != barrier for t in branch])
    assert ib.input_ids_buf[barrier_row].item() == min(max(barrier, 0), VOCAB_SIZE - 1)
    _sample(ib, runtime, [99] * 4, 0, [accepted], True)
    prefix = full[: 3 + accepted]
    expected_tail = [t if 0 <= t < VOCAB_SIZE else -1 for t in prefix[-3:][::-1]]
    assert runtime.ngram_accepted_tokens[2].tolist() == expected_tail
    next_branch = [99, 40, 41, 42]
    runtime.future_input_map[2] = torch.tensor(next_branch, device=ib.device)
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(
        ib,
        _expected(prefix + next_branch, range(len(prefix), len(prefix) + 4)),
        [True] * 4,
    )


def test_decode_gathers_each_request_row_from_its_slot(buffers):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 4)
    states = {rid: _state([10, 11, 12], []) for rid in "abc"}
    rows = {3: [40, 41, 42, 43], 1: [20, 21, 22, 23], 2: [30, 31, 32, 33]}
    for slot, row in rows.items():
        runtime.valid_cache_lengths[slot] = 3
        runtime.future_input_map[slot] = torch.tensor(row, device=ib.device)
    op = _op(states, ["a", "b", "c"], list(rows), [4] * 3, [], [], [-1] * 3)
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.input_ids_buf[:12].tolist() == rows[3] + rows[1] + rows[2]


def test_mixed_verify_empty_prefix_recovery_and_override(buffers):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 4)
    states = {
        "empty": _state([1, 2, 3], []),
        "prefill": _state([10, 11, 12, 13, 14], []),
        "decode": _state([30, 31, 32], []),
    }
    runtime.valid_cache_lengths[0] = 3
    runtime.future_input_map[0] = torch.tensor([33, 34, 35, 36], device=ib.device)
    op = _op(
        states,
        ["empty", "prefill", "decode"],
        [1, 2, 0],
        [0, 3, 4],
        [3, 2],
        [0, 0],
        [-1],
    )
    snapshot = _ngram_inputs(op, states, 3)
    _fill(ib, runtime, op, snapshot)
    _assert_rows(
        ib,
        [[11, 10, -1], [12, 11, 10], [13, 12, 11]]
        + _expected([30, 31, 32, 33, 34, 35, 36], range(3, 7)),
        [True] * 7,
    )
    _sample(ib, runtime, [90] * 6, 2, [0, 1, 2], True)
    assert runtime.valid_cache_lengths[[1, 2, 0]].tolist() == [3, 5, 5]
    assert runtime.ngram_accepted_tokens[[1, 2, 0]].tolist() == [
        [3, 2, 1],
        [14, 13, 12],
        [34, 33, 32],
    ]
    # Rewind the same request/slot into a prefix-cached recovery chunk. The
    # immutable snapshot still owns the original physical prefix after dispatch.
    states["decode"].output_ids = [33, 34, 99]
    op = _op(states, ["decode"], [0], [2], [3], [0], [])
    snapshot = _ngram_inputs(op, states, 3)
    states["decode"].prompt_input_ids[2] = 77
    _fill(ib, runtime, op, snapshot)
    _assert_rows(ib, [[32, 31, 30], [33, 32, 31]], [True, True])
    _sample(ib, runtime, [99], 1, [1], True)
    assert runtime.ngram_accepted_tokens[0].tolist() == [34, 33, 32]
    # An explicit recovery/bootstrap override reseeds even for the same owner.
    states["decode"].prompt_input_ids = [40, 41, 42]
    states["decode"].output_ids = [43]
    runtime.valid_cache_lengths[0] = 3
    op = _op(states, ["decode"], [0], [4], [], [], [43])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(
        ib, [[42, 41, 40], [43, 42, 41], [43, 43, 42], [43, 43, 43]], [True] * 4
    )
    assert ib.force_single_token_verify_buf[0].item()
    _sample(ib, runtime, [99] * 4, 0, [1], True)
    assert runtime.ngram_accepted_tokens[0].tolist() == [43, 42, 41]
    # A remote landing/reset also invalidates the tail without an owner flip
    # or explicit ID override on the following decode.
    runtime.reset_states(
        torch.tensor([0], dtype=torch.int64, device=ib.device),
        torch.tensor([3], dtype=torch.int32, device=ib.device),
    )
    runtime.future_input_map[0] = torch.tensor([43, 44, 45, 46], device=ib.device)
    op = _op(states, ["decode"], [0], [4], [], [], None)
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    _assert_rows(
        ib, [[42, 41, 40], [43, 42, 41], [44, 43, 42], [45, 44, 43]], [True] * 4
    )


def test_uncovered_seed_fails_instead_of_reusing_another_request_tail(buffers):
    ib, _ = buffers
    if ib.device != "cpu":
        pytest.skip("invalid seed deliberately triggers a device assertion")
    runtime = _spec_runtime(ib, 4)
    states = {"a": _state([10, 11, 12], [])}
    runtime.valid_cache_lengths[2] = 8
    runtime.ngram_accepted_tokens[2] = 77
    runtime.future_input_map[2] = torch.tensor([20, 21, 22, 23])
    op = _op(states, ["a"], [2], [4], [], [], [-1])
    with pytest.raises(RuntimeError, match="seed snapshot does not cover"):
        _fill(ib, runtime, op, _ngram_inputs(op, states, 3))


@pytest.mark.parametrize("record_update", [False, True])
def test_runtime_update_replay_shrink_idle_and_slot_reuse(buffers, record_update):
    ib, _ = buffers
    if record_update and ib.device != "cuda":
        pytest.skip("CUDA graph runtime-update contract")
    runtime = _spec_runtime(ib, 4)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.input_buffers = ib
    executor.runtime_states = runtime
    executor.drafter = object()
    executor.config = SimpleNamespace(output_length=4)
    accepts = torch.ones(4, dtype=torch.int32, device=ib.device)
    outputs = torch.full((16,), 99, dtype=torch.int32, device=ib.device)
    history = torch.empty((16, 3), dtype=torch.int64, device=ib.device)
    mask = torch.empty(16, dtype=torch.bool, device=ib.device)
    ib.fill_dummy_decode_buffers(4, 16)

    def run_update():
        history.copy_(ib.ngram_previous_tokens_buf[:16])
        mask.copy_(ib.ngram_token_mask_buf[:16])
        executor._update_runtime_state(
            ib.state_write_req_pool_indices_buf[:4],
            outputs,
            accepts,
            ib.input_lengths_buf[:4],
            0,
            output_layout=ForwardOutputLayout(0, 0, 4, 4),
        )

    graph = None
    if record_update:
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            run_update()

    states = {
        "a": _state([10, 11, 12, 13], []),
        "b": _state([30, 31, 32, 33], []),
        "c": _state([50, 51], [52]),
    }
    runtime.valid_cache_lengths[[0, 3]] = 4
    # Slot 0 is live, so padding must never use the read-side dummy index.
    for rids, slots, branches, counts, prefixes in [
        (
            ["a", "b"],
            [0, 3],
            [[14, 15, 16, 17], [34, 35, 36, 37]],
            [1, 4],
            [[10, 11, 12, 13], [30, 31, 32, 33]],
        ),
        (["b"], [3], [[38, 39, 40, 41]], [2], [list(range(30, 38))]),
        ([], [], [], [], []),
        (["c"], [0], [[52, 53, 54, 55]], [3], [[50, 51]]),
    ]:
        if rids == ["c"]:
            # Deliberately leave a's tail/owner in slot 0: the new immutable
            # request snapshot must seed it, even at decode-only admission.
            runtime.valid_cache_lengths[0] = 2
        before_tail = runtime.ngram_accepted_tokens.clone()
        before_lengths = runtime.valid_cache_lengths.clone()
        if rids:
            for slot, branch in zip(slots, branches):
                runtime.future_input_map[slot] = torch.tensor(branch, device=ib.device)
            op = _op(states, rids, slots, [4] * len(rids), [], [], [-1] * len(rids))
            _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
        else:
            ib.fill_dummy_decode_buffers(4, 16)
        accepts.copy_(torch.tensor(counts + [99] * (4 - len(rids)), device=ib.device))
        if graph is not None:
            graph.replay()
        else:
            run_update()
        expected_history = []
        for slot, branch, count, prefix in zip(slots, branches, counts, prefixes):
            expected_history.extend(
                _expected(prefix + branch, range(len(prefix), len(prefix) + 4))
            )
            assert (
                runtime.ngram_accepted_tokens[slot].tolist()
                == (prefix + branch[:count])[-3:][::-1]
            )
            assert runtime.valid_cache_lengths[slot].item() == len(prefix) + count
        n = 4 * len(rids)
        assert history.tolist() == expected_history + [[-1] * 3] * (16 - n)
        assert mask.tolist() == [True] * n + [False] * (16 - n)
        untouched = [slot for slot in range(6) if slot not in slots]
        assert torch.equal(
            runtime.ngram_accepted_tokens[untouched], before_tail[untouched]
        )
        assert torch.equal(
            runtime.valid_cache_lengths[untouched], before_lengths[untouched]
        )


@pytest.mark.parametrize("chunk_size", [2, 64])
@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("pp_size,depth", [(1, 0), (1, 1), (2, 1), (1, 2)])
def test_executor_input_capacity_covers_decode_capture(
    monkeypatch, chunk_size, width, pp_size, depth
):
    class BuffersReady(Exception):
        pass

    def stop_before_model_setup(*args):
        raise BuffersReady

    monkeypatch.setattr(
        model_executor, "validate_scheduler_config", lambda **kwargs: None
    )
    monkeypatch.setattr(model_executor.NanGuard, "create", stop_before_model_setup)
    executor = ModelExecutor.__new__(ModelExecutor)
    config = ModelExecutorConfig(
        device="cpu",
        max_num_seqs=4,
        data_parallel_size=1,
        enable_memory_saver=False,
        spec_algo="DSPARK" if width > 1 else None,
        spec_num_tokens=width,
        chunked_prefill_size=chunk_size,
        max_req_pool_size=5,
        pp_size=pp_size,
        overlap_schedule_depth=depth,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=VOCAB_SIZE,
        output_length=width,
        enable_nan_detection=False,
        enable_adaptive_verify=False,
        state_checkpoint_in_forward=False,
        enforce_eager=False,
        acl_graph_memory_policy="discard",
        enable_dp_local_cuda_graph=False,
        prefix_granularity=1,
        context_len=32,
        physical_context_len=64,
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=[1, 4],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=4,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        full_vocab_top_k=0,
        input_logprob_chunk_tokens=16,
        query_shard_size=1,
        query_shard_rank=0,
    )
    runner = SimpleNamespace(
        mapping=Mapping(rank=0, world_size=pp_size, pp_size=pp_size),
        model=SimpleNamespace(get_ngram_hash_parameters=lambda: _hash_params("cpu")),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(engram_layer_ids=[1], ngram_context_len=3),
            requires_request_token_history=False,
        ),
    )
    unsupported = pp_size != 1 or depth > 1
    with pytest.raises(NotImplementedError if unsupported else BuffersReady):
        ModelExecutor.__init__(
            executor,
            config,
            runner,
            None,
            SimpleNamespace(arena=SimpleNamespace(runtime_contract=None)),
            SimpleNamespace(request_ends_buf=torch.zeros(4, dtype=torch.int32)),
            None,
            None,
            None,
        )
    capacity = max(chunk_size, 4 * width)
    assert executor.input_buffers.input_ids_buf.shape == (capacity,)
    if unsupported:
        return
    assert executor.input_buffers.ngram_previous_tokens_buf.shape == (capacity, 3)
    assert executor.runtime_states.ngram_accepted_tokens.shape == (6, 3)


@pytest.mark.parametrize(
    "mode",
    [ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED, ForwardMode.IDLE],
)
def test_target_runner_passes_model_kwargs_not_context_tensors(buffers, mode):
    ib, runtime = buffers
    num_tokens = 0 if mode == ForwardMode.IDLE else 2

    class Model:
        def forward(self, ctx, input_ids, positions, **kwargs):
            return DeepseekV41ForCausalLM.prepare_model_kwargs(
                self, ctx, input_ids, kwargs
            )

    runner = ModelRunner.__new__(ModelRunner)
    runner.model = Model()
    runner.is_generation = True
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.model_runner = runner
    executor.input_buffers = ib
    executor.runtime_states = runtime
    executor.config = SimpleNamespace(
        model_is_mrope=False, pp_size=1, data_parallel_size=1
    )
    executor.attn_backend = SimpleNamespace(prepare_prefill_metadata=Mock())
    executor._active_positions_override = None
    executor._active_multimodal_context = None
    executor.prefill_graph = SimpleNamespace(
        select_buckets=lambda ctx, mm: None,
        eager_padded_rows=lambda ctx, mm, kwargs: None,
    )
    ctx = SimpleNamespace(
        input_num_tokens=num_tokens, forward_mode=mode, bs=1, query_shard=None
    )
    original = vars(ctx).copy()
    result = executor._run_target_forward(ctx)
    assert result["engram_hash_ids"].shape == (num_tokens, 2, 6)
    assert result["engram_token_mask"].shape == (num_tokens,)
    if num_tokens:
        assert result["engram_hash_ids"].data_ptr() == ib.ngram_hash_ids_buf.data_ptr()
    assert vars(ctx) == original


@pytest.mark.parametrize(
    ("context_len", "lengths"), [(3, [3, 3]), (4, [4, 3]), (5, [4, 3]), (8, [7])]
)
def test_autotune_passes_engram_views_and_resets_dummy_inputs(
    buffers, monkeypatch, context_len, lengths
):
    """Run the startup forward, not just its serving-path counterpart."""
    ib, runtime = buffers
    num_tokens = min(7, context_len * 2)
    bs = len(lengths)
    events = []
    metadata = []
    tuning = False
    views = ib.ngram_model_kwargs(num_tokens)
    for value in ib.ngram_model_kwargs(ib.max_num_tokens).values():
        value.fill_(1)

    @contextmanager
    def tuner(*, tune_mode, tuning_buckets, round_up):
        nonlocal tuning
        assert (tuning_buckets, round_up) == (None, None)
        if not tune_mode:
            # The decode warmup inside the tuning block only looks up.
            assert tuning
            yield
            return
        events.append("tuner-enter")
        tuning = True
        yield
        tuning = False
        events.append("tuner-exit")

    def init_metadata(**kwargs):
        assert tuning
        assert kwargs["bs"] == kwargs["num_extends"] == bs
        assert kwargs["forward_mode"] == ForwardMode.EXTEND
        assert kwargs["seq_lens"].tolist() == lengths
        assert kwargs["extend_prefix_lens"].tolist() == [0] * bs
        assert not kwargs["extend_with_prefix"]
        # An unbound fake pool exercises dummy setup without allocating KV.
        assert "block_tables" not in kwargs
        metadata.append(kwargs)
        events.append("metadata")

    def forward(ctx, input_ids, positions, **kwargs):
        assert tuning
        model_kwargs = DeepseekV41ForCausalLM.prepare_model_kwargs(
            runner.model, ctx, input_ids, kwargs
        )
        for key, view in views.items():
            actual = model_kwargs[key]
            assert actual.shape == view.shape
            assert actual.dtype == view.dtype
            assert actual.data_ptr() == view.data_ptr()
        torch.testing.assert_close(
            model_kwargs["engram_hash_ids"],
            ib.ngram_padding_hash.expand(num_tokens, -1, -1),
        )
        assert not model_kwargs["engram_token_mask"].any()
        assert input_ids.shape == (num_tokens,)
        assert input_ids.data_ptr() == ib.input_ids_buf.data_ptr()
        assert positions.data_ptr() == ib.positions_buf.data_ptr()
        assert positions.tolist() == [pos for size in lengths for pos in range(size)]
        assert ctx.attn_backend is pg.attn_backend
        assert ctx.input_num_tokens == num_tokens
        assert ctx.bs == ctx.num_extends == bs
        assert ctx.forward_mode == ForwardMode.EXTEND
        assert "engram_hash_ids" not in vars(ctx)
        assert "engram_token_mask" not in vars(ctx)
        events.append("forward")
        return SimpleNamespace(next_token_logits=None)

    class Model(nn.Module):
        def forward(self, ctx, input_ids, positions, **kwargs):
            return forward(ctx, input_ids, positions, **kwargs)

    runner = ModelRunner.__new__(ModelRunner)
    runner.model = Model()
    runner.is_generation = True
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = ib.device
    # autotune() runs its dummy forwards on the serving stream.
    executor.device_module = torch.get_device_module(ib.device)
    executor.execution_stream = executor.device_module.Stream()
    executor.config = SimpleNamespace(
        max_num_seqs=2,
        data_parallel_size=1,
        query_shard_size=1,
        chunked_prefill_size=7,
        context_len=context_len,
        physical_context_len=context_len,
        pp_size=1,
        pp_rank=0,
        world_size=1,
        world_group=(),
        global_rank=0,
        autotune_cache_key=None,
        prefill_only=False,
        decode_only_attention=False,
        disable_autotune=False,
        model_is_mrope=False,
        device=ib.device,
        disable_prefill_graph=False,
        prefill_graph_max_tokens=7,
        prefill_graph_capture_sizes=None,
    )
    executor.input_buffers = ib
    executor.runtime_states = runtime
    executor.model_runner = runner
    executor.drafter = None
    executor.full_vocab_topk = None
    executor._samples_from_vocab_shard = False
    executor.attn_backend = SimpleNamespace(
        warmup_prefill_kernels=lambda: None, warmup_decode_kernels=lambda: None
    )
    executor.draft_attn_backend = None
    pg = PrefillGraph.__new__(PrefillGraph)
    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False, device="cpu")
    pg.config = executor.config
    pg.input_buffers = ib
    pg.attn_backend = SimpleNamespace(init_forward_metadata=init_metadata)
    pg.token_to_kv_pool = SimpleNamespace(arena=SimpleNamespace(cache_group_specs=()))
    pg.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False, device="cpu")
    pg.dp_size = 1
    pg.drafter = None
    executor.token_to_kv_pool = pg.token_to_kv_pool
    executor.draft_token_to_kv_pool = None
    executor.sampling_backend = SimpleNamespace(
        warmup_sampling_offsets=lambda valid_cache_lengths: None,
        warmup_prefill_sampling=lambda logits: None,
    )
    executor.prefill_graph = pg
    executor.forward_step = SimpleNamespace(
        disable=False,
        capture_query_sizes=lambda: (),
        max_decode_bs=2,
        warmup_decode_path=lambda **kwargs: events.append(("decode", kwargs)),
    )
    monkeypatch.setattr(model_executor, "autotune", tuner)
    monkeypatch.setattr(
        model_executor,
        "set_autotune_max_num_tokens",
        lambda count: events.append(("max_tokens", count)),
    )
    monkeypatch.setattr(
        model_executor,
        "set_autotune_process_group",
        lambda group: events.append(("group", group)),
    )
    monkeypatch.setattr(
        model_executor,
        "load_autotune_cache",
        lambda path, group, rank: events.append(("load", path, group, rank)),
    )
    monkeypatch.setattr(
        model_executor,
        "save_autotune_cache",
        lambda path, group, rank: events.append(("save", path, group, rank)),
    )

    executor.autotune(keep_loaded_tactics=False)

    assert (ib.ngram_previous_tokens_buf == -1).all()
    assert not ib.ngram_token_mask_buf.any()
    assert len(metadata) == 1
    assert events == [
        ("max_tokens", num_tokens),
        ("load", None, None, 0),
        ("group", None),
        "tuner-enter",
        "metadata",
        "forward",
        ("decode", {"batch_sizes": (2,), "graph_phase": False}),
        "tuner-exit",
        ("group", None),
        ("save", None, None, 0),
    ]


def test_autotune_covers_the_draft_experts_once_per_geometry(monkeypatch):
    """The tuning prefill drives the target only; the draft's own expert
    geometry (DSpark: 128 experts) is tuned by one apply per distinct plan."""
    from tokenspeed.runtime.layers.moe.expert import MoELayer

    def moe_layer(prefix, num_experts, a2a="none", solution="flashinfer_cutlass"):
        layer = MoELayer.__new__(MoELayer)
        torch.nn.Module.__init__(layer)
        layer.prefix = prefix
        layer.hidden_size, layer.intermediate_size = 64, 32
        layer.num_experts, layer.top_k = num_experts, 3
        layer.input_dtype = torch.float16
        layer.plan = {
            "apply_kernel_name": "fake_apply",
            "a2a_backend": a2a,
            "solution": solution,
            "support_routing": False,
            "supports_precomputed_topk": True,
        }
        return layer

    class Draft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = moe_layer("draft.a", 128)
            self.b = moe_layer("draft.b", 128)  # same geometry: tuned once
            self.c = moe_layer("draft.c", 64)  # different geometry
            self.d = moe_layer("draft.d", 128, a2a="deepep")  # collective: skipped

    calls = []

    def fake_apply(plan, x, layer, router_logits, **kwargs):
        calls.append((layer.prefix, tuple(x.shape), kwargs["topk_ids"]))
        # Synthetic activations must carry the dtype the plan was signed for
        # (--dtype float16 drafts plan FP16 inputs, not BF16).
        assert x.dtype == layer.input_dtype
        return x

    monkeypatch.setattr(model_executor, "kernel_moe_apply", fake_apply)
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = torch.device("cpu")
    executor.drafter = SimpleNamespace(
        draft_model_runner=SimpleNamespace(model=Draft())
    )

    executor._autotune_draft_experts(16)

    assert [(c[0], c[1]) for c in calls] == [
        ("draft.a", (16, 64)),
        ("draft.c", (16, 64)),
    ]
    for _, _, ids in calls:
        assert ids.dtype == torch.int32
        # Distinct ids per token: FlashInfer's permutation rejects repeats.
        assert all(len(set(row.tolist())) == 3 for row in ids)


@pytest.mark.parametrize("staged", [False, True])
def test_execute_idle_forward_passes_empty_engram_views(buffers, staged, monkeypatch):
    ib, runtime = buffers
    seen = []

    def forward(ctx, input_ids, positions, **kwargs):
        assert ctx.forward_mode == ForwardMode.IDLE
        assert ctx.bs == ctx.input_num_tokens == 0
        assert input_ids.shape == positions.shape == (0,)
        for key, view in ib.ngram_model_kwargs(0).items():
            assert kwargs[key].shape == view.shape
            assert (
                kwargs[key].untyped_storage().data_ptr()
                == view.untyped_storage().data_ptr()
            )
        seen.append(ctx)

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = ib.device
    executor.device_module = torch.get_device_module(executor.device)
    executor.default_stream = executor.device_module.current_stream()
    executor.execution_stream = executor.device_module.Stream()
    executor.input_buffers = ib
    executor.runtime_states = runtime
    executor.attn_backend = SimpleNamespace()
    executor.token_to_kv_pool = SimpleNamespace()
    executor.model_runner = SimpleNamespace(forward=forward)
    executor.forward_step = SimpleNamespace(can_run=lambda bs, ctx: False)
    executor.drafter = None
    if staged:
        monkeypatch.setenv("TOKENSPEED_ENABLE_TORCH_INFERENCE_MODE", "1")
        with torch.inference_mode():
            handoff = torch.empty(1, device=ib.device)

        def replay(ctx, ids, *, buckets, model_kwargs):
            # Capture allocates the handoff; an eager break writes it on replay.
            handoff.fill_(1)
            forward(ctx, ids, ib.positions_buf[:0], **model_kwargs)

        executor.prefill_graph = SimpleNamespace(
            select_buckets=lambda ctx: (None, 16), replay=replay
        )
        executor.attn_backend.refresh_decode_metadata = Mock()
        executor.forward_step.placeholder_block_tables = lambda bs: {}
    executor.execute_idle_forward(
        DpForwardMetadata(
            prompt_logprob_ranks=frozenset(),
            global_num_tokens=[0, 4],
            global_batch_size=[0, 1],
            global_num_decodes=[0, int(not staged)],
            global_forward_mode=[
                ForwardMode.IDLE,
                ForwardMode.EXTEND if staged else ForwardMode.DECODE,
            ],
            all_decode_or_idle=not staged,
            all_extend=False,
            need_idle_forward=True,
        )
    )
    assert len(seen) == 1


def test_history_views_replay_after_batch_shrink_and_idle(buffers):
    """Engram replay reads refreshed history/masks, including padding and idle."""
    ib, runtime = buffers
    if ib.device != "cuda":
        pytest.skip("CUDA graph buffer contract")
    states = {"a": _state([10, 11, 12], [])}
    op = _op(states, ["a"], [1], [3], [0], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        hashes = ib.ngram_model_kwargs(4)["engram_hash_ids"].clone()
        history = ib.ngram_previous_tokens_buf[:4].clone()
        mask = ib.ngram_model_kwargs(4)["engram_token_mask"].clone()
    states["b"] = _state([20, 21], [])
    op = _op(states, ["b"], [1], [1], [1], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    graph.replay()
    torch.testing.assert_close(
        hashes,
        ib.ngram_hash_params.hash(ib.input_ids_buf[:4], history, mask),
        rtol=0,
        atol=0,
    )
    assert history.tolist() == [[20, -1, -1]] + [[-1] * 3] * 3
    assert mask.tolist() == [True, False, False, False]
    ib.fill_dummy_decode_buffers(batch_size=4, total_tokens=4)
    graph.replay()
    torch.testing.assert_close(
        hashes, ib.ngram_padding_hash.expand(4, -1, -1), rtol=0, atol=0
    )
    assert history.tolist() == [[-1] * 3] * 4
    assert not mask.any()


def test_the_forward_reads_a_snapshot_that_does_not_alias_request_state():
    states = {"a": _state([1, 2, 3], [])}
    op = _op(states, ["a"], [1], [1], [], [], [-1])
    snapshot = _ngram_inputs(op, states, 3)
    consumed = []

    def execute(forward_op, sampling_params_list, **kwargs):
        consumed.append(kwargs["ngram_inputs"])
        return SimpleNamespace()

    handle = DeviceHandle(
        SimpleNamespace(device="cpu", execute_forward_op=execute),
        host_cache_executor=None,
        kv_transfer=None,
        fence_l2_transfers_before_forward=False,
    )
    planned = PlannedForward(
        forward_op=op,
        sampling_params_list=[],
        dp_metadata=None,
        grammar_inputs=None,
        multimodal_context=None,
        ngram_inputs=snapshot,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=(1,),
    )
    handle._launch_forward(planned, capture_next_input_ids=False)
    # Later edits to the request's state cannot reach what the forward read.
    states["a"].prompt_input_ids.clear()
    states.clear()
    assert consumed == [NGramInputs(tokens=((3, 2, 1, -1),), positions=(2,))]


@pytest.mark.parametrize("has_engram", [False, True])
def test_weight_loader_initializes_engram_once_in_weight_region(
    monkeypatch, has_engram
):
    events = []
    tokenizer = object()

    def initialize(value):
        assert value is tokenizer
        events.append("initialize")

    model = nn.Module()
    if has_engram:
        model.initialize_engram = initialize

    @contextmanager
    def region(tag, enable_cpu_backup):
        assert (tag, enable_cpu_backup) == ("weights", True)
        events.append("enter")
        yield
        events.append("exit")

    def load(**kwargs):
        events.append("load")
        return model

    def get_tokenizer_dir(path, **kwargs):
        assert path == "configured-tokenizer"
        assert kwargs == dict(revision="revision", download_dir=None)
        events.append("tokenizer")
        return "tokenizer-dir"

    def load_tokenizer(path):
        assert path == "tokenizer-dir"
        return tokenizer

    class FixtureLoader:
        def __init__(self):
            self.checkpoint_shapes = {}

        def load_model(self, **kwargs):
            return load(**kwargs)

    monkeypatch.setattr(
        weight_loader, "get_model_loader", lambda config: FixtureLoader()
    )
    monkeypatch.setattr(weight_loader, "get_tokenizer_dir", get_tokenizer_dir)
    monkeypatch.setattr(weight_loader, "SmgTokenizer", load_tokenizer)
    monkeypatch.setattr(weight_loader, "get_available_gpu_memory", lambda *args: 1.0)
    monkeypatch.setattr(weight_loader, "set_cuda_arch", lambda: None)
    monkeypatch.setattr(weight_loader, "LoadConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(weight_loader, "DeviceConfig", lambda value: value)
    args = SimpleNamespace(
        load_format="dummy",
        download_dir=None,
        model_loader_extra_config={},
        ext_yaml=None,
        weight_loader_prefetch_checkpoints=False,
        weight_loader_prefetch_num_threads=1,
        kv_cache_dtype="bfloat16",
        tokenizer="configured-tokenizer",
        tokenizer_mode="auto",
        trust_remote_code=False,
        revision="revision",
        weight_memory_policy=None,
        model_update_draft_weights=None,
        enable_memory_saver=False,
    )
    config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]),
        tokenizer_kwargs={},
    )
    result = WeightLoader.load_model(
        model_config=config,
        server_args=args,
        device="cpu",
        gpu_id=0,
        memory_saver_adapter=SimpleNamespace(region=region),
        checkpoint_load_group=None,
        is_draft_worker=False,
    )
    assert result is model
    assert events == (
        ["enter", "load", "tokenizer", "initialize", "exit"]
        if has_engram
        else ["enter", "load", "exit"]
    )


def test_forced_single_token_resets_draft_tree_parents(buffers):
    """A row reset to its dummy tail (bootstrap override) drops its drafted tree:
    its next-round parents return to the chain; other slots keep theirs."""
    ib, _ = buffers
    runtime = _spec_runtime(ib, 4)
    runtime.init_draft_trees(4)
    runtime.init_draft_tree_q(4, num_slots=3, num_candidates=8)
    tree = torch.tensor([-1, 0, 0, 1], dtype=torch.int32, device=ib.device)
    runtime.future_parent_map[:] = tree
    # A sampled tree: its nodes name their parents' draft q.
    runtime.future_draft_q.slot[:] = torch.tensor([-1, 0, 0, 1], dtype=torch.int32)
    states = {"decode": _state([40, 41, 42], [43])}
    runtime.valid_cache_lengths[0] = 3
    runtime.future_input_map[0] = torch.tensor([43, 44, 45, 46], device=ib.device)
    op = _op(states, ["decode"], [0], [4], [], [], [43])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.force_single_token_verify_buf[0].item()
    assert runtime.future_parent_map[0].tolist() == [-1, 0, 1, 2]
    assert runtime.future_parent_map[1].tolist() == tree.tolist()
    # The dummy chain is deterministic.
    assert runtime.future_draft_q.slot[0].tolist() == [-1] * 4
    assert runtime.future_draft_q.slot[1].tolist() == [-1, 0, 0, 1]


@pytest.mark.parametrize(
    "prefix,length,image_rows",
    [
        (0, 7, [False, False, True, True, True, False, False]),
        (0, 3, [False, False, True]),
        (3, 2, [True, True]),
        (5, 2, [False, False]),
    ],
)
def test_image_mask_survives_input_clamp(buffers, prefix, length, image_rows):
    ib, runtime = buffers
    encoded = torch.ones(3, 4, device=ib.device)
    item = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(2, 4)], hash=123, encoded=encoded
    )
    item.set_pad_value()
    mm_inputs = MultimodalInputs(mm_items=[item])
    prompt = pad_input_tokens([10, 11, 5, 5, 5, 12, 13], mm_inputs)
    states = {
        "text": _state([20, 21], []),
        "image": _state(prompt, []),
        "decode": _state([30, 31], [32]),
    }
    runtime.valid_cache_lengths[3] = 2
    # Even a hash-like generated ID must not mark a decode row as an image.
    runtime.future_input_map[3] = item.pad_value
    op = _op(states, list(states), [1, 2, 3], [2, length, 1], [0, prefix], [0, 0], [-1])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    ids = ib.input_ids_buf  # Include padding rows in the mask check.
    assert ((ids >= 0) & (ids < VOCAB_SIZE)).all()
    context = MultimodalForwardContext(
        mm_inputs=[None, mm_inputs, None],
        extend_prefix_lens=[0, prefix],
        extend_seq_lens=[2, length],
        max_encoder_tokens=32,
    )

    # Exercise the real hook and scatter with small, pre-encoded image features.
    adapter = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(adapter)
    adapter.config = SimpleNamespace(image_token_id=5)
    adapter.model = nn.Module()
    adapter.model.embed_tokens = nn.Embedding.from_pretrained(
        torch.zeros(VOCAB_SIZE, 4, device=ib.device)
    )
    adapter.vision = None
    adapter.vision_embedder = MultimodalEmbedder()
    ctx = SimpleNamespace(forward_mode=ForwardMode.MIXED)
    result = adapter.prepare_model_kwargs(ctx, ids, {"multimodal_context": context})
    expected = [False] * 2 + image_rows + [False] * (ids.numel() - 2 - length)
    assert result["image_mask"].tolist() == expected
    if any(image_rows):
        torch.testing.assert_close(
            result["input_embeds"][:, 0].bool(), result["image_mask"]
        )
    else:
        assert result["input_embeds"] is None

    # The scatter releases completed encodings; restore the fixture for a second call.
    item.encoded = encoded
    explicit = torch.zeros_like(result["image_mask"])
    result = adapter.prepare_model_kwargs(
        ctx, ids, {"multimodal_context": context, "image_mask": explicit}
    )
    assert result["image_mask"] is explicit


def test_engram_token_map_must_cover_the_vocabulary():
    ib = InputBuffers(
        max_bs=1, max_num_tokens=4, state_write_padding_pool_index=1, device="cpu"
    )
    with pytest.raises(ValueError, match="fewer than the vocabulary"):
        ib.init_ngram_buffers(3, _hash_params("cpu"), VOCAB_SIZE + 1)


def test_input_only_tokens_survive_prefill_decode_and_ngram_preparation(buffers):
    ib, _ = buffers
    runtime = RuntimeStates(
        req_pool_size=5,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=64,
        output_length=1,
        device=ib.device,
    )
    runtime.init_ngram_state(3)
    states = {"a": _state([10, 100, 127, 20], [])}
    op = _op(states, ["a"], [2], [4], [0], [0], [])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.input_ids_buf[:4].tolist() == [10, 100, 127, 20]
    assert ib.ngram_previous_tokens_buf[3, :3].tolist() == [127, 100, 10]
    runtime.valid_cache_lengths[2] = 4
    runtime.future_input_map[2] = 100
    op = _op(states, ["a"], [2], [1], [], [], [-1])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.input_ids_buf[0].item() == 100
    runtime.init_draft_probs(spec_num_tokens=2, reject_threshold=2.0)
    assert runtime.draft_probs.shape == (6, 2, 64)
    runtime.warmup_admission_kernels(ib.state_write_padding_pool_index)
    op = _op(states, ["a"], [2], [1], [], [], [100])
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    assert ib.input_ids_buf[0].item() == 100


def test_chain_handoff_rejects_mismatched_draws_after_reallocation(buffers):
    ib, _ = buffers
    runtime = _spec_runtime(ib, 3)
    runtime.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    runtime.init_draft_probs(spec_num_tokens=2, reject_threshold=2.0)
    runtime.warmup_admission_kernels(ib.state_write_padding_pool_index)
    slots = torch.tensor([2], device=ib.device)
    with pytest.raises(ValueError, match="matching proposal and decode widths"):
        ib._prepare_decode_handoff(runtime, slots, [5], 0)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("draft_ids", [[5, 63], [64, 127], [-1, 999]])
def test_spec_candidates_use_output_bounds_without_narrowing_inputs(
    buffers, mixed, draft_ids
):
    ib, _ = buffers
    runtime = RuntimeStates(
        req_pool_size=5,
        input_vocab_size=VOCAB_SIZE,
        vocab_size=64,
        output_length=3,
        device=ib.device,
    )
    runtime.init_ngram_state(3)
    runtime.future_input_map[2] = torch.tensor([100, *draft_ids], device=ib.device)
    runtime.valid_cache_lengths[2] = 4
    states = {"p": _state([100, 127], []), "d": _state([1, 2, 3, 4], [])}
    op = (
        _op(states, ["p", "d"], [1, 2], [2, 3], [0], [0], [-1])
        if mixed
        else _op(states, ["d"], [2], [3], [], [], [-1])
    )
    _fill(ib, runtime, op, _ngram_inputs(op, states, 3))
    start = 2 if mixed else 0
    assert ib.input_ids_buf[start : start + 3].tolist() == [
        100,
        *[min(63, max(0, x)) for x in draft_ids],
    ]
    if mixed:
        assert ib.input_ids_buf[:2].tolist() == [100, 127]
    # The drafter-owned source is never rewritten by input preparation.
    assert runtime.future_input_map[2].tolist() == [100, *draft_ids]
