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

"""End-to-end KDA pre-convolution ring lifecycle tests through KdaAttnBackend."""

import os
import sys

import numpy as np
import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from test.runtime.conftest import KIMI_STATE_GROUPS as _STATE_GROUPS
from test.runtime.conftest import block_tables_for as _tables_for
from test.runtime.test_kimi_k3_kda_eager_commit import (
    DEV,
    _Harness,
    _logical_conv,
    _logical_state,
    _reference_round,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode


def _bits(tensor):
    integer = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return tensor.contiguous().view(integer[tensor.element_size()])


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(_bits(actual), _bits(expected))


def _pages(rpis, first=2):
    """Distinct pages per State group: the groups share page memory."""
    return {
        group: [first + index * len(rpis) + row for row in range(len(rpis))]
        for index, group in enumerate(_STATE_GROUPS)
    }


def _init_pages(harnesses, pages, seed):
    """Populate matching random conv_state and recurrent_state on every harness."""
    ref = harnesses[0]
    gen = torch.Generator().manual_seed(seed)
    for layer in ref.backend._state_layer_ids():
        ids = pages[ref.pool.state_group_by_layer[layer]]
        conv_ref = ref.pool.get_component(layer, "conv_state")
        rec_ref = ref.pool.get_component(layer, "recurrent_state")
        conv = torch.randn((len(ids), *conv_ref.shape[1:]), generator=gen).to(
            DEV, conv_ref.dtype
        )
        rec = (torch.randn((len(ids), *rec_ref.shape[1:]), generator=gen) * 0.05).to(
            DEV, rec_ref.dtype
        )
        for harness in harnesses:
            harness.pool.get_component(layer, "conv_state")[ids] = conv
            harness.pool.get_component(layer, "recurrent_state")[ids] = rec


def _conv_snapshot(harness, pages):
    return {
        layer: harness.pool.get_component(layer, "conv_state")[
            pages[harness.pool.state_group_by_layer[layer]]
        ].clone()
        for layer in harness.backend._state_layer_ids()
    }


def _assert_conv_unchanged(harness, pages, snapshot):
    for layer, conv in snapshot.items():
        ids = pages[harness.pool.state_group_by_layer[layer]]
        _assert_same_bits(harness.pool.get_component(layer, "conv_state")[ids], conv)


def _decode_round(harness, rpis, pages, seq_lens, inputs, accepted):
    """Refresh (prepare), verify every layer, and commit one decode round."""
    tables = {
        group: np.asarray([[0, page] for page in ids], dtype=np.int32)
        for group, ids in pages.items()
    }
    batch = len(rpis)
    harness.backend.refresh_decode_metadata(
        batch,
        batch,
        harness.stage_rows(rpis),
        torch.tensor(seq_lens, dtype=torch.int32, device=DEV),
        forward_mode=ForwardMode.DECODE,
        block_tables=_tables_for(harness.contract, tables, DEV),
    )
    outputs = harness.forward(inputs, batch)
    harness.backend.commit_verified_state(
        torch.tensor(accepted, dtype=torch.int32, device=DEV), accepted_path=None
    )
    return outputs


def _inputs(harness, batch, seed, *, raw_gate):
    inputs = harness.inputs(batch, seed)
    if raw_gate:
        inputs["g_raw"] = inputs["mixed_qkv"][:, : harness.key_dim]
    return inputs


def _check_reference(
    harness, pages, rpis, outputs, expected_outputs, expected, *, raw_gate
):
    for idx, (layer, (state, conv)) in enumerate(expected.items()):
        ids = pages[harness.pool.state_group_by_layer[layer]]
        _assert_same_bits(_logical_conv(harness, layer, ids, rpis), conv)
        if raw_gate:
            torch.testing.assert_close(
                _logical_state(harness, layer, ids, rpis),
                state,
                atol=2e-6,
                rtol=2e-5,
            )
            torch.testing.assert_close(
                outputs[idx].reshape_as(expected_outputs[idx]),
                expected_outputs[idx],
                atol=2e-3,
                rtol=2e-3,
            )


def _assert_same_requests(actual, expected, actual_pages, expected_pages, slots):
    actual_slots, expected_slots = slots
    assert (
        actual.backend._replay_length[actual_slots].tolist()
        == expected.backend._replay_length[expected_slots].tolist()
    )
    counts = actual.backend._replay_length[actual_slots].flatten().tolist()
    for a_slot, e_slot, count in zip(actual_slots, expected_slots, counts, strict=True):
        _assert_same_bits(
            actual.backend._retained_records[a_slot, ..., :count, :],
            expected.backend._retained_records[e_slot, ..., :count, :],
        )
    for layer in actual.backend._state_layer_ids():
        group = actual.pool.state_group_by_layer[layer]
        _assert_same_bits(
            _logical_conv(actual, layer, actual_pages[group], actual_slots),
            _logical_conv(expected, layer, expected_pages[group], expected_slots),
        )
        _assert_same_bits(
            actual.pool.get_component(layer, "recurrent_state")[actual_pages[group]],
            expected.pool.get_component(layer, "recurrent_state")[
                expected_pages[group]
            ],
        )


@pytest.mark.parametrize("raw_gate", [False, True], ids=["fused", "split"])
@pytest.mark.parametrize("draft_tokens", [1, 2, 4])
def test_acceptance_patterns_wrap_the_ring_like_a_reset_every_round(
    draft_tokens, raw_gate
):
    """Full, zero-clamped, and partial acceptance across ring wraps match reference while page conv_state stays untouched."""
    harness = _Harness(draft_tokens=draft_tokens, seed=3101)
    width, rows = harness.width, harness.width + 3
    rpis = [3, 1, 4]
    pages = _pages(rpis)
    _init_pages([harness], pages, 3102)
    untouched = _conv_snapshot(harness, pages)
    seq_lens = [8 + width] * len(rpis)
    heads, turns = [3] * len(rpis), [0] * len(rpis)
    first = harness.layer_ids[0]
    for round_index in range(2 * rows + 2):
        accepted = [width, 0, 1 + round_index % width]
        inputs = _inputs(harness, len(rpis), 3110 + round_index, raw_gate=raw_gate)
        expected_outputs, expected = _reference_round(
            harness, pages, inputs, accepted, slots=rpis, prefill=False, layers=[first]
        )
        outputs = _decode_round(harness, rpis, pages, seq_lens, inputs, accepted)
        takes = [max(1, take) for take in accepted]
        turns = [
            turn + (head + take) // rows
            for turn, head, take in zip(turns, heads, takes)
        ]
        heads = [(head + take) % rows for head, take in zip(heads, takes)]
        assert harness.backend._retained_slot_state[rpis, 1].tolist() == [
            h + 1 for h in heads
        ]
        _check_reference(
            harness, pages, rpis, outputs, expected_outputs, expected, raw_gate=raw_gate
        )
        seq_lens = [length + take for length, take in zip(seq_lens, takes)]
    assert min(turns) >= 2
    _assert_conv_unchanged(harness, pages, untouched)


@pytest.mark.parametrize("history_capacity", [4, 8], ids=["one_window", "two_windows"])
def test_records_overflow_folds_while_the_ring_keeps_its_window(history_capacity):
    """Record overflow folds recurrent records in prepare while preserving the seeded ring."""
    width = 4
    harness = _Harness(draft_tokens=width, seed=3201, history_capacity=history_capacity)
    assert harness.backend._retained_capacity == history_capacity
    rows = width + 3
    rpis = [2, 5]
    pages = _pages(rpis)
    _init_pages([harness], pages, 3202)
    untouched = _conv_snapshot(harness, pages)
    seq_lens = [16] * len(rpis)
    counts, heads, folds = [0, 0], [3, 3], 0
    first = harness.layer_ids[0]
    for round_index in range(10):
        accepted = [width, 1 + (round_index * 3) % width]
        inputs = _inputs(harness, len(rpis), 3210 + round_index, raw_gate=True)
        expected_outputs, expected = _reference_round(
            harness, pages, inputs, accepted, slots=rpis, prefill=False, layers=[first]
        )
        outputs = _decode_round(harness, rpis, pages, seq_lens, inputs, accepted)
        overflow = [count + width > history_capacity for count in counts]
        folds += sum(overflow)
        counts = [
            (0 if over else count) + take
            for count, over, take in zip(counts, overflow, accepted)
        ]
        heads = [(head + take) % rows for head, take in zip(heads, accepted)]
        assert harness.backend._retained_slot_state[rpis].tolist() == [
            [count, head + 1] for count, head in zip(counts, heads)
        ]
        _check_reference(
            harness, pages, rpis, outputs, expected_outputs, expected, raw_gate=True
        )
        _assert_conv_unchanged(harness, pages, untouched)
        seq_lens = [length + take for length, take in zip(seq_lens, accepted)]
    assert folds >= 4


def test_a_retracted_request_restored_on_another_slot_reseeds_from_its_image():
    """Retraction folds records and ring taps into the page; restoring onto another slot reseeds cleanly."""
    width = 4
    restored = _Harness(draft_tokens=width, seed=3601)
    stayed = _Harness(draft_tokens=width, seed=3601)
    stayed.params = restored.params
    victim, other = 3, 6
    pages = _pages([victim])
    image = _pages([victim], first=12)
    previous = _pages([other], first=20)
    _init_pages([restored, stayed], pages, 3602)
    _init_pages([restored, stayed], previous, 3603)
    for harness in (restored, stayed):
        for round_index in range(2):
            harness.round([other], previous, [9 + round_index], 3604 + round_index, [2])
    assert restored.backend._retained_slot_state[other, 1].item() > 0

    seq_lens = [11]
    for round_index in range(3):
        accepted = [1 + round_index]
        inputs = _inputs(restored, 1, 3610 + round_index, raw_gate=True)
        expected_outputs, expected = _reference_round(
            restored, pages, inputs, accepted, slots=[victim], prefill=False
        )
        outputs = _decode_round(restored, [victim], pages, seq_lens, inputs, accepted)
        stayed_outputs = _decode_round(
            stayed, [victim], pages, seq_lens, inputs, accepted
        )
        for got, want in zip(outputs, stayed_outputs, strict=True):
            _assert_same_bits(got, want)
        _check_reference(
            restored,
            pages,
            [victim],
            outputs,
            expected_outputs,
            expected,
            raw_gate=True,
        )
        seq_lens = [seq_lens[0] + accepted[0]]
    assert restored.backend._retained_slot_state[victim].tolist() == [
        6,
        9 % (width + 3) + 1,
    ]

    folds = {
        group: torch.tensor([[ids[0], victim]], dtype=torch.int32)
        for group, ids in pages.items()
    }
    for harness in (restored, stayed):
        harness.backend.fold_deferred_state(folds, stream=torch.cuda.current_stream())
        assert harness.backend._retained_slot_state[victim].tolist() == [0, 0]
    for layer, (state, conv) in expected.items():
        ids = pages[restored.pool.state_group_by_layer[layer]]
        _assert_same_bits(restored.pool.get_component(layer, "conv_state")[ids], conv)
        torch.testing.assert_close(
            restored.pool.get_component(layer, "recurrent_state")[ids].float(),
            state,
            atol=2e-6,
            rtol=2e-5,
        )

    for layer in restored.backend._state_layer_ids():
        group = restored.pool.state_group_by_layer[layer]
        for name in ("conv_state", "recurrent_state"):
            comp = restored.pool.get_component(layer, name)
            comp[image[group]] = comp[pages[group]]
    restored.backend.reset_execution_workspace(
        torch.tensor([other], device=DEV), stream=torch.cuda.current_stream()
    )
    assert restored.backend._retained_slot_state[other].tolist() == [0, 0]
    for round_index in range(4):
        accepted = [width - round_index % 2]
        inputs = _inputs(restored, 1, 3620 + round_index, raw_gate=True)
        expected_outputs, expected = _reference_round(
            restored, image, inputs, accepted, slots=[other], prefill=False
        )
        outputs = _decode_round(restored, [other], image, seq_lens, inputs, accepted)
        stayed_outputs = _decode_round(
            stayed, [victim], pages, seq_lens, inputs, accepted
        )
        for got, want in zip(outputs, stayed_outputs, strict=True):
            _assert_same_bits(got, want)
        _assert_same_requests(restored, stayed, image, pages, ([other], [victim]))
        _check_reference(
            restored, image, [other], outputs, expected_outputs, expected, raw_gate=True
        )
        seq_lens = [seq_lens[0] + accepted[0]]


def test_far_record_slots_address_rings_and_records_past_int32():
    """High execution slots past 2**31 ring/record elements match near slots bit for bit."""
    width = 4
    far = _Harness(
        draft_tokens=width, seed=4001, max_bs=1000, max_resident_requests=1000
    )
    near = _Harness(draft_tokens=width, seed=4001)
    near.params = far.params
    far_slots, near_slots = [1000, 999], [1, 2]
    for tensor in (far.backend._qkv_ring, far.backend._retained_records):
        assert min(far_slots) * tensor.stride(0) > 2**31
    pages = _pages(far_slots)
    _init_pages([far, near], pages, 4002)
    seq_lens = [10, 10]
    for round_index in range(8):
        accepted = [1 + round_index % width, width]
        inputs = _inputs(far, 2, 4010 + round_index, raw_gate=bool(round_index % 2))
        if round_index == 7:
            far.stopped[far_slots[0]] = True
            near.stopped[near_slots[0]] = True
        for got, want in zip(
            _decode_round(far, far_slots, pages, seq_lens, inputs, accepted),
            _decode_round(near, near_slots, pages, seq_lens, inputs, accepted),
            strict=True,
        ):
            _assert_same_bits(got, want)
        assert (
            far.backend._retained_slot_state[far_slots].tolist()
            == near.backend._retained_slot_state[near_slots].tolist()
        )
        _assert_same_bits(
            far.backend._qkv_ring[far_slots], near.backend._qkv_ring[near_slots]
        )
        _assert_same_requests(far, near, pages, pages, (far_slots, near_slots))
        seq_lens = [length + take for length, take in zip(seq_lens, accepted)]
    for harness, slots in ((far, far_slots), (near, near_slots)):
        harness.backend.fold_deferred_state(
            {
                group: torch.tensor([[ids[1], slots[1]]], dtype=torch.int32)
                for group, ids in pages.items()
            },
            stream=torch.cuda.current_stream(),
        )
    assert far.backend._retained_slot_state[far_slots].tolist() == [[0, 0], [0, 0]]
    for layer in far.backend._state_layer_ids():
        ids = pages[far.pool.state_group_by_layer[layer]]
        for name in ("conv_state", "recurrent_state"):
            _assert_same_bits(
                far.pool.get_component(layer, name)[ids],
                near.pool.get_component(layer, name)[ids],
            )
