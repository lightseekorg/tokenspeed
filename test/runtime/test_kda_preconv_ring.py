"""End-to-end KDA pre-convolution ring lifecycle tests through KdaAttnBackend."""

import gc
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# CI registration and absolute test imports use the same paths as the suite.
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, suite="runtime-1gpu")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from test.runtime.conftest import KIMI_STATE_GROUPS as _STATE_GROUPS
from test.runtime.conftest import block_tables_for as _tables_for
from test.runtime.conftest import kimi_recipe as _kimi_recipe
from test.runtime.test_kimi_k3_kda_eager_commit import (
    DEV,
    _Harness,
    _logical_conv,
    _logical_state,
    _reference_round,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

D = 128
# Kimi-K3 at TP8: 69 KDA layers of 12 heads per rank, 3 * 12 * 128 channels.
K3_LAYERS, K3_TP8_CHANNELS = 69, 3 * 12 * D


def _bits(tensor):
    """The raw bits of ``tensor``, so a comparison is exact (signed zeros too)."""
    integer = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return tensor.contiguous().view(integer[tensor.element_size()])


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(_bits(actual), _bits(expected))


def _assert_same_outputs(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        _assert_same_bits(got, want)


def _pages(rpis, first=2):
    """Distinct pages per State group: the groups share page memory."""
    return {
        group: [first + index * len(rpis) + row for row in range(len(rpis))]
        for index, group in enumerate(_STATE_GROUPS)
    }


def _page_values(harness, pages, seed):
    """Random convolution taps and recurrent states for ``pages`` in every layer."""
    generator = torch.Generator().manual_seed(seed)
    values = {}
    for layer in harness.backend._state_layer_ids():
        ids = pages[harness.pool.state_group_by_layer[layer]]
        conv = harness.pool.get_component(layer, "conv_state")
        recurrent = harness.pool.get_component(layer, "recurrent_state")
        values[layer] = (
            torch.randn((len(ids), *conv.shape[1:]), generator=generator).to(
                DEV, conv.dtype
            ),
            (
                torch.randn((len(ids), *recurrent.shape[1:]), generator=generator)
                * 0.05
            ).to(DEV, recurrent.dtype),
        )
    return values


def _write_pages(harness, pages, values):
    """Write ``values`` into ``pages``, as a transfer or a restore lands them."""
    for layer, (conv, recurrent) in values.items():
        ids = pages[harness.pool.state_group_by_layer[layer]]
        harness.pool.get_component(layer, "conv_state")[ids] = conv
        harness.pool.get_component(layer, "recurrent_state")[ids] = recurrent


def _copy_pages(harness, sources, destinations):
    """Copy every layer's state from ``sources`` to ``destinations``, as an image does."""
    for layer in harness.backend._state_layer_ids():
        group = harness.pool.state_group_by_layer[layer]
        for name in ("conv_state", "recurrent_state"):
            component = harness.pool.get_component(layer, name)
            component[destinations[group]] = component[sources[group]]


def _decode_round(harness, rpis, pages, seq_lens, inputs, accepted, *, sources=None):
    """Refresh (prepare), verify every layer and commit one decode round.

    ``sources`` names each row's input page per group when it differs from
    its live page (a page move); otherwise the table's input column is 0.
    """
    tables = {
        group: np.asarray(
            [
                [0 if sources is None else sources[group][row], page]
                for row, page in enumerate(ids)
            ],
            dtype=np.int32,
        )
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


def _disable_ring(harness, rpis, pages):
    """Materialize each slot's ring taps into its live page and clear ring state."""
    backend = harness.backend
    group_starts = [0]
    page_list, slot_list = [], []
    max_group_rows = 0
    for group_id in backend._replay_group_ids:
        ids = pages.get(group_id, ())
        page_list.extend(ids)
        slot_list.extend(rpis[: len(ids)])
        max_group_rows = max(max_group_rows, len(ids))
        group_starts.append(len(page_list))
    if max_group_rows > 0:
        ring_only = backend._retained_slot_state.clone()
        ring_only[:, 0] = 0
        correction, key, decay = backend._retained_records.unbind(2)
        _, _, heads, capacity, dim = correction.shape
        conv, _ = backend._state_components(backend._state_layer_ids()[0])
        backend._batched_materialize_kernel(
            descriptors=backend._replay_descriptors,
            group_indices=backend._replay_group_indices,
            group_starts=torch.tensor(group_starts, dtype=torch.int32, device=DEV),
            pages=torch.tensor(page_list, dtype=torch.int32, device=DEV),
            record_slots=torch.tensor(slot_list, dtype=torch.int32, device=DEV),
            max_group_rows=max_group_rows,
            record_slot_count=backend._record_slot_count,
            retained_correction=correction,
            retained_key=key,
            retained_decay=decay,
            retained_slot_state=ring_only,
            draft_token_num=backend.speculative_num_draft_tokens,
            history_capacity=capacity,
            num_heads=heads,
            head_dim=dim,
            conv_state_dtype=conv.dtype,
            recurrent_state_dtype=backend._retained_state_dtype,
        )
    backend._retained_slot_state[rpis, 1] = 0


def _conv_pages(harness, pages):
    return {
        layer: harness.pool.get_component(layer, "conv_state")[
            pages[harness.pool.state_group_by_layer[layer]]
        ].clone()
        for layer in harness.backend._state_layer_ids()
    }


def _assert_same_requests(actual, expected, actual_pages, expected_pages, slots):
    """Two harnesses keep the same logical requests: windows, states, counts."""
    actual_slots, expected_slots = slots
    assert (
        actual.backend._replay_length[actual_slots].tolist()
        == expected.backend._replay_length[expected_slots].tolist()
    )
    # Records past a slot's count are rejected candidates or another
    # owner's: only the counted ones are the request's.
    counts = actual.backend._replay_length[actual_slots].flatten().tolist()
    for actual_slot, expected_slot, count in zip(
        actual_slots, expected_slots, counts, strict=True
    ):
        _assert_same_bits(
            actual.backend._retained_records[actual_slot, ..., :count, :],
            expected.backend._retained_records[expected_slot, ..., :count, :],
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


def _check_reference(harness, layer, pages, rpis, expected, *, raw_gate):
    """The round's committed window (exact) and state follow the torch reference."""
    group = harness.pool.state_group_by_layer[layer]
    state, conv = expected[layer]
    _assert_same_bits(_logical_conv(harness, layer, pages[group], rpis), conv)
    if raw_gate:
        torch.testing.assert_close(
            _logical_state(harness, layer, pages[group], rpis),
            state,
            atol=2e-6,
            rtol=2e-5,
        )


def _tracked_round(harness, tracked, inputs, accepted):
    """Advance independent per-layer torch references by one decode round."""
    from test.runtime.kda_torch_reference import (
        checked_convolution,
        kda_torch_reference,
    )

    batch = len(accepted)
    raw = inputs["mixed_qkv"].view(batch, -1, harness.conv_dim)
    rows = torch.arange(batch, device=DEV)
    counts = torch.tensor(accepted, device=DEV).clamp(min=1) - 1
    outputs, advanced = {}, {}
    for layer, (conv, state) in tracked.items():
        params = harness.params[layer]
        gate = inputs.get("g_raw")
        if gate is None:
            gate = torch.nn.functional.linear(inputs["f_a_out"], params["f_b_weight"])
        weights = dict(conv_weights=params["conv_weights"], bias=params.get("bias"))
        output, tape, windows = kda_torch_reference(
            raw,
            conv,
            state,
            inputs["beta_raw"],
            gate=gate,
            A_log=params["A_log"],
            dt_bias=params["dt_bias"],
            lower_bound=params["lower_bound"],
            convolved=checked_convolution(raw, conv, prefill=False, **weights)[0],
            **weights,
        )
        outputs[layer] = output.reshape(-1, harness.H, D)
        advanced[layer] = (windows[rows, counts], tape[rows, counts])
    return outputs, advanced


def _check_tracked(harness, pages, slots, tracked, outputs, expected_outputs):
    """Every layer's window (exact), recurrent state and outputs follow the
    tracked reference."""
    for layer, output in zip(harness.layer_ids, outputs, strict=True):
        conv, state = tracked[layer]
        ids = pages[harness.pool.state_group_by_layer[layer]]
        _assert_same_bits(_logical_conv(harness, layer, ids, slots), conv)
        torch.testing.assert_close(
            _logical_state(harness, layer, ids, slots), state, atol=2e-6, rtol=2e-5
        )
        torch.testing.assert_close(
            output.reshape_as(expected_outputs[layer]),
            expected_outputs[layer],
            atol=2e-3,
            rtol=2e-3,
        )


def _assert_dense_pages_follow(harness, pages, tracked):
    """``pages`` themselves hold the tracked windows (exact) and recurrent
    states, as a materialized request's pages must: nothing outside them
    (records, rings) is read."""
    for layer, (conv, state) in tracked.items():
        ids = pages[harness.pool.state_group_by_layer[layer]]
        _assert_same_bits(harness.pool.get_component(layer, "conv_state")[ids], conv)
        torch.testing.assert_close(
            harness.pool.get_component(layer, "recurrent_state")[ids].float(),
            state,
            atol=2e-6,
            rtol=2e-5,
        )


def _inputs(harness, batch, seed, *, raw_gate):
    inputs = harness.inputs(batch, seed)
    if raw_gate:
        # Keep the gate projection's rounding outside the state comparison;
        # a raw gate also routes the verify through the split producers.
        inputs["g_raw"] = inputs["mixed_qkv"][:, : harness.key_dim]
    return inputs


@pytest.mark.parametrize("raw_gate", [False, True], ids=["fused", "split"])
@pytest.mark.parametrize("draft_tokens", [1, 2, 4])
def test_acceptance_patterns_wrap_the_ring_like_a_reset_every_round(
    draft_tokens, raw_gate
):
    """Full, zero-clamped, and partial acceptance across ring wraps match per-round ring resets and reference."""
    steady = _Harness(draft_tokens=draft_tokens, seed=3101)
    reset = _Harness(draft_tokens=draft_tokens, seed=3101)
    reset.params = steady.params
    width = steady.width
    rows = width + 3
    rpis = [3, 1, 4]
    pages = _pages(rpis)
    values = _page_values(steady, pages, 3102)
    for harness in (steady, reset):
        _write_pages(harness, pages, values)
    untouched = _conv_pages(steady, pages)
    seq_lens = [8 + width] * len(rpis)
    heads = [3] * len(rpis)
    turns = [0] * len(rpis)
    first = steady.layer_ids[0]
    for round_index in range(2 * rows + 2):
        accepted = [width, 0, 1 + round_index % width]
        inputs = _inputs(steady, len(rpis), 3110 + round_index, raw_gate=raw_gate)
        expected_outputs, expected = _reference_round(
            steady, pages, inputs, accepted, slots=rpis, prefill=False, layers=[first]
        )
        outputs = _decode_round(steady, rpis, pages, seq_lens, inputs, accepted)
        _assert_same_outputs(
            outputs, _decode_round(reset, rpis, pages, seq_lens, inputs, accepted)
        )
        _disable_ring(reset, rpis, pages)
        takes = [max(1, take) for take in accepted]
        turns = [
            turn + (head + take) // rows
            for turn, head, take in zip(turns, heads, takes)
        ]
        heads = [(head + take) % rows for head, take in zip(heads, takes)]
        assert steady.backend._retained_slot_state[rpis, 1].tolist() == [
            h + 1 for h in heads
        ]
        _assert_same_requests(steady, reset, pages, pages, (rpis, rpis))
        _check_reference(steady, first, pages, rpis, expected, raw_gate=raw_gate)
        if raw_gate:
            torch.testing.assert_close(
                outputs[0].reshape_as(expected_outputs[0]),
                expected_outputs[0],
                atol=2e-3,
                rtol=2e-3,
            )
        seq_lens = [length + take for length, take in zip(seq_lens, takes)]
    # Every row's head went round the ring at least twice.
    assert min(turns) >= 2
    for layer, conv in untouched.items():
        _assert_same_bits(
            steady.pool.get_component(layer, "conv_state")[
                pages[steady.pool.state_group_by_layer[layer]]
            ],
            conv,
        )


@pytest.mark.parametrize("history_capacity", [4, 8], ids=["one_window", "two_windows"])
def test_records_overflow_folds_while_the_ring_keeps_its_window(history_capacity):
    """Record overflow folds recurrent records in prepare while preserving the seeded ring."""
    width = 4
    steady = _Harness(draft_tokens=width, seed=3201, history_capacity=history_capacity)
    reset = _Harness(draft_tokens=width, seed=3201, history_capacity=history_capacity)
    reset.params = steady.params
    assert steady.backend._retained_capacity == history_capacity
    rows = width + 3
    rpis = [2, 5]
    pages = _pages(rpis)
    values = _page_values(steady, pages, 3202)
    for harness in (steady, reset):
        _write_pages(harness, pages, values)
    untouched = _conv_pages(steady, pages)
    seq_lens = [16] * len(rpis)
    counts, heads, folds = [0, 0], [3, 3], 0
    first = steady.layer_ids[0]
    for round_index in range(10):
        accepted = [width, 1 + (round_index * 3) % width]
        inputs = _inputs(steady, len(rpis), 3210 + round_index, raw_gate=True)
        _, expected = _reference_round(
            steady, pages, inputs, accepted, slots=rpis, prefill=False, layers=[first]
        )
        _assert_same_outputs(
            _decode_round(steady, rpis, pages, seq_lens, inputs, accepted),
            _decode_round(reset, rpis, pages, seq_lens, inputs, accepted),
        )
        _disable_ring(reset, rpis, pages)
        overflow = [count + width > history_capacity for count in counts]
        folds += sum(overflow)
        counts = [
            (0 if over else count) + take
            for count, over, take in zip(counts, overflow, accepted)
        ]
        heads = [(head + take) % rows for head, take in zip(heads, accepted)]
        assert steady.backend._retained_slot_state[rpis].tolist() == [
            [count, head + 1] for count, head in zip(counts, heads)
        ]
        _assert_same_requests(steady, reset, pages, pages, (rpis, rpis))
        _check_reference(steady, first, pages, rpis, expected, raw_gate=True)
        for layer, conv in untouched.items():
            _assert_same_bits(
                steady.pool.get_component(layer, "conv_state")[
                    pages[steady.pool.state_group_by_layer[layer]]
                ],
                conv,
            )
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
    values = _page_values(restored, pages, 3602)
    previous_values = _page_values(restored, previous, 3603)
    for harness in (restored, stayed):
        _write_pages(harness, pages, values)
        _write_pages(harness, previous, previous_values)
        # A previous owner of the other slot decodes and leaves it seeded.
        for round_index in range(2):
            harness.round([other], previous, [9 + round_index], 3604 + round_index, [2])
    assert restored.backend._retained_slot_state[other].tolist()[1] > 0
    tracked = {
        layer: (conv.clone(), recurrent.float().clone())
        for layer, (conv, recurrent) in values.items()
    }
    seq_lens = [11]
    for round_index in range(3):
        accepted = [1 + round_index]
        inputs = _inputs(restored, 1, 3610 + round_index, raw_gate=True)
        expected_outputs, tracked = _tracked_round(restored, tracked, inputs, accepted)
        outputs = _decode_round(restored, [victim], pages, seq_lens, inputs, accepted)
        _assert_same_outputs(
            outputs,
            _decode_round(stayed, [victim], pages, seq_lens, inputs, accepted),
        )
        _check_tracked(restored, pages, [victim], tracked, outputs, expected_outputs)
        seq_lens = [seq_lens[0] + accepted[0]]
    # Six accepted updates are still records the fold must apply, and the
    # ring head (seeded at row 3) wrapped.
    assert restored.backend._retained_slot_state[victim].tolist() == [
        6,
        9 % (width + 3) + 1,
    ]
    windows = {
        layer: _logical_conv(
            restored, layer, pages[restored.pool.state_group_by_layer[layer]], [victim]
        )
        for layer in restored.backend._state_layer_ids()
    }
    folds = {
        group: torch.tensor([[ids[0], victim]], dtype=torch.int32)
        for group, ids in pages.items()
    }
    for harness in (restored, stayed):
        harness.backend.fold_deferred_state(folds, stream=torch.cuda.current_stream())
        assert harness.backend._retained_slot_state[victim].tolist() == [0, 0]
        _assert_dense_pages_follow(harness, pages, tracked)
    for layer, window in windows.items():
        group = restored.pool.state_group_by_layer[layer]
        _assert_same_bits(
            restored.pool.get_component(layer, "conv_state")[pages[group]], window
        )
    # Restore: the image lands on other pages, the request on the other execution slot.
    _copy_pages(restored, pages, image)
    restored.backend.reset_execution_workspace(
        torch.tensor([other], device=DEV), stream=torch.cuda.current_stream()
    )
    assert restored.backend._retained_slot_state[other].tolist() == [0, 0]
    _assert_dense_pages_follow(restored, image, tracked)
    for round_index in range(4):
        accepted = [width - round_index % 2]
        inputs = _inputs(restored, 1, 3620 + round_index, raw_gate=True)
        expected_outputs, tracked = _tracked_round(restored, tracked, inputs, accepted)
        outputs = _decode_round(restored, [other], image, seq_lens, inputs, accepted)
        _assert_same_outputs(
            outputs,
            _decode_round(stayed, [victim], pages, seq_lens, inputs, accepted),
        )
        _assert_same_requests(restored, stayed, image, pages, ([other], [victim]))
        _check_tracked(restored, image, [other], tracked, outputs, expected_outputs)
        seq_lens = [seq_lens[0] + accepted[0]]


def _memory_saver_kimi_pool(usable_pages):
    """The Kimi-K3 test pool on an arena whose storage the memory saver manages."""
    from test.runtime.cache_pool_test_utils import make_arena, make_pool
    from test.runtime.conftest import MLA_KV_LORA_RANK, MLA_QK_ROPE_DIM, kimi_layout

    from tokenspeed.runtime.configs.kimi_k3_config import KimiLinearConfig
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
        HybridKDATokenToKVPool,
    )

    recipe = _kimi_recipe()
    groups, layout = kimi_layout(recipe)
    plan = layout.bind(usable_pages)
    arena = make_arena(
        plan,
        DEV,
        cache_group_specs=tuple(spec for spec, _ in groups),
        enable_memory_saver=True,
    )
    _, pool = make_pool(
        HybridKDATokenToKVPool,
        plan,
        device=DEV,
        arena=arena,
        model_dtype=torch.bfloat16,
        dtype=torch.float8_e4m3fn,
        quant_method=None,
        kv_lora_rank=MLA_KV_LORA_RANK,
        qk_rope_head_dim=MLA_QK_ROPE_DIM,
        layer_num=KimiLinearConfig().num_hidden_layers,
        rank=0,
        layer_types=recipe.layer_types,
    )
    return pool


def _check_ring_lifecycle_survives_release_on_cuda():
    """Verify ring workspace and replay state survive weights release/resume with zero leaked segments."""
    pool = _memory_saver_kimi_pool(usable_pages=24)
    saver = pool.arena.memory_saver_adapter
    width = 4
    harness = _Harness(draft_tokens=width, seed=3951, pool=pool)
    backend = harness.backend
    rpis = [3, 1, 5]
    pages = _pages(rpis)
    with saver.named_region("attention_state"):
        backend._verify_scratch_grid(len(rpis), width)

    def round_(pages, seq_lens, seed, accepted):
        with saver.named_region("attention_state"):
            tables = _tables_for(
                harness.contract,
                {
                    group: np.asarray([[0, page] for page in ids], dtype=np.int32)
                    for group, ids in pages.items()
                },
                DEV,
            )
        with saver.named_region("runtime_states"):
            indices = harness.stage_rows(rpis)
            lengths = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
            inputs = harness.inputs(len(rpis), seed)
            taken = torch.tensor(accepted, dtype=torch.int32, device=DEV)
        backend.refresh_decode_metadata(
            len(rpis),
            len(rpis),
            indices,
            lengths,
            forward_mode=ForwardMode.DECODE,
            block_tables=tables,
        )
        outputs = [output.cpu() for output in harness.forward(inputs, len(rpis))]
        backend.commit_verified_state(taken, accepted_path=None)
        return outputs

    _write_pages(harness, pages, _page_values(harness, pages, 3952))
    seq_lens = [10] * len(rpis)
    for round_index in range(3):
        accepted = [width, 1 + round_index, 2]
        # Slot 1's request ends in the last round; the device sees it.
        harness.stopped[1] = round_index == 2
        round_(pages, seq_lens, 3960 + round_index, accepted)
        seq_lens = [length + take for length, take in zip(seq_lens, accepted)]
    harness.stopped[1] = False
    # Slot 5's request is aborted on the host: its new owner's reset.
    with saver.named_region("runtime_states"):
        reused = torch.tensor([5], dtype=torch.int64, device=DEV)
    backend.reset_execution_workspace(reused, stream=torch.cuda.current_stream())
    assert backend._retained_slot_state[[1, 5]].tolist() == [[0, 0], [0, 0]]
    assert backend._retained_slot_state[3, 1].item() > 0
    # New owners of slots 1 and 5 decode on their own pages.
    successors = _pages(rpis, first=11)
    following = {
        group: [ids[0], *successors[group][1:]] for group, ids in pages.items()
    }
    _write_pages(harness, successors, _page_values(harness, successors, 3970))
    seq_lens = [seq_lens[0], 30, 30]
    persistent = {
        "ring": backend._preconv_ring,
        "retained_slot_state": backend._retained_slot_state,
        "records": backend._retained_records,
        "snapshot": backend._prepared_round_state,
        "descriptors": backend._replay_descriptors.view(torch.int64),
    }
    pointers = {name: tensor.data_ptr() for name, tensor in persistent.items()}

    def host_pages():
        return {
            (layer, name): pool.get_component(layer, name)[
                following[pool.state_group_by_layer[layer]]
            ].cpu()
            for layer in backend._state_layer_ids()
            for name in ("conv_state", "recurrent_state")
        }

    snapshot = {name: tensor.cpu() for name, tensor in persistent.items()}
    page_snapshot = host_pages()
    expected = round_(following, seq_lens, 3980, [2, width, 1])
    after = (backend._preconv_ring.cpu(), backend._retained_slot_state.cpu())
    # Put back everything the round changed, so it can run again.
    for name, tensor in persistent.items():
        tensor.copy_(snapshot[name])
    for (layer, name), host in page_snapshot.items():
        pool.get_component(layer, name)[following[pool.state_group_by_layer[layer]]] = (
            host.to(DEV)
        )
    gc.collect()
    for _ in range(2):
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary_bytes = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary_bytes == 0, ordinary_bytes
        saver.resume(tag="weights")
        for name, tensor in persistent.items():
            assert tensor.data_ptr() == pointers[name]
            assert torch.equal(_bits(tensor.cpu()), _bits(snapshot[name]))
        for key, host in host_pages().items():
            assert torch.equal(_bits(host), _bits(page_snapshot[key]))
        assert backend._retained_slot_state[[1, 5]].tolist() == [[0, 0], [0, 0]]
    for got, want in zip(
        round_(following, seq_lens, 3980, [2, width, 1]), expected, strict=True
    ):
        assert torch.equal(_bits(got), _bits(want))
    assert torch.equal(_bits(backend._preconv_ring.cpu()), _bits(after[0]))
    assert torch.equal(backend._retained_slot_state.cpu(), after[1])


@pytest.mark.skipif(
    torch.version.hip is not None, reason="requires native CUDA VMM memory-saver hooks"
)
def test_release_and_resume_leave_no_stale_ring_state():
    memory_saver = pytest.importorskip("torch_memory_saver")
    # Preload hooks must be installed before CUDA initializes in the child.
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_kda_preconv_ring import "
                "_check_ring_lifecycle_survives_release_on_cuda; "
                "_check_ring_lifecycle_survives_release_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=900,
        )


def test_far_record_slots_address_rings_and_records_past_int32():
    """High execution slots past 2**31 ring/record elements match near slots bit for bit."""
    width = 4
    far = _Harness(
        draft_tokens=width, seed=4001, max_bs=1000, max_resident_requests=1000
    )
    near = _Harness(draft_tokens=width, seed=4001)
    near.params = far.params
    far_slots, near_slots = [1000, 999], [1, 2]
    for tensor in (far.backend._preconv_ring, far.backend._retained_records):
        assert min(far_slots) * tensor.stride(0) > 2**31
    pages = _pages(far_slots)
    values = _page_values(far, pages, 4002)
    for harness in (far, near):
        _write_pages(harness, pages, values)
    seq_lens = [10, 10]
    for round_index in range(8):
        accepted = [1 + round_index % width, width]
        inputs = _inputs(far, 2, 4010 + round_index, raw_gate=bool(round_index % 2))
        if round_index == 7:
            far.stopped[far_slots[0]] = True
            near.stopped[near_slots[0]] = True
        _assert_same_outputs(
            _decode_round(far, far_slots, pages, seq_lens, inputs, accepted),
            _decode_round(near, near_slots, pages, seq_lens, inputs, accepted),
        )
        assert (
            far.backend._retained_slot_state[far_slots].tolist()
            == near.backend._retained_slot_state[near_slots].tolist()
        )
        _assert_same_bits(
            far.backend._preconv_ring[far_slots], near.backend._preconv_ring[near_slots]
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


def _kernel_test_utils():
    kernel_test_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tokenspeed-kernel",
        "test",
    )
    spec = importlib.util.spec_from_file_location(
        "kda_preconv_ring_kernel_test_utils", os.path.join(kernel_test_dir, "utils.py")
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _verify_launch_class(batch, window):
    """Return the CuTe DSL verify tile-row / occupancy class for a batch size."""
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.fused_verify_window import (
        _window_value_tile_rows,
    )
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (
        _value_tile_rows,
    )

    rows = _value_tile_rows(batch, _Harness.H, window, D)
    window_rows = _window_value_tile_rows(batch, _Harness.H, window, torch.device(DEV))
    ctas = batch * _Harness.H * (D // window_rows)
    sms = torch.cuda.get_device_properties(DEV).multi_processor_count
    return rows, window_rows, ctas <= sms, ctas <= 2 * sms


@pytest.mark.skipif(
    torch.version.hip is not None,
    reason="watches the NVIDIA Triton and CuTe DSL kernels",
)
@pytest.mark.parametrize("draft_tokens", [1, 4])
def test_ring_kernels_compile_nothing_new_across_batch_sizes_and_slot_counts(
    draft_tokens,
):
    """Warming each launch class compiles zero new Triton/CuTe kernels for other batch sizes and slot counts."""
    from tokenspeed_kernel.ops.attention.kda._cute_dsl import (
        fused_verify_step,
        fused_verify_window,
        recoverssm_verify,
    )
    from tokenspeed_kernel.ops.attention.kda._triton import (
        recurrent,
        retained,
        state_pages,
    )

    utils = _kernel_test_utils()
    # Every KDA Triton kernel of the decode path: the ring and record
    # kernels, the verify convolution producer and the state page planners.
    kernels = tuple(
        {
            id(value): value
            for module in (retained, recurrent, state_pages)
            for value in vars(module).values()
            # Triton JIT functions, whichever Triton build defines them.
            if hasattr(value, "_do_compile") and hasattr(value, "device_caches")
        }.values()
    )
    assert retained.retained_batched_commit_kernel in kernels
    assert recurrent.fused_kda_verify_conv_update_kernel in kernels
    max_bs = 16
    classes = {}
    for batch in range(1, max_bs + 1):
        classes.setdefault(_verify_launch_class(batch, draft_tokens), []).append(batch)
    warmed = [sizes[0] for sizes in classes.values()]
    unseen = [batch for sizes in classes.values() for batch in sizes[1:]]
    # Most batch sizes are unseen, odd and even ones, in several classes.
    assert len(unseen) >= max_bs // 2 and {batch % 2 for batch in unseen} == {0, 1}
    assert sum(len(sizes) > 1 for sizes in classes.values()) >= 2

    def serve(harness, slots, batches):
        width = harness.width
        for batch in batches:
            rpis = slots[:batch]
            pages = _pages(rpis)
            seq_lens = [9] * batch
            for round_index, raw_gate in enumerate((False, True)):
                # The second round ends the last request.
                harness.stopped[rpis[-1]] = round_index == 1
                accepted = [1 + (row + round_index) % width for row in range(batch)]
                inputs = _inputs(harness, batch, 4100 + batch, raw_gate=raw_gate)
                _decode_round(harness, rpis, pages, seq_lens, inputs, accepted)
                seq_lens = [length + take for length, take in zip(seq_lens, accepted)]
            harness.stopped[rpis[-1]] = False
            if batch > 1:
                harness.backend.fold_deferred_state(
                    {
                        group: torch.tensor(
                            list(zip(ids[:-1], rpis[:-1], strict=True)),
                            dtype=torch.int32,
                        )
                        for group, ids in pages.items()
                    },
                    stream=torch.cuda.current_stream(),
                )

    # Binaries an earlier test compiled must not stand in for the warmup's.
    for kernel in kernels:
        kernel.device_caches.clear()
    for module in (fused_verify_step, fused_verify_window, recoverssm_verify):
        module._compile.cache_clear()
    warm = _Harness(
        draft_tokens=draft_tokens,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        usable_pages=96,
    )
    serve(warm, [3, 1, 8, 2, 16, 7, 4, 11, 6, 5, 14, 9, 10, 12, 13, 15], warmed)
    torch.cuda.synchronize()
    with utils.assert_no_triton_compile(*kernels), utils.assert_no_cute_compile():
        other = _Harness(
            draft_tokens=draft_tokens,
            max_bs=23,
            max_resident_requests=23,
            usable_pages=96,
        )
        serve(
            other,
            [23, 9, 1, 17, 5, 21, 12, 2, 13, 19, 6, 22, 11, 18, 3, 20],
            unseen,
        )
        torch.cuda.synchronize()
