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

import os
import sys

import pytest
import tokenspeed_engine.scheduler as ts
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.engine.scheduler_utils import make_config
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import StopCriteria
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    CacheBatchMetadata,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    CacheRuntimeContract,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

register_cuda_ci(est_time=10, suite="runtime-1gpu")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rows", [[], [2], [1, 3]])
def test_reset_states_preserves_unselected_rows(device, rows):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    states = RuntimeStates(4, 32, 32, 2, device)
    states.valid_cache_lengths.fill_(7)
    states.spec_candidates_ready.fill_(True)
    states.future_input_map.fill_(11)
    indices = torch.tensor(rows, dtype=torch.int64, device=device)
    lengths = torch.full((len(rows),), 100, dtype=torch.int32, device=device)

    states.reset_states(indices, lengths)

    assert states.valid_cache_lengths.tolist() == [
        100 if i in rows else 7 for i in range(5)
    ]
    assert states.spec_candidates_ready.tolist() == [i not in rows for i in range(5)]
    assert states.future_input_map.tolist() == [[11, 11]] * 5


def test_draft_probs_start_as_sentinel_with_a_zero_bonus_slot():
    states = RuntimeStates(4, 32, 32, 3, "cpu")
    assert states.draft_probs is None
    # reset_draft_probs is a no-op until the buffer exists.
    states.reset_draft_probs(torch.tensor([1], dtype=torch.int64))

    states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    probs = states.draft_probs
    assert probs.shape == (5, 3, 32) and probs.dtype == torch.float32
    assert states.draft_probs_sentinel == 3.0
    # Step slots 0..N-2 hold the sentinel; the bonus slot is never read.
    assert torch.equal(probs[:, :-1], torch.full((5, 2, 32), 3.0))
    assert torch.equal(probs[:, -1], torch.zeros(5, 32))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_point_proposals_keep_ownership_and_export_full_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    states = RuntimeStates(5, 32, 32, 3, device)
    states.init_point_proposals(3)
    slots = torch.tensor([2, 1], device=device)
    windows = torch.tensor([[3, 7, 12], [4, 0, 31]], device=device, dtype=torch.int32)
    states.publish_draft_window(slots, windows, proposed=True)
    assert states.draft_probs is None
    rows = states.bootstrap_draft_probs(slots)
    expected = torch.nn.functional.one_hot(windows[:, 1:].long(), 32).float()
    assert torch.equal(rows, expected)
    assert not states.invalid_draft_rows(slots, windows[:, 1:]).any()
    states.future_input_map[2, 1] = 8
    assert states.invalid_draft_rows(
        slots, states.future_input_map[slots, 1:]
    ).tolist() == [True, False]
    assert states.bootstrap_draft_probs(slots)[0, 0, 8] == 0
    states.consume_draft_samples(slots)
    assert states.invalid_draft_rows(slots, windows[:, 1:]).all()
    states.reset_states(slots, torch.zeros_like(slots, dtype=torch.int32))
    assert not states.spec_candidates_ready[slots].any()
    assert states.invalid_draft_rows(slots, windows[:, 1:]).all()
    states.publish_draft_window(slots, windows, proposed=False)
    assert not states.spec_candidates_ready[slots].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_point_landing_requires_full_one_hot_rows():
    states = RuntimeStates(5, 32, 32, 3, "cuda")
    states.init_point_proposals(3)
    rows = torch.nn.functional.one_hot(torch.tensor([7, 12]), 32).float()
    ids = [3, 7, 12]
    with pytest.raises(ValueError, match="recorded draft probabilities"):
        states.write_remote_spec_candidate_ids(2, ids, None)
    states.write_remote_spec_candidate_ids(1, ids, rows.numpy().tobytes())
    states.write_remote_spec_candidate_ids(2, ids, rows.numpy().tobytes())
    assert torch.equal(
        states.bootstrap_draft_probs(torch.tensor([2], device="cuda"))[0].cpu(), rows
    )
    # Include a normalized stochastic row alongside malformed distributions.
    for selected, extra in ((0.5, 0), (1, 0.5), (float("nan"), 0), (0.5, 0.5)):
        bad = rows.clone()
        bad[0, 7], bad[0, 9] = selected, extra
        states.future_input_map[2].fill_(1234)
        states.write_remote_spec_candidate_ids(2, ids, bad.numpy().tobytes())
        assert states.future_input_map[1:3].tolist() == [ids, [0, 0, 0]]
        assert states.draft_sample_ids[1:3].tolist() == [ids[1:], [-2, -2]]
        assert states.spec_candidates_ready[1:3].tolist() == [True, False]
        slots = torch.tensor([1, 2], device="cuda")
        assert states.invalid_draft_rows(
            slots, states.future_input_map[slots, 1:]
        ).tolist() == [False, True]


def test_draft_tree_parents_are_declared_at_construction():
    # A PD decode destination writes its bootstrap token through
    # write_decode_input_ids, which reads future_parent_map, before any reset
    # or drafter has touched the slot: the fields exist from construction.
    states = RuntimeStates(4, 32, 32, 3, "cpu")
    assert states.chain_parents is None
    assert states.future_parent_map is None

    states.init_draft_trees(num_nodes=3)
    assert torch.equal(
        states.chain_parents, torch.tensor([-1, 0, 1], dtype=torch.int32)
    )
    assert states.future_parent_map.shape == (5, 3)
    assert torch.equal(states.future_parent_map, states.chain_parents.repeat(5, 1))


def _recorded_states() -> RuntimeStates:
    states = RuntimeStates(4, 32, 32, 3, "cpu")
    states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    # Pretend the drafter recorded every slot's two steps.
    states.draft_probs[:, :-1] = 0.25
    return states


def test_verifier_owned_proposals_are_local_to_the_request_slot():
    states = RuntimeStates(4, 32, 32, 3, "cpu")
    states.context_only_prefill = True
    states.init_draft_sample_ids(3)
    slots = torch.tensor([3, 1])
    ids = torch.tensor([[7, 9], [7, 9]], dtype=torch.int32)
    masses = torch.zeros(5, 2, 32)
    masses[slots[:, None], torch.arange(2), ids.long()] = 1.0
    states.local_draft_mass = lambda rows, tokens: masses[
        rows[:, None], torch.arange(2), tokens.long()
    ]
    states.record_draft_samples(slots, ids, step=0)
    assert not states.invalid_draft_rows(slots, ids).any()
    masses[1, 1, 9] = float("nan")
    assert states.invalid_draft_rows(slots, ids).tolist() == [False, True]
    with pytest.raises(ValueError, match="local proposal pool"):
        states.write_remote_spec_candidate_ids(3, [5, 7, 9], bytes(2 * 32 * 4))
    assert not states.spec_candidates_ready[3]
    assert torch.equal(states.draft_sample_ids[slots], ids)


def test_reset_states_restores_the_sentinel_rows_only():
    states = _recorded_states()
    probs = states.draft_probs

    states.reset_states(
        torch.tensor([1, 3], dtype=torch.int64),
        torch.tensor([10, 20], dtype=torch.int32),
    )
    for slot in range(5):
        expected = 3.0 if slot in (1, 3) else 0.25
        assert torch.equal(probs[slot, :-1], torch.full((2, 32), expected))
    assert torch.equal(probs[:, -1], torch.zeros(5, 32))


@pytest.mark.parametrize("payload", [None, bytes(2 * 32 * 4 - 1)])
def test_incomplete_remote_proposals_do_not_publish_reused_slot(payload):
    states = _recorded_states()
    states.future_input_map.fill_(11)
    states.spec_candidates_ready.fill_(True)
    states.reset_states(
        torch.tensor([2], dtype=torch.int64), torch.tensor([40], dtype=torch.int32)
    )
    before = states.draft_probs.clone()
    with pytest.raises(ValueError, match="draft probabilities"):
        states.write_remote_spec_candidate_ids(2, [5, 6, 7], payload)
    assert states.spec_candidates_ready.tolist() == [True, True, False, True, True]
    assert states.future_input_map[2].tolist() == [11, 11, 11]
    assert torch.equal(states.draft_probs, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reset_states_does_not_synchronize_cuda():
    states = RuntimeStates(4, 32, 32, 2, "cuda")
    indices = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    lengths = torch.tensor([128, 256], dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        states.reset_states(indices, lengths)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    torch.cuda.synchronize()
    assert states.valid_cache_lengths.tolist() == [0, 128, 0, 256, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,dense", [(1, False), (3, False), (3, True)])
def test_remote_candidate_landing_does_not_synchronize_cuda(width, dense):
    states = RuntimeStates(4, 32, 32, width, "cuda")
    candidates = [5, 6, 7][:width]
    payload = None
    if dense:
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
        q = torch.arange(64, dtype=torch.float32).reshape(2, 32).softmax(-1)
        payload = q.numpy().astype("<f4", copy=False).tobytes()
    torch.cuda.synchronize()
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        states.write_remote_spec_candidate_ids(2, candidates, payload)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)
    torch.cuda.synchronize()
    assert states.future_input_map[2].tolist() == candidates
    assert states.spec_candidates_ready.tolist() == [i == 2 for i in range(5)]
    if dense:
        expected = torch.full((5, width, 32), 3.0)
        expected[:, -1] = 0
        expected[2, :-1] = q
        assert torch.equal(states.draft_probs.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("start", [0, 16])
def test_remote_draft_shard_reads_its_columns_from_every_full_row(start):
    states = RuntimeStates(4, 32, 32, 3, "cuda")
    states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0, shard=(start, 16))
    q = torch.arange(1, 65, dtype=torch.float32).view(2, 32)
    q /= q.sum(-1, keepdim=True)
    local = q[:, start : start + 16]
    with pytest.raises(ValueError, match="byte length"):
        states.write_remote_spec_candidate_ids(2, [5, 6, 23], local.numpy().tobytes())
    assert not states.spec_candidates_ready[2]
    states.write_remote_spec_candidate_ids(2, [5, 6, 23], q.numpy().tobytes())
    assert states.spec_candidates_ready[2]
    assert torch.equal(
        states.draft_probs[2, :-1].cpu().view(torch.int32), local.view(torch.int32)
    )
    assert not states.draft_probs[2, -1].count_nonzero()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires the NVIDIA rejection sampler",
)
def test_remote_draft_distribution_preserves_first_verify():
    from tokenspeed_kernel.ops.sampling.cuda import (
        chain_speculative_sampling_target_only,
    )

    states = RuntimeStates(2, 32, 32, 3, "cuda")
    states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    q = torch.zeros(2, 32)
    q[0, 6], q[1, 7] = 1, 1
    p = torch.zeros(1, 3, 32, device="cuda")
    p[0, 0, [0, 6]] = 0.5
    p[0, 1, 7] = 1
    p[0, 2, 8] = 1

    def verify(slot):
        predicts = torch.full((3,), -1, dtype=torch.int32, device="cuda")
        accept = torch.full((1, 3), -1, dtype=torch.int32, device="cuda")
        lengths = torch.empty(1, dtype=torch.int32, device="cuda")
        chain_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept,
            accept_token_num=lengths,
            candidates=states.future_input_map[slot : slot + 1],
            uniform_samples=torch.full((1, 3), 0.25, device="cuda"),
            uniform_samples_for_final_sampling=torch.full((1,), 0.25, device="cuda"),
            target_probs=p,
            draft_probs=states.draft_probs,
            draft_pool_indices=torch.tensor([slot], device="cuda", dtype=torch.int32),
            use_draft_prob=True,
            reject_draft_prob_threshold=2.0,
            enable_pdl=False,
        )
        return lengths.item(), predicts.tolist()

    states.write_remote_spec_candidate_ids(1, [5, 6, 7], q.numpy().tobytes())
    assert verify(1) == (2, [6, 7, 8])

    # Accept 6, reject 7 and resample from the residual, not the full target.
    p[0, 1].zero_()
    p[0, 1, [1, 7, 9]] = torch.tensor([0.5, 0.0625, 0.4375], device="cuda")
    q[1].zero_()
    q[1, [1, 7]] = 0.5
    states.write_remote_spec_candidate_ids(1, [5, 6, 7], q.numpy().tobytes())
    assert verify(1) == (1, [6, 9, -1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reset_states_graph_replay_uses_current_inputs():
    states = RuntimeStates(4, 32, 32, 2, "cuda")
    indices = torch.tensor([1, 3], dtype=torch.int64, device="cuda")
    lengths = torch.tensor([128, 256], dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        states.reset_states(indices, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph, stream=stream):
        states.reset_states(indices, lengths)

    for offset in (0, 1):
        indices.copy_(torch.tensor([1 + offset, 3 + offset], device="cuda"))
        lengths.fill_(512 + offset)
        states.valid_cache_lengths.zero_()
        states.spec_candidates_ready.fill_(True)
        graph.replay()
        selected = (1 + offset, 3 + offset)
        assert states.valid_cache_lengths.tolist() == [
            512 + offset if i in selected else 0 for i in range(5)
        ]
        assert states.spec_candidates_ready.tolist() == [
            i not in selected for i in range(5)
        ]


# A history group between two state groups: the bridge packs the state groups last.
_GROUP_KINDS = (("conv_a", "state"), ("history", "full_history"), ("conv_b", "state"))
_STATE_GROUPS = ("conv_a", "conv_b")
_PAGES = 17


def _scheduled_batch():
    """Two prompts' first forward, as the scheduler plans it."""
    kinds = {"state": ts.AttnKind.State, "full_history": ts.AttnKind.Full}
    config = make_config(
        prefix_cache_evict_policy="lru",
        prefix_cache_gds_prefill_cost=None,
        prefix_cache_gds_disk_block_costs=(),
        evict_host_tail_checkpoints_first=False,
        num_device_pages=_PAGES,
        max_scheduled_tokens=64,
        max_batch_size=2,
        max_resident_requests=2,
        prefix_granularity=4,
        num_host_pages=0,
        disable_l2_cache=True,
        enable_l3_storage=False,
        role="fused",
        num_snapshot_pages=1,
        host_group_packing=(),
        max_retracted_requests=0,
        host_write_policy="write_through",
        host_store_hold_max_plans=None,
        host_store_hold_max_blocks=None,
        prefill_decode_interval=0,
        prefill_decode_min_interval=0,
        max_consecutive_prefill_rounds=0,
        prefill_interval_min_decoding=0,
        storage_config=None,
        enable_kv_cache_events=False,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
        disable_prefix_cache=True,
        cache_groups=[
            ts.CacheGroupConfig(
                group_id=group_id,
                block_granularity=0 if kind == "state" else 4,
                total_pages=_PAGES,
                attn_kind=kinds[kind],
            )
            for group_id, kind in _GROUP_KINDS
        ],
        enable_mixed_prefill_decode=False,
        prefix_replay_tokens=0,
        num_disk_pages=0,
        disk_config=None,
    )
    scheduler = ts.Scheduler(config)
    for i in range(2):
        request = ts.RequestSpec()
        request.request_id = f"r{i}"
        request.tokens = list(range(6 + i))
        request.max_new_tokens = 2
        scheduler.submit_requests([request])
    (batch,) = scheduler.next_execution_plan().forward
    assert len(batch.request_ids) == 2
    return batch


def _contract() -> CacheRuntimeContract:
    specs = tuple(
        CacheGroupSpec(
            group_id=group_id,
            attn_kind=kind,
            rows_per_page=None if kind == "state" else 4,
            entry_stride_tokens=None if kind == "state" else 1,
            replayable=False,
        )
        for group_id, kind in _GROUP_KINDS
    )
    return CacheRuntimeContract(
        prefix_granularity=4,
        num_lcm_blocks=_PAGES - 1,
        token_capacity=(_PAGES - 1) * 4,
        group_specs=specs,
        group_page_counts={spec.group_id: _PAGES for spec in specs},
        group_packing={spec.group_id: 1 for spec in specs},
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layout", ["bridge", "separate"])
def test_masked_state_tables_pads_only_the_stopped_rows_of_state_groups(device, layout):
    """A stopped request's rows read -1 in every state group; live rows and
    the history group keep their blocks, whether the tables are the bridge's
    one upload or tensors of their own."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    batch = _scheduled_batch()
    expected = {
        group_id: torch.from_numpy(array.copy())
        for group_id, array in batch.block_tables_arrays().items()
    }
    metadata = CacheBatchMetadata.from_forward_op(
        batch,
        device=device,
        contract=_contract(),
        num_requests=2,
        validate_page_ids=True,
        host_tables=False,
    )
    tables = dict(metadata.tables(active_forward_op=batch))
    assert tuple(tables) == tuple(group_id for group_id, _ in _GROUP_KINDS)
    if layout == "separate":
        tables = {group_id: table.clone() for group_id, table in tables.items()}
    else:
        # The one-launch padding needs the bridge to pack the state groups end to end.
        conv_a, conv_b = (tables[group_id] for group_id in _STATE_GROUPS)
        assert (
            conv_b.untyped_storage().data_ptr() == conv_a.untyped_storage().data_ptr()
        )
        assert conv_b.storage_offset() == conv_a.storage_offset() + conv_a.numel()
    for group_id, table in tables.items():
        assert torch.equal(table.cpu(), expected[group_id])

    states = RuntimeStates(8, 32, 32, 1, device)
    slots = torch.tensor(batch.request_pool_indices, dtype=torch.int64, device=device)
    states.stopped[slots[1]] = True
    masked = states.masked_state_tables(tables, slots, _STATE_GROUPS)

    for group_id in _STATE_GROUPS:
        assert masked[group_id] is tables[group_id]
        assert torch.equal(masked[group_id][0].cpu(), expected[group_id][0])
        assert (masked[group_id][1] == -1).all()
    assert torch.equal(masked["history"].cpu(), expected["history"])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "old_criteria,new_criteria,valid_length,token,expected_length,expected_stopped",
    [
        (StopCriteria((), 9), StopCriteria((), 53), 21, 5, 1, False),
        (StopCriteria((), 53), StopCriteria((), 9), 8, 5, 0, True),
        (StopCriteria((5,), 53), StopCriteria((6,), 53), 21, 5, 1, False),
        (StopCriteria((6,), 53), StopCriteria((5,), 53), 21, 5, 1, True),
    ],
    ids=["longer-budget", "shorter-budget", "removed-stop-token", "added-stop-token"],
)
def test_reused_rid_updates_stop_criteria(
    device,
    old_criteria,
    new_criteria,
    valid_length,
    token,
    expected_length,
    expected_stopped,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    states = RuntimeStates(2, 32, 32, 1, device)
    states.bind_stop_criteria([1, 2], [0, 1], [old_criteria, old_criteria])
    slots = torch.tensor([0], dtype=torch.int64, device=device)
    lengths = torch.tensor([valid_length], dtype=torch.int32, device=device)
    # The reused public RID has a new admission identity in its retired slot.
    states.stopped[0] = True
    states.reset_states(slots, lengths)
    states.bind_stop_criteria([3], [0], [new_criteria])
    accepted = torch.ones(1, dtype=torch.int32, device=device)
    states.apply_stop_conditions(
        slots,
        torch.tensor([token], dtype=torch.int32, device=device),
        accepted,
        torch.ones(1, dtype=torch.int32, device=device),
        torch.empty(0, dtype=torch.int32, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        num_extends=0,
        num_prefill_outputs=0,
        decode_width=1,
        padding_index=2,
    )
    assert accepted.tolist() == [expected_length]
    assert states.stopped[0].item() == expected_stopped
    assert states.token_limits[:2].tolist() == [
        new_criteria.token_limit,
        old_criteria.token_limit,
    ]
    assert states.stop_token_ids[
        1, : len(old_criteria.stop_token_ids)
    ].tolist() == list(old_criteria.stop_token_ids)
    # Binding an unchanged criterion must not clear the device's stop decision
    # while a later overlapped forward is still draining.
    states.bind_stop_criteria([3], [0], [new_criteria])
    assert states.stopped[0].item() == expected_stopped


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_binding_reports_the_slots_that_change_admission(device):
    """The slots a binding hands to a new admission are the ones whose
    backend working state the executor clears (``reset_request_workspace``);
    a slot its admission keeps is not reported again."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    states = RuntimeStates(4, 32, 32, 1, device)
    criteria = StopCriteria((), 9)

    first = states.bind_stop_criteria([1, 2], [0, 3], [criteria, criteria])
    assert first.device.type == torch.device(device).type
    assert first.tolist() == [0, 3]
    assert states.bind_stop_criteria([1, 2], [0, 3], [criteria, criteria]) is None
    # Slot 3 starts a new admission; slot 0 keeps its own.
    assert states.bind_stop_criteria([1, 5], [0, 3], [criteria, criteria]).tolist() == [
        3
    ]


@pytest.mark.parametrize(
    ("target_device", "pin_available", "expected_pin"),
    [
        ("cpu", True, False),
        ("xpu:0", True, True),
        ("xpu:0", False, False),
    ],
)
def test_bind_stop_criteria_pin_memory_follows_accelerator_availability(
    monkeypatch, target_device, pin_available, expected_pin
):
    from tokenspeed.runtime.execution import runtime_states as rs_module
    from tokenspeed.runtime.utils import common as common_module

    if hasattr(torch, "accelerator"):
        monkeypatch.setattr(torch.accelerator, "is_available", lambda: pin_available)
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: pin_available)
    assert common_module.is_pin_memory_available() is pin_available

    states = RuntimeStates(4, 32, 32, 1, "cpu")
    states.device = target_device
    observed_pins: list[bool] = []
    orig_tensor = torch.tensor
    orig_full = torch.full
    orig_empty = torch.empty
    orig_to = torch.Tensor.to

    def _record(fn):
        def _wrapped(*args, **kwargs):
            if "pin_memory" in kwargs:
                observed_pins.append(bool(kwargs["pin_memory"]))
                kwargs = {**kwargs, "pin_memory": False}
            return fn(*args, **kwargs)

        return _wrapped

    def _fake_to(self, *args, **kwargs):
        if args and args[0] == target_device:
            args = ("cpu", *args[1:])
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(rs_module.torch, "tensor", _record(orig_tensor))
    monkeypatch.setattr(rs_module.torch, "full", _record(orig_full))
    monkeypatch.setattr(rs_module.torch, "empty", _record(orig_empty))
    monkeypatch.setattr(torch.Tensor, "to", _fake_to)

    slots = states.bind_stop_criteria([10], [2], [StopCriteria((5, 7), 12)])
    assert slots.tolist() == [2]
    assert observed_pins == [expected_pin, expected_pin, expected_pin]
    assert states.stop_token_ids[2, :2].tolist() == [5, 7]
    assert states.token_limits[2].item() == 12


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_point_window_keeps_invalid_draws_and_ignores_unproposed_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    states = RuntimeStates(5, 32, 32, 3, device)
    states.init_point_proposals(3)
    states.future_input_map.fill_(-17)
    slots = torch.tensor([4, 1, 0], device=device)
    window = torch.tensor([[3, -1, 17], [31, 0, 32], [9, 1, 2]], device=device)
    states.publish_draft_window(slots[:2], window[:2], proposed=True)
    states.publish_draft_window(slots[2:], window[2:], proposed=False)
    assert torch.equal(states.future_input_map[slots], window.int())
    assert states.draft_sample_ids[slots].tolist() == [[-1, 17], [0, 32], [-1, -1]]
    assert states.spec_candidates_ready.tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    assert states.invalid_draft_rows(slots[:2], window[:2, 1:].int()).all()
    assert states.future_input_map[2].tolist() == [-17, -17, -17]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_replay_point_window_reads_the_new_slot_and_draft():
    states = RuntimeStates(8, 32, 32, 8, "cuda")
    states.init_point_proposals(8)
    slots = torch.tensor([3, 1], device="cuda")
    window = torch.arange(16, dtype=torch.int32, device="cuda").view(2, 8)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        states.publish_draft_window(slots, window, proposed=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            states.publish_draft_window(slots, window, proposed=True)
        states.future_input_map.fill_(-17)
        states.draft_sample_ids.fill_(-2)
        states.spec_candidates_ready.zero_()
        slots.add_(3)
        window.add_(1)
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert torch.equal(states.future_input_map[slots], window)
    assert torch.equal(states.draft_sample_ids[slots], window[:, 1:])
    assert states.spec_candidates_ready.nonzero().flatten().tolist() == [4, 6]
    assert states.future_input_map[3].tolist() == [-17] * 8
    assert states.draft_sample_ids[1].tolist() == [-2] * 7
