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

"""The expert load counters count real rows only: layout, mask, graph owners."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import textwrap
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.distributed.comm_manager import moe_input_row_segments
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution import forward_step, prefill_graph
from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout
from tokenspeed.runtime.execution.query_shard import scatter_count
from tokenspeed.runtime.moe.expert_load_rows import ExpertLoadRowMask, LayerExpertLoad

# ----------------------------------------------------------------------
# Row layout of the MoE input, mirrored from CommManager.
# ----------------------------------------------------------------------


def test_dp_all_gather_lays_one_segment_per_tp_ep_rank_in_group_order():
    # Attention DP4 (TP1), EP4: the MoE input is the all-gather of the four
    # ranks' padded rows; each rank's live rows lead its segment.
    mapping = Mapping(
        rank=2, world_size=4, attn_tp_size=1, attn_dp_size=4, moe_ep_size=4
    )
    segments = moe_input_row_segments(
        mapping,
        padded_global_num_tokens=[8, 8, 8, 8],
        live_global_num_tokens=[8, 3, 0, 5],
    )
    assert segments == [(8, 8), (8, 3), (8, 0), (8, 5)]


def test_attention_tp_shards_split_the_live_prefix_contiguously():
    # Attention TP2 x DP2, MoE TP-EP over all four ranks: each DP group's
    # padded rows are reduce-scattered over its two TP ranks; the live prefix
    # of 5 rows fills shard 0 (4 rows) and one row of shard 1.
    mapping = Mapping(
        rank=0, world_size=4, attn_tp_size=2, attn_dp_size=2, moe_ep_size=4
    )
    assert scatter_count(7, 2) == [4, 3]
    segments = moe_input_row_segments(
        mapping,
        padded_global_num_tokens=[7, 7, 7, 7],
        live_global_num_tokens=[5, 5, 2, 2],
    )
    assert segments == [(4, 4), (3, 1), (4, 2), (3, 0)]


def test_moe_all_reduce_keeps_the_whole_dp_group_rows_as_one_segment():
    # Attention TP2 == MoE TP-EP size 2 (EP2 inside each DP group): the MoE
    # input is the all-reduced rows of this rank's own DP group, nothing
    # gathered.
    mapping = Mapping(
        rank=3,
        world_size=4,
        attn_tp_size=2,
        attn_dp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
        moe_dp_size=2,
    )
    assert mapping.attn.tp_size == mapping.moe.tp_ep_size
    segments = moe_input_row_segments(
        mapping,
        padded_global_num_tokens=[6, 6, 6, 6],
        live_global_num_tokens=[6, 6, 4, 4],
    )
    assert segments == [(6, 4)]


def test_without_dp_or_tp_the_input_is_this_ranks_rows():
    mapping = Mapping(rank=0, world_size=1)
    assert moe_input_row_segments(
        mapping, padded_global_num_tokens=[4], live_global_num_tokens=[1]
    ) == [(4, 1)]
    with pytest.raises(ValueError, match="do not fit"):
        moe_input_row_segments(
            mapping, padded_global_num_tokens=[4], live_global_num_tokens=[5]
        )
    with pytest.raises(ValueError, match="world_size"):
        moe_input_row_segments(
            mapping, padded_global_num_tokens=[4, 4], live_global_num_tokens=[1]
        )


# ----------------------------------------------------------------------
# The mask and the per-layer counter view.
# ----------------------------------------------------------------------


def test_mask_marks_filler_rows_then_clears_and_the_counters_follow():
    mapping = Mapping(
        rank=1, world_size=2, attn_tp_size=1, attn_dp_size=2, moe_ep_size=2
    )
    rows = ExpertLoadRowMask(mapping, local_rows=False)
    with pytest.raises(RuntimeError, match="not been reserved"):
        rows.rows(1)
    rows.reserve(8, "cpu")
    assert rows.max_rows == 8 and rows.rows(8).all()
    with pytest.raises(RuntimeError, match="already reserved"):
        rows.reserve(8, "cpu")

    rows.mark_padded(padded_global_num_tokens=[3, 3], live_global_num_tokens=[2, 1])
    assert rows.rows(6).tolist() == [True, True, False, True, False, False]
    # Rows past this forward's input are untouched.
    assert rows.rows(8)[6:].all()

    load = LayerExpertLoad(torch.zeros(4, dtype=torch.int64), rows)
    load.record(torch.tensor([[0, 1], [1, 2], [3, 3], [2, -1], [0, 0], [3, 0]]))
    assert load.physical_load.tolist() == [1, 2, 2, 0]
    rows.clear()
    assert rows.rows(8).all()
    load.record(torch.tensor([[0, 1], [1, 2], [3, 3], [2, -1], [0, 0], [3, 0]]))
    assert load.physical_load.tolist() == [5, 4, 4, 3]


def test_mask_rejects_a_forward_wider_than_the_reservation():
    rows = ExpertLoadRowMask(Mapping(rank=0, world_size=1), local_rows=False)
    rows.reserve(2, "cpu")
    with pytest.raises(ValueError, match="exceeds the reserved"):
        rows.mark_padded(padded_global_num_tokens=[3], live_global_num_tokens=[1])
    with pytest.raises(ValueError, match="positive"):
        ExpertLoadRowMask(Mapping(rank=0, world_size=1), local_rows=False).reserve(
            0, "cpu"
        )


def test_windowed_recording_toggle_skips_uncaptured_loads_when_closed(monkeypatch):
    """Closing the windowed gate skips uncaptured load recording on host."""
    from tokenspeed.runtime.moe import expert_load_rows as load_rows_mod

    rows = ExpertLoadRowMask(Mapping(rank=0, world_size=1), local_rows=True)
    rows.reserve(4, "cpu")
    with pytest.raises(RuntimeError, match="window is not enabled"):
        rows.set_recording_enabled(False)

    rows.recording_enabled = torch.zeros((), dtype=torch.bool)
    load = LayerExpertLoad(torch.zeros(4, dtype=torch.int64), rows)
    ids = torch.tensor([[0, 1], [1, 2], [2, 3]])
    calls: list[torch.Tensor] = []
    orig_record = load_rows_mod.record_expert_load

    def tracked_record(topk_ids, live_rows, physical_load, **kwargs):
        calls.append(topk_ids)
        return orig_record(topk_ids, live_rows, physical_load, **kwargs)

    monkeypatch.setattr(load_rows_mod, "record_expert_load", tracked_record)

    rows.set_recording_enabled(False)
    assert rows.is_recording_window_closed is True
    assert bool(rows.recording_enabled.item()) is False
    load.record(ids)
    assert not calls
    assert load.physical_load.tolist() == [0, 0, 0, 0]

    rows.set_recording_enabled(True)
    assert rows.is_recording_window_closed is False
    assert bool(rows.recording_enabled.item()) is True
    load.record(ids)
    assert len(calls) == 1
    assert load.physical_load.tolist() == [1, 2, 2, 1]


# ----------------------------------------------------------------------
# The graph owners bracket every padded replay: mark before, clear after.
# ----------------------------------------------------------------------


def _call_lines(source: str, attr: str) -> list[int]:
    tree = ast.parse(textwrap.dedent(source))
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
    ]


@pytest.mark.parametrize(
    ("owner", "replay_attr"),
    [
        (forward_step.ForwardStepRunner.__call__, "replay"),
        (prefill_graph.PrefillGraph.replay, "replay"),
    ],
)
def test_graph_owners_mark_filler_rows_before_the_replay_and_clear_after(
    owner, replay_attr
):
    source = inspect.getsource(owner)
    marks = _call_lines(source, "mark_padded")
    clears = _call_lines(source, "clear")
    replays = [
        line
        for line in _call_lines(source, replay_attr)
        # The DeepEP adapter's replay() hook precedes the graph's replay.
        if "deepep_adapter" not in source.splitlines()[line - 1]
    ]
    assert len(marks) == 1 and len(clears) == 1 and replays
    assert marks[0] < min(replays) < clears[0]


def _kernel_test_utils():
    path = (
        Path(__file__).resolve().parents[3] / "tokenspeed-kernel" / "test" / "utils.py"
    )
    spec = importlib.util.spec_from_file_location("expert_load_kernel_test_utils", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("windowed", [False, True])
def test_layer_expert_load_record_gpu_honors_mask_and_window_without_recompiles(
    id_dtype: torch.dtype,
    windowed: bool,
):
    """Verify GPU load recording honors masks and toggles without recompiles."""
    from tokenspeed_kernel.ops.moe._triton import expert_load

    mapping = Mapping(
        rank=1, world_size=2, attn_tp_size=1, attn_dp_size=2, moe_ep_size=2
    )
    rows = ExpertLoadRowMask(mapping, local_rows=False)
    rows.reserve(32, "cuda")
    if windowed:
        rows.recording_enabled = torch.zeros((), dtype=torch.bool, device="cuda")
    load_bank = torch.zeros(4, 8, dtype=torch.int64, device="cuda")

    rows.mark_padded(padded_global_num_tokens=[4, 4], live_global_num_tokens=[3, 2])
    ids = torch.tensor(
        [
            [0, 1],
            [1, 2],
            [2, -1],
            [7, 7],
            [3, 4],
            [4, 5],
            [6, 6],
            [7, 7],
        ],
        dtype=id_dtype,
        device="cuda",
    )
    if windowed:
        LayerExpertLoad(load_bank[0], rows).record(ids)
        assert load_bank[0].tolist() == [0] * 8
        rows.recording_enabled.fill_(True)
    LayerExpertLoad(load_bank[0], rows).record(ids)
    # Rank 0 live=[0, 1, 2], filler=[3]; Rank 1 live=[4, 5], filler=[6, 7].
    assert load_bank[0].tolist() == [1, 2, 2, 1, 2, 1, 0, 0]

    local_rows = ExpertLoadRowMask(mapping, local_rows=True)
    local_rows.reserve(32, "cuda")
    if windowed:
        local_rows.recording_enabled = rows.recording_enabled

    with _kernel_test_utils().assert_no_triton_compile(
        expert_load._record_expert_load_kernel
    ):
        rows.clear()
        LayerExpertLoad(load_bank[1], rows).record(ids)
        rows.mark_padded(
            padded_global_num_tokens=[16, 16], live_global_num_tokens=[5, 7]
        )
        bigger_ids = torch.randint(0, 8, (32, 8), dtype=id_dtype, device="cuda")
        LayerExpertLoad(load_bank[2], rows).record(bigger_ids)

        local_rows.mark_padded(
            padded_global_num_tokens=[4, 4], live_global_num_tokens=[3, 2]
        )
        LayerExpertLoad(load_bank[3], local_rows).record(ids[:4])
        if windowed:
            rows.recording_enabled.fill_(False)
            LayerExpertLoad(load_bank[3], local_rows).record(ids[:4])

    assert load_bank[1].tolist() == [1, 2, 2, 1, 2, 1, 2, 4]
    # Rank 1 local live prefix is rows 0..1; rows 2..3 are filler.
    assert load_bank[3].tolist() == [1, 2, 1, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("local_rows", [False, True])
@pytest.mark.parametrize("layout", ["equal", "all_gather", "reduce_scatter"])
def test_packed_mask_requires_matching_moe_row_order(local_rows, layout):
    mapping = Mapping(
        rank=1,
        world_size=4,
        attn_tp_size=2 if layout != "all_gather" else 1,
        attn_dp_size=2 if layout != "all_gather" else 4,
        moe_ep_size={"equal": 2, "all_gather": 4, "reduce_scatter": 1}[layout],
        moe_dp_size={"equal": 2, "all_gather": 1, "reduce_scatter": 4}[layout],
    )
    rows = ExpertLoadRowMask(mapping, local_rows=local_rows)
    rows.reserve(16, "cpu")
    live = torch.tensor([True, False, True, False])
    runner = forward_step.ForwardStepRunner.__new__(forward_step.ForwardStepRunner)
    runner._expert_load_rows = rows
    packed = AdaptiveVerifyLayout(4, 4, torch.tensor([0, 2]), torch.arange(4), live)
    if local_rows or layout == "equal":
        rows.validate_packed()
        runner.mark_packed_expert_rows(packed)
        assert torch.equal(rows.rows(4), live)
        rows.mark_packed(~live)
        assert torch.equal(rows.rows(4), ~live)
        rows.clear()
        assert rows.rows(16).all()
    else:
        with pytest.raises(ValueError, match="packed expert-load rows require"):
            rows.validate_packed()
        with pytest.raises(ValueError, match="packed expert-load rows require"):
            runner.mark_packed_expert_rows(packed)
        assert rows.rows(16).all()


def test_dirty_tracking_preserves_mask_across_full_padded_and_packed_steps():
    """Dirty-range tracking keeps mask exact across full and padded steps."""
    mapping = Mapping(rank=0, world_size=1)
    rows = ExpertLoadRowMask(mapping, local_rows=True)
    rows.reserve(8, "cpu")

    # Full-capacity mark on a clean mask stays all-True; clear is a no-op.
    rows.mark_local(capacity=6, live=6)
    assert rows.rows(8).all()
    rows.clear()
    assert rows.rows(8).all()

    # Padded mark sets filler to False, then a smaller padded mark must still
    # restore previously-False entries inside its live prefix.
    rows.mark_local(capacity=6, live=2)
    assert rows.rows(6).tolist() == [True, True, False, False, False, False]
    rows.mark_local(capacity=6, live=4)
    assert rows.rows(6).tolist() == [True, True, True, True, False, False]

    # A full mark after a padded mark restores the dirty prefix to all-True.
    rows.mark_local(capacity=6, live=6)
    assert rows.rows(8).all()

    # Direct kernel writes reported via mark_dirty are restored by clear().
    rows.rows(5)[2:5].fill_(False)
    rows.mark_dirty(5)
    rows.clear()
    assert rows.rows(8).all()
