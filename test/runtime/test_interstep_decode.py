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

"""Decode eligibility, row placement and grammar-mask reuse across batches."""

import numpy as np
import pytest
import torch

from tokenspeed.runtime.engine.scheduler_utils import (
    BlockTablePrefix,
    packed_block_tables_from_forward_op,
)
from tokenspeed.runtime.execution.decode_metadata import (
    DecodeMetadataPlan,
    decode_planner,
)
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.grammar.capturable_grammar import (
    EagerGrammarBuffers,
    GrammarStepInputs,
    setup_grammar_step,
)
from tokenspeed.runtime.layers.attention.backends.state.mamba import (
    MambaAttnBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo


class _Drafter(BaseDrafter):
    plan_decode_metadata = staticmethod(lambda: None)

    def __init__(self):
        pass


def unconstrained_decode(backend, grammar_inputs, lengths, width):
    return (
        decode_planner(_Drafter(), backend, grammar_inputs, lengths, width) is not None
    )


def test_no_backend_extension():
    assert decode_planner(None, "xgrammar", None, [8], 8) is None
    assert decode_planner(object(), None, None, [8], 8) is None
    assert decode_planner(BaseDrafter.__new__(BaseDrafter), None, None, [8], 8) is None


def test_decline_before_join_and_publish_only_after_join():
    events = []

    class Guard:
        def begin_fused_reset(self, bs):
            events.append(("reset", bs))
            return "flags"

    def run(bind):
        plan = DecodeMetadataPlan(
            BlockTablePrefix((), (), (torch.empty(0),)), None, bind
        )
        return plan.prepare(
            {}, join=lambda: events.append("join"), nan_guard=Guard(), bs=4
        )

    assert not run(lambda tables: None)
    assert not events
    assert run(lambda tables: lambda flags: events.append(flags))
    assert events == ["join", ("reset", 4), "flags"]


@pytest.mark.parametrize("backend", [None, "none", "xgrammar"])
def test_unconstrained_verify(backend):
    assert unconstrained_decode(backend, None, [8] * 4, 8)
    assert unconstrained_decode(backend, GrammarStepInputs([None] * 4), [8] * 4, 8)
    assert not unconstrained_decode(backend, None, [], 8)
    assert not unconstrained_decode(backend, None, [7, 9, 8, 8], 8)


def test_one_matcher_disables_the_entire_local_batch():
    for i in range(4):
        grammars = [None] * 4
        grammars[i] = object()
        inputs = GrammarStepInputs(grammars, advance_mask=[False] * 4)
        assert not unconstrained_decode("xgrammar", inputs, [8] * 4, 8)
    assert not unconstrained_decode("other", None, [8] * 4, 8)


class _Windows:
    def block_table_windows(self):
        return {
            "state": (np.array([[1, 2], [3, 4]], dtype=np.int32), 2),
            "kv": (np.array([[6, 7], [8, -1]], dtype=np.int32), 5),
        }

    def block_table_spans(self):
        return {
            "state": np.array([[0, 2], [0, 2]], dtype=np.int32),
            "kv": np.array([[2, 4], [0, 1]], dtype=np.int32),
        }


@pytest.mark.parametrize("fresh, ids", [([], []), ([5], [-1, 127])])
def test_shared_upload_preserves_slot_width_and_absolute_tables(
    monkeypatch, fresh, ids
):
    from tokenspeed_kernel.ops import metadata

    monkeypatch.setattr(
        metadata, "uses_compact_block_table_upload", lambda *a, **k: False
    )
    rows = ([2**31 + 1, 4], [5, 6], fresh)
    counts = [16, 0, 8]
    prefix = BlockTablePrefix(rows, (ids, counts))
    settings = dict(host_tables=False, num_reqs=2, expected_group_ids=("kv", "state"))
    regular = packed_block_tables_from_forward_op(_Windows(), "cpu", **settings)
    result = packed_block_tables_from_forward_op(
        _Windows(), "cpu", prefix=prefix, **settings
    )
    for key, table in regular.tables.items():
        assert torch.equal(result.tables[key], table)
    assert result.tables["kv"].tolist() == [[0, 0, 6, 7, -1], [8, -1, -1, -1, -1]]
    assert [v.tolist() for v in prefix.views] == [*rows, ids, counts]
    assert [v.dtype for v in prefix.views] == [torch.int64] * 3 + [torch.int32] * 2
    buffers = (*prefix.views, *result.tables.values())
    assert len({v.untyped_storage().data_ptr() for v in buffers}) == 1


def test_compact_upload_keeps_regular_path():
    prefix = BlockTablePrefix(([1, 2],), ())
    tables = packed_block_tables_from_forward_op(
        _Windows(), "cpu", host_tables=False, prefix=prefix
    )
    assert not prefix.views
    assert tables.tables["kv"].tolist() == [[0, 0, 6, 7, -1], [8, -1, -1, -1, -1]]
    plan = DecodeMetadataPlan(prefix, None, lambda _: pytest.fail("unexpected bind"))
    assert not plan.prepare(tables.tables, join=None, nan_guard=None, bs=2)


@pytest.mark.skipif(
    not torch.cuda.is_available() and not hasattr(torch, "npu"),
    reason="needs a pinned-memory allocator",
)
def test_unconstrained_verify_releases_previous_mask():
    buffers = EagerGrammarBuffers(
        max_bs=4, vocab_size=96, max_tokens_per_req=8, device="cpu"
    )
    buffers.bitmask.zero_()
    info = SamplingBatchInfo()
    setup_grammar_step(
        sampling_info=info,
        bs=4,
        is_spec_decode=True,
        grammar_inputs=None,
        grammar_runtime=buffers,
        input_ids_buf=torch.zeros(32, dtype=torch.int32),
        grammar_backend="xgrammar",
        output_layout=ForwardOutputLayout(0, 0, 4, 8),
    )
    assert info.vocab_mask.shape == (32, 3)
    assert torch.all(info.vocab_mask == -1)


def test_block_table_prefix_add_copy_respects_capacity(monkeypatch):
    from tokenspeed_kernel.ops import metadata

    monkeypatch.setattr(
        metadata, "uses_compact_block_table_upload", lambda *a, **k: False
    )
    prefix = BlockTablePrefix(([1, 2],), (), copy_capacity=1)
    src = torch.tensor([0.25, 0.75, 0.5], dtype=torch.float32)
    dst = torch.empty_like(src)
    assert prefix.add_copy(src, dst)
    assert not prefix.add_copy(src, dst)
    packed_block_tables_from_forward_op(
        _Windows(),
        "cpu",
        host_tables=False,
        prefix=prefix,
        num_reqs=2,
        expected_group_ids=("kv", "state"),
    )
    assert len(prefix.views) == 2
    assert torch.equal(prefix.views[1].view(torch.float32), src)


@pytest.mark.parametrize("is_spec_decode", [False, True])
def test_eager_grammar_clean_rows_invalidated_on_fill(monkeypatch, is_spec_decode):
    """Fill k rows -> unconstrained j < k -> unconstrained m > j clears [j, m)."""
    max_bs = 4
    width = 8 if is_spec_decode else 1
    stride = width if is_spec_decode else 1

    from types import SimpleNamespace

    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _d: SimpleNamespace(
            current_stream=lambda: SimpleNamespace(synchronize=lambda: None)
        ),
    )

    buffers = EagerGrammarBuffers.__new__(EagerGrammarBuffers)
    buffers.max_bs = max_bs
    buffers.max_tokens_per_req = width
    buffers.bitmask = torch.full((max_bs * width, 3), -1, dtype=torch.int32)
    buffers.host_bitmask = torch.full((max_bs * width, 3), -1, dtype=torch.int32)
    buffers.candidates = torch.zeros((max_bs, width), dtype=torch.int32)
    buffers.clean_rows = 0

    def _fill_host(matchers, has_cands, *_args):
        rows = len(matchers) * width if has_cands else len(matchers)
        buffers.host_bitmask[:rows].zero_()

    buffers.filler = SimpleNamespace(fill=_fill_host)

    # Prime clean_rows to full capacity first, then dirty k=3 requests via fill().
    info = SamplingBatchInfo()
    setup_grammar_step(
        sampling_info=info,
        bs=max_bs,
        is_spec_decode=is_spec_decode,
        grammar_inputs=None,
        grammar_runtime=buffers,
        input_ids_buf=torch.zeros(max_bs * width, dtype=torch.int32),
        grammar_backend="xgrammar",
        output_layout=ForwardOutputLayout(0, 0, max_bs, width),
    )
    assert buffers.clean_rows == max_bs * stride

    grammars = [
        SimpleNamespace(finished=False, native_matcher=lambda: object())
        for _ in range(3)
    ]
    buffers.fill(
        grammars,
        is_spec_decode,
        torch.zeros(3 * width, dtype=torch.int32),
        output_layout=ForwardOutputLayout(0, 0, 3, width),
    )
    assert buffers.clean_rows == 0
    assert torch.all(buffers.bitmask[: 3 * stride] == 0)

    # Unconstrained batch j=1 < k=3 must clear rows [0, j*stride) only.
    info_small = SamplingBatchInfo()
    setup_grammar_step(
        sampling_info=info_small,
        bs=1,
        is_spec_decode=is_spec_decode,
        grammar_inputs=None,
        grammar_runtime=buffers,
        input_ids_buf=torch.zeros(width, dtype=torch.int32),
        grammar_backend="xgrammar",
        output_layout=ForwardOutputLayout(0, 0, 1, width),
    )
    assert buffers.clean_rows == 1 * stride
    assert torch.all(info_small.vocab_mask == -1)
    assert torch.all(buffers.bitmask[1 * stride : 3 * stride] == 0)

    # Larger unconstrained batch m=4 > j=1 must clear [j*stride, m*stride) to -1.
    info_large = SamplingBatchInfo()
    setup_grammar_step(
        sampling_info=info_large,
        bs=4,
        is_spec_decode=is_spec_decode,
        grammar_inputs=None,
        grammar_runtime=buffers,
        input_ids_buf=torch.zeros(4 * width, dtype=torch.int32),
        grammar_backend="xgrammar",
        output_layout=ForwardOutputLayout(0, 0, 4, width),
    )
    assert buffers.clean_rows == 4 * stride
    assert torch.all(info_large.vocab_mask == -1)
    assert torch.all(buffers.bitmask[1 * stride : 4 * stride] == -1)


def test_mamba_publish_decode_metadata_shared_across_padded_and_ordinary():
    """Fused padded publish leaves _qsl_dirty set so an unpadded refresh rewrites QSL."""
    backend = MambaAttnBackend.__new__(MambaAttnBackend)
    backend._prefill_request_layout = object()
    backend._mixed_forward_metadata = object()
    backend._qsl_dirty = [False, False, False, False]
    backend._qsl_last_mode = [None, None, None, None]
    backend.spec_num_tokens = 8
    backend.speculative_num_draft_tokens = 8
    backend.is_draft = False
    assert backend.deferred_state_commit is True
    backend.state_paging_active = True
    backend.pad_slot_id = -1
    backend.query_start_loc_list = [
        torch.zeros(i + 2, dtype=torch.int32) for i in range(4)
    ]
    backend.cached_cuda_graph_verify_query_start_loc = torch.arange(
        0, 40, 8, dtype=torch.int32
    )
    backend.state_in_by_group = {
        "g0": [torch.zeros(i + 1, dtype=torch.int32) for i in range(4)]
    }
    backend.state_out_by_group = {
        "g0": [torch.zeros(i + 1, dtype=torch.int32) for i in range(4)]
    }
    backend._state_groups = lambda: ("g0",)
    backend._ensure_verify_scratch = lambda bs, width: None
    backend._verify_scratch_grid = lambda bs, width: torch.arange(bs * width)
    backend._verify_state_blocks = lambda real_bs, bs, bt, pages_out, live_pages_out: {
        "g0": bt["g0"][:real_bs]
    }
    backend._verify_commit_ctx = None

    # 1. Fused padded step (actual_bs=2, bs=4) calls shared publish_decode_metadata.
    assert backend.needs_qsl_refresh(4, 2, ForwardMode.DECODE)
    tables_2 = {"g0": torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)}
    backend.publish_decode_metadata(
        4,
        2,
        forward_mode=ForwardMode.DECODE,
        num_extends=0,
        state_in_blocks_by_group={"g0": backend.state_in_by_group["g0"][3]},
        state_out_blocks_by_group={"g0": backend.state_out_by_group["g0"][3]},
        verify_tables=tables_2,
    )
    assert backend._qsl_dirty[3] is True
    assert backend._prefill_request_layout is None
    assert backend._mixed_forward_metadata is None
    assert backend._verify_commit_ctx is not None
    assert backend.forward_metadata.query_start_loc is backend.query_start_loc_list[3]

    # 2. Subsequent unpadded ordinary refresh (actual_bs=4, bs=4) sees _qsl_dirty
    #    and rewrites QSL back to [0, 8, 16, 24, 32], clearing _qsl_dirty.
    assert backend.needs_qsl_refresh(4, 4, ForwardMode.DECODE)
    tables_4 = {"g0": torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.int32)}
    backend.refresh_decode_metadata(
        4,
        4,
        torch.arange(4, dtype=torch.int64),
        torch.full((4,), 16, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        block_tables=tables_4,
        num_extends=0,
        for_graph_replay=True,
    )
    assert backend._qsl_dirty[3] is False
    assert backend.query_start_loc_list[3].tolist() == [0, 8, 16, 24, 32]
    assert not backend.needs_qsl_refresh(4, 4, ForwardMode.DECODE)

    # 3. Live paged target verify requires non-None verify_tables; pad-only accepts None.
    with pytest.raises(ValueError, match="verify_tables"):
        backend.publish_decode_metadata(
            4,
            2,
            forward_mode=ForwardMode.DECODE,
            num_extends=0,
            state_in_blocks_by_group={"g0": backend.state_in_by_group["g0"][3]},
            state_out_blocks_by_group={"g0": backend.state_out_by_group["g0"][3]},
            verify_tables=None,
        )
    backend.publish_decode_metadata(
        4,
        0,
        forward_mode=ForwardMode.DECODE,
        num_extends=0,
        state_in_blocks_by_group={"g0": backend.state_in_by_group["g0"][3]},
        state_out_blocks_by_group={"g0": backend.state_out_by_group["g0"][3]},
        verify_tables=None,
    )
    assert backend._verify_commit_ctx is None


def test_nan_guard_device_flags_slice_and_disabled():
    """Enabled NanGuard returns exact [:bs] slice; disabled returns None."""
    enabled = NanGuard.create(True, max_bs=6, device="cpu")
    enabled.flags.copy_(torch.tensor([1, 0, 1, 0, 1, 1], dtype=torch.int32))
    sliced = enabled.device_flags(3)
    assert sliced is not None
    assert sliced.shape == (3,)
    assert sliced.tolist() == [1, 0, 1]
    assert sliced.data_ptr() == enabled.flags.data_ptr()

    disabled = NanGuard.create(False, max_bs=6, device="cpu")
    assert disabled.device_flags(3) is None


def test_decode_metadata_plan_finish_optional_and_explicit():
    """DecodeMetadataPlan carries an optional finish callback without breaking prep."""
    prefix = BlockTablePrefix(([1, 2],), ())
    seen = []

    def _finish(tokens, lengths, ends, flags):
        seen.append((tokens.shape, lengths.shape, ends.shape, flags))
        return (tokens, lengths, ends, flags)

    plan = DecodeMetadataPlan(
        prefix=prefix,
        decode_ids=None,
        bind=lambda _tables: lambda _flags: None,
        finish=_finish,
    )
    assert plan.finish is _finish
    out = plan.finish(
        torch.zeros(16, dtype=torch.int32),
        torch.ones(2, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        None,
    )
    assert out is not None
    assert seen == [((16,), (2,), (2,), None)]


@pytest.mark.parametrize("finish_succeeds", [True, False])
def test_executor_clears_stale_fresh_slots_and_routes_upload_finish(
    monkeypatch, finish_succeeds
):
    """Prepared decode clears stale fresh slots before prepare and routes finish/fallback."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import tokenspeed.runtime.execution.model_executor as module
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    bs, width = 2, 8
    stale_fresh = torch.tensor([9, 10], dtype=torch.int64)
    reset_exec_calls = []
    update_calls = []
    finish_calls = []
    d2h_pack_calls = []
    events_recorded = []

    class _FakeEvent:
        def record(self):
            events_recorded.append(True)

    class _InputBuffers:
        def __init__(self):
            self.ngram_previous_tokens_buf = None
            self.mrope_positions_buf = None
            self.all_extends_mid_chunk = True
            self._fresh = stale_fresh
            self.state_write_req_pool_indices_buf = torch.tensor([1, 2, 3])
            self.input_lengths_buf = torch.tensor([8, 8, 0], dtype=torch.int32)
            self.extend_prefix_lens_buf = torch.zeros(0, dtype=torch.int32)
            self.extend_prefix_lens_cpu = torch.zeros(0, dtype=torch.int32)
            self.extend_seq_lens_buf = torch.zeros(0, dtype=torch.int32)
            self.extend_seq_lens_cpu = torch.zeros(0, dtype=torch.int32)
            self.extend_replay_lens_cpu = torch.zeros(0, dtype=torch.int32)
            self.extend_prompt_lens_cpu = torch.zeros(0, dtype=torch.int32)
            self.extend_state_checkpoint_lens_cpu = torch.zeros(0, dtype=torch.int32)
            self.input_ids_buf = torch.zeros(bs * width, dtype=torch.int32)

        def fused_fresh_slots(self, count: int):
            self._fresh = torch.zeros(count, dtype=torch.int64)
            return self._fresh

        def fresh_execution_slots(self):
            return self._fresh

    class _Drafter(BaseDrafter):
        def plan_decode_metadata(self, *args, **kwargs):
            return None

        def prepare_request_state(self, *args, **kwargs):
            return None

        def prepare_round_sampling(self, *args, **kwargs):
            return None

        def finish_round(self, *args, **kwargs):
            return None

    class _Backend(CachePoolBinding):
        skips_incomplete_prefill_outputs = False

        def reset_execution_workspace(self, slots, *, stream):
            reset_exec_calls.append(slots.tolist())

    prefix = BlockTablePrefix(([1, 2],), ())
    prefix.views = (torch.tensor([1, 2], dtype=torch.int64),)
    raw_tokens = torch.full((bs * width,), 99, dtype=torch.int32)
    raw_lengths = torch.tensor([3, 5], dtype=torch.int32)
    packed_host = (
        torch.full((bs * width,), 49, dtype=torch.int32),
        raw_lengths.clone(),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 0], dtype=torch.int32),
    )

    def _finish(tokens, lengths, ends, flags):
        finish_calls.append((tokens.shape, lengths.shape, ends.shape, flags.tolist()))
        return packed_host if finish_succeeds else None

    plan = DecodeMetadataPlan(
        prefix=prefix,
        decode_ids=None,
        bind=lambda _tables: lambda _flags: None,
        finish=_finish,
    )

    class _ForwardStep:
        draft_overlap = None
        max_tokens_per_req = width
        last_graph_bs = bs

        def can_run(self, _bs, _ctx):
            return True

        def plan_decode_metadata(self, *_a, **_k):
            return plan

        def __call__(self, **kwargs):
            assert kwargs["metadata_prepared"] is True
            return raw_tokens, raw_lengths, None, None, None

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cpu"
    executor.device_module = SimpleNamespace(
        stream=lambda _s: nullcontext(), Event=_FakeEvent
    )
    executor.default_stream = object()
    executor.execution_stream = SimpleNamespace(wait_stream=lambda _s: None)
    executor.log_step = 0
    executor.drafter = _Drafter.__new__(_Drafter)
    executor.attn_backend = _Backend()
    executor.token_to_kv_pool = object()
    executor.dspark_context_producer = None
    executor.tree_spec = None
    executor.memory_saver_adapter = None
    executor._cache_runtime_contract = None
    executor._validate_page_ids = False
    executor.grammar_runtime = None
    executor.request_ends = torch.tensor([0, 1, 0, 0], dtype=torch.int32)
    executor.input_buffers = _InputBuffers()
    executor.forward_step = _ForwardStep()
    executor.model_runner = SimpleNamespace(
        mapping=SimpleNamespace(requires_forward_coordination=False)
    )
    executor.config = SimpleNamespace(
        grammar_backend="none",
        max_req_pool_size=16,
        overlap_schedule_depth=0,
        query_shard_size=1,
        output_length=width,
        spec_algo="DFLASH",
        spec_num_tokens=width,
    )
    executor.runtime_states = SimpleNamespace(
        vocab_size=50,
        future_parent_map=None,
        future_draft_q=None,
        bind_stop_criteria=lambda *_a: None,
    )
    executor.nan_guard = NanGuard.create(True, max_bs=4, device="cpu")
    executor.nan_guard.flags.copy_(torch.tensor([1, 0, 1, 1], dtype=torch.int32))
    executor.sampling_backend = SimpleNamespace(
        config=SimpleNamespace(synthetic_acceptance_length=None),
        prepare_step=lambda **_k: None,
        get_packed_output_d2h=lambda t, l: (
            d2h_pack_calls.append(True),
            (t.clone(), l.clone()),
        )[1],
    )
    executor._reset_valid_cache_length = lambda _op: None
    executor._state_group_ids = lambda: ()
    executor.complete_pending_drafting = lambda: None
    executor._build_sampling_info = lambda _bs, _ne: object()
    executor._log_dp_sampling_route = lambda _bs, _ctx: None
    executor._input_logprob_rows = lambda *_a: None
    executor._update_runtime_state = lambda **kw: update_calls.append(kw)

    monkeypatch.setattr(
        module,
        "build_managed_cache_metadata",
        lambda *_a, **_k: SimpleNamespace(
            tables=lambda active_forward_op: {},
            tables_cpu=lambda active_forward_op: {},
        ),
    )
    monkeypatch.setattr(module, "setup_grammar_step", lambda **_k: None)

    forward_op = SimpleNamespace(
        request_ids=[10, 11],
        request_pool_indices=[1, 2],
        input_lengths=[width, width],
        num_extends=lambda: 0,
    )
    result = executor.execute_forward_op(
        forward_op,
        [],
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=(1, 2),
    )

    # Stale fresh slots from prior step were cleared before prepare -> no spurious reset.
    assert reset_exec_calls == []
    assert executor.input_buffers.all_extends_mid_chunk is False
    # upload.finish received exact [:bs] sliced nan flags.
    assert finish_calls == [((16,), (2,), (2,), [1, 0])]
    assert events_recorded == [True]
    if finish_succeeds:
        assert update_calls == []
        assert d2h_pack_calls == []
        assert raw_tokens[0].item() == 99  # input not mutated in-place
        assert result.output_tokens[0].item() == 49
        assert result.output_request_ends.tolist() == [0, 1]
        assert result.output_nan_flags.tolist() == [1, 0]
    else:
        assert len(update_calls) == 1
        assert d2h_pack_calls == [True]
        assert raw_tokens[0].item() == 49  # ordinary clamp_ ran
        assert result.output_nan_flags.tolist() == [1, 0]
