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

"""Tests for FSM state transitions and scheduling logic.

Covers:
  - Submitted → Prefilling → Decoding via ScheduleEvent
  - Decoding → Finished via Forward.FinishEvent
  - Chunked prefill: single request split across multiple plans
  - PrefillFirst: prefilling requests take priority over submitted
  - PrefillFirst: req_pool slot budget limits new submitted requests
  - Decode batch: all decoding requests scheduled together
  - advance with output tokens appended to token container
"""

import gc

import numpy as np
import pytest
from tokenspeed_scheduler import (
    PD,
    AttnKind,
    CacheGroupConfig,
    CacheTransferPolicy,
    ExecutionEvent,
    ExecutionPlan,
    ForwardEvent,
    RequestSpec,
    Scheduler,
    SchedulerConfig,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_config(
    max_scheduled_tokens: int = 512,
    max_batch_size: int = 8,
    prefix_granularity: int = 16,
    num_device_pages: int = 1024,
) -> SchedulerConfig:
    cfg = SchedulerConfig()
    cfg.prefix_granularity = prefix_granularity
    cfg.max_scheduled_tokens = max_scheduled_tokens
    cfg.max_batch_size = max_batch_size
    cfg.max_resident_requests = cfg.max_batch_size
    cfg.num_device_pages = num_device_pages
    cfg.num_snapshot_pages = 1  # never retracts
    cfg.cache_groups = [
        CacheGroupConfig(
            group_id="full_attention",
            block_granularity=prefix_granularity,
            total_pages=num_device_pages,
            attn_kind=AttnKind.Full,
        )
    ]
    return cfg


def make_spec(request_id: str, tokens: list[int]) -> RequestSpec:
    spec = RequestSpec()
    spec.request_id = request_id
    spec.tokens = tokens
    return spec


def submit(scheduler: Scheduler, request_id: str, tokens: list[int]) -> None:
    scheduler.submit_requests([make_spec(request_id, tokens)])


def advance_forward(
    scheduler: Scheduler, request_id: str, tokens: list[int] = (), finish: bool = False
) -> None:
    ec = ExecutionEvent()
    if tokens:
        ev = ForwardEvent.ExtendResult()
        ev.request_id = request_id
        ev.tokens = list(tokens)
        ec.add_event(ev)
    if finish:
        ev = ForwardEvent.Finish()
        ev.request_id = request_id
        ec.add_event(ev)
    scheduler.advance(ec)


def get_forward_op(plan: ExecutionPlan):
    """Return the single Batch from a plan, or None."""
    ops = plan.forward
    return ops[0] if ops else None


def first_group_page_count(op, request_id: str) -> int:
    """Return the authoritative page count for one request's first cache group."""
    row = op.request_ids.index(request_id)
    table = next(iter(dict(op.block_tables).values()))
    return len([page for page in table[row] if page >= 0])


class TestPrefillKvPageBudget:
    @pytest.mark.parametrize("limit,expected", [(0, 3), (2, 2), (3, 3)])
    def test_rounds_each_request_before_summing(self, limit, expected):
        cfg = make_config(prefix_granularity=16)
        cfg.max_kv_page_num = limit
        scheduler = Scheduler(cfg)
        for index in range(3):
            submit(scheduler, f"kv-{index}", list(range(index * 20, index * 20 + 9)))
        batch = scheduler.next_execution_plan().forward[0]
        assert batch.num_extends() == expected
        assert batch.input_lengths == [9] * expected

    def test_remaining_pages_can_shorten_the_next_request(self):
        cfg = make_config(prefix_granularity=16)
        cfg.max_kv_page_num = 3
        scheduler = Scheduler(cfg)
        submit(scheduler, "first", list(range(17)))
        submit(scheduler, "second", list(range(100, 117)))
        batch = scheduler.next_execution_plan().forward[0]
        assert batch.request_ids == ["first", "second"]
        assert batch.input_lengths == [17, 16]
        assert (
            sum(
                (p + n + 15) // 16
                for p, n in zip(
                    batch.extend_prefix_lens, batch.input_lengths, strict=False
                )
            )
            == 3
        )

    def test_continued_chunk_counts_its_history_again(self):
        cfg = make_config(prefix_granularity=16, max_scheduled_tokens=16)
        cfg.max_kv_page_num = 3
        scheduler = Scheduler(cfg)
        submit(scheduler, "long", list(range(40)))
        for prefix, new in [(0, 16), (16, 16), (32, 8)]:
            batch = scheduler.next_execution_plan().forward[0]
            assert batch.extend_prefix_lens == [prefix]
            assert batch.input_lengths == [new]
            assert (prefix + new + 15) // 16 <= cfg.max_kv_page_num

    def test_shared_cached_prefix_is_counted_for_each_request(self):
        cfg = make_config(prefix_granularity=16)
        cfg.max_kv_page_num = 3
        scheduler = Scheduler(cfg)
        prefix = list(range(16))
        submit(scheduler, "seed", prefix + [80])
        scheduler.next_execution_plan()
        advance_forward(scheduler, "seed", [90], finish=True)
        for index in range(2):
            submit(scheduler, f"shared-{index}", prefix + [100 + index])
        batch = scheduler.next_execution_plan().forward[0]
        assert batch.num_extends() == 1
        assert batch.extend_prefix_lens == [16]
        assert batch.input_lengths == [1]

    def test_prompt_over_the_entire_budget_is_rejected(self):
        cfg = make_config(prefix_granularity=16)
        cfg.max_kv_page_num = 3
        scheduler = Scheduler(cfg)
        with pytest.raises(ValueError, match="max_kv_page_num"):
            submit(scheduler, "too-long", list(range(49)))


# ---------------------------------------------------------------------------
# FSM: Submitted → Prefilling → Decoding → Finished
# ---------------------------------------------------------------------------


class TestFSMTransitions:
    def test_invalid_transition_reports_event_and_state(self):
        s = Scheduler(make_config())
        submit(s, "r0", list(range(4)))

        with pytest.raises(
            RuntimeError,
            match=r"FSM transition invalid: event=tokenspeed::fsm::FinishEvent; state=tokenspeed::fsm::Submitted",
        ):
            ev = ForwardEvent.Finish()
            ev.request_id = "r0"
            ec = ExecutionEvent()
            ec.add_event(ev)
            s.advance(ec)

    def test_submit_creates_waiting_request(self):
        """Newly submitted request is in Submitted (waiting) state."""
        s = Scheduler(make_config())
        submit(s, "r0", list(range(8)))
        assert s.waiting_size() == 1
        assert s.prefilling_size() == 0
        assert s.decoding_size() == 0

    def test_first_plan_moves_submitted_to_prefilling(self):
        """After first next_execution_plan, request leaves Submitted (waiting → 0)."""
        s = Scheduler(make_config())
        submit(s, "r0", list(range(8)))
        plan = s.next_execution_plan()
        assert s.waiting_size() == 0
        assert s.decoding_size() == 0
        assert s.prefilling_size() == 1
        assert len(plan.forward) == 1
        op = plan.forward[0]
        assert op.num_extends() > 0

    def test_prefilling_completes_to_decoding(self):
        """After all prefill tokens consumed, ScheduleEvent transitions to Decoding."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", list(range(8)))

        prefill_plan = (
            s.next_execution_plan()
        )  # Submitted → PrefillDone (8 tokens, all fit)
        assert s.decoding_size() == 0
        assert s.prefilling_size() == 1
        assert len(prefill_plan.forward) == 1
        assert prefill_plan.forward[0].num_extends() > 0

        decode_plan = s.next_execution_plan()  # PrefillDone → Decoding
        assert s.decoding_size() == 1
        assert s.prefilling_size() == 0
        assert len(decode_plan.forward) == 1
        assert decode_plan.forward[0].num_extends() == 0

    def test_finish_event_erases_request(self):
        """FinishEvent parks the request in Finishing; once every forward has
        landed it settles (publishes, releases) and the next plan erases it."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", list(range(4)))

        s.next_execution_plan()  # → PrefillDone
        advance_forward(s, "r0", [100])  # the prefill's result lands
        s.next_execution_plan()  # → Decoding  (reserve consumed, new Decoding state has reserve=-1)
        advance_forward(s, "r0", [101])
        send_reserve_num_tokens(s, "r0", 0)  # reset reserve before next decode plan
        decode_plan = s.next_execution_plan()  # Decoding → Decoding
        assert s.decoding_size() == 1
        assert decode_plan.forward[0].num_extends() == 0

        advance_forward(
            s, "r0", finish=True
        )  # decided on 101; the decode above is in flight
        s.next_execution_plan()  # nothing settles: a forward of r0 is still out
        assert s.decoding_size() == 0
        assert s.request_token_size("r0") == 6

        advance_forward(s, "r0", [102])  # the in-flight decode lands: r0 settles
        s.next_execution_plan()  # and is erased

        assert s.decoding_size() == 0
        assert s.request_token_size("r0") == -1

    def test_output_tokens_appended_via_advance(self):
        """advance with tokens extends the token container."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", list(range(4)))  # 4 input tokens

        prefill_plan = s.next_execution_plan()  # → Prefilling
        assert prefill_plan.forward[0].num_extends() > 0
        decode_plan = s.next_execution_plan()  # → Decoding
        assert decode_plan.forward[0].num_extends() == 0

        advance_forward(s, "r0", tokens=[99])
        assert s.request_token_size("r0") == 5  # 4 input + 1 output


# ---------------------------------------------------------------------------
# Chunked prefill
# ---------------------------------------------------------------------------


class TestChunkedPrefill:
    def test_large_request_split_across_plans(self):
        """budget=10, request=30 tokens: takes 3 Prefilling steps to finish prefill."""
        s = Scheduler(make_config(max_scheduled_tokens=10))
        submit(s, "r0", list(range(30)))

        plan1 = s.next_execution_plan()  # chunk 1: Submitted → Prefilling
        assert s.prefilling_size() == 1
        assert s.waiting_size() == 0
        assert s.decoding_size() == 0
        assert plan1.forward[0].num_extends() > 0

        plan2 = s.next_execution_plan()  # chunk 2: Prefilling → Prefilling
        assert s.prefilling_size() == 1
        assert s.decoding_size() == 0
        assert plan2.forward[0].num_extends() > 0

        plan3 = s.next_execution_plan()  # chunk 3: Prefilling → PrefillDone
        assert s.prefilling_size() == 1
        assert s.decoding_size() == 0
        assert plan3.forward[0].num_extends() > 0

        plan4 = s.next_execution_plan()  # PrefillDone → Decoding
        assert s.prefilling_size() == 0
        assert s.decoding_size() == 1
        assert plan4.forward[0].num_extends() == 0

        send_reserve_num_tokens(s, "r0", 0)  # reset before next decode step
        plan5 = s.next_execution_plan()
        assert s.decoding_size() == 1
        assert plan5.forward[0].num_extends() == 0

        send_reserve_num_tokens(s, "r0", 0)  # reset before next decode step
        plan6 = s.next_execution_plan()
        assert s.decoding_size() == 1
        assert plan6.forward[0].num_extends() == 0

    def test_chunked_prefill_token_count_unchanged(self):
        """Token count reflects submitted tokens, not computed chunks."""
        s = Scheduler(make_config(max_scheduled_tokens=5))
        submit(s, "r0", list(range(20)))

        plan = s.next_execution_plan()
        assert plan.forward[0].num_extends() > 0
        assert s.request_token_size("r0") == 20


# ---------------------------------------------------------------------------
# PrefillFirst: prefilling requests take priority
# ---------------------------------------------------------------------------


class TestPrefillFirst:
    def test_prefilling_scheduled_before_new_submitted(self):
        """A chunked-prefilling request is continued before new submitted requests."""
        s = Scheduler(make_config(max_scheduled_tokens=5))
        submit(s, "r0", list(range(10)))

        plan1 = s.next_execution_plan()  # r0: Submitted → Prefilling (5 tokens)
        assert s.waiting_size() == 0
        assert s.prefilling_size() == 1
        assert s.decoding_size() == 0
        assert plan1.forward[0].num_extends() > 0
        assert plan1.forward[0].request_ids == ["r0"]

        submit(s, "r1", list(range(5)))
        assert s.waiting_size() == 1
        assert s.prefilling_size() == 1

        plan2 = s.next_execution_plan()  # r0 continued (prefilling priority)
        assert s.prefilling_size() == 1
        assert s.waiting_size() == 1
        assert s.decoding_size() == 0
        assert plan2.forward[0].num_extends() > 0
        assert plan2.forward[0].request_ids == ["r0"]

    def test_prefill_role_emits_remote_decodes_beside_new_admission(self):
        """A P-side completed prompt leaves on plan.remote_decode, beside
        whatever forward work the round schedules -- everything dispatchable
        dispatches in one round."""
        cfg = make_config(max_scheduled_tokens=8)
        cfg.role = SchedulerConfig.Role.P
        cfg.decode_input_tokens = 0
        cfg.cache_groups[0].transfer_policy = CacheTransferPolicy.FullSuffix
        s = Scheduler(cfg)
        s.submit_requests(
            [
                make_spec("r0", list(range(4))),
                make_spec("r1", list(range(4, 8))),
            ]
        )
        s.advance(
            ExecutionEvent()
            .add_event(PD.BootstrappedEvent("r0"))
            .add_event(PD.BootstrappedEvent("r1"))
        )

        first_prefill = s.next_execution_plan()
        assert first_prefill.forward[0].request_ids == ["r0", "r1"]
        assert first_prefill.forward[0].num_extends() == 2

        s.submit_requests([make_spec("r2", list(range(8, 12)))])
        s.advance(ExecutionEvent().add_event(PD.BootstrappedEvent("r2")))

        # r0/r1's results have not landed, so their remote decodes are held
        # (the transfer needs the bootstrap token that arrives with the
        # result) while r2's prefill proceeds.
        held = s.next_execution_plan()
        assert held.remote_decode is None
        assert held.forward[0].request_ids == ["r2"]

        results = ExecutionEvent()
        for rid, token in (("r0", 42), ("r1", 43)):
            ev = ForwardEvent.ExtendResult()
            ev.request_id = rid
            ev.tokens = [token]
            results.add_event(ev)
        s.advance(results)

        # Results in hand: both remote decodes go out on the plan's own
        # stream, carrying the bootstrap token each transfer needs.
        transfer_start = s.next_execution_plan()
        assert transfer_start.remote_decode is not None
        assert transfer_start.remote_decode.request_ids == ["r0", "r1"]
        assert transfer_start.remote_decode.decode_input_ids == [42, 43]
        assert s.waiting_size() == 0

    def test_decode_batch_only_when_no_prefill_work(self):
        """Decode batch is only scheduled when there are no prefilling/submitted requests."""
        s = Scheduler(make_config(max_scheduled_tokens=512))

        submit(s, "r0", list(range(4)))
        s.next_execution_plan()  # → Prefilling
        s.next_execution_plan()  # → Decoding

        submit(s, "r1", list(range(4)))

        plan = s.next_execution_plan()  # Should schedule r1 prefill, not decode r0
        assert s.waiting_size() == 0  # r1 moved out of Submitted
        assert plan.forward[0].num_extends() > 0
        assert plan.forward[0].request_ids == ["r1"]

    def test_mixed_prefill_decode_can_schedule_decode_with_new_prefill(self):
        cfg = make_config(max_scheduled_tokens=512, max_batch_size=8)
        cfg.enable_mixed_prefill_decode = True
        s = Scheduler(cfg)

        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # r0 → PrefillDone
        s.next_execution_plan()  # r0 → Decoding
        advance_forward(s, "r0", tokens=[99])

        submit(s, "r1", list(range(8)))
        plan = s.next_execution_plan()
        op = plan.forward[0]

        assert op.request_ids == ["r1", "r0"]
        assert op.num_extends() == 1
        assert len(op.input_ids) == sum(op.input_lengths[: op.num_extends()])
        assert len(op.input_ids) + len(op.decode_input_ids) == sum(op.input_lengths)
        assert [
            first_group_page_count(op, request_id) for request_id in op.request_ids
        ] == [1, 1]

    def test_mixed_prefill_decode_decode_not_starved_by_long_prefill(self):
        """Decode-first priority: active decode is scheduled even when a long prefill would consume the full budget."""
        cfg = make_config(max_scheduled_tokens=16, max_batch_size=8)
        cfg.enable_mixed_prefill_decode = True
        s = Scheduler(cfg)

        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # r0 → PrefillDone
        s.next_execution_plan()  # r0 → Decoding
        advance_forward(s, "r0", tokens=[99])

        submit(s, "r1", list(range(32)))  # 32 > budget=16
        plan = s.next_execution_plan()
        op = plan.forward[0]

        # Layout is prefill-first/decode-second (ForwardBatch::stable_partition).
        assert op.request_ids == ["r1", "r0"]
        assert op.num_extends() == 1
        # r0 decode = 1 token; r1 prefill chunk takes the remaining 15.
        assert op.input_lengths == [15, 1]

    def test_max_batch_size_limits_scheduled_requests(self):
        """max_batch_size caps the number of requests per plan."""
        s = Scheduler(make_config(max_scheduled_tokens=512, max_batch_size=2))
        for i in range(5):
            submit(s, f"r{i}", list(range(4)))
        assert s.waiting_size() == 5

        plan = s.next_execution_plan()
        assert s.waiting_size() >= 3
        assert plan.forward[0].num_extends() > 0
        assert len(plan.forward[0].request_ids) <= 2


# ---------------------------------------------------------------------------
# Decode batch
# ---------------------------------------------------------------------------


class TestDecodeBatch:
    def _get_to_decoding(
        self,
        scheduler: Scheduler,
        request_id: str,
        tokens: list[int],
        decoding_peers: list[str] = (),
    ) -> None:
        """Helper: submit and advance through prefill to reach Decoding.

        decoding_peers: request_ids already in Decoding that need UpdateReserveNumTokens
        before the second next_execution_plan, because the scheduler asserts the value
        is set before scheduling decode.
        """
        submit(scheduler, request_id, tokens)
        scheduler.next_execution_plan()  # → PrefillDone
        advance_forward(scheduler, request_id, [100])  # every planned forward lands
        for peer in decoding_peers:
            send_reserve_num_tokens(scheduler, peer, 0)
        scheduler.next_execution_plan()  # → Decoding
        for rid in (request_id, *decoding_peers):
            advance_forward(scheduler, rid, [101])

    def test_multiple_decoding_requests_scheduled_together(self):
        """All decoding requests are included in the same decode batch."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        self._get_to_decoding(s, "r0", list(range(4)))
        self._get_to_decoding(s, "r1", list(range(4)), decoding_peers=["r0"])
        assert s.decoding_size() == 2

        # Both r0 and r1 are in Decoding; must set reserve before scheduling them.
        send_reserve_num_tokens(s, "r0", 0)
        send_reserve_num_tokens(s, "r1", 0)
        plan = s.next_execution_plan()
        assert s.decoding_size() == 2  # still decoding (no finish event)
        assert len(plan.forward) == 1
        op = plan.forward[0]
        assert op.num_extends() == 0
        assert len(op.request_ids) == 2

    def test_finish_removes_one_of_multiple_decoding(self):
        """Finishing one decoding request doesn't affect others."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        self._get_to_decoding(s, "r0", list(range(4)))
        self._get_to_decoding(s, "r1", list(range(4)), decoding_peers=["r0"])

        advance_forward(s, "r0", finish=True)
        # r1 is still Decoding and needs reserve; r0 settled with its finish
        # (nothing in flight), so this plan erases it and never schedules it.
        send_reserve_num_tokens(s, "r1", 0)
        plan = s.next_execution_plan()

        assert s.request_token_size("r0") == -1  # erased
        assert s.decoding_size() == 1  # r1 still decoding
        assert plan.forward[0].num_extends() == 0
        assert plan.forward[0].request_ids == ["r1"]

    def test_decode_step_appends_token(self):
        """Each decode advance appends one output token."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        self._get_to_decoding(
            s, "r0", list(range(4))
        )  # prompt, the prefill's token, one decode's
        assert s.request_token_size("r0") == 6

        for step in range(3):
            send_reserve_num_tokens(
                s, "r0", 0
            )  # must set reserve before each decode plan
            plan = s.next_execution_plan()
            assert plan.forward[0].num_extends() == 0
            advance_forward(s, "r0", tokens=[100 + step])
            assert s.request_token_size("r0") == 6 + step + 1


# ---------------------------------------------------------------------------
# Prefill input_ids content
# ---------------------------------------------------------------------------


class TestPrefillInputIds:
    def test_single_request_full_prefill(self):
        """input_ids contains all submitted tokens when prefill fits in one chunk."""
        tokens = list(range(8))
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", tokens)

        plan = s.next_execution_plan()
        op = plan.forward[0]
        assert op.num_extends() > 0
        assert op.input_lengths == [len(tokens)]
        assert op.input_ids.tolist() == tokens
        assert op.shifted_input_ids.tolist() == tokens[1:] + [-1]
        assert op.extend_prefix_lens == [0]

    def test_chunked_prefill_input_ids_split_correctly(self):
        """input_ids for each chunk contains only the tokens for that chunk."""
        tokens = list(range(15))
        s = Scheduler(make_config(max_scheduled_tokens=5))
        submit(s, "r0", tokens)

        # chunk 1: tokens[0:5], extend_prefix_len=0
        plan1 = s.next_execution_plan()
        assert plan1.forward[0].input_lengths == [5]
        assert plan1.forward[0].input_ids.tolist() == tokens[0:5]
        assert plan1.forward[0].shifted_input_ids.tolist() == tokens[1:6]
        assert plan1.forward[0].extend_prefix_lens == [0]

        # chunk 2: tokens[5:10], extend_prefix_len=5
        plan2 = s.next_execution_plan()
        assert plan2.forward[0].input_lengths == [5]
        assert plan2.forward[0].input_ids.tolist() == tokens[5:10]
        assert plan2.forward[0].shifted_input_ids.tolist() == tokens[6:11]
        assert plan2.forward[0].extend_prefix_lens == [5]

        # chunk 3: tokens[10:15], extend_prefix_len=10
        plan3 = s.next_execution_plan()
        assert plan3.forward[0].input_lengths == [5]
        assert plan3.forward[0].input_ids.tolist() == tokens[10:15]
        assert plan3.forward[0].shifted_input_ids.tolist() == tokens[11:15] + [-1]
        assert plan3.forward[0].extend_prefix_lens == [10]

    def test_multi_request_prefill_input_ids_concatenated(self):
        """input_ids for a batch of prefill requests is the concatenation of each request's tokens."""
        tokens_by_id = {"r0": list(range(4)), "r1": list(range(10, 14))}
        s = Scheduler(make_config(max_scheduled_tokens=512, max_batch_size=8))
        for rid, tokens in tokens_by_id.items():
            submit(s, rid, tokens)

        plan = s.next_execution_plan()
        op = plan.forward[0]
        assert op.num_extends() > 0
        assert set(op.request_ids) == {"r0", "r1"}
        assert op.input_lengths == [len(tokens_by_id[rid]) for rid in op.request_ids]
        expected_ids = [t for rid in op.request_ids for t in tokens_by_id[rid]]
        assert op.input_ids.tolist() == expected_ids
        assert op.extend_prefix_lens == [0, 0]

    def test_extend_prefix_lens_nonzero_on_second_chunk(self):
        """extend_prefix_lens reflects how many tokens were already scheduled in prior chunks."""
        tokens = list(range(20))
        s = Scheduler(make_config(max_scheduled_tokens=8))
        submit(s, "r0", tokens)

        plan1 = s.next_execution_plan()
        assert plan1.forward[0].input_lengths == [8]
        assert plan1.forward[0].extend_prefix_lens == [0]
        assert plan1.forward[0].input_ids.tolist() == tokens[0:8]

        plan2 = s.next_execution_plan()
        assert plan2.forward[0].input_lengths == [8]
        assert plan2.forward[0].extend_prefix_lens == [8]
        assert plan2.forward[0].input_ids.tolist() == tokens[8:16]

        plan3 = s.next_execution_plan()
        assert plan3.forward[0].input_lengths == [4]
        assert plan3.forward[0].extend_prefix_lens == [16]
        assert plan3.forward[0].input_ids.tolist() == tokens[16:20]

    @pytest.mark.parametrize("shifted", [False, True])
    def test_input_ids_are_zero_copy_readonly_views(self, shifted):
        """Repeated reads share the batch's immutable token storage."""
        tokens = list(range(300, 356))
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", tokens)
        op = s.next_execution_plan().forward[0]
        view = op.shifted_input_ids if shifted else op.input_ids
        second_view = op.shifted_input_ids if shifted else op.input_ids
        expected = tokens[1:] + [-1] if shifted else tokens
        assert isinstance(view, np.ndarray)
        assert view.dtype == np.int32
        assert view.shape == (len(tokens),)
        assert not view.flags.writeable
        assert np.shares_memory(view, second_view)
        with pytest.raises(ValueError, match="read-only"):
            view[0] = 0
        assert view.tolist() == expected

    @pytest.mark.parametrize("shifted", [False, True])
    def test_views_keep_the_batch_alive_after_the_plan_is_dropped(self, shifted):
        """Either view alone keeps its token storage alive."""
        tokens = list(range(300, 356))
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", tokens)
        plan = s.next_execution_plan()
        op = plan.forward[0]
        view = op.shifted_input_ids if shifted else op.input_ids
        expected = tokens[1:] + [-1] if shifted else tokens
        del op, plan, s
        gc.collect()
        assert view.tolist() == expected

    @pytest.mark.parametrize("shifted", [False, True])
    def test_decode_only_batch_gives_empty_views(self, shifted):
        """Decode-only rounds expose empty, read-only int32 token arrays."""
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", list(range(4)))
        s.next_execution_plan()  # -> Prefilling
        plan = s.next_execution_plan()  # -> Decoding
        op = plan.forward[0]
        assert op.num_extends() == 0
        view = op.shifted_input_ids if shifted else op.input_ids
        assert isinstance(view, np.ndarray)
        assert view.dtype == np.int32
        assert view.shape == (0,)
        assert not view.flags.writeable
        assert view.tolist() == []
        assert "input_ids=[], shifted_input_ids=[], " in repr(op)

    def test_batch_repr_shows_plain_token_integers(self):
        tokens = [300, 301, 302, 303]
        s = Scheduler(make_config(max_scheduled_tokens=512))
        submit(s, "r0", tokens)
        op = s.next_execution_plan().forward[0]
        assert f"input_ids={tokens}, " in repr(op)
        assert f"shifted_input_ids={tokens[1:] + [-1]}, " in repr(op)


# ---------------------------------------------------------------------------
# UpdateReserveNumTokens
# ---------------------------------------------------------------------------


def make_update_reserve_event(
    request_id: str, reserve_num_tokens_in_next_schedule_event: int
) -> ExecutionEvent:
    ec = ExecutionEvent()
    ev = ForwardEvent.UpdateReserveNumTokens()
    ev.request_id = request_id
    ev.reserve_num_tokens_in_next_schedule_event = (
        reserve_num_tokens_in_next_schedule_event
    )
    ec.add_event(ev)
    return ec


def send_reserve_num_tokens(scheduler: Scheduler, request_id: str, n: int = 0) -> None:
    """Set reserve_num_tokens_in_next_schedule_event for a Decoding request."""
    scheduler.advance(make_update_reserve_event(request_id, n))


class TestUpdateReserveNumTokens:
    def test_binding_fields_readable_and_writable(self):
        """UpdateReserveNumTokens event fields can be set and read back."""
        ev = ForwardEvent.UpdateReserveNumTokens()
        ev.request_id = "r0"
        ev.reserve_num_tokens_in_next_schedule_event = 42
        assert ev.request_id == "r0"
        assert ev.reserve_num_tokens_in_next_schedule_event == 42

    def test_invalid_transition_on_submitted_request(self):
        """UpdateReserveNumTokens on a Submitted request raises an exception."""
        s = Scheduler(make_config())
        submit(s, "r0", list(range(4)))
        with pytest.raises(RuntimeError, match="FSM transition invalid"):
            s.advance(make_update_reserve_event("r0", 8))

    def test_reserve_causes_extra_page_allocation_on_decode(self):
        """When reserve_num_tokens_in_next_schedule_event exceeds tail capacity, extra pages are allocated."""
        # prefix_granularity=16: after prefilling 8 tokens, tail page has 8 free slots.
        # First decode: PrefillDone→Decoding uses PrefillDone's built-in reserve (decode_input_tokens=1),
        # no extra page. Then set reserve=16 for next decode step, which needs 1 extra page.
        s = Scheduler(make_config(prefix_granularity=16, num_device_pages=1024))
        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # → PrefillDone (1 page, 8 slots used, 8 free)
        s.next_execution_plan()  # PrefillDone → Decoding (reserve consumed, new reserve=-1)
        # Now r0 is Decoding. Set reserve=16 before next decode plan.
        s.advance(make_update_reserve_event("r0", 16))

        decode_plan = (
            s.next_execution_plan()
        )  # Decoding: allocates 1 extra page for reserve=16
        op = decode_plan.forward[0]
        assert op.num_extends() == 0
        assert first_group_page_count(op, "r0") == 2

    def test_reserve_update_overrides_previous_value(self):
        """The last UpdateReserveNumTokens wins; earlier values are discarded."""
        s = Scheduler(make_config(prefix_granularity=16, num_device_pages=1024))
        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # → PrefillDone (tail has 8 free slots)
        s.next_execution_plan()  # PrefillDone → Decoding (reserve consumed, new reserve=-1)
        # Now r0 is in Decoding. Both updates apply to Decoding; last one wins.
        s.advance(make_update_reserve_event("r0", 16))  # would need 1 extra page
        s.advance(make_update_reserve_event("r0", 1))  # fits in tail, no extra page

        decode_plan = s.next_execution_plan()
        assert first_group_page_count(decode_plan.forward[0], "r0") == 1

    def test_reserve_larger_than_one_page_allocates_multiple_pages(self):
        """A reserve requiring more than one extra page allocates all of them."""
        # prefix_granularity=8: after prefilling 4 tokens, first decode step uses PrefillDone reserve.
        # Then set reserve=20, which should require multiple extra pages on next decode step.
        s = Scheduler(make_config(prefix_granularity=8, num_device_pages=1024))
        submit(s, "r0", list(range(4)))
        s.next_execution_plan()  # → PrefillDone
        s.next_execution_plan()  # PrefillDone → Decoding (reserve consumed)
        # Now r0 is Decoding. Set large reserve for next decode plan.
        s.advance(make_update_reserve_event("r0", 20))

        decode_plan = s.next_execution_plan()  # allocates pages for reserve=20
        op = decode_plan.forward[0]
        assert op.num_extends() == 0
        assert first_group_page_count(op, "r0") > 2

    def test_reserve_auto_resets_after_allocation(self):
        """After decode allocates for reserve, subsequent steps need no extra pages if reserve is small."""
        s = Scheduler(make_config(prefix_granularity=16, num_device_pages=1024))
        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # → PrefillDone
        s.next_execution_plan()  # PrefillDone → Decoding (reserve consumed)
        # Set a large reserve; this will allocate 1 extra page next decode step.
        s.advance(make_update_reserve_event("r0", 16))
        s.next_execution_plan()  # Decoding: allocates 1 extra page for reserve=16
        advance_forward(s, "r0", tokens=[99])

        # Next decode: set reserve=0 (small), tail has capacity → no extra page
        s.advance(make_update_reserve_event("r0", 0))
        next_plan = s.next_execution_plan()
        assert first_group_page_count(next_plan.forward[0], "r0") == 2

    def test_reserve_updated_during_decoding(self):
        """UpdateReserveNumTokens applied while already Decoding takes effect next decode step."""
        s = Scheduler(make_config(prefix_granularity=16, num_device_pages=1024))
        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # → PrefillDone
        s.next_execution_plan()  # PrefillDone → Decoding (reserve consumed, tail has 8 free slots)
        # r0 is now Decoding with reserve=-1. Provide reserve=16 for next decode step.
        s.advance(make_update_reserve_event("r0", 16))

        next_plan = s.next_execution_plan()  # allocates 1 extra page for reserve=16
        assert first_group_page_count(next_plan.forward[0], "r0") == 2

    def test_reserve_on_prefill_done_state(self):
        """UpdateReserveNumTokens can only be applied in Decoding state (not PrefillDone).

        PrefillDone carries its own built-in reserve (decode_input_tokens=1 by default).
        To test extra pages, transition to Decoding first, then set a large reserve.
        """
        s = Scheduler(make_config(prefix_granularity=16, num_device_pages=1024))
        submit(s, "r0", list(range(8)))
        prefill_plan = s.next_execution_plan()  # → PrefillDone
        assert prefill_plan.forward[0].num_extends() > 0

        # PrefillDone uses its built-in reserve (decode_input_tokens=1): tail has capacity → sizes[0]==0.
        first_decode = s.next_execution_plan()  # PrefillDone → Decoding
        assert first_decode.forward[0].num_extends() == 0
        assert first_group_page_count(first_decode.forward[0], "r0") == 1

        # Now r0 is Decoding. Set reserve=16 which needs 1 extra page.
        s.advance(make_update_reserve_event("r0", 16))
        decode_plan = s.next_execution_plan()
        op = decode_plan.forward[0]
        assert op.num_extends() == 0
        assert first_group_page_count(op, "r0") == 2

    def test_reserve_independent_per_request(self):
        """Reserve settings on one request do not affect another in the same batch."""
        s = Scheduler(
            make_config(prefix_granularity=16, num_device_pages=1024, max_batch_size=8)
        )
        # Submit both together so they are both Submitted at the first plan → both become PrefillDone.
        submit(s, "r0", list(range(8)))
        submit(s, "r1", list(range(8)))
        s.next_execution_plan()  # Both r0 and r1 → PrefillDone (processed together)
        # First decode: both PrefillDone → Decoding using built-in reserve.
        s.next_execution_plan()  # Both → Decoding
        # Now both are Decoding with reserve=-1. Set large reserve on r0 only.
        s.advance(make_update_reserve_event("r0", 16))
        s.advance(make_update_reserve_event("r1", 0))  # r1: just clear reserve

        decode_plan = s.next_execution_plan()
        op = decode_plan.forward[0]
        r0_idx = op.request_ids.index("r0")
        r1_idx = op.request_ids.index("r1")
        first_table = next(iter(dict(op.block_tables).values()))
        assert len([page for page in first_table[r0_idx] if page >= 0]) == 2
        assert len([page for page in first_table[r1_idx] if page >= 0]) == 1


# ---------------------------------------------------------------------------
# DecodeInputIds
# ---------------------------------------------------------------------------


class TestDecodeInputIds:
    """Verify that ForwardBatch.decode_input_ids is populated correctly."""

    def test_normal_decode_has_minus_one(self):
        """Normal decode (not recovered from Retract) yields decode_input_ids == [-1]."""
        s = Scheduler(make_config(prefix_granularity=16, num_device_pages=1024))
        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # Submitted → PrefillDone
        decode_plan = s.next_execution_plan()  # PrefillDone → Decoding
        op = decode_plan.forward[0]
        assert len(op.decode_input_ids) == 1
        assert op.decode_input_ids[0] == -1

    def test_mixed_batch_decode_input_ids_length(self):
        """decode_input_ids has one entry per decode request; all -1 for normal decodes."""
        cfg = make_config(
            prefix_granularity=16, num_device_pages=1024, max_batch_size=8
        )
        cfg.enable_mixed_prefill_decode = True
        s = Scheduler(cfg)
        # Bring r0 to Decoding.
        submit(s, "r0", list(range(8)))
        s.next_execution_plan()  # r0 → PrefillDone
        s.next_execution_plan()  # r0 → Decoding
        advance_forward(s, "r0", tokens=[99])

        # Submit r1 so that next plan has one prefill + one decode.
        submit(s, "r1", list(range(8)))
        mixed_plan = s.next_execution_plan()
        op = mixed_plan.forward[0]
        num_decodes = len(op.request_ids) - op.num_extends()
        assert len(op.decode_input_ids) == num_decodes
        assert all(did == -1 for did in op.decode_input_ids)
