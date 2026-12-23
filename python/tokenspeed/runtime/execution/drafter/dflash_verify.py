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

"""DFlash policy integration; device storage and topology stay drafter-owned."""

from dataclasses import dataclass
from time import perf_counter

import torch

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
)
from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    AdaptiveVerifyController,
    GlooVerifyBudgetTransport,
    VerifyBudgetPacket,
)
from tokenspeed.runtime.execution.drafter.verify_online import (
    OnlineVerifyCalibration,
    prefix_lengths,
    proposal_features,
    write_prefix_layout,
)


def seed_profile_sparse_proposals(sparse, slots, *, width):
    """Write nondegenerate startup laws using the recorded tables' integer types."""
    sparse.q[slots] = 1.0 / sparse.q.shape[-1]
    sparse.slot[slots] = (
        torch.arange(width, dtype=sparse.slot.dtype, device=sparse.slot.device) - 1
    )
    sparse.pos[slots] = 0
    sparse.q_ids[slots] = torch.arange(
        sparse.q.shape[-1], dtype=sparse.q_ids.dtype, device=sparse.q_ids.device
    )


def dense_draft_confidence(table, slots, tokens):
    """Read the recorded q for this batch in target-vocabulary coordinates."""
    q = table.index_select(0, slots)[:, :-1]
    safe_tokens = tokens.long().clamp(0, q.shape[-1] - 1)
    selected = q.gather(2, safe_tokens.unsqueeze(-1)).squeeze(-1)
    maxima = q.amax(-1)
    valid = (tokens == safe_tokens) & (selected > 0) & (selected <= 1) & (maxima <= 1)
    stats = torch.stack((maxima, selected, (1 - maxima).clamp_min(0)), dim=-1)
    return stats.masked_fill(~valid.unsqueeze(-1), 0)


def proposal_statistics(states, slots, tokens, *, width):
    """Reduce sparse laws or dense rows without gathering dense vocabulary data."""
    compact = getattr(states, "draft_confidence", None)
    if compact is not None:
        stats = compact.index_select(0, slots)[:, : width - 1]
        maxima, selected, excluded = stats.unbind(-1)
        valid = (
            torch.isfinite(stats).all(-1)
            & (selected > 0)
            & (selected <= maxima)
            & (excluded >= 0)
            & (excluded <= 1)
        )
    elif states.future_draft_q is not None:
        sparse = states.future_draft_q
        records = sparse.slot.index_select(0, slots)[:, 1:width].long()
        q = sparse.q.index_select(0, slots)
        records_ok = (records >= 0) & (records < q.shape[1])
        record = records.clamp(0, q.shape[1] - 1)
        laws = q.gather(1, record[:, :, None].expand(-1, -1, q.shape[-1]))
        maxima, peak = laws.max(-1)
        lanes = torch.arange(q.shape[-1], device=q.device)
        excluded = laws.masked_fill(lanes == peak[:, :, None], 0).sum(-1)
        # pos stores the actual sampled lane, including duplicate token IDs.
        positions = sparse.pos.index_select(0, slots)[:, 1:width].long()
        selected = laws.gather(
            2, positions.clamp(0, q.shape[-1] - 1)[:, :, None]
        ).squeeze(-1)
        valid = records_ok & (positions >= 0) & (positions < q.shape[-1])
    elif states.draft_probs is not None:
        q = states.draft_probs
        if q.device.type in ("cpu", "npu"):
            maxima, selected, _ = dense_draft_confidence(q, slots, tokens).unbind(-1)
        else:
            from tokenspeed_kernel.ops.sampling.packed_verify import proposal_row_maxima

            maxima, selected = proposal_row_maxima(q, slots, tokens)
        excluded = (1 - maxima).clamp_min(0)
        valid = torch.ones_like(maxima, dtype=torch.bool)
    else:
        maxima = torch.zeros_like(tokens, dtype=torch.float32)
        selected, excluded = maxima, maxima
        valid = torch.zeros_like(tokens, dtype=torch.bool)
    valid = (
        valid
        & torch.isfinite(maxima)
        & (maxima > 0)
        & (maxima <= 1)
        & ((maxima < 1) | (excluded > 0) | (compact is not None))
    )
    return maxima, selected, excluded, valid


@dataclass
class _FeedbackCopy:
    scores: torch.Tensor
    lengths: torch.Tensor
    event: torch.cuda.Event

    def is_ready(self):
        return self.event.query()

    def read(self):
        return (self.scores.tolist(), self.lengths.tolist())


def measure_dflash_profile(
    replay,
    prepare,
    *,
    grammar,
    nan_guard,
    batch_size,
    width,
    device,
    host_group,
    warmup,
    samples,
):
    """Profile one captured tier, with one grammar batch per actual replay."""
    from tokenspeed.runtime.execution.drafter.verify_startup import (
        measure_startup_graph,
    )
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    def prepare_replay():
        prepare()
        if grammar is not None:
            grammar.add_batch(
                grammars=[None] * batch_size,
                bs=batch_size,
                has_candidates=False,
                output_layout=ForwardOutputLayout(0, 0, batch_size, width),
            )

    nan_guard.reset(batch_size)
    try:
        timings = measure_startup_graph(
            replay,
            prepare_replay,
            device=device,
            host_group=host_group,
            warmup=warmup,
            samples=samples,
        )
        flags = nan_guard.flags_cpu
        # flags_cpu initiates a fresh asynchronous copy after the timed replays.
        torch.get_device_module(device).synchronize(device)
        return timings, flags is None or not bool(flags.any())
    finally:
        if grammar is not None:
            torch.get_device_module(device).synchronize(device)
            grammar.reset_state()


class DFlashVerifyState:
    """Calibrated DFlash chain verification with common graph capacities.

    CPU capacity selection sees completed N-2 feedback. GPU prefix selection
    uses current causal proposal features before target verification.
    """

    def __init__(
        self,
        *,
        width,
        max_bs,
        device,
        single_rank,
        host_group=None,
        tp_size=1,
        rank=0,
        variants=("default",),
    ):
        self.width = width
        self.device = torch.device(device)
        self.supports_packed_verify = (
            single_rank or host_group is not None
        ) and self.device.type == "cuda"
        self.variants = tuple(dict.fromkeys(("default", *variants)))
        self.variant_ids = {v: i for i, v in enumerate(self.variants)}
        self.host_group = host_group
        self.veto_header = torch.empty(5, dtype=torch.int64, device="cpu")
        self.veto_header_view = self.veto_header.numpy()
        self.tp_size = tp_size
        self.rank = rank
        self.world_size = (
            1 if host_group is None else torch.distributed.get_world_size(host_group)
        )
        self.transport = (
            GlooVerifyBudgetTransport(
                group=host_group, max_bs=max_bs, draft_width=width - 1
            )
            if self.world_size > tp_size
            else None
        )
        self.active = torch.zeros(max_bs, dtype=torch.bool, device=device)
        self.starts = torch.empty(max_bs + 1, dtype=torch.int64, device=device)
        self.rows = torch.empty(max_bs * width, dtype=torch.int64, device=device)
        self.live = torch.empty(max_bs * width, dtype=torch.bool, device=device)
        self.online = OnlineVerifyCalibration(max_bs, width, device)
        self.tp_group = None
        self.tp_leader = 0
        self.feedback_ring = []
        if self.supports_packed_verify:
            self.feedback_ring = [
                (
                    torch.empty(
                        (max_bs, width - 1),
                        dtype=torch.float32,
                        device="cpu",
                        pin_memory=True,
                    ),
                    torch.empty(
                        max_bs, dtype=torch.int32, device="cpu", pin_memory=True
                    ),
                    torch.cuda.Event(),
                )
                for _ in range(3)
            ]
        self.feedback_cursor = 0

    @classmethod
    def create(cls, *, width, max_bs, device, mapping, variants):
        from tokenspeed.runtime.execution.drafter.verify_budget import (
            VerifyBudgetPolicy,
        )
        from tokenspeed.runtime.execution.drafter.verify_calibration import (
            VerifyCostTable,
        )
        from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback

        if (
            mapping.pp_size != 1
            or mapping.attn.qcp_size != 1
            or mapping.attn.kvp_size != 1
        ):
            raise ValueError(
                "adaptive DFlash requires PP1 without query or KV context sharding"
            )
        if mapping.lm_head.tp_size > mapping.attn.tp_size:
            raise ValueError("adaptive DFlash requires a rank-local vocabulary head")
        group = None
        if mapping.world_size > 1:
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager,
            )

            ranks = tuple(range(mapping.world_size))
            process_group_manager.init_process_group(
                ranks, backend="gloo", name="dflash_verify"
            )
            group = process_group_manager.get_process_group(
                "gloo", ranks, name="dflash_verify"
            )
        state = cls(
            width=width,
            max_bs=max_bs,
            device=device,
            single_rank=mapping.world_size == 1,
            host_group=group,
            tp_size=mapping.attn.tp_size,
            rank=mapping.rank,
            variants=variants,
        )
        if mapping.attn.tp_size > 1:
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager,
            )

            state.tp_group = process_group_manager.get_device_process_group(
                mapping.attn.tp_group
            )
            state.tp_leader = mapping.attn.tp_group[0]
            state.broadcast(state.starts)
        controller = AdaptiveVerifyController(
            policy=VerifyBudgetPolicy(
                True, 1, width, 0.02, reserve_padding_anchors=False
            ),
            feedback=VerifyFeedback(draft_width=width - 1),
            costs=VerifyCostTable(),
        )
        return controller, state

    def validate(self, *, sampler_kinds, proposal_kind, participants):
        if not all(participants):
            raise ValueError(
                "adaptive DFlash requires packed verification support from its participants"
            )
        if proposal_kind not in sampler_kinds:
            raise ValueError(
                f"sampler does not support packed {proposal_kind} verification"
            )

    def prepare_requests(self, actual_bs):
        torch.lt(
            torch.arange(self.active.numel(), device=self.device),
            actual_bs,
            out=self.active,
        )

    def query_capacities(self, batch_size):
        widths = {max(1, self.width // 2), max(1, 3 * self.width // 4), self.width}
        if self.width >= 16:
            widths.add(self.width // 4)
        return tuple(batch_size * w for w in sorted(widths))

    def _fill(self, bs, query_capacity, *, replay_variant="default"):
        # Only shape and graph identity are selected on the host. Device CSR
        # contents are published at target_forward_context on every replay.
        return AdaptiveVerifyLayout(
            query_capacity,
            self.width,
            self.starts[: bs + 1],
            self.rows[:query_capacity],
            self.live[:query_capacity],
            replay_variant,
        )

    def capture_layout(self, *, batch_size, query_capacity):
        self.prepare_requests(batch_size)
        layout = self._fill(batch_size, query_capacity)
        width, extra = divmod(query_capacity, batch_size)
        qlens = torch.full((batch_size,), width, device=self.device, dtype=torch.int64)
        qlens.add_(torch.arange(batch_size, device=self.device) < extra)
        write_prefix_layout(qlens, layout)
        return layout

    def allocate(self, *, graph_bs, query_capacity, replay_variant="default"):
        return self._fill(graph_bs, query_capacity, replay_variant=replay_variant)

    def broadcast(self, tensor):
        if self.tp_group is not None:
            torch.distributed.broadcast(tensor, src=self.tp_leader, group=self.tp_group)

    def prepare_step(self, states, buffers, pools, *, bs, layout):
        slots = buffers.verify_slots(buffers.req_pool_indices_buf[:bs])
        tokens = buffers.input_ids_buf[: bs * self.width].view(bs, self.width)[:, 1:]
        greedy = (pools.top_k[slots] == 1) | (pools.temperature[slots] <= 0)
        maxima, selected, excluded, valid = proposal_statistics(
            states, slots, tokens, width=self.width
        )
        pos_valid = ~greedy[:, None] & valid.to(torch.int32).cumprod(1).bool()
        feature, surprise = proposal_features(maxima, selected, excluded, pos_valid)
        # Replicated TP observations and features must fit the same model.
        self.broadcast(feature)
        self.broadcast(surprise)
        self.broadcast(pos_valid)
        pred = self.online.predict(feature, surprise, pos_valid)
        if layout is not None:
            qlens = prefix_lengths(pred, self.active[:bs], layout.query_capacity)
            self.broadcast(qlens)
            write_prefix_layout(qlens, layout)

    def select(
        self,
        controller,
        *,
        actual_bs,
        graph_bs,
        native_required,
        replay_variant="default",
    ):
        dist = torch.distributed
        full = graph_bs * self.width
        # Only a bound over *all* measured contexts is safe before exchange.
        # Idle ranks have no local sampling variant, so consider every variant.
        # Put this veto in the existing collective rather than skipping it
        # independently: ranks may disagree on occupancy, variant or graph B.
        variants = (replay_variant,) if actual_bs else self.variants
        native_required = native_required or not any(
            controller.can_pack(graph_bs=graph_bs, replay_variant=v) for v in variants
        )
        # Every peer enters the same veto collective, including idle ranks.
        if self.host_group is not None and self.transport is None:
            # Joint graph capacity is independent of local request occupancy.
            variant_id = self.variant_ids.get(replay_variant, -1)
            native_required = native_required or (actual_bs > 0 and variant_id < 0)
            absent = -len(self.variants) - 1
            self.veto_header_view[:] = (
                int(native_required),
                variant_id if actual_bs else absent,
                -variant_id if actual_bs else absent,
                graph_bs,
                -graph_bs,
            )
            dist.all_reduce(
                self.veto_header, op=dist.ReduceOp.MAX, group=self.host_group
            )
            veto, variant, neg_variant, batch, neg_batch = (
                self.veto_header_view.tolist()
            )
            native_required = (
                bool(veto) or variant != -neg_variant or batch != -neg_batch
            )
            if not native_required:
                replay_variant = self.variants[variant]

        if self.transport is not None:
            variant_id = self.variant_ids.get(replay_variant, -1) if actual_bs else -1
            native_required = native_required or (actual_bs > 0 and variant_id < 0)
            packet = (
                VerifyBudgetPacket(controller.round_id, actual_bs, None, None)
                if native_required
                else controller.local_packet(actual_bs)
            )
            agreed = self.transport.exchange_admitted(
                packet,
                native_required=native_required,
                variant_id=variant_id,
                graph_bs=graph_bs,
            )
            if agreed is None:
                return None
            packets, variant_id = agreed
            replay_variant = self.variants[variant_id]
            controller.round_id += 1
            leaders = tuple(range(0, self.world_size, self.tp_size))
            # All TP copies consume their leader's feedback; an idle leader
            # contributes no reward, and a late nonleader cannot veto it.
            rank_sizes = tuple(p.actual_bs for p in packets)
            if any(
                rank_sizes[i] != rank_sizes[i // self.tp_size * self.tp_size]
                for i in range(self.world_size)
            ):
                raise ValueError("adaptive DFlash TP request counts disagree")
            packets = tuple(
                packets[i // self.tp_size * self.tp_size]
                for i in range(self.world_size)
            )
            decision = controller.select(
                packets,
                graph_bs=graph_bs,
                rank_sizes=rank_sizes,
                reward_indices=leaders,
                replay_variant=replay_variant,
            )
            selected = decision.query_capacity
        else:
            if native_required:
                return None
            packet = controller.local_packet(actual_bs)
            # TP rank zero is authoritative for both the tier and prefix scores.
            selected = full
            if self.rank == 0 and controller.policy.admits(
                batch_size=actual_bs, graph_batch_size=graph_bs
            ):
                decision = controller.select(
                    (packet,),
                    graph_bs=graph_bs,
                    rank_sizes=(actual_bs,),
                    reward_indices=(0,),
                    replay_variant=replay_variant,
                )
                selected = decision.query_capacity
            if self.host_group is not None:
                payload = torch.tensor([selected], dtype=torch.int64, device="cpu")
                dist.broadcast(payload, src=0, group=self.host_group)
                selected = int(payload[0])
        if selected == full:
            return None
        return self.allocate(
            graph_bs=graph_bs,
            query_capacity=selected,
            replay_variant=replay_variant,
        )

    def finish_round(self, controller, states, buffers, *, actual_bs, outcomes, qlens):
        accepted, ended = (t[:actual_bs] for t in outcomes)
        self.broadcast(accepted)
        self.broadcast(ended)
        self.online.observe_step(accepted, ended, qlens[:actual_bs])
        controller.poll()
        if self.rank % self.tp_size:
            return
        snapshot = controller.feedback.snapshot()
        if len(snapshot) != actual_bs or not actual_bs or not self.feedback_ring:
            return
        scores, lengths, event = self.feedback_ring[self.feedback_cursor]
        if any(copy.event is event for _, copy in controller.pending):
            return
        scores[:actual_bs].copy_(
            self.online.feedback_logits(actual_bs), non_blocking=True
        )
        lengths[:actual_bs].copy_(buffers.seq_lens_buf[:actual_bs], non_blocking=True)
        event.record()
        controller.enqueue(
            snapshot, _FeedbackCopy(scores[:actual_bs], lengths[:actual_bs], event)
        )
        self.feedback_cursor = (self.feedback_cursor + 1) % len(self.feedback_ring)

    @torch.inference_mode()
    def profile_startup(self, controller, executor):
        """Measure captured decode tiers against disjoint synthetic cache pages."""
        runner = executor.forward_step
        if runner.disable:
            return
        variants = runner.sampling_backend.packed_profile_variants(self.width)
        for variant in variants:
            self._profile_variant(controller, executor, variant)

    def _profile_variant(self, controller, executor, variant):
        import numpy as np

        from tokenspeed.runtime.execution.drafter.verify_calibration import (
            STARTUP_CONTEXT_ENDPOINTS,
            STARTUP_MEASURED_REPLAYS,
            STARTUP_WARMUP_REPLAYS,
            VerifyCalibration,
        )
        from tokenspeed.runtime.execution.drafter.verify_startup import (
            agree_startup_profile,
            plan_profile_cache,
            preserve_profile_tensors,
            profile_context_endpoints,
            profile_decode_context,
        )

        runner = executor.forward_step
        if runner.disable:
            return
        arena = runner.token_to_kv_pool.arena
        ib = runner.input_buffers
        maximum = int(executor.config.context_len)
        profiles = []
        for bs in sorted({bs for _, bs in runner.graphs}):
            capacities = self.query_capacities(bs)
            graphs = {
                q: runner.decode_graph_for_profile(
                    bs=bs, query_tokens=q, variant=variant
                )
                for q in capacities
            }
            if not agree_startup_profile(
                available=all(graph is not None for graph in graphs.values()),
                batch_size=bs,
                context_length=maximum,
                capacities=capacities,
                host_group=self.host_group,
            ):
                continue

            def cache_plan(context_length):
                return plan_profile_cache(
                    arena.cache_group_specs,
                    virtual_packing=arena.runtime_contract.virtual_packing,
                    page_counts=arena.cache_group_page_counts,
                    batch_size=bs,
                    context_length=context_length,
                    verify_width=self.width,
                    overlap_schedule_depth=runner.overlap_schedule_depth,
                )

            feasible_endpoints = profile_context_endpoints(
                STARTUP_CONTEXT_ENDPOINTS,
                max_positions=maximum,
                verify_width=self.width,
                draft_width=self.width,
                fits=lambda context: cache_plan(context) is not None,
                host_group=self.host_group,
            )
            lower = 1
            for context in feasible_endpoints:
                measured_context = profile_decode_context(
                    context,
                    max_positions=maximum,
                    verify_width=self.width,
                    draft_width=self.width,
                )
                plan = cache_plan(measured_context)
                if not agree_startup_profile(
                    available=plan is not None,
                    batch_size=bs,
                    context_length=context,
                    capacities=capacities,
                    host_group=self.host_group,
                ):
                    lower = context + 1
                    continue
                assert plan is not None
                tables = {
                    g.group_id: torch.tensor(
                        g.block_tables(), dtype=torch.int32, device=self.device
                    )
                    for g in plan
                }
                blocks = {
                    g.group_id: np.arange(g.first_page, g.page_stop, dtype=np.int32)
                    for g in plan
                }
                tensors = [
                    ib.input_ids_buf[: bs * self.width],
                    ib.positions_buf[: bs * self.width],
                    ib.mrope_positions_buf[:, : bs * self.width],
                    ib.input_lengths_buf[:bs],
                    ib.req_pool_indices_buf[:bs],
                    ib.state_write_req_pool_indices_buf[:bs],
                    ib.invalid_drafts_buf[:bs],
                    ib.force_single_token_verify_buf[:bs],
                    ib.seq_lens_buf[:bs],
                    ib.input_start_offsets_buf[: bs + 1],
                    ib.active_request_mask_buf,
                    self.active,
                ]
                for owner in executor.slot_state_exporters():
                    for slot in range(bs):
                        tensors.extend(owner.slot_state_rows(slot))
                measurements = {}
                try:
                    with runner.decode_profile_metadata(
                        bs=bs, variant=variant, block_tables=tables
                    ) as prepare_metadata, preserve_profile_tensors(tensors):
                        arena.zero_blocks(blocks)
                        slots = torch.arange(
                            bs, device=self.device, dtype=ib.req_pool_indices_buf.dtype
                        )
                        ib.req_pool_indices_buf[:bs].copy_(slots)
                        ib.invalid_drafts_buf[:bs].zero_()
                        ib.force_single_token_verify_buf[:bs].zero_()
                        ib.state_write_req_pool_indices_buf[:bs].copy_(slots)
                        for capacity, graph in graphs.items():

                            def prepare():
                                ib.input_ids_buf[: bs * self.width].copy_(
                                    (
                                        torch.arange(
                                            bs * self.width,
                                            dtype=ib.input_ids_buf.dtype,
                                            device=self.device,
                                        )
                                        + 17
                                    )
                                    % runner.vocab_size
                                )
                                ib.positions_buf[: bs * self.width].copy_(
                                    torch.arange(
                                        measured_context - self.width,
                                        measured_context,
                                        dtype=ib.positions_buf.dtype,
                                        device=self.device,
                                    ).repeat(bs)
                                )
                                ib.mrope_positions_buf[:, : bs * self.width].copy_(
                                    ib.positions_buf[: bs * self.width].unsqueeze(0)
                                )
                                ib.input_lengths_buf[:bs].fill_(self.width)
                                ib.seq_lens_buf[:bs].fill_(measured_context)
                                ib.input_start_offsets_buf[: bs + 1].copy_(
                                    torch.arange(
                                        bs + 1,
                                        dtype=ib.input_start_offsets_buf.dtype,
                                        device=self.device,
                                    )
                                    * self.width
                                )
                                pools = (
                                    runner.sampling_backend.speculative_sampling_pools()
                                )
                                top_k, top_p = (
                                    runner.sampling_backend.packed_profile_sampling_parameters(
                                        variant
                                    )
                                )
                                pools.temperature.index_fill_(0, slots, 1.0)
                                pools.top_k.index_fill_(0, slots, top_k)
                                pools.top_p.index_fill_(0, slots, top_p)
                                states = executor.runtime_states
                                # Synthetic candidates are unrelated to the q
                                # emitted by the previous replay. Never reuse it.
                                states.reset_draft_probs(slots)
                                self.prepare_requests(bs)
                                if states.draft_probs is not None:
                                    states.draft_probs[slots, :-1] = (
                                        1.0 / states.draft_probs.shape[-1]
                                    )
                                if states.future_draft_q is not None:
                                    sparse = states.future_draft_q
                                    seed_profile_sparse_proposals(
                                        sparse, slots, width=self.width
                                    )
                                    ib.input_ids_buf[: bs * self.width].view(
                                        bs, self.width
                                    )[:, 1:] = 0

                                states.record_draft_samples(
                                    slots,
                                    ib.input_ids_buf[: bs * self.width].view(
                                        bs, self.width
                                    )[:, 1:],
                                    step=0,
                                )
                                states.valid_cache_lengths[:bs].fill_(
                                    measured_context - self.width
                                )
                                states.spec_candidates_ready[:bs].fill_(True)
                                states.stopped[:bs].zero_()
                                states.stop_token_ids[:bs].fill_(-1)
                                states.token_limits[:bs].fill_(
                                    torch.iinfo(torch.int32).max
                                )

                            def replay():
                                # Measure layout publication and the actual replay, not an aliased page-0 graph.
                                prepare_metadata(capacity)
                                graph.replay()

                            measurements[capacity], valid = measure_dflash_profile(
                                replay,
                                prepare,
                                grammar=runner.capturable_grammar,
                                nan_guard=executor.nan_guard,
                                batch_size=bs,
                                width=self.width,
                                device=self.device,
                                host_group=self.host_group,
                                warmup=STARTUP_WARMUP_REPLAYS,
                                samples=STARTUP_MEASURED_REPLAYS,
                            )
                            if not agree_startup_profile(
                                available=valid,
                                batch_size=bs,
                                context_length=context,
                                capacities=(capacity,),
                                host_group=self.host_group,
                            ):
                                raise RuntimeError("non-finite DFlash startup profile")
                finally:
                    torch.cuda.synchronize(self.device)
                    arena.zero_blocks(blocks)
                    executor.nan_guard.reset(0)
                profiles.append(
                    VerifyCalibration.measure(
                        batch_size=bs,
                        min_context=lower,
                        max_context=context,
                        verify_width=self.width,
                        native_samples=measurements[bs * self.width],
                        adaptive_samples={
                            q: v
                            for q, v in measurements.items()
                            if q != bs * self.width
                        },
                        minimum_samples=STARTUP_MEASURED_REPLAYS,
                    )
                )
                lower = context + 1

        # Measure the host decision itself on the installed profiles. Layout
        # allocation and metadata are already included in the replay cost.
        controller.costs.install(variant, tuple(profiles), policy_ms=0.0)
        policy_ms = 0.0
        for profile in profiles:
            packet = VerifyBudgetPacket(
                0,
                profile.batch_size,
                ((0.0,) * (self.width - 1),) * profile.batch_size,
                (profile.min_context, profile.max_context),
            )
            start = perf_counter()
            for _ in range(8):
                if self.host_group is not None and self.transport is None:
                    header = torch.zeros(5, dtype=torch.int64, device="cpu")
                    torch.distributed.all_reduce(
                        header, op=torch.distributed.ReduceOp.MAX, group=self.host_group
                    )
                if self.transport is not None:
                    agreed = self.transport.exchange_admitted(
                        packet,
                        native_required=False,
                        variant_id=self.variant_ids[variant],
                        graph_bs=profile.batch_size,
                    )
                    if agreed is None:
                        raise RuntimeError("startup policy agreement failed")
                    packets, _ = agreed
                    controller.select(
                        packets,
                        graph_bs=profile.batch_size,
                        rank_sizes=(profile.batch_size,) * self.world_size,
                        reward_indices=range(0, self.world_size, self.tp_size),
                        replay_variant=variant,
                    )
                else:
                    if self.rank == 0:
                        controller.select(
                            (packet,),
                            graph_bs=profile.batch_size,
                            rank_sizes=(profile.batch_size,),
                            reward_indices=(0,),
                            replay_variant=variant,
                        )
                    if self.host_group is not None:
                        payload = torch.zeros(1, dtype=torch.int64, device="cpu")
                        torch.distributed.broadcast(
                            payload, src=0, group=self.host_group
                        )
            policy_ms = max(policy_ms, (perf_counter() - start) * 1000 / 8)
        if self.host_group is not None:
            cost = torch.tensor(policy_ms, dtype=torch.float64, device="cpu")
            torch.distributed.all_reduce(
                cost, op=torch.distributed.ReduceOp.MAX, group=self.host_group
            )
            policy_ms = float(cost)
        controller.costs.install(variant, tuple(profiles), policy_ms=policy_ms)
