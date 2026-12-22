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

"""Ascend NPU adaptive DFlash policy integration and multi-node provider."""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple

import torch

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
)
from tokenspeed.runtime.execution.drafter.dflash_controller import (
    AdaptiveVerifyController,
    GlooVerifyBudgetTransport,
    LocalVerifyBudgetTransport,
    VerifyBudgetBatch,
    VerifyBudgetPacket,
)
from tokenspeed.runtime.execution.drafter.dflash_verify import (
    measure_dflash_profile,
    proposal_statistics,
    seed_profile_sparse_proposals,
)
from tokenspeed.runtime.execution.drafter.verify_online import (
    OnlineVerifyCalibration,
    proposal_features,
    write_prefix_layout,
)

logger = logging.getLogger(__name__)


def ascend_prefix_lengths(
    pred_a, active, capacity, force_full_width=None, *, protect_first_draft: bool
):
    """Ascend-specific exact top-M survival with optional full-width reservation.

    Uses a deterministic pairwise tie-break over the small Ascend decode
    frontier (avoiding backend-specific stable-sort behavior) while leaving
    #4351's GPU ``verify_online.prefix_lengths`` argsort path untouched.

    Caller precondition: on device tensors (CUDA/NPU), ``capacity`` must be at
    least ``active.sum()`` (every captured decode bucket enforces this; checking
    it inside a captured graph would force a host sync). On CPU tensors,
    ``capacity < active.sum()`` raises ``ValueError``.

    When ``force_full_width`` makes ``active + width * forced > capacity``
    infeasible, falls back cleanly by dropping the forced full-width reservation
    (graph-safe, zero device sync) so ``sum(qlens) <= capacity`` holds whenever
    the ``capacity >= active.sum()`` precondition holds.
    """
    if type(protect_first_draft) is not bool:
        raise ValueError("protect_first_draft must be a boolean")
    if capacity < 0:
        raise ValueError(f"capacity must be nonnegative, got {capacity}")
    bs, width = pred_a.shape
    survival = pred_a.clamp(1e-5, 1 - 1e-4).cumprod(1)
    active_count = active.sum()
    if active.device.type == "cpu" and int(active_count.item()) > capacity:
        raise ValueError(
            f"capacity {capacity} cannot cover {int(active_count.item())} active anchors"
        )
    forced = None if force_full_width is None else force_full_width & active
    if forced is not None:
        min_required = active_count + forced.sum() * width
        feasible = min_required <= capacity
        forced = forced & feasible
    eligible = active if forced is None else active & ~forced
    values = survival.masked_fill(~eligible[:, None], -1).T.flatten()
    if protect_first_draft:
        # Unconditional symmetric first-draft protection (q >= 2 when budget allows).
        # Add +2.0 to live survival so tie-breaking under tight budgets matches CPU
        # VerifyBudgetPolicy (higher survival wins first, then smaller position/request).
        first = values[:bs]
        order = torch.cat((torch.where(first >= 0, first + 2.0, first), values[bs:]))
    else:
        order = values
    # Flattening is position-major, so equal scores prefer smaller position then request.
    ids = torch.arange(values.numel(), device=values.device)
    ranks = (
        (order[None, :] > order[:, None])
        | ((order[None, :] == order[:, None]) & (ids[None, :] < ids[:, None]))
    ).sum(1)
    budget = (
        (capacity - active_count).clamp(0, bs * width)
        if forced is None
        else (capacity - active_count - forced.sum() * width).clamp(0, bs * width)
    )
    chosen = (ranks.view(width, bs).T < budget) & eligible[:, None]
    if forced is None:
        return active.long() + chosen.sum(1)
    return active.long() + forced.long() * width + chosen.sum(1)


class _PreparedSelection(NamedTuple):
    start_ns: int
    trace: dict | None
    native_required: bool
    packet: VerifyBudgetPacket | None
    variant_id: int | None
    early_native: bool = False


class DFlashAdaptiveVerify:
    def __init__(
        self,
        *,
        controller,
        provider,
    ):
        self.controller = controller
        self.provider = provider

    def validate(self, *, sampler_kinds, proposal_kind, participants):
        if not all(participants):
            raise ValueError(
                "adaptive DFlash requires packed verification support from its participants"
            )
        if proposal_kind not in sampler_kinds:
            raise ValueError(
                f"sampler does not support packed {proposal_kind} verification"
            )

    def select_layout(
        self,
        *,
        actual_bs,
        graph_bs,
        native_required,
        replay_variant="default",
        graph_bs_is_global=False,
    ):
        self.controller.poll()
        layout = self.provider.select(
            self.controller,
            actual_bs=actual_bs,
            graph_bs=graph_bs,
            native_required=native_required,
            replay_variant=replay_variant,
            graph_bs_is_global=graph_bs_is_global,
        )
        if native_required and layout is not None:
            raise ValueError(
                "topology provider must agree native sampling for this round"
            )
        return layout

    def global_graph_batch(self, ctx, graph_bs):
        return self.provider.global_graph_batch(ctx, graph_bs)


@dataclass
class _FeedbackCopy:
    scores: torch.Tensor
    lengths: torch.Tensor
    event: object

    def is_ready(self):
        return self.event.query()

    def read(self):
        return self.scores.tolist(), self.lengths.tolist()


class DefaultDFlashVerifyProvider:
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
        transport_type=GlooVerifyBudgetTransport,
        protect_first_draft: bool = False,
    ):
        if type(protect_first_draft) is not bool:
            raise ValueError("protect_first_draft must be a boolean")
        self.width = width
        self.protect_first_draft = protect_first_draft
        self.partial_feedback = (
            os.environ.get("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK", "0") == "1"
        )
        if self.partial_feedback and (tp_size != 1 or host_group is None):
            raise ValueError("partial feedback requires multi-rank DP with TP1")
        self.device = torch.device(device)
        self.supports_packed_verify = (
            single_rank or host_group is not None
        ) and self.device.type in ("cuda", "npu")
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
        self.reward_indices = tuple(range(0, self.world_size, self.tp_size))
        self.leader_indices = tuple(
            i // self.tp_size * self.tp_size for i in range(self.world_size)
        )
        if host_group is not None:
            flags = [None] * self.world_size
            torch.distributed.all_gather_object(
                flags, self.partial_feedback, group=host_group
            )
            if any(v != self.partial_feedback for v in flags):
                raise ValueError("partial feedback global contracts disagree")
        self.transport = (
            transport_type(group=host_group, max_bs=max_bs, draft_width=width - 1)
            if self.world_size > tp_size
            else None
        )
        self.starts = torch.empty(max_bs + 1, dtype=torch.int64, device=device)
        self.rows = torch.empty(max_bs * width, dtype=torch.int64, device=device)
        self.live = torch.empty(max_bs * width, dtype=torch.bool, device=device)
        self.scatter_rows = torch.empty(
            max_bs * width, dtype=torch.int64, device=device
        )
        self.online = OnlineVerifyCalibration(max_bs, width, device)
        self.cache_force_mask = (
            os.environ.get("TOKENSPEED_VERIFY_CACHE_FORCE_MASK") == "1"
        )
        self._last_force_mask = None
        self._last_force_buffer = None
        self.force_full_width = (
            torch.zeros(max_bs, dtype=torch.bool, device=device)
            if self.partial_feedback
            else None
        )
        self.stats = (
            {}
            if rank == 0 and os.environ.get("TOKENSPEED_VERIFY_STATS", "0") == "1"
            else None
        )
        if self.stats is not None:
            import atexit

            atexit.register(self._print_final_stats)
        self._feedback_graph = None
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
                    torch.get_device_module(self.device).Event(),
                )
                for _ in range(3)
            ]
        self.feedback_cursor = 0
        self.trace_every = int(os.environ.get("TOKENSPEED_VERIFY_TRACE_EVERY", "0"))
        if self.trace_every < 0:
            raise ValueError("verify trace interval must be nonnegative")
        self.trace_step = 0
        self._early_native_batches = frozenset()
        self._global_graph_scope = None
        from tokenspeed.runtime.execution.drafter.verify_sync import (
            HierarchicalVerifyBudgetTransport,
        )

        self.cpu_worker_safe = (
            type(self.transport) is LocalVerifyBudgetTransport
            or type(self.transport) is HierarchicalVerifyBudgetTransport
        )
        self.local_arrival_clock = type(self.transport) is LocalVerifyBudgetTransport
        # Only the local TP1 route can run the CPU decision without touching
        # torch distributed or CUDA on the worker.
        self.selection_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify")
            if self.cpu_worker_safe
            and (
                self.local_arrival_clock
                or os.environ.get("TOKENSPEED_VERIFY_HIERARCHICAL_OVERLAP", "0") == "1"
            )
            and self.tp_size == 1
            and os.environ.get("TOKENSPEED_VERIFY_OVERLAP", "1") == "1"
            else None
        )

    @classmethod
    def create(cls, drafter, *, protect_first_draft: bool):
        if type(protect_first_draft) is not bool:
            raise ValueError("protect_first_draft must be a boolean")
        from tokenspeed.runtime.execution.drafter.verify_budget import (
            VerifyBudgetPolicy,
        )
        from tokenspeed.runtime.execution.drafter.verify_calibration import (
            VerifyCostTable,
        )
        from tokenspeed.runtime.execution.drafter.verify_feedback import VerifyFeedback

        width = drafter.spec_num_tokens
        mapping = drafter.target_model.mapping
        if (
            mapping.pp_size != 1
            or mapping.attn.qcp_size != 1
            or mapping.attn.kvp_size != 1
        ):
            raise ValueError(
                "adaptive DFlash requires PP1 without query or KV context sharding"
            )
        if (
            mapping.lm_head.tp_size > mapping.attn.tp_size
            and drafter.device.type != "npu"
        ):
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
        from tokenspeed.runtime.execution.drafter.verify_sync import (
            select_verify_transport,
        )

        provider = cls(
            width=width,
            max_bs=drafter.input_buffers.max_bs,
            device=drafter.device,
            single_rank=mapping.world_size == 1,
            host_group=group,
            tp_size=mapping.attn.tp_size,
            rank=mapping.rank,
            variants=drafter._adaptive_sampler.packed_profile_variants(width),
            transport_type=select_verify_transport(mapping),
            protect_first_draft=protect_first_draft,
        )
        if mapping.attn.tp_size > 1:
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager,
            )

            provider.tp_group = process_group_manager.get_device_process_group(
                mapping.attn.tp_group
            )
            provider.tp_leader = mapping.attn.tp_group[0]
            provider.broadcast(provider.starts)
        controller = AdaptiveVerifyController(
            policy=VerifyBudgetPolicy(
                True,
                1,
                width,
                0.02,
                reserve_padding_anchors=False,
                protect_first_draft=provider.protect_first_draft,
            ),
            feedback=VerifyFeedback(draft_width=width - 1),
            costs=VerifyCostTable(),
            provider=provider,
        )
        return DFlashAdaptiveVerify(controller=controller, provider=provider)

    def global_graph_batch(self, ctx, graph_bs):
        from tokenspeed.runtime.execution.drafter.verify_sync import global_graph_batch

        return global_graph_batch(self._global_graph_scope, ctx, graph_bs)

    def is_native_full_batch(self, batch_size: int) -> bool:
        """Return True when ``batch_size`` only ever executes full-width native decode."""
        if batch_size <= 0:
            return False
        if batch_size in self._early_native_batches:
            return True
        return self.query_capacities(batch_size) == (batch_size * self.width,)

    def query_capacities(self, batch_size):
        if self.width == 8:
            if batch_size == 1:
                return (
                    (4, 8)
                    if os.environ.get("TOKENSPEED_VERIFY_DIAG_T4") == "1"
                    else (8,)
                )
            if batch_size in (4, 8):
                if os.environ.get("TOKENSPEED_VERIFY_DENSE_BUCKETS") == "1":
                    return tuple(range(8, batch_size * 8 + 1, batch_size))
                capacities = {batch_size * 4, 24, batch_size * 8}
                if os.environ.get("TOKENSPEED_VERIFY_DIAG_T12_T20") == "1":
                    capacities.update((12, 20))
                return tuple(sorted(capacities))
        widths = {max(1, self.width // 2), self.width}
        if self.width >= 16:
            widths.add(self.width // 4)
        return tuple(batch_size * w for w in sorted(widths))

    def _fill(self, bs, query_capacity, *, replay_variant="default"):
        # Only shape and graph identity are selected on the host. Device CSR
        # contents are published at target_forward_context on every replay.
        return AdaptiveVerifyLayout(
            query_capacity=query_capacity,
            candidate_width=self.width,
            query_start_loc=self.starts[: bs + 1],
            source_rows=self.rows[:query_capacity],
            live_rows=self.live[:query_capacity],
            replay_variant=replay_variant,
            widths=(),
            scatter_rows=self.scatter_rows[: bs * self.width],
        )

    def capture_layout(self, *, batch_size, query_capacity, replay_variant="default"):
        layout = self._fill(batch_size, query_capacity, replay_variant=replay_variant)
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
        active = buffers.active_request_mask_buf[:bs]
        eligible = ~greedy & active & ~buffers.force_single_token_verify_buf[:bs]
        can_observe = eligible[:, None] & valid.int().cumprod(1).bool()
        feature, surprise = proposal_features(maxima, selected, excluded, can_observe)
        # Replicated TP observations and features must fit the same model.
        self.broadcast(feature)
        self.broadcast(surprise)
        self.broadcast(can_observe)
        pred = self.online.predict(feature, surprise, can_observe)
        if layout is not None:
            qlens = ascend_prefix_lengths(
                pred,
                active,
                layout.query_capacity,
                force_full_width=(
                    None
                    if self.force_full_width is None
                    else self.force_full_width[:bs]
                ),
                protect_first_draft=self.protect_first_draft,
            )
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
        graph_bs_is_global=False,
    ):
        prepared = self._prepare_selection(
            controller,
            actual_bs=actual_bs,
            graph_bs=graph_bs,
            native_required=native_required,
            replay_variant=replay_variant,
            graph_bs_is_global=graph_bs_is_global,
        )
        plan = self._select(
            controller,
            actual_bs=actual_bs,
            graph_bs=graph_bs,
            replay_variant=replay_variant,
            prepared=prepared,
        )
        return self._finish_selection(controller, actual_bs, graph_bs, prepared, plan)

    @contextmanager
    def overlap_selection(
        self,
        controller,
        *,
        actual_bs,
        graph_bs,
        native_required,
        replay_variant,
        graph_bs_is_global=False,
    ):
        """Start CPU-only agreement while the forward thread stages inputs.

        The worker selects physical capacity T from completed feedback only.
        Drain the task on exceptions; CSR publication stays in the graph.
        """
        if self.selection_executor is None:
            yield None
            return
        prepared = self._prepare_selection(
            controller,
            actual_bs=actual_bs,
            graph_bs=graph_bs,
            native_required=native_required,
            replay_variant=replay_variant,
            graph_bs_is_global=graph_bs_is_global,
        )
        if prepared.early_native:
            self._record_stats(graph_bs, graph_bs * self.width, "early_native")
            yield lambda: None
            return
        round_id = controller.round_id
        future = self.selection_executor.submit(
            self._select,
            controller,
            actual_bs=actual_bs,
            graph_bs=graph_bs,
            replay_variant=replay_variant,
            prepared=prepared,
        )
        submitted = perf_counter_ns()

        def finish():
            trace = prepared.trace
            join_start = perf_counter_ns()
            plan = future.result()
            join_end = perf_counter_ns()
            if controller.round_id != round_id and self.local_arrival_clock:
                # Additional main-thread preparation plus the unhidden part
                # of the join. Exclude both overlap and any remaining wait
                # before the final peer arrived. Layout is in graph costs.
                last_arrival = (
                    int(self.transport.arrival_view[0])
                    + self.transport.wait_before_last_ns
                )
                exposed_skew = max(0, min(join_end, last_arrival) - join_start)
                controller.online_policy_ms = (
                    submitted - prepared.start_ns + join_end - join_start - exposed_skew
                ) / 1e6
            if trace is not None:
                trace["submit_end_ns"] = submitted
                trace["join_start_ns"] = join_start
                trace["join_end_ns"] = join_end
                trace["exposed_policy_ms"] = controller.online_policy_ms
            return self._finish_selection(
                controller, actual_bs, graph_bs, prepared, plan
            )

        try:
            yield finish
        finally:
            future.result()

    def _prepare_selection(
        self,
        controller,
        *,
        actual_bs,
        graph_bs,
        native_required,
        replay_variant,
        graph_bs_is_global=False,
    ):
        start = perf_counter_ns()
        # Agreed once at startup; no local occupancy/variant participates here.
        if graph_bs_is_global and graph_bs in self._early_native_batches:
            return _PreparedSelection(start, None, True, None, None, True)
        trace = None
        if self.trace_every:
            self.trace_step += 1
            if self.trace_step % self.trace_every == 0:
                trace = {
                    "rank": self.rank,
                    "step": self.trace_step,
                    "start_ns": start,
                    "actual_bs": actual_bs,
                    "graph_bs": graph_bs,
                }
        # Only a bound over *all* measured contexts is safe before exchange.
        # Idle ranks have no local sampling variant, so consider every variant.
        # Put this veto in the existing collective rather than skipping it
        # independently: ranks may disagree on occupancy, variant or graph B.
        variants = (replay_variant,) if actual_bs else self.variants
        native_required = native_required or not any(
            controller.can_pack(graph_bs=graph_bs, replay_variant=v) for v in variants
        )
        packet, variant_id = None, None
        if self.transport is not None:
            variant_id = self.variant_ids.get(replay_variant, -1) if actual_bs else -1
            native_required = native_required or (actual_bs > 0 and variant_id < 0)
            packet = (
                VerifyBudgetPacket(controller.round_id, actual_bs, None, None)
                if native_required
                else controller.local_packet(actual_bs)
            )
            if trace is not None:
                trace["scores"] = packet.scores
                trace["slots"] = (
                    [
                        (s.slot, s.epoch, s.generation)
                        for s in controller.feedback.snapshot()
                    ]
                    if actual_bs
                    else []
                )
                trace["context_bounds"] = packet.context_bounds
                trace["online_policy_ms"] = packet.policy_ms
        return _PreparedSelection(start, trace, native_required, packet, variant_id)

    def reset_force_mask(self):
        self._last_force_buffer = None
        self._last_force_mask = None
        if self.force_full_width is not None:
            self.force_full_width.zero_()

    def _publish_force_mask(self, mask, actual_bs):
        buffer = self.force_full_width
        if mask is None:
            mask = (False,) * actual_bs
        padded = (*mask, *((False,) * (buffer.numel() - len(mask))))
        if (
            self.cache_force_mask
            and buffer is self._last_force_buffer
            and padded == self._last_force_mask
        ):
            return
        # Torch owns the lifetime of each pending pinned source on async H2D.
        host = torch.tensor(
            padded, dtype=torch.bool, pin_memory=self.device.type != "cpu"
        )
        buffer.copy_(host, non_blocking=True)
        if self.cache_force_mask:
            self._last_force_buffer = buffer
            self._last_force_mask = padded

    def _finish_selection(self, controller, actual_bs, graph_bs, prepared, plan):
        trace = prepared.trace
        layout = None
        if trace is not None:
            trace["layout_start_ns"] = perf_counter_ns()
        if plan is not None and self.partial_feedback:
            self._publish_force_mask(prepared.packet.force_full_width, actual_bs)
        if plan is not None:
            selected, replay_variant = plan
            layout = self.allocate(
                graph_bs=graph_bs,
                query_capacity=selected,
                replay_variant=replay_variant,
            )
        if trace is not None:
            trace["end_ns"] = perf_counter_ns()
            trace["query_capacity"] = (
                graph_bs * self.width if layout is None else layout.query_capacity
            )
            logger.info("verify_trace %s", json.dumps(trace))
        return layout

    def _select(self, controller, *, actual_bs, graph_bs, replay_variant, prepared):
        if prepared.early_native:
            self._record_stats(graph_bs, graph_bs * self.width, "early_native")
            return None
        start, trace, native_required, packet, variant_id = prepared[:5]
        full = graph_bs * self.width
        # Every peer enters the same veto collective, including idle ranks.
        if self.host_group is not None and self.transport is None:
            dist = torch.distributed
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
            if trace is not None:
                trace["arrival_ns"] = perf_counter_ns()
            exchange = (
                self.transport.exchange_admitted_batch
                if self.tp_size == 1
                else self.transport.exchange_admitted
            )
            agreed = exchange(
                packet,
                native_required=native_required,
                variant_id=variant_id,
                graph_bs=graph_bs,
                trace=trace,
            )
            if trace is not None:
                trace["exchange_end_ns"] = perf_counter_ns()
            if agreed is None:
                self._record_stats(graph_bs, full, "admission_native")
                return None
            packets, variant_id = agreed
            replay_variant = self.variants[variant_id]
            controller.round_id += 1
            # All TP copies consume their leader's feedback; an idle leader
            # contributes no reward, and a late nonleader cannot veto it.
            rank_sizes = (
                packets.sizes
                if isinstance(packets, VerifyBudgetBatch)
                else tuple(p.actual_bs for p in packets)
            )
            if self.tp_size > 1:
                if any(
                    rank_sizes[i] != rank_sizes[leader]
                    for i, leader in enumerate(self.leader_indices)
                ):
                    raise ValueError("adaptive DFlash TP request counts disagree")
                # Preserve each participant's measured wait, even when its
                # confidence comes from the TP leader.
                packets = tuple(
                    replace(packets[leader], policy_ms=packets[i].policy_ms)
                    for i, leader in enumerate(self.leader_indices)
                )
            decision = controller.select(
                packets,
                graph_bs=graph_bs,
                rank_sizes=rank_sizes,
                reward_indices=self.reward_indices,
                replay_variant=replay_variant,
            )
            selected = decision.query_capacity
            self._record_stats(graph_bs, selected, decision.reason, packets)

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
        # Layout construction is already timed in the calibrated graph step.
        # Do not charge it again as online policy cost.
        end = perf_counter_ns()
        if type(self.transport) is LocalVerifyBudgetTransport:
            controller.online_policy_ms = (
                max(0, end - start - self.transport.wait_before_last_ns) / 1e6
            )
        elif self.host_group is None:
            controller.online_policy_ms = (end - start) / 1e6
        else:
            # Unsynchronized remote clocks cannot identify arrival skew.
            # Fall back to measured startup overhead, not a barrier wall time.
            controller.online_policy_ms = 0.0
        if trace is not None:
            trace["policy_end_ns"] = end
            trace["variant"] = replay_variant
        if selected == full:
            return None
        return selected, replay_variant

    def _record_stats(self, graph_bs, selected, reason, packets=None):
        if self.stats is None:
            return
        key = f"B{graph_bs}/T{selected}/{reason}"
        self.stats[key] = self.stats.get(key, 0) + 1
        if (
            isinstance(packets, VerifyBudgetBatch)
            and packets.force_full_width is not None
        ):
            n = int(packets.force_full_width.sum())
            self.stats["unknown_requests"] = self.stats.get("unknown_requests", 0) + n

    def _print_final_stats(self):
        # Once at NORMAL Python exit only; no per-step writes or device reads.
        logger.info("verify_window_stats %s", json.dumps(self.snapshot_stats()))

    def snapshot_stats(self, *, reset=False):
        """Call at a quiescent dataset boundary; no file I/O, tensors or sync."""
        result = dict(self.stats or {})
        if reset and self.stats is not None:
            self.stats.clear()
        return result

    def finish_round(
        self,
        controller,
        states,
        buffers,
        *,
        actual_bs,
        outcomes,
        qlens,
        full_width: bool = False,
    ):
        accepted, ended = (t[:actual_bs] for t in outcomes)
        self.broadcast(accepted)
        self.broadcast(ended)
        if actual_bs > 0:
            if self._feedback_graph is None:
                self.online.observe_step(accepted, ended, qlens[:actual_bs])
            else:
                self._feedback_graph.observe(
                    accepted,
                    ended,
                    None if full_width else qlens[:actual_bs],
                )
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

    def release_feedback_graphs(self) -> None:
        """Drop feedback graphs and decisions tied to the old graph profile."""
        self._feedback_graph = None
        # Recapture must record proposal preparation before the next profile.
        self._early_native_batches = frozenset()
        self._global_graph_scope = None

    @torch.inference_mode()
    def profile_startup(self, drafter, executor):
        """Measure captured decode tiers against disjoint synthetic cache pages."""
        runner = executor.forward_step
        if runner.disable:
            if self.cache_force_mask:
                self.reset_force_mask()
            return
        self.reset_force_mask()
        variants = runner.sampling_backend.packed_profile_variants(self.width)
        for variant in variants:
            self._profile_variant(drafter, executor, variant)
        from tokenspeed.runtime.execution.drafter.verify_sync import (
            configure_early_native,
        )

        configure_early_native(self, drafter._adaptive_npu.controller, runner)
        if (
            runner.device == "npu"
            and os.environ.get("TOKENSPEED_VERIFY_FEEDBACK_GRAPH") == "1"
        ):
            from tokenspeed.runtime.execution.drafter._npu_verify_feedback import (
                NpuVerifyFeedback,
            )

            self._feedback_graph = NpuVerifyFeedback(
                self.online,
                runner=runner,
                max_bs=self.online.has_q.numel(),
                width=self.width,
                device=self.device,
            )

    def _profile_variant(self, drafter, executor, variant):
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
        controller = drafter._adaptive_npu.controller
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
                measured_context = runner.attn_backend.adjust_profile_context(
                    measured_context, verify_width=self.width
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
                    ib.active_request_mask_buf[:bs],
                    ib.seq_lens_buf[:bs],
                    ib.input_start_offsets_buf[: bs + 1],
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
                                runner.attn_backend.prepare_profile_blocks(
                                    blocks, prefix_len=measured_context - self.width
                                )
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
                                ib.active_request_mask_buf[:bs].fill_(True)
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

                            def replay(bs=bs, capacity=capacity, graph=graph):
                                # Measure layout publication and the actual replay, not an aliased page-0 graph.
                                drafter._adaptive_layout = (
                                    None
                                    if capacity == bs * self.width
                                    else self.allocate(
                                        graph_bs=bs,
                                        query_capacity=capacity,
                                    )
                                )
                                prepare_metadata(capacity)
                                if runner.device == "npu":
                                    runner.update_npu_graph_lengths(
                                        graph, ib.seq_lens_buf[:bs]
                                    )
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
                    torch.get_device_module(self.device).synchronize(self.device)
                    arena.zero_blocks(blocks)
                    executor.nan_guard.reset(0)
                    drafter._adaptive_layout = None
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
            samples = []
            for _ in range(8):
                start = perf_counter_ns()
                if self.host_group is not None and self.transport is None:
                    header = torch.zeros(5, dtype=torch.int64, device="cpu")
                    torch.distributed.all_reduce(
                        header, op=torch.distributed.ReduceOp.MAX, group=self.host_group
                    )
                if self.transport is not None:
                    exchange = (
                        self.transport.exchange_admitted_batch
                        if self.tp_size == 1
                        else self.transport.exchange_admitted
                    )
                    agreed = exchange(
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
                elapsed = perf_counter_ns() - start
                if type(self.transport) is LocalVerifyBudgetTransport:
                    elapsed -= self.transport.wait_before_last_ns
                samples.append(max(0, elapsed) / 1e6)
            policy_ms = max(policy_ms, median(samples))
        if self.host_group is not None:
            cost = torch.tensor(policy_ms, dtype=torch.float64, device="cpu")
            torch.distributed.all_reduce(
                cost, op=torch.distributed.ReduceOp.MAX, group=self.host_group
            )
            policy_ms = float(cost)
        controller.costs.install(variant, tuple(profiles), policy_ms=policy_ms)
