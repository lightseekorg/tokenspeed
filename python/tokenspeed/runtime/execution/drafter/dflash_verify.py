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

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter, perf_counter_ns
from typing import NamedTuple

import torch

from tokenspeed.runtime.execution.adaptive_verify_layout import (
    AdaptiveVerifyLayout,
)
from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    AdaptiveVerifyController,
    GlooVerifyBudgetTransport,
    LocalVerifyBudgetTransport,
    TimedGlooVerifyBudgetTransport,
    VerifyBudgetBatch,
    VerifyBudgetPacket,
)
from tokenspeed.runtime.execution.drafter.verify_online import (
    OnlineVerifyCalibration,
    prefix_lengths,
    proposal_features,
    write_prefix_layout,
)

logger = logging.getLogger(__name__)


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


def proposal_statistics(states, slots, tokens, *, width):
    """Reduce sparse laws or dense rows without gathering dense vocabulary data."""
    if states.future_draft_q is not None:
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
            # Reference path; GPU reduction never materializes [B,W,V].
            # Reduce a step at a time to bound scratch by the active batch.
            maxima = torch.stack(
                [
                    q[:, step].index_select(0, slots).amax(-1)
                    for step in range(width - 1)
                ],
                dim=1,
            )
            selected = q[
                slots[:, None],
                torch.arange(width - 1, device=slots.device)[None, :],
                tokens.long(),
            ]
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
        & ((maxima < 1) | (excluded > 0))
    )
    return maxima, selected, excluded, valid


@dataclass
class _FeedbackCopy:
    scores: torch.Tensor
    lengths: torch.Tensor
    event: object
    commits: torch.Tensor | None = None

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


class _PreparedSelection(NamedTuple):
    start_ns: int
    trace: dict | None
    native_required: bool
    packet: VerifyBudgetPacket | None
    variant_id: int | None
    early_native: bool = False


class DFlashAdaptiveVerify(NamedTuple):
    """Drafter-owned pair. The host controller retains no device state."""

    controller: AdaptiveVerifyController
    provider: "DFlashVerifyState"


class DFlashVerifyState:
    """Calibrated DFlash chain verification with common graph capacities.

    CPU capacity selection sees completed N-2 feedback. GPU prefix selection
    uses current causal proposal features before target verification.
    """

    supported_devices = ("cuda",)
    transport_type = GlooVerifyBudgetTransport
    uses_input_mask = False
    timed_policy = False
    supports_packed_full = False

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
        shared_head=False,
        cuda_partial_feedback=None,
        cuda_single_node=True,
    ):
        self.shared_head = shared_head
        self.width = width
        self.protect_first_draft = False
        self.partial_feedback = False
        self.average_feedback = False
        self.cache_force_mask = False
        self.force_full_width = None
        self._last_force_mask = None
        self._last_force_buffer = None
        self._feedback_graph = None
        self._early_native_batches = frozenset()
        self._global_graph_scope = None
        self.selection_executor = None
        self.local_arrival_clock = False
        self.stats = None
        self._commit_ring = []
        self.trace_every = 0
        self.trace_step = 0
        self.device = torch.device(device)
        self.supports_packed_verify = (
            single_rank or host_group is not None
        ) and self.device.type in self.supported_devices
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
        # The Ascend provider negotiates its own wire format. CUDA ranks must
        # agree before choosing socket vs Gloo, ladder and CPU/GPU priorities.
        self.cuda_widths = None
        self.cuda_capacities = {}
        if cuda_partial_feedback is not None:
            if host_group is not None:
                flags = [None] * self.world_size
                signature = (
                    cuda_partial_feedback,
                    cuda_single_node,
                    tp_size,
                    width,
                    tuple(
                        os.environ.get("TOKENSPEED_VERIFY_" + k)
                        for k in (
                            "PARTIAL_FEEDBACK",
                            "AVERAGE_FEEDBACK",
                            "OVERLAP",
                            "EARLY_NATIVE",
                            "FEEDBACK_GRAPH",
                            "PROTECT_FIRST_DRAFT",
                            "CUDA_WIDTHS",
                            "CUDA_CAPACITIES",
                            "STAGGERED_PROFILE",
                            "LIVE_POLICY",
                            "DENSE_BUCKETS",
                            "CACHE_FORCE_MASK",
                            "BULK_KNOWN_ENCODE",
                        )
                    ),
                )
                torch.distributed.all_gather_object(flags, signature, group=host_group)
                if any(flag != signature for flag in flags):
                    raise ValueError("inconsistent CUDA partial feedback flags")
            if cuda_partial_feedback:
                if self.world_size < 2 or tp_size != 1:
                    raise ValueError(
                        "CUDA partial feedback requires DP with attention TP1"
                    )
                from tokenspeed.runtime.execution.drafter.cuda_verify_features import (
                    cuda_capacities,
                    cuda_widths,
                )

                self.cuda_widths = cuda_widths(width)
                self.cuda_capacities = cuda_capacities(width)
                self.protect_first_draft = (
                    os.environ.get("TOKENSPEED_VERIFY_PROTECT_FIRST_DRAFT") == "1"
                )
                self.cache_force_mask = (
                    os.environ.get("TOKENSPEED_VERIFY_CACHE_FORCE_MASK") == "1"
                )
                self.timed_policy = True
                self.local_arrival_clock = cuda_single_node
                self.transport_type = (
                    LocalVerifyBudgetTransport
                    if cuda_single_node
                    else TimedGlooVerifyBudgetTransport
                )
                self.trace_every = int(
                    os.environ.get("TOKENSPEED_VERIFY_TRACE_EVERY", "0")
                )
                if self.trace_every < 0:
                    raise ValueError("negative verify trace interval")
                if (
                    cuda_single_node
                    and os.environ.get("TOKENSPEED_VERIFY_OVERLAP", "1") == "1"
                ):
                    self.selection_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="cuda-verify"
                    )
                self.partial_feedback = True
                if rank == 0:
                    self.stats = {}
                self.average_feedback = (
                    os.environ.get("TOKENSPEED_VERIFY_AVERAGE_FEEDBACK") == "1"
                )
                if not self.average_feedback:
                    self.force_full_width = torch.zeros(
                        max_bs, dtype=torch.bool, device=device
                    )

        self.reward_indices = tuple(range(0, self.world_size, self.tp_size))
        self.leader_indices = tuple(
            i // self.tp_size * self.tp_size for i in range(self.world_size)
        )
        self.transport = (
            self.transport_type(group=host_group, max_bs=max_bs, draft_width=width - 1)
            if self.world_size > tp_size
            else None
        )

        if cuda_partial_feedback and rank == 0:
            if self.average_feedback:
                logger.info(
                    "CUDA DFlash unknown_budget=tier_mean reward=peer_survival gpu=dynamic"
                )
            logger.info(
                f"CUDA DFlash partial feedback enabled: transport={type(self.transport).__name__} "
                f"overlap={self.can_overlap} timed={self.timed_policy} "
                f"cache_mask={self.cache_force_mask} bulk={self.transport.bulk_known_encode} "
                f"protect_first={self.protect_first_draft} widths={self.cuda_widths} "
                f"capacities={self.cuda_capacities}"
            )

        self.active = (
            None
            if self.uses_input_mask
            else torch.zeros(max_bs, dtype=torch.bool, device=device)
        )
        self.scatter_rows = None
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
                    torch.get_device_module(self.device).Event(),
                )
                for _ in range(3)
            ]
        self.feedback_cursor = 0

    @classmethod
    def create(cls, *, width, max_bs, device, mapping, variants):
        from functools import partial

        shared_head = mapping.lm_head.tp_size > mapping.attn.tp_size
        partial_feedback = os.environ.get("TOKENSPEED_VERIFY_PARTIAL_FEEDBACK") == "1"
        if shared_head and not (
            partial_feedback
            and width == 8
            and mapping.attn.tp_size == 1
            and mapping.lm_head.tp_size == mapping.world_size == 8
            and mapping.nnodes == 1
        ):
            raise ValueError(
                "adaptive DFlash requires a rank-local vocabulary head outside single-node DP8 W8 partial feedback"
            )
        return cls._create(
            width=width,
            max_bs=max_bs,
            device=device,
            mapping=mapping,
            variants=variants,
            provider_factory=partial(
                cls,
                shared_head=shared_head,
                cuda_single_node=mapping.nnodes == 1,
                cuda_partial_feedback=partial_feedback,
            ),
        )

    @staticmethod
    def _create(
        *,
        width,
        max_bs,
        device,
        mapping,
        variants,
        provider_factory,
    ):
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
        state = provider_factory(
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
                True,
                1,
                width,
                0.02,
                reserve_padding_anchors=False,
                protect_first_draft=state.protect_first_draft,
                average_feedback=state.average_feedback,
            ),
            feedback=VerifyFeedback(draft_width=width - 1),
            costs=VerifyCostTable(),
        )
        return DFlashAdaptiveVerify(controller, state)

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
        if self.active is None:
            return
        torch.lt(
            torch.arange(self.active.numel(), device=self.device),
            actual_bs,
            out=self.active,
        )

    def query_capacities(self, batch_size):
        if self.cuda_widths is not None:
            if batch_size in self.cuda_capacities:
                return self.cuda_capacities[batch_size]
            if self.cuda_widths == "ascend":
                # Use the same graph sizes as the reference W8 provider.
                if batch_size == 4:
                    return (16, 24, 32)
                if batch_size == 8:
                    return (24, 32, 64)
                if batch_size > 1:
                    return (batch_size * 4, batch_size * 8)
            if batch_size == 1:
                return (self.width,)
            return tuple(batch_size * w for w in self.cuda_widths)
        widths = {max(1, self.width // 2), max(1, 3 * self.width // 4), self.width}
        if self.width >= 16:
            widths.add(self.width // 4)
        return tuple(batch_size * w for w in sorted(widths))

    def reset_step_inputs(self, buffers):
        if self.uses_input_mask:
            buffers.force_single_token_verify_buf.zero_()

    def is_native_full_batch(self, batch_size):
        return (
            self.cuda_widths is not None
            and batch_size > 0
            and (
                batch_size in self._early_native_batches
                or self.query_capacities(batch_size) == (batch_size * self.width,)
            )
        )

    def global_graph_batch(self, ctx, graph_bs):
        if self._global_graph_scope is None:
            return False
        from tokenspeed.runtime.execution.drafter.verify_sync import global_graph_batch

        return global_graph_batch(self._global_graph_scope, ctx, graph_bs)

    def full_width_lengths(self, output_lengths, cached_lengths):
        if self._feedback_graph is not None:
            return None
        return torch.full_like(output_lengths, self.width)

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
            scatter_rows=(
                None
                if self.scatter_rows is None
                else self.scatter_rows[: bs * self.width]
            ),
        )

    def capture_layout(self, *, batch_size, query_capacity, replay_variant="default"):
        self.prepare_requests(batch_size)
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
        if (
            self.width == 8
            and self.tp_group is None
            and states.future_draft_q is None
            and states.draft_probs is not None
            and states.draft_probs.is_cuda
            and torch.version.hip is None
        ):
            from tokenspeed_kernel.ops.sampling.triton import w8_layout

            if w8_layout.prepare_dense(
                self, states.draft_probs, slots, tokens, pools, buffers, layout
            ):
                return
        greedy = (pools.top_k[slots] == 1) | (pools.temperature[slots] <= 0)
        maxima, selected, excluded, valid = proposal_statistics(
            states, slots, tokens, width=self.width
        )
        if self.uses_input_mask:
            active = buffers.active_request_mask_buf[:bs]
            eligible = ~greedy & active & ~buffers.force_single_token_verify_buf[:bs]
        else:
            active = self.active[:bs]
            eligible = ~greedy
        if (
            self.width == 8
            and self.tp_group is None
            and maxima.is_cuda
            and torch.version.hip is None
        ):
            from tokenspeed_kernel.ops.sampling.triton import w8_layout

            if w8_layout.supported(
                maxima,
                selected,
                excluded,
                valid,
                eligible,
                active,
                self.force_full_width,
                layout,
            ):
                pred = w8_layout.predict(
                    self.online, maxima, selected, excluded, valid, eligible
                )
                if layout is not None:
                    w8_layout.publish(
                        pred,
                        active,
                        self.force_full_width,
                        self.protect_first_draft,
                        layout,
                    )
                return
        can_observe = eligible[:, None] & valid.int().cumprod(1).bool()
        feature, surprise = proposal_features(maxima, selected, excluded, can_observe)
        # Replicated TP observations and features must fit the same model.
        self.broadcast(feature)
        self.broadcast(surprise)
        self.broadcast(can_observe)
        pred = self.online.predict(feature, surprise, can_observe)
        if layout is not None:
            qlens = self.prefix_lengths(pred, active, layout.query_capacity)
            self.broadcast(qlens)
            write_prefix_layout(qlens, layout)

    def prefix_lengths(self, pred, active, capacity):
        force = self.force_full_width
        return prefix_lengths(
            pred,
            active,
            capacity,
            None if force is None else force[: active.numel()],
            protect_first_draft=self.protect_first_draft,
        )

    @property
    def can_overlap(self):
        return self.selection_executor is not None

    def _exchange(self, packet, *, native_required, variant_id, graph_bs, trace):
        exchange = (
            self.transport.exchange_admitted_batch
            if self.timed_policy and self.tp_size == 1
            else self.transport.exchange_admitted
        )
        return exchange(
            packet,
            native_required=native_required,
            variant_id=variant_id,
            graph_bs=graph_bs,
            trace=trace,
        )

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
        marks = (
            controller.by_bs[graph_bs].begin_host()
            if graph_bs in controller.by_bs
            else None
        )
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
        if marks:
            marks[1].record()

        def finish():
            trace = prepared.trace
            if marks:
                marks[2].record()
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
                if marks:
                    controller.live.finish_host(
                        marks,
                        (submitted - prepared.start_ns) / 1e6,
                        (join_end - join_start - exposed_skew) / 1e6,
                    )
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
        controller.live = controller.by_bs.get(graph_bs)
        if controller.live is not None:
            controller.live.eligible = False
        if self.timed_policy:
            controller.poll()
        start = perf_counter_ns() if self.timed_policy else 0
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
            if controller.live is not None and not native_required:
                controller.live.track(controller.feedback)
                packet = replace(packet, live=controller.live.packet(packet.policy_ms))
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
        if plan is not None and self.partial_feedback and not self.average_feedback:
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
            logger.info(f"verify_trace {json.dumps(trace)}")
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
            agreed = self._exchange(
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
                    (
                        replace(packets[leader], policy_ms=packets[i].policy_ms)
                        if self.timed_policy
                        else packets[leader]
                    )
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
        if self.timed_policy:
            self._record_policy_time(controller, start, trace, replay_variant)
        return None if selected == full else (selected, replay_variant)

    def _record_policy_time(self, controller, start, trace, replay_variant):
        end = perf_counter_ns()
        if self.local_arrival_clock:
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
            if n and reason == "packed":
                self.stats["partial_packed_steps"] = (
                    self.stats.get("partial_packed_steps", 0) + 1
                )
                key = "packed_unknown_requests"
                self.stats[key] = self.stats.get(key, 0) + n
            self.stats["unknown_requests"] = self.stats.get("unknown_requests", 0) + n

    def _print_final_stats(self):
        # Once at NORMAL Python exit only; no per-step writes or device reads.
        logger.info(f"verify_window_stats {json.dumps(self.snapshot_stats())}")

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
        if actual_bs > 0 or not self.uses_input_mask:
            if self._feedback_graph is None:
                self.online.observe_step(accepted, ended, qlens[:actual_bs])
            else:
                self._feedback_graph.observe(
                    accepted,
                    ended,
                    None if full_width else qlens[:actual_bs],
                )
        self.publish_feedback(
            controller, buffers, actual_bs, accepted if full_width else None
        )

    def publish_feedback(self, controller, buffers, actual_bs, accepted=None):
        """Enqueue completed logits once, including after in-graph observation."""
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
        commits = None
        live = controller.live
        if (
            live is not None
            and live.level >= 2
            and live.eligible
            and actual_bs == live.bs
            and accepted is not None
            and live.steps % 4 == 0
        ):
            commits = self._commit_ring[self.feedback_cursor][:actual_bs]
            commits.copy_(accepted, non_blocking=True)
        event.record()
        controller.enqueue(
            snapshot,
            _FeedbackCopy(scores[:actual_bs], lengths[:actual_bs], event, commits),
        )
        self.feedback_cursor = (self.feedback_cursor + 1) % len(self.feedback_ring)

    def release_feedback_graphs(self) -> None:
        """Drop feedback graphs and decisions tied to the old graph profile."""
        self._feedback_graph = None
        # Recapture must record proposal preparation before the next profile.
        self._early_native_batches = frozenset()
        self._global_graph_scope = None

    @torch.inference_mode()
    def profile_startup(self, controller, executor):
        """Measure captured decode tiers against disjoint synthetic cache pages."""
        runner = executor.forward_step
        self.reset_force_mask()
        if runner.disable:
            return
        for variant in runner.sampling_backend.packed_profile_variants(self.width):
            self._profile_variant(controller, executor, variant)
        self.finish_profile(controller, runner)

    def finish_profile(self, controller, runner):
        """Install optional policies derived from the completed profile."""
        if self.cuda_widths is None:
            return
        from tokenspeed.runtime.execution.drafter.cuda_verify_features import (
            CudaVerifyFeedback,
        )
        from tokenspeed.runtime.execution.drafter.verify_sync import (
            configure_early_native,
        )

        configure_early_native(self, controller, runner)
        level = int(os.environ.get("TOKENSPEED_VERIFY_LIVE_POLICY", "0"))
        if level:
            from tokenspeed.runtime.execution.drafter.verify_live import LiveVerify

            if not (
                self.world_size == 8
                and self.tp_size == 1
                and self.width == 8
                and self.can_overlap
                and self.local_arrival_clock
                and self.average_feedback
                and self.protect_first_draft
            ):
                raise ValueError(
                    "live W8 requires local DP8 TP1 with first-token protection and mean feedback"
                )
            controller.by_bs = {
                b: LiveVerify(level, self.rank, b, self.query_capacities(b))
                for b in runner.capture_bs
                if 2 <= b <= 12
            }
            self._early_native_batches = self._early_native_batches.difference(
                controller.by_bs
            )
            controller.live = None
            # Startup runs in inference mode. Feedback publication can run
            # outside it, so allocate normal, mutable pinned destinations.
            with torch.inference_mode(False):
                self._commit_ring = [
                    torch.empty(
                        max(runner.capture_bs),
                        dtype=torch.int32,
                        device="cpu",
                        pin_memory=True,
                    )
                    for _ in self.feedback_ring
                ]
            if self.rank == 0:
                logger.info(f"LiveW8 enabled level={level}")
        if os.environ.get("TOKENSPEED_VERIFY_FEEDBACK_GRAPH") == "1":
            saver = runner.memory_saver_adapter
            self._feedback_graph = CudaVerifyFeedback(
                self.online,
                width=self.width,
                max_bs=min(runner.max_capture_bs, self.online.has_q.numel()),
                stream=runner.stream,
                capture=saver.cuda_graph,
                region=saver.named_region("runtime_states"),
            )
        if self.rank == 0:
            logger.info(
                f"CUDA DFlash early_native={sorted(self._early_native_batches)} "
                f"feedback_graph={self._feedback_graph is not None} "
                f"policy_ms={controller.costs.policy_ms('default')}"
            )

    def prepare_profile_replay(self, runner, graph, lengths):
        """Publish any dynamic graph inputs after staging the metadata."""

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

            def cache_plan(context_length, bs=bs):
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
                stagger = (
                    self.shared_head
                    and self.cuda_widths is not None
                    and self.width == 8
                    and self.tp_size == 1
                    and measured_context >= 2 * 64
                    and os.environ.get("TOKENSPEED_VERIFY_STAGGERED_PROFILE") == "1"
                )
                if stagger:
                    from tokenspeed.runtime.execution.drafter.verify_staggered_profile import (
                        staggered_profile,
                    )

                    lengths, blocks_by_group = staggered_profile(
                        plan,
                        cache_plan,
                        measured_context,
                        self.width,
                        bs,
                        self.rank,
                        self.world_size,
                    )
                    ends = torch.tensor(
                        lengths, dtype=ib.seq_lens_buf.dtype, device=self.device
                    )
                    positions = (
                        ends[:, None]
                        - self.width
                        + torch.arange(self.width, device=self.device)
                    )
                    if self.rank == 0:
                        logger.info(
                            f"CUDA DFlash staggered profile bs={bs} context={context} "
                            f"lengths={lengths}"
                        )
                else:
                    blocks_by_group = {g.group_id: g.block_tables() for g in plan}
                tables = {
                    gid: torch.tensor(cells, dtype=torch.int32, device=self.device)
                    for gid, cells in blocks_by_group.items()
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
                    ib.active_request_mask_buf,
                    ib.seq_lens_buf[:bs],
                    ib.input_start_offsets_buf[: bs + 1],
                ]
                if self.active is not None:
                    tensors.append(self.active)
                for owner in executor.slot_state_exporters():
                    for slot in range(bs):
                        tensors.extend(owner.slot_state_rows(slot))
                measurements = {}
                try:
                    with (
                        runner.decode_profile_metadata(
                            bs=bs, variant=variant, block_tables=tables
                        ) as prepare_metadata,
                        preserve_profile_tensors(tensors),
                    ):
                        arena.zero_blocks(blocks)
                        if stagger:
                            for lane, end in enumerate(lengths):
                                runner.attn_backend.seed_verify_profile(
                                    {k: v[lane : lane + 1] for k, v in tables.items()},
                                    end - self.width,
                                )
                        elif self.shared_head:
                            runner.attn_backend.seed_verify_profile(
                                tables, measured_context - self.width
                            )
                        slots = torch.arange(
                            bs, device=self.device, dtype=ib.req_pool_indices_buf.dtype
                        )
                        ib.req_pool_indices_buf[:bs].copy_(slots)
                        ib.invalid_drafts_buf[:bs].zero_()
                        ib.force_single_token_verify_buf[:bs].zero_()
                        ib.state_write_req_pool_indices_buf[:bs].copy_(slots)
                        for capacity, graph in graphs.items():

                            def prepare(
                                bs=bs,
                                blocks=blocks,
                                measured_context=measured_context,
                                slots=slots,
                            ):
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
                                if stagger:
                                    ib.positions_buf[: bs * self.width].copy_(
                                        positions.flatten()
                                    )
                                    ids = ib.input_ids_buf[: bs * self.width]
                                    ids.sub_(17).mul_(509).add_(
                                        runner.global_rank * 4079 + 319
                                    )
                                    ids.remainder_(runner.vocab_size)
                                ib.mrope_positions_buf[:, : bs * self.width].copy_(
                                    ib.positions_buf[: bs * self.width].unsqueeze(0)
                                )
                                ib.input_lengths_buf[:bs].fill_(self.width)
                                if stagger:
                                    ib.seq_lens_buf[:bs].copy_(ends)
                                else:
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
                                if stagger:
                                    top_p = 1.0
                                pools.temperature.index_fill_(0, slots, 1.0)
                                pools.top_k.index_fill_(0, slots, top_k)
                                pools.top_p.index_fill_(0, slots, top_p)
                                states = executor.runtime_states
                                # Synthetic candidates are unrelated to the q
                                # emitted by the previous replay. Never reuse it.
                                states.reset_draft_probs(slots)
                                if self.uses_input_mask:
                                    ib.active_request_mask_buf[:bs].fill_(True)
                                else:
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

                            def replay(bs=bs, capacity=capacity, graph=graph):
                                # Measure layout publication and the actual replay, not an aliased page-0 graph.
                                prepare_metadata(capacity)
                                self.prepare_profile_replay(
                                    runner, graph, ib.seq_lens_buf[:bs]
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
            start = perf_counter()
            for _ in range(8):
                if self.timed_policy:
                    sample_start = perf_counter_ns()
                if self.host_group is not None and self.transport is None:
                    header = torch.zeros(5, dtype=torch.int64, device="cpu")
                    torch.distributed.all_reduce(
                        header, op=torch.distributed.ReduceOp.MAX, group=self.host_group
                    )
                if self.transport is not None:
                    agreed = self._exchange(
                        packet,
                        trace=None,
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
                if self.timed_policy:
                    elapsed = perf_counter_ns() - sample_start
                    if self.local_arrival_clock:
                        elapsed -= self.transport.wait_before_last_ns
                    samples.append(max(0, elapsed) / 1e6)
            measured_ms = (
                median(samples)
                if self.timed_policy
                else (perf_counter() - start) * 1000 / 8
            )
            policy_ms = max(policy_ms, measured_ms)
        if self.host_group is not None:
            cost = torch.tensor(policy_ms, dtype=torch.float64, device="cpu")
            torch.distributed.all_reduce(
                cost, op=torch.distributed.ReduceOp.MAX, group=self.host_group
            )
            policy_ms = float(cost)
        controller.costs.install(variant, tuple(profiles), policy_ms=policy_ms)
