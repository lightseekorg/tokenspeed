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

"""EAGLE-4 drafters: ``Eagle4`` drafts static chains and trees from the
candidate head, and ``EagleHarness`` EAGLE-4's cost-driven dynamic draft
trees on the EAGLE drafter's lanes.

A round grows a node pool one depth at a time: the root (last verified
token), its ``K`` children from the draft's first step, then at every depth
the frontier's ``K`` best nodes forward as the lane rows and each appends its
``K`` best children. The policy (``DevicePolicy``, also for a one-child
chain) decides after each depth whether to stop, from the measured
cost data and the score deltas the kernels write; the round then verifies the
best nodes in ancestor-first score order, as many as the policy sizes the
verify for.

With ``node_top_k`` lanes the frontier's width is constant, so EAGLE-4's
forwarded-node order is the lanes' slot order: depth ``s`` row
``r`` writes lane slot ``(s - 1) * K + r``.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_device_chain_available,
    eagle_harness_draft_depth_update,
    eagle_harness_publish_draft_q,
    eagle_harness_sample_children,
    eagle_harness_sampled_trees_available,
    eagle_harness_stable_topk_desc,
    eagle_harness_update_node_data,
    eagle_harness_work_deltas,
    eagle_harness_write_verify_tree,
)
from tokenspeed_kernel.ops.sampling.triton import logprob_topk
from typing_extensions import override

from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.eagle import (
    AcceptedPrefixPublisher,
    Eagle,
    EagleDraftInput,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.accept_stats import (
    AcceptStats,
    booked_batch_sizes,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    EagleHarnessConfig,
    chain_table_width,
    check_chain_cost_domain,
    check_cost_tp_size,
    first_rank_value,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import load_cost_data
from tokenspeed.runtime.execution.drafter.eagle_harness.device_chain import (
    DeviceChain,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (
    DevicePolicy,
    publishes_verify_num,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.lanes import (
    Eagle4TreeLanes,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.measurement import (
    CostMeasurement,
    MeasurePolicy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.round_stats import (
    RoundStats,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (
    VerifyCaps,
    WTable,
    gpu_arch,
    resolve_verify_caps,
    run_dir_w_table,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (
    verify_graph_widths,
)
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.tree_spec import TreeSpec, TreeSpecConfig
from tokenspeed.runtime.layers.attention.configs.base import resolve_cache_layer_types
from tokenspeed.runtime.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (
    SamplingBackend,
    SpeculativeSamplingPools,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ
from tokenspeed.runtime.utils.common import maybe_inference_mode
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.host_sync import allow_host_sync

if TYPE_CHECKING:
    from tokenspeed.runtime.models.llama_eagle4 import Eagle4LogitsOutput

__all__ = ["Eagle4", "EagleHarness"]

# Depth-0 weight of the root, above every child's path probability.
_ROOT_SCORE = 1.001


logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _PendingRound:
    """A round between ``finish_round`` and ``complete_round``."""

    ctx: ForwardContext
    stream: torch.cuda.Stream  # the forward's stream, which joins the round
    bs: int  # live requests
    graph_bs: int | None  # the replayed decode graph's padded batch (None: eager)
    sampled: bool  # the round draws its children (planned depth)
    chained: bool  # the GPU launches its depths and finalize (DeviceChain)
    skip: bool  # a W=0 round: no depths, the root alone verified next
    depth: int = 1  # last launched depth (host-launched rounds)


class Eagle4(Eagle):
    """The EAGLE drafter over EAGLE-4's candidate head, whose logits columns
    are each row's candidate tokens, drafting trees on ``Eagle4TreeLanes``."""

    @override
    def _make_tree_lanes(self, config: TreeSpecConfig, max_bs: int) -> Eagle4TreeLanes:
        draft_config = self.draft_model_runner.model.config
        # The draft layer's cache label, as its attention reads its window from it.
        layer_types = resolve_cache_layer_types(
            draft_config,
            num_layers=draft_config.num_hidden_layers,
            is_draft=True,
            draft_block_decode=False,
        )
        return Eagle4TreeLanes(
            config.topk,
            config.num_steps,
            max_bs,
            self.device,
            slides="sliding_attention" in layer_types,
        )

    @override
    def _score_candidates(
        self, logits_output: LogitsProcessorOutput
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores, columns = logprob_topk(
            logits_output.next_token_logits, self.draft_tree.topk
        )
        tokens = logits_output.candidate_ids.gather(-1, columns.long())
        return scores, tokens.to(columns.dtype)


class EagleHarness(Eagle4):
    """EAGLE drafter whose trees the EAGLE-Harness policy sizes per round.

    ``draft`` (inside the decode graph) runs the draft's first step and seeds
    the pool with the root's children and depth 1's lanes. The depths the
    policy decides on the device and the finalize writing the verify tree as
    the next round's inputs then run on the round stream, beside the
    forward's outputs and the next forward's staging, until ``complete_round``
    (in the next forward) joins them. Every buffer they share is persistent,
    and every count the kernels read is a device scalar, so one captured graph
    per (padded batch, depth) serves every round; a padded batch captures the
    depths its rounds can reach.

    With the device policy, where the platform has device-side graph launch
    (``eagle_harness_device_chain_available``), a round on captured graphs is
    device-chained (``DeviceChain``): the host launches depth 1's graph behind the decode
    graph (``replay_decode_graph``), and each depth's graph launches the next
    one or the finalize on the GPU. Otherwise (eager rounds, exec mode 2)
    ``finish_round`` launches depth 1, the host each next depth once its
    decision lands, and the finalize in ``complete_round``.

    W=0 rounds (the verify width table's W=0 entries, whatever the batch
    size; host-launched rounds only) draft no depth: ``complete_round`` writes
    a root-only tree, which the next forward verifies one row per request, on
    a one-row decode graph within the captured batch sizes and eagerly past
    them. ``draft`` still runs in that forward, writing K/V only, so the draft
    cache and the verified state follow every accepted token and the next
    drafting round resumes from them.
    """

    def __init__(self, *args, harness: EagleHarnessConfig, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.harness = harness
        # Padded batch -> the largest live batch below the forwards replaying
        # its decode graph (decode_graph_floors; 0 for a batch it does not list).
        self._graph_floors = dict(harness.decode_graph_floors)
        self.policy: DevicePolicy | MeasurePolicy | None = None
        # The device policy's verify caps (None: no device policy).
        self._verify_caps: VerifyCaps | None = None
        # Exec mode 2: the cost measurement this drafter's rounds sample.
        self.measurement: CostMeasurement | None = None
        self._sampling_backend: SamplingBackend | None = None
        # Node pool and round buffers, allocated by bind_tree.
        self._pool: dict[str, torch.Tensor] = {}
        self._round: dict[str, torch.Tensor] = {}
        self._root_children: torch.Tensor | None = None
        # What _round["live_rows"] and ["sampled"] hold (written on change).
        self._live_rows = 0
        self._live_sampled = False
        # The request pool rows whose trees the next verify reads: the last
        # decode round's, joined by the prefill-only rounds since (whose
        # requests join that batch). A slot leaves when anything but a round
        # rewrites its tree (an admission, a restore); all leave when the
        # mirror is reset (``_forget_round_slots``).
        self._round_slots: frozenset[int] = frozenset()
        # The widest verify_num of the rounds since that decode round but the
        # last (0: none), which the last round's mirror no longer holds.
        self._carried_verify_num = 0
        # Whether a tree round ran since the mirror was last reset
        # (``_forget_round_slots``), which published a verify_num.
        self._round_published = False
        # Recorded behind each depth the host launches (index 0: before depth 1).
        self._depth_done: list[torch.cuda.Event] = []
        # Runs a depth's decision beside its forward, which reads none of its outputs.
        self._decide_stream = torch.cuda.Stream(device=self.device)
        # Drafts a round beside the next forward's staging.
        self._round_stream = torch.cuda.Stream(device=self.device)
        # The device-launchable round graphs (the device policy's; else None).
        self._chain: DeviceChain | None = None
        # Whether the coming round draws its children (prepare_round_sampling).
        self._round_sampled = False
        # Recorded on the round stream behind the decode graph a round follows.
        self._target_done = torch.cuda.Event()
        # Recorded on the round stream behind a round's finalize (its verify_num).
        self._finalize_done = torch.cuda.Event()
        # The target's logits processor (wire_target): whether its decode
        # outputs are ones a narrower verify can pad.
        self._target_logits_processor: LogitsProcessor | None = None
        # The target rows the decode graph being captured, or the eager decode
        # running (eager_decode_layout), verifies (None: the forward's own).
        self._graph_query_tokens: int | None = None
        # Each request's verify rows in the round prepare_decode_graph_token_layout
        # last laid out (mark_packed_verify_rows).
        self._verify_query_width: int | None = None
        # The padded batch whose round replay_decode_graph launched, until finish_round.
        self._launched_rows: int | None = None
        # The round finish_round started and complete_round finishes.
        self._pending: _PendingRound | None = None
        # (padded batch, depth) -> captured depth graph.
        self._depth_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        # (padded batch, sampled) -> captured ranking and verify tree write.
        self._finalize_graphs: dict[tuple[int, bool], torch.cuda.CUDAGraph] = {}
        # Sampled trees: the verifier's pools, the round's sampling scalars, counter and q.
        self._pools: SpeculativeSamplingPools | None = None
        self._sampled: dict[str, torch.Tensor] = {}
        self._sampled_q: DraftTreeQ | None = None
        # Rank 0's round counts (TOKENSPEED_EAGLE_HARNESS_ROUND_STATS; None: off).
        interval = envs.TOKENSPEED_EAGLE_HARNESS_ROUND_STATS.get()
        self._round_stats: RoundStats | None = (
            RoundStats(interval)
            if interval > 0 and self.draft_model_runner.mapping.rank == 0
            else None
        )
        # Rank 0's acceptance curves (TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS; None: off).
        self._accept_stats: AcceptStats | None = None
        # Rounds from this live batch size may be W=0 (0: none; bind_tree),
        # where the verify width table's entry for the context is W=0.
        self._w0_from = 0
        self._w0_table: WTable | None = None
        # The next forward's inputs are a W=0 round's root-only trees.
        self._skip_inputs = False
        # The graph the forward replays drafted K/V only: its round is W=0.
        self._kv_only_round = False
        # The mean context length of the batch a prefill's requests join (the
        # last round's, joins included).
        self._decode_ctx = 0

    @override
    def bind_tree(self, tree_spec: TreeSpec) -> None:
        if self.draft_reads_token_history:
            raise NotImplementedError(
                "tree drafting does not support draft token history yet"
            )
        self.tree_spec = tree_spec
        config = tree_spec.config
        topk, depth = config.topk, config.num_steps
        max_bs = self.input_buffers.max_bs
        self._bind_tree_lanes(config, max_bs)
        logits_processor = self.draft_model_runner.model.logits_processor
        self.tree_vocab_size = logits_processor.config.vocab_size
        logits_processor.draft_top_k = topk
        # Children come from draft_topk; the head's argmax would go unread.
        logits_processor.do_argmax = False
        self._verify_caps = None
        self.policy = self._make_policy(config.num_nodes, topk, depth)
        self._w0_from, self._w0_table = self._make_w0_from()
        if envs.TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS.get():
            if (
                self._round_stats is not None
                and isinstance(self.policy, DevicePolicy)
                and not self._verify_full_only()
            ):
                self._accept_stats = AcceptStats(
                    self.spec_num_tokens,
                    booked_batch_sizes(self.policy.cost_batch_sizes, max_bs),
                    max_bs,
                    self.device,
                )
            elif self.draft_model_runner.mapping.rank == 0:
                logger.warning(
                    "EAGLE-Harness: TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS records "
                    "no acceptance curves here (they need "
                    "TOKENSPEED_EAGLE_HARNESS_ROUND_STATS, a cost-data policy and "
                    "narrower verify graphs), but still turns the verify width "
                    "table off."
                )
        # Without device-side graph launch (ROCm), the host launches each depth
        # once its decision lands, as in an eager round.
        if (
            isinstance(self.policy, DevicePolicy)
            and eagle_harness_device_chain_available()
        ):
            self._chain = DeviceChain(max_bs, depth - 1, self.device)
        pool_nodes = max(1024, topk * topk * depth)
        self._allocate(max_bs, topk, depth, pool_nodes, max(64, topk * (depth + 1) + 1))
        if self.harness.sampled_trees:
            if not eagle_harness_sampled_trees_available():
                raise ValueError(
                    "EAGLE-Harness sampled trees need the sampled-tree kernels, "
                    "which this platform does not register; it runs greedy "
                    "trees only"
                )
            self._allocate_sampled(max_bs, topk, depth, config.num_nodes, pool_nodes)

    def _allocate_sampled(
        self, max_bs: int, topk: int, depth: int, num_nodes: int, pool_nodes: int
    ) -> None:
        """Sampled rounds' buffers (trees and chains) and the next round's q
        tables: one q slot for the root and one per lane row of every later
        depth."""
        device = self.device
        num_candidates = self.draft_model_runner.model.num_candidates
        num_slots = 1 + (depth - 1) * topk
        self._sampled_q = DraftTreeQ.zeros(
            max_bs, num_slots, num_candidates, pool_nodes, device
        )
        self._sampled = {
            "round": torch.zeros((1,), dtype=torch.int64, device=device),
            "temperature": torch.zeros((max_bs,), dtype=torch.float32, device=device),
            "top_k": torch.ones((max_bs,), dtype=torch.int32, device=device),
        }
        self.runtime_states.init_draft_tree_q(num_nodes, num_slots, num_candidates)

    @override
    def wire_target(self, target_model: torch.nn.Module) -> None:
        super().wire_target(target_model)
        self._target_logits_processor = target_model.logits_processor

    @override
    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        """A retraction restore puts back the request's tree an earlier round
        drafted, whatever request the last round ran in its slot: it
        verifies the full window."""
        super().import_slot_state(slot, src, stream, admission_id=admission_id)
        self._forget_round_slots((slot,))

    @override
    def on_slots_reset(self, slots: Sequence[int] | None) -> None:
        """A new request's slot holds no tree the last round drafted (a PD
        landing's comes from the remote prefill, or none): it verifies the
        full window until a round of its own (a local prefill's) drafts it."""
        self._forget_round_slots(slots)

    def _forget_round_slots(self, slots: Sequence[int] | None) -> None:
        """Drop ``slots`` (None: every slot) from the last round's: their
        next verify reads the full window, not the mirror."""
        if slots is None:
            # No round's verify_num is left to carry or wait for.
            self._round_slots = frozenset()
            self._carried_verify_num = 0
            self._round_published = False
        elif self._round_slots:
            self._round_slots = self._round_slots.difference(int(s) for s in slots)

    @override
    def bind_sampling_backend(self, sampling_backend: SamplingBackend) -> None:
        self._sampling_backend = sampling_backend
        if self.harness.sampled_trees:
            self._pools = sampling_backend.speculative_sampling_pools()

    @override
    def prepare_target_forward(self, ctx: ForwardContext) -> None:
        super().prepare_target_forward(ctx)
        if self.measurement is not None and ctx.num_extends == 0:
            # Inside the decode graph: the verify the measurement times starts here.
            self.measurement.verify_start.record()

    @override
    def rewrite_verify_outputs(
        self,
        ctx: ForwardContext,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> None:
        """Exec mode 2: every request commits the root alone, as the fixed
        token (the context grows by one token a round), or as an EOS once the
        batch has its rounds."""
        measurement = self.measurement
        if measurement is None or ctx.num_extends > 0:
            return
        measurement.verify_end.record()
        n = self.spec_num_tokens
        rows = accept_lengths.shape[0]
        accept_lengths.fill_(1)
        output_tokens.view(rows, n)[:, 0].copy_(measurement.commit_token.expand(rows))
        path = self._sampling_backend.accepted_path(rows, n)
        path[:, 0] = 0
        path[:, 1:] = -1

    def _sample_children(
        self,
        logits_output: Eagle4LogitsOutput,
        tokens: torch.Tensor,
        scores: torch.Tensor,
        *,
        width: torch.Tensor | None,
        slot_base: int,
        cumu_start: torch.Tensor,
        launch: int,
    ) -> None:
        """Redraw the sampling requests' children of their expanded rows
        (``tokens`` / ``scores``: ``[bs, rows, K]``, each request's first
        ``rows`` forwarded rows, of which it expands the first ``width``; None:
        all) from their draft q, in place; greedy requests keep their top-K."""
        sampled = self._sampled
        bs, rows = tokens.shape[:2]
        logits, candidates = (
            output.view(bs, -1, output.shape[-1])[:, :rows]
            for output in (logits_output.next_token_logits, logits_output.candidate_ids)
        )
        eagle_harness_sample_children(
            logits,
            candidates,
            tokens,
            scores,
            sampled["temperature"],
            self._sampled_q.q,
            self._sampled_q.q_ids,
            self._sampled_q.slot,
            self._sampled_q.pos,
            width,
            slot_base,
            cumu_start,
            self.tree_vocab_size,
            self.harness.seed,
            sampled["round"],
            launch,
        )

    def round_depth(self, bs: int) -> int:
        """The deepest depth a round of ``bs`` live requests can launch: the
        width table's ``width - 2`` (depth 1 always runs), else the last."""
        width = chain_table_width(self.harness.chain_width_table, bs)
        return self.policy.tree_depth - 1 if width is None else max(width - 2, 1)

    def _make_policy(
        self, verify_num: int, topk: int, depth: int
    ) -> DevicePolicy | MeasurePolicy:
        """The round decisions: measured widths (exec mode 2, which then
        also starts its measurement), or the cost-data policy of the
        compute intensity, taken on the device."""
        harness = self.harness
        mapping = self.draft_model_runner.mapping
        # The harness files decide each round's collectives: the TP ranks take the first rank's read.
        file_group = None
        if mapping.attn.tp_size > 1:
            pg_manager.init_process_group(
                mapping.attn.tp_group, backend="gloo", name="eagle_harness_files"
            )
            file_group = pg_manager.get_process_group(
                "gloo", mapping.attn.tp_group, name="eagle_harness_files"
            )
        if harness.exec_mode == 2:
            if harness.eos_token_id is None:
                raise ValueError(
                    "EAGLE-Harness exec mode 2 ends a measured batch with an EOS "
                    "token; the model declares none"
                )
            self.measurement = CostMeasurement(
                run_dir=harness.data_path,
                tree_depth=depth,
                tp_group=(
                    pg_manager.get_device_process_group(mapping.attn.tp_group)
                    if mapping.attn.tp_size > 1
                    else None
                ),
                file_group=file_group,
                rank=mapping.rank,
                eos_token=harness.eos_token_id,
                device=self.device,
                verify_full_window=self._verify_full_only,
            )
            return MeasurePolicy(
                verify_num=verify_num,
                node_top_k=topk,
                tree_depth=depth,
                compute_intensity=harness.compute_intensity,
                device=self.device,
            )
        cost_dir = f"{harness.data_path}/cost"
        first_rank_value(
            lambda: check_cost_tp_size(harness.data_path, mapping.attn.tp_size),
            file_group,
        )
        cost_data = first_rank_value(lambda: load_cost_data(cost_dir), file_group)
        if harness.compute_intensity == "chain_intensity":
            check_chain_cost_domain(
                sorted(cost_data),
                harness.chain_width_table,
                harness.max_requests,
                cost_dir,
            )
        key = (harness.target, verify_num, gpu_arch(self.device), harness.data_path)
        caps = first_rank_value(lambda: resolve_verify_caps(*key), file_group)
        # Full-window verifies gain nothing from a table: its caps would only
        # shrink each round's tree. Only an explicit table still applies.
        # (Chains, device-chained rounds and servers without decode graphs
        # never verify narrower: there even an explicit table caps nothing.)
        full_only = self._verify_full_only()
        if full_only and caps.w_table is not None:
            publishes = publishes_verify_num(
                harness.compute_intensity, self._device_chain_available
            )
            if caps.source == "env" and publishes and not self.harness.eager_decode:
                logger.warning(
                    "EAGLE-Harness: TOKENSPEED_EAGLE_HARNESS_W_TABLE caps the "
                    "trees, but these rounds verify the full window "
                    "(_verify_full_only)."
                )
            else:
                (logger.warning if caps.source == "env" else logger.info)(
                    "EAGLE-Harness: rounds verify the full window "
                    f"(_verify_full_only): no verify width table ({caps.source})"
                )
                caps = dataclasses.replace(caps, w_table=None)
        self._verify_caps = caps
        if caps.w_table is not None:
            logger.info(
                f"EAGLE-Harness verify width table ({caps.source}): step "
                f"{caps.w_table.step}: {caps.w_table.summary()}"
            )
        elif caps.source == "accept_stats":
            logger.info(
                "EAGLE-Harness: TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS calibrates "
                "the acceptance curves uncapped: no verify width table "
                "(set TOKENSPEED_EAGLE_HARNESS_W_TABLE to run one anyway)."
            )
        elif caps.source == "none" and not full_only:
            logger.warning(
                "EAGLE-Harness: no verify width table for this target "
                f"({harness.data_path}/{run_dir_w_table(verify_num)} missing): "
                "tree rounds verify uncapped. Build one with "
                "python -m tokenspeed.runtime.execution.drafter.eagle_harness."
                "offline_w build (docs/configuration/speculative-decoding.md)."
            )
        return DevicePolicy(
            cost_data,
            verify_num=verify_num,
            node_top_k=topk,
            tree_depth=depth,
            compute_intensity=harness.compute_intensity,
            is_moe_target=harness.is_moe_target,
            exec_mode=harness.exec_mode,
            benchmark_config=f"{harness.data_path}/config/benchmark_config.json",
            chain_width_table=harness.chain_width_table,
            device=self.device,
            file_group=file_group,
            w_table=caps.w_table,
        )

    def _make_w0_from(self) -> tuple[int, WTable | None]:
        """The live batch size from which rounds may be W=0 (0: none), and
        the table its rounds read (None: none): the verify width table's
        first row with a W=0 entry, with no other floor, wherever the host
        launches each round's depths and verifies at the table's widths (a
        device policy whose rounds ``_verify_full_only`` does not name, not
        in exec mode 2), greedy or sampled trees alike (``_write_root_tree``).
        A round is W=0 where its batch's entry for the batch's mean context
        length is (``_skip_round``), on decode graphs and eager decodes
        alike. The forwards that may verify one (``_serves_w0``) add a
        one-row verify, which drafts K/V only, so a round from it reads no
        draft output and the next round is W=0 too; a round that drafts
        verifies at a wider width (``prepare_decode_graph_token_layout``)."""
        caps = self._verify_caps
        table = caps.w_table if caps is not None else None
        w0_from = table.w0_from if table is not None else 0
        if w0_from <= 0:
            return 0, None
        if w0_from > self.input_buffers.max_bs:
            # No batch reaches the W=0 rows: capture no one-row graphs.
            logger.info(
                f"EAGLE-Harness W=0 rounds from {w0_from} requests, above the "
                f"{self.input_buffers.max_bs} the server runs: none"
            )
            return 0, None
        if (
            not isinstance(self.policy, DevicePolicy)
            or self._verify_full_only()
            or self.measurement is not None
        ):
            logger.warning(
                "EAGLE-Harness W=0 rounds need host-launched device-policy rounds "
                "that verify at the table's widths (not chains, device-chained "
                "rounds, exec mode 2, --enforce-eager, attention DP or sharded "
                "decode logits); running without them"
            )
            return 0, None
        if not self.tree_spec.root_verify_supported:
            logger.warning(
                "EAGLE-Harness W=0 rounds verify each request's root alone, which "
                "this target's attention backend does not decode over the "
                "committed prefix alone (--attention-backend mha does); running "
                "without them"
            )
            return 0, None
        graphed = max(self._graph_floors, default=0)
        if table.w0_priced_past(graphed, self.input_buffers.max_bs):
            logger.warning(
                f"EAGLE-Harness verify width table ({caps.source}): its W=0 "
                "entries were timed on one-row decode graphs up to "
                f"{table.capture_size} requests; this server captures up to "
                f"{graphed}, so larger W=0 rounds run eagerly, where W=0 may "
                "lose. Serve with --max-cudagraph-capture-size "
                f"{table.capture_size}, or build the table at {graphed} "
                "(offline_w build --capture-size)."
            )
        logger.info(f"EAGLE-Harness W=0 rounds from {w0_from} requests")
        return w0_from, table

    def _serves_w0(self, bs: int) -> bool:
        """Whether the forwards of padded batch ``bs`` (a decode graph's, or
        an eager decode's) may verify W=0 rounds: whether a live batch they
        serve, of floor + 1 to ``bs`` requests (``_graph_floors``), reads a
        table row with a W=0 entry. Their one-row verify is then a width."""
        if not 0 < self._w0_from <= bs:
            return False
        return self._w0_table.w0_between(self._graph_floors.get(bs, 0) + 1, bs)

    def _drafts_kv_only(self, query_width: int, graph_bs: int) -> bool:
        return query_width == 1 and self._serves_w0(graph_bs)

    @property
    @override
    def root_verify_decodes(self) -> bool:
        """Whether W=0 rounds' one-row verifies decode the linear-attention
        state in place: the root is always accepted, so the plain decode step
        writes what its commit would."""
        return self._w0_from > 0

    @property
    @override
    def reads_mean_context_len(self) -> bool:
        """W=0 rounds read the table's entry for the batch's mean context
        length (``_skip_round``), and a prefill-only round's verify cap the
        joined batch's context bucket of a table that varies with context
        (``DevicePolicy.next_round``); nothing else reads the host estimate."""
        policy = self.policy
        return self._w0_from > 0 or (
            isinstance(policy, DevicePolicy) and policy.w_table_buckets > 0
        )

    def _allocate(
        self, max_bs: int, topk: int, depth: int, nodes: int, verify: int
    ) -> None:
        """The node pool and lists (``nodes`` nodes, work lists for ``verify``),
        initialized as EAGLE-4 does, and the round buffers ``draft`` and
        ``finish_round`` share."""
        device = self.device
        scores = torch.ones((max_bs, nodes), dtype=torch.float32, device=device)
        scores[:, 0] = _ROOT_SCORE
        prev = torch.full((max_bs, nodes), -1, dtype=torch.int64, device=device)
        prev[:, 1 : topk + 1] = 0
        work = torch.zeros((max_bs, verify + topk), dtype=torch.float32, device=device)
        work[:, 0] = _ROOT_SCORE
        sort = torch.zeros((max_bs, verify), dtype=torch.float32, device=device)
        sort[:, 0] = _ROOT_SCORE
        self._pool = {
            "tokens": torch.zeros((max_bs, nodes), dtype=torch.int64, device=device),
            "scores": scores,
            "prev": prev,
            "work": work,
            "sort": sort,
        }

        hidden_size = self.draft_model_runner.model.config.hidden_size
        dtype = self.draft_model_runner.model_config.dtype
        int64 = dict(dtype=torch.int64, device=device)
        float32 = dict(dtype=torch.float32, device=device)
        self._round = {
            # The frontier: its rows' tokens, path scores and input hidden rows.
            "tokens": torch.zeros((max_bs, topk), **int64),
            "scores": torch.zeros((max_bs, topk), **float32),
            "hidden": torch.zeros(
                (max_bs, topk, hidden_size), dtype=dtype, device=device
            ),
            # The accepted frontier (lane slot 0) and the lanes' positions and slots.
            "frontier": torch.zeros((max_bs,), **int64),
            "positions": torch.zeros((max_bs * topk,), **int64),
            "slot_starts": torch.zeros((max_bs,), **int64),
            # Frontier pool indices, ping-ponged between consecutive depths.
            "frontier_index": torch.zeros((2, max_bs, topk), **int64),
            # The round's requests' rows of the next round's inputs.
            "rows": torch.zeros((max_bs,), **int64),
            # Live requests, which a graph's batch statistics read past its padding.
            "live_rows": torch.zeros((1,), dtype=torch.int32, device=device),
            "sampled": torch.zeros((1,), dtype=torch.bool, device=device),
            # The root's first child's pool index, where depth 0's children start.
            "first_child": torch.ones((1,), dtype=torch.int32, device=device),
            # By depth parity: a depth's decision reads the previous depth's deltas.
            "work_deltas": torch.zeros((2, topk + 1), **float32),
            # The ranked pool: each request's best nodes and their scores.
            "top_scores": torch.zeros(
                (max_bs, self.policy.verify_num_limit), **float32
            ),
            "top_index": torch.zeros((max_bs, self.policy.verify_num_limit), **int64),
            # A W=0 round's verify_num: the root alone.
            "root_verify_num": torch.ones((1,), dtype=torch.int32, device=device),
        }
        # Depth 1's frontier: the root's children, pool nodes 1..K.
        self._root_children = (torch.arange(topk, device=device) + 1).repeat(max_bs, 1)
        # Depth 1's lane masks: lane r sees its own slot r (bit r of word 0).
        seed = torch.zeros((topk, self.tree_lanes.mask_words), **int64)
        seed[:, :1] = (1 << torch.arange(topk, device=device))[:, None]
        self._tree_seed_lane_mask = seed
        self._depth_done = [torch.cuda.Event() for _ in range(depth)]

    # --- Round ---

    @override
    def draft(self, draft_input: EagleDraftInput) -> torch.Tensor:
        """The round's first step, the root's children and depth 1's lanes; the
        next round's inputs are the root alone until ``finish_round`` writes
        the tree."""
        bs = draft_input.accept_lengths.shape[0]
        k = self.lanes_per_request
        pool, state = self._pool, self._round

        next_tokens = self._last_verified_window(bs, draft_input)
        self.tree_spec.draft_parent_buf[:bs].copy_(self.tree_spec.chain_parent)

        frontier = self._accepted_frontier(bs, draft_input)
        if self._accept_stats is not None:
            path = self._sampling_backend.accepted_path(bs, self.spec_num_tokens)
            self._accept_stats.path[:bs].copy_(path)
        narrowing = AcceptedPrefixPublisher(self.attn_backend, frontier)
        query = self._graph_query_tokens
        if query is not None and self._drafts_kv_only(query // bs, bs):
            # A one-row verify (a graph or an eager decode) from the W=0 batch
            # size: its round is W=0 (finish_round), whose tree is the root
            # alone.
            self._run_first_step(bs, draft_input, narrowing, kv_only=True)
            pool["tokens"][:bs, 0] = next_tokens[:, 0]
            state["rows"][:bs].copy_(
                self.input_buffers.state_write_req_pool_indices_buf[:bs]
            )
            return next_tokens
        logits_output, _ = self._run_first_step(
            bs, draft_input, narrowing, kv_only=False
        )

        # Depth 1: the root's K best children (head softmax, best first).
        top_p, top_tokens = logits_output.draft_topk
        if self.harness.sampled_trees:
            self._load_round_sampling(bs)
            self._sample_children(
                logits_output,
                top_tokens[:, None],
                top_p[:, None],
                width=None,
                slot_base=0,
                cumu_start=state["first_child"],
                launch=0,
            )
        pool["tokens"][:bs, 0] = next_tokens[:, 0]
        eagle_harness_update_node_data(
            pool["scores"][:bs],
            pool["tokens"][:bs],
            pool["work"][:bs],
            pool["sort"][:bs],
            top_p,
            top_tokens,
        )
        state["tokens"][:bs].copy_(top_tokens)
        state["scores"][:bs].copy_(top_p)
        state["hidden"][:bs].copy_(
            logits_output.hidden_states[:, None, :].expand(-1, k, -1)
        )
        state["frontier"][:bs].copy_(frontier)
        # The next forward refills the input buffers before the round completes.
        state["rows"][:bs].copy_(
            self.input_buffers.state_write_req_pool_indices_buf[:bs]
        )
        self._start_lanes(bs)
        return next_tokens

    def _load_round_sampling(self, bs: int) -> None:
        """The round's per-request sampling scalars (greedy requests at
        temperature 0) and a fresh draw counter; tensor-only, in the graph."""
        pools, sampled = self._pools, self._sampled
        pool_indices = self.input_buffers.req_pool_indices_buf[:bs]
        top_k = sampled["top_k"][:bs]
        torch.index_select(pools.top_k, 0, pool_indices, out=top_k)
        temperature = sampled["temperature"][:bs]
        torch.index_select(pools.temperature, 0, pool_indices, out=temperature)
        temperature.masked_fill_(top_k == 1, 0.0)
        sampled["round"].add_(1)

    @override
    def prepare_round_sampling(
        self, sampling_params_list: list[SamplingParams]
    ) -> None:
        self._round_sampled = self.harness.sampled_trees and any(
            params.top_k != 1 for params in sampling_params_list
        )

    @override
    def replay_decode_graph(
        self, graph: torch.cuda.CUDAGraph, *, bs: int, graph_bs: int
    ) -> None:
        """With device-chained rounds, replay the decode graph on the round
        stream and launch its round's depth 1 behind it: the forward's stream
        waits for the decode graph alone, so the verified-state commit, the
        outputs and the next forward's staging run beside the round."""
        if self._chain is None or bs == 0:
            graph.replay()
            return
        if self._launched_rows is not None:
            raise RuntimeError(
                "EAGLE-Harness decode graph replayed before finish_round took "
                "the round the last replay launched"
            )
        self._open_round(bs, graph_bs, num_extends=0, kv_only=False)
        stream, round_stream = torch.cuda.current_stream(), self._round_stream
        round_stream.wait_stream(stream)
        with torch.cuda.stream(round_stream):
            graph.replay()
            self._target_done.record()
            # Its graph launches the rest of the round.
            self._depth_graphs[(graph_bs, 1)].replay()
        stream.wait_event(self._target_done)
        self._launched_rows = graph_bs

    @maybe_inference_mode()
    def finish_round(self, ctx: ForwardContext, graph_bs: int | None) -> None:
        """Start drafting the depths the policy decides, on the round stream:
        begin the round and launch depth 1 (unless the decode graph's replay
        did); a device-chained round launches the rest on the GPU, otherwise
        every next depth whose decision has landed launches here and the rest
        in ``complete_round``.

        ``graph_bs`` is the padded batch the decode graph replayed, whose depth
        graphs then replay too (None: the forward ran eagerly, and so do the
        depths). Batch statistics (work deltas, the verify ranking) read only
        the live rows. The round draws its children when a request samples.
        """
        bs = ctx.bs
        launched, self._launched_rows = self._launched_rows, None
        kv_only, self._kv_only_round = self._kv_only_round, False
        if bs == 0 or self.input_buffers.all_extends_mid_chunk:
            return
        skip = False
        if launched is None:
            skip = self._open_round(
                bs, graph_bs, num_extends=ctx.num_extends, kv_only=kv_only
            )
        elif launched != graph_bs:
            raise RuntimeError(
                f"EAGLE-Harness decode graph at {launched} rows launched a round "
                f"the forward finishes at {graph_bs}"
            )
        chained = self._chain is not None and graph_bs is not None
        self._pending = pending = _PendingRound(
            ctx=ctx,
            stream=torch.cuda.current_stream(),
            bs=bs,
            graph_bs=graph_bs,
            sampled=self._round_sampled,
            chained=chained,
            skip=skip,
        )
        self._skip_inputs = skip
        if launched is not None or skip:
            return
        self._round_stream.wait_stream(pending.stream)
        with torch.cuda.stream(self._round_stream):
            if self.measurement is not None:
                self._measure_round(pending)
            elif chained:
                # Its graph launches the rest of the round.
                self._depth_graphs[(graph_bs, 1)].replay()
            else:
                # Depth 1 begins the round on the device; the policy always drafts it.
                self._launch_depth(pending, 1)
                self._advance(pending, pause_before_wait=True)

    def _open_round(
        self,
        bs: int,
        graph_bs: int | None,
        *,
        num_extends: int,
        kv_only: bool,
    ) -> bool:
        """Before a round's depth 1, on the forward's stream: refuse it when it
        could reach a depth its padded batch did not capture, count it (exec
        mode 2: book its measurement), and write its live requests and sampled
        flag (on change). Returns whether it is a W=0 round, which the
        policy does not count: its rounds and decisions skip it."""
        if graph_bs is not None:
            self._check_round_graphs(bs, graph_bs)
        self._join_round_slots(bs, num_extends)
        measurement = self.measurement
        skip = False
        if measurement is not None:
            if num_extends > 0:
                measurement.on_extend()
            else:
                measurement.record_verify(bs)
        else:
            # A K/V-only draft step left no children: W=0 whatever the batch.
            # A prefill-only forward's requests join the running decode batch,
            # whose next verify reads this round's width: decide W=0 by both
            # (else a small prefill makes the whole batch verify full trees).
            ctx_len = self.input_buffers.mean_context_len
            joined = self._cap_batch_size(bs, num_extends)
            if joined > bs:
                # The joined requests' mean, the rest at the batch's before.
                ctx_len = (bs * ctx_len + (joined - bs) * self._decode_ctx) // joined
            # Every round leaves the batch the next prefill joins.
            self._decode_ctx = ctx_len
            # Graph-replayed or eager, the next forward verifies the roots
            # alone (prepare_decode_graph_token_layout).
            skip = kv_only or self._skip_round(joined, ctx_len)
            if self._accept_stats is not None:
                self._accept_stats.accepted(
                    bs, num_extends, self.policy.ranked, self.policy.flat
                )
                self._accept_stats.open_round(bs, num_extends > 0, skip)
            if not skip:
                # A joined batch's verify takes its caps at its context.
                self.policy.next_round(bs, joined, ctx_len)
                self._round_published = True
            if self._round_stats is not None:
                width = chain_table_width(self.harness.chain_width_table, bs)
                if skip:
                    width = 0
                line = self._round_stats.record(bs, width, num_extends > 0)
                if line is not None:
                    logger.info(line)
                    if self._accept_stats is not None:
                        with allow_host_sync("acceptance curve log line"):
                            summary = self._accept_stats.summary()
                        logger.info(f"EAGLE-Harness accept curves: {summary}")
        state = self._round
        if bs != self._live_rows:
            state["live_rows"].fill_(bs)
            self._live_rows = bs
        if self._round_sampled != self._live_sampled:
            state["sampled"].fill_(self._round_sampled)
            self._live_sampled = self._round_sampled
        return skip

    def _skip_round(self, bs: int, ctx_len: int) -> bool:
        """Whether a round of ``bs`` requests is a W=0 round: the table's
        entry for ``bs`` and the batch's mean context length ``ctx_len`` is
        W=0. The host's estimate (``InputBuffers.mean_context_len``, from the
        block tables' pages) rounds the device's mean cached length, the
        table's context axis, up to whole pages (the cost grows with the
        batch's K/V; one long request does not make a short batch draft)."""
        table = self._w0_table
        return 0 < self._w0_from <= bs and table is not None and table.w0(bs, ctx_len)

    def _join_round_slots(self, bs: int, num_extends: int) -> None:
        """Before the round opens (its policy round not counted yet): the
        request rows the next verify reads. A decode (or mixed) round drafts
        every request's tree, so its rows replace them. A prefill-only round's
        requests join the decode batch, whose trees an earlier round drafted:
        its rows add to them, and that round's ``verify_num`` (1 after a W=0
        round), which this round's publish overwrites, is read first (the
        next forward's verify would wait for it anyway) and carried."""
        slots = frozenset(self.input_buffers.req_pool_indices_host[:bs])
        if num_extends < bs:
            self._round_slots = slots
            self._carried_verify_num = 0
            return
        self._round_slots |= slots
        if (
            self.measurement is None
            and self._round_published
            and self._verify_narrows()
        ):
            self._carried_verify_num = max(
                self._carried_verify_num, self._last_verify_num()
            )

    def _verify_narrows(self) -> bool:
        """Whether some batch's verify may forward fewer rows per request
        than the full window, so a joined batch's verify reads the carried
        ``verify_num``: a width below the window (``verify_graph_widths``),
        or a W=0 round's one row, which only the batches a W=0 row serves
        verify (``_serves_w0``; the largest batch's graph may serve none)."""
        if self._verify_full_only():
            return False
        window = self.spec_num_tokens
        return self._w0_from > 0 or any(
            len(verify_graph_widths(bs, window, full_only=False)) > 1
            for bs in {1, min(2, self.input_buffers.max_bs)}
        )

    def _cap_batch_size(self, bs: int, num_extends: int) -> int:
        """The batch size whose verify width caps a round of ``bs`` requests
        takes (after ``_join_round_slots``): a prefill-only round's requests
        join the decode batch, whose next verify reads their trees with the
        batch's, so it takes the joined batch's (the last decode round's
        requests and the prefill-only rounds' since; else its small batch
        drafts trees as wide as an uncapped one, which the whole batch's next
        verify then forwards)."""
        if num_extends < bs:
            return bs
        return max(bs, len(self._round_slots))

    def _check_round_graphs(self, bs: int, graph_bs: int) -> None:
        """Refuse a round of ``bs`` requests on padded batch ``graph_bs`` that
        could reach a depth the batch did not capture."""
        depth = self.round_depth(bs)
        if (graph_bs, depth) not in self._depth_graphs:
            raise RuntimeError(
                f"EAGLE-Harness round of {bs} requests can draft depth {depth}, "
                f"which its padded batch {graph_bs} did not capture (round_depth)"
            )

    def _measure_round(self, pending: _PendingRound) -> None:
        """Exec mode 2: draft the whole round at the measured widths between
        drained GPUs, sample its draft time, and write the batch's samples
        once it has all its rounds."""
        measurement, policy = self.measurement, self.policy
        bs = pending.bs
        with allow_host_sync("exec mode 2 measures between drained GPUs"):
            average_cache_len = int(self._round["frontier"][:bs].sum()) // bs
            if measurement.measured_batch_size is not None:
                policy.next_widths(bs, measurement.measured_batch_size)
            policy.write_round()
        measurement.begin_draft()
        # Measured widths never wait for the device: every depth drafts now.
        self._launch_depth(pending, 1)
        self._advance(pending, pause_before_wait=True)
        measurement.end_draft(
            bs, policy.draft_width, policy.verify_width_now, average_cache_len
        )
        if measurement.complete():
            test_dir = measurement.write_model_records()
            logger.info(f"EAGLE-Harness cost measurement: wrote {test_dir}")

    @override
    @maybe_inference_mode()
    def complete_round(self) -> None:
        """Draft the rest of the pending round, then rank its pool and write
        its verify tree into the next round's inputs (a device-chained round
        does all this on the GPU), and order the forward's stream after it.

        The rest runs on the round stream, so the inputs and attention
        metadata the next forward queued on the forward's stream since
        ``finish_round`` run beside the depths instead of between them.
        """
        pending = self._pending
        if pending is None:
            return
        self._pending = None
        if pending.skip:
            # No depth ordered the round stream after draft's pool writes.
            self._round_stream.wait_stream(pending.stream)
        with torch.cuda.stream(self._round_stream):
            if pending.skip:
                self._write_root_tree(pending.bs)
            elif not pending.chained:
                self._advance(pending, pause_before_wait=False)
                if pending.graph_bs is not None:
                    self._finalize_graphs[(pending.graph_bs, pending.sampled)].replay()
                else:
                    self._write_verify_tree(pending.bs, pending.sampled)
            self._finalize_done.record()
        pending.stream.wait_stream(self._round_stream)

    # --- Verify width ---

    @functools.cached_property
    def _device_chain_available(self) -> bool:
        """``eagle_harness_device_chain_available``, probed once: every
        replay asks for the capacities, and on platforms without the chain
        ops (ROCm) each probe raises and catches ``NoKernelFoundError``."""
        return eagle_harness_device_chain_available()

    @override
    def decode_graph_query_capacities(self, bs: int) -> tuple[int, ...]:
        """Tree rounds verify every request at the narrowest of the widths
        ``verify_graph_widths`` (8, 16, 32, ... below the full window, then the
        full window; a batch's start at 4) that holds the
        round's ``verify_num`` nodes (``prepare_decode_graph_token_layout``): ``bs``
        times that width rows. EAGLE-4 picks one ``verify_num`` per round and
        each request's tree puts its nodes first, so the rows past them are
        never accepted and need no forward. An eager decode (a batch no
        decode graph serves) verifies at the same width
        (``eager_decode_layout``). The rounds ``_verify_full_only`` names
        verify the full window."""
        full_only = self._verify_full_only()
        widths = verify_graph_widths(bs, self.spec_num_tokens, full_only=full_only)
        if not full_only and self._serves_w0(bs):
            # W=0 rounds verify each request's root alone. Elsewhere a W=0
            # round's roots verify on the next width (the batch shrank).
            widths = (1, *widths)
        return tuple(bs * w for w in widths)

    def _verify_full_only(self) -> bool:
        """Whether every verify forwards the full window: chains, and
        rounds chained on the device (the host never waits for their
        ``verify_num``), and servers without decode graphs (``eager_decode``:
        ``--enforce-eager``, which reserves no packed verify workspace
        (``packed_tree_verify``), or a backend without them). So do attention
        DP ranks, whose decode graphs are padded globally (the harness has no
        DP-local graphs): every rank must replay the same width, but each
        reads its own round's ``verify_num``.
        And so does a target whose decode logits come as a vocabulary shard
        or a DP sampling layout plan, which ``pad_verify_rows`` cannot pad."""
        processor = self._target_logits_processor
        return (
            self.harness.compute_intensity == "chain_intensity"
            or self.harness.eager_decode
            or self._device_chain_available
            or self.draft_model_runner.mapping.attn.dp_size > 1
            or (
                processor is not None
                and (
                    processor.sampled_logits_vocab_sharded
                    or processor.dp_sampling_enabled
                )
            )
        )

    @override
    def prepare_decode_graph_token_capture_layout(
        self, *, bs: int, query_tokens: int
    ) -> None:
        if query_tokens not in self.decode_graph_query_capacities(bs):
            raise ValueError(
                f"EAGLE-Harness captures no {query_tokens}-row verify for {bs} requests"
            )

    @override
    def prepare_decode_graph_token_layout(
        self,
        ctx: ForwardContext,
        *,
        actual_bs: int,
        padded_bs: int,
    ) -> int:
        """The verify graph's rows: the narrowest capacity holding every
        request's ``verify_num`` nodes, which the round's finalize (run by
        ``complete_round``, before this) mirrors to the host. The state
        backends learn the rows per request, which their commit reads. The
        mirror holds the last round's alone: a batch a prefill-only round
        joined verifies at the wider of its and the decode round's before it
        (``_join_round_slots``), and a batch with a request none of those
        rounds drafted for (or whose slot an admission, a retraction restore
        or a recapture reset since: ``_forget_round_slots``) verifies the full
        window."""
        capacities = self.decode_graph_query_capacities(padded_bs)
        self._kv_only_round = False
        if len(capacities) == 1:
            # Full window (no narrower bucket, or _verify_full_only).
            if self._accept_stats is not None:
                self._accept_stats.verify_width(self.spec_num_tokens)
            return capacities[0]
        # An idle replay (no request) reads no tree, and no round may have
        # published since a recapture.
        if actual_bs > 0 and self._round_slots.issuperset(
            self.input_buffers.req_pool_indices_host[:actual_bs]
        ):
            verify_num = max(self._carried_verify_num, self._last_verify_num())
            rows = next(c for c in capacities if c >= padded_bs * verify_num)
            if (
                rows == padded_bs
                and self._drafts_kv_only(1, padded_bs)
                and not self._skip_round(actual_bs, self.input_buffers.mean_context_len)
            ):
                # Out of W=0 (the context grew past its entries): the one-row
                # verify drafts K/V only, so verify the roots on the next width.
                rows = capacities[1]
            if self._round_stats is not None:
                self._round_stats.record_verify(verify_num, rows // padded_bs)
        else:
            rows = capacities[-1]
        width = rows // padded_bs
        self._kv_only_round = self._drafts_kv_only(width, padded_bs)
        self._verify_query_width = width
        if self._accept_stats is not None:
            self._accept_stats.verify_width(width)
        ctx.attn_backend.set_verify_query_width(
            None if width == self.spec_num_tokens else width
        )
        return rows

    def _last_verify_num(self) -> int:
        """The last round's ``verify_num``: 1 for a W=0 round (its trees are
        the roots alone; it published none)."""
        return 1 if self._skip_inputs else self._wait_verify_num()

    def _wait_verify_num(self) -> int:
        """The pending inputs' tree's ``verify_num``, which its finalize
        mirrors to the host: waits on the finalize's event (an event wait,
        which ``torch.cuda.set_sync_debug_mode`` does not flag), so the host
        sleeps through the round's last depth and finalize instead of
        spinning on the mirror."""
        self._finalize_done.synchronize()
        verify_num = self.policy.verify_ready()
        if verify_num is None:
            raise RuntimeError(
                "EAGLE-Harness round has no verify_num after its finalize"
            )
        return verify_num

    @override
    def set_decode_graph_query_extent(self, num_tokens: int | None) -> None:
        self._graph_query_tokens = num_tokens

    @override
    @contextmanager
    def eager_decode_layout(self, ctx: ForwardContext, *, bs: int) -> Iterator[None]:
        """An eager decode verifies as a decode graph of ``bs`` requests
        replays: at the narrowest width holding the round's ``verify_num``
        (``prepare_decode_graph_token_layout``), its forward narrowed as a
        capture's (``target_forward_context``)."""
        self._graph_query_tokens = self.prepare_decode_graph_token_layout(
            ctx, actual_bs=bs, padded_bs=bs
        )
        try:
            yield
        finally:
            self._graph_query_tokens = None

    @override
    def mark_packed_verify_rows(self, mask: torch.Tensor, *, bs: int) -> None:
        """A narrower verify forwards each request's first ``width`` window
        rows, request-major (``prepare_decode_graph_token_layout``): the
        ``bs`` live requests' rows lead and are all live, as the full
        window's are (the rows past each tree included); the padding
        requests' rows behind them are not."""
        width = self._verify_query_width
        if width is None or mask.shape[0] % width or bs * width > mask.shape[0]:
            raise ValueError(
                f"{mask.shape[0]} packed verify rows do not hold {bs} requests "
                f"at width {width}"
            )
        mask[: bs * width].fill_(True)
        mask[bs * width :].fill_(False)

    @override
    def target_forward_context(self, ctx: ForwardContext) -> AbstractContextManager:
        """A narrower verify (a graph's, or an eager decode's) forwards the
        window's first rows only."""
        rows = self._graph_query_tokens
        if rows is None or ctx.num_extends > 0 or rows == ctx.input_num_tokens:
            return nullcontext()
        return self._narrow_verify(ctx, rows)

    @contextmanager
    def _narrow_verify(self, ctx: ForwardContext, rows: int) -> Iterator[None]:
        """Forward each request's leading ``rows / bs`` window rows. One
        request's are the window's first rows; several requests' are gathered
        request-major to the front of the input buffers (and their tree
        metadata packed), and the buffers restored afterwards, as the sampler
        and the commit read the full window. Graph-capturable."""
        full, global_num_tokens = ctx.input_num_tokens, ctx.global_num_tokens
        bs = ctx.bs
        width = rows // bs
        if width * bs != rows or full != bs * self.spec_num_tokens:
            raise ValueError(
                f"a {rows}-row verify of {bs} requests does not narrow a "
                f"{full}-row window"
            )
        snapshots = []
        verify_inputs = None
        if bs > 1:
            snapshots = self._gather_leading_rows(bs, width)
            verify_inputs = self.tree_spec.verify_inputs
            verify_inputs.pack(bs, width)
        ctx.input_num_tokens = rows
        if global_num_tokens is not None:
            ctx.global_num_tokens = [rows] * len(global_num_tokens)
        try:
            yield
        finally:
            ctx.input_num_tokens = full
            ctx.global_num_tokens = global_num_tokens
            if verify_inputs is not None:
                verify_inputs.unpack()
            for view, saved in snapshots:
                view.copy_(saved)

    def _gather_leading_rows(
        self, bs: int, width: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Move each request's leading ``width`` rows of the per-token input
        buffers (ids, positions, M-RoPE positions, n-gram inputs) to the
        front, request-major; returns each window view with its saved copy."""
        window = self.spec_num_tokens
        full = bs * window
        buffers = self.input_buffers
        views = [
            buffers.input_ids_buf[:full],
            buffers.positions_buf[:full],
            *buffers.ngram_model_kwargs(full).values(),
        ]
        snapshots = []
        for view in views:
            saved = view.clone()
            snapshots.append((view, saved))
            rest = view.shape[1:]
            view[: bs * width].view(bs, width, *rest).copy_(
                saved.view(bs, window, *rest)[:, :width]
            )
        # [sections, tokens]: rows on the last dimension.
        view = buffers.mrope_positions_buf[:, :full]
        saved = view.clone()
        snapshots.append((view, saved))
        sections = view.shape[0]
        view[:, : bs * width].unflatten(1, (bs, width)).copy_(
            saved.view(sections, bs, window)[:, :, :width]
        )
        return snapshots

    @override
    def target_forward_outputs(
        self, ctx: ForwardContext, logits_output: LogitsProcessorOutput
    ) -> LogitsProcessorOutput:
        """A narrower verify's outputs padded with zero rows to each request's
        window: the sampler and the commit read the full window, whose rows
        past the tree are never accepted."""
        rows = self._graph_query_tokens
        if rows is None or ctx.num_extends > 0 or rows == ctx.input_num_tokens:
            return logits_output
        return pad_verify_rows(
            logits_output, ctx.input_num_tokens, num_requests=max(ctx.bs, 1)
        )

    def _advance(self, pending: _PendingRound, *, pause_before_wait: bool) -> None:
        """Launch each next depth the policy decides to draft, until the round
        stops (or, with ``pause_before_wait``, until a decision has not landed
        yet). A depth's decision runs at its start beside its forward, so the
        host learns whether to launch the next depth while the GPU drafts it;
        a width table round's depths are known up front and launch at once."""
        table_width = chain_table_width(self.harness.chain_width_table, pending.bs)
        if self.measurement is None and table_width is not None:
            # The table fixes the round on the host: no decision to wait for.
            while pending.depth < self.round_depth(pending.bs):
                pending.depth += 1
                self._launch_depth(pending, pending.depth)
            return
        policy = self.policy
        while True:
            depth = pending.depth
            go = policy.go_ready(depth + 1)
            if go is None:
                if pause_before_wait:
                    return
                go = self._wait_decision(depth)
            if not go:
                return
            pending.depth = depth + 1
            self._launch_depth(pending, depth + 1)

    def _wait_decision(self, depth: int) -> bool:
        """Whether depth ``depth + 1`` drafts: once ``depth`` has started, its
        decision lands within microseconds, so poll the go flag until then."""
        self._depth_done[depth - 1].synchronize()
        done = self._depth_done[depth]
        while True:
            # Queried first: a finished depth has published its decision.
            finished = done.query()
            go = self.policy.go_ready(depth + 1)
            if go is not None:
                return go
            if finished:
                raise RuntimeError(
                    f"EAGLE-Harness round has no decision after depth {depth}"
                )

    def _launch_depth(self, pending: _PendingRound, depth: int) -> None:
        """Draft ``depth`` and its decision (its captured graph, or eagerly),
        and mark where it ends."""
        if depth == 1:
            self._depth_done[0].record()
        if pending.graph_bs is not None:
            self._depth_graphs[(pending.graph_bs, depth)].replay()
        else:
            ctx = pending.ctx
            lanes = self._lane_context(
                pending.bs,
                ctx.global_num_tokens,
                ctx.global_bs,
                ctx.all_decode_or_idle,
            )
            with self.attn_backend.override_num_extends(0):
                self._draft_depth(pending.bs, lanes, depth, decide=True, chain=False)
        self._depth_done[depth].record()

    def _start_lanes(self, rows: int) -> None:
        """Depth 1's lane positions and slots (the accepted frontier) and lane
        masks; the lanes take this round's tables."""
        state, lanes = self._round, self.tree_lanes
        frontier = state["frontier"][:rows]
        lanes.set_frontier(rows, frontier)
        k, words = self.lanes_per_request, lanes.mask_words
        state["positions"][: rows * k].view(rows, k).copy_(
            frontier[:, None].expand(-1, k)
        )
        state["slot_starts"][:rows].copy_(frontier)
        lanes.lane_mask[: rows * k * words].view(rows, k, words).copy_(
            self._tree_seed_lane_mask
        )

    def _queue_work_deltas(self, rows: int, depth: int) -> None:
        """Depth ``depth``'s work deltas over the live rows among ``rows``, at
        the depths whose slot can ask for them (its work size; 0: none)."""
        policy = self.policy
        if not policy.deltas_depth(depth):
            return
        eagle_harness_work_deltas(
            self._pool["work"][:rows],
            self._round["work_deltas"][depth % 2],
            self._round["live_rows"],
            policy.work_sizes[depth : depth + 1],
            policy.past_verify_num,
        )

    @override
    @maybe_inference_mode()
    def capture_round_graphs(
        self, graph_bs: int, *, stream: torch.cuda.Stream, pool: tuple[int, int]
    ) -> None:
        """Capture each draft depth at the decode graph's padded batch: its
        widths, pool sizes and work list sizes are device slots, so one graph
        per depth serves every round. Only the depths reachable by the rounds
        that replay it: of floor + 1 to ``graph_bs`` live requests
        (``_graph_floors``).
        A device chain's depths launch the round's next graph after their
        decision; depths 2 and on and the finalize are instantiated for device
        launch."""
        floor = self._graph_floors.get(graph_bs, 0)
        depths = max(self.round_depth(bs) for bs in range(floor + 1, graph_bs + 1))
        lanes = self._lane_context(graph_bs, None, None, True)
        chain = self._chain
        with torch.cuda.stream(stream), self.attn_backend.override_num_extends(0):
            # Warm up on a full round, without the decisions whose state the rounds own.
            self.policy.write_full_round()
            self._start_lanes(graph_bs)
            for depth in range(1, depths + 1):
                self._draft_depth(graph_bs, lanes, depth, decide=False, chain=False)
                torch.cuda.synchronize()
                # The host launches depth 1 (an ordinary graph); the GPU, the rest.
                graph = torch.cuda.CUDAGraph(keep_graph=chain is not None and depth > 1)
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._draft_depth(
                        graph_bs, lanes, depth, decide=True, chain=chain is not None
                    )
                self._depth_graphs[(graph_bs, depth)] = graph
            samples = (False, True) if self.harness.sampled_trees else (False,)
            if isinstance(self.policy, DevicePolicy):
                # The finalize below is captured without a warm-up round.
                self.policy.warm_up_verify_publish()
            # The mirror may still hold the last served round's verify_num
            # (the warm-up stores nothing): forgetting every slot keeps it
            # unread until _open_round names new slots and the policy's round
            # count moves past its tag.
            self._forget_round_slots(None)
            for sampled in samples:
                graph = torch.cuda.CUDAGraph(keep_graph=chain is not None)
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._write_verify_tree(graph_bs, sampled)
                self._finalize_graphs[(graph_bs, sampled)] = graph
            if chain is not None:
                chain.instantiate(
                    graph_bs,
                    [self._depth_graphs[(graph_bs, d)] for d in range(2, depths + 1)],
                    [self._finalize_graphs[(graph_bs, sampled)] for sampled in samples],
                    stream,
                )
            if self.harness.sampled_trees:
                # Serving's draws start at round 1 however many warmups capture ran.
                self._sampled["round"].zero_()

    @override
    def release_round_graphs(self) -> None:
        # A recapture follows; the mirror keeps the last round's verify_num,
        # unread until _open_round names new slots and the policy's round
        # count moves past its tag.
        self._forget_round_slots(None)
        if self._chain is not None:
            self._chain.release()
        self._depth_graphs.clear()
        self._finalize_graphs.clear()

    def _lane_context(
        self,
        bs: int,
        global_num_tokens: list[int] | None,
        global_bs: list[int] | None,
        all_decode_or_idle: bool,
    ) -> ForwardContext:
        """The forward context of a depth's ``K`` lanes per request."""
        k = self.lanes_per_request
        return ForwardContext(
            bs=bs,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, bs, k),
            attn_backend=self.attn_backend,
            token_to_kv_pool=self.token_to_kv_pool,
            input_num_tokens=bs * k,
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.LAST,
            global_num_tokens=global_num_tokens,
            global_bs=global_bs,
            all_decode_or_idle=all_decode_or_idle,
        )

    def _draft_depth(
        self, bs: int, lanes: ForwardContext, depth: int, *, decide: bool, chain: bool
    ) -> None:
        """Forward depth ``depth``'s frontier (lane slots ``(depth - 1) * K``
        on) and append the ``K`` best children of each row's ``widths[depth]``
        best frontier nodes to the pool from ``cumu_starts[depth]`` on; leaves
        the next frontier in the round buffers. With ``decide``, the decision
        after ``depth`` (which reads only the previous depth's work deltas)
        runs beside the forward, after the round's start at depth 1; with
        ``chain`` (a captured depth of a device chain), the launch of the
        round's next graph follows that decision there, off the forward's
        path, and starts once this depth's graph has ended.

        All ``K`` lanes forward; past the width their outputs are dropped, and
        their K/V (in their own lane slots) is no node's ancestor. The lane
        masks this depth's forward reads come from the previous depth's
        update (depth 1's from ``_start_lanes``).
        """
        k, policy = self.lanes_per_request, self.policy
        pool, state, tree_lanes = self._pool, self._round, self.tree_lanes
        width = policy.widths[depth : depth + 1]
        cumu_start = policy.cumu_starts[depth : depth + 1]
        stream, decide_stream = torch.cuda.current_stream(), self._decide_stream
        if decide:
            decide_stream.wait_stream(stream)
            with torch.cuda.stream(decide_stream):
                if depth == 1:
                    policy.begin_round(
                        state["live_rows"], state["frontier"][:bs], state["sampled"]
                    )
                    # Depth 0 weighs the root (one node) against its K children.
                    self._queue_work_deltas(bs, 0)
                policy.decide(depth, state["work_deltas"][(depth - 1) % 2])
                if chain:
                    self._chain.end_depth(bs, depth, policy.go, state["sampled"])
        self.attn_backend.publish_draft_step_locations(
            cache_start=state["slot_starts"][:bs], num_tokens=k
        )
        with tree_lanes.lane_forward():
            logits_output = self.draft_model_runner.forward(
                ctx=lanes,
                input_ids=state["tokens"][:bs].view(-1),
                positions=state["positions"][: bs * k],
                captured_hidden_states=state["hidden"][:bs].view(bs * k, -1),
                spec_step_idx=depth,
            )
        if decide and depth == 1:
            # Depth 1's counts come from the round's start.
            stream.wait_stream(decide_stream)
        # The lanes' children; each request expands its first ``width`` rows.
        child_p, child_tokens = (
            output.view(bs, k, k) for output in logits_output.draft_topk
        )
        if self.harness.sampled_trees:
            self._sample_children(
                logits_output,
                child_tokens,
                child_p,
                width=width,
                slot_base=1 + (depth - 1) * k,
                cumu_start=cumu_start,
                launch=depth,
            )
        # Children sit one depth below the frontier the forward expanded.
        expanded = (
            self._root_children[:bs]
            if depth == 1
            else state["frontier_index"][(depth + 1) % 2][:bs]
        )
        words = tree_lanes.mask_words
        eagle_harness_draft_depth_update(
            child_p,
            child_tokens,
            expanded,
            logits_output.hidden_states.view(bs, k, -1),
            state["tokens"][:bs],
            state["scores"][:bs],
            state["hidden"][:bs],
            state["frontier_index"][depth % 2][:bs],
            pool["tokens"][:bs],
            pool["scores"][:bs],
            pool["prev"][:bs],
            pool["work"][:bs],
            pool["sort"][:bs],
            state["positions"][: bs * k].view(bs, k),
            state["slot_starts"][:bs],
            tree_lanes.lane_mask[: bs * k * words].view(bs, k, words),
            width,
            depth,
            cumu_start,
            policy.past_verify_num,
            tree_lanes.num_slots,
        )
        self._queue_work_deltas(bs, depth)
        if decide and depth > 1:
            stream.wait_stream(decide_stream)

    def _write_verify_tree(self, bs: int, sampled: bool) -> None:
        """Rank the pool of the live rows among ``bs``, size the verify, and
        write the verify tree as the next round's inputs: the best nodes in
        ancestor-first score order, root first; unused slots repeat the root
        with parent -1 and are never accepted.

        All on the device: the verify size reads the previous round's ranked
        scores (the first round its own), and this round's wait there for the
        next.
        """
        pool, policy, state = self._pool, self.policy, self._round
        live_rows = state["live_rows"]
        top_scores, top_index = state["top_scores"][:bs], state["top_index"][:bs]
        eagle_harness_stable_topk_desc(
            pool["scores"][:bs],
            live_rows,
            policy.cumu_count,
            policy.verify_count,
            top_scores,
            top_index,
        )
        policy.select_verify(top_scores)
        eagle_harness_write_verify_tree(
            top_index,
            pool["tokens"][:bs],
            pool["prev"][:bs],
            state["rows"][:bs],
            self.runtime_states.future_input_map,
            self.runtime_states.future_parent_map,
            live_rows,
            policy.verify_num,
        )
        if sampled:
            # Only sampling rows read the tables; deterministic nodes carry slot -1.
            draft_q, round_q = self.runtime_states.future_draft_q, self._sampled_q
            eagle_harness_publish_draft_q(
                top_index,
                round_q.slot[:bs],
                round_q.pos[:bs],
                round_q.q[:bs],
                round_q.q_ids[:bs],
                state["rows"][:bs],
                draft_q.q,
                draft_q.q_ids,
                draft_q.slot,
                draft_q.pos,
                live_rows,
                policy.verify_num,
            )

    def _write_root_tree(self, bs: int) -> None:
        """A W=0 round's finalize: each live request's verify tree is its
        root alone (the token ``draft`` wrote at pool node 0), the next
        round's inputs; slots past it repeat the root with parent -1, as
        ``_write_verify_tree``'s unused slots do. Eager, on the live rows.
        It publishes no draft q: the root has no child, so a sampled tree's
        verify reads no q and draws the root's token from p' alone, as a
        plain decode samples it (greedy: its argmax)."""
        pool, state = self._pool, self._round
        top_index = state["top_index"][:bs]
        top_index[:, 0].zero_()
        eagle_harness_write_verify_tree(
            top_index,
            pool["tokens"][:bs],
            pool["prev"][:bs],
            state["rows"][:bs],
            self.runtime_states.future_input_map,
            self.runtime_states.future_parent_map,
            state["live_rows"],
            state["root_verify_num"],
        )


def pad_verify_rows(
    logits_output: LogitsProcessorOutput, rows: int, *, num_requests: int
) -> LogitsProcessorOutput:
    """``logits_output`` with its per-row outputs (logits, argmax ids, hidden
    states), ``num_requests`` requests' rows request-major, padded with zero
    rows to ``rows`` (each request's to ``rows / num_requests``); zero
    logits are finite, so the NaN audit passes them.

    Raises:
        NotImplementedError: The outputs carry a vocabulary shard or other
            per-row data this does not pad.
        ValueError: ``rows`` does not split evenly across ``num_requests``.
    """
    if (
        logits_output.vocab_shard is not None
        or logits_output.logits_layout_plan is not None
        or logits_output.logprob_scores is not None
        or logits_output.full_vocab_topk is not None
    ):
        raise NotImplementedError(
            "a narrower EAGLE-Harness verify pads logits rows only, not vocabulary "
            "shards, layout plans or full-vocabulary scores"
        )
    if rows % num_requests:
        raise ValueError(
            f"{rows} verify rows do not split across {num_requests} requests"
        )
    window = rows // num_requests

    def pad(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        width = tensor.shape[0] // num_requests
        if num_requests == 1 or width == window:
            return F.pad(
                tensor, (0, 0) * (tensor.dim() - 1) + (0, rows - tensor.shape[0])
            )
        rest = tensor.shape[1:]
        out = tensor.new_zeros((num_requests, window, *rest))
        out[:, :width].copy_(tensor.view(num_requests, width, *rest))
        return out.view(rows, *rest)

    return dataclasses.replace(
        logits_output,
        next_token_logits=pad(logits_output.next_token_logits),
        next_token_ids=pad(logits_output.next_token_ids),
        hidden_states=pad(logits_output.hidden_states),
    )
