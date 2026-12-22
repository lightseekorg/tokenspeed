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

"""EAGLE-Harness rounds across forwards on a GPU: a real drafter, device
policy (on synthetic cost data) and round kernels, with a weightless draft
model and an attention backend without a KV cache standing in for the rest.

``draft`` seeds a round, which drafts on the round stream beside the next
forward's staging until ``complete_round`` joins it: an eager round has
``finish_round`` and the host launch each depth once the device's decision
lands, a round on the graphs ``capture_round_graphs`` records launches them on
the GPU, behind the decode graph (``replay_decode_graph``) or from
``finish_round``."""

from __future__ import annotations

import functools
import json
import logging
import os
import random
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest  # noqa: E402
import tokenspeed_engine.scheduler as ts  # noqa: E402
import torch  # noqa: E402
from ci_system.ci_register import register_cuda_ci  # noqa: E402
from tokenspeed_kernel.ops.sampling.eagle_harness import (  # noqa: E402
    eagle_harness_device_chain_available,
)
from tokenspeed_kernel.platform import current_platform  # noqa: E402
from transformers import LlamaConfig, PretrainedConfig  # noqa: E402

register_cuda_ci(
    est_time=10,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-mi45*"],
    disabled_on_runners_reason="the eagle_harness kernels are built for NVIDIA and gfx950 only",
)

from test.runtime.scheduler_driver import advance_scheduler  # noqa: E402

import tokenspeed.runtime.execution.drafter.eagle_harness.device_policy as device_policy_module  # noqa: E402
import tokenspeed.runtime.execution.drafter.eagle_harness.drafter as drafter_module  # noqa: E402
import tokenspeed.runtime.execution.forward_step as forward_step_module  # noqa: E402
from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.engine.scheduler_utils import make_config  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.drafter.eagle import EagleDraftInput  # noqa: E402
from tokenspeed.runtime.execution.drafter.eagle_harness.accept_stats import (  # noqa: E402
    AcceptStats,
    booked_batch_sizes,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.config import (  # noqa: E402
    ChainWidthEntry,
    ChainWidthTable,
    EagleHarnessConfig,
    chain_table_width,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.cost import (  # noqa: E402
    load_cost_data,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.device_policy import (  # noqa: E402
    DevicePolicy,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.drafter import (  # noqa: E402
    EagleHarness,
    pad_verify_rows,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.round_stats import (  # noqa: E402
    RoundStats,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_caps import (  # noqa: E402
    VerifyCaps,
    parse_w_table,
)
from tokenspeed.runtime.execution.drafter.eagle_harness.verify_graphs import (  # noqa: E402
    verify_graph_widths,
)
from tokenspeed.runtime.execution.forward_batch_info import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.forward_step import (  # noqa: E402
    ForwardStepRunner,
    freeze_gc,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.model_executor import (  # noqa: E402
    ModelExecutor,
    ModelExecutorConfig,
)
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.execution.tree_spec import (  # noqa: E402
    TreeSpec,
    TreeSpecConfig,
)
from tokenspeed.runtime.layers.attention.backends.base import (  # noqa: E402
    AttentionBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (  # noqa: E402
    TreeVerifyInputs,
)
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessor,
    LogitsProcessorOutput,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import (  # noqa: E402
    ParallelLMHead,
)
from tokenspeed.runtime.models.llama_eagle4 import (  # noqa: E402
    Eagle4CandidateLogitsProcessor,
    Eagle4LogitsOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.triton import (  # noqa: E402
    TritonSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_params import SamplingParams  # noqa: E402
from tokenspeed.runtime.utils.env import envs  # noqa: E402
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (current_platform().is_nvidia or current_platform().is_cdna4),
    reason="the eagle_harness kernels are built for NVIDIA and gfx950 only",
)
# Device-chained rounds launch graphs from the GPU, which ROCm cannot.
needs_device_chain = pytest.mark.skipif(
    not eagle_harness_device_chain_available(),
    reason="needs device-side graph launch",
)

# Trees of K children per node, STEPS steps, NODES verified; POOL slots, MAX_BS a round.
K, STEPS, NODES, POOL, MAX_BS = 8, 6, 32, 16, 8
# Chains: STEPS and NODES.
CHAIN_STEPS, CHAIN_NODES = 15, 16
HIDDEN, VOCAB = 64, 4096
# GPU sleeps: the next forward's staging, and a launch or draft forward that runs late.
_STAGING_CYCLES, _LAG_CYCLES = 200_000_000, 2_000_000


@dataclass(frozen=True)
class _Shape:
    """A drafter's rounds: ``k`` children per node, ``steps`` steps, ``nodes``
    verified, sized by the policy of ``intensity`` and a chain's width table;
    the decode graphs' (padded batch, floor) buckets."""

    k: int
    steps: int
    nodes: int
    intensity: str
    table: ChainWidthTable
    graph_floors: tuple[tuple[int, int], ...]


_TREE = _Shape(K, STEPS, NODES, "high_intensity", (), ())


def _chain(table: ChainWidthTable, graph_floors: tuple[tuple[int, int], ...]) -> _Shape:
    return _Shape(1, CHAIN_STEPS, CHAIN_NODES, "chain_intensity", table, graph_floors)


def _write_cost_data(
    root: str,
    *,
    chain: bool = False,
    verify_slope: float = 0.012,
    tree_verify_widths: tuple[int, ...] = (0, 7, 15, 31),
) -> None:
    """Cost data at batch sizes 1, 2, 4 and 8, three 512-token context
    intervals each; from batch 4 the verify cost jumps at width 6, so those
    batches draft narrower depths (a chain's: verify widths 1, 2, 4, ..., 16
    and one draft width). ``verify_slope`` sets the bs=1 verify cost's growth
    per node and ``tree_verify_widths`` a tree's verify widths."""
    llm = [0, 1, 3, 5, 7, 9, 11, 13, 15] if chain else list(tree_verify_widths)
    slm = [0] if chain else [0, 1, 3, 7]
    for bs in (1, 2, 4, 8):
        for model, widths, base, slope in (
            ("model_llm", llm, 4000.0, verify_slope if bs == 1 else 0.012),
            ("model_slm", slm, 170.0, 0.01),
        ):
            path = os.path.join(root, "cost", f"bs_{bs}", model)
            os.makedirs(path)
            for interval in range(3):
                v0 = base * (1 + 0.15 * (bs - 1)) * (1 + 0.05 * interval)
                values = [
                    v0 * (1 + slope * w * (2 * bs - 1) + 0.3 * (w >= 5 and bs >= 4))
                    for w in widths
                ]
                with open(
                    os.path.join(path, f"model_interval_{interval}.json"), "w"
                ) as f:
                    json.dump(
                        {
                            "value": values,
                            "index": widths,
                            "ratio": [v / values[0] for v in values],
                            "cache_length_step": 512,
                        },
                        f,
                    )


class _TimedPolicy(DevicePolicy):
    """The device policy, its launches landing late (a GPU sleep on the
    launching stream first) or in program order (the device drained before
    and after each, whatever the drafter's streams wait for)."""

    def __init__(self, *args, late: bool, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.late = late

    def _timed(self, launch: Callable[..., None], *args: torch.Tensor | int) -> None:
        if self.late:
            torch.cuda._sleep(_LAG_CYCLES)
        else:
            torch.cuda.synchronize()
        launch(*args)
        if not self.late:
            torch.cuda.synchronize()

    def begin_round(
        self, live_rows: torch.Tensor, frontier: torch.Tensor, sampled: torch.Tensor
    ) -> None:
        self._timed(super().begin_round, live_rows, frontier, sampled)

    def decide(self, depth: int, work_deltas: torch.Tensor) -> None:
        self._timed(super().decide, depth, work_deltas)

    def select_verify(self, top_scores: torch.Tensor) -> None:
        self._timed(super().select_verify, top_scores)


class _DraftModel:
    """The EAGLE-4 draft model's parts the drafter configures: its config and
    candidate logits processor (the weights stay out), whose rows carry
    ``num_candidates`` candidates (``_DraftRunner``)."""

    num_candidates = 2 * K

    def __init__(self, mapping: Mapping) -> None:
        self.config = LlamaConfig(vocab_size=VOCAB, hidden_size=HIDDEN)
        self.logits_processor = Eagle4CandidateLogitsProcessor(
            self.config,
            tp_rank=mapping.lm_head.tp_rank,
            tp_size=mapping.lm_head.tp_size,
            tp_group=mapping.lm_head.tp_group,
        )

    def get_hot_token_id(self) -> None:
        return None


@dataclass(frozen=True)
class _DraftModelConfig:
    dtype: torch.dtype
    requires_request_token_history: bool


@dataclass(frozen=True)
class _TargetModelConfig:
    """The target ModelConfig fields EagleHarnessConfig reads."""

    hf_eos_token_id: int | None
    hf_text_config: PretrainedConfig


class _DraftRunner:
    """Stands in for the draft ModelRunner (no weights): each output row's
    2K candidates and their logits, of which its K best children, are a fixed
    function of its input token, sharper for some tokens than for others, so
    rounds stop at different depths. A forward takes ``forward_cycles`` of GPU
    time."""

    def __init__(self, forward_cycles: int) -> None:
        self.forward_cycles = forward_cycles
        # Forwards run (eagerly: a replayed graph runs none).
        self.forwards = 0
        # Of them, K/V-only draft steps (``ctx.draft_kv_only``).
        self.kv_only_forwards = 0
        self.device = torch.device("cuda")
        self.mapping = Mapping(rank=0, world_size=1)
        self.model = _DraftModel(self.mapping)
        self.model_config = _DraftModelConfig(
            dtype=torch.bfloat16, requires_request_token_history=False
        )

    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        captured_hidden_states: torch.Tensor,
        spec_step_idx: int,
    ) -> Eagle4LogitsOutput | None:
        self.forwards += 1
        torch.cuda._sleep(self.forward_cycles)
        if ctx.draft_kv_only:
            # As the draft model: the K/V write alone, no output.
            self.kv_only_forwards += 1
            return None
        rows, hidden = input_ids.long(), captured_hidden_states
        if ctx.gather_ids is not None:
            rows, hidden = rows[ctx.gather_ids], hidden[ctx.gather_ids]
        k = self.model.logits_processor.draft_top_k
        children = torch.arange(1, 2 * k + 1, device=rows.device)
        sharpness = 0.3 + 0.4 * (rows % 7)[:, None]
        logits = -sharpness * children
        candidates = (rows[:, None] * 31 + children * 97) % VOCAB
        # Contiguous rows, as the candidate head allocates its top-k.
        probs = torch.softmax(logits, dim=-1)[:, :k].contiguous()
        return Eagle4LogitsOutput(
            next_token_logits=logits,
            hidden_states=hidden.clone(),
            candidate_ids=candidates,
            draft_topk=(probs, candidates[:, :k].contiguous()),
        )


class _NoCacheBackend(AttentionBackend):
    """The draft attention backend without a KV cache: it publishes no write
    locations (the weightless draft model attends nothing)."""

    def __init__(self) -> None:
        self._init_pool_binding()

    def publish_draft_step_locations(
        self, cache_start: torch.Tensor, num_tokens: int
    ) -> None:
        pass


@dataclass
class _Rounds:
    """A drafter and the buffers the executor fills for its rounds."""

    drafter: EagleHarness
    buffers: InputBuffers
    states: RuntimeStates
    nodes: int  # verified per request
    # The padded batches whose round graphs replay, ascending (empty: rounds run eagerly).
    ladder: tuple[int, ...] = ()

    def capture(self, ladder: tuple[int, ...]) -> None:
        """(Re)capture the round graphs at each padded batch of ``ladder``,
        largest first, as the executor does after each decode graph; later
        rounds replay those of the smallest padded batch they fit. The
        garbage collector stays out of the captures, as the executor's
        (``freeze_gc``): an earlier test's objects freed mid-capture abort it."""
        drafter = self.drafter
        drafter.release_round_graphs()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool = torch.cuda.graph_pool_handle()
        with freeze_gc(enable_cudagraph_gc=False):
            for graph_bs in sorted(ladder, reverse=True):
                drafter.capture_round_graphs(graph_bs, stream=stream, pool=pool)
        torch.cuda.current_stream().wait_stream(stream)
        self.ladder = tuple(sorted(ladder))

    def draft(
        self, bs: int, rng: random.Random, slots: list[int] | None = None
    ) -> list[int]:
        """Fill a decode round's inputs (``slots``, else random ones, and
        random contexts, verified tokens and accept lengths) and draft its
        first step; returns the slots."""
        if slots is None:
            slots = rng.sample(range(POOL), bs)
        device = self.drafter.device
        slot_rows = torch.tensor(slots, dtype=torch.int64, device=device)
        self.buffers.req_pool_indices_buf[:bs] = slot_rows
        self.buffers.state_write_req_pool_indices_buf[:bs] = slot_rows
        self.buffers.req_pool_indices_host = tuple(slots)
        self.states.valid_cache_lengths[slot_rows] = torch.tensor(
            [rng.randint(64, 1500) for _ in slots], dtype=torch.int32, device=device
        )
        nodes = self.nodes
        tokens = [rng.randrange(VOCAB) for _ in range(bs * nodes)]
        generator = torch.Generator().manual_seed(rng.randrange(2**31))
        self.drafter.draft(
            EagleDraftInput(
                input_num_tokens=bs * nodes,
                num_extends=0,
                forward_mode=ForwardMode.DECODE,
                base_model_output=torch.tensor(
                    tokens, dtype=torch.int32, device=device
                ),
                accept_lengths=torch.tensor(
                    [rng.randint(1, nodes) for _ in slots],
                    dtype=torch.int32,
                    device=device,
                ),
                base_out_hidden_states=torch.randn(
                    (bs * nodes, HIDDEN), generator=generator
                ).to(device, torch.bfloat16),
                all_decode_or_idle=True,
            )
        )
        return slots

    def decode_ctx(self, bs: int) -> ForwardContext:
        """A decode forward of ``bs`` requests verifying ``nodes`` each."""
        return ForwardContext(
            attn_backend=self.drafter.attn_backend,
            token_to_kv_pool=None,
            bs=bs,
            num_extends=0,
            input_num_tokens=bs * self.nodes,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, bs, self.nodes),
            capture_hidden_mode=CaptureHiddenMode.LAST,
            all_decode_or_idle=True,
        )

    def finish_round(self, bs: int, params: list[SamplingParams] | None = None) -> None:
        """Finish a decode round of ``bs`` requests sampling with ``params``
        (None: all greedy)."""
        drafter = self.drafter
        if params is None:
            params = [SamplingParams(temperature=0.0)] * bs
        drafter.prepare_round_sampling(params)
        drafter.finish_round(self.decode_ctx(bs), self.graph_bs(bs))

    def graph_bs(self, bs: int) -> int | None:
        """The padded batch whose round graphs a round of ``bs`` replays."""
        return next((graph_bs for graph_bs in self.ladder if graph_bs >= bs), None)

    def verify_rows(self, bs: int) -> int:
        """The rows the next forward of ``bs`` requests verifies: its decode
        graph's (``prepare_decode_graph_token_layout``) when round graphs
        replay, else an eager decode's (``prepare_target_forward``)."""
        drafter, ctx = self.drafter, self.decode_ctx(bs)
        if self.ladder:
            return drafter.prepare_decode_graph_token_layout(
                ctx, actual_bs=bs, padded_bs=bs
            )
        drafter.prepare_target_forward(ctx)
        return drafter._graph_query_tokens

    def verify_tree(self, slots: list[int]) -> torch.Tensor:
        """The next round's verify trees of ``slots`` (tokens, then parents),
        read on the current stream."""
        index = torch.tensor(slots, device=self.drafter.device)
        return torch.cat(
            [
                self.states.future_input_map[index],
                self.states.future_parent_map[index],
            ],
            dim=1,
        )


def _rounds(
    root: str,
    *,
    late: bool | None,
    forward_cycles: int,
    shape: _Shape,
    root_verify: bool = True,
    served: bool = False,
) -> _Rounds:
    """A drafter of ``shape`` as the executor builds and binds it, on cost
    data at ``root``; ``late`` times its policy's launches (None: as served).
    ``root_verify``: whether the target's attention verifies a root alone
    (``TreeSpec.root_verify_supported``). ``served``: its harness config is
    the one a server builds (``from_server_args``, exec mode 0: sampled
    trees), its sampling pools ``_Rounds.states``'s slots' (all greedy until
    a test writes them); else greedy trees on ``shape``'s graph floors."""
    nodes = shape.nodes
    states = RuntimeStates(
        req_pool_size=POOL,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        output_length=nodes,
        device="cuda",
    )
    states.init_draft_trees(nodes)
    buffers = InputBuffers(
        max_bs=MAX_BS,
        max_num_tokens=MAX_BS * nodes,
        state_write_padding_pool_index=POOL,
    )
    if served:
        harness = _served_harness(root, shape)
    else:
        harness = EagleHarnessConfig(
            exec_mode=0,
            data_path=root,
            compute_intensity=shape.intensity,
            is_moe_target=False,
            sampled_trees=False,
            seed=0,
            eos_token_id=None,
            chain_width_table=shape.table,
            max_requests=MAX_BS,
            decode_graph_floors=shape.graph_floors,
            target=(),
            dp_sampling=False,
        )
    drafter = EagleHarness(
        spec_num_tokens=nodes,
        spec_num_steps=shape.steps,
        draft_model_runner=_DraftRunner(forward_cycles),
        runtime_states=states,
        input_buffers=buffers,
        attn_backend=_NoCacheBackend(),
        token_to_kv_pool=None,
        vocab_size=VOCAB,
        harness=harness,
    )
    tree_spec = TreeSpec(
        TreeSpecConfig(topk=shape.k, num_steps=shape.steps, num_nodes=nodes),
        max_bs=MAX_BS,
        device=drafter.device,
    )
    tree_spec.root_verify_supported = root_verify
    drafter.bind_tree(tree_spec)
    if harness.sampled_trees:
        # The served config's backend (sampling_backend="triton").
        drafter.bind_sampling_backend(
            TritonSamplingBackend(
                SamplingBackendConfig(
                    synthetic_acceptance_length=None,
                    sampling_stream="batch",
                    logprob_order="torch",
                    max_bs=MAX_BS,
                    max_draft_tokens_per_req=nodes,
                    max_req_pool_size=POOL,
                    vocab_size=VOCAB,
                    device=drafter.device,
                    enable_packed_verify=False,
                )
            )
        )
    if late is not None:
        drafter.policy = _TimedPolicy(
            load_cost_data(os.path.join(root, "cost")),
            verify_num=nodes,
            node_top_k=shape.k,
            tree_depth=shape.steps,
            compute_intensity=harness.compute_intensity,
            is_moe_target=False,
            exec_mode=0,
            benchmark_config=os.path.join(root, "config", "benchmark_config.json"),
            file_group=None,
            chain_width_table=harness.chain_width_table,
            device=drafter.device,
            w_table=drafter._verify_caps.w_table,
            late=late,
        )
    return _Rounds(drafter, buffers, states, nodes)


def _served_harness(root: str, shape: _Shape) -> EagleHarnessConfig:
    """The harness config a server of ``shape``'s trees on cost data at
    ``root`` builds, exec mode 0."""
    server_args = ServerArgs(
        model="test/model",
        speculative_algorithm="EAGLE4",
        speculative_eagle_topk=shape.k,
        speculative_num_steps=shape.steps,
        speculative_num_draft_tokens=shape.nodes,
        speculative_exec_mode=0,
        speculative_compute_intensity=shape.intensity,
        speculative_data_path=root,
        max_num_seqs=MAX_BS,
        sampling_backend="triton",
    )
    model_config = _TargetModelConfig(
        hf_eos_token_id=None, hf_text_config=PretrainedConfig()
    )
    return EagleHarnessConfig.from_server_args(server_args, model_config)


def _decode_batch(bs: int, width: int):
    """The scheduler's decode batch of ``bs`` requests, ``width`` tokens
    each, once their prefill landed."""
    scheduler = ts.Scheduler(
        make_config(
            prefix_cache_evict_policy="lru",
            prefix_cache_gds_prefill_cost=None,
            prefix_cache_gds_disk_block_costs=(),
            evict_host_tail_checkpoints_first=False,
            num_device_pages=65,
            max_scheduled_tokens=bs * width,
            max_batch_size=bs,
            max_resident_requests=bs,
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
            decode_input_tokens=width,
            cache_groups=[
                ts.CacheGroupConfig(
                    group_id="history",
                    block_granularity=4,
                    total_pages=65,
                    attn_kind=ts.AttnKind.Full,
                )
            ],
            num_disk_pages=0,
            disk_config=None,
        )
    )
    for i in range(bs):
        spec = ts.RequestSpec()
        spec.request_id = f"r{i}"
        spec.tokens = [1, 2, 3]
        spec.max_new_tokens = 8
        scheduler.submit_requests([spec])
    (prefill,) = [
        op for op in scheduler.next_execution_plan().forward if op.request_ids
    ]
    results = []
    for request_id in prefill.request_ids:
        result = ts.ForwardEvent.ExtendResult()
        result.request_id = request_id
        result.tokens = [5]
        results.append(result)
    advance_scheduler(scheduler, results)
    (decode,) = [op for op in scheduler.next_execution_plan().forward if op.request_ids]
    assert decode.num_extends() == 0 and max(decode.request_pool_indices) < POOL
    return decode


def _depths(parents: torch.Tensor) -> list[int]:
    """Each node's depth in a verify tree (its parents' row)."""
    depths = []
    for parent in parents.tolist():
        depths.append(0 if parent < 0 else depths[parent] + 1)
    return depths


@pytest.mark.parametrize("timing", ["late_decisions", "slow_drafts", "graphs"])
@torch.inference_mode()
def test_rounds_write_the_same_trees_however_their_streams_interleave(
    tmp_path, timing: str
) -> None:
    """The decisions run on their own stream beside the depths they size.
    Rounds whose decisions (and ranking) land late, whose draft forwards run
    long, or which replay their captured graphs (late decisions too, captured
    before the first round and again between rounds) write the verify trees
    of eager rounds run in program order, each read on the round's stream as
    soon as ``complete_round`` returns: a depth reads its slots only after the
    decision writing them, a decision reads the previous depth's work deltas
    only after that depth wrote them, the next forward waits for the tree, and
    a capture's warm-up changes no later round."""
    _write_cost_data(str(tmp_path))
    root = str(tmp_path)
    timed = _rounds(
        root,
        late=True if timing != "slow_drafts" else None,
        forward_cycles=_LAG_CYCLES if timing == "slow_drafts" else 0,
        shape=_TREE,
    )
    ordered = _rounds(root, late=False, forward_cycles=0, shape=_TREE)
    # Batch sizes across the cost tiers, so depth 1's width changes between rounds.
    batch_sizes = [1, 4, 2, 8, 1, 5, 3, 8, 2, 6, 1, 7]
    captures = {0, 6} if timing == "graphs" else set()
    trees = []
    for rounds in (timed, ordered):
        rng = random.Random(0)
        trees.append([])
        for i, bs in enumerate(batch_sizes):
            if rounds is timed and i in captures:
                rounds.capture((MAX_BS,))
            slots = rounds.draft(bs, rng)
            rounds.finish_round(bs)
            rounds.drafter.complete_round()
            trees[-1].append(rounds.verify_tree(slots))
    depths = set()
    for timed_tree, ordered_tree in zip(*trees):
        assert torch.equal(timed_tree, ordered_tree)
        depths.update(max(_depths(row[NODES:])) for row in ordered_tree)
    # The rounds stop at different depths, some at the last one.
    assert len(depths) > 2 and STEPS - 1 in depths


@pytest.mark.parametrize("graphs", [False, True])
@torch.inference_mode()
def test_a_round_drafts_beside_the_next_forwards_staging(tmp_path, graphs) -> None:
    """A round, on the round stream, does not wait for what the next forward
    queued on the forward's stream after ``finish_round`` (its input fill),
    and that forward's load reads the round's verify trees; eagerly or
    device-chained."""
    _write_cost_data(str(tmp_path))
    rounds = _rounds(str(tmp_path), late=None, forward_cycles=0, shape=_TREE)
    if graphs:
        rounds.capture((MAX_BS,))
    buffers, states = rounds.buffers, rounds.states
    rng = random.Random(1)
    # The next forward, its requests reordered: it refills the buffers the round drafted from.
    op = _decode_batch(4, NODES)
    order = list(op.request_pool_indices)
    # A first round loads the kernels (a lazy module load synchronizes).
    for staging in (False, True):
        states.future_input_map.fill_(-1)
        slots = rounds.draft(4, rng, order[::-1])
        rounds.finish_round(4)
        total = len(order) * NODES
        decode_input_ids = buffers.fill_input_buffers(op, states, total)
        if staging:
            torch.cuda._sleep(_STAGING_CYCLES)
        rounds.drafter.complete_round()
    round_stream = rounds.drafter._round_stream
    tree = torch.empty((len(slots), 2 * NODES), dtype=torch.int32, pin_memory=True)
    with torch.cuda.stream(round_stream):
        tree.copy_(rounds.verify_tree(slots), non_blocking=True)
    round_stream.synchronize()
    assert not torch.cuda.current_stream().query()
    torch.cuda.synchronize()
    # Every verify slot holds a token (unused ones repeat the root).
    assert (tree[:, :NODES] >= 0).all()
    assert torch.equal(tree, rounds.verify_tree(slots).cpu())
    # Each tree starts at its own request's root, not a refilled row's.
    roots = rounds.drafter._pool["tokens"][:4, 0]
    assert torch.equal(tree[:, 0], roots.to(torch.int32).cpu())
    buffers.load_round_inputs(op, states, total, decode_input_ids, ngram_inputs=None)
    assert torch.equal(
        buffers.input_ids_buf[:total].cpu(), tree.flip(0)[:, :NODES].flatten()
    )
    assert torch.equal(
        buffers.seq_lens_buf[:4], states.valid_cache_lengths[order] + NODES
    )


@needs_device_chain
@torch.inference_mode()
def test_a_device_chained_round_completes_without_the_host(tmp_path) -> None:
    """A round on captured graphs writes its verify tree on the GPU though
    every decision lands late: the round stream holds the tree of an eager
    round run in program order before ``complete_round`` is called."""
    _write_cost_data(str(tmp_path))
    root = str(tmp_path)
    chained = _rounds(root, late=True, forward_cycles=0, shape=_TREE)
    ordered = _rounds(root, late=False, forward_cycles=0, shape=_TREE)
    chained.capture((4, MAX_BS))
    depths = set()
    for i, bs in enumerate([1, 4, 8, 2, 6, 3]):
        trees = []
        for rounds in (chained, ordered):
            states = rounds.states
            states.future_input_map.fill_(-1)
            states.future_parent_map.fill_(-2)
            slots = rounds.draft(bs, random.Random(i))
            rounds.finish_round(bs)
            if rounds is chained:
                rounds.drafter._round_stream.synchronize()
                trees.append(rounds.verify_tree(slots))
            rounds.drafter.complete_round()
            if rounds is ordered:
                trees.append(rounds.verify_tree(slots))
        assert torch.equal(*trees)
        depths.update(max(_depths(row[NODES:])) for row in trees[1])
    assert len(depths) > 2


@needs_device_chain
@torch.inference_mode()
def test_a_round_launched_behind_the_decode_graph_drafts_beside_the_forward(
    tmp_path,
) -> None:
    """``replay_decode_graph`` replays the decode graph on the round stream
    and launches its device-chained round behind it: the forward's stream
    reads what the decode graph wrote while the round still drafts, and the
    round writes the verify trees of an eager round run in program order."""
    _write_cost_data(str(tmp_path))
    root = str(tmp_path)
    # Slow depth graphs: the round outlasts the decode graph by far.
    launched = _rounds(root, late=None, forward_cycles=_LAG_CYCLES, shape=_TREE)
    ordered = _rounds(root, late=False, forward_cycles=0, shape=_TREE)
    launched.capture((4, MAX_BS))
    drafter = launched.drafter
    tail = torch.zeros((1,), dtype=torch.int64, device=drafter.device)
    decode = torch.cuda.CUDAGraph()
    with torch.cuda.graph(decode):
        torch.cuda._sleep(_LAG_CYCLES)
        tail.add_(1)
    for i, bs in enumerate([1, 4, 8, 3]):
        trees = []
        for rounds in (launched, ordered):
            slots = rounds.draft(bs, random.Random(i))
            if rounds is launched:
                drafter.prepare_round_sampling([SamplingParams(temperature=0.0)] * bs)
                drafter.replay_decode_graph(decode, bs=bs, graph_bs=rounds.graph_bs(bs))
                seen = tail.clone()
                done = torch.cuda.Event()
                done.record()
                done.synchronize()
                # The forward's stream ran past the decode graph alone.
                assert seen.item() == i + 1
                assert not drafter._round_stream.query()
            rounds.finish_round(bs)
            rounds.drafter.complete_round()
            trees.append(rounds.verify_tree(slots))
        assert torch.equal(*trees)


# Width buckets are for platforms without device-side graph launch (ROCm).
needs_host_chain = pytest.mark.skipif(
    eagle_harness_device_chain_available(),
    reason="device-chained platforms verify the full window",
)


@needs_host_chain
@pytest.mark.parametrize("graphs", [False, True])
@torch.inference_mode()
@pytest.mark.parametrize(
    "verify_slope, widths_taken", [(0.02, {16, NODES}), (0.06, {8, 16})]
)
def test_one_request_verifies_at_the_narrowest_width_holding_its_tree(
    tmp_path, caplog, graphs, verify_slope, widths_taken
) -> None:
    """One request's next forward verifies at the narrowest of 8, 16 and the
    full window holding the round's ``verify_num`` nodes, which its finalize
    (late here) mirrors to the host; the window rows past that width hold no
    node. A batch verifies every request at that width. With round stats on,
    the drafter logs the verify widths per ``verify_num``."""
    # Trees of 6, 12 or 32 nodes; the steeper the bs=1 verify cost, the
    # smaller the trees.
    _write_cost_data(
        str(tmp_path),
        verify_slope=verify_slope,
        tree_verify_widths=(0, 5, 11, 31),
    )
    num_rounds = 12
    with envs.TOKENSPEED_EAGLE_HARNESS_ROUND_STATS.override(num_rounds + 1):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    if graphs:
        rounds.capture((MAX_BS,))
    drafter = rounds.drafter
    assert drafter.decode_graph_query_capacities(1) == (8, 16, NODES)
    assert drafter.decode_graph_query_capacities(2) == (8, 16, 32, 2 * NODES)
    rng = random.Random(3)
    widths = {}
    for _ in range(num_rounds):
        slots = rounds.draft(1, rng)
        rounds.finish_round(1)
        drafter.complete_round()
        width = drafter.prepare_decode_graph_token_layout(
            rounds.decode_ctx(1), actual_bs=1, padded_bs=1
        )
        verify_num = int(drafter.policy.verify_num.item())
        assert width == next(w for w in (8, 16, NODES) if w >= verify_num)
        parents = rounds.verify_tree(slots)[0, NODES:]
        assert (parents[width:] == -1).all()
        widths[(verify_num, width)] = widths.get((verify_num, width), 0) + 1
    assert {width for _, width in widths} == widths_taken
    with caplog.at_level(logging.INFO):
        rounds.draft(1, rng)
        rounds.finish_round(1)
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("EAGLE-Harness rounds")
    ]
    assert line.endswith(
        "; verify " + " ".join(f"{n}@w{w} {c}" for (n, w), c in sorted(widths.items()))
    )
    drafter.complete_round()
    # The round's one request replays the two-request graph.
    rows = drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(2), actual_bs=1, padded_bs=2
    )
    verify_num = int(drafter.policy.verify_num.item())
    assert rows == 2 * next(w for w in (4, 8, 16, NODES) if w >= verify_num)
    # With expert load recording, the live request counts its own rows only.
    mask = torch.zeros((rows,), dtype=torch.bool, device="cuda")
    drafter.mark_packed_verify_rows(mask, bs=1)
    assert mask[: rows // 2].all() and not mask[rows // 2 :].any()


@needs_host_chain
@pytest.mark.parametrize("graphs", [False, True])
@torch.inference_mode()
def test_w0_rounds_verify_the_root_alone_and_drafting_resumes(tmp_path, graphs) -> None:
    """With a verify width table W=0 from two requests (``{"2": [0]}``) a
    round of two or more requests is a W=0 round: it launches no depth and
    leaves the policy alone (its rounds and decisions count the drafting
    rounds alone), and each request's next verify tree is its root alone,
    verified one row per request. That one-row verify drafts
    K/V only, so the round after it is W=0 too, whatever its batch (one
    request verifies its root at the narrowest width: below the W=0 row
    nothing verifies one row). The one-request rounds after them draft the
    trees of a drafter that never ran the W=0 rounds: the drafting state
    resumes as if they had not happened. Eager rounds (no round graphs: an
    eager decode verifies at a graph's width) take the same W=0 rounds."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    root = str(tmp_path)
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"2": [0]}}'
    ):
        rounds = _rounds(root, late=True, forward_cycles=0, shape=_TREE)
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(""):
        reference = _rounds(root, late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    assert drafter._w0_from == 2 and reference.drafter._w0_from == 0
    assert drafter.decode_graph_query_capacities(1) == (8, 16, NODES)
    assert drafter.decode_graph_query_capacities(2) == (2, 8, 16, 32, 2 * NODES)
    if graphs:
        rounds.capture((MAX_BS,))
        reference.capture((MAX_BS,))
    runner = drafter.draft_model_runner
    batches = [1, 3, 1, 1, 2, 8, 1, 1, 5, 1, 1]
    for i, bs in enumerate(batches):
        # From two requests, or after a K/V-only verify (one row, from two).
        skip = bs >= 2 or (i > 0 and batches[i - 1] >= 2)
        forwards, kv_only = runner.forwards, runner.kv_only_forwards
        slots = random.Random(100 + i).sample(range(POOL), bs)
        rounds.draft(bs, random.Random(i), slots)
        rounds.finish_round(bs)
        drafter.complete_round()
        assert drafter._skip_inputs == skip
        rows = rounds.verify_rows(bs)
        tree = rounds.verify_tree(slots)
        if skip:
            width = 1 if bs >= 2 else 8
            assert rows == bs * width and drafter._verify_query_width == width
            assert drafter._kv_only_round == (bs >= 2)
            # The root (draft's next input), its slots repeated, no parents.
            roots = drafter._pool["tokens"][:bs, 0].to(torch.int32)
            assert torch.equal(tree[:, :NODES], roots[:, None].expand(-1, NODES))
            assert (tree[:, NODES:] == -1).all()
            if not graphs:
                # The first step alone (draft's), no depth.
                assert runner.forwards == forwards + 1
            continue
        # Its draft step drafted (the verify before it was not one row).
        assert runner.kv_only_forwards == kv_only
        # A drafting round: as a drafter without W=0 drafts it.
        reference.draft(bs, random.Random(i), slots)
        reference.finish_round(bs)
        reference.drafter.complete_round()
        assert torch.equal(tree, reference.verify_tree(slots))
        assert rows == next(
            w for w in (8, 16, NODES) if w >= int(drafter.policy.verify_num.item())
        )
        assert max(_depths(tree[0, NODES:])) > 0
    # The policy counted the drafting rounds alone.
    assert drafter.policy._rounds == reference.drafter.policy._rounds
    assert torch.equal(drafter.policy._hist, reference.drafter.policy._hist)


@needs_host_chain
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("w0_from", [1, 3, MAX_BS])
@torch.inference_mode()
def test_w0_rounds_start_at_the_tables_first_w0_row(tmp_path, w0_from, graphs) -> None:
    """W=0 rounds start at the verify width table's first W=0 row, whatever
    batch size it names (the drafter adds no floor of its own), on round
    graphs and eager rounds alike: from it a batch verifies one row per
    request (a one-row decode graph's width), below it no batch does; a
    round below it drafts, a round at it is W=0 and verifies each request's
    root alone, and so is the round after that one-row verify."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    table = f'{{"step": 1024, "caps": {{"{w0_from}": [0]}}}}'
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(table):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    assert drafter._w0_from == parse_w_table(table).w0_from == w0_from
    for bs in range(1, MAX_BS + 1):
        assert (bs in drafter.decode_graph_query_capacities(bs)) == (bs >= w0_from)
    if graphs:
        rounds.capture((MAX_BS,))
    batches = [bs for bs in (w0_from - 1, w0_from, MAX_BS) if bs > 0]
    for i, bs in enumerate(batches):
        w0 = bs >= w0_from
        slots = random.Random(200 + i).sample(range(POOL), bs)
        rounds.draft(bs, random.Random(i), slots)
        rounds.finish_round(bs)
        drafter.complete_round()
        assert drafter._skip_inputs == w0
        rows = rounds.verify_rows(bs)
        assert drafter._kv_only_round == w0
        tree = rounds.verify_tree(slots)
        if w0:
            assert rows == bs
            roots = drafter._pool["tokens"][:bs, 0].to(torch.int32)
            assert torch.equal(tree[:, :NODES], roots[:, None].expand(-1, NODES))
            assert (tree[:, NODES:] == -1).all()
        else:
            assert rows > bs and max(_depths(tree[0, NODES:])) > 0


@needs_host_chain
@torch.inference_mode()
def test_one_row_verifies_only_where_a_served_batch_reads_a_w0_row(
    tmp_path,
) -> None:
    """A padded batch verifies one row per request only when a live batch it
    serves (floor + 1 to it) reads a W=0 row: past the table's last W=0 row,
    its graphs capture no one-row verify."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    table = '{"step": 1024, "caps": {"2": [0], "4": [8]}}'
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(table):
        rounds = _rounds(
            str(tmp_path),
            late=True,
            forward_cycles=0,
            shape=replace(_TREE, graph_floors=((2, 0), (4, 2), (8, 4))),
        )
    drafter = rounds.drafter
    assert drafter._w0_from == 2
    # Graph 4 serves 3 requests (the W=0 row 2); graph 8 serves 5 to 8 (row 4).
    for bs, one_row in ((2, True), (4, True), (8, False)):
        assert (bs in drafter.decode_graph_query_capacities(bs)) == one_row


@needs_host_chain
@torch.inference_mode()
def test_a_w0_prefill_round_keeps_the_decode_batchs_drafted_trees(
    tmp_path, caplog
) -> None:
    """A prefill-only round whose requests join the decode batch at the
    table's W=0 row is W=0 (it publishes no ``verify_num``), while the decode
    batch below that row drafted its trees the round before: the next verify
    holds their width (no waiting tree has a node past it), not the W=0
    roots' one row. A drafting prefill round holds them the same way. The
    prefill forward runs eagerly, and the joined batch's verify replays a
    graph or decodes eagerly alike."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"4": [0]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    assert drafter._w0_from == 4
    # W=0 rows past the largest batch the server runs: no W=0 rounds, and
    # no one-row verify graphs.
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        f'{{"step": 1024, "caps": {{"{MAX_BS + 1}": [0]}}}}'
    ):
        above = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    assert above.drafter._w0_from == 0
    assert 1 not in above.drafter.decode_graph_query_capacities(1)
    # Nor on a target whose attention does not verify a root alone.
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"4": [0]}}'
    ):
        unsupported = _rounds(
            str(tmp_path), late=True, forward_cycles=0, shape=_TREE, root_verify=False
        )
    assert unsupported.drafter._w0_from == 0
    assert 1 not in unsupported.drafter.decode_graph_query_capacities(1)
    # Batches no decode graph serves (here from 3) take W=0 rounds eagerly.
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"4": [0]}}'
    ):
        ungraphed = _rounds(
            str(tmp_path),
            late=True,
            forward_cycles=0,
            shape=replace(_TREE, graph_floors=((2, 0),)),
        )
    assert ungraphed.drafter._w0_from == 4
    # One row per request from the W=0 row alone.
    assert 3 not in ungraphed.drafter.decode_graph_query_capacities(3)
    assert 4 in ungraphed.drafter.decode_graph_query_capacities(4)
    # A table timing that W=0 row on a decode graph warns that this server
    # runs it eagerly; one timing it eagerly does not.
    for capture_size, warns in ((4, True), (2, False)):
        caplog.clear()
        table = (
            f'{{"step": 1024, "caps": {{"4": [0]}}, "capture_size": {capture_size}}}'
        )
        with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(table), caplog.at_level(
            logging.WARNING
        ):
            _rounds(
                str(tmp_path),
                late=True,
                forward_cycles=0,
                shape=replace(_TREE, graph_floors=((2, 0),)),
            )
        assert ("timed on one-row decode graphs" in caplog.text) == warns
    rng = random.Random(11)
    for graphs in (True, False):
        if graphs:
            rounds.capture((MAX_BS,))
        else:
            with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
                '{"step": 1024, "caps": {"4": [0]}}'
            ):
                rounds = _rounds(
                    str(tmp_path), late=True, forward_cycles=0, shape=_TREE
                )
            drafter = rounds.drafter
        for prefill_bs, w0 in ((1, False), (2, True), (1, False)):
            slots = rng.sample(range(POOL), 2 + prefill_bs)
            decode, prefill = slots[:2], slots[2:]
            rounds.draft(2, rng, decode)
            rounds.finish_round(2)
            assert drafter._carried_verify_num == 0
            drafter.complete_round()
            decode_num = drafter._wait_verify_num()
            rounds.draft(prefill_bs, rng, prefill)
            drafter.prepare_round_sampling(
                [SamplingParams(temperature=0.0)] * prefill_bs
            )
            # A prefill-only forward runs eagerly (no graph), as served.
            drafter.finish_round(
                replace(rounds.decode_ctx(prefill_bs), num_extends=prefill_bs), None
            )
            drafter.complete_round()
            assert drafter._skip_inputs == w0
            prefill_num = 1 if w0 else drafter._wait_verify_num()
            bs = 2 + prefill_bs
            rounds.buffers.req_pool_indices_host = tuple(slots)
            rows = rounds.verify_rows(bs)
            width = rows // bs
            assert width == next(
                w // bs
                for w in drafter.decode_graph_query_capacities(bs)
                if w >= bs * max(decode_num, prefill_num)
            )
            parents = rounds.verify_tree(slots)[:, NODES:]
            assert (parents[:, width:] == -1).all()
            if w0:
                # The decode batch's trees are wider than the W=0 roots.
                assert decode_num > 1 and width > 1
                assert (parents[2:] == -1).all()


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize("graphs", [True, False])
def test_a_w0_row_only_smaller_batches_read_still_carries_the_drafted_trees(
    tmp_path, graphs: bool
) -> None:
    """A 4-node window narrows no drafting round's verify, and the largest
    batch's graph (5 to 8 requests) serves no W=0 row, but batches of 3 and
    4 requests verify a W=0 round's one row: a W=0 prefill-only round
    joining a 2-request decode batch at 3 requests still verifies the
    decode round's trees at their width, not the W=0 roots' one row."""
    nodes = 4
    _write_cost_data(str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 1, 3))
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"3": [0], "5": [4]}}'
    ):
        rounds = _rounds(
            str(tmp_path),
            late=True,
            forward_cycles=0,
            shape=replace(_TREE, nodes=nodes, graph_floors=((2, 0), (4, 2), (8, 4))),
        )
    drafter = rounds.drafter
    assert drafter._w0_from == 3
    assert drafter.decode_graph_query_capacities(MAX_BS) == (MAX_BS * nodes,)
    assert drafter.decode_graph_query_capacities(3) == (3, 3 * nodes)
    if graphs:
        rounds.capture((MAX_BS,))
    rng = random.Random(13)
    slots = rng.sample(range(POOL), 3)
    decode, prefill = slots[:2], slots[2:]
    rounds.draft(2, rng, decode)
    rounds.finish_round(2)
    drafter.complete_round()
    decode_num = drafter._wait_verify_num()
    assert decode_num > 1
    rounds.draft(1, rng, prefill)
    drafter.prepare_round_sampling([SamplingParams(temperature=0.0)])
    drafter.finish_round(replace(rounds.decode_ctx(1), num_extends=1), None)
    drafter.complete_round()
    # The joined batch reads the W=0 row: the prefill round publishes roots.
    assert drafter._skip_inputs
    assert drafter._carried_verify_num == decode_num
    rounds.buffers.req_pool_indices_host = tuple(slots)
    assert rounds.verify_rows(3) == 3 * nodes
    parents = rounds.verify_tree(slots)[:, nodes:]
    # The decode requests' trees have children; the W=0 root has none.
    assert (parents[:2, 1:] >= 0).any()
    assert (parents[2:] == -1).all()


@needs_host_chain
@torch.inference_mode()
def test_a_one_row_verify_from_the_w0_batch_drafts_kv_only(tmp_path) -> None:
    """A one-row verify (a graph's or an eager decode's) of a batch from the
    table's W=0 row runs the draft step's K/V write alone (no head output)
    and keeps the root as the next tree's; a wider verify (drafting resumes)
    runs the whole draft step."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"1": [16], "2": [0]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    assert drafter._w0_from == 2
    runner = drafter.draft_model_runner
    for bs, kv_only in ((2, True), (1, False), (2, False)):
        drafter.set_decode_graph_query_extent(bs * (1 if kv_only else 8))
        forwards, kv_only_forwards = runner.forwards, runner.kv_only_forwards
        rounds.draft(bs, random.Random(bs))
        assert runner.forwards == forwards + 1
        assert runner.kv_only_forwards == kv_only_forwards + kv_only
        rounds.finish_round(bs)
        drafter.complete_round()
        drafter.prepare_decode_graph_token_layout(
            rounds.decode_ctx(bs), actual_bs=bs, padded_bs=bs
        )
    assert not drafter._drafts_kv_only(1, 1) and drafter._drafts_kv_only(1, 2)
    assert not drafter._drafts_kv_only(8, 2)


@needs_host_chain
@pytest.mark.parametrize("graphs", [False, True])
@torch.inference_mode()
def test_w0_rounds_follow_the_batchs_context(tmp_path, graphs) -> None:
    """With a table W=0 from two requests below 1024 tokens of context alone
    (``{"1": [16], "2": [0, 8]}``) a round of two requests is W=0 when their
    mean prompt is short and drafts when it is long. A batch whose context
    grows past the W=0 entry leaves W=0 at once: its verify of the W=0
    roots takes the next width up (the one-row verify drafts K/V only), whose
    draft step drafts the next round; short again, the batch is W=0 again.
    Graph replays and eager decodes alike."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"1": [16], "2": [0, 8]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter, buffers = rounds.drafter, rounds.buffers
    assert drafter._w0_from == 2
    if graphs:
        rounds.capture((MAX_BS,))
    assert drafter._skip_round(2, 1023) and not drafter._skip_round(2, 1024)
    assert not drafter._skip_round(1, 0)
    runner = drafter.draft_model_runner
    rng = random.Random(5)
    slots = rng.sample(range(POOL), 2)
    skip = False
    for i, ctx_len in enumerate((500, 500, 3000, 3000, 500, 500)):
        # The forward's batch is staged before its verify graph is picked.
        buffers.mean_context_len = ctx_len
        rows = 2 * NODES
        if i > 0:
            rows = rounds.verify_rows(2)
            if skip and ctx_len < 1024:
                # Still short: the W=0 roots, one row each.
                assert rows == 2 and drafter._kv_only_round
            elif skip:
                # Out of W=0: the roots verify on the next width up.
                assert rows == drafter.decode_graph_query_capacities(2)[1]
                assert not drafter._kv_only_round
                assert (rounds.verify_tree(slots)[:, NODES:] == -1).all()
            else:
                assert rows > 2 and not drafter._kv_only_round
        if graphs:
            # The verify graph's width; an eager decode's holds from its layout.
            drafter.set_decode_graph_query_extent(rows)
        kv_only = runner.kv_only_forwards
        rounds.draft(2, rng, slots)
        # Only the one-row verify drafts K/V alone.
        assert runner.kv_only_forwards == kv_only + (rows == 2)
        rounds.finish_round(2)
        skip = ctx_len < 1024
        assert drafter._skip_inputs == skip
        drafter.complete_round()
    drafter.set_decode_graph_query_extent(None)


@needs_host_chain
@pytest.mark.parametrize("graphs", [False, True])
@torch.inference_mode()
def test_served_sampled_trees_take_w0_rounds(tmp_path, graphs) -> None:
    """A server's exec mode 0 config (``from_server_args``) samples its
    trees and takes the table's W=0 rounds as greedy trees do (``{"3": [0]}``:
    W=0 from three requests). A W=0 round of greedy and sampling requests
    writes each one's root alone, with no parent, and publishes no draft q:
    the next verify reads no q (the root has no child) and draws the root's
    token from p', as a plain decode does. Its one-row verify drafts K/V
    only, and the round after it is W=0 too. Below the W=0 row the mixed
    batch drafts and publishes q again, only its sampling request's nodes
    carrying a slot. Graph replays and eager decodes alike."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"3": [0]}}'
    ):
        rounds = _rounds(
            str(tmp_path), late=True, forward_cycles=0, shape=_TREE, served=True
        )
    drafter, q = rounds.drafter, rounds.states.future_draft_q
    assert drafter.harness.sampled_trees
    assert drafter._w0_from == 3
    if graphs:
        rounds.capture((MAX_BS,))
    runner = drafter.draft_model_runner
    rng = random.Random(17)
    slots = rng.sample(range(POOL), 3)
    # The first request greedy, the others sampling.
    params = [SamplingParams(temperature=0.0)] + [SamplingParams(temperature=0.8)] * 2
    for slot, sampling in zip(slots, params):
        drafter._pools.top_k[slot] = sampling.top_k
        drafter._pools.temperature[slot] = sampling.temperature

    def published() -> list[torch.Tensor]:
        return [t.clone() for t in (q.q, q.q_ids, q.slot, q.pos)]

    def run(bs: int, rows: int | None, kv_only: bool) -> torch.Tensor:
        """A round of the first ``bs`` requests behind a ``rows``-row verify
        (None: the first round), whose draft step drafts K/V only when
        ``kv_only``; returns their next verify trees."""
        if graphs:
            # The verify graph's width; an eager decode's holds from its layout.
            drafter.set_decode_graph_query_extent(rows)
        kv_only_forwards = runner.kv_only_forwards
        rounds.draft(bs, rng, slots[:bs])
        assert runner.kv_only_forwards == kv_only_forwards + kv_only
        rounds.finish_round(bs, params[:bs])
        drafter.complete_round()
        return rounds.verify_tree(slots[:bs])

    def layout(bs: int) -> int:
        return rounds.verify_rows(bs)

    def drafted_q(bs: int) -> torch.Tensor:
        """The first ``bs`` requests' published node slots."""
        return q.slot[torch.tensor(slots[:bs], device=q.slot.device)]

    # Below the W=0 row: the mixed batch drafts and publishes its q, the
    # sampling request's nodes alone carrying a slot.
    q.slot.fill_(-7)
    tree = run(2, None, kv_only=False)
    assert not drafter._skip_inputs
    for request in range(2):
        assert max(_depths(tree[request, NODES:])) > 0
    num = drafter._wait_verify_num()
    drafted = drafted_q(2)
    # The greedy request's nodes are deterministic (slot -1).
    assert (drafted != -7).all()
    assert (drafted[0, 1:num] == -1).all() and (drafted[1, 1:num] >= 0).any()
    before = published()
    # W=0 from three requests: the third request's first verify reads the
    # full window, the next the roots one row each, which drafts K/V only.
    rows = layout(3)
    assert rows == 3 * NODES
    for w0_round in range(2):
        if w0_round:
            rows = layout(3)
            assert rows == 3 and drafter._kv_only_round
        tree = run(3, rows, kv_only=rows == 3)
        assert drafter._skip_inputs
        roots = drafter._pool["tokens"][:3, 0].to(torch.int32)
        assert torch.equal(tree[:, :NODES], roots[:, None].expand(-1, NODES))
        assert (tree[:, NODES:] == -1).all()
        for table, old in zip(published(), before):
            assert torch.equal(table, old)
    # Below the W=0 row again: the roots verify at the narrowest width, whose
    # draft step drafts, and publishes q anew.
    rows = layout(2)
    assert rows == drafter.decode_graph_query_capacities(2)[0]
    assert not drafter._kv_only_round
    q.slot.fill_(-7)
    tree = run(2, rows, kv_only=False)
    assert not drafter._skip_inputs
    for request in range(2):
        assert max(_depths(tree[request, NODES:])) > 0
    assert (drafted_q(2) != -7).all()
    drafter.set_decode_graph_query_extent(None)


@needs_host_chain
@torch.inference_mode()
def test_prefill_rounds_join_the_batchs_running_mean_context(tmp_path) -> None:
    """A prefill-only round decides W=0 by the joined batch's mean prompt
    (W=0 from four requests below 1024 tokens of context): consecutive
    prefill-only rounds each join the batch the last one left (its mean,
    joins included), not the last decode round's alone; a mixed round
    leaves its own batch's, and is W=0 by it. Both run eagerly, as served."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"4": [0, 8]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter, buffers = rounds.drafter, rounds.buffers
    assert drafter._w0_from == 4
    rng = random.Random(13)
    slots = rng.sample(range(POOL), 6)

    def prefill(slot: int, ctx_len: int) -> None:
        rounds.draft(1, rng, [slot])
        buffers.mean_context_len = ctx_len
        drafter.prepare_round_sampling([SamplingParams(temperature=0.0)])
        drafter.finish_round(replace(rounds.decode_ctx(1), num_extends=1), None)
        drafter.complete_round()

    rounds.draft(2, rng, slots[:2])
    buffers.mean_context_len = 1500
    rounds.finish_round(2)
    drafter.complete_round()
    assert drafter._decode_ctx == 1500
    # Three requests at (1500 * 2 + 100) // 3: below the W=0 batch.
    prefill(slots[2], 100)
    assert drafter._decode_ctx == 1033 and not drafter._skip_inputs
    # Four at a mean of 799 (1150 against the decode round's alone): W=0.
    prefill(slots[3], 100)
    assert drafter._decode_ctx == 799 and drafter._skip_inputs
    # A mixed round leaves its own batch's mean.
    rounds.draft(3, rng, slots[3:])
    buffers.mean_context_len = 3000
    drafter.prepare_round_sampling([SamplingParams(temperature=0.0)] * 3)
    drafter.finish_round(replace(rounds.decode_ctx(3), num_extends=1), None)
    drafter.complete_round()
    assert drafter._decode_ctx == 3000 and not drafter._skip_inputs
    # Four again at (3000 * 3 + 100) // 4: long, so it drafts.
    prefill(slots[0], 100)
    assert drafter._decode_ctx == 2275 and not drafter._skip_inputs
    # A mixed round of four short requests: W=0.
    rounds.draft(4, rng, slots[2:])
    buffers.mean_context_len = 500
    drafter.prepare_round_sampling([SamplingParams(temperature=0.0)] * 4)
    drafter.finish_round(replace(rounds.decode_ctx(4), num_extends=1), None)
    drafter.complete_round()
    assert drafter._decode_ctx == 500 and drafter._skip_inputs


@needs_host_chain
@torch.inference_mode()
def test_a_request_another_round_ran_after_verifies_the_full_window(tmp_path) -> None:
    """The host mirror holds the last round's ``verify_num`` alone: a request
    whose tree an earlier round drafted (another request's prefill ran the
    last one, as with ``max_num_seqs > 1`` and no mixed batches, then
    finished) verifies its tree at the full window, not the last round's
    width; the last round's request still narrows."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    rng = random.Random(3)
    (older,) = rounds.draft(1, rng, slots=[0])
    rounds.finish_round(1)
    drafter.complete_round()
    (last,) = rounds.draft(1, rng, slots=[1])
    rounds.finish_round(1)
    drafter.complete_round()
    verify_num = int(drafter.policy.verify_num.item())
    narrow = next(w for w in (8, 16, NODES) if w >= verify_num)
    assert narrow < NODES
    rounds.buffers.req_pool_indices_host = (older,)
    width = drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(1), actual_bs=1, padded_bs=1
    )
    assert width == NODES
    rounds.buffers.req_pool_indices_host = (last,)
    width = drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(1), actual_bs=1, padded_bs=1
    )
    assert width == narrow


@needs_host_chain
@torch.inference_mode()
def test_a_restored_request_verifies_the_full_window(tmp_path) -> None:
    """A retraction restore puts a request's older tree back in a slot the
    last round drafted for another request (which then finished): the
    restored tree verifies at the full window, not that round's width."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    rng = random.Random(3)
    for slot in (0, 1):
        rounds.draft(1, rng, slots=[slot])
        rounds.finish_round(1)
        drafter.complete_round()
    verify_num = int(drafter.policy.verify_num.item())
    assert next(w for w in (8, 16, NODES) if w >= verify_num) < NODES
    image = torch.empty(drafter.slot_state_bytes(), dtype=torch.uint8)
    drafter.export_slot_state(1, image, None, admission_id=1)
    drafter.import_slot_state(1, image, None, admission_id=2)
    # The host indices ``stage_input_buffers`` copies from the decode batch.
    rounds.buffers.req_pool_indices_host = (1,)
    width = drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(1), actual_bs=1, padded_bs=1
    )
    assert width == NODES


def _drafted_two_slots(tmp_path) -> _Rounds:
    """Rounds whose last drafted slot 1 after slot 0 (both requests then
    finished), at a ``verify_num`` narrower than the full window."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    rng = random.Random(3)
    for slot in (0, 1):
        rounds.draft(1, rng, slots=[slot])
        rounds.finish_round(1)
        rounds.drafter.complete_round()
    verify_num = int(rounds.drafter.policy.verify_num.item())
    assert next(w for w in (8, 16, NODES) if w >= verify_num) < NODES
    return rounds


def _verify_width(rounds: _Rounds, slot: int) -> int:
    """The verify graph's rows for a decode of the request in ``slot``."""
    # The host indices ``stage_input_buffers`` copies from the decode batch.
    rounds.buffers.req_pool_indices_host = (slot,)
    return rounds.drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(1), actual_bs=1, padded_bs=1
    )


def _eager_verify_width(rounds: _Rounds, slot: int) -> int:
    """The rows an eager decode of the request in ``slot`` forwards
    (``prepare_target_forward``)."""
    rounds.buffers.req_pool_indices_host = (slot,)
    drafter = rounds.drafter
    drafter.prepare_target_forward(rounds.decode_ctx(1))
    return drafter._graph_query_tokens


def _executor(rounds: _Rounds) -> SimpleNamespace:
    """The ``ModelExecutor`` state its slot resets touch, around ``rounds``."""
    executor = SimpleNamespace(
        device=rounds.drafter.device,
        device_module=torch.cuda,
        default_stream=torch.cuda.current_stream(),
        execution_stream=torch.cuda.Stream(),
        runtime_states=rounds.states,
        drafter=rounds.drafter,
        attn_backend=SimpleNamespace(
            invalidate_cache_residency=lambda rows, stream: None,
            reset_request_workspace=lambda rows, stream: None,
        ),
        config=SimpleNamespace(max_req_pool_size=POOL - 1),
        input_buffers=SimpleNamespace(
            all_extends_mid_chunk=False, reset_row_slots=lambda: None
        ),
        tree_spec=None,
        _active_multimodal_context=None,
        _active_positions_override=None,
    )
    executor._write_valid_cache_lengths = functools.partial(
        ModelExecutor._write_valid_cache_lengths, executor
    )
    return executor


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize("candidates", [False, True])
def test_a_landed_remote_prefill_verifies_the_full_window(tmp_path, candidates) -> None:
    """A PD decode node lands a remote prefill
    (``ModelExecutor.reset_remote_prefill_cache_lengths``, then its
    candidates if it sent any) in a slot the last round drafted for another
    request (which then finished): it verifies at the full window, not that
    round's width."""
    rounds = _drafted_two_slots(tmp_path)
    executor = _executor(rounds)
    ModelExecutor.reset_remote_prefill_cache_lengths(
        executor,
        SimpleNamespace(
            num_extends=lambda: 1, request_pool_indices=[1], prefill_lengths=[100]
        ),
    )
    if candidates:
        ModelExecutor.write_remote_spec_candidate_ids(executor, 1, [0] * NODES, None)
    torch.cuda.current_stream().wait_stream(executor.execution_stream)
    assert _verify_width(rounds, 1) == NODES


@needs_host_chain
@torch.inference_mode()
def test_a_request_drafted_before_a_recapture_verifies_the_full_window(
    tmp_path,
) -> None:
    """Recapturing the round graphs (a memory resume, a ``reload_forward``)
    resets the host mirror: a tree the last round drafted before it verifies
    at the full window rather than waiting on a ``verify_num`` the mirror no
    longer holds."""
    rounds = _drafted_two_slots(tmp_path)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rounds.drafter.capture_round_graphs(
        MAX_BS, stream=stream, pool=torch.cuda.graph_pool_handle()
    )
    torch.cuda.current_stream().wait_stream(stream)
    assert _verify_width(rounds, 1) == NODES


@needs_host_chain
@torch.inference_mode()
def test_a_request_drafted_before_a_graph_release_verifies_the_full_window(
    tmp_path,
) -> None:
    """Releasing the round graphs (before a memory release or a recapture)
    forgets the last round's slots, as the recapture that follows resets the
    host mirror."""
    rounds = _drafted_two_slots(tmp_path)
    rounds.drafter.release_round_graphs()
    assert _verify_width(rounds, 1) == NODES


@needs_host_chain
@torch.inference_mode()
def test_slots_forgotten_before_a_recapture_verify_the_full_window(
    tmp_path,
) -> None:
    """``ModelExecutor.forget_served_inputs`` resets every slot before a
    recapture: the last round's slot no longer narrows its verify."""
    rounds = _drafted_two_slots(tmp_path)
    ModelExecutor.forget_served_inputs(_executor(rounds))
    assert _verify_width(rounds, 1) == NODES


@needs_host_chain
@torch.inference_mode()
def test_the_last_round_slot_still_narrows(tmp_path) -> None:
    """A slot reset elsewhere leaves the last round's request narrowing."""
    rounds = _drafted_two_slots(tmp_path)
    rounds.drafter.on_slots_reset([0])
    assert _verify_width(rounds, 1) < NODES


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize("nodes", [NODES, 8])
def test_a_batch_a_prefill_joined_verifies_at_both_rounds_widths(
    tmp_path, nodes
) -> None:
    """A prefill-only round's request joins the decode batch whose trees the
    round before drafted, and its publish overwrites that round's
    ``verify_num``: the joined batch verifies at the wider of the two rounds'
    widths (not the full window, nor the prefill round's alone). An 8-node
    window narrows a batch's verify (width 4) but not one request's, so the
    decode round's ``verify_num`` is carried too."""
    _write_cost_data(
        str(tmp_path),
        verify_slope=0.06,
        tree_verify_widths=(0, 5, 11, 31) if nodes == NODES else (0, 3, 7),
    )
    shape = replace(_TREE, nodes=nodes)
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=shape)
    drafter = rounds.drafter
    rng = random.Random(3)
    verify_nums = []
    for slot, num_extends in ((0, 0), (1, 1)):
        rounds.draft(1, rng, slots=[slot])
        ctx = replace(rounds.decode_ctx(1), num_extends=num_extends)
        drafter.prepare_round_sampling([SamplingParams(temperature=0.0)])
        drafter.finish_round(ctx, rounds.graph_bs(1))
        drafter.complete_round()
        verify_nums.append(int(drafter.policy.verify_num.item()))
    assert drafter._carried_verify_num == verify_nums[0]
    capacities = drafter.decode_graph_query_capacities(2)
    assert len(capacities) > 1
    rounds.buffers.req_pool_indices_host = (0, 1)
    rows = drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(2), actual_bs=2, padded_bs=2
    )
    assert rows == next(c for c in capacities if c >= 2 * max(verify_nums))
    # A decode round drafts every request's tree: the prefill's slot drops.
    rounds.draft(1, rng, slots=[0])
    rounds.finish_round(1)
    drafter.complete_round()
    rounds.buffers.req_pool_indices_host = (0, 1)
    rows = drafter.prepare_decode_graph_token_layout(
        rounds.decode_ctx(2), actual_bs=2, padded_bs=2
    )
    assert rows == capacities[-1]


@needs_host_chain
@torch.inference_mode()
def test_a_prefill_joining_after_a_recapture_waits_for_no_old_round(
    tmp_path,
) -> None:
    """A recapture resets the host mirror: a prefill-only round right after it
    carries no earlier round's ``verify_num`` (there is none to wait for), and
    its request verifies at that round's width."""
    rounds = _drafted_two_slots(tmp_path)
    drafter = rounds.drafter
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    drafter.capture_round_graphs(
        MAX_BS, stream=stream, pool=torch.cuda.graph_pool_handle()
    )
    torch.cuda.current_stream().wait_stream(stream)
    rounds.draft(1, random.Random(4), slots=[2])
    drafter.prepare_round_sampling([SamplingParams(temperature=0.0)])
    drafter.finish_round(replace(rounds.decode_ctx(1), num_extends=1), None)
    drafter.complete_round()
    verify_num = int(drafter.policy.verify_num.item())
    capacities = drafter.decode_graph_query_capacities(1)
    assert _verify_width(rounds, 2) == next(c for c in capacities if c >= verify_num)


@needs_host_chain
@torch.inference_mode()
def test_a_capped_batch_verifies_at_most_its_cap(tmp_path) -> None:
    """With a verify width table capping two requests at 4
    (``TOKENSPEED_EAGLE_HARNESS_W_TABLE``) a batch of two verifies at most
    its cap's nodes per request on the cap's width bucket, while one request
    keeps EAGLE-4's width; the capped trees hold no node past it."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"2": [4]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
        drafter = rounds.drafter
        rng = random.Random(5)
        uncapped = set()
        for bs in (1, 2, 1, 2, 2, 1, 2, 2):
            slots = rounds.draft(bs, rng)
            rounds.finish_round(bs)
            drafter.complete_round()
            rows = drafter.prepare_decode_graph_token_layout(
                rounds.decode_ctx(bs), actual_bs=bs, padded_bs=bs
            )
            verify_num = int(drafter.policy.verify_num.item())
            if bs == 1:
                uncapped.add(verify_num)
                continue
            assert verify_num <= 4
            assert rows == 2 * 4
            parents = rounds.verify_tree(slots)[:bs, NODES:]
            assert (parents[:, 4:] == -1).all()
            # The batch's verify history (its drafting width) stays within the cap.
            assert int(drafter.policy._hist[1].max()) <= 4
        assert max(uncapped) > 4


def _prefill_round(rounds: _Rounds, rng: random.Random, slots: list[int]) -> None:
    """A prefill-only round of the new requests in ``slots``."""
    bs = len(slots)
    rounds.draft(bs, rng, slots=slots)
    rounds.drafter.prepare_round_sampling([SamplingParams(temperature=0.0)] * bs)
    rounds.drafter.finish_round(
        replace(rounds.decode_ctx(bs), num_extends=bs), rounds.graph_bs(bs)
    )
    rounds.drafter.complete_round()


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize("graphs", [False, True])
def test_a_prefill_joining_a_capped_batch_drafts_at_its_cap(tmp_path, graphs) -> None:
    """A prefill-only round's requests join the decode batch, whose next
    verify reads their trees with the batch's: the round takes the joined
    batch's cap (two or more requests capped at 4 here), not its own
    uncapped one (one request), so its trees hold at most the cap's nodes and
    the joined batch verifies on the cap's width bucket, not a wider one.
    The next decode round of one request is uncapped again."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"2": [4]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    if graphs:
        rounds.capture((1, 2, 4, MAX_BS))
    drafter = rounds.drafter
    rng = random.Random(5)
    uncapped = []
    for _ in range(4):
        batch = rounds.draft(2, rng, slots=[0, 1])
        rounds.finish_round(2)
        drafter.complete_round()
        # One request joins two: a batch of three, capped at 4.
        _prefill_round(rounds, rng, [2])
        assert int(drafter.policy.verify_num.item()) <= 4
        parents = rounds.verify_tree([2])[0, NODES:]
        assert (parents[4:] == -1).all()
        rounds.buffers.req_pool_indices_host = (*batch, 2)
        rows = drafter.prepare_decode_graph_token_layout(
            rounds.decode_ctx(3), actual_bs=3, padded_bs=3
        )
        assert rows == 3 * 4
        # A decode round of one request takes its own (uncapped) width again.
        rounds.draft(1, rng, slots=[2])
        rounds.finish_round(1)
        drafter.complete_round()
        uncapped.append(int(drafter.policy.verify_num.item()))
    assert max(uncapped) > 4


@needs_host_chain
@torch.inference_mode()
@pytest.mark.skipif(
    not current_platform().is_amd,
    reason="only a published verify_num (the Triton policy build, AMD) is capped",
)
def test_a_prefill_joining_a_long_batch_takes_its_context_cap(tmp_path) -> None:
    """A prefill-only round's short requests join a decode batch at long
    contexts: its verify takes the joined batch's entry at the joined mean
    context (the host's, as its W=0 decision reads), not at its own
    requests' short context, whose wider entry the whole batch would verify."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 2048, "caps": {"2": [8, 4]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter, buffers = rounds.drafter, rounds.buffers
    assert drafter.reads_mean_context_len
    rng = random.Random(7)
    for _ in range(3):
        rounds.draft(2, rng, slots=[0, 1])
        buffers.mean_context_len = 4000
        rounds.finish_round(2)
        drafter.complete_round()
        # One request at 100 joins: three at (4000 * 2 + 100) // 3, bucket 1.
        buffers.mean_context_len = 100
        _prefill_round(rounds, rng, [2])
        assert drafter._decode_ctx == 2700
        state = drafter.policy._state
        assert int(state[device_policy_module._VERIFY_CAP].item()) == 4
        assert int(drafter.policy.verify_num.item()) <= 4


@needs_host_chain
@torch.inference_mode()
def test_consecutive_prefills_take_the_cap_of_the_batch_they_all_join(
    tmp_path,
) -> None:
    """Prefill-only rounds in a row each join the batch the ones before
    joined: the second of two one-request prefills after a decode round of
    two takes the cap of four requests."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.02, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        '{"step": 1024, "caps": {"4": [4]}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    rng = random.Random(5)
    for _ in range(4):
        rounds.draft(2, rng, slots=[0, 1])
        rounds.finish_round(2)
        drafter.complete_round()
        cap = drafter.policy._state[device_policy_module._VERIFY_CAP]
        # Three requests read no row: uncapped (0).
        _prefill_round(rounds, rng, [2])
        assert int(cap.item()) == 0
        _prefill_round(rounds, rng, [3])
        assert int(cap.item()) == 4
        assert int(drafter.policy.verify_num.item()) <= 4
        parents = rounds.verify_tree([3])[0, NODES:]
        assert (parents[4:] == -1).all()


@torch.inference_mode()
def test_device_chained_platforms_verify_the_full_window(tmp_path, monkeypatch) -> None:
    """With device-side graph launch one request also verifies the full
    window: only its graph is captured and the host never waits for the
    round's ``verify_num``."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    drafter = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE).drafter
    # bind_tree probed the platform (_make_policy): probe the patched one.
    del drafter._device_chain_available
    monkeypatch.setattr(
        drafter_module, "eagle_harness_device_chain_available", lambda: True
    )
    assert drafter.decode_graph_query_capacities(1) == (NODES,)
    assert drafter.decode_graph_query_capacities(2) == (2 * NODES,)


@torch.inference_mode()
def test_device_chain_probe_runs_once(tmp_path, monkeypatch) -> None:
    """Every replay asks for the verify capacities; the device-chain probe
    behind them (a raised and caught ``NoKernelFoundError`` without the chain
    ops) runs once per drafter, not once per replay."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    drafter = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE).drafter
    probes = []

    def probe() -> bool:
        probes.append(None)
        return False

    del drafter._device_chain_available  # bind_tree's probe
    monkeypatch.setattr(drafter_module, "eagle_harness_device_chain_available", probe)
    for _ in range(3):
        assert drafter.decode_graph_query_capacities(1) == (8, 16, NODES)
    assert len(probes) == 1


@needs_host_chain
@torch.inference_mode()
def test_narrow_verify_widths_double_from_8_below_the_window(
    tmp_path, monkeypatch
) -> None:
    """The narrow widths are 8, 16, 32, ... below the full window, so a
    17- to 32-node tree of a 64-token window verifies 32 rows, not 64."""
    _write_cost_data(str(tmp_path))
    drafter = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE).drafter
    for window, capacities in (
        (8, (8,)),
        (12, (8, 12)),
        (32, (8, 16, 32)),
        (64, (8, 16, 32, 64)),
        (128, (8, 16, 32, 64, 128)),
    ):
        monkeypatch.setattr(drafter, "spec_num_tokens", window)
        assert drafter.decode_graph_query_capacities(1) == capacities


class _SelectVerifyLaunches:
    """``eagle_harness_policy_select_verify``, logging for each launch whether
    its stream is capturing a graph and whether it mirrors ``verify_num`` to
    the host."""

    def __init__(self, op) -> None:
        self.op = op
        self.launches: list[tuple[bool, bool]] = []

    def __call__(self, *args, **kwargs):
        self.launches.append(
            (
                torch.cuda.is_current_stream_capturing(),
                kwargs.get("verify_host") is not None,
            )
        )
        return self.op(*args, **kwargs)


@needs_host_chain
@torch.inference_mode()
def test_the_verify_num_publish_is_warmed_up_before_its_capture(
    tmp_path, monkeypatch
) -> None:
    """The finalize graph captures ``select_verify``'s Triton kernel, which
    mirrors ``verify_num`` to the host, without a warm-up round, so capturing
    the round graphs launches it once outside capture first (its JIT compile
    and module load cannot run inside one), on a state of no live request
    that leaves the host mirror untagged; replayed rounds publish."""
    launches = _SelectVerifyLaunches(
        device_policy_module.eagle_harness_policy_select_verify
    )
    monkeypatch.setattr(
        device_policy_module, "eagle_harness_policy_select_verify", launches
    )
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    rounds.capture((MAX_BS,))
    assert launches.launches == [(False, True), (True, True)]
    policy = rounds.drafter.policy
    assert int(policy.verify_host.item()) == 0
    rounds.draft(1, random.Random(3))
    rounds.finish_round(1)
    rounds.drafter.complete_round()
    torch.cuda.synchronize()
    assert policy.verify_ready() == int(policy.verify_num.item())


@torch.inference_mode()
def test_device_chained_policies_publish_no_verify_num(tmp_path, monkeypatch) -> None:
    """Where rounds chain on the device (CUDA) the host never reads a round's
    ``verify_num``, so ``select_verify`` mirrors none and needs no warm-up."""
    launches = _SelectVerifyLaunches(
        device_policy_module.eagle_harness_policy_select_verify
    )
    monkeypatch.setattr(
        device_policy_module, "eagle_harness_policy_select_verify", launches
    )
    monkeypatch.setattr(
        device_policy_module, "eagle_harness_device_chain_available", lambda: True
    )
    _write_cost_data(str(tmp_path))
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    assert not rounds.drafter.policy.publishes_verify_num
    rounds.capture((MAX_BS,))
    rng = random.Random(3)
    for bs in (1, 2):
        rounds.draft(bs, rng)
        rounds.finish_round(bs)
        rounds.drafter.complete_round()
    torch.cuda.synchronize()
    assert launches.launches
    assert not any(publish for _, publish in launches.launches)
    assert int(rounds.drafter.policy.verify_host.item()) == 0


@torch.inference_mode()
def test_a_narrower_verify_marks_its_rows_live_for_expert_load(tmp_path) -> None:
    """With expert load recording, a narrower verify's MoE rows count per
    request, as the full window's do: the live requests' leading ``width``
    rows each, request-major; the padding requests' rows behind them not."""
    _write_cost_data(str(tmp_path))
    drafter = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE).drafter
    mask = torch.zeros((4 * NODES,), dtype=torch.bool, device="cuda")
    with pytest.raises(ValueError, match="do not hold"):
        # No round laid out its verify width yet.
        drafter.mark_packed_verify_rows(mask[:8], bs=1)
    drafter._verify_query_width = 8
    drafter.mark_packed_verify_rows(mask[:8], bs=1)
    assert mask[:8].all() and not mask[8:].any()
    # Three live requests in a four-request graph.
    mask.fill_(True)
    drafter.mark_packed_verify_rows(mask[:32], bs=3)
    assert mask[:24].all() and not mask[24:32].any() and mask[32:].all()
    drafter._verify_query_width = 16
    drafter.mark_packed_verify_rows(mask[:64], bs=4)
    assert mask[:64].all()
    with pytest.raises(ValueError, match="do not hold"):
        drafter.mark_packed_verify_rows(mask[:32], bs=3)


def _target_logits_processor(
    *, vocab_sharded: bool, dp_sampling: bool
) -> LogitsProcessor:
    """The target's logits processor, its decode outputs a vocabulary shard
    (``keep_sampled_logits_vocab_sharded``) or a DP sampling layout plan as
    asked."""
    processor = LogitsProcessor(
        LlamaConfig(vocab_size=VOCAB, hidden_size=HIDDEN),
        tp_rank=0,
        tp_size=2,
        tp_group=(0, 1),
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )
    if vocab_sharded:
        head = ParallelLMHead(
            VOCAB,
            HIDDEN,
            params_dtype=torch.bfloat16,
            padding_size=1,
            tp_rank=0,
            tp_size=2,
            tp_group=(0, 1),
        )
        # A sampler that takes shards of any geometry.
        assert processor.keep_sampled_logits_vocab_sharded(
            head, lambda dtype, columns, tp_size: True
        )
    processor.dp_sampling_enabled = dp_sampling
    return processor


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize(
    "attn_dp_size, vocab_sharded, dp_sampling, capacities",
    [
        (1, False, False, (8, 16, NODES)),
        # Globally padded attention DP: every rank must replay one width.
        (2, False, False, (NODES,)),
        # Decode logits pad_verify_rows cannot pad.
        (1, True, False, (NODES,)),
        (1, False, True, (NODES,)),
    ],
)
def test_requests_verify_the_full_window_where_widths_cannot_narrow(
    tmp_path, attn_dp_size, vocab_sharded, dp_sampling, capacities
) -> None:
    """Requests keep the full window under attention data parallelism
    (each rank would pick its width from its own round's ``verify_num``,
    while the globally padded graphs' collectives need one width on every
    rank) and for a target whose decode logits come as a vocabulary shard
    or a DP sampling layout plan, which a narrower verify cannot pad."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    drafter = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE).drafter
    drafter.draft_model_runner.mapping = Mapping(
        rank=0, world_size=attn_dp_size, attn_dp_size=attn_dp_size
    )
    target = torch.nn.Module()
    target.logits_processor = _target_logits_processor(
        vocab_sharded=vocab_sharded, dp_sampling=dp_sampling
    )
    drafter.wire_target(target)
    # The drafter reads --dp-sampling from its config, before the executor
    # sets the target's DP sampling layout up.
    drafter.harness = replace(drafter.harness, dp_sampling=dp_sampling)
    assert drafter.decode_graph_query_capacities(1) == capacities
    # A batch narrows (at width 4 too) or keeps the full window as one
    # request does.
    narrows = len(capacities) > 1
    assert drafter.decode_graph_query_capacities(2) == tuple(
        2 * c for c in ((4,) if narrows else ()) + capacities
    )


@torch.inference_mode()
@pytest.mark.parametrize("source", ["run_dir", "env", "none", "env_device_chained"])
def test_full_window_rounds_take_no_verify_width_table_but_an_explicit_one(
    tmp_path, monkeypatch, caplog, source
) -> None:
    """Rounds that verify the full window (here attention DP) gain nothing
    from a verify width table, whose caps would only shrink their trees:
    a run directory's (or a shipped) table resolves to none and the missing
    table goes unwarned, while an explicit
    ``TOKENSPEED_EAGLE_HARNESS_W_TABLE`` still applies, with a warning
    (but for device-chained rounds, which publish no ``verify_num`` to cap:
    it is dropped too)."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    drafter = _rounds(str(tmp_path), late=None, forward_cycles=0, shape=_TREE).drafter
    drafter.draft_model_runner.mapping = Mapping(rank=0, world_size=2, attn_dp_size=2)
    explicit = source.startswith("env")
    # Device chaining (CUDA's default) only where the case asks for it, in
    # the drafter's table resolution and the policy alike.
    chained = source == "env_device_chained"
    drafter._device_chain_available = chained
    monkeypatch.setattr(
        device_policy_module, "eagle_harness_device_chain_available", lambda: chained
    )
    assert drafter._verify_full_only()
    spec = '{"step": 1024, "caps": {"2": [4]}}'
    table = parse_w_table(spec)
    if not explicit:
        caps = VerifyCaps(table if source == "run_dir" else None, source)
        monkeypatch.setattr(drafter_module, "resolve_verify_caps", lambda *key: caps)
    with (
        envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(spec)
        if explicit
        else nullcontext()
    ), caplog.at_level(logging.INFO):
        caplog.clear()
        policy = drafter._make_policy(NODES, _TREE.k, _TREE.steps)
    if source == "env":
        assert drafter._verify_caps == VerifyCaps(table, "env")
        assert "TOKENSPEED_EAGLE_HARNESS_W_TABLE caps the trees" in caplog.text
    else:
        assert drafter._verify_caps == VerifyCaps(None, "env" if explicit else source)
        assert policy.verify_cap == [NODES] * (policy.max_bs + 1)
        assert "caps the trees" not in caplog.text
    if source == "env_device_chained":
        assert "no verify width table (env)" in caplog.text
    assert "no verify width table for this target" not in caplog.text


@needs_host_chain
@torch.inference_mode()
def test_eager_batches_take_the_verify_width_cap(tmp_path, monkeypatch) -> None:
    """Batch sizes no decode graph serves (past the capture size, or every
    batch under ``--enforce-eager``) verify packed eagerly
    (``prepare_target_forward``), so the table caps them as it caps graphed
    ones."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    drafter = _rounds(str(tmp_path), late=None, forward_cycles=0, shape=_TREE).drafter
    assert not drafter._verify_full_only()
    table = parse_w_table('{"step": 1024, "caps": {"2": [4]}}')
    caps = VerifyCaps(table, "run_dir")
    monkeypatch.setattr(drafter_module, "resolve_verify_caps", lambda *key: caps)
    # Graphs serve batches 1 to 4 (padded to 2 and 4); 5 and up run eagerly.
    drafter.harness = replace(drafter.harness, decode_graph_floors=((2, 0), (4, 2)))
    policy = drafter._make_policy(NODES, _TREE.k, _TREE.steps)
    assert policy.verify_cap[1] == NODES
    assert set(policy.verify_cap[2:]) == {4}


@torch.inference_mode()
def test_a_narrower_verify_pads_its_outputs_to_the_window() -> None:
    """A narrower verify's logits, argmax ids and hidden states gain zero
    rows up to the window the sampler and the commit read; outputs it cannot
    pad are refused."""
    logits = torch.randn((8, VOCAB), device="cuda")
    ids = torch.arange(8, device="cuda")
    hidden = torch.randn((8, HIDDEN), device="cuda", dtype=torch.bfloat16)
    padded = pad_verify_rows(
        LogitsProcessorOutput(
            next_token_logits=logits, next_token_ids=ids, hidden_states=hidden
        ),
        NODES,
        num_requests=1,
    )
    for row, full in (
        (logits, padded.next_token_logits),
        (ids, padded.next_token_ids),
        (hidden, padded.hidden_states),
    ):
        assert full.shape == (NODES, *row.shape[1:]) and full.dtype == row.dtype
        assert torch.equal(full[:8], row) and not full[8:].any()
    with pytest.raises(NotImplementedError, match="vocabulary"):
        pad_verify_rows(
            LogitsProcessorOutput(
                next_token_logits=logits,
                full_vocab_topk=torch.zeros((8, 4), device="cuda"),
            ),
            NODES,
            num_requests=1,
        )


class _GraphBackend:
    """The target attention backend's decode graph hooks: one variant, and
    no metadata (the stand-in target reads none)."""

    def init_cuda_graph_state(self, *args, **kwargs) -> None:
        pass

    def decode_graph_capture_variants(
        self, variant: str, bs: int, query_tokens: int
    ) -> tuple[str, ...]:
        return (variant,)

    def decode_graph_replay_variant(
        self, variant: str, bs: int, query_tokens: int
    ) -> str:
        return variant

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs) -> None:
        pass

    def refresh_decode_metadata(self, *args, **kwargs) -> None:
        pass

    def commit_state_after_acceptance(self, *args, **kwargs) -> None:
        pass


class _Target:
    """Stands in for the target forward as ``ModelExecutor`` runs it, after
    the drafter's ``prepare_target_forward`` and inside its
    ``target_forward_context``: each row's logits and hidden
    state a function of its input token alone, written (padded to the window
    by ``target_forward_outputs``) to fixed buffers of ``bs`` requests the
    test reads after a replay. Logs the rows each captured width forwards."""

    def __init__(self, rounds: _Rounds, bs: int = 1) -> None:
        generator = torch.Generator().manual_seed(0)
        self.drafter, self.buffers = rounds.drafter, rounds.buffers
        self.embed = torch.randn((VOCAB, HIDDEN), generator=generator).cuda()
        self.table = torch.randn((VOCAB, 128), generator=generator).cuda()
        self.logits = torch.zeros((bs * NODES, 128), device="cuda")
        self.hidden = torch.zeros((bs * NODES, HIDDEN), device="cuda")
        self.forwarded: dict[int | None, int] = {}

    def __call__(self, *, bs: int, ctx: ForwardContext, sampling_info) -> tuple:
        self.drafter.prepare_target_forward(ctx)
        with self.drafter.target_forward_context(ctx):
            rows = ctx.input_num_tokens
            self.forwarded[self.drafter._graph_query_tokens] = rows
            ids = self.buffers.input_ids_buf[:rows].long()
            output = LogitsProcessorOutput(
                next_token_logits=torch.sin(self.table[ids]),
                hidden_states=torch.tanh(self.embed[ids]),
            )
        output = self.drafter.target_forward_outputs(ctx, output)
        self.logits.copy_(output.next_token_logits)
        self.hidden.copy_(output.hidden_states)
        tokens = output.next_token_logits.argmax(dim=-1).to(torch.int32)
        return (
            tokens,
            torch.ones(bs, dtype=torch.int32, device="cuda"),
            None,
            None,
            None,
        )


def _runner(rounds: _Rounds, target: _Target, capture_bs: int = 1) -> ForwardStepRunner:
    """A real forward step runner of ``capture_bs``-request decode graphs over
    ``rounds``' drafter, its target forward ``target``."""
    config = ModelExecutorConfig(
        max_req_pool_size=POOL,
        output_length=NODES,
        enforce_eager=False,
        prefix_granularity=128,
        max_num_seqs=MAX_BS,
        chunked_prefill_size=4096,
        input_vocab_size=VOCAB,
        vocab_size=VOCAB,
        context_len=4096,
        physical_context_len=4096,
        device="cuda",
        gpu_id=torch.cuda.current_device(),
        global_rank=0,
        cudagraph_capture_sizes=[capture_bs],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=capture_bs,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        full_vocab_top_k=0,
        input_logprob_chunk_tokens=1024,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        enable_adaptive_verify=False,
        enable_dp_local_cuda_graph=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        data_parallel_size=1,
        attention_tp_size=1,
        moe_tp_ep_size=1,
        world_size=1,
        spec_algo="EAGLE4",
        spec_num_steps=STEPS,
        spec_num_tokens=NODES,
        grammar_backend="none",
        acl_graph_memory_policy="discard",
    )
    return ForwardStepRunner(
        forward_func=target,
        attn_backend=_GraphBackend(),
        token_to_kv_pool=SimpleNamespace(
            arena=SimpleNamespace(cache_group_specs=(), cache_group_page_counts={})
        ),
        input_buffers=rounds.buffers,
        config=config,
        drafter=rounds.drafter,
    )


@torch.inference_mode()
def test_a_narrower_verify_of_a_batch_pads_each_requests_rows() -> None:
    """Several requests' narrower verify outputs, request-major, each gain
    zero rows up to their window."""
    bs, width = 3, 8
    logits = torch.randn((bs * width, VOCAB), device="cuda")
    ids = torch.arange(bs * width, device="cuda")
    hidden = torch.randn((bs * width, HIDDEN), device="cuda", dtype=torch.bfloat16)
    padded = pad_verify_rows(
        LogitsProcessorOutput(
            next_token_logits=logits, next_token_ids=ids, hidden_states=hidden
        ),
        bs * NODES,
        num_requests=bs,
    )
    for row, full in (
        (logits, padded.next_token_logits),
        (ids, padded.next_token_ids),
        (hidden, padded.hidden_states),
    ):
        assert full.shape == (bs * NODES, *row.shape[1:]) and full.dtype == row.dtype
        full = full.view(bs, NODES, *row.shape[1:])
        assert torch.equal(full[:, :width], row.view(bs, width, *row.shape[1:]))
        assert not full[:, width:].any()
    with pytest.raises(ValueError, match="do not split"):
        pad_verify_rows(
            LogitsProcessorOutput(next_token_logits=logits),
            bs * NODES + 1,
            num_requests=bs,
        )


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize(
    "verify_slope, widths_taken", [(0.02, {16, NODES}), (0.06, {8, 16})]
)
def test_a_narrow_decode_graph_forwards_the_full_graphs_rows_of_the_tree(
    tmp_path, monkeypatch, verify_slope, widths_taken
) -> None:
    """The forward step runner captures one request's decode graph at 8, 16
    and the full window, each forwarding that many rows, and replays the
    narrowest holding the settled round's ``verify_num``: its rows up to that
    width are the full graph's on the same inputs, bit for bit, and its rows
    past it zero."""
    _write_cost_data(
        str(tmp_path), verify_slope=verify_slope, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    target = _Target(rounds)
    runner = _runner(rounds, target)
    monkeypatch.setattr(runner, "_capture_barrier", lambda: None)
    monkeypatch.setattr(forward_step_module, "global_graph_memory_pool", None)
    for plan in runner._cuda_graph_capture_plans(1):
        runner.graphs[plan.graph_key] = runner._capture_one(
            plan, observer=nullcontext()
        )
    assert set(runner.graphs) == {
        ("default", 1),
        ("default:query16", 1),
        ("default:query8", 1),
    }
    assert target.forwarded == {NODES: NODES, 16: 16, 8: 8}
    rounds.ladder = (1,)

    rng = random.Random(5)
    empty = torch.zeros(0, dtype=torch.int32)
    widths = set()
    for _ in range(12):
        rounds.draft(1, rng)
        rounds.finish_round(1)
        rounds.buffers.input_ids_buf[:NODES] = torch.tensor(
            [rng.randrange(VOCAB) for _ in range(NODES)], dtype=torch.int32
        )
        tokens = runner(
            1,
            rounds.decode_ctx(1),
            None,
            extend_with_prefix=False,
            extend_prefix_lens=empty,
            extend_prefix_lens_cpu=empty,
            extend_seq_lens=empty,
            extend_seq_lens_cpu=empty,
            extend_replay_lens_cpu=empty,
            extend_prompt_lens_cpu=empty,
            block_tables_cpu={},
            settle=drafter.complete_round,
            block_tables={},
        )[0].clone()
        width = runner._decode_query_tokens
        verify_num = int(drafter.policy.verify_num.item())
        assert width == next(w for w in (8, 16, NODES) if w >= verify_num)
        widths.add(width)
        logits, hidden = target.logits.clone(), target.hidden.clone()
        full = runner.graphs[("default", 1)]
        full.graph.replay()
        full_tokens = full.outputs[0]
        assert torch.equal(logits[:width], target.logits[:width])
        assert torch.equal(hidden[:width], target.hidden[:width])
        assert torch.equal(tokens[:width], full_tokens[:width])
        assert not logits[width:].any() and not hidden[width:].any()
    assert widths == widths_taken


def _decode(runner: ForwardStepRunner, rounds: _Rounds, bs: int) -> torch.Tensor:
    """A decode forward of ``bs`` requests that settles the round; its tokens."""
    empty = torch.zeros(0, dtype=torch.int32)
    return runner(
        bs,
        rounds.decode_ctx(bs),
        None,
        extend_with_prefix=False,
        extend_prefix_lens=empty,
        extend_prefix_lens_cpu=empty,
        extend_seq_lens=empty,
        extend_seq_lens_cpu=empty,
        extend_replay_lens_cpu=empty,
        extend_prompt_lens_cpu=empty,
        block_tables_cpu={},
        settle=rounds.drafter.complete_round,
        block_tables={},
    )[0].clone()


def _forward_full_window(target: _Target, rounds: _Rounds, bs: int) -> torch.Tensor:
    """An eager forward of ``bs`` requests at the full window, its extent set
    as a full-window graph's capture sets it; its tokens."""
    drafter = rounds.drafter
    drafter.set_decode_graph_query_extent(bs * NODES)
    try:
        return target(bs=bs, ctx=rounds.decode_ctx(bs), sampling_info=None)[0]
    finally:
        drafter.set_decode_graph_query_extent(None)


def _assert_leading_rows(
    target: _Target,
    tokens: torch.Tensor,
    full_forward: Callable[[], torch.Tensor],
    bs: int,
    width: int,
) -> None:
    """The last forward's (``target``'s outputs and ``tokens``) rows of each
    of the ``bs`` live requests up to ``width`` are ``full_forward``'s (the
    full window's, returning its tokens) on the same inputs, bit for bit, and
    every request's rows past ``width`` zero."""
    logits = target.logits.clone().unflatten(0, (-1, NODES))
    hidden = target.hidden.clone().unflatten(0, (-1, NODES))
    full_tokens = full_forward().view(-1, NODES)
    full_logits = target.logits.unflatten(0, (-1, NODES))
    full_hidden = target.hidden.unflatten(0, (-1, NODES))
    assert torch.equal(logits[:bs, :width], full_logits[:bs, :width])
    assert torch.equal(hidden[:bs, :width], full_hidden[:bs, :width])
    assert torch.equal(tokens.view(bs, NODES)[:, :width], full_tokens[:bs, :width])
    assert not logits[:, width:].any() and not hidden[:, width:].any()


@needs_host_chain
@torch.inference_mode()
def test_a_padded_batchs_narrow_decode_graph_forwards_each_requests_leading_rows(
    tmp_path, monkeypatch
) -> None:
    """Three requests replay the decode graphs of four (one padding request)
    at the narrowest width holding the settled round's ``verify_num``: each
    live request's rows up to that width (gathered request-major inside the
    graph) are the full graph's on the same inputs, bit for bit, and every
    request's rows past it zero."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    # Bound as the executor binds them: a batch's narrower verify packs them.
    tree = drafter.tree_spec
    tree.verify_inputs = TreeVerifyInputs(tree.mask_buf, NODES, tree.parent_buf)
    bs, graph_bs = 3, 4
    target = _Target(rounds, graph_bs)
    runner = _runner(rounds, target, capture_bs=graph_bs)
    monkeypatch.setattr(runner, "_capture_barrier", lambda: None)
    monkeypatch.setattr(forward_step_module, "global_graph_memory_pool", None)
    for plan in runner._cuda_graph_capture_plans(graph_bs):
        runner.graphs[plan.graph_key] = runner._capture_one(
            plan, observer=nullcontext()
        )
    graph_widths = verify_graph_widths(graph_bs, NODES, full_only=False)
    assert set(runner.graphs) == {("default", graph_bs)} | {
        (f"default:query{graph_bs * w}", graph_bs) for w in graph_widths[:-1]
    }
    rounds.ladder = (graph_bs,)
    full = runner.graphs[("default", graph_bs)]

    def replay_full() -> torch.Tensor:
        full.graph.replay()
        return full.outputs[0]

    rng = random.Random(5)
    widths = set()
    for _ in range(12):
        rounds.draft(bs, rng)
        rounds.finish_round(bs)
        rounds.buffers.input_ids_buf[: graph_bs * NODES] = torch.tensor(
            [rng.randrange(VOCAB) for _ in range(graph_bs * NODES)],
            dtype=torch.int32,
        )
        tokens = _decode(runner, rounds, bs)
        assert runner.last_graph_bs == graph_bs
        width = runner._decode_query_tokens // graph_bs
        verify_num = int(drafter.policy.verify_num.item())
        assert width == next(w for w in graph_widths if w >= verify_num)
        widths.add(width)
        _assert_leading_rows(target, tokens, replay_full, bs, width)
    assert min(widths) < NODES


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize("bs", [1, 4])
def test_an_eager_decode_verifies_at_the_width_a_graph_would(tmp_path, bs) -> None:
    """A decode no decode graph serves (past the capture size, or any under
    ``--enforce-eager``) forwards eagerly at the width a graph of its batch
    would replay: the narrowest holding the settled round's ``verify_num``,
    each request's leading rows (request-major for a batch), its rows up to
    that width the full window's on the same inputs, bit for bit, and its
    rows past it zero."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    # Bound as the executor binds them: a batch's narrower verify packs them.
    tree = drafter.tree_spec
    tree.verify_inputs = TreeVerifyInputs(tree.mask_buf, NODES, tree.parent_buf)
    target = _Target(rounds, bs)
    runner = _runner(rounds, target)
    # No decode graph serves the batch.
    runner.max_capture_bs = 0
    graph_widths = verify_graph_widths(bs, NODES, full_only=False)

    def forward_full() -> torch.Tensor:
        return _forward_full_window(target, rounds, bs)

    rng = random.Random(5)
    widths = set()
    for _ in range(12):
        rounds.draft(bs, rng)
        rounds.finish_round(bs)
        rounds.buffers.input_ids_buf[: bs * NODES] = torch.tensor(
            [rng.randrange(VOCAB) for _ in range(bs * NODES)], dtype=torch.int32
        )
        target.forwarded.clear()
        tokens = _decode(runner, rounds, bs)
        verify_num = int(drafter.policy.verify_num.item())
        width = next(w for w in graph_widths if w >= verify_num)
        assert target.forwarded == {bs * width: bs * width}
        # Held for the round's draft step, until the next forward.
        assert drafter._graph_query_tokens == bs * width
        widths.add(width)
        _assert_leading_rows(target, tokens, forward_full, bs, width)
        assert target.forwarded[bs * NODES] == bs * NODES
    assert widths == {8, 16}


@needs_host_chain
@torch.inference_mode()
@pytest.mark.parametrize("bs", [1, 4])
def test_an_eager_w0_decode_forwards_each_requests_root_alone(tmp_path, bs) -> None:
    """A decode no decode graph serves (none here: no one-row graph is
    captured) after a W=0 round (the table's W=0 row at the batch's size,
    ``{"<bs>": [0]}``) forwards each request's root alone, eagerly: one row
    per request, the full window's first on the same inputs, bit for bit, and
    the rows past it zero. Its draft step drafts K/V only, so the next round
    is W=0 too."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    with envs.TOKENSPEED_EAGLE_HARNESS_W_TABLE.override(
        f'{{"step": 1024, "caps": {{"{bs}": [0]}}}}'
    ):
        rounds = _rounds(str(tmp_path), late=True, forward_cycles=0, shape=_TREE)
    drafter = rounds.drafter
    assert drafter._w0_from == bs
    # Bound as the executor binds them: a batch's one-row verify packs them.
    tree = drafter.tree_spec
    tree.verify_inputs = TreeVerifyInputs(tree.mask_buf, NODES, tree.parent_buf)
    target = _Target(rounds, bs)
    runner = _runner(rounds, target)
    # No decode graph serves the batch.
    runner.max_capture_bs = 0

    def forward_full() -> torch.Tensor:
        return _forward_full_window(target, rounds, bs)

    rng = random.Random(7)
    for _ in range(3):
        rounds.draft(bs, rng)
        rounds.finish_round(bs)
        assert drafter._skip_inputs
        rounds.buffers.input_ids_buf[: bs * NODES] = torch.tensor(
            [rng.randrange(VOCAB) for _ in range(bs * NODES)], dtype=torch.int32
        )
        target.forwarded.clear()
        tokens = _decode(runner, rounds, bs)
        assert target.forwarded == {bs: bs}
        assert drafter._kv_only_round and drafter._graph_query_tokens == bs
        _assert_leading_rows(target, tokens, forward_full, bs, 1)
        assert target.forwarded[bs * NODES] == bs * NODES


@needs_host_chain
@torch.inference_mode()
def test_a_narrower_verify_of_a_batch_forwards_each_requests_leading_rows(
    tmp_path,
) -> None:
    """A batch's narrower verify graph forwards each request's leading window
    rows: the target forward reads them request-major from the front of the
    input buffers and the packed tree metadata (an eager forward's M-RoPE
    positions override too), and both are restored for the sampler and the
    commit; outputs pad back per request."""
    _write_cost_data(str(tmp_path))
    rounds = _rounds(str(tmp_path), late=None, forward_cycles=0, shape=_TREE)
    drafter, buffers = rounds.drafter, rounds.buffers
    bs, width = 3, 8
    tree = drafter.tree_spec
    mask = torch.randint(
        -(2**62), 2**62, (MAX_BS * NODES,), device=tree.mask_buf.device
    )
    parent = torch.randint(
        -1, NODES, (MAX_BS, NODES), dtype=torch.int32, device=tree.parent_buf.device
    )
    tree.mask_buf.copy_(mask)
    tree.parent_buf.copy_(parent)
    tree.verify_inputs = TreeVerifyInputs(tree.mask_buf, NODES, tree.parent_buf)
    full = bs * NODES
    device = buffers.input_ids_buf.device
    ids = torch.randint(0, VOCAB, (full,), dtype=torch.int32, device=device)
    positions = torch.randint(0, 1000, (full,), device=device)
    buffers.input_ids_buf[:full].copy_(ids)
    buffers.positions_buf[:full].copy_(positions)
    buffers.mrope_positions_buf[:, :full].copy_(positions.expand(3, -1) + 7)
    before = [
        t.clone()
        for t in (
            buffers.input_ids_buf,
            buffers.positions_buf,
            buffers.mrope_positions_buf,
        )
    ]

    def leading(t: torch.Tensor) -> torch.Tensor:
        return t.view(*t.shape[:-1], bs, NODES)[..., :width].flatten(-2)

    ctx = rounds.decode_ctx(bs)
    drafter.set_decode_graph_query_extent(bs * width)
    try:
        with drafter.target_forward_context(ctx):
            rows = bs * width
            assert ctx.input_num_tokens == rows
            assert torch.equal(buffers.input_ids_buf[:rows], leading(ids))
            assert torch.equal(buffers.positions_buf[:rows], leading(positions))
            assert torch.equal(
                buffers.mrope_positions_buf[:, :rows],
                leading(positions.expand(3, -1) + 7),
            )
            inputs = tree.verify_inputs
            assert torch.equal(inputs.row_mask(bs, width), leading(mask[:full]))
            assert torch.equal(
                inputs.row_ancestors(bs, width), leading(mask[:full]).view(bs, width)
            )
            assert torch.equal(inputs.row_parent(bs, width), parent[:bs, :width])
            assert inputs.row_parent(bs, width).is_contiguous()
            # An eager forward's override, build_positions_override's view of
            # the buffer, sliced to the forwarded rows (_run_target_forward).
            override = buffers.mrope_positions_buf[:, :full]
            assert torch.equal(
                override[..., :rows], leading(positions.expand(3, -1) + 7)
            )
        hidden = torch.randn((bs * width, HIDDEN), device="cuda")
        assert ctx.input_num_tokens == full
        for buffer, saved in zip(
            (buffers.input_ids_buf, buffers.positions_buf, buffers.mrope_positions_buf),
            before,
        ):
            assert torch.equal(buffer, saved)
        # The window buffers apply again; packed rows are refused once unpacked.
        assert torch.equal(inputs.row_mask(bs, NODES), mask[:full])
        with pytest.raises(RuntimeError, match="not packed"):
            inputs.row_mask(bs, width)
        out = drafter.target_forward_outputs(
            ctx, LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)
        )
        padded = out.hidden_states.view(bs, NODES, HIDDEN)
        assert torch.equal(padded[:, :width], hidden.view(bs, width, HIDDEN))
        assert not padded[:, width:].any()
    finally:
        drafter.set_decode_graph_query_extent(None)


# The confidence rule below 3 requests, then widths 5, 2 (depth 1 still runs) and the full 16.
_CHAIN_TABLE = (ChainWidthEntry(3, 5), ChainWidthEntry(5, 2), ChainWidthEntry(7, 16))


@pytest.mark.parametrize("graphs", [False, True])
@torch.inference_mode()
def test_width_table_rounds_draft_a_chain_of_their_width(tmp_path, graphs) -> None:
    """A chain round the width table covers drafts depths 1 to ``W - 2`` (at
    least depth 1) and writes a verify tree of its ``W`` nodes: the chain the
    confidence rule drafts on the same inputs, cut or extended to ``W``, the
    window's other slots never accepted (the root, parent -1). Rounds below
    the table write the trees of a drafter without one, bit for bit; eagerly
    or replaying the captured depths."""
    root = str(tmp_path)
    _write_cost_data(root, chain=True)
    table = _rounds(root, late=None, forward_cycles=0, shape=_chain(_CHAIN_TABLE, ()))
    rule = _rounds(root, late=None, forward_cycles=0, shape=_chain((), ()))
    if graphs:
        table.capture((MAX_BS,))
    n = CHAIN_NODES
    rule_lengths, widths = set(), set()
    for i, bs in enumerate([1, 3, 5, 7, 2, 4, 6, 8, 1, 8, 3, 5, 2, 7]):
        trees, forwards = [], []
        for rounds in (table, rule):
            runner = rounds.drafter.draft_model_runner
            before = runner.forwards
            slots = rounds.draft(bs, random.Random(i))
            rounds.finish_round(bs)
            rounds.drafter.complete_round()
            trees.append(rounds.verify_tree(slots))
            forwards.append(runner.forwards - before)
        tree, rule_tree = trees
        width = chain_table_width(_CHAIN_TABLE, bs)
        widths.add(width)
        rule_length = 1 + int((rule_tree[0, n:] >= 0).sum())
        rule_lengths.add(rule_length)
        if width is None:
            assert torch.equal(tree, rule_tree)
            continue
        tokens, parents = tree[:, :n], tree[:, n:]
        chain = list(range(-1, width - 1)) + [-1] * (n - width)
        assert parents.tolist() == [chain] * bs
        common = min(width, rule_length)
        assert torch.equal(tokens[:, :common], rule_tree[:, :common])
        assert torch.equal(tokens[:, width:], tokens[:, :1].expand(-1, n - width))
        # The first step, then depths 1 to max(W - 2, 1) (replayed: none).
        assert forwards[0] == (1 if graphs else 1 + max(width - 2, 1))
    assert widths == {None, 2, 5, 16} and len(rule_lengths) > 2


@torch.inference_mode()
def test_a_width_table_round_launches_its_depths_without_waiting(tmp_path) -> None:
    """``finish_round`` launches every depth of a width table round though its
    decisions land late: none decides it. A confidence-rule round pauses
    after depth 1, whose decision has not landed."""
    root = str(tmp_path)
    _write_cost_data(root, chain=True)
    rounds = _rounds(root, late=True, forward_cycles=0, shape=_chain(_CHAIN_TABLE, ()))
    runner = rounds.drafter.draft_model_runner
    # Widths 16 (7 requests) and 5 (3 requests), then the rule (1 request).
    for bs, launched in ((7, CHAIN_STEPS - 1), (3, 3), (1, 1)):
        rounds.draft(bs, random.Random(bs))
        before = runner.forwards
        rounds.finish_round(bs)
        assert runner.forwards - before == launched
        rounds.drafter.complete_round()


@torch.inference_mode()
def test_a_padded_batch_captures_the_depths_its_rounds_reach(tmp_path) -> None:
    """Each padded batch captures the depths of the rounds that replay it
    (the live batches above the ladder entry before it): all of them where the
    confidence rule decides one, else up to its table widths' deepest
    ``W - 2`` (at least depth 1). Rounds replaying them write the trees of
    eager rounds; a round reaching a depth its padded batch did not capture is
    refused."""
    root = str(tmp_path)
    _write_cost_data(root, chain=True)
    ladder = (2, 4, 6, 8)
    floors = tuple(zip(ladder, (0, *ladder[:-1])))
    shape = _chain(_CHAIN_TABLE, floors)
    replayed = _rounds(root, late=None, forward_cycles=0, shape=shape)
    eager = _rounds(root, late=None, forward_cycles=0, shape=shape)
    replayed.capture(ladder)
    # Rule rounds of 1 and 2 requests, widths 5 (3, 4), 2 (5, 6) and 16 (7, 8).
    reached = {2: CHAIN_STEPS - 1, 4: 3, 6: 1, 8: CHAIN_STEPS - 1}
    assert set(replayed.drafter._depth_graphs) == {
        (graph_bs, depth)
        for graph_bs, deepest in reached.items()
        for depth in range(1, deepest + 1)
    }
    for i, bs in enumerate([1, 3, 5, 7, 2, 4, 6, 8]):
        trees = []
        for rounds in (replayed, eager):
            slots = rounds.draft(bs, random.Random(i))
            rounds.finish_round(bs)
            rounds.drafter.complete_round()
            trees.append(rounds.verify_tree(slots))
        assert torch.equal(*trees)
    # A rule round of one request on the width-5 graphs: they stop at depth 3.
    replayed.ladder = (4,)
    replayed.draft(1, random.Random(0))
    with pytest.raises(RuntimeError, match="did not capture"):
        replayed.finish_round(1)
    torch.cuda.synchronize()


@torch.inference_mode()
def test_rank_0_logs_its_round_counts(tmp_path, caplog) -> None:
    """With ``TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=N`` the drafter logs, every
    N rounds, the cumulative rounds and requests per batch size bucket, by the
    table's width where it decides the round, else under the rule; rounds
    drafted after a prefill also count under ``prefill``."""
    root = str(tmp_path)
    _write_cost_data(root, chain=True)
    shape = _chain(_CHAIN_TABLE, ())
    with envs.TOKENSPEED_EAGLE_HARNESS_ROUND_STATS.override(3):
        rounds = _rounds(root, late=None, forward_cycles=0, shape=shape)
    with caplog.at_level(logging.INFO):
        for i, bs in enumerate([1, 3, 4, 7, 2, 8]):
            rounds.draft(bs, random.Random(i))
            rounds.finish_round(bs)
            rounds.drafter.complete_round()
    lines = [r.getMessage() for r in caplog.records]
    assert [line for line in lines if line.startswith("EAGLE-Harness rounds")] == [
        "EAGLE-Harness rounds 3: bs<=1 rule 1r/1q; bs<=4 w5 2r/7q",
        "EAGLE-Harness rounds 6: bs<=1 rule 1r/1q; bs<=2 rule 1r/2q; "
        "bs<=4 w5 2r/7q; bs<=8 w16 2r/15q",
    ]
    stats = RoundStats(2)
    assert stats.record(300, 3, True) is None
    assert stats.record(5, None, False) == (
        "EAGLE-Harness rounds 2: bs<=8 rule 1r/5q; bs<=512 prefill 1r/300q w3 1r/300q"
    )


@torch.inference_mode()
def test_acceptance_curves_turn_the_round_stats_on(tmp_path) -> None:
    """``ACCEPT_STATS`` logs with the round stats: every 200 rounds unless
    ``ROUND_STATS`` sets the interval."""
    root = str(tmp_path)
    _write_cost_data(root)
    for interval, logged in ((0, 200), (3, 3)):
        with (
            envs.TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS.override(1),
            envs.TOKENSPEED_EAGLE_HARNESS_ROUND_STATS.override(interval),
        ):
            rounds = _rounds(root, late=None, forward_cycles=0, shape=_TREE)
        assert rounds.drafter._round_stats.interval == logged
        assert rounds.drafter._accept_stats is not None


@needs_host_chain
@torch.inference_mode()
def test_acceptance_curves_book_each_verify_at_the_width_it_forwarded(
    tmp_path, monkeypatch
) -> None:
    """``ACCEPT_STATS`` books a verify at the width it forwarded: a decode
    graph's or an eager decode's (``prepare_decode_graph_token_layout``,
    ``prepare_target_forward``), and the full window for a graph of one
    (full-window) capacity after a narrower one, not its stale width."""
    _write_cost_data(
        str(tmp_path), verify_slope=0.06, tree_verify_widths=(0, 5, 11, 31)
    )
    rounds = _rounds(str(tmp_path), late=None, forward_cycles=0, shape=_TREE)
    rounds.capture((1,))
    drafter = rounds.drafter
    booked_bs = booked_batch_sizes(drafter.policy.cost_batch_sizes, MAX_BS)
    drafter._accept_stats = stats = AcceptStats(
        NODES, booked_bs, MAX_BS, drafter.device
    )
    path = torch.full((MAX_BS * NODES,), -1, dtype=torch.int32, device="cuda")
    path.view(MAX_BS, NODES)[:, :2] = torch.tensor([0, 1], dtype=torch.int32)
    drafter._sampling_backend = SimpleNamespace(
        accepted_path=lambda bs, n: path[: bs * n].view(bs, n)
    )
    rng = random.Random(3)

    def round_(graph: bool) -> None:
        rounds.draft(1, rng, slots=[0])
        drafter.prepare_round_sampling([SamplingParams(temperature=0.0)])
        drafter.finish_round(rounds.decode_ctx(1), 1 if graph else None)
        drafter.complete_round()

    # A round's open books the verify of the forward before it, once a clean
    # round settled the batch.
    round_(graph=True)
    round_(graph=True)
    booked = []
    for kind in ("graph", "graph", "single", "eager", "graph", "eager"):
        if kind == "graph":
            booked.append(_verify_width(rounds, 0))
        elif kind == "single":
            # A window at most the narrowest bucket: one full-window capacity.
            with monkeypatch.context() as m:
                m.setattr(
                    drafter, "decode_graph_query_capacities", lambda bs: (bs * NODES,)
                )
                assert _verify_width(rounds, 0) == NODES
            booked.append(NODES)
        else:
            booked.append(_eager_verify_width(rounds, 0))
        round_(kind != "eager")
    assert booked[1] < NODES and booked[3] < NODES
    bucket = booked_bs[1]
    # A round books its time only when the round before it verified at its
    # width; the summary waits for the device's times.
    stats.summary()
    rounds_at = {}
    for before, width in zip(booked, booked[1:]):
        if width == before:
            rounds_at[width] = rounds_at.get(width, 0) + 1
    assert {(bucket, w) for w in booked} == set(stats._sums)
    assert {key: t[0] for key, t in stats._times.items()} == {
        (bucket, w): n for w, n in rounds_at.items()
    }

    def booked_rounds(mid_chunk: int | None) -> int:
        stats.summary()
        before = sum(t[0] for t in stats._times.values())
        with monkeypatch.context() as m:
            # One full-window capacity: every round verifies at one width.
            m.setattr(
                drafter, "decode_graph_query_capacities", lambda bs: (bs * NODES,)
            )
            for i in range(5):
                assert _verify_width(rounds, 0) == NODES
                round_(graph=True)
                if i == mid_chunk:
                    # A prefill-only forward of mid-chunk extends opens no round.
                    drafter.input_buffers.all_extends_mid_chunk = True
                    drafter.finish_round(rounds.decode_ctx(1), None)
                    drafter.input_buffers.all_extends_mid_chunk = False
        stats.summary()
        return sum(t[0] for t in stats._times.values()) - before

    booked_rounds(None)
    assert booked_rounds(None) == 5
    # Neither the round it ran in nor the next books its time.
    assert booked_rounds(2) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
