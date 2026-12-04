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

"""Real scheduler allocations drive GPU KDA as working state blocks are recycled.

The small three-group pool and KDA kernels come from the existing numerical
harness. Every block id and prefix hit comes from the real C++ scheduler
through the runtime contract bridge: a state group's row is its two slots, an
interior chunk end's block is recycled once the next chunk has consumed it,
and the prompt-end checkpoint is the one a later prompt resumes from. This is
not a model or MLA numerical test: history blocks participate in scheduling
and matching, while the GPU computations exercise convolution and recurrent
state.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

# The CI runner executes each registered test file as a standalone script.
_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
import pytest
import torch
from ci_system.ci_register import register_cuda_ci

ts = pytest.importorskip("tokenspeed_engine.scheduler")

from test.runtime.conftest import (  # noqa: E402
    KIMI_STATE_GROUPS,
    requires_cuda,
)
from test.runtime.scheduler_driver import make_extend_result_event  # noqa: E402
from test.runtime.test_kimi_k3_kda import (  # noqa: E402
    _LOWER_BOUND,
    _assert_close,
    _KDAHarness,
    _logical_checkpoint,
    _naive_kda_scan,
    _stage_execution_slots,
    _stub_contract,
    _StubContractPool,
    _to_slab_layout,
    requires_fla,
)

from tokenspeed.runtime.engine.scheduler_utils import pool_to_cache_groups  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    STATE_INPUT_SLOT,
    STATE_LIVE_SLOT,
)

register_cuda_ci(
    est_time=180,
    suite="runtime-1gpu",
    nightly=False,
    disabled=None,
    disabled_on_runners=None,
    disabled_on_runners_reason=None,
)

_P = 128
_USABLE_BLOCKS = 32
_PROMPT_TOKENS = 16 * _P - 2
_LAYERS = (0, 1, 2)
_COMPONENTS = ("conv_state", "recurrent_state")


@dataclass
class _Step:
    begin: int
    end: int
    outputs: dict[int, torch.Tensor]
    states: dict[tuple[int, str], torch.Tensor]
    tables: dict[str, list[list[int]]]


def _logical_window(backend, layer, page, request_slot):
    """The convolution window the request's next verify reads.

    While the request slot's pre-convolution ring holds rows (ring state
    above 0), the three ring rows before its head are the window and the
    page's convolution state is stale; otherwise the page holds it.
    """
    conv = backend.kv_pool.get_component(layer, "conv_state")[page].clone()
    if backend._preconv_ring is None:
        # No decode has allocated the request-slot workspace yet.
        return conv
    ring_state = int(backend._replay_state[request_slot, 1].item())
    if ring_state:
        ring = backend._preconv_ring[
            request_slot, backend._descriptor_row_by_layer[layer]
        ]
        head, rows = ring_state - 1, ring.shape[0]
        conv = ring[[(head - 3 + i) % rows for i in range(3)]].T.clone()
    return conv


class _NumericalReference:
    """FP32 convolution and recurrence, without cache pages or backend metadata."""

    def __init__(
        self, kernel: _KDAHarness, streams: dict[int, dict[str, torch.Tensor]]
    ):
        self.kernel = kernel
        self.streams = streams
        self.computed = 0
        self.convolved = {}
        self.recurrent = {}
        for layer in _LAYERS:
            mixed = streams[layer]["mixed"]
            params = kernel.params[layer]
            total = len(mixed)
            conv = torch.zeros_like(mixed, dtype=torch.float32)
            for column in range(kernel.WIDTH):
                lag = kernel.WIDTH - 1 - column
                conv[lag:] += (
                    mixed[: total - lag].float()
                    * params["conv_weights"][:, column].float()
                )
            conv += params["bias"].float()
            self.convolved[layer] = torch.nn.functional.silu(conv).to(mixed.dtype)
            self.recurrent[layer] = torch.zeros(
                kernel.H, kernel.D, kernel.D, dtype=torch.float32, device=mixed.device
            )

    def step(self, begin: int, end: int) -> _Step:
        assert begin == self.computed and begin < end
        outputs, states = {}, {}
        kernel = self.kernel
        for layer in _LAYERS:
            stream = self.streams[layer]
            params = kernel.params[layer]
            q, k, v = self.convolved[layer][begin:end].split(kernel.key_dim, dim=-1)
            output, recurrent = _naive_kda_scan(
                q.reshape(-1, kernel.H, kernel.D),
                k.reshape(-1, kernel.H, kernel.D),
                v.reshape(-1, kernel.H, kernel.D),
                stream["g_raw"][begin:end].reshape(-1, kernel.H, kernel.D),
                stream["beta_raw"][begin:end],
                params["A_log"],
                params["dt_bias"],
                _LOWER_BOUND,
                self.recurrent[layer],
            )
            self.recurrent[layer] = recurrent
            outputs[layer] = output.flatten(0, 1)
            states[layer, "recurrent_state"] = _to_slab_layout(recurrent).clone()
            states[layer, "conv_state"] = (
                stream["mixed"][end - kernel.WIDTH + 1 : end].transpose(0, 1).clone()
            )
        self.computed = end
        return _Step(begin, end, outputs, states, {})


class _ScheduledKDA:
    def __init__(self, *, seed: int):
        self.contract = _stub_contract(
            prefix_granularity=_P, usable_pages=_USABLE_BLOCKS
        )
        self.pool = _StubContractPool(
            self.contract,
            "cuda",
            conv_dim=3 * _KDAHarness.H * _KDAHarness.D,
            width=_KDAHarness.WIDTH,
            num_heads=_KDAHarness.H,
            head_dim=_KDAHarness.D,
        )
        self.kernel = _KDAHarness(
            self.pool, self.contract, layer_ids=_LAYERS, device="cuda", seed=seed
        )
        config = ts.SchedulerConfig()
        config.prefix_granularity = _P
        config.num_device_pages = _USABLE_BLOCKS + 1
        config.num_host_pages = 0
        config.num_snapshot_pages = 1  # the null page alone: no pool
        config.max_retracted_requests = 0
        config.max_scheduled_tokens = _P
        config.max_batch_size = 1
        config.max_resident_requests = 1
        config.decode_input_tokens = 1
        config.overlap_schedule_depth = 0
        config.enable_mixed_prefill_decode = False
        config.disable_l2_cache = True
        config.cache_groups = pool_to_cache_groups(self.pool)
        self.scheduler = ts.Scheduler(config)
        self.tokens: dict[str, list[int]] = {}
        self.computed: dict[str, int] = {}
        self.previous_tables: dict[str, list[int]] = {}
        self.released = {group: set() for group in KIMI_STATE_GROUPS}
        self.reused_outputs = {group: set() for group in KIMI_STATE_GROUPS}

    def submit(self, request_id: str, tokens: list[int], prompt_tokens: int):
        self.tokens[request_id] = tokens
        self.computed[request_id] = 0
        request = ts.RequestSpec()
        request.request_id = request_id
        request.tokens = tokens[:prompt_tokens]
        request.max_new_tokens = 16
        self.scheduler.submit_requests([request])

    def finish(self, request_id: str):
        event = ts.ForwardEvent.Finish()
        event.request_id = request_id
        self.scheduler.advance(ts.ExecutionEvent().add_event(event))

    def step(
        self,
        request_id: str,
        streams: dict[int, dict[str, torch.Tensor]],
        *,
        ends: bool,
    ):
        """One scheduled forward; ``ends`` when this decode ends the request,
        as the sampling epilogue would mark its slot before the commit."""
        plan = self.scheduler.next_execution_plan()
        batches = [batch for batch in plan.forward if batch.request_ids]
        assert len(batches) == 1
        batch = batches[0]
        assert list(batch.request_ids) == [request_id]
        assert batch.num_extends() in (0, 1)
        tables = {
            group: [list(row) for row in rows]
            for group, rows in batch.block_tables.items()
        }
        is_prefill = batch.num_extends() == 1
        begin = (
            int(batch.extend_prefix_lens[0])
            if is_prefill
            else self.computed[request_id]
        )
        end = begin + int(batch.input_lengths[0])
        assert 0 <= begin < end < len(self.tokens[request_id])
        delivered = self.kernel._delivered(tables)
        request_indices = torch.tensor(
            list(batch.request_pool_indices), dtype=torch.int32, device="cuda"
        )
        seq_lens = torch.tensor([end], dtype=torch.int32, device="cuda")
        # The plan's execution slots key the records, as the executor stages
        # them, and a request's first forward on its slot clears the slot.
        _stage_execution_slots(self.kernel.backend, batch.execution_slots)
        if batch.execution_slot_fresh[0]:
            self.kernel.backend.reset_execution_workspace(
                torch.tensor(list(batch.execution_slots), device="cuda"),
                stream=torch.cuda.current_stream(),
            )
        if is_prefill:
            lengths_cpu = torch.tensor([end - begin], dtype=torch.int32)
            prefixes_cpu = torch.tensor([begin], dtype=torch.int32)
            self.kernel.backend.init_forward_metadata(
                bs=1,
                num_extends=1,
                req_pool_indices=request_indices,
                seq_lens=seq_lens,
                forward_mode=ForwardMode.EXTEND,
                block_tables=delivered,
                extend_seq_lens=lengths_cpu.to("cuda"),
                extend_seq_lens_cpu=lengths_cpu,
                extend_prefix_lens=prefixes_cpu.to("cuda"),
                extend_prefix_lens_cpu=prefixes_cpu,
                extend_replay_lens_cpu=torch.as_tensor(
                    batch.extend_replay_lens, dtype=torch.int32
                ),
                extend_prompt_lens_cpu=torch.as_tensor(
                    batch.prefill_lengths, dtype=torch.int32
                ),
                extend_with_prefix=begin > 0,
                query_shard=None,
            )
        else:
            self.kernel.backend.refresh_decode_metadata(
                1,
                1,
                request_indices,
                seq_lens,
                forward_mode=ForwardMode.DECODE,
                block_tables=delivered,
                for_graph_replay=False,
            )

        outputs = {}
        states = {}
        for layer, group in zip(_LAYERS, KIMI_STATE_GROUPS, strict=True):
            stream = streams[layer]
            inputs = (
                layer,
                stream["mixed"][begin:end],
                stream["g_raw"][begin:end],
                stream["beta_raw"][begin:end],
            )
            output = (
                self.kernel.extend(*inputs, bs=1, forward_mode=ForwardMode.EXTEND)
                if is_prefill
                else self.kernel.decode(*inputs, bs=1)
            )
            outputs[layer] = output.clone()
        if not is_prefill:
            slot = batch.request_pool_indices[0]
            self.kernel.stopped[slot] = ends
            self.kernel.commit_decode(1)
        for layer, group in zip(_LAYERS, KIMI_STATE_GROUPS, strict=True):
            stream = streams[layer]
            state_block = tables[group][0][STATE_LIVE_SLOT]
            for component in _COMPONENTS:
                states[layer, component] = (
                    _logical_checkpoint(
                        self.kernel.backend,
                        layer,
                        state_block,
                        batch.execution_slots[0],
                    )
                    if component == "recurrent_state"
                    else _logical_window(
                        self.kernel.backend,
                        layer,
                        state_block,
                        batch.execution_slots[0],
                    )
                )
            # Convolution stores raw projections, not the post-convolution
            # values. This independent check also detects a wrong read/write id.
            expected_conv = stream["mixed"][
                end - self.kernel.WIDTH + 1 : end
            ].transpose(0, 1)
            torch.testing.assert_close(
                states[layer, "conv_state"], expected_conv, atol=0, rtol=0
            )

            if request_id == "source" and is_prefill:
                row = tables[group][0]
                previous = self.previous_tables.get(group, [])
                # Each chunk reads the previous chunk's block from slot 0 and
                # writes a fresh slot 1; the block that left the row was the
                # zeroed block the first chunk read or an interior chunk end
                # nobody published.
                self.released[group] |= set(previous) - set(row) - {0}
                if state_block in self.released[group]:
                    self.reused_outputs[group].add(state_block)
                self.previous_tables[group] = row

        # Feedback follows actual GPU completion, as the execution-result
        # event does in serving. No synthetic completion before state writes.
        torch.cuda.synchronize()
        final_prefill = is_prefill and end == int(batch.prefill_lengths[0])
        tokens = (
            [self.tokens[request_id][end]] if not is_prefill or final_prefill else []
        )
        event = make_extend_result_event(
            request_id,
            tokens,
            None,
        )
        self.scheduler.advance(ts.ExecutionEvent().add_event(event))
        self.computed[request_id] = end
        return _Step(begin, end, outputs, states, tables)

    def snapshot(self, tables: dict[str, list[list[int]]], slot: int):
        return {
            (layer, component): self.pool.get_component(layer, component)[
                tables[group][0][slot]
            ].clone()
            for layer, group in zip(_LAYERS, KIMI_STATE_GROUPS, strict=True)
            for component in _COMPONENTS
        }


def _assert_steps_match(actual: _Step, reference: _Step):
    assert (actual.begin, actual.end) == (reference.begin, reference.end)
    for layer in _LAYERS:
        _assert_close(
            actual.outputs[layer], reference.outputs[layer], f"layer {layer} output"
        )
        torch.testing.assert_close(
            actual.states[layer, "conv_state"],
            reference.states[layer, "conv_state"],
            atol=0,
            rtol=0,
        )
        _assert_close(
            actual.states[layer, "recurrent_state"],
            reference.states[layer, "recurrent_state"],
            f"layer {layer} recurrent state",
        )


@requires_cuda
@requires_fla
def test_scheduler_recycles_unpublished_state_without_changing_kda_or_resume():
    """Recycled scheduler blocks cannot change continuation or cached-prefix state."""
    active = _ScheduledKDA(seed=91)
    source_tokens = list(range(_PROMPT_TOKENS + 5))
    source_streams = {
        layer: active.kernel.token_stream(len(source_tokens)) for layer in _LAYERS
    }
    reference = _NumericalReference(active.kernel, source_streams)
    active.submit("source", source_tokens, _PROMPT_TOKENS)

    steps = 0
    while active.computed["source"] < _PROMPT_TOKENS:
        actual = active.step("source", source_streams, ends=False)
        _assert_steps_match(actual, reference.step(actual.begin, actual.end))
        steps += 1
        assert active.scheduler.empty_lcm_blocks() > 0
        if steps == 3:
            # Packing is one block per parent. An interior chunk end is not a
            # publication point, so the zeroed block the first chunk read and
            # the first chunk's own block are back in the pool once the chunk
            # after each has read what it needed.
            materialized = sum(
                block > 0
                for rows in actual.tables.values()
                for row in rows
                for block in row
            )
            # The unaligned prompt holds one full-history copy-in block
            # outside these tables until its first decode publishes the tail.
            prompt_tail_copy_in = 1
            assert active.scheduler.empty_lcm_blocks() == (
                _USABLE_BLOCKS - materialized - prompt_tail_copy_in
            )
            assert all(len(active.released[group]) == 2 for group in KIMI_STATE_GROUPS)

    # The released parents cycle through the allocator and become real GPU
    # output destinations again. Unpublished working state returns directly
    # to the pool, keeping the entire prefill below capacity.
    assert all(active.reused_outputs[group] for group in KIMI_STATE_GROUPS)

    # The prompt-end state is the live block of the final chunk; the first
    # decode reads it from slot 0 and writes a fresh live block, so it stays
    # byte-identical through every decode.
    prompt_end_tables = actual.tables
    prompt_end = active.snapshot(prompt_end_tables, STATE_LIVE_SLOT)
    for index in range(4):
        # The fourth decode ends the request: its records fold into its live
        # block, which the finish publishes.
        actual = active.step("source", source_streams, ends=index == 3)
        for group in KIMI_STATE_GROUPS:
            row = actual.tables[group][0]
            if index == 0:
                assert (
                    row[STATE_INPUT_SLOT]
                    == prompt_end_tables[group][0][STATE_LIVE_SLOT]
                )
            else:
                assert row[STATE_INPUT_SLOT] == 0
            assert row[STATE_LIVE_SLOT] != prompt_end_tables[group][0][STATE_LIVE_SLOT]
        _assert_steps_match(actual, reference.step(actual.begin, actual.end))
    for key, state in active.snapshot(prompt_end_tables, STATE_LIVE_SLOT).items():
        assert torch.equal(state, prompt_end[key]), "decode modified the checkpoint"
    active.finish("source")

    # A later prompt that shares the source's prompt and two of its decoded
    # tokens resumes at the prompt-end checkpoint: that is the longest
    # published state the new prompt agrees with (the finish checkpoint
    # covers tokens the new prompt does not have).
    shared_tokens = _PROMPT_TOKENS + 2
    resume_tokens = source_tokens[:shared_tokens] + list(range(30_000, 30_009))
    resume_streams = {}
    for layer in _LAYERS:
        suffix = active.kernel.token_stream(9)
        resume_streams[layer] = {
            name: torch.cat(
                [source_streams[layer][name][:shared_tokens], values], dim=0
            )
            for name, values in suffix.items()
        }
    # Recompute the prefix independently from zero; never seed the oracle
    # from the very cache snapshot whose correctness it must establish.
    reference = _NumericalReference(active.kernel, resume_streams)
    reference.step(0, _PROMPT_TOKENS)
    active.submit("resume", resume_tokens, shared_tokens + 7)
    actual = active.step("resume", resume_streams, ends=False)
    assert actual.begin == _PROMPT_TOKENS
    for group in KIMI_STATE_GROUPS:
        assert (
            actual.tables[group][0][STATE_INPUT_SLOT]
            == prompt_end_tables[group][0][STATE_LIVE_SLOT]
        )
    _assert_steps_match(actual, reference.step(actual.begin, actual.end))
    while active.computed["resume"] < shared_tokens + 7:
        actual = active.step("resume", resume_streams, ends=False)
        _assert_steps_match(actual, reference.step(actual.begin, actual.end))
    actual = active.step("resume", resume_streams, ends=False)
    _assert_steps_match(actual, reference.step(actual.begin, actual.end))
    for key, state in active.snapshot(prompt_end_tables, STATE_LIVE_SLOT).items():
        assert torch.equal(
            state, prompt_end[key]
        ), "prefix resume modified the shared checkpoint"
    active.finish("resume")
    for layer in _LAYERS:
        for component in _COMPONENTS:
            assert (
                torch.count_nonzero(active.pool.get_component(layer, component)[0]) == 0
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
