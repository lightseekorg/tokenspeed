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

"""KDA layers write the in-forward State checkpoint the real scheduler plans.

With ``state_checkpoint_in_forward`` a 400-token prompt under a 256-token
budget keeps its chunks [0, 256) and [256, 400); the second spans the page
boundary 384 before the final token, and each of the three KDA State groups
also stores its state there into a third block. That block must hold exactly
what a forward ending at 384 leaves, the spanning forward's own output and
final state must not change, and a later prompt that keeps the first 390
tokens resumes from it at 384.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
import pytest
import torch
from ci_system.ci_register import register_cuda_ci

ts = pytest.importorskip("tokenspeed_engine.scheduler")

from test.runtime.conftest import (  # noqa: E402
    KIMI_STATE_GROUPS,
    block_tables_for,
    requires_cuda,
)
from test.runtime.scheduler_driver import make_extend_result_event  # noqa: E402
from test.runtime.test_kimi_k3_kda import (  # noqa: E402
    _LOWER_BOUND,
    _assert_close,
    _backend_config,
    _stage_execution_slots,
    _stub_contract,
    _StubContractPool,
)

import tokenspeed.runtime.layers.attention.backends.state.kda as kda_backend  # noqa: E402
from tokenspeed.runtime.engine.scheduler_utils import pool_to_cache_groups  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.state.kda import (  # noqa: E402
    KdaAttnBackend,
    resolve_kda_backend,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    STATE_CHECKPOINT_SLOT,
    STATE_INPUT_SLOT,
    STATE_LIVE_SLOT,
    validate_state_checkpoint_in_forward,
)

register_cuda_ci(est_time=60, suite="runtime-1gpu")

PAGE = 128
BUDGET = 256
PROMPT = 400
BOUNDARY = 384  # the last page boundary before the final token
HEADS = 4
DIM = 128
WIDTH = 4
LAYERS = (0, 1, 2)
COMPONENTS = ("conv_state", "recurrent_state")


def _prefill_solution() -> str:
    """The prefill backend a server resolves from ``--kda-backend auto``."""
    solution = resolve_kda_backend("auto")
    if solution == "triton":
        pytest.importorskip("fla")
    return solution


def _layer_params(
    seed: int, *, heads: int = HEADS
) -> dict[int, dict[str, torch.Tensor]]:
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=generator, device="cuda", dtype=dtype)

    return {
        layer: dict(
            conv_weights=randn(3 * heads * DIM, WIDTH) * 0.1,
            bias=randn(3 * heads * DIM) * 0.1,
            A_log=randn(heads, dtype=torch.float32) * 0.1,
            dt_bias=randn(heads * DIM, dtype=torch.float32) * 0.1,
        )
        for layer in LAYERS
    }


def _token_streams(
    seed: int, tokens: int, *, heads: int = HEADS
) -> dict[int, dict[str, torch.Tensor]]:
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(
            *shape, generator=generator, device="cuda", dtype=torch.bfloat16
        )

    return {
        layer: dict(
            mixed=randn(tokens, 3 * heads * DIM),
            g_raw=randn(tokens, heads * DIM) * 0.5,
            beta_raw=randn(tokens, heads),
        )
        for layer in LAYERS
    }


class _Server:
    """A real scheduler and a KDA backend over a three-group contract pool."""

    def __init__(
        self,
        params,
        *,
        in_forward: bool,
        eviction_policy: str,
        recurrent_dtype: torch.dtype = torch.float32,
        at_junction: bool = False,
        heads: int = HEADS,
    ):
        self.params = params
        self.heads = heads
        self.contract = _stub_contract(prefix_granularity=PAGE, usable_pages=32)
        self.pool = _StubContractPool(
            self.contract,
            "cuda",
            conv_dim=3 * heads * DIM,
            width=WIDTH,
            num_heads=heads,
            head_dim=DIM,
            recurrent_dtype=recurrent_dtype,
        )
        config, spec = _backend_config("cuda")
        spec = replace(spec, num_attention_heads=heads, num_kv_heads=heads)
        config = replace(config, components=(spec,))
        self.backend = KdaAttnBackend(
            config,
            spec,
            enable_prefill_graph=False,
            kda_backend=_prefill_solution(),
        )
        self.backend.set_kv_pool(self.pool)
        # InputBuffers.execution_slots_buf, as the executor binds it.
        self.backend.bind_execution_slots(
            torch.zeros(self.backend.max_bs, dtype=torch.int64, device="cuda")
        )
        self.backend.init_cuda_graph_state(max_bs=4)
        config = ts.SchedulerConfig()
        config.prefix_granularity = PAGE
        config.num_device_pages = 33
        config.num_host_pages = 0
        config.num_snapshot_pages = 1
        config.max_retracted_requests = 0
        config.max_scheduled_tokens = BUDGET
        config.max_batch_size = 1
        config.max_resident_requests = config.max_batch_size
        config.decode_input_tokens = 1
        config.overlap_schedule_depth = 0
        config.enable_mixed_prefill_decode = False
        config.disable_l2_cache = True
        config.cache_groups = pool_to_cache_groups(self.pool)
        config.state_checkpoint_in_forward = in_forward
        config.state_checkpoint_at_junction = at_junction
        config.state_checkpoint_offset_granularity = (
            self.backend.state_checkpoint_offset_granularity(PAGE)
        )
        config.prefix_cache_evict_policy = eviction_policy
        if eviction_policy == "gds":
            config.prefix_cache_gds_prefill_cost = (1.0, 0.0)
        self.scheduler = ts.Scheduler(config)

    def submit(self, request_id: str, tokens: list[int]):
        request = ts.RequestSpec()
        request.request_id = request_id
        request.tokens = tokens
        request.max_new_tokens = 1
        self.scheduler.submit_requests([request])

    def finish(self, request_id: str):
        event = ts.ForwardEvent.Finish()
        event.request_id = request_id
        self.scheduler.advance(ts.ExecutionEvent().add_event(event))
        self.scheduler.next_execution_plan()

    def prefill(self, streams, *, bucket=None):
        """Plan, run and land one prefill forward of one request.

        ``bucket`` pads each layer's inputs to that many rows, as a prefill
        graph's eager break does. Returns ``(begin, end, checkpoint offsets,
        tables, per-layer outputs)``, each output ``[rows, heads * head_dim]``.
        """
        plan = self.scheduler.next_execution_plan()
        (batch,) = [batch for batch in plan.forward if batch.request_ids]
        assert batch.num_extends() == 1
        begin = int(batch.extend_prefix_lens[0])
        end = begin + int(batch.input_lengths[0])
        tables = {
            group: [list(row) for row in rows]
            for group, rows in batch.block_tables.items()
        }
        lengths = torch.tensor([end - begin], dtype=torch.int32)
        prefixes = torch.tensor([begin], dtype=torch.int32)
        offsets = list(batch.extend_state_checkpoint_lens)
        _stage_execution_slots(self.backend, batch.execution_slots)
        self.backend.init_forward_metadata(
            bs=1,
            num_extends=1,
            req_pool_indices=torch.tensor(
                list(batch.request_pool_indices), dtype=torch.int32, device="cuda"
            ),
            seq_lens=torch.tensor([end], dtype=torch.int32, device="cuda"),
            forward_mode=ForwardMode.EXTEND,
            block_tables=block_tables_for(self.contract, tables, "cuda"),
            extend_seq_lens=lengths.to("cuda"),
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens=prefixes.to("cuda"),
            extend_prefix_lens_cpu=prefixes,
            extend_replay_lens_cpu=torch.zeros_like(prefixes),
            extend_prompt_lens_cpu=torch.as_tensor(
                batch.prefill_lengths, dtype=torch.int32
            ),
            extend_with_prefix=begin > 0,
            extend_state_checkpoint_lens_cpu=torch.tensor(offsets, dtype=torch.int32),
            query_shard=None,
        )
        outputs = {
            layer: self.forward(layer, streams[layer], begin, end, bs=1, bucket=bucket)
            for layer in LAYERS
        }
        torch.cuda.synchronize()
        (request_id,) = batch.request_ids
        done = end == int(batch.prefill_lengths[0])
        self.scheduler.advance(
            ts.ExecutionEvent().add_event(
                make_extend_result_event(request_id, [7] if done else [], None)
            )
        )
        return begin, end, offsets, tables, outputs

    def forward(self, layer, stream, begin, end, *, bs, bucket=None):
        rows = end - begin if bucket is None else bucket

        def padded(name):
            # Nonzero padding: the backend must scrub it, not rely on zeros.
            return torch.nn.functional.pad(
                stream[name][begin:end], (0, 0, 0, rows - (end - begin)), value=3.0
            )

        return self.backend.forward_extend(
            None,
            None,
            None,
            layer=None,
            out_cache_loc=None,
            token_to_kv_pool=self.pool,
            bs=bs,
            forward_mode=ForwardMode.EXTEND,
            mixed_qkv=padded("mixed"),
            save_kv_cache=True,
            g_raw=padded("g_raw"),
            beta_raw=padded("beta_raw"),
            seq_len=rows,
            conv_weights=self.params[layer]["conv_weights"],
            bias=self.params[layer]["bias"],
            activation="silu",
            key_dim=self.heads * DIM,
            value_dim=self.heads * DIM,
            attention_tp_size=1,
            head_k_dim=DIM,
            head_v_dim=DIM,
            A_log=self.params[layer]["A_log"],
            dt_bias=self.params[layer]["dt_bias"],
            layer_id=layer,
            a=None,
            b=None,
            lower_bound=_LOWER_BOUND,
        ).reshape(rows, -1)

    def states(self, tables, slot):
        """Every layer's ``(conv, recurrent)`` state in slot ``slot`` of its row."""
        return {
            (layer, component): self.pool.get_component(layer, component)[
                tables[group][0][slot]
            ].clone()
            for layer, group in zip(LAYERS, KIMI_STATE_GROUPS, strict=True)
            for component in COMPONENTS
        }


def _prompt(server, request_id, tokens, streams, *, bucket=None):
    """Prefill a whole prompt; returns each forward's ``prefill`` result."""
    server.submit(request_id, tokens)
    forwards = [server.prefill(streams, bucket=bucket)]
    while forwards[-1][1] < len(tokens):
        forwards.append(server.prefill(streams, bucket=bucket))
    return forwards


@requires_cuda
@pytest.mark.parametrize("recurrent_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads", [HEADS, 96])
def test_a_junction_one_token_after_a_cached_tail_keeps_compact_correct_outputs(
    recurrent_dtype,
    heads,
):
    params = _layer_params(91, heads=heads)
    streams = _token_streams(92, 256, heads=heads)
    tokens = list(range(256))
    branch = tokens[:128] + list(range(1000, 1032))
    server = _Server(
        params,
        in_forward=False,
        at_junction=True,
        eviction_policy="lru",
        recurrent_dtype=recurrent_dtype,
        heads=heads,
    )
    _prompt(server, "prefix", tokens[:127], streams)
    server.finish("prefix")
    _prompt(server, "earlier", tokens[:200], streams)
    server.finish("earlier")
    (result,) = _prompt(server, "branch", branch, streams)
    assert result[:3] == (127, 160, [1])
    assert server.backend.forward_metadata.scan_state_checkpoints.states.shape[0] == 1

    reference = _Server(
        params,
        in_forward=False,
        eviction_policy="lru",
        recurrent_dtype=recurrent_dtype,
        heads=heads,
    )
    _prompt(reference, "prefix", tokens[:127], streams)
    reference.finish("prefix")
    (endpoint,) = _prompt(reference, "endpoint", tokens[:128], streams)
    expected = reference.states(endpoint[3], STATE_LIVE_SLOT)
    for key, state in server.states(result[3], STATE_CHECKPOINT_SLOT).items():
        assert torch.equal(state, expected[key]), key

    plain = _Server(
        params,
        in_forward=False,
        eviction_policy="lru",
        recurrent_dtype=recurrent_dtype,
        heads=heads,
    )
    _prompt(plain, "prefix", tokens[:127], streams)
    plain.finish("prefix")
    (unchanged,) = _prompt(plain, "branch", branch, streams)
    assert unchanged[:3] == (127, 160, [0])
    for layer in LAYERS:
        assert torch.equal(result[4][layer], unchanged[4][layer])
    live = plain.states(unchanged[3], STATE_LIVE_SLOT)
    for key, state in server.states(result[3], STATE_LIVE_SLOT).items():
        assert torch.equal(state, live[key]), key


def _check_compact_checkpoint_release_and_growth():
    import gc
    from functools import partial

    from tokenspeed_kernel.ops.kvcache.triton import store_state_rows
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.layers.attention.backends.state.checkpoint import (
        in_forward_state_checkpoints,
    )
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    with saver.named_region("executor_inputs"):
        server = _Server(
            _layer_params(93, heads=96),
            in_forward=False,
            eviction_policy="lru",
            heads=96,
        )
    for count in (1, 2):
        with saver.named_region("attention_state"):
            tables = {
                group: torch.tensor(
                    [[0, 10 + i, 20 + i] for i in range(count)],
                    dtype=torch.int32,
                    device="cuda",
                )
                for group in KIMI_STATE_GROUPS
            }
            lengths = torch.full((count,), 17, dtype=torch.int32)
            checkpoints = in_forward_state_checkpoints(
                torch.arange(1, count + 1, dtype=torch.int32),
                lengths,
                count,
                tables,
                KIMI_STATE_GROUPS,
            )
            outputs, indices = server.backend._scan_state_checkpoints(
                checkpoints, lengths
            )
            assert outputs.states.shape[0] == count
            assert indices is None
            outputs.states.fill_(count + 3)
        pointer = outputs.states.data_ptr()
        expected = outputs.states.cpu()
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume()
        assert outputs.states.data_ptr() == pointer
        assert torch.equal(outputs.states.cpu(), expected)
        slab = server.pool.get_component(LAYERS[0], "recurrent_state")
        blocks = checkpoints.blocks_by_group[KIMI_STATE_GROUPS[0]]
        store_state_rows(outputs.states, slab, blocks)
        torch.testing.assert_close(slab[blocks].cpu(), expected, rtol=0, atol=0)


@requires_cuda
def test_compact_checkpoints_release_resume_and_grow():
    import subprocess
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from test.runtime.test_kda_state_checkpoint_in_forward "
                    "import _check_compact_checkpoint_release_and_growth; "
                    "_check_compact_checkpoint_release_and_growth()"
                ),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=180,
        )


@pytest.fixture(params=["lru", "gds"])
def eviction_policy(request):
    return request.param


@requires_cuda
@pytest.mark.parametrize("recurrent_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("heads", [HEADS, 96])
def test_the_spanning_forward_stores_what_a_forward_ending_there_leaves(
    recurrent_dtype,
    eviction_policy,
    heads,
):
    params = _layer_params(11, heads=heads)
    streams = _token_streams(12, PROMPT, heads=heads)
    tokens = list(range(PROMPT))

    server = _Server(
        params,
        in_forward=True,
        eviction_policy=eviction_policy,
        recurrent_dtype=recurrent_dtype,
        heads=heads,
    )
    first, second = _prompt(server, "x", tokens, streams)
    assert first[:3] == (0, BUDGET, [0])
    assert second[:3] == (BUDGET, PROMPT, [BOUNDARY - BUDGET]), "no extra chunk"
    tables = second[3]
    assert all(len(tables[group][0]) == 3 for group in KIMI_STATE_GROUPS)

    # A forward that ends at the boundary with the same chunking: its live
    # slot is the reference, bit for bit.
    reference = _Server(
        params,
        in_forward=False,
        eviction_policy=eviction_policy,
        recurrent_dtype=recurrent_dtype,
        heads=heads,
    )
    *_, ending = _prompt(reference, "r", tokens[:BOUNDARY], streams)
    expected = reference.states(ending[3], STATE_LIVE_SLOT)
    for key, state in server.states(tables, STATE_CHECKPOINT_SLOT).items():
        assert torch.equal(state, expected[key]), key

    # Storing the checkpoint leaves the spanning forward's own output and
    # final state as they are without it.
    plain = _Server(
        params,
        in_forward=False,
        eviction_policy=eviction_policy,
        recurrent_dtype=recurrent_dtype,
        heads=heads,
    )
    *_, unchanged = _prompt(plain, "p", tokens, streams)
    assert unchanged[:3] == (BUDGET, PROMPT, [0])
    for layer in LAYERS:
        assert torch.equal(second[4][layer], unchanged[4][layer])
    live = plain.states(unchanged[3], STATE_LIVE_SLOT)
    for key, state in server.states(tables, STATE_LIVE_SLOT).items():
        assert torch.equal(state, live[key]), key

    # A prompt that keeps the first 390 tokens resumes at the boundary from
    # the checkpoint blocks, and its outputs there agree with the cold run's.
    server.finish("x")
    follow = _token_streams(13, PROMPT, heads=heads)
    for layer in LAYERS:
        for name, values in follow[layer].items():
            values[:390] = streams[layer][name][:390]
    server.submit("y", tokens[:390] + list(range(1000, 1000 + PROMPT - 390)))
    begin, end, offsets, hit_tables, resumed = server.prefill(follow)
    assert (begin, end, offsets) == (BOUNDARY, PROMPT, [0])
    for group in KIMI_STATE_GROUPS:
        assert (
            hit_tables[group][0][STATE_INPUT_SLOT]
            == tables[group][0][STATE_CHECKPOINT_SLOT]
        )
    for layer in LAYERS:
        _assert_close(
            resumed[layer][: 390 - BOUNDARY],
            second[4][layer][BOUNDARY - BUDGET : 390 - BUDGET],
            f"layer {layer} resumed output",
        )


@requires_cuda
def test_a_forward_stores_the_checkpoints_of_several_rows(eviction_policy):
    # Two fresh rows checkpoint 256 and 128 tokens in. Each checkpoint block
    # holds what a one-row forward of that row ending there leaves.
    params = _layer_params(21)
    lengths, offsets = [300, 200], [256, 128]
    streams = _token_streams(22, sum(lengths))
    server = _Server(params, in_forward=True, eviction_policy=eviction_policy)
    # A decode-capable engine keeps accepted counts beside its slot records.
    server.backend.preallocate_verify_workspace(4, 1)
    tables = {group: [[0, 1, 2], [0, 3, 4]] for group in KIMI_STATE_GROUPS}
    tables["full_attention"] = [[1, 2, 3], [4, 5, 0]]
    lengths_cpu = torch.tensor(lengths, dtype=torch.int32)
    # A fused role runs each request on its request row.
    _stage_execution_slots(server.backend, [2, 1])
    server.backend.init_forward_metadata(
        bs=2,
        num_extends=2,
        req_pool_indices=torch.tensor([2, 1], dtype=torch.int32, device="cuda"),
        seq_lens=lengths_cpu.to("cuda"),
        forward_mode=ForwardMode.EXTEND,
        block_tables=block_tables_for(server.contract, tables, "cuda"),
        extend_seq_lens=lengths_cpu.to("cuda"),
        extend_seq_lens_cpu=lengths_cpu,
        extend_prefix_lens=torch.zeros(2, dtype=torch.int32, device="cuda"),
        extend_prefix_lens_cpu=torch.zeros(2, dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros(2, dtype=torch.int32),
        extend_prompt_lens_cpu=lengths_cpu,
        extend_with_prefix=False,
        extend_state_checkpoint_lens_cpu=torch.tensor(offsets, dtype=torch.int32),
        query_shard=None,
    )
    # Every KDA layer's gather reads the count its row's slot keeps, which
    # all layers share: it clears once, after the last layer's gather.
    counts = server.backend._replay_length
    counts[1:3].fill_(3)
    for layer in LAYERS:
        assert counts[1:3].flatten().tolist() == [3, 3], layer
        server.forward(layer, streams[layer], 0, sum(lengths), bs=2)
    assert not counts[1:3].any()
    torch.cuda.synchronize()

    starts = [0, lengths[0]]
    for row, (start, offset) in enumerate(zip(starts, offsets)):
        alone = _Server(params, in_forward=False, eviction_policy=eviction_policy)
        row_streams = {
            layer: {
                name: values[start : start + offset]
                for name, values in streams[layer].items()
            }
            for layer in LAYERS
        }
        *_, ending = _prompt(alone, "r", list(range(offset)), row_streams)
        expected = alone.states(ending[3], STATE_LIVE_SLOT)
        actual = server.states(
            {group: [rows[row]] for group, rows in tables.items()},
            STATE_CHECKPOINT_SLOT,
        )
        for (layer, component), state in actual.items():
            if component == "conv_state":
                assert torch.equal(state, expected[layer, component])
            else:
                _assert_close(
                    state,
                    expected[layer, component],
                    f"row {row} layer {layer} checkpoint",
                )


@requires_cuda
def test_a_graph_bucket_pads_the_spanning_forward(eviction_policy):
    # A prefill graph runs the spanning forward's KDA layers at their eager
    # breaks over the whole bucket: the real rows and every state match the
    # unpadded run, and the padded rows are zero.
    params = _layer_params(41)
    streams = _token_streams(42, PROMPT)
    tokens = list(range(PROMPT))
    padded = _Server(params, in_forward=True, eviction_policy=eviction_policy)
    _, spanning = _prompt(padded, "x", tokens, streams, bucket=BUDGET)
    exact = _Server(params, in_forward=True, eviction_policy=eviction_policy)
    _, unpadded = _prompt(exact, "x", tokens, streams)
    assert spanning[:3] == unpadded[:3] == (BUDGET, PROMPT, [BOUNDARY - BUDGET])

    real = PROMPT - BUDGET
    for layer in LAYERS:
        assert spanning[4][layer].shape[0] == BUDGET
        assert torch.equal(spanning[4][layer][:real], unpadded[4][layer])
        assert not spanning[4][layer][real:].any()
    for slot in (STATE_CHECKPOINT_SLOT, STATE_LIVE_SLOT):
        expected = exact.states(unpadded[3], slot)
        for key, state in padded.states(spanning[3], slot).items():
            assert torch.equal(state, expected[key]), (slot, key)


@requires_cuda
@pytest.mark.parametrize("heads", [HEADS, 96])
def test_the_spanning_forward_keeps_the_host_ahead(monkeypatch, eviction_policy, heads):
    # Around its scans the spanning forward stages its checkpoint inputs
    # without a host sync: one per layer would stall the forward thread.
    scan = kda_backend.kda_paged_prefill

    def unchecked_scan(*args, **kwargs):
        mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode(0)
        try:
            return scan(*args, **kwargs)
        finally:
            torch.cuda.set_sync_debug_mode(mode)

    monkeypatch.setattr(kda_backend, "kda_paged_prefill", unchecked_scan)
    server = _Server(
        _layer_params(51, heads=heads),
        in_forward=True,
        eviction_policy=eviction_policy,
        heads=heads,
    )
    streams = _token_streams(52, PROMPT, heads=heads)
    server.submit("x", list(range(PROMPT)))
    server.prefill(streams)
    forward = server.forward

    def checked_forward(*args, **kwargs):
        torch.cuda.set_sync_debug_mode("error")
        try:
            return forward(*args, **kwargs)
        finally:
            torch.cuda.set_sync_debug_mode(0)

    monkeypatch.setattr(server, "forward", checked_forward)
    assert server.prefill(streams)[2] == [BOUNDARY - BUDGET]


@requires_cuda
def test_startup_accepts_the_option_for_kda_state_groups(eviction_policy):
    server = _Server(
        _layer_params(31), in_forward=True, eviction_policy=eviction_policy
    )
    assert server.backend.stores_in_forward_state_checkpoints
    validate_state_checkpoint_in_forward(
        attn_backend=server.backend, kv_pool=server.pool
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
