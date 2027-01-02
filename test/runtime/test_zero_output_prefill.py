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

"""CPU orchestration contracts without importing CUDA-only model dependencies.

Load the production methods themselves, with explicit stand-ins only for
GPU collaborators. These tests do not validate model numerics or graph replay.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.types import DpForwardMetadata
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (
    BatchBlockTables,
)
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.logits_processor_output import (
    LogitsProcessorOutput as Output,
)
from tokenspeed.runtime.sampling.backends.base import CUDA_GRAPH_VARIANT_DEFAULT
from tokenspeed.runtime.sampling.sampling_batch_info import (
    SamplingBatchInfo,
    request_vocab_mask,
)

register_cuda_ci(est_time=10, suite="runtime-1gpu")

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = "python/tokenspeed/runtime/"


def load_symbol(path, name, *, owner=None, **bindings):
    tree = ast.parse((ROOT / path).read_text())
    body = tree.body
    if owner is not None:
        body = next(
            node
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == owner
        ).body
    node = next(node for node in body if getattr(node, "name", None) == name)
    if isinstance(node, ast.FunctionDef):
        node.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    scope = dict(
        __name__=__name__,
        torch=torch,
        dataclasses=dataclasses,
        ForwardOutputLayout=ForwardOutputLayout,
        **bindings,
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), scope)
    return scope[name]


@pytest.mark.parametrize(
    "lengths, expected",
    [([5], [4]), ([5, 3, 1], [4, 7, 8]), ([2**31 - 3, 2], [2**31 - 4, 2**31 - 2])],
)
def test_last_packed_token_rows_fit_int32(lengths, expected):
    last_rows = load_symbol(
        RUNTIME + "execution/model_executor.py", "_last_packed_token_rows"
    )
    torch.testing.assert_close(
        last_rows(torch.tensor(lengths, dtype=torch.int32)),
        torch.tensor(expected, dtype=torch.int32),
    )


class SharedBufferSampler:
    def __init__(self):
        self.tokens = torch.empty(32, dtype=torch.int32)
        self.lengths = torch.empty(8, dtype=torch.int32)
        self.logprobs = torch.empty(32)
        self.calls = []

    def sample(self, output, info):
        self.calls.append(("sample", info))
        n = output.next_token_logits.shape[0]
        self.tokens[:n] = output.next_token_logits.argmax(-1)
        self.lengths[:n] = 1
        self.logprobs[:n] = -torch.arange(1, n + 1)
        output.next_token_logprobs = self.logprobs[:n]
        return self.tokens[:n], self.lengths[:n]

    def verify(self, output, info, candidates, *, tree):
        assert tree is None
        self.calls.append(("verify", info))
        n, width = candidates.shape
        self.tokens[: n * width] = output.next_token_logits.argmax(-1)
        self.lengths[:n] = width
        self.logprobs[: n * width] = -10 - torch.arange(n * width)
        output.next_token_logprobs = self.logprobs[: n * width]
        return self.tokens[: n * width], self.lengths[:n]


@pytest.mark.parametrize(
    "p,e,d,width,with_mask",
    [
        (1, 2, 1, 1, True),
        (1, 2, 2, 3, True),
        (0, 1, 1, 3, True),
        (0, 1, 0, 3, True),
        (1, 2, 0, 1, True),
        (2, 3, 2, 3, True),
        (2, 2, 2, 1, False),
        (2, 2, 2, 3, False),
        (1, 1, 1, 2, True),
        (2, 2, 2, 3, True),
    ],
)
def test_sampling_preserves_request_parameters_and_shared_outputs(
    p, e, d, width, with_mask
):
    from tokenspeed.runtime.layers.logits_processor_output import DeferredLogitsOutput

    sample = load_symbol(
        RUNTIME + "execution/model_executor.py",
        "_sample_and_verify",
        owner="ModelExecutor",
        LogitsProcessorOutput=Output,
        _materialize_deferred_logits=load_symbol(
            RUNTIME + "execution/model_executor.py",
            "_materialize_deferred_logits",
            DeferredLogitsOutput=DeferredLogitsOutput,
            NanGuard=NanGuard,
        ),
        _sampling_info_for_requests=load_symbol(
            RUNTIME + "execution/model_executor.py",
            "_sampling_info_for_requests",
            request_vocab_mask=request_vocab_mask,
        ),
    )
    backend = SharedBufferSampler()
    input_lengths = torch.tensor([5, 9, 2, 7, 3], dtype=torch.int32)[: e + d]
    executor = SimpleNamespace(
        tree_spec=None,
        sampling_backend=backend,
        _finish_decode_verify=lambda tokens, lengths, *args: lengths,
        input_buffers=SimpleNamespace(input_lengths_buf=input_lengths),
    )
    ctx = SimpleNamespace(
        bs=e + d,
        num_extends=e,
        decode_input_ids=None,
        decode_query_indptr=None,
        output_layout=ForwardOutputLayout(e, p, d, width),
        sampled_top_k=0,
    )
    pool_indices = torch.tensor([17, 3, 11, 5, 13])[: e + d]
    cache_lengths = torch.arange(32)
    info = SamplingBatchInfo(
        req_pool_indices=pool_indices,
        temperatures=torch.arange(e + d).float() + 0.5,
        top_ks=torch.arange(e + d) + 10,
        valid_cache_lengths=cache_lengths,
        extend_lengths=input_lengths[:e],
        batch_row_offset=7,
        vocab_mask=torch.arange((e + d) * width)[:, None] if with_mask else None,
    )
    logits = torch.full((p + d * width, 32), -10.0)
    if logits.shape[0]:
        logits[torch.arange(logits.shape[0]), torch.arange(logits.shape[0]) + 1] = 10
    output = Output(logits)
    tokens, lengths = sample(
        executor, output, info, ctx, torch.zeros(d, width, dtype=torch.int32)
    )
    assert tokens.tolist() == list(range(1, p + d * width + 1))
    assert lengths.tolist() == [1] * p + [0] * (e - p) + [width] * d
    assert [kind for kind, _ in backend.calls] == (["sample"] if p else []) + (
        ["verify"] if d else []
    )
    for kind, subset in backend.calls:
        if kind == "sample":
            assert subset.req_pool_indices.tolist() == pool_indices[:p].tolist()
            assert subset.temperatures.tolist() == [i + 0.5 for i in range(p)]
            assert subset.top_ks.tolist() == list(range(10, 10 + p))
            assert subset.batch_row_offset == 7
            if with_mask:
                expected_mask = list(range(0, p * width, width))
                assert subset.vocab_mask[:, 0].tolist() == expected_mask
        else:
            assert subset.req_pool_indices.tolist() == pool_indices[e:].tolist()
            assert subset.temperatures.tolist() == [i + 0.5 for i in range(e, e + d)]
            assert subset.top_ks.tolist() == list(range(10 + e, 10 + e + d))
            assert subset.batch_row_offset == 7 + e
            if with_mask:
                mask_start = e * width
                assert subset.vocab_mask[:, 0].tolist() == list(
                    range(mask_start, (e + d) * width)
                )
        # Both slices retain the original frontier, including across open
        # prefill rows that emit no logits. The sampler derives offsets later.
        assert subset.valid_cache_lengths is cache_lengths
        if kind == "sample":
            assert torch.equal(subset.extend_lengths, input_lengths[:p])
        else:
            assert subset.extend_lengths is None
        if not with_mask:
            assert subset.vocab_mask is None
    if p or d:
        assert output.next_token_logprobs.tolist() == (
            [-float(i) for i in range(1, p + 1)]
            + [-float(10 + i) for i in range(d * width)]
        )


def test_nan_and_oov_map_to_original_decode_rows():
    ctx = SimpleNamespace(
        bs=3,
        num_extends=2,
        output_layout=ForwardOutputLayout(2, 1, 1, 2),
        decode_query_indptr=None,
    )
    guard = NanGuard(3, "cpu")
    logits = torch.zeros(3, 16)
    logits[2, 3] = float("nan")
    guard.audit_logits(Output(logits), ctx)
    assert guard.flags.tolist() == [0, 0, 1]
    guard.reset(3)
    guard.merge_oov(torch.tensor([19, 2, 3]), ctx, 16)
    assert guard.flags.tolist() == [1, 0, 0]


def test_dspark_anchors_do_not_read_or_write_incomplete_prefill():
    anchors = load_symbol(
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsv41/__init__.py",
        "dspark_anchors",
    )
    next_tokens = torch.full((3, 3), -7, dtype=torch.int32)
    starts = torch.empty(1, dtype=torch.int64)
    anchors(
        torch.tensor([11, 21, 22, 23]),
        torch.tensor([1, 0, 2]),
        torch.tensor([50, 51, 52]),
        2,
        3,
        next_tokens,
        starts,
        num_prefill_outputs=1,
        decode_query_indptr=None,
    )
    assert next_tokens.tolist() == [[11] * 3, [-7] * 3, [22] * 3]
    assert starts.tolist() == [51]


@pytest.mark.parametrize("width", [1, 3])
def test_cache_progress_is_independent_of_generated_tokens(width):
    from dataclasses import dataclass

    advance = load_symbol(
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/accepted_frontier.py",
        "_advance_accepted_frontier_torch",
    )
    next_inputs_cls = load_symbol(
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/accepted_frontier.py",
        "FrontierNextInputs",
        dataclass=dataclass,
    )
    update = load_symbol(
        RUNTIME + "execution/model_executor.py",
        "_update_runtime_state",
        owner="ModelExecutor",
        advance_accepted_frontier=advance,
        FrontierNextInputs=next_inputs_cls,
    )
    states = SimpleNamespace(
        future_input_map=torch.full((6, width), 77, dtype=torch.int32),
        valid_cache_lengths=torch.zeros(6, dtype=torch.int32),
        ngram_accepted_tokens=None,
    )
    buffers = SimpleNamespace(
        state_write_padding_pool_index=0,
        ngram_previous_tokens_buf=None,
        ngram_token_mask_buf=None,
    )
    executor = SimpleNamespace(
        tree_spec=None,
        drafter=None,
        _pp_is_last_stage=True,
        runtime_states=states,
        input_buffers=buffers,
    )
    update(
        executor,
        torch.tensor([4, 2, 5, 1]),
        torch.tensor([11] + [21, 22, 23][:width] + [31, 32, 33][:width]),
        torch.tensor([1, 0, min(2, width), 1]),
        torch.tensor([128, 128, width, width]),
        2,
        output_layout=ForwardOutputLayout(2, 1, 2, width),
    )
    assert states.valid_cache_lengths.tolist() == [0, 1, 128, 0, 128, min(2, width)]
    assert states.future_input_map.tolist() == [
        [77] * width,
        [31, 32, 33][:width],
        [77] * width,
        [77] * width,
        [11] + [77] * (width - 1),
        [21, 22, 23][:width],
    ]


@pytest.mark.parametrize(
    ("num_extends", "prefill_outputs", "decode_width"),
    ((0, 0, 4), (2, 1, 4), (2, 1, 1)),
)
def test_mid_pp_update_runtime_state_skips_next_inputs(
    num_extends: int, prefill_outputs: int, decode_width: int
):
    """Non-last PP stages emit placeholder outputs (bs,) and must advance
    valid_cache_lengths without failing FrontierNextInputs shape validation."""
    from dataclasses import dataclass

    advance = load_symbol(
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/accepted_frontier.py",
        "_advance_accepted_frontier_torch",
    )
    next_inputs_cls = load_symbol(
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/metadata/accepted_frontier.py",
        "FrontierNextInputs",
        dataclass=dataclass,
    )
    update = load_symbol(
        RUNTIME + "execution/model_executor.py",
        "_update_runtime_state",
        owner="ModelExecutor",
        advance_accepted_frontier=advance,
        FrontierNextInputs=next_inputs_cls,
    )
    bs = 4
    states = SimpleNamespace(
        future_input_map=torch.full((6, decode_width), 77, dtype=torch.int32),
        valid_cache_lengths=torch.zeros(6, dtype=torch.int32),
        ngram_accepted_tokens=None,
    )
    buffers = SimpleNamespace(
        state_write_padding_pool_index=0,
        ngram_previous_tokens_buf=None,
        ngram_token_mask_buf=None,
    )
    executor = SimpleNamespace(
        tree_spec=None,
        drafter=None,
        _pp_is_last_stage=False,
        runtime_states=states,
        input_buffers=buffers,
    )
    update(
        executor,
        torch.tensor([4, 2, 5, 1]),
        torch.zeros(bs, dtype=torch.int32),
        torch.ones(bs, dtype=torch.int32),
        torch.tensor([8, 8, decode_width, decode_width], dtype=torch.int32),
        num_extends,
        output_layout=ForwardOutputLayout(
            num_extends, prefill_outputs, bs - num_extends, decode_width
        ),
    )
    expected_valid = [0, 1, 8 if num_extends else 1, 0, 8 if num_extends else 1, 1]
    assert states.valid_cache_lengths.tolist() == expected_valid
    assert (states.future_input_map == 77).all()


def test_zero_rows_return_before_lm_head_and_retain_empty_taps():
    metadata = LogitsMetadata(
        forward_mode=ForwardMode.EXTEND,
        query_shard=None,
        logits_rows_selected=True,
        capture_hidden_mode=CaptureHiddenMode.FULL,
    )
    # No LM-head method exists on this object; reaching it fails the test.
    # (A replicated head: LM-head TP peers under attention DP would still
    # join the row exchange with no rows.)
    output = LogitsProcessor.forward(
        SimpleNamespace(
            config=SimpleNamespace(vocab_size=32),
            _head_spans_dp=False,
            attn_tp_size=1,
            dp_lm_head_tp=False,
            _query_shard=lambda metadata: None,
        ),
        torch.arange(4),
        torch.empty(0, 8),
        None,
        metadata,
        [torch.empty(0, 8)] * 3,
    )
    assert output.next_token_logits.shape == (0, 32)
    assert output.hidden_states.shape == (0, 24)


def test_selected_logits_do_not_gather_original_input_indices():
    metadata = LogitsMetadata(
        forward_mode=ForwardMode.EXTEND,
        query_shard=None,
        logits_rows_selected=True,
        gather_ids=torch.tensor([127, 255, 256]),
    )
    hidden = torch.arange(16).view(2, 8).float()
    processor = SimpleNamespace(
        _head_spans_dp=False,
        _sampled_shard_start=None,
        _query_shard=lambda metadata: None,
        _resolve_logits_layout_plan=lambda *args: None,
        _get_logits=lambda h, *args, **kwargs: h,
        do_argmax=False,
    )
    output = LogitsProcessor.forward(
        processor, torch.arange(257), hidden, None, metadata
    )
    assert output.next_token_logits is hidden


def test_zero_decoder_attention_still_runs_the_global_producer():
    positions = torch.arange(4)
    requests = torch.zeros(4, dtype=torch.int64)
    full = SimpleNamespace(positions=positions, request_indices=requests)
    empty = SimpleNamespace(positions=positions[:0], request_indices=requests[:0])
    plan = SimpleNamespace(
        source=full,
        query=empty,
        keep_rows=torch.empty(0, dtype=torch.int64),
        source_shard=None,
        query_shard=None,
    )
    path = RUNTIME + "models/deepseek_v41.py"
    owner = "DeepseekV41Attention"
    backend = SimpleNamespace(can_stage_attention=lambda ctx: False)
    writes = []

    class CPUAttention:
        n_local_heads, head_dim = 1, 8
        layer_id = ced_decoder_start = 20
        fused_q_weight = None
        forward = load_symbol(
            path,
            "forward",
            owner=owner,
            DeepseekV41AttentionBackend=type(backend),
            is_breakable_capture_active=lambda: False,
        )
        _splits_prefill_attention = load_symbol(
            path,
            "_splits_prefill_attention",
            owner=owner,
            is_breakable_capture_active=lambda: False,
        )
        _uses_fused_attention = load_symbol(path, "_uses_fused_attention", owner=owner)
        _attention = load_symbol(
            path,
            "_attention",
            owner=owner,
            _row_plan=lambda *args: plan,
            current_forward_ctx=lambda: None,
        )

        def _write_global_kv(self, hidden, *args, **kwargs):
            writes.append(hidden.clone())

    hidden = torch.randn(4, 8)
    output = CPUAttention().forward(
        positions,
        hidden,
        SimpleNamespace(attn_backend=backend, forward_mode=object()),
        reduce_output=True,
    )
    assert output.shape == (0, 8)
    torch.testing.assert_close(writes[0], hidden)
    assert len(writes) == 1


def test_zero_decoder_skips_layers_and_normalization():
    forward = load_symbol(
        RUNTIME + "models/deepseek_v41.py", "decoder_forward", owner="DeepseekV41Model"
    )
    model = SimpleNamespace(
        ced_decoder_start=20,
        dspark_capture_layers=(19, 20, 39),
        mapping=SimpleNamespace(attn=SimpleNamespace(has_dp=False)),
        _prepare_prefill_stage=lambda ctx, rows, *, decoder: None,
    )
    state = SimpleNamespace(
        rows=0,
        hidden=torch.empty(0, 4, 8),
        pre_mix=torch.empty(0, 4),
        captured=[torch.empty(0, 8)] * 2,
    )
    hidden, captures = forward(model, state, SimpleNamespace(query_shard=None))
    assert hidden.shape == (0, 8)
    assert [t.shape for t in captures] == [(0, 8)] * 3


@pytest.mark.parametrize("decode", [False, True])
def test_identity_sampling_keeps_backend_buffer_aliases(decode):
    sample = load_symbol(
        RUNTIME + "execution/model_executor.py",
        "_sample_and_verify",
        owner="ModelExecutor",
        LogitsProcessorOutput=Output,
    )
    backend = SharedBufferSampler()
    executor = SimpleNamespace(
        tree_spec=None,
        sampling_backend=backend,
        _finish_decode_verify=lambda tokens, lengths, *args: lengths,
        input_buffers=SimpleNamespace(
            input_lengths_buf=torch.ones(2, dtype=torch.int32)
        ),
    )
    info = SamplingBatchInfo(req_pool_indices=torch.tensor([3, 7]))
    ctx = SimpleNamespace(
        bs=2,
        num_extends=0 if decode else 2,
        decode_input_ids=None,
        decode_query_indptr=None,
        output_layout=(
            ForwardOutputLayout(0, 0, 2, 1)
            if decode
            else ForwardOutputLayout(2, 2, 0, 1)
        ),
        sampled_top_k=0,
    )
    tokens, lengths = sample(
        executor, Output(torch.eye(2)), info, ctx, torch.zeros(2, 1, dtype=torch.int32)
    )
    assert tokens.data_ptr() == backend.tokens.data_ptr()
    assert lengths.data_ptr() == backend.lengths.data_ptr()
    assert backend.calls[0][1] is info
    assert tokens.tolist() == [0, 1]


def test_idle_graph_grammar_adds_an_identity_batch():
    from contextlib import nullcontext

    added = []
    grammar = SimpleNamespace(add_batch=lambda **kwargs: added.append(kwargs))
    idle = load_symbol(
        RUNTIME + "execution/model_executor.py",
        "execute_idle_forward",
        owner="ModelExecutor",
        ForwardMode=SimpleNamespace(DECODE=0),
        ForwardContext=SimpleNamespace,
        SamplingBatchInfo=SimpleNamespace,
        nvtx_range=lambda *args, **kwargs: nullcontext(),
    )

    class Step:
        def __init__(self):
            self.called = False

        def can_run(self, **kwargs):
            return True

        def padded_bs(self, **kwargs):
            return 1

        def __call__(self, **kwargs):
            self.called = True

    step = Step()
    buffers = SimpleNamespace(
        req_pool_indices_buf=torch.zeros(1),
        fill_dummy_decode_buffers=lambda **kwargs: None,
    )
    for name in (
        "extend_prefix_lens_buf",
        "extend_prefix_lens_cpu",
        "extend_seq_lens_buf",
        "extend_seq_lens_cpu",
        "extend_replay_lens_cpu",
        "extend_prompt_lens_cpu",
    ):
        setattr(buffers, name, torch.zeros(1))
    executor = SimpleNamespace(
        tree_spec=None,
        attn_backend=None,
        token_to_kv_pool=None,
        input_buffers=buffers,
        runtime_states=SimpleNamespace(
            valid_cache_lengths=torch.zeros(1),
            input_vocab_size=32,
            vocab_size=32,
        ),
        device="cpu",
        default_stream=None,
        execution_stream=SimpleNamespace(wait_stream=lambda stream: None),
        device_module=SimpleNamespace(stream=lambda stream: nullcontext()),
        forward_step=step,
        config=SimpleNamespace(output_length=1),
        capturable_grammar=grammar,
        _invalidate_steady_decode_state=lambda: None,
        _in_graph_decode_refresh_enabled=False,
    )
    idle(
        executor,
        DpForwardMetadata.from_ranks(
            global_num_tokens=[0, 1],
            global_batch_size=[0, 1],
            global_num_extends=[0, 0],
            need_idle_forward=True,
            prompt_logprob_ranks=frozenset(),
        ),
    )
    assert step.called
    # The captured host node pops one batch per replay.
    assert added == [
        dict(
            grammars=[None],
            bs=1,
            has_candidates=False,
            output_layout=ForwardOutputLayout(0, 0, 1, 1),
        )
    ]


@pytest.mark.parametrize("proposes_on_prefill", [False, True])
def test_drafter_future_inputs_keep_original_request_rows(proposes_on_prefill):
    import contextlib

    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.execution.types import ForwardLogprobs
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    forward = load_symbol(
        RUNTIME + "execution/model_executor.py",
        "_forward_step",
        owner="ModelExecutor",
        contextlib=contextlib,
        ForwardLogprobs=ForwardLogprobs,
        drafter_accept_lengths=load_symbol(
            RUNTIME + "execution/model_executor.py", "drafter_accept_lengths"
        ),
    )
    states = RuntimeStates(5, 64, 64, 3, "cpu")
    states.future_input_map.fill_(77)
    draft_tokens = torch.tensor(
        [[11, 12, 13], [-99, -99, -99], [21, 22, 23], [31, 32, 33]]
    )
    tokens = torch.tensor([11, 21, 22, 23, 31, 32, 33])
    lengths = torch.tensor([1, 0, 2, 1])

    class Executor(SimpleNamespace):
        _prepare_and_run_target = load_symbol(
            RUNTIME + "execution/model_executor.py",
            "_prepare_and_run_target",
            owner="ModelExecutor",
        )

    executor = Executor(
        tree_spec=None,
        capturable_grammar=None,
        dspark_context_producer=None,
        forward_step=SimpleNamespace(draft_overlap=None),
        attn_backend=CachePoolBinding(),
        device_module=SimpleNamespace(current_stream=lambda: None),
        drafter=SimpleNamespace(
            proposes_on_prefill=proposes_on_prefill,
            prepare_target_forward=lambda ctx: None,
            target_forward_context=lambda ctx: contextlib.nullcontext(),
            target_forward_outputs=lambda ctx, logits_output: logits_output,
            rewrite_verify_outputs=lambda ctx, output_tokens, accept_lengths: None,
            run=lambda **kwargs: draft_tokens,
        ),
        config=SimpleNamespace(pp_size=1),
        nan_guard=NanGuard(4, "cpu"),
        runtime_states=states,
        input_buffers=SimpleNamespace(
            state_write_req_pool_indices_buf=torch.tensor([4, 2, 5, 1]),
            req_pool_indices_buf=torch.tensor([4, 2, 5, 1]),
            input_lengths_buf=torch.tensor([1, 1, 3, 3], dtype=torch.int32),
        ),
        _run_target_forward=lambda ctx: Output(torch.zeros(7, 64)),
        _decode_candidates=lambda ctx: None,
        _run_sampling=lambda *args: (tokens, lengths),
        _record_draft_final_cache_step=lambda num_extends: None,
        _gather_decode_ids_in_forward=False,
        _update_runtime_state_in_forward=False,
        _in_graph_decode_refresh_enabled=False,
        _wait_d2h_done=lambda: None,
    )
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.MIXED,
        bs=4,
        num_extends=2,
        output_layout=ForwardOutputLayout(2, 1, 2, 3),
        in_graph_decode_refresh=False,
        adaptive_verify_layout=None,
        decode_query_indptr=None,
        graph_state_commit=None,
        input_logprob_rows=None,
    )
    forward(executor, 4, ctx, None)
    assert states.future_input_map.tolist() == [
        [77, 77, 77],
        [31, 32, 33],
        [77, 77, 77],
        [77, 77, 77],
        [11, 12, 13],
        [21, 22, 23],
    ]
    # Only a proposing prefill publishes candidates alongside its anchor.
    # The unfinished chunk in slot 2 never publishes a window.
    drafted = states.spec_candidates_ready.nonzero().flatten().tolist()
    assert drafted == ([1, 4, 5] if proposes_on_prefill else [1, 5])


@pytest.mark.parametrize(
    "prefixes,counts,replays,targets,decodes,expected_requests",
    [
        ([0, 0], [4, 4], [0, 0], [4, 12], 1, [0, 2, 2]),
        ([4, 4], [4, 4], [4, 0], [8, 16], 1, [0, 2, 2]),
        ([4, 8], [4, 4], [4, 4], [8, 12], 1, [0, 1, 2, 2]),
        ([0], [4], [0], [12], 0, []),
    ],
)
def test_layout_and_decoder_metadata_agree_on_current_prefill_target(
    prefixes, counts, replays, targets, decodes, expected_requests
):
    from typing import NamedTuple

    path = RUNTIME + "layers/attention/backends/specific/deepseek_v41.py"
    bindings = {
        "ForwardMode": SimpleNamespace(MIXED=object()),
        "V41_GROUP_GEOMETRY": {},
        "V41_SWA_GROUP_ID": "swa",
        "reject_query_shard": lambda plan, name: None,
    }
    for name in (
        "V41PrefillSpan",
        "V41CompressorPlan",
        "V41Metadata",
        "V41DecoderView",
    ):
        bindings[name] = load_symbol(
            path, name, NamedTuple=NamedTuple, dataclass=dataclasses.dataclass
        )
    initialize = load_symbol(
        path, "init_forward_metadata", owner="DeepseekV41AttentionBackend", **bindings
    )
    build = load_symbol(
        path, "_build_decoder_view", owner="DeepseekV41AttentionBackend", **bindings
    )
    backend = SimpleNamespace(
        device="cpu",
        kvp_size=1,
        _local_decode_selections={},
        spec_num_tokens=2,
        spec=SimpleNamespace(sliding_window_tokens=2, max_query_tokens=32),
        _swa_plans={},
        _sharded_swa_plans={},
        _prefill_layouts={},
        _prefill_kv_batch=None,
        _prepared_selections={},
        _prepared_swa_writes={},
        _decode_schedules={},
        _index_geometry={},
        _index_history={},
        _prefill_indices={},
        sparse_topk={},
        _check_tables=lambda *args: None,
        _upload_int64=lambda values: torch.tensor(values, dtype=torch.int64),
        _prepare_compressor=lambda meta: None,
        _refresh_decode_window=lambda meta: None,
        cache_slots=lambda group, positions, *args: torch.zeros_like(positions),
    )
    paged = load_symbol(
        path, "_uses_paged_prefill_history", owner="DeepseekV41AttentionBackend"
    )
    backend._uses_paged_prefill_history = lambda *args: paged(backend, *args)
    backend._build_decoder_view = lambda *args: build(backend, *args)
    e = len(counts)
    bs = e + decodes
    initialize(
        backend,
        bs,
        e,
        torch.arange(bs),
        torch.tensor(targets + [8] * decodes),
        SimpleNamespace(is_decode=lambda: False),
        block_tables={},
        extend_seq_lens=torch.tensor(counts),
        extend_seq_lens_cpu=torch.tensor(counts),
        extend_prefix_lens=torch.tensor(prefixes),
        extend_prefix_lens_cpu=torch.tensor(prefixes),
        extend_replay_lens_cpu=torch.tensor(replays),
        extend_prompt_lens_cpu=torch.tensor(targets),
        extend_with_prefix=any(prefixes),
        query_shard=None,
    )
    layout = ForwardOutputLayout.from_prefill(
        prefix_lengths=prefixes,
        input_lengths=counts,
        prompt_lengths=targets,
        num_decodes=decodes,
        decode_width=2,
    )
    view = backend._decoder_view
    assert view.metadata.request_indices[view.logits_rows].tolist() == expected_requests
    assert [
        i for i in range(bs) for _ in range(layout.output_width(i))
    ] == expected_requests


@pytest.mark.parametrize("prefix,count", [(0, 19), (256, 128), (256, 129), (256, 8192)])
@pytest.mark.parametrize("decode_rows", [0, 2])
def test_decoder_swa_excludes_history_before_its_retained_window(
    prefix, count, decode_rows
):
    from typing import NamedTuple

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    path = RUNTIME + "layers/attention/backends/specific/deepseek_v41.py"
    bindings = {"V41_SWA_GROUP_ID": "swa", "V41_WINDOW_SIZE": 128}
    for name in (
        "V41Metadata",
        "V41PrefillSpan",
        "V41DecoderView",
        "V41PrefillRequestPlan",
        "V41SWAQueryPlan",
        "V41SWAWorkspaceRows",
    ):
        bindings[name] = load_symbol(
            path, name, NamedTuple=NamedTuple, dataclass=dataclasses.dataclass
        )
    methods = {
        name: load_symbol(path, name, owner="DeepseekV41AttentionBackend", **bindings)
        for name in (
            "_build_decoder_view",
            "_window",
            "_swa_query_plan",
            "_canonical_workspace_rows",
        )
    }
    positions = torch.cat(
        (torch.arange(prefix, prefix + count), torch.arange(decode_rows))
    )
    requests = torch.cat(
        (
            torch.zeros(count, dtype=torch.int64),
            torch.ones(decode_rows, dtype=torch.int64),
        )
    )
    metadata = bindings["V41Metadata"](
        {},
        positions,
        requests,
        torch.arange(1 + bool(decode_rows)),
        torch.tensor([prefix + count] + ([decode_rows] if decode_rows else [])),
        1,
        torch.arange(count + decode_rows),
        None,
        None,
        SimpleNamespace(window=lambda *args: None),
        None,
    )
    prefill = dataclasses.replace(
        metadata, positions=positions[:count], request_indices=requests[:count]
    )
    backend = SimpleNamespace(
        device="cpu",
        spec=SimpleNamespace(compress_ratios=(0, 1, 2)),
        cache_pool=SimpleNamespace(
            arena=SimpleNamespace(
                memory_saver_adapter=TorchMemorySaverAdapter.create(False, device="cpu")
            )
        ),
        forward_prefill_metadata=prefill,
        _prefill_spans=(
            bindings["V41PrefillSpan"](0, 0, prefix, count, max(0, prefix - 127)),
        ),
        _decoder_view=None,
        _swa_plans={},
        query_metadata=lambda mode: metadata,
        _upload_int64=lambda values: torch.tensor(values, dtype=torch.int64),
        cache_slots=lambda group, positions, requests, mode: positions,
    )
    backend._window = lambda *args: methods["_window"](backend, *args)
    mode = object()
    view = methods["_build_decoder_view"](
        backend,
        metadata,
        [True],
        [min(count, 128)],
        count <= 128 and prefix == 0,
        None,
        mode,
    )
    backend._decoder_view = view
    plan = methods["_swa_query_plan"](
        backend,
        view.prefill.positions,
        view.prefill.request_indices,
        mode,
        query_shard=None,
    )
    request = plan.requests[0]
    # Even an unchanged row set must not inherit the encoder's older SWA keys.
    assert request.prefix_slots.numel() == 0
    batch = methods["_canonical_workspace_rows"](
        backend,
        [(request, 0, request.rows, 0)],
        plan.request_indices,
        plan.positions,
        paged_global=True,
    )
    for ratio in (1, 2):
        assert batch.history_spans[ratio].tolist() == [
            [0, 0, (prefix + count) // ratio]
        ]
    indices = batch.swa_indices
    assert indices[0][indices[0] >= 0].tolist() == [0]
    assert indices[-1][indices[-1] >= 0].tolist() == list(range(min(count, 128)))
    if decode_rows:
        assert (
            view.metadata.request_indices[-decode_rows:].tolist() == [1] * decode_rows
        )


@pytest.mark.parametrize("live_bs", [0, 2, 4])
def test_graph_padding_restores_live_output_layout(live_bs):
    from contextlib import nullcontext

    captured_graph = load_symbol(
        RUNTIME + "execution/forward_step.py", "CapturedDecodeGraph"
    )
    run = load_symbol(
        RUNTIME + "execution/forward_step.py",
        "__call__",
        owner="ForwardStepRunner",
        nullcontext=nullcontext,
        BatchBlockTables=BatchBlockTables,
        live_graph_outputs=load_symbol(
            RUNTIME + "execution/forward_step.py", "live_graph_outputs"
        ),
        nvtx_range=lambda *args, **kwargs: nullcontext(),
    )
    pad_graph_inputs = load_symbol(
        RUNTIME + "execution/forward_step.py",
        "_pad_graph_inputs",
        owner="ForwardStepRunner",
    )
    set_mega_moe_live = load_symbol(
        RUNTIME + "execution/forward_step.py",
        "_set_mega_moe_live_requests",
        owner="ForwardStepRunner",
    )
    width, padded_bs = 3, 4
    live_layout = ForwardOutputLayout(0, 0, live_bs, width)
    ctx = SimpleNamespace(
        bs=live_bs,
        num_extends=0,
        output_layout=live_layout,
        forward_mode=SimpleNamespace(is_decode=lambda: True, is_idle=lambda: False),
    )
    observed = []
    accepted_lengths = []
    metadata_inputs = []
    req_pool_indices = torch.arange(7, 7 + padded_bs)
    seq_lens = torch.tensor([13, 29, 41, 54], dtype=torch.int32)

    def prepare_metadata(padded_bs, actual_bs, indices, lengths, **kwargs):
        metadata_inputs.append((indices, lengths))

    # MegaMoE's (live, padded) request counts, (1, 1) outside a padded replay.
    live_requests = torch.ones(2, dtype=torch.int32)
    runner = SimpleNamespace(
        _can_use_graph=lambda *args: True,
        _padded_bs=lambda *args: padded_bs,
        _prepare_request_token_history_graph_inputs=lambda **kwargs: None,
        _prepare_decode_metadata=prepare_metadata,
        _cuda_graph_key=lambda bs, *, verify_layout=None: (
            CUDA_GRAPH_VARIANT_DEFAULT,
            bs,
        ),
        _graph_debug=False,
        in_graph_decode_refresh_enabled=False,
        _published_group_ids=frozenset(),
        _last_validated_block_tables=None,
        _expert_load_rows=None,
        moe_source_rows=(),
        _mega_moe_live_requests=live_requests,
        _mega_moe_live_state=(1, 1),
        decode_padding_slot=21,
        device="cuda",
        config=SimpleNamespace(
            spec_algo="DFLASH", max_req_pool_size=21, spec_draft_tree=False
        ),
        runtime_states=None,
        attn_backend=SimpleNamespace(
            arm_async_decode_prep=lambda: None,
            wait_pending_decode_prep=lambda: None,
            commit_state_after_acceptance=lambda lengths, **kwargs: accepted_lengths.append(
                lengths.clone()
            ),
        ),
        max_tokens_per_req=width,
        drafter=None,
        deepep_adapter=SimpleNamespace(replay=lambda: None),
        token_to_kv_pool=SimpleNamespace(arena=SimpleNamespace(cache_group_specs=[])),
        input_buffers=SimpleNamespace(
            req_pool_indices_buf=req_pool_indices,
            seq_lens_buf=seq_lens,
            decode_padding_matches=lambda *args: False,
        ),
        graphs={
            (CUDA_GRAPH_VARIANT_DEFAULT, padded_bs): captured_graph(
                graph=SimpleNamespace(
                    replay=lambda: observed.append(
                        (ctx.bs, ctx.output_layout, live_requests.tolist())
                    )
                ),
                outputs=(
                    torch.arange(padded_bs * width),
                    torch.ones(padded_bs),
                    None,
                    None,
                    None,
                ),
                state_commit=None,
            )
        },
    )
    runner._pad_graph_inputs = pad_graph_inputs.__get__(runner)
    runner._set_mega_moe_live_requests = set_mega_moe_live.__get__(runner)
    empty = torch.empty(0, dtype=torch.int32)
    tokens, lengths, _, _, _ = run(
        runner,
        live_bs,
        ctx,
        None,
        extend_with_prefix=False,
        extend_prefix_lens=empty,
        extend_prefix_lens_cpu=empty,
        extend_seq_lens=empty,
        extend_seq_lens_cpu=empty,
        extend_replay_lens_cpu=empty,
        extend_prompt_lens_cpu=empty,
        block_tables_cpu={},
        settle=lambda: None,
    )
    # A padded replay routes only the live requests' MegaMoE rows; an unpadded
    # one routes every row. Padded state persists across consecutive replays and
    # restores to (1, 1) on reset / non-padded transitions.
    counts = [live_bs, padded_bs] if live_bs < padded_bs else [1, 1]
    assert observed == [
        (padded_bs, ForwardOutputLayout(0, 0, padded_bs, width), counts)
    ]
    assert live_requests.tolist() == counts
    runner._set_mega_moe_live_requests((1, 1))
    assert live_requests.tolist() == [1, 1]
    assert ctx.bs == live_bs
    assert ctx.output_layout is live_layout
    ((prepared_indices, prepared_lengths),) = metadata_inputs
    assert prepared_indices.data_ptr() == req_pool_indices.data_ptr()
    assert prepared_lengths.data_ptr() == seq_lens.data_ptr()
    assert prepared_indices.tolist() == list(range(7, 7 + live_bs)) + [21] * (
        padded_bs - live_bs
    )
    assert prepared_lengths.tolist() == [13, 29, 41, 54][:live_bs] + [1] * (
        padded_bs - live_bs
    )
    assert tokens.tolist() == list(range(live_bs * width))
    assert len(lengths) == live_bs
    assert len(accepted_lengths) == 1
    torch.testing.assert_close(accepted_lengths[0], lengths)
