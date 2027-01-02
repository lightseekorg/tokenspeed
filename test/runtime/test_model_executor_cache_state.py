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

from contextlib import contextmanager, nullcontext
from test.ci_system.ci_register import register_cuda_ci
from types import MethodType, SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter.base import BaseDrafter
from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import DeepseekV41DSpark
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

register_cuda_ci(est_time=10, suite="runtime-1gpu")


class _RuntimeStates:
    def __init__(self):
        self.valid_cache_lengths = torch.arange(20, dtype=torch.int32)

    def reset_states(self, req_pool_indices, prefix_lens):
        self.valid_cache_lengths[req_pool_indices] = prefix_lens


class _ExecutionStream:
    def wait_stream(self, _):
        return None


class _TracedStream:
    """A stream that records whom it waits for, with or without pending work."""

    def __init__(self, trace, *, idle):
        self._trace = trace
        self._idle = idle

    def query(self):
        return self._idle

    def wait_stream(self, stream):
        self._trace.append(("wait", self, stream))


def test_mixed_batch_resets_only_prefill_lengths(monkeypatch):
    executor = ModelExecutor.__new__(ModelExecutor)
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    executor.attn_backend = CachePoolBinding()
    executor.device = "cpu"
    executor.device_module = torch.cuda
    executor.default_stream = object()
    executor.execution_stream = _ExecutionStream()
    executor.runtime_states = _RuntimeStates()

    forward_op = SimpleNamespace(
        request_pool_indices=[2, 3, 4],
        extend_prefix_lens=[10],
        num_extends=lambda: 1,
    )

    torch_tensor = torch.tensor

    def tensor_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return torch_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", tensor_without_pinning)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    executor._reset_valid_cache_length(forward_op)

    assert executor.runtime_states.valid_cache_lengths[2].item() == 10
    assert executor.runtime_states.valid_cache_lengths[3].item() == 3
    assert executor.runtime_states.valid_cache_lengths[4].item() == 4


def test_remote_prefill_seeds_the_complete_prompt_length(monkeypatch):
    """A PD decode destination never runs the prompt, so no forward of its own
    can establish these lengths: they come from the prefill node's complete
    prompt, not from the local extend prefix."""
    executor = ModelExecutor.__new__(ModelExecutor)
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    executor.attn_backend = CachePoolBinding()
    executor.device = "cpu"
    executor.device_module = torch.cuda
    executor.default_stream = object()
    executor.execution_stream = _ExecutionStream()
    executor.runtime_states = _RuntimeStates()
    executor.drafter = None

    forward_op = SimpleNamespace(
        request_pool_indices=[7, 11, 13],
        prefill_lengths=[15, 17, 19],
        extend_prefix_lens=[0, 0],
        num_extends=lambda: 2,
    )

    torch_tensor = torch.tensor

    def tensor_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return torch_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", tensor_without_pinning)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    executor.reset_remote_prefill_cache_lengths(forward_op)

    assert executor.runtime_states.valid_cache_lengths[7].item() == 15
    assert executor.runtime_states.valid_cache_lengths[11].item() == 17
    # Only the extend rows are seeded; the third row is not part of this op.
    assert executor.runtime_states.valid_cache_lengths[13].item() == 13


def test_a_landing_clears_the_working_state_its_slot_kept(monkeypatch):
    """A slot's previous owner may leave working state the device never
    cleared (KDA's accepted records of a request ended on the host), and a
    retraction may fold a landed request before its first forward: the
    landing clears it, for its own rows only, on the execution stream."""
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    class _SlotCounts(CachePoolBinding):
        def __init__(self):
            super().__init__()
            self.counts = torch.arange(1, 21, dtype=torch.int32)
            self.streams = []

        def reset_request_workspace(self, request_slots, *, stream):
            self.streams.append(stream)
            self.counts[request_slots] = 0

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.attn_backend = _SlotCounts()
    executor.device = "cpu"
    executor.device_module = torch.cuda
    executor.default_stream = object()
    executor.execution_stream = _ExecutionStream()
    executor.runtime_states = _RuntimeStates()
    executor.drafter = None

    forward_op = SimpleNamespace(
        request_pool_indices=[7, 11, 13],
        prefill_lengths=[15, 17, 19],
        extend_prefix_lens=[0, 0],
        num_extends=lambda: 2,
    )

    torch_tensor = torch.tensor

    def tensor_without_pinning(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return torch_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", tensor_without_pinning)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    executor.reset_remote_prefill_cache_lengths(forward_op)

    counts = executor.attn_backend.counts
    assert counts[[7, 11]].tolist() == [0, 0]
    assert counts[13].item() == 14, "not landed by this op"
    assert executor.attn_backend.streams == [executor.execution_stream]


def test_remote_slot_preparation_orders_behind_the_default_stream(monkeypatch):
    """The slot a remote admission is granted may be the one a retraction in
    the same plan imaged: the snapshot store reads it on the write stream and
    fences the default stream, so the backend write must order behind that
    stream before anything of the slot changes."""
    trace = []

    class _Stream:
        def wait_stream(self, stream):
            trace.append(("wait", stream))

    class _Backend:
        needs_remote_cache_admissions = False

        def prepare_remote_cache_slots(self, slots):
            trace.append(("prepare", slots))

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device_module = torch.cuda
    executor.default_stream = "default"
    executor.execution_stream = _Stream()
    executor.attn_backend = _Backend()
    executor.draft_attn_backend = None
    monkeypatch.setattr(
        torch.cuda,
        "stream",
        lambda stream: (trace.append(("on", stream)), nullcontext())[1],
    )

    executor.prepare_remote_cache_slots([3, 5], remote_prefill=SimpleNamespace())

    assert trace == [
        ("wait", "default"),
        ("on", executor.execution_stream),
        ("prepare", [3, 5]),
    ]


def _draft_executor(events):
    class _Drafter(BaseDrafter):
        supports_pd_layerwise_finalization = True

        def prepare_target_forward(self, ctx):
            events.append("prepare-target")

        def rewrite_verify_outputs(self, ctx, output_tokens, accept_lengths):
            pass

        def run(self, *, accept_lengths, **_kwargs):
            events.extend(("draft-write-0", "draft-write-1", "draft-return"))
            # Echo the index lengths into the next round's candidate rows.
            return accept_lengths[:, None].expand(-1, self.spec_num_tokens)

    class _States(RuntimeStates):
        def mark_spec_candidates_drafted(self, req_pool_indices):
            assert self.future_input_map[req_pool_indices].tolist() == [[1, 1, 1, 1]]
            events.append("future-input")
            super().mark_spec_candidates_drafted(req_pool_indices)
            events.append("candidates-real")

    executor = ModelExecutor.__new__(ModelExecutor)
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    executor.attn_backend = CachePoolBinding()
    executor.device_module = SimpleNamespace(current_stream=lambda: None)
    executor.forward_step = SimpleNamespace(draft_overlap=None)
    executor.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.tensor([1]),
        state_write_req_pool_indices_buf=torch.tensor([1]),
    )
    executor.grammar_runtime = None
    executor.drafter = _Drafter(spec_num_tokens=4)
    executor.tree_spec = None
    executor.dspark_context_producer = None
    executor.config = SimpleNamespace(
        spec_algo="EAGLE3", pp_size=1, output_length=4, spec_num_tokens=4
    )
    executor.runtime_states = _States(1, 32, 32, 4, "cpu")
    executor._gather_decode_ids_in_forward = False
    executor._update_runtime_state_in_forward = False
    executor._d2h_done_event = None
    executor.nan_guard = SimpleNamespace(
        clear_flags=lambda: None,
        audit_logits=lambda *_args: None,
        merge_oov=lambda *_args: None,
    )
    executor._run_target_forward = lambda *_args: LogitsProcessorOutput(
        next_token_logits=torch.zeros((1, 32)),
    )
    executor._draft_final_step_counter = SimpleNamespace(
        record_cache=lambda: events.append("draft-final")
    )
    return executor


def test_draft_final_step_follows_the_complete_drafter_run():
    events = []
    executor = _draft_executor(events)
    executor._run_sampling = lambda *_args: (
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
    )
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=1,
        num_extends=1,
        output_layout=ForwardOutputLayout(1, 1, 0, 1),
        input_num_tokens=1,
        forward_mode=ForwardMode.EXTEND,
    )

    executor._forward_step(bs=1, ctx=ctx, sampling_info=object())

    assert executor.runtime_states.spec_candidates_ready.tolist() == [False, True]
    assert events == [
        "prepare-target",
        "draft-write-0",
        "draft-write-1",
        "draft-return",
        "future-input",
        "candidates-real",
        "draft-final",
    ]


def test_graph_commit_uses_stopped_lengths_and_joins_before_publication():
    events = []
    executor = _draft_executor(events)
    executor.input_buffers = SimpleNamespace(
        input_ids_buf=torch.arange(8),
        input_lengths_buf=torch.full((2,), 4, dtype=torch.int32),
        extend_prompt_lens_buf=torch.empty(0, dtype=torch.int32),
        req_pool_indices_buf=torch.arange(2),
        state_write_req_pool_indices_buf=torch.arange(2),
        state_write_padding_pool_index=2,
    )
    states = executor.runtime_states = RuntimeStates(2, 32, 32, 4, device="cpu")
    states.future_input_map.fill_(-1)
    # Both rows verify four tokens. The first already ended, and the second
    # ends at token 5 in [4, 5, 6, 7]. Let the real sampling epilogue cut them.
    states.stopped[0] = True
    states.stop_token_ids[1, 0] = 5
    executor.request_ends = torch.empty(2, dtype=torch.int32)
    executor.full_vocab_topk = None
    executor.sampling_backend = SimpleNamespace(
        config=SimpleNamespace(enable_output_cumulative_probs=False)
    )
    verified = torch.full((2,), 4, dtype=torch.int32)
    executor._sample_and_verify = lambda *_: (
        torch.arange(8, dtype=torch.int32),
        verified,
    )
    commits = []

    @contextmanager
    def commit(lengths):
        assert lengths is verified
        commits.append(lengths.tolist())
        assert "draft-write-0" not in events
        yield
        assert "draft-return" in events
        assert (states.future_input_map == -1).all()
        assert not states.spec_candidates_ready.any()

    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 2, 4),
        input_num_tokens=8,
        forward_mode=ForwardMode.DECODE,
        graph_state_commit=SimpleNamespace(during_draft=commit),
    )
    result = executor._forward_step(bs=2, ctx=ctx, sampling_info=object())

    assert commits == [[0, 2]]
    assert result[1].tolist() == [0, 2]
    assert states.stopped.tolist() == [True, True, False]
    assert states.future_input_map.tolist() == [[1] * 4, [2] * 4, [-1] * 4]
    assert states.spec_candidates_ready.tolist() == [True, True, False]


@pytest.mark.parametrize("form", ["logits", "vocab_shard", "token_ids"])
def test_packed_grammar_masks_follow_the_sampled_rows(form):
    """The executor packs grammar rows for as many rows as the target head
    returned, also when it left them vocab-sharded or as argmax ids."""
    executor = _draft_executor([])
    rows = 5
    logits = torch.zeros((rows, 32))
    outputs = {
        "logits": LogitsProcessorOutput(next_token_logits=logits),
        "vocab_shard": LogitsProcessorOutput(
            next_token_logits=None,
            vocab_shard=SampledVocabShard(
                logits=logits[:, :16],
                columns=16,
                vocab_start=16,
                logit_scale=None,
                softcap=None,
                softcap_form=None,
                tp_size=2,
                tp_group=(0, 1),
                gather_full=lambda _: pytest.fail("gathered whole rows"),
            ),
        ),
        "token_ids": LogitsProcessorOutput(
            next_token_logits=None,
            next_token_ids=torch.zeros(rows, dtype=torch.int64),
        ),
    }
    executor._run_target_forward = lambda *_args: outputs[form]
    # Request 0 verifies two of its four rows and request 1 three; the packed
    # row map has room for the full window.
    executor.drafter._verify_rows = torch.tensor([0, 1, 4, 5, 6, 0, 0, 0])
    executor.drafter.pack_grammar_vocab_mask = MethodType(
        DeepseekV41DSpark.pack_grammar_vocab_mask, executor.drafter
    )
    executor._decode_candidates = lambda _ctx: None

    class _Sampled(Exception):
        pass

    def sample(logits_output, sampling_info, ctx, candidates):
        assert logits_output is outputs[form]
        raise _Sampled(sampling_info.vocab_mask)

    executor._run_sampling = sample
    vocab_mask = torch.arange(8, dtype=torch.int32)[:, None]
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 2, 4),
        input_num_tokens=rows,
        forward_mode=ForwardMode.DECODE,
        decode_query_indptr=torch.tensor([0, 2, 5]),
    )
    info = SamplingBatchInfo(
        req_pool_indices=torch.arange(2), vocab_mask=vocab_mask, device="cpu"
    )
    with pytest.raises(_Sampled) as sampled:
        executor._forward_step(bs=2, ctx=ctx, sampling_info=info)
    assert sampled.value.args[0].view(-1).tolist() == [0, 1, 4, 5, 6]


def test_non_spec_decode_routes_through_verify():
    """The unified sampling rule: decode rows verify even without a drafter.

    Non-speculative decode is verify's N == 1 case — _decode_candidates
    yields the one-column window (this step's input token per request) and
    _sample_and_verify must call verify(), never the sample() fast path.
    """
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    calls = []

    executor = ModelExecutor.__new__(ModelExecutor)
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    executor.attn_backend = CachePoolBinding()
    executor.device_module = SimpleNamespace(current_stream=lambda: None)
    executor.drafter = None
    executor.tree_spec = None
    executor.config = SimpleNamespace(output_length=1)
    executor._simulated_accept_length = None
    executor.input_buffers = SimpleNamespace(
        input_ids_buf=torch.arange(8, dtype=torch.int32),
        force_single_token_verify_buf=torch.zeros(8, dtype=torch.bool),
        input_lengths_buf=torch.ones(8, dtype=torch.int32),
    )
    executor.sampling_backend = SimpleNamespace(
        supports_packed_verify=False,
        sample=lambda *_a, **_k: calls.append("sample") or (None, None),
        verify=lambda _lo, _si, cand, tree: (
            calls.append(("verify", tuple(cand.shape)))
            or (
                torch.zeros(cand.shape[0], dtype=torch.int32),
                torch.ones(cand.shape[0], dtype=torch.int32),
            )
        ),
    )

    # Pure decode, bs=3, N=1: candidates are the tail 3 ids as [3, 1].
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        forward_mode=ForwardMode.DECODE,
        bs=3,
        num_extends=0,
        input_num_tokens=3,
        decode_input_ids=None,
        output_layout=ForwardOutputLayout(0, 0, 3, 1),
        sampled_top_k=0,
    )
    candidates = executor._decode_candidates(ctx)
    assert candidates.shape == (3, 1)
    assert candidates.view(-1).tolist() == [0, 1, 2]

    executor._sample_and_verify(object(), object(), ctx, candidates)
    assert calls == [("verify", (3, 1))]

    # Pure prefill still samples.
    calls.clear()
    ctx2 = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        forward_mode=ForwardMode.EXTEND,
        bs=2,
        num_extends=2,
        input_num_tokens=6,
        decode_input_ids=None,
        output_layout=ForwardOutputLayout(2, 2, 0, 1),
        sampled_top_k=0,
    )
    assert executor._decode_candidates(ctx2) is None
    executor._sample_and_verify(
        object(),
        SimpleNamespace(valid_cache_lengths=None, req_pool_indices=None),
        ctx2,
        None,
    )
    assert calls == ["sample"]


@pytest.mark.parametrize(
    ("prefill_tokens", "dp_size", "width", "capacity"),
    [(64, 1, 1, 160), (64, 1, 4, 640), (64, 4, 4, 160), (8192, 1, 4, 8192)],
)
def test_input_allocation_covers_decode(
    monkeypatch, prefill_tokens, dp_size, width, capacity
):
    import tokenspeed.runtime.execution.model_executor as module

    class AllocationChecked(Exception):
        pass

    def check_allocation(
        max_bs,
        max_num_tokens,
        state_write_padding_pool_index,
        device,
        reads_state_checkpoints,
    ):
        assert not reads_state_checkpoints
        assert max_bs == 160 // dp_size
        assert max_num_tokens == capacity
        raise AllocationChecked

    monkeypatch.setattr(
        module, "validate_scheduler_config", lambda attn_backend, kv_pool: None
    )
    # Check the real constructor's allocation arguments without model/GPU setup.
    monkeypatch.setattr(module, "InputBuffers", check_allocation)
    config = SimpleNamespace(
        device="cpu",
        max_num_seqs=160,
        enable_memory_saver=False,
        full_vocab_top_k=0,
        data_parallel_size=dp_size,
        chunked_prefill_size=prefill_tokens,
        output_length=width,
        max_req_pool_size=161,
        spec_algo="EAGLE" if width > 1 else None,
        spec_num_tokens=width,
        state_checkpoint_in_forward=False,
    )
    with pytest.raises(AllocationChecked):
        ModelExecutor(
            config=config,
            model_runner=None,
            attn_backend=None,
            token_to_kv_pool=SimpleNamespace(
                arena=SimpleNamespace(runtime_contract=None)
            ),
            sampling_backend=None,
            draft_model_runner=None,
            draft_attn_backend=None,
            draft_token_to_kv_pool=None,
        )


@pytest.mark.parametrize("default_idle", [True, False])
def test_rebound_slots_invalidate_cache_residency_on_execution_stream(
    monkeypatch, default_idle
):
    import tokenspeed.runtime.execution.model_executor as module
    from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding

    class _StopAfterRebind(Exception):
        pass

    calls = []

    class _Backend(CachePoolBinding):
        def reset_request_workspace(self, request_slots, *, stream):
            calls.append(("reset_workspace", request_slots.tolist(), stream))

        def invalidate_cache_residency(self, request_slots, *, stream):
            calls.append(("invalidate_residency", request_slots.tolist(), stream))

    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cpu"
    executor.device_module = SimpleNamespace(stream=lambda _s: nullcontext())
    executor.default_stream = _TracedStream(calls, idle=default_idle)
    executor.execution_stream = _TracedStream(calls, idle=False)
    executor.log_step = 0
    executor.forward_step = SimpleNamespace(draft_overlap=None)
    executor._d2h_stream = None
    executor._outputs_ready_event = None
    executor._d2h_done_event = None
    executor.nan_guard = SimpleNamespace(
        set_batch_size=lambda _bs: None,
        clear_flags=lambda: None,
        reset=lambda _bs: None,
    )
    executor.attn_backend = _Backend()
    executor.draft_attn_backend = None
    executor.runtime_states = SimpleNamespace(
        bind_stop_criteria=lambda *_a: torch.tensor([3, 5], dtype=torch.int64)
    )
    executor._reset_valid_cache_length = lambda _op: None
    executor.memory_saver_adapter = None
    executor._cache_runtime_contract = None
    executor._validate_page_ids = False
    monkeypatch.setattr(
        module,
        "build_managed_cache_metadata",
        lambda *_a, **_k: (_ for _ in ()).throw(_StopAfterRebind()),
    )

    forward_op = SimpleNamespace(
        request_ids=[10, 11],
        request_pool_indices=[3, 5],
        input_lengths=[1, 1],
        num_extends=lambda: 0,
    )
    with pytest.raises(_StopAfterRebind):
        executor.execute_forward_op(
            forward_op,
            [],
            ngram_inputs=None,
            request_history_seeds=None,
            input_logprob_plan=None,
            sampled_top_k=0,
            stop_criteria=(),
            admission_ids=(1, 2),
        )
    # The prologue waits only for work that is pending on the default stream.
    waits = [("wait", executor.execution_stream, executor.default_stream)]
    assert calls == [
        *([] if default_idle else waits),
        ("reset_workspace", [3, 5], executor.execution_stream),
        ("invalidate_residency", [3, 5], executor.execution_stream),
    ]
