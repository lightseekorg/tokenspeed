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

"""Round-trip real DFlash proposals and their FP32 probabilities through PD."""

from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
from transformers import PretrainedConfig

from tokenspeed.runtime.engine.result_buffers import (
    completed_result,
    unpack_draft_probs,
)
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.drafter.speculative_sampling import (
    DraftProposalSampler,
)
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import ModelExecutionResult
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.flashinfer import FlashInferSamplingBackend
from tokenspeed.runtime.sampling.backends.flashinfer_full import (
    FlashInferFullSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=45, suite="runtime-1gpu")


@pytest.mark.parametrize(
    "backend_cls", [FlashInferSamplingBackend, FlashInferFullSamplingBackend]
)
@pytest.mark.parametrize("graph", [False, True])
@torch.inference_mode()
def test_slot_reuse_changes_the_residual_and_isolates_missing_draws(backend_cls, graph):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires FlashInfer on CUDA")
    from test.runtime.test_deepseek_v41_inputs import _op, _state

    vocab = 2048
    states = RuntimeStates(4, vocab, vocab, 2, "cuda")
    states.init_draft_probs(spec_num_tokens=2, reject_threshold=2.0)
    ib = InputBuffers(3, 6, 4, "cuda")
    slots = ib.req_pool_indices_buf[:2]
    slots.copy_(torch.tensor([2, 1], device="cuda"))
    records = {rid: _state([1, 2], [5]) for rid in ("reuse", "healthy")}
    op = _op(records, list(records), [2, 1], [2, 2], [], [], [5, 5])
    backend = backend_cls(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=3,
            max_draft_tokens_per_req=2,
            max_req_pool_size=4,
            vocab_size=vocab,
            device="cuda",
        )
    )
    params = [SamplingParams(temperature=1, seed=42 + i) for i in range(2)]
    for sp in params:
        sp.normalize(None)
    backend.prepare_step([5, 6], [2, 1], params, num_tokens_per_req=2)
    backend._coins_buf.fill_(0.75)
    backend._final_coins_buf.fill_(0.25)
    # p=(0.2, 0.4, 0.4). q(0) stays 0.55. The excess on either
    # side of p is strict so a rounding difference cannot change support.
    logits = torch.full((4, vocab), -torch.inf, device="cuda")
    logits[:, :3] = torch.tensor([0.2, 0.4, 0.4], device="cuda").log()
    q = torch.zeros(2, vocab)
    q[:, 0] = 0.55
    q[0, 1] = q[1, 2] = 0.45
    frames = [row.numpy().tobytes() for row in q]

    def load(row):
        states.write_remote_spec_candidate_ids(1, [5, 0], frames[0])
        if row is not None:
            states.write_remote_spec_candidate_ids(2, [5, 0], frames[row])
        invalid = ib.load_round_inputs(
            op, states, 4, op.decode_input_ids, ngram_inputs=None
        )
        ib.isolate_invalid_drafts(invalid, 0)
        return invalid

    def verify():
        mapped = ib.verify_slots(slots)
        info = SamplingBatchInfo(
            req_pool_indices=mapped,
            draft_probs=states.draft_probs,
            valid_cache_lengths=states.valid_cache_lengths,
        )
        tokens, lengths = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.clone()),
            info,
            ib.input_ids_buf[:4].view(2, 2),
            tree=None,
        )
        return mapped, tokens, lengths

    load(0)
    verify()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            outputs = verify()
    for row in (0, 1, None, 0, 1):
        invalid = load(row)
        if graph:
            capture.replay()
        else:
            outputs = verify()
        mapped, tokens, lengths = outputs
        assert invalid.tolist() == [row is None, False]
        assert mapped.tolist() == [0 if row is None else 2, 1]
        assert lengths.tolist() == [1, 1]
        assert int(tokens[2]) == 2
        if row is not None:
            assert int(tokens[0]) == 2 - row
        assert slots.tolist() == [2, 1]

    # Replay the same bucket immediately after a missing handoff. A new
    # local window must use both real slots, with no host failure report.
    load(None)
    if graph:
        capture.replay()
    else:
        verify()
    local = _op(records, list(records), [2, 1], [2, 2], [], [], [-1, -1])
    window = torch.tensor([[5, 0], [5, 0]], dtype=torch.int32, device="cuda")
    states.draft_probs[slots, 0] = q.to("cuda")
    states.record_draft_samples(slots, window[:, 1:], step=0)
    states.publish_draft_window(slots, window, proposed=True)
    assert ib.load_round_inputs(local, states, 4, None, ngram_inputs=None) is None
    if graph:
        capture.replay()
    else:
        outputs = verify()
    mapped, tokens, lengths = outputs
    assert mapped.tolist() == [2, 1]
    assert lengths.tolist() == [1, 1]
    assert tokens[::2].tolist() == [2, 1]
    assert not ib.force_single_token_verify_buf.any()


def handoff_drafter(states, buffers, backend):
    # The checkpoint and attention network are absent. The projection, proposal
    # sampler, buffers, transport encoding and landing use their real classes.
    drafter = DFlash.__new__(DFlash)
    drafter.device = "cuda"
    drafter.hidden_size = 256
    drafter.spec_num_tokens = states.future_input_map.shape[1]
    drafter.runtime_states = states
    drafter.input_buffers = buffers
    drafter.next_tokens_buf = torch.empty(
        (buffers.max_bs, drafter.spec_num_tokens), dtype=torch.int32, device="cuda"
    )
    # The synthetic model needs no optional batch-invariant GEMM provider.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(global_server_args_dict, "numerics", "auto")
        drafter.lm_head = ParallelLMHead(
            states.vocab_size,
            drafter.hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            tp_rank=0,
            tp_size=1,
            tp_group=(0,),
        ).to("cuda")
    with torch.no_grad():
        drafter.lm_head.weight.normal_(std=0.03)
    drafter.logits_processor = LogitsProcessor(
        PretrainedConfig(vocab_size=states.vocab_size, logit_scale=0.7),
        skip_all_gather=True,
        attn_tp_size=1,
        dp_lm_head_tp=False,
    )
    drafter.draft_sampler = DraftProposalSampler(
        pools=backend.speculative_sampling_pools(),
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=drafter.spec_num_tokens,
        sampling_stream="per-request",
        vocab_map=None,
        device="cuda",
    )
    return drafter


@torch.inference_mode()
def round_trip(drafter, backend, hidden):
    """Return CPU expectations; retain no temporary CUDA allocation."""
    states, buffers = drafter.runtime_states, drafter.input_buffers
    bs, width, _ = hidden.shape
    source = list(range(1, bs + 1))
    destination = list(range(2 * bs, bs, -1))
    params = [
        SamplingParams(
            temperature=0.0 if row == 1 else 0.7 + row / 100,
            top_k=-1,
            top_p=1.0,
            seed=42 + row,
        )
        for row in range(bs)
    ]
    for p in params:
        p.normalize(None)
    backend.prepare_step(source, source, params, num_tokens_per_req=1)
    slots = torch.tensor(source, device="cuda")
    buffers.req_pool_indices_buf[:bs].copy_(slots)
    buffers.state_write_req_pool_indices_buf[:bs].copy_(slots)
    buffers.seq_lens_buf[:bs] = torch.arange(bs, device="cuda") * 127 + 256
    drafter.draft_sampler.prepare_round(
        torch.ones(bs, dtype=torch.int32, device="cuda"), num_extends=bs
    )
    block = torch.full((bs, width), 11, dtype=torch.int32, device="cuda")
    candidates = drafter.next_tokens_buf[:bs]
    drafter._sample_block(hidden, block, candidates)
    expected = candidates.cpu()
    assert torch.equal(expected[:, 0], block[:, 0].cpu())
    expected_q = states.draft_probs[slots, :-1].cpu()
    destination_slots = torch.tensor(destination, device="cuda")
    results = ModelExecutionResult(
        output_tokens=expected[:, 0],
        output_lengths=torch.ones(bs, dtype=torch.int32),
        next_input_ids=expected,
        bootstrap_draft_probs=(list(range(bs)), expected_q),
    )
    exported_q = completed_result(
        results, serving_compiles=None, grammar_terminated_at=None
    )
    states.draft_probs[destination_slots] = -456
    states.future_input_map[destination_slots] = -1
    for row, slot in enumerate(destination):
        states.write_remote_spec_candidate_ids(
            slot, exported_q[4][row], unpack_draft_probs(exported_q[10][row])
        )
    assert states.spec_candidates_ready[destination_slots].all()
    assert torch.equal(states.future_input_map[destination_slots].cpu(), expected)
    assert torch.equal(
        states.draft_probs[destination_slots, :-1].cpu().view(torch.int32),
        expected_q.view(torch.int32),
    )
    return expected, expected_q


@pytest.mark.parametrize("batch_size", [1, 5, 33])
def test_full_q_handoff_preserves_proposals(monkeypatch, batch_size):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires FlashInfer on CUDA")
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    width, vocab, pool = 8, 2048, 2 * batch_size + 2
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="blockwise",
        enable_packed_verify=False,
        max_bs=batch_size,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device="cuda",
    )
    backend = FlashInferSamplingBackend(config)
    states = RuntimeStates(pool, vocab, vocab, width, "cuda")
    states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
    buffers = InputBuffers(batch_size, batch_size * width, pool, "cuda")
    drafter = handoff_drafter(states, buffers, backend)
    hidden = torch.randn(
        batch_size, width, drafter.hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    round_trip(drafter, backend, hidden)


def test_single_token_prefill_sampler_supports_full_width_proposals():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA sampling backend")
    args = ServerArgs(
        model="x",
        device="cuda",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="x",
        sampling_backend="flashinfer",
        disaggregation_mode="prefill",
    )
    config = SamplingBackendConfig.from_server_args(
        args,
        hf_config=PretrainedConfig(),
        max_bs=4,
        max_draft_tokens_per_req=8,
        device="cuda",
        max_req_pool_size=10,
        vocab_size=2048,
    )
    backend = FlashInferSamplingBackend(config)
    states = RuntimeStates(10, 2048, 2048, 8, "cuda")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=2.0)
    buffers = InputBuffers(4, 32, 10, "cuda")
    sampler = DraftProposalSampler(
        pools=backend.speculative_sampling_pools(),
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=8,
        sampling_stream="per-request",
        vocab_map=None,
        device="cuda",
    )
    params = SamplingParams(temperature=1, seed=42)
    params.normalize(None)
    backend.prepare_step([1], [1], [params], num_tokens_per_req=1)
    buffers.req_pool_indices_buf[0] = buffers.state_write_req_pool_indices_buf[0] = 1
    buffers.seq_lens_buf[0] = 256
    sampler.prepare_round(
        torch.ones(1, dtype=torch.int32, device="cuda"), num_extends=1
    )
    output = torch.empty(1, 7, dtype=torch.int32, device="cuda")
    sampler.propose(torch.zeros(7, 1, 2048, device="cuda"), step=0, out=output)
    assert ((output >= 0) & (output < 2048)).all()
    torch.testing.assert_close(
        states.draft_probs[1, :-1].sum(-1),
        torch.ones(7, device="cuda"),
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize("context_only", [False, True])
@pytest.mark.parametrize("clear_masks", [False, True])
@pytest.mark.parametrize("with_ids", [False, True])
def test_prepare_decode_handoff_fused_matches_eager(
    context_only: bool, clear_masks: bool, with_ids: bool
) -> None:
    """Verify fused Triton handoff matches the eager InputBuffers fallback."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pool, vocab, width = 12, 32, 4
    num_extends = 2
    slot_list = [1, 3, 5, 7, 9]

    def _make_pair():
        torch.manual_seed(123)
        states = RuntimeStates(pool, vocab, vocab, width, "cuda")
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
        states.context_only_prefill = context_only
        states.spec_candidates_ready.copy_(
            torch.randint(
                0,
                2,
                states.spec_candidates_ready.shape,
                dtype=torch.bool,
                device="cuda",
            )
        )
        states.stopped.copy_(
            torch.randint(0, 2, states.stopped.shape, dtype=torch.bool, device="cuda")
        )
        states.future_input_map.copy_(
            torch.randint(
                0,
                vocab,
                states.future_input_map.shape,
                dtype=torch.int32,
                device="cuda",
            )
        )
        states.draft_sample_ids.copy_(states.future_input_map[:, 1:])
        states.draft_sample_ids[3].fill_(-1)
        states.draft_sample_ids[7, 1] = -2
        states.draft_probs.copy_(
            torch.rand(states.draft_probs.shape, dtype=torch.float32, device="cuda")
        )
        states.draft_probs[5, 0, states.future_input_map[5, 1]] = 0.0
        buffers = InputBuffers(8, 32, pool, "cuda")
        buffers.force_single_token_verify_buf.fill_(True)
        buffers.invalid_drafts_buf.fill_(True)
        return states, buffers

    s_fused, b_fused = _make_pair()
    s_eager, b_eager = _make_pair()
    slots_fused = torch.tensor(slot_list, dtype=torch.int64, device="cuda")
    # Non-contiguous view takes the eager path while holding identical slots.
    slots_eager = torch.stack([slots_fused, slots_fused], dim=1)[:, 0]
    assert not slots_eager.is_contiguous()
    decode_ids = (
        ([11, -1, 13, 15, -1] if context_only else [11, 12, 13, 15, 16])
        if with_ids
        else None
    )

    inv_fused = b_fused._prepare_decode_handoff(
        s_fused, slots_fused, decode_ids, num_extends, clear_masks=clear_masks
    )
    inv_eager = b_eager._prepare_decode_handoff(
        s_eager, slots_eager, decode_ids, num_extends, clear_masks=clear_masks
    )
    if inv_eager is None:
        assert inv_fused is None or not bool(inv_fused.any().item())
    else:
        assert inv_fused is not None and torch.equal(inv_fused, inv_eager)
    assert torch.equal(s_fused.future_input_map, s_eager.future_input_map)
    assert torch.equal(s_fused.draft_sample_ids, s_eager.draft_sample_ids)
    assert torch.equal(s_fused.spec_candidates_ready, s_eager.spec_candidates_ready)
    assert torch.equal(
        b_fused.force_single_token_verify_buf, b_eager.force_single_token_verify_buf
    )
    assert torch.equal(b_fused.invalid_drafts_buf, b_eager.invalid_drafts_buf)
