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

"""Round-trip real DFlash proposals through both PD payload formats."""

from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch
from msgspec.structs import replace
from tokenspeed_kernel import compile_monitor
from transformers import LlamaConfig, PretrainedConfig

from tokenspeed.runtime.engine.result_buffers import completed_result
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.draft_bootstrap import (
    DraftHiddenCapture,
    RemoteDraftHidden,
)
from tokenspeed.runtime.execution.drafter.dflash import DFlash
from tokenspeed.runtime.execution.drafter.speculative_sampling import (
    DraftProposalSampler,
    prefill_proposal_rng,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.execution.types import ModelExecutionResult
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.flashinfer import FlashInferSamplingBackend
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=45, suite="runtime-1gpu")


def handoff_drafter(states, buffers, backend, args):
    # The checkpoint and attention network are absent. The projection, proposal
    # sampler, buffers, transport encoding and landing use their real classes.
    drafter = DFlash.__new__(DFlash)
    drafter.device = "cuda"
    drafter.hidden_size = 256
    drafter.spec_num_tokens = states.future_input_map.shape[1]
    drafter._shares_dp_head = False
    drafter.draft_model_runner = SimpleNamespace(server_args=args)
    drafter.runtime_states = states
    drafter.input_buffers = buffers
    drafter.next_tokens_buf = torch.empty(
        (buffers.max_bs, drafter.spec_num_tokens), dtype=torch.int32, device="cuda"
    )
    # Both paths project the same shape. Use the ordinary head so this test
    # needs no optional batch-invariant GEMM provider for the synthetic model.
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


def handoff_args(model):
    return ServerArgs(
        model=model,
        device="cuda",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path=model,
        enable_speculative_sampling=True,
        sampling_backend="flashinfer",
        numerics="rl-bitwise",
        disaggregation_mode="decode",
    )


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
    capture = DraftHiddenCapture()
    ctx = ForwardContext(
        None,
        None,
        bs,
        bs,
        bs,
        ForwardMode.EXTEND,
        ForwardOutputLayout(bs, bs, 0, width),
        draft_hidden_capture=capture,
    )
    anchor = drafter._sample_native_block(hidden, block, candidates, base_ctx=ctx)
    assert anchor.shape == (bs, 1)
    assert torch.equal(anchor, block[:, :1])
    rng = prefill_proposal_rng(
        backend.speculative_sampling_pools().seed,
        slots,
        buffers.seq_lens_buf[:bs],
        width,
    )
    results = ModelExecutionResult(
        output_tokens=anchor.flatten().cpu(),
        output_lengths=torch.ones(bs, dtype=torch.int32),
        next_input_ids=anchor.cpu(),
        bootstrap_draft_hidden=(list(range(bs)), capture.hidden.cpu(), rng.cpu()),
    )
    exported = completed_result(
        results, serving_compiles=None, grammar_terminated_at=None
    )
    pending = tuple(
        (slot, RemoteDraftHidden.from_wire(exported[10][row]))
        for row, slot in enumerate(destination)
    )
    drafter._sample_block_from_q(hidden, drafter.draft_sampler, candidates)
    expected = candidates.cpu()
    expected_q = states.draft_probs[slots, :-1].cpu()
    # The new target stream must stay independent of the proposal's Prefill RNG.
    backend.prepare_step(
        destination,
        destination,
        [replace(p, seed=9000 + row) for row, p in enumerate(params)],
        num_tokens_per_req=width,
    )
    destination_slots = torch.tensor(destination, device="cuda")
    seeds_before = backend.speculative_sampling_pools().seed[destination_slots].clone()
    states.draft_probs[destination_slots] = -123
    compile_monitor.install_compile_monitor("error")
    try:
        compile_monitor.mark_serving()
        drafter.sample_pd_bootstrap(pending)
    finally:
        compile_monitor.reopen_startup(())
        compile_monitor.uninstall_compile_monitor()
    assert torch.equal(
        states.future_input_map[destination_slots, 1:].cpu(), expected[:, 1:]
    )
    assert torch.equal(
        states.draft_probs[destination_slots, :-1].cpu().view(torch.int32),
        expected_q.view(torch.int32),
    )
    assert torch.equal(
        backend.speculative_sampling_pools().seed[destination_slots], seeds_before
    )
    assert states.spec_candidates_ready[destination_slots].all()
    # The FP32 compatibility payload restores exactly the same rows and ids.
    results.bootstrap_draft_hidden = None
    results.bootstrap_draft_probs = (list(range(bs)), expected_q)
    results.next_input_ids = expected
    exported_q = completed_result(
        results, serving_compiles=None, grammar_terminated_at=None
    )
    states.draft_probs[destination_slots] = -456
    states.future_input_map[destination_slots] = -1
    for row, slot in enumerate(destination):
        states.write_remote_spec_candidate_ids(
            slot, exported_q[4][row], exported_q[10][row][1:]
        )
    assert torch.equal(states.future_input_map[destination_slots].cpu(), expected)
    assert torch.equal(
        states.draft_probs[destination_slots, :-1].cpu().view(torch.int32),
        expected_q.view(torch.int32),
    )
    return expected, expected_q


@pytest.mark.parametrize("batch_size", [1, 5, 33])
def test_hidden_and_full_q_handoff_preserve_proposals(
    tmp_path, monkeypatch, batch_size
):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("hidden handoff requires CUDA")
    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    args = handoff_args(str(tmp_path))
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    width, vocab, pool = 8, 2048, 2 * batch_size + 2
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=True,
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
    drafter = handoff_drafter(states, buffers, backend, args)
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
        enable_speculative_sampling=True,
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
