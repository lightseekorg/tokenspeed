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

"""Real proposal buffers survive repeated release and slot-image restoration."""

import dataclasses
import gc
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch

register_cuda_ci(
    est_time=90,
    suite="runtime-1gpu",
    exclusive_gpu="checks allocator reclamation through CUDA VMM release",
)


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _tensors(getattr(value, field.name))


def _check_on_cuda():
    from tokenspeed_kernel.ops.sampling.draft import prepare_draft_anchor
    from tokenspeed_kernel.thirdparty.cuda.flashinfer_softmax import _get_workspace
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict.update(
        numerics="rl-bitwise",
        enable_memory_saver=True,
        speculative_rejection_sample_method="standard",
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    width, pool, vocab, rows = 8, 10, 32768, 4
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="blockwise",
        enable_packed_verify=False,
        max_bs=rows,
        max_draft_tokens_per_req=width,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device="cuda",
    )
    with saver.named_region("runtime_states"):
        backend = FlashInferSamplingBackend(config)
        states = RuntimeStates(pool, vocab, vocab, width, "cuda")
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
        buffers = InputBuffers(rows, rows * width, pool, "cuda")
        walk = DFlash2.__new__(DFlash2)
        walk.runtime_states = RuntimeStates(pool, vocab, vocab, width, "cuda")
        walk.input_buffers = buffers
        walk.spec_num_tokens = width
        walk.selector_top_k = 3
        walk.bind_sampling_backend(
            TritonSamplingBackend(dataclasses.replace(config, logprob_order="torch"))
        )
        sampler = DraftProposalSampler(
            pools=backend.speculative_sampling_pools(),
            runtime_states=states,
            input_buffers=buffers,
            spec_num_tokens=width,
            sampling_stream="per-request",
            vocab_map=None,
            device="cuda",
        )
        logits = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16)
        logits[1:].zero_()
        accepted = torch.full((rows,), 4, device="cuda", dtype=torch.int32)
        output = torch.empty(rows, width - 1, device="cuda", dtype=torch.int32)
        embedding = torch.randn(vocab, 16, device="cuda", dtype=torch.bfloat16)
        anchor = torch.empty_like(accepted)
    assert sampler._sample_workspace.probability_order == "canonical"
    params = SamplingParams(temperature=0.7, top_k=-1, top_p=0.95, seed=8191)
    params.normalize(None)
    backend.prepare_step([31], [1], [params], num_tokens_per_req=width)

    def bind(slot):
        buffers.req_pool_indices_buf.fill_(0)
        buffers.state_write_req_pool_indices_buf.fill_(pool)
        buffers.req_pool_indices_buf[0] = slot
        buffers.state_write_req_pool_indices_buf[0] = slot

    bind(1)
    states.valid_cache_lengths[1] = 1020
    walk.runtime_states.valid_cache_lengths[1] = 1020

    def run():
        walk._prepare_proposal_sampling(accepted, num_extends=0)
        sampler.prepare_round(accepted, num_extends=0)
        latent = prepare_draft_anchor(embedding, accepted, anchor)
        for step in range(width - 1):
            sampler.propose(
                logits,
                step=step,
                out=output[:, step],
                next_embedding=(embedding, latent),
            )
        sampler.propose(logits.expand(width - 1, -1, -1), step=0, out=output)

    # Warm both eager and graph through the same real sampler.
    run()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
        run()
    graph.replay()
    torch.cuda.synchronize()
    expected = output[0].cpu()
    assert walk._walk_positions[1].item() == 1024
    expected_q = states.draft_probs[1].cpu()
    retained = [
        *_tensors(sampler._sample_workspace),
        _get_workspace(logits.device),
        sampler._round_offsets,
        sampler._gumbel_out,
        walk._walk_positions,
        states.draft_probs,
        states.draft_sample_ids,
        buffers.invalid_drafts_buf,
        states.valid_cache_lengths,
        logits,
        accepted,
        output,
        embedding,
        anchor,
    ]
    snapshots = [(t, t.data_ptr(), t.cpu()) for t in retained]
    for _ in range(3):
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause(tag="cuda_graph")
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")
        for tensor, address, contents in snapshots:
            assert tensor.data_ptr() == address
            assert torch.equal(
                tensor.view(torch.uint8).cpu(), contents.view(torch.uint8)
            )
        graph.replay()
        assert torch.equal(output[0].cpu(), expected)
        assert torch.equal(
            states.draft_probs[1].cpu().view(torch.int32), expected_q.view(torch.int32)
        )
    # Capture the actual request owners. Poison the old and destination slots;
    # restoration to another slot must preserve q, the seed and the frontier.
    state_image = torch.empty(
        states.slot_state_bytes(), dtype=torch.uint8, pin_memory=True
    )
    sample_image = torch.empty(
        backend.slot_state_bytes(), dtype=torch.uint8, pin_memory=True
    )
    current = torch.cuda.current_stream()
    states.export_slot_state(1, state_image, current, admission_id=31)
    backend.export_slot_state(1, sample_image, current, admission_id=31)
    torch.cuda.synchronize()
    for slot in (1, 7):
        for row in states.slot_state_rows(slot):
            row.zero_()
        for row in backend.slot_state_rows(slot):
            row.zero_()
    states.import_slot_state(7, state_image, current, admission_id=31)
    backend.import_slot_state(7, sample_image, current, admission_id=31)
    assert torch.equal(states.draft_sample_ids[7].cpu(), expected)
    bind(7)
    graph.replay()
    assert torch.equal(output[0].cpu(), expected)
    assert torch.equal(
        states.draft_probs[7].cpu().view(torch.int32), expected_q.view(torch.int32)
    )
    # Next round and a reused slot read the restored request's frontier, not a
    # stale batch-ordered round offset retained by the previous slot owner.
    for frontier, count in ((63, 1), (64, 4), (1023, 8), (1024, 1)):
        states.valid_cache_lengths[7] = frontier
        walk.runtime_states.valid_cache_lengths[7] = frontier
        accepted.fill_(count)
        graph.replay()
        assert walk._walk_positions[7].item() == frontier + count
        restored = output[0].cpu()
        restored_q = states.draft_probs[7].cpu()
        states.valid_cache_lengths[3] = frontier
        pools = backend.speculative_sampling_pools()
        for t in (pools.temperature, pools.top_k, pools.top_p, pools.seed):
            t[3] = t[7]
        bind(3)
        run()
        assert torch.equal(output[0].cpu(), restored)
        assert torch.equal(
            states.draft_probs[3].cpu().view(torch.int32), restored_q.view(torch.int32)
        )
        bind(7)
    print(
        "CANONICAL_DRAFT_RELEASE_RESTORE_OK cycles=3 ordinary_bytes=0 relocated_slot=7"
    )
    from test.runtime.test_dflash_pd_handoff import handoff_drafter, round_trip

    with saver.named_region("runtime_states"):
        drafter = handoff_drafter(states, buffers, backend)
        hidden = torch.randn(
            rows, width, drafter.hidden_size, dtype=torch.bfloat16, device="cuda"
        )
    expected_proposals = round_trip(drafter, backend, hidden)
    persistent = [
        hidden,
        drafter.lm_head.weight,
        drafter.next_tokens_buf,
        states.draft_probs,
        *_tensors(drafter.draft_sampler._sample_workspace),
    ]
    saved = [(t, t.data_ptr(), t.detach().cpu()) for t in persistent]
    for _ in range(3):
        torch.cuda.synchronize()
        # Match the eager DeviceHandle release after the projection has drained.
        torch._C._cuda_clearCublasWorkspaces()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause(tag="cuda_graph")
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")
        for tensor, address, contents in saved:
            assert tensor.data_ptr() == address
            assert torch.equal(
                tensor.detach().view(torch.uint8).cpu(), contents.view(torch.uint8)
            )
        actual = round_trip(drafter, backend, hidden)
        for got, want in zip(actual, expected_proposals, strict=True):
            assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    print("DFLASH_FULL_Q_RELEASE_RESUME_OK cycles=3 ordinary_bytes=0")


def test_draft_proposal_release_resume_and_slot_restore():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_draft_proposal_memory_saver import _check_on_cuda; _check_on_cuda()",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
