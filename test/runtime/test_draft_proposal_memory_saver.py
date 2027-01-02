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
import importlib.util
import subprocess
import sys
from functools import partial
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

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
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.drafter.speculative_sampling import (
        DraftProposalSampler,
    )
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.triton import (
        TritonSamplingBackend,
    )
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
        backend = TritonSamplingBackend(config)
        states = RuntimeStates(pool, vocab, vocab, width, "cuda")
        states.init_draft_probs(spec_num_tokens=width, reject_threshold=2.0)
        buffers = InputBuffers(rows, rows * width, pool, "cuda")
        walk = DFlash2.__new__(DFlash2)
        walk.model = SimpleNamespace(monokernel_state=None)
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
        states.future_input_map[1, 0] = 3
        states.future_input_map[1, 1:].copy_(output[0])
        states.spec_candidates_ready[1] = True
        assert buffers._prepare_decode_handoff(
            states, buffers.req_pool_indices_buf[:1], [3], 0
        ).tolist() == [False]
        assert states.draft_sample_ids[1].tolist() == [-2] * (width - 1)
        graph.replay()
        torch.cuda.synchronize()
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


def _build_dspark_inplace_state(saver, *, base_dtype: torch.dtype):
    """Allocate persistent weights and runtime buffers for in-place DSpark."""
    from tokenspeed.runtime.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        DSparkVanillaMarkov,
        dspark_sampled_workspace,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.flashinfer import (
        FlashInferSamplingBackend,
    )
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    rows, block, pool, vocab, rank = 4, 3, 8, 8256, 64
    with (
        torch.no_grad(),
        saver.region(tag="weights", enable_cpu_backup=True),
        torch.device("cuda"),
    ):
        gen = torch.Generator(device="cuda").manual_seed(19)
        embedding = VocabParallelEmbedding(vocab, rank, params_dtype=torch.bfloat16)
        projection = ParallelLMHead(vocab, rank, params_dtype=torch.bfloat16)
        embedding.weight.normal_(std=0.1, generator=gen)
        projection.weight.normal_(std=0.1, generator=gen)
    markov = DSparkVanillaMarkov(embedding, projection)
    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream="per-request",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=rows,
        max_draft_tokens_per_req=block + 1,
        max_req_pool_size=pool,
        vocab_size=vocab,
        device="cuda",
    )
    with (
        torch.no_grad(),
        saver.named_region("runtime_states"),
        torch.device("cuda"),
    ):
        backend = FlashInferSamplingBackend(config)
        ws = dspark_sampled_workspace(
            max_rows=rows,
            vocab_size=vocab,
            rank=rank,
            embed_dtype=embedding.weight.dtype,
            pools=backend.speculative_sampling_pools(),
            topk_topp_workspace_bytes=backend.dspark_topk_topp_workspace_size(
                rows, vocab
            ),
            renorm_probs=backend.renorm_dspark_probabilities,
            device="cuda",
        )
        source_logits = torch.randn(rows, block, vocab, dtype=base_dtype, generator=gen)
        work_logits = torch.empty_like(source_logits)
        draft_probs = torch.full((pool + 1, block + 1, vocab), -2.0)
        anchors = torch.tensor([3, 17, 41, 99], dtype=torch.int32)
        start_pos = torch.tensor([11, 29, 73, 131], dtype=torch.int64)
        slots = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        output = torch.empty((rows, block), dtype=torch.int32)
    params = [
        SamplingParams(temperature=0.0, top_k=-1, top_p=1.0, seed=1),
        SamplingParams(temperature=0.8, top_k=-1, top_p=0.95, seed=2),
        SamplingParams(temperature=0.9, top_k=32, top_p=0.9, seed=3),
        SamplingParams(temperature=1.0, top_k=-1, top_p=1.0, seed=4),
    ]
    for i, param in enumerate(params):
        param.resolve_seed(f"dspark-release-{i}")
        param.normalize(None)
    backend.prepare_step(
        [100 + i for i in range(rows)], [1, 2, 3, 4], params, block + 1
    )
    return (
        markov,
        ws,
        vocab,
        block,
        source_logits,
        work_logits,
        draft_probs,
        anchors,
        start_pos,
        slots,
        output,
    )


def _kernel_test_utils():
    """Load tokenspeed-kernel test helpers for launch recording."""
    path = (
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test" / "utils.py"
    )
    spec = importlib.util.spec_from_file_location(
        "proposal_memory_saver_kernel_utils", path
    )
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _check_dspark_inplace_on_cuda(base_dtype: torch.dtype = torch.bfloat16):
    """Verify in-place DSpark Markov drafting survives memory-saver releases.

    Warms ``sample_dspark_block_sampled_inplace`` eagerly on a capture stream,
    captures a CUDA graph, then runs two pause/resume cycles asserting zero
    ordinary CUDA allocator bytes, preserved addresses/contents, graph and
    eager parity, and post-release lazy stream allocation reclamation.
    """
    from tokenspeed_kernel.thirdparty.deepgemm import has_cublaslt_gemm_nt
    from tokenspeed_kernel.workspace import register_workspace_region

    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        sample_dspark_block_sampled_inplace,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    assert has_cublaslt_gemm_nt(), "requires deep_gemm.cublaslt_gemm_nt"
    global_server_args_dict.update(
        numerics="auto",
        enable_memory_saver=True,
        speculative_rejection_sample_method="standard",
    )
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    register_workspace_region(partial(saver.named_region, "workspace"))
    try:
        (
            markov,
            ws,
            vocab,
            block,
            source_logits,
            work_logits,
            draft_probs,
            anchors,
            start_pos,
            slots,
            output,
        ) = _build_dspark_inplace_state(saver, base_dtype=base_dtype)
        assert ws.kernel_ws.draw_stats is not None

        @torch.no_grad()
        def run():
            work_logits.copy_(source_logits)
            sample_dspark_block_sampled_inplace(
                work_logits,
                anchors,
                markov,
                slots,
                slots,
                start_pos,
                draft_probs,
                ws,
                vocab,
                output,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with _kernel_test_utils().recorded_triton_launches() as launched:
            with torch.cuda.stream(stream):
                run()
        stream.synchronize()
        assert "_dspark_markov_stage1_readonly_kernel" in launched
        expected_tokens = output.cpu()
        expected_probs = draft_probs[slots, :block].cpu()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with saver.cuda_graph(graph, pool=None, stream=stream, tag="cuda_graph"):
                run()
            graph.replay()
        stream.synchronize()

        retained = [
            markov.embedding.weight,
            markov.projection.weight,
            source_logits,
            work_logits,
            draft_probs,
            anchors,
            start_pos,
            slots,
            output,
            *_tensors(ws.kernel_ws),
        ]
        if ws.topk_topp_ws is not None:
            retained.append(ws.topk_topp_ws)

        for cycle in range(2):
            torch.cuda.synchronize()
            saved = [
                (t, t.data_ptr(), t.detach().view(torch.uint8).cpu()) for t in retained
            ]
            torch._C._cuda_clearCublasWorkspaces()
            gc.collect()
            torch.cuda.empty_cache()
            saver.pause(tag="cuda_graph")
            saver.pause(tag="weights")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            ordinary = sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == torch.cuda.current_device()
                and tuple(s["segment_pool_id"]) == (0, 0)
            )
            assert ordinary == 0, (cycle, ordinary)
            saver.resume(tag="weights")
            saver.resume(tag="cuda_graph")
            for tensor, address, contents in saved:
                assert tensor.data_ptr() == address
                assert torch.equal(tensor.detach().view(torch.uint8).cpu(), contents)
            for launch in (graph.replay, run):
                with torch.cuda.stream(stream):
                    output.fill_(-1)
                    draft_probs[slots, :block] = -5.0
                    launch()
                stream.synchronize()
                assert torch.equal(output.cpu(), expected_tokens)
                assert torch.equal(
                    draft_probs[slots, :block].cpu().view(torch.int32),
                    expected_probs.view(torch.int32),
                )
            if cycle == 0:
                # A stream first used after release allocates its cuBLASLt
                # workspace in the persistent workspace region too.
                fresh = torch.cuda.Stream()
                fresh.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(fresh):
                    output.fill_(-1)
                    draft_probs[slots, :block] = -5.0
                    run()
                fresh.synchronize()
                assert torch.equal(output.cpu(), expected_tokens)
                assert torch.equal(
                    draft_probs[slots, :block].cpu().view(torch.int32),
                    expected_probs.view(torch.int32),
                )
        graph.reset()
    finally:
        register_workspace_region(None)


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


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
def test_dspark_markov_inplace_release_resume(dtype_name: str):
    """Verify in-place DSpark Markov drafting survives VMM release cycles."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA VMM memory saver hooks")
    from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_available
    from tokenspeed_kernel.thirdparty.deepgemm import has_cublaslt_gemm_nt

    if not fused_topk_topp_available or not has_cublaslt_gemm_nt():
        pytest.skip("requires fused_topk_topp and deep_gemm.cublaslt_gemm_nt")
    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; "
                "from test.runtime.test_draft_proposal_memory_saver import "
                f"_check_dspark_inplace_on_cuda; "
                f"_check_dspark_inplace_on_cuda(torch.{dtype_name})",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            timeout=300,
        )
