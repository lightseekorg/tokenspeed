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

"""DSpark samples directly into final proposal views with anchor columns."""

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
    DSparkVanillaMarkov,
    dspark_greedy_workspace,
    sample_dspark_block_greedy,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=90, suite="runtime-1gpu", disabled_on_runners=["amd-*"])

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _inputs(rows, block):
    embedding = VocabParallelEmbedding(101, 32, params_dtype=torch.bfloat16).to("cuda")
    projection = ParallelLMHead(101, 32, params_dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        embedding.weight.normal_()
        projection.weight.normal_()
    markov = DSparkVanillaMarkov(embedding, projection)
    logits = torch.randn(
        rows, block, projection.num_embeddings_per_partition, device="cuda"
    )
    candidates, partials = dspark_greedy_workspace(
        1, rows, logits.shape[-1], logits.device
    )
    tokens = torch.full((rows + 4, block + 1), -313, dtype=torch.int32, device="cuda")
    tokens[2 : 2 + rows, 0] = torch.arange(rows, device="cuda", dtype=torch.int32) % 101
    return markov, projection, logits, candidates, partials, tokens


def _sample(markov, head, logits, candidates, partials, anchors, output):
    return sample_dspark_block_greedy(
        logits,
        anchors,
        markov,
        head,
        None,
        candidates,
        partials,
        output,
    )


@pytest.mark.parametrize("rows", [0, 6, 12, 24, 48, 96, 192])
@pytest.mark.parametrize("block", [1, 6])
def test_samples_strided_output_without_touching_anchors_or_other_requests(rows, block):
    markov, head, logits, candidates, partials, tokens = _inputs(rows, block)
    anchors = tokens[2 : 2 + rows, 0]
    before = tokens.clone()
    contiguous = torch.empty(rows, block, dtype=torch.int32, device="cuda")
    _sample(markov, head, logits, candidates, partials, anchors.clone(), contiguous)
    output = tokens[2 : 2 + rows, 1:]
    returned = _sample(markov, head, logits, candidates, partials, anchors, output)
    assert returned is output
    expected = before.clone()
    expected[2 : 2 + rows, 1:] = contiguous
    torch.testing.assert_close(tokens, expected, rtol=0, atol=0)


def test_direct_proposals_graph_replay_then_eager():
    rows, block = 24, 6
    markov, head, logits, candidates, partials, tokens = _inputs(rows, block)
    anchors = tokens[2 : 2 + rows, 0]
    output = tokens[2 : 2 + rows, 1:]
    _sample(markov, head, logits, candidates, partials, anchors, output)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _sample(markov, head, logits, candidates, partials, anchors, output)
    for _ in range(3):
        logits.normal_()
        anchors.copy_((anchors + 7) % 101)
        before = tokens.clone()
        graph.replay()
        eager = torch.empty_like(output, memory_format=torch.contiguous_format)
        _sample(markov, head, logits, candidates, partials, anchors.clone(), eager)
        expected = before.clone()
        expected[2 : 2 + rows, 1:] = eager
        torch.testing.assert_close(tokens, expected, rtol=0, atol=0)
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)


def _kernel_test_utils():
    """Load tokenspeed-kernel test utilities for compile/launch assertions."""
    path = (
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test" / "utils.py"
    )
    spec = importlib.util.spec_from_file_location("v41_dspark_kernel_test_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


def _assert_inplace_graph_replay_matches_eager(
    source_logits: torch.Tensor,
    anchors: torch.Tensor,
    markov: DSparkVanillaMarkov,
    slots: torch.Tensor,
    write_slots: torch.Tensor,
    start_pos: torch.Tensor,
    fused_draft_probs: torch.Tensor,
    ws,
    vocab: int,
    output: torch.Tensor,
    *,
    gen: torch.Generator,
    expect_readonly_stage1: bool,
    fused_topk_topp_enabled: bool,
) -> None:
    """Capture and replay in-place DSpark Markov across filter transitions."""
    from tokenspeed_kernel.ops.sampling.triton import dspark_markov

    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        sample_dspark_block_sampled_inplace,
    )

    utils = _kernel_test_utils()
    work_logits = torch.empty_like(source_logits)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with utils.recorded_triton_launches() as launched:
        with torch.cuda.stream(stream):
            work_logits.copy_(source_logits)
            sample_dspark_block_sampled_inplace(
                work_logits,
                anchors,
                markov,
                slots,
                write_slots,
                start_pos,
                fused_draft_probs,
                ws,
                vocab,
                output,
            )
    stream.synchronize()
    if expect_readonly_stage1:
        assert "_dspark_markov_stage1_readonly_kernel" in launched

    kernels = (
        dspark_markov._dspark_markov_init_kernel,
        dspark_markov._dspark_markov_stage1_kernel,
        dspark_markov._dspark_markov_stage1_vector_kernel,
        dspark_markov._dspark_markov_stage1_readonly_kernel,
        dspark_markov._dspark_markov_stage1_triton_dot_kernel,
        dspark_markov._dspark_markov_stage2_norm_kernel,
        dspark_markov._dspark_scatter_and_mass_kernel,
        dspark_markov._dspark_scatter_filtered_kernel,
        dspark_markov._dspark_select_and_embed_kernel,
    )
    graph = torch.cuda.CUDAGraph()
    try:
        with utils.assert_no_triton_compile(*kernels):
            with torch.cuda.graph(graph, stream=stream):
                work_logits.copy_(source_logits)
                captured = sample_dspark_block_sampled_inplace(
                    work_logits,
                    anchors,
                    markov,
                    slots,
                    write_slots,
                    start_pos,
                    fused_draft_probs,
                    ws,
                    vocab,
                    output,
                )
            # Reuse one graph as slots switch between direct writes, mixed
            # batches, and filters. Poison destinations to catch leftovers.
            transitions = [
                ([1 << 30] * 4, [1.0] * 4, False),
                ([12] * 4, [0.9] * 4, True),
                ([1] * 4, [1.0] * 4, False),
                ([1, 1 << 30, 12, 1 << 30], [1.0, 1.0, 0.9, 1.0], True),
                ([1 << 30] * 4, [0.95] * 4, True),
            ]
            for ks, ps, expect_filtered in transitions:
                ws.pools.top_k[slots] = torch.tensor(
                    ks, dtype=torch.int32, device="cuda"
                )
                ws.pools.top_p[slots] = torch.tensor(
                    ps, dtype=torch.float32, device="cuda"
                )
                source_logits.normal_(generator=gen)
                start_pos += 29
                anchors.copy_((anchors + 5) % vocab)
                fused_draft_probs.fill_(-5.0)
                ws.kernel_ws.probs.fill_(float("nan"))
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
                if ws.kernel_ws.any_filtered is not None:
                    assert bool(ws.kernel_ws.any_filtered.item()) == expect_filtered
                captured_tokens = captured.clone()
                captured_probs = fused_draft_probs[write_slots].clone()
                fused_draft_probs.fill_(-5.0)
                eager = torch.empty_like(
                    captured_tokens, memory_format=torch.contiguous_format
                )
                # The poison above is written on the current stream.
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    work_logits.copy_(source_logits)
                    sample_dspark_block_sampled_inplace(
                        work_logits,
                        anchors,
                        markov,
                        slots,
                        write_slots,
                        start_pos,
                        fused_draft_probs,
                        ws,
                        vocab,
                        eager,
                    )
                stream.synchronize()
                assert torch.equal(captured_tokens, eager)
                # Without fusion, Sonic's generic Top-K uses unordered
                # FP32 atomics; keep exact replay for the fused path.
                torch.testing.assert_close(
                    captured_probs,
                    fused_draft_probs[write_slots],
                    atol=0 if fused_topk_topp_enabled else 2e-7,
                    rtol=0,
                )
                assert (fused_draft_probs[slots] == -5.0).all()
                for row_idx, k_val in enumerate(ks):
                    if k_val == 1:
                        assert ((captured_probs[row_idx] > 0).sum(-1) == 1).all()
                    elif k_val == 12:
                        assert ((captured_probs[row_idx] > 0).sum(-1) <= 12).all()
                torch.testing.assert_close(
                    captured_probs.sum(-1),
                    torch.ones_like(captured_probs[..., 0]),
                    rtol=2e-5,
                    atol=2e-6,
                )
    finally:
        stream.synchronize()
        graph.reset()


def _reference_sampled_proposals(logits, backend, slots, positions, workspace):
    from tokenspeed_kernel.ops.sampling.packed_verify import RNG_TAG_DRAFT, sample_probs

    pools = backend.speculative_sampling_pools()
    temperatures = pools.temperature.index_select(0, slots).float()
    greedy = pools.top_k.index_select(0, slots) == 1
    probabilities = torch.softmax(
        logits.float() / temperatures.clamp_min(1e-30)[:, None], dim=-1
    )
    if greedy.any():
        probabilities[greedy] = torch.nn.functional.one_hot(
            logits[greedy].argmax(dim=-1), logits.shape[-1]
        ).float()
    probabilities = backend.renorm_dspark_probabilities(
        probabilities.contiguous(),
        pools.top_k.index_select(0, slots),
        pools.top_p.index_select(0, slots),
        workspace=workspace.topk_topp_ws,
    )
    output = torch.empty(slots.shape, dtype=torch.int32, device=logits.device)
    sample_probs(
        probs=probabilities,
        seeds=pools.seed.index_select(0, slots).long(),
        positions=positions,
        output=output,
        rng_tag=RNG_TAG_DRAFT,
    )
    if greedy.any():
        output[greedy] = logits[greedy].argmax(dim=-1).int()
    return probabilities, output


@pytest.mark.parametrize(
    "numerics,base_dtype",
    [("auto", torch.float32), ("auto", torch.bfloat16), ("rl-bitwise", torch.float32)],
)
@pytest.mark.parametrize("vocab", [512, 129280])
@pytest.mark.parametrize("block", [1, 5])
def test_fused_sampled_markov_matches_reference_with_filters_and_graph_replay(
    monkeypatch, vocab: int, block: int, numerics: str, base_dtype: torch.dtype
):
    from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_available
    from tokenspeed_kernel.ops.sampling.packed_verify import DRAFT_POS_HASH_MUL
    from tokenspeed_kernel.thirdparty.deepgemm import has_cublaslt_gemm_nt

    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )
    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        dspark_sampled_workspace,
        sample_dspark_block_sampled,
        sample_dspark_block_sampled_inplace,
    )

    rows, rank, pool_rows = 4, 64, 10
    gen = torch.Generator(device="cuda").manual_seed(53)
    embedding = VocabParallelEmbedding(vocab, rank, params_dtype=torch.bfloat16).to(
        "cuda"
    )
    projection = ParallelLMHead(vocab, rank, params_dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        embedding.weight.copy_(
            (
                torch.randint(
                    -3, 4, (vocab, rank), device="cuda", generator=gen
                ).float()
                / 8.0
            ).to(torch.bfloat16)
        )
        projection.weight.copy_(
            (
                torch.randint(
                    -3, 4, projection.weight.shape, device="cuda", generator=gen
                ).float()
                / 8.0
            ).to(torch.bfloat16)
        )
    markov = DSparkVanillaMarkov(embedding, projection)
    # Construct the weight tables first. This test exercises the sampling
    # policy without requiring a batch-invariant LM-head GEMM provider.
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    backend = SonicSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=rows,
            max_draft_tokens_per_req=block + 1,
            max_req_pool_size=pool_rows - 1,
            vocab_size=vocab,
            device="cuda",
            enable_packed_verify=False,
        )
    )
    params = [
        SamplingParams(temperature=0.0, top_k=-1, top_p=1.0, seed=10),
        SamplingParams(temperature=1.0, top_k=-1, top_p=0.95, seed=21),
        SamplingParams(temperature=0.8, top_k=min(12, vocab), top_p=0.9, seed=32),
        SamplingParams(temperature=1.15, top_k=-1, top_p=1.0, seed=43),
    ]
    for i, param in enumerate(params):
        param.resolve_seed(f"fused-sampled-{i}")
        param.normalize(None)
    slots_list = [2, 5, 7, 9]
    write_slots_list = [1, 4, 6, 8]
    backend.prepare_step(
        [f"fused-sampled-{i}" for i in range(rows)],
        slots_list,
        params,
        block + 1,
    )
    slots = torch.tensor(slots_list, device="cuda", dtype=torch.int64)
    write_slots = torch.tensor(write_slots_list, device="cuda", dtype=torch.int64)
    ws = dspark_sampled_workspace(
        max_rows=rows,
        vocab_size=vocab,
        rank=rank,
        embed_dtype=embedding.weight.dtype,
        pools=backend.speculative_sampling_pools(),
        topk_topp_workspace_bytes=backend.dspark_topk_topp_workspace_size(rows, vocab),
        renorm_probs=backend.renorm_dspark_probabilities,
        device="cuda",
        is_batch_uncut=None,
    )

    base_logits = torch.randn(
        (rows, block, projection.num_embeddings_per_partition),
        dtype=base_dtype,
        device="cuda",
        generator=gen,
    )
    start_pos = torch.tensor([11, 77, 133, 211], device="cuda", dtype=torch.int64)
    tokens = torch.full((rows + 2, block + 1), -77, device="cuda", dtype=torch.int32)
    tokens[1 : 1 + rows, 0] = (
        torch.arange(rows, device="cuda", dtype=torch.int32) * 5 + 3
    )
    fused_draft_probs = torch.full(
        (pool_rows, block, vocab), -2.0, device="cuda", dtype=torch.float32
    )
    ref_draft_probs = fused_draft_probs.clone()
    ref_tokens = tokens[1 : 1 + rows].clone()

    prev = ref_tokens[:, 0].clamp(0, vocab - 1)
    for step in range(block):
        emb = markov.embedding(prev)
        bias = torch.mm(emb, markov.projection.weight.T, out_dtype=torch.float32)
        logits = (base_logits[:, step] + bias)[:, :vocab].contiguous()
        probabilities, sampled = _reference_sampled_proposals(
            logits,
            backend,
            slots,
            start_pos + 1 + (step + 1) * DRAFT_POS_HASH_MUL,
            ws,
        )
        ref_draft_probs[:, step].index_copy_(0, write_slots, probabilities)
        ref_tokens[:, step + 1].copy_(sampled)
        prev = sampled

    anchors = tokens[1 : 1 + rows, 0]
    output = tokens[1 : 1 + rows, 1:]
    before_tokens = tokens.clone()
    returned = sample_dspark_block_sampled(
        base_logits,
        anchors,
        markov,
        slots,
        write_slots,
        start_pos,
        fused_draft_probs,
        ws,
        vocab,
        output,
    )
    assert returned is output
    assert torch.equal(tokens[:, 0], before_tokens[:, 0])
    assert torch.equal(tokens[0], before_tokens[0])
    assert torch.equal(tokens[-1], before_tokens[-1])
    torch.testing.assert_close(
        fused_draft_probs[write_slots],
        ref_draft_probs[write_slots],
        atol=2e-6,
        rtol=2e-6,
    )
    assert torch.equal(tokens[1 : 1 + rows, 1:], ref_tokens[:, 1:])

    # Verify the in-place bias accumulation path matches its exact reference.
    inplace_probs = torch.full_like(fused_draft_probs, -2.0)
    inplace_out = torch.full_like(output, -99)
    sample_dspark_block_sampled_inplace(
        base_logits.clone(),
        anchors,
        markov,
        slots,
        write_slots,
        start_pos,
        inplace_probs,
        ws,
        vocab,
        inplace_out,
    )
    uses_bf16_inplace_badd = (
        base_dtype == torch.bfloat16
        and ws.kernel_ws.draw_stats is not None
        and has_cublaslt_gemm_nt()
    )
    if uses_bf16_inplace_badd:
        bf16_ref_probs = torch.full_like(fused_draft_probs, -2.0)
        bf16_ref_tokens = tokens[1 : 1 + rows].clone()
        prev_bf16 = bf16_ref_tokens[:, 0].clamp(0, vocab - 1)
        for step in range(block):
            emb = markov.embedding(prev_bf16)
            bias = torch.mm(emb, markov.projection.weight.T, out_dtype=torch.float32)
            logits = (
                (base_logits[:, step].float() + bias).to(torch.bfloat16)[:, :vocab]
            ).contiguous()
            probabilities, sampled = _reference_sampled_proposals(
                logits,
                backend,
                slots,
                start_pos + 1 + (step + 1) * DRAFT_POS_HASH_MUL,
                ws,
            )
            bf16_ref_probs[:, step].index_copy_(0, write_slots, probabilities)
            bf16_ref_tokens[:, step + 1].copy_(sampled)
            prev_bf16 = sampled
        torch.testing.assert_close(
            inplace_probs[write_slots],
            bf16_ref_probs[write_slots],
            atol=2e-6,
            rtol=2e-6,
        )
        assert torch.equal(inplace_out, bf16_ref_tokens[:, 1:])
    else:
        torch.testing.assert_close(
            inplace_probs[write_slots],
            fused_draft_probs[write_slots],
            atol=2e-6,
            rtol=2e-6,
        )
        assert torch.equal(inplace_out, output)

    fused_enabled = fused_topk_topp_available
    if numerics == "auto" and vocab >= 1024 and fused_enabled:
        assert ws.kernel_ws.draw_stats is not None
    _assert_inplace_graph_replay_matches_eager(
        base_logits,
        anchors,
        markov,
        slots,
        write_slots,
        start_pos,
        fused_draft_probs,
        ws,
        vocab,
        output,
        gen=gen,
        expect_readonly_stage1=(
            numerics == "auto"
            and base_dtype in (torch.float32, torch.bfloat16)
            and ws.kernel_ws.draw_stats is not None
            and has_cublaslt_gemm_nt()
        ),
        fused_topk_topp_enabled=fused_enabled,
    )


def test_small_vocab_dspark_renorm_matches_fused_topk_topp():
    from tokenspeed_kernel.ops.sampling.cuda import (
        fused_topk_topp_available,
        fused_topk_topp_renorm,
        fused_topk_topp_workspace_size,
    )

    from tokenspeed.runtime.sampling.backends.dspark_renorm import (
        torch_small_vocab_topk_topp_renorm,
    )

    if not fused_topk_topp_available:
        pytest.skip("requires fused_topk_topp CUDA extension")

    vocab, rows = 1024, 3
    logits = torch.full((rows, vocab), -4.0, device="cuda", dtype=torch.float32)
    logits[0, 17] = 2.5
    logits[1, [9, 255]] = 3.0
    logits[2, [0, 512, 1023]] = 1.5
    probs = torch.softmax(logits, dim=-1)
    top_ks = torch.tensor([64, 12, 1], device="cuda", dtype=torch.int32)
    top_ps = torch.tensor([0.9, 0.8, 0.9], device="cuda", dtype=torch.float32)
    expected = torch_small_vocab_topk_topp_renorm(probs.clone(), top_ks, top_ps)
    fused_topk_topp_renorm(
        probs,
        top_ks,
        top_ps,
        workspace=torch.empty(
            fused_topk_topp_workspace_size(rows, vocab),
            device="cuda",
            dtype=torch.uint8,
        ),
        out=probs,
        in_place_skip=True,
    )
    torch.testing.assert_close(expected, probs, atol=0, rtol=0)
    assert expected.argmax(dim=-1).tolist() == [17, 9, 0]


@dataclass(frozen=True)
class _OuterInnerIfNodeFixture:
    """Captured graph test inputs shared across outer renorm and inner DSpark.

    Attributes:
        vocab: Vocabulary size used by both outer renorm and DSpark sampling.
        rows: Batch size of the captured decode step.
        markov: Vanilla Markov projection fixture for DSpark block sampling.
        ws: Preallocated DSpark sampled workspace bound to ``backend``.
        slots: Request pool slot indices for active rows.
        write_slots: Destination slot indices for recorded draft probabilities.
        outer_source: Mutable source probabilities copied before outer renorm.
        outer_probs: Working buffer mutated by outer ``fused_topk_topp_renorm``.
        outer_top_ks: Top-k limits passed to outer ``fused_topk_topp_renorm``.
        outer_top_ps: Top-p limits passed to outer ``fused_topk_topp_renorm``.
        outer_ws: Scratch workspace for outer ``fused_topk_topp_renorm``.
        source_logits: Mutable base logits copied into ``work_logits`` per step.
        work_logits: Working logits buffer consumed in place by DSpark sampling.
        start_pos: Per-row starting positions for Philox RNG sampling.
        anchors: Per-row anchor token IDs for Markov lookahead.
        draft_probs: Output buffer storing recorded DSpark proposal probs.
        output: Output buffer storing sampled DSpark draft token IDs.
    """

    vocab: int
    rows: int
    markov: DSparkVanillaMarkov
    ws: object
    slots: torch.Tensor
    write_slots: torch.Tensor
    outer_source: torch.Tensor
    outer_probs: torch.Tensor
    outer_top_ks: torch.Tensor
    outer_top_ps: torch.Tensor
    outer_ws: torch.Tensor
    source_logits: torch.Tensor
    work_logits: torch.Tensor
    start_pos: torch.Tensor
    anchors: torch.Tensor
    draft_probs: torch.Tensor
    output: torch.Tensor


def _build_outer_inner_if_node_fixture(
    gen: torch.Generator,
) -> _OuterInnerIfNodeFixture:
    """Build fixture state for outer renorm and inner DSpark IF-node test."""
    from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_workspace_size

    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        dspark_sampled_workspace,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.backends.sonic import SonicSamplingBackend
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    vocab, rows, block, rank, pool_rows = 8256, 4, 2, 64, 10
    embedding = VocabParallelEmbedding(vocab, rank, params_dtype=torch.bfloat16).to(
        "cuda"
    )
    projection = ParallelLMHead(vocab, rank, params_dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        embedding.weight.copy_(
            (
                torch.randint(
                    -3, 4, (vocab, rank), device="cuda", generator=gen
                ).float()
                / 8.0
            ).to(torch.bfloat16)
        )
        projection.weight.copy_(
            (
                torch.randint(
                    -3, 4, projection.weight.shape, device="cuda", generator=gen
                ).float()
                / 8.0
            ).to(torch.bfloat16)
        )
    markov = DSparkVanillaMarkov(embedding, projection)

    backend = SonicSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            max_bs=rows,
            max_draft_tokens_per_req=block + 1,
            max_req_pool_size=pool_rows - 1,
            vocab_size=vocab,
            device="cuda",
            enable_packed_verify=False,
        )
    )
    params = [
        SamplingParams(temperature=1.0, top_k=12, top_p=0.9, seed=101),
        SamplingParams(temperature=1.0, top_k=-1, top_p=0.85, seed=102),
        SamplingParams(temperature=0.0, top_k=-1, top_p=1.0, seed=103),
        SamplingParams(temperature=1.0, top_k=-1, top_p=1.0, seed=104),
    ]
    for i, param in enumerate(params):
        param.resolve_seed(f"outer-inner-{i}")
        param.normalize(None)
    slots_list = [2, 5, 7, 9]
    write_slots_list = [1, 4, 6, 8]
    backend.prepare_step(
        [f"outer-inner-{i}" for i in range(rows)],
        slots_list,
        params,
        block + 1,
    )
    slots = torch.tensor(slots_list, device="cuda", dtype=torch.int64)
    write_slots = torch.tensor(write_slots_list, device="cuda", dtype=torch.int64)
    ws = dspark_sampled_workspace(
        max_rows=rows,
        vocab_size=vocab,
        rank=rank,
        embed_dtype=embedding.weight.dtype,
        pools=backend.speculative_sampling_pools(),
        topk_topp_workspace_bytes=backend.dspark_topk_topp_workspace_size(rows, vocab),
        renorm_probs=backend.renorm_dspark_probabilities,
        device="cuda",
        is_batch_uncut=None,
    )
    assert ws.kernel_ws.draw_stats is not None
    assert ws.kernel_ws.any_filtered is not None
    assert ws.topk_topp_ws is not None

    outer_source = torch.softmax(
        torch.randn((rows, vocab), device="cuda", generator=gen), dim=-1
    )
    source_logits = torch.randn(
        (rows, block, projection.num_embeddings_per_partition),
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    return _OuterInnerIfNodeFixture(
        vocab=vocab,
        rows=rows,
        markov=markov,
        ws=ws,
        slots=slots,
        write_slots=write_slots,
        outer_source=outer_source,
        outer_probs=torch.empty_like(outer_source),
        outer_top_ks=torch.tensor(
            [12, 1 << 30, 1, 1 << 30], dtype=torch.int32, device="cuda"
        ),
        outer_top_ps=torch.tensor(
            [0.9, 0.85, 1.0, 1.0], dtype=torch.float32, device="cuda"
        ),
        outer_ws=torch.empty(
            (fused_topk_topp_workspace_size(rows, vocab),),
            dtype=torch.uint8,
            device="cuda",
        ),
        source_logits=source_logits,
        work_logits=torch.empty_like(source_logits),
        start_pos=torch.tensor([17, 53, 97, 149], device="cuda", dtype=torch.int64),
        anchors=torch.tensor([3, 19, 41, 83], device="cuda", dtype=torch.int32),
        draft_probs=torch.full(
            (pool_rows, block, vocab), -5.0, device="cuda", dtype=torch.float32
        ),
        output=torch.empty((rows, block), device="cuda", dtype=torch.int32),
    )


def _assert_outer_inner_transition_matches_eager(
    fx: _OuterInnerIfNodeFixture,
    graph: torch.cuda.CUDAGraph,
    stream: torch.cuda.Stream,
    run_step,
    captured: torch.Tensor,
    gen: torch.Generator,
    ks: list[int],
    ps: list[float],
    expect_filtered: bool,
) -> None:
    """Replay one filter transition and compare graph outputs against eager."""
    fx.ws.pools.top_k[fx.slots] = torch.tensor(ks, dtype=torch.int32, device="cuda")
    fx.ws.pools.top_p[fx.slots] = torch.tensor(ps, dtype=torch.float32, device="cuda")
    fx.outer_source.copy_(
        torch.softmax(
            torch.randn((fx.rows, fx.vocab), device="cuda", generator=gen), dim=-1
        )
    )
    fx.source_logits.normal_(generator=gen)
    fx.start_pos.add_(31)
    fx.anchors.copy_((fx.anchors + 11) % fx.vocab)
    fx.draft_probs.fill_(-5.0)
    fx.ws.kernel_ws.probs.fill_(float("nan"))

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()

    assert bool(fx.ws.kernel_ws.any_filtered.item()) == expect_filtered
    captured_outer = fx.outer_probs.clone()
    captured_tokens = captured.clone()
    captured_draft_probs = fx.draft_probs[fx.write_slots].clone()

    fx.draft_probs.fill_(-5.0)
    eager_tokens = torch.empty_like(captured_tokens)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_step(eager_tokens)
    stream.synchronize()

    torch.testing.assert_close(captured_outer, fx.outer_probs, atol=0, rtol=0)
    assert torch.equal(captured_tokens, eager_tokens)
    torch.testing.assert_close(
        captured_draft_probs,
        fx.draft_probs[fx.write_slots],
        atol=0,
        rtol=0,
    )


def test_outer_fused_topk_topp_and_inner_dspark_if_node_in_same_cuda_graph(
    monkeypatch,
):
    """Outer fused_topk_topp_renorm and inner IF-node DSpark capture coexist.

    Reproduces the full decode CUDA graph sequence where target verification
    calls ``fused_topk_topp_renorm`` in the outer graph (forking onto the
    per-device side stream) before DSpark calls ``fused_topk_topp_renorm``
    inside a conditional IF node. Both ``any_filtered=False`` and
    ``any_filtered=True`` replays must match eager execution exactly.
    """
    from tokenspeed_kernel.ops.sampling import capturing_cuda_graph_for_if_node
    from tokenspeed_kernel.ops.sampling.cuda import (
        fused_topk_topp_available,
        fused_topk_topp_renorm,
    )
    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (
        sample_dspark_block_sampled_inplace,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    if not current_platform().is_nvidia or not fused_topk_topp_available:
        pytest.skip("requires NVIDIA CUDA with fused_topk_topp extension")
    try:
        _ = torch.cuda.CUDAGraph.get_currently_capturing_graph
        _ = torch.cuda.CUDAGraph.begin_capture_to_if_node
        _ = torch.cuda.CUDAGraph.end_capture_to_conditional_node
    except AttributeError:
        pytest.skip("requires PyTorch CUDA graph conditional IF-node API")

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", True)
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "standard"
    )

    gen = torch.Generator(device="cuda").manual_seed(79)
    fx = _build_outer_inner_if_node_fixture(gen)

    def run_step(out_tokens: torch.Tensor) -> torch.Tensor:
        fx.outer_probs.copy_(fx.outer_source)
        fused_topk_topp_renorm(
            fx.outer_probs,
            fx.outer_top_ks,
            fx.outer_top_ps,
            workspace=fx.outer_ws,
            out=fx.outer_probs,
            in_place_skip=True,
        )
        fx.work_logits.copy_(fx.source_logits)
        return sample_dspark_block_sampled_inplace(
            fx.work_logits,
            fx.anchors,
            fx.markov,
            fx.slots,
            fx.write_slots,
            fx.start_pos,
            fx.draft_probs,
            fx.ws,
            fx.vocab,
            out_tokens,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_step(fx.output)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            assert capturing_cuda_graph_for_if_node(fx.work_logits.device) is not None
            captured = run_step(fx.output)

        transitions = [
            ([1 << 30] * fx.rows, [1.0] * fx.rows, False),
            ([12, 1 << 30, 1, 1 << 30], [0.9, 0.85, 1.0, 1.0], True),
            ([1] * fx.rows, [1.0] * fx.rows, False),
            ([1 << 30] * fx.rows, [0.85] * fx.rows, True),
            ([16] * fx.rows, [0.9] * fx.rows, True),
            ([1 << 30] * fx.rows, [1.0] * fx.rows, False),
        ]
        for ks, ps, expect_filtered in transitions:
            _assert_outer_inner_transition_matches_eager(
                fx, graph, stream, run_step, captured, gen, ks, ps, expect_filtered
            )
    finally:
        stream.synchronize()
        graph.reset()
