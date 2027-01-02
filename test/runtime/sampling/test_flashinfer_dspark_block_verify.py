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

"""flashinfer block-verifies sampled DeepSeek V4.1 DSpark Markov drafts.

Under ``--speculative-rejection-sample-method block`` the native V4.1 DSpark
drafter samples each Markov step from the request's filtered law and records
that law in ``draft_probs`` with the flashinfer backend's pools and renorm
(``sample_dspark_block_sampled``). Verify then runs block verification against
whole target rows, so the emitted tokens follow the target's joint law. With
``--enable-dp-local-cuda-graph`` each attention-DP rank replays the drafting
and verify graph of its own request capacity, an idle rank replaying the
smallest capacity over padding rows only.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

# The repository's test/ directory: it holds ci_system and sits next to
# tokenspeed-kernel/, whose test helpers this file loads.
_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="The flashinfer sampling backend runs on NVIDIA GPUs.",
)

from tokenspeed_kernel.ops.sampling import cuda as cuda_sampling  # noqa: E402
from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_available  # noqa: E402
from tokenspeed_kernel.ops.sampling.flashinfer import softmax  # noqa: E402
from tokenspeed_kernel.ops.sampling.triton import (  # noqa: E402
    block_verify,
    common,
    dspark_markov,
    large_vocab_softmax,
    positions,
    synthetic,
    verify_coins,
)
from tokenspeed_kernel.platform import current_platform  # noqa: E402
from tokenspeed_kernel.thirdparty.deepgemm import has_cublaslt_gemm_nt  # noqa: E402

from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import (  # noqa: E402
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.models.deepseek_v41_dspark_heads import (  # noqa: E402
    DsparkSampledWorkspace,
    DSparkVanillaMarkov,
    dspark_sampled_workspace,
    sample_dspark_block_sampled,
    sample_dspark_block_sampled_inplace,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.flashinfer import (  # noqa: E402
    FlashInferSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    DRAFT_REJECT_THRESHOLD,
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.sampling_params import (  # noqa: E402
    _TOP_K_DISABLED,
    SamplingParams,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="the flashinfer sampling backend runs on NVIDIA GPUs",
)

VOCAB = 1024
# Request slots 1..POOL - 1 are live; POOL is the padding slot that graph
# padding rows read and write, as ``max_req_pool_size`` is in the runtime.
POOL = 8
BLOCK = 2
WIDTH = BLOCK + 1
RANK = 16
# Target and draft mass sit on the first SUPPORT tokens.
SUPPORT = 6
ITERS = 4000


def _backend(
    monkeypatch,
    max_bs: int,
    *,
    rejection_method: str,
    synthetic_acceptance_length: float | None,
    vocab: int = VOCAB,
) -> FlashInferSamplingBackend:
    """A flashinfer verifier for fixed-width sampled chains.

    Args:
        monkeypatch: Pytest fixture scoping the server-args overrides.
        max_bs: Maximum request rows per verify step.
        rejection_method: Speculative rejection sampling method.
        synthetic_acceptance_length: Forced acceptance length, or ``None``.
        vocab: Target vocabulary size.

    Returns:
        The configured ``FlashInferSamplingBackend``.
    """
    monkeypatch.setitem(
        global_server_args_dict,
        "speculative_rejection_sample_method",
        rejection_method,
    )
    monkeypatch.setitem(global_server_args_dict, "enable_dsv41_adaptive_dspark", False)
    backend = FlashInferSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=synthetic_acceptance_length,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=max_bs,
            max_draft_tokens_per_req=WIDTH,
            max_req_pool_size=POOL,
            vocab_size=vocab,
            device="cuda",
        )
    )
    assert backend.block_verify == (rejection_method == "block")
    return backend


def _admit(backend: FlashInferSamplingBackend, params: list[SamplingParams]) -> None:
    """Admit one request per entry of ``params`` into slots 1, 2, ..."""
    for i, sp in enumerate(params):
        sp.verify(VOCAB)
        sp.resolve_seed(f"dspark-block-{i}")
        sp.normalize(None)
    backend.prepare_step(
        admission_ids=[100 + i for i in range(len(params))],
        request_pool_indices=list(range(1, len(params) + 1)),
        sampling_params_list=params,
        num_tokens_per_req=WIDTH,
    )


def _markov_head() -> DSparkVanillaMarkov:
    """A small bigram head whose bias makes step 2's law depend on step 1."""
    embedding = VocabParallelEmbedding(VOCAB, RANK, params_dtype=torch.bfloat16)
    projection = ParallelLMHead(VOCAB, RANK, params_dtype=torch.bfloat16)
    with torch.no_grad():
        embedding.weight.normal_(std=0.25)
        projection.weight.normal_(std=0.25)
    return DSparkVanillaMarkov(embedding.to("cuda"), projection.to("cuda"))


def _workspace(backend: FlashInferSamplingBackend, rows: int) -> DsparkSampledWorkspace:
    """The drafter's sampled workspace over the verifier's pools and renorm."""
    return dspark_sampled_workspace(
        max_rows=rows,
        vocab_size=VOCAB,
        rank=RANK,
        embed_dtype=torch.bfloat16,
        pools=backend.speculative_sampling_pools(),
        topk_topp_workspace_bytes=backend.dspark_topk_topp_workspace_size(rows, VOCAB),
        renorm_probs=backend.renorm_dspark_probabilities,
        device=torch.device("cuda"),
        is_batch_uncut=None,
    )


def _supported_logits(rows: int, scale: float) -> torch.Tensor:
    """FP32 ``[rows, VOCAB]`` logits with all real mass on SUPPORT tokens."""
    logits = torch.full((rows, VOCAB), -40.0)
    logits[:, :SUPPORT] = torch.randn(rows, SUPPORT) * scale
    return logits


def _draft_probs() -> torch.Tensor:
    """The runtime's proposal table: no proposal yet, zero bonus row."""
    table = torch.full(
        (POOL + 1, WIDTH, VOCAB), DRAFT_REJECT_THRESHOLD + 1, device="cuda"
    )
    table[:, -1] = 0.0
    return table


def _chi2_deviate(counts: torch.Tensor, probs: torch.Tensor, total: int) -> float:
    """Normal deviate of the chi-square statistic over cells expecting >= 20."""
    keep = probs * total >= 20
    observed = counts[keep].double()
    expected = probs[keep].double() * total
    chi2 = (((observed - expected) ** 2) / expected).sum().item()
    dof = int(keep.sum().item()) - 1
    return (chi2 - dof) / math.sqrt(2 * dof)


@pytest.mark.parametrize(
    "method,numerics,vocab,use_fast_path",
    [
        ("block", "auto", 65536, True),
        ("synthetic", "auto", 65539, True),
        ("block", "auto", 24575, False),
        ("block", "auto", 32768, False),
        ("synthetic", "auto", 65535, False),
        ("standard", "auto", 65536, False),
    ],
)
@torch.inference_mode()
def test_verify_target_law_on_filter_changes(
    monkeypatch, method, numerics, vocab, use_fast_path
):
    """One graph must handle every filter and preserve exact fallback rounding."""
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    backend = _backend(
        monkeypatch,
        2,
        rejection_method=method,
        synthetic_acceptance_length=2.0 if method == "synthetic" else None,
        vocab=vocab,
    )
    rows = 2 * WIDTH
    generator = torch.Generator(device="cuda").manual_seed(129)
    logits = torch.randn(rows, vocab, generator=generator, device="cuda").bfloat16()
    logits[:, [13, vocab - 1]] = 6
    temps = torch.linspace(0.7, 1.3, rows, device="cuda")
    ks = torch.full((rows,), _TOP_K_DISABLED, device="cuda", dtype=torch.int32)
    ps = torch.ones(rows, device="cuda")

    def target():
        return backend._native_verify_probabilities(logits, temps, ks, ps)

    target()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = target()
    for mode in ("open", "mixed", "greedy", "open"):
        ks.fill_(_TOP_K_DISABLED)
        ps.fill_(1)
        if mode == "mixed":
            ks[1] = 1
            ks[2:4] = 50
            ps[3:5] = 0.95
        elif mode == "greedy":
            ks.fill_(1)
        graph.replay()
        plain = softmax(logits, temperature=temps)
        expected = backend._filter_target_probs(logits, plain, ks, ps)
        if use_fast_path and backend._uses_fused_filter(logits):
            uncut = (ks == _TOP_K_DISABLED) & (ps == 1)
            expected[uncut] = plain[uncut]
            expected[ks == 1] = 0
            expected[ks == 1, 13] = 1
        assert torch.equal(actual, expected)
        assert torch.equal(actual, target())


@pytest.mark.parametrize("base_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_block_verified_markov_drafts_follow_the_target_joint_law(
    monkeypatch, base_dtype: torch.dtype
):
    """Two emitted tokens follow the target's joint law under block verify.

    Each round samples a two-step Markov chain per request and block-verifies
    it. A round that emits one token is continued by a draw from the target
    law of the next position, so the first two tokens must follow
    ``p0 x p1`` whatever the draft accepted. Every accepted length occurs.
    """
    torch.manual_seed(97)
    rows = 4
    temperature = 0.9
    backend = _backend(
        monkeypatch,
        rows,
        rejection_method="block",
        synthetic_acceptance_length=None,
    )
    params = [
        SamplingParams(temperature=temperature, top_k=-1, top_p=1.0)
        for _ in range(rows)
    ]
    _admit(backend, params)
    admission_ids = list(range(1, rows + 1))
    pool_indices = list(range(1, rows + 1))
    slots = torch.arange(1, rows + 1, dtype=torch.int64, device="cuda")
    target = _supported_logits(WIDTH, 1.0)
    laws = torch.softmax(target / temperature, dim=-1)
    target_logits = target.cuda().repeat(rows, 1)
    # Proposals: the first two target rows plus noise on the same support.
    base_logits = target[:BLOCK].repeat(rows, 1, 1)
    base_logits[..., :SUPPORT] += torch.randn(rows, BLOCK, SUPPORT) * 0.7
    base_logits = base_logits.to(device="cuda", dtype=base_dtype)
    markov = _markov_head()
    workspace = _workspace(backend, rows)
    draft_probs = _draft_probs()
    candidates = torch.zeros(rows, WIDTH, dtype=torch.int32, device="cuda")
    frontier = torch.zeros(POOL + 1, dtype=torch.int32, device="cuda")
    start_pos = torch.zeros(rows, dtype=torch.int64, device="cuda")
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=frontier,
        vocab_size=VOCAB,
        device="cuda",
        draft_probs=draft_probs,
    )
    joint = torch.zeros(VOCAB * VOCAB, dtype=torch.int64, device="cuda")
    lengths_seen = torch.zeros(WIDTH + 1, dtype=torch.int64, device="cuda")
    next_law = laws[1].cuda()
    for step in range(ITERS):
        start_pos.fill_(step * WIDTH)
        frontier.fill_(step * WIDTH)
        backend.prepare_step(admission_ids, pool_indices, params, WIDTH)
        sample_dspark_block_sampled(
            base_logits,
            candidates[:, 0],
            markov,
            slots,
            slots,
            start_pos,
            draft_probs,
            workspace,
            VOCAB,
            candidates[:, 1:],
        )
        predict, lengths = backend.verify(
            LogitsProcessorOutput(next_token_logits=target_logits),
            info,
            candidates,
            tree=None,
        )
        emitted = predict.view(rows, WIDTH).long()
        continuation = torch.multinomial(next_law, rows, replacement=True)
        second = torch.where(lengths >= 2, emitted[:, 1], continuation)
        joint.index_add_(
            0,
            emitted[:, 0] * VOCAB + second,
            torch.ones_like(second, dtype=torch.int64),
        )
        lengths_seen.index_add_(
            0, lengths.long(), torch.ones_like(second, dtype=torch.int64)
        )

    total = ITERS * rows
    expected = torch.outer(laws[0], laws[1]).flatten()
    joint = joint.cpu()
    assert joint.view(VOCAB, VOCAB)[SUPPORT:].sum() == 0
    assert joint.view(VOCAB, VOCAB)[:, SUPPORT:].sum() == 0
    deviate = _chi2_deviate(joint, expected, total)
    assert abs(deviate) < 5.0, deviate
    lengths_seen = lengths_seen.cpu()
    assert lengths_seen[0] == 0
    assert (lengths_seen[1:] > total // 100).all(), lengths_seen


def _kernel_test_utils():
    """tokenspeed-kernel's test helpers, for ``assert_no_triton_compile``."""
    path = _TEST_DIR.parent / "tokenspeed-kernel" / "test" / "utils.py"
    spec = importlib.util.spec_from_file_location("block_kernel_test_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)
    return utils


@dataclass(frozen=True)
class _Round:
    """Persistent drafting and verify inputs that every captured graph slices.

    Attributes:
        backend: The block-verifying flashinfer sampler.
        markov: The drafter's bigram head.
        workspace: The drafter's sampled workspace.
        draft_probs: ``[POOL + 1, WIDTH, VOCAB]`` recorded proposal laws.
        slots: ``[rows]`` int64 request slot of each row, POOL for padding.
        start_pos: ``[rows]`` int64 positions keying the proposal draws.
        frontier: ``[POOL + 1]`` int32 cache lengths keying the verify coins.
        base_logits: ``[rows, BLOCK, VOCAB]`` FP32 draft base logits.
        target_logits: ``[rows * WIDTH, VOCAB]`` FP32 target logits.
        candidates: ``[rows, WIDTH]`` int32 anchors, then the proposals.
    """

    backend: FlashInferSamplingBackend
    markov: DSparkVanillaMarkov
    workspace: DsparkSampledWorkspace
    draft_probs: torch.Tensor
    slots: torch.Tensor
    start_pos: torch.Tensor
    frontier: torch.Tensor
    base_logits: torch.Tensor
    target_logits: torch.Tensor
    candidates: torch.Tensor


def _busy_round(
    monkeypatch,
    *,
    rejection_method: str,
    synthetic_acceptance_length: float | None,
) -> _Round:
    """Three live requests with mixed filters, then one padding row.

    Args:
        monkeypatch: Pytest fixture scoping the server-args overrides.
        rejection_method: ``"block"`` or ``"synthetic"``.
        synthetic_acceptance_length: Forced acceptance length, or ``None``.

    Returns:
        The staged ``_Round`` holding persistent drafting and verify tensors.
    """
    rows = 4
    backend = _backend(
        monkeypatch,
        rows,
        rejection_method=rejection_method,
        synthetic_acceptance_length=synthetic_acceptance_length,
    )
    _admit(
        backend,
        [
            SamplingParams(temperature=0.8, top_k=-1, top_p=0.9),
            SamplingParams(temperature=0.7, top_k=32, top_p=0.95),
            SamplingParams(temperature=0.0, top_k=-1, top_p=1.0),
        ],
    )
    frontier = torch.zeros(POOL + 1, dtype=torch.int32, device="cuda")
    frontier[1:4] = torch.tensor([301, 41, 381], dtype=torch.int32)
    candidates = torch.zeros(rows, WIDTH, dtype=torch.int32, device="cuda")
    candidates[:, 0] = torch.tensor([7, 11, 13, 0], dtype=torch.int32)
    return _Round(
        backend=backend,
        markov=_markov_head(),
        workspace=_workspace(backend, rows),
        draft_probs=_draft_probs(),
        slots=torch.tensor([1, 2, 3, POOL], dtype=torch.int64, device="cuda"),
        start_pos=torch.tensor([300, 40, 380, 0], dtype=torch.int64, device="cuda"),
        frontier=frontier,
        base_logits=torch.randn(rows, BLOCK, VOCAB, device="cuda"),
        target_logits=torch.randn(rows * WIDTH, VOCAB, device="cuda"),
        candidates=candidates,
    )


def _run_round(state: _Round, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Draft in place and block-verify the first ``capacity`` rows.

    Clones the active slice of ``state.base_logits`` inside the captured
    region so ``sample_dspark_block_sampled_inplace`` mirrors the drafter's
    in-place accumulation into freshly produced base logits.

    Returns:
        The verifier's ``[capacity * WIDTH]`` int32 predictions and
        ``[capacity]`` int32 emitted lengths, views of its output buffers.
    """
    rows = slice(0, capacity)
    step_logits = state.base_logits[rows].clone()
    sample_dspark_block_sampled_inplace(
        step_logits,
        state.candidates[rows, 0],
        state.markov,
        state.slots[rows],
        state.slots[rows],
        state.start_pos[rows],
        state.draft_probs,
        state.workspace,
        VOCAB,
        state.candidates[rows, 1:],
    )
    return state.backend.verify(
        LogitsProcessorOutput(
            next_token_logits=state.target_logits[: capacity * WIDTH]
        ),
        SamplingBatchInfo(
            req_pool_indices=state.slots[rows],
            valid_cache_lengths=state.frontier,
            vocab_size=VOCAB,
            device="cuda",
            draft_probs=state.draft_probs,
        ),
        state.candidates[rows],
        tree=None,
    )


def _assert_emitted_tokens_valid(predict: torch.Tensor, lengths: torch.Tensor) -> None:
    """Each row emits 1..WIDTH tokens, all inside the vocabulary."""
    assert ((lengths >= 1) & (lengths <= WIDTH)).all()
    emitted = torch.arange(WIDTH, device="cuda") < lengths[:, None]
    tokens = predict.view(-1, WIDTH)[emitted]
    assert ((tokens >= 0) & (tokens < VOCAB)).all()


def _assert_busy_replay_matches_eager(
    state: _Round, capacity: int, stream: torch.cuda.Stream
) -> tuple[torch.Tensor, torch.Tensor]:
    """A captured round reproduces the eager round's outputs and laws.

    Returns:
        ``(predict, lengths)`` from the verified eager round.
    """
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        predict, lengths = (t.clone() for t in _run_round(state, capacity))
    stream.synchronize()
    proposals = state.candidates[:capacity].clone()
    laws = state.draft_probs.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        graph_predict, graph_lengths = _run_round(state, capacity)
    state.candidates[:capacity, 1:] = -1
    # Drafting writes only the BLOCK proposal columns; the bonus column stays
    # zero.
    state.draft_probs[state.slots[:capacity], :BLOCK] = -5.0
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    torch.testing.assert_close(graph_predict, predict, rtol=0, atol=0)
    torch.testing.assert_close(graph_lengths, lengths, rtol=0, atol=0)
    torch.testing.assert_close(state.candidates[:capacity], proposals, rtol=0, atol=0)
    torch.testing.assert_close(state.draft_probs, laws, rtol=0, atol=0)
    _assert_emitted_tokens_valid(predict, lengths)
    graph.reset()
    return predict, lengths


def _assert_idle_replay_stays_on_padding(
    state: _Round, capacity: int, stream: torch.cuda.Stream
) -> tuple[torch.Tensor, torch.Tensor]:
    """A round over padding rows only leaves every live slot's laws alone.

    Padding rows share the padding slot, so their recorded laws race and only
    the outputs' validity is checked.

    Returns:
        ``(predict, lengths)`` from the captured idle replay.
    """
    state.slots[:capacity] = POOL
    live_laws = state.draft_probs[:POOL].clone()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run_round(state, capacity)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        predict, lengths = _run_round(state, capacity)
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    _assert_emitted_tokens_valid(predict, lengths)
    torch.testing.assert_close(state.draft_probs[:POOL], live_laws, rtol=0, atol=0)
    graph.reset()
    return predict, lengths


@torch.inference_mode()
def test_dp_local_capacities_replay_drafting_and_block_verify(monkeypatch):
    """Every local request capacity replays drafting and block verify.

    DP-local ranks replay different capacities of one ladder: the busy rank
    capacity 4 with three live requests and a padding row, bit-exact against
    its eager round, and the idle rank capacity 2 over padding rows only.
    After the busy capacity warms the kernels, neither capacity compiles a
    Triton kernel.
    """
    torch.manual_seed(5)
    state = _busy_round(
        monkeypatch,
        rejection_method="block",
        synthetic_acceptance_length=None,
    )
    utils = _kernel_test_utils()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with utils.recorded_triton_launches() as launched:
        with torch.cuda.stream(stream):
            _run_round(state, 4)
    stream.synchronize()
    if fused_topk_topp_available and has_cublaslt_gemm_nt():
        assert state.workspace.kernel_ws.draw_stats is not None
        assert "_dspark_markov_stage1_readonly_kernel" in launched
    kernels = (
        block_verify._prefix_ratios,
        block_verify._residual_mass,
        block_verify._select_prefix,
        block_verify._sample_residual,
        common._gather_and_expand_scalars_kernel,
        positions._prepare_sampling_offsets,
        verify_coins._chain_verify_coins,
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
    with utils.assert_no_triton_compile(*kernels):
        _assert_busy_replay_matches_eager(state, 4, stream)
        _assert_idle_replay_stays_on_padding(state, 2, stream)


@torch.inference_mode()
def test_dp_local_capacities_replay_drafting_and_synthetic_verify(monkeypatch):
    """Every local request capacity replays drafting and synthetic verify.

    DP-local ranks replay capacity 4 (three live requests and a padding row)
    and capacity 2 (padding rows only) with a forced synthetic acceptance
    length of 2. The busy replay matches eager bit-exactly, every row emits
    length 2, the idle replay leaves live slots untouched, and neither
    capacity compiles a Triton kernel after warm-up.
    """
    torch.manual_seed(6)
    state = _busy_round(
        monkeypatch,
        rejection_method="synthetic",
        synthetic_acceptance_length=2.0,
    )
    utils = _kernel_test_utils()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with utils.recorded_triton_launches() as launched:
        with torch.cuda.stream(stream):
            _run_round(state, 4)
    stream.synchronize()
    if fused_topk_topp_available and has_cublaslt_gemm_nt():
        assert state.workspace.kernel_ws.draw_stats is not None
        assert "_dspark_markov_stage1_readonly_kernel" in launched
    kernels = (
        synthetic._synthetic_target_partials,
        synthetic._synthetic_target_reduce,
        synthetic._write_synthetic_outputs,
        common._gather_and_expand_scalars_kernel,
        positions._prepare_sampling_offsets,
        verify_coins._chain_verify_coins,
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
    with utils.assert_no_triton_compile(*kernels):
        _, busy_lengths = _assert_busy_replay_matches_eager(state, 4, stream)
        _, idle_lengths = _assert_idle_replay_stays_on_padding(state, 2, stream)
    assert (busy_lengths == 2).all()
    assert (idle_lengths == 2).all()


@pytest.mark.parametrize("method", ["standard", "synthetic"])
@torch.inference_mode()
def test_large_vocab_deferred_verify_cuda_graph_filter_transitions(
    monkeypatch, method: str
) -> None:
    """Deferred verify replays one CUDA graph across all filter modes."""
    if not fused_topk_topp_available:
        pytest.skip("requires fused Top-K/Top-P extension")
    vocab = 65536
    rows = 4
    backend = _backend(
        monkeypatch,
        rows,
        rejection_method=method,
        synthetic_acceptance_length=2.0 if method == "synthetic" else None,
        vocab=vocab,
    )
    gen = torch.Generator(device="cuda").manual_seed(307)
    logits = torch.randn((rows * WIDTH, vocab), device="cuda", generator=gen).bfloat16()
    draft_probs = torch.softmax(
        torch.randn((POOL + 1, WIDTH, vocab), device="cuda", generator=gen), dim=-1
    )
    candidates = torch.randint(
        0, vocab, (rows, WIDTH), dtype=torch.int32, device="cuda", generator=gen
    )
    slots = torch.arange(1, rows + 1, dtype=torch.int64, device="cuda")
    frontier = torch.arange(POOL + 1, dtype=torch.int32, device="cuda") * 13
    info = SamplingBatchInfo(
        req_pool_indices=slots,
        valid_cache_lengths=frontier,
        vocab_size=vocab,
        device="cuda",
        draft_probs=draft_probs,
    )

    def run_verify() -> tuple[torch.Tensor, torch.Tensor]:
        return backend.verify(
            LogitsProcessorOutput(next_token_logits=logits),
            info,
            candidates,
            tree=None,
        )

    def set_filters(mode: str) -> None:
        backend._temperature_pool[1 : rows + 1].fill_(0.9)
        backend._top_k_pool[1 : rows + 1].fill_(_TOP_K_DISABLED)
        backend._top_p_pool[1 : rows + 1].fill_(1.0)
        if mode == "mixed":
            backend._top_k_pool[1] = 1
            backend._top_k_pool[2] = 32
            backend._top_p_pool[3] = 0.9
        elif mode == "greedy":
            backend._top_k_pool[1 : rows + 1].fill_(1)
        elif mode == "top_p":
            backend._top_p_pool[1 : rows + 1].fill_(0.95)
        elif mode == "top_k":
            backend._top_k_pool[1 : rows + 1].fill_(64)

    utils = _kernel_test_utils()
    stream = torch.cuda.Stream()
    set_filters("open")
    backend.prepare_capture(rows, WIDTH)
    stream.wait_stream(torch.cuda.current_stream())
    with utils.recorded_triton_launches() as launched:
        with torch.cuda.stream(stream):
            run_verify()
    stream.synchronize()
    assert "_triton_softmax_pass2_deferred" in launched
    assert "_triton_chain_verify_accept" in launched

    kernels = (
        large_vocab_softmax._triton_softmax_pass1,
        large_vocab_softmax._triton_softmax_pass2_deferred,
        cuda_sampling._triton_chain_verify_accept,
        cuda_sampling._triton_chain_verify_tile_mass,
        cuda_sampling._triton_chain_verify_sample,
        synthetic._synthetic_target_partials,
        synthetic._synthetic_target_reduce,
        synthetic._write_synthetic_outputs,
        common._gather_and_expand_scalars_kernel,
        positions._prepare_sampling_offsets,
        verify_coins._chain_verify_coins,
    )
    with utils.assert_no_triton_compile(*kernels):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_predict, g_lengths = run_verify()
        for mode in ("open", "mixed", "greedy", "top_p", "top_k", "open"):
            set_filters(mode)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
                got_p, got_l = g_predict.clone(), g_lengths.clone()
                eager_p, eager_l = run_verify()
            stream.synchronize()
            assert torch.equal(got_p, eager_p)
            assert torch.equal(got_l, eager_l)
            if method == "synthetic":
                assert (got_l == 2).all()
        graph.reset()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
