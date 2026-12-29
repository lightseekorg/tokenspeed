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

"""SM100 DeepGEMM BF16 fused router GEMM + sqrt-softplus top-k tests."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.moe import deep_gemm as deep_gemm_moe
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.selection import NoKernelFoundError
from tokenspeed_kernel.thirdparty.cuda import mega_gate as mega_gate_mod
from tokenspeed_kernel.thirdparty.cuda.mega_gate import (
    MEGA_GATE_MAX_TOKENS,
    MEGA_GATE_MIN_TOKENS,
    _mega_gate_candidates,
    _mega_gate_heuristic_key,
    bf16_mega_gate,
    is_bf16_mega_gate_available,
    mega_gate_warmup_token_counts,
)
from tokenspeed_kernel.workspace import register_workspace_region

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major != 10
    or not is_bf16_mega_gate_available(),
    reason="requires SM100-family GPU and deep_gemm.bf16_mega_gate",
)


def _reference_sqrt_softplus_topk(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    top_k: int,
    *,
    routed_scaling_factor: float,
    correction_bias: torch.Tensor | None = None,
    image_bias: torch.Tensor | None = None,
    image_token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = hidden_states.float() @ gate_weight.float().T
    scores = F.softplus(logits).sqrt()
    bias = torch.zeros_like(scores)
    if correction_bias is not None:
        bias = bias + correction_bias
    if image_bias is not None:
        bias = torch.where(image_token_mask.unsqueeze(-1), image_bias, bias)
    topk_ids = torch.topk(scores + bias, k=top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, topk_ids)
    weights = (weights / weights.sum(dim=-1, keepdim=True)) * routed_scaling_factor
    return weights, topk_ids


def _canonicalize_routes(weights: torch.Tensor, ids: torch.Tensor):
    order = torch.argsort(ids, dim=-1)
    return weights.gather(1, order), ids.gather(1, order)


def _route(hidden_states, gate_weight, top_k, scale, **kwargs):
    return moe_topk(
        None,
        top_k,
        "sqrt_softplus",
        "topk",
        True,
        scale,
        hidden_states=hidden_states,
        gate_weight=gate_weight,
        topk_weights_dtype=torch.float32,
        topk_indices_dtype=torch.int64,
        override="deep_gemm_bf16_mega_gate",
        **kwargs,
    )


def _separated_inputs(tokens, hidden, experts, top_k, seed):
    """Rows whose top experts are well separated, for exact ID comparisons."""
    torch.manual_seed(seed)
    gate_weight = (torch.randn(experts, hidden, device="cuda") * 0.1).bfloat16()
    gate_weight[:, :experts] += (
        torch.eye(experts, device="cuda", dtype=torch.bfloat16) * 1.5
    )
    hidden_states = (torch.randn(tokens, hidden, device="cuda") * 0.05).bfloat16()
    for row in range(tokens):
        primary = (row * 13) % experts
        hidden_states[row, primary] = 2.0
        for offset in range(1, top_k):
            hidden_states[row, (primary + offset * 7) % experts] = 1.8 - offset * 0.1
    return hidden_states, gate_weight


@pytest.mark.parametrize("tokens", [0, 1, 17, 128, 300])
@pytest.mark.parametrize("experts", [64, 256, 384])
@pytest.mark.parametrize("top_k", [1, 8])
@pytest.mark.parametrize("with_bias", [False, True])
def test_bf16_mega_gate_matches_fp32_reference(
    tokens: int, experts: int, top_k: int, with_bias: bool
) -> None:
    """Verify bf16_mega_gate matches FP32 reference across shapes and bias."""
    hidden_states, gate_weight = _separated_inputs(
        tokens, 1024, experts, top_k, tokens + experts + top_k + int(with_bias)
    )
    bias = torch.randn(experts, device="cuda") * 0.02 if with_bias else None

    got_weights, got_ids = _route(
        hidden_states, gate_weight, top_k, 2.5, correction_bias=bias
    )
    ref_weights, ref_ids = _reference_sqrt_softplus_topk(
        hidden_states,
        gate_weight,
        top_k,
        routed_scaling_factor=2.5,
        correction_bias=bias,
    )
    got_weights, got_ids = _canonicalize_routes(got_weights, got_ids)
    ref_weights, ref_ids = _canonicalize_routes(ref_weights, ref_ids)
    torch.testing.assert_close(got_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(got_weights, ref_weights, atol=2e-3, rtol=2e-3)


def test_bf16_mega_gate_image_bias_and_out_buffers() -> None:
    """Verify image bias selection and in-place ``out`` buffer writes."""
    tokens, hidden, experts, top_k = 12, 512, 32, 4
    gate_weight = torch.zeros(experts, hidden, device="cuda", dtype=torch.bfloat16)
    gate_weight[:, :experts] = torch.eye(experts, device="cuda", dtype=torch.bfloat16)
    hidden_states = torch.full(
        (tokens, hidden), 0.1, device="cuda", dtype=torch.bfloat16
    )
    text_bias = torch.arange(experts, device="cuda", dtype=torch.float32) * 0.25
    image_bias = text_bias.flip(0)
    image_mask = torch.arange(tokens, device="cuda") % 2 == 1
    out_weights = torch.empty(tokens, top_k, device="cuda", dtype=torch.float32)
    out_ids = torch.empty(tokens, top_k, device="cuda", dtype=torch.int64)

    got_weights, got_ids = _route(
        hidden_states,
        gate_weight,
        top_k,
        1.25,
        correction_bias=text_bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
        out=(out_weights, out_ids),
    )
    assert got_weights is out_weights and got_ids is out_ids

    ref_weights, ref_ids = _reference_sqrt_softplus_topk(
        hidden_states,
        gate_weight,
        top_k,
        routed_scaling_factor=1.25,
        correction_bias=text_bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
    )
    got_weights, got_ids = _canonicalize_routes(got_weights, got_ids)
    ref_weights, ref_ids = _canonicalize_routes(ref_weights, ref_ids)
    torch.testing.assert_close(got_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(got_weights, ref_weights, atol=2e-3, rtol=2e-3)


def test_bf16_mega_gate_expert_dispatch_and_out_buffers() -> None:
    """Verify fused in-kernel replica mapping and in-place out staging."""
    from tokenspeed_kernel.ops.moe import ExpertDispatch

    tokens, hidden, experts, top_k = 64, 512, 32, 2
    gate_weight = torch.zeros(experts, hidden, device="cuda", dtype=torch.bfloat16)
    gate_weight[0, 0] = 2.0
    gate_weight[1, 1] = 1.5
    hidden_states = torch.zeros(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    hidden_states[:, 0] = 2.0
    hidden_states[:, 1] = 1.5

    to_physical = torch.full((experts, 3), -1, device="cuda", dtype=torch.int32)
    logical_count = torch.ones(experts, device="cuda", dtype=torch.int32)
    for expert in range(experts):
        to_physical[expert, 0] = expert
    to_physical[0, :3] = torch.tensor([0, 32, 33], device="cuda", dtype=torch.int32)
    logical_count[0] = 3
    to_physical[1, :2] = torch.tensor([1, 34], device="cuda", dtype=torch.int32)
    logical_count[1] = 2
    dispatch = ExpertDispatch(to_physical, logical_count)

    for ep_rank in (0, 2):
        out_weights = torch.empty(tokens, top_k, device="cuda", dtype=torch.float32)
        out_ids = torch.empty(tokens, top_k, device="cuda", dtype=torch.int64)
        got_weights, got_ids = _route(
            hidden_states,
            gate_weight,
            top_k,
            1.0,
            expert_dispatch=(dispatch, ep_rank),
            out=(out_weights, out_ids),
        )
        assert got_weights is out_weights and got_ids is out_ids
        expected = torch.empty(tokens, top_k, device="cuda", dtype=torch.int64)
        for token_idx in range(tokens):
            expected[token_idx, 0] = to_physical[0, (ep_rank + token_idx * 23333) % 3]
            expected[token_idx, 1] = to_physical[1, (ep_rank + token_idx * 23333) % 2]
        got_cw, got_ci = _canonicalize_routes(got_weights, got_ids)
        exp_ci = torch.sort(expected, dim=-1).values
        torch.testing.assert_close(got_ci, exp_ci, atol=0, rtol=0)
        assert got_cw.shape == (tokens, top_k)


def test_bf16_mega_gate_token_mask_and_cuda_graph_replay() -> None:
    """Verify token_mask filler masking, dispatch fusion, and graph replay."""
    from tokenspeed_kernel.ops.moe import ExpertDispatch

    tokens, hidden, experts, top_k = 64, 512, 32, 4
    hidden_states, gate_weight = _separated_inputs(tokens, hidden, experts, top_k, 19)
    bias = torch.randn(experts, device="cuda") * 0.05
    image_bias = torch.randn(experts, device="cuda") * 0.05
    image_mask = (torch.arange(tokens, device="cuda") % 3) == 0

    to_physical = torch.full((experts, 2), -1, device="cuda", dtype=torch.int32)
    logical_count = torch.ones(experts, device="cuda", dtype=torch.int32)
    for expert in range(experts):
        to_physical[expert, 0] = expert
    to_physical[0, :2] = torch.tensor([0, 32], device="cuda", dtype=torch.int32)
    logical_count[0] = 2
    dispatch = ExpertDispatch(to_physical, logical_count)
    ep_rank = 1

    ref_weights, ref_ids = _route(
        hidden_states,
        gate_weight,
        top_k,
        1.5,
        correction_bias=bias,
        image_bias=image_bias,
        image_token_mask=image_mask,
        expert_dispatch=(dispatch, ep_rank),
    )

    token_mask = torch.zeros(tokens, device="cuda", dtype=torch.bool)
    token_mask[:37] = True
    token_mask[50:55] = True
    out_weights = torch.full((tokens, top_k), -9.0, device="cuda", dtype=torch.float32)
    out_ids = torch.full((tokens, top_k), -9, device="cuda", dtype=torch.int64)

    def launch() -> tuple[torch.Tensor, torch.Tensor]:
        return _route(
            hidden_states,
            gate_weight,
            top_k,
            1.5,
            correction_bias=bias,
            image_bias=image_bias,
            image_token_mask=image_mask,
            token_mask=token_mask,
            expert_dispatch=(dispatch, ep_rank),
            out=(out_weights, out_ids),
        )

    # Warm eagerly before capture so DeepGEMM initializes barriers and JIT.
    got_weights, got_ids = launch()
    assert got_weights is out_weights and got_ids is out_ids
    live = token_mask
    filler = ~token_mask
    torch.testing.assert_close(got_ids[live], ref_ids[live], atol=0, rtol=0)
    torch.testing.assert_close(got_weights[live], ref_weights[live], atol=0, rtol=0)
    assert (got_ids[filler] == -1).all()
    assert (got_weights[filler] == 0.0).all()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            launch()

    for next_mask in (
        torch.ones(tokens, device="cuda", dtype=torch.bool),
        torch.zeros(tokens, device="cuda", dtype=torch.bool),
        (torch.arange(tokens, device="cuda") % 2) == 0,
    ):
        token_mask.copy_(next_mask)
        out_weights.fill_(-3.0)
        out_ids.fill_(-3)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        if bool(next_mask.any()):
            torch.testing.assert_close(
                out_ids[next_mask], ref_ids[next_mask], atol=0, rtol=0
            )
            torch.testing.assert_close(
                out_weights[next_mask], ref_weights[next_mask], atol=0, rtol=0
            )
        if bool((~next_mask).any()):
            assert (out_ids[~next_mask] == -1).all()
            assert (out_weights[~next_mask] == 0.0).all()


def test_bf16_mega_gate_unpadded_exact_out() -> None:
    """Exact token counts write the caller's buffers and match the reference."""
    hidden, experts, top_k = 512, 64, 4
    for tokens in (1, 17, 48, 96, 300):
        hidden_states, gate_weight = _separated_inputs(
            tokens, hidden, experts, top_k, tokens
        )
        bias = torch.randn(experts, device="cuda") * 0.05
        # The views end at their rows, so a padded launch would write past them.
        storage_w = torch.full((tokens + 1, top_k), -7.0, device="cuda")
        storage_i = torch.full(
            (tokens + 1, top_k), -7, device="cuda", dtype=torch.int64
        )
        out = (storage_w[:tokens], storage_i[:tokens])
        got_w, got_i = bf16_mega_gate(
            hidden_states,
            gate_weight,
            top_k,
            renormalize=True,
            routed_scaling_factor=1.5,
            correction_bias=bias,
            out=out,
        )
        assert got_w is out[0] and got_i is out[1]
        assert (storage_w[tokens] == -7.0).all() and (storage_i[tokens] == -7).all()
        ref_w, ref_i = _reference_sqrt_softplus_topk(
            hidden_states,
            gate_weight,
            top_k,
            routed_scaling_factor=1.5,
            correction_bias=bias,
        )
        got_cw, got_ci = _canonicalize_routes(got_w, got_i)
        ref_cw, ref_ci = _canonicalize_routes(ref_w, ref_i)
        torch.testing.assert_close(got_ci, ref_ci, atol=0, rtol=0)
        torch.testing.assert_close(got_cw, ref_cw, atol=2e-3, rtol=2e-3)


def test_bf16_mega_gate_validation_and_registry_guards() -> None:
    """Verify input validation and registry trait bounds for bf16_mega_gate."""
    hidden = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)

    def route(hidden_states, gate_weight, renormalize):
        return moe_topk(
            None,
            4,
            "sqrt_softplus",
            "topk",
            renormalize,
            1.0,
            hidden_states=hidden_states,
            gate_weight=gate_weight,
            solution="deep_gemm",
        )

    # Unnormalized weights, unaligned hidden sizes and batches past the
    # warmed range select no kernel.
    with pytest.raises(NoKernelFoundError):
        route(hidden, weight, False)
    with pytest.raises(NoKernelFoundError):
        route(hidden[:, :128].contiguous(), weight[:, :128].contiguous(), True)
    with pytest.raises(NoKernelFoundError):
        route(
            torch.zeros(
                MEGA_GATE_MAX_TOKENS + 1, 256, device="cuda", dtype=torch.bfloat16
            ),
            weight,
            True,
        )
    with pytest.raises(ValueError, match="normalized"):
        bf16_mega_gate(hidden, weight, 4, renormalize=False, routed_scaling_factor=1.0)
    with pytest.raises(ValueError, match="int64"):
        bf16_mega_gate(
            hidden,
            weight,
            4,
            renormalize=True,
            routed_scaling_factor=1.0,
            out=(
                torch.empty(4, 4, device="cuda", dtype=torch.float32),
                torch.empty(4, 4, device="cuda", dtype=torch.int32),
            ),
        )
    with pytest.raises(ValueError, match="together"):
        moe_topk(
            None,
            4,
            "sqrt_softplus",
            "topk",
            True,
            1.0,
            hidden_states=hidden,
            gate_weight=weight,
            image_bias=torch.zeros(16, device="cuda"),
        )
    # Default selection rejects small decode batches below MEGA_GATE_MIN_TOKENS
    # and resolves to deep_gemm_bf16_mega_gate starting at MEGA_GATE_MIN_TOKENS.
    small_hidden = torch.randn(
        MEGA_GATE_MIN_TOKENS - 1, 256, device="cuda", dtype=torch.bfloat16
    )
    with pytest.raises(NoKernelFoundError):
        moe_topk(
            None,
            4,
            "sqrt_softplus",
            "topk",
            True,
            1.0,
            hidden_states=small_hidden,
            gate_weight=weight,
        )
    prefill_hidden = torch.randn(
        MEGA_GATE_MIN_TOKENS, 256, device="cuda", dtype=torch.bfloat16
    )
    w, idx = moe_topk(
        None,
        4,
        "sqrt_softplus",
        "topk",
        True,
        1.0,
        hidden_states=prefill_hidden,
        gate_weight=weight,
    )
    assert w.shape == (MEGA_GATE_MIN_TOKENS, 4) and idx.shape == (
        MEGA_GATE_MIN_TOKENS,
        4,
    )


def test_bf16_mega_gate_heuristic_warmup_covers_all_configs() -> None:
    """Verify warmup token counts cover every reachable heuristic config."""
    for hidden, experts, num_sms in (
        (5120, 384, 148),
        (5120, 128, 148),
        (5120, 384, 132),
        (1024, 64, 148),
    ):
        max_tokens = 8192
        warm = mega_gate_warmup_token_counts(
            max_tokens, hidden=hidden, num_experts=experts, num_sms=num_sms
        )
        assert list(warm) == sorted(warm)
        candidates = _mega_gate_candidates(hidden, experts, num_sms)
        warmed = {_mega_gate_heuristic_key(t, candidates, num_sms) for t in warm}
        reachable = {
            _mega_gate_heuristic_key(t, candidates, num_sms)
            for t in range(1, max_tokens + 1)
        }
        assert len(warm) == len(warmed)
        assert warmed == reachable


@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty:UserWarning")
def test_bf16_mega_gate_cuda_graph_replay_and_workspace_region() -> None:
    """Verify CUDA graph capture guards, workspace region use, and replay."""
    torch.manual_seed(11)
    hidden, experts, top_k = 512, 64, 8
    weight = (torch.randn(experts, hidden, device="cuda") * 0.1).bfloat16()
    bias = torch.randn(experts, device="cuda") * 0.05
    inputs = {
        tokens: (
            (torch.randn(tokens, hidden, device="cuda") * 0.1).bfloat16(),
            torch.empty(tokens, top_k, device="cuda", dtype=torch.float32),
            torch.empty(tokens, top_k, device="cuda", dtype=torch.int64),
        )
        for tokens in (16, 8)
    }

    def route(tokens):
        x, out_w, out_i = inputs[tokens]
        _route(x, weight, top_k, 1.0, correction_bias=bias, out=(out_w, out_i))

    entered: list[bool] = []

    @contextmanager
    def track_workspace():
        entered.append(True)
        yield

    register_workspace_region(track_workspace)
    cold_stream = torch.cuda.Stream()
    stream = torch.cuda.Stream()
    try:
        # Capture on a stream without an uncaptured launch fails, so DeepGEMM
        # never allocates its per-stream barrier from the graph's pool.
        cold_key = (torch.cuda.current_device(), int(cold_stream.cuda_stream))
        with torch.cuda.graph(torch.cuda.CUDAGraph(), stream=cold_stream):
            with pytest.raises(RuntimeError, match="before graph capture"):
                route(16)
        assert cold_key not in mega_gate_mod._initialized_streams
        assert not entered

        # Only a stream's first launch enters the workspace region.
        with torch.cuda.stream(stream):
            route(16)
            route(8)
        assert len(entered) == 1

        graphs = {}
        for tokens in (16, 8):
            graphs[tokens] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[tokens], stream=stream):
                route(tokens)
        assert len(entered) == 1

        # Replays with new inputs, interleaved, match eager launches.
        for tokens in (16, 16, 8, 16, 8):
            x, out_w, out_i = inputs[tokens]
            x.normal_(std=0.1)
            stream.synchronize()
            graphs[tokens].replay()
            stream.synchronize()
            eager_w, eager_i = bf16_mega_gate(
                x,
                weight,
                top_k,
                renormalize=True,
                routed_scaling_factor=1.0,
                correction_bias=bias,
            )
            torch.testing.assert_close(out_i, eager_i, atol=0, rtol=0)
            torch.testing.assert_close(out_w, eager_w, atol=0, rtol=0)
        assert deep_gemm_moe._HAS_MEGA_GATE
    finally:
        register_workspace_region(None)


_MEGA_GATE_WARMUP_SCRIPT = """
import sys
from pathlib import Path
import torch
from tokenspeed_kernel.ops.moe import mega_gate_warmup_token_counts, moe_topk

cache = Path(sys.argv[1])
hidden, experts, top_k = 5120, 256, 8
weight = (torch.randn(experts, hidden, device="cuda") * 0.05).bfloat16()
bias = torch.randn(experts, device="cuda")
image_bias = torch.randn(experts, device="cuda")

def route(tokens: int) -> None:
    x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
    image_mask = torch.zeros(tokens, device="cuda", dtype=torch.bool)
    token_mask = torch.ones(tokens, device="cuda", dtype=torch.bool)
    for image in ({}, {"image_bias": image_bias, "image_token_mask": image_mask}):
        for mask in ({}, {"token_mask": token_mask}):
            moe_topk(
                None,
                top_k,
                "sqrt_softplus",
                "topk",
                True,
                2.5,
                correction_bias=bias,
                hidden_states=x,
                gate_weight=weight,
                override="deep_gemm_bf16_mega_gate",
                **image,
                **mask,
            )

num_sms = torch.cuda.get_device_properties(0).multi_processor_count
for warm_tokens in mega_gate_warmup_token_counts(
    2048, hidden=hidden, num_experts=experts, num_sms=num_sms
):
    route(warm_tokens)
torch.cuda.synchronize()
compiled = {str(p) for p in cache.rglob("*")}

for serve_tokens in (
    2, 3, 8, 17, 48, 96, 192, 288, 300, 384, 432, 480, 528, 576, 720, 777, 1024,
    1500, 2048,
):
    route(serve_tokens)
torch.cuda.synchronize()
new = sorted({str(p) for p in cache.rglob("*")} - compiled)
assert not new, f"unwarmed mega_gate compiled {new}"
"""


def test_warmup_mega_gate_leaves_nothing_to_compile(tmp_path: Path) -> None:
    env = {**os.environ, "DG_JIT_CACHE_DIR": str(tmp_path / "jit")}
    python_path = [str(Path(__file__).resolve().parents[4] / "python")]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    result = subprocess.run(
        [sys.executable, "-c", _MEGA_GATE_WARMUP_SCRIPT, str(tmp_path / "jit")],
        env=env,
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
