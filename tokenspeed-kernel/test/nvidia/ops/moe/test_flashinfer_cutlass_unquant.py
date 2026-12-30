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

"""FlashInfer CUTLASS unquantized MoE: PDL stays off, a persistent
workspace, and EP numerics.

PDL raced inside this fused-MoE kernel chain on SM90 at decode-sized
batches: a routed GEMM row transiently read NaN while rerunning the
identical call was clean (LongCat Flash-Lite, TP8/EP8 H20, bs=1 decode).
The wrapper therefore serializes the chain; the first test pins that.

The chain also read scratch bytes it never wrote when the runner allocated
its workspace per call: on an EP rank of a TP4/EP4 H20 prefill (LongCat
Flash-3B, KV-page sharding on), the whole routed output came back NaN for
finite inputs, reproducibly for that call, while any caller-provided
workspace gave the reference result. The wrapper now hands every call one
persistent zero-filled buffer per device; the workspace tests pin that.
The last test covers an expert-parallel rank whose tokens repeat a
zero-weight placeholder expert, as LongCat's zero experts do, with the
allocator primed with NaN garbage between calls.
"""

from __future__ import annotations

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.activation import torch_silu_and_mul
from tokenspeed_kernel.numerics.torch.moe import torch_moe_experts
from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from tokenspeed_kernel.platform import current_platform


def _requires_flashinfer_hopper() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not current_platform().is_nvidia or not current_platform().is_hopper_plus:
        pytest.skip("NVIDIA Hopper or newer required")
    if find_spec("flashinfer") is None:
        pytest.skip("requires flashinfer")


def test_wrapper_never_enables_pdl(monkeypatch) -> None:
    _requires_flashinfer_hopper()
    import tokenspeed_kernel.ops.moe.flashinfer as cutlass_unquant

    seen = {}

    def fake_cutlass_fused_moe(**kwargs):
        seen.update(kwargs)
        return [kwargs["input"]]

    monkeypatch.setattr(cutlass_unquant, "cutlass_fused_moe", fake_cutlass_fused_moe)
    x = torch.zeros(2, 8, dtype=torch.bfloat16, device="cuda")
    cutlass_unquant.flashinfer_cutlass_unquant_moe_apply(
        {"cutlass_fused_finalize": False},
        x,
        SimpleNamespace(
            w13_weight=torch.zeros(4, 16, 8, dtype=torch.bfloat16, device="cuda"),
            w2_weight=torch.zeros(4, 8, 8, dtype=torch.bfloat16, device="cuda"),
        ),
        None,
        topk_weights=torch.ones(2, 1, device="cuda"),
        topk_ids=torch.zeros(2, 1, dtype=torch.int32, device="cuda"),
        enable_pdl=True,
    )
    assert seen["enable_pdl"] is False


def test_wrapper_passes_one_persistent_zeroed_workspace(monkeypatch) -> None:
    """Every call hands the runner a caller-owned workspace: zero-filled when
    allocated, reused while it fits, grown (and re-zeroed) when a larger
    batch arrives."""
    _requires_flashinfer_hopper()
    import tokenspeed_kernel.ops.moe.flashinfer as cutlass_unquant
    from flashinfer.fused_moe import cutlass_fused_moe_workspace_size

    calls = []

    def fake_cutlass_fused_moe(**kwargs):
        calls.append(kwargs["workspace_buffer"])
        return [kwargs["input"]]

    monkeypatch.setattr(cutlass_unquant, "cutlass_fused_moe", fake_cutlass_fused_moe)
    monkeypatch.setattr(cutlass_unquant, "_workspaces", {})
    device = torch.device("cuda", torch.cuda.current_device())
    hidden, inter, local, ep_size, top_k = 256, 128, 8, 2, 6
    layer = SimpleNamespace(
        w13_weight=torch.zeros(
            local, 2 * inter, hidden, dtype=torch.bfloat16, device=device
        ),
        w2_weight=torch.zeros(
            local, hidden, inter, dtype=torch.bfloat16, device=device
        ),
        ep_size=ep_size,
        ep_rank=1,
        tp_size=1,
        tp_rank=0,
    )

    def apply(tokens: int) -> None:
        cutlass_unquant.flashinfer_cutlass_unquant_moe_apply(
            {"cutlass_fused_finalize": False},
            torch.zeros(tokens, hidden, dtype=torch.bfloat16, device=device),
            layer,
            None,
            topk_weights=torch.ones(tokens, top_k, device=device),
            topk_ids=torch.zeros(tokens, top_k, dtype=torch.int32, device=device),
        )

    def needed(tokens: int) -> int:
        return cutlass_fused_moe_workspace_size(
            tokens,
            hidden,
            inter,
            local * ep_size,
            top_k,
            x_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            ep_size=ep_size,
            ep_rank=1,
            device=device,
            use_fused_finalize=False,
        )

    apply(16)
    first = calls[-1]
    assert first.dtype == torch.uint8 and first.dim() == 1 and first.is_cuda
    assert first.numel() >= needed(16)
    assert not first.any(), "a fresh workspace must be zero-filled"
    # Scribble on it: a smaller batch reuses the same buffer untouched (the
    # chain's own writes stay), it is not re-zeroed per call.
    first.fill_(0xFF)
    apply(8)
    assert calls[-1].data_ptr() == first.data_ptr()
    # A larger batch outgrows it: a new zero-filled buffer replaces it.
    apply(4096)
    grown = calls[-1]
    assert grown.data_ptr() != first.data_ptr()
    assert grown.numel() >= needed(4096) > first.numel()
    assert not grown.any()
    apply(16)
    assert calls[-1].data_ptr() == grown.data_ptr()


def _reference(x, ids, weights, w13, w2, first_expert):
    """SwiGLU experts in fp32; the w13 halves are [gate | up] as loaded."""
    return torch_moe_experts(
        x,
        w13,
        w2,
        ids,
        weights,
        activation=lambda gate_up: torch_silu_and_mul(gate_up, None),
        w13_bias=None,
        w2_bias=None,
        quantize_input=None,
        quantize_intermediate=None,
        round_expert_output=None,
        first_expert=first_expert,
    )


class _MoEWeights(torch.nn.Module):
    def __init__(self, w13, w2, ep_size: int, ep_rank: int) -> None:
        super().__init__()
        self.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.tp_size = 1
        self.tp_rank = 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fused_finalize", [False, True])
def test_cutlass_idle_rank_returns_empty_rows(
    dtype: torch.dtype, fused_finalize: bool
) -> None:
    _requires_flashinfer_hopper()
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_cutlass_unquant_moe_apply,
    )

    hidden, inter, experts, top_k = 256, 128, 8, 2
    x = torch.empty(0, hidden, dtype=dtype, device="cuda")
    layer = _MoEWeights(
        x.new_zeros((experts, 2 * inter, hidden)),
        x.new_zeros((experts, hidden, inter)),
        ep_size=1,
        ep_rank=0,
    )
    out = flashinfer_cutlass_unquant_moe_apply(
        {"cutlass_fused_finalize": fused_finalize},
        x,
        layer,
        None,
        topk_weights=x.new_empty((0, top_k), dtype=torch.float32),
        topk_ids=x.new_empty((0, top_k), dtype=torch.int32),
    )
    assert out.shape == (0, hidden)
    assert out.dtype == dtype
    assert out.device == x.device


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_ep_rank_with_repeated_placeholder_experts(ep_rank: int) -> None:
    _requires_flashinfer_hopper()

    torch.manual_seed(0)
    device = "cuda"
    num_experts, ep_size, hidden, inter, top_k, tokens = 16, 2, 256, 128, 6, 5
    local = num_experts // ep_size
    w13 = (torch.randn(local, 2 * inter, hidden, device=device) * 0.05).bfloat16()
    w2 = (torch.randn(local, hidden, inter, device=device) * 0.05).bfloat16()
    x = torch.randn(tokens, hidden, device=device).bfloat16()
    # Every token routes a few real experts; the remaining slots repeat
    # placeholder expert 0 at weight zero.
    ids = torch.zeros(tokens, top_k, dtype=torch.int32, device=device)
    weights = torch.zeros(tokens, top_k, device=device)
    for token in range(tokens):
        real = 1 + token % 4
        ids[token, :real] = torch.randperm(num_experts - 1, device=device)[:real] + 1
        weights[token, :real] = torch.rand(real, device=device)

    plan = kernel_moe_plan(
        "unquant",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=inter,
        hidden=hidden,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=True,
        internal_activation_dtype="input",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="flashinfer_cutlass",
    )
    assert plan["cutlass_fused_finalize"] is True
    reference_w13 = w13.clone()
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(w13, requires_grad=False),
        w2_weight=torch.nn.Parameter(w2, requires_grad=False),
        ep_size=ep_size,
        ep_rank=ep_rank,
        tp_size=1,
        tp_rank=0,
    )
    kernel_moe_process_weights(plan, layer)
    expected = _reference(
        x, ids, weights, reference_w13, w2, first_expert=ep_rank * local
    )
    for _ in range(3):
        # Prime the allocator with NaN garbage of the scratch sizes a
        # per-call workspace would land on; the persistent buffer must keep
        # the chain away from it.
        garbage = torch.full((64 << 20,), float("nan"), device=device)
        del garbage
        out = kernel_moe_apply(
            plan,
            x,
            layer,
            None,
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=tokens,
            max_num_tokens_per_gpu=tokens,
            routing_staged=False,
        )
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("use_cuda_graph", [False, True])
@pytest.mark.parametrize("fused_finalize", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ep_partial_finalize_matches_reference(
    use_cuda_graph: bool, fused_finalize: bool, dtype: torch.dtype
) -> None:
    _requires_flashinfer_hopper()

    torch.manual_seed(123)
    device = "cuda"
    num_experts, ep_size, ep_rank = 64, 8, 1
    hidden, inter, top_k, tokens = 512, 512, 18, 13
    local = num_experts // ep_size
    w13 = (torch.randn(local, 2 * inter, hidden, device=device) * 0.02).to(dtype)
    w2 = (torch.randn(local, hidden, inter, device=device) * 0.02).to(dtype)
    x = torch.randn(tokens, hidden, device=device).to(dtype)
    ids = torch.arange(top_k, device=device, dtype=torch.int32).expand(tokens, -1)
    ids = (ids + ep_rank * local) % num_experts
    weights = torch.rand(tokens, top_k, device=device)
    weights /= weights.sum(dim=-1, keepdim=True)

    plan = kernel_moe_plan(
        "unquant",
        input_dtype=dtype,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=ep_size,
        ispp=inter,
        hidden=hidden,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        internal_activation_dtype="input",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution="flashinfer_cutlass",
    )
    if not fused_finalize:
        plan["cutlass_fused_finalize"] = False
    reference_w13 = w13.clone()
    layer = _MoEWeights(w13, w2, ep_size, ep_rank)
    kernel_moe_process_weights(plan, layer)
    expected = _reference(
        x, ids, weights, reference_w13, w2, first_expert=ep_rank * local
    )

    def apply():
        return kernel_moe_apply(
            plan,
            x,
            layer,
            None,
            topk_weights=weights,
            topk_ids=ids,
            num_tokens_global=tokens,
            max_num_tokens_per_gpu=tokens,
            routing_staged=False,
        )

    if use_cuda_graph:
        apply()  # Allocate the persistent workspace before graph capture.
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_out = apply()
        outputs = []
        for _ in range(10):
            graph.replay()
            outputs.append(captured_out.clone())
    else:
        outputs = [apply().clone() for _ in range(10)]

    for out in outputs:
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=1e-2)
    if not fused_finalize:
        assert all(torch.equal(outputs[0], out) for out in outputs[1:])
