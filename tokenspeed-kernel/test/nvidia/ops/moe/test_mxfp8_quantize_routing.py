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

"""The MXFP8 quantize that also plans precomputed routes, against FlashInfer.

The quantization must match FlashInfer's ``mxfp8_quantize`` byte for byte, the
routing slot a reference plan entry for entry, and the SiTU expert call that
uses both must return what it returns when FlashInfer routes the same routes.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from utils import (  # noqa: E402
    assert_no_triton_compile,
    assert_warmup_covers,
    is_nvidia,
    kernel_supported,
    make_mxfp4_moe_weights,
)

if not is_nvidia():
    pytest.skip("NVIDIA trtllm-gen routing", allow_module_level=True)

import tokenspeed_kernel.ops.moe._triton.mxfp8_routing as mxfp8_routing  # noqa: E402
import tokenspeed_kernel.ops.moe.flashinfer as flashinfer_moe  # noqa: E402

if not kernel_supported("flashinfer_trtllm_mxfp4_situ_moe_apply"):
    pytest.skip(
        "requires the FlashInfer TRTLLM-Gen MXFP4 SiTU MoE kernel",
        allow_module_level=True,
    )
from flashinfer import mxfp8_quantize  # noqa: E402
from flashinfer.fused_moe.core import TrtllmMoERoutingMetadataSlot  # noqa: E402
from tokenspeed_kernel.ops.moe._triton.mxfp8_routing import (  # noqa: E402
    triton_mxfp8_quantize_routing,
)


def _routes(rows, top_k, num_experts, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.rand(rows, num_experts, device="cuda", generator=generator)
    ids = scores.topk(top_k, dim=1).indices.to(torch.int32).contiguous()
    weights = torch.rand(rows, top_k, device="cuda", generator=generator)
    return ids, weights.to(torch.bfloat16)


def _repeated_routes(rows, top_k, num_experts, expert, seed):
    """Routes repeat ``expert`` in the last 64 rows and half of row 0.

    Row 1 is unrouted.
    """
    ids, weights = _routes(rows, top_k, num_experts, seed)
    ids[-64:] = expert
    ids[0, : top_k // 2] = expert
    ids[1] = -1
    return ids, weights


def _slot(rows, top_k, num_experts, tile, weights):
    """A slot sized as flashinfer's, every entry poisoned until written."""
    routes = rows * top_k
    reached = min(num_experts, routes)
    max_ctas = reached + (routes - reached) // tile

    def ints(size):
        return torch.full((size,), -7, dtype=torch.int32, device="cuda")

    return TrtllmMoERoutingMetadataSlot(
        tile_n=tile,
        total_num_padded_tokens=ints(1),
        expanded_idx_to_permuted_idx=ints(routes),
        permuted_idx_to_token_idx=ints(max_ctas * tile + 1),
        expert_weights=weights,
        expert_count_histogram=ints(max(2 * num_experts, 512)),
        num_tokens_per_expert=ints(num_experts),
        cta_idx_xy_to_batch_idx=ints(max_ctas),
        cta_idx_xy_to_mn_limit=ints(max_ctas),
        num_non_exiting_ctas=ints(1),
    )


def _reference_plan(ids, num_experts, local_offset, num_local, tile):
    """trtllm-gen's routing of ``ids``, routes within an expert in token order."""
    rows, top_k = ids.shape
    flat = ids.view(-1).long() - local_offset
    local = (flat >= 0) & (flat < num_local)
    counts = torch.bincount(flat[local], minlength=num_local)
    ctas = (counts + tile - 1) // tile
    first_cta = torch.cumsum(ctas, 0) - ctas
    total_ctas = int(ctas.sum())
    tokens_per_expert = torch.zeros(num_experts, dtype=torch.int64, device="cuda")
    tokens_per_expert[local_offset : local_offset + num_local] = counts
    expanded = torch.full_like(flat, -1)
    permuted = torch.full((total_ctas * tile + 1,), -1, dtype=torch.int64)
    batch, limit = [], []
    for expert in range(num_local):
        routes = torch.nonzero(local & (flat == expert)).view(-1)
        rows_of_expert = int(first_cta[expert]) * tile + torch.arange(
            routes.numel(), device="cuda"
        )
        expanded[routes] = rows_of_expert
        permuted[rows_of_expert.cpu()] = (routes // top_k).cpu()
        for cta in range(int(ctas[expert])):
            slot = int(first_cta[expert]) + cta
            batch.append(expert)
            limit.append(
                min(
                    (slot + 1) * tile,
                    int(first_cta[expert]) * tile + int(counts[expert]),
                )
            )
    return {
        "total": total_ctas * tile,
        "ctas": total_ctas,
        "tokens_per_expert": tokens_per_expert,
        "expanded": expanded,
        "permuted": permuted.cuda(),
        "batch": torch.tensor(batch, dtype=torch.int64, device="cuda"),
        "limit": torch.tensor(limit, dtype=torch.int64, device="cuda"),
    }


def _activations(rows, hidden, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, hidden, device="cuda", generator=generator) * 3.0
    x[0, :32] = 0.0
    x[-1, 32:64] *= 1e-30
    x[rows // 2, 64:96] *= 1e4
    return x.bfloat16()


@pytest.mark.parametrize("rows", [1, 7, 128, 512])
@pytest.mark.parametrize("hidden", [256, 3584])
@pytest.mark.parametrize("strided", [False, True])
def test_quantize_matches_flashinfer_byte_for_byte(rows, hidden, strided):
    wide = _activations(rows, hidden + 64, seed=rows + hidden)
    x = wide[:, :hidden] if strided else wide[:, :hidden].contiguous()
    ids, weights = _routes(rows, 2, 8, seed=1)
    x_fp8, x_scale = triton_mxfp8_quantize_routing(
        x,
        ids,
        num_experts=8,
        local_expert_offset=0,
        num_local_experts=8,
        routing=_slot(rows, 2, 8, 8, weights),
        enable_pdl=False,
        route_weights=None,
    )
    ref_fp8, ref_scale = mxfp8_quantize(x.contiguous(), False, alignment=hidden)
    assert torch.equal(
        x_fp8.view(torch.uint8), ref_fp8.view(torch.uint8).reshape(rows, hidden)
    )
    assert torch.equal(x_scale, ref_scale.view(torch.uint8).reshape(rows, -1))


@pytest.mark.parametrize(
    ("rows", "top_k", "num_experts", "local_offset", "num_local", "tile"),
    [
        (1, 16, 896, 0, 896, 8),
        (7, 16, 896, 0, 896, 8),
        (128, 16, 896, 0, 896, 8),
        (300, 16, 896, 0, 896, 16),
        (512, 16, 896, 0, 896, 32),
        (512, 16, 896, 0, 896, 8),
        # Two passes in one launch, then the count launch: whole slices, a part slice, a local half.
        (1024, 16, 896, 0, 896, 32),
        (2048, 16, 896, 0, 896, 64),
        (1100, 16, 896, 0, 896, 32),
        (2048, 16, 896, 448, 448, 32),
        (1500, 16, 896, 448, 448, 64),
        # A route tile that is not a power of two, in one pass and in two.
        (512, 16, 896, 0, 896, 192),
        (1024, 16, 896, 0, 896, 192),
        (64, 8, 256, 64, 64, 16),
        (33, 6, 128, 0, 128, 8),
    ],
)
def test_routing_slot_matches_reference_plan(
    rows, top_k, num_experts, local_offset, num_local, tile
):
    ids, weights = _routes(rows, top_k, num_experts, seed=rows * top_k)
    ids[0, -1] = -1
    slot = _slot(rows, top_k, num_experts, tile, weights)
    triton_mxfp8_quantize_routing(
        _activations(rows, 256, seed=3),
        ids,
        num_experts=num_experts,
        local_expert_offset=local_offset,
        num_local_experts=num_local,
        routing=slot,
        enable_pdl=False,
        route_weights=None,
    )
    _assert_slot_matches(
        slot, _reference_plan(ids, num_experts, local_offset, num_local, tile)
    )


@pytest.mark.parametrize(
    ("rows", "num_experts", "local_offset", "num_local", "tile"),
    [
        (448, 896, 0, 896, 8),
        (504, 896, 0, 896, 16),
        (512, 896, 0, 896, 32),
        (512, 896, 0, 896, 8),
        (1024, 896, 0, 896, 32),
        (1024, 896, 0, 896, 192),
        (448, 256, 64, 64, 8),
    ],
)
def test_routing_slot_plans_an_expert_repeated_within_rows(
    rows, num_experts, local_offset, num_local, tile
):
    ids, weights = _repeated_routes(rows, 16, num_experts, local_offset + 3, rows)
    slot = _slot(rows, 16, num_experts, tile, weights)
    triton_mxfp8_quantize_routing(
        _activations(rows, 256, seed=3),
        ids,
        num_experts=num_experts,
        local_expert_offset=local_offset,
        num_local_experts=num_local,
        routing=slot,
        enable_pdl=False,
        route_weights=None,
    )
    ref = _reference_plan(ids, num_experts, local_offset, num_local, tile)
    assert int(ref["tokens_per_expert"].max()) > rows
    _assert_slot_matches(slot, ref)


@pytest.mark.parametrize("prequantized", [False, True])
@pytest.mark.parametrize(("rows", "tile"), [(7, 8), (512, 32), (1024, 32), (2048, 64)])
def test_route_plan_rounds_fp32_weights_into_the_experts_bf16(rows, tile, prequantized):
    ids, _ = _routes(rows, 16, 896, seed=rows)
    ids[0, -1] = -1
    generator = torch.Generator(device="cuda").manual_seed(rows + 5)
    weights = torch.randn(rows, 16, device="cuda", generator=generator)
    # Halfway cases and the smallest subnormals round to nearest even, as a cast does.
    weights[0, :4] = torch.tensor([1.00390625, 1.01171875, 9.2e-41, -3.0e-39])
    out = torch.full((rows, 16), float("nan"), dtype=torch.bfloat16, device="cuda")
    slot = _slot(rows, 16, 896, tile, out)
    x = _activations(rows, 256, seed=3)
    if prequantized:
        x_fp8, x_scale = mxfp8_quantize(x, False, alignment=256)
        x = (x_fp8.reshape(rows, 256), x_scale.view(torch.uint8).reshape(rows, -1))
    triton_mxfp8_quantize_routing(
        x,
        ids,
        num_experts=896,
        local_expert_offset=0,
        num_local_experts=896,
        routing=slot,
        enable_pdl=False,
        route_weights=(weights, out),
    )
    assert torch.equal(
        out.view(torch.int16), weights.to(torch.bfloat16).view(torch.int16)
    )
    _assert_slot_matches(slot, _reference_plan(ids, 896, 0, 896, tile))


def _assert_slot_matches(slot, ref):
    total, ctas = ref["total"], ref["ctas"]
    assert int(slot.total_num_padded_tokens[0]) == total
    assert int(slot.num_non_exiting_ctas[0]) == ctas
    assert torch.equal(slot.num_tokens_per_expert.long(), ref["tokens_per_expert"])
    assert torch.equal(slot.expanded_idx_to_permuted_idx.long(), ref["expanded"])
    assert torch.equal(
        slot.permuted_idx_to_token_idx[: total + 1].long(), ref["permuted"]
    )
    assert torch.equal(slot.cta_idx_xy_to_batch_idx[:ctas].long(), ref["batch"])
    assert torch.equal(slot.cta_idx_xy_to_mn_limit[:ctas].long(), ref["limit"])


@pytest.mark.parametrize(
    ("first", "rest", "repeated"),
    [
        (65, (66, 77, 100, 127, 128), False),
        (257, (300, 448, 504, 512), True),
        (1025, (1100, 1500, 2048), False),
    ],
)
def test_routing_compiles_once_per_route_bucket(first, rest, repeated):
    """Rows only size the grid inside a power-of-two bucket of routes."""

    def plan(rows):
        if repeated:
            ids, weights = _repeated_routes(rows, 16, 896, 0, seed=rows)
        else:
            ids, weights = _routes(rows, 16, 896, seed=rows)
        triton_mxfp8_quantize_routing(
            _activations(rows, 3584, seed=rows),
            ids,
            num_experts=896,
            local_expert_offset=0,
            num_local_experts=896,
            routing=_slot(rows, 16, 896, 8, weights),
            enable_pdl=False,
            route_weights=None,
        )

    plan(first)
    with assert_no_triton_compile(
        mxfp8_routing._mxfp8_quantize_routing_kernel, mxfp8_routing._route_count_kernel
    ):
        for rows in rest:
            plan(rows)


def test_row_stride_compiles_once_per_alignment_class():
    """The row stride specializes on its 16-element alignment alone.

    Contiguous rows, as the warm-up quantizes, take the class every 16-aligned
    stride does; an unaligned stride adds one compile, which its other rows and
    strides reuse.
    """
    kernel = mxfp8_routing._mxfp8_quantize_routing_kernel

    def quantize(rows, pad):
        wide = _activations(rows, 3584 + pad, seed=rows + pad)
        ids, weights = _routes(rows, 16, 896, seed=rows)
        triton_mxfp8_quantize_routing(
            wide[:, :3584],
            ids,
            num_experts=896,
            local_expert_offset=0,
            num_local_experts=896,
            routing=_slot(rows, 16, 896, 8, weights),
            enable_pdl=False,
            route_weights=None,
        )

    assert_warmup_covers(
        [kernel],
        lambda: quantize(65, 0),
        lambda case: quantize(*case),
        [(100, 0), (128, 32), (77, 64)],
    )
    with patch.object(kernel, "_do_compile", wraps=kernel._do_compile) as compiles:
        quantize(65, 8)
    assert compiles.call_count == 1
    with assert_no_triton_compile(kernel):
        for rows, pad in ((66, 24), (128, 8), (90, 40)):
            quantize(rows, pad)


class _Experts(torch.nn.Module):
    """The weight module the SiTU preprocessor and apply read."""

    def __init__(self, raw, num_experts, top_k, hidden):
        super().__init__()
        self.w13_weight = torch.nn.Parameter(raw["w13_weight"], requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(
            raw["w13_scale"], requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(raw["w2_weight"], requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(raw["w2_scale"], requires_grad=False)
        self.w13_input_layout = "concatenated"
        self.num_experts = num_experts
        self.num_local_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden
        self.activation_situ_beta = 4.0
        self.activation_situ_linear_beta = 25.0


@pytest.fixture(scope="module")
def k3_experts():
    """K3's routing geometry (896 experts, top 16) on narrow experts."""
    num_experts, top_k, hidden, ispp = 896, 16, 256, 128
    generator = torch.Generator(device="cuda").manual_seed(29)
    raw = make_mxfp4_moe_weights(num_experts, hidden, ispp, generator, device="cuda")
    w = _Experts(raw, num_experts, top_k, hidden)
    flashinfer_moe.flashinfer_trtllm_mxfp4_situ_moe_weights({}, w)
    return w


def _flashinfer_routed(w, x, ids, weights, do_finalize, enable_pdl):
    """The expert call with FlashInfer quantizing and routing the routes."""
    rows, hidden = x.shape
    x_fp8, x_scale = mxfp8_quantize(x, False, alignment=hidden)
    output = (
        torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
        if do_finalize
        else None
    )
    return flashinfer_moe._call_mxfp4_situ_moe(
        w=w,
        router_logits=None,
        topk_weights=weights,
        topk_ids=ids,
        x=x_fp8,
        hidden_states_scale=x_scale.view(torch.float8_e4m3fn).reshape(rows, -1),
        output=output,
        enable_pdl=enable_pdl,
        do_finalize=do_finalize,
        routing_metadata=None,
    )


def _assert_same_experts(actual, expected, do_finalize, routes):
    if do_finalize:
        assert torch.equal(actual, expected)
        return
    gemm2, route_weights, expanded = actual
    ref_gemm2, ref_weights, ref_expanded = expected
    assert torch.equal(route_weights, ref_weights)
    routed = ref_expanded[:routes] >= 0
    assert torch.equal(expanded[:routes] >= 0, routed)
    assert torch.equal(
        gemm2[expanded[:routes][routed].long()],
        ref_gemm2[ref_expanded[:routes][routed].long()],
    )


def _k3_routes(w, rows, repeated, seed):
    if repeated:
        return _repeated_routes(rows, w.top_k, w.num_experts, 0, seed)
    return _routes(rows, w.top_k, w.num_experts, seed)


_APPLY_ROUTES = [
    (128, False),
    (512, False),
    (448, True),
    (512, True),
    (1024, False),
    (2048, False),
]


@pytest.mark.parametrize(("rows", "repeated"), _APPLY_ROUTES)
@pytest.mark.parametrize("do_finalize", [True, False])
def test_situ_apply_with_planned_routes_matches_flashinfer_routing(
    k3_experts, rows, repeated, do_finalize, monkeypatch
):
    w = k3_experts
    x = _activations(rows, w.hidden_size, seed=rows) * 4
    ids, weights = _k3_routes(w, rows, repeated, seed=rows + 1)
    expected = _flashinfer_routed(w, x, ids, weights, do_finalize, enable_pdl=False)

    def unplanned(*args, **kwargs):
        raise AssertionError("the routes were not planned beside the quantize")

    monkeypatch.setattr(flashinfer_moe, "mxfp8_quantize", unplanned)
    actual = flashinfer_moe.flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, x, w, None, topk_weights=weights, topk_ids=ids, do_finalize=do_finalize
    )
    _assert_same_experts(actual, expected, do_finalize, rows * w.top_k)


# Planned routes, and 2560 rows past the plan's capacity, where a cast rounds the weights instead.
@pytest.mark.parametrize(("rows", "repeated"), _APPLY_ROUTES + [(2560, False)])
@pytest.mark.parametrize("do_finalize", [True, False])
def test_situ_apply_takes_fp32_weights_as_their_bf16_rounding(
    k3_experts, rows, repeated, do_finalize
):
    """An all-to-all delivers FP32 weights; the experts see their BF16 rounding."""
    w = k3_experts
    x = _activations(rows, w.hidden_size, seed=rows) * 4
    ids, weights = _k3_routes(w, rows, repeated, seed=rows + 3)
    expected = flashinfer_moe.flashinfer_trtllm_mxfp4_situ_moe_apply(
        {}, x, w, None, topk_weights=weights, topk_ids=ids, do_finalize=do_finalize
    )
    actual = flashinfer_moe.flashinfer_trtllm_mxfp4_situ_moe_apply(
        {},
        x,
        w,
        None,
        topk_weights=weights.float(),
        topk_ids=ids,
        do_finalize=do_finalize,
    )
    _assert_same_experts(actual, expected, do_finalize, rows * w.top_k)


@pytest.mark.parametrize(("rows", "repeated"), _APPLY_ROUTES)
@pytest.mark.parametrize("do_finalize", [True, False])
def test_pdl_expert_gemm_reads_the_planned_slot_after_its_stores(
    k3_experts, rows, repeated, do_finalize
):
    """Under PDL the expert GEMM reads the tile metadata before its own wait.

    Graph replay launches the GEMM as soon as the plan releases it, and the
    slot is poisoned before each launch, so a GEMM released before the plan's
    stores would read the poison instead of the routes.
    """
    w = k3_experts
    x = _activations(rows, w.hidden_size, seed=rows) * 4
    ids, weights = _k3_routes(w, rows, repeated, seed=rows + 2)
    expected = _flashinfer_routed(w, x, ids, weights, do_finalize, enable_pdl=True)
    output = (
        torch.empty(rows, w.hidden_size, dtype=torch.bfloat16, device="cuda")
        if do_finalize
        else None
    )
    slot = flashinfer_moe._mxfp4_routing_slot(
        w, x, ids, weights, output, do_finalize, flashinfer_moe.ActivationType.Situ
    )
    metadata = (
        slot.total_num_padded_tokens,
        slot.expanded_idx_to_permuted_idx,
        slot.permuted_idx_to_token_idx,
        slot.num_tokens_per_expert,
        slot.cta_idx_xy_to_batch_idx,
        slot.cta_idx_xy_to_mn_limit,
        slot.num_non_exiting_ctas,
    )

    def poisoned_launch():
        for tensor in metadata:
            tensor.fill_(-7)
        x_fp8, x_scale = triton_mxfp8_quantize_routing(
            x,
            ids,
            num_experts=w.num_experts,
            local_expert_offset=0,
            num_local_experts=w.num_experts,
            routing=slot,
            enable_pdl=True,
            route_weights=None,
        )
        return flashinfer_moe._call_mxfp4_situ_moe(
            w=w,
            router_logits=None,
            topk_weights=weights,
            topk_ids=ids,
            x=x_fp8,
            hidden_states_scale=x_scale.view(torch.float8_e4m3fn).reshape(rows, -1),
            output=output,
            enable_pdl=True,
            do_finalize=do_finalize,
            routing_metadata=slot,
        )

    _assert_same_experts(poisoned_launch(), expected, do_finalize, rows * w.top_k)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = poisoned_launch()
    for _ in range(5):
        graph.replay()
        torch.cuda.synchronize()
        _assert_same_experts(actual, expected, do_finalize, rows * w.top_k)


@pytest.mark.parametrize("rows", [1, 128, 512, 1024, 2048])
def test_quantized_pair_only_has_its_routes_planned(rows):
    x = _activations(rows, 256, seed=rows + 5)
    ref_fp8, ref_scale = mxfp8_quantize(x, False, alignment=256)
    data = ref_fp8.reshape(rows, 256)
    scales = ref_scale.view(torch.uint8).reshape(rows, -1)
    ids, weights = _routes(rows, 16, 896, seed=rows)
    ids[0, -1] = -1
    slot = _slot(rows, 16, 896, 8, weights)
    planned = triton_mxfp8_quantize_routing(
        (data, scales),
        ids,
        num_experts=896,
        local_expert_offset=0,
        num_local_experts=896,
        routing=slot,
        enable_pdl=False,
        route_weights=None,
    )
    assert planned[0] is data and planned[1].data_ptr() == scales.data_ptr()
    _assert_slot_matches(slot, _reference_plan(ids, 896, 0, 896, 8))


def _record_expert_inputs(monkeypatch):
    """The MXFP8 row and scale bytes each SiTU expert call reads."""
    seen = []
    call = flashinfer_moe._call_mxfp4_situ_moe

    def recording(**kwargs):
        rows = kwargs["x"].shape[0]
        seen.append(
            (
                kwargs["x"].view(torch.uint8).reshape(rows, -1).clone(),
                kwargs["hidden_states_scale"]
                .view(torch.uint8)
                .reshape(rows, -1)
                .clone(),
            )
        )
        return call(**kwargs)

    monkeypatch.setattr(flashinfer_moe, "_call_mxfp4_situ_moe", recording)
    return seen


# Planned routes up to MAX_ROUTES (rows * 16 <= 32768), FlashInfer's routing past them.
@pytest.mark.parametrize(
    ("rows", "repeated"),
    [
        (7, False),
        (128, False),
        (448, True),
        (1024, False),
        (2048, False),
        (4096, False),
    ],
)
@pytest.mark.parametrize("do_finalize", [True, False])
def test_situ_experts_read_the_same_bytes_from_a_dispatched_pair(
    k3_experts, rows, repeated, do_finalize, monkeypatch
):
    """Quantizing rows before an expert-parallel dispatch is invisible to the experts.

    A receiver's rows are the senders' rows in another order. Quantizing them
    where they are sent and moving the pair gives the experts the bytes, and
    the outputs, of the apply quantizing the received BF16 rows itself.
    """
    w = k3_experts
    sent = _activations(rows, w.hidden_size, seed=rows) * 4
    generator = torch.Generator(device="cuda").manual_seed(rows)
    order = torch.randperm(rows, device="cuda", generator=generator)
    ids, weights = _k3_routes(w, rows, repeated, seed=rows + 3)
    seen = _record_expert_inputs(monkeypatch)
    apply = flashinfer_moe.flashinfer_trtllm_mxfp4_situ_moe_apply
    expected = apply(
        {},
        sent[order],
        w,
        None,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=do_finalize,
    )
    data, scales = flashinfer_moe._quantize_mxfp4_situ_input(w, sent, False)
    actual = apply(
        {},
        (data[order], scales[order]),
        w,
        None,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=do_finalize,
    )
    (ref_x, ref_scale), (x, scale) = seen
    assert torch.equal(x, ref_x)
    assert torch.equal(scale, ref_scale)
    _assert_same_experts(actual, expected, do_finalize, rows * w.top_k)


@pytest.mark.parametrize(("hidden", "padded"), [(256, 256), (384, 512)])
def test_padded_experts_keep_taking_bf16_rows(hidden, padded):
    """A quantized pair of the padded width would not match the moved rows."""
    w = torch.nn.Module()
    w.hidden_size = hidden
    w.w2_weight_scale = torch.empty(1, padded, 1, dtype=torch.uint8)
    quantizer = flashinfer_moe._mxfp4_situ_input_quantizer({}, w)
    if hidden == padded:
        assert quantizer.format == "MXFP8"
    else:
        assert quantizer is None


def test_situ_input_quantize_warmup_covers_every_row_count():
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from utils import assert_no_cute_compile

    flashinfer_moe._warmed_situ_quantize.clear()
    x = _activations(600, 3584, seed=11)
    with kernel_warmup(enabled=True):
        flashinfer_moe._mxfp8_quantize_situ_rows(x, 3584, False)
    with assert_no_cute_compile():
        for rows in (1, 7, 585, 586, 4096):
            flashinfer_moe._mxfp8_quantize_situ_rows(
                x[:1].expand(rows, -1).contiguous(), 3584, False
            )


def test_situ_input_quantize_of_no_rows_is_an_empty_pair(k3_experts):
    w = k3_experts
    data, scales = flashinfer_moe._quantize_mxfp4_situ_input(
        w, torch.empty(0, w.hidden_size, dtype=torch.bfloat16, device="cuda"), False
    )
    assert data.shape == (0, w.hidden_size) and data.dtype == torch.float8_e4m3fn
    assert scales.shape == (0, w.hidden_size // 32) and scales.dtype == torch.uint8


@pytest.mark.parametrize(("rows", "live"), [(128, 96), (192, 168), (512, 504)])
@pytest.mark.parametrize("do_finalize", [True, False])
def test_padding_rows_without_experts_leave_the_live_rows_unchanged(
    k3_experts, rows, live, do_finalize
):
    """A padded graph's filler rows (NaN here) routed to no expert (ids -1, as
    the bounded top-k gives them) leave the live rows' expert outputs
    bit-for-bit identical to those of the same rows when the filler takes
    experts of its own (the first 16, as the unbounded top-k routes a NaN row)."""
    w = k3_experts
    x = _activations(rows, w.hidden_size, seed=rows) * 4
    x[live:] = float("nan")
    ids, weights = _routes(rows, w.top_k, w.num_experts, seed=rows + 3)
    ids[live:] = torch.arange(w.top_k, dtype=torch.int32, device="cuda")
    unrouted, zero = ids.clone(), weights.clone()
    unrouted[live:], zero[live:] = -1, 0
    apply = flashinfer_moe.flashinfer_trtllm_mxfp4_situ_moe_apply
    expected = apply(
        {}, x, w, None, topk_weights=weights, topk_ids=ids, do_finalize=do_finalize
    )
    actual = apply(
        {}, x, w, None, topk_weights=zero, topk_ids=unrouted, do_finalize=do_finalize
    )
    if do_finalize:
        assert torch.equal(actual[:live], expected[:live])
        assert (actual[live:] == 0).all()
        return
    (gemm2, route_weights, expanded), (ref_gemm2, ref_weights, ref_expanded) = (
        actual,
        expected,
    )
    routes = live * w.top_k
    assert torch.equal(
        route_weights.view(rows, -1)[:live], ref_weights.view(rows, -1)[:live]
    )
    assert (expanded[:routes] >= 0).all() and (
        expanded[routes : rows * w.top_k] == -1
    ).all()
    assert torch.equal(
        gemm2[expanded[:routes].long()], ref_gemm2[ref_expanded[:routes].long()]
    )


def test_swiglu_large_warmup_covers_small_routing_batches():
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    num_experts, top_k, hidden, ispp = 384, 6, 512, 256
    generator = torch.Generator(device="cuda").manual_seed(938)
    raw = make_mxfp4_moe_weights(num_experts, hidden, ispp, generator, device="cuda")
    w = _Experts(raw, num_experts, top_k, hidden)
    flashinfer_moe.flashinfer_trtllm_mxfp4_moe_weights({}, w)
    x = _activations(128, hidden, seed=7)
    ids, weights = _routes(128, top_k, num_experts, seed=8)

    def run(rows):
        flashinfer_moe.flashinfer_trtllm_mxfp4_moe_apply(
            {},
            x[:rows],
            w,
            None,
            weights[:rows],
            ids[:rows],
            do_finalize=False,
            enable_pdl=True,
        )

    def warm():
        flashinfer_moe._warmed_swiglu_routes.clear()
        with kernel_warmup(enabled=True):
            run(128)

    assert_warmup_covers(
        [mxfp8_routing._mxfp8_quantize_routing_kernel], warm, run, range(1, 33)
    )


@pytest.mark.parametrize("rows", [6, 12, 18, 24, 32])
@pytest.mark.parametrize("repeated", [False, True])
def test_swiglu_planned_routes_preserve_active_expert_rows(rows, repeated):
    num_experts, top_k, hidden, ispp = 384, 6, 512, 256
    generator = torch.Generator(device="cuda").manual_seed(938)
    raw = make_mxfp4_moe_weights(num_experts, hidden, ispp, generator, device="cuda")
    w = _Experts(raw, num_experts, top_k, hidden)
    flashinfer_moe.flashinfer_trtllm_mxfp4_moe_weights({}, w)
    x = _activations(rows, hidden, seed=rows)
    ids, weights = _k3_routes(w, rows, repeated, seed=rows + 1)

    def call(routes):
        return flashinfer_moe.flashinfer_trtllm_mxfp4_moe_apply(
            {}, x, w, None, weights, routes, do_finalize=False, enable_pdl=True
        )

    def reference():
        q, scales = mxfp8_quantize(x, False, alignment=hidden, backend="cute-dsl")

        def route_in_gemm(routes):
            return flashinfer_moe._call_mxfp4_routed_moe(
                w,
                weights,
                routes,
                q,
                None,
                True,
                scales.view(torch.float8_e4m3fn).reshape(rows, -1),
                False,
                flashinfer_moe.ActivationType.Swiglu,
                None,
            )

        if not repeated:
            return route_in_gemm(ids)
        # Some short-batch FlashInfer tactics coalesce duplicate picks.
        # Evaluate expert zero once per token with unique picks, then reuse
        # its result for every valid choice on that row.
        unique = torch.arange(top_k, device="cuda", dtype=torch.int32).repeat(rows, 1)
        values, scores, index = route_in_gemm(unique)
        first = index.view(rows, top_k)[:, :1]
        assert (first >= 0).all()
        return values, scores, torch.where(ids >= 0, first, -1).flatten()

    expected = reference()
    _assert_same_experts(call(ids), expected, False, rows * top_k)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(ids)
    ids.copy_(ids.flip(0))
    x.mul_(-0.75)
    graph.replay()
    _assert_same_experts(captured, reference(), False, rows * top_k)
