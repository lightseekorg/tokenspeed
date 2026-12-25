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

"""SM107 NVFP4 CuTe FC1 through the registered MoE execution paths."""

import dataclasses
import gc
import weakref

import pytest
import torch
from tokenspeed_kernel.ops.moe import (
    FUSED_ROUTING_MAX_TOKENS,
    moe_apply,
    moe_plan,
    moe_process_weights,
    moe_sigmoid_bias_topk_routing,
)
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.selection import NoKernelFoundError

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107 and the native NVFP4 FC2",
)

HIDDEN = 512
INTERMEDIATE = 512
EXPERTS = 16
TOP_K = 4


@dataclasses.dataclass(frozen=True)
class Spec:
    num_experts: int = EXPERTS
    num_local_experts: int = EXPERTS
    top_k: int = TOP_K
    ep_rank: int = 0
    hidden_size: int = HIDDEN


class Experts(torch.nn.Module):
    def __init__(self, raw, top_k, ep_rank, ep_size):
        super().__init__()
        for name, value in raw.items():
            if value.shape[0] == EXPERTS:
                value = value.chunk(ep_size, dim=0)[ep_rank]
            self.register_parameter(
                name, torch.nn.Parameter(value.clone(), requires_grad=False)
            )
        self.num_experts = EXPERTS
        self.num_local_experts = EXPERTS // ep_size
        self.hidden_size = HIDDEN
        self.top_k = top_k
        self.tp_size, self.tp_rank = 1, 0
        self.ep_size, self.ep_rank = ep_size, ep_rank
        self.intermediate_size = self.intermediate_size_per_partition = INTERMEDIATE
        self.activation = "silu"
        self._spec = Spec(
            top_k=top_k, ep_rank=ep_rank, num_local_experts=self.num_local_experts
        )
        self.cutedsl_fc1_alpha: torch.nn.Parameter | None = None
        self.cutedsl_fc1_norm: torch.nn.Parameter | None = None
        self._moe_backend_state = None
        self._correction_bias = None
        self._routing_logits_dtype = torch.bfloat16
        self._routing_method_type = 4
        self._n_group = self._topk_group = 0
        self._routed_scaling_factor = 1.0
        self._normalize_topk_weights = True
        self.swiglu_arg = None
        self.swiglu_beta = None


def quantize_weight(weight):
    from flashinfer import fp4_quantize

    scale = (448.0 * 6.0 / weight.abs().amax().clamp_min(1e-12)).float()
    packed, scales = fp4_quantize(
        weight.cuda().bfloat16(), scale.cuda(), is_sf_swizzled_layout=False
    )
    rows, columns = weight.shape
    scales = scales.reshape(-1)[: rows * (columns // 16)].view(rows, columns // 16)
    return (
        packed.cpu(),
        scales.view(torch.float8_e4m3fn).cpu(),
        scale.reciprocal().cpu(),
    )


def make_raw():
    generator = torch.Generator().manual_seed(107)
    w13, w13_sf, w2, w2_sf = [], [], [], []
    w13_scales, w2_scales = [], []
    for _ in range(EXPERTS):
        weight = torch.randn(2 * INTERMEDIATE, HIDDEN, generator=generator) * 0.05
        packed, sf, scale = quantize_weight(weight)
        w13.append(packed)
        w13_sf.append(sf)
        w13_scales.append(scale)
        weight = torch.randn(HIDDEN, INTERMEDIATE, generator=generator) * 0.05
        packed, sf, scale = quantize_weight(weight)
        w2.append(packed)
        w2_sf.append(sf)
        w2_scales.append(scale)
    return {
        "w13_weight": torch.stack(w13),
        "w13_weight_scale": torch.stack(w13_sf),
        "w13_weight_scale_2": torch.stack(w13_scales).unsqueeze(1).repeat(1, 2),
        "w2_weight": torch.stack(w2),
        "w2_weight_scale": torch.stack(w2_sf),
        "w2_weight_scale_2": torch.stack(w2_scales),
        "w13_input_scale": torch.tensor([0.75]),
        "w2_input_scale": torch.full((EXPERTS,), 0.5),
    }


def plan(
    solution,
    routing_mode,
    top_k,
    ep_size,
    *,
    requires_deferred,
    intermediate=INTERMEDIATE,
    hidden=HIDDEN,
):
    return moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="silu",
        routing_mode=routing_mode,
        requires_deferred_finalize=requires_deferred,
        ep_size=ep_size,
        num_experts=EXPERTS,
        top_k=top_k,
        ispp=intermediate,
        hidden=hidden,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        internal_activation_dtype="input",
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution=solution,
    )


def make_case(raw, solution, routing_mode, top_k, *, ep_rank, ep_size):
    selected = plan(solution, routing_mode, top_k, ep_size, requires_deferred=True)
    weights = Experts(raw, top_k, ep_rank, ep_size).cuda()
    moe_process_weights(selected, weights)
    return selected, weights


def inputs(tokens, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, device="cuda", generator=generator).bfloat16() * 0.2
    logits = torch.randn(tokens, EXPERTS, device="cuda", generator=generator).bfloat16()
    return x, logits


def precompute(logits, top_k):
    weights, ids = logits.float().topk(top_k, dim=-1)
    return ids.int(), weights.softmax(dim=-1)


def apply(case, x, logits, *, finalize, routes=None, prepared=None):
    selected, weights = case
    ids, scores = (None, None) if routes is None else routes
    return moe_apply(
        selected,
        x,
        weights,
        logits,
        topk_ids=ids,
        topk_weights=scores,
        do_finalize=finalize,
        routing_prepared=prepared,
        routing_staged=False,
    )


def combine(result):
    rows, scores, mapping = result
    mapping = mapping.reshape_as(scores)
    local = mapping >= 0
    rows = rows[mapping.clamp_min(0).long()].float()
    return (
        torch.where(local.unsqueeze(-1), rows * scores.float().unsqueeze(-1), 0)
        .sum(1)
        .bfloat16()
    )


def assert_output(actual, expected):
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.02)


@pytest.fixture(scope="module")
def raw_weights():
    return make_raw()


@pytest.fixture
def pdl(request):
    previous = pdl_enabled()
    pdl_enabled(request.param)
    try:
        yield request.param
    finally:
        pdl_enabled(previous)


@pytest.mark.parametrize("routing_mode", ["kernel_routing", "precomputed_topk"])
def test_auto_selects_native_and_explicit_cute_requires_aligned_width(routing_mode):
    assert (
        plan(None, routing_mode, 10, 1, requires_deferred=True)["solution"]
        == "flashinfer_trtllm"
    )
    assert (
        plan("flashinfer_cutedsl", routing_mode, 10, 1, requires_deferred=True)[
            "solution"
        ]
        == "flashinfer_cutedsl"
    )
    with pytest.raises((ValueError, LookupError, RuntimeError)):
        plan(
            "flashinfer_cutedsl",
            routing_mode,
            10,
            1,
            intermediate=192,
            requires_deferred=True,
        )


@pytest.mark.parametrize("pdl", [False, True], indirect=True)
def test_hybrid_graph_selects_fc1_from_physical_rows(raw_weights, pdl):
    from flashinfer import fp4_quantize

    hybrid = make_case(
        raw_weights, "flashinfer_hybrid", "kernel_routing", 10, ep_rank=0, ep_size=1
    )
    weights = hybrid[1]
    native = (
        plan("flashinfer_trtllm", "kernel_routing", 10, 1, requires_deferred=True),
        weights,
    )
    cute = (
        plan("flashinfer_cutedsl", "kernel_routing", 10, 1, requires_deferred=True),
        weights,
    )
    for tokens, expected in ((1023, native), (1024, cute)):
        x, logits = inputs(tokens, 442)
        packed = fp4_quantize(
            x,
            weights.w13_input_scale_quant,
            is_sf_swizzled_layout=False,
            enable_pdl=pdl,
        )
        # A zero BF16 input makes dropped prequantized data observable in the output.
        deferred = {
            "x": torch.zeros_like(x),
            "w": weights,
            "router_logits": logits,
            "x_quantized": packed,
            "do_finalize": False,
            "routing_staged": False,
        }
        moe_apply(hybrid[0], **deferred)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = moe_apply(hybrid[0], **deferred)

        graph.replay()
        reference = apply(expected, x, logits, finalize=True)
        assert_output(combine(out), reference)
        assert_output(apply(hybrid, x, logits, finalize=True), reference)

        # Both providers normally produce the same answer. Zero only the CuTe
        # FC1 scale to distinguish the captured launch by its numerical result.
        alpha = weights.cutedsl_fc1_alpha
        saved = alpha.clone()
        alpha.zero_()
        native_output = apply(native, x, logits, finalize=True)
        cute_output = apply(cute, x, logits, finalize=True)
        assert native_output.abs().max().item() > 0.002
        assert cute_output.count_nonzero().item() == 0
        graph.replay()
        assert_output(
            combine(out), native_output if expected is native else cute_output
        )
        alpha.copy_(saved)


def test_hybrid_requires_logits():
    selected = plan(
        "flashinfer_hybrid", "kernel_routing", 10, 1, requires_deferred=True
    )
    assert selected["solution"] == "flashinfer_hybrid"
    with pytest.raises(NoKernelFoundError, match="'routing_mode': 'precomputed_topk'"):
        plan("flashinfer_hybrid", "precomputed_topk", 10, 1, requires_deferred=True)


def test_hybrid_preserves_unnormalized_sigmoid_weights(raw_weights):
    from flashinfer.fused_moe import RoutingMethodType

    case = make_case(
        raw_weights, "flashinfer_hybrid", "kernel_routing", TOP_K, ep_rank=0, ep_size=1
    )
    case[1]._routing_method_type = RoutingMethodType.SigmoidRenorm
    case[1]._normalize_topk_weights = False
    x, logits = inputs(1024, 442)
    logits.zero_()
    for rows in (1023, 1024):
        _, scores, _ = apply(case, x[:rows], logits[:rows], finalize=False)
        # sigmoid(0) = 0.5 for every selected expert. Renormalization gives 1/top_k.
        torch.testing.assert_close(scores, torch.full_like(scores, 0.5), rtol=0, atol=0)


def test_padded_native_hidden_width_requires_backend_quantization():
    # A 384-wide native layer pads its expert GEMMs to 512. The router's
    # unpadded linear NVFP4 activation cannot be passed to this plan.
    selected = plan(
        "flashinfer_trtllm",
        "kernel_routing",
        10,
        1,
        hidden=384,
        requires_deferred=False,
    )
    assert not selected["linear_nvfp4_input"]


@pytest.mark.parametrize(
    "flaw", ["gate_up", "zero_up", "negative_up", "nan_up", "fc1_input", "fc2_input"]
)
def test_rejects_unsupported_scales(raw_weights, flaw):
    raw = dict(raw_weights)
    if flaw in ("gate_up", "zero_up", "negative_up", "nan_up"):
        scales = raw["w13_weight_scale_2"].clone()
        scales[0, 1] *= {
            "gate_up": 2,
            "zero_up": 0,
            "negative_up": -1,
            "nan_up": float("nan"),
        }[flaw]
        raw["w13_weight_scale_2"] = scales
    elif flaw == "fc1_input":
        raw["w13_input_scale"] = torch.tensor([1.0, 1.0])
    else:
        raw["w2_input_scale"] = raw["w2_input_scale"].clone()
        raw["w2_input_scale"][1] = 0.75
    with pytest.raises(ValueError, match="scale"):
        make_case(
            raw, "flashinfer_cutedsl", "precomputed_topk", TOP_K, ep_rank=0, ep_size=1
        )


def test_per_expert_scales_with_a_shared_fc1_norm(raw_weights):
    raw = dict(raw_weights)
    down = torch.tensor([0.25, 0.5, 1.0, 2.0]).repeat(EXPERTS // 4)
    gate = raw["w13_weight_scale_2"][:, 0]
    gate_up = torch.stack((gate, gate * (4 * down)), dim=1)
    gate_up[0, 0] = 0  # An inactive gate has zero output regardless of its up scale.
    raw.update(w13_weight_scale_2=gate_up, w2_input_scale=down)
    native = make_case(
        raw, "flashinfer_trtllm", "precomputed_topk", TOP_K, ep_rank=0, ep_size=1
    )
    raw.update(
        w2_input_scale=down[:, None], w13_input_scale=raw["w13_input_scale"].view(1, 1)
    )
    candidate = make_case(
        raw, "flashinfer_cutedsl", "precomputed_topk", TOP_K, ep_rank=0, ep_size=1
    )
    x, logits = inputs(129, 941)
    routes = precompute(logits, TOP_K)
    assert_output(
        apply(candidate, x, logits, routes=routes, finalize=True),
        apply(native, x, logits, routes=routes, finalize=True),
    )


@pytest.mark.parametrize("tokens", [1, 1025])
def test_bf16_precomputed_routes_preserve_weights(raw_weights, tokens):
    candidate = make_case(
        raw_weights,
        "flashinfer_cutedsl",
        "precomputed_topk",
        TOP_K,
        ep_rank=0,
        ep_size=1,
    )
    native = make_case(
        raw_weights,
        "flashinfer_trtllm",
        "precomputed_topk",
        TOP_K,
        ep_rank=0,
        ep_size=1,
    )
    x, logits = inputs(tokens, 318)
    ids, weights = precompute(logits, TOP_K)
    weights = weights.bfloat16()
    actual = apply(candidate, x, logits, routes=(ids, weights), finalize=False)
    assert actual[1] is weights
    expected = apply(native, x, logits, routes=(ids, weights.float()), finalize=True)
    assert_output(combine(actual), expected)


@pytest.mark.parametrize(
    "routing_mode,top_k,ep_rank,ep_size,pdl",
    [
        ("kernel_routing", 10, 0, 1, True),
        ("precomputed_topk", 4, 1, 2, False),
        ("precomputed_topk", 10, 1, 2, True),
    ],
    indirect=["pdl"],
)
def test_registered_paths_match_native_and_replay_new_routes(
    raw_weights, routing_mode, top_k, ep_rank, ep_size, pdl
):
    cases = [
        make_case(
            raw_weights, solution, routing_mode, top_k, ep_rank=ep_rank, ep_size=ep_size
        )
        for solution in ("flashinfer_cutedsl", "flashinfer_trtllm")
    ]
    x, logits = inputs(129, 83)
    routes = precompute(logits, top_k) if routing_mode == "precomputed_topk" else None
    candidate, native = cases
    expected = apply(native, x, logits, finalize=True, routes=routes)
    assert_output(apply(candidate, x, logits, finalize=True, routes=routes), expected)
    final = combine(apply(candidate, x, logits, finalize=False, routes=routes))
    assert_output(final, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        deferred = apply(candidate, x, logits, finalize=False, routes=routes)
    for seed in (185, 193):
        _, replacement = inputs(len(logits), seed)
        logits.copy_(replacement)
        if routes is not None:
            ids, scores = precompute(logits, top_k)
            routes[0].copy_(ids)
            routes[1].copy_(scores)
        graph.replay()
        expected = apply(native, x, logits, finalize=False, routes=routes)
        assert_output(combine(deferred), combine(expected))
        if routes is None:
            torch.testing.assert_close(
                deferred[1].float(), expected[1].float(), atol=0, rtol=0
            )
        if ep_size > 1:
            assert (deferred[2] < 0).any()


@pytest.mark.parametrize("solution", ["flashinfer_trtllm", "flashinfer_cutedsl"])
def test_router_quantized_input_matches_plain_bf16(raw_weights, solution):
    from flashinfer import fp4_quantize

    x, logits = inputs(17, 351)
    selected, weights = make_case(
        raw_weights, solution, "kernel_routing", 10, ep_rank=0, ep_size=1
    )
    assert selected["linear_nvfp4_input"]
    codes, scales = fp4_quantize(
        x,
        weights.w13_input_scale_quant,
        is_sf_swizzled_layout=False,
        enable_pdl=pdl_enabled(),
    )
    expected = moe_apply(
        selected, x, weights, logits, do_finalize=True, routing_staged=False
    )
    actual = moe_apply(
        selected,
        x,
        weights,
        logits,
        x_quantized=(codes, scales),
        do_finalize=True,
        routing_staged=False,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # The model can pass router-produced packed data alongside BF16 rows.
    # Ignoring that argument would silently quantize x a second time.
    with pytest.raises(ValueError):
        moe_apply(
            selected,
            x,
            weights,
            logits,
            x_quantized=(codes, scales[:-1]),
            do_finalize=True,
            routing_staged=False,
        )


def test_fused_router_replay_skips_remote_experts(raw_weights):
    candidate, native = [
        make_case(
            raw_weights, solution, "precomputed_topk", TOP_K, ep_rank=1, ep_size=2
        )
        for solution in ("flashinfer_cutedsl", "flashinfer_trtllm")
    ]
    tokens = FUSED_ROUTING_MAX_TOKENS
    x, logits = inputs(tokens, 202)
    correction_bias = torch.zeros(EXPERTS, device="cuda")
    selected, weights = candidate
    prepared = selected["prepare_routing"](selected, weights, tokens, TOP_K)
    assert prepared is not None

    def route():
        return moe_sigmoid_bias_topk_routing(
            logits,
            correction_bias,
            TOP_K,
            1.0,
            True,
            EXPERTS // 2,
            EXPERTS // 2,
            prepared.routing,
            pdl_enabled(),
            bias_space="score",
        )

    def run():
        scores, ids = route()
        return (
            ids,
            scores,
            apply(
                candidate,
                x,
                logits,
                routes=(ids, scores),
                prepared=prepared,
                finalize=False,
            ),
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, scores, result = run()
    for shift in (0, EXPERTS // 2):
        logits.copy_(torch.roll(logits, shift, dims=1))
        graph.replay()
        expected = apply(native, x, logits, routes=(ids, scores), finalize=False)
        assert_output(combine(result), combine(expected))
        assert (result[2] < 0).any()


def test_routes_and_outputs_have_call_lifetime(raw_weights):
    from utils import assert_no_cute_compile

    case = make_case(
        raw_weights, "flashinfer_cutedsl", "precomputed_topk", 10, ep_rank=0, ep_size=1
    )

    def call(tokens):
        x, logits = inputs(tokens, tokens + 10)
        ids, scores = precompute(logits, 10)
        refs = [weakref.ref(tensor) for tensor in (x, logits, ids, scores)]
        result = apply(case, x, logits, routes=(ids, scores), finalize=False)
        refs.extend(weakref.ref(tensor) for tensor in result)
        return refs

    call(513)
    torch.cuda.synchronize()
    gc.collect()
    baseline = torch.cuda.memory_allocated()
    for tokens in (17, 33, 257, 129):
        with assert_no_cute_compile():
            refs = call(tokens)
        torch.cuda.synchronize()
        gc.collect()
        assert all(ref() is None for ref in refs)
        # The largest shape has already run. New sizes below that high-water
        # mark must not retain a second set of GPU buffers.
        assert torch.cuda.memory_allocated() == baseline


@pytest.mark.parametrize("mode", ["kernel_routing", "precomputed_topk"])
def test_zero_tokens(raw_weights, mode):
    case = make_case(raw_weights, "flashinfer_cutedsl", mode, 10, ep_rank=0, ep_size=1)
    x, logits = inputs(0, 2)
    routes = precompute(logits, 10) if mode == "precomputed_topk" else None
    rows, scores, mapping = apply(case, x, logits, finalize=False, routes=routes)
    assert rows.shape == (0, HIDDEN) and rows.dtype == torch.bfloat16
    assert scores.shape == (0, 10) and mapping.numel() == 0
    output = apply(case, x, logits, finalize=True, routes=routes)
    assert output.shape == (0, HIDDEN) and output.dtype == torch.bfloat16


def _check_release_resume(top_k):
    from functools import partial

    from tokenspeed_kernel.workspace import register_workspace_region
    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    workspace_saver = TorchMemorySaver()
    register_workspace_region(
        partial(workspace_saver.region, tag="weights", enable_cpu_backup=True)
    )
    with saver.region(tag="weights", enable_cpu_backup=True):
        case = make_case(
            make_raw(),
            "flashinfer_cutedsl",
            "precomputed_topk",
            top_k,
            ep_rank=0,
            ep_size=1,
        )

    def one_forward(tokens):
        # Use ordinary transient router tensors, as in eager serving.
        x, logits = inputs(tokens, tokens)
        selected, weights = case
        prepared = selected["prepare_routing"](selected, weights, tokens, top_k)
        if prepared is None:
            routes = precompute(logits, top_k)
        else:
            scores, ids = moe_sigmoid_bias_topk_routing(
                logits,
                torch.zeros(EXPERTS, device="cuda"),
                top_k,
                1.0,
                True,
                0,
                EXPERTS,
                prepared.routing,
                pdl_enabled(),
                bias_space="score",
            )
            routes = ids, scores
        return apply(
            case, x, logits, routes=routes, prepared=prepared, finalize=True
        ).cpu()

    sizes = (1, FUSED_ROUTING_MAX_TOKENS) if top_k == TOP_K else (129,)
    references = {tokens: one_forward(tokens) for tokens in sizes}
    tracked = list(case[1].parameters())
    if top_k == TOP_K:
        selected, weights = case
        for tokens in sizes:
            slot = selected["prepare_routing"](selected, weights, tokens, top_k).routing
            tracked.extend(
                getattr(slot, field.name) for field in dataclasses.fields(slot)
            )
    for tokens in (17, 257, 513):
        one_forward(tokens)
        # Fused routing metadata is mutable scratch. Snapshot its current bytes
        # immediately before each pause, then verify the restored contents.
        snapshots = [p.detach().contiguous().view(torch.uint8).cpu() for p in tracked]
        pointers = [p.data_ptr() for p in tracked]
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        segments = torch.cuda.memory_snapshot()
        ordinary = sum(
            segment["total_size"]
            for segment in segments
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        for p, snapshot, ptr in zip(tracked, snapshots, pointers):
            assert p.data_ptr() == ptr
            torch.testing.assert_close(
                p.detach().contiguous().view(torch.uint8).cpu(),
                snapshot,
                rtol=0,
                atol=0,
            )
        for size, reference in references.items():
            torch.testing.assert_close(one_forward(size), reference, rtol=0, atol=0)
        print(
            f"top_k={top_k} growth={tokens} ordinary_bytes={ordinary}, "
            f"restored {len(tracked)} tensors and exact outputs for sizes={sizes}",
            flush=True,
        )


@pytest.mark.parametrize("top_k", [10, TOP_K])
def test_release_resume(top_k):
    import os
    import subprocess
    import sys
    from pathlib import Path

    saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    source = (
        f"import runpy; runpy.run_path({str(path)!r})['_check_release_resume']({top_k})"
    )
    search_paths = [
        str(path.parents[3]),
        str(path.parents[4] / "python"),
    ]
    with saver.configure_subprocess():
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                [*search_paths, os.environ.get("PYTHONPATH", "")]
            ),
        )
        subprocess.run([sys.executable, "-c", source], check=True, timeout=600, env=env)


@pytest.mark.parametrize(
    "mode,expanded",
    [("kernel_routing", 2**31 - 1536), ("precomputed_topk", 2**31 - 512)],
)
def test_route_capacity_checked_before_routing(mode, expanded):
    # Both expanded maps fit in int32. For logits the global expert count
    # overflows after per-expert padding even though this rank's count fits.
    rows = expanded // TOP_K
    selected = plan(
        "flashinfer_cutedsl", mode, TOP_K, ep_size=2, requires_deferred=True
    )
    weights = Experts({}, TOP_K, ep_rank=0, ep_size=2)
    x = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device="meta")
    logits = torch.empty((rows, EXPERTS), dtype=torch.bfloat16, device="meta")
    routes = None
    if mode == "precomputed_topk":
        ids = torch.empty((rows, TOP_K), dtype=torch.int32, device="meta")
        scores = torch.empty((rows, TOP_K), dtype=torch.float32, device="meta")
        routes = ids, scores
    with pytest.raises(ValueError, match="int32 row limit"):
        apply((selected, weights), x, logits, finalize=False, routes=routes)


@pytest.mark.parametrize("rows,width", [(128, 128), (128, 384), (2048, 256)])
def test_native_fc2_small_operand_backing(rows, width):
    from tokenspeed_kernel.thirdparty.flashinfer.cute_dsl_trtllm_fc1 import (
        allocate_fc1_output,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_block_scaled_bmm import (
        allocate_native_fc2_operand,
    )

    device = torch.device("cpu")
    codes, scales = allocate_fc1_output(rows, width, device)
    output = allocate_native_fc2_operand(rows, width, torch.bfloat16, device)[:rows]
    assert codes.shape == (rows, width // 2)
    assert output.shape == (rows, width)
    packed_row_bytes = width // 2
    storage_rows = max(rows, (128 * 1024 + packed_row_bytes - 1) // packed_row_bytes)
    assert codes.untyped_storage().nbytes() == storage_rows * packed_row_bytes
    assert scales.numel() == rows * width // 16
    assert (
        scales.untyped_storage().nbytes()
        == (storage_rows + 127) // 128 * 128 * width // 16
    )
    assert output.untyped_storage().nbytes() >= max(128 * 1024, rows * width * 2)


@pytest.mark.parametrize("capacity,row_bytes", [(128, 768), (128, 1536), (512, 768)])
def test_block_scaled_route_input_backing(capacity, row_bytes):
    from tokenspeed_kernel.ops.moe._flashinfer.route_tiles import _tiled_input

    scale_cols = row_bytes // 8
    values, scales = _tiled_input(
        capacity, row_bytes // 4, scale_cols, torch.device("cpu")
    )
    assert values.shape == (capacity, row_bytes // 4)
    assert scales.shape == (capacity * scale_cols // 4,)
    storage_rows = max(capacity, -(-128 * 1024 // row_bytes))
    assert values.untyped_storage().nbytes() == storage_rows * row_bytes
    assert scales.untyped_storage().nbytes() >= storage_rows * scale_cols


def test_fc1_int32_layout_limits():
    from tokenspeed_kernel.thirdparty.flashinfer.cute_dsl_trtllm_fc1 import (
        allocate_fc1_output,
    )

    # One expert has exactly 2**31 scale bytes, independent of EP.
    selected = plan(
        "flashinfer_cutedsl",
        "precomputed_topk",
        TOP_K,
        ep_size=1,
        requires_deferred=True,
    )
    weights = Experts({}, TOP_K, ep_rank=0, ep_size=1)
    gate_up_rows = 2**31 // (HIDDEN // 16)
    weights.w13_weight = torch.nn.Parameter(
        torch.empty(
            (EXPERTS, gate_up_rows, HIDDEN // 2), device="meta", dtype=torch.uint8
        ),
        requires_grad=False,
    )
    with pytest.raises(ValueError, match="int32 expert scale stride"):
        moe_process_weights(selected, weights)

    # Each dimension fits int32, but the product is 2**31 work tiles.
    with pytest.raises(ValueError, match="int32 persistent tile index"):
        allocate_fc1_output(128 * 2**16, 128 * 2**15, torch.device("meta"))
