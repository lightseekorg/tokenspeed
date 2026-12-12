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

"""CuTe DSL MXFP8/MXFP4 port versus the TRT-LLM-Gen SiTU cubins."""

import pytest
import torch
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.selection import NoKernelFoundError
from utils import (
    assert_no_cute_compile,
    assert_no_triton_compile,
    make_mxfp4_moe_weights,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (10, 0) <= torch.cuda.get_device_capability() <= (10, 3),
    reason="requires Blackwell",
)


class Experts(torch.nn.Module):
    def __init__(self, raw, *, hidden, intermediate, experts, top_k):
        super().__init__()
        self.num_experts = self.num_local_experts = experts
        self.hidden_size = hidden
        self.intermediate_size = intermediate
        self.top_k = top_k
        self.tp_size = 1
        self.ep_rank = 0
        self.w13_input_layout = "concatenated"
        self.activation_situ_beta = 4.0
        self.activation_situ_linear_beta = 25.0
        self._moe_backend_state = None
        self.w13_weight = torch.nn.Parameter(
            raw["w13_weight"].clone(), requires_grad=False
        )
        self.w13_weight_scale = torch.nn.Parameter(
            raw["w13_scale"].clone(), requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(
            raw["w2_weight"].clone(), requires_grad=False
        )
        self.w2_weight_scale = torch.nn.Parameter(
            raw["w2_scale"].clone(), requires_grad=False
        )


def _plan(solution, hidden, intermediate):
    return moe_plan(
        hidden=hidden,
        swiglu_form="standard",
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        ep_size=1,
        ispp=intermediate,
        weight_dtype="mxfp4",
        activation="situ",
        routing_mode="precomputed_topk",
        internal_activation_dtype="fp8",
        solution=solution,
    )


def make_case(*, hidden=256, intermediate=128, experts=8, top_k=2):
    generator = torch.Generator().manual_seed(20261127)
    raw = {
        name: value.cuda()
        for name, value in make_mxfp4_moe_weights(
            experts,
            hidden,
            intermediate,
            generator,
            device="cpu",
            scale_range=(122, 125),
        ).items()
    }
    plans, banks = [], []
    for solution in ("flashinfer_cutedsl", "flashinfer_trtllm"):
        bank = Experts(
            raw, hidden=hidden, intermediate=intermediate, experts=experts, top_k=top_k
        )
        plan = _plan(solution, hidden, intermediate)
        moe_process_weights(plan, bank)
        plans.append(plan)
        banks.append(bank)
    return plans, banks


def inputs(tokens, *, hidden=256, experts=8, top_k=2):
    generator = torch.Generator().manual_seed(tokens + 17)
    x = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, generator=generator) * 0.2
    ).cuda()
    scores = torch.randn(tokens, experts, generator=generator).cuda()
    ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    weights = torch.rand(tokens, top_k, generator=generator).cuda()
    weights = (weights / weights.sum(-1, keepdim=True)).bfloat16()
    return x, ids, weights


def strided_int64_ids(ids, experts):
    ids = ids.long()
    return torch.stack((ids, (ids + 1) % experts), dim=-1).flatten(1)[:, ::2]


def run(plan, bank, x, ids, weights):
    return moe_apply(
        plan, x, bank, None, topk_ids=ids, topk_weights=weights, routing_staged=False
    )


def cubin(bank, x, ids, weights):
    # Use the public entry point: the repository's private tactic adapter
    # depends on a different FlashInfer tuner ABI in some developer installs.
    from flashinfer import ActivationType, mxfp8_quantize
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

    quantized, scales = mxfp8_quantize(
        x, False, alignment=x.shape[1], backend="cute-dsl"
    )
    output = torch.empty_like(x)
    trtllm_fp4_block_scale_routed_moe(
        topk_ids=(ids, weights),
        routing_bias=None,
        hidden_states=quantized,
        hidden_states_scale=scales.view(torch.float8_e4m3fn).reshape(x.shape[0], -1),
        gemm1_weights=bank.w13_weight,
        gemm1_weights_scale=bank.w13_weight_scale.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=bank.gemm1_alpha,
        gemm1_beta=bank.gemm1_beta,
        gemm1_clamp_limit=None,
        gemm2_weights=bank.w2_weight,
        gemm2_weights_scale=bank.w2_weight_scale.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=bank.num_experts,
        top_k=ids.shape[1],
        n_group=None,
        topk_group=None,
        intermediate_size=bank.intermediate_size_per_partition,
        local_expert_offset=0,
        local_num_experts=bank.num_local_experts,
        routed_scaling_factor=None,
        routing_method_type=1,
        do_finalize=True,
        enable_pdl=False,
        activation_type=ActivationType.Situ,
        tune_max_num_tokens=max(x.shape[0], 1),
        output=output,
    )
    return output


@pytest.fixture(scope="module")
def small_case():
    return make_case()


def assert_equivalent(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        actual.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
    )


@pytest.mark.parametrize("tokens", [1, 17, 128, 513, 1025, 8193])
@pytest.mark.parametrize("routing", ["random", "skewed"])
def test_cubin_equivalence(small_case, tokens, routing):
    plans, banks = small_case
    x, ids, weights = inputs(tokens)
    if routing == "skewed":
        ids[:, 0] = 0
        ids[:, 1] = 7
    actual = run(plans[0], banks[0], x, ids, weights)
    expected = cubin(banks[1], x, ids, weights)
    assert_equivalent(actual, expected)


def test_hidden_alignment_at_plan_selection():
    plan = _plan("flashinfer_cutedsl", hidden=384, intermediate=128)
    assert plan["apply_kernel_name"] == "cute_dsl_mxfp4_situ_routed_moe_apply"
    with pytest.raises(NoKernelFoundError):
        _plan("flashinfer_cutedsl", hidden=320, intermediate=128)


@pytest.mark.parametrize("tokens", [17, 2048])
def test_masked_routes(small_case, tokens):
    plans, banks = small_case
    x, ids, weights = inputs(tokens)
    masked = torch.zeros_like(ids, dtype=torch.bool)
    masked[::4] = True
    masked[1::4, 0] = True
    masked[2::4, 1] = True
    expected = cubin(banks[1], x, ids, weights.masked_fill(masked, 0))
    actual = run(
        plans[0],
        banks[0],
        x,
        ids.masked_fill(masked, -1),
        weights.masked_fill(masked, float("nan")),
    )
    assert_equivalent(actual, expected)
    actual = run(plans[0], banks[0], x, torch.full_like(ids, -1), weights)
    assert_equivalent(actual, torch.zeros_like(x))


@pytest.mark.parametrize("tokens", [1, 33])
def test_repeated_routes(small_case, tokens):
    plans, banks = small_case
    x, ids, weights = inputs(tokens)
    ids.zero_()
    weights[:, 0] = 0.25
    weights[:, 1] = 0.75
    repeated = run(plans[0], banks[0], x, ids, weights)
    # Two identical expert outputs with exactly representable weights sum
    # to the same BF16 value as one unit-weighted route.
    ids[:, 1] = 1
    weights[:, 0] = 1
    weights[:, 1] = 0
    expected = run(plans[0], banks[0], x, ids, weights)
    assert_equivalent(repeated, expected)


@pytest.mark.parametrize(
    "hidden,intermediate,experts,top_k,tokens",
    [
        (3584, 256, 896, 16, 4),
        (3584, 256, 896, 16, 129),
        (3584, 2048, 32, 16, 1025),
        (384, 128, 8, 2, 896),
        (384, 128, 8, 2, 897),
        (384, 128, 8, 2, 1025),
        (384, 128, 8, 2, 2048),
        (384, 128, 8, 2, 3584),
        (384, 128, 8, 2, 3585),
    ],
)
def test_k3_shapes(hidden, intermediate, experts, top_k, tokens):
    plans, banks = make_case(
        hidden=hidden, intermediate=intermediate, experts=experts, top_k=top_k
    )
    x, ids, weights = inputs(tokens, hidden=hidden, experts=experts, top_k=top_k)
    assert_equivalent(
        run(plans[0], banks[0], x, ids, weights), cubin(banks[1], x, ids, weights)
    )


@pytest.mark.parametrize("tokens", [1537, 2048])
@pytest.mark.parametrize("routing", ["random", "skewed"])
def test_fc2_overlapping_accumulator_tail(tokens, routing):
    # These densities select 256-row FC2 tiles. Hidden=384 also leaves a
    # partial feature tile, while the route counts exercise padded tails.
    plans, banks = make_case(hidden=384, intermediate=1024)
    x, ids, weights = inputs(tokens, hidden=384)
    if routing == "skewed":
        ids[:, 0] = 0
        ids[:, 1] = 7
    expected = cubin(banks[1], x, ids, weights)
    assert_equivalent(run(plans[0], banks[0], x, ids, weights), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(plans[0], banks[0], x, ids, weights)
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        graph.replay()
        assert_equivalent(actual, cubin(banks[1], x, ids, weights))


def test_adaptive_route_tmem_lifetime():
    plans, banks = make_case(hidden=3584, intermediate=384, experts=896, top_k=16)
    x, ids, weights = inputs(306, hidden=3584, experts=896, top_k=16)
    ids.copy_((torch.arange(306 * 16, device="cuda") % 894 + 2).reshape(306, 16))
    ids[:253, 0] = 0
    ids[:239, 1] = 1
    expected = cubin(banks[1], x, ids, weights)
    for _ in range(3):
        assert_equivalent(run(plans[0], banks[0], x, ids, weights), expected)


def test_empty_and_zero_input(small_case):
    plans, banks = small_case
    x, ids, weights = inputs(0)
    assert run(plans[0], banks[0], x, ids, weights).shape == (0, 256)
    x, ids, weights = inputs(17)
    x.zero_()
    assert torch.count_nonzero(run(plans[0], banks[0], x, ids, weights)) == 0


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_adaptive_route_geometry_graph(small_case, enable_pdl):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        apply_mxfp4_situ,
        sort_routes,
    )

    _, banks = small_case
    x, ids, weights = inputs(1792)

    def launch():
        return apply_mxfp4_situ(
            x, banks[0], weights, ids, output=None, enable_pdl=enable_pdl
        )

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = launch()
    # Expected tile counts are ordered by physical capacity: 64, 128, 192, 256.
    for sizes, tile_counts in (
        ([448, 448, 448, 448, 448, 448, 448, 448], (0, 0, 0, 16)),
        ([384, 384, 384, 384, 384, 384, 640, 640], (0, 0, 12, 6)),
        ([192, 480, 480, 480, 480, 480, 480, 512], (0, 0, 4, 12)),
        ([0, 0, 0, 0, 0, 0, 0, 3584], (0, 0, 19, 0)),
        ([1, 64, 65, 128, 129, 192, 560, 2445], (2, 2, 18, 0)),
        ([16, 17, 63, 127, 193, 240, 241, 2687], (3, 1, 14, 3)),
        # The wide pass reuses the small pass's barriers after two skipped passes.
        ([1, 1, 1, 1, 1, 1, 1789, 1789], (6, 0, 0, 14)),
        ([720, 721, 480, 481, 240, 241, 192, 509], (0, 0, 11, 7)),
        (None, (0, 0, 0, 0)),
        ([448, 448, 448, 448, 448, 448, 448, 448], (0, 0, 0, 16)),
    ):
        if sizes is None:
            ids.fill_(-1)
        else:
            route_ids = torch.repeat_interleave(torch.arange(8), torch.tensor(sizes))
            ids.copy_(route_ids.reshape(2, -1).T)
        x.copy_(torch.randn_like(x) * 0.2)
        # Reuse the role-specific barriers with the same geometry on each replay.
        for _ in range(2):
            graph.replay()
            if sizes is None:
                torch.testing.assert_close(actual, torch.zeros_like(x), atol=0, rtol=0)
            else:
                assert_equivalent(actual, cubin(banks[1], x, ids, weights))
        counts = torch.stack(
            [
                torch.bincount(
                    ids[shard::8][ids[shard::8] >= 0].long(), minlength=8
                ).int()
                for shard in range(8)
            ]
        )
        gather, _, count, tiles, _, _, fc2_tiles, inverse = sort_routes(
            ids,
            8,
            counts,
            torch.zeros_like(counts),
            fc1_tile_rows=256,
            fc2_tile_rows=256,
            adaptive_tiles=True,
        )
        small_tiles, medium_tiles, narrow_tiles, wide_tiles = tile_counts
        narrow_rows = 192 * narrow_tiles
        wide_rows = 256 * wide_tiles
        wide_start = (narrow_rows + 383) // 384 * 384
        medium_start = wide_start + wide_rows
        small_start = medium_start + 128 * medium_tiles
        assert count[0].item() == small_start + 64 * small_tiles
        indices = [0, 4, 8, 12, 16, 20, 24, 28]
        assert tiles[indices].tolist() == [
            narrow_rows // 192,
            wide_rows // 256,
            0,
            wide_start,
            small_tiles,
            small_start,
            medium_tiles,
            medium_start,
        ]
        assert_equivalent(tiles[indices], fc2_tiles[indices])
        assert torch.all(gather[narrow_rows:wide_start] == -1)
        if sizes is None:
            assert torch.all(inverse == -1)
            continue
        assert torch.unique(inverse).numel() == ids.numel()
        expected_tokens = torch.arange(
            ids.shape[0], device=ids.device
        ).repeat_interleave(ids.shape[1])
        torch.testing.assert_close(
            gather[inverse.long()].long(), expected_tokens, atol=0, rtol=0
        )


@pytest.mark.parametrize("intermediate", [128, 1024])
def test_graph_and_runtime_rows(small_case, intermediate):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        _expand_fc1,
        _finalize,
        _quantize_and_count_routes,
        _route_offsets,
        _route_scatter,
        _route_tiles,
    )

    plans, banks = (
        small_case if intermediate == 128 else make_case(intermediate=intermediate)
    )
    kernels = (
        _route_offsets,
        _route_scatter,
        _route_tiles,
        _quantize_and_count_routes,
        _finalize,
        _expand_fc1,
    )
    x, ids, weights = inputs(17)
    run(plans[0], banks[0], x, ids, weights)
    for tokens in (
        1,
        16,
        33,
        65,
        128,
        256,
        513,
        641,
        896,
        897,
        1025,
        1537,
        2048,
        3072,
        3584,
        3585,
    ):
        varied = inputs(tokens)
        expected = cubin(banks[1], *varied)
        with assert_no_cute_compile(), assert_no_triton_compile(*kernels):
            result = run(plans[0], banks[0], *varied)
        assert_equivalent(result, expected)
    for capture_tokens in (17, 641, 897, 2048, 3584):
        x, ids, weights = inputs(capture_tokens)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run(plans[0], banks[0], x, ids, weights)
        for _ in range(3):
            x.copy_(torch.randn_like(x))
            ids.copy_(
                torch.randn(capture_tokens, 8, device="cuda").topk(2, dim=-1).indices
            )
            graph.replay()
            assert_equivalent(actual, cubin(banks[1], x, ids, weights))


def test_finalize_large_element_offset():
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import _finalize

    hidden = 128
    last_row = 2**31 // hidden + 1
    size = (last_row + 1) * hidden * 4
    if torch.cuda.mem_get_info()[0] < size + 2**30:
        pytest.skip("requires 9 GiB free for a sparse far-end offset probe")
    routes = torch.empty((last_row + 1, hidden), dtype=torch.float32, device="cuda")
    routes[-1].fill_(2.0)
    inverse = torch.tensor([last_row], dtype=torch.int32, device="cuda")
    weights = torch.tensor([0.5], dtype=torch.bfloat16, device="cuda")
    output = torch.empty((1, hidden), dtype=torch.bfloat16, device="cuda")
    _finalize[(1, 1)](
        routes,
        inverse,
        weights,
        output,
        hidden,
        1,
        512,
        num_warps=1,
        enable_fp_fusion=False,
    )
    torch.testing.assert_close(output, torch.ones_like(output), rtol=0, atol=0)


def test_gather_large_element_offset():
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import grouped_gemm

    hidden = 128
    last_row = 2**31 // hidden + 1
    if torch.cuda.mem_get_info()[0] < (last_row + 1) * hidden + 2**30:
        pytest.skip("requires 3 GiB free for a sparse far-end gather probe")
    sparse = torch.empty(
        (last_row + 1, hidden), dtype=torch.float8_e4m3fn, device="cuda"
    )
    sparse[-1].fill_(1.0)
    compact = torch.ones((1, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    weight = torch.full((1, 256, 64), 0x22, dtype=torch.uint8, device="cuda")
    weight_scales = torch.full((1, 256, 4), 127, dtype=torch.uint8, device="cuda")
    expert_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    tile_count = torch.ones_like(expert_ids)
    results = []
    for source, source_row in ((compact, 0), (sparse, last_row)):
        input_scales = torch.empty(
            (source.shape[0], 4), dtype=torch.uint8, device="cuda"
        )
        input_scales[source_row].fill_(127)
        output = torch.empty((128, 128), dtype=torch.float8_e4m3fn, device="cuda")
        output_scales = torch.empty((128, 4), dtype=torch.uint8, device="cuda")
        gather = torch.full((128,), source_row, dtype=torch.int32, device="cuda")
        grouped_gemm(
            source,
            input_scales,
            weight,
            weight_scales,
            expert_ids,
            tile_count,
            output,
            enable_pdl=False,
            situ=(4.0, 25.0),
            output_scales=output_scales,
            gather_indices=gather,
            route_input_rows=None,
            swap_ab=False,
            route_tile_rows=128,
        )
        results.append((output.view(torch.uint8), output_scales))
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _check_release_resume(intermediate):
    """Validate release/resume in a subprocess without preload-pool teardown."""
    import gc
    import os

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        plans, banks = make_case(intermediate=intermediate)
        cases = [inputs(tokens) for tokens in (17, 32, 33, 513, 897, 2048, 3073)]
        x, ids, scores = cases[0]
        cases[0] = (x, strided_int64_ids(ids, banks[0].num_experts), scores)
        x, ids, scores = inputs(257)
        ids[:, 0] = 0
        ids[:, 1] = banks[0].num_experts - 1
        cases.append((x, ids, scores))
    pointers = [p.data_ptr() for bank in banks for p in bank.parameters()]
    snapshots = [p.cpu() for bank in banks for p in bank.parameters()]
    expected = []
    for varied in cases:
        expected.append(run(plans[0], banks[0], *varied).cpu())
        for _ in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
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
            for param, pointer, snapshot in zip(
                (p for bank in banks for p in bank.parameters()),
                pointers,
                snapshots,
                strict=True,
            ):
                assert param.data_ptr() == pointer
                torch.testing.assert_close(param.cpu(), snapshot, rtol=0, atol=0)
            for case, reference in zip(cases, expected, strict=True):
                torch.testing.assert_close(
                    run(plans[0], banks[0], *case).cpu(), reference, rtol=0, atol=0
                )

    torch.cuda.synchronize()
    # All checks have completed. Some Torch builds abort when destroying
    # preload-backed MemPools; this subprocess leaves their cleanup to process exit.
    os._exit(0)


@pytest.mark.parametrize("intermediate", [128, 1024])
def test_release_resume(intermediate):
    import subprocess
    import sys
    from pathlib import Path

    saver = pytest.importorskip("torch_memory_saver")
    source = (
        "import sys, runpy; "
        f"sys.path[:0] = {[str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]!r}; "
        f"runpy.run_path({__file__!r})['_check_release_resume']({intermediate})"
    )
    with saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=600)


def test_input_quantization_matches_flashinfer():
    from flashinfer import mxfp8_quantize
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        _quantize_and_count_routes,
    )

    generator = torch.Generator().manual_seed(61)
    x = torch.randn((128, 256), generator=generator).bfloat16()
    x[0].zero_()
    x[1].fill_(torch.finfo(torch.bfloat16).tiny / 128)
    x[2].fill_(65536)
    x = x.cuda()
    actual = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    linear_scales = torch.empty((128, 8), dtype=torch.uint8, device="cuda")
    _, ids, _ = inputs(128)
    ids[::3, 0] = -1
    ids[1::3] = -1
    counts = torch.zeros((8, 8), dtype=torch.int32, device="cuda")
    _quantize_and_count_routes[(128,)](
        x, actual, linear_scales, ids, counts, 128, 256, 2, 8, 8
    )
    torch.testing.assert_close(
        counts.sum(0).int(),
        torch.bincount(ids[ids >= 0].long(), minlength=8).int(),
        atol=0,
        rtol=0,
    )
    expected, expected_scales = mxfp8_quantize(
        x, False, alignment=256, backend="cute-dsl"
    )
    torch.testing.assert_close(
        actual.view(torch.uint8),
        expected.view(torch.uint8).reshape_as(actual),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        linear_scales, expected_scales.view(torch.uint8).reshape(128, 8), rtol=0, atol=0
    )


# All-pairs set over (experts/top_k, tokens, FC1/FC2 tile rows, routing): every
# pair of values of any two parameters appears in at least one case, and each
# tile geometry runs with both values of every other parameter.
@pytest.mark.parametrize(
    "experts,top_k,tokens,fc1_tile_rows,fc2_tile_rows,routing",
    [
        (8, 2, 17, 192, 64, "random"),
        (32, 16, 513, 192, 64, "skewed"),
        (8, 2, 513, 192, 192, "skewed"),
        (32, 16, 17, 192, 192, "random"),
        (32, 16, 17, 128, 256, "skewed"),
        (8, 2, 513, 128, 256, "random"),
        (8, 2, 17, 256, 256, "skewed"),
        (32, 16, 513, 256, 256, "random"),
    ],
)
def test_route_maps_with_padding(
    experts, top_k, tokens, fc1_tile_rows, fc2_tile_rows, routing
):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import sort_routes

    _, ids, _ = inputs(tokens, experts=experts, top_k=top_k)
    if routing == "skewed":
        ids.copy_(torch.arange(top_k, dtype=torch.int32, device="cuda")[None, :])
    shards = 8
    counts = torch.bincount(ids.flatten().long(), minlength=experts).int()
    shard_counts = torch.stack(
        [
            torch.bincount(ids[shard::shards].flatten().long(), minlength=experts).int()
            for shard in range(shards)
        ]
    )
    cursors = torch.zeros_like(shard_counts)
    gather, _, count, _, fc2_experts, fc2_input_rows, fc2_tile_count, inverse = (
        sort_routes(
            ids,
            experts,
            shard_counts,
            cursors,
            fc2_tile_rows=fc2_tile_rows,
            fc1_tile_rows=fc1_tile_rows,
            adaptive_tiles=False,
        )
    )
    input_start = output_start = tile_start = 0
    for expert, size in enumerate(counts.cpu().tolist()):
        routes_for_expert = (ids.flatten() == expert).nonzero().flatten()
        local = inverse[routes_for_expert].long() - output_start
        torch.testing.assert_close(
            gather[input_start + local],
            (routes_for_expert // top_k).int(),
            atol=0,
            rtol=0,
        )
        padded = (size + fc1_tile_rows - 1) // fc1_tile_rows * fc1_tile_rows
        torch.testing.assert_close(
            gather[input_start + size : input_start + padded],
            torch.full((padded - size,), -1, dtype=torch.int32, device="cuda"),
            atol=0,
            rtol=0,
        )
        tiles = (size + fc2_tile_rows - 1) // fc2_tile_rows
        torch.testing.assert_close(
            fc2_experts[tile_start : tile_start + tiles],
            torch.full((tiles,), expert, dtype=torch.int32, device="cuda"),
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            fc2_input_rows[tile_start : tile_start + tiles],
            input_start
            + torch.arange(tiles, dtype=torch.int32, device="cuda") * fc2_tile_rows,
            atol=0,
            rtol=0,
        )
        input_start += padded
        output_start += tiles * fc2_tile_rows
        tile_start += tiles
    assert count.item() == input_start
    assert fc2_tile_count.item() == tile_start


def test_streamed_weight_shards_match_full_bank(small_case):
    plans, banks = small_case
    generator = torch.Generator().manual_seed(20261127)
    raw = {
        name: value.cuda()
        for name, value in make_mxfp4_moe_weights(
            8, 256, 128, generator, device="cpu", scale_range=(122, 125)
        ).items()
    }
    shards = []
    for start in (0, 4):
        bank = Experts(
            {name: value[start : start + 4] for name, value in raw.items()},
            hidden=256,
            intermediate=128,
            experts=8,
            top_k=2,
        )
        prepared = moe_process_weights(plans[0], bank)
        shards.append((bank, prepared))
    views = {
        left.name: torch.cat((left.tensor, right.tensor))
        for left, right in zip(shards[0][1].shards, shards[1][1].shards, strict=True)
    }
    shards[0][1].bind(shards[0][0], views)
    x, ids, weights = inputs(513)
    assert_equivalent(
        run(plans[0], shards[0][0], x, ids, weights),
        run(plans[0], banks[0], x, ids, weights),
    )


@pytest.mark.parametrize("strided", [False, True])
def test_int64_ids_and_fp32_weights(small_case, strided):
    plans, banks = small_case
    x, ids, weights = inputs(17)
    supplied = strided_int64_ids(ids, banks[0].num_experts) if strided else ids.long()
    snapshot = supplied.clone()
    actual = run(plans[0], banks[0], x, supplied, weights.float() + 1e-4)
    assert_equivalent(
        actual, cubin(banks[1], x, ids, (weights.float() + 1e-4).bfloat16())
    )
    torch.testing.assert_close(supplied, snapshot, rtol=0, atol=0)


def test_deferred_finalize_is_rejected(small_case):
    plans, banks = small_case
    x, ids, weights = inputs(17)
    with pytest.raises(ValueError, match="do_finalize=True"):
        moe_apply(
            plans[0],
            x,
            banks[0],
            None,
            topk_ids=ids,
            topk_weights=weights,
            do_finalize=False,
            routing_staged=False,
        )


@pytest.mark.parametrize(
    "route_tile_rows,live_rows",
    [(128, 1), (128, 33), (128, 127), (256, 1), (256, 129), (256, 255)],
)
def test_fc1_padding_preserves_output(route_tile_rows, live_rows):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        grouped_gemm,
        swizzle_scales,
    )

    a = torch.ones((2, 128), dtype=torch.float8_e4m3fn, device="cuda")
    a[1].fill_(-0.125)
    sf_a = torch.full((2, 4), 127, dtype=torch.uint8, device="cuda")
    weight = torch.full((1, 256, 64), 0x22, dtype=torch.uint8, device="cuda")
    sf_b = swizzle_scales(
        torch.full((1, 256, 4), 127, dtype=torch.uint8, device="cuda")
    )
    expert_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    count = torch.ones_like(expert_ids)
    gather = (torch.arange(route_tile_rows, device="cuda") % 2).int()
    expected = torch.empty(
        (route_tile_rows, 128), dtype=torch.float8_e4m3fn, device="cuda"
    )
    expected_scales = torch.empty(
        (route_tile_rows, 4), dtype=torch.uint8, device="cuda"
    )

    def launch(output, scales):
        grouped_gemm(
            a,
            sf_a,
            weight,
            sf_b,
            expert_ids,
            count,
            output,
            enable_pdl=False,
            situ=(4.0, 25.0),
            output_scales=scales,
            gather_indices=gather,
            route_input_rows=None,
            swap_ab=False,
            route_tile_rows=route_tile_rows,
        )

    launch(expected, expected_scales)
    gather[live_rows:] = -1
    output = torch.full_like(expected, float("nan"))
    scales = torch.full_like(expected_scales, 255)
    launch(output, scales)
    torch.testing.assert_close(
        output[:live_rows].view(torch.uint8),
        expected[:live_rows].view(torch.uint8),
        atol=0,
        rtol=0,
    )
    assert torch.isnan(output[live_rows:].float()).all()
    live_scales = (
        swizzle_scales(
            (torch.arange(route_tile_rows, device="cuda") < live_rows)
            .to(torch.uint8)[None, :, None]
            .expand(1, route_tile_rows, 4)
            .contiguous()
        )
        .view(route_tile_rows, 4)
        .bool()
    )
    torch.testing.assert_close(
        scales[live_scales], expected_scales[live_scales], atol=0, rtol=0
    )
    assert (scales[~live_scales] == 255).all()


@pytest.mark.parametrize("route_tile_rows", [192, 256])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_swapped_fc1_route_tails(route_tile_rows, enable_pdl):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        grouped_gemm,
        swizzle_scales,
    )

    rows, hidden, intermediate = 256, 128, 128
    generator = torch.Generator(device="cuda").manual_seed(51)
    a = (torch.randn(rows, hidden, device="cuda", generator=generator) * 0.2).to(
        torch.float8_e4m3fn
    )
    linear_scales = torch.full(
        (rows, hidden // 32), 127, dtype=torch.uint8, device="cuda"
    )
    packed_scales = swizzle_scales(linear_scales[None]).view_as(linear_scales)
    weight = torch.randint(
        0,
        256,
        (1, 2 * intermediate, hidden // 2),
        generator=generator,
        dtype=torch.uint8,
        device="cuda",
    )
    weight_scales = swizzle_scales(
        torch.full(
            (1, 2 * intermediate, hidden // 32), 124, dtype=torch.uint8, device="cuda"
        )
    )
    expert_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    tile_count = torch.ones_like(expert_ids)
    input_rows = torch.zeros_like(expert_ids)
    gather = torch.arange(rows, dtype=torch.int32, device="cuda")
    outputs = [
        torch.empty((rows, intermediate), dtype=a.dtype, device="cuda")
        for _ in range(2)
    ]
    scales = [
        torch.empty((rows, intermediate // 32), dtype=torch.uint8, device="cuda")
        for _ in range(2)
    ]

    def launch(index, swap_ab):
        grouped_gemm(
            a,
            packed_scales if swap_ab else linear_scales,
            weight,
            weight_scales,
            expert_ids,
            tile_count,
            outputs[index],
            enable_pdl=enable_pdl,
            situ=(4.0, 25.0),
            output_scales=scales[index],
            gather_indices=gather,
            route_input_rows=input_rows if swap_ab else None,
            swap_ab=swap_ab,
            route_tile_rows=route_tile_rows if swap_ab else 256,
        )

    launch(0, False)
    launch(1, True)
    # Cross every 16-row boundary without compiling another specialization.
    counts = [1, 31, 32, 33] + [
        n
        for boundary in range(64, route_tile_rows + 1, 16)
        for n in (boundary - 1, boundary, boundary + 1)
        if n <= route_tile_rows
    ]
    with assert_no_cute_compile():
        for count in counts:
            gather.fill_(-1)
            gather[:count].copy_(torch.arange(count, dtype=torch.int32, device="cuda"))
            for index, swap_ab in enumerate((False, True)):
                outputs[index].fill_(float("nan"))
                scales[index].fill_(255)
                launch(index, swap_ab)
            torch.testing.assert_close(
                outputs[0][:count].view(torch.uint8),
                outputs[1][:count].view(torch.uint8),
                rtol=0,
                atol=0,
            )
            live_scales = (
                swizzle_scales(
                    (torch.arange(rows, device="cuda") < count)
                    .to(torch.uint8)[None, :, None]
                    .expand(1, rows, intermediate // 32)
                    .contiguous()
                )
                .view_as(scales[0])
                .bool()
            )
            torch.testing.assert_close(
                scales[0][live_scales], scales[1][live_scales], rtol=0, atol=0
            )
            assert torch.isnan(outputs[1][count:].float()).all()
            assert (scales[1][~live_scales] == 255).all()


# Every (live_rows, tile rows) pair runs once, and k alternates so each live-row
# count and each tile height is checked with both k values.
@pytest.mark.parametrize(
    "live_rows,k,route_tile_rows",
    [
        (live_rows, 256 if (row + column) % 2 == 0 else 1024, route_tile_rows)
        for row, live_rows in enumerate([65, 129, 193])
        for column, route_tile_rows in enumerate([64, 192, 256])
    ]
    + [
        (live_rows, 1024, 256)
        for live_rows in (31, 32, 33, 63, 64, 65, 191, 192, 193, 223, 224, 225)
    ],
)
def test_fc2_reblocked_scale_rows(live_rows, k, route_tile_rows):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        grouped_gemm,
        swizzle_scales,
    )

    # The second 64/192-row tile begins halfway through a 128-row scale atom.
    # Distinct row/group scales expose accidental reuse of either half.
    output_rows = (live_rows + route_tile_rows - 1) // route_tile_rows * route_tile_rows
    input_rows = (live_rows + 127) // 128 * 128
    values = (
        (torch.arange(input_rows * k, device="cuda") % 7 - 3)
        .reshape(input_rows, k)
        .float()
    )
    a = values.to(torch.float8_e4m3fn)
    sf_a = (
        (torch.arange(input_rows * (k // 32), device="cuda") % 3 + 126)
        .reshape(1, input_rows, k // 32)
        .to(torch.uint8)
    )
    weight = torch.full((1, 128, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    sf_b = torch.full((1, 128, k // 32), 127, dtype=torch.uint8, device="cuda")
    tile_count = torch.tensor(
        [output_rows // route_tile_rows], dtype=torch.int32, device="cuda"
    )
    expert_ids = torch.zeros(
        output_rows // route_tile_rows, dtype=torch.int32, device="cuda"
    )
    input_offsets = (
        torch.arange(output_rows // route_tile_rows, device="cuda", dtype=torch.int32)
        * route_tile_rows
    )
    out = torch.full(
        (output_rows, 128), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    gather = torch.where(
        torch.arange(input_rows, device="cuda") < live_rows, 0, -1
    ).int()
    grouped_gemm(
        a,
        swizzle_scales(sf_a).view(input_rows, k // 32),
        weight,
        swizzle_scales(sf_b),
        expert_ids,
        tile_count,
        out,
        enable_pdl=False,
        situ=None,
        output_scales=None,
        gather_indices=gather,
        route_input_rows=input_offsets,
        swap_ab=True,
        route_tile_rows=route_tile_rows,
    )
    scaled = (
        values.reshape(input_rows, k // 32, 32)
        * torch.exp2(sf_a[0].float() - 127)[:, :, None]
    )
    expected = scaled.sum((1, 2))[:live_rows, None].expand(-1, 128).bfloat16()
    torch.testing.assert_close(out[:live_rows], expected, atol=0, rtol=0)

    # Masking skips complete store subtiles; a partial subtile may write
    # unused padding. The overlapping 256-row geometry stores 64 rows at once.
    store_rows = 64 if route_tile_rows == 256 else 32
    skipped_start = (live_rows + store_rows - 1) // store_rows * store_rows
    if k >= 1024:
        assert torch.isnan(out[skipped_start:]).all()


@pytest.mark.parametrize(
    "routes_per_expert", [32, 96, 160, 352, 384, 448, 544, 608, 640, 672]
)
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_fc2_persistent_padding_graph(routes_per_expert, enable_pdl):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import apply_mxfp4_situ

    # More experts than SMs forces persistent buffer reuse; rotating routes
    # changes expert tails across all four tile capacities.
    experts = 2 * torch.cuda.get_device_properties(0).multi_processor_count
    _, banks = make_case(hidden=128, intermediate=1024, experts=experts)
    x, ids, weights = inputs(
        experts * routes_per_expert // 2, hidden=128, experts=experts
    )

    def launch():
        return apply_mxfp4_situ(
            x, banks[0], weights, ids, output=None, enable_pdl=enable_pdl
        )

    assert_equivalent(launch(), cubin(banks[1], x, ids, weights))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = launch()
    with assert_no_cute_compile(), assert_no_triton_compile():
        for _ in range(3):
            x.normal_()
            ids.add_(1).remainder_(experts)
            graph.replay()
            assert_equivalent(actual, cubin(banks[1], x, ids, weights))


@pytest.mark.parametrize("k,route_tile_rows", [(128, 64), (1024, 192), (1024, 256)])
def test_fc2_large_input_offset(k, route_tile_rows):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import grouped_gemm

    atom_start = (2**31 // k // 128 + 1) * 128
    input_start = atom_start + (64 if route_tile_rows == 64 else 0)
    input_rows = atom_start + 128
    if torch.cuda.mem_get_info()[0] < input_rows * k + 2**30:
        pytest.skip("requires 3 GiB free for a sparse far-end FC2 probe")
    a = torch.empty((input_rows, k), dtype=torch.float8_e4m3fn, device="cuda")
    a[input_start:].fill_(1)
    # Every scale in this far-end 128-row atom is one, independent of swizzle.
    sf_a = torch.empty((input_rows, k // 32), dtype=torch.uint8, device="cuda")
    sf_a[atom_start:].fill_(127)
    weight = torch.full((1, 128, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    sf_b = torch.full((1, 128, k // 32), 127, dtype=torch.uint8, device="cuda")
    expert_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    tile_count = torch.ones_like(expert_ids)
    offsets = torch.tensor([input_start], dtype=torch.int32, device="cuda")
    gather = torch.full(
        (max(input_rows, input_start + route_tile_rows),),
        -1,
        dtype=torch.int32,
        device="cuda",
    )
    gather[input_start:input_rows].zero_()
    output = torch.empty((route_tile_rows, 128), dtype=torch.bfloat16, device="cuda")
    grouped_gemm(
        a,
        sf_a,
        weight,
        sf_b,
        expert_ids,
        tile_count,
        output,
        enable_pdl=False,
        situ=None,
        output_scales=None,
        gather_indices=gather,
        route_input_rows=offsets,
        swap_ab=True,
        route_tile_rows=route_tile_rows,
    )
    torch.testing.assert_close(
        output[:128], torch.full_like(output[:128], k), atol=0, rtol=0
    )


def test_dynamic_fc2_large_region_offset():
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import grouped_gemm

    width, tile_rows = 128, 256
    region_start = (2**31 // width // 384 + 1) * 384
    second_tile = region_start + tile_rows
    rows = second_tile + tile_rows
    if torch.cuda.mem_get_info()[0] < rows * width * 3 + 2**30:
        pytest.skip("requires 8 GiB free for sparse dynamic FC2 tensors")

    a = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device="cuda")
    a[region_start:second_tile].fill_(1)
    a[second_tile:].fill_(2)
    a_scales = torch.empty((rows, width // 32), dtype=torch.uint8, device="cuda")
    a_scales[region_start:].fill_(127)
    weights = torch.full((1, width, width // 2), 0x22, dtype=torch.uint8, device="cuda")
    scales = torch.full((1, width, width // 32), 127, dtype=torch.uint8, device="cuda")
    output = torch.empty((rows, width), dtype=torch.bfloat16, device="cuda")
    output[:1].fill_(13)
    gather = torch.empty(rows, dtype=torch.int32, device="cuda")
    gather[region_start:].zero_()
    wide_experts = torch.full((2,), tile_rows, dtype=torch.int32, device="cuda")
    unused = torch.empty(1, dtype=torch.int32, device="cuda")
    counts = torch.zeros(32, dtype=torch.int32, device="cuda")
    counts[4] = wide_experts.numel()
    counts[12] = region_start

    grouped_gemm(
        a,
        a_scales,
        weights,
        scales,
        (unused, wide_experts, unused, unused),
        counts,
        output,
        enable_pdl=False,
        situ=None,
        output_scales=None,
        gather_indices=gather,
        route_input_rows=None,
        swap_ab=True,
        route_tile_rows=192,
        output_row_offset=counts[8:],
    )
    first, second = output[region_start:second_tile], output[second_tile:]
    torch.testing.assert_close(first, torch.full_like(first, width), atol=0, rtol=0)
    torch.testing.assert_close(
        second, torch.full_like(second, 2 * width), atol=0, rtol=0
    )
    assert torch.all(output[:1] == 13)


@pytest.mark.parametrize("fused_situ", [False, True])
def test_grouped_gemm_large_output_offset(fused_situ):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import grouped_gemm

    rows, hidden, width = 256, 128, 128
    output_start = (2**31 // width // 128 + 1) * 128
    output_rows = output_start + rows
    dtype = torch.float8_e4m3fn if fused_situ else torch.bfloat16
    if torch.cuda.mem_get_info()[0] < output_rows * width * dtype.itemsize + 2**30:
        pytest.skip("insufficient memory for a sparse far-end output probe")
    a = torch.ones((rows, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    sf_a = torch.full((rows, hidden // 32), 127, dtype=torch.uint8, device="cuda")
    n = 2 * width if fused_situ else width
    weight = torch.full((1, n, hidden // 2), 0x22, dtype=torch.uint8, device="cuda")
    sf_b = torch.full((1, n, hidden // 32), 127, dtype=torch.uint8, device="cuda")
    expert_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    tile_count = torch.ones_like(expert_ids)
    input_rows = torch.zeros_like(expert_ids)
    gather = torch.zeros(rows, dtype=torch.int32, device="cuda")
    expected = torch.empty((rows, width), dtype=dtype, device="cuda")
    expected_sf = torch.empty_like(sf_a) if fused_situ else None
    output = torch.empty((output_rows, width), dtype=dtype, device="cuda")
    output_sf = (
        torch.empty((output_rows, width // 32), dtype=torch.uint8, device="cuda")
        if fused_situ
        else None
    )
    output[:1].view(torch.uint8).fill_(0x55)
    output[output_start:].view(torch.uint8).fill_(0x55)

    def launch(result, scales, row_offset):
        grouped_gemm(
            a,
            sf_a,
            weight,
            sf_b,
            expert_ids,
            tile_count,
            result,
            enable_pdl=False,
            situ=(4.0, 25.0) if fused_situ else None,
            output_scales=scales,
            gather_indices=gather,
            route_input_rows=input_rows,
            swap_ab=True,
            route_tile_rows=rows,
            output_row_offset=row_offset,
        )

    launch(expected, expected_sf, None)
    launch(
        output,
        output_sf,
        torch.tensor([output_start], dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(
        output[output_start:].view(torch.uint8),
        expected.view(torch.uint8),
        atol=0,
        rtol=0,
    )
    assert torch.all(output[:1].view(torch.uint8) == 0x55)
    if fused_situ:
        torch.testing.assert_close(
            output_sf[output_start:], expected_sf, atol=0, rtol=0
        )


@pytest.mark.parametrize("source_at_end", [False, True])
@pytest.mark.parametrize("skip_padding", [False, True])
def test_fc1_expansion_large_element_offset(source_at_end, skip_padding):
    from tokenspeed_kernel.ops.moe._cute_dsl.mxfp4_moe import (
        _expand_fc1_tile,
        swizzle_scales,
    )

    hidden = 128
    far_rows = (2**31 // hidden // 128 + 1) * 128
    if torch.cuda.mem_get_info()[0] < 3 * 2**30:
        pytest.skip("requires 3 GiB free for a sparse FC1 expansion probe")
    source_rows, output_rows = (far_rows, 128) if source_at_end else (1, far_rows)
    a = torch.empty((source_rows, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.empty((source_rows, 4), dtype=torch.uint8, device="cuda")
    source_row = source_rows - 1
    a[source_row].fill_(1)
    sf[source_row].fill_(127)
    output = torch.empty((output_rows, hidden), dtype=a.dtype, device="cuda")
    output_sf = torch.empty((output_rows, 4), dtype=torch.uint8, device="cuda")
    gather = torch.empty(output_rows, dtype=torch.int32, device="cuda")
    row_start = 0 if source_at_end else far_rows - 32
    gather[row_start : row_start + 32] = source_row
    gather[row_start + 31] = -1
    output[row_start + 31].fill_(2)
    count = torch.tensor([row_start + 32], dtype=torch.int32, device="cuda")
    _expand_fc1_tile[(1,)](
        a,
        sf,
        gather,
        count,
        output,
        output_sf,
        row_start,
        0,
        hidden,
        32,
        128,
        skip_padding,
    )
    torch.testing.assert_close(
        output[row_start : row_start + 31].view(torch.uint8),
        torch.ones((31, hidden), dtype=a.dtype, device="cuda").view(torch.uint8),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        output[row_start + 31].float(),
        torch.full((hidden,), 2.0 if skip_padding else 0.0, device="cuda"),
        atol=0,
        rtol=0,
    )
    atom_start = row_start // 128 * 128
    mask = (
        swizzle_scales(
            (
                (torch.arange(128, device="cuda") >= row_start % 128)
                & (torch.arange(128, device="cuda") < row_start % 128 + 31)
            )
            .to(torch.uint8)[None, :, None]
            .expand(1, 128, 4)
            .contiguous()
        )
        .view(128, 4)
        .bool()
    )
    assert (output_sf[atom_start : atom_start + 128][mask] == 127).all()
