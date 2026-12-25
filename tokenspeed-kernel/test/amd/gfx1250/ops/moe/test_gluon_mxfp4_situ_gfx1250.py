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

from __future__ import annotations

from functools import partial

import pytest
import torch
from tokenspeed_kernel.numerics.torch.moe import mxfp4_situ_moe_experts
from utils import is_cdna5, make_mxfp4_moe_weights, make_round_robin_topk

if not is_cdna5():
    pytest.skip(
        "AMD CDNA5 is required for gfx1250 Gluon MXFP4 SiTU tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.moe import moe_apply as kernel_moe_apply
from tokenspeed_kernel.ops.moe import moe_plan as kernel_moe_plan
from tokenspeed_kernel.ops.moe import moe_process_weights as kernel_moe_process_weights
from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import fused  # noqa: E402

# noqa: E402

_KERNEL_NAME = "gluon_mxfp4_a8w4_situ_gfx1250_precomputed_moe_apply"


def _make_mxfp4_module(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    generator: torch.Generator,
) -> tuple[torch.nn.Module, dict[str, torch.Tensor]]:
    raw = make_mxfp4_moe_weights(
        num_experts,
        hidden_size,
        intermediate_size,
        generator,
    )
    module = torch.nn.Module()
    module.w13_weight = torch.nn.Parameter(
        raw["w13_weight"].clone(), requires_grad=False
    )
    module.w13_weight_scale = torch.nn.Parameter(
        raw["w13_scale"].clone(), requires_grad=False
    )
    module.w2_weight = torch.nn.Parameter(raw["w2_weight"].clone(), requires_grad=False)
    module.w2_weight_scale = torch.nn.Parameter(
        raw["w2_scale"].clone(), requires_grad=False
    )
    module.top_k = top_k
    module.num_experts = num_experts
    module.ep_size = 1
    module.activation_situ_beta = 4.0
    module.activation_situ_linear_beta = 25.0
    return module, raw


def _make_case(
    num_tokens: int,
) -> tuple[
    torch.nn.Module,
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    generator = torch.Generator(device="cuda").manual_seed(20260829 + num_tokens)
    num_experts, hidden_size, intermediate_size, top_k = 16, 3584, 384, 16
    module, raw = _make_mxfp4_module(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        generator=generator,
    )
    hidden_states = 0.1 * torch.randn(
        num_tokens,
        hidden_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    topk_weights, topk_ids = make_round_robin_topk(
        num_tokens,
        num_experts,
        top_k,
    )
    router_logits = torch.zeros(
        (num_tokens, num_experts),
        dtype=torch.float32,
        device="cuda",
    )
    return module, raw, hidden_states, topk_weights, topk_ids, router_logits


def _make_plan() -> dict:
    plan = kernel_moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=384,
        internal_activation_dtype="input",
        solution="gluon",
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    assert plan["apply_kernel_name"] == _KERNEL_NAME
    return plan


# With 16 experts and top-k 16, up to 16 tokens decode on 16-row blocks; 32
# and 65 tokens run prefill. 65 is the smallest size above the prefill BLOCK_M
# of 64, so off_m is nonzero for the tail block.
@pytest.mark.parametrize("num_tokens", [1, 32, 65])
def test_kimi_k3_tp_situ_matches_a8w4_reference_gfx1250(
    num_tokens: int,
) -> None:
    module, raw, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)

    actual = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    )
    expected = mxfp4_situ_moe_experts(
        hidden_states,
        raw["w13_weight"],
        raw["w13_scale"],
        raw["w2_weight"],
        raw["w2_scale"],
        topk_ids,
        topk_weights,
        activation_dtype=torch.float8_e4m3fn,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    torch.cuda.synchronize()
    assert torch.count_nonzero(expected).item() > 0
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=5e-2)


# A real 64-bit index type needs a multi-gigabyte weight slab, so force the
# predicate instead
@pytest.mark.parametrize("num_tokens", [1, 32])
def test_kimi_k3_tp_situ_compiles_and_matches_with_upcast_indices_gfx1250(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)

    def apply() -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).clone()

    narrow = apply()
    monkeypatch.setattr(fused, "should_upcast_indices", lambda *args: True)
    wide = apply()

    torch.cuda.synchronize()
    assert torch.count_nonzero(narrow).item() > 0
    torch.testing.assert_close(wide, narrow, atol=0.0, rtol=0.0)


def _situ_apply_recording_kernels(
    monkeypatch: pytest.MonkeyPatch,
    plan: dict,
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    partial_tdm: bool,
) -> tuple[torch.Tensor, list]:
    kernels: list = []
    original_matmul = fused.matmul

    def recording_matmul(*args, **kwargs):
        kwargs["partial_tdm"] = partial_tdm
        out, kernel = original_matmul(*args, **kwargs)
        kernels.append(kernel)
        return out, kernel

    monkeypatch.setattr(fused, "matmul", recording_matmul)
    try:
        result = kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).clone()
    finally:
        monkeypatch.undo()
    assert len(kernels) == 2, "SiTU runs one matmul per projection"
    return result, kernels


def _count_tensor_loads(kernels: list) -> int:
    return sum(kernel.asm["amdgcn"].count("tensor_load") for kernel in kernels)


def _nmajor_gate_up(planes: torch.Tensor) -> torch.Tensor:
    """The N-major rows of K-plane gate/up weights (kplane_mxfp4_weight_gfx1250);
    the K-plane view's own indexing does not address them."""
    experts, k_packed, n = planes.shape
    width = planes.kplane_bytes
    storage = torch.as_strided(
        planes,
        (experts, k_packed // width, n, width),
        (k_packed * n, n * width, width, 1),
    )
    rows = storage.permute(0, 2, 1, 3).reshape(experts, n, k_packed).transpose(1, 2)
    rows.act_scale = planes.act_scale
    return rows


@pytest.mark.parametrize("num_tokens", [1, 32, 65])
def test_kimi_k3_tp_situ_partial_tdm_matches_whole_warp_loads_gfx1250(
    num_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    # Partial TDM is an A8W4 option. On N-major gate/up weights both runs take
    # the A8W4 kernels; on K-plane ones a decode gate/up without it runs on the
    # warp-pipelined kernel.
    module.w13_weight_triton_tensor = _nmajor_gate_up(module.w13_weight_triton_tensor)

    control, control_kernels = _situ_apply_recording_kernels(
        monkeypatch,
        plan,
        module,
        hidden_states,
        router_logits,
        topk_weights,
        topk_ids,
        partial_tdm=False,
    )
    fused_out, fused_kernels = _situ_apply_recording_kernels(
        monkeypatch,
        plan,
        module,
        hidden_states,
        router_logits,
        topk_weights,
        topk_ids,
        partial_tdm=True,
    )

    torch.cuda.synchronize()
    assert torch.count_nonzero(control).item() > 0
    # The hint changes who issues the load, not what lands in shared memory.
    assert torch.equal(fused_out, control)
    # Without this, a partial_tdm that silently degraded to whole-warp loads
    # would still pass the equality check above.
    assert _count_tensor_loads(fused_kernels) < _count_tensor_loads(control_kernels)


def test_kimi_k3_tp_situ_is_cuda_graph_capturable_gfx1250() -> None:
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(1)
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)

    expected = kernel_moe_apply(
        plan,
        hidden_states,
        module,
        router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        routing_staged=False,
    ).clone()
    output = torch.empty_like(expected)

    def apply() -> torch.Tensor:
        result = kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            out=output,
            routing_staged=False,
        )
        assert result.data_ptr() == output.data_ptr()
        return result

    for _ in range(3):
        apply()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply()
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("block_m", [32, 64])
def test_prefill_down_scatter_matches_permuted_rows_gfx1250(block_m: int) -> None:
    """Exercise empty experts and partially filled first and last row tiles."""
    module, _, _, _, _, _ = _make_case(37)
    kernel_moe_process_weights(_make_plan(), module)
    generator = torch.Generator(device="cuda").manual_seed(42)
    sizes = [37, 0, 1, 65] + [0] * (module.num_experts - 4)
    rows = sum(sizes)
    metadata = fused.make_ragged_tensor_metadata(
        torch.tensor(sizes, device="cuda", dtype=torch.int32), rows
    )
    x = torch.randn(rows, 384, generator=generator, device="cuda").to(
        torch.float8_e4m3fn
    )
    dst = torch.randperm(rows, generator=generator, device="cuda", dtype=torch.int32)

    def down(scatter: torch.Tensor | None) -> torch.Tensor:
        return fused._launch_prefill_matmul(
            x,
            module.w2_weight_triton_tensor,
            module.w2_precision_config.b_mx_scale,
            metadata,
            scatter_indx=scatter,
            x_global_scale=None,
            out_dtype=torch.bfloat16,
            block_m=block_m,
            group_m=1,
            **fused._PREFILL_DOWN_TILES,
        )

    expected = down(None)
    actual = down(dst)
    assert torch.count_nonzero(expected).item() > 0
    torch.testing.assert_close(actual[dst], expected, atol=0, rtol=0)


def test_kimi_k3_tp_situ_stores_down_weight_in_k_planes_gfx1250() -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4.weight_preprocess import (
        preprocess_gluon_mxfp4_gfx1250_moe_weights,
    )

    module, raw, hidden_states, topk_weights, topk_ids, router_logits = _make_case(1)
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    planes = module.w2_weight_triton_tensor
    assert (planes.kplane_rows, planes.kplane_bytes) == (3584, 64)

    rows_module, _ = _make_mxfp4_module(
        num_experts=16,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=torch.Generator(device="cuda").manual_seed(0),
    )
    rows_module.w2_weight.data.copy_(raw["w2_weight"])
    rows_module.w2_weight_scale.data.copy_(raw["w2_scale"])
    preprocess_gluon_mxfp4_gfx1250_moe_weights({}, rows_module)
    rows = rows_module.w2_weight_triton_tensor.transpose(1, 2)
    # Plane k of expert e holds bytes [64k, 64k + 64) of every N row.
    storage = torch.as_strided(
        planes, (16, 3, 3584, 64), (3 * 3584 * 64, 3584 * 64, 64, 1)
    )
    torch.testing.assert_close(
        storage, rows.reshape(16, 3584, 3, 64).permute(0, 2, 1, 3), atol=0, rtol=0
    )

    module.w2_weight_triton_tensor = planes.clone()
    with pytest.raises(ValueError, match="K-plane"):
        kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        )


def test_kimi_k3_tp_situ_paired_down_tiles_match_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_tokens = 4
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)

    def apply() -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).clone()

    single = apply()
    monkeypatch.setattr(fused, "_DECODE_PAIR_N_TILES_PROGRAMS_PER_CU", 0)
    assert (
        fused._decode_down_n_tiles(num_tokens * 16, 16, 3584, 128, single.device) == 2
    )
    paired = apply()
    torch.cuda.synchronize()
    assert torch.count_nonzero(single).item() > 0
    torch.testing.assert_close(paired, single, atol=0, rtol=0)


# The K3 TP8 gate/up weights are stored in K planes; every path over them (the
# routed decode gate/up, the route-free one with 512- and 256-wide K tiles and
# two or three slots, prefill) writes the bits of the same weights in N-major
# rows.
@pytest.mark.parametrize(
    "num_tokens, route_free",
    [
        (4, False),
        (12, True),
        (300, False),
    ],
)
def test_kimi_k3_tp_situ_kplane_gate_up_matches_nmajor_gfx1250(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int, route_free: bool
) -> None:
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    planes = module.w13_weight_triton_tensor
    assert (planes.kplane_rows, planes.kplane_bytes) == (768, 64)
    if route_free:
        monkeypatch.setitem(
            fused._ROUTE_FREE_DECODE,
            (16, 3584, 384, 16, True, True),
            (
                (1, 4, 512, 3, 1, False),
                (5, 15, 256, 3, 4, True),
                (16, 16, 256, 2, 4, True),
            ),
        )

    def apply() -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            routing_staged=False,
        ).clone()

    kplane = apply()
    module.w13_weight_triton_tensor = _nmajor_gate_up(planes)
    nmajor = apply()
    torch.cuda.synchronize()
    assert torch.count_nonzero(nmajor).item() > 0
    torch.testing.assert_close(kplane, nmajor, atol=0, rtol=0)


def _record_matmul_launches(patch: pytest.MonkeyPatch) -> list:
    launches: list = []
    kernel = fused._matmul

    class RecordingKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled = kernel[grid](*args, **kwargs)
                launches.append((grid, args, kwargs, compiled))
                return compiled

            return launch

    patch.setattr(fused, "_matmul", RecordingKernel())
    return launches


def _launch_signature(launches: list) -> list:
    """The launches with each buffer named by its dtype and first use, so runs
    passing the same buffers in the same places compare equal."""
    buffers: dict[int, int] = {}

    def name(arg):
        if not hasattr(arg, "data_ptr"):
            return arg
        return str(arg.dtype), buffers.setdefault(arg.data_ptr(), len(buffers))

    return [
        (
            grid,
            [name(arg) for arg in args],
            {key: name(arg) for key, arg in kwargs.items()},
            compiled,
        )
        for grid, args, kwargs, compiled in launches
    ]


# The shapes in _PREFILL_FP8_SHAPE_TILES launch their prefill GEMMs from the
# weights' cached part of the launch instead of through matmul: the same
# compiled kernels with the same arguments.
@pytest.mark.parametrize("num_tokens", [65])
def test_kimi_k3_tp_situ_cached_prefill_launch_matches_matmul_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
) -> None:
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    original_matmul = fused.matmul

    def apply(shape_tiles: dict) -> tuple[torch.Tensor, int, list]:
        matmuls: list = []

        def counting_matmul(*args, **kwargs):
            matmuls.append(kwargs["block_m"])
            return original_matmul(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(fused, "_PREFILL_FP8_SHAPE_TILES", shape_tiles)
            patch.setattr(fused, "matmul", counting_matmul)
            launches = _record_matmul_launches(patch)
            out = kernel_moe_apply(
                plan,
                hidden_states,
                module,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                routing_staged=False,
            ).clone()
        return out, len(matmuls), _launch_signature(launches)

    generic, generic_matmuls, generic_launches = apply({})
    cached, cached_matmuls, cached_launches = apply(
        {(16, 3584, 384, 16, True): ({}, {}, 0, 0)}
    )
    torch.cuda.synchronize()
    assert (generic_matmuls, cached_matmuls) == (2, 0)
    assert len(cached_launches) == 2
    assert cached_launches == generic_launches
    assert torch.count_nonzero(generic).item() > 0
    torch.testing.assert_close(cached, generic, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_kimi_k3_tp_situ_prefill_expert_tails_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
) -> None:
    # Route a group of 16 experts to each side of both tile boundaries.
    # A second set of tails starts at a nonzero offset within the expert.
    counts = [1, 31, 32, 33, 63, 64, 65, 95, 96, 97]
    counts.append(tokens - sum(counts))
    generator = torch.Generator(device="cuda").manual_seed(153)
    module, raw = _make_mxfp4_module(
        num_experts=896,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=generator,
    )
    del raw
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    x = torch.randn(
        tokens, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    groups = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    ids = (groups[:, None] * 16 + torch.arange(16)).to(device="cuda", dtype=torch.int32)
    logits = torch.zeros(tokens, 896, device="cuda")
    weights = torch.rand(tokens, 16, device="cuda", generator=generator)

    def apply() -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            x,
            module,
            logits,
            topk_weights=weights,
            topk_ids=ids,
            routing_staged=False,
        ).clone()

    # The generic path uses full 64-row tiles for both projections.
    with monkeypatch.context() as patch:
        patch.setattr(fused, "_PREFILL_FP8_SHAPE_TILES", {})
        expected = apply()
    with monkeypatch.context() as patch:
        launches = _record_matmul_launches(patch)
        actual = apply()
    assert len(launches) == 2
    assert not launches[0][2].get("DRAIN_THREE_TILES", False)
    assert launches[1][2]["DRAIN_THREE_TILES"] == (tokens == 4096)
    assert torch.isfinite(expected).all() and torch.count_nonzero(expected) > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# Where the staged route runs from _PREFILL_GATHER_SHIFT_MIN_ROWS routed rows,
# the cached prefill gate/up gathers its X rows through the route rows >>
# log2(top_k), and the route skips the gather rows; one row short, it writes
# them.
def test_kimi_k3_tp_situ_cached_prefill_gathers_through_route_rows_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2048 tokens of top-16 take the staged route.
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(2048)
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    staged_route = fused._precomputed_topk_route_large_m_gfx1250
    rows = topk_ids.numel()

    def apply(shape_tiles: dict, min_rows: int) -> tuple[torch.Tensor, list, list]:
        routes: list = []

        def recording_route(*args, **kwargs):
            route = staged_route(*args, **kwargs)
            routes.append(route)
            return route

        with monkeypatch.context() as patch:
            patch.setattr(fused, "_PREFILL_FP8_SHAPE_TILES", shape_tiles)
            patch.setattr(fused, "_PREFILL_GATHER_SHIFT_MIN_ROWS", min_rows)
            patch.setattr(
                fused, "_precomputed_topk_route_large_m_gfx1250", recording_route
            )
            launches = _record_matmul_launches(patch)
            out = kernel_moe_apply(
                plan,
                hidden_states,
                module,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                routing_staged=False,
            ).clone()
        return out, routes, launches

    key = {(16, 3584, 384, 16, True): ({}, {}, 0, 0)}
    generic, generic_routes, _ = apply({}, rows)
    cached, cached_routes, cached_launches = apply(key, rows)
    short, short_routes, short_launches = apply(key, rows + 1)
    torch.cuda.synchronize()
    assert len(generic_routes) == len(cached_routes) == len(short_routes) == 1
    assert generic_routes[0][1] is not None and cached_routes[0][1] is None
    gate_up_args, gate_up_kwargs = cached_launches[0][1:3]
    assert any(arg is cached_routes[0][2] for arg in gate_up_args)
    assert gate_up_kwargs["GATHER_SHIFT"] == 4
    assert short_routes[0][1] is not None
    assert "GATHER_SHIFT" not in short_launches[0][2]
    assert torch.count_nonzero(generic).item() > 0
    torch.testing.assert_close(cached, generic, atol=0, rtol=0)
    torch.testing.assert_close(short, generic, atol=0, rtol=0)


@pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
@pytest.mark.parametrize("num_tokens", [4, 64])
def test_gfx1250_small_route_fp8_quantize_matches_standalone(
    num_tokens: int, scaled: bool
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(7 + num_tokens)
    hidden_states = torch.randn(
        num_tokens, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    topk_weights, topk_ids = make_round_robin_topk(num_tokens, 896, 16)
    scale = (
        torch.full((1,), 0.37, dtype=torch.float32, device="cuda") if scaled else None
    )
    expected = fused._quantize_fp8_activation(hidden_states, scale)
    routed = torch.empty_like(expected)
    route = fused._precomputed_topk_route_small_m_gfx1250(
        topk_weights.float().contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        896,
        quantize_fp8_into=(hidden_states, routed, scale),
    )
    plain = fused._precomputed_topk_route_small_m_gfx1250(
        topk_weights.float().contiguous(), topk_ids.to(torch.int32).contiguous(), 896
    )
    torch.cuda.synchronize()
    assert torch.equal(routed.view(torch.uint8), expected.view(torch.uint8))
    for actual, reference in zip(route[1:], plain[1:]):
        assert torch.equal(actual, reference)


@pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
@pytest.mark.parametrize(
    "num_tokens", [64, 95, 96, 129, 192, 257, 288, 289, 1536, 2048, 3072]
)
def test_gfx1250_fp8_route_casts_in_the_routing_launch(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int, scaled: bool
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(11 + num_tokens)
    hidden_states = torch.randn(
        num_tokens, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    topk_ids = (
        torch.rand(num_tokens, 896, device="cuda", generator=generator)
        .topk(16, dim=1)
        .indices.to(torch.int32)
    )
    topk_weights = torch.rand(num_tokens, 16, device="cuda", generator=generator)
    scale = (
        torch.full((1,), 0.37, dtype=torch.float32, device="cuda") if scaled else None
    )
    expected = fused._quantize_fp8_activation(hidden_states, scale)
    plain = fused._precomputed_topk_route(topk_weights, topk_ids, 896)

    def fail(*args, **kwargs):
        raise AssertionError("the FP8 route launched the standalone cast")

    monkeypatch.setattr(fused, "_quantize_fp8_activation", fail)
    *route, routed = fused._precomputed_topk_route_fp8(
        topk_weights, topk_ids, 896, hidden_states, scale
    )
    torch.cuda.synchronize()
    assert torch.equal(routed.view(torch.uint8), expected.view(torch.uint8))
    for actual, reference in zip(route[1:], plain[1:]):
        assert torch.equal(actual, reference)


@pytest.mark.parametrize("center", [8, *range(18, 127, 6), *range(252, 289, 6)])
def test_kimi_k3_tp_situ_reuse_down_tiles_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
    center: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(5409)
    module, raw = _make_mxfp4_module(
        num_experts=896,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=generator,
    )
    del raw
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)

    # One N tile per program always loads its own activation rows.
    def single_tile(patch: pytest.MonkeyPatch) -> None:
        if center == 8:
            key = (896, 3584, 384, 16, True, True)
            single = tuple(
                (lo, hi, block_k, depth, 1, in_place)
                for lo, hi, block_k, depth, _, in_place in fused._ROUTE_FREE_DECODE[key]
            )
            patch.setitem(fused._ROUTE_FREE_DECODE, key, single)
        else:
            patch.setitem(
                fused._DECODE_DOWN_N_TILES, (896, 3584, 384, 16), ((1, 289, 1),)
            )

    for rows in (center - 1, center, center + 1):
        x = torch.randn(
            rows, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
        )
        logits = torch.randn(rows, 896, device="cuda", generator=generator)
        scores, indices = logits.topk(16, dim=1)
        ids = indices.int()
        # Every token shares one expert, including repeated slots.
        ids[:, 0] = 0
        ids[::2, 1] = 0
        weights = scores.softmax(dim=1)
        lane = torch.full((rows, 10752), 7, dtype=x.dtype, device=x.device)
        routed = lane[:, :3584]

        apply = partial(
            kernel_moe_apply,
            plan,
            x,
            module,
            logits,
            topk_ids=ids,
            topk_weights=weights,
            routing_staged=False,
            out=routed,
        )

        with monkeypatch.context() as patch:
            single_tile(patch)
            ref = apply().clone()
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0
        apply()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = apply()
        assert result.data_ptr() == routed.data_ptr()
        routed.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))
        assert torch.all(lane[:, 3584:] == 7)
        if rows == center:
            for _ in range(8):
                ids.random_(0, 896, generator=generator)
                x.normal_(generator=generator)
                with monkeypatch.context() as patch:
                    single_tile(patch)
                    ref = apply().clone()
                routed.fill_(7)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))
                assert torch.all(lane[:, 3584:] == 7)


@pytest.mark.parametrize("tokens", [1536, 2048, 3072])
def test_gfx1250_situ_prefill_live_rows_replay(tokens: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(617 + tokens)
    module, raw = _make_mxfp4_module(
        num_experts=896,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=generator,
    )
    del raw
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    assert plan["supports_live_prefix"]
    full = 0.1 * torch.randn(
        tokens, 3584, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    x = full.clone()
    logits = torch.rand(tokens, 896, device="cuda", generator=generator)
    scores, indices = logits.topk(16, dim=1)
    ids = indices.int()
    weights = scores.softmax(dim=1)
    sentinel = torch.iinfo(torch.int32).max
    count = torch.full((1,), sentinel, device="cuda", dtype=torch.int32)
    # The routed result shares a row with the shared expert's output.
    lane = torch.full((tokens, 10752), 7, device="cuda", dtype=torch.bfloat16)
    routed = lane[:, :3584]

    def apply(live_rows=None, out=None):
        return kernel_moe_apply(
            plan,
            x,
            module,
            logits,
            topk_weights=weights,
            topk_ids=ids,
            live_rows=live_rows,
            out=out,
            routing_staged=False,
        )

    dense = apply().clone()
    assert torch.isfinite(dense).all() and torch.count_nonzero(dense) > 0
    for _ in range(3):
        apply(count, routed)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = apply(count, routed)
    assert result.data_ptr() == routed.data_ptr()
    for rows in (
        tokens,
        tokens - 1,
        tokens // 2 + 1,
        1298,
        65,
        64,
        63,
        9,
        8,
        7,
        1,
        0,
        sentinel,
    ):
        live = min(tokens, rows)
        x.copy_(full)
        x[live:].zero_()
        expected = apply().clone()
        routed.fill_(7)
        count.fill_(rows)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(
            result[:live].view(torch.uint8), dense[:live].view(torch.uint8)
        )
        assert not torch.count_nonzero(result[live:].view(torch.uint8))
        assert torch.all(lane[:, 3584:] == 7)


@pytest.mark.parametrize("gather", [True, False])
def test_gfx1250_situ_live_rows_initialize_gather_tail(gather: bool) -> None:
    tokens = 1536
    ids = torch.arange(tokens * 16, dtype=torch.int32, device="cuda").view(tokens, 16)
    ids = ids % 896
    weights = torch.zeros_like(ids, dtype=torch.float32)
    count = torch.full((1,), tokens, device="cuda", dtype=torch.int32)

    def route():
        return fused._precomputed_topk_route_large_m_gfx1250(
            weights, ids, 896, gate_scale=False, gather=gather, live_rows=count
        )

    for _ in range(3):
        route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, indices, scatter, _ = route()

    # Only inspect metadata. A stale row must never reach a gather.
    source = indices if gather else scatter
    for rows in (tokens, 1298, 1, 0, tokens - 1):
        source.fill_(torch.iinfo(torch.int32).max)
        count.fill_(rows)
        graph.replay()
        gates = rows * 16
        expected = ids[:rows].flatten().argsort(stable=True).int()
        assert torch.equal(scatter[:gates], expected)
        if gather:
            assert torch.equal(indices[:gates], expected // 16)
        assert torch.count_nonzero(source[gates:]) == 0


def test_gfx1250_situ_live_reduction_span() -> None:
    # Exercise a large row stride without allocating the backing storage.
    def check(stride: int) -> None:
        view = torch.empty_strided(
            (2, 3584), (stride, 1), dtype=torch.bfloat16, device="meta"
        )
        fused._check_live_reduction_span(view)

    check(10752)
    check(2**30 - 3584)
    with pytest.raises(ValueError, match="32-bit buffer offsets"):
        check(2**30 - 3584 + 1)
    with pytest.raises(ValueError, match="32-bit buffer offsets"):
        check(2**31)


def test_weighted_expert_slots_decode() -> None:
    """The consumer can combine the slots or use the caller-owned output."""
    gen = torch.Generator(device="cuda").manual_seed(2587)
    module, raw = _make_mxfp4_module(
        num_experts=896,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=gen,
    )
    del raw
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    assert plan["weighted_decode_slots"]
    for rows in (8, 18, 24, 29, *range(30, 127, 6), 31, 127, 132, 8):
        x = torch.randn(rows, 3584, device="cuda", dtype=torch.bfloat16, generator=gen)
        logits = torch.randn(rows, 896, device="cuda", generator=gen)
        scores, ids = logits.topk(16, dim=1)
        weights = scores.softmax(dim=1)
        out = torch.empty_like(x)
        apply = partial(
            kernel_moe_apply,
            plan,
            x,
            module,
            logits,
            topk_ids=ids.int(),
            topk_weights=weights,
            routing_staged=False,
            out=out,
        )
        reference = apply()
        assert reference.data_ptr() == out.data_ptr()
        reference = reference.clone()
        assert torch.isfinite(reference).all() and torch.count_nonzero(reference)
        out.fill_(torch.nan)
        got = apply(allow_weighted_slots=True)
        if rows == 8 or (30 <= rows <= 126 and rows % 6 == 0):
            flat, probs = got
            assert flat.shape == (rows * 16, 3584) and flat.is_contiguous()
            assert probs.data_ptr() == weights.data_ptr()
            assert torch.isnan(out).all()
            got = fused._weighted_topk_reduce_gfx1250(
                flat, probs, out=out, out_dtype=x.dtype
            )
        assert isinstance(got, torch.Tensor) and got.data_ptr() == out.data_ptr()
        assert torch.equal(reference.view(torch.uint8), got.view(torch.uint8))


def test_eight_row_projected_gate_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined as wp

    gen = torch.Generator(device="cuda").manual_seed(879)
    module, raw = _make_mxfp4_module(
        num_experts=896,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=gen,
    )
    del raw
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    assert plan["latent_fp8_eight_rows"]
    kernel = wp.gluon_moe_decode_routes_gate_up_gfx1250
    seen = []

    class Tap:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                seen.append(args[3].data_ptr())
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(wp, "gluon_moe_decode_routes_gate_up_gfx1250", Tap())
    for n, scaled in ((8, False), (7, False), (9, False), (8, True), (8, False)):
        scale = torch.tensor([0.75], device="cuda") if scaled else None
        module.w13_weight_triton_tensor.act_scale = scale
        x = torch.randn(n, 3584, device="cuda", dtype=torch.bfloat16, generator=gen)
        logits = torch.randn(n, 896, device="cuda", generator=gen)
        scores, ids = logits.topk(16, dim=1)
        ids[:, 0] = 0
        ids[::2, 1] = 0
        # Exercise a fully repeated expert and both ends of the slot mask.
        ids[5] = 0
        ids[6, -1] = 0
        ids[3, -1] = 895
        ids[3, :-1].clamp_max_(894)
        apply = partial(
            kernel_moe_apply,
            plan,
            x,
            module,
            logits,
            topk_ids=ids.int(),
            topk_weights=scores.softmax(dim=1),
            routing_staged=False,
        )
        ref = apply().clone()
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0
        use = n == 8 and not scaled
        fp8 = (
            x.to(torch.float8_e4m3fn)
            if use
            else torch.zeros_like(x, dtype=torch.float8_e4m3fn)
        )
        seen.clear()
        got = apply(x_quantized=(fp8,))
        assert seen == [(fp8 if use else x).data_ptr()]
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
        if use:
            with pytest.raises(ValueError, match="projected FP8"):
                apply(x_quantized=(x,))


def test_decode_down_reuse_last_group_gfx1250(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = torch.Generator(device="cuda").manual_seed(354)
    module, raw = _make_mxfp4_module(
        num_experts=896,
        hidden_size=3584,
        intermediate_size=384,
        top_k=16,
        generator=gen,
    )
    del raw
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    kernel = fused._matmul_decode
    launches = []

    class Down:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                if kwargs["W_KPLANE_ROWS"] == 3584:
                    launches.append((grid, kwargs["REUSE_X"], kwargs["EXTRA_W"]))
                    if reload_inputs:
                        kwargs["REUSE_X"] = False
                        kwargs["EXTRA_W"] = False
                return kernel[grid](*args, **kwargs)

            return launch

    monkeypatch.setattr(fused, "_matmul_decode", Down())
    # Give each expert one row, then give the first n - 56 experts 16
    # more. All 840 + n blocks are live, including the last group of
    # 2, 4, 6 or 8 blocks. Spreading each run over tokens keeps IDs unique.
    for n in (66, 60, 78, 90, 96, 252):
        counts = torch.ones(896, dtype=torch.int64)
        counts[: n - 56] += 16
        ids = torch.arange(896).repeat_interleave(counts)
        ids = ids.view(16, n).t().contiguous().to(device="cuda", dtype=torch.int32)
        x = torch.randn(n, 3584, device="cuda", dtype=torch.bfloat16, generator=gen)
        logits = torch.randn(n, 896, device="cuda", generator=gen)
        apply = partial(
            kernel_moe_apply,
            plan,
            x,
            module,
            logits,
            topk_ids=ids,
            topk_weights=logits.gather(1, ids.long()).softmax(dim=1),
            routing_staged=False,
        )
        launches.clear()
        reload_inputs = True
        ref = apply().clone()
        reload_inputs = False
        got = apply()
        assert launches == [(((840 + n) * 7,), True, n <= 90)] * 2
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
