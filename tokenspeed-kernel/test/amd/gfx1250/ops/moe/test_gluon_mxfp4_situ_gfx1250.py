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


def test_kimi_k3_tp8_decode_down_n_tiles_follow_measurements_gfx1250() -> None:
    device = torch.device("cuda")
    tokens = (1, 4, 6, 8, 16, 24, 32, 40, 48, 288)
    assert [
        fused._decode_down_n_tiles(t * 16, 896, 3584, 128, device, k=384, top_k=16)
        for t in tokens
    ] == [1, 1, 2, 2, 4, 4, 2, 2, 4, 4]


# A program streaming four N tiles writes the bits of four programs.
def test_kimi_k3_tp_situ_four_down_tiles_match_gfx1250(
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
        ).clone()

    single = apply()
    monkeypatch.setitem(fused._DECODE_DOWN_N_TILES, (16, 3584, 384, 16), ((1, 64, 4),))
    four = apply()
    torch.cuda.synchronize()
    assert torch.count_nonzero(single).item() > 0
    torch.testing.assert_close(four, single, atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [4, 48])
def test_kimi_k3_tp_situ_streamed_decode_weights_match_gfx1250(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    assert fused._decode_w_cache_modifier(896, 3584, 768, 16) == ".cs"
    assert fused._decode_w_cache_modifier(896, 384, 3584, 6 * 16) == ""
    assert fused._decode_w_cache_modifier(896, 384, 3584, 7 * 16) == ".cs"
    assert fused._decode_w_cache_modifier(16, 384, 3584, 288 * 16) == ""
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
        ).clone()

    cached = apply()
    monkeypatch.setattr(
        fused, "_DECODE_STREAMED_WEIGHTS", {(16, 3584, 768): 1, (16, 384, 3584): 1}
    )
    streamed = apply()
    torch.cuda.synchronize()
    assert torch.count_nonzero(cached).item() > 0
    torch.testing.assert_close(streamed, cached, atol=0, rtol=0)


# The K3 TP8 gate/up weights are stored in K planes; every path over them (the
# routed decode gate/up, the route-free one with 512- and 256-wide K tiles and
# two or three slots, prefill) writes the bits of the same weights in N-major
# rows.
@pytest.mark.parametrize(
    "num_tokens, route_free",
    [
        (4, False),
        (12, False),
        (4, True),
        (12, True),
        (16, True),
        (48, False),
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
        ).clone()

    kplane = apply()
    module.w13_weight_triton_tensor = _nmajor_gate_up(planes)
    nmajor = apply()
    torch.cuda.synchronize()
    assert torch.count_nonzero(nmajor).item() > 0
    torch.testing.assert_close(kplane, nmajor, atol=0, rtol=0)


@pytest.mark.parametrize("num_tokens", [4, 12])
def test_kimi_k3_tp_situ_streamed_decode_down_output_matches_gfx1250(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    assert fused._decode_y_cache_modifier(896, 384, 3584, 191 * 16) == ""
    assert fused._decode_y_cache_modifier(896, 384, 3584, 192 * 16) == ".cs"
    assert fused._decode_y_cache_modifier(896, 3584, 768, 288 * 16) == ""
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    # Programs of four N tiles store from registers, where the hint applies.
    monkeypatch.setitem(fused._DECODE_DOWN_N_TILES, (16, 3584, 384, 16), ((1, 64, 4),))
    kernels: list = []
    original_matmul = fused.matmul

    def recording_matmul(*args, **kwargs):
        out, kernel = original_matmul(*args, **kwargs)
        kernels.append(kernel)
        return out, kernel

    monkeypatch.setattr(fused, "matmul", recording_matmul)

    def apply() -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        ).clone()

    cached = apply()
    monkeypatch.setattr(fused, "_DECODE_STREAMED_OUTPUTS", {(16, 384, 3584): 1})
    streamed = apply()
    torch.cuda.synchronize()
    # K-plane gate/up weights take the warp-pipelined gate/up: one matmul each.
    assert len(kernels) == 2
    assert "TH_STORE_NT" not in kernels[0].asm["amdgcn"]
    assert "TH_STORE_NT" in kernels[1].asm["amdgcn"]
    assert torch.count_nonzero(cached).item() > 0
    torch.testing.assert_close(streamed, cached, atol=0, rtol=0)


# The decode gate/up's tile order only moves tiles between programs.
@pytest.mark.parametrize("num_tokens", [12, 16])
def test_kimi_k3_tp_situ_xcd_contiguous_decode_gate_up_matches_gfx1250(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    from tokenspeed_kernel_amd.ops.gfx1250.moe.mxfp4 import warp_pipelined

    assert warp_pipelined._DECODE_GATE_UP_XCD_SWIZZLE[(896, 3584, 768)] == 8
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    swizzles = []
    launch = warp_pipelined.launch_gluon_moe_decode_warp_pipelined_gfx1250

    def recording_launch(*args, tiles, **kwargs):
        swizzles.append(tiles.xcd_swizzle)
        return launch(*args, tiles=tiles, **kwargs)

    monkeypatch.setattr(
        warp_pipelined,
        "launch_gluon_moe_decode_warp_pipelined_gfx1250",
        recording_launch,
    )

    def apply() -> torch.Tensor:
        return kernel_moe_apply(
            plan,
            hidden_states,
            module,
            router_logits,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        ).clone()

    round_robin = apply()
    monkeypatch.setitem(
        warp_pipelined._DECODE_GATE_UP_XCD_SWIZZLE, (16, 3584, 768), 8
    )
    contiguous = apply()
    torch.cuda.synchronize()
    assert swizzles == [1, 8]
    assert torch.count_nonzero(round_robin).item() > 0
    torch.testing.assert_close(contiguous, round_robin, atol=0, rtol=0)


def test_kimi_k3_tp_situ_prefill_shape_tiles_match_default_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The 16-expert module stands in for Kimi K3's 896 experts; its 65 rows
    # per expert take the 32-row down and gate/up tiles under the forced
    # thresholds.
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(65)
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
        ).clone()

    monkeypatch.setattr(fused, "_PREFILL_FP8_SHAPE_TILES", {})
    default = apply()
    monkeypatch.setattr(
        fused,
        "_PREFILL_FP8_SHAPE_TILES",
        {
            (16, 3584, 384, 16, True): (
                {"group_m": 1},
                {"group_m": 1},
                1 << 20,
                1 << 20,
            )
        },
    )
    updated = apply()
    torch.cuda.synchronize()
    assert torch.count_nonzero(default).item() > 0
    torch.testing.assert_close(updated, default, atol=0, rtol=0)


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
@pytest.mark.parametrize("num_tokens", [32, 65])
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


@pytest.mark.parametrize("num_tokens", [32, 65])
def test_kimi_k3_tp_situ_streamed_prefill_weights_match_gfx1250(
    monkeypatch: pytest.MonkeyPatch, num_tokens: int
) -> None:
    assert fused._prefill_w_cache_modifier(896, 3584, 768, 1791 * 16) == ""
    assert fused._prefill_w_cache_modifier(896, 3584, 768, 1792 * 16) == ".cs"
    assert fused._prefill_w_cache_modifier(896, 384, 3584, 1791 * 16) == ""
    assert fused._prefill_w_cache_modifier(896, 384, 3584, 1792 * 16) == ".cs"
    assert fused._prefill_w_cache_modifier(16, 384, 3584, 1 << 20) == ""
    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(
        num_tokens
    )
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    monkeypatch.setattr(
        fused, "_PREFILL_FP8_SHAPE_TILES", {(16, 3584, 384, 16, True): ({}, {}, 0, 0)}
    )

    def apply() -> tuple[torch.Tensor, list, list]:
        with monkeypatch.context() as patch:
            launches = _record_matmul_launches(patch)
            out = kernel_moe_apply(
                plan,
                hidden_states,
                module,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            ).clone()
        modifiers = [kwargs.get("W_CACHE_MODIFIER", "") for _, _, kwargs, _ in launches]
        return out, modifiers, [compiled for *_, compiled in launches]

    cached, cached_modifiers, cached_kernels = apply()
    monkeypatch.setattr(
        fused, "_PREFILL_STREAMED_WEIGHTS", {(16, 3584, 768): 1, (16, 384, 3584): 1}
    )
    streamed, streamed_modifiers, streamed_kernels = apply()
    torch.cuda.synchronize()
    assert (cached_modifiers, streamed_modifiers) == (["", ""], [".cs", ".cs"])
    assert all(s is not c for s, c in zip(streamed_kernels, cached_kernels))
    assert torch.count_nonzero(cached).item() > 0
    torch.testing.assert_close(streamed, cached, atol=0, rtol=0)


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


# Up to 20 routed rows per expert the SiTU apply runs the decode GEMMs, which
# write the bits of the prefill GEMMs.
def test_kimi_k3_tp_situ_decode_cut_matches_prefill_gfx1250(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tokenspeed_kernel.ops.moe.gluon as moe_gluon

    module, _, hidden_states, topk_weights, topk_ids, router_logits = _make_case(20)
    plan = _make_plan()
    kernel_moe_process_weights(plan, module)
    original_matmul = fused.matmul

    def apply() -> tuple[torch.Tensor, list[bool]]:
        decodes: list[bool] = []

        def recording_matmul(*args, **kwargs):
            decodes.append(kwargs.get("decode", False))
            return original_matmul(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(fused, "matmul", recording_matmul)
            out = kernel_moe_apply(
                plan,
                hidden_states,
                module,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            ).clone()
        return out, decodes

    decode, decode_paths = apply()
    monkeypatch.setattr(moe_gluon, "_GFX1250_SITU_DECODE_MAX_AVERAGE_BPE", 16)
    prefill, prefill_paths = apply()
    torch.cuda.synchronize()
    assert decode_paths == [True, True]
    assert prefill_paths == [False, False]
    assert torch.count_nonzero(prefill).item() > 0
    torch.testing.assert_close(decode, prefill, atol=0, rtol=0)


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
@pytest.mark.parametrize("num_tokens", [64, 192, 288, 1024, 3072])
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
