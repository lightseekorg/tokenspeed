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

"""The CuTe DSL MXFP4 down projection against the trtllm-gen FC2 it replaces.

With a tuned tactic, the deferred-finalize routed MXFP4 SiTU experts run the
tactic's trtllm-gen FC1 alone and ``cute_dsl_mxfp4_down`` for FC2. Its rows
must equal the trtllm-gen FC2's bit for bit (K-ordered MMAs of the native
config's K into FP32, one BF16 rounding): per route tile against every
unsplit FC2 config launched alone, and through the whole routed call against
the fused one. The gate must keep the fused call for split-K FC2 configs,
64-row route tiles and unaligned geometry; the test checks that fallback
explicitly when tuning selects it. Row counts must not recompile the kernel,
and the tactic lookup must agree with FlashInfer's own.
"""

from __future__ import annotations

import logging

import pytest
import torch
from tokenspeed_kernel.ops.moe.cute_dsl import cute_dsl_mxfp4_down
from tokenspeed_kernel.registry import KernelRegistry
from utils import assert_no_cute_compile, kernel_supported, make_mxfp4_moe_weights

NUM_EXPERTS = 32
TOP_K = 8
HIDDEN = 512
ISPP = 384  # Kimi-K3 TP8's down-projection K: three 128-wide K tiles
K3_EXPERTS, K3_HIDDEN, K3_TOP_K = 896, 3584, 16

requires_down = pytest.mark.skipif(
    not kernel_supported("cute_dsl_mxfp4_down")
    or not kernel_supported("flashinfer_trtllm_mxfp4_situ_moe_apply"),
    reason="requires the CuTe DSL MXFP4 down projection and the trtllm-gen MoE",
)


class _MoEWeights(torch.nn.Module):
    """Raw MXFP4 SiTU expert weights and the routing and expert-parallel metadata the tests need.

    Holds a rank's local experts before weight preparation: W13/W2 E2M1 codes
    and E8M0 scales, ``num_experts`` global experts with ``ep_rank`` selecting
    the local range, top-k, hidden size and the SiTU parameters, plus the
    optional bias and clamp fields, declared absent.
    """

    def __init__(
        self, raw: dict[str, torch.Tensor], num_experts: int, ep_rank: int
    ) -> None:
        super().__init__()
        self.w13_weight = torch.nn.Parameter(raw["w13_weight"], requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(
            raw["w13_scale"], requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(raw["w2_weight"], requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(raw["w2_scale"], requires_grad=False)
        self.w13_input_layout = "concatenated"
        self.num_experts = num_experts
        self.num_local_experts = raw["w13_weight"].shape[0]
        self.ep_rank = ep_rank
        self.top_k = TOP_K
        self.hidden_size = HIDDEN
        self.activation_situ_beta = 4.0
        self.activation_situ_linear_beta = 25.0
        self.w13_weight_bias: torch.Tensor | None = None
        self.w2_weight_bias: torch.Tensor | None = None
        self.gemm1_clamp_limit: torch.Tensor | None = None


def _weights(*, ispp: int, local_experts: int, ep_rank: int) -> torch.nn.Module:
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_weights,
    )

    generator = torch.Generator().manual_seed(20261210)
    raw = make_mxfp4_moe_weights(
        local_experts, HIDDEN, ispp, generator, device="cpu", scale_range=(118, 123)
    )
    w = _MoEWeights(raw, local_experts * (ep_rank + 1), ep_rank).cuda()
    flashinfer_trtllm_mxfp4_situ_moe_weights({}, w)
    return w


def _routes(num_tokens: int, seed: int, *, num_experts: int):
    generator = torch.Generator().manual_seed(seed)
    x = (torch.randn(num_tokens, HIDDEN, generator=generator) * 4.0).bfloat16()
    ids = torch.rand(num_tokens, num_experts, generator=generator).topk(TOP_K).indices
    weights = torch.rand(num_tokens, TOP_K, generator=generator) + 0.1
    weights = (weights / weights.sum(-1, keepdim=True)).bfloat16()
    return x.cuda(), ids.int().cuda(), weights.cuda()


def _apply(w, x, ids, weights):
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_apply,
    )

    return flashinfer_trtllm_mxfp4_situ_moe_apply(
        {},
        x,
        w,
        None,
        topk_weights=weights,
        topk_ids=ids,
        do_finalize=False,
        enable_pdl=True,
    )


def _launched(fn) -> set[str]:
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return {event.name for event in prof.events() if event.device_type.name == "CUDA"}


def _tune(w, monkeypatch, *, num_experts: int) -> None:
    from tokenspeed_kernel.ops import tuning

    monkeypatch.setattr(tuning, "_autotune_max_num_tokens", 64)
    with (
        torch.no_grad(),
        tuning.autotune(tune_mode=True, tuning_buckets=None, round_up=None),
    ):
        _apply(w, *_routes(64, 1, num_experts=num_experts))


def _tuned_configs(w, x, ids, weights, num_experts: int):
    from flashinfer.tllm_enums import ActivationType
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
        trtllm_fp4_block_scale_moe_gemm_configs,
    )

    local_experts = w.w13_weight.shape[0]
    configs = trtllm_fp4_block_scale_moe_gemm_configs(
        (ids, weights),
        torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
        torch.empty(
            x.shape[0], HIDDEN // 32, dtype=torch.float8_e4m3fn, device=x.device
        ),
        w.w13_weight,
        w.w13_weight_scale.view(torch.float8_e4m3fn),
        num_experts,
        w.top_k,
        w.intermediate_size_per_partition,
        local_experts,
        do_finalize=False,
        activation_type=ActivationType.Situ,
        tune_max_num_tokens=64,
    )
    assert configs is not None
    return configs


def _verify_route_launches(w, routes, num_experts: int, device: int) -> bool:
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        fc2_config,
        gemm_config_name,
    )

    down_ran = False
    for route in routes:
        configs = _tuned_configs(w, *route, num_experts)
        fc2 = fc2_config(configs.tile_n, configs.fc2_config, device)
        names = _launched(lambda: _apply(w, *route))
        # 64-row route tiles keep the faster fused FC2.
        if fc2.input_scale_layout != "8x4" or fc2.k_slices != 1 or configs.tile_n > 32:
            fc2_name = gemm_config_name(configs.fc2_config, device)
            assert not any("Mxfp4DownKernel" in name for name in names), names
            assert any(fc2_name in name for name in names), (fc2_name, names)
            continue
        assert any("Mxfp4DownKernel" in name for name in names), names
        down_ran = True
    return down_ran


def _restrict_to_unsplit_8x4(
    monkeypatch, device: int, tiles: frozenset[int] | None
) -> None:
    """Limit FlashInfer's tuning to unsplit 8x4 FC2 tactics, of ``tiles`` if given."""
    from flashinfer.autotuner import AutoTuner
    from tokenspeed_kernel.thirdparty.flashinfer import trtllm_moe
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        fc2_config,
    )

    runner_type = trtllm_moe._entrypoints()["TrtllmMoERunner"]
    original_valid = runner_type.get_valid_tactics

    def unsplit_valid_tactics(self, inputs, profile):
        tactics = original_valid(self, inputs, profile)
        space = self.get_factorized_tactic_space(inputs)
        allowed = {
            (int(candidate.tactic[0]), int(candidate.tactic[1]))
            for candidate in space.all_tactics()
            if (
                (
                    cfg := fc2_config(int(candidate.tactic[0]), candidate.fc2, device)
                ).input_scale_layout
                == "8x4"
                and cfg.k_slices == 1
                and (tiles is None or int(candidate.tactic[0]) in tiles)
            )
        }
        selected = [t for t in tactics if (int(t[0]), int(t[1])) in allowed]
        assert selected, "no unsplit 8x4 FC2 tactic available for routed shape"
        return selected

    monkeypatch.setattr(runner_type, "get_valid_tactics", unsplit_valid_tactics)
    monkeypatch.setattr(AutoTuner, "_instance", AutoTuner())


def _tune_unsplit_8x4(w, monkeypatch, *, num_experts: int, device: int) -> None:
    _restrict_to_unsplit_8x4(monkeypatch, device, None)
    _tune(w, monkeypatch, num_experts=num_experts)


@pytest.fixture
def registry():
    registry = KernelRegistry.get()
    snapshot = registry.snapshot()
    yield registry
    registry.restore(snapshot)


@requires_down
@pytest.mark.parametrize(
    ("ispp", "local_experts", "ep_rank"),
    [(ISPP, NUM_EXPERTS, 0), (3072, 64, 1)],
    ids=["k384", "k3072-ep"],
)
def test_down_matches_trtllm_fc2_bitwise(
    registry, monkeypatch, ispp: int, local_experts: int, ep_rank: int
) -> None:
    w = _weights(ispp=ispp, local_experts=local_experts, ep_rank=ep_rank)
    num_experts = local_experts * (ep_rank + 1)
    device = torch.cuda.current_device()
    _tune(w, monkeypatch, num_experts=num_experts)
    routes = [_routes(n, n, num_experts=num_experts) for n in (9, 16, 40, 64)]
    with torch.no_grad():
        down_ran = _verify_route_launches(w, routes, num_experts, device)
        if not down_ran:
            # Autotuning picked split-K or non-8x4 FC2 for every route above;
            # re-tune with unsplit 8x4 tactics so the bitwise check still covers
            # cute_dsl_mxfp4_down on this geometry.
            _tune_unsplit_8x4(w, monkeypatch, num_experts=num_experts, device=device)
            down_ran = _verify_route_launches(w, routes, num_experts, device)
        assert down_ran
        down = []
        for route in routes:
            down.append([t.clone() for t in _apply(w, *route)])
        registry.unregister("cute_dsl_mxfp4_down")
        fused = []
        for route in routes:
            fused.append([t.clone() for t in _apply(w, *route)])
    torch.cuda.synchronize()
    for split, whole in zip(down, fused):
        assert torch.equal(split[2], whole[2])
        assert torch.equal(split[1], whole[1])
        rows = split[2].flatten().long()
        rows = rows[rows >= 0]
        assert torch.equal(
            split[0][rows].view(torch.int16), whole[0][rows].view(torch.int16)
        )
        assert split[0][rows].abs().amax() > 0


@requires_down
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="Kimi-K3's SM107 decode route tiles",
)
def test_down_runs_kimi_k3_decode_rows(monkeypatch) -> None:
    """Kimi-K3 TP8's routed experts take the down kernel at every decode width past the decode chain.

    A FlashInfer whose tuned FC2 configs the kernel does not reproduce keeps the
    fused FC2 instead, which only this test notices.
    """
    from tokenspeed_kernel.ops import tuning

    w = _k3_experts()
    monkeypatch.setattr(tuning, "_autotune_max_num_tokens", 512)
    with (
        torch.no_grad(),
        tuning.autotune(tune_mode=True, tuning_buckets=None, round_up=None),
    ):
        _apply(w, *_k3_routes(512))
    # Its decode graph widths at an 8-token verify window, from 72 rows up.
    for rows in (72, 128, 192, 256, 384, 512):
        with torch.no_grad():
            route = _k3_routes(rows)
            names = _launched(lambda: _apply(w, *route))
        assert any("Mxfp4DownKernel" in name for name in names), (rows, names)


def _k3_experts() -> torch.nn.Module:
    """Prepared MXFP4 SiTU experts of Kimi-K3 TP8's shapes."""
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_weights,
    )

    raw = make_mxfp4_moe_weights(
        K3_EXPERTS,
        K3_HIDDEN,
        ISPP,
        torch.Generator().manual_seed(20261212),
        device="cpu",
        scale_range=(118, 123),
    )
    w = _MoEWeights(raw, K3_EXPERTS, 0)
    w.top_k, w.hidden_size = K3_TOP_K, K3_HIDDEN
    w = w.cuda()
    flashinfer_trtllm_mxfp4_situ_moe_weights({}, w)
    return w


def _k3_routes(rows: int):
    generator = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, K3_HIDDEN, generator=generator) * 4.0).bfloat16()
    ids = torch.rand(rows, K3_EXPERTS, generator=generator).topk(K3_TOP_K).indices
    weights = torch.rand(rows, K3_TOP_K, generator=generator) + 0.1
    weights = (weights / weights.sum(-1, keepdim=True)).bfloat16()
    return x.cuda(), ids.int().cuda(), weights.cuda()


@requires_down
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="Kimi-K3's SM107 decode route tiles",
)
def test_down_keeps_fused_fc2_on_64_row_route_tiles(monkeypatch) -> None:
    """Kimi-K3 TP8's 2048 decode rows on a 64-row route tile keep the fused
    trtllm-gen FC2, though the down kernel reproduces its FC2 config: the fused
    FC2 is faster there."""
    from tokenspeed_kernel.ops import tuning

    w = _k3_experts()
    route = _k3_routes(2048)
    _restrict_to_unsplit_8x4(monkeypatch, torch.cuda.current_device(), frozenset({64}))
    monkeypatch.setattr(tuning, "_autotune_max_num_tokens", 2048)
    with (
        torch.no_grad(),
        tuning.autotune(tune_mode=True, tuning_buckets=(2048,), round_up=None),
    ):
        _apply(w, *route)
    with torch.no_grad():
        names = _launched(lambda: _apply(w, *route))
    assert any(n.startswith("bmm_MxE4m3_") and "_t128x64x" in n for n in names), names
    assert any(n.startswith("bmm_Bf16_") and "_t128x64x" in n for n in names), names
    assert not any("Mxfp4DownKernel" in name for name in names), names


def _route_tables(*, tile: int, num_tiles: int, num_experts: int, seed: int):
    """Route tiles on random experts, every third one partly filled."""
    generator = torch.Generator().manual_seed(seed)
    experts = torch.randint(0, num_experts, (num_tiles,), generator=generator)
    filled = torch.full((num_tiles,), tile)
    filled[::3] = torch.randint(1, tile + 1, (len(filled[::3]),), generator=generator)
    limits = torch.arange(num_tiles) * tile + filled
    return experts.int().cuda(), limits.int().cuda()


@requires_down
@pytest.mark.parametrize("tile", [8, 16, 32, 64])
def test_down_matches_each_unsplit_fc2_config(tile: int) -> None:
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        fc2_config,
        launch_mxfp4_fc2,
        load_mxfp4_situ_fc1_module,
        situ_workspace_bytes,
    )

    w = _weights(ispp=ISPP, local_experts=NUM_EXPERTS, ep_rank=0)
    device = torch.cuda.current_device()
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device))
    num_tiles = 24
    rows = num_tiles * tile
    tokens = rows // TOP_K
    configs = [
        int(config)
        for config in module.mxfp4_fc2_valid_configs(
            tile, HIDDEN, ISPP, NUM_EXPERTS, tokens, TOP_K
        )
        if fc2_config(tile, int(config), device).k_slices == 1
        and fc2_config(tile, int(config), device).input_scale_layout == "8x4"
    ]
    if not configs:
        pytest.skip(f"no unsplit R8c4 FC2 config of tile {tile} on this device")
    generator = torch.Generator().manual_seed(tile)
    x = torch.randn(rows, ISPP, generator=generator).mul(8).to(torch.float8_e4m3fn)
    x = x.cuda()
    scales = torch.randint(118, 123, (rows * ISPP // 32,), dtype=torch.uint8)
    scales = scales.cuda()
    experts, limits = _route_tables(
        tile=tile, num_tiles=num_tiles, num_experts=NUM_EXPERTS, seed=tile
    )
    num_tiles_t = torch.tensor([num_tiles], dtype=torch.int32, device="cuda")
    num_padded = torch.tensor([rows], dtype=torch.int32, device="cuda")
    out_rows = max(rows, -(-128 * 1024 // (2 * HIDDEN)))
    valid = torch.cat(
        [torch.arange(i * tile, limit) for i, limit in enumerate(limits.tolist())]
    ).cuda()
    for config in configs:
        native = torch.zeros(out_rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        ours = torch.zeros_like(native)
        workspace = torch.empty(
            situ_workspace_bytes(
                2, tile, HIDDEN, ISPP, NUM_EXPERTS, tokens, TOP_K, config, device
            ),
            dtype=torch.uint8,
            device="cuda",
        )
        launch_mxfp4_fc2(
            x=x,
            x_scale=scales,
            weights=w.w2_weight,
            weight_scales=w.w2_weight_scale.view(torch.uint8),
            output=native,
            tile_expert=experts,
            tile_limit=limits,
            num_tiles=num_tiles_t,
            num_padded=num_padded,
            workspace=workspace,
            tile=tile,
            tokens=tokens,
            top_k=TOP_K,
            config=config,
        )
        cute_dsl_mxfp4_down(
            x,
            scales,
            w.w2_weight,
            w.w2_weight_scale.view(torch.uint8),
            experts,
            limits,
            num_tiles_t,
            ours,
            tile_n=tile,
            mma_k=fc2_config(tile, config, device).mma_k,
            enable_pdl=False,
        )
        torch.cuda.synchronize()
        assert native[valid].abs().amax() > 0
        assert torch.equal(
            ours[valid].view(torch.int16), native[valid].view(torch.int16)
        ), module.mxfp4_gemm_config_name(config)


@requires_down
def test_gate_keeps_fused_call_for_split_k_unaligned_k_and_extras(caplog) -> None:
    from tokenspeed_kernel.ops.moe import flashinfer as moe_flashinfer
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import MoeGemmConfigs
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        fc2_config,
        load_mxfp4_situ_fc1_module,
    )

    tile_n = 8
    device = torch.cuda.current_device()
    module = load_mxfp4_situ_fc1_module(torch.device("cuda", device))
    r8c4 = [
        int(config)
        for config in module.mxfp4_tile_configs(2, tile_n)
        if fc2_config(tile_n, int(config), device).input_scale_layout == "8x4"
    ]
    unsplit = [c for c in r8c4 if fc2_config(tile_n, c, device).k_slices == 1]
    split = [c for c in r8c4 if fc2_config(tile_n, c, device).k_slices > 1]
    if not unsplit or not split:
        pytest.skip("needs split-K and unsplit R8c4 FC2 configs of tile 8")
    fc1 = int(module.mxfp4_tile_configs(1, tile_n)[0])
    w = _weights(ispp=ISPP, local_experts=NUM_EXPERTS, ep_rank=0)
    situ = moe_flashinfer.ActivationType.Situ

    def plan(fc2: int):
        # The tuner picks a split-K FC2 only where it is fastest: hand the selection a real one.
        candidates = moe_flashinfer._mxfp4_down_candidates(w, HIDDEN, tile_n, situ)
        configs = MoeGemmConfigs(tile_n=tile_n, fc1_config=fc1, fc2_config=fc2)
        return moe_flashinfer._mxfp4_down_plan(
            candidates, w, HIDDEN, tile_n, configs, device
        )

    planned = plan(unsplit[0])
    assert planned is not None and planned.fc1_config == fc1
    moe_flashinfer._warn_mxfp4_down_declined.cache_clear()
    with caplog.at_level(logging.WARNING, logger=moe_flashinfer.__name__):
        assert plan(split[0]) is None
        assert plan(split[0]) is None
    # A layer the down kernel serves says once why it keeps the fused FC2.
    declines = [
        r.getMessage()
        for r in caplog.records
        if "fused trtllm-gen FC2" in r.getMessage()
    ]
    assert len(declines) == 1 and f"FC2 config {split[0]}" in declines[0]
    # The split path applies neither expert biases nor a clamp limit.
    w.w13_weight_bias = torch.zeros(NUM_EXPERTS, 2 * ISPP, device="cuda")
    assert plan(unsplit[0]) is None
    w.w13_weight_bias = None
    w.w2_weight_bias = torch.zeros(NUM_EXPERTS, HIDDEN, device="cuda")
    assert plan(unsplit[0]) is None
    w.w2_weight_bias = None
    w.gemm1_clamp_limit = torch.ones(NUM_EXPERTS, device="cuda")
    assert plan(unsplit[0]) is None
    w.gemm1_clamp_limit = None
    assert plan(unsplit[0]) is not None
    # Kimi-K3 at TP16 gives K = 192, not whole 128-wide K stages.
    w.intermediate_size_per_partition = 192
    assert plan(unsplit[0]) is None


@requires_down
def test_startup_warmup_compiles_every_selectable_down_variant() -> None:
    from tokenspeed_kernel.ops.moe import flashinfer as moe_flashinfer
    from tokenspeed_kernel.ops.moe._cute_dsl import mxfp4_down
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        fc2_tile_configs,
    )

    w = _weights(ispp=ISPP, local_experts=NUM_EXPERTS, ep_rank=0)
    device = torch.cuda.current_device()
    situ = moe_flashinfer.ActivationType.Situ
    # Start from no compiled variant, as a fresh server does.
    mxfp4_down._compiled.cache_clear()
    with kernel_warmup(enabled=True), torch.no_grad():
        _apply(w, *_routes(16, 3, num_experts=NUM_EXPERTS))
    variants = {}
    for tile_n in (8, 16, 32, 64):
        # 64-row route tiles keep the fused FC2; none of their variants is selectable.
        if not moe_flashinfer._mxfp4_down_outruns_fused(tile_n):
            continue
        candidates = moe_flashinfer._mxfp4_down_candidates(w, HIDDEN, tile_n, situ)
        for config in fc2_tile_configs(tile_n, device):
            kernel = moe_flashinfer._mxfp4_down_kernel(
                candidates, w, HIDDEN, tile_n, config, device
            )
            if kernel is not None:
                variants[(tile_n, kernel.mma_k)] = kernel
    assert {tile_n for tile_n, _ in variants} == {8, 16, 32}, variants
    num_tiles = 5
    with assert_no_cute_compile():
        for (tile_n, mma_k), kernel in variants.items():
            rows = num_tiles * tile_n
            x = torch.zeros(rows, ISPP, dtype=torch.float8_e4m3fn, device="cuda")
            scales = torch.full(
                (rows * ISPP // 32,), 127, dtype=torch.uint8, device="cuda"
            )
            experts, limits = _route_tables(
                tile=tile_n, num_tiles=num_tiles, num_experts=NUM_EXPERTS, seed=tile_n
            )
            out = torch.empty(
                max(rows, -(-128 * 1024 // (2 * HIDDEN))),
                HIDDEN,
                dtype=torch.bfloat16,
                device="cuda",
            )
            kernel.down(
                x,
                scales,
                w.w2_weight,
                w.w2_weight_scale.view(torch.uint8),
                experts,
                limits,
                torch.tensor([num_tiles], dtype=torch.int32, device="cuda"),
                out,
                tile_n=tile_n,
                mma_k=mma_k,
                enable_pdl=True,
            )
    torch.cuda.synchronize()


@requires_down
@pytest.mark.parametrize("mma_k", [32, 64])
def test_down_row_counts_reuse_one_compile(mma_k: int) -> None:
    if mma_k == 64 and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("K64 block-scaled MXF8F6F4 MMAs are SM107 instructions")
    w = _weights(ispp=ISPP, local_experts=NUM_EXPERTS, ep_rank=0)
    tile, k = 16, ISPP

    def run(num_tiles: int) -> None:
        rows = max(num_tiles * tile, -(-128 * 1024 // k))
        rows = -(-rows // tile) * tile
        x = torch.zeros(rows, k, dtype=torch.float8_e4m3fn, device="cuda")
        scales = torch.full((rows * k // 32,), 127, dtype=torch.uint8, device="cuda")
        experts = (
            torch.arange(rows // tile, dtype=torch.int32, device="cuda") % NUM_EXPERTS
        )
        limits = (
            torch.arange(1, rows // tile + 1, dtype=torch.int32, device="cuda") * tile
        )
        count = torch.tensor([num_tiles], dtype=torch.int32, device="cuda")
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
        cute_dsl_mxfp4_down(
            x,
            scales,
            w.w2_weight,
            w.w2_weight_scale.view(torch.uint8),
            experts,
            limits,
            count,
            out,
            tile_n=tile,
            mma_k=mma_k,
            enable_pdl=False,
        )
        torch.cuda.synchronize()
        assert torch.count_nonzero(out[: num_tiles * tile]) == 0

    run(3)
    with assert_no_cute_compile():
        run(17)
        run(600)


@requires_down
def test_gemm_configs_follow_flashinfer_tactic(registry, monkeypatch) -> None:
    """Fails loudly if FlashInfer's private FP4 runner or tuning config changes shape."""
    from flashinfer.tllm_enums import ActivationType
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
        trtllm_fp4_block_scale_moe_gemm_configs,
        trtllm_fp4_block_scale_moe_routing_tile_n,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        gemm_config_name,
    )

    w = _weights(ispp=ISPP, local_experts=NUM_EXPERTS, ep_rank=0)
    _tune(w, monkeypatch, num_experts=NUM_EXPERTS)
    registry.unregister("cute_dsl_mxfp4_down")
    device = torch.cuda.current_device()
    for num_tokens in (9, 40, 64):
        x, ids, weights = _routes(num_tokens, num_tokens, num_experts=NUM_EXPERTS)
        lookup = (
            (ids, weights),
            torch.empty(num_tokens, HIDDEN, dtype=torch.float8_e4m3fn, device="cuda"),
            torch.empty(
                num_tokens, HIDDEN // 32, dtype=torch.float8_e4m3fn, device="cuda"
            ),
            w.w13_weight,
            w.w13_weight_scale.view(torch.float8_e4m3fn),
            NUM_EXPERTS,
            TOP_K,
            ISPP,
            NUM_EXPERTS,
        )
        options = {
            "do_finalize": False,
            "activation_type": ActivationType.Situ,
            "tune_max_num_tokens": 64,
        }
        configs = trtllm_fp4_block_scale_moe_gemm_configs(*lookup, **options)
        assert configs is not None
        assert configs.tile_n == trtllm_fp4_block_scale_moe_routing_tile_n(
            *lookup, **options
        )
        # The fused call launches exactly the two configs the lookup names.
        with torch.no_grad():
            names = _launched(lambda: _apply(w, x, ids, weights))
        for config in (configs.fc1_config, configs.fc2_config):
            name = gemm_config_name(config, device)
            assert any(name in launched for launched in names), (name, names)
