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

"""The routed MXFP4 SiTU experts with the CuTe DSL down projection vs the fused trtllm-gen MoE.

With a tuned tactic, the deferred-finalize path runs the tactic's trtllm-gen FC1
alone and ``cute_dsl_mxfp4_down`` for FC2. Every routed FC2 row must equal the
fused trtllm-gen FC2's bit for bit (K-ordered MMAs of the native config's K into
FP32, one BF16 rounding), row counts must not recompile the down kernel, and the
tactic lookup must agree with FlashInfer's own.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.moe.cute_dsl import cute_dsl_mxfp4_down
from tokenspeed_kernel.registry import KernelRegistry
from utils import assert_no_cute_compile, kernel_supported, make_mxfp4_moe_weights

NUM_EXPERTS = 32
TOP_K = 8
HIDDEN = 512
ISPP = 384  # Kimi-K3 TP8's down-projection K: three 128-wide K tiles

requires_down = pytest.mark.skipif(
    not kernel_supported("cute_dsl_mxfp4_down")
    or not kernel_supported("flashinfer_trtllm_mxfp4_situ_moe_apply"),
    reason="requires the CuTe DSL MXFP4 down projection and the trtllm-gen MoE",
)


class _MoEWeights(torch.nn.Module):
    def __init__(self, raw: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.w13_weight = torch.nn.Parameter(raw["w13_weight"], requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(
            raw["w13_scale"], requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(raw["w2_weight"], requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(raw["w2_scale"], requires_grad=False)
        self.w13_input_layout = "concatenated"
        self.num_experts = NUM_EXPERTS
        self.num_local_experts = NUM_EXPERTS
        self.top_k = TOP_K
        self.hidden_size = HIDDEN
        self.activation_situ_beta = 4.0
        self.activation_situ_linear_beta = 25.0


def _weights() -> torch.nn.Module:
    from tokenspeed_kernel.ops.moe.flashinfer import (
        flashinfer_trtllm_mxfp4_situ_moe_weights,
    )

    generator = torch.Generator().manual_seed(20261210)
    raw = make_mxfp4_moe_weights(
        NUM_EXPERTS, HIDDEN, ISPP, generator, device="cpu", scale_range=(118, 123)
    )
    w = _MoEWeights(raw).cuda()
    flashinfer_trtllm_mxfp4_situ_moe_weights({}, w)
    return w


def _routes(num_tokens: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    x = (torch.randn(num_tokens, HIDDEN, generator=generator) * 4.0).bfloat16()
    ids = torch.rand(num_tokens, NUM_EXPERTS, generator=generator).topk(TOP_K).indices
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


@requires_down
def test_down_matches_trtllm_fc2_bitwise(monkeypatch) -> None:
    from tokenspeed_kernel.ops import tuning

    w = _weights()
    monkeypatch.setattr(tuning, "_autotune_max_num_tokens", 64)
    with torch.no_grad():
        with tuning.autotune(tune_mode=True, tuning_buckets=None, round_up=None):
            _apply(w, *_routes(64, 1))
        registry = KernelRegistry.get()
        for num_tokens in (9, 16, 40, 64):
            routes = _routes(num_tokens, num_tokens)
            names = _launched(lambda: _apply(w, *routes))
            assert any("Mxfp4DownKernel" in name for name in names), names
            down = [t.clone() for t in _apply(w, *routes)]
            snapshot = registry.snapshot()
            registry.unregister("cute_dsl_mxfp4_down")
            fused = [t.clone() for t in _apply(w, *routes)]
            registry.restore(snapshot)
            torch.cuda.synchronize()
            assert torch.equal(down[2], fused[2])
            assert torch.equal(down[1], fused[1])
            rows = down[2].flatten().long()
            assert torch.equal(
                down[0][rows].view(torch.int16), fused[0][rows].view(torch.int16)
            )
            assert down[0][rows].abs().amax() > 0


@requires_down
@pytest.mark.parametrize("mma_k", [32, 64])
def test_down_row_counts_reuse_one_compile(mma_k: int) -> None:
    if mma_k == 64 and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("K64 block-scaled MXF8F6F4 MMAs are SM107 instructions")
    w = _weights()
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
def test_gemm_configs_follow_flashinfer_tactic(monkeypatch) -> None:
    """Fails loudly if FlashInfer's private FP4 runner or tuning config changes shape."""
    from flashinfer.tllm_enums import ActivationType
    from tokenspeed_kernel.ops import tuning
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
        trtllm_fp4_block_scale_moe_gemm_configs,
        trtllm_fp4_block_scale_moe_routing_tile_n,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_mxfp4_situ_fc1 import (
        fc2_input_scale_layout,
        fc2_mma_k,
    )

    w = _weights()
    monkeypatch.setattr(tuning, "_autotune_max_num_tokens", 64)
    with (
        torch.no_grad(),
        tuning.autotune(tune_mode=True, tuning_buckets=None, round_up=None),
    ):
        _apply(w, *_routes(64, 1))
    device = torch.cuda.current_device()
    for num_tokens in (9, 40, 64):
        _, ids, weights = _routes(num_tokens, num_tokens)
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
        tile, fc1_config, fc2_config = configs
        assert tile == trtllm_fp4_block_scale_moe_routing_tile_n(*lookup, **options)
        assert fc2_mma_k(fc2_config, device) in (32, 64)
        assert fc2_input_scale_layout(tile, fc2_config, device) in ("8x4", "128x4")
        assert fc2_config != fc1_config
