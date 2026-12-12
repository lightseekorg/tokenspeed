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


"""Ascend V4.1 router arithmetic and selection-only bias."""

import json
import os
from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("deep_gemm")
from tokenspeed_kernel.ops.gemm import dsv4_linear_fp32
from tokenspeed_kernel.ops.moe import moe_topk
from tokenspeed_kernel.platform import current_platform


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("rows", [0, 1, 37, 512])
def test_mega_gate_matches_score_routing(rows):
    gen = torch.Generator(device="cpu").manual_seed(124)
    x = torch.randn(rows, 5120, generator=gen).bfloat16()
    w = (torch.randn(384, 5120, generator=gen) * 0.013).bfloat16()
    bias = torch.linspace(-0.3, 0.3, 384)
    scores = torch.nn.functional.softplus(x.float() @ w.float().T).sqrt()
    ids = (scores + bias).topk(6).indices
    expected = scores.gather(1, ids)
    expected = expected / expected.sum(1, keepdim=True) * 1.5
    xp, wp = x.npu(), w.npu()
    actual, indices = moe_topk(
        None,
        6,
        "sqrt_softplus",
        "topk",
        True,
        1.5,
        correction_bias=bias.npu(),
        hidden_states=xp,
        gate_weight=wp,
        override="ascend_bf16_mega_gate",
    )
    route_out = (
        torch.empty_like(actual),
        torch.empty_like(indices, dtype=torch.int64),
    )
    direct = moe_topk(
        None,
        6,
        "sqrt_softplus",
        "topk",
        True,
        1.5,
        correction_bias=bias.npu(),
        hidden_states=xp,
        gate_weight=wp,
        topk_indices_dtype=torch.int64,
        out=route_out,
    )
    for produced, destination, expected_value in zip(
        direct, route_out, (actual, indices.long()), strict=True
    ):
        assert produced.data_ptr() == destination.data_ptr()
        torch.testing.assert_close(
            destination.cpu(), expected_value.cpu(), rtol=0, atol=0
        )
    expected_ids, order = ids.sort(dim=-1)
    actual_ids, actual_order = indices.cpu().long().sort(dim=-1)
    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(
        actual.cpu().gather(1, actual_order),
        expected.gather(1, order),
        atol=2e-5,
        rtol=2e-5,
    )
    logits = dsv4_linear_fp32(xp, wp, override="ascend_deepgemm_bf16_linear_fp32")
    torch.testing.assert_close(
        logits.cpu(), x.float() @ w.float().T, rtol=3e-5, atol=2e-5
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
def test_mega_gate_with_checkpoint_router():
    model_dir = os.environ.get("DEEPINFER_HF_MODEL_DIR")
    if not model_dir:
        pytest.skip("V4.1 checkpoint path not supplied")
    from safetensors import safe_open

    model = Path(model_dir)
    cfg = json.loads((model / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    files = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(name):
        name = f"layers.0.ffn.gate.{name}"
        with safe_open(model / files[name], framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    weight, bias = read("weight"), read("bias").float()
    x = torch.randn(
        128, weight.shape[1], generator=torch.Generator().manual_seed(41)
    ).bfloat16()
    scores = torch.nn.functional.softplus(x.float() @ weight.float().T).sqrt()
    k, factor = cfg["num_experts_per_tok"], cfg["routed_scaling_factor"]
    ids = (scores + bias).topk(k).indices.sort(dim=1).values
    expected = scores.gather(1, ids)
    expected = expected / expected.sum(dim=1, keepdim=True) * factor
    device_inputs = {
        "correction_bias": bias.npu(),
        "hidden_states": x.npu(),
        "gate_weight": weight.npu(),
    }
    actual, indices = moe_topk(
        None,
        k,
        "sqrt_softplus",
        "topk",
        True,
        factor,
        override="ascend_bf16_mega_gate",
        **device_inputs,
    )
    direct = torch.empty_like(actual), torch.empty_like(indices, dtype=torch.int64)
    moe_topk(
        None,
        k,
        "sqrt_softplus",
        "topk",
        True,
        factor,
        topk_indices_dtype=torch.int64,
        out=direct,
        **device_inputs,
    )
    torch.testing.assert_close(direct[0].cpu(), actual.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(direct[1].cpu(), indices.cpu().long(), rtol=0, atol=0)
    actual_ids, order = indices.cpu().long().sort(dim=1)
    torch.testing.assert_close(actual_ids, ids)
    torch.testing.assert_close(
        actual.cpu().gather(1, order), expected, rtol=2e-5, atol=2e-5
    )


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize(("experts", "top_k"), [(384, 6), (128, 3)])
def test_random_mega_gate_uses_ep_rank_and_masks_padding(experts, top_k):
    hidden = torch.zeros((257, 5120), dtype=torch.bfloat16, device="npu")
    gate = torch.zeros((experts, 5120), dtype=hidden.dtype, device=hidden.device)
    active = torch.arange(hidden.shape[0], device=hidden.device) % 17 != 0
    out = (
        torch.empty((257, top_k), dtype=torch.float32, device=hidden.device),
        torch.empty((257, top_k), dtype=torch.int64, device=hidden.device),
    )

    def route(ep_rank):
        weights, indices = moe_topk(
            None,
            top_k,
            "sqrt_softplus",
            "topk",
            True,
            1.0,
            hidden_states=hidden,
            gate_weight=gate,
            out=out,
            topk_indices_dtype=torch.int64,
            random_routing=(active, ep_rank),
        )
        assert weights.data_ptr() == out[0].data_ptr()
        assert indices.data_ptr() == out[1].data_ptr()
        return weights.cpu(), indices.cpu()

    live = active.cpu()
    all_ids = []
    for rank in range(8):
        weights, ids = route(rank)
        assert (ids[~live] == -1).all() and (weights[~live] == 0).all()
        selected = ids[live].sort(dim=1).values
        assert ((selected >= 0) & (selected < experts)).all()
        assert (selected[:, 1:] != selected[:, :-1]).all()
        assert ((weights[live] > 0) & (weights[live] <= 1)).all()
        assert all(not torch.equal(ids, other) for other in all_ids)
        all_ids.append(ids)
    assert torch.equal(route(0)[1], all_ids[0])


@pytest.mark.skipif(not current_platform().is_ascend_950, reason="requires Ascend 950")
@pytest.mark.parametrize("random_rank", [None, 3])
@pytest.mark.parametrize("replica_width", [1, 2])
def test_decode_gate_graph_replays_static_placement_and_live_rows(
    random_rank, replica_width
):
    from tokenspeed_kernel.ops.moe import ExpertDispatch, MaskedGateRouting

    gen = torch.Generator().manual_seed(42)
    x = torch.randn(8, 5120, generator=gen).bfloat16().npu()
    w = (torch.randn(384, 5120, generator=gen) * 0.012).bfloat16().npu()
    bias = torch.linspace(-0.31, 0.27, 384).npu()
    mask = torch.ones(8, dtype=torch.bool, device="npu")
    logical = torch.arange(384, dtype=torch.int32)
    table = torch.stack([logical + j * 384 for j in range(replica_width)], dim=1)
    copies = 1 + logical % replica_width
    replicas = table.npu()
    counts = copies.npu()
    routing = MaskedGateRouting(mask, random_rank, ExpertDispatch(replicas, counts))
    dest = (
        torch.empty((8, 6), dtype=torch.float32, device="npu"),
        torch.empty((8, 6), dtype=torch.int64, device="npu"),
    )
    kwargs = {
        "hidden_states": x,
        "gate_weight": w,
        "correction_bias": bias,
        "topk_indices_dtype": torch.int64,
    }
    args = (None, 6, "sqrt_softplus", "topk", True, 1.5)
    moe_topk(*args, **kwargs, prepared_routing=routing, out=dest)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        moe_topk(*args, **kwargs, prepared_routing=routing, out=dest)
    for live, offset in ((8, 0), (3, 64), (0, 31), (7, 11)):
        active = torch.arange(8) < live
        if live == 7:
            active = active.roll(2)
        mask.copy_(active)
        replicas.copy_(table + offset)
        # The reference selects logical IDs before the separate static remap.
        ref_w, ref_ids = moe_topk(
            *args,
            **kwargs,
            random_routing=None if random_rank is None else (mask, random_rank),
        )
        expected = torch.full((8, 6), -1, dtype=torch.int64)
        logical_ids = ref_ids.cpu()[active]
        row = torch.arange(8)[active, None]
        replica = (row * 23333 + (random_rank or 0)) % copies[logical_ids]
        expected[active] = (table[logical_ids, replica] + offset).long()
        graph.replay()
        torch.testing.assert_close(
            dest[0].cpu(), ref_w.cpu().masked_fill(~active[:, None], 0), rtol=0, atol=0
        )
        torch.testing.assert_close(dest[1].cpu(), expected, rtol=0, atol=0)
