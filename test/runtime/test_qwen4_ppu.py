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

"""Qwen4 dense FP8 loading and PPU backend selection."""

from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.test_qwen4_exp import _qsa_cache_test_indexer, _qsa_root

import pytest
import torch
from tokenspeed_kernel.ops.attention.qsa import resolve_ppu_qsa_backend
from tokenspeed_kernel.platform import current_platform

import tokenspeed.runtime.layers.attention.qsa.indexer as qsa_indexer
from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4ExpTextConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.models.qwen4_exp_dense_fp8 import (
    _target_quant_config,
    qwen4_dense_weights,
)
from tokenspeed.runtime.utils import server_args

register_cuda_ci(est_time=10, suite="runtime-1gpu")


def test_deepep_resolves_ppu_expert_backends(monkeypatch):
    args = server_args.ServerArgs(model="x")
    platform = replace(current_platform(), vendor="thead")
    monkeypatch.setattr(server_args, "current_platform", lambda: platform)
    args.all2all_backend = "deepep"
    args.resolve_kernel_backends()
    assert (args.moe_backend, args.draft_moe_backend) == ("deep_gemm", None)

    args.moe_backend, args.draft_moe_backend = "custom", "auto"
    args.resolve_kernel_backends()
    assert (args.moe_backend, args.draft_moe_backend) == ("custom", "deep_gemm")


@pytest.mark.parametrize("config_root", ["model", "model.language_model"])
@pytest.mark.parametrize("weight_root", ["model", "model.language_model"])
def test_online_dense_fp8_preserves_draft_and_rounds_full_rows(
    config_root, weight_root
) -> None:
    proj = f"{weight_root}.layers.0.linear_attn.out_proj"
    target = f"{config_root}.layers.0.linear_attn.out_proj"
    draft = "mtp.layers.0.self_attn.o_proj"
    original = Mxfp4Config.from_config(
        {"quant_method": "mxfp4", "ignore": [target, draft]}
    )
    assert _target_quant_config(Qwen4ExpTextConfig(), original) == (
        original,
        frozenset(),
    )
    config = Qwen4ExpTextConfig(quantize_dense_fp8=True)
    mixed, online = _target_quant_config(config, original)
    with pytest.raises(ValueError, match="unquantized"):
        _target_quant_config(config, mixed)
    assert mixed.fp8_override_route("model.layers.0.linear_attn.out_proj") == "w8a8"
    # 57 / (84 / 448) is exactly between 288 and 320 in E4M3.
    weight = torch.tensor([[57, 84], [0, 0]], dtype=torch.bfloat16)
    tensors = [(f"{proj}.weight", weight), (f"{draft}.weight", weight)]
    out = dict(qwen4_dense_weights(tensors, online))
    assert out[f"{draft}.weight"] is weight
    codes = out[f"{proj}.weight"]
    assert codes.dtype == torch.float8_e4m3fn
    assert torch.equal(codes.float(), torch.tensor([[288, 448], [0, 0]]))
    assert torch.equal(
        out[f"{proj}.weight_scale"], torch.tensor([[84.0], [448.0]]) * (1 / 448)
    )


def test_explicit_qsa_backend_conflicts_with_a_different_kernel(monkeypatch):
    tilelang = "ppu_tilelang_sparse_qsa"
    monkeypatch.setenv(
        "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_QSA_SPARSE_ATTENTION", tilelang
    )
    assert resolve_ppu_qsa_backend("auto", torch.float8_e4m3fn) is None
    assert resolve_ppu_qsa_backend("tilelang", torch.float8_e4m3fn) == tilelang
    with pytest.raises(ValueError, match="conflicts"):
        resolve_ppu_qsa_backend("fa3", torch.float8_e4m3fn)


@pytest.mark.parametrize(
    ("path", "budget_mb", "is_prefill", "ppu_scratch_mb"),
    [
        ("auto", 256, True, 256),
        ("auto", 48, True, 48),
        ("auto", 0, True, 32),
        ("auto", 256, False, 32),
        ("stream", 256, True, 32),
        ("logits", 0, True, 32),
    ],
)
def test_qsa_topk_scratch_budget(
    monkeypatch, path, budget_mb, is_prefill, ppu_scratch_mb
) -> None:
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH", path)
    monkeypatch.setenv("TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB", str(budget_mb))
    indexer, _, _, compressed, _ = _qsa_cache_test_indexer("cpu")
    indexer.block_topk = 512
    indexer.token_topk = indexer.block_topk * indexer.compress_ratio
    rows = 8192
    width = indexer.token_topk + indexer.compress_ratio - 1
    slots = torch.empty(rows, width, dtype=torch.int32, device="meta")
    blocks = torch.empty(rows, indexer.block_topk, dtype=torch.int32, device="meta")
    calls = []

    def select_blocks(*args, **kwargs):
        calls.append(kwargs)
        return blocks

    monkeypatch.setattr(qsa_indexer, "qwen4_exp_qsa_block_topk", select_blocks)
    monkeypatch.setattr(
        qsa_indexer, "qwen4_exp_qsa_selected_slots", lambda *args, **kwargs: slots
    )
    table = torch.ones(1, 1, dtype=torch.int32)
    backend = _qsa_root(kernel_page_size=64, max_bs=4, spec=4, is_draft=False)
    selection = indexer._select(
        torch.empty(rows, 4, indexer.index_head_dim),
        torch.arange(rows),
        torch.zeros(rows, dtype=torch.int32),
        table,
        table,
        compressed,
        full_page_size=64,
        complete_blocks=torch.ones(rows, dtype=torch.int32),
        queries_per_request=8,
        is_prefill=is_prefill,
        defer_slots=False,
        live_page_counts=None,
        backend=backend.indexer_backend,
    )
    assert selection.selected_slots is slots
    assert selection.selected_blocks is blocks
    assert selection.block_size == indexer.compress_ratio
    (policy,) = calls
    assert policy["path"] == path
    assert policy["max_logits_bytes"] == budget_mb << 20
    assert policy["queries_per_request"] == 8
    assert policy["live_page_counts"] is None
    scratch_mb = ppu_scratch_mb if current_platform().is_ppu else 32
    assert policy["max_partial_bytes"] == min(slots.nbytes, scratch_mb << 20)
