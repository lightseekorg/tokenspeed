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

"""Bitwise and graph-capture tests for Ascend DFlash prep, KV scatter, and draft sampling."""

from __future__ import annotations

import pytest
import torch

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _dflash_ops():
    return pytest.importorskip("tokenspeed_kernel_npu.ops.dflash")


def _bf16_bits(vals: list[int], device: str) -> torch.Tensor:
    return torch.tensor(vals, dtype=torch.uint16, device=device).view(torch.bfloat16)


@pytest.mark.parametrize("tp_size", [1, 8])
@pytest.mark.parametrize("bs", [1, 4])
def test_packed_argmax_and_reduce_publish_bitwise(tp_size: int, bs: int) -> None:
    ops = _dflash_ops()
    device = "npu" if _HAS_NPU else "cpu"
    num_steps, shard_vocab = 7, 256
    rows = bs * num_steps
    starts = [r * shard_vocab for r in range(tp_size)]

    torch.manual_seed(42 + tp_size * 10 + bs)
    shards = [
        (torch.randn(rows, shard_vocab, device=device) * 10.0 - 5.0).bfloat16()
        for _ in range(tp_size)
    ]
    # Negative ties, -0.0/+0.0 lowest-ID ties, -NaN/+NaN vs +Inf, and all -Inf.
    for r in range(tp_size):
        shards[r][0].fill_(-12.5)
        shards[r][0, 17] = -0.25
        shards[r][1].fill_(-100.0)
        shards[r][2].fill_(-100.0)
        shards[r][3].fill_(float("inf"))
        shards[r][4].fill_(float("-inf"))
    shards[0][1, 5] = _bf16_bits([0x8000], device)[0]
    shards[-1][1, 2] = _bf16_bits([0x0000], device)[0]
    shards[0][2, 3] = _bf16_bits([0x0000], device)[0]
    shards[-1][2, 1] = _bf16_bits([0x8000], device)[0]
    shards[-1][3, 10] = _bf16_bits([0x7FC0], device)[0]
    shards[1 if tp_size > 1 else 0][3, 20 if tp_size > 1 else 4] = _bf16_bits(
        [0xFFC0], device
    )[0]

    packed_ranks = [
        ops.draft_local_argmax_pack_npu(s, st)
        for s, st in zip(shards, starts, strict=True)
    ]
    for s, st, actual in zip(shards, starts, packed_ranks, strict=True):
        assert torch.equal(actual.cpu(), ops.draft_local_argmax_pack_npu(s.cpu(), st))

    gathered = torch.stack(packed_ranks, dim=0)
    block_ids = torch.randint(-3, 500, (bs, 8), dtype=torch.int32, device=device)
    next_tokens = torch.empty((bs, 8), dtype=torch.int32, device=device)
    fut = torch.full((33, 8), -99, dtype=torch.int32, device=device)
    ready = torch.zeros(33, dtype=torch.bool, device=device)
    indices = torch.arange(2, 2 + bs * 2, 2, dtype=torch.int64, device=device)

    ops.draft_reduce_and_publish_npu(
        gathered,
        block_ids,
        next_tokens,
        indices=indices,
        future_input_map=fut,
        spec_candidates_ready=ready,
    )
    ref_next = torch.empty((bs, 8), dtype=torch.int32)
    ops.draft_reduce_and_publish_npu(gathered.cpu(), block_ids.cpu(), ref_next)
    assert torch.equal(next_tokens.cpu(), ref_next)
    assert torch.equal(fut[indices].cpu(), ref_next)
    assert bool(ready[indices].all().item())
    other = torch.ones(33, dtype=torch.bool, device=device)
    other[indices] = False
    assert bool((~ready[other]).all().item()) and bool((fut[other] == -99).all().item())


@pytest.mark.parametrize("zero_anchor", [False, True])
def test_dflash_prep_ops_bitwise(zero_anchor: bool) -> None:
    ops = _dflash_ops()
    device = "npu" if _HAS_NPU else "cpu"
    torch.manual_seed(23)
    bs, width, vocab, hidden = 4, 8, 128, 512

    # 1. extract_draft_proposal_hidden & pack_context_taps
    hidden_in = torch.randn(bs, width, hidden, dtype=torch.bfloat16, device=device)
    prop_out = torch.empty(
        (bs * (width - 1), hidden), dtype=torch.bfloat16, device=device
    )
    assert torch.equal(
        ops.extract_draft_proposal_hidden_npu(hidden_in, out=prop_out),
        hidden_in[:, 1:, :].reshape(-1, hidden),
    )
    planes = torch.randn(4, 32, 256, dtype=torch.bfloat16, device=device)
    taps_out = torch.empty((24, 1024), dtype=torch.bfloat16, device=device)
    ops.pack_context_taps_npu(planes, taps_out, 24)
    assert torch.equal(taps_out, planes[:, :24, :].permute(1, 0, 2).reshape(24, -1))

    # 2. dflash_embed_and_init_residual (full & sharded) & scatter_anchor & write_spec_candidates_drafted
    weight = torch.randn(vocab + 1, hidden, dtype=torch.bfloat16, device=device)
    mask_partial = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    block_ids = torch.tensor(
        [
            [-1 if b == 0 else (b * 17) % (vocab + 5), 1, 2, 3, 4, 5, 6, 7]
            for b in range(bs)
        ],
        dtype=torch.int32,
        device=device,
    )
    embeds = torch.full((bs * width, hidden), 42.0, dtype=torch.bfloat16, device=device)
    residual = torch.full(
        (bs * width, hidden), 9.0, dtype=torch.bfloat16, device=device
    )
    ops.dflash_embed_and_init_residual_npu(
        block_ids[:, 0],
        weight,
        mask_partial,
        embeds,
        residual,
        vocab,
        width,
        zero_anchor=zero_anchor,
    )
    ref_e = torch.empty_like(embeds.cpu())
    ref_r = torch.ones_like(residual.cpu())
    ops.dflash_embed_and_init_residual_npu(
        block_ids[:, 0].cpu(),
        weight.cpu(),
        mask_partial.cpu(),
        ref_e,
        ref_r,
        vocab,
        width,
        zero_anchor=zero_anchor,
    )
    assert torch.equal(embeds.cpu(), ref_e) and bool((residual == 0).all().item())

    # Sharded vocab range [vocab_start, vocab_end) lookup.
    shard_w = torch.randn(64, hidden, dtype=torch.bfloat16, device=device)
    shard_ids = torch.tensor([5, 64, 72, 130], dtype=torch.int32, device=device)
    shard_e = torch.empty_like(embeds)
    shard_r = torch.ones_like(residual)
    ops.dflash_embed_and_init_residual_npu(
        shard_ids,
        shard_w,
        mask_partial,
        shard_e,
        shard_r,
        vocab,
        width,
        zero_anchor=zero_anchor,
        vocab_start=64,
        vocab_end=128,
    )
    ref_se = torch.empty_like(shard_e.cpu())
    ref_sr = torch.ones_like(shard_r.cpu())
    ops.dflash_embed_and_init_residual_npu(
        shard_ids.cpu(),
        shard_w.cpu(),
        mask_partial.cpu(),
        ref_se,
        ref_sr,
        vocab,
        width,
        zero_anchor=zero_anchor,
        vocab_start=64,
        vocab_end=128,
    )
    assert torch.equal(shard_e.cpu(), ref_se) and bool((shard_r == 0).all().item())

    anchor_emb = torch.randn(bs, hidden, dtype=torch.bfloat16, device=device)
    ops.dflash_scatter_anchor_embed_and_init_residual_npu(
        anchor_emb, mask_partial, embeds, residual, width
    )
    view = embeds.view(bs, width, hidden)
    assert torch.equal(view[:, 0], anchor_emb) and torch.equal(
        view[:, 1], mask_partial.expand(bs, hidden)
    )

    fut = torch.full((16, width), -1, dtype=torch.int32, device=device)
    ready = torch.zeros(16, dtype=torch.bool, device=device)
    idx = torch.tensor([1, 4, 7, 11], dtype=torch.int64, device=device)
    ops.write_spec_candidates_drafted_npu(fut, ready, idx, block_ids)
    assert torch.equal(fut[idx], block_ids) and bool(ready[idx].all().item())


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_npu_graph_packed_argmax_and_kv_scatter_parity() -> None:
    ops = _dflash_ops()
    from tokenspeed.runtime.execution.drafter._dflash_fused_kv import (
        _get_kv_buffer_ptrs,
        forget_kv_buffer_ptrs,
    )

    device = torch.device("npu", 0)
    bs, num_steps, shard_vocab, tp_size = 4, 7, 20480, 8
    torch.manual_seed(99)
    shards = [
        torch.randn(bs * num_steps, shard_vocab, dtype=torch.bfloat16, device=device)
        for _ in range(tp_size)
    ]
    starts = [r * shard_vocab for r in range(tp_size)]
    block_ids = torch.randint(0, 1000, (bs, 8), dtype=torch.int32, device=device)
    indices = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device=device)
    local_packed = torch.empty((bs * num_steps,), dtype=torch.int64, device=device)
    gathered = torch.empty((tp_size, bs * num_steps), dtype=torch.int64, device=device)

    def run_once(nxt, fut, rdy):
        for r in range(tp_size):
            ops.draft_local_argmax_pack_npu(shards[r], starts[r], out=local_packed)
            gathered[r].copy_(local_packed)
        ops.draft_reduce_and_publish_npu(
            gathered,
            block_ids,
            nxt,
            indices=indices,
            future_input_map=fut,
            spec_candidates_ready=rdy,
        )

    next_e, next_g = torch.empty(
        (bs, 8), dtype=torch.int32, device=device
    ), torch.empty((bs, 8), dtype=torch.int32, device=device)
    fut_e, fut_g = torch.zeros((16, 8), dtype=torch.int32, device=device), torch.zeros(
        (16, 8), dtype=torch.int32, device=device
    )
    rdy_e, rdy_g = torch.zeros(16, dtype=torch.bool, device=device), torch.zeros(
        16, dtype=torch.bool, device=device
    )
    run_once(next_e, fut_e, rdy_e)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run_once(next_g, fut_g, rdy_g)
    graph.replay()
    torch.npu.synchronize()
    assert torch.equal(next_g.cpu(), next_e.cpu()) and torch.equal(
        fut_g.cpu(), fut_e.cpu()
    )

    # DFlash KV scatter parity (7-step binary tree RMSNorm + NEOX RoPE + scatter).
    torch.manual_seed(123)
    total_ctx, n_layers, num_kv_heads, head_dim, pages, page_size = (
        32,
        6,
        4,
        128,
        16,
        128,
    )
    kv_size = num_kv_heads * head_dim
    proj = torch.randn(
        total_ctx, n_layers, 2 * kv_size, dtype=torch.bfloat16, device=device
    )
    w = torch.randn(n_layers, head_dim, dtype=torch.bfloat16, device=device)
    eps = torch.full((n_layers,), 1e-6, dtype=torch.float32, device=device)
    cos_sin = torch.randn(512, head_dim, dtype=torch.float32, device=device)
    pos = torch.randint(0, 512, (total_ctx,), dtype=torch.int64, device=device)
    locs = torch.randperm(pages * page_size, dtype=torch.int64, device=device)[
        :total_ctx
    ]

    k_buf = [
        torch.zeros(
            (pages, page_size, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in range(n_layers)
    ]
    v_buf = [torch.zeros_like(t) for t in k_buf]
    forget_kv_buffer_ptrs()
    kp, vp, geom = _get_kv_buffer_ptrs(k_buf, v_buf)
    ops.dflash_kv_scatter_npu(
        proj,
        w,
        eps,
        cos_sin,
        pos,
        locs,
        kp,
        vp,
        geom,
        num_kv_heads,
        head_dim,
        head_dim,
        k_buf[0].dtype,
    )
    torch.npu.synchronize()

    proj_c, w_c, cs_c = proj.cpu(), w.cpu().float(), cos_sin.cpu().float()
    total_1ulp = 0
    for i in range(total_ctx):
        slot, p = int(locs[i]), int(pos[i])
        pg, row = slot // page_size, slot % page_size
        cos, sin = cs_c[p, :64].unsqueeze(0), cs_c[p, 64:128].unsqueeze(0)
        for lid in range(n_layers):
            k_raw = proj_c[i, lid, :kv_size].view(num_kv_heads, head_dim).float()
            v_raw = proj_c[i, lid, kv_size : 2 * kv_size].view(num_kv_heads, head_dim)
            assert torch.equal(v_buf[lid][pg, row].cpu(), v_raw)
            s = k_raw * k_raw
            for step in (64, 32, 16, 8, 4, 2, 1):
                s = s[:, :step] + s[:, step : 2 * step]
            inv_rms = 1.0 / torch.sqrt(s * (1.0 / head_dim) + 1e-6)
            kn = (k_raw * inv_rms) * w_c[lid].unsqueeze(0)
            k0, k1 = kn[:, :64].clone(), kn[:, 64:].clone()
            kn[:, :64], kn[:, 64:] = k0 * cos - k1 * sin, k1 * cos + k0 * sin
            got_k = k_buf[lid][pg, row].cpu()
            exp_k = kn.to(torch.bfloat16)
            ulp_diff = (
                got_k.view(torch.uint16).to(torch.int32)
                - exp_k.view(torch.uint16).to(torch.int32)
            ).abs()
            assert int(ulp_diff.max().item()) <= 1
            total_1ulp += int((ulp_diff == 1).sum().item())
    # Allow at most rare 1-BF16-ULP flips when FP32 Div(1, Sqrt) lands on an exact 0x8000 tie.
    assert total_1ulp <= 4


def test_supports_dflash_kv_scatter_npu_contract(monkeypatch) -> None:
    ops = _dflash_ops()
    assert ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=128,
    )
    assert ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.float16,
        cache_dtype=torch.float16,
        head_dim=512,
        rotary_dim=0,
    )
    monkeypatch.setattr(ops, "_resolve_custom_op", lambda _name: None)
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=128,
        require_op=True,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.float16,
        head_dim=128,
        rotary_dim=128,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.float32,
        cache_dtype=torch.float32,
        head_dim=128,
        rotary_dim=128,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=514,
        rotary_dim=128,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=130,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=-2,
    )
    assert not ops.supports_dflash_kv_scatter_npu(
        kv_dtype=torch.bfloat16,
        cache_dtype=torch.bfloat16,
        head_dim=128,
        rotary_dim=63,
    )


def test_write_spec_candidates_drafted_falls_back_when_custom_op_absent(
    monkeypatch,
) -> None:
    ops = _dflash_ops()
    device = "npu" if _HAS_NPU else "cpu"
    monkeypatch.setattr(ops, "_resolve_custom_op", lambda _name: None)
    fut = torch.full((8, 4), -1, dtype=torch.int32, device=device)
    ready = torch.zeros(8, dtype=torch.bool, device=device)
    idx = torch.tensor([1, 5], dtype=torch.int64, device=device)
    toks = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32, device=device
    )
    ops.write_spec_candidates_drafted_npu(fut, ready, idx, toks)
    assert torch.equal(fut[idx].cpu(), toks.cpu())
    assert bool(ready[idx].all().item())
    assert int(ready.sum().item()) == 2
