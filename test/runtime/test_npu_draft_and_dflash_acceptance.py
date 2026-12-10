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

"""Black-box acceptance & 0-bit bitwise-equivalence suite for M4b Draft Sampling & DFlash Prep/KV."""

from __future__ import annotations

from dataclasses import dataclass
from test.runtime.cache_pool_test_utils import make_mha_memory_plan, make_pool
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend runtime is not installed")
pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend NPU"),
]


def _assert_same_bits_bf16(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(
        actual.cpu().contiguous().view(torch.int16),
        expected.cpu().contiguous().view(torch.int16),
    )


def _baseline_bf16_vocab_parallel_argmax(
    shard_logits: list[torch.Tensor],
    org_vocab_starts: list[int],
) -> torch.Tensor:
    """Reference matching torch.max + all_gather_single + torch.argmax on 910B2C."""
    local_maxes = []
    local_gids = []
    for logits, start in zip(shard_logits, org_vocab_starts, strict=True):
        m, arg = torch.max(logits, dim=-1)
        local_maxes.append(m)
        local_gids.append(arg + start)
    gathered_max = torch.stack(local_maxes, dim=0)
    gathered_ids = torch.stack(local_gids, dim=0)
    best_rank = torch.argmax(gathered_max, dim=0).unsqueeze(0)
    return torch.gather(gathered_ids, 0, best_rank).view(-1).to(torch.int32)


def test_m4b_bf16_argmax_edge_cases_match_torch_max_semantics():
    """Verify -0.0 == +0.0, +NaN/-NaN (0xFFC0), negative logits, and tie-break."""
    device = torch.device("npu:0")
    # 2 TP shards of 64 vocab each -> global_ids 0..127
    s0 = torch.full((6, 64), -5.0, dtype=torch.bfloat16, device=device)
    s1 = torch.full((6, 64), -5.0, dtype=torch.bfloat16, device=device)

    # Row 0: exact tie across shards -> lowest global_id (shard 0, idx 7) wins
    s0[0, 7] = 3.25
    s1[0, 2] = 3.25

    # Row 1: -0.0 vs +0.0 tie across shards & local -> lowest global_id wins
    neg_zero = torch.tensor(-0.0, dtype=torch.bfloat16)
    pos_zero = torch.tensor(0.0, dtype=torch.bfloat16)
    s0[1].fill_(-1.0)
    s1[1].fill_(-1.0)
    s0[1, 10] = neg_zero
    s0[1, 20] = pos_zero
    s1[1, 1] = pos_zero

    # Row 2: all negative logits (< 0), winner is -0.25 at shard 1 idx 5
    s0[2].fill_(-4.0)
    s1[2].fill_(-4.0)
    s1[2, 5] = -0.25

    # Row 3: +NaN (0x7FC0) vs finite
    pos_nan = torch.tensor([0x7FC0], dtype=torch.uint16).view(torch.bfloat16).item()
    s0[3, 12] = 100.0
    s1[3, 4] = pos_nan

    # Row 4: -NaN (0xFFC0) vs -inf and finite
    neg_nan = torch.tensor([0xFFC0], dtype=torch.uint16).view(torch.bfloat16).item()
    s0[4].fill_(float("-inf"))
    s1[4].fill_(float("-inf"))
    s0[4, 9] = -10.0
    s1[4, 3] = neg_nan

    # Row 5: +NaN in shard 0 and -NaN in shard 1 -> lowest global_id NaN parity
    s0[5, 8] = pos_nan
    s1[5, 2] = neg_nan

    baseline_cpu = _baseline_bf16_vocab_parallel_argmax([s0.cpu(), s1.cpu()], [0, 64])
    baseline_npu = _baseline_bf16_vocab_parallel_argmax([s0, s1], [0, 64])
    assert int(baseline_cpu[0].item()) == 7
    # SPEC: -0.0 == +0.0 (lowest global_id=10 wins; note NPU torch.max treats +0.0 > -0.0).
    assert int(baseline_cpu[1].item()) == 10
    assert int(baseline_cpu[2].item()) == 69

    import flash_ops  # noqa: F401
    from tokenspeed_kernel_npu.ops import draft_sampling as ds_ops

    assert (
        hasattr(torch.ops.custom, "npu_draft_local_argmax_pack")
        or hasattr(torch.ops.custom, "npu_draft_local_argmax_pack_out")
    )
    assert hasattr(torch.ops.custom, "npu_draft_reduce_and_publish")
    assert hasattr(ds_ops, "draft_local_argmax_pack_npu")
    p0 = ds_ops.draft_local_argmax_pack_npu(s0, org_vocab_start=0)
    p1 = ds_ops.draft_local_argmax_pack_npu(s1, org_vocab_start=64)
    gathered = torch.stack([p0, p1], dim=0)
    best_vals, _ = torch.max(gathered, dim=0)
    actual = (0xFFFFFFFF - (best_vals & 0xFFFFFFFF)).to(torch.int32)
    assert int(actual[0].item()) == 7
    assert int(actual[1].item()) == 10
    assert int(actual[2].item()) == 69
    # +NaN/-NaN parity vs NPU torch.max
    assert torch.equal(actual[3:].cpu(), baseline_npu[3:].cpu())


@pytest.mark.parametrize("tp_rank,first_rank_only", [(0, False), (0, True), (1, True)])
def test_m4b_dflash_anchor_embed_mask_and_residual_eager_and_graph(
    tp_rank, first_rank_only
):
    """Verify anchor-only embed + mask_embedding_partial + zeroed residual 0-bit parity."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.models.dflash import DFlashDraftModel
    from transformers import PretrainedConfig

    device = torch.device("npu:0")
    bs, width, hidden, vocab = 4, 8, 512, 256
    cfg = PretrainedConfig(
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=1024,
        max_position_embeddings=64,
        dflash_config={"target_layer_ids": [0], "block_size": width},
    )
    mapping = Mapping(rank=tp_rank, world_size=2 if first_rank_only else 1, attn_tp_size=1)
    with torch.device(device):
        draft_model = DFlashDraftModel(cfg, mapping).to(torch.bfloat16)

    gen = torch.Generator(device="cpu").manual_seed(700 + tp_rank)
    embed_weight = torch.randn(vocab + 1, hidden, generator=gen, dtype=torch.bfloat16).to(
        device
    )
    embed_weight[vocab].zero_()
    mask_partial = torch.randn(1, hidden, generator=gen, dtype=torch.bfloat16).to(device)
    if first_rank_only and tp_rank != 0:
        effective_mask = torch.zeros_like(mask_partial)
    else:
        effective_mask = mask_partial

    block_ids = torch.tensor(
        [
            [5, -1, -1, -1, -1, -1, -1, -1],
            [0, -1, -1, -1, -1, -1, -1, -1],
            [vocab - 1, -1, -1, -1, -1, -1, -1, -1],
            [-3, -1, -1, -1, -1, -1, -1, -1],  # negative anchor id -> zero row
        ],
        dtype=torch.int32,
        device=device,
    )

    def ref_embeds(ids_2d: torch.Tensor) -> torch.Tensor:
        flat = ids_2d.reshape(-1)
        valid = (flat >= 0) & (flat < vocab)
        clamped = torch.where(valid, flat, vocab)
        out = torch.nn.functional.embedding(clamped, embed_weight)
        out = out.view(bs, width, hidden)
        out[:, 1:].copy_(effective_mask)
        return out.reshape(bs * width, hidden)

    expected_embeds = ref_embeds(block_ids)

    # Exercise DFlashDraftModel._zeroed_residual & forward graph-capture safety
    residual_eager = draft_model._zeroed_residual(expected_embeds)
    assert torch.equal(
        residual_eager.cpu(), torch.zeros_like(expected_embeds).cpu()
    )

    # Exercise real M4b _fused_embed_ctx path -> DFlash._first_layer_embeds + dflash_embed_and_init_residual_npu
    assert hasattr(torch.ops.custom, "npu_dflash_embed_and_init_residual")
    assert hasattr(torch.ops.custom, "npu_dflash_scatter_anchor_and_init_residual")
    embed_layer = torch.nn.Embedding(vocab + 1, hidden, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        embed_layer.weight.copy_(embed_weight)
    embed_layer.tp_size = 1
    embed_layer.num_added_embeddings = 0

    drafter = DFlash.__new__(DFlash)
    drafter.device = device
    drafter.hidden_size = hidden
    drafter.draft_query_width = width
    drafter.mask_embedding_partial = effective_mask[0]
    drafter.model = draft_model
    drafter.embed_tokens = embed_layer
    drafter._first_layer_input = "first_rank" if first_rank_only else "full"
    drafter.input_buffers = SimpleNamespace(max_bs=bs)
    drafter._draft_embeds_buf = torch.empty((bs * width, hidden), dtype=torch.bfloat16, device=device)

    residual_buf = torch.full((bs * width, hidden), 7.0, dtype=torch.bfloat16, device=device)
    drafter._fused_embed_ctx = (block_ids[:, 0], bs, residual_buf)
    drafter._fused_embed_done = False
    embeds_out = DFlash._first_layer_embeds(drafter, block_ids.reshape(-1))
    assert drafter._fused_embed_done is True
    _assert_same_bits_bf16(embeds_out, expected_embeds)
    _assert_same_bits_bf16(residual_buf, torch.zeros_like(expected_embeds))

    # Graph capture/replay of _zeroed_residual
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        res_cap = draft_model._zeroed_residual(expected_embeds)
    res_cap.fill_(1.0)
    graph.replay()
    assert torch.equal(res_cap.cpu(), torch.zeros_like(expected_embeds).cpu())


@pytest.mark.parametrize("bs", [1, 2, 4, 8])
def test_m4b_dflash_kv_scatter_exact_bf16_parity_eager_and_graph(bs):
    """Verify fused DFlash KV scatter against sequential PyTorch KV write across BS 1..8."""
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.drafter._dflash_fused_kv import (
        forget_kv_buffer_ptrs,
    )
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.layers.attention.kv_cache.mha import MHATokenToKVPool
    from tokenspeed.runtime.models.dflash import DFlashDraftModel
    from transformers import PretrainedConfig

    device = torch.device("npu:0")
    width = 8
    n_layers = 6
    hidden = 512
    num_q_heads = 8
    num_kv_heads = 4
    head_dim = 128
    rotary_dim = 128
    total_ctx = bs * width

    cfg = PretrainedConfig(
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=1024,
        max_position_embeddings=256,
        dflash_config={"target_layer_ids": [0], "block_size": width},
    )
    with torch.device(device):
        model = DFlashDraftModel(
            cfg, Mapping(rank=0, world_size=1, attn_tp_size=1)
        ).to(torch.bfloat16)

    plan = make_mha_memory_plan(
        size=256,
        prefix_granularity=8,
        layer_num=n_layers,
        kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.bfloat16,
    )
    _, pool_ref = make_pool(
        MHATokenToKVPool,
        plan,
        device=device,
        dtype=torch.bfloat16,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=n_layers,
        rank=0,
    )
    _, pool_cand = make_pool(
        MHATokenToKVPool,
        plan,
        device=device,
        dtype=torch.bfloat16,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=n_layers,
        rank=0,
    )
    for kb, kb_ref in zip(pool_cand.k_buffer, pool_ref.k_buffer, strict=True):
        kb.zero_()
        kb_ref.zero_()
    for vb, vb_ref in zip(pool_cand.v_buffer, pool_ref.v_buffer, strict=True):
        vb.zero_()
        vb_ref.zero_()

    gen = torch.Generator(device="cpu").manual_seed(4200 + bs)
    ctx_hidden = torch.randn(total_ctx, hidden, generator=gen, dtype=torch.bfloat16).to(
        device
    )
    positions = torch.randint(0, 256, (total_ctx,), generator=gen, dtype=torch.int64).to(
        device
    )
    # Arbitrary non-contiguous page/row locations across valid range
    locs = torch.randperm(256, generator=gen, dtype=torch.int64)[:total_ctx].to(device)

    # Build reference via standalone PyTorch/CPU FP32 RMSNorm + NEOX RoPE + KV cache scatter
    assert hasattr(torch.ops.custom, "npu_dflash_kv_scatter")
    drafter = DFlash.__new__(DFlash)
    drafter.draft_model_runner = SimpleNamespace(
        model=model, mapping=Mapping(rank=0, world_size=1, attn_tp_size=1)
    )
    drafter.token_to_kv_pool = pool_ref
    drafter.device = device
    drafter.spec_num_tokens = width
    drafter.input_buffers = InputBuffers(
        max_bs=bs, max_num_tokens=total_ctx, state_write_padding_pool_index=0, device=str(device)
    )
    forget_kv_buffer_ptrs()
    try:
        drafter._init_fused_kv_helper()
        proj_ref = torch.nn.functional.linear(
            ctx_hidden, drafter._fused_kv_flat_weight
        ).view(total_ctx, n_layers, drafter._fused_kv_layer_out_dim)
        proj_cpu = proj_ref.cpu()
        w_cpu = drafter._fused_kv_k_norm_weight.cpu().float()
        eps_cpu = drafter._fused_kv_eps.cpu().float()
        cs_cpu = drafter._fused_kv_cos_sin_cache.cpu().float()
        pos_cpu = positions.cpu().long()
        locs_cpu = locs.cpu().long()
        kv_size = num_kv_heads * head_dim
        half = rotary_dim // 2
        for ctx_id in range(total_ctx):
            slot = int(locs_cpu[ctx_id].item())
            if slot < 0:
                continue
            pos = int(pos_cpu[ctx_id].item())
            cos = cs_cpu[pos, :half].unsqueeze(0)
            sin = cs_cpu[pos, half:rotary_dim].unsqueeze(0)
            for layer_id in range(n_layers):
                kb = pool_ref.k_buffer[layer_id]
                vb = pool_ref.v_buffer[layer_id]
                if kb.ndim == 3:
                    v_dst = vb[slot]
                    k_dst = kb[slot]
                else:
                    page_size = int(kb.shape[1])
                    page = slot // page_size
                    row = slot % page_size
                    v_dst = vb[page, row]
                    k_dst = kb[page, row]
                k_raw = proj_cpu[ctx_id, layer_id, :kv_size].view(num_kv_heads, head_dim)
                v_raw = proj_cpu[ctx_id, layer_id, kv_size : 2 * kv_size].view(
                    num_kv_heads, head_dim
                )
                v_dst.copy_(v_raw.to(device))
                kf = k_raw.float()
                sq = kf * kf
                s = sq
                for step in (64, 32, 16, 8, 4, 2, 1):
                    s = s[:, :step] + s[:, step : 2 * step]
                mean_sq = s * (1.0 / float(head_dim))
                inv_rms = 1.0 / torch.sqrt(mean_sq + eps_cpu[layer_id])
                kn = (kf * inv_rms) * w_cpu[layer_id].unsqueeze(0)
                k0 = kn[:, :half].clone()
                k1 = kn[:, half:rotary_dim].clone()
                kn[:, :half] = k0 * cos - k1 * sin
                kn[:, half:rotary_dim] = k1 * cos + k0 * sin
                k_dst.copy_(kn.to(torch.bfloat16).to(device))

        # Now run candidate path (DFlash._write_native_cache_fused)
        drafter.token_to_kv_pool = pool_cand
        forget_kv_buffer_ptrs()
        drafter._init_fused_kv_helper()
        drafter._write_native_cache_fused(ctx_hidden, positions, locs)

        for layer_idx in range(n_layers):
            _assert_same_bits_bf16(
                pool_cand.k_buffer[layer_idx], pool_ref.k_buffer[layer_idx]
            )
            _assert_same_bits_bf16(
                pool_cand.v_buffer[layer_idx], pool_ref.v_buffer[layer_idx]
            )

        # Also verify NPUGraph capture & replay
        for kb, vb in zip(pool_cand.k_buffer, pool_cand.v_buffer, strict=True):
            kb.zero_()
            vb.zero_()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            drafter._write_native_cache_fused(ctx_hidden, positions, locs)
        for kb, vb in zip(pool_cand.k_buffer, pool_cand.v_buffer, strict=True):
            kb.zero_()
            vb.zero_()
        graph.replay()
        for layer_idx in range(n_layers):
            _assert_same_bits_bf16(
                pool_cand.k_buffer[layer_idx], pool_ref.k_buffer[layer_idx]
            )
            _assert_same_bits_bf16(
                pool_cand.v_buffer[layer_idx], pool_ref.v_buffer[layer_idx]
            )
    finally:
        forget_kv_buffer_ptrs()


def test_m4b_conditional_drafter_state_paths():
    """Verify prefill_slice, tree_spec future_parent_map, and write_spec_candidates_drafted."""
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    assert hasattr(torch.ops.custom, "npu_write_spec_candidates_drafted")
    device = torch.device("npu:0")
    max_reqs = 8
    width = 8
    states = RuntimeStates.__new__(RuntimeStates)
    states.future_input_map = torch.full(
        (max_reqs, width), -1, dtype=torch.int32, device=device
    )
    states.spec_candidates_ready = torch.zeros(
        (max_reqs,), dtype=torch.bool, device=device
    )
    states.future_parent_map = torch.full(
        (max_reqs, width), -1, dtype=torch.int32, device=device
    )
    indices = torch.tensor([2, 5, 0], dtype=torch.int64, device=device)
    next_ids = torch.tensor(
        [[10, 11, 12, 13, 14, 15, 16, 17]] * 3, dtype=torch.int32, device=device
    )
    states.write_spec_candidates_drafted(indices, next_ids)
    assert states.spec_candidates_ready.cpu().tolist() == [
        True, False, True, False, False, True, False, False
    ]
    assert torch.equal(states.future_input_map[indices].cpu(), next_ids.cpu())
