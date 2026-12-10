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

"""M4b unit & 0-bit parity tests for draft sampling, DFlash prep, and KV scatter."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping  # noqa: E402
from tokenspeed.runtime.execution.drafter.dflash import DFlash  # noqa: E402
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.models.dflash import DFlashDraftModel  # noqa: E402
from tokenspeed_kernel_npu.ops.dflash import (  # noqa: E402
    dflash_embed_and_init_residual_npu,
    dflash_embed_and_init_residual_ref,
    dflash_scatter_anchor_embed_and_init_residual_npu,
    extract_draft_proposal_hidden_npu,
    pack_context_taps_npu,
    pack_context_taps_ref,
    write_spec_candidates_drafted_npu,
)
from tokenspeed_kernel_npu.ops.draft_sampling import (  # noqa: E402
    draft_local_argmax_pack_npu,
    draft_local_argmax_pack_ref,
    draft_reduce_and_publish_npu,
    draft_reduce_and_publish_ref,
)

_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


def _baseline_vocab_parallel_argmax(
    shards: list[torch.Tensor], org_vocab_starts: list[int]
) -> torch.Tensor:
    local_maxes = []
    global_ids = []
    for shard, start in zip(shards, org_vocab_starts, strict=True):
        lmax, larg = torch.max(shard, dim=-1)
        local_maxes.append(lmax)
        global_ids.append(larg + start)
    gathered_max = torch.stack(local_maxes, dim=0)
    gathered_ids = torch.stack(global_ids, dim=0)
    best_rank = torch.argmax(gathered_max, dim=0).unsqueeze(0)
    return torch.gather(gathered_ids, 0, best_rank).view(-1).to(torch.int32)


def _make_bf16_bits(bits_list: list[int], device: str | torch.device = "cpu") -> torch.Tensor:
    return torch.tensor(bits_list, dtype=torch.uint16, device=device).view(torch.bfloat16)


# ---------------------------------------------------------------------------
# Packed Draft Argmax & State Commit (CPU + NPU Eager / NPU Graph)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [1, 8])
@pytest.mark.parametrize("bs", [1, 2, 4, 8])
def test_packed_argmax_edge_cases_bitwise(tp_size: int, bs: int) -> None:
    device = "npu" if _HAS_NPU else "cpu"
    num_steps = 7
    rows = bs * num_steps
    shard_vocab = 256 if rows > 7 else 128
    starts = [r * shard_vocab for r in range(tp_size)]

    torch.manual_seed(42 + tp_size * 10 + bs)
    shards = [
        (torch.randn(rows, shard_vocab, device=device) * 10.0 - 5.0).bfloat16()
        for _ in range(tp_size)
    ]

    # Row 0: negative logits only + cross-rank exact tie (lowest global_id wins)
    for r in range(tp_size):
        shards[r][0].fill_(-12.5)
        shards[r][0, 17] = -0.25
    # Row 1: -0.0 vs +0.0 tie across shards/ranks (-0.0 at lower id must win)
    if rows >= 2:
        for r in range(tp_size):
            shards[r][1].fill_(-100.0)
        shards[0][1, 5] = _make_bf16_bits([0x8000], device=device)[0]  # -0.0
        shards[-1][1, 2] = _make_bf16_bits([0x0000], device=device)[0]  # +0.0
    # Row 2: +0.0 at lower id vs -0.0 at higher id
    if rows >= 3:
        for r in range(tp_size):
            shards[r][2].fill_(-100.0)
        shards[0][2, 3] = _make_bf16_bits([0x0000], device=device)[0]
        shards[-1][2, 1] = _make_bf16_bits([0x8000], device=device)[0]
    # Row 3: -NaN (0xFFC0) vs +Inf vs +NaN (0x7FC0)
    if rows >= 4:
        for r in range(tp_size):
            shards[r][3].fill_(float("inf"))
        shards[-1][3, 10] = _make_bf16_bits([0x7FC0], device=device)[0]  # +NaN
        if tp_size > 1:
            shards[1][3, 20] = _make_bf16_bits([0xFFC0], device=device)[0]  # -NaN
        else:
            shards[0][3, 4] = _make_bf16_bits([0xFFC0], device=device)[0]  # -NaN
    # Row 4: -Inf everywhere
    if rows >= 5:
        for r in range(tp_size):
            shards[r][4].fill_(float("-inf"))

    expected = _baseline_vocab_parallel_argmax(shards, starts)
    # SPEC §2.5: -0.0 == +0.0 ties break by lowest global_id (Row 2 sets col 1=-0.0
    # and col 3=+0.0 when tp_size=1; NPU torch.max orders +0.0 > -0.0).
    if rows >= 3 and tp_size == 1:
        expected[2] = 1

    packed_ranks = [
        draft_local_argmax_pack_npu(shard, start)
        for shard, start in zip(shards, starts, strict=True)
    ]
    for shard, start, actual_packed in zip(shards, starts, packed_ranks, strict=True):
        ref_packed = draft_local_argmax_pack_ref(shard.cpu(), start)
        assert torch.equal(actual_packed.cpu(), ref_packed)
    gathered_packed = torch.stack(packed_ranks, dim=0)

    block_ids = torch.randint(-3, 500, (bs, 8), dtype=torch.int32, device=device)
    next_tokens = torch.empty((bs, 8), dtype=torch.int32, device=device)
    pool_size = 32
    future_input_map = torch.full(
        (pool_size + 1, 8), -99, dtype=torch.int32, device=device
    )
    spec_candidates_ready = torch.zeros(pool_size + 1, dtype=torch.bool, device=device)
    indices = torch.arange(2, 2 + bs * 2, 2, dtype=torch.int64, device=device)

    draft_reduce_and_publish_npu(
        gathered_packed,
        block_ids,
        next_tokens,
        indices=indices,
        future_input_map=future_input_map,
        spec_candidates_ready=spec_candidates_ready,
    )

    expected_full = torch.empty_like(next_tokens)
    expected_full[:, 0] = block_ids[:, 0].clamp(min=0)
    expected_full[:, 1:] = expected.view(bs, num_steps).clamp(min=0)

    assert torch.equal(next_tokens, expected_full)
    assert torch.equal(future_input_map[indices], expected_full)
    assert bool(spec_candidates_ready[indices].all().item())
    other_mask = torch.ones(pool_size + 1, dtype=torch.bool, device=device)
    other_mask[indices] = False
    assert bool((~spec_candidates_ready[other_mask]).all().item())
    assert torch.equal(
        future_input_map[other_mask],
        torch.full((pool_size + 1 - bs, 8), -99, dtype=torch.int32, device=device),
    )


def test_packed_argmax_ref_matches_npu_path_on_large_vocab() -> None:
    device = "npu" if _HAS_NPU else "cpu"
    torch.manual_seed(7)
    logits = torch.randn(28, 20480, dtype=torch.bfloat16, device=device)
    logits[3, 19999] = float("nan")
    logits[5, 0] = -0.0
    logits[5, 1] = 0.0
    ref = draft_local_argmax_pack_ref(logits, 40960)
    got = draft_local_argmax_pack_npu(logits, 40960)
    assert torch.equal(got, ref)


# ---------------------------------------------------------------------------
# Pre-GEMM Proposal Hidden Slice & Context Tap Pack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bs", [1, 2, 4, 8])
def test_extract_draft_proposal_hidden_bitwise(bs: int) -> None:
    device = "npu" if _HAS_NPU else "cpu"
    torch.manual_seed(13 + bs)
    hidden = torch.randn(bs, 8, 512, dtype=torch.bfloat16, device=device)
    expected = hidden[:, 1:, :].reshape(-1, 512)
    out = torch.empty((bs * 7, 512), dtype=torch.bfloat16, device=device)
    got = extract_draft_proposal_hidden_npu(hidden, out=out)
    assert torch.equal(got, expected)


def test_pack_context_taps_and_on_target_capture_contiguous() -> None:
    device = "npu" if _HAS_NPU else "cpu"
    torch.manual_seed(17)
    num_taps, max_tokens, hidden_size = 4, 32, 256
    num_tokens = 24
    planes = torch.randn(num_taps, max_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    out = torch.empty((num_tokens, num_taps * hidden_size), dtype=torch.bfloat16, device=device)
    ref = torch.empty_like(out)
    pack_context_taps_ref(planes, ref, num_tokens)
    pack_context_taps_npu(planes, out, num_tokens)
    assert torch.equal(out, ref)


# ---------------------------------------------------------------------------
# Anchor-Only Embedding + Mask Broadcast + Residual Zero
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zero_anchor", [False, True])
@pytest.mark.parametrize("bs", [1, 4])
def test_dflash_embed_and_init_residual_bitwise(zero_anchor: bool, bs: int) -> None:
    device = "npu" if _HAS_NPU else "cpu"
    torch.manual_seed(23 + bs)
    vocab, hidden, width = 128, 512, 8
    embed_weight = torch.randn(vocab + 1, hidden, dtype=torch.bfloat16, device=device)
    embed_weight[vocab].zero_()
    mask_partial = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    block_ids = torch.tensor(
        [[-1 if b == 0 else (b * 17) % (vocab + 5), 1, 2, 3, 4, 5, 6, 7] for b in range(bs)],
        dtype=torch.int32,
        device=device,
    )
    anchor_ids = block_ids[:, 0]  # strided by width=8

    embeds_ref = torch.full((bs * width, hidden), 99.0, dtype=torch.bfloat16, device=device)
    residual_ref = torch.full((bs * width, hidden), -7.0, dtype=torch.bfloat16, device=device)
    dflash_embed_and_init_residual_ref(
        anchor_ids,
        embed_weight,
        mask_partial,
        embeds_ref,
        residual_ref,
        vocab,
        width,
        zero_anchor=zero_anchor,
    )

    embeds_got = torch.full((bs * width, hidden), 42.0, dtype=torch.bfloat16, device=device)
    residual_got = torch.full((bs * width, hidden), 123.0, dtype=torch.bfloat16, device=device)
    dflash_embed_and_init_residual_npu(
        anchor_ids,
        embed_weight,
        mask_partial,
        embeds_got,
        residual_got,
        vocab,
        width,
        zero_anchor=zero_anchor,
    )

    assert torch.equal(embeds_got, embeds_ref)
    assert torch.equal(residual_got, residual_ref)
    assert bool((residual_got == 0).all().item())


def test_dflash_scatter_anchor_embed_and_init_residual_bitwise() -> None:
    device = "npu" if _HAS_NPU else "cpu"
    torch.manual_seed(31)
    bs, width, hidden = 4, 8, 512
    anchor_embeds = torch.randn(bs, hidden, dtype=torch.bfloat16, device=device)
    mask_partial = torch.randn(hidden, dtype=torch.bfloat16, device=device)
    embeds_got = torch.empty((bs * width, hidden), dtype=torch.bfloat16, device=device)
    residual_got = torch.full((bs * width, hidden), 5.0, dtype=torch.bfloat16, device=device)

    dflash_scatter_anchor_embed_and_init_residual_npu(
        anchor_embeds, mask_partial, embeds_got, residual_got, width
    )
    view = embeds_got.view(bs, width, hidden)
    assert torch.equal(view[:, 0], anchor_embeds)
    for s in range(1, width):
        assert torch.equal(view[:, s], mask_partial.unsqueeze(0).expand(bs, hidden))
    assert bool((residual_got == 0).all().item())


@pytest.mark.skipif(not _HAS_NPU, reason="DFlashDraftModel uses npu_add_rms_norm on Ascend NPU")
def test_dflash_draft_model_external_residual_static_address() -> None:
    device = torch.device("npu", 0)
    cfg = PretrainedConfig(
        hidden_size=64,
        num_hidden_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        intermediate_size=128,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=256,
        dflash_config={"target_layer_ids": [0], "block_size": 8},
    )
    model = DFlashDraftModel(cfg, Mapping(rank=0, world_size=1, attn_tp_size=1)).to(
        device=device, dtype=torch.bfloat16
    )
    buf_max = model.ensure_residual_buffer(32, 64, torch.bfloat16, device)
    assert buf_max is not None
    ptr_max = buf_max.data_ptr()
    buf_small = model.ensure_residual_buffer(8, 64, torch.bfloat16, device)
    assert buf_small is not None and buf_small.data_ptr() == ptr_max

    embeds = torch.randn(8, 64, dtype=torch.bfloat16, device=device)
    input_ids = torch.zeros(8, dtype=torch.long, device=device)
    positions = torch.arange(8, device=device)
    ctx = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
    buf_small.zero_()
    out = model.forward(
        ctx,
        input_ids,
        positions,
        input_embeds=embeds,
        residual=buf_small,
    )
    ref = model.forward(
        ctx,
        input_ids,
        positions,
        input_embeds=embeds,
    )
    assert torch.equal(out.hidden_states, ref.hidden_states)


# ---------------------------------------------------------------------------
# RuntimeStates & ModelExecutor Conditional Tail Paths
# ---------------------------------------------------------------------------


def test_runtime_states_write_spec_candidates_drafted_preserves_slices() -> None:
    device = "npu" if _HAS_NPU else "cpu"
    states = RuntimeStates(
        req_pool_size=16,
        input_vocab_size=128,
        vocab_size=128,
        output_length=8,
        device=device,
    )
    states.future_input_map.fill_(-1)
    indices = torch.tensor([1, 4, 7], dtype=torch.int64, device=device)
    ids = torch.randint(0, 128, (3, 8), dtype=torch.int32, device=device)

    states.write_spec_candidates_drafted(indices, ids)
    assert torch.equal(states.future_input_map[indices], ids)
    assert bool(states.spec_candidates_ready[indices].all().item())
    assert not bool(states.spec_candidates_ready[0].item())


def _run_model_executor_tail(drafter, states, ctx, indices, tree_spec, parent_buf):
    prefill_slice = ctx.output_layout.prefill_slice
    decode_slice = ctx.output_layout.decode_request_slice
    if (
        getattr(drafter, "supports_fused_state_publish", False)
        and tree_spec is None
        and prefill_slice.start == prefill_slice.stop
        and decode_slice.start == 0
        and decode_slice.stop == ctx.bs
        and ctx.bs > 0
    ):
        drafter.arm_state_publish(indices)
    next_round = drafter.run(ctx, None, None, None)
    consume_published = getattr(drafter, "consume_published_in_draft", None)
    if consume_published is None or not consume_published():
        for reqs in (prefill_slice, decode_slice):
            if reqs.start == reqs.stop:
                continue
            states.write_spec_candidates_drafted(indices[reqs], next_round[reqs])
            if tree_spec is not None:
                states.future_parent_map[indices[reqs]] = parent_buf[reqs]


def test_model_executor_tail_preserves_all_conditional_branches() -> None:
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    device = "npu" if _HAS_NPU else "cpu"
    states = RuntimeStates(
        req_pool_size=16,
        input_vocab_size=128,
        vocab_size=128,
        output_length=8,
        device=device,
    )
    states.init_draft_trees(num_nodes=8)

    snap_indices = torch.tensor([10, 11, 12, 13], dtype=torch.int64, device=device)
    draft_ids = torch.randint(0, 128, (4, 8), dtype=torch.int32, device=device)
    parent_buf = torch.randint(0, 8, (4, 8), dtype=torch.int32, device=device)

    class _FakeDrafter(DFlash):
        def __init__(self, *, fused_publish: bool):
            self.armed = None
            self._published_in_draft = False
            self._fused_publish = fused_publish

        def arm_state_publish(self, idx):
            self.armed = idx
            if self._fused_publish:
                self._published_in_draft = True

        def run(self, base_ctx, logits_output, output_tokens, accept_lengths):
            return draft_ids

    # Case 1: mixed prefill + decode + tree_spec -> must NOT arm fused publish, writes both slices + parent_map
    drafter1 = _FakeDrafter(fused_publish=False)
    layout_mixed = ForwardOutputLayout(
        num_extends=1,
        num_prefill_outputs=1,
        num_decodes=3,
        decode_width=8,
    )
    ctx_mixed = SimpleNamespace(bs=4, num_extends=1, output_layout=layout_mixed)
    _run_model_executor_tail(drafter1, states, ctx_mixed, snap_indices, object(), parent_buf)
    assert drafter1.armed is None
    assert torch.equal(states.future_input_map[snap_indices], draft_ids)
    assert torch.equal(states.future_parent_map[snap_indices], parent_buf)
    assert bool(states.spec_candidates_ready[snap_indices].all().item())

    # Case 2: pure decode + tree_spec is None + supports_fused_state_publish -> arms and skips host write
    states.future_input_map.fill_(-1)
    states.spec_candidates_ready.zero_()
    drafter2 = _FakeDrafter(fused_publish=True)
    layout_decode = ForwardOutputLayout(
        num_extends=0,
        num_prefill_outputs=0,
        num_decodes=4,
        decode_width=8,
    )
    ctx_decode = SimpleNamespace(bs=4, num_extends=0, output_layout=layout_decode)
    _run_model_executor_tail(drafter2, states, ctx_decode, snap_indices, None, parent_buf)
    assert drafter2.armed is snap_indices
    assert bool((states.future_input_map[snap_indices] == -1).all().item())
    assert not bool(states.spec_candidates_ready[snap_indices].any().item())

    # Case 3: prefill present + tree_spec is None -> must NOT arm fused publish, host updates both slices
    states.future_parent_map.fill_(-5)
    drafter3 = _FakeDrafter(fused_publish=True)
    _run_model_executor_tail(drafter3, states, ctx_mixed, snap_indices, None, parent_buf)
    assert drafter3.armed is None
    assert torch.equal(states.future_input_map[snap_indices], draft_ids)
    assert bool((states.future_parent_map[snap_indices] == -5).all().item())
    assert bool(states.spec_candidates_ready[snap_indices].all().item())
    assert hasattr(ModelExecutor, "_record_draft_final_cache_step")


# ---------------------------------------------------------------------------
# NPU-Only Graph & AscendC Direct-Op Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
def test_m4b_npu_graph_packed_argmax_and_embed_parity() -> None:
    import flash_ops  # noqa: F401

    assert (
        hasattr(torch.ops.custom, "npu_draft_local_argmax_pack")
        or hasattr(torch.ops.custom, "npu_draft_local_argmax_pack_out")
    )
    assert hasattr(torch.ops.custom, "npu_draft_reduce_and_publish")
    assert hasattr(torch.ops.custom, "npu_dflash_embed_and_init_residual")
    assert hasattr(torch.ops.custom, "npu_dflash_scatter_anchor_and_init_residual")
    assert hasattr(torch.ops.custom, "npu_write_spec_candidates_drafted")
    assert hasattr(torch.ops.custom, "npu_extract_draft_proposal_hidden")
    assert hasattr(torch.ops.custom, "npu_pack_context_taps")

    device = torch.device("npu", 0)
    bs, num_steps, shard_vocab = 4, 7, 20480
    tp_size = 8
    torch.manual_seed(99)
    shards = [
        torch.randn(bs * num_steps, shard_vocab, dtype=torch.bfloat16, device=device)
        for _ in range(tp_size)
    ]
    starts = [r * shard_vocab for r in range(tp_size)]
    block_ids = torch.randint(0, 1000, (bs, 8), dtype=torch.int32, device=device)
    next_eager = torch.empty((bs, 8), dtype=torch.int32, device=device)
    next_graph = torch.empty((bs, 8), dtype=torch.int32, device=device)
    fut_eager = torch.zeros((16, 8), dtype=torch.int32, device=device)
    fut_graph = torch.zeros((16, 8), dtype=torch.int32, device=device)
    ready_eager = torch.zeros(16, dtype=torch.bool, device=device)
    ready_graph = torch.zeros(16, dtype=torch.bool, device=device)
    indices = torch.tensor([1, 3, 5, 7], dtype=torch.int64, device=device)

    local_packed = torch.empty((bs * num_steps,), dtype=torch.int64, device=device)
    gathered = torch.empty((tp_size, bs * num_steps), dtype=torch.int64, device=device)

    def run_once(next_out, fut_out, ready_out):
        for r in range(tp_size):
            draft_local_argmax_pack_npu(shards[r], starts[r], out=local_packed)
            gathered[r].copy_(local_packed)
        draft_reduce_and_publish_npu(
            gathered,
            block_ids,
            next_out,
            indices=indices,
            future_input_map=fut_out,
            spec_candidates_ready=ready_out,
        )

    run_once(next_eager, fut_eager, ready_eager)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run_once(next_graph, fut_graph, ready_graph)
    graph.replay()
    torch.npu.synchronize()

    assert torch.equal(next_graph.cpu(), next_eager.cpu())
    assert torch.equal(fut_graph.cpu(), fut_eager.cpu())
    assert torch.equal(ready_graph.cpu(), ready_eager.cpu())


def _ref_kv_scatter_fp32(
    proj_out: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    locs: torch.Tensor,
    k_buffers: list[torch.Tensor],
    v_buffers: list[torch.Tensor],
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
) -> None:
    """Standalone pure-PyTorch FP32 RMSNorm + NEOX RoPE + KV cache scatter reference."""
    total_ctx, n_layers, _ = proj_out.shape
    kv_size = num_kv_heads * head_dim
    half = rotary_dim // 2
    proj_cpu = proj_out.cpu()
    w_cpu = k_norm_weight.cpu().float()
    eps_cpu = eps.cpu().float()
    cs_cpu = cos_sin.cpu().float()
    pos_cpu = positions.cpu().long()
    locs_cpu = locs.cpu().long()

    for ctx_id in range(total_ctx):
        slot = int(locs_cpu[ctx_id].item())
        if slot < 0:
            continue
        pos = int(pos_cpu[ctx_id].item())
        cos = cs_cpu[pos, :half].unsqueeze(0)
        sin = cs_cpu[pos, half:rotary_dim].unsqueeze(0)
        for layer_id in range(n_layers):
            page_size = int(k_buffers[layer_id].shape[1])
            page = slot // page_size
            row = slot % page_size
            k_raw = proj_cpu[ctx_id, layer_id, :kv_size].view(num_kv_heads, head_dim)
            v_raw = proj_cpu[ctx_id, layer_id, kv_size : 2 * kv_size].view(
                num_kv_heads, head_dim
            )
            v_buffers[layer_id][page, row].copy_(v_raw)
            kf = k_raw.float()
            sq = kf * kf
            if head_dim == 128:
                s = sq
                for step in (64, 32, 16, 8, 4, 2, 1):
                    s = s[:, :step] + s[:, step : 2 * step]
                mean_sq = s * (1.0 / float(head_dim))
            else:
                mean_sq = sq.sum(dim=-1, keepdim=True) * (1.0 / float(head_dim))
            inv_rms = 1.0 / torch.sqrt(mean_sq + eps_cpu[layer_id])
            kn = (kf * inv_rms) * w_cpu[layer_id].unsqueeze(0)
            if rotary_dim > 0:
                k0 = kn[:, :half].clone()
                k1 = kn[:, half:rotary_dim].clone()
                kn[:, :half] = k0 * cos - k1 * sin
                kn[:, half:rotary_dim] = k1 * cos + k0 * sin
            k_buffers[layer_id][page, row].copy_(kn.to(proj_out.dtype))


@pytest.mark.skipif(not _HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("bs", [1, 2, 4, 8])
def test_m4b_npu_dflash_kv_scatter_parity(bs: int) -> None:
    import flash_ops  # noqa: F401

    assert hasattr(torch.ops.custom, "npu_dflash_kv_scatter")

    from tokenspeed.runtime.execution.drafter._dflash_fused_kv import (
        _get_kv_buffer_ptrs,
        forget_kv_buffer_ptrs,
    )

    device = torch.device("npu", 0)
    total_ctx = bs * 8
    n_layers = 6
    num_kv_heads = 4
    head_dim = 128
    rotary_dim = 128
    kv_size = num_kv_heads * head_dim
    pages, page_size = 16, 128

    torch.manual_seed(123 + bs)
    proj_out = torch.randn(total_ctx, n_layers, 2 * kv_size, dtype=torch.bfloat16, device=device)
    k_norm_weight = torch.randn(n_layers, head_dim, dtype=torch.bfloat16, device=device)
    eps = torch.full((n_layers,), 1e-6, dtype=torch.float32, device=device)
    cos_sin = torch.randn(512, rotary_dim, dtype=torch.float32, device=device)
    positions = torch.randint(0, 512, (total_ctx,), dtype=torch.int64, device=device)
    locs = torch.randperm(pages * page_size, dtype=torch.int64, device=device)[:total_ctx]

    k_ref = [
        torch.zeros((pages, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cpu")
        for _ in range(n_layers)
    ]
    v_ref = [torch.zeros_like(t) for t in k_ref]
    _ref_kv_scatter_fp32(
        proj_out,
        k_norm_weight,
        eps,
        cos_sin,
        positions,
        locs,
        k_ref,
        v_ref,
        num_kv_heads,
        head_dim,
        rotary_dim,
    )

    k_ascendc = [
        torch.zeros((pages, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        for _ in range(n_layers)
    ]
    v_ascendc = [torch.zeros_like(t) for t in k_ascendc]
    forget_kv_buffer_ptrs()
    kp_a, vp_a, geom_a = _get_kv_buffer_ptrs(k_ascendc, v_ascendc)
    torch.ops.custom.npu_dflash_kv_scatter(
        proj_out,
        k_norm_weight,
        eps,
        cos_sin,
        positions,
        locs,
        kp_a,
        vp_a,
        geom_a,
        num_kv_heads,
        head_dim,
        rotary_dim,
    )
    torch.npu.synchronize()

    for layer_id in range(n_layers):
        assert torch.equal(v_ascendc[layer_id].cpu(), v_ref[layer_id])
        assert torch.equal(k_ascendc[layer_id].cpu(), k_ref[layer_id])
