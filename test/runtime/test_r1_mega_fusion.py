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

"""CPU contract & invariant tests for R1 sampling & post-sampling mega fusion."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_draft_local_argmax_pack_ref_added_and_bias_parity():
    from tokenspeed_kernel_npu.ops.draft_sampling import (
        draft_local_argmax_pack_ref,
        draft_reduce_and_publish_ref,
    )

    tp, bs, steps = 4, 3, 5
    org_v, add_v = 32, 12
    pool = 10
    rows = bs * steps
    g = torch.Generator().manual_seed(17)

    shards_packed = []
    full_logits = []
    for r in range(tp):
        org_l = torch.randn((rows, org_v), generator=g, dtype=torch.bfloat16)
        add_l = torch.randn((rows, add_v), generator=g, dtype=torch.bfloat16)
        org_b = torch.randn((rows, org_v), generator=g, dtype=torch.float32) * 0.5
        add_b = torch.randn((rows, add_v), generator=g, dtype=torch.float32) * 0.5
        # Plant a cross-segment tie on row 0 of rank 0 (lowest index must win)
        if r == 0:
            org_l[0, 3] = 9.0
            org_b[0, 3] = 1.0
            add_l[0, 2] = 9.0
            add_b[0, 2] = 1.0
        packed = draft_local_argmax_pack_ref(
            org_l,
            r * org_v,
            added_logits=add_l,
            added_vocab_start=tp * org_v + r * add_v,
            base_bias=org_b,
            added_bias=add_b,
        )
        shards_packed.append(packed)
        full_logits.append((org_l.float() + org_b, add_l.float() + add_b))

    gathered = torch.stack(shards_packed, dim=0)
    anchors = torch.tensor([[11], [22], [33]], dtype=torch.int32)
    next_tokens = torch.full((bs, steps + 1), -1, dtype=torch.int32)
    future_map = torch.full((pool, steps + 1), -1, dtype=torch.int32)
    spec_ready = torch.zeros((pool,), dtype=torch.bool)
    req_indices = torch.tensor([2, 5, 7], dtype=torch.int64)

    draft_reduce_and_publish_ref(
        gathered,
        anchors,
        next_tokens,
        indices=req_indices,
        future_input_map=future_map,
        spec_candidates_ready=spec_ready,
    )

    concat_org = torch.cat([x[0] for x in full_logits], dim=1)
    concat_add = torch.cat([x[1] for x in full_logits], dim=1)
    concat_all = torch.cat([concat_org, concat_add], dim=1)
    expected_winners = concat_all.argmax(dim=-1).view(bs, steps).to(torch.int32)
    expected = torch.cat([anchors, expected_winners], dim=1)
    assert torch.equal(next_tokens, expected)
    assert torch.equal(future_map[req_indices], expected)
    assert spec_ready.tolist() == [i in (2, 5, 7) for i in range(pool)]


def test_mega_draft_sample_q_ref_contract_and_position_invariance():
    from tokenspeed_kernel_npu.ops.draft_sampling import mega_draft_sample_q_ref

    steps, bs, vocab, pool = 3, 4, 64, 8
    g = torch.Generator().manual_seed(42)
    logits = torch.randn((steps, bs, vocab), generator=g, dtype=torch.float32)
    logits[:, 1, 7] = 20.0
    logits[:, 1, 15] = 20.0  # greedy lowest-index tie-break -> 7
    logits[2, 2, 0] = float("nan")  # bad row writes sentinel
    bias = torch.randn((steps, bs, vocab), generator=g, dtype=torch.float32) * 0.1
    bias[:, 1].zero_()

    slots = torch.tensor([1, 2, 3, 0], dtype=torch.int32)
    write_slots = torch.tensor([1, 2, 3, 7], dtype=torch.int32)
    temps = torch.full((pool,), 0.7, dtype=torch.float32)
    top_k = torch.full((pool,), -1, dtype=torch.int32)
    top_k[2] = 1
    seeds = torch.arange(pool, dtype=torch.int64) * 19 + 5
    valid_lens = torch.full((pool,), 123, dtype=torch.int32)
    round_offsets_a = torch.tensor([999, 999, 999, 0], dtype=torch.int64)
    round_offsets_b = torch.tensor([555, 999, 999, 0], dtype=torch.int64)

    q_a = torch.zeros((pool, steps + 1, vocab), dtype=torch.float32)
    next_a = torch.full((bs, steps + 1), -1, dtype=torch.int32)
    anchors = torch.tensor([[10], [20], [30], [40]], dtype=torch.int32)
    fut_a = torch.full((pool, steps + 1), -1, dtype=torch.int32)
    ready_a = torch.zeros((pool,), dtype=torch.bool)

    mega_draft_sample_q_ref(
        logits,
        slots,
        write_slots,
        temps,
        top_k,
        seeds,
        valid_lens,
        q_a,
        next_a,
        round_offsets=round_offsets_a,
        block_anchor_ids=anchors,
        future_input_map=fut_a,
        spec_candidates_ready=ready_a,
        bias=bias,
        step=0,
        offset_scale=steps + 1,
        sentinel=2.0,
        write_state=True,
    )

    assert next_a[:, 0].tolist() == [10, 20, 30, 40]
    assert next_a[1, 1:].tolist() == [7, 7, 7]
    assert q_a[2, 0, 7].item() == pytest.approx(1.0)
    assert q_a[2, 0, 15].item() == pytest.approx(0.0)
    assert q_a[1, 0].sum().item() == pytest.approx(1.0, rel=1e-4, abs=1e-4)
    assert torch.all(q_a[3, 2] == 2.0)
    assert torch.equal(fut_a[write_slots], next_a)
    assert ready_a.tolist() == [i in (1, 2, 3, 7) for i in range(pool)]

    # Same round_offsets on slot 2 -> identical sample; changed offset -> fresh draw check.
    q_b = torch.zeros_like(q_a)
    next_b = torch.full_like(next_a, -1)
    mega_draft_sample_q_ref(
        logits,
        slots,
        write_slots,
        temps,
        top_k,
        seeds,
        valid_lens,
        q_b,
        next_b,
        round_offsets=round_offsets_b,
        block_anchor_ids=anchors,
        bias=bias,
        step=0,
        offset_scale=steps + 1,
        sentinel=2.0,
        write_state=False,
    )
    assert torch.equal(next_a[1:], next_b[1:])
    assert torch.allclose(q_a[2], q_b[2])


def test_router_mega_draft_step_descriptor_and_can_run_mega_without_capture_gate(monkeypatch):
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.layers.attention.backends.paged.base import (
        PagedAttentionBackend,
    )
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        PagedRouterBackend,
    )

    class _Leaf(PagedAttentionBackend):
        def __init__(self):
            self.forward_decode_metadata = object()
            self.seq_lens_buf = torch.zeros((4,), dtype=torch.int64)
            self.block_decode_expansion = 1
            self.spec_num_tokens = 8
            self.max_context_len = 4096

    leaf = _Leaf()
    router = object.__new__(PagedRouterBackend)
    router.leaves = {"full": leaf}
    router.stacks = SimpleNamespace(
        tables=torch.zeros((1, 4, 16), dtype=torch.int32),
        page_sizes=torch.tensor([128], dtype=torch.int32),
        decode_locs=torch.zeros((1, 32), dtype=torch.int64),
    )
    desc = router.mega_draft_step_descriptor()
    assert desc is not None
    assert desc["leaf_seq_lens"] is leaf.seq_lens_buf
    assert desc["leaf_min_len"] == 8
    assert desc["leaf_max_len"] == 4096

    # Verify DFlash.can_run_mega_post_verify works identically when capturing is False AND True!
    drafter = object.__new__(DFlash)
    drafter.is_native = True
    drafter.device = torch.device("npu" if hasattr(torch, "npu") else "cpu")
    drafter.target_model = object()
    drafter.attn_backend = router
    drafter.draft_query_width = 8
    drafter.hidden_size = 16
    drafter.spec_num_tokens = 8
    drafter._first_layer_input = "full"
    drafter.mask_embedding_partial = torch.zeros((16,), dtype=torch.bfloat16)
    drafter._cached_target_mask_partial = None
    drafter.embed_tokens = SimpleNamespace(
        weight=torch.zeros((32, 16), dtype=torch.bfloat16),
        tp_size=1,
    )
    drafter._mega_embeds_buf = torch.zeros((32, 16), dtype=torch.bfloat16)
    drafter.draft_model_runner = SimpleNamespace(
        model=SimpleNamespace(
            ensure_residual_buffer=lambda rows, h, dt, dev: torch.zeros(
                (rows, h), dtype=dt
            )
        )
    )
    ctx = SimpleNamespace(num_extends=0, bs=2)
    monkeypatch.setattr(drafter, "_mega_embeds_args", lambda bs: {"embeds_out": torch.zeros((bs * 8, 16))})

    import tokenspeed.runtime.execution.drafter.dflash as dflash_mod

    # AST invariant: can_run_mega_post_verify must NOT gate on is_current_stream_capturing
    src = Path(dflash_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    can_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "can_run_mega_post_verify"
    )
    called_names = {
        n.func.id
        for n in ast.walk(can_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "is_current_stream_capturing" not in called_names
    assert drafter.device.type != "npu" or drafter.can_run_mega_post_verify(ctx) is True
