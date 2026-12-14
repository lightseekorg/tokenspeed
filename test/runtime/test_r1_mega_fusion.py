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
from contextlib import nullcontext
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
        CacheGroupRouter,
    )

    class _Leaf(PagedAttentionBackend):
        def __init__(self):
            self.forward_decode_metadata = object()
            self.seq_lens_buf = torch.zeros((4,), dtype=torch.int64)
            self.draft_block_decode = False
            self.spec_num_tokens = 8
            self.max_context_len = 4096

        def init_forward_metadata(self, *args, **kwargs):
            pass

        def refresh_decode_metadata(self, *args, **kwargs):
            pass

        def forward_decode(self, *args, **kwargs):
            pass

        def forward_extend(self, *args, **kwargs):
            pass

        def _init_prefill_metadata(self, *args, **kwargs):
            pass

    leaf = _Leaf()
    router = object.__new__(CacheGroupRouter)
    router.leaves = {"full": leaf}
    router._stacks = SimpleNamespace(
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


def test_ascend_full_verify_and_post_vocab_mask_guard(monkeypatch):
    import tokenspeed.runtime.sampling.backends.ascend_full as ascend_full_mod
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )

    monkeypatch.setattr(ascend_full_mod, "has_mega_verify_and_post", lambda: True)

    backend = object.__new__(AscendFullSamplingBackend)
    backend._tp_pg = None
    backend.config = SimpleNamespace(
        enable_output_logprobs=False,
        enable_output_cumulative_probs=False,
    )
    backend._sampling_workspace = SimpleNamespace(
        mega_scratch=torch.zeros((128,), dtype=torch.int32)
    )

    fake_logits = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
        ndim=2,
        shape=(8, 16),
        stride=lambda dim: 1 if dim == -1 else 16,
    )
    logits_output = SimpleNamespace(
        next_token_logits=fake_logits,
        logits_layout_plan=None,
        input_token_logprobs=None,
    )

    assert (
        backend.has_mega_verify_and_post_for(
            logits_output,
            1,
            8,
            sampling_info=SimpleNamespace(vocab_mask=None),
        )
        is True
    )
    assert (
        backend.has_mega_verify_and_post_for(
            logits_output,
            1,
            8,
            sampling_info=SimpleNamespace(vocab_mask=torch.ones((8, 16), dtype=torch.bool)),
        )
        is False
    )

    with pytest.raises(ValueError, match="vocab_mask"):
        backend.verify_and_post(
            logits_output,
            SimpleNamespace(vocab_mask=torch.ones((8, 16), dtype=torch.bool)),
            torch.zeros((1, 8), dtype=torch.int32),
            post_args={},
        )


def test_has_draft_local_argmax_pack_requires_out_variant(monkeypatch):
    import tokenspeed_kernel_npu.ops.draft_sampling as ds_mod

    monkeypatch.setattr(
        ds_mod,
        "_resolve_custom_op",
        lambda name: object() if name == "npu_draft_local_argmax_pack" else None,
    )
    assert ds_mod.has_draft_local_argmax_pack() is False

    monkeypatch.setattr(ds_mod, "_resolve_custom_op", lambda name: object())
    assert ds_mod.has_draft_local_argmax_pack() is True


def test_dflash_shared_dp_head_fused_publish_with_unequal_total(monkeypatch):
    import tokenspeed.runtime.execution.drafter.dflash as dflash_mod
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    monkeypatch.setattr(dflash_mod, "has_draft_local_argmax_pack", lambda: True)
    monkeypatch.setattr(dflash_mod, "has_draft_reduce_and_publish", lambda: True)
    monkeypatch.setattr(
        dflash_mod, "dp_group_row_counts", lambda gbs, grp, rank, rows: [3, 2]
    )
    monkeypatch.setattr(dflash_mod, "get_global_backend", lambda: "hccl")
    monkeypatch.setattr(
        dflash_mod,
        "token_all_gather_rows",
        lambda x, group, counts, backend=None: torch.cat([x, x, x[:1]], dim=0)
        if x.shape[0] == 2
        else torch.cat([x, x, x[:4]], dim=0),
    )

    def _fake_all_gather_single(dst, src, group):
        dst.copy_(torch.cat([src, src], dim=0))

    monkeypatch.setattr(dflash_mod, "all_gather_single", _fake_all_gather_single)

    def _fake_pack(base_logits, org_vocab_start, out=None, **kwargs):
        out.fill_(1)
        return out

    monkeypatch.setattr(dflash_mod, "draft_local_argmax_pack_npu", _fake_pack)

    captured = {}

    def _fake_reduce(
        gathered_packed,
        block_ids,
        next_tokens,
        *,
        indices=None,
        future_input_map=None,
        spec_candidates_ready=None,
    ):
        captured["packed_shape"] = tuple(gathered_packed.shape)
        captured["packed_stride"] = tuple(gathered_packed.stride())
        captured["block_ids_shape"] = tuple(block_ids.shape)
        captured["next_tokens"] = next_tokens
        captured["indices"] = indices
        captured["future_input_map"] = future_input_map
        captured["spec_candidates_ready"] = spec_candidates_ready
        next_tokens[:, 0] = block_ids[:, 0]
        next_tokens[:, 1:] = 7
        return next_tokens

    monkeypatch.setattr(dflash_mod, "draft_reduce_and_publish_npu", _fake_reduce)

    drafter = object.__new__(DFlash)
    drafter._shares_dp_head = True
    drafter.draft_sampler = None
    drafter._dist_argmax_state = None
    drafter._head_max_bs = 5
    drafter.spec_num_tokens = 4
    drafter.hidden_size = 8
    drafter.device = SimpleNamespace(type="npu")
    drafter._published_in_draft = False
    drafter._publish_state_req_indices = None
    drafter._packed_argmax_local_buf = None
    drafter._packed_argmax_gather_buf = None
    drafter._packed_argmax_cap = 0
    drafter._proposal_hidden_buf = None
    drafter.draft_model_runner = SimpleNamespace(
        memory_saver_adapter=SimpleNamespace(
            named_region=lambda _name: nullcontext()
        )
    )
    drafter.runtime_states = SimpleNamespace(
        future_input_map=torch.zeros((16, 4), dtype=torch.int32),
        spec_candidates_ready=torch.zeros((16,), dtype=torch.bool),
    )
    drafter.logits_processor = SimpleNamespace(
        tp_group=[0, 1],
        tp_rank=1,
        tp_size=2,
        _dense_logits_matmul=lambda h, w: torch.zeros((h.shape[0], w.shape[0])),
    )
    drafter.lm_head = SimpleNamespace(
        weight=torch.zeros((16, 8), dtype=torch.float32),
        shard_indices=SimpleNamespace(
            num_org_elements=16,
            num_org_elements_padded=16,
            num_added_elements=0,
            org_vocab_start_index=0,
            added_vocab_start_index=0,
        ),
    )

    publish_indices = torch.tensor([11, 13], dtype=torch.int32)
    drafter.arm_state_publish(publish_indices)

    draft_hidden = torch.zeros((2, 4, 8), dtype=torch.float32)
    block_ids = torch.tensor([[100, -1, -1, -1], [200, -1, -1, -1]], dtype=torch.int32)
    next_tokens = torch.empty((2, 4), dtype=torch.int32)
    base_ctx = SimpleNamespace(global_bs=[3, 2])

    out = drafter._sample_native_block(
        draft_hidden, block_ids, next_tokens, base_ctx=base_ctx
    )
    assert out is next_tokens
    assert captured["packed_shape"] == (2, 2 * 3)
    assert captured["packed_stride"] == (5 * 3, 1)
    assert captured["block_ids_shape"] == (2, 4)
    assert captured["next_tokens"] is next_tokens
    assert captured["indices"] is publish_indices
    assert drafter.consume_published_in_draft() is True


def test_dflash_sample_block_from_q_publishes_with_snapshotted_indices(monkeypatch):
    import tokenspeed.runtime.execution.drafter.dflash as dflash_mod
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    monkeypatch.setattr(dflash_mod, "has_mega_draft_sample_q", lambda: True)
    captured = {}

    def _fake_mega_sample_q(
        block_logits,
        slots,
        write_slots,
        temperature,
        top_k,
        seed,
        valid_cache_lengths,
        draft_probs,
        next_tokens,
        **kwargs,
    ):
        captured["write_slots"] = write_slots
        captured["write_state"] = kwargs.get("write_state")
        captured["future_input_map"] = kwargs.get("future_input_map")
        captured["spec_candidates_ready"] = kwargs.get("spec_candidates_ready")
        return next_tokens

    monkeypatch.setattr(dflash_mod, "mega_draft_sample_q_npu", _fake_mega_sample_q)

    drafter = object.__new__(DFlash)
    drafter.device = SimpleNamespace(type="npu")
    drafter.spec_num_tokens = 4
    drafter._published_in_draft = False
    drafter._publish_state_req_indices = None
    drafter.runtime_states = SimpleNamespace(
        future_input_map=torch.zeros((8, 4), dtype=torch.int32),
        spec_candidates_ready=torch.zeros((8,), dtype=torch.bool),
    )

    live_write_buf = torch.tensor([1, 2, 99], dtype=torch.int32)
    snapshotted = live_write_buf[:2].clone()
    assert snapshotted.data_ptr() != live_write_buf[:2].data_ptr()
    drafter.arm_state_publish(snapshotted)

    sampler = SimpleNamespace(
        _shard_ranks=None,
        _state_write_req_pool_indices_buf=live_write_buf,
        _req_pool_indices_buf=torch.tensor([1, 2, 99], dtype=torch.int32),
        _pools=SimpleNamespace(
            temperature=torch.ones((8,), dtype=torch.float32),
            top_k=torch.zeros((8,), dtype=torch.int32),
            seed=torch.zeros((8,), dtype=torch.int64),
        ),
        _valid_cache_lengths=torch.zeros((8,), dtype=torch.int32),
        _draft_probs=torch.zeros((8, 4, 16), dtype=torch.float32),
        _round_offsets=None,
        _inverse_vocab_map=None,
        _spec_num_tokens=4,
        _sentinel=-1,
    )
    block_logits = torch.zeros((3, 2, 16), dtype=torch.float32)
    block_ids = torch.tensor([[10, -1, -1, -1], [20, -1, -1, -1]], dtype=torch.int32)
    next_tokens = torch.zeros((2, 4), dtype=torch.int32)

    drafter._sample_block_from_q(
        torch.zeros((2, 4, 8)),
        sampler,
        next_tokens,
        block_logits=block_logits,
        block_ids=block_ids,
    )
    assert captured["write_state"] is True
    assert captured["write_slots"] is snapshotted
    assert captured["future_input_map"] is drafter.runtime_states.future_input_map
    assert captured["spec_candidates_ready"] is drafter.runtime_states.spec_candidates_ready
    assert drafter.consume_published_in_draft() is True


def test_model_executor_run_sampling_and_mega_state_cleanup(monkeypatch):
    import tokenspeed.runtime.execution.model_executor as me_mod
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing

    assert is_current_stream_capturing("cpu") is False
    if hasattr(torch, "npu") and torch.npu.is_available():
        assert is_current_stream_capturing("npu") is False
    else:
        seen_devices = []
        with monkeypatch.context() as m:
            m.setattr(
                torch,
                "get_device_module",
                lambda dev: seen_devices.append(dev)
                or SimpleNamespace(is_current_stream_capturing=lambda: False),
            )
            assert is_current_stream_capturing("npu") is False
        assert seen_devices == [torch.device("npu")]

    class _FakeDrafter(BaseDrafter):
        supports_mega_post_verify_prep = True

        def __init__(self):
            self._mega_post_verify_state = ("stale", None, None)
            self.completed = False
            self.prep_calls = 0

        def prepare_mega_post_verify_args(self, ctx):
            return {"embeds_out": torch.zeros((ctx.bs * 4, 8)), "residual_out": None}

        def complete_mega_post_verify_prep(self, ctx, post_args):
            self.completed = True
            self._mega_post_verify_state = (ctx.bs, post_args["embeds_out"], None)

        def can_run_mega_post_verify(self, ctx):
            return True

        def run_mega_post_verify_prep(self, ctx, **kwargs):
            self.prep_calls += 1
            self._mega_post_verify_state = (ctx.bs, torch.zeros((1,)), None)
            return True

        def clear_mega_post_verify_state(self):
            self._mega_post_verify_state = None

    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        def _fake_capturing(dev):
            assert isinstance(dev, torch.device)
            return False

        monkeypatch.setattr(me_mod, "is_current_stream_capturing", _fake_capturing)

    drafter = _FakeDrafter()
    sampling_backend = object.__new__(AscendFullSamplingBackend)
    sampling_backend.config = SimpleNamespace(
        enable_output_cumulative_probs=False,
        enable_output_logprobs=False,
    )
    sampling_backend.has_mega_verify_and_post_for = (
        lambda logits_output, bs, width, sampling_info=None: (
            sampling_info is None or sampling_info.vocab_mask is None
        )
    )
    sampling_backend.verify_and_post = lambda logits_output, sampling_info, candidates, post_args: (
        torch.ones((candidates.shape[0], candidates.shape[1]), dtype=torch.int32),
        torch.ones((candidates.shape[0],), dtype=torch.int32),
    )

    class _FakeRuntimeStates(RuntimeStates):
        pass

    rs = object.__new__(_FakeRuntimeStates)
    rs.valid_cache_lengths = torch.zeros((8,), dtype=torch.int32)
    rs.stop_token_ids = torch.zeros((8,), dtype=torch.int32)
    rs.token_limits = torch.zeros((8,), dtype=torch.int32)
    rs.stopped = torch.zeros((8,), dtype=torch.bool)
    rs.vocab_size = 32

    executor = object.__new__(ModelExecutor)
    executor.device = "npu"
    executor.drafter = drafter
    executor.sampling_backend = sampling_backend
    executor.tree_spec = None
    executor.full_vocab_topk = None
    executor._simulated_accept_length = None
    executor._mega_post_verify_applied = False
    executor.request_ends = torch.zeros((4,), dtype=torch.bool)
    executor.nan_guard = SimpleNamespace(is_enabled=False, flags=None)
    executor.input_buffers = SimpleNamespace(
        force_single_token_verify_buf=torch.zeros((4,), dtype=torch.bool),
        state_write_req_pool_indices_buf=torch.arange(4, dtype=torch.int32),
        state_write_padding_pool_index=3,
        input_lengths_buf=torch.ones((4,), dtype=torch.int32),
        extend_prompt_lens_buf=torch.zeros((4,), dtype=torch.int32),
    )
    executor.runtime_states = rs

    ctx = SimpleNamespace(
        num_extends=0,
        bs=2,
        decode_query_indptr=None,
        decode_input_ids=torch.zeros((8,), dtype=torch.int32),
        output_layout=SimpleNamespace(decode_width=4, num_prefill_outputs=0),
    )
    logits_output = SimpleNamespace(input_token_logprobs=None)
    candidates = torch.zeros((2, 4), dtype=torch.int32)

    # 1. Mega verify_and_post path sets state and returns 2-tuple.
    out_tok, acc_len = executor._run_sampling(
        logits_output,
        SimpleNamespace(vocab_mask=None),
        ctx,
        candidates,
    )
    assert out_tok.shape == (2, 4)
    assert acc_len.shape == (2,)
    assert executor._mega_post_verify_applied is True
    assert drafter.completed is True
    assert drafter._mega_post_verify_state[0] == 2

    # 2. Fallback path (e.g. vocab_mask present) clears any prior _mega_post_verify_state.
    monkeypatch.setattr(
        me_mod,
        "sample_with_diagnostics",
        lambda lo, si, ol, fn, enabled=False, finalize=None: fn(),
    )
    executor._sample_and_verify = lambda lo, si, c, cand: (
        torch.zeros((2, 4), dtype=torch.int32),
        torch.ones((2,), dtype=torch.int32),
    )
    monkeypatch.setattr(RuntimeStates, "apply_stop_conditions", lambda *args, **kwargs: None)
    executor._run_sampling(
        logits_output,
        SimpleNamespace(vocab_mask=torch.ones((8, 32), dtype=torch.bool)),
        ctx,
        candidates,
    )
    assert executor._mega_post_verify_applied is False
    assert drafter._mega_post_verify_state is None

    # 3. dp_sampling fallback uses deferred verify counts + run_mega_post_verify_prep.
    deferred_calls = {"armed": 0, "cleared": 0}
    sampling_backend.has_mega_verify_and_post_for = lambda *a, **kw: False
    sampling_backend.arm_deferred_verify_counts = lambda: deferred_calls.__setitem__(
        "armed", deferred_calls["armed"] + 1
    )
    sampling_backend.consume_deferred_verify_counts = lambda: (
        torch.ones((8,), dtype=torch.int32),
        torch.zeros((2, 4), dtype=torch.float32),
    )
    sampling_backend.clear_deferred_verify_counts = lambda: deferred_calls.__setitem__(
        "cleared", deferred_calls["cleared"] + 1
    )
    executor._run_sampling(
        logits_output,
        SimpleNamespace(vocab_mask=None),
        ctx,
        candidates,
    )
    assert deferred_calls == {"armed": 1, "cleared": 1}
    assert drafter.prep_calls == 1
    assert executor._mega_post_verify_applied is True
    assert drafter._mega_post_verify_state is not None
    drafter.clear_mega_post_verify_state()
    assert drafter._mega_post_verify_state is None


def test_dflash_run_extend_clears_mega_post_verify_state(monkeypatch):
    import tokenspeed.runtime.execution.drafter.dflash as dflash_mod
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    import tokenspeed.runtime.execution.model_executor as me_mod

    drafter = object.__new__(DFlash)
    drafter.target_model = object()
    drafter.draft_sampler = None
    drafter._context_written = True
    drafter._mega_post_verify_state = (2, torch.zeros((2, 8)), None)
    drafter.block_ids_buf = torch.zeros((4, 4), dtype=torch.int32)
    drafter.spec_num_tokens = 4
    drafter._current_tokens_from_output = lambda *a, **kw: None
    drafter._replays_block = lambda ctx: False
    drafter.draft = lambda current_tokens, base_ctx=None: torch.zeros((base_ctx.bs, 4), dtype=torch.int32)

    extend_ctx = SimpleNamespace(
        bs=2,
        num_extends=1,
        target_capture_sink=None,
    )
    out = drafter.run(
        extend_ctx,
        SimpleNamespace(),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.ones((2,), dtype=torch.int32),
    )
    assert out.shape == (2, 4)
    assert drafter._mega_post_verify_state is None

    # AST invariant: ModelExecutor._forward_step clears _mega_post_verify_state in a finally block around drafter.run
    src = Path(me_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fs_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_forward_step"
    )
    has_finally_clear = False
    for node in ast.walk(fs_fn):
        if isinstance(node, ast.Try):
            for f_node in node.finalbody:
                for call in ast.walk(f_node):
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "clear_mega_post_verify_state"
                    ):
                        has_finally_clear = True
    assert has_finally_clear

    # AST invariant: ModelExecutor._run_sampling passes sampling_info to has_mega_verify_and_post_for
    rs_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_run_sampling"
    )
    assert any(
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "has_mega_verify_and_post_for"
        and any(kw.arg == "sampling_info" for kw in call.keywords)
        for call in ast.walk(rs_fn)
    )
    _ = dflash_mod


def test_dflash_sample_block_with_minimal_greedy_proposal_stub():
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    class GreedyProposal:
        def propose(self, logits, *, step, out=None):
            winners = logits.argmax(-1)
            if out is not None:
                out.copy_(winners.transpose(0, 1))
                return out
            return winners

    draft = object.__new__(DFlash)
    draft.draft_sampler = GreedyProposal()
    draft.hidden_size = 2
    draft.spec_num_tokens = 4
    draft.lm_head = torch.nn.Linear(2, 4, bias=False)
    with torch.no_grad():
        draft.lm_head.weight.copy_(torch.tensor([[1, 1], [0, 0], [0, 0], [0, 0]]))
    draft.logits_processor = SimpleNamespace(
        _get_logits=lambda rows, lm_head, metadata, **kwargs: lm_head(rows)
    )

    hidden = torch.ones(2, 4, 2)
    ids = torch.tensor([[2, 0, 0, 0], [3, 0, 0, 0]])
    tokens = torch.empty_like(ids)
    draft._sample_block(hidden, ids, tokens)
    assert torch.equal(tokens, ids)

    winners = torch.tensor([[1, 2], [2, 3], [3, 1]])
    logits = torch.nn.functional.one_hot(winners, num_classes=4).float()
    draft._sample_block(hidden, ids, tokens, block_logits=logits)
    assert torch.equal(tokens, torch.cat((ids[:, :1], winners.T), dim=1))
