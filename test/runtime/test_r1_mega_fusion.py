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
    expected = drafter.device.type == "npu"
    assert drafter.can_run_mega_post_verify(ctx) is expected
    if not expected:
        drafter.device = SimpleNamespace(type="npu")
        assert drafter.can_run_mega_post_verify(ctx) is True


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

    # 2. vocab_mask skips Path A (verify_and_post) and runs Path B (run_mega_post_verify_prep).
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
    assert drafter.prep_calls == 1
    assert executor._mega_post_verify_applied is True
    assert drafter._mega_post_verify_state is not None

    # 2b. True fallback (e.g. output logprobs enabled) clears any prior _mega_post_verify_state.
    sampling_backend.config.enable_output_logprobs = True
    executor._run_sampling(
        logits_output,
        SimpleNamespace(vocab_mask=None),
        ctx,
        candidates,
    )
    sampling_backend.config.enable_output_logprobs = False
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
    assert drafter.prep_calls == 2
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


def test_ascend_full_prepare_step_skips_greedy_coins_h2d():
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        vocab_size=16,
        max_bs=4,
        max_req_pool_size=8,
        max_draft_tokens_per_req=4,
        device="cpu",
        random_seed=7,
    )
    backend = AscendFullSamplingBackend(cfg)
    backend._coins_packed.fill_(0.25)

    # All-greedy batch (temperature=0.0 or top_k=1) skips coins H2D copy completely.
    greedy = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.8, top_k=1),
    ]
    backend.prepare_step([1, 2], [1, 2], greedy, num_tokens_per_req=4)
    assert backend._all_greedy_step is True
    assert torch.all(backend._coins_packed == 0.25)

    # Non-greedy batch resets _all_greedy_step and refills coins[:bs].
    stochastic = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.7, seed=42),
    ]
    backend.prepare_step([3, 4], [1, 2], stochastic, num_tokens_per_req=4)
    assert backend._all_greedy_step is False
    assert not torch.all(backend._coins_packed[:2] == 0.25)

    # prepare_capture clears _all_greedy_step and refills capture coins.
    backend._all_greedy_step = True
    backend._coins_packed.fill_(0.25)
    backend.prepare_capture(2, num_tokens_per_req=4)
    assert backend._all_greedy_step is False
    assert not torch.all(backend._coins_packed[:2] == 0.25)


def test_ascend_full_get_packed_mega_output_d2h_and_post_flags(monkeypatch):
    import tokenspeed_kernel_npu.ops.sampling as npu_sampling_mod
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        vocab_size=16,
        max_bs=4,
        max_req_pool_size=8,
        max_draft_tokens_per_req=4,
        device="cpu",
    )
    backend = AscendFullSamplingBackend(cfg)
    assert backend._output_pack_buf.numel() == backend._predict_max + 3 * 4

    backend._predict_buf[:8].copy_(torch.arange(10, 18, dtype=torch.int32))
    backend._accept_length_buf[:2].copy_(torch.tensor([3, 2], dtype=torch.int32))
    backend._request_ends_pack_buf[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    backend._nan_flags_pack_buf[:2].copy_(torch.tensor([0, 2], dtype=torch.int32))

    packed = backend.get_packed_mega_output_d2h(
        backend._predict_buf[:8].view(2, 4),
        backend._accept_length_buf[:2],
        2,
    )
    assert packed is not None
    toks, lens, ends, nans = packed
    assert torch.equal(toks, torch.arange(10, 18, dtype=torch.int32).view(2, 4))
    assert torch.equal(lens, torch.tensor([3, 2], dtype=torch.int32))
    assert torch.equal(ends, torch.tensor([0, 1], dtype=torch.int32))
    assert torch.equal(nans, torch.tensor([0, 2], dtype=torch.int32))

    # mega_verify_and_post packs (clamp_predicts, advance_frontier, write_nan_zero) into trailing post_flags.
    op_calls = []

    def _fake_custom_op(*args):
        op_calls.append(args)
        return args[0], args[1], args[2]

    monkeypatch.setattr(
        npu_sampling_mod.torch.ops.custom,
        "npu_mega_verify_and_post",
        _fake_custom_op,
        raising=False,
    )
    ws = SimpleNamespace(mega_scratch=torch.zeros((16,), dtype=torch.int32))
    dummy_t = torch.zeros((2, 4), dtype=torch.int32)
    dummy_1d = torch.zeros((2,), dtype=torch.int32)
    npu_sampling_mod.mega_verify_and_post(
        dummy_t, dummy_t, dummy_1d, torch.zeros((8, 16)), dummy_1d,
        dummy_t, dummy_t, dummy_1d, dummy_1d, dummy_1d, dummy_1d,
        dummy_1d, dummy_1d, dummy_1d, dummy_t, dummy_t, dummy_1d, ws,
        nan_flags=dummy_1d,
    )
    assert len(op_calls[-1]) == 61

    npu_sampling_mod.mega_verify_and_post(
        dummy_t, dummy_t, dummy_1d, torch.zeros((8, 16)), dummy_1d,
        dummy_t, dummy_t, dummy_1d, dummy_1d, dummy_1d, dummy_1d,
        dummy_1d, dummy_1d, dummy_1d, dummy_t, dummy_t, dummy_1d, ws,
        nan_flags=dummy_1d,
        clamp_predicts=True,
        advance_frontier=True,
        write_nan_zero=True,
    )
    assert len(op_calls[-1]) == 62
    assert op_calls[-1][-1] == 7

    # verify_and_post with pack_d2h_meta=True preserves eager nan_flags when pending_audit is None
    # and writes into _nan_flags_pack_buf with write_nan_zero=True when deferred audit is pending.
    import tokenspeed.runtime.sampling.backends.ascend_full as ascend_full_mod

    post_calls = []
    monkeypatch.setattr(
        ascend_full_mod,
        "mega_verify_and_post",
        lambda *a, **kw: post_calls.append(kw) or (a[0], a[1], a[2]),
    )
    backend._sampling_workspace = ws
    logits_out = SimpleNamespace(
        next_token_logits=torch.zeros((8, 16), dtype=torch.float32),
        untransposed_vocab_size=16,
        _deferred_nan_audit=None,
    )
    sampling_info = SimpleNamespace(
        vocab_mask=None,
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
        batch_row_offset=0,
    )
    eager_flags = torch.tensor([5, 0], dtype=torch.int32)
    backend.verify_and_post(
        logits_out,
        sampling_info,
        torch.zeros((2, 4), dtype=torch.int32),
        post_args={
            "pack_d2h_meta": True,
            "advance_frontier": True,
            "nan_flags": eager_flags,
        },
    )
    assert post_calls[-1]["nan_flags"] is eager_flags
    assert post_calls[-1]["write_nan_zero"] is False
    assert post_calls[-1]["clamp_predicts"] is True
    assert post_calls[-1]["advance_frontier"] is True
    assert backend.last_verify_flags == (True, True, True, False)

    monkeypatch.setattr(
        NanGuard,
        "consume_deferred_logits_audit",
        staticmethod(lambda lo: (SimpleNamespace(flags=eager_flags), None)),
    )
    backend.verify_and_post(
        logits_out,
        sampling_info,
        torch.zeros((2, 4), dtype=torch.int32),
        post_args={
            "pack_d2h_meta": True,
            "advance_frontier": True,
            "nan_flags": eager_flags,
        },
    )
    assert post_calls[-1]["nan_flags"].data_ptr() == backend._nan_flags_pack_buf.data_ptr()
    assert post_calls[-1]["write_nan_zero"] is True
    assert backend.last_verify_flags == (True, True, True, True)


def test_model_executor_skips_clamp_frontier_and_fences_prev_d2h_event(monkeypatch):
    from contextlib import nullcontext
    import tokenspeed.runtime.execution.model_executor as me_mod
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    frontier_calls = []
    monkeypatch.setattr(
        me_mod, "advance_accepted_frontier", lambda *a, **kw: frontier_calls.append(a)
    )

    executor = object.__new__(ModelExecutor)
    executor.drafter = SimpleNamespace()
    executor.runtime_states = SimpleNamespace(
        ngram_accepted_tokens=None,
        valid_cache_lengths=torch.zeros((4,), dtype=torch.int32),
    )
    executor.input_buffers = SimpleNamespace(state_write_padding_pool_index=3)
    layout = SimpleNamespace(num_prefill_outputs=0, num_decodes=0)
    executor._last_step_mega_frontier_advanced = True
    ModelExecutor._update_runtime_state(
        executor,
        torch.zeros((2,), dtype=torch.int64),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.ones((2,), dtype=torch.int32),
        torch.ones((2,), dtype=torch.int32),
        0,
        output_layout=layout,
    )
    assert frontier_calls == []
    executor._last_step_mega_frontier_advanced = False
    ModelExecutor._update_runtime_state(
        executor,
        torch.zeros((2,), dtype=torch.int64),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.ones((2,), dtype=torch.int32),
        torch.ones((2,), dtype=torch.int32),
        0,
        output_layout=layout,
    )
    assert len(frontier_calls) == 1

    # Verify execute_forward_op skips clamp_, uses _d2h_stream, and fences _prev_d2h_event before forward_step.
    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        vocab_size=16,
        max_bs=4,
        max_req_pool_size=8,
        max_draft_tokens_per_req=4,
        device="cpu",
    )
    backend = AscendFullSamplingBackend(cfg)
    backend._predict_buf[:8].copy_(torch.tensor([1, 2, 3, 4, 5, 6, 7, 99], dtype=torch.int32))
    backend._accept_length_buf[:2].copy_(torch.tensor([2, 3], dtype=torch.int32))
    backend._request_ends_pack_buf[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    backend._nan_flags_pack_buf[:2].copy_(torch.tensor([0, 4], dtype=torch.int32))

    timeline = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            timeline.append((self.name, "wait_stream", other.name))

        def wait_event(self, ev):
            timeline.append((self.name, "wait_event", ev.tag))

    class _FakeEvent:
        _next = 0

        def __init__(self):
            _FakeEvent._next += 1
            self.tag = f"ev{_FakeEvent._next}"

        def record(self, stream=None):
            timeline.append((getattr(stream, "name", "exec"), "record", self.tag))

        def synchronize(self):
            pass

    exec_stream = _FakeStream("exec")
    d2h_stream = _FakeStream("d2h")

    class _ForwardStepStub:
        draft_overlap = None
        draft_attn_backend = None
        last_graph_bs = 2
        _last_mega_verify_flags = (True, True, True, True)

        def plan_mega_interstep(self, bs, ctx):
            return {
                "use_graph": True,
                "padded_bs": bs,
                "actual_bs": bs,
                "uniform_input_length": 4,
                "padding_slot": 0,
                "decode_query_tokens": None,
                "packed": False,
                "moe_specs": [],
                "mega_moe_live_requests": None,
            }

        def collect_mega_decode_ops(self, *args, **kwargs):
            return {
                "table_entries": [],
                "unpacked_tables": {},
                "kda_op": None,
                "kda_qsl_op": None,
                "tls_op": None,
                "tls_group_idx": -1,
                "finalize": lambda: None,
            }

        def can_run(self, bs, ctx):
            return True

        def padded_bs(self, bs, ctx):
            return bs

        def __call__(self, *, bs, **kwargs):
            timeline.append(("exec", "forward_step", bs))
            return (
                backend._predict_buf[: bs * 4].view(bs, 4),
                backend._accept_length_buf[:bs],
                None,
                None,
                None,
            )

    ex = object.__new__(ModelExecutor)
    ex.device = "npu"
    ex.device_module = SimpleNamespace(
        stream=lambda s: nullcontext(),
        Event=_FakeEvent,
        Stream=lambda: d2h_stream,
    )
    ex.execution_stream = exec_stream
    ex.default_stream = _FakeStream("default")
    ex._d2h_stream = d2h_stream
    ex._prev_d2h_event = None
    ex.log_step = 0
    ex.config = SimpleNamespace(
        grammar_backend="none",
        output_length=4,
        query_shard_size=1,
        overlap_schedule_depth=0,
        spec_algo=None,
        spec_num_tokens=4,
    )
    ex.tree_spec = None
    ex._validate_page_ids = False
    ex.drafter = None
    ex.dspark_context_producer = None
    ex.sampling_backend = backend
    ex.runtime_states = SimpleNamespace(
        future_parent_map=None,
        future_draft_q=None,
        valid_cache_lengths=torch.zeros((4,), dtype=torch.int32),
        future_input_map=torch.zeros((4, 4), dtype=torch.int32),
        has_request_token_history=False,
        input_vocab_size=16,
        vocab_size=16,
        stopped=torch.zeros((4,), dtype=torch.bool),
        spec_candidates_ready=torch.zeros((4,), dtype=torch.bool),
        bind_stop_criteria=lambda *a, **kw: None,
    )
    ex.input_buffers = SimpleNamespace(
        ngram_previous_tokens_buf=None,
        mm_pad_substitute_ids={},
        positions_buf=torch.zeros((8,), dtype=torch.int64),
        seq_lens_buf=torch.zeros((4,), dtype=torch.int32),
        req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
        input_ids_buf=torch.zeros((8,), dtype=torch.int32),
        mrope_positions_buf=None,
        execution_slots_buf=torch.zeros((4,), dtype=torch.int64),
        state_write_req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
        input_lengths_buf=torch.ones((4,), dtype=torch.int32),
        state_write_padding_pool_index=3,
        max_bs=4,
        max_num_tokens=32,
        execution_slot_padding=3,
        _row_slots=[torch.zeros((4,), dtype=torch.int64)],
        input_start_offsets_buf=None,
        active_request_mask_buf=None,
        force_single_token_verify_buf=torch.zeros((4,), dtype=torch.bool),
        set_fresh_execution_slots_count=lambda n: None,
        fill_input_buffers=lambda *a, **kw: None,
        load_round_inputs=lambda *a, **kw: None,
        fresh_execution_slots=lambda: torch.zeros((0,), dtype=torch.int64),
        stage_input_buffers=lambda *a, **kw: (None, None),
        extend_prefix_lens_buf=torch.zeros((0,), dtype=torch.int32),
        extend_prefix_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_seq_lens_buf=torch.zeros((0,), dtype=torch.int32),
        extend_seq_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_prompt_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_state_checkpoint_lens_cpu=torch.zeros((0,), dtype=torch.int32),
    )
    ex.nan_guard = SimpleNamespace(
        is_enabled=True,
        reset=lambda bs: None,
        flags=torch.zeros((4,), dtype=torch.int32),
        flags_cpu=torch.zeros((2,), dtype=torch.int32),
    )
    ex.attn_backend = SimpleNamespace(
        reset_request_workspace=lambda *a, **kw: None,
        reset_execution_workspace=lambda *a, **kw: None,
    )
    ex.token_to_kv_pool = SimpleNamespace()
    ex.model_runner = SimpleNamespace(
        mapping=SimpleNamespace(requires_forward_coordination=False)
    )
    ex.memory_saver_adapter = SimpleNamespace()
    ex._cache_runtime_contract = SimpleNamespace()
    ex.grammar_runtime = None
    ex.mm_runtime = SimpleNamespace(build_positions_override=lambda **kw: None)
    ex.request_ends = torch.zeros((4,), dtype=torch.int32)
    ex.forward_step = _ForwardStepStub()
    ex._reset_valid_cache_length = lambda op: None
    ex._stage_mega_interstep_h2d = lambda *a, **kw: (
        SimpleNamespace(tables=lambda **kw2: {}),
        torch.zeros((2,), dtype=torch.int64),
        torch.zeros((2,), dtype=torch.int64),
        None,
        0,
        None,
        [],
    )
    ex._state_group_ids = lambda: ()
    ex.complete_pending_drafting = lambda: None
    ex._build_sampling_info = lambda bs, ne: SimpleNamespace()
    ex._log_dp_sampling_route = lambda bs, ctx: None
    ex._update_runtime_state = lambda **kw: None

    import tokenspeed_kernel_npu.ops.metadata as npu_meta_mod

    monkeypatch.setattr(
        npu_meta_mod,
        "mega_interstep_decode_prep",
        lambda **kw: timeline.append(("exec", "mega_interstep_decode_prep")),
    )
    monkeypatch.setattr(backend, "prepare_step", lambda *a, **kw: None)
    monkeypatch.setattr(
        me_mod,
        "build_managed_cache_metadata",
        lambda *a, **kw: SimpleNamespace(tables=lambda **kw: {}),
    )
    monkeypatch.setattr(me_mod, "setup_grammar_step", lambda **kw: None)

    forward_op = SimpleNamespace(
        num_extends=lambda: 0,
        input_lengths=[4, 4],
        request_ids=[1, 2],
        request_pool_indices=[0, 1],
        decode_input_ids=None,
        extend_prefix_lens=[],
        prefill_lengths=[],
    )
    res1 = ModelExecutor.execute_forward_op(
        ex,
        forward_op,
        [],
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=[1, 2],
    )
    # clamp_ was skipped so sentinel 99 in device _predict_buf stayed 99 in output_tokens!
    assert int(res1.output_tokens[1, 3].item()) == 99
    assert res1.output_request_ends.tolist() == [0, 1]
    assert res1.output_nan_flags.tolist() == [0, 4]
    assert ex._prev_d2h_event is res1.copy_event
    assert ("d2h", "wait_stream", "exec") in timeline
    assert ("d2h", "record", res1.copy_event.tag) in timeline

    # Step 2 fences _prev_d2h_event on execution_stream after mega_interstep_decode_prep and before forward_step.
    timeline.clear()
    ModelExecutor.execute_forward_op(
        ex,
        forward_op,
        [],
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=[1, 2],
    )
    prep_idx = timeline.index(("exec", "mega_interstep_decode_prep"))
    wait_idx = timeline.index(("exec", "wait_event", res1.copy_event.tag))
    step_idx = timeline.index(("exec", "forward_step", 2))
    assert prep_idx < wait_idx < step_idx


def test_run_sampling_advance_frontier_and_force_single_token_mask(monkeypatch):
    import tokenspeed.runtime.execution.model_executor as me_mod
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )

    monkeypatch.setattr(me_mod, "is_current_stream_capturing", lambda dev: False)

    class _Drafter(BaseDrafter):
        supports_mega_post_verify_prep = True

        def __init__(self):
            self.draft_sampler = None
            self._context_written = False

        def prepare_mega_post_verify_args(self, ctx):
            return {"embeds_out": torch.zeros((ctx.bs * 4, 8)), "residual_out": None}

        def complete_mega_post_verify_prep(self, ctx, post_args):
            pass

    seen_post_args = []
    sampling_backend = object.__new__(AscendFullSamplingBackend)
    sampling_backend.config = SimpleNamespace(
        enable_output_cumulative_probs=False,
        enable_output_logprobs=False,
    )
    sampling_backend.has_mega_verify_and_post_for = lambda *a, **kw: True
    sampling_backend.verify_and_post = (
        lambda logits_output, sampling_info, candidates, post_args: (
            seen_post_args.append(post_args),
            torch.ones((candidates.shape[0], candidates.shape[1]), dtype=torch.int32),
            torch.ones((candidates.shape[0],), dtype=torch.int32),
        )[1:]
    )

    class _FakeRS(RuntimeStates):
        pass

    rs = object.__new__(_FakeRS)
    rs.valid_cache_lengths = torch.zeros((8,), dtype=torch.int32)
    rs.stop_token_ids = torch.zeros((8,), dtype=torch.int32)
    rs.token_limits = torch.zeros((8,), dtype=torch.int32)
    rs.stopped = torch.zeros((8,), dtype=torch.bool)
    rs.vocab_size = 32
    rs.ngram_accepted_tokens = None

    drafter = _Drafter()
    executor = object.__new__(ModelExecutor)
    executor.device = "cpu"
    executor.drafter = drafter
    executor.sampling_backend = sampling_backend
    executor.tree_spec = None
    executor.full_vocab_topk = None
    executor._simulated_accept_length = None
    executor._mega_post_verify_applied = False
    executor.request_ends = torch.zeros((4,), dtype=torch.int32)
    executor.nan_guard = SimpleNamespace(is_enabled=False, flags=None)
    force_buf = torch.tensor([True, False, True, False], dtype=torch.bool)
    executor.input_buffers = SimpleNamespace(
        force_single_token_verify_buf=force_buf,
        state_write_req_pool_indices_buf=torch.arange(4, dtype=torch.int32),
        state_write_padding_pool_index=3,
    )
    executor.runtime_states = rs

    ctx = SimpleNamespace(
        num_extends=0,
        bs=2,
        decode_query_indptr=None,
        decode_input_ids=None,
        output_layout=SimpleNamespace(decode_width=4, num_prefill_outputs=0),
    )
    logits_output = SimpleNamespace(input_token_logprobs=None)
    candidates = torch.zeros((2, 4), dtype=torch.int32)
    sampling_info = SimpleNamespace(vocab_mask=None)

    # 1. draft_sampler is None and _context_written is False -> advance_frontier=False, force_single_token_mask ALWAYS passed even when decode_input_ids is None.
    executor._run_sampling(logits_output, sampling_info, ctx, candidates)
    assert seen_post_args[-1]["advance_frontier"] is False
    assert seen_post_args[-1]["force_single_token_mask"].data_ptr() == force_buf[:2].data_ptr()

    # 2. draft_sampler is present and _context_written is True -> advance_frontier=False (avoids double-advance in DraftProposalSampler.prepare_round).
    drafter.draft_sampler = object()
    drafter._context_written = True
    executor._run_sampling(logits_output, sampling_info, ctx, candidates)
    assert seen_post_args[-1]["advance_frontier"] is False

    # 3. draft_sampler is None and _context_written is True -> advance_frontier=True.
    drafter.draft_sampler = None
    drafter._context_written = True
    executor._run_sampling(logits_output, sampling_info, ctx, candidates)
    assert seen_post_args[-1]["advance_frontier"] is True

    # 4. InputBuffers.fill_dummy_decode_buffers zeroes force_single_token_verify_buf[:batch_size].
    from tokenspeed.runtime.execution.input_buffer import InputBuffers

    fake_ib = SimpleNamespace(
        ngram_previous_tokens_buf=None,
        input_ids_buf=torch.zeros((16,), dtype=torch.int32),
        positions_buf=torch.zeros((16,), dtype=torch.int64),
        mrope_positions_buf=torch.zeros((3, 16), dtype=torch.int64),
        input_lengths_buf=torch.ones((4,), dtype=torch.int32),
        force_single_token_verify_buf=torch.ones((4,), dtype=torch.bool),
        state_write_req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
        state_write_padding_pool_index=3,
        seq_lens_buf=torch.ones((4,), dtype=torch.int32),
        reset_row_slots=lambda: None,
    )
    InputBuffers.fill_dummy_decode_buffers(fake_ib, batch_size=2, total_tokens=8)
    assert fake_ib.force_single_token_verify_buf[:2].tolist() == [False, False]
    assert fake_ib.force_single_token_verify_buf[2:].tolist() == [True, True]


def test_execute_idle_forward_waits_prev_d2h_event():
    from contextlib import nullcontext
    from tokenspeed.runtime.execution.model_executor import ModelExecutor

    timeline = []

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            timeline.append((self.name, "wait_stream", other.name))

        def wait_event(self, ev):
            timeline.append((self.name, "wait_event", ev.tag))

    prev_ev = SimpleNamespace(tag="prev_d2h_ev", synchronize=lambda: None)
    exec_stream = _FakeStream("exec")

    ex = object.__new__(ModelExecutor)
    ex.device = "cpu"
    ex.device_module = SimpleNamespace(stream=lambda s: nullcontext())
    ex.execution_stream = exec_stream
    ex.default_stream = _FakeStream("default")
    ex._prev_d2h_event = prev_ev
    ex.attn_backend = SimpleNamespace()
    ex.token_to_kv_pool = SimpleNamespace()
    ex.config = SimpleNamespace(output_length=4)
    ex.grammar_runtime = None
    ex.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.zeros((4,), dtype=torch.int32),
        vocab_size=32,
    )
    ex.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
        extend_prefix_lens_buf=torch.zeros((0,), dtype=torch.int32),
        extend_prefix_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_seq_lens_buf=torch.zeros((0,), dtype=torch.int32),
        extend_seq_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_prompt_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        fill_dummy_decode_buffers=lambda **kw: timeline.append(("exec", "fill_dummy")),
    )

    class _IdleForwardStep:
        def can_run(self, bs, ctx):
            return True

        def padded_bs(self, bs, ctx):
            return 4

        def __call__(self, *args, **kwargs):
            timeline.append(("exec", "forward_step_idle"))

    ex.forward_step = _IdleForwardStep()
    dp_meta = SimpleNamespace(
        global_num_tokens=[0],
        global_batch_size=[0],
        global_num_decodes=[0],
        all_decode_or_idle=True,
    )
    ModelExecutor.execute_idle_forward(ex, dp_meta)
    assert ex._prev_d2h_event is None
    wait_idx = timeline.index(("exec", "wait_event", "prev_d2h_ev"))
    step_idx = timeline.index(("exec", "forward_step_idle"))
    assert wait_idx < step_idx


def test_execute_forward_op_resets_stale_mega_flags_and_dirty_force_single(monkeypatch):
    from contextlib import nullcontext
    import tokenspeed.runtime.execution.model_executor as me_mod
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    cfg = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        enable_speculative_sampling=False,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        vocab_size=16,
        max_bs=4,
        max_req_pool_size=8,
        max_draft_tokens_per_req=4,
        device="cpu",
    )
    backend = AscendFullSamplingBackend(cfg)
    backend._predict_buf[:8].copy_(torch.tensor([1, 2, 3, 4, 5, 6, 7, 99], dtype=torch.int32))
    backend._accept_length_buf[:2].copy_(torch.tensor([2, 3], dtype=torch.int32))
    backend._request_ends_pack_buf[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))

    update_frontier_states = []

    class _FakeEvent:
        def record(self, stream=None):
            pass

        def synchronize(self):
            pass

    class _ForwardStepFallback:
        draft_overlap = None
        draft_attn_backend = None
        last_graph_bs = 2
        _last_mega_verify_flags = (False, False, False, False)

        def plan_mega_interstep(self, bs, ctx):
            return {
                "use_graph": True,
                "padded_bs": bs,
                "actual_bs": bs,
                "uniform_input_length": 4,
                "padding_slot": 0,
                "decode_query_tokens": None,
                "packed": False,
                "moe_specs": [],
                "mega_moe_live_requests": None,
            }

        def collect_mega_decode_ops(self, *args, **kwargs):
            return {
                "table_entries": [],
                "unpacked_tables": {},
                "kda_op": None,
                "kda_qsl_op": None,
                "tls_op": None,
                "tls_group_idx": -1,
                "finalize": lambda: None,
            }

        def can_run(self, bs, ctx):
            return True

        def padded_bs(self, bs, ctx):
            return bs

        def __call__(self, *, bs, **kwargs):
            return (
                backend._predict_buf[: bs * 4].view(bs, 4),
                backend._accept_length_buf[:bs],
                None,
                None,
                None,
            )

    ex = object.__new__(ModelExecutor)
    ex.device = "npu"
    ex.device_module = SimpleNamespace(
        stream=lambda s: nullcontext(),
        Event=_FakeEvent,
        Stream=lambda: SimpleNamespace(wait_stream=lambda o: None),
    )
    ex.execution_stream = SimpleNamespace(
        wait_stream=lambda o: None, wait_event=lambda e: None
    )
    ex.default_stream = SimpleNamespace()
    ex._d2h_stream = SimpleNamespace(wait_stream=lambda o: None)
    ex._prev_d2h_event = None
    ex._last_step_mega_post_verified = True
    ex._last_step_mega_frontier_advanced = True
    ex._last_step_mega_packed_d2h = True
    ex._last_step_mega_packed_nan = True
    ex._force_single_token_dirty = False
    ex.log_step = 0
    ex.config = SimpleNamespace(
        grammar_backend="none",
        output_length=4,
        query_shard_size=1,
        overlap_schedule_depth=0,
        spec_algo=None,
        spec_num_tokens=4,
    )
    ex.tree_spec = None
    ex._validate_page_ids = False
    ex.drafter = None
    ex.dspark_context_producer = None
    ex.sampling_backend = backend
    ex.runtime_states = SimpleNamespace(
        future_parent_map=None,
        future_draft_q=None,
        valid_cache_lengths=torch.zeros((4,), dtype=torch.int32),
        future_input_map=torch.zeros((4, 4), dtype=torch.int32),
        has_request_token_history=False,
        input_vocab_size=16,
        vocab_size=16,
        stopped=torch.zeros((4,), dtype=torch.bool),
        spec_candidates_ready=torch.zeros((4,), dtype=torch.bool),
        bind_stop_criteria=lambda *a, **kw: None,
    )
    force_buf = torch.tensor([True, True, False, False], dtype=torch.bool)
    ex.input_buffers = SimpleNamespace(
        ngram_previous_tokens_buf=None,
        mm_pad_substitute_ids={},
        positions_buf=torch.zeros((8,), dtype=torch.int64),
        seq_lens_buf=torch.zeros((4,), dtype=torch.int32),
        req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
        input_ids_buf=torch.zeros((8,), dtype=torch.int32),
        mrope_positions_buf=None,
        execution_slots_buf=torch.zeros((4,), dtype=torch.int64),
        state_write_req_pool_indices_buf=torch.zeros((4,), dtype=torch.int64),
        input_lengths_buf=torch.ones((4,), dtype=torch.int32),
        state_write_padding_pool_index=3,
        max_bs=4,
        max_num_tokens=32,
        execution_slot_padding=3,
        _row_slots=[torch.zeros((4,), dtype=torch.int64)],
        input_start_offsets_buf=None,
        active_request_mask_buf=None,
        force_single_token_verify_buf=force_buf,
        set_fresh_execution_slots_count=lambda n: None,
        fill_input_buffers=lambda *a, **kw: None,
        load_round_inputs=lambda *a, **kw: None,
        fresh_execution_slots=lambda: torch.zeros((0,), dtype=torch.int64),
        stage_input_buffers=lambda *a, **kw: (None, None),
        extend_prefix_lens_buf=torch.zeros((0,), dtype=torch.int32),
        extend_prefix_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_seq_lens_buf=torch.zeros((0,), dtype=torch.int32),
        extend_seq_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_replay_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_prompt_lens_cpu=torch.zeros((0,), dtype=torch.int32),
        extend_state_checkpoint_lens_cpu=torch.zeros((0,), dtype=torch.int32),
    )
    ex.nan_guard = SimpleNamespace(
        is_enabled=False,
        reset=lambda bs: None,
        flags=torch.zeros((4,), dtype=torch.int32),
        flags_cpu=None,
    )
    ex.attn_backend = SimpleNamespace(
        reset_request_workspace=lambda *a, **kw: None,
        reset_execution_workspace=lambda *a, **kw: None,
    )
    ex.token_to_kv_pool = SimpleNamespace()
    ex.model_runner = SimpleNamespace(
        mapping=SimpleNamespace(requires_forward_coordination=False)
    )
    ex.memory_saver_adapter = SimpleNamespace()
    ex._cache_runtime_contract = SimpleNamespace()
    ex.grammar_runtime = None
    ex.mm_runtime = SimpleNamespace(build_positions_override=lambda **kw: None)
    ex.request_ends = torch.tensor([7, 8, 0, 0], dtype=torch.int32)
    ex.forward_step = _ForwardStepFallback()
    ex._reset_valid_cache_length = lambda op: None
    ex._stage_mega_interstep_h2d = lambda *a, **kw: (
        SimpleNamespace(tables=lambda **kw2: {}),
        torch.zeros((2,), dtype=torch.int64),
        torch.zeros((2,), dtype=torch.int64),
        None,
        0,
        torch.zeros((2,), dtype=torch.int32) if kw.get("decode_input_ids") is not None else None,
        [],
    )
    ex._state_group_ids = lambda: ()
    ex.complete_pending_drafting = lambda: None
    ex._build_sampling_info = lambda bs, ne: SimpleNamespace()
    ex._log_dp_sampling_route = lambda bs, ctx: None
    ex._update_runtime_state = lambda **kw: update_frontier_states.append(
        ex._last_step_mega_frontier_advanced
    )

    import tokenspeed_kernel_npu.ops.metadata as npu_meta_mod

    monkeypatch.setattr(npu_meta_mod, "mega_interstep_decode_prep", lambda **kw: None)
    monkeypatch.setattr(backend, "prepare_step", lambda *a, **kw: None)

    op_with_did = SimpleNamespace(
        num_extends=lambda: 0,
        input_lengths=[4, 4],
        request_ids=[1, 2],
        request_pool_indices=[0, 1],
        decode_input_ids=[10, 11],
        extend_prefix_lens=[],
        prefill_lengths=[],
    )
    res = ModelExecutor.execute_forward_op(
        ex,
        op_with_did,
        [],
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=[1, 2],
    )
    # Fallback replay (False, False, False, False) cleared stale True flags:
    # clamp_ ran (99 -> 15), frontier_advanced was False, and non-packed request_ends [7, 8] was used.
    assert update_frontier_states == [False]
    assert int(res.output_tokens[1, 3].item()) == 15
    assert res.output_request_ends.tolist() == [7, 8]
    assert ex._force_single_token_dirty is True

    # Next step has decode_input_ids=None -> clears dirty force_single_token_verify_buf!
    op_no_did = SimpleNamespace(
        num_extends=lambda: 0,
        input_lengths=[4, 4],
        request_ids=[1, 2],
        request_pool_indices=[0, 1],
        decode_input_ids=None,
        extend_prefix_lens=[],
        prefill_lengths=[],
    )
    ModelExecutor.execute_forward_op(
        ex,
        op_no_did,
        [],
        ngram_inputs=None,
        request_history_seeds=None,
        input_logprob_plan=None,
        sampled_top_k=0,
        stop_criteria=(),
        admission_ids=[1, 2],
    )
    assert ex._force_single_token_dirty is False
    assert force_buf.tolist() == [False, False, False, False]


def test_has_mega_verify_and_post_for_none_logits(monkeypatch):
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
    logits_output = SimpleNamespace(
        next_token_logits=None,
        logits_layout_plan=None,
        input_token_logprobs=None,
    )
    assert backend.has_mega_verify_and_post_for(logits_output, 1, 8) is False
