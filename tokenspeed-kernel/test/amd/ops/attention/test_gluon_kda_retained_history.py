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

"""Retained AMD KDA against eager convolution and delta-rule references."""

from __future__ import annotations

import importlib

import pytest
import torch
from kda_retained_reference import (
    make_qkv_ring,
    prepare_history,
    replay_length,
    retained_slot_state,
    snapshot,
)
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaQkvRing,
    KdaRetainedHistory,
    KdaRetainedRecords,
    apply_kda_output_norm,
    kda_fused_paged_verify,
    resolve_kda_batched_retained_commit,
)
from utils import assert_no_triton_compile, is_cdna4, is_cdna5

if not (is_cdna4() or is_cdna5()):
    pytest.skip("requires gfx950 or gfx1250", allow_module_level=True)

from tokenspeed_kernel.ops.attention.kda import gluon as api

ARCH = "gfx950" if is_cdna4() else "gfx1250"
DECODE = importlib.import_module(
    f"tokenspeed_kernel_amd.ops.{ARCH}.attention.kda.decode"
)
from tokenspeed_kernel.ops.attention.kda._triton import retained as prepared
from tokenspeed_kernel_amd.ops import _kda_records as records

# The verify with the prepare ahead of it, then the commit's single launch.
VERIFY_KERNELS = (
    getattr(DECODE, f"gluon_kda_fused_paged_verify_nostore_vmajor_{ARCH}"),
    prepared.retained_batched_prepare_kernel,
)
COMMIT_KERNELS = (records.retained_batched_commit_kernel,)
KERNELS = VERIFY_KERNELS + COMMIT_KERNELS
VERIFY = getattr(api, f"gluon_kda_retained_verify_{ARCH}")


def _reconstruct(base, history, slot, length):
    current = base.clone()
    for t in range(length):
        current = current * history.decay[slot, :, t, None, :]
        current = (
            current
            + history.correction[slot, :, t, :, None] * history.key[slot, :, t, None, :]
        )
    return current


def _reference(qkv, weights, conv, gate, beta, a, bias, state, lower_bound):
    outputs, states, us, keys, decays = [], [], [], [], []
    taps = conv.float().clone()
    for t in range(qkv.shape[0]):
        current = qkv[t].float()
        value = (taps * weights[:, :3]).sum(-1) + current * weights[:, 3]
        value = torch.nn.functional.silu(value).to(qkv.dtype).float()
        q, k, v = value.reshape(3, -1, 128).unbind(0)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * 128**-0.5
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        g = gate[t].float().reshape(-1, 128) + bias
        log_decay = (
            lower_bound * torch.sigmoid(a.exp()[:, None] * g)
            if lower_bound is not None
            else -a.exp()[:, None] * torch.nn.functional.softplus(g)
        )
        decay = log_decay.exp()
        state = state * decay[:, None, :]
        u = beta[t].float().sigmoid()[:, None] * (
            v - torch.einsum("hvk,hk->hv", state, k)
        )
        state = state + u[:, :, None] * k[:, None, :]
        outputs.append(torch.einsum("hvk,hk->hv", state, q))
        states.append(state.clone())
        us.append(u)
        keys.append(k)
        decays.append(decay)
        taps = torch.cat((taps[:, 1:], current[:, None]), -1)
    return (
        torch.stack(outputs),
        states,
        torch.stack(us),
        torch.stack(keys),
        torch.stack(decays),
    )


def _arena(value, step):
    # Keep channels strided too: retained storage is an arbitrary arena view.
    backing = torch.empty(
        tuple(step * n for n in value.shape), device=value.device, dtype=value.dtype
    )
    view = backing[tuple(slice(None, None, step) for _ in value.shape)]
    view.copy_(value)
    return view


def _case(
    capacity,
    width,
    initial_length,
    accepted_rounds,
    *,
    cross_page,
    strided,
    projected,
    lower_bound,
    lengths=None,
    graph=False,
    null_row=False,
    guard=False,
    arena_step=2,
    ended_rows=None,
    both_gates=False,
    state_dtype=torch.float32,
    output_norm=False,
):
    torch.manual_seed(611)
    heads, dim = 1, 128
    lengths = [width] if lengths is None else lengths
    batch = len(lengths)
    pages = batch + 2
    source = torch.ones(batch, dtype=torch.int32, device="cuda")
    if not cross_page:
        source = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
    live = torch.arange(
        2 if cross_page else 1,
        batch + (2 if cross_page else 1),
        dtype=torch.int32,
        device="cuda",
    )
    state = (torch.randn(pages, heads, dim, dim, device="cuda") * 0.02).to(state_dtype)
    conv = torch.randn(pages, 3 * heads * dim, 3, device="cuda").bfloat16()
    slots = torch.arange(batch, device="cuda", dtype=torch.int64)
    # Rows index a pool of record slots; the batched prepare and commit need
    # at least one slot even when the batch is empty.
    slot_count = max(batch, 1)
    u = torch.randn(slot_count, heads, capacity, dim, device="cuda") * 0.02
    key = torch.nn.functional.normalize(torch.randn_like(u), dim=-1)
    decay = torch.rand_like(key) * 0.2 + 0.7
    # One accepted count per request slot, beside its ring state (unseeded).
    # Rows that share the dense source page start with empty histories.
    length = replay_length(slot_count, pad=arena_step if strided else 0)
    length.fill_(initial_length)
    if cross_page and batch > 1:
        length.zero_()
    if strided:
        u, key, decay, live, slots = [
            _arena(x, arena_step) for x in (u, key, decay, live, slots)
        ]
        source = _arena(source, arena_step)
    history = KdaRetainedHistory(u, key, decay, length, live, slots)
    # Each slot's pre-convolution ring; the prepare seeds it from the source.
    qkv_ring = make_qkv_ring(history, batch, 3 * heads * dim, width=width)
    qkv_ring_rows = width + 3
    # Deliberately wrong live convolution must never affect a cross-page verify.
    if cross_page:
        conv[live.long()] = 11
    if null_row:
        source[-1] = 0
    expected = [
        _reconstruct(state[page], history, slot, int(length[slot]))
        for page, slot in zip(source.tolist(), slots.tolist())
    ]
    expected_conv = [conv[int(s)].clone() for s in source]
    weights = torch.randint(-3, 4, (3 * heads * dim, 4), device="cuda").float() * 0.125
    a = torch.randn(heads, device="cuda") * 0.1 - 2
    bias = torch.randn(heads, dim, device="cuda") * 0.1
    starts_list = [0]
    for n in lengths:
        starts_list.append(starts_list[-1] + n)
    starts = torch.tensor(starts_list, device="cuda", dtype=torch.int32)
    if strided:
        starts = _arena(starts, arena_step)
    source_state, source_conv = state[1].clone(), conv[1].clone()
    for round_idx, accepted in enumerate(accepted_rounds):
        tokens = starts_list[-1]
        mixed = (
            torch.randint(-8, 9, (tokens, 3 * heads * dim), device="cuda").bfloat16()
            * 0.125
        )
        beta = torch.randn(tokens, heads, device="cuda").bfloat16()
        f_a = torch.randint(-2, 3, (tokens, dim), device="cuda").bfloat16() * 0.125
        f_b = torch.randint(-2, 3, (heads * dim, dim), device="cuda").bfloat16() * 0.125
        gate = (
            torch.nn.functional.linear(f_a, f_b)
            if projected
            else torch.randn(tokens, heads * dim, device="cuda").bfloat16()
        )
        before = state.clone()
        conv_before = conv.clone()
        old_lengths = [int(length[int(slot), 0]) for slot in slots]
        references = []
        for r, n in enumerate(lengths):
            if n and int(source[r]) > 0:
                begin, end = starts_list[r : r + 2]
                # A count the verify cannot read whole folds into the page.
                if old_lengths[r] > capacity - width:
                    expected[r] = expected[r].to(state_dtype).float()
                references.append(
                    _reference(
                        mixed[begin:end],
                        weights,
                        expected_conv[r],
                        gate[begin:end],
                        beta[begin:end],
                        a,
                        bias,
                        expected[r],
                        lower_bound,
                    )
                )
            else:
                references.append(None)
        kwargs = dict(
            mixed_qkv=mixed,
            qkv_ring=qkv_ring,
            conv_weights=weights,
            raw_g=None if projected else gate,
            f_a_out=f_a if projected else None,
            f_b_weight=f_b if projected else None,
            beta_logits=beta,
            A_log=a,
            dt_bias=bias,
            state_pool=state,
            read_indices=source,
            query_start_loc=starts,
            retained_history=history,
            num_heads=heads,
            head_dim=dim,
            draft_token_num=width,
            lower_bound=lower_bound,
        )
        norm = None
        if output_norm:
            norm = KdaOutputNorm(
                gate=torch.randn(tokens, heads * dim, device="cuda").bfloat16(),
                weight=torch.randn(dim, device="cuda").bfloat16(),
                eps=1e-5,
            )

            def verify_with_norm(**inputs):
                retained = KdaRetainedRecords(
                    qkv_ring=inputs.pop("qkv_ring"),
                    history=inputs.pop("retained_history"),
                    query_start_loc=inputs.pop("query_start_loc"),
                )
                inputs["g_raw"] = inputs.pop("raw_g")
                return kda_fused_paged_verify(
                    **inputs,
                    retained_records=retained,
                    output_norm=norm,
                    recurrent_layout="v_major",
                    override=None,
                    solution=None,
                )

            verified = verify_with_norm
        else:
            verified = VERIFY

        def verify(**inputs):
            # Serving readies the history and the ring before every verify round.
            prepare_history(
                inputs["state_pool"],
                inputs["retained_history"],
                inputs["read_indices"],
                inputs["query_start_loc"],
                draft_token_num=width,
                conv=conv,
                qkv_ring=inputs["qkv_ring"],
            )
            return verified(**inputs)

        if both_gates:
            kwargs.update(raw_g=gate, f_a_out=f_a, f_b_weight=f_b)
            with pytest.raises(ValueError, match="gate"):
                verify(**kwargs)
            return history
        if guard or graph:
            verify(**kwargs)
        if guard:
            with assert_no_triton_compile(*VERIFY_KERNELS):
                out = verify(**kwargs)
        elif graph:
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture):
                out = verify(**kwargs)
            capture.replay()
        else:
            out = verify(**kwargs)
        torch.testing.assert_close(conv, conv_before, atol=0, rtol=0)
        assert out.shape == (
            (tokens, heads * dim) if output_norm else (1, tokens, heads, dim)
        )
        out_heads = out.reshape(1, tokens, heads, dim)
        for r, ref in enumerate(references):
            dst, src = int(live[r]), int(source[r])
            if ref is None:
                torch.testing.assert_close(state[dst], before[dst], atol=0, rtol=0)
                if n := lengths[r]:
                    begin, end = starts_list[r : r + 2]
                    torch.testing.assert_close(
                        out_heads[0, begin:end],
                        torch.zeros_like(out_heads[0, begin:end]),
                        atol=0,
                        rtol=0,
                    )
                continue
            # A count past capacity - width overflows, a request shorter than
            # the window included: the prepare folds it, and the verify reads
            # none of it. A move that fits copies the source and keeps its
            # records. Only the commit writes the count.
            overflow = old_lengths[r] > capacity - width
            old = 0 if overflow else old_lengths[r]
            assert int(length[int(slots[r]), 0]) == old_lengths[r]
            torch.testing.assert_close(
                state[dst].float(),
                expected[r] if overflow else before[src].float(),
                atol=2e-6,
                rtol=2e-5,
            )
            begin, end = starts_list[r : r + 2]
            target_output = ref[0]
            if norm is not None:
                core = target_output.to(mixed.dtype).float()
                target_output = (
                    (
                        core
                        * torch.rsqrt(core.square().mean(-1, keepdim=True) + norm.eps)
                        * norm.weight.float()
                        * norm.gate[begin:end].reshape(-1, heads, dim).float().sigmoid()
                    )
                    .to(mixed.dtype)
                    .float()
                )
            torch.testing.assert_close(
                out_heads[0, begin:end].float(),
                target_output,
                atol=3e-3 if norm is not None else 2e-3,
                rtol=1e-2 if norm is not None else 5e-3,
            )
            for actual, target in zip((u, key, decay), ref[2:]):
                torch.testing.assert_close(
                    actual[int(slots[r]), :, old : old + lengths[r]],
                    target.transpose(0, 1),
                    atol=3e-6,
                    rtol=3e-5,
                )
        # Each live row's window follows its ring head, wrapping past the last
        # ring row; the three rows before the head hold its convolution taps.
        heads_at_verify = snapshot(history, batch)[:, 1].tolist()
        for r, ref in enumerate(references):
            if ref is None:
                continue
            begin, end = starts_list[r : r + 2]
            slot, head = int(slots[r]), heads_at_verify[r]
            kept = [(head + t) % qkv_ring_rows for t in range(end - begin)]
            torch.testing.assert_close(
                qkv_ring.rows[slot, kept], mixed[begin:end], atol=0, rtol=0
            )
            past = [(head - 3 + i) % qkv_ring_rows for i in range(3)]
            torch.testing.assert_close(
                qkv_ring.rows[slot, past].T, expected_conv[r], atol=0, rtol=0
            )

        records_before = [x.clone() for x in (u, key, decay)]
        dense_before = state.clone()
        counts = torch.full((batch,), accepted, device="cuda", dtype=torch.int32)
        length_before = length.clone()
        conv_before = conv.clone()
        # Serving commits all layers in one batched launch; commit this
        # test's one layer as kda_retained_reference.commit does, building
        # every argument before a CUDA graph captures the launch.
        commit = resolve_kda_batched_retained_commit(
            mixed.dtype, num_heads=heads, head_dim=dim, recurrent_layout="v_major"
        )
        qkv_ring_buf = qkv_ring.rows
        # Each row's request slot follows the record slots. With
        # ``ended_rows`` the request slots lie past the record slots and every
        # flag at a record slot's index is set. The listed rows' requests end
        # in the final round. Any other row reads an unset flag, or (the last
        # row) lies outside the flags: its request did not end.
        request_slots = slots.to(torch.int32)
        request_stopped = torch.zeros(slot_count, device="cuda", dtype=torch.bool)
        ended = set()
        if ended_rows is not None:
            if round_idx == len(accepted_rounds) - 1:
                ended = set(ended_rows)
            request_slots = slot_count + torch.arange(
                batch, device="cuda", dtype=torch.int32
            )
            if batch - 1 not in ended_rows:
                request_slots[-1:] = slot_count + batch
            request_stopped = torch.zeros(
                slot_count + batch, device="cuda", dtype=torch.bool
            )
            request_stopped[:slot_count] = True
            for r in ended:
                request_stopped[slot_count + r] = True
        commit_kwargs = dict(
            descriptors=torch.tensor(
                [
                    [
                        qkv_ring_buf.data_ptr(),
                        conv.data_ptr(),
                        conv.shape[0],
                        qkv_ring_buf.stride(1),
                        conv.stride(0),
                        conv.stride(1),
                        conv.stride(2),
                        state.data_ptr(),
                        *state.stride(),
                        qkv_ring_buf.stride(0),
                    ]
                ],
                device="cuda",
                dtype=torch.uint64,
            ),
            group_indices=torch.zeros(1, device="cuda", dtype=torch.int32),
            read_indices=source[None],
            write_indices=history.live_state_indices[None],
            accepted_length=counts,
            query_start_loc=starts,
            record_slots=history.record_slots,
            record_slot_count=history.length.shape[0],
            # One layer: the records gain a unit layer axis.
            retained_correction=history.correction[:, None],
            retained_key=history.key[:, None],
            retained_decay=history.decay[:, None],
            retained_slot_state=retained_slot_state(history),
            prepared_round_state=snapshot(history, batch),
            request_slots=request_slots,
            request_stopped=request_stopped,
            draft_token_num=width,
            history_capacity=capacity,
            num_heads=heads,
            head_dim=dim,
            conv_width=4,
            conv_state_dtype=conv.dtype,
            recurrent_state_dtype=state.dtype,
        )
        if guard:
            counts.fill_(1)
            commit(**commit_kwargs)
            conv.copy_(conv_before)
            length.copy_(length_before)
            counts.fill_(accepted)
            with assert_no_triton_compile(*COMMIT_KERNELS):
                commit(**commit_kwargs)
        elif graph:
            counts.fill_(1)
            commit(**commit_kwargs)
            conv.copy_(conv_before)
            length.copy_(length_before)
            capture_commit = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture_commit):
                commit(**commit_kwargs)
            conv.copy_(conv_before)
            length.copy_(length_before)
            counts.fill_(accepted)
            capture_commit.replay()
        else:
            commit(**commit_kwargs)
        # Only an ended request's live page gains a dense state.
        unchanged = torch.ones(state.shape[0], device="cuda", dtype=torch.bool)
        unchanged[[int(live[r]) for r in ended]] = False
        torch.testing.assert_close(
            state[unchanged], dense_before[unchanged], atol=0, rtol=0
        )
        for actual, before_record in zip((u, key, decay), records_before):
            torch.testing.assert_close(actual, before_record, atol=0, rtol=0)
        for r, n in enumerate(lengths):
            if not n or references[r] is None:
                dst, slot = int(live[r]), int(slots[r])
                torch.testing.assert_close(conv[dst], conv_before[dst], atol=0, rtol=0)
                torch.testing.assert_close(
                    length[slot], length_before[slot], atol=0, rtol=0
                )
                continue
            take = min(max(1, accepted), n)
            dst = int(live[r])
            # The prepare folded a row shorter than the window as a full one.
            old = 0 if old_lengths[r] > capacity - width else old_lengths[r]

            if take:
                expected[r] = references[r][1][take - 1]
            if take:
                begin = starts_list[r]
                expected_conv[r] = torch.cat(
                    (expected_conv[r], mixed[begin : begin + take].T), -1
                )[:, -3:]
            if r in ended:
                # The records through this round's acceptance fold into the
                # live page, the ring's last three accepted inputs reach its
                # convolution state, and both replay-state fields clear.
                assert retained_slot_state(history)[int(slots[r])].tolist() == [0, 0]
                torch.testing.assert_close(conv[dst], expected_conv[r], atol=0, rtol=0)
                torch.testing.assert_close(
                    state[dst].float(), expected[r], atol=4e-6, rtol=4e-5
                )
                continue
            assert int(length[int(slots[r]), 0]) == old + take
            assert int(retained_slot_state(history)[int(slots[r]), 1]) == (
                (heads_at_verify[r] + take) % qkv_ring_rows + 1
            )
            # Continuing request: the ring's three rows before the published
            # head hold the window, and the commit leaves the live page's
            # convolution state as it was.
            torch.testing.assert_close(conv[dst], conv_before[dst], atol=0, rtol=0)
            published = int(retained_slot_state(history)[int(slots[r]), 1]) - 1
            last = [(published - 3 + i) % qkv_ring_rows for i in range(3)]
            torch.testing.assert_close(
                qkv_ring.rows[int(slots[r]), last].T, expected_conv[r], atol=0, rtol=0
            )
            torch.testing.assert_close(
                _reconstruct(state[dst], history, int(slots[r]), old + take),
                expected[r],
                atol=4e-6,
                rtol=4e-5,
            )
        if cross_page and round_idx == 0:
            torch.testing.assert_close(state[1], source_state, atol=0, rtol=0)
            torch.testing.assert_close(conv[1], source_conv, atol=0, rtol=0)
        source = live.clone()
    return history


def test_retained_smoke_gfx1250():
    """One head, one row, T1 and two rounds; bounded simulator coverage.

    The row's request ends in the second round. Its stop flag is read at a
    request slot other than its record slot, whose flag is set throughout.
    """
    _case(
        8,
        1,
        2,
        (1, 1),
        cross_page=False,
        strided=False,
        projected=False,
        lower_bound=-5.0,
        ended_rows=(0,),
    )


# A count at capacity - width fits; one past it folds even when the request is
# shorter than the window (test_retained_rounds folds a full-window overflow).
@pytest.mark.parametrize(
    "capacity,initial_length,cross_page",
    [(8, 4, False), (8, 6, False), (16, 3, True)],
    ids=["equal", "short_window", "source"],
)
def test_retained_capacity_and_source_gfx1250(capacity, initial_length, cross_page):
    _case(
        capacity,
        4,
        initial_length,
        (2,),
        cross_page=cross_page,
        strided=False,
        projected=False,
        lower_bound=None,
        lengths=[2],
    )


# Each geometry (fitting, width 1, exactly full, overflowing) and each of the
# input modes (dense, strided unbounded, strided projected) runs at least once.
@pytest.mark.parametrize(
    "capacity,width,initial_length,accepted_rounds,strided,projected,lower_bound",
    [
        pytest.param(8, 4, 2, (2, 4), False, False, -5.0, id="fits-dense"),
        pytest.param(8, 4, 2, (2, 4), True, True, -5.0, id="fits-projected"),
        pytest.param(16, 1, 5, (1, 1), True, False, None, id="width1-unbounded"),
        pytest.param(32, 4, 28, (4, 1), True, True, -5.0, id="full-projected"),
        pytest.param(8, 4, 6, (2, 4), False, False, -5.0, id="overflow-dense"),
        pytest.param(8, 4, 6, (2, 4), True, False, None, id="overflow-unbounded"),
    ],
)
def test_retained_rounds(
    capacity, width, initial_length, accepted_rounds, strided, projected, lower_bound
):
    _case(
        capacity,
        width,
        initial_length,
        accepted_rounds,
        cross_page=False,
        strided=strided,
        projected=projected,
        lower_bound=lower_bound,
    )


@pytest.mark.parametrize("width", [1, 4])
def test_retained_commit_reads_stop_flags_by_request_slot(width):
    """Stop flags are read at request slots, never at record slots.

    Every flag at a record slot's index is set. In the final round row 1's
    request ends: its records fold into its live page and its count clears.
    Rows 0 and 2 read an unset flag or lie outside the flags, so they advance
    their counts and fold nothing.
    """
    _case(
        8,
        width,
        2,
        (1, width),
        cross_page=False,
        strided=True,
        projected=False,
        lower_bound=None,
        lengths=[width, 1, width],
        ended_rows=(1,),
    )


@pytest.mark.parametrize("accepted", [1, 2, 4, 99, -1])
def test_retained_shared_source(accepted):
    _case(
        8,
        4,
        3,
        (accepted,),
        cross_page=True,
        strided=True,
        projected=True,
        lower_bound=-5.0,
        lengths=[4, 2, 0],
    )


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 uses 64-row panels")
@pytest.mark.parametrize("batch", [8, 16], ids=["split", "whole-head"])
def test_retained_gfx1250_wide_panels(batch):
    """Check packed windows with one 64-row panel per split or two per head."""
    _case(
        8,
        4,
        3,
        (2,),
        cross_page=True,
        strided=True,
        projected=True,
        lower_bound=-5.0,
        lengths=[4, 2] + [1] * (batch - 2),
    )


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 speculative windows")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(capacity=32, width=6, initial_length=24, accepted_rounds=(3, 2)),
            id="replay_past_staged",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=8,
                initial_length=8,
                accepted_rounds=(2, 8),
                lengths=[8, 3, 0, 8],
                strided=False,
            ),
            id="partial_windows",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=8,
                initial_length=5,
                accepted_rounds=(8,),
                lengths=[8, 5, 8, 1, 8, 8],
                projected=False,
                null_row=True,
            ),
            id="raw_gate_null_row",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=6,
                initial_length=7,
                accepted_rounds=(6, 1),
                lengths=[6] * 9 + [2],
                lower_bound=None,
                strided=False,
            ),
            id="whole_head",
        ),
    ],
)
def test_retained_gfx1250_verify_windows(case):
    """Six- and eight-token windows over every value split."""
    _case(
        **{
            "cross_page": False,
            "strided": True,
            "projected": True,
            "lower_bound": -5.0,
            **case,
        }
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 projection GEMM crossover")
def test_retained_gfx950_large_projected_gate():
    _case(
        8,
        1,
        1,
        (1,),
        cross_page=False,
        strided=False,
        projected=True,
        lower_bound=None,
        lengths=[1] * 65,
    )


@pytest.mark.parametrize("graph", [False, True])
def test_retained_metadata_refresh_and_graph(graph):
    _case(
        8,
        1,
        2,
        (1, 1),
        cross_page=False,
        strided=True,
        projected=False,
        lower_bound=-5.0,
        graph=graph,
        guard=not graph,
    )


def test_retained_empty_and_null_rows():
    _case(
        8,
        4,
        2,
        (2,),
        cross_page=True,
        strided=True,
        projected=False,
        lower_bound=None,
        lengths=[2, 0, 1],
        null_row=True,
    )


def test_retained_ring_wraps_over_rounds():
    """Five one-token rounds move the four-row ring's head past its last row."""
    _case(
        16,
        1,
        2,
        (1, 1, 1, 1, 1),
        cross_page=False,
        strided=False,
        projected=False,
        lower_bound=None,
    )


def test_retained_empty_batch():
    _case(
        8,
        1,
        2,
        (1,),
        cross_page=False,
        strided=False,
        projected=False,
        lower_bound=None,
        lengths=[],
        output_norm=True,
    )


@pytest.mark.parametrize("width", [1, 4])
def test_retained_runtime_scalar_geometry_does_not_recompile(width):
    # B4 and B3 share the existing value-split bucket. Page counts, request
    # strides and every retained arena stride change; C/T/gate stay fixed.
    _case(
        8,
        width,
        2,
        (1,),
        cross_page=True,
        strided=True,
        projected=False,
        lower_bound=None,
        lengths=[width] * 4,
        arena_step=2,
    )
    with assert_no_triton_compile(*KERNELS):
        _case(
            8,
            width,
            2,
            (1,),
            cross_page=True,
            strided=True,
            projected=False,
            lower_bound=None,
            lengths=[width] * 3,
            arena_step=3,
        )


def test_retained_gate_selection_is_explicit():
    # A raw gate and a projected one together must not silently drop one.
    _case(
        8,
        1,
        2,
        (1,),
        cross_page=False,
        strided=False,
        projected=False,
        lower_bound=None,
        both_gates=True,
    )


# BF16 state over each base (fitting, folded, cross-page); FP32 on the
# cross-page base, whose second round reads the first round's live page.
@pytest.mark.parametrize(
    "cross_page,initial_length,state_dtype",
    [
        pytest.param(False, 2, torch.bfloat16, id="False-2-state_dtype0"),
        pytest.param(False, 6, torch.bfloat16, id="False-6-state_dtype0"),
        pytest.param(True, 2, torch.bfloat16, id="True-2-state_dtype0"),
        pytest.param(True, 2, torch.float32, id="True-2-state_dtype1"),
    ],
)
def test_retained_dense_base_rounds_only_when_materialized(
    state_dtype, cross_page, initial_length
):
    _case(
        8,
        4,
        initial_length,
        (2, 4),
        cross_page=cross_page,
        strided=True,
        projected=False,
        lower_bound=-5.0,
        state_dtype=state_dtype,
    )


# With test_retained_output_norm_smoke_gfx1250 (width 1, BF16 state), three of
# the four width and state dtype pairs.
@pytest.mark.parametrize(
    "width,state_dtype",
    [
        pytest.param(4, torch.bfloat16, id="state_dtype0-4"),
        pytest.param(1, torch.float32, id="state_dtype1-1"),
    ],
)
def test_public_retained_verify_preserves_output_norm(width, state_dtype):
    _case(
        8,
        width,
        2,
        (1,),
        cross_page=True,
        strided=False,
        projected=False,
        lower_bound=-5.0,
        state_dtype=state_dtype,
        output_norm=True,
    )


@pytest.mark.skipif(not is_cdna5(), reason="the gfx1250 verify applies the norm")
@pytest.mark.parametrize(
    "batch,width,null_row",
    [
        pytest.param(1, 8, False, id="eight-splits"),
        pytest.param(3, 8, True, id="four-splits-null-row"),
        pytest.param(8, 8, False, id="two-splits"),
        pytest.param(12, 6, False, id="one-split"),
        pytest.param(48, 6, False, id="whole-head"),
    ],
)
def test_retained_gfx1250_output_norm_matches_the_separate_norm(batch, width, null_row):
    """The verify's own gated output norm is bit for bit the separate norm of
    its plain output, whether split programs or one program per head own the
    head, eagerly and over graph replays that reuse the split arrival counts."""
    torch.manual_seed(1250)
    heads, dim, capacity, accepted = 12, 128, 16, 3
    tokens = batch * width
    live = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
    source = live.clone()
    if null_row:
        source[-1] = 0
    state = torch.randn(batch + 1, heads, dim, dim, device="cuda") * 0.02
    conv = torch.randn(batch + 1, 3 * heads * dim, 3, device="cuda").bfloat16()
    u = torch.randn(batch, heads, capacity, dim, device="cuda") * 0.02
    key = torch.nn.functional.normalize(torch.randn_like(u), dim=-1)
    decay = torch.rand_like(key) * 0.2 + 0.7
    length = replay_length(batch)
    length.fill_(accepted)
    history = KdaRetainedHistory(
        u,
        key,
        decay,
        length,
        live,
        torch.arange(batch, device="cuda", dtype=torch.int64),
    )
    qkv_ring = make_qkv_ring(history, batch, 3 * heads * dim, width=width)
    starts = torch.arange(0, tokens + 1, width, device="cuda", dtype=torch.int32)
    mixed = (
        torch.randint(-8, 9, (tokens, 3 * heads * dim), device="cuda").bfloat16()
        * 0.125
    )
    kwargs = dict(
        mixed_qkv=mixed,
        qkv_ring=qkv_ring,
        conv_weights=torch.randint(-3, 4, (3 * heads * dim, 4), device="cuda").float()
        * 0.125,
        raw_g=None,
        f_a_out=torch.randint(-2, 3, (tokens, dim), device="cuda").bfloat16() * 0.125,
        f_b_weight=torch.randint(-2, 3, (heads * dim, dim), device="cuda").bfloat16()
        * 0.125,
        beta_logits=torch.randn(tokens, heads, device="cuda").bfloat16(),
        A_log=torch.randn(heads, device="cuda") * 0.1 - 2,
        dt_bias=torch.randn(heads, dim, device="cuda") * 0.1,
        state_pool=state,
        read_indices=source,
        query_start_loc=starts,
        retained_history=history,
        num_heads=heads,
        head_dim=dim,
        draft_token_num=width,
        lower_bound=-5.0,
    )
    # The gate is a column view of the input projection, as in the layer.
    norm = KdaOutputNorm(
        gate=torch.randn(tokens, 4 * heads * dim, device="cuda").bfloat16()[
            :, heads * dim : 2 * heads * dim
        ],
        weight=torch.randn(dim, device="cuda").bfloat16(),
        eps=1e-5,
    )
    prepare_history(
        state,
        history,
        source,
        starts,
        draft_token_num=width,
        conv=conv,
        qkv_ring=qkv_ring,
    )
    expected = apply_kda_output_norm(VERIFY(**kwargs), norm)
    fused = VERIFY(**kwargs, output_norm=norm)
    assert fused.shape == expected.shape == (tokens, heads * dim)
    assert torch.equal(fused, expected)
    if null_row:
        assert not fused[-width:].any()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = VERIFY(**kwargs, output_norm=norm)
    for _ in range(2):
        replayed.zero_()
        graph.replay()
        assert torch.equal(replayed, expected)


@pytest.mark.skipif(not is_cdna5(), reason="the gfx1250 WMMA verify's warps")
@pytest.mark.parametrize("batch", [16, 21, 22, 48])
def test_retained_gfx1250_wmma_verify_keeps_its_bits_on_four_warps(batch, monkeypatch):
    """Past one program per compute unit the WMMA verify takes four warps:
    its output, records and ring rows are the same bits on four warps as on
    eight, on both sides of that threshold, at K3.1's twelve heads."""
    verify_wmma = importlib.import_module(
        "tokenspeed_kernel_amd.ops.gfx1250.attention.kda.verify_wmma"
    )
    heads, dim, capacity, width, accepted = 12, 128, 16, 6, 3
    assert verify_wmma._kda_wmma_verify_warps(heads, batch) == (
        4 if heads * batch > 256 else 8
    )
    torch.manual_seed(1250 + batch)
    tokens = batch * width
    live = torch.arange(1, batch + 1, dtype=torch.int32, device="cuda")
    state = torch.randn(batch + 1, heads, dim, dim, device="cuda") * 0.02
    conv = torch.randn(batch + 1, 3 * heads * dim, 3, device="cuda").bfloat16()
    u = torch.randn(batch, heads, capacity, dim, device="cuda") * 0.02
    key = torch.nn.functional.normalize(torch.randn_like(u), dim=-1)
    decay = torch.rand_like(key) * 0.2 + 0.7
    length = replay_length(batch)
    length.fill_(accepted)
    slots = torch.arange(batch, device="cuda", dtype=torch.int64)
    history = KdaRetainedHistory(u, key, decay, length, live, slots)
    qkv_ring = make_qkv_ring(history, batch, 3 * heads * dim, width=width)
    starts = torch.arange(0, tokens + 1, width, device="cuda", dtype=torch.int32)
    kwargs = dict(
        mixed_qkv=torch.randn(tokens, 3 * heads * dim, device="cuda").bfloat16(),
        conv_weights=torch.randn(3 * heads * dim, 4, device="cuda") * 0.25,
        raw_g=None,
        f_a_out=torch.randn(tokens, dim, device="cuda").bfloat16(),
        f_b_weight=torch.randn(heads * dim, dim, device="cuda").bfloat16() * 0.1,
        beta_logits=torch.randn(tokens, heads, device="cuda").bfloat16(),
        A_log=torch.randn(heads, device="cuda") * 0.1 - 2,
        dt_bias=torch.randn(heads, dim, device="cuda") * 0.1,
        state_pool=state,
        read_indices=live.clone(),
        query_start_loc=starts,
        num_heads=heads,
        head_dim=dim,
        draft_token_num=width,
        lower_bound=-5.0,
        output_norm=KdaOutputNorm(
            gate=torch.randn(tokens, heads * dim, device="cuda").bfloat16(),
            weight=torch.randn(dim, device="cuda").bfloat16(),
            eps=1e-5,
        ),
    )
    prepare_history(
        state,
        history,
        live,
        starts,
        draft_token_num=width,
        conv=conv,
        qkv_ring=qkv_ring,
    )
    written = {}
    for warps in (8, 4):
        monkeypatch.setattr(
            verify_wmma, "_kda_wmma_verify_warps", lambda h, b, w=warps: w
        )
        records = [x.clone() for x in (u, key, decay)]
        rows = qkv_ring.rows.clone()
        out = VERIFY(
            **kwargs,
            qkv_ring=KdaQkvRing(rows, qkv_ring.heads),
            retained_history=KdaRetainedHistory(*records, length, live, slots),
        )
        written[warps] = [out, *records, rows]
    for eight, four in zip(written[8], written[4]):
        assert torch.equal(eight.view(torch.uint8), four.view(torch.uint8))


# From 16 requests the gfx1250 verify takes the chunked WMMA kernel; these
# cases route smaller batches to it too: projected and raw gates, bounded and
# unbounded decay, strided arenas, histories that fit or fold, partial and
# empty windows, a null row, BF16 state and the fused output norm.
@pytest.mark.skipif(not is_cdna5(), reason="the gfx1250 WMMA verify")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(dict(capacity=8, width=4, initial_length=2), id="fits"),
        pytest.param(
            dict(capacity=8, width=4, initial_length=6, strided=False),
            id="folded",
        ),
        pytest.param(
            dict(capacity=16, width=1, initial_length=5, lower_bound=None),
            id="width1-unbounded",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=8,
                initial_length=5,
                lengths=[8, 5, 8, 1, 8, 8],
                projected=False,
                null_row=True,
                accepted_rounds=(8,),
            ),
            id="raw-gate-null-row",
        ),
        pytest.param(
            dict(capacity=16, width=6, initial_length=7, lengths=[6, 3, 0, 6] * 4),
            id="partial-windows",
        ),
        pytest.param(
            dict(capacity=8, width=4, initial_length=2, state_dtype=torch.bfloat16),
            id="bf16-state",
        ),
        pytest.param(
            dict(capacity=8, width=4, initial_length=2, output_norm=True),
            id="output-norm",
        ),
        # Bounds whose window decay product nears FP32 underflow: -9.5 over
        # 8 tokens keeps the k_i / G_i mixes, -12 takes the reductions.
        pytest.param(
            dict(capacity=16, width=8, initial_length=3, lower_bound=-9.5),
            id="steep-ratio-bound",
        ),
        pytest.param(
            dict(capacity=16, width=8, initial_length=3, lower_bound=-12.0),
            id="steeper-bound",
        ),
    ],
)
def test_retained_gfx1250_wmma_verify(monkeypatch, case):
    monkeypatch.setattr(DECODE, "_KDA_WMMA_MIN_BATCH", 1)
    _case(
        **{
            "accepted_rounds": (2, 1),
            "cross_page": False,
            "strided": True,
            "projected": True,
            "lower_bound": -5.0,
            **case,
        }
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 whole-head output norm")
@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("batch", [16, 24])
def test_retained_gfx950_whole_head_output_norm(batch, projected):
    """Verify applies the output norm itself once one program owns each head."""
    fused = DECODE.kda_retained_verify_fuses_output_norm_gfx950(
        batch, 6 * batch, 6, not projected
    )
    assert fused == projected
    _case(
        8,
        6,
        2,
        (1,),
        cross_page=True,
        strided=False,
        projected=projected,
        lower_bound=-5.0,
        lengths=[6, 3, 0, 1] + [6] * (batch - 4),
        output_norm=True,
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 verify wave selection")
def test_retained_gfx950_verify_wave_selection():
    assert DECODE._kda_verify_warps(16, 16, 1, 1, 256) == 8
    assert DECODE._kda_verify_warps(16, 16, 1, 4, 256) == 8
    assert DECODE._kda_staged_records(16, 1, 1) == 0
    assert DECODE._kda_staged_records(16, 1, 4) == 16


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 verify waves")
@pytest.mark.parametrize("warps", [4, 8])
@pytest.mark.parametrize("width, batch", [(1, 16), (6, 8)])
def test_retained_gfx950_verify_waves(width, batch, warps, monkeypatch):
    """Four- and eight-wave programs verify the same windows."""
    monkeypatch.setattr(DECODE, "_kda_head_verify", lambda *_: False)
    monkeypatch.setattr(DECODE, "_kda_verify_warps", lambda *_: warps)
    _case(
        8,
        width,
        2,
        (1,),
        cross_page=True,
        strided=False,
        projected=True,
        lower_bound=-5.0,
        lengths=[width, (width + 1) // 2, 0, 1] + [width] * (batch - 4),
        output_norm=True,
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 head verify")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(capacity=32, width=6, initial_length=24, accepted_rounds=(3, 2)),
            id="replay_past_staged",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=5,
                initial_length=9,
                accepted_rounds=(2, 5),
                lengths=[5, 2, 0, 5],
                lower_bound=None,
            ),
            id="partial_windows",
        ),
        pytest.param(
            dict(
                capacity=8,
                width=8,
                initial_length=2,
                accepted_rounds=(8,),
                lengths=[8, 3, 1],
                cross_page=True,
                null_row=True,
                output_norm=True,
            ),
            id="null_row",
        ),
        pytest.param(
            dict(
                capacity=8,
                width=7,
                initial_length=1,
                accepted_rounds=(7,),
            ),
            id="seven_tokens",
        ),
        # The eager warmup and the replay each prepare, so an overflowed
        # count would fold its records into the page twice.
        pytest.param(
            dict(
                capacity=16,
                width=6,
                initial_length=2,
                accepted_rounds=(1, 1),
                graph=True,
            ),
            id="graph",
        ),
        pytest.param(
            dict(
                capacity=8,
                width=6,
                initial_length=2,
                accepted_rounds=(2, 4),
                state_dtype=torch.bfloat16,
                output_norm=True,
            ),
            id="bf16_state",
        ),
    ],
)
def test_retained_gfx950_head_verify(case, monkeypatch):
    """One program per request head verifies four to eight tokens."""
    assert not DECODE._kda_head_verify(2, case["width"], False)
    assert DECODE._kda_head_verify(4, case["width"], False)
    # Exercise the head kernel directly at the case's minimal geometry; the
    # dispatch predicate above separately pins its measured batch threshold.
    monkeypatch.setattr(DECODE, "_kda_head_verify", lambda *_: True)
    _case(
        **{
            "cross_page": False,
            "strided": True,
            "projected": True,
            "lower_bound": -5.0,
            **case,
        }
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 head verify")
def test_retained_gfx950_head_verify_does_not_recompile():
    # Batch, page counts, request strides and every retained arena stride change.
    options = dict(cross_page=True, strided=True, projected=True, lower_bound=None)
    _case(8, 6, 2, (1,), lengths=[6] * 4, arena_step=2, **options)
    with assert_no_triton_compile(DECODE.gluon_kda_retained_verify_head_gfx950):
        _case(8, 6, 2, (1,), lengths=[6] * 5, arena_step=3, **options)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 head verify")
def test_retained_gfx950_head_verify_reads_past_int32_offsets(monkeypatch):
    """The last state page starts beyond 2^31 float elements."""
    monkeypatch.setattr(DECODE, "_kda_head_verify", lambda *_: True)
    heads, dim, tokens, capacity = 1, 128, 4, 4
    page_elements = heads * dim * dim
    pages = (1 << 31) // page_elements + 2
    far = pages - 1
    state = torch.empty(pages, heads, dim, dim, device="cuda")
    state[far].zero_()
    qkv_ring = torch.zeros(
        1, tokens + 3, 3 * heads * dim, device="cuda", dtype=torch.bfloat16
    )
    qkv_ring_heads = torch.tensor([3], device="cuda", dtype=torch.int32)
    zeros = torch.zeros(tokens, 3 * heads * dim, device="cuda", dtype=torch.bfloat16)
    correction = torch.zeros(1, heads, capacity, dim, device="cuda")
    retained_key = torch.zeros_like(correction)
    retained_decay = torch.ones_like(correction)

    output = DECODE._launch_kda_verify_gfx950(
        mixed_qkv=zeros,
        qkv_ring=qkv_ring,
        qkv_ring_heads=qkv_ring_heads,
        conv_weights=torch.zeros(3 * heads * dim, 4, device="cuda"),
        raw_g=None,
        f_a_out=torch.zeros(tokens, dim, device="cuda", dtype=torch.bfloat16),
        f_b_weight=torch.zeros(dim, dim, device="cuda", dtype=torch.bfloat16),
        beta_logits=torch.zeros(tokens, heads, device="cuda", dtype=torch.bfloat16),
        A_log=torch.zeros(heads, device="cuda"),
        dt_bias=torch.zeros(heads, dim, device="cuda"),
        state_pool=state,
        read_indices=torch.tensor([far], device="cuda", dtype=torch.int32),
        correction=correction,
        query_start_loc=torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
        num_heads=heads,
        head_dim=dim,
        draft_token_num=tokens,
        lower_bound=-5.0,
        retained_key=retained_key,
        retained_decay=retained_decay,
        retained_length=torch.zeros(1, 1, device="cuda", dtype=torch.int32),
        live_indices=torch.tensor([far], device="cuda", dtype=torch.int32),
        record_slots=torch.zeros(1, device="cuda", dtype=torch.int64),
    )
    assert torch.equal(output, torch.zeros_like(output))


def test_retained_bf16_materialization_smoke_gfx1250():
    _case(
        8,
        1,
        8,
        (1,),
        cross_page=False,
        strided=False,
        projected=False,
        lower_bound=-5.0,
        state_dtype=torch.bfloat16,
    )


def test_retained_output_norm_smoke_gfx1250():
    _case(
        8,
        1,
        2,
        (1,),
        cross_page=True,
        strided=False,
        projected=False,
        lower_bound=-5.0,
        state_dtype=torch.bfloat16,
        output_norm=True,
    )
