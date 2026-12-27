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
    KdaRetainedHistory,
    KdaRetainedRecords,
    kda_fused_paged_verify,
    resolve_kda_batched_retained_commit,
)
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4, is_cdna5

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


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(capacity=16, width=8, initial_length=4, accepted_rounds=(3, 8)),
            id="eight_tokens",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=5,
                initial_length=9,
                accepted_rounds=(2, 5),
                lengths=[5, 2, 0],
                cross_page=True,
                null_row=True,
                lower_bound=None,
            ),
            id="partial_windows",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=5,
                initial_length=3,
                # The next round reads the null row's live page.
                accepted_rounds=(2,),
                lengths=[5, 2, 3],
                null_row=True,
            ),
            id="null_row",
        ),
        pytest.param(
            dict(
                capacity=32,
                width=6,
                initial_length=26,
                accepted_rounds=(3, 2),
                lengths=[6, 6],
            ),
            id="every_record_staged",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=6,
                initial_length=10,
                accepted_rounds=(2, 4),
                state_dtype=torch.bfloat16,
            ),
            id="bf16_state",
        ),
        pytest.param(
            dict(
                capacity=16,
                width=4,
                initial_length=2,
                accepted_rounds=(1, 1),
                graph=True,
            ),
            id="graph",
        ),
    ],
)
def test_retained_gfx950_split_verify(case):
    """Below four requests, one program per value split of a request head
    verifies four to eight tokens."""
    lengths = case.get("lengths", [case["width"]])
    assert DECODE._kda_split_verify(
        len(lengths), case["width"], False, case["capacity"], True
    )
    _case(
        **{
            "cross_page": False,
            "strided": True,
            "projected": True,
            "lower_bound": -5.0,
            **case,
        }
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 closed-form verify")
def test_retained_gfx950_chunk_verify_selection():
    chunk = DECODE._kda_chunk_verify
    # The closed form engages once the per-head programs outnumber the CUs.
    for heads, first in ((12, 22), (6, 43), (24, 11)):
        assert not chunk(first - 1, heads, 256, 6, False, 16, -5.0, True)
        assert chunk(first, heads, 256, 6, False, 16, -5.0, True)
    # Below four requests the split kernel keeps every head count.
    assert not chunk(3, 96, 256, 6, False, 16, -5.0, True)
    assert not chunk(24, 12, 256, 6, False, 16, None, True)
    assert not chunk(24, 12, 256, 8, False, 16, -7.0, True)
    assert not chunk(24, 12, 256, 6, True, 16, -5.0, True)
    assert not chunk(24, 12, 256, 6, False, 16, -5.0, False)
    # Past 32 records to replay the window stays on the per-head kernel.
    assert not chunk(24, 12, 256, 6, False, 40, -5.0, True)


def _force_chunk(monkeypatch):
    """Take the closed form at any request and head count, whose selection has
    its own test; the window itself must still qualify."""
    chunk = DECODE._kda_chunk_verify

    def forced(batch, heads, cus, *window):
        assert chunk(max(batch, DECODE._HEAD_VERIFY_MIN_BATCH), heads, 0, *window)
        return True

    monkeypatch.setattr(DECODE, "_kda_chunk_verify", forced)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 closed-form verify")
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            dict(
                capacity=16,
                width=6,
                initial_length=4,
                accepted_rounds=(3, 6),
                cross_page=True,
            ),
            id="six_tokens",
        ),
        # A short window right before a full-width null row (always the last
        # request), at three requests (the closed form stores the output and
        # the norm runs separately) and at four (its epilogue applies the
        # norm). Live rows replay eight records and the null row none, so the
        # null row's program finishes first: rows the short window stored
        # past its tokens would land on its zeros, inside the output.
        *(
            pytest.param(
                dict(
                    capacity=16,
                    width=8,
                    initial_length=8,
                    accepted_rounds=(8,),
                    lengths=lengths,
                    null_row=True,
                    output_norm=True,
                    fused=fused,
                ),
                id=f"null_row_norm_{'fused' if fused else 'unfused'}",
            )
            for lengths, fused in (([8, 3, 8], False), ([8, 8, 3, 8], True))
        ),
        pytest.param(
            dict(
                capacity=32,
                width=6,
                initial_length=26,
                accepted_rounds=(3, 2),
                lengths=[6, 6],
            ),
            id="every_record",
        ),
        pytest.param(
            dict(
                capacity=8,
                width=4,
                initial_length=2,
                accepted_rounds=(2, 4),
                lengths=[4, 2, 4, 4],
                state_dtype=torch.bfloat16,
                output_norm=True,
                fused=True,
            ),
            id="bf16_state",
        ),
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
    ],
)
def test_retained_gfx950_chunk_verify(case, monkeypatch):
    """The closed-form window matches the sequential reference to FP32
    rounding, with and without the fused output norm."""
    _force_chunk(monkeypatch)
    case = dict(case)
    fused = case.pop("fused", False)
    if case.get("output_norm"):
        # Verify fuses the norm into the closed form's epilogue once one
        # program owns each head: from four requests with a projected gate.
        lengths = case["lengths"]
        assert (
            DECODE.kda_retained_verify_fuses_output_norm_gfx950(
                len(lengths), sum(lengths), case["width"], False
            )
            == fused
        )
    _case(
        **{
            "cross_page": False,
            "strided": True,
            "projected": True,
            "lower_bound": -5.0,
            **case,
        }
    )


def _split_verify_inputs(batch, width, start, heads=2, capacity=16, pages=None):
    """Kimi-style verify operands: strided projection columns, a record arena
    with ``start`` accepted records per slot and V-major FP32 pages."""
    gen = torch.Generator(device="cuda").manual_seed(97 + 13 * batch + width)
    dim = 128
    rows = batch * width
    width_all = heads * dim
    projection = (
        torch.randn(rows, 4 * width_all + dim + heads + 4, device="cuda", generator=gen)
        * 0.5
    ).bfloat16()
    slots = batch + 2
    pages = batch + 2 if pages is None else pages
    records = torch.zeros(slots, 3, 3, heads, capacity, dim, device="cuda")
    correction, key, decay = records[:, 1].unbind(1)
    correction.normal_(std=0.02, generator=gen)
    key.copy_(
        torch.nn.functional.normalize(
            torch.randn(key.shape, device="cuda", generator=gen), dim=-1
        )
    )
    decay.uniform_(0.7, 0.99, generator=gen)
    slot_state = torch.zeros(slots, 2, device="cuda", dtype=torch.int32)
    slot_state[1 : batch + 1, 0] = start
    ring_heads = torch.full((batch,), 3, device="cuda", dtype=torch.int32)
    ring = (
        torch.randn(slots, 2, width + 3, 3 * width_all, device="cuda", generator=gen)
        * 0.5
    ).bfloat16()[:, 1]
    live = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    # Only the pages the batch reads hold data: a test may size the pool far
    # past them.
    state = torch.empty(pages, heads, dim, dim, device="cuda")
    state[: batch + 2] = (
        torch.randn(batch + 2, heads, dim, dim, device="cuda", generator=gen) * 0.02
    )
    return dict(
        mixed_qkv=projection[:, : 3 * width_all],
        qkv_ring=ring,
        qkv_ring_heads=ring_heads,
        conv_weights=(
            torch.randn(3 * width_all, 4, device="cuda", generator=gen) * 0.3
        ).bfloat16(),
        raw_g=None,
        f_a_out=projection[:, 4 * width_all : 4 * width_all + dim],
        f_b_weight=(
            torch.randn(width_all, dim, device="cuda", generator=gen) * 0.05
        ).bfloat16(),
        beta_logits=projection[:, 4 * width_all + dim : 4 * width_all + dim + heads],
        A_log=torch.randn(heads, device="cuda", generator=gen) * 0.1 - 1.0,
        dt_bias=torch.randn(width_all, device="cuda", generator=gen) * 0.1,
        state_pool=state,
        read_indices=live.clone(),
        query_start_loc=torch.arange(batch + 1, device="cuda", dtype=torch.int32)
        * width,
        correction=correction,
        retained_key=key,
        retained_decay=decay,
        retained_length=slot_state[:, :1],
        live_indices=live,
        record_slots=torch.arange(1, batch + 1, device="cuda", dtype=torch.int64),
        num_heads=heads,
        head_dim=dim,
        draft_token_num=width,
        lower_bound=-5.0,
    )


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
@pytest.mark.parametrize("batch,width,start", [(1, 8, 4), (2, 8, 8), (3, 6, 10)])
def test_retained_gfx950_split_verify_matches_panels_bitwise(
    batch, width, start, monkeypatch
):
    """The split kernel keeps the value-split panel kernel's lane order: every
    output, record and ring row matches it bit for bit."""
    results = []
    for split in (True, False):
        monkeypatch.setattr(DECODE, "_kda_split_verify", lambda *_, s=split: s)
        inputs = _split_verify_inputs(batch, width, start)
        output = DECODE._launch_kda_verify_gfx950(**inputs)
        results.append(
            (
                output,
                inputs["correction"],
                inputs["retained_key"],
                inputs["retained_decay"],
                inputs["qkv_ring"],
            )
        )
    for split_result, panel_result in zip(*results):
        assert torch.equal(split_result, panel_result)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 closed-form verify")
@pytest.mark.parametrize("batch,width,start", [(4, 6, 4), (5, 8, 8)])
def test_retained_gfx950_chunk_verify_matches_head_records_bitwise(
    batch, width, start, monkeypatch
):
    """The closed form keeps the per-head kernel's convolution, norms, key
    and decay records and ring rows bit for bit."""
    results = []
    for chunked in (False, True):
        if chunked:
            _force_chunk(monkeypatch)
        inputs = _split_verify_inputs(batch, width, start)
        DECODE._launch_kda_verify_gfx950(**inputs)
        results.append(
            (inputs["retained_key"], inputs["retained_decay"], inputs["qkv_ring"])
        )
    for head_result, chunk_result in zip(*results):
        assert torch.equal(chunk_result, head_result)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 closed-form verify")
def test_retained_gfx950_chunk_verify_ignores_padded_fp16_overflow(monkeypatch):
    """One live token in a four-token FP16 window: the padded rows repeat its
    input, whose doubled key channel overflows FP16 and normalizes to NaN.
    The closed form matches the token loop, which never reads those rows."""
    width, channel = 4, 128  # The first K channel of the only head.
    inputs = _split_verify_inputs(1, width, 0, heads=1)
    for name in ("mixed_qkv", "f_a_out", "beta_logits"):
        inputs[name] = inputs[name][:1].half()
    inputs["f_b_weight"] = inputs["f_b_weight"].half()
    inputs["qkv_ring"] = inputs["qkv_ring"].half()
    inputs["query_start_loc"] = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    # The live key convolves to 32768; a padded row's to 65536, past FP16.
    inputs["mixed_qkv"][0, channel] = 32768
    inputs["qkv_ring"][:, :, channel] = 0
    inputs["conv_weights"][channel] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    names = ("correction", "retained_key", "retained_decay")
    results = []
    for chunked in (False, True):
        if chunked:
            _force_chunk(monkeypatch)
        run = {
            **inputs,
            **{name: inputs[name].clone() for name in (*names, "qkv_ring")},
        }
        output = DECODE._launch_kda_verify_gfx950(**run)
        results.append((output, *(run[name][1, :, 0] for name in names)))
    loop, chunk = results
    assert torch.isfinite(chunk[0]).all()
    torch.testing.assert_close(chunk[0], loop[0], atol=1e-3, rtol=1e-3)
    for chunk_record, loop_record in zip(chunk[1:], loop[1:]):
        torch.testing.assert_close(chunk_record, loop_record, atol=3e-6, rtol=3e-5)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
def test_retained_gfx950_split_verify_does_not_recompile():
    # Batch, page counts, request strides and every retained arena stride
    # change within one value-split count.
    options = dict(cross_page=True, strided=True, projected=True, lower_bound=None)
    _case(8, 6, 2, (1,), lengths=[6], arena_step=2, **options)
    with assert_no_triton_compile(DECODE.gluon_kda_retained_verify_split_gfx950):
        _case(8, 6, 2, (1,), lengths=[6, 3], arena_step=3, **options)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
def test_retained_gfx950_split_verify_reads_past_int32_offsets():
    """The last state page starts beyond 2^31 float elements."""
    heads, dim = 1, 128
    pages = (1 << 31) // (heads * dim * dim) + 2
    inputs = _split_verify_inputs(1, 4, 3, heads=heads, pages=pages)
    far = pages - 1
    inputs["read_indices"].fill_(far)
    inputs["live_indices"].fill_(far)
    state = inputs["state_pool"]
    near = DECODE._launch_kda_verify_gfx950(
        **{
            **inputs,
            "read_indices": torch.ones_like(inputs["read_indices"]),
            "live_indices": torch.ones_like(inputs["live_indices"]),
            "correction": inputs["correction"].clone(),
            "qkv_ring": inputs["qkv_ring"].clone(),
        }
    )
    state[far].copy_(state[1])
    output = DECODE._launch_kda_verify_gfx950(**inputs)
    assert torch.equal(output, near)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
@pytest.mark.parametrize("chunked", [False, True], ids=["split", "chunk"])
def test_retained_gfx950_split_verify_records_past_int32_offsets(chunked, monkeypatch):
    """The last replayed record and the window's records lie beyond 2^31
    float elements in a record arena with a large position stride."""
    width, capacity = 4, 36
    start = capacity - width
    if chunked:
        _force_chunk(monkeypatch)
    else:
        assert DECODE._kda_split_verify(1, width, False, capacity, True)
    inputs = _split_verify_inputs(1, width, start, heads=1, capacity=capacity)
    names = ("correction", "retained_key", "retained_decay")
    near = [inputs[name] for name in names]
    slots, heads, _, dim = near[0].shape
    # One arena holds each slot's three records side by side at every
    # position; only the positions the batch touches hold data.
    position_stride = ((1 << 31) // (start - 1) + 16) // 16 * 16
    slot_stride = 3 * heads * dim
    assert (start - 1) * position_stride > (1 << 31)
    arena = torch.empty(
        (capacity - 1) * position_stride + slots * slot_stride, device="cuda"
    )
    far = [
        arena.as_strided(
            near[0].shape, (slot_stride, dim, position_stride, 1), part * heads * dim
        )
        for part in range(3)
    ]
    for far_records, near_records in zip(far, near):
        far_records.copy_(near_records)
    ring = inputs["qkv_ring"].clone()
    expected = DECODE._launch_kda_verify_gfx950(**inputs)
    output = DECODE._launch_kda_verify_gfx950(
        **{**inputs, **dict(zip(names, far)), "qkv_ring": ring}
    )
    assert torch.equal(output, expected)
    for far_records, near_records in zip(far, near):
        assert torch.equal(far_records, near_records)
    assert torch.equal(ring, inputs["qkv_ring"])


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
@pytest.mark.parametrize("chunked", [False, True], ids=["split", "chunk"])
def test_retained_gfx950_split_verify_rows_past_int32_offsets(chunked, monkeypatch):
    """The window's last projection rows and the ring rows around its head
    lie beyond 2^31 elements in views with large row strides."""
    width = 8
    if chunked:
        _force_chunk(monkeypatch)
    else:
        assert DECODE._kda_split_verify(1, width, False, 16, True)
    inputs = _split_verify_inputs(1, width, 4, heads=1)
    # The head at row 9 of 11 reads ring row 8 and writes rows 9 and 10.
    inputs["qkv_ring_heads"].fill_(9)
    ring_stride = 1 << 28
    rows, row_width = inputs["mixed_qkv"].shape[0], inputs["mixed_qkv"].stride(0)
    row_stride = ((1 << 31) // (rows - 1) + 16) // 16 * 16
    assert 8 * ring_stride >= 1 << 31 and (rows - 1) * row_stride > 1 << 31
    projection = inputs["mixed_qkv"].as_strided((rows, row_width), (row_width, 1))
    far_projection = torch.empty(
        (rows - 1) * row_stride + row_width, device="cuda", dtype=projection.dtype
    ).as_strided((rows, row_width), (row_stride, 1))
    far_projection.copy_(projection)
    ring = inputs["qkv_ring"]
    slots, ring_rows, channels = ring.shape
    far_ring = torch.empty(
        (ring_rows - 1) * ring_stride + slots * channels,
        device="cuda",
        dtype=ring.dtype,
    ).as_strided(ring.shape, (channels, ring_stride, 1))
    far_ring.copy_(ring)
    far = {
        name: far_projection[:, inputs[name].storage_offset() :][
            :, : inputs[name].shape[1]
        ]
        for name in ("mixed_qkv", "f_a_out", "beta_logits")
    }
    names = ("correction", "retained_key", "retained_decay")
    near_records = [inputs[name].clone() for name in names]
    expected = DECODE._launch_kda_verify_gfx950(**inputs)
    output = DECODE._launch_kda_verify_gfx950(
        **{
            **inputs,
            **far,
            **dict(zip(names, near_records)),
            "qkv_ring": far_ring,
        }
    )
    assert torch.equal(output, expected)
    for far_records, name in zip(near_records, names):
        assert torch.equal(far_records, inputs[name])
    assert torch.equal(far_ring, ring)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
@pytest.mark.parametrize("chunked", [False, True], ids=["split", "chunk"])
@pytest.mark.parametrize("large", ["tap", "channel"])
def test_retained_gfx950_split_verify_conv_weights_past_int32_offsets(
    large, chunked, monkeypatch
):
    """Convolution weights whose last tap (or channel) lies beyond 2^31
    elements verify as the same weights stored contiguously."""
    if chunked:
        _force_chunk(monkeypatch)
    else:
        assert DECODE._kda_split_verify(1, 6, False, 16, True)
    inputs = _split_verify_inputs(1, 6, 4, heads=1)
    weights = inputs["conv_weights"]
    channels, taps = weights.shape
    last = (taps if large == "tap" else channels) - 1
    stride = ((1 << 31) // last + 16) // 16 * 16
    assert stride < 1 << 31 < last * stride
    strides = (1, stride) if large == "tap" else (stride, 1)
    far = torch.empty(
        last * stride + (channels if large == "tap" else taps),
        device="cuda",
        dtype=weights.dtype,
    ).as_strided(weights.shape, strides)
    far.copy_(weights)
    names = ("correction", "retained_key", "retained_decay", "qkv_ring")
    near = {name: inputs[name].clone() for name in names}
    expected = DECODE._launch_kda_verify_gfx950(**{**inputs, **near})
    output = DECODE._launch_kda_verify_gfx950(**{**inputs, "conv_weights": far})
    assert torch.equal(output, expected)
    for name in names:
        assert torch.equal(inputs[name], near[name])


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
@pytest.mark.parametrize("chunked", [False, True], ids=["split", "chunk"])
def test_retained_gfx950_split_verify_request_metadata_past_int32_offsets(
    chunked, monkeypatch
):
    """The last request's entries in its index vectors lie beyond 2^31
    elements: strides that fit 32 bits times request index 2 (or 3, the
    end of query_start_loc) overflow them."""
    batch, width = 3, 6
    if chunked:
        _force_chunk(monkeypatch)
    else:
        assert DECODE._kda_split_verify(batch, width, False, 16, True)
    inputs = _split_verify_inputs(batch, width, 4)
    index_stride = ((1 << 30) + 16) // 16 * 16
    start_stride = ((1 << 31) // batch + 16) // 16 * 16
    assert index_stride < 1 << 31 < 2 * index_stride
    assert (batch - 1) * start_stride < 1 << 31 < batch * start_stride
    # One INT32 arena interleaves the vectors; only their entries hold data.
    arena = torch.empty(
        (batch - 1) * index_stride + 8, device="cuda", dtype=torch.int32
    )
    assert batch * start_stride + 8 <= arena.numel()
    names = ("read_indices", "live_indices", "qkv_ring_heads", "record_slots")
    far = {
        name: arena.as_strided((batch,), (index_stride,), offset)
        for offset, name in enumerate(names)
    }
    far["query_start_loc"] = arena.as_strided((batch + 1,), (start_stride,), len(names))
    for name, view in far.items():
        view.copy_(inputs[name])
    ring = inputs["qkv_ring"].clone()
    records = ("correction", "retained_key", "retained_decay")
    near_records = [inputs[name].clone() for name in records]
    expected = DECODE._launch_kda_verify_gfx950(**inputs)
    output = DECODE._launch_kda_verify_gfx950(
        **{**inputs, **far, **dict(zip(records, near_records)), "qkv_ring": ring}
    )
    assert torch.equal(output, expected)
    for far_records, name in zip(near_records, records):
        assert torch.equal(far_records, inputs[name])
    assert torch.equal(ring, inputs["qkv_ring"])


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 split verify")
def test_retained_gfx950_split_verify_fp16_projection_bf16_ring(monkeypatch):
    """An FP16 projection beside a BF16 ring, which the split kernel cannot
    read through one pointer, verifies (and warms every request count) on
    the other plans as beside an FP16 ring holding the same rows."""
    batch, width = 1, 4
    assert not DECODE._kda_split_verify(batch, width, False, 16, False)
    inputs = _split_verify_inputs(batch, width, 3)
    # Rows both dtypes hold exactly, so the two rings agree.
    projection = (
        torch.randint(-8, 9, inputs["mixed_qkv"].shape, device="cuda") * 0.125
    ).half()
    ring = torch.randint(-8, 9, inputs["qkv_ring"].shape, device="cuda") * 0.125
    inputs.update(
        mixed_qkv=projection,
        f_a_out=inputs["f_a_out"].half(),
        f_b_weight=inputs["f_b_weight"].half(),
        beta_logits=inputs["beta_logits"].half(),
    )
    names = ("correction", "retained_key", "retained_decay")
    results = []
    for ring_dtype in (torch.float16, torch.bfloat16):
        run = {
            **inputs,
            **{name: inputs[name].clone() for name in names},
            "qkv_ring": ring.to(ring_dtype),
        }
        output = DECODE._launch_kda_verify_gfx950(
            **run, warm_variants=ring_dtype == torch.bfloat16
        )
        results.append(
            (output, *(run[name] for name in names), run["qkv_ring"].float())
        )
    for matching, mixed in zip(*results):
        assert torch.equal(mixed, matching)
    # A caller that runs the split kernel on such a pair fails to compile
    # with the device function's message, which the kernel's error chains.
    monkeypatch.setattr(DECODE, "_kda_split_verify", lambda *_: True)
    with pytest.raises(Exception) as failure:
        DECODE._launch_kda_verify_gfx950(**{**inputs, "qkv_ring": ring.bfloat16()})
    assert "the ring must hold the projection's dtype" in str(failure.getrepr())


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 head verify")
def test_retained_gfx950_head_verify_does_not_recompile():
    # Batch, page counts, request strides and every retained arena stride change.
    options = dict(cross_page=True, strided=True, projected=True, lower_bound=None)
    _case(8, 6, 2, (1,), lengths=[6] * 4, arena_step=2, **options)
    with assert_no_triton_compile(DECODE.gluon_kda_retained_verify_head_gfx950):
        _case(8, 6, 2, (1,), lengths=[6] * 5, arena_step=3, **options)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 verify plans")
@pytest.mark.parametrize("width", [2, 4, 8])
def test_retained_gfx950_warmup_covers_every_request_count(width):
    """Under warmup one verify compiles the plan of every request count a
    mixed batch can verify at."""
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    options = dict(
        cross_page=True,
        strided=False,
        projected=True,
        lower_bound=-5.0,
        output_norm=True,
    )

    def run(batch):
        _case(8, width, 2, (1,), lengths=[width] * batch, **options)

    def warm():
        with kernel_warmup(enabled=True):
            run(4)

    assert_warmup_covers(
        (
            DECODE.gluon_kda_fused_paged_verify_nostore_vmajor_gfx950,
            DECODE.gluon_kda_retained_verify_head_gfx950,
            DECODE.gluon_kda_retained_verify_split_gfx950,
        ),
        warm,
        run,
        (1, 2, 3, 5, 9, 17, 40),
    )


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
