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

"""The AMD Gluon retained prepare against the Triton prepare, bit for bit."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.attention import kda
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile, is_cdna4, is_cdna5

if not (is_cdna4() or is_cdna5()):
    pytest.skip("requires gfx950 or gfx1250", allow_module_level=True)

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.kda._triton import retained as triton_retained
from tokenspeed_kernel_amd.ops import _kda_records as records

DIM = 128
LAYERS = 3


def _case(*, heads, capacity, window, state_dtype, strided, seed=0):
    """Rows that fold in place, fold into a moved page, copy a moved base,
    keep their page, carry a count past the capacity, and pad the batch,
    over two page-table groups; even record slots seed their rings."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, slots, pages = 7, 9, 16
    channels = 3 * heads * DIM
    fold = capacity - window + 1
    # (source, live, record slot, count, tokens) for group 0; group 1 moves
    # row 0 and keeps row 2's page.
    table = [
        (1, 1, 1, capacity, window),
        (2, 9, 2, fold, window),
        (3, 10, 3, capacity - window, window),
        (4, 4, 4, 2, window),
        (5, 11, 5, capacity + 3, window),
        (6, 12, 6, fold, 0),
        (7, 13, slots, fold, window),
    ]
    sources = torch.full((2, 32), -1, device="cuda", dtype=torch.int32)
    lives = torch.full((2, 32), -1, device="cuda", dtype=torch.int32)
    for row, (source, live, *_rest) in enumerate(table):
        sources[:, row] = source
        lives[:, row] = live
    lives[1, 0] = 14
    lives[1, 2] = 3
    starts = torch.tensor(
        [0] + torch.tensor([x[4] for x in table]).cumsum(0).tolist(),
        device="cuda",
        dtype=torch.int32,
    )
    record_slots = torch.tensor([x[2] for x in table], device="cuda")
    slot_state = torch.zeros(slots, 2, device="cuda", dtype=torch.int32)
    for _source, _live, slot, count, _tokens in table:
        if slot < slots:
            slot_state[slot] = torch.tensor([count, 0 if slot % 2 == 0 else 2])
    shape = (slots, LAYERS, heads, capacity, DIM)
    if strided:
        wide = (slots, LAYERS, heads, capacity, 2 * DIM)
        fields = [torch.empty(wide, device="cuda")[..., ::2] for _ in range(3)]
    else:
        fields = [torch.empty(shape, device="cuda") for _ in range(3)]
    fields[0].copy_(torch.randn(shape, device="cuda", generator=gen) * 0.03)
    fields[1].copy_(torch.randn(shape, device="cuda", generator=gen) * 0.03)
    fields[2].copy_(torch.rand(shape, device="cuda", generator=gen) * 0.5 + 0.5)
    # Exact zero and unit decays, and zero corrections, keep signed zeros.
    fields[2][1, :, :, 1, : DIM // 2] = 0.0
    fields[2][2] = 1.0
    fields[0][1, :, :, 2] = 0.0
    states, convs, rings, descriptors = [], [], [], []
    for layer in range(LAYERS):
        raw = torch.randn(
            pages,
            heads + 1,
            DIM,
            DIM * (2 if strided else 1),
            device="cuda",
            generator=gen,
        ).to(state_dtype)
        state = (raw[..., ::2] if strided else raw)[:, :heads]
        state[:, :, 0, :4] = -0.0
        conv = torch.randn(pages, channels, 3, device="cuda", generator=gen).bfloat16()
        ring = torch.full((slots, window + 3, channels), -3.0, device="cuda").bfloat16()
        descriptors.append(
            [
                ring.data_ptr(),
                conv.data_ptr(),
                pages,
                ring.stride(1),
                *conv.stride(),
                state.data_ptr(),
                *state.stride(),
                ring.stride(0),
            ]
        )
        states.append(state)
        convs.append(conv)
        rings.append(ring)
    args = dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        group_indices=torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32),
        source_indices=sources[:, :rows],
        live_indices=lives[:, :rows],
        query_start_loc=starts,
        record_slots=record_slots,
        record_slot_count=slots,
        retained_correction=fields[0],
        retained_key=fields[1],
        retained_decay=fields[2],
        retained_slot_state=slot_state,
        prepared_round_state=torch.full(
            (rows, 2), -9, device="cuda", dtype=torch.int32
        ),
        history_capacity=capacity,
        draft_token_num=window,
        num_heads=heads,
        head_dim=DIM,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )
    return args, (states, rings, convs)


def _triton_prepare(args):
    """The Triton prepare kernel with its own launch, as both vendors ran it."""
    records_ = (
        args["retained_correction"],
        args["retained_key"],
        args["retained_decay"],
    )
    sources, lives = args["source_indices"], args["live_indices"]
    layers, batch = args["descriptors"].shape[0], args["record_slots"].numel()
    heads = args["num_heads"]
    splits = min(
        heads, max(1, triton.cdiv(16 * current_platform().sm_count, layers * batch))
    )
    types = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16}
    triton_retained.retained_batched_prepare_kernel[(layers, batch, splits)](
        args["descriptors"],
        args["group_indices"],
        sources,
        lives,
        args["query_start_loc"],
        args["record_slots"],
        args["retained_slot_state"],
        args["prepared_round_state"],
        *records_,
        sources.shape[0],
        *sources.stride(),
        *lives.stride(),
        args["query_start_loc"].stride(0),
        args["record_slots"].stride(0),
        args["record_slot_count"],
        args["retained_slot_state"].stride(0),
        *(x.stride() for x in records_),
        CAPACITY=args["history_capacity"],
        WINDOW=args["draft_token_num"],
        CHANNELS=3 * heads * DIM,
        CONV=tl.bfloat16,
        STATE=types[args["recurrent_state_dtype"]],
        HEADS=heads,
        DIM=DIM,
        KEYS=DIM,
        ROWS=2048 // DIM,
        SEED_BLOCK=512,
        num_warps=4,
    )


def _bits(x):
    return x.view(torch.int32 if x.dtype == torch.float32 else torch.int16)


def _resolve_prepare(heads):
    prepare = kda.resolve_kda_batched_retained_prepare(
        torch.bfloat16, num_heads=heads, head_dim=DIM, recurrent_layout="v_major"
    )
    assert prepare is not None and prepare.name == "gluon_kda_batched_retained_prepare"
    return prepare


@pytest.mark.parametrize(
    "heads, capacity, window, state_dtype, strided",
    [
        (12, 16, 8, torch.float32, False),
        (12, 16, 6, torch.float32, True),
        (3, 18, 4, torch.float32, False),
        (2, 8, 1, torch.bfloat16, True),
    ],
)
def test_gluon_prepare_matches_triton_prepare_bitwise(
    heads, capacity, window, state_dtype, strided
):
    """Folds, base copies, ring seeds and snapshots equal the Triton prepare's
    bit for bit: each value applies the records in order as fma(u, k, s * d)."""
    args, (states, rings, _convs) = _case(
        heads=heads,
        capacity=capacity,
        window=window,
        state_dtype=state_dtype,
        strided=strided,
    )
    before = [(x.clone(), r.clone()) for x, r in zip(states, rings)]
    snapshot = args["prepared_round_state"].clone()
    _triton_prepare(args)
    expected = [(x.clone(), r.clone()) for x, r in zip(states, rings)]
    expected_snapshot = args["prepared_round_state"].clone()
    for (state, ring), (state0, ring0) in zip(zip(states, rings), before):
        state.copy_(state0)
        ring.copy_(ring0)
    args["prepared_round_state"].copy_(snapshot)

    _resolve_prepare(heads)(**args)

    for (state, ring), (state1, ring1), (state0, _) in zip(
        zip(states, rings), expected, before
    ):
        assert torch.equal(_bits(state), _bits(state1))
        assert torch.equal(_bits(ring), _bits(ring1))
        # The case folds and copies something in every layer.
        assert not torch.equal(_bits(state), _bits(state0))
    assert torch.equal(args["prepared_round_state"], expected_snapshot)


def test_gluon_prepare_does_not_specialize_dynamic_metadata():
    """Batch sizes and padded page-table pitches reuse one compiled prepare."""
    args, keepalive = _case(
        heads=12, capacity=16, window=6, state_dtype=torch.float32, strided=False
    )
    prepare = _resolve_prepare(12)
    prepare(**args)
    with assert_no_triton_compile(records.gluon_kda_batched_retained_prepare):
        for batch, padded in ((1, 1), (2, 5), (5, 16), (17, 17), (33, 48)):
            pitch = -(-padded // 32) * 32
            tables = torch.full((2, 2, pitch), -1, device="cuda", dtype=torch.int32)
            tables[:, :, :batch] = 1
            prepare(
                **dict(
                    args,
                    source_indices=tables[0, :, :batch],
                    live_indices=tables[1, :, :batch],
                    query_start_loc=torch.arange(
                        batch + 1, device="cuda", dtype=torch.int32
                    ),
                    record_slots=torch.arange(batch, device="cuda") % 9,
                    prepared_round_state=torch.zeros(
                        batch, 2, device="cuda", dtype=torch.int32
                    ),
                )
            )
    del keepalive
