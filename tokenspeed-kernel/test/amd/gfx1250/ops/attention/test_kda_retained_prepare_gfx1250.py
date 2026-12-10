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

"""GFX1250 TDM copies of Kimi K3's retained-prepare bases.

At K3's TP8 heads (12 x 128) and from three requests batched_prepare
copies every moved base that folds nothing by TDM and launches the shared
Triton kernel with COPY=False for the rest; fewer requests take that kernel
alone. Every output must equal that kernel's own path (COPY=True, as
other platforms and head counts run it) bit for bit: the pages of copied,
folded, kept and invalid rows, a layer on a non-unit key stride, the seeded
rings and the snapshots, eagerly and in a graph, on BF16 and FP32 pages.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.attention.kda import _retained
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import assert_no_triton_compile, is_cdna5

if not is_cdna5():
    pytest.skip(
        "AMD GFX1250 is required for the retained prepare's TDM copy",
        allow_module_level=True,
    )

from tokenspeed_kernel.ops.attention.kda._triton.retained import (  # isort: skip
    retained_batched_prepare_kernel,
)
from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.retained_prepare import (  # isort: skip
    gluon_kda_retained_prepare_copy_gfx1250,
)

_HEADS, _DIM, _CAPACITY, _WINDOW = 12, 128, 16, 6
_ROWS, _SLOTS = 12, 14
# Per row: (group 0 source, group 0 live, tokens, record slot, accepted
# count, ring state); group 1 keeps every row's page.
_ROW_CASES = (
    (1, 13, 6, 0, 0, 1),  # moves, folds nothing: the TDM copy
    (2, 14, 6, 1, _CAPACITY, 1),  # moves and folds every record
    (3, 3, 6, 2, 0, 1),  # keeps its page
    (4, 4, 6, 3, _CAPACITY - 4, 1),  # folds into its own page
    (5, 15, 6, 4, -1, 1),  # overflows without records: copied
    (6, 16, 6, 5, _CAPACITY + 1, 1),  # past the capacity: copied
    (0, 17, 6, 6, 0, 1),  # no source page
    (7, 27, 6, 7, 0, 1),  # live page outside the pool
    (8, 18, 0, 8, 0, 1),  # no tokens
    (9, 19, 6, _SLOTS, 0, 1),  # no resident record slot
    (10, 20, 6, 9, _CAPACITY - _WINDOW, 1),  # moves with records that fit
    (11, 21, 6, 10, 0, 0),  # moves and seeds its ring
)
_PAGES = 27


def _case(state_dtype):
    g = torch.Generator(device="cuda").manual_seed(5)
    layers = 4
    channels = 3 * _HEADS * _DIM
    states, convs, rings, descriptors = [], [], [], []
    for layer in range(layers):
        # Layer 3's keys sit two elements apart, so its moves stay in Triton.
        width = _DIM * (2 if layer == 3 else 1)
        state = (
            torch.randn(_PAGES, _HEADS, _DIM, width, device="cuda", generator=g) * 0.05
        ).to(state_dtype)[..., :: width // _DIM]
        conv = torch.randn(
            _PAGES, channels, 3, device="cuda", generator=g, dtype=torch.float32
        ).bfloat16()
        ring = torch.full(
            (_SLOTS, _WINDOW + 3, channels), -3.0, device="cuda", dtype=torch.bfloat16
        )
        descriptors.append(
            [
                ring.data_ptr(),
                conv.data_ptr(),
                _PAGES,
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
    sources = torch.tensor(
        [[c[0] for c in _ROW_CASES], [c[0] for c in _ROW_CASES]],
        device="cuda",
        dtype=torch.int32,
    )
    lives = torch.tensor(
        [[c[1] for c in _ROW_CASES], [c[0] for c in _ROW_CASES]],
        device="cuda",
        dtype=torch.int32,
    )
    sizes = [c[2] for c in _ROW_CASES]
    starts = torch.tensor(
        [sum(sizes[:i]) for i in range(_ROWS + 1)], device="cuda", dtype=torch.int32
    )
    shape = (_SLOTS, layers, _HEADS, _CAPACITY, _DIM)
    slot_state = torch.zeros(_SLOTS, 2, device="cuda", dtype=torch.int32)
    for source, live, tokens, slot, count, ring_state in _ROW_CASES:
        if slot < _SLOTS:
            slot_state[slot] = torch.tensor([count, ring_state])
    args = dict(
        descriptors=torch.tensor(descriptors, device="cuda", dtype=torch.uint64),
        # Layer 2 is in no group this round.
        group_indices=torch.tensor([0, 1, -1, 0], device="cuda", dtype=torch.int32),
        source_indices=sources,
        live_indices=lives,
        query_start_loc=starts,
        record_slots=torch.tensor(
            [c[3] for c in _ROW_CASES], device="cuda", dtype=torch.int64
        ),
        record_slot_count=_SLOTS,
        retained_correction=torch.randn(shape, device="cuda", generator=g) * 0.03,
        retained_key=torch.nn.functional.normalize(
            torch.randn(shape, device="cuda", generator=g), dim=-1
        ),
        retained_decay=torch.rand(shape, device="cuda", generator=g) * 0.2 + 0.7,
        retained_slot_state=slot_state,
        prepared_round_state=torch.zeros(_ROWS, 2, device="cuda", dtype=torch.int32),
        history_capacity=_CAPACITY,
        draft_token_num=_WINDOW,
        num_heads=_HEADS,
        head_dim=_DIM,
        conv_state_dtype=torch.bfloat16,
        recurrent_state_dtype=state_dtype,
    )
    # The descriptors address the pools and rings: keep them alive.
    return args, states, rings, convs


def _outputs(args, states, rings):
    return [*states, *rings, args["prepared_round_state"]]


def _bits(tensor):
    return tensor.contiguous().view(-1).view(torch.uint8)


def _without_tdm(monkeypatch):
    """Run batched_prepare as on a part without the TDM copy."""
    platform = replace(current_platform(), arch_version=ArchVersion(9, 5))
    monkeypatch.setattr(_retained, "current_platform", lambda: platform)


def _first_rows(args, rows):
    """The case's first ``rows`` requests (two take the Triton kernel alone)."""
    return dict(
        args,
        source_indices=args["source_indices"][:, :rows],
        live_indices=args["live_indices"][:, :rows],
        query_start_loc=args["query_start_loc"][: rows + 1],
        record_slots=args["record_slots"][:rows],
        prepared_round_state=args["prepared_round_state"][:rows],
    )


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize("rows", [_ROWS, 2])
def test_k3_tdm_copy_prepares_every_row_as_the_triton_kernel(
    state_dtype, captured, rows, monkeypatch
):
    args, states, rings, keep = _case(state_dtype)
    args = _first_rows(args, rows)
    initial = [x.clone() for x in _outputs(args, states, rings)]
    with monkeypatch.context() as patched:
        _without_tdm(patched)
        _retained.batched_prepare(**args)
    expected = [x.clone() for x in _outputs(args, states, rings)]
    for value, before in zip(_outputs(args, states, rings), initial):
        value.copy_(before)
    if captured:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _retained.batched_prepare(**args)
        for value, before in zip(_outputs(args, states, rings), initial):
            value.copy_(before)
        graph.replay()
    else:
        _retained.batched_prepare(**args)
    torch.cuda.synchronize()
    for got, want in zip(_outputs(args, states, rings), expected):
        assert torch.equal(_bits(got), _bits(want))
    # The fixture moves real data: row 0's group-0 live pages hold its source.
    for layer in (0, 3):
        assert torch.equal(_bits(states[layer][13]), _bits(initial[layer][1]))
    assert not torch.equal(_bits(states[0][14]), _bits(initial[0][2]))


def test_k3_tdm_copy_does_not_specialize_dynamic_metadata():
    args, states, rings, keep = _case(torch.float32)
    _retained.batched_prepare(**args)
    _retained.batched_prepare(**_first_rows(args, 2))
    with assert_no_triton_compile(
        gluon_kda_retained_prepare_copy_gfx1250, retained_batched_prepare_kernel
    ):
        for batch, padded in ((1, 1), (2, 5), (5, 16), (12, 17), (12, 48)):
            pitch = -(-padded // 32) * 32
            tables = torch.full((2, 2, pitch), 1, device="cuda", dtype=torch.int32)
            tables[1] = 13
            _retained.batched_prepare(
                **dict(
                    args,
                    source_indices=tables[0, :, :batch],
                    live_indices=tables[1, :, :batch],
                    query_start_loc=torch.arange(
                        batch + 1, device="cuda", dtype=torch.int32
                    ),
                    record_slots=torch.zeros(batch, device="cuda", dtype=torch.int64),
                    prepared_round_state=torch.zeros(
                        batch, 2, device="cuda", dtype=torch.int32
                    ),
                )
            )
    torch.cuda.synchronize()
