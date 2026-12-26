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

"""EAGLE-Harness device policy kernels: the cumulative ranked scores
select_verify publishes against torch's, bit for bit, at every shape the
policy ranks; on AMD its verify width mirrored to the host and bounded by
the state's verify cap word."""

import pytest
import torch
from tokenspeed_kernel.ops.sampling.eagle_harness import (
    eagle_harness_policy_max_rows,
    eagle_harness_policy_select_verify,
    eagle_harness_policy_verify_cap_supported,
)
from tokenspeed_kernel.platform import current_platform

# The CUDA build serves NVIDIA, the Triton build AMD (ops/sampling/eagle_harness).
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (current_platform().is_nvidia or current_platform().is_cdna4),
    reason="the eagle_harness kernels are built for NVIDIA and gfx950 only",
)

_DEVICE = "cuda"
_MAX_COLS = 64
# The scores one ranking scans (128 threads x 16 items).
_SCAN_TILE = 2048
# Indices of the policy state scalars a ranking uses; all others zero make a first unsampled round.
_RANKED_COUNT, _BATCH_SIZE, _VERIFY_COUNT, _FLAT, _NUM_STATE = 6, 7, 17, 18, 22
_SAMPLED, _VERIFY_NUM, _VERIFY_CAP = 8, 19, 21


def _one_context_tables(max_rows: int) -> tuple[torch.Tensor, ...]:
    """Cost tables of one context without measured widths, for up to
    ``max_rows`` requests: the verify is width 1."""
    i32 = dict(dtype=torch.int32, device=_DEVICE)
    f64 = dict(dtype=torch.float64, device=_DEVICE)
    return (
        torch.zeros((1, 1, 2), **i32),
        torch.zeros((1, 1, 8), **f64),
        torch.zeros((max_rows, 1), **i32),
        torch.zeros((max_rows, 1, 2), **f64),
    )


def _ranked_rows(
    rows: int, cols: int, binades: int, generator: torch.Generator
) -> torch.Tensor:
    """Each row's scores in rank order: descending scores in (0, 1) spread
    over ``binades`` binades (many: sums in another order round apart)."""
    scores = torch.rand((rows, cols), generator=generator, dtype=torch.float64)
    scale = torch.exp2(-torch.randint(0, binades, (rows, cols), generator=generator))
    return (scores * scale).float().sort(dim=-1, descending=True).values


@pytest.mark.parametrize("flat", [False, True])
def test_ranked_scores_match_torch(flat: bool) -> None:
    # 256 rows on 64-wide wavefronts (the Triton build, CDNA), 32 on 32-wide
    # ones and on NVIDIA. A flat round (its batch can exceed one: it keeps the
    # tiny flag of the round that last compared) ranks the first
    # min(rows * cols, 2048) scores, the scan tile, and counts those.
    max_rows = eagle_harness_policy_max_rows()
    generator = torch.Generator().manual_seed(int(flat))
    # The kernel reads the live corner of a row-padded buffer.
    buffer = torch.full((max_rows + 3, _MAX_COLS + 5), float("nan"), device=_DEVICE)
    top_scores = buffer[:, :_MAX_COLS]
    out = torch.empty(max_rows * _MAX_COLS, device=_DEVICE)  # published scores
    state = torch.zeros(_NUM_STATE, dtype=torch.int32, device=_DEVICE)
    tables = _one_context_tables(max_rows)
    i32 = dict(dtype=torch.int32, device=_DEVICE)
    recent, hist = torch.zeros(1, **i32), torch.zeros((max_rows, 1), **i32)
    shapes, mismatches = [], []
    for binades in (1, 24):
        for rows in range(1, max_rows + 1):
            for cols in range(1, _MAX_COLS + 1):
                shapes.append((binades, rows, cols))
                top = _ranked_rows(rows, cols, binades, generator).to(_DEVICE)
                expected = torch.cumsum(
                    top.view(-1) if flat else top.mean(dim=0), dim=0
                )
                buffer[:rows, :cols] = top
                state.zero_()
                state[_BATCH_SIZE] = rows
                state[_VERIFY_COUNT] = cols
                state[_FLAT] = flat
                eagle_harness_policy_select_verify(
                    state, recent, hist, out, top_scores, *tables, 1, 0
                )
                n = min(expected.numel(), _SCAN_TILE)
                mismatches.append(
                    (state[_RANKED_COUNT] != n)
                    | (
                        out[:n].view(torch.int32) != expected[:n].view(torch.int32)
                    ).any()
                )
    failed = torch.stack(mismatches).nonzero().flatten().tolist()
    assert not failed, f"(binades, rows, cols) {[shapes[i] for i in failed[:5]]}"


@pytest.mark.skipif(
    not current_platform().is_amd, reason="the host mirror is the Triton build's"
)
def test_the_verify_width_is_mirrored_to_the_host_tagged_with_the_round() -> None:
    """With ``verify_host``, the width is stored to pinned host memory as
    ``(seq << 8) | width``; a state of no live request stores nothing."""
    max_rows = eagle_harness_policy_max_rows()
    i32 = dict(dtype=torch.int32, device=_DEVICE)
    recent, hist = torch.zeros(1, **i32), torch.zeros((max_rows, 1), **i32)
    published = torch.zeros(_MAX_COLS, device=_DEVICE)
    top_scores = torch.full((1, 4), 0.5, device=_DEVICE)
    seq = torch.tensor([5], dtype=torch.int64, device=_DEVICE)
    verify_host = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
    state = torch.zeros(_NUM_STATE, **i32)
    args = (recent, hist, published, top_scores, *_one_context_tables(max_rows), 1, 0)

    eagle_harness_policy_select_verify(state, *args, seq=seq, verify_host=verify_host)
    torch.cuda.synchronize()
    assert int(verify_host.item()) == 0

    state[_BATCH_SIZE] = 1
    state[_VERIFY_COUNT] = 4
    eagle_harness_policy_select_verify(state, *args, seq=seq, verify_host=verify_host)
    torch.cuda.synchronize()
    verify_num = int(state[_VERIFY_NUM].item())
    assert verify_num >= 1
    assert int(verify_host.item()) == (5 << 8) | verify_num


@pytest.mark.skipif(
    not current_platform().is_amd, reason="the host mirror is the Triton build's"
)
def test_verify_host_needs_its_round_count() -> None:
    max_rows = eagle_harness_policy_max_rows()
    i32 = dict(dtype=torch.int32, device=_DEVICE)
    with pytest.raises(ValueError, match="verify_host and seq go together"):
        eagle_harness_policy_select_verify(
            torch.zeros(_NUM_STATE, **i32),
            torch.zeros(1, **i32),
            torch.zeros((max_rows, 1), **i32),
            torch.zeros(_MAX_COLS, device=_DEVICE),
            torch.zeros((1, 1), device=_DEVICE),
            *_one_context_tables(max_rows),
            1,
            0,
            verify_host=torch.zeros((1,), dtype=torch.int64, pin_memory=True),
        )


def test_only_the_triton_build_reads_the_verify_cap() -> None:
    assert eagle_harness_policy_verify_cap_supported() is current_platform().is_amd


@pytest.mark.skipif(
    not current_platform().is_amd, reason="the verify cap is the Triton build's"
)
@pytest.mark.parametrize("cap", [None, 0, 4])
def test_the_verify_cap_word_bounds_the_width(cap: int | None) -> None:
    """A state's verify cap (0: none) bounds the width it stores and books in
    the history. A state one word short (None), laid out before the cap,
    verifies uncapped and never touches the word past it."""
    max_rows = eagle_harness_policy_max_rows()
    i32 = dict(dtype=torch.int32, device=_DEVICE)
    f64 = dict(dtype=torch.float64, device=_DEVICE)
    buffer = torch.zeros(_NUM_STATE, **i32)
    buffer[_VERIFY_CAP] = 4 if cap is None else cap
    state = buffer[:_VERIFY_CAP] if cap is None else buffer
    # A sampled first round of 8 ranked nodes verifies the widest measured
    # width it holds: 8 (widths 1 and 8).
    state[_BATCH_SIZE] = 1
    state[_VERIFY_COUNT] = 8
    state[_SAMPLED] = 1
    hist = torch.zeros((max_rows, 1), **i32)
    eagle_harness_policy_select_verify(
        state,
        torch.zeros(1, **i32),
        hist,
        torch.zeros(_MAX_COLS, device=_DEVICE),
        torch.full((1, 8), 0.5, device=_DEVICE),
        torch.tensor([[[2, 0, 7]]], **i32),
        torch.zeros((1, 1, 16), **f64),
        torch.zeros((max_rows, 1), **i32),
        torch.zeros((max_rows, 1, 2), **f64),
        1,
        0,
    )
    width = 4 if cap == 4 else 8
    assert int(state[_VERIFY_NUM].item()) == width == int(hist[0, 0].item())
    assert int(buffer[_VERIFY_CAP].item()) == (4 if cap is None else cap)


@pytest.mark.skipif(
    not current_platform().is_amd, reason="the Triton build checks the layout"
)
@pytest.mark.parametrize("words", [_NUM_STATE - 2, _NUM_STATE + 1])
def test_a_state_of_another_layout_is_refused(words: int) -> None:
    max_rows = eagle_harness_policy_max_rows()
    i32 = dict(dtype=torch.int32, device=_DEVICE)
    with pytest.raises(ValueError, match="policy state must hold"):
        eagle_harness_policy_select_verify(
            torch.zeros(words, **i32),
            torch.zeros(1, **i32),
            torch.zeros((max_rows, 1), **i32),
            torch.zeros(_MAX_COLS, device=_DEVICE),
            torch.zeros((1, 1), device=_DEVICE),
            *_one_context_tables(max_rows),
            1,
            0,
        )
