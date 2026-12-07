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

"""GFX950 Gluon QSA sparse attention checks."""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.qsa import (
    torch_qsa_selected_attention,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

import tokenspeed_kernel.ops.attention.qsa  # noqa: E402,F401
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul  # noqa: E402
from tokenspeed_kernel.ops.attention.qsa import qsa_sparse_attention  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.qsa.sparse_attention import (  # noqa: E402
    gluon_qsa_sparse_attention_gfx950,
    gluon_qsa_sparse_attention_merge_gfx950,
    launch_gluon_qsa_sparse_attention_gfx950,
)

_SLOTS = 4096
_WIDTH = 2051


def _reference(q, k_cache, v_cache, selected_slots, scale):
    return torch_qsa_selected_attention(
        q, k_cache, v_cache, selected_slots, scale, 1.0, 1.0
    )


def _inputs(rows, num_heads, num_kv_heads, cache_dtype, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(
        (rows, num_heads, 256), generator=generator, device="cuda"
    ).bfloat16()
    k_cache = torch.randn(
        (_SLOTS, num_kv_heads, 256), generator=generator, device="cuda"
    ).to(cache_dtype)
    v_cache = torch.randn(
        (_SLOTS, num_kv_heads, 256), generator=generator, device="cuda"
    ).to(cache_dtype)
    # Slot 0 holds NaN padding and must never be read as a valid slot.
    k_cache[0] = float("nan")
    v_cache[0] = float("nan")
    selected = torch.randint(
        2, _SLOTS, (rows, _WIDTH), generator=generator, device="cuda"
    )
    # Invalid runs in the middle (as block top-k leaves them), scattered
    # invalid entries, a valid tail, a short row and a row without valid
    # slots. The power-of-two head and the tail past it compact separately:
    # with enough rows, row 1 has a hole in its tail and row 2 only tail
    # slots.
    selected[:, 900:1700] = -1
    selected[:, 7] = 0
    selected[:, 31] = -5
    selected[0, 20:] = -1
    if rows > 3:
        selected[1, 2049] = -1
        selected[2, :2048] = -1
    selected[-1] = -1
    return q, k_cache, v_cache, selected.int()


# Few rows split each row's slots over many workgroups, 192 rows over two
# (24 heads, 2 KV heads); many rows take one workgroup each. 24 query heads on
# one KV head span two 16-head blocks. Every head layout runs every row count;
# the cache dtype alternates so that it also meets each, and the two-workgroup
# split runs in both.
@pytest.mark.parametrize(
    ("cache_dtype", "rows", "num_heads", "num_kv_heads"),
    [
        pytest.param(torch.bfloat16, 3, 12, 1, id="12-1-3-bf16"),
        pytest.param(torch.bfloat16, 192, 12, 1, id="12-1-192-bf16"),
        pytest.param(torch.float8_e4m3fn, 1500, 12, 1, id="12-1-1500-fp8"),
        pytest.param(torch.float8_e4m3fn, 3, 24, 2, id="24-2-3-fp8"),
        pytest.param(torch.bfloat16, 192, 24, 2, id="24-2-192-bf16"),
        pytest.param(torch.float8_e4m3fn, 192, 24, 2, id="24-2-192-fp8"),
        pytest.param(torch.bfloat16, 1500, 24, 2, id="24-2-1500-bf16"),
        pytest.param(torch.bfloat16, 3, 24, 1, id="24-1-3-bf16"),
        pytest.param(torch.float8_e4m3fn, 192, 24, 1, id="24-1-192-fp8"),
        pytest.param(torch.float8_e4m3fn, 1500, 24, 1, id="24-1-1500-fp8"),
    ],
)
def test_gluon_qsa_sparse_attention_matches_reference(
    cache_dtype, rows, num_heads, num_kv_heads
) -> None:
    q, k_cache, v_cache, selected = _inputs(rows, num_heads, num_kv_heads, cache_dtype)
    scale = 256**-0.5
    output = launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=scale,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=1.0 if cache_dtype == torch.float8_e4m3fn else None,
        v_scale=1.0 if cache_dtype == torch.float8_e4m3fn else None,
    )
    check = sorted({0, 1, 2, rows // 2, rows - 2, rows - 1})
    expected = _reference(q[check], k_cache, v_cache, selected[check], scale)
    torch.testing.assert_close(output[check], expected, atol=4e-3, rtol=1e-2)
    assert torch.all(output[-1] == 0)


# Prefill rows (``max_seqlen_q`` None): up to 16 rows gather non-temporally as
# decode rows do, more rows with cached loads; split and unsplit grids.
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows", [3, 16, 17, 192, 1500])
def test_gluon_qsa_sparse_attention_prefill_rows_match_reference(
    cache_dtype, rows
) -> None:
    q, k_cache, v_cache, selected = _inputs(rows, 24, 2, cache_dtype)
    scale = 256**-0.5
    fp8 = cache_dtype == torch.float8_e4m3fn
    output = launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=scale,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        k_scale=1.0 if fp8 else None,
        v_scale=1.0 if fp8 else None,
    )
    # The gathers' cache hint changes no bit: one-row decode requests always
    # gather non-temporally.
    decode = launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=scale,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=1.0 if fp8 else None,
        v_scale=1.0 if fp8 else None,
    )
    assert torch.equal(output, decode)
    check = sorted({0, 1, 2, rows // 2, rows - 2, rows - 1})
    expected = _reference(q[check], k_cache, v_cache, selected[check], scale)
    torch.testing.assert_close(output[check], expected, atol=4e-3, rtol=1e-2)
    assert torch.all(output[-1] == 0)


# Through the op, with and without the logical metadata the per-row kernel
# ignores: a prefill and one-row decode requests of the same rows.
@pytest.mark.parametrize("max_seqlen_q", [None, 1])
@pytest.mark.parametrize("rows", [9, 40])
def test_gluon_qsa_sparse_attention_runs_through_the_op(max_seqlen_q, rows) -> None:
    q, k_cache, v_cache, selected = _inputs(rows, 24, 2, torch.bfloat16)
    scale = 256**-0.5
    output = qsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        selected,
        scale=scale,
        max_seqlen_q=max_seqlen_q,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
        override="gluon_qsa_sparse_attention_gfx950",
        solution=None,
        sparse_metadata=None,
    )
    expected = _reference(q, k_cache, v_cache, selected, scale)
    torch.testing.assert_close(output, expected, atol=4e-3, rtol=1e-2)


def _request_inputs(rows, q_len, num_heads, num_kv_heads, cache_dtype, share, seed=0):
    """Decode rows of requests of ``q_len`` rows; row j of a request selects its
    request's slots in increasing order up to its causal position, so rows
    of a request share a prefix of their compacted lists as the indexer's
    increasing block ids make them. ``share`` False keeps the rows' lists
    independent. Holes, an empty row and a short row exercise the compaction."""

    q, k_cache, v_cache, _ = _inputs(rows, num_heads, num_kv_heads, cache_dtype, seed)
    generator = torch.Generator(device="cuda").manual_seed(seed + 1)
    lengths = torch.randint(
        300, 2000, (rows,), generator=torch.Generator().manual_seed(seed + 2)
    ).tolist()
    selected = torch.full((rows, _WIDTH), -1, dtype=torch.int32, device="cuda")
    for request in range((rows + q_len - 1) // q_len):
        first = request * q_len
        length = lengths[request]
        slots = (
            torch.randperm(_SLOTS - 2, generator=generator, device="cuda")[:length]
            .sort()
            .values.int()
            + 2
        )
        for row in range(first, min(first + q_len, rows)):
            if share:
                own = slots[: length - (q_len - 1 - (row - first))]
            else:
                own = (
                    torch.randperm(_SLOTS - 2, generator=generator, device="cuda")[
                        :length
                    ]
                    .sort()
                    .values.int()
                    + 2
                )
            selected[row, : own.numel()] = own
            # A hole in the middle, a different one per row.
            selected[row, 100 + 3 * (row - first)] = -1
    selected[rows // 3, :] = -1
    selected[rows - 1, 5:] = -1
    return q, k_cache, v_cache, selected


# Row pairs: consecutive rows of a request share a compacted prefix that is
# gathered once for the pair. Pairs stay within a request (q_len 4), straddle
# two requests (q_len 3) or hold an odd last row; lists that share nothing
# take the pair's separate tiles; groups of 8 and 4 heads fill half the MFMA
# rows; 1100 rows leave the pairs unsplit and 520 split them in two.
@pytest.mark.parametrize(
    ("cache_dtype", "rows", "q_len", "num_heads", "num_kv_heads", "share"),
    [
        pytest.param(torch.bfloat16, 520, 4, 16, 2, True, id="16-2-520-bf16-shared"),
        pytest.param(
            torch.float8_e4m3fn, 521, 4, 16, 2, True, id="16-2-521-fp8-shared"
        ),
        pytest.param(torch.bfloat16, 1100, 3, 16, 2, True, id="16-2-1100-q3-bf16"),
        pytest.param(torch.float8_e4m3fn, 520, 4, 16, 2, False, id="16-2-520-fp8-own"),
        pytest.param(torch.bfloat16, 515, 5, 8, 1, True, id="8-1-515-q5-bf16"),
        pytest.param(torch.bfloat16, 600, 4, 8, 2, True, id="8-2-600-bf16"),
        pytest.param(torch.float8_e4m3fn, 777, 4, 4, 2, True, id="4-2-777-fp8"),
    ],
)
def test_gluon_qsa_sparse_attention_row_pairs_match_reference(
    cache_dtype, rows, q_len, num_heads, num_kv_heads, share
) -> None:
    q, k_cache, v_cache, selected = _request_inputs(
        rows, q_len, num_heads, num_kv_heads, cache_dtype, share
    )
    scale = 256**-0.5
    fp8 = cache_dtype == torch.float8_e4m3fn
    output = launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=scale,
        max_seqlen_q=q_len,
        metadata_capacity_rows=None,
        k_scale=1.0 if fp8 else None,
        v_scale=1.0 if fp8 else None,
    )
    check = sorted(
        {0, 1, 2, 3, 4, rows // 3, rows // 2, rows // 2 + 1, rows - 2, rows - 1}
    )
    expected = _reference(q[check], k_cache, v_cache, selected[check], scale)
    torch.testing.assert_close(output[check], expected, atol=4e-3, rtol=1e-2)
    assert torch.all(output[rows // 3] == 0)


# Single rows (12 heads, one KV head) and row pairs (16 heads, two KV heads, 520
# rows of four) both gather from the far end of the caches.
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    ("rows", "q_len", "num_heads", "num_kv_heads"),
    [(5, 1, 12, 1), (520, 4, 16, 2)],
    ids=["rows", "pairs"],
)
def test_gluon_qsa_sparse_attention_reads_caches_beyond_2gib(
    cache_dtype, rows, q_len, num_heads, num_kv_heads
) -> None:
    # Serving caches exceed the 32-bit byte reach of buffer loads; select
    # slots at the end of > 2 GiB K and V caches.
    small = 8192
    q, k_small, v_small, selected = _request_inputs(
        rows, q_len, num_heads, num_kv_heads, cache_dtype, True
    )
    slots = 2**31 // (num_kv_heads * 256 * k_small.element_size()) + 2 * small
    k_cache = torch.empty((slots, num_kv_heads, 256), dtype=cache_dtype, device="cuda")
    v_cache = torch.empty_like(k_cache)
    k_cache[:2] = k_small[:2]
    v_cache[:2] = v_small[:2]
    k_cache[-small:] = torch.randn((small, num_kv_heads, 256), device="cuda").to(
        cache_dtype
    )
    v_cache[-small:] = torch.randn((small, num_kv_heads, 256), device="cuda").to(
        cache_dtype
    )
    selected = torch.where(selected > 0, selected + (slots - _SLOTS), selected)
    scale = 256**-0.5
    output = launch_gluon_qsa_sparse_attention_gfx950(
        q,
        k_cache,
        v_cache,
        selected,
        scale=scale,
        max_seqlen_q=q_len,
        metadata_capacity_rows=None,
        k_scale=1.0 if cache_dtype == torch.float8_e4m3fn else None,
        v_scale=1.0 if cache_dtype == torch.float8_e4m3fn else None,
    )
    check = sorted({0, 1, rows // 3, rows // 2, rows - 2, rows - 1})
    expected = _reference(q[check], k_cache, v_cache, selected[check], scale)
    torch.testing.assert_close(output[check], expected, atol=4e-3, rtol=1e-2)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_gluon_qsa_sparse_attention_rejects_unaligned_cache_rows(cache_dtype) -> None:
    # K/V rows are gathered as 16-byte words.
    q, k_cache, v_cache, selected = _inputs(3, 12, 1, cache_dtype)
    unaligned = torch.empty((_SLOTS * 256 + 4,), dtype=cache_dtype, device="cuda")[
        4:
    ].view(_SLOTS, 1, 256)
    with pytest.raises(ValueError, match="16-byte aligned"):
        launch_gluon_qsa_sparse_attention_gfx950(
            q,
            unaligned,
            v_cache,
            selected,
            scale=0.0625,
            max_seqlen_q=None,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
        )


@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "max_seqlen_q"),
    [(12, 1, None), (16, 2, 4)],
    ids=["12-1-ragged", "16-2-verify"],
)
def test_gluon_qsa_sparse_attention_does_not_recompile_per_batch(
    num_heads, num_kv_heads, max_seqlen_q
) -> None:
    def run(rows):
        q, k_cache, v_cache, selected = _inputs(
            rows, num_heads, num_kv_heads, torch.bfloat16
        )
        launch_gluon_qsa_sparse_attention_gfx950(
            q,
            k_cache,
            v_cache,
            selected,
            scale=0.0625,
            max_seqlen_q=max_seqlen_q,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
        )

    # Warm the unsplit and split variants, with and without row pairs, and one
    # merge kernel per power-of-two split bucket (1 to 32 splits).
    for rows in (1, 9, 40, 100, 150, 220, 300, 400, 500, 800, 1100, 2048):
        run(rows)
    with assert_no_triton_compile(
        gluon_qsa_sparse_attention_gfx950,
        gluon_qsa_sparse_attention_merge_gfx950,
    ):
        for rows in (2, 5, 17, 33, 64, 99, 129, 191, 257, 511, 1025, 3000):
            run(rows)


# A split without valid slots carries a log-sum-exp of -inf and stores no
# partial, so the merge must not read its row: the scratch there is
# uninitialized (NaN here), and rows whose splits are all empty (graph
# padding) merge to zeros.
@pytest.mark.parametrize("num_splits", [1, 3, 6, 16, 32])
def test_gluon_qsa_sparse_attention_merge_skips_splits_without_slots(
    num_splits,
) -> None:
    rows, num_heads, value_dim = 12, 16, 256
    generator = torch.Generator(device="cuda").manual_seed(40 + num_splits)
    partial_out = torch.randn(
        (rows, num_heads, num_splits, value_dim), generator=generator, device="cuda"
    )
    partial_lse = torch.randn(
        (rows, num_heads, num_splits), generator=generator, device="cuda"
    )
    empty = (
        torch.rand((rows, num_heads, num_splits), generator=generator, device="cuda")
        < 0.4
    )
    empty[3] = True  # a row without any valid slot
    empty[5, :, 1:] = True  # a single live split
    empty[7] = False
    partial_lse[empty] = float("-inf")
    partial_out[empty] = float("nan")
    output = torch.empty((rows, num_heads, value_dim), device="cuda").bfloat16()
    gluon_qsa_sparse_attention_merge_gfx950[(rows, num_heads)](
        partial_out,
        partial_lse,
        output,
        output,
        num_splits,
        output.stride(0),
        output.stride(1),
        0,
        0,
        NUM_HEADS=num_heads,
        VALUE_DIM=value_dim,
        MAX_SPLITS=1 << (num_splits - 1).bit_length(),
        GATE=False,
        num_warps=2,
    )
    # Splits weigh 2^lse (base-2 log-sum-exp); an empty split weighs zero.
    weights = torch.softmax(partial_lse.double() * math.log(2.0), dim=-1)
    weights = torch.where(empty, 0.0, weights).nan_to_num(0.0)
    parts = torch.where(empty[..., None], 0.0, partial_out.double())
    expected = (parts * weights[..., None]).sum(dim=2)
    torch.testing.assert_close(output.double(), expected, atol=2e-2, rtol=8e-3)
    assert torch.all(output[3] == 0)


def _packed_gate(rows, num_heads, seed):
    """Gate logits as the model's projection packs them: a strided view
    between the query halves, with saturating and zero logits."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    packed = (
        torch.randn((rows, num_heads, 2, 256), generator=generator, device="cuda") * 3
    ).bfloat16()
    packed[0, 0, 1, :6] = torch.tensor(
        [float("inf"), float("-inf"), 90.0, -90.0, 0.0, 1e-30], device="cuda"
    ).bfloat16()
    return packed.unbind(dim=2)[1]


# The output gate: bit for bit sigmoid_mul of the ungated output, from the
# merge of a split launch (3, 192 and 256 rows), from the attention kernel
# of an unsplit one (1500 rows; 600 rows in pairs) and for paired rows.
@pytest.mark.parametrize(
    ("cache_dtype", "rows", "num_heads", "max_seqlen_q"),
    [
        pytest.param(torch.bfloat16, 3, 16, 1, id="split-3-bf16"),
        pytest.param(torch.float8_e4m3fn, 192, 16, 4, id="split-192-fp8"),
        pytest.param(torch.bfloat16, 256, 16, 4, id="split-pairs-256-bf16"),
        pytest.param(torch.float8_e4m3fn, 600, 16, 4, id="unsplit-pairs-600-fp8"),
        pytest.param(torch.bfloat16, 1500, 24, 1, id="unsplit-1500-bf16"),
        pytest.param(torch.bfloat16, 40, 24, None, id="prefill-40-bf16"),
    ],
)
def test_gluon_qsa_sparse_attention_gates_like_sigmoid_mul(
    cache_dtype, rows, num_heads, max_seqlen_q
) -> None:
    q, k_cache, v_cache, selected = _inputs(rows, num_heads, 2, cache_dtype)
    gate = _packed_gate(rows, num_heads, 3)
    fp8 = cache_dtype == torch.float8_e4m3fn
    kwargs = dict(
        scale=256**-0.5,
        max_seqlen_q=max_seqlen_q,
        metadata_capacity_rows=None,
        k_scale=1.0 if fp8 else None,
        v_scale=1.0 if fp8 else None,
    )
    plain = launch_gluon_qsa_sparse_attention_gfx950(
        q, k_cache, v_cache, selected, **kwargs
    )
    expected = sigmoid_mul(plain.reshape(rows, -1).clone(), gate).view_as(plain)
    assert torch.count_nonzero(expected) > expected.numel() // 2
    for layout in (gate, gate.contiguous()):
        gated = launch_gluon_qsa_sparse_attention_gfx950(
            q, k_cache, v_cache, selected, output_gate=layout, **kwargs
        )
        assert torch.equal(gated.view(torch.int16), expected.view(torch.int16))
    # The op hands the gate to the kernel.
    through_op = qsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        selected,
        override=None,
        solution=None,
        sparse_metadata=None,
        output_gate=gate,
        **kwargs,
    )
    assert torch.equal(through_op.view(torch.int16), expected.view(torch.int16))


def test_gluon_qsa_sparse_attention_rejects_a_misshapen_gate() -> None:
    q, k_cache, v_cache, selected = _inputs(3, 16, 2, torch.bfloat16)
    kwargs = dict(
        scale=256**-0.5,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
    )
    gate = _packed_gate(3, 16, 4)
    for bad in (gate[:2], gate.float(), gate.transpose(1, 2)):
        with pytest.raises(ValueError, match="output gate"):
            launch_gluon_qsa_sparse_attention_gfx950(
                q, k_cache, v_cache, selected, output_gate=bad, **kwargs
            )


def test_gluon_qsa_sparse_attention_gate_does_not_recompile_per_layout() -> None:
    kwargs = dict(
        scale=256**-0.5,
        max_seqlen_q=1,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
    )

    def run(rows, contiguous):
        q, k_cache, v_cache, selected = _inputs(rows, 16, 2, torch.bfloat16)
        gate = _packed_gate(rows, 16, rows)
        launch_gluon_qsa_sparse_attention_gfx950(
            q,
            k_cache,
            v_cache,
            selected,
            output_gate=gate.contiguous() if contiguous else gate,
            **kwargs,
        )

    # Warm the split (every merge width) and the unsplit variants.
    for rows in (1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 600):
        run(rows, False)
    with assert_no_triton_compile(
        gluon_qsa_sparse_attention_gfx950, gluon_qsa_sparse_attention_merge_gfx950
    ):
        for rows in (1, 4, 7, 16, 23, 40, 63, 100, 200, 511, 513, 640):
            run(rows, rows % 2 == 0)
