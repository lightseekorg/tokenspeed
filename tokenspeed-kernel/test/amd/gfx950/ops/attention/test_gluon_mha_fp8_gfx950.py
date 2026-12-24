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

"""FP8 softmax probabilities in the gfx950 MHA decode, extend and prefill kernels.

The first key has a base-2 logit of 12. The others either score 0, each
with 2^-12 of the first key's probability, 4096 of them, or score 6, each
with 2^-6, 64 of them (short ranges). Either way they hold as much softmax
mass as the first key, and e4m3 rounds 2^-12 to zero; the kernels must keep
it. The first key's value is 0 and the others' 1, so every output element is
the others' share of the mass: about 1/2, or 1/3 with a sink of the first
key's logit, which is wrong by a factor of 256 if a sink misses the FP8
probability scale. All inputs are exact in e4m3.
"""

from __future__ import annotations

import math

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.mha import torch_dense_attention
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (  # noqa: E402
    launch_gluon_mha_decode_balanced_gfx950,
    launch_gluon_mha_decode_gfx950,
    launch_gluon_mha_decode_schedule_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (  # noqa: E402
    launch_gluon_mha_extend_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.mha.prefill import (  # noqa: E402
    launch_gluon_mha_prefill_gfx950,
)

FP8 = torch.float8_e4m3fn
# The head dims prefill accepts; extend also takes 256.
HEAD_DIMS = [64, 128]
Q_HEADS = 16
KV_HEADS = 2
PAGE_SIZE = 64
FIRST_LOGIT = 12.0
OTHER_KEYS = 4096
SHORT_OTHER_KEYS = 64
SHORT_OTHER_LOGIT = 6.0
# Logit scale ln 2, so a dot product is the logit in base 2.
SOFTMAX_SCALE = math.log(2.0)


def _keys_and_values(
    num_keys: int, other_logit: float, head_dim: int
) -> tuple[torch.Tensor, ...]:
    """[num_keys, KV_HEADS, head_dim] K and V: key 0 scores 12, the rest other_logit."""
    k = torch.zeros(num_keys, KV_HEADS, head_dim, device="cuda")
    k[:, :, 0] = other_logit
    k[0, :, 0] = FIRST_LOGIT
    v = torch.ones(num_keys, KV_HEADS, head_dim, device="cuda")
    v[0] = 0.0
    return k.to(FP8), v.to(FP8)


def _queries(rows: int, head_dim: int) -> torch.Tensor:
    q = torch.zeros(rows, Q_HEADS, head_dim, device="cuda")
    q[:, :, 0] = 1.0
    return q.to(FP8)


def _sinks(has_sink: bool) -> torch.Tensor | None:
    """A per-head sink logit (natural log) equal to the first key's."""
    if not has_sink:
        return None
    return torch.full((Q_HEADS,), FIRST_LOGIT * math.log(2.0), device="cuda")


def _paged(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """One request's keys in pages, in reverse page order."""
    pages = -(-k.shape[0] // PAGE_SIZE)
    pad = pages * PAGE_SIZE - k.shape[0]

    def to_pages(x):
        x = torch.cat([x, x.new_zeros(pad, *x.shape[1:])]).view(
            pages, PAGE_SIZE, KV_HEADS, x.shape[-1]
        )
        return x.flip(0).contiguous()

    page_table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda")
    return to_pages(k), to_pages(v), page_table[None]


def _head_major(cache: torch.Tensor) -> torch.Tensor:
    return cache.transpose(1, 2).contiguous().transpose(1, 2)


def _check(out: torch.Tensor, expected: torch.Tensor, has_sink: bool) -> None:
    # The others hold about half of the mass (a third with the sink); zeroed
    # probabilities give 0, an unscaled sink about 1/2, an overscaled one 0.004.
    assert expected.min() > (0.3 if has_sink else 0.45)
    torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=0)


# (window_left, other keys, their logit, queries per request): full attention
# and a wide window split the KV stream; a window of one page does not.
DECODE_CASES = [
    pytest.param(-1, OTHER_KEYS, 0.0, 1, id="full-q1"),
    pytest.param(-1, OTHER_KEYS, 0.0, 8, id="full-q8"),
    pytest.param(OTHER_KEYS + 16, OTHER_KEYS, 0.0, 1, id="window-split-q1"),
    pytest.param(OTHER_KEYS + 16, OTHER_KEYS, 0.0, 8, id="window-split-q8"),
    pytest.param(
        SHORT_OTHER_KEYS, SHORT_OTHER_KEYS, SHORT_OTHER_LOGIT, 1, id="window-one-split"
    ),
]


# Every final store runs with the sink; full attention also without it.
@pytest.mark.parametrize(
    "window_left,others,other_logit,max_seqlen_q,has_sink",
    [
        pytest.param(*case.values, has_sink, id=f"{case.id}-{has_sink}")
        for case in DECODE_CASES
        for has_sink in (False, True)
        if has_sink or case.id == "full-q1"
    ],
)
def test_decode_keeps_small_fp8_probabilities(
    window_left, others, other_logit, max_seqlen_q, has_sink
):
    num_keys = 1 + others
    k, v = _keys_and_values(num_keys, other_logit, 64)
    k_cache, v_cache, page_table = _paged(k, v)
    q = _queries(max_seqlen_q, 64)
    sinks = _sinks(has_sink)
    out = launch_gluon_mha_decode_gfx950(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=torch.tensor([num_keys], dtype=torch.int32, device="cuda"),
        max_seqlen_k=num_keys,
        max_seqlen_q=max_seqlen_q,
        window_left=window_left,
        sinks=sinks,
        softmax_scale=SOFTMAX_SCALE,
    )
    expected, _ = torch_dense_attention(
        q,
        k,
        v,
        scale=SOFTMAX_SCALE,
        causal_offset=num_keys - max_seqlen_q,
        window_left=None if window_left < 0 else window_left,
        sinks=sinks,
    )
    _check(out, expected, has_sink)


# Every head dim under full attention (split) and a window (single pass);
# the sink alternates so each path runs with and without it.
@pytest.mark.parametrize(
    "window_left,has_sink,head_dim",
    [
        (-1, False, 64),
        (OTHER_KEYS + 64, True, 64),
        (-1, True, 128),
        (OTHER_KEYS + 64, False, 128),
        (-1, False, 256),
        (OTHER_KEYS + 64, True, 256),
    ],
)
def test_extend_keeps_small_fp8_probabilities(window_left, has_sink, head_dim):
    rows = 32
    num_keys = 1 + OTHER_KEYS + rows
    k, v = _keys_and_values(num_keys, 0.0, head_dim)
    k_cache, v_cache, page_table = _paged(k, v)
    q = _queries(rows, head_dim)
    sinks = _sinks(has_sink)
    out, lse = launch_gluon_mha_extend_gfx950(
        q=q,
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        cu_seqlens_kv=torch.tensor([0, num_keys], dtype=torch.int32, device="cuda"),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=torch.tensor([num_keys], dtype=torch.int32, device="cuda"),
        is_causal=True,
        window_left=window_left,
        sinks=sinks,
        return_lse=True,
        max_seqlen_q=rows,
        max_seqlen_k=num_keys,
        softmax_scale=SOFTMAX_SCALE,
    )
    expected, expected_lse = torch_dense_attention(
        q,
        k,
        v,
        scale=SOFTMAX_SCALE,
        causal_offset=num_keys - rows,
        window_left=None if window_left < 0 else window_left,
        sinks=sinks,
    )
    _check(out, expected, has_sink)
    if not has_sink:
        torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=0)


# (other keys, their logit, first checked row): over 64 keys the kernel tiles
# the keys; below, one tile holds them all.
PREFILL_CASES = [
    pytest.param(OTHER_KEYS + 64, 0.0, OTHER_KEYS, id="tiled"),
    pytest.param(
        SHORT_OTHER_KEYS - 2, SHORT_OTHER_LOGIT, SHORT_OTHER_KEYS - 2, id="one-tile"
    ),
]


# The sink alternates across the head dims of each case.
@pytest.mark.parametrize(
    "others,other_logit,first_checked_row,has_sink,head_dim",
    [
        pytest.param(
            *case.values, has_sink, head_dim, id=f"{case.id}-{has_sink}-{head_dim}"
        )
        for case, sink_by_head_dim in zip(
            PREFILL_CASES,
            (((True, 64), (False, 128)), ((False, 64), (True, 128))),
            strict=True,
        )
        for has_sink, head_dim in sink_by_head_dim
    ],
)
def test_prefill_keeps_small_fp8_probabilities(
    others, other_logit, first_checked_row, has_sink, head_dim
):
    num_keys = 1 + others
    k, v = _keys_and_values(num_keys, other_logit, head_dim)
    q = _queries(num_keys, head_dim)
    sinks = _sinks(has_sink)
    out, lse = launch_gluon_mha_prefill_gfx950(
        q=q,
        k=k,
        v=v,
        cu_seqlens=torch.tensor([0, num_keys], dtype=torch.int32, device="cuda"),
        cu_seqlens_cpu=[0, num_keys],
        max_seqlen=num_keys,
        sinks=sinks,
        return_lse=True,
        softmax_scale=SOFTMAX_SCALE,
    )
    expected, expected_lse = torch_dense_attention(
        q, k, v, scale=SOFTMAX_SCALE, causal_offset=0, window_left=None, sinks=sinks
    )
    # The last rows see (nearly) all of the other keys.
    tail = slice(first_checked_row, None)
    _check(out[tail], expected[tail], has_sink)
    if not has_sink:
        torch.testing.assert_close(lse, expected_lse, atol=1e-4, rtol=0)


def _rel_l2(out: torch.Tensor, expected: torch.Tensor) -> float:
    return float((out.float() - expected).norm() / expected.norm())


# Bound on the relative L2 error of an FP8 kernel against FP32 attention over
# the same FP8 inputs: the probabilities' 3-bit FP8 rounding costs 1.0-1.4%
# on these cases (measured on MI350X).
# Random keys use every head channel, so a wrong MFMA operand layout fails it;
# the dominant-key cases above load only channel 0.
RANDOM_INPUT_REL_L2 = 2e-2


def _random_fp8(*shape: int, scale: float, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(*shape, device="cuda", generator=generator) * scale
    return x.to(FP8)


# Every head dim and window runs a short extend over a prefix (64-row tile)
# and one 1024-row case (128-row tile), with or without a prefix in turn.
@pytest.mark.parametrize(
    "prefix,rows,window_left,head_dim",
    [
        pytest.param(
            prefix,
            rows,
            window_left,
            head_dim,
            id=f"{head_dim}-{window_left}-{prefix}-{rows}",
        )
        for head_dim, window_left, long_prefix in (
            (64, -1, 0),
            (64, 255, 2048),
            (128, -1, 2048),
            (128, 255, 0),
            (256, -1, 0),
            (256, 255, 2048),
        )
        for prefix, rows in ((2048, 32), (long_prefix, 1024))
    ],
)
@pytest.mark.parametrize("head_major", [False, True])
def test_extend_matches_reference_on_random_fp8(
    prefix, rows, window_left, head_dim, head_major
):
    num_keys = prefix + rows
    k = _random_fp8(num_keys, KV_HEADS, head_dim, scale=1.0, seed=1)
    v = _random_fp8(num_keys, KV_HEADS, head_dim, scale=1.0, seed=2)
    q = _random_fp8(rows, Q_HEADS, head_dim, scale=2.0, seed=3)
    k_cache, v_cache, page_table = _paged(k, v)
    if head_major:
        k_cache, v_cache = _head_major(k_cache), _head_major(v_cache)
    out = launch_gluon_mha_extend_gfx950(
        q=q,
        cu_seqlens_q=torch.tensor([0, rows], dtype=torch.int32, device="cuda"),
        cu_seqlens_kv=torch.tensor([0, num_keys], dtype=torch.int32, device="cuda"),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=torch.tensor([num_keys], dtype=torch.int32, device="cuda"),
        is_causal=True,
        window_left=window_left,
        max_seqlen_q=rows,
        max_seqlen_k=num_keys,
    )
    expected, _ = torch_dense_attention(
        q,
        k,
        v,
        scale=head_dim**-0.5,
        causal_offset=prefix,
        window_left=None if window_left < 0 else window_left,
        sinks=None,
    )
    assert _rel_l2(out, expected) < RANDOM_INPUT_REL_L2


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("window_left", [-1, 255])
def test_prefill_matches_reference_on_random_fp8(window_left, head_dim):
    num_keys = 2048
    k = _random_fp8(num_keys, KV_HEADS, head_dim, scale=1.0, seed=1)
    v = _random_fp8(num_keys, KV_HEADS, head_dim, scale=1.0, seed=2)
    q = _random_fp8(num_keys, Q_HEADS, head_dim, scale=2.0, seed=3)
    out = launch_gluon_mha_prefill_gfx950(
        q=q,
        k=k,
        v=v,
        cu_seqlens=torch.tensor([0, num_keys], dtype=torch.int32, device="cuda"),
        cu_seqlens_cpu=[0, num_keys],
        max_seqlen=num_keys,
        window_left=window_left,
    )
    expected, _ = torch_dense_attention(
        q,
        k,
        v,
        scale=head_dim**-0.5,
        causal_offset=0,
        window_left=None if window_left < 0 else window_left,
        sinks=None,
    )
    assert _rel_l2(out, expected) < RANDOM_INPUT_REL_L2


@pytest.mark.parametrize("max_seqlen_q", [1, 8], ids=["decode", "verify"])
@pytest.mark.parametrize("head_major", [False, True])
def test_balanced_decode_matches_reference_on_random_fp8(max_seqlen_q, head_major):
    """The balanced-schedule decode on an FP8 cache with sinks: 9 long
    requests among 7 padding ones (one page each), as a padded graph batch
    holds them."""
    lengths = [(48 + 13 * i) * PAGE_SIZE + 5 * i for i in range(9)]
    lengths += [max_seqlen_q] * 7
    pages = [-(-length // PAGE_SIZE) for length in lengths]
    k_cache = _random_fp8(sum(pages), PAGE_SIZE, KV_HEADS, 64, scale=1.0, seed=1)
    v_cache = _random_fp8(sum(pages), PAGE_SIZE, KV_HEADS, 64, scale=1.0, seed=2)
    if head_major:
        k_cache, v_cache = _head_major(k_cache), _head_major(v_cache)
    q = _random_fp8(len(lengths) * max_seqlen_q, Q_HEADS, 64, scale=2.0, seed=3)
    sinks = torch.randn(
        Q_HEADS,
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(4),
    )
    page_table = torch.zeros(len(lengths), max(pages), dtype=torch.int32, device="cuda")
    physical = torch.randperm(sum(pages), generator=torch.Generator().manual_seed(5))
    start = 0
    for row, count in enumerate(pages):
        page_table[row, :count] = physical[start : start + count].to(page_table)
        start += count
    cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    schedule = launch_gluon_mha_decode_schedule_gfx950(
        q, k_cache, cache_seqlens, max_seqlen_q=max_seqlen_q, window_left=-1, out=None
    )
    out = launch_gluon_mha_decode_balanced_gfx950(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_k=1 << 20,
        max_seqlen_q=max_seqlen_q,
        sinks=sinks,
        schedule=schedule,
    )
    for row, length in enumerate(lengths):
        rows = slice(row * max_seqlen_q, (row + 1) * max_seqlen_q)
        request_pages = page_table[row, : pages[row]].long()
        expected, _ = torch_dense_attention(
            q[rows],
            k_cache[request_pages].flatten(0, 1)[:length],
            v_cache[request_pages].flatten(0, 1)[:length],
            scale=64**-0.5,
            causal_offset=length - max_seqlen_q,
            window_left=None,
            sinks=sinks,
        )
        assert _rel_l2(out[rows], expected) < RANDOM_INPUT_REL_L2


def test_decode_and_extend_reject_block_scales():
    # Ignoring a block scale would silently mis-scale every product.
    scale = "k_scale"
    k, v = _keys_and_values(PAGE_SIZE, 0.0, 64)
    k_cache, v_cache, page_table = _paged(k, v)
    q = _queries(1, 64)
    lengths = torch.tensor([PAGE_SIZE], dtype=torch.int32, device="cuda")
    block_scales = {scale: torch.ones(1, dtype=torch.uint8, device="cuda")}
    with pytest.raises(ValueError, match=f"unit scale, got {scale}"):
        launch_gluon_mha_decode_gfx950(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=lengths,
            max_seqlen_k=PAGE_SIZE,
            **block_scales,
        )
    with pytest.raises(ValueError, match=f"unit scale, got {scale}"):
        launch_gluon_mha_extend_gfx950(
            q=q,
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            cu_seqlens_kv=torch.tensor(
                [0, PAGE_SIZE], dtype=torch.int32, device="cuda"
            ),
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            cache_seqlens=lengths,
            is_causal=True,
            max_seqlen_q=1,
            max_seqlen_k=PAGE_SIZE,
            **block_scales,
        )
