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

"""The direct-slot kernel's FP8 prefill tactic against its BF16 path."""

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="the CuTe DSL QSA kernel requires SM100 to SM107",
)

FP8 = torch.float8_e4m3fn
PAGE = 64


def _call(requests, *, pool_pages, seed):
    """BF16 queries, an FP8 cache and real-format selected slots for ragged
    prefill rows: rows near request starts, open tails of zero to three
    tokens, and every flavour of padding."""
    from tokenspeed_kernel.ops.attention.qsa.triton import (
        qwen4_exp_qsa_selected_slots,
    )

    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.rand(
        (2, pool_pages * PAGE, 2, 256), generator=generator, device="cuda"
    )
    keys, cache_values = (values * 8 - 4).to(FP8).unbind(0)
    # Padding reads slot 1 on the FP8 path: page 0 stays finite.
    keys[:PAGE].zero_()
    cache_values[:PAGE].zero_()
    widths = [-(-(prefix + new) // PAGE) for prefix, new in requests]
    free = torch.randperm(pool_pages - 1, generator=generator, device="cuda") + 1
    table = torch.zeros((len(requests), max(widths)), dtype=torch.int32, device="cuda")
    start = 0
    for row, width in enumerate(widths):
        table[row, :width] = free[start : start + width].to(torch.int32)
        start += width
    positions = torch.cat([torch.arange(p, p + n, device="cuda") for p, n in requests])
    owners = torch.repeat_interleave(
        torch.arange(len(requests), dtype=torch.int32, device="cuda"),
        torch.tensor([n for _, n in requests], device="cuda"),
    )
    complete = ((positions + 1) // 4).to(torch.int32)
    scores = torch.rand(
        (positions.numel(), int(complete.max()) + 1), generator=generator, device="cuda"
    )
    blocks = torch.arange(scores.shape[1], device="cuda")
    scores = torch.where(blocks[None, :] < complete[:, None], scores, -1.0)
    top = min(512, scores.shape[1])
    chosen = scores.topk(top, dim=1)
    selected_blocks = torch.full(
        (positions.numel(), 512), -1, dtype=torch.int32, device="cuda"
    )
    selected_blocks[:, :top] = torch.where(chosen.values >= 0, chosen.indices, -1).to(
        torch.int32
    )
    slots = qwen4_exp_qsa_selected_slots(
        selected_blocks,
        complete,
        positions,
        owners,
        table,
        PAGE,
        4,
        2048,
        enable_pdl=False,
    )
    slots[1, 5] = 0
    slots[-1, 7] = -12345
    query = torch.randn(
        (positions.numel(), 24, 256), generator=generator, device="cuda"
    ).to(torch.bfloat16)
    return query, keys, cache_values, slots


def _attend(query, keys, values, slots, *, prefill, enable_pdl, out=None):
    from tokenspeed_kernel.thirdparty.cute_dsl import qsa_sparse

    return qsa_sparse.kernel(
        query,
        keys,
        values,
        slots,
        scale=0.0625,
        max_seqlen_q=1,
        k_scale=None,
        v_scale=None,
        enable_pdl=enable_pdl,
        out=out,
        prefill=prefill,
    )


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_prefill_tactic_matches_the_bf16_path_bitwise_and_replays(enable_pdl):
    from tokenspeed_kernel.numerics.torch.attention.qsa import (
        torch_qsa_selected_attention,
    )
    from tokenspeed_kernel.workspace import capture_session
    from utils import assert_no_cute_compile

    requests = [(0, 1500), (3000, 1300), (17, 600), (1203, 701)]
    query, keys, values, slots = _call(requests, pool_pages=400, seed=5)
    bf16_keys, bf16_values = keys.to(torch.bfloat16), values.to(torch.bfloat16)
    output = _attend(query, keys, values, slots, prefill=True, enable_pdl=enable_pdl)
    expected = _attend(
        query, bf16_keys, bf16_values, slots, prefill=False, enable_pdl=enable_pdl
    )
    assert torch.equal(output, expected)
    # Rows at request starts, where the open tail carries most of the weight,
    # against an FP32 reference; the first rows have only their tail.
    rows = torch.tensor([0, 1, 2, 3, 6, 11, 1500 + 1300, 2801, 2808, 2833, 4000])
    reference = torch_qsa_selected_attention(
        query[rows], keys, values, slots[rows], 0.0625, 1.0, 1.0
    )
    torch.testing.assert_close(output[rows], reference, atol=2e-2, rtol=2e-2)
    # The prefill tactic only reorders the tail's FP32 merge: without the tail
    # columns both FP8 tactics agree too.
    no_tail = slots.clone()
    no_tail[:, 2048:] = -1
    assert torch.equal(
        _attend(query, keys, values, no_tail, prefill=True, enable_pdl=enable_pdl),
        _attend(query, keys, values, no_tail, prefill=False, enable_pdl=enable_pdl),
    )

    # Replay refreshes queries, slots and cache values without compiling.
    other_query, _, other_values, other_slots = _call(requests, pool_pages=400, seed=6)
    captured = torch.empty_like(query)
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile():
        with capture_session(graph), torch.cuda.graph(graph):
            _attend(
                query,
                keys,
                values,
                slots,
                prefill=True,
                enable_pdl=enable_pdl,
                out=captured,
            )
        query.copy_(other_query)
        slots.copy_(other_slots)
        values.copy_(other_values)
        graph.replay()
    torch.cuda.synchronize()
    expected = _attend(
        query,
        bf16_keys,
        values.to(torch.bfloat16),
        slots,
        prefill=False,
        enable_pdl=enable_pdl,
    )
    assert torch.equal(captured, expected)


def test_prefill_tactic_is_its_own_configuration(monkeypatch):
    from tokenspeed_kernel.thirdparty.cute_dsl import qsa_sparse

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count

    def configuration(rows, prefill, *, bf16_kv=False, kv_heads=2):
        return qsa_sparse._configuration(
            rows, 12 * kv_heads, kv_heads, 1, bf16_kv, sm_count, 0, prefill
        )

    # Only FP8 prefill rows on the two-KV-head geometry take the tactic; it is
    # part of the configuration, which keys compilation.
    assert configuration(4096, True)[-1]
    assert configuration(4096, True)[:-1] == configuration(4096, False)[:-1]
    assert not configuration(4096, False)[-1]
    assert not configuration(4096, True, bf16_kv=True)[-1]
    assert not configuration(4096, True, kv_heads=1)[-1]

    built = []

    class Recorder:
        def __init__(self, *args, **kwargs):
            built.append(kwargs)

    monkeypatch.setattr(qsa_sparse, "MixedInputFusedMultiHeadAttentionDecode", Recorder)
    monkeypatch.setattr(qsa_sparse.cute, "compile", lambda *args, **kwargs: print)
    monkeypatch.setattr(qsa_sparse, "_COMPILED_KERNELS", {})
    query = torch.zeros((4096, 24, 256), dtype=torch.bfloat16, device="cuda")
    keys = torch.zeros((64, 2, 256), device="cuda").to(FP8)
    slots = torch.full((4096, 2051), -1, dtype=torch.int32, device="cuda")
    for prefill in (True, False):
        _attend(query, keys, keys, slots, prefill=prefill, enable_pdl=False)
    tactics = [
        (
            kwargs["fp8_gather_depth"],
            kwargs["fp8_tail_worker"],
            kwargs["prefetch_fp8_tail"],
        )
        for kwargs in built
    ]
    # Prefill keeps three copies in flight and moves the tail to the MMA warp;
    # decode keeps four copies and the prefetched tail.
    assert tactics == [(3, True, False), (4, False, True)]
