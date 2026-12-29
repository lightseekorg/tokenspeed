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

"""The batch-invariant sparse MLA decode leaf (FlashInfer's batch-invariant
classes, one launch with the natural-log LSE written by the kernel).

It must agree with the Triton leaf on the output and the LSE a DCP merge
needs, give a row it owns no slot an LSE of -inf, leave the output bitwise
unchanged when the LSE is requested, give every row the same bits whatever
else the call holds, and refuse to meet a row count first under CUDA graph
capture.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import dsa_decode
from tokenspeed_kernel.ops.attention.dsa import flashinfer as leaf
from tokenspeed_kernel.ops.attention.dsa.flashinfer import (
    _flashinfer_batch_invariant_dsa_impl,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the batch-invariant DSA decode registers on SM107",
)

BI = "flashinfer_batch_invariant"
RANK, ROPE, NOPE, TOPK, SLOTS = 512, 64, 128, 2048, 8192
SCALE = (NOPE + ROPE) ** -0.5
COUNTS = [0, 3, 63, 64, 65, 127, 512, 1024, 2048, 2048]


class _Inputs(NamedTuple):
    q: torch.Tensor
    kv: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor

    def rows(self, start: int, stop: int) -> _Inputs:
        return self._replace(
            q=self.q[start:stop],
            slots=self.slots[start:stop],
            counts=self.counts[start:stop],
        )


def _inputs(heads, dtype, rows, seed) -> _Inputs:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = (
        torch.randn((rows, heads, RANK + ROPE), device="cuda", generator=generator)
        * 0.5
    ).to(dtype)
    kv = (
        torch.randn(SLOTS, RANK + ROPE, device="cuda", generator=generator) * 0.25
    ).to(dtype)
    counts = torch.tensor(
        (COUNTS * (rows // len(COUNTS) + 1))[:rows], device="cuda", dtype=torch.int32
    )
    slots = torch.full((rows, TOPK), -1, device="cuda", dtype=torch.int32)
    for row, count in enumerate(counts.tolist()):
        slots[row, :count] = torch.randperm(SLOTS, device="cuda", generator=generator)[
            :count
        ].to(torch.int32)
    return _Inputs(q, kv, slots, counts)


def _decode(solution, inputs: _Inputs, *, width, return_lse, out=None):
    q = inputs.q
    return dsa_decode(
        q=q.view(-1, width, q.shape[-2], q.shape[-1]),
        kv_cache=inputs.kv,
        sparse_kv_cache=None,
        topk_slots=inputs.slots,
        topk_lens=inputs.counts,
        max_seqlen_k=SLOTS,
        qk_nope_head_dim=NOPE,
        kv_lora_rank=RANK,
        qk_rope_head_dim=ROPE,
        kv_seq_lens=torch.full_like(inputs.counts, SLOTS),
        softmax_scale=SCALE,
        page_size=64,
        q_len_per_req=width,
        return_lse=return_lse,
        out=out,
        solution=solution,
        slot_order="selection",
    )


@pytest.mark.parametrize("heads", [96, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("width", [1, 8])
def test_matches_triton_and_masks_rows_without_slots(heads, dtype, width):
    inputs = _inputs(heads, dtype, rows=10 * width, seed=1210)
    out, lse = _decode(BI, inputs, width=width, return_lse=True)
    ref_out, ref_lse = _decode("triton", inputs, width=width, return_lse=True)
    out = out.reshape(-1, heads, RANK).float()
    ref_out = ref_out.reshape(-1, heads, RANK).float()
    lse, ref_lse = lse.reshape(-1, heads), ref_lse.reshape(-1, heads)
    empty = inputs.counts == 0
    if dtype == torch.bfloat16:
        torch.testing.assert_close(out[~empty], ref_out[~empty], rtol=2e-2, atol=2e-3)
    else:
        # Triton dequantizes to BF16; the FP8 core rounds the probabilities to E4M3.
        error = (out[~empty] - ref_out[~empty]).norm() / ref_out[~empty].norm()
        assert error < 3e-2, f"FP8 relative L2 error {error:.4f}"
    torch.testing.assert_close(lse, ref_lse, rtol=1e-3, atol=2e-3)
    assert torch.all(torch.isneginf(lse[empty]))
    # Requesting the LSE leaves the output unchanged (selected for KVP decodes only).
    plain = _flashinfer_batch_invariant_dsa_impl(
        q=inputs.q,
        kv_cache=inputs.kv,
        sparse_kv_cache=None,
        topk_slots=inputs.slots,
        topk_lens=inputs.counts,
        max_seqlen_k=SLOTS,
        qk_nope_head_dim=NOPE,
        kv_lora_rank=RANK,
        qk_rope_head_dim=ROPE,
        softmax_scale=SCALE,
        page_size=64,
        return_lse=False,
    )
    assert torch.equal(plain.reshape(-1, heads, RANK)[~empty], out[~empty].bfloat16())


@pytest.mark.parametrize("rows", [1, 8, 64, 512])
@pytest.mark.parametrize("garbage", ["nan", "inf", "random"])
def test_core_writes_neg_inf_lse_for_empty_rows_over_any_buffer(rows, garbage):
    """The leaf masks nothing after the core: FlashInfer's core must write LSE
    -inf for every row this rank holds no slots of, whatever the buffer held."""
    inputs = _inputs(96, torch.float8_e4m3fn, rows=rows, seed=1215 + rows)
    # Every third row has no slots on this rank, the others 300 live ones.
    counts = torch.full_like(inputs.counts, 300)
    counts[::3] = 0
    slots = torch.randint(
        0, SLOTS, inputs.slots.shape, device="cuda", dtype=torch.int32
    )
    plan, seen = leaf._batch_invariant_plan(inputs.q, 96, ROPE)
    out = torch.empty((rows, 96, RANK), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((rows, 96), device="cuda", dtype=torch.float32)

    def run():
        plan.run(
            inputs.q,
            inputs.kv,
            slots,
            counts,
            out=out,
            lse=lse,
            return_lse=True,
            softmax_scale=SCALE,
            validate=False,
        )

    if rows not in seen:
        leaf._run_first_row_count(run, inputs.q.device)
        seen.add(rows)
    if garbage == "random":
        lse.copy_(torch.randn(lse.shape, device="cuda") * 100)
    else:
        lse.fill_(float(garbage))
    run()
    empty = counts == 0
    assert torch.isneginf(lse[empty]).all() and torch.isfinite(out[empty]).all(), (
        "FlashInfer's batch-invariant sparse MLA no longer writes LSE -inf for "
        "rows without slots: restore mask_empty_lse_rows (#4629) after the core "
        "in _flashinfer_batch_invariant_dsa_impl"
    )
    assert torch.isfinite(lse[~empty]).all()


def test_rows_keep_their_bits_in_any_call():
    """Each row's output and LSE depend on its query, list and the cache only."""
    inputs = _inputs(96, torch.float8_e4m3fn, rows=48, seed=1211)
    out, lse = _decode(BI, inputs, width=8, return_lse=True)
    part, part_lse = _decode(BI, inputs.rows(16, 24), width=8, return_lse=True)
    assert torch.equal(part.reshape(8, 96, RANK), out.reshape(48, 96, RANK)[16:24])
    assert torch.equal(part_lse.reshape(8, 96), lse.reshape(48, 96)[16:24])


def test_writes_the_given_output():
    inputs = _inputs(96, torch.float8_e4m3fn, rows=16, seed=1212)
    out = torch.empty((16, 96, RANK), device="cuda", dtype=torch.bfloat16)
    result, _ = _decode(BI, inputs, width=8, return_lse=True, out=out)
    expected, _ = _decode(BI, inputs, width=8, return_lse=True)
    assert result.data_ptr() == out.data_ptr()
    assert torch.equal(out, expected.reshape(16, 96, RANK))
    # FlashInfer runs unvalidated: an output of another dtype is refused first.
    with pytest.raises(ValueError, match="bfloat16 on the query device"):
        _decode(BI, inputs, width=8, return_lse=True, out=out.float())


def test_a_row_count_first_met_under_capture_is_refused():
    inputs = _inputs(96, torch.float8_e4m3fn, rows=56, seed=1213)
    # 7 requests of 8 rows meet the leaf first inside the capture.
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="warm up"):
        with torch.cuda.graph(graph, stream=stream):
            _decode(BI, inputs, width=8, return_lse=True)


def test_replays_a_captured_row_count():
    inputs = _inputs(96, torch.float8_e4m3fn, rows=24, seed=1214)
    out = torch.empty((24, 96, RANK), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _, eager_lse = _decode(BI, inputs, width=8, return_lse=True, out=out)
        expected, expected_lse = out.clone(), eager_lse.clone()
        out.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _, lse = _decode(BI, inputs, width=8, return_lse=True, out=out)
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    assert torch.equal(lse, expected_lse)
