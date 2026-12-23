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

"""gfx950 Gluon GDN chunk prefill against the portable Triton op."""

from itertools import accumulate

import pytest
import torch
import torch.nn.functional as F
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention._signature import (  # noqa: E402
    attention_format_signature,
)
from tokenspeed_kernel.ops.attention.gdn import (  # noqa: E402
    GdnStateCheckpoints,
    _chunk_prefill_traits,
    gdn_chunk_prefill,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn import (  # noqa: E402
    prefill as _prefill,
)

DEVICE = "cuda"
# Qwen3.8-Flash-Next at TP1: 16 key heads, 48 value heads, 128-wide heads.
HQ, HV, D = 16, 48, 128


def _inputs(lengths: list[int], seed: int = 0, slow_decay: bool = False):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    total = sum(lengths)
    q = torch.randn(1, total, HQ, D, device=DEVICE, generator=gen).bfloat16()
    k = torch.randn(1, total, HQ, D, device=DEVICE, generator=gen).bfloat16()
    v = torch.randn(1, total, HV, D, device=DEVICE, generator=gen).bfloat16()
    # Log-space gates as fused_gdn_gating makes them; a slow decay keeps the
    # state handed between time groups visible in the output.
    a = torch.randn(1, total, HV, device=DEVICE, generator=gen)
    g = F.logsigmoid(a + (6.0 if slow_decay else 3.0))
    beta = torch.randn(1, total, HV, device=DEVICE, generator=gen).bfloat16()
    beta = beta.sigmoid()
    state = (
        0.1
        * torch.randn(len(lengths), HV, D, D, device=DEVICE, generator=gen).bfloat16()
    )
    cu_seqlens = torch.tensor(
        [0, *accumulate(lengths)], device=DEVICE, dtype=torch.int32
    )
    return q, k, v, g, beta, state, cu_seqlens


def _run(solution: str, inputs, **kwargs):
    q, k, v, g, beta, state, cu_seqlens = inputs
    return gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        scale=D**-0.5,
        initial_state=state,
        cu_seqlens=cu_seqlens,
        qk_l2norm=kwargs.pop("qk_l2norm", True),
        output_final_state=True,
        solution=solution,
        **kwargs,
        num_householder=1,
        decay_lower_bound=None,
    )


def test_registry_selects_gluon_prefill() -> None:
    probe = torch.empty(0, dtype=torch.bfloat16, device="meta")
    for checkpoints in (False, True):
        kernel = select_kernel(
            "attention",
            "gdn_chunk_prefill",
            attention_format_signature(q=probe, k=probe, v=probe),
            traits=_chunk_prefill_traits(
                D, D, HQ, HV, False, True, checkpoints, 1, None
            ),
        )
        assert kernel.name == "gluon_gdn_chunk_prefill_gfx950"


@pytest.mark.parametrize(
    "lengths",
    [
        [1, 15, 16, 17, 63, 64, 65, 129, 0, 300],
        [2048],
        [4096, 3000, 1100],
        [16] * 40 + [700],
    ],
    ids=["chunk_edges", "single", "varlen", "many_short"],
)
@pytest.mark.parametrize("qk_l2norm", [True, False])
def test_gluon_prefill_matches_triton(lengths: list[int], qk_l2norm: bool) -> None:
    inputs = _inputs(lengths)
    if not qk_l2norm:
        # Unnormalized keys need a bounded norm for a stable delta rule.
        q, k = (F.normalize(x.float(), dim=-1).bfloat16() for x in inputs[:2])
        inputs = (q, k, *inputs[2:])
    expected = _run("triton", inputs, qk_l2norm=qk_l2norm)
    actual = _run("gluon", inputs, qk_l2norm=qk_l2norm)
    assert actual.out.shape == expected.out.shape
    assert actual.out.dtype == expected.out.dtype
    assert actual.final_state.dtype == torch.float32
    assert actual.final_state.shape == (len(lengths), HV, D, D)
    # Both keep bf16 intermediates (inverse, w, u, per-chunk state for the
    # products); they differ by about one bf16 ulp of the output.
    torch.testing.assert_close(actual.out, expected.out, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(
        actual.final_state, expected.final_state.float(), atol=4e-3, rtol=1e-2
    )


@pytest.mark.parametrize("row", [31, 47, 63])
def test_gluon_prefill_future_gate_preserves_prefix(row: int) -> None:
    inputs = _inputs([64])
    g, beta = inputs[3:5]
    # Zero beta isolates the decay of the initial state.
    beta.zero_()
    g.zero_()
    # In FP32, adding this first-band total to -64 rounds back to -64.
    # Subtracting the current band would lose the decay for its earlier rows.
    g[:, 0] = -(2.0**-18)
    before = _run("gluon", inputs).out
    g[:, row] = -64.0
    after = _run("gluon", inputs).out
    torch.testing.assert_close(after[:, :row], before[:, :row], atol=0, rtol=0)
    assert not torch.equal(before[:, row], after[:, row])


def test_gluon_prefill_time_split_matches_triton(monkeypatch) -> None:
    lengths = [8192]
    planned = []
    scan_groups = _prefill._scan_groups

    def record(*args):
        planned.append(scan_groups(*args))
        return planned[-1]

    monkeypatch.setattr(_prefill, "_scan_groups", record)
    inputs = _inputs(lengths, seed=1, slow_decay=True)
    expected = _run("triton", inputs)
    actual = _run("gluon", inputs)
    assert planned and planned[-1] > 1, planned
    torch.testing.assert_close(actual.out, expected.out, atol=1e-3, rtol=1e-2)
    # The chain hands the state between groups through bf16 transfer matrices.
    torch.testing.assert_close(
        actual.final_state, expected.final_state.float(), atol=1e-2, rtol=2e-2
    )


@pytest.mark.parametrize("lengths", [[640, 64, 1000, 130], [8192]])
def test_gluon_prefill_state_checkpoints_match_triton(lengths: list[int]) -> None:
    every = 128
    counts = [n // every for n in lengths]
    cu_starts = torch.tensor([0, *accumulate(counts)], device=DEVICE, dtype=torch.int32)
    inputs = _inputs(lengths, seed=2)
    results = []
    for solution in ("triton", "gluon"):
        states = torch.full(
            (sum(counts), HV, D, D), float("nan"), device=DEVICE, dtype=torch.float32
        )
        checkpoints = GdnStateCheckpoints(every, states, cu_starts)
        result = _run(solution, inputs, state_checkpoints=checkpoints)
        results.append((result, states))
    (expected, expected_states), (actual, actual_states) = results
    torch.testing.assert_close(actual.out, expected.out, atol=1e-3, rtol=1e-2)
    tol = (
        dict(atol=1e-2, rtol=2e-2)
        if max(lengths) > 4096
        else dict(atol=4e-3, rtol=1e-2)
    )
    torch.testing.assert_close(actual_states, expected_states, **tol)


def test_gluon_prefill_no_recompile_across_batches() -> None:
    kernels = (
        _prefill.gluon_gdn_chunk_prefill_prepare_gfx950,
        _prefill.gluon_gdn_chunk_prefill_gfx950,
    )
    for lengths in ([100, 37], [64, 64, 64]):
        _run("gluon", _inputs(lengths))
    with assert_no_triton_compile(*kernels):
        for lengths in ([1, 200, 33], [77], [5, 6, 7, 8, 9], [129, 300]):
            _run("gluon", _inputs(lengths))
