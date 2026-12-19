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

from tokenspeed_kernel.ops.attention.gdn import (  # noqa: E402
    GdnStateCheckpoints,
    _attention_format_signature,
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
    )


def test_registry_selects_gluon_prefill() -> None:
    probe = torch.empty(0, dtype=torch.bfloat16, device="meta")
    for checkpoints in (False, True):
        kernel = select_kernel(
            "attention",
            "gdn_chunk_prefill",
            _attention_format_signature(q=probe, k=probe, v=probe),
            traits=_chunk_prefill_traits(D, D, HQ, HV, False, True, checkpoints),
        )
        assert kernel.name == "gluon_gdn_chunk_prefill_gfx950"


@pytest.mark.parametrize(
    "lengths",
    [
        [1, 15, 16, 17, 63, 64, 65, 129, 0, 300],
        [2048],
        [4096, 3000, 1100],
        [16] * 40 + [700],
        # More sequences than one 64-sequence block of the bounds scan: chunks
        # located, and a split sequence ranked, past the first block.
        [16] * 70 + [700] + [40] * 60,
        [8] * 100 + [8000, 5],
    ],
    ids=[
        "chunk_edges",
        "single",
        "varlen",
        "many_short",
        "many_sequences",
        "split_after_many",
    ],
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


def test_gluon_prefill_time_split_matches_triton(monkeypatch) -> None:
    lengths = [8192]
    planned = []
    split_bounds = _prefill._split_bounds

    def record(*args):
        planned.append(split_bounds(*args))
        return planned[-1]

    monkeypatch.setattr(_prefill, "_split_bounds", record)
    inputs = _inputs(lengths, seed=1, slow_decay=True)
    expected = _run("triton", inputs)
    actual = _run("gluon", inputs)
    assert planned and planned[-1][0] > 1, planned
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


def _capacity_inputs(lengths: list[int], extent: int, slots: int, seed: int = 0):
    """``_inputs(lengths)`` at token extent ``extent`` with ``slots`` sequences.

    The rows past the live tokens hold NaN, which reaches the result only if
    a kernel reads them; the extra sequences are empty at the live end and
    carry their own initial states.
    """
    q, k, v, g, beta, state, cu_seqlens = _inputs(lengths, seed)
    live = sum(lengths)

    def pad(x):
        padded = torch.full(
            (1, extent, *x.shape[2:]), float("nan"), device=DEVICE, dtype=x.dtype
        )
        padded[:, :live] = x
        return padded

    extra = slots - len(lengths)
    spare = 0.1 * torch.randn(extra, *state.shape[1:], device=DEVICE).bfloat16()
    bounds = torch.cat((cu_seqlens, cu_seqlens[-1:].repeat(extra)))
    return (
        *(pad(x) for x in (q, k, v, g, beta)),
        torch.cat((state, spare)),
        bounds,
    )


def _launch(inputs):
    q, k, v, g, beta, state, cu_seqlens = inputs
    return _prefill.launch_gluon_gdn_chunk_prefill_gfx950(
        q, k, v, g, beta, scale=D**-0.5, initial_state=state, cu_seqlens=cu_seqlens
    )


# (live lengths, token extent, sequence slots): ragged and empty sequences,
# bucket-padded extents and unused request slots, split and unsplit walks.
_CAPACITY_SHAPES = [
    ([300, 0, 837, 64, 1], 1300, 5),
    ([300, 837, 64, 1], 2048, 8),
    ([1, 1, 1], 16, 4),
    ([2000], 2048, 4),
    ([8000], 8192, 4),
    ([3000, 100, 3000], 8192, 6),
    ([1700, 0, 40], 4096, 3),
]


@pytest.mark.parametrize("lengths, extent, slots", _CAPACITY_SHAPES)
def test_gluon_prefill_capacity_shape_matches_unpadded(
    lengths: list[int], extent: int, slots: int
) -> None:
    """A launch planned from a larger token extent and more sequences gives
    every live sequence the bits of the exact-shape launch.

    The time-group split is decided per sequence from the device lengths, and
    the extent-dependent row blocks are bit-neutral; empty slots keep their
    initial state, and no program reads a row past the live tokens.
    """
    live = sum(lengths)
    exact_out, exact_state = _launch(_inputs(lengths))
    inputs = _capacity_inputs(lengths, extent, slots)
    out, state = _launch(inputs)
    assert torch.equal(out[:, :live], exact_out)
    assert torch.equal(state[: len(lengths)], exact_state)
    empty = [i for i, n in enumerate(lengths) if n == 0] + list(
        range(len(lengths), slots)
    )
    assert torch.equal(state[empty], inputs[5][empty].float())


def test_gluon_prefill_accepts_the_host_chunk_plan() -> None:
    """A caller that still passes the host chunk plan gets the same bits: the
    launcher finds the chunks in ``cu_seqlens`` on device."""
    from tokenspeed_kernel.ops.attention.gdn._triton.index import (
        prepare_chunk_indices,
    )

    inputs = _inputs([300, 837, 64, 1])
    q, k, v, g, beta, state, cu_seqlens = inputs
    out, final_state = _prefill.launch_gluon_gdn_chunk_prefill_gfx950(
        q,
        k,
        v,
        g,
        beta,
        scale=D**-0.5,
        initial_state=state,
        cu_seqlens=cu_seqlens,
        chunk_indices=prepare_chunk_indices(
            cu_seqlens, _prefill.GDN_CHUNK_PREFILL_CHUNK_SIZE
        ),
    )
    expected_out, expected_state = _launch(inputs)
    assert torch.equal(out, expected_out)
    assert torch.equal(final_state, expected_state)


def test_gluon_prefill_graph_replays_new_bounds() -> None:
    """One CUDA graph captured at (4096 tokens, 4 sequences) replays any
    bounds of that shape like an eager launch of the same shape, bit for bit,
    including bounds that split a long sequence and bounds that empty a slot."""
    extent, slots = 4096, 4
    static = _capacity_inputs([1024] * slots, extent, slots)
    _launch(static)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out, captured_state = _launch(static)
    for seed, lengths in enumerate(
        [[100, 7, 0, 3000], [4096, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [64] * 4]
    ):
        fresh = _capacity_inputs(lengths, extent, slots, seed=seed + 1)
        for target, value in zip(static, fresh, strict=True):
            target.copy_(value)
        graph.replay()
        eager_out, eager_state = _launch(fresh)
        live = sum(lengths)
        assert torch.equal(captured_out[:, :live], eager_out[:, :live])
        assert torch.equal(captured_state, eager_state)


def test_gluon_prefill_no_recompile_across_shapes() -> None:
    """The startup warmup prepares every variant serving reaches: token
    extents, sequence counts, padded capacity shapes, split walks."""
    from tokenspeed_kernel.ops.tuning import kernel_warmup

    kernels = (
        _prefill.gluon_gdn_chunk_prefill_plan_gfx950,
        _prefill.gluon_gdn_chunk_prefill_prepare_gfx950,
        _prefill.gluon_gdn_chunk_prefill_gfx950,
        _prefill.gluon_gdn_chunk_prefill_summary_gfx950,
        _prefill.gluon_gdn_chunk_prefill_chain_gfx950,
    )
    with kernel_warmup(enabled=True):
        _run("gluon", _inputs([100, 37]))
    with assert_no_triton_compile(*kernels):
        for lengths in ([1, 200, 33], [77], [5, 6, 7, 8, 9], [129, 300], [64] * 3):
            _run("gluon", _inputs(lengths))
        for lengths, extent, slots in _CAPACITY_SHAPES:
            _run("gluon", _capacity_inputs(lengths, extent, slots))


def test_gluon_prefill_far_token_offsets() -> None:
    """Rows past 2^31 elements: a sequence (long enough to split) at the far
    end of a large packed batch matches the same sequence packed alone.

    Only the far rows are written or read; the leading tokens lie before the
    first bound and stay untouched (``torch.empty``).
    """
    heads, length = 1, 1600
    start = 2**31 // D + 1
    extent = start + length
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    compact = (
        torch.randn(1, length, heads, D, device=DEVICE, generator=gen).bfloat16(),
        torch.randn(1, length, heads, D, device=DEVICE, generator=gen).bfloat16(),
        torch.randn(1, length, heads, D, device=DEVICE, generator=gen).bfloat16(),
        F.logsigmoid(torch.randn(1, length, heads, device=DEVICE, generator=gen) + 6),
        torch.rand(1, length, heads, device=DEVICE, generator=gen).bfloat16(),
    )
    state = 0.1 * torch.randn(1, heads, D, D, device=DEVICE, generator=gen)
    far = []
    for x in compact:
        big = torch.empty(1, extent, *x.shape[2:], device=DEVICE, dtype=x.dtype)
        big[:, start:] = x
        far.append(big)
    expected_out, expected_state = _launch(
        (*compact, state, torch.tensor([0, length], device=DEVICE, dtype=torch.int32))
    )
    out, final = _launch(
        (*far, state, torch.tensor([start, extent], device=DEVICE, dtype=torch.int32))
    )
    assert torch.equal(out[:, start:], expected_out)
    assert torch.equal(final, expected_state)
