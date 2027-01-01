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

"""The Kimi-K3 decode chain's attention input projection (``DecodeProjection``).

The projection runs the warp split-K while twice the rows fit its output tile (up to
8 rows for KDA's 16-row tiles, 16 for MLA's and DSA's 32-row tiles), or up to 16 rows
where the cluster split-K cannot split K, and the cluster split-K at the other rows,
which also takes a weight, activations or outputs the warp split-K cannot.
Both multiply BF16, accumulate in FP32, and round once to BF16; only the order in
which the K partials are summed differs. One TP8 rank's KDA, MLA and Kimi-K3.1 DSA
shards run on one GPU.
"""

from __future__ import annotations

import gc

import pytest
import torch
from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode_support import (
    DSA_ROWS,
    HIDDEN,
    KDA_ROWS,
    MLA_ROWS,
)
from utils import assert_no_cute_compile


def _is_blackwell() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability(0)[0] == 10
    )


pytestmark = pytest.mark.skipif(not _is_blackwell(), reason="requires NVIDIA sm100+")

WARP_ROWS = tuple(range(1, 17))
# 17 rows take the cluster split-K's 32-row tactic; 32 and 64 are chain batches.
BATCHES = (*WARP_ROWS, 17, 32, 64)


def _randn(*shape, std, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, device="cuda", generator=g) * std).bfloat16()


def _integers(*shape, seed):
    """BF16 integers in [-8, 8]."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randint(-8, 9, shape, device="cuda", generator=g)
    return values.bfloat16()


def _projection(weight, batches):
    """The projection the chain binds for ``weight`` at ``batches`` rows."""
    from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import _projection_tactics
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        DecodeProjection,
    )

    tactics = _projection_tactics(weight, batches)
    return DecodeProjection(weight, batches, tactics)


def _run(projection, x):
    return projection.run(x, x.new_empty(x.shape[0], projection.weight.shape[0]))


def _warp_last(projection):
    """The most rows the shard's warp split-K serves: half the output tile of its
    one-row tactic, or all 16 where the cluster split-K does not split K."""
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        split_tactic,
    )

    n, k = projection.weight.shape
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if split_tactic(16, n, k, sms)[2] == 1:
        return len(WARP_ROWS)
    return min(len(WARP_ROWS), projection.warp.tactics[1].output_tile // 2)


def _warp(projection, rows):
    return rows <= _warp_last(projection)


def _strided(t, pad):
    """``t``'s values in a view whose rows lie ``pad`` elements past their width."""
    rows, cols = t.shape
    view = t.new_empty(rows, cols + pad)[:, :cols]
    view.copy_(t)
    return view


def _misaligned(t):
    """``t``'s values, packed, 16 bytes past a 32-byte boundary."""
    view = t.new_empty(t.numel() + 8)[8:].view(t.shape)
    view.copy_(t)
    return view


def _assert_fp32_sum_rounded_once(out, x, weight):
    """Per element ``|out - ref| <= 2**-8 |ref| + (1 + 2**-8) K 2**-24 S``.

    ``ref`` is the exact product (float64 holds BF16 products and these sums
    exactly) and ``S = sum_k |x_k w_k|``. Each of the four compute warps sums its
    K/4 products in FP32 through K/64 mma.sync steps of 16 products into the
    accumulator, then the four partials are added. Even if a step truncated each
    of its 17 addends to the largest one's exponent and its result as well, it
    would err by at most 18 FP32 ulps of a value below S, 18 * 2**-23 S, so the
    FP32 sum errs by at most ``(K/64 * 18 + 3) * 2**-23 S < K 2**-24 S``. Rounding
    that sum once to BF16 adds at most 2**-8 of it.
    """
    ref = x.double() @ weight.double().T
    terms = x.double().abs() @ weight.double().abs().T
    k = x.shape[1]
    bound = 2**-8 * ref.abs() + (1 + 2**-8) * k * 2**-24 * terms
    error = (out.double() - ref).abs()
    worst = (error / bound).max().item()
    assert (error <= bound).all(), f"error reaches {worst:.3f} of the bound"


@pytest.fixture(
    scope="module", params=(KDA_ROWS, MLA_ROWS, DSA_ROWS), ids=("kda", "mla", "dsa")
)
def projection(request):
    """One rank's input projection, bound at all warp and three cluster row counts."""
    weight = _randn(request.param, HIDDEN, std=0.02, seed=request.param)
    return _projection(weight, BATCHES)


@pytest.mark.parametrize("rows", WARP_ROWS)
def test_warp_split_k_sums_in_fp32_and_rounds_once(projection, rows):
    if not _warp(projection, rows):
        pytest.skip("the cluster split-K serves these rows")
    x = _randn(rows, HIDDEN, std=1.0, seed=100 + rows)
    out = x.new_empty(rows, projection.weight.shape[0])
    assert projection.engine(x, out) == "warp"
    _assert_fp32_sum_rounded_once(projection.run(x, out), x, projection.weight)


@pytest.fixture(scope="module")
def integer_projection(projection):
    """The same shard's projection over a weight of integers in [-8, 8]."""
    n = projection.weight.shape[0]
    return _projection(_integers(n, HIDDEN, seed=n), BATCHES)


@pytest.mark.parametrize("rows", WARP_ROWS)
def test_warp_split_k_is_exact_on_small_integers(integer_projection, rows):
    """Small-integer operands make the warp split-K output exact in any summation order.

    Integers in [-8, 8] keep every FP32 partial sum an integer below
    K * 64 < 2**24, exact in any order, so each output must be the exact product
    rounded once to BF16: a K slice read twice or not at all, a dropped warp
    partial or a second rounding changes it.
    """
    if not _warp(integer_projection, rows):
        pytest.skip("the cluster split-K serves these rows")
    weight = integer_projection.weight
    x = _integers(rows, HIDDEN, seed=200 + rows)
    out = x.new_empty(rows, weight.shape[0])
    assert integer_projection.engine(x, out) == "warp"
    expected = (x.double() @ weight.double().T).float().bfloat16()
    assert torch.equal(integer_projection.run(x, out), expected)


@pytest.mark.parametrize("rows", (9, 16, 17, 32, 64))
def test_cluster_split_k_is_exact_on_small_integers(integer_projection, rows):
    """The cluster split-K is exact on small integers.

    A K split read twice or not at all, a dropped peer partial or a second
    rounding changes the result.
    """
    if _warp(integer_projection, rows):
        pytest.skip("the warp split-K serves these rows")
    weight = integer_projection.weight
    x = _integers(rows, HIDDEN, seed=200 + rows)
    out = x.new_empty(rows, weight.shape[0])
    assert integer_projection.engine(x, out) == "split_k"
    expected = (x.double() @ weight.double().T).float().bfloat16()
    assert torch.equal(integer_projection.run(x, out), expected)


def test_a_rows_output_does_not_depend_on_the_other_rows(projection):
    x = _randn(16, HIDDEN, std=1.0, seed=300)
    alone = [_run(projection, x[r : r + 1]) for r in range(16)]
    for rows in WARP_ROWS[: _warp_last(projection)]:
        out = _run(projection, x[:rows])
        for r in range(rows):
            assert torch.equal(out[r], alone[r][0]), f"row {r} of {rows}"


def test_rows_past_the_warp_split_k_run_the_cluster_split_k(projection):
    """The two engines sum in different orders, so their outputs tell them apart."""
    differing = 0
    for rows in BATCHES:
        x = _randn(rows, HIDDEN, std=1.0, seed=400 + rows)
        out = _run(projection, x)
        warp = _warp(projection, rows)
        assert projection.engine(x, out) == ("warp" if warp else "split_k")
        engine = projection.warp if warp else projection.split
        assert torch.equal(out, engine.run(x, torch.empty_like(out))), rows
        if warp:
            split = projection.split.run(x, torch.empty_like(out))
            differing += (out != split).sum().item()
    assert differing > 0


def test_operands_the_warp_split_k_cannot_take_run_the_cluster_split_k(projection):
    n = projection.weight.shape[0]
    rows = _warp_last(projection)
    x = _randn(rows, HIDDEN, std=1.0, seed=500)
    out = x.new_empty(rows, n)
    split = projection.split.run(x, torch.empty_like(out))
    assert not torch.equal(split, projection.warp.run(x, torch.empty_like(out)))
    cases = {
        "strided x": (_strided(x, 64), out),
        "misaligned x": (_misaligned(x), out),
        "strided out": (x, _strided(out, 32)),
        "misaligned out": (x, _misaligned(out)),
    }
    for case, (a, b) in cases.items():
        assert projection.engine(a, b) == "split_k", case
        b.fill_(float("nan"))
        assert projection.run(a, b) is b
        assert torch.equal(b, split), case


def test_a_weight_the_warp_split_k_cannot_take_runs_the_cluster_split_k(projection):
    weight = projection.weight
    for case, w in (
        ("strided", _strided(weight, 64)),
        ("misaligned", _misaligned(weight)),
    ):
        fallback = _projection(w, BATCHES)
        for rows in (1, 9, 16, 17):
            x = _randn(rows, HIDDEN, std=1.0, seed=600 + rows)
            out = _run(fallback, x)
            assert fallback.engine(x, out) == "split_k", (case, rows)
            expected = projection.split.run(x, torch.empty_like(out))
            assert torch.equal(out, expected), (case, rows)


def test_the_warp_split_k_serves_rows_up_to_half_its_output_tile(projection):
    """Past that its activation re-reads, one per output tile, exceed half its weight
    bytes and the cluster split-K is faster where it splits K."""
    last = _warp_last(projection)
    kinds = [projection.kinds[rows] for rows in WARP_ROWS]
    assert kinds == ["warp"] * last + ["split_k"] * (len(WARP_ROWS) - last)


def test_kda_rows_past_the_warp_cutoff_take_a_k_split_cluster_split_k():
    """Bound with a 212-SM GPU's cluster tactics, as the chain binds them there,
    KDA's rows 9 to 16 run the split-2 cluster split-K and stay exact; on a GPU
    with fewer SMs the same grid runs in more than one wave."""
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        DecodeProjection,
        split_tactic,
    )

    weight = _integers(KDA_ROWS, HIDDEN, seed=KDA_ROWS)
    policies = {b: split_tactic(b, KDA_ROWS, HIDDEN, 212) for b in BATCHES}
    assert {policies[rows][2] for rows in WARP_ROWS} == {2}
    projection = DecodeProjection(weight, BATCHES, policies)
    kinds = [projection.kinds[rows] for rows in WARP_ROWS]
    assert kinds == ["warp"] * 8 + ["split_k"] * 8
    for rows in (9, 16):
        x = _integers(rows, HIDDEN, seed=700 + rows)
        out = x.new_empty(rows, KDA_ROWS)
        assert projection.engine(x, out) == "split_k"
        expected = (x.double() @ weight.double().T).float().bfloat16()
        assert torch.equal(projection.run(x, out), expected), rows


@pytest.mark.parametrize(
    ("sms", "split", "last"), ((212, 2, 8), (152, 1, 16), (148, 1, 16))
)
def test_kda_keeps_the_warp_split_k_where_the_cluster_split_k_cannot_split_k(
    sms, split, last
):
    """KDA's 99 weight tiles split K in two only on a GPU with at least 198 SMs."""
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        split_tactic,
        warp_rows,
        warp_tactic,
    )

    assert split_tactic(16, KDA_ROWS, HIDDEN, sms)[2] == split
    served = [
        rows
        for rows in WARP_ROWS
        if warp_rows(
            rows,
            warp_tactic(rows, KDA_ROWS, HIDDEN, sms),
            split_tactic(rows, KDA_ROWS, HIDDEN, sms)[2],
        )
    ]
    assert served == list(WARP_ROWS[:last])


def test_every_weight_the_warp_split_k_takes_gets_a_valid_tactic():
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        warp_eligible,
        warp_tactic,
    )

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert not warp_eligible(64, 128) and not warp_eligible(64, 256)
    for k in range(384, 64 * 128 + 1, 128):
        for n in (16, 32, 6288, 16384):
            assert warp_eligible(n, k)
            for rows in (1, 9, 16):
                warp_tactic(rows, n, k, sms)  # raises on an invalid tactic


def test_split_tactic_fills_the_sms_with_one_token_tile():
    """Split tactics fill the SMs with one token tile.

    They take 64-row weight tiles, one token tile, the deepest K split in
    {4, 2, 1} whose grid fits the SMs, and the deepest ring beside the split's
    mailbox.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        split_tactic,
    )

    # 99 KDA and 60 DSA weight tiles: two splits fit 212 SMs, four do not.
    assert split_tactic(32, KDA_ROWS, HIDDEN, 212) == (64, 32, 2, 9)
    assert split_tactic(64, KDA_ROWS, HIDDEN, 212) == (64, 64, 2, 6)
    assert split_tactic(17, DSA_ROWS, HIDDEN, 212) == (64, 32, 2, 9)
    assert split_tactic(5, MLA_ROWS, HIDDEN, 212) == (64, 8, 2, 12)
    # 198 KDA CTAs exceed 148 SMs; 24 tiles take four splits; 256 tiles take one.
    assert split_tactic(64, KDA_ROWS, HIDDEN, 148) == (64, 64, 1, 7)
    assert split_tactic(64, 1536, HIDDEN, 212) == (64, 64, 4, 5)
    assert split_tactic(64, 16384, HIDDEN, 212) == (64, 64, 1, 7)
    # Splits divide the 128-wide K tiles evenly: 3 tiles take one, 6 take two.
    assert split_tactic(32, 1536, 384, 212)[2] == 1
    assert split_tactic(32, 1536, 768, 212)[2] == 2


def test_the_chain_binds_the_cluster_tactics_of_its_gpu(projection):
    """The cluster split-K tactic follows from the shape and the SM count."""
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm.decode import (
        split_tactic,
    )

    n = projection.weight.shape[0]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    expected = {b: split_tactic(b, n, HIDDEN, sms) for b in BATCHES}
    assert projection.split.policies == expected


def test_unprepared_rows_and_other_operands_are_rejected(projection):
    n = projection.weight.shape[0]
    x = _randn(18, HIDDEN, std=1.0, seed=700)
    with pytest.raises(ValueError, match="prepared"):
        _run(projection, x)
    with pytest.raises(ValueError, match="prepared"):
        projection.run(x[:4], x.new_empty(4, n - 16))
    with pytest.raises(ValueError, match="prepared"):
        projection.run(x[:4].float(), x.new_empty(4, n))


@pytest.fixture(scope="module")
def producer():
    """A projection of the attention input whose output feeds the tested one."""
    return _projection(_randn(HIDDEN, HIDDEN, std=0.02, seed=7), BATCHES)


def test_captured_chains_replay_eager_bit_for_bit(projection, producer):
    """A PDL projection chain replays in CUDA graphs bit for bit like the eager chain.

    A projection feeds the tested one, both launched with PDL, in one CUDA graph
    per row count. The middle and output buffers hold NaN before each replay, so
    a read of the middle before its producer finished shows; every replay must
    equal the eager chain on the same input.
    """
    n, graphs = projection.weight.shape[0], {}
    # Serving collects first too; a dead CuTe executor's unload breaks capture.
    gc.collect()
    for rows in (1, 5, 9, 16, 17, 32, 64):
        x = _randn(rows, HIDDEN, std=1.0, seed=rows)
        mid, out = x.new_empty(rows, HIDDEN), x.new_empty(rows, n)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            projection.run(producer.run(x, mid), out)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            projection.run(producer.run(x, mid), out)
        graphs[rows] = graph, x, mid, out
    for step in range(3):
        for rows, (graph, x, mid, out) in graphs.items():
            x.copy_(_randn(rows, HIDDEN, std=1.0, seed=1000 * (step + 1) + rows))
            mid.fill_(float("nan"))
            out.fill_(float("nan"))
            graph.replay()
            expected_mid = _run(producer, x)
            expected = _run(projection, expected_mid)
            torch.cuda.synchronize()
            assert torch.equal(mid, expected_mid), (step, rows)
            assert torch.equal(out, expected), (step, rows)


def test_binding_compiles_every_engine_before_the_forward(projection):
    """Binding compiles every engine, so the forward afterwards traces nothing.

    With the compile caches emptied, binding compiles every engine; running every
    row count, a fallback and a graph capture afterwards traces nothing.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm import (
        projection as cluster,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.gemm import (
        warp_splitk,
    )

    warp_splitk.compile_warp_splitk.cache_clear()
    cluster.compile_projection.cache_clear()
    bound = _projection(projection.weight, BATCHES)
    inputs = {rows: _randn(rows, HIDDEN, std=1.0, seed=800 + rows) for rows in BATCHES}
    with assert_no_cute_compile():
        for x in inputs.values():
            _run(bound, x)
        _run(bound, _strided(inputs[16], 64))
        # Serving collects first too; a dead CuTe executor's unload breaks capture.
        gc.collect()
        for rows in (1, 16, 32):
            x = inputs[rows]
            out = x.new_empty(rows, bound.weight.shape[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                bound.run(x, out)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, _run(bound, x)), rows
