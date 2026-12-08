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

"""CuTe DSL RecoverSSM verify against the Triton verify and an FP64 recurrence.

Every case fills outputs and records with sentinels, derives the expected
write set from the request lengths and record slots, and checks: outputs
within one BF16 step of the FP64 recurrence (or, near zero, within FP32
cancellation noise), corrections against it, key/gate records exactly equal
to the Triton verify's, nothing written outside the write set, and the
checkpoint unchanged.
"""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.kda import kda_delta_rule_steps
from utils import assert_no_cute_compile, is_nvidia, kernel_supported

if not is_nvidia():
    pytest.skip("requires an NVIDIA GPU", allow_module_level=True)
pytest.importorskip("cutlass")
pytest.importorskip("quack")
from tokenspeed_kernel.ops.attention.kda import KdaRetainedHistory
from tokenspeed_kernel.ops.attention.kda.vllm_recoverssm import (
    vllm_triton_kda_recoverssm_verify,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

if not kernel_supported("cute_dsl_kda_recoverssm_verify"):
    pytest.skip("requires the CuTe DSL KDA recoverssm verify", allow_module_level=True)
import tokenspeed_kernel.ops.attention.kda.cute_dsl as cute_dsl_module  # noqa: E402
from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (  # noqa: E402
    recoverssm_verify_supported,
)
from tokenspeed_kernel.ops.attention.kda.cute_dsl import (  # noqa: E402
    cute_dsl_kda_recoverssm_verify,
)

HEADS = 12
# Sentinels that no kernel writes for these inputs.
OUT_FILL, CORRECTION_FILL, KEY_GATE_FILL = 7.0, 13.0, 5.0
# Rows after the packed tokens; the widest window could store this far past them.
OUT_GUARD_ROWS = 16
# Elements after each serving payload row.
CORRECTION_ROW_PAD, KEY_GATE_ROW_PAD = 16, 32
# Near-zero outputs carry FP32 cancellation noise of this size relative to the largest.
OUTPUT_NOISE = 4e-7
# Corrections must match FP64 to this fraction of the largest correction.
CORRECTION_TOLERANCE = 1e-6


def _inputs(
    *,
    batch,
    width,
    lower_bound,
    seed,
    key_dim=128,
    value_dim=128,
    heads=HEADS,
    start=0,
    serving_records=False,
    index_dtype=torch.int32,
    beta_dtype=torch.bfloat16,
    state_scale=0.02,
    value_scale=0.2,
    first_gate=None,
    second_gate=None,
    zero_token=None,
    separate_rows=False,
    empty=False,
):
    """Serving-shaped verify inputs: conv-chunk q/k/v, packed beta, scattered pages.

    Request 0 fills its window, request 1 has padding page 0, request 3 has
    padding page -1 and a full window, and with more than two requests the last
    has one token, which leaves the most room for stores past the packed tokens.
    """
    torch.manual_seed(seed)
    device = "cuda"
    lens = torch.randint(0, width + 1, (batch,))
    if empty:
        lens.zero_()
    else:
        lens[0] = width
        if batch > 3:
            lens[3] = width
        if batch > 2:
            lens[-1] = 1
    query_start_loc = torch.zeros(batch + 1, dtype=torch.int64)
    query_start_loc[1:] = torch.cumsum(lens, 0)
    tokens = int(query_start_loc[-1])
    widths = [heads * key_dim, heads * key_dim, heads * value_dim]
    conv = torch.randn(tokens, sum(widths), device=device).bfloat16()
    dims = (key_dim, key_dim, value_dim)
    q, k, v = (
        part.view(1, tokens, heads, dim)
        for part, dim in zip(conv.split(widths, dim=-1), dims)
    )
    if separate_rows:
        # Distinct aligned row pitches catch a token stride used for the wrong tensor.
        q, k, v = (_repitch(x, extra) for x, extra in ((q, 8), (k, 24), (v, 40)))
    v.mul_(value_scale)
    raw_g = torch.randn(tokens, heads * key_dim, device=device).bfloat16()
    for offset, gate in ((0, first_gate), (1, second_gate)):
        if gate is not None:
            rows = (query_start_loc[:-1] + offset).clamp(max=tokens - 1)
            raw_g[rows.to(device)] = gate
    if zero_token is not None:
        rows = (query_start_loc[:-1] + zero_token).clamp(max=tokens - 1).to(device)
        q[0, rows] = 0
        k[0, rows] = 0
    packed_beta = torch.randn(tokens, heads + 40, device=device).bfloat16()
    pages = batch + 5
    state_indices = torch.randperm(pages - 1)[:batch] + 1
    if batch > 1:
        state_indices[1] = 0
    if batch > 3:
        state_indices[3] = -1
    capacity = width if serving_records else 2 * width
    slots = batch if serving_records else batch + 3
    del start
    record_slots = (
        torch.arange(batch) if serving_records else torch.randperm(slots)[:batch]
    )
    state = torch.randn(pages, heads, value_dim, key_dim, device=device)
    return dict(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g.view(1, tokens, heads, key_dim),
        raw_beta=packed_beta[:, 8 : 8 + heads].to(beta_dtype).view(1, tokens, heads),
        A_log=torch.randn(heads, device=device).mul_(0.1),
        dt_bias=torch.randn(heads, key_dim, device=device).mul_(0.1),
        checkpoint_state=state.mul_(state_scale),
        query_start_loc=query_start_loc.to(device, index_dtype),
        state_indices=state_indices.to(device, index_dtype),
        spec_query_len=width,
        lower_bound=lower_bound,
        record_slots=record_slots.to(device, index_dtype),
        capacity=capacity,
        slots=slots,
        serving_records=serving_records,
    )


def _repitch(x, extra):
    """Copy of x whose token rows sit ``extra`` elements apart in a fresh buffer."""
    tokens, row = x.shape[1], x.shape[2] * x.shape[3]
    rows = torch.zeros(tokens, row + extra, device=x.device).bfloat16()[:, :row]
    rows.copy_(x.reshape(tokens, row))
    return rows.view(x.shape)


def _destinations(inputs):
    _, tokens, heads, key_dim = inputs["q"].shape
    value_dim = inputs["v"].shape[-1]
    cap, slots = inputs["capacity"], inputs["slots"]
    out_rows = torch.full(
        (1, tokens + OUT_GUARD_ROWS, heads, value_dim),
        OUT_FILL,
        device="cuda",
        dtype=torch.bfloat16,
    )
    correction_rows = torch.full(
        (slots * cap, heads * value_dim + CORRECTION_ROW_PAD),
        CORRECTION_FILL,
        device="cuda",
    )
    key_gate_rows = torch.full(
        (slots * cap, heads * key_dim + KEY_GATE_ROW_PAD), KEY_GATE_FILL, device="cuda"
    )
    decay_rows = torch.full_like(key_gate_rows, KEY_GATE_FILL)
    return dict(
        out_rows=out_rows,
        out=out_rows[:, :tokens],
        correction_rows=correction_rows,
        key_gate_rows=key_gate_rows,
        decay_rows=decay_rows,
        correction_cache=correction_rows[:, : heads * value_dim]
        .view(slots, cap, heads, value_dim)
        .transpose(1, 2),
        kg_cache=key_gate_rows[:, : heads * key_dim]
        .view(slots, cap, heads, key_dim)
        .transpose(1, 2),
        decay_cache=decay_rows[:, : heads * key_dim]
        .view(slots, cap, heads, key_dim)
        .transpose(1, 2),
        length=torch.zeros(slots, 1, device="cuda", dtype=torch.int32),
    )


def _run(verify, inputs, dest=None, **overrides):
    """Run ``verify`` into ``dest`` (fresh sentinel destinations when None)."""
    result = _destinations(inputs) if dest is None else dest
    args = {**inputs, **overrides}
    verify(
        args["q"],
        args["k"],
        args["v"],
        args["raw_g"],
        args["raw_beta"],
        args["A_log"],
        args["dt_bias"],
        checkpoint_state=args["checkpoint_state"],
        retained_history=KdaRetainedHistory(
            result["correction_cache"],
            result["kg_cache"],
            result["decay_cache"],
            result["length"],
            args["state_indices"],
            args["record_slots"],
        ),
        query_start_loc=args["query_start_loc"],
        state_indices=args["state_indices"],
        spec_query_len=args["spec_query_len"],
        lower_bound=args["lower_bound"],
        out=result["out"],
    )
    return result


def _supported(inputs, result, **overrides):
    args = {**inputs, **overrides}
    return recoverssm_verify_supported(
        args["q"],
        args["k"],
        args["v"],
        args["raw_g"],
        args["raw_beta"],
        args["A_log"],
        args["dt_bias"],
        args["checkpoint_state"],
        KdaRetainedHistory(
            result["correction_cache"],
            result["kg_cache"],
            result["decay_cache"],
            result["length"],
            args["state_indices"],
            args["record_slots"],
        ),
        args["query_start_loc"],
        args["state_indices"],
        args["spec_query_len"],
        args["lower_bound"],
        result["out"],
    )


def _reference(inputs):
    """FP64 recurrence over each request's valid window."""
    starts = inputs["query_start_loc"].tolist()
    key_dim = inputs["q"].shape[-1]
    out = torch.zeros(inputs["v"].shape, dtype=torch.float64, device="cuda")
    corrections = {}
    A = inputs["A_log"].double().exp()
    for b in range(len(starts) - 1):
        page = int(inputs["state_indices"][b])
        if page <= 0:
            continue
        begin, end = starts[b], starts[b + 1]
        if begin == end:
            continue
        q = inputs["q"][0, begin:end].double()
        k = inputs["k"][0, begin:end].double()
        x = inputs["raw_g"][0, begin:end].double() + inputs["dt_bias"].double()
        if inputs["lower_bound"] is not None:
            gate = inputs["lower_bound"] * torch.sigmoid(A[:, None] * x)
        else:
            gate = -A[:, None] * torch.nn.functional.softplus(x)
        beta = torch.sigmoid(inputs["raw_beta"][0, begin:end].double())
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * key_dim**-0.5
        out[0, begin:end], _, c = kda_delta_rule_steps(
            q,
            k,
            inputs["v"][0, begin:end].double(),
            gate.exp(),
            beta,
            inputs["checkpoint_state"][page].double(),
        )
        for t in range(end - begin):
            corrections[(b, t)] = c[t]
    return out, corrections


def _assert_outputs_match(actual, expected):
    """Each output is within max(one BF16 step, OUTPUT_NOISE * max|expected|).

    The BF16 step is the spacing next to the rounded FP64 value in the direction
    of the error; the second term is the FP32 cancellation noise near zero.
    """
    rounded = expected.to(torch.bfloat16).double()
    mantissa, exponent = torch.frexp(rounded.abs())
    away = torch.where(
        rounded != 0, torch.ldexp(torch.ones_like(rounded), exponent - 8), 0.0
    )
    # Below a power of two the BF16 spacing halves.
    toward = torch.where(mantissa == 0.5, away / 2, away)
    diff = actual.double() - rounded
    step = torch.where(diff * rounded > 0, away, toward)
    allowed = torch.clamp(step, min=OUTPUT_NOISE * float(expected.abs().max()))
    excess = diff.abs() - allowed
    worst = int(excess.argmax())
    where = torch.unravel_index(torch.tensor(worst), excess.shape)
    assert float(excess.max()) <= 0, (
        f"output [token, head, channel] {[int(i) for i in where[1:]]} exceeds "
        f"its allowance by {float(excess.max())}"
    )


def _check(inputs, cute, triton, snapshot):
    torch.cuda.synchronize()
    assert torch.equal(inputs["checkpoint_state"], snapshot)
    ref_out, ref_corr = _reference(inputs)
    _check_outputs(inputs, cute, ref_out)
    _check_records(inputs, cute, triton, ref_corr)


def _check_outputs(inputs, cute, ref_out):
    tokens = inputs["q"].shape[1]
    assert bool((cute["out_rows"][:, tokens:] == OUT_FILL).all())
    _assert_outputs_match(cute["out"], ref_out)
    starts = inputs["query_start_loc"].tolist()
    for b in range(len(starts) - 1):
        if int(inputs["state_indices"][b]) <= 0:
            assert bool((cute["out"][0, starts[b] : starts[b + 1]] == 0).all()), b


def _check_records(inputs, cute, triton, ref_corr):
    for field in ("kg_cache", "decay_cache"):
        torch.testing.assert_close(cute[field], triton[field], atol=2e-7, rtol=2e-6)
    starts = inputs["query_start_loc"].tolist()
    cap = inputs["capacity"]
    written = torch.zeros(cute["correction_cache"].shape[0], cap, dtype=torch.bool)
    scale = max([float(c.abs().max()) for c in ref_corr.values()] + [0.0])
    for (b, t), correction in ref_corr.items():
        record_slot = int(inputs["record_slots"][b])
        written[record_slot, t] = True
        got = cute["correction_cache"][record_slot, :, t].double()
        error = float((got - correction).abs().max())
        assert error <= CORRECTION_TOLERANCE * scale + 1e-9, (b, t, error)
        raw_key = inputs["k"][0, starts[b] + t].float()
        normalized = raw_key * torch.rsqrt(
            raw_key.square().sum(-1, keepdim=True) + 1e-6
        )
        torch.testing.assert_close(
            cute["kg_cache"][record_slot, :, t], normalized, atol=2e-7, rtol=2e-6
        )
    _check_untouched(inputs, cute, written)


def _check_untouched(inputs, cute, written):
    """Record slots and positions outside the write set keep their sentinels."""
    untouched = ~written.to(cute["correction_cache"].device)
    for name, records, fill in (
        ("correction", cute["correction_cache"].transpose(1, 2), CORRECTION_FILL),
        ("key/gate", cute["kg_cache"].transpose(1, 2), KEY_GATE_FILL),
        ("decay", cute["decay_cache"].transpose(1, 2), KEY_GATE_FILL),
    ):
        changed = (records != fill).flatten(2).any(-1) & untouched
        assert not bool(
            changed.any()
        ), f"{name} written at [slot, position] {changed.nonzero()[0].tolist()}"
    if inputs["serving_records"]:
        for name, fill, pad in (
            ("correction_rows", CORRECTION_FILL, CORRECTION_ROW_PAD),
            ("key_gate_rows", KEY_GATE_FILL, KEY_GATE_ROW_PAD),
        ):
            assert bool((cute[name][:, -pad:] == fill).all()), name


def _no_fallback(*args, **kwargs):
    raise AssertionError("supported inputs reached the Triton fallback")


def _compare(inputs):
    """Triton, then the CuTe DSL entry with its Triton fallback forbidden; check both."""
    snapshot = inputs["checkpoint_state"].clone()
    triton = _run(vllm_triton_kda_recoverssm_verify, inputs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            cute_dsl_module, "vllm_triton_kda_recoverssm_verify", _no_fallback
        )
        cute = _run(cute_dsl_kda_recoverssm_verify, inputs)
    assert _supported(inputs, cute)
    _check(inputs, cute, triton, snapshot)


def _case(case_id, **case):
    return pytest.param(case, id=case_id)


_GATES = (("bounded", -5.0), ("softplus", None))
# Two, sixteen and thirty-two requests select 32-, 64- and 128-row tiles for W <= 8.
SHAPE_CASES = [
    _case(f"w{width}_b{batch}_{gate}", batch=batch, width=width, lower_bound=bound)
    for width in (1, 2, 3, 4, 8, 16)
    for batch in (2, 16, 32)
    for gate, bound in _GATES
]
DIM_CASES = [
    _case(
        f"k{key_dim}_v{value_dim}_w{width}_{gate}",
        batch=16,
        width=width,
        key_dim=key_dim,
        value_dim=value_dim,
        lower_bound=bound,
    )
    for key_dim, value_dim in ((64, 64), (96, 96), (64, 128), (128, 64), (32, 32))
    for width in (4, 8)
    for gate, bound in _GATES
]
# Windows above eight use 32-row tiles; W * |lower_bound| <= 48 keeps them factored.
FACTORED_BOUNDARY_CASES = [
    _case("w16_bound3_factored", batch=16, width=16, lower_bound=-3.0),
    _case("w12_bound4_factored", batch=16, width=12, lower_bound=-4.0),
    _case("w12_softplus", batch=16, width=12, lower_bound=None),
    _case("w5_bound5", batch=16, width=5, lower_bound=-5.0),
]
LAYOUT_CASES = [
    _case(
        f"serving_records_b{batch}_start{start}",
        batch=batch,
        width=8,
        lower_bound=-5.0,
        serving_records=True,
        start=start,
    )
    for batch in (2, 16, 32)
    for start in (0, 2**32 - 2)
] + [
    # Capacities that do not divide 2^32 pin the 64-bit ring position.
    _case(
        "capacity12_large_start", batch=16, width=6, lower_bound=-5.0, start=2**32 - 2
    ),
    _case(
        "serving_capacity6_large_start",
        batch=16,
        width=6,
        lower_bound=-5.0,
        serving_records=True,
        start=2**32 - 2,
    ),
    _case(
        "int64_indices", batch=16, width=8, lower_bound=-5.0, index_dtype=torch.int64
    ),
    _case("fp32_beta", batch=16, width=8, lower_bound=-5.0, beta_dtype=torch.float32),
    _case("one_head", batch=16, width=8, lower_bound=-5.0, heads=1),
    _case("separate_rows", batch=16, width=8, lower_bound=-5.0, separate_rows=True),
]
VALUE_CASES = [
    _case(
        f"large_state_{gate}",
        batch=16,
        width=8,
        lower_bound=bound,
        state_scale=0.5,
        value_scale=1.0,
    )
    for gate, bound in _GATES
] + [
    _case("zero_key_query_rows", batch=16, width=8, lower_bound=-5.0, zero_token=1),
    # A huge early gate must not swallow the later gates of the window.
    _case(
        "huge_first_gate_w8", batch=16, width=8, lower_bound=None, first_gate=2.0**26
    ),
    _case(
        "huge_first_gate_w2", batch=16, width=2, lower_bound=None, first_gate=2.0**26
    ),
    _case(
        "two_huge_gates_w3",
        batch=16,
        width=3,
        lower_bound=None,
        first_gate=2.0**60,
        second_gate=2.0**26,
    ),
    _case(
        "two_huge_gates_w8",
        batch=16,
        width=8,
        lower_bound=None,
        first_gate=2.0**60,
        second_gate=2.0**26,
    ),
    # Finite gates whose sum overflows FP32.
    _case(
        "overflowing_gates_w2",
        batch=16,
        width=2,
        lower_bound=None,
        first_gate=2.0**127,
        second_gate=2.0**127,
    ),
    _case(
        "overflowing_gates_w8",
        batch=16,
        width=8,
        lower_bound=None,
        first_gate=2.0**127,
        second_gate=2.0**127,
    ),
]


@pytest.mark.parametrize(
    "case",
    SHAPE_CASES + DIM_CASES + FACTORED_BOUNDARY_CASES + LAYOUT_CASES + VALUE_CASES,
)
def test_cute_dsl_recoverssm_verify_matches_reference(case: dict) -> None:
    _compare(_inputs(seed=case["batch"] * 7 + case["width"], **case))


def test_cute_dsl_recoverssm_verify_does_not_recompile_across_batches() -> None:
    # At twelve heads, batches 4 to 16 share the 64-row tile: warm once, then vary
    # the batch, contents, boundaries, pages and record starts without a trace.
    _compare(_inputs(batch=8, width=8, lower_bound=-5.0, seed=31))
    with assert_no_cute_compile():
        for batch, seed in ((4, 32), (13, 33), (16, 34)):
            _compare(
                _inputs(
                    batch=batch, width=8, lower_bound=-5.0, seed=seed, start=seed * 997
                )
            )


def test_all_empty_windows_write_nothing() -> None:
    inputs = _inputs(batch=4, width=8, lower_bound=-5.0, seed=21, empty=True)
    for verify in (vllm_triton_kda_recoverssm_verify, cute_dsl_kda_recoverssm_verify):
        result = _run(verify, inputs)
        torch.cuda.synchronize()
        assert bool((result["out_rows"] == OUT_FILL).all())
        assert bool((result["correction_cache"] == CORRECTION_FILL).all())
        assert bool((result["kg_cache"] == KEY_GATE_FILL).all())


def test_cute_dsl_recoverssm_verify_replays_in_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cute_dsl_module, "vllm_triton_kda_recoverssm_verify", _no_fallback
    )
    inputs = _inputs(batch=16, width=8, lower_bound=-5.0, seed=3)
    snapshot = inputs["checkpoint_state"].clone()
    triton = _run(vllm_triton_kda_recoverssm_verify, inputs)
    # Compile eagerly, then capture into fresh sentinel destinations.
    _run(cute_dsl_kda_recoverssm_verify, inputs)
    cute = _destinations(inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(cute_dsl_kda_recoverssm_verify, inputs, dest=cute)
    graph.replay()
    _check(inputs, cute, triton, snapshot)
    # Replay again on new contents, boundaries, pages and record starts.
    inputs["v"].mul_(-1.5)
    inputs["raw_g"].add_(0.25)
    lens = torch.roll(inputs["query_start_loc"].diff(), 1)
    inputs["query_start_loc"][1:] = torch.cumsum(lens, 0)
    inputs["state_indices"].copy_(torch.roll(inputs["state_indices"], 1))
    triton = _run(vllm_triton_kda_recoverssm_verify, inputs)
    for name, fill in (
        ("out", OUT_FILL),
        ("correction_cache", CORRECTION_FILL),
        ("kg_cache", KEY_GATE_FILL),
        ("decay_cache", KEY_GATE_FILL),
    ):
        cute[name].fill_(fill)
    graph.replay()
    _check(inputs, cute, triton, snapshot)


def _misaligned_rows(inputs):
    """q, k and v copied into one buffer one element off 16-byte alignment."""
    q = inputs["q"]
    tokens, row = q.shape[1], q.shape[2] * q.shape[3]
    wide = torch.zeros(tokens, 3 * row + 1, device="cuda").bfloat16()
    views = {}
    for i, name in enumerate(("q", "k", "v")):
        part = wide[:, 1 + i * row : 1 + (i + 1) * row]
        part.copy_(inputs[name].reshape(tokens, row))
        views[name] = part.view(q.shape)
    return views


def _shifted(x):
    """Copy of x one element past a 16-byte boundary."""
    flat = torch.zeros(x.numel() + 8, device="cuda", dtype=x.dtype)
    moved = flat[1 : 1 + x.numel()].view(x.shape)
    moved.copy_(x)
    return moved


def _strided(x, length):
    """``x`` as every other element of a buffer of ``length``."""
    backing = torch.zeros(length, device="cuda", dtype=x.dtype)
    backing[::2] = x
    return backing[::2]


def _sparse_state(inputs):
    """The checkpoint as the first half of each 256-wide key row."""
    state = inputs["checkpoint_state"]
    wide = torch.zeros(*state.shape[:3], 256, device="cuda")
    wide[..., :128] = state
    return wide[..., :128]


UNADDRESSABLE_INPUTS = {
    "misaligned_rows": _misaligned_rows,
    "misaligned_gate": lambda a: dict(raw_g=_shifted(a["raw_g"])),
    "misaligned_state": lambda a: dict(
        checkpoint_state=_shifted(a["checkpoint_state"])
    ),
    "sparse_state": lambda a: dict(checkpoint_state=_sparse_state(a)),
    "strided_indices": lambda a: dict(state_indices=_strided(a["state_indices"], 32)),
    "strided_starts": lambda a: dict(
        query_start_loc=_strided(a["query_start_loc"], 34)
    ),
}
UNADDRESSABLE_RECORDS = {
    "strided_correction_channels": "correction_cache",
}


def _strided_record_channels(inputs, name):
    """Destinations whose ``name`` record has a channel stride of two."""
    dest = _destinations(inputs)
    record = dest[name]
    fill = CORRECTION_FILL if name == "correction_cache" else KEY_GATE_FILL
    wide = torch.full(
        (*record.shape[:3], 2 * record.shape[3]),
        fill,
        device="cuda",
        dtype=record.dtype,
    )
    dest[name] = wide[..., ::2]
    return dest


def _assert_same_results(cute, triton):
    for name in ("out", "correction_cache", "kg_cache", "decay_cache"):
        assert torch.equal(cute[name], triton[name]), name


def test_strided_normalized_key_channels_match_reference() -> None:
    inputs = _inputs(batch=16, width=8, lower_bound=-5.0, seed=5)
    snapshot = inputs["checkpoint_state"].clone()
    triton = _run(
        vllm_triton_kda_recoverssm_verify,
        inputs,
        dest=_strided_record_channels(inputs, "kg_cache"),
    )
    cute = _run(
        cute_dsl_kda_recoverssm_verify,
        inputs,
        dest=_strided_record_channels(inputs, "kg_cache"),
    )
    assert _supported(inputs, cute)
    _check(inputs, cute, triton, snapshot)


@pytest.mark.parametrize("layout", [*UNADDRESSABLE_INPUTS, *UNADDRESSABLE_RECORDS])
def test_unaddressable_layouts_run_the_triton_verify(layout: str) -> None:
    inputs = _inputs(batch=16, width=8, lower_bound=-5.0, seed=5)
    overrides = (
        UNADDRESSABLE_INPUTS[layout](inputs) if layout in UNADDRESSABLE_INPUTS else {}
    )
    record = UNADDRESSABLE_RECORDS.get(layout)
    destinations = [
        _strided_record_channels(inputs, record) if record else None for _ in range(2)
    ]
    triton = _run(
        vllm_triton_kda_recoverssm_verify, inputs, dest=destinations[0], **overrides
    )
    cute = _run(
        cute_dsl_kda_recoverssm_verify, inputs, dest=destinations[1], **overrides
    )
    assert not _supported(inputs, cute, **overrides)
    _assert_same_results(cute, triton)


def test_singleton_a_log_with_a_stride_runs_the_triton_verify() -> None:
    inputs = _inputs(batch=16, width=8, lower_bound=-5.0, seed=13, heads=1)
    overrides = dict(A_log=_strided(inputs["A_log"], 2))
    triton = _run(vllm_triton_kda_recoverssm_verify, inputs, **overrides)
    cute = _run(cute_dsl_kda_recoverssm_verify, inputs, **overrides)
    assert not _supported(inputs, cute, **overrides)
    _assert_same_results(cute, triton)


def test_positive_lower_bound_runs_the_triton_verify() -> None:
    # A positive bound grows the state; a zero checkpoint keeps Triton's result finite.
    inputs = _inputs(batch=16, width=2, lower_bound=60.0, seed=17, state_scale=0.0)
    triton = _run(vllm_triton_kda_recoverssm_verify, inputs)
    cute = _run(cute_dsl_kda_recoverssm_verify, inputs)
    assert not _supported(inputs, cute)
    _assert_same_results(cute, triton)


def test_fp16_gate_parameters() -> None:
    inputs = _inputs(batch=16, width=8, lower_bound=-5.0, seed=9)
    inputs["A_log"] = inputs["A_log"].half()
    inputs["dt_bias"] = inputs["dt_bias"].half()
    _compare(inputs)


@pytest.mark.parametrize(
    "dtype,head_dim,width,state_dtype,expected",
    [
        (torch.bfloat16, 128, 8, torch.float32, "cute_dsl_kda_recoverssm_verify"),
        (torch.bfloat16, 64, 16, torch.float32, "cute_dsl_kda_recoverssm_verify"),
        (torch.bfloat16, 128, 17, torch.float32, "vllm_triton_kda_recoverssm_verify"),
        (torch.bfloat16, 80, 8, torch.float32, "vllm_triton_kda_recoverssm_verify"),
        (torch.bfloat16, 160, 8, torch.float32, "vllm_triton_kda_recoverssm_verify"),
        (torch.float16, 128, 8, torch.float32, "vllm_triton_kda_recoverssm_verify"),
        (torch.bfloat16, 128, 8, torch.bfloat16, "cute_dsl_kda_recoverssm_verify"),
    ],
)
def test_recoverssm_verify_selection(
    dtype: torch.dtype,
    head_dim: int,
    width: int,
    state_dtype: torch.dtype,
    expected: str,
) -> None:
    fmt = dense_tensor_format(dtype)
    kernel = select_kernel(
        "attention",
        "kda_recoverssm_verify",
        format_signature(q=fmt, k=fmt, v=fmt),
        traits={
            "head_dim": head_dim,
            "spec_query_len": width,
            "paged_state": True,
            "recurrent_layout": "v_major",
            "state_dtype": state_dtype,
        },
    )
    assert kernel.name == expected


@pytest.mark.parametrize(
    "verify",
    [cute_dsl_kda_recoverssm_verify, vllm_triton_kda_recoverssm_verify],
    ids=["cute_dsl", "triton"],
)
def test_a_page_past_the_pool_verifies_as_padding(verify) -> None:
    """A page past the checkpoint pool is padding, exactly like page -1: zero
    outputs, no records, and every other request's results bit for bit."""
    inputs = _inputs(batch=6, width=4, lower_bound=-5.0, seed=29)
    pages = inputs["checkpoint_state"].shape[0]
    padded = _run(verify, inputs)
    past = _run(
        verify,
        inputs,
        state_indices=torch.where(
            inputs["state_indices"] == -1, pages, inputs["state_indices"]
        ),
    )
    torch.cuda.synchronize()
    for name in (
        "out_rows",
        "correction_rows",
        "key_gate_rows",
        "decay_rows",
        "length",
    ):
        assert torch.equal(past[name], padded[name]), name


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [2, 4, 5, 8])
@pytest.mark.parametrize("lower_bound", [-5.0, None])
def test_cute_dsl_recoverssm_verify_whole_head_state_dtypes(
    state_dtype: torch.dtype, width: int, lower_bound: float | None
) -> None:
    """Whole-head (VT=128) RecoverSsmVerify matches Triton & FP64 for BF16/FP32 states."""
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (
        _value_tile_rows,
    )

    batch = 20
    assert _value_tile_rows(batch, HEADS, width, 128) == 128
    inputs = _inputs(
        batch=batch,
        width=width,
        lower_bound=lower_bound,
        seed=800 + width + int(state_dtype == torch.float32),
    )
    inputs["checkpoint_state"] = inputs["checkpoint_state"].to(state_dtype)
    _compare(inputs)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_cute_dsl_recoverssm_verify_whole_head_cuda_graph_and_no_recompile(
    state_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VT=128 RecoverSsmVerify replays in CUDA Graph and reuses one compile across batches."""
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (
        _value_tile_rows,
    )

    monkeypatch.setattr(
        cute_dsl_module, "vllm_triton_kda_recoverssm_verify", _no_fallback
    )
    batch, width = 20, 5
    assert _value_tile_rows(batch, HEADS, width, 128) == 128
    inputs = _inputs(
        batch=batch,
        width=width,
        lower_bound=-5.0,
        seed=850 + int(state_dtype == torch.float32),
    )
    inputs["checkpoint_state"] = inputs["checkpoint_state"].to(state_dtype)
    snapshot = inputs["checkpoint_state"].clone()
    triton = _run(vllm_triton_kda_recoverssm_verify, inputs)

    _run(cute_dsl_kda_recoverssm_verify, inputs)
    with assert_no_cute_compile():
        cute = _destinations(inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run(cute_dsl_kda_recoverssm_verify, inputs, dest=cute)
        graph.replay()
        _check(inputs, cute, triton, snapshot)

        inputs["v"].mul_(-1.25)
        inputs["raw_g"].add_(0.2)
        triton = _run(vllm_triton_kda_recoverssm_verify, inputs)
        for name, fill in (
            ("out", OUT_FILL),
            ("correction_cache", CORRECTION_FILL),
            ("kg_cache", KEY_GATE_FILL),
            ("decay_cache", KEY_GATE_FILL),
        ):
            cute[name].fill_(fill)
        graph.replay()
        _check(inputs, cute, triton, snapshot)

        for other_batch in (17, 24):
            assert _value_tile_rows(other_batch, HEADS, width, 128) == 128
            other = _inputs(
                batch=other_batch,
                width=width,
                lower_bound=-5.0,
                seed=860 + other_batch,
            )
            other["checkpoint_state"] = other["checkpoint_state"].to(state_dtype)
            _run(cute_dsl_kda_recoverssm_verify, other)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_cute_dsl_recoverssm_verify_whole_head_accepted_history_and_past_pool(
    state_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VT=128 RecoverSsmVerify reads/appends non-zero accepted history and treats
    page >= pool as padding for both BF16 and FP32 checkpoint states."""
    import torch.nn.functional as F
    from tokenspeed_kernel.ops.attention.kda._cute_dsl.recoverssm_verify import (
        _value_tile_rows,
    )

    monkeypatch.setattr(
        cute_dsl_module, "vllm_triton_kda_recoverssm_verify", _no_fallback
    )
    batch, width, capacity = 20, 5, 15
    assert _value_tile_rows(batch, HEADS, width, 128) == 128
    inputs = _inputs(
        batch=batch,
        width=width,
        lower_bound=-5.0,
        seed=880 + int(state_dtype == torch.float32),
    )
    inputs["checkpoint_state"] = inputs["checkpoint_state"].to(state_dtype)
    inputs["capacity"] = capacity
    pages = inputs["checkpoint_state"].shape[0]
    inputs["state_indices"][2] = pages  # out-of-range page >= pool
    state_snapshot = inputs["checkpoint_state"].clone()

    def seeded_dest():
        dest = _destinations(inputs)
        gen = torch.Generator(device="cuda").manual_seed(890)
        dest["correction_cache"].copy_(
            torch.randn(dest["correction_cache"].shape, device="cuda", generator=gen)
            * 0.02
        )
        dest["kg_cache"].copy_(
            F.normalize(
                torch.randn(dest["kg_cache"].shape, device="cuda", generator=gen),
                dim=-1,
            )
        )
        dest["decay_cache"].copy_(
            0.7
            + 0.25 * torch.rand(dest["decay_cache"].shape, device="cuda", generator=gen)
        )
        # Staggered accepted lengths in [0, capacity - width] across slots.
        lengths = torch.arange(inputs["slots"], device="cuda", dtype=torch.int32) % (
            capacity - width + 1
        )
        dest["length"].copy_(lengths.view(-1, 1))
        return dest

    ref_dest = seeded_dest()
    got_dest = seeded_dest()
    length_snapshot = got_dest["length"].clone()

    vllm_triton_kda_recoverssm_verify(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["raw_g"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        checkpoint_state=inputs["checkpoint_state"],
        retained_history=KdaRetainedHistory(
            ref_dest["correction_cache"],
            ref_dest["kg_cache"],
            ref_dest["decay_cache"],
            ref_dest["length"],
            inputs["state_indices"],
            inputs["record_slots"],
        ),
        query_start_loc=inputs["query_start_loc"],
        state_indices=inputs["state_indices"],
        spec_query_len=inputs["spec_query_len"],
        lower_bound=inputs["lower_bound"],
        out=ref_dest["out"],
    )
    cute_dsl_kda_recoverssm_verify(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["raw_g"],
        inputs["raw_beta"],
        inputs["A_log"],
        inputs["dt_bias"],
        checkpoint_state=inputs["checkpoint_state"],
        retained_history=KdaRetainedHistory(
            got_dest["correction_cache"],
            got_dest["kg_cache"],
            got_dest["decay_cache"],
            got_dest["length"],
            inputs["state_indices"],
            inputs["record_slots"],
        ),
        query_start_loc=inputs["query_start_loc"],
        state_indices=inputs["state_indices"],
        spec_query_len=inputs["spec_query_len"],
        lower_bound=inputs["lower_bound"],
        out=got_dest["out"],
    )
    torch.cuda.synchronize()

    ref_out = ref_dest["out"].float()
    got_out = got_dest["out"].float()
    out_scale = max(float(ref_out.abs().max()), 1e-6)
    assert (
        (got_out - ref_out).abs() <= 2e-3 * out_scale + ref_out.abs() * 2.0**-6
    ).all()
    corr_scale = max(float(ref_dest["correction_cache"].abs().max()), 1e-6)
    assert (
        (got_dest["correction_cache"] - ref_dest["correction_cache"]).abs()
        <= 2e-3 * corr_scale
    ).all()
    assert ((got_dest["kg_cache"] - ref_dest["kg_cache"]).abs() <= 1e-4).all()
    assert ((got_dest["decay_cache"] - ref_dest["decay_cache"]).abs() <= 1e-4).all()
    assert torch.equal(got_dest["length"], length_snapshot)
    assert torch.equal(inputs["checkpoint_state"], state_snapshot)
