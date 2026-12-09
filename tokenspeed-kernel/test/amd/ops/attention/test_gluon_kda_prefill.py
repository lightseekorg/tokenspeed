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

from __future__ import annotations

from itertools import accumulate

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.kda import kda_delta_rule, kda_gate
from tokenspeed_kernel.ops.attention.kda import (
    KdaPrefillConv,
    kda_paged_prefill,
    kda_paged_prefill_fuses_conv,
)
from utils import assert_no_triton_compile, assert_warmup_covers, is_cdna4, is_cdna5

if is_cdna4():
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda import prefill as _prefill
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
        launch_gluon_kda_paged_prefill_gfx950 as launch_kda_prefill,
    )

    _ARCH = "gfx950"
elif is_cdna5():
    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda import prefill as _prefill
    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.prefill import (
        launch_gluon_kda_paged_prefill_gfx1250 as launch_kda_prefill,
    )

    _ARCH = "gfx1250"
else:
    pytest.skip(
        "AMD CDNA4 or CDNA5 is required for Gluon KDA tests", allow_module_level=True
    )


def _reference_sequence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    beta_logits: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # V-major: state is [heads, V, K] (value-major), matching the physical
    # recurrent-state pool layout.
    q, k = q.float(), k.float()
    q = q * torch.rsqrt(torch.sum(q * q, dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(torch.sum(k * k, dim=-1, keepdim=True) + 1e-6)
    return kda_delta_rule(
        q * q.shape[-1] ** -0.5,
        k,
        v,
        kda_gate(raw_g, a_log, dt_bias, lower_bound=lower_bound),
        beta_logits.float().sigmoid(),
        state,
    )


@pytest.mark.parametrize(
    ("time_split", "lower_bound", "dtype"),
    [
        (False, -5.0, torch.bfloat16),
        (False, None, torch.bfloat16),
        (False, -5.0, torch.float16),
        (True, -5.0, torch.bfloat16),
    ],
    ids=["chunk_edges", "chunk_edges_unbounded", "chunk_edges_float16", "time_split"],
)
def test_kda_prefill_matches_packed_recurrent_reference(
    time_split: bool,
    lower_bound: float | None,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Few long sequences are split in time. Their gates decay slowly so that
    # the state handed between time groups stays visible in the output.
    torch.manual_seed(31)
    lengths = [1700, 1600] if time_split else [0, 1, 15, 16, 17, 63, 64, 65]
    total_tokens = sum(lengths)
    heads = 2
    dim = 128
    q = torch.randn(1, total_tokens, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    raw_g = torch.randn_like(q)
    beta = torch.randn(1, total_tokens, heads, device="cuda", dtype=dtype)
    # Beta logits are columns of a wider projection output, as a model passes them.
    beta = torch.zeros(1, total_tokens, heads + 6, device="cuda", dtype=dtype)[
        ..., 3 : 3 + heads
    ].copy_(beta)
    initial_state = torch.randn(
        len(lengths), heads, dim, dim, device="cuda", dtype=torch.float32
    )
    if time_split:
        a_log = torch.full((heads,), 0.5, device="cuda", dtype=torch.float32)
        dt_bias = torch.randn(heads, dim, device="cuda", dtype=torch.float32)
        dt_bias = dt_bias * 2.0 - 7.0
    else:
        a_log = torch.randn(heads, device="cuda", dtype=torch.float32) * 0.1 - 2.0
        dt_bias = torch.randn(heads, dim, device="cuda", dtype=torch.float32)
    cu_seqlens = torch.tensor(
        [0, *accumulate(lengths)], device="cuda", dtype=torch.int32
    )
    cu_seqlens_cpu = cu_seqlens.cpu().long() if time_split else None

    expected_outputs = []
    expected_states = []
    for sequence, (begin, end) in enumerate(
        zip(cu_seqlens.tolist(), cu_seqlens.tolist()[1:])
    ):
        output, state = _reference_sequence(
            q[0, begin:end],
            k[0, begin:end],
            v[0, begin:end],
            raw_g[0, begin:end],
            beta[0, begin:end],
            initial_state[sequence],
            a_log,
            dt_bias,
            lower_bound,
        )
        expected_outputs.append(output)
        expected_states.append(state)

    planned_groups = []
    scan_groups = _prefill._scan_groups

    def record_groups(*args: int) -> int:
        planned_groups.append(scan_groups(*args))
        return planned_groups[-1]

    monkeypatch.setattr(_prefill, "_scan_groups", record_groups)
    actual_output, actual_state = launch_kda_prefill(
        q,
        k,
        v,
        raw_g,
        beta,
        a_log,
        dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        lower_bound=lower_bound,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    assert (planned_groups[-1] > 1) == time_split, planned_groups

    torch.testing.assert_close(
        actual_output[0].float(),
        torch.cat(expected_outputs),
        atol=2e-3,
        rtol=2e-2,
    )
    # A slowly decaying state grows larger, and so does its bf16 rounding.
    torch.testing.assert_close(
        actual_state,
        torch.stack(expected_states),
        atol=1.5e-2 if time_split else 4e-3,
        rtol=2e-2,
    )
    assert actual_state.dtype == torch.float32
    assert actual_state.shape == (len(lengths), heads, dim, dim)
    assert actual_state.stride()[-2:] == (dim, 1)


def _conv_reference(
    rows: torch.Tensor, weight: torch.Tensor, window: torch.Tensor
) -> torch.Tensor:
    """SiLU of the causal convolution of ``rows`` [T, C] after ``window``
    [C, width - 1], rounded once to the rows' dtype."""
    inputs = torch.cat((window.t(), rows)).float()
    out = sum(
        inputs[tap : tap + rows.shape[0]] * weight[:, tap].float()
        for tap in range(weight.shape[1])
    )
    return torch.nn.functional.silu(out).to(rows.dtype)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 applies the prefill convolution")
@pytest.mark.parametrize(
    ("lengths", "dtype"),
    [
        ([1, 2, 3, 64, 65, 130], torch.bfloat16),
        ([1, 2, 3, 64, 65, 130], torch.float16),
        ([1700, 1600], torch.bfloat16),
    ],
    ids=["chunk_edges", "chunk_edges_float16", "time_split"],
)
def test_kda_prefill_applies_conv(lengths: list[int], dtype: torch.dtype) -> None:
    torch.manual_seed(47)
    heads, dim, width = 2, 128, 4
    channels = 3 * heads * dim
    sequences = len(lengths)
    total_tokens = sum(lengths)
    # The q|k|v columns of a wider projection output, as a model passes them.
    rows = torch.randn(total_tokens, channels + 64, device="cuda", dtype=dtype)[
        :, :channels
    ]
    weight = torch.randn(channels, width, device="cuda", dtype=dtype)
    states = torch.randn(sequences + 1, channels, width - 1, device="cuda", dtype=dtype)
    # Blocks in reverse order; the last sequence has none.
    blocks = torch.tensor(
        [*range(sequences - 1, 0, -1), -1], device="cuda", dtype=torch.int32
    )
    has_history = torch.arange(sequences, device="cuda") % 2 == 0
    raw_g = torch.randn(1, total_tokens, heads, dim, device="cuda", dtype=dtype)
    beta = torch.randn(1, total_tokens, heads, device="cuda", dtype=dtype)
    a_log = torch.randn(heads, device="cuda", dtype=torch.float32) * 0.1 - 2.0
    dt_bias = torch.randn(heads, dim, device="cuda", dtype=torch.float32)
    initial_state = torch.randn(
        sequences, heads, dim, dim, device="cuda", dtype=torch.float32
    )
    cu_seqlens_cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64)
    cu_seqlens = cu_seqlens_cpu.cuda()

    expected_rows = torch.empty_like(rows)
    expected_states = states.clone()
    bounds = cu_seqlens_cpu.tolist()
    for sequence, (begin, end) in enumerate(zip(bounds, bounds[1:])):
        block = blocks[sequence].item()
        window = torch.zeros_like(states[0])
        if block >= 0 and has_history[sequence]:
            window = states[block]
        expected_rows[begin:end] = _conv_reference(rows[begin:end], weight, window)
        if block >= 0:
            inputs = torch.cat((window.t(), rows[begin:end]))
            expected_states[block] = inputs[-(width - 1) :].t()

    def prefill(q_rows: torch.Tensor, conv: KdaPrefillConv | None):
        q, k, v = (
            part.view(1, total_tokens, heads, dim)
            for part in q_rows.split(heads * dim, dim=-1)
        )
        return kda_paged_prefill(
            q,
            k,
            v,
            raw_g,
            beta,
            a_log,
            dt_bias,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            capacity=None,
            plan=None,
            plan_layer=0,
            conv=conv,
        )

    expected = prefill(expected_rows, None)
    assert kda_paged_prefill_fuses_conv(dtype)
    actual = prefill(rows, KdaPrefillConv(weight, states, blocks, has_history))

    torch.testing.assert_close(
        actual.out.float(), expected.out.float(), atol=2e-3, rtol=2e-2
    )
    torch.testing.assert_close(
        actual.final_state, expected.final_state, atol=4e-3, rtol=2e-2
    )
    torch.testing.assert_close(states, expected_states, atol=0, rtol=0)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 reads strided betas in place")
def test_kda_prefill_reads_betas_from_a_projection_column_slice() -> None:
    """The model's betas are a column slice of its input projection; reading
    them through their token stride matches a contiguous copy bit for bit."""
    torch.manual_seed(37)
    lengths = [700, 1, 130]
    total_tokens = sum(lengths)
    heads, dim, width = 12, 128, 6288
    q = torch.randn(1, total_tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(
        1, total_tokens, width, device="cuda", dtype=torch.bfloat16
    )
    beta = projection[:, :, width - 16 : width - 16 + heads]
    cu_seqlens_cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64)
    args = (
        q,
        torch.randn_like(q),
        torch.randn_like(q),
        torch.randn_like(q),
    )
    params = (
        torch.randn(heads, device="cuda", dtype=torch.float32) * 0.1 - 2.0,
        torch.randn(heads, dim, device="cuda", dtype=torch.float32),
    )
    options = dict(
        initial_state=torch.randn(
            len(lengths), heads, dim, dim, device="cuda", dtype=torch.float32
        ),
        cu_seqlens=cu_seqlens_cpu.cuda(),
        lower_bound=-5.0,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    assert beta.stride(1) == width
    strided = launch_kda_prefill(*args, beta, *params, **options)
    packed = launch_kda_prefill(*args, beta.contiguous(), *params, **options)
    assert torch.equal(strided[0], packed[0])
    assert torch.equal(strided[1], packed[1])


_KERNELS = [
    getattr(_prefill, f"gluon_kda_paged_prefill_{stage}_{_ARCH}")
    for stage in ("prepare", "state_walk", "group_summary", "chain_groups")
]


def _run_prefill(lengths: list[int], **options) -> None:
    heads = 2
    dim = 128
    total_tokens = sum(lengths)
    q = torch.randn(1, total_tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
    cu_seqlens_cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64)
    launch_kda_prefill(
        q,
        torch.randn_like(q),
        torch.randn_like(q),
        torch.randn_like(q),
        torch.randn(1, total_tokens, heads, device="cuda", dtype=torch.bfloat16),
        torch.randn(heads, device="cuda", dtype=torch.float32) * 0.1 - 2.0,
        torch.randn(heads, dim, device="cuda", dtype=torch.float32),
        initial_state=torch.zeros(
            len(lengths), heads, dim, dim, device="cuda", dtype=torch.float32
        ),
        cu_seqlens=cu_seqlens_cpu.cuda(),
        lower_bound=-5.0,
        cu_seqlens_cpu=cu_seqlens_cpu,
        **options,
    )


def test_kda_prefill_new_batches_reuse_compiled_kernels() -> None:
    torch.manual_seed(41)
    _run_prefill([0, 1, 15, 16, 17, 63, 64, 65])
    _run_prefill([1700, 1600])
    # New token, chunk, sequence and time-group counts in the same block
    # buckets. The last batch takes 16 time groups, a multiple of 16, which
    # Triton would otherwise compile separately.
    with assert_no_triton_compile(*_KERNELS):
        for lengths in ([5, 70, 200], [2100, 2000], [4200, 4100]):
            _run_prefill(lengths)


@pytest.mark.skipif(not is_cdna5(), reason="gfx1250 plans capacity launches on device")
@pytest.mark.parametrize(
    ("tokens", "slots", "lengths", "capture_lengths"),
    [
        (256, 4, [70, 1, 64], [60, 60, 60, 60]),
        (1024, 4, [1000], [100, 200, 300, 400]),
        (3072, 2, [3000], [1500, 1500]),
        (3072, 4, [1600, 1400], [3000, 20, 20, 20]),
    ],
    ids=["short", "one_live", "time_split", "two_live"],
)
def test_kda_prefill_capacity_matches_the_eager_launch(
    tokens: int, slots: int, lengths: list[int], capture_lengths: list[int]
) -> None:
    # A capacity launch over a bucket of request slots plans on the device
    # what the eager launch plans on the host, over the live requests only;
    # the slots after them are one-token request padding. The live outputs
    # and final states are the eager launch's bit for bit, eagerly and from
    # a graph captured on another batch of the bucket.
    from types import SimpleNamespace

    torch.manual_seed(47)
    heads, dim = 2, 128
    rows = [torch.randn(1, tokens, heads, dim, device="cuda") for _ in range(4)]
    rows = [x.to(torch.bfloat16) for x in rows]
    beta = torch.randn(1, tokens, heads + 6, device="cuda").to(torch.bfloat16)
    a_log = torch.full((heads,), 0.5, device="cuda")
    dt_bias = torch.randn(heads, dim, device="cuda") * 2.0 - 7.0
    states = torch.randn(slots, heads, dim, dim, device="cuda")
    inputs = [torch.zeros_like(x) for x in rows]
    beta_input = torch.zeros_like(beta)
    bounds = torch.zeros(slots + 1, dtype=torch.int64, device="cuda")
    live = torch.zeros(1, dtype=torch.int32, device="cuda")
    capacity = SimpleNamespace(
        token_capacity=tokens, num_sequences=slots, live_sequences=live
    )

    def load(batch: list[int]) -> int:
        total = sum(batch)
        padded = [0, *accumulate(batch)]
        padded += [total + i for i in range(1, slots - len(batch) + 1)]
        for dst, src in (*zip(inputs, rows), (beta_input, beta)):
            dst.zero_()
            dst[:, :total].copy_(src[:, :total])
        bounds.copy_(torch.tensor(padded))
        live.fill_(len(batch))
        return total

    def capacity_launch():
        return launch_kda_prefill(
            *inputs,
            beta_input[..., 3 : 3 + heads],
            a_log,
            dt_bias,
            initial_state=states,
            cu_seqlens=bounds,
            lower_bound=-5.0,
            capacity=capacity,
        )

    total = sum(lengths)
    eager_bounds = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64)
    expected_output, expected_state = launch_kda_prefill(
        *[x[:, :total].contiguous() for x in rows],
        beta[:, :total, 3 : 3 + heads],
        a_log,
        dt_bias,
        initial_state=states[: len(lengths)].contiguous(),
        cu_seqlens=eager_bounds.cuda(),
        lower_bound=-5.0,
        cu_seqlens_cpu=eager_bounds,
    )
    load(lengths)
    output, state = capacity_launch()
    assert torch.equal(output[0, :total], expected_output[0])
    assert torch.equal(state[: len(lengths)], expected_state)

    load(capture_lengths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, state = capacity_launch()
    load(lengths)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(output[0, :total], expected_output[0])
    assert torch.equal(state[: len(lengths)], expected_state)


@pytest.mark.skipif(not is_cdna4(), reason="gfx950 warms its walk configurations")
def test_kda_prefill_warmup_compiles_every_walk_configuration() -> None:
    torch.manual_seed(43)
    # One short sequence takes the narrowest unsplit walk. The sweep runs
    # unsplit walks over 64 and 128 rows, then split walks over half and full
    # rows, the latter with the full-width summary.
    assert_warmup_covers(
        _KERNELS,
        lambda: _run_prefill([64], warm_variants=True),
        _run_prefill,
        ([16] * 40, [16] * 80, [1700, 1600], [20000], [4096] * 16),
    )
