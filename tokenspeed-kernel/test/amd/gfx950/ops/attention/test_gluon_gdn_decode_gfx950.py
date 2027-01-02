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

"""gfx950 Gluon GDN decode / MTP verify at Qwen3.8 TP2 shapes."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    torch_gdn_recurrence,
)
from utils import (
    assert_no_triton_compile,
    assert_warmup_covers,
    is_cdna4,
    recorded_triton_launches,
)

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention._signature import (  # noqa: E402
    attention_format_signature,
)
from tokenspeed_kernel.ops.attention.gdn import (  # noqa: E402
    GDN_SINGLE_ROUND_REPLAY_DEFAULT_TOKENS,
    GdnRetainedReplay,
    gdn_decode_mtp,
    gdn_decode_step,
    gdn_verify_fuses_output_norm,
)
from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.decode_mtp import (  # noqa: E402
    gluon_gdn_decode_mtp_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.decode_step import (  # noqa: E402
    gluon_gdn_decode_step_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.retained import (  # noqa: E402
    gluon_gdn_decode_mtp_retained_gfx950,
    gluon_gdn_decode_mtp_retained_products_gfx950,
)

DEVICE = "cuda"
# Qwen3.8-Flash-Next per TP2 rank: 8 key heads, 24 value heads, 128-wide heads.
H, HV, D = 8, 24, 128
# The same model at TP1.
H_TP1, HV_TP1 = 16, 48


def _packed_inputs(
    batch: int, tokens: int, seed: int = 0, heads: int = H, value_heads: int = HV
):
    """q/k/v as strided views of one packed conv output, a/b as views of one
    projection row, like the runtime."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    packed = torch.randn(
        batch * tokens, (2 * heads + value_heads) * D, device=DEVICE, generator=gen
    ).bfloat16()
    q, k, v = packed.split((heads * D, heads * D, value_heads * D), dim=-1)
    gates = torch.randn(
        batch, tokens, 2 * value_heads, device=DEVICE, generator=gen
    ).bfloat16()
    return (
        q.view(batch, tokens, heads, D),
        k.view(batch, tokens, heads, D),
        v.view(batch, tokens, value_heads, D),
        gates[..., value_heads:],
        gates[..., :value_heads],
        torch.randn(value_heads, device=DEVICE, generator=gen),
        torch.randn(value_heads, device=DEVICE, generator=gen),
    )


def _reference(q, k, v, a, b, A_log, dt_bias, state):
    """fp64 recurrence; returns outputs [B, T, HV, V] and states [T, B, HV, V, K]."""
    out, states = torch_gdn_recurrence(
        F.normalize(q.double(), dim=-1, eps=1e-6),
        F.normalize(k.double(), dim=-1, eps=1e-6),
        v,
        gdn_gate(a.double(), dt_bias.double(), A_log.double()),
        torch.sigmoid(b.double()),
        state,
        scale=D**-0.5,
        parents=None,
        compute_dtype=torch.float64,
    )
    return out, states.transpose(0, 1)


@pytest.mark.parametrize(
    ("op", "value_head_dim", "expected"),
    [
        ("gdn_decode_step", 128, "gluon_gdn_decode_step_gfx950"),
        ("gdn_decode_step", 256, "gluon_gdn_decode_step_gfx950"),
        ("gdn_decode_step", 272, "gluon_gdn_decode_step_gfx950"),
        ("gdn_decode_step", 136, "triton_gdn_decode_step"),
        ("gdn_decode_mtp", 128, "gluon_gdn_decode_mtp_gfx950"),
        ("gdn_decode_mtp", 256, "gluon_gdn_decode_mtp_gfx950"),
        ("gdn_decode_mtp", 272, "triton_gdn_decode_mtp"),
        ("gdn_decode_mtp", 136, "triton_gdn_decode_mtp"),
    ],
)
def test_value_heads_the_launcher_rejects_select_triton(op, value_head_dim, expected):
    """Value heads outside a launcher's multiples of 16 (up to 256 for the
    verify) route to the Triton solution instead of failing in the gfx950
    launcher."""
    probe = torch.empty(0, dtype=torch.bfloat16, device="meta")
    traits = {
        "head_dim": D,
        "value_head_dim": value_head_dim,
        "state_dtype": torch.bfloat16,
        "padding_safe": False,
        "strided_state": False,
    }
    if op == "gdn_decode_mtp":
        traits.update(verify_tokens=4, tree=False, output_only=False)
    kernel = select_kernel(
        "attention",
        op,
        attention_format_signature(q=probe, k=probe, v=probe),
        traits=traits,
    )
    assert kernel.name == expected


@pytest.mark.parametrize("tokens", range(2, 17))
def test_single_round_replay_is_the_default_where_only_it_has_a_dedicated_verify(
    tokens,
):
    """The windows the runtime keeps on single-round replay are those whose
    retained verify would run the portable kernel while the single-round one
    still has a gfx950 kernel."""
    probe = torch.empty(0, dtype=torch.bfloat16, device="meta")

    def has_gfx950_kernel(op, **traits):
        kernel = select_kernel(
            "attention",
            op,
            attention_format_signature(q=probe, k=probe, v=probe),
            traits={
                "head_dim": D,
                "value_head_dim": 128,
                "state_dtype": torch.float32,
                "verify_tokens": tokens,
                **traits,
            },
        )
        return kernel.name.endswith("_gfx950")

    single_round = has_gfx950_kernel(
        "gdn_decode_mtp",
        padding_safe=False,
        strided_state=False,
        tree=False,
        output_only=False,
    )
    retained = has_gfx950_kernel(
        "gdn_decode_mtp_retained", dense_chain_rows=True, supported_gate_params=True
    )
    default = tokens in GDN_SINGLE_ROUND_REPLAY_DEFAULT_TOKENS
    assert default == (single_round and not retained)


def test_decode_step_bf16_pool_far_rows():
    """TP1 decode on a BF16 pool with rows past 2^31 elements: the row offset
    is computed in int64, a negative read row starts from a zero state, the
    state goes to the write rows, and a negative write row is skipped."""
    batch, row_elements = 4, HV_TP1 * D * D
    rows = (2**31) // row_elements + 4
    pool = torch.zeros(rows, HV_TP1, D, D, device=DEVICE, dtype=torch.bfloat16)
    gen = torch.Generator(device=DEVICE).manual_seed(21)
    reads = torch.tensor([rows - 1, -1, rows - 4, 0], device=DEVICE, dtype=torch.int32)
    writes = torch.tensor([rows - 2, rows - 3, -1, 1], device=DEVICE, dtype=torch.int32)
    live = reads >= 0
    pool[reads[live].long()] = (
        torch.randn(int(live.sum()), HV_TP1, D, D, device=DEVICE, generator=gen) * 0.3
    ).bfloat16()
    initial = pool[reads.clamp(min=0).long()].double()
    initial[~live] = 0
    read_rows = pool[reads[live].long()].clone()
    q, k, v, a, b, A_log, dt_bias = _packed_inputs(
        batch, 1, seed=22, heads=H_TP1, value_heads=HV_TP1
    )
    out = gdn_decode_step(
        q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        initial_state=pool, initial_state_indices=reads,
        output_state_indices=writes,
        num_householder=1,
        decay_lower_bound=None,
    )  # fmt: skip
    expected, states = _reference(q, k, v, a, b, A_log, dt_bias, initial)
    torch.testing.assert_close(out.double(), expected, rtol=4e-3, atol=2e-5)
    for n in (0, 1, 3):
        torch.testing.assert_close(
            pool[int(writes[n])].double(), states[0, n], rtol=8e-3, atol=1e-4
        )
    # Read rows are not written (request 2's write row is skipped).
    assert torch.equal(pool[reads[live].long()], read_rows)


@pytest.mark.parametrize("tokens", [4, 8])
def test_verify_reads_committed_pool_and_stages_scratch(tokens):
    """The runtime's verify: read committed rows in place, write T scratch rows
    (T = 8 runs one (t, i) pair per lane over the FP32 pool's four waves)."""
    batch = 16
    q, k, v, a, b, A_log, dt_bias = _packed_inputs(batch, tokens)
    pool = torch.randn(40, HV, D, D, device=DEVICE) * 0.05
    committed = pool.clone()
    scratch = torch.zeros(batch * (tokens + 1), HV, D, D, device=DEVICE)
    reads = torch.randperm(39, device=DEVICE)[:batch].int() + 1
    rows = (torch.arange(batch, device=DEVICE, dtype=torch.int32) * (tokens + 1))[
        :, None
    ] + torch.arange(1, tokens + 1, device=DEVICE, dtype=torch.int32)
    out = gdn_decode_mtp(
        q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        initial_state=pool, initial_state_indices=reads,
        disable_state_update=False, output_state_indices=rows,
        output_state=scratch, tree_ancestors=None,

              pending_replay=None,
              num_householder=1,
              decay_lower_bound=None,
          )  # fmt: skip
    expected, states = _reference(q, k, v, a, b, A_log, dt_bias, pool[reads.long()])
    # BF16 output rounding is 2^-9 relative; the FP32 math stays far below it.
    torch.testing.assert_close(out.double(), expected, rtol=4e-3, atol=2e-5)
    for t in range(tokens):
        torch.testing.assert_close(
            scratch[rows[:, t].long()].double(), states[t], rtol=1e-4, atol=2e-5
        )
    # Only the T step rows are written: each request's leading row stays zero.
    assert not scratch[:: tokens + 1].any()
    assert torch.equal(pool, committed)


def test_decode_and_verify_compile_once_across_batch_sizes():
    """Batch size and request rows are runtime values: no per-batch compiles."""
    pool = torch.randn(80, HV, D, D, device=DEVICE) * 0.05
    scratch = torch.zeros(80, HV, D, D, device=DEVICE)

    def run(batch: int) -> None:
        reads = torch.arange(batch, device=DEVICE, dtype=torch.int32)
        q, k, v, a, b, A_log, dt_bias = _packed_inputs(batch, 1)
        gdn_decode_step(
            q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            initial_state=pool, initial_state_indices=reads,
            output_state_indices=reads + 40,
            num_householder=1,
            decay_lower_bound=None,
        )  # fmt: skip
        q, k, v, a, b, A_log, dt_bias = _packed_inputs(batch, 4)
        rows = torch.arange(batch * 4, device=DEVICE, dtype=torch.int32).view(batch, 4)
        gdn_decode_mtp(
            q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            initial_state=pool, initial_state_indices=reads,
            disable_state_update=False, output_state_indices=rows,
            output_state=scratch, tree_ancestors=None,

            pending_replay=None,
            num_householder=1,
            decay_lower_bound=None,
        )  # fmt: skip
        gdn_decode_mtp(
            q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            initial_state=pool, initial_state_indices=reads,
            disable_state_update=True, tree_ancestors=None,

            pending_replay=None,
            num_householder=1,
            decay_lower_bound=None,
        )  # fmt: skip

    run(1)
    run(16)
    with assert_no_triton_compile(
        gluon_gdn_decode_step_gfx950, gluon_gdn_decode_mtp_gfx950
    ):
        for batch in (2, 3, 5, 8, 13, 17):
            run(batch)


@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8])
def test_output_only_verify_reads_pool(tokens, pool_dtype):
    """ReplaySSM verify at TP1: BF16 or FP32 pool (one wave or four per
    head) read in place, outputs only.

    Outputs must match an fp64 recurrence to BF16 rounding; a negative read
    row starts from a zero state, and the pool is left untouched.
    """
    batch = 6
    q, k, v, a, b, A_log, dt_bias = _packed_inputs(
        batch, tokens, seed=tokens, heads=H_TP1, value_heads=HV_TP1
    )
    gen = torch.Generator(device=DEVICE).manual_seed(100 + tokens)
    pool = (torch.randn(9, HV_TP1, D, D, device=DEVICE, generator=gen) * 0.3).to(
        pool_dtype
    )
    committed = pool.clone()
    reads = torch.tensor([3, -1, 0, 8, 5, 1], device=DEVICE, dtype=torch.int32)
    out = gdn_decode_mtp(
        q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        initial_state=pool, initial_state_indices=reads,
        disable_state_update=True, tree_ancestors=None, pending_replay=None,
        num_householder=1,
        decay_lower_bound=None,
    )  # fmt: skip
    initial = pool[reads.clamp(min=0).long()].double()
    initial[reads < 0] = 0
    expected, _ = _reference(q, k, v, a, b, A_log, dt_bias, initial)
    # BF16 output rounding is 2^-9 relative; the FP32 math stays far below it.
    torch.testing.assert_close(out.double(), expected, rtol=4e-3, atol=2e-5)
    assert torch.equal(pool, committed)


@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, torch.float32])
def test_output_only_verify_without_qk_l2norm(pool_dtype):
    """T = 8 verify with the q/k L2 norm off, on the BF16 pool's one-wave and
    the FP32 pool's four-wave layout: the unit key and query scales of the
    T x T algebra must match an fp64 recurrence of the raw rows."""
    batch, tokens = 3, 8
    q, k, v, a, b, A_log, dt_bias = _packed_inputs(
        batch, tokens, seed=21, heads=H_TP1, value_heads=HV_TP1
    )
    # Unit-norm-sized rows keep the delta rule stable without the L2 norm.
    q, k = (q.float() * D**-0.5).bfloat16(), (k.float() * D**-0.5).bfloat16()
    gen = torch.Generator(device=DEVICE).manual_seed(22)
    pool = (torch.randn(4, HV_TP1, D, D, device=DEVICE, generator=gen) * 0.3).to(
        pool_dtype
    )
    reads = torch.tensor([2, 0, 3], device=DEVICE, dtype=torch.int32)
    out = gdn_decode_mtp(
        q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        initial_state=pool, initial_state_indices=reads, use_qk_l2norm=False,
        disable_state_update=True, tree_ancestors=None, pending_replay=None,
        num_householder=1,
        decay_lower_bound=None,
    )  # fmt: skip
    expected, _ = torch_gdn_recurrence(
        q.double(),
        k.double(),
        v,
        gdn_gate(a.double(), dt_bias.double(), A_log.double()),
        torch.sigmoid(b.double()),
        pool[reads.long()].double(),
        scale=D**-0.5,
        parents=None,
        compute_dtype=torch.float64,
    )
    torch.testing.assert_close(out.double(), expected, rtol=4e-3, atol=2e-5)


def test_output_only_verify_far_pool_rows():
    """Pool rows past 2^31 elements: the row offset is computed in int64."""
    tokens, row_elements = 4, HV * D * D
    rows = (2**31) // row_elements + 3
    pool = torch.empty(rows, HV, D, D, device=DEVICE, dtype=torch.bfloat16)
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    reads = torch.tensor([rows - 1, rows - 3], device=DEVICE, dtype=torch.int32)
    pool[reads.long()] = (
        torch.randn(2, HV, D, D, device=DEVICE, generator=gen) * 0.3
    ).bfloat16()
    q, k, v, a, b, A_log, dt_bias = _packed_inputs(2, tokens, seed=11)
    out = gdn_decode_mtp(
        q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        initial_state=pool, initial_state_indices=reads,
        disable_state_update=True, tree_ancestors=None, pending_replay=None,
        num_householder=1,
        decay_lower_bound=None,
    )  # fmt: skip
    expected, _ = _reference(q, k, v, a, b, A_log, dt_bias, pool[reads.long()].double())
    torch.testing.assert_close(out.double(), expected, rtol=4e-3, atol=2e-5)


def test_verify_compiles_once_per_token_bucket():
    """T is a runtime value within its power-of-2 bucket (3 and 4 share one)."""
    pool = (torch.randn(8, HV, D, D, device=DEVICE) * 0.05).bfloat16()

    def run(batch: int, tokens: int) -> None:
        q, k, v, a, b, A_log, dt_bias = _packed_inputs(batch, tokens)
        gdn_decode_mtp(
            q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            initial_state=pool,
            initial_state_indices=torch.arange(
                batch, device=DEVICE, dtype=torch.int32
            ),
            disable_state_update=True, tree_ancestors=None, pending_replay=None,
            num_householder=1,
            decay_lower_bound=None,
        )  # fmt: skip

    run(1, 4)
    with assert_no_triton_compile(gluon_gdn_decode_mtp_gfx950):
        for batch, tokens in ((2, 3), (7, 4), (5, 3)):
            run(batch, tokens)


def test_output_only_verify_fuses_gated_output_norm():
    """The verify applies rmsnorm(o) * w * sigmoid(z) per head, z a strided view."""
    batch, tokens, eps = 5, 4, 1e-6
    q, k, v, a, b, A_log, dt_bias = _packed_inputs(
        batch, tokens, seed=3, heads=H_TP1, value_heads=HV_TP1
    )
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    pool = (
        torch.randn(batch, HV_TP1, D, D, device=DEVICE, generator=gen) * 0.3
    ).bfloat16()
    reads = torch.tensor([2, 0, -1, 4, 1], device=DEVICE, dtype=torch.int32)
    # The gate is a column view of a wider projection row, like z.
    projection = torch.randn(
        batch * tokens, 2 * HV_TP1 * D, device=DEVICE, generator=gen
    ).bfloat16()
    gate = projection[:, HV_TP1 * D :]
    weight = (1 + 0.1 * torch.randn(D, device=DEVICE, generator=gen)).bfloat16()
    assert gdn_verify_fuses_output_norm(
        torch.bfloat16,
        state_dtype=torch.bfloat16,
        traits={
            "head_dim": D,
            "value_head_dim": D,
            "strided_state": False,
            "verify_tokens": tokens,
            "tree": False,
            "output_only": True,
        },
        solution=None,
    )
    out = gdn_decode_mtp(
        q=q, k=k, v=v, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        initial_state=pool, initial_state_indices=reads,
        disable_state_update=True, tree_ancestors=None, pending_replay=None,
        output_norm=KdaOutputNorm(gate, weight, eps),
        num_householder=1,
        decay_lower_bound=None,
    )  # fmt: skip
    initial = pool[reads.clamp(min=0).long()].double()
    initial[reads < 0] = 0
    raw, _ = _reference(q, k, v, a, b, A_log, dt_bias, initial)
    expected = (
        raw
        * torch.rsqrt(raw.square().mean(-1, keepdim=True) + eps)
        * weight.double()
        * torch.sigmoid(gate.double()).view(batch, tokens, HV_TP1, D)
    )
    torch.testing.assert_close(out.double(), expected, rtol=4e-3, atol=2e-4)


def _retained_inputs(batch, tokens, state_dtype, dim, capacity, normalize):
    heads, value_heads = 2, 6
    width = heads * D + value_heads * (dim + 1)
    gen = torch.Generator(device=DEVICE).manual_seed(791)
    state = torch.randn(6, value_heads, dim, D, device=DEVICE, generator=gen)
    pages = torch.arange(2 * batch, device=DEVICE).remainder_(3)[1::2]
    slots = torch.arange(batch, 0, -1, device=DEVICE)
    previous = torch.arange(batch, 2 * batch, device=DEVICE, dtype=torch.int32)
    lengths = torch.zeros(2, batch, device=DEVICE, dtype=torch.int32)
    lengths[1, ::8] = capacity - tokens
    lengths[1, 5::8] = min(16, capacity - tokens)
    lengths[1, 6::8] = min(17, capacity - tokens)
    previous[1::8] = -1
    # Both reserved slots and negative pages must mask stale history indices.
    slots[2::8] = 0
    pages[3::8] = -1
    slots[4::8] = batch + 1
    for row in (2, 3, 4):
        previous[row::8] = torch.iinfo(previous.dtype).max
    records = torch.randn(batch + 2, capacity, width, device=DEVICE, generator=gen)
    records.mul_(0.02)
    records[..., -value_heads:] = -records[..., -value_heads:].abs()
    records[:, -tokens:] = torch.nan
    records[0] = records[-1] = torch.nan

    q, k, v, a, b, A_log, dt_bias = _packed_inputs(
        batch, tokens, heads=heads, value_heads=value_heads
    )
    if dim != D:
        k = k.contiguous()
        v = v[..., :dim].contiguous()
    if tokens == 1:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if state_dtype == torch.float16:
        q, k, v = q.half(), k.half(), v.half()
    A_log[0] = 12.0
    return dict(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=state.to(state_dtype)[::2],
        initial_state_indices=pages,
        scale=-0.25,
        use_qk_l2norm=normalize,
        tree_ancestors=None,
        num_householder=1,
        decay_lower_bound=None,
        pending_replay=GdnRetainedReplay(records, slots, previous, lengths),
    )


@pytest.mark.parametrize(
    "state_dtype,dim,capacity,normalize,first_batch,shared",
    [
        (torch.bfloat16, 128, 16, True, 1, False),
        (torch.float32, 31, 40, False, 1, False),
        (torch.float16, 24, 12, True, 1, False),
        (torch.bfloat16, 128, 16, True, 96, True),
        (torch.float32, 47, 40, False, 256, True),
    ],
)
def test_retained_verify_matches_chunked_outputs_and_records(
    state_dtype, dim, capacity, normalize, first_batch, shared
):
    def check(batch, tokens):
        inputs = _retained_inputs(batch, tokens, state_dtype, dim, capacity, normalize)
        state = inputs["initial_state"]
        original = state.clone()
        replay = inputs["pending_replay"]
        reference = replace(replay, records=replay.records.clone())
        with recorded_triton_launches() as launches:
            actual = gdn_decode_mtp(**inputs)
        assert "gluon_gdn_decode_mtp_retained_gfx950" in launches
        assert ("gluon_gdn_decode_mtp_retained_products_gfx950" in launches) == shared
        inputs["initial_state_indices"] = inputs["initial_state_indices"].contiguous()
        inputs["pending_replay"] = reference
        expected = gdn_decode_mtp(**inputs, solution="triton")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            replay.records, reference.records, atol=0, rtol=0, equal_nan=True
        )
        torch.testing.assert_close(state, original, atol=0, rtol=0)

    check(first_batch, 4)
    with assert_no_triton_compile(
        gluon_gdn_decode_mtp_retained_gfx950,
        gluon_gdn_decode_mtp_retained_products_gfx950,
    ):
        check(first_batch + 3, 3)
        check(first_batch + 1, 2)
        check(first_batch, 1)


@pytest.mark.parametrize(
    "warm_batch,later_batch,normalize", [(1, 96, False), (96, 1, True)]
)
def test_retained_warmup_compiles_the_other_schedule(
    warm_batch, later_batch, normalize
):
    # BF16 keeps both schedules bitwise equal to the Triton verifier; with
    # FP16 inputs a few outputs round one unit apart on either schedule.
    products = "gluon_gdn_decode_mtp_retained_products_gfx950"

    def warm():
        inputs = _retained_inputs(warm_batch, 4, torch.bfloat16, D, 40, normalize)
        with kernel_warmup(enabled=True), recorded_triton_launches() as launches:
            gdn_decode_mtp(**inputs)
        # Warmup compiles the other schedule without launching it.
        assert (products in launches) == (warm_batch > later_batch)

    def run(batch):
        inputs = _retained_inputs(batch, 4, torch.bfloat16, D, 40, normalize)
        replay = inputs["pending_replay"]
        reference = replace(replay, records=replay.records.clone())
        with recorded_triton_launches() as launches:
            actual = gdn_decode_mtp(**inputs)
        assert (products in launches) == (batch > warm_batch)
        inputs["initial_state_indices"] = inputs["initial_state_indices"].contiguous()
        inputs["pending_replay"] = reference
        expected = gdn_decode_mtp(**inputs, solution="triton")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            replay.records, reference.records, atol=0, rtol=0, equal_nan=True
        )

    assert_warmup_covers(
        (
            gluon_gdn_decode_mtp_retained_gfx950,
            gluon_gdn_decode_mtp_retained_products_gfx950,
        ),
        warm,
        run,
        (later_batch,),
    )


def test_retained_products_far_slot():
    inputs = _retained_inputs(96, 4, torch.bfloat16, D, 16, True)
    replay = inputs["pending_replay"]
    start = 2**31 // replay.records.stride(0) + 1
    count = start + replay.records.shape[0]
    if torch.cuda.mem_get_info()[0] < count * replay.records.stride(0) * 4 + 2**26:
        pytest.skip("requires room for a record offset above 2**31 FP32 elements")
    far = replay.records.new_empty((count, *replay.records.shape[1:]))
    far[start:].copy_(replay.records)
    expected = gdn_decode_mtp(**inputs)
    inputs["pending_replay"] = replace(
        replay,
        records=far,
        slots=torch.where(replay.slots == 0, 0, start + replay.slots),
    )
    with recorded_triton_launches() as launches:
        actual = gdn_decode_mtp(**inputs)
    assert "gluon_gdn_decode_mtp_retained_products_gfx950" in launches
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        far[start:], replay.records, atol=0, rtol=0, equal_nan=True
    )


def _check_retained_scratch():
    # On ROCm a private pool stands in for the persistent input region.
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        inputs = _retained_inputs(96, 4, torch.bfloat16, D, 16, True)
    replay = inputs["pending_replay"]
    with recorded_triton_launches() as launches:
        expected = gdn_decode_mtp(**inputs).cpu()
    assert "gluon_gdn_decode_mtp_retained_products_gfx950" in launches
    records = replay.records.cpu()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = gdn_decode_mtp(**inputs)
    addresses = replay.records.data_ptr(), output.data_ptr()
    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0
        assert (replay.records.data_ptr(), output.data_ptr()) == addresses
        torch.testing.assert_close(
            gdn_decode_mtp(**inputs).cpu(), expected, atol=0, rtol=0
        )
        replay.records[:, -4:] = torch.nan
        output.fill_(torch.nan)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(
            replay.records.cpu(), records, atol=0, rtol=0, equal_nan=True
        )


def test_retained_scratch_releases_between_replays():
    # Isolate ordinary allocations from other tests in the same process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from amd.gfx950.ops.attention.test_gluon_gdn_decode_gfx950 "
            "import _check_retained_scratch; _check_retained_scratch()",
        ],
        cwd=Path(__file__).resolve().parents[4],
        check=True,
        timeout=600,
    )
