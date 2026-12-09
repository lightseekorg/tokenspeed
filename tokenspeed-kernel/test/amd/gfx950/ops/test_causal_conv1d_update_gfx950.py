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

"""The gfx950 chain causal conv1d update against the portable Triton leaf.

The Gluon kernel moves the same data through different instructions, so its
outputs and state rows must equal the portable leaf's bit for bit.
"""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.conv import BankedConvReplayPayload, causal_conv1d_update
from tokenspeed_kernel.ops.conv.triton import triton_causal_conv1d_update
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

DEVICE = "cuda"
BF16 = torch.bfloat16
HEADS = 32


def _problem(batch, seqlen, dim, *, pool_rows=None, seed=0):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=BF16, generator=gen)

    rows = pool_rows or batch * (seqlen + 1) + 3
    projection = randn(batch * seqlen, dim + 2 * HEADS + 64)
    x = projection[:, :dim].view(batch, seqlen, dim).transpose(1, 2)
    weight = randn(dim, 4) * 0.5
    bias = randn(dim)
    state = randn(rows, dim, 3)
    read = (torch.arange(batch, device=DEVICE, dtype=torch.int32) * (seqlen + 1)) + 1
    out_rows = (
        torch.arange(batch, device=DEVICE, dtype=torch.int32)[:, None] * (seqlen + 1)
        + 2
        + torch.arange(seqlen, device=DEVICE, dtype=torch.int32)[None]
    )
    a, b = randn(batch * seqlen, HEADS), randn(batch * seqlen, HEADS)
    return x, weight, bias, state, read, out_rows, a, b


def _payload(batch, seqlen, dim):
    # k/v channels from the first quarter on, then the two gate blocks.
    width = dim - dim // 4 + 2 * HEADS
    return torch.zeros(batch * seqlen, width, device=DEVICE, dtype=BF16)


def _run(fn, x, weight, bias, state, read, out_rows, a, b, *, payload, activation):
    state = state.clone()
    rows = torch.empty_like(x)
    pay = None if payload is None else payload.clone()
    replay = None if pay is None else (pay, a, b)
    result = fn(
        x,
        state,
        weight,
        bias,
        activation,
        conv_state_indices=read,
        output_state_indices=out_rows,
        parent_indices=None,
        out=rows,
        replay_payload=replay,
    )
    return result, state, pay


@pytest.mark.parametrize("batch", [1, 33, 64])
@pytest.mark.parametrize("dim", [8192, 8192 + 64, 520])
@pytest.mark.parametrize("with_payload,with_bias", [(False, False), (True, True)])
def test_chain_verify_matches_portable_leaf(batch, dim, with_payload, with_bias):
    seqlen = 4
    x, weight, bias, state, read, out_rows, a, b = _problem(batch, seqlen, dim)
    bias = bias if with_bias else None
    payload = _payload(batch, seqlen, dim) if with_payload else None
    args = (x, weight, bias, state, read, out_rows, a, b)
    got = _run(causal_conv1d_update, *args, payload=payload, activation="silu")
    ref = _run(triton_causal_conv1d_update, *args, payload=payload, activation="silu")
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)
    if with_payload:
        torch.testing.assert_close(got[2], ref[2], rtol=0, atol=0)


def _selected(x, weight, state, read, out_rows, validate_data=False):
    from tokenspeed_kernel.ops.conv import _state_layout, _window_update_traits

    return select_kernel(
        "conv",
        "causal_conv1d_update",
        format_signature(x=dense_tensor_format(x.dtype)),
        traits={
            "width": 4,
            "tree": False,
            "state_layout": _state_layout(state, weight),
            "validate_data": validate_data,
            **_window_update_traits(
                x,
                state,
                weight,
                None,
                None,
                read,
                None,
                None,
                out_rows,
                None,
                None,
                None,
            ),
        },
    ).name


def test_dispatch_selects_the_gluon_leaf_only_for_its_layout():
    x, weight, _, state, read, out_rows, _, _ = _problem(8, 4, 8192)
    assert _selected(x, weight, state, read, out_rows) == (
        "gluon_causal_conv1d_update_gfx950"
    )
    # The Gluon leaf does not check the indices: a validating call runs the
    # portable leaf.
    assert _selected(x, weight, state, read, out_rows, validate_data=True) == (
        "triton_causal_conv1d_update"
    )
    # A channel count that is not a multiple of 8, a token-major x and a state
    # row wider than the window stay on the portable leaf.
    x2, w2, _, s2, r2, o2, _, _ = _problem(8, 4, 8196)
    assert _selected(x2, w2, s2, r2, o2) == "triton_causal_conv1d_update"
    token_major = x.contiguous()
    assert _selected(token_major, weight, state, read, out_rows) == (
        "triton_causal_conv1d_update"
    )
    wide_state = torch.zeros(state.shape[0], 8192, 4, device=DEVICE, dtype=BF16)
    assert _selected(x, weight, wide_state, read, out_rows) == (
        "triton_causal_conv1d_update"
    )


@pytest.mark.parametrize("batch,activation", [(1, "silu"), (64, "silu"), (8, None)])
def test_single_token_in_place_decode(batch, activation):
    dim = 8192
    x, weight, bias, state, read, out_rows, _, _ = _problem(batch, 1, dim)
    x2 = x[:, :, 0].contiguous()
    out_rows = out_rows[:, :1].contiguous()

    def run(fn):
        s = state.clone()
        xin = x2.clone()
        result = fn(
            xin,
            s,
            weight,
            bias,
            activation,
            conv_state_indices=read,
            output_state_indices=out_rows,
            parent_indices=None,
        )
        return result, s

    got, ref = run(causal_conv1d_update), run(triton_causal_conv1d_update)
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)


def test_padded_rows_are_skipped():
    batch, seqlen, dim = 8, 4, 8192
    x, weight, bias, state, read, out_rows, a, b = _problem(batch, seqlen, dim)
    read[2] = -1
    out_rows[5, 1] = -1
    out_rows[6] = -1
    payload = _payload(batch, seqlen, dim)
    args = (x, weight, bias, state, read, out_rows, a, b)
    got = _run(causal_conv1d_update, *args, payload=payload, activation="silu")
    ref = _run(triton_causal_conv1d_update, *args, payload=payload, activation="silu")
    # The pad row's output is unwritten in both; compare the written rows only.
    live = torch.ones(batch, dtype=torch.bool, device=DEVICE)
    live[2] = False
    torch.testing.assert_close(got[0][live], ref[0][live], rtol=0, atol=0)
    torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)
    torch.testing.assert_close(got[2], ref[2], rtol=0, atol=0)


def test_matches_fp32_reference():
    batch, seqlen, dim = 16, 4, 8192
    x, weight, bias, state, read, out_rows, a, b = _problem(batch, seqlen, dim)
    got, new_state, _ = _run(
        causal_conv1d_update,
        x,
        weight,
        bias,
        state,
        read,
        out_rows,
        a,
        b,
        payload=None,
        activation="silu",
    )
    ext = torch.cat([state[read.long()], x], dim=2).float()  # [B, dim, 3 + T]
    ref = torch.empty(batch, dim, seqlen, device=DEVICE)
    for t in range(seqlen):
        acc = bias.float()[None].expand(batch, dim).clone()
        for j in range(4):
            # The kernel rounds each product to bfloat16 first.
            acc += (ext[:, :, t + j].to(BF16) * weight[:, j]).float()
        ref[:, :, t] = acc * torch.sigmoid(acc)
    torch.testing.assert_close(got.float(), ref, rtol=2**-7, atol=2**-6)
    window = new_state[out_rows[:, 2].long()]
    torch.testing.assert_close(window.float(), ext[:, :, 3:6], rtol=0, atol=0)


@pytest.mark.parametrize("vec", [2, 4, 8])
def test_lane_widths_agree(vec):
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_update import (
        launch_gluon_causal_conv1d_update_gfx950 as launch,
    )

    batch, seqlen, dim = 9, 4, 8192 + 512
    x, weight, bias, state, read, out_rows, a, b = _problem(batch, seqlen, dim)
    ref = _run(
        triton_causal_conv1d_update,
        x,
        weight,
        bias,
        state,
        read,
        out_rows,
        a,
        b,
        payload=None,
        activation="silu",
    )
    s = state.clone()
    rows = torch.empty_like(x)
    launch(
        x,
        s,
        weight,
        bias,
        True,
        read,
        out_rows,
        rows,
        None,
        None,
        None,
        None,
        0,
        0,
        -1,
        1,
        vec,
        warm_variants=False,
    )
    torch.testing.assert_close(rows, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(s, ref[1], rtol=0, atol=0)


def test_pool_offsets_past_int32_and_banked_payload():
    # 2**31 + elements of state before the rows used: slot offsets exceed int32.
    dim, seqlen, batch = 8192, 4, 3
    row_elems = dim * 3
    far = 2**31 // row_elems + 10
    x, weight, bias, small_state, read, out_rows, a, b = _problem(batch, seqlen, dim)
    state = torch.empty(far + 20, dim, 3, device=DEVICE, dtype=BF16)
    read = torch.tensor([far, far + 1, far + 2], device=DEVICE, dtype=torch.int32)
    out_rows = (
        far + 3 + torch.arange(batch * seqlen, device=DEVICE, dtype=torch.int32)
    ).view(batch, seqlen)
    for rows in (read, out_rows.flatten()):
        state[rows.long()] = torch.randn(
            rows.numel(), dim, 3, device=DEVICE, dtype=BF16
        )
    bank_stride = 2**31 + 128
    width = dim - dim // 4 + 2 * HEADS
    backing = torch.empty(
        bank_stride + batch * seqlen * width, device=DEVICE, dtype=BF16
    )
    bank_one = backing[bank_stride:].view(batch * seqlen, width)
    bank_one.zero_()
    bank_zero = backing[: batch * seqlen * width].view(batch * seqlen, width)
    bank_zero.fill_(float("nan"))
    bank = BankedConvReplayPayload(
        bank_zero, a, b, torch.ones(1, device=DEVICE, dtype=torch.int32), bank_stride
    )
    ref_pay = torch.zeros_like(bank_one)
    ref_full = state[far : far + 3 + batch * seqlen].clone()
    rows_got = torch.empty_like(x)
    causal_conv1d_update(
        x,
        state,
        weight,
        bias,
        "silu",
        conv_state_indices=read,
        output_state_indices=out_rows,
        parent_indices=None,
        out=rows_got,
        replay_payload=bank,
    )
    ref_rows = torch.empty_like(x)
    triton_causal_conv1d_update(
        x,
        ref_full,
        weight,
        bias,
        "silu",
        conv_state_indices=torch.arange(3, device=DEVICE, dtype=torch.int32),
        output_state_indices=(
            3 + torch.arange(batch * seqlen, device=DEVICE, dtype=torch.int32)
        ).view(batch, seqlen),
        parent_indices=None,
        out=ref_rows,
        replay_payload=(ref_pay, a, b),
    )
    torch.testing.assert_close(rows_got, ref_rows, rtol=0, atol=0)
    torch.testing.assert_close(
        state[far + 3 : far + 3 + batch * seqlen], ref_full[3:], rtol=0, atol=0
    )
    torch.testing.assert_close(bank_one, ref_pay, rtol=0, atol=0)
    assert torch.isnan(bank_zero).all().item()


def test_batch_size_does_not_recompile():
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_update import (
        gluon_causal_conv1d_update_gfx950,
    )

    def run(batch):
        x, weight, bias, state, read, out_rows, a, b = _problem(
            batch, 4, 8192, pool_rows=600
        )
        _run(
            causal_conv1d_update,
            x,
            weight,
            bias,
            state,
            read,
            out_rows,
            a,
            b,
            payload=_payload(batch, 4, 8192),
            activation="silu",
        )

    # Batches up to 32 launch two channels a lane (dim 8192), larger ones four.
    run(8)
    run(64)
    with assert_no_triton_compile(gluon_causal_conv1d_update_gfx950):
        for batch in (2, 16, 33, 64, 7, 32, 1):
            run(batch)


def test_warmup_compiles_the_other_lane_width():
    from tokenspeed_kernel.ops.tuning import kernel_warmup
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_update import (
        gluon_causal_conv1d_update_gfx950,
    )

    # A signature no other test launches (5 tokens), warmed at a small batch.
    def run(batch):
        x, weight, bias, state, read, out_rows, a, b = _problem(batch, 5, 8192)
        return _run(
            causal_conv1d_update,
            x,
            weight,
            bias,
            state,
            read,
            out_rows,
            a,
            b,
            payload=None,
            activation="silu",
        ), _run(
            triton_causal_conv1d_update,
            x,
            weight,
            bias,
            state,
            read,
            out_rows,
            a,
            b,
            payload=None,
            activation="silu",
        )

    with kernel_warmup(enabled=True):
        run(2)
    with assert_no_triton_compile(gluon_causal_conv1d_update_gfx950):
        got, ref = run(48)
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch,dim,channels",
    [(32, 8192, 2), (33, 8192, 4), (64, 8192, 4), (64, 4096, 2), (4096, 64, 4)],
)
def test_lane_width_follows_the_program_count(batch, dim, channels):
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_update import (
        causal_conv1d_update_lane_channels,
    )

    assert causal_conv1d_update_lane_channels(batch, dim) == channels
