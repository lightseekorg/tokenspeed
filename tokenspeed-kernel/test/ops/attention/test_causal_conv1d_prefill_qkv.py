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

"""The prefill convolution writing q, k and v rows equals conv plus split."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn._triton.causal_conv1d_metadata import (
    build_causal_conv1d_prefill_metadata,
)
from tokenspeed_kernel.ops.attention.gdn._triton.l2norm import l2norm_fwd
from tokenspeed_kernel.ops.attention.gdn._triton.qkv_split import (
    fused_qkv_split_gdn_prefill,
)
from tokenspeed_kernel.ops.conv import (
    causal_conv1d_fn,
    causal_conv1d_qkv_fn,
    causal_conv1d_qkv_l2norm_supported,
)
from tokenspeed_kernel.ops.conv import cute_dsl as conv_cute_dsl
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import NoKernelFoundError, kernel_override
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
_cute = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_nvidia
    or current_platform().arch_version.major < 9,
    reason="the CuTe DSL convolution needs an NVIDIA GPU from Hopper on",
)
_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_amd
    or current_platform().arch_version != ArchVersion(9, 5),
    reason="the row-load convolution is selected on gfx950",
)

HEAD = 128
_cute_l2norm = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform().is_blackwell,
    reason="the CuTe DSL convolution folds the q/k L2 norm on Blackwell",
)


def _inputs(lengths, key_heads, value_heads, row_pad, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    key_dim, value_dim = key_heads * HEAD, value_heads * HEAD
    dim = 2 * key_dim + value_dim
    tokens = sum(lengths)
    # A column slice of a wider projection, as the model passes it.
    rows = torch.randn(tokens, dim + row_pad, device="cuda", generator=gen)
    x = rows.to(torch.bfloat16)[:, :dim].transpose(0, 1)
    weight = (torch.randn(dim, 4, device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    boundaries = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()],
        dtype=torch.int32,
        device="cuda",
    )
    metadata = build_causal_conv1d_prefill_metadata(
        boundaries, torch.tensor(lengths), 8
    )
    slots = torch.arange(len(lengths), dtype=torch.int32, device="cuda") * 2 + 1
    states = torch.randn(2 * len(lengths) + 2, dim, 3, device="cuda", generator=gen).to(
        torch.bfloat16
    )
    return x, weight, boundaries, metadata, slots, states, key_dim


@pytest.mark.parametrize(
    "lengths,initial",
    [
        ([8192], [True]),
        ([848], [False]),
        ([5000, 3, 1, 2, 3189], [True, False, True, True, False]),
        ([1, 2], [True, True]),
    ],
)
@pytest.mark.parametrize("key_heads,value_heads", [(12, 12), (2, 4), (4, 2)])
@pytest.mark.parametrize("activation", ["silu", None])
def test_qkv_conv_matches_conv_then_split(
    lengths, initial, key_heads, value_heads, activation
):
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        lengths, key_heads, value_heads, row_pad=1680
    )
    has_initial = torch.tensor(initial, device="cuda")
    ref_states, qkv_states = states.clone(), states.clone()
    packed = causal_conv1d_fn(
        x,
        weight,
        None,
        conv_states=ref_states,
        query_start_loc=boundaries,
        cache_indices=slots,
        has_initial_state=has_initial,
        activation=activation,
        prefill_metadata=metadata,
    ).transpose(0, 1)
    expected = fused_qkv_split_gdn_prefill(
        packed, key_heads, key_heads, value_heads, HEAD, HEAD, HEAD
    )
    actual = causal_conv1d_qkv_fn(
        x,
        weight,
        None,
        conv_states=qkv_states,
        query_start_loc=boundaries,
        cache_indices=slots,
        has_initial_state=has_initial,
        activation=activation,
        prefill_metadata=metadata,
        key_dim=key_dim,
        l2norm_head_dim=None,
    )
    for rows, ref in zip(actual, expected, strict=True):
        assert rows.is_contiguous()
        assert torch.equal(rows, ref.view(rows.shape))
    assert torch.equal(qkv_states, ref_states)


@pytest.mark.parametrize("key_heads,value_heads", [(1, 2), (3, 3)])
def test_qkv_conv_rejects_widths_off_the_channel_block(key_heads, value_heads):
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [16], key_heads, value_heads, row_pad=0
    )
    with pytest.raises(ValueError, match="multiples"):
        causal_conv1d_qkv_fn(
            x,
            weight,
            None,
            conv_states=states,
            query_start_loc=boundaries,
            cache_indices=slots,
            has_initial_state=torch.ones(1, dtype=torch.bool, device="cuda"),
            prefill_metadata=metadata,
            key_dim=key_dim,
            l2norm_head_dim=None,
        )


def _qkv(
    x,
    weight,
    states,
    boundaries,
    slots,
    initial,
    metadata,
    key_dim,
    l2norm_head_dim,
    activation="silu",
):
    return causal_conv1d_qkv_fn(
        x,
        weight,
        None,
        conv_states=states,
        query_start_loc=boundaries,
        cache_indices=slots,
        has_initial_state=torch.tensor(initial, device="cuda"),
        activation=activation,
        prefill_metadata=metadata,
        key_dim=key_dim,
        l2norm_head_dim=l2norm_head_dim,
    )


def _l2norm_heads(rows):
    return l2norm_fwd(rows.view(rows.shape[0], -1, HEAD)).view(rows.shape)


_L2NORM = [None, pytest.param(HEAD, marks=_cute_l2norm)]


@_cute
def test_nvidia_selects_the_cute_qkv_conv(monkeypatch):
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [40], 2, 4, row_pad=0
    )
    launches = []
    launch = conv_cute_dsl.launch_causal_conv1d_prefill

    def spy(*args, **kwargs):
        launches.append(kwargs["split_out"] is not None)
        return launch(*args, **kwargs)

    monkeypatch.setattr(conv_cute_dsl, "launch_causal_conv1d_prefill", spy)
    _qkv(x, weight, states, boundaries, slots, [True], metadata, key_dim, None)
    assert launches == [True]


@_gfx950
def test_row_qkv_conv_matches_conv_then_split_at_extreme_values():
    """Products below the normal range or near overflow, signed zeros, inf and
    NaN inputs leave the packed convolution's bits, and the same states."""
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [64, 13], 2, 4, row_pad=0
    )
    gen = torch.Generator(device="cuda").manual_seed(1)
    pick = torch.rand(x.shape, device="cuda", generator=gen)
    x[pick < 0.1] *= 1e-20
    x[(pick >= 0.1) & (pick < 0.2)] *= 1e19
    x[(pick >= 0.2) & (pick < 0.25)] = 0.0
    x[(pick >= 0.25) & (pick < 0.3)] = -0.0
    x[(pick >= 0.3) & (pick < 0.31)] = float("inf")
    x[(pick >= 0.31) & (pick < 0.32)] = float("nan")
    weight[::7] *= 1e-20
    ref_states, qkv_states = states.clone(), states.clone()
    kwargs = {
        "query_start_loc": boundaries,
        "cache_indices": slots,
        "has_initial_state": torch.tensor([True, False], device="cuda"),
        "activation": "silu",
        "prefill_metadata": metadata,
    }
    packed = causal_conv1d_fn(x, weight, None, conv_states=ref_states, **kwargs)
    expected = fused_qkv_split_gdn_prefill(
        packed.transpose(0, 1), 2, 2, 4, HEAD, HEAD, HEAD
    )
    actual = causal_conv1d_qkv_fn(
        x,
        weight,
        None,
        conv_states=qkv_states,
        key_dim=key_dim,
        l2norm_head_dim=None,
        **kwargs,
    )
    for rows, ref in zip(actual, expected, strict=True):
        ref = ref.view(rows.shape)
        nan = ref.isnan()
        assert torch.equal(rows.isnan(), nan)
        assert torch.equal(rows.view(torch.int16)[~nan], ref.view(torch.int16)[~nan])
    assert torch.equal(qkv_states.view(torch.int16), ref_states.view(torch.int16))


@pytest.mark.parametrize("l2norm_head_dim", _L2NORM)
@pytest.mark.parametrize("first", [3, 8, 13])
def test_qkv_conv_carries_the_window_across_prefill_chunks(first, l2norm_head_dim):
    """A request split into two prefill chunks reads the first chunk's last three
    inputs from the state, and leaves the rows and state of one whole chunk."""
    length = first + 21
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [length], 2, 4, row_pad=64
    )
    whole_states, chunk_states = states.clone(), states.clone()
    whole = _qkv(
        x,
        weight,
        whole_states,
        boundaries,
        slots,
        [True],
        metadata,
        key_dim,
        l2norm_head_dim,
    )
    for lo, hi in ((0, first), (first, length)):
        bounds = torch.tensor([0, hi - lo], dtype=torch.int32, device="cuda")
        chunk_metadata = build_causal_conv1d_prefill_metadata(
            bounds, torch.tensor([hi - lo]), 8
        )
        rows = _qkv(
            x[:, lo:hi],
            weight,
            chunk_states,
            bounds,
            slots,
            [True],
            chunk_metadata,
            key_dim,
            l2norm_head_dim,
        )
        for actual, expected in zip(rows, whole, strict=True):
            assert torch.equal(actual, expected[lo:hi])
    assert torch.equal(chunk_states, whole_states)


@_cute
@pytest.mark.parametrize("l2norm_head_dim", _L2NORM)
def test_cute_qkv_conv_compiles_once_across_prefill_shapes(l2norm_head_dim):
    """Token totals, request counts and chunk maps vary per prefill; none keys a binary."""

    def run(lengths):
        x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
            lengths, 2, 4, row_pad=64
        )
        initial = [index % 2 == 0 for index in range(len(lengths))]
        _qkv(
            x,
            weight,
            states,
            boundaries,
            slots,
            initial,
            metadata,
            key_dim,
            l2norm_head_dim,
        )

    run([9, 7])
    with assert_no_cute_compile():
        for lengths in ([1], [16], [17], [1, 1], [33, 15], [64] * 3, [5, 1, 300]):
            run(lengths)


@_cute
@pytest.mark.parametrize(
    "lengths,initial",
    [
        ([8192], [True]),
        ([5000, 3, 1, 2, 3189], [True, False, True, True, False]),
        ([1, 2], [True, True]),
    ],
)
@pytest.mark.parametrize("key_heads,value_heads", [(12, 12), (2, 4), (4, 2)])
@pytest.mark.parametrize("activation", ["silu", None])
def test_qkv_conv_l2norm_matches_l2norm_fwd(
    lengths, initial, key_heads, value_heads, activation
):
    """q and k leave normalized bit for bit as l2norm_fwd leaves them; v and
    the state are those of the plain q/k/v convolution."""
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        lengths, key_heads, value_heads, row_pad=1680
    )
    ref_states, l2norm_states = states.clone(), states.clone()
    q, k, v = _qkv(
        x,
        weight,
        ref_states,
        boundaries,
        slots,
        initial,
        metadata,
        key_dim,
        None,
        activation=activation,
    )
    actual = _qkv(
        x,
        weight,
        l2norm_states,
        boundaries,
        slots,
        initial,
        metadata,
        key_dim,
        HEAD,
        activation=activation,
    )
    for rows, expected in zip(
        actual, (_l2norm_heads(q), _l2norm_heads(k), v), strict=True
    ):
        assert torch.equal(rows, expected)
    assert torch.equal(l2norm_states, ref_states)


@_cute_l2norm
def test_only_the_cute_qkv_conv_takes_the_l2norm():
    """BF16 inputs with 128-channel heads fold the norm; any other geometry or
    dtype has no kernel for it, so the portable kernel never receives it."""
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [16], 2, 4, row_pad=0
    )
    float_states = states.float()
    assert causal_conv1d_qkv_l2norm_supported(
        x, weight, None, states, l2norm_head_dim=HEAD, prefill_metadata=metadata
    )
    assert not causal_conv1d_qkv_l2norm_supported(
        x, weight, None, states, l2norm_head_dim=64, prefill_metadata=metadata
    )
    assert not causal_conv1d_qkv_l2norm_supported(
        x, weight, None, float_states, l2norm_head_dim=HEAD, prefill_metadata=metadata
    )
    with pytest.raises(NoKernelFoundError):
        _qkv(
            x, weight, float_states, boundaries, slots, [True], metadata, key_dim, HEAD
        )


def test_qkv_conv_l2norm_probe_follows_a_kernel_override():
    """A kernel override decides which kernel runs, so with the portable kernel
    forced the probe turns the q/k L2 norm down on every device."""
    x, weight, _, metadata, _, states, _ = _inputs([16], 2, 4, row_pad=0)
    with kernel_override(
        "conv", "causal_conv1d_prefill_qkv", "triton_causal_conv1d_prefill_qkv"
    ):
        assert not causal_conv1d_qkv_l2norm_supported(
            x, weight, None, states, l2norm_head_dim=HEAD, prefill_metadata=metadata
        )


def test_forced_triton_qkv_conv_rejects_the_l2norm():
    """The portable kernel has no q/k L2 norm, so a head width an override
    passes it raises instead of leaving q and k unnormalized."""
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [16], 2, 4, row_pad=0
    )
    with (
        kernel_override(
            "conv", "causal_conv1d_prefill_qkv", "triton_causal_conv1d_prefill_qkv"
        ),
        pytest.raises(ValueError, match="no q/k L2 norm"),
    ):
        _qkv(x, weight, states, boundaries, slots, [True], metadata, key_dim, HEAD)


@_cute
def test_cute_qkv_conv_rejects_a_padding_slot_other_than_minus_one():
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [16], 2, 4, row_pad=0
    )
    with pytest.raises(ValueError, match="padding slot -1"):
        conv_cute_dsl.cute_dsl_causal_conv1d_prefill_qkv(
            x,
            weight,
            None,
            states,
            boundaries,
            slots,
            torch.ones(1, dtype=torch.bool, device="cuda"),
            "silu",
            -2,
            prefill_metadata=metadata,
            key_dim=key_dim,
            l2norm_head_dim=None,
        )


@_cute
def test_cute_qkv_launch_rejects_widths_off_the_thread_vector():
    """A q/k boundary inside one thread's channels would store k values as q."""
    x, weight, boundaries, metadata, slots, states, _ = _inputs([16], 2, 4, row_pad=0)
    tokens, key_dim = x.shape[1], 130
    q, k, v = (x.new_empty((tokens, width)) for width in (key_dim, key_dim, 1024 - 260))
    with pytest.raises(ValueError, match="channels per thread"):
        conv_cute_dsl.launch_causal_conv1d_prefill(
            x,
            weight,
            None,
            states,
            slots,
            torch.ones(1, dtype=torch.bool, device="cuda"),
            boundaries,
            q,
            metadata=metadata,
            config=conv_cute_dsl._PARALLEL,
            silu=True,
            enable_pdl=False,
            split_out=(k, v),
            l2norm_head_dim=None,
        )


@pytest.mark.parametrize(
    "variant",
    [
        {"cache_indices": None, "has_initial_state": None},
        {"pad_slot_id": -2},
        {"bias": torch.float32},
    ],
    ids=["unindexed_state", "padding_slot_-2", "fp32_bias"],
)
def test_qkv_conv_outside_the_cute_traits_matches_conv_then_split(variant):
    """Inputs the CuTe kernel does not take still convolve, through another
    kernel, to the values of the packed convolution plus the split."""
    x, weight, boundaries, metadata, slots, states, key_dim = _inputs(
        [9, 4], 2, 4, row_pad=0
    )
    kwargs = {
        "query_start_loc": boundaries,
        "cache_indices": slots,
        "has_initial_state": torch.tensor([True, False], device="cuda"),
        "activation": "silu",
        "prefill_metadata": metadata,
    }
    kwargs.update(variant)
    bias_dtype = kwargs.pop("bias", None)
    bias = None if bias_dtype is None else torch.randn(x.shape[0], device="cuda")
    ref_states, qkv_states = states.clone(), states.clone()
    packed = causal_conv1d_fn(x, weight, bias, conv_states=ref_states, **kwargs)
    expected = fused_qkv_split_gdn_prefill(
        packed.transpose(0, 1), 2, 2, 4, HEAD, HEAD, HEAD
    )
    actual = causal_conv1d_qkv_fn(
        x,
        weight,
        bias,
        conv_states=qkv_states,
        key_dim=key_dim,
        l2norm_head_dim=None,
        **kwargs,
    )
    for rows, ref in zip(actual, expected, strict=True):
        assert torch.equal(rows, ref.view(rows.shape))
    assert torch.equal(qkv_states, ref_states)


def _assert_qkv_conv_writes_rows_past_int32_offsets():
    """The last v rows of a request whose element offsets pass 2**31 equal a
    short run of the same rows; only the tail is live, so only it is touched."""
    key_dim, value_dim, tail = 256, 8192, 40
    dim = 2 * key_dim + value_dim
    tokens = (1 << 31) // value_dim + 72
    rows = torch.empty(tokens, dim, dtype=torch.bfloat16, device="cuda")
    rows[-64:].normal_()
    weight = (torch.randn(dim, 4, device="cuda") * 0.5).to(torch.bfloat16)
    states = torch.randn(3, dim, 3, device="cuda").to(torch.bfloat16)
    results = []
    for x, lengths, slots, initial in (
        (rows.T, [tokens - tail, tail], [-1, 1], [False, True]),
        (rows[-tail:].T, [tail], [1], [True]),
    ):
        bounds = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()],
            dtype=torch.int32,
            device="cuda",
        )
        run_states = states.clone()
        q, k, v = causal_conv1d_qkv_fn(
            x,
            weight,
            None,
            conv_states=run_states,
            query_start_loc=bounds,
            cache_indices=torch.tensor(slots, dtype=torch.int32, device="cuda"),
            has_initial_state=torch.tensor(initial, device="cuda"),
            activation="silu",
            prefill_metadata=build_causal_conv1d_prefill_metadata(
                bounds, torch.tensor(lengths), 8
            ),
            key_dim=key_dim,
            l2norm_head_dim=None,
        )
        results.append(((q[-tail:], k[-tail:], v[-tail:]), run_states))
    (far, far_states), (near, near_states) = results
    assert (tokens - 1) * value_dim > 2**31
    for actual, expected in zip(far, near, strict=True):
        assert torch.equal(actual, expected)
    assert torch.equal(far_states, near_states)


@_cute
def test_cute_qkv_conv_writes_rows_past_int32_offsets():
    _assert_qkv_conv_writes_rows_past_int32_offsets()


@_gfx950
def test_row_qkv_conv_writes_rows_past_int32_offsets():
    _assert_qkv_conv_writes_rows_past_int32_offsets()
