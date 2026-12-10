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

"""The token-parallel AttnRes kernel against online v2, bit for bit."""

import pytest
import torch
from tokenspeed_kernel.thirdparty.cuda.attn_res import (
    attn_res_fwd_packed,
    attn_res_fwd_packed_on,
    attn_res_fwd_plan,
)

HIDDEN = 7168
ONLINE_V2 = 0
# Online v2 runs at prefill rows held to one token-kernel run.
ONLINE_V2_REPEATS = 32


def _blackwell_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(
    not _blackwell_available(), reason="SM100-family CUDA GPU is required"
)


def _inputs(tokens: int, num_blocks: int, has_delta: bool, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def bf16(*shape, scale=1.0):
        values = torch.randn(*shape, device="cuda", generator=generator) * scale
        return values.to(torch.bfloat16)

    return {
        "layer": bf16(tokens, 1, HIDDEN),
        "blocks": bf16(max(num_blocks, 1), tokens, 1, HIDDEN, scale=2.0),
        "delta": bf16(tokens, 1, HIDDEN, scale=0.5) if has_delta else None,
        "res_weight": bf16(HIDDEN, scale=0.05),
        "rms_weight": (1 + bf16(HIDDEN, scale=0.1).float()).to(torch.bfloat16),
        "out_norm_weight": (1 + bf16(HIDDEN, scale=0.1).float()).to(torch.bfloat16),
    }


def _run(token_cluster: int, inputs, num_blocks: int, with_out_norm: bool):
    layer = inputs["layer"].clone()
    output = attn_res_fwd_packed_on(
        token_cluster,
        layer,
        inputs["blocks"],
        inputs["res_weight"],
        inputs["rms_weight"],
        1e-6,
        inputs["out_norm_weight"] if with_out_norm else None,
        inputs["delta"],
        num_blocks,
    )
    return output, layer


@pytest.mark.parametrize("tokens", [1, 7, 128, 333])
@pytest.mark.parametrize("num_blocks", [0, 1, 2, 3, 5, 8, 11])
@pytest.mark.parametrize("has_delta", [False, True])
@pytest.mark.parametrize("with_out_norm", [False, True])
@pytest.mark.parametrize("token_cluster", [1, 2, 4])
def test_token_kernel_matches_online_v2_bitwise(
    tokens: int,
    num_blocks: int,
    has_delta: bool,
    with_out_norm: bool,
    token_cluster: int,
) -> None:
    inputs = _inputs(tokens, num_blocks, has_delta, seed=tokens * 31 + num_blocks)
    expected, expected_layer = _run(ONLINE_V2, inputs, num_blocks, with_out_norm)
    actual, actual_layer = _run(token_cluster, inputs, num_blocks, with_out_norm)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_layer, expected_layer, atol=0, rtol=0)


def test_token_kernel_wide_logit_range_bitwise() -> None:
    """Spread-out scores exercise the online softmax's rescaling across chunks."""
    inputs = _inputs(64, 8, True, seed=5)
    inputs["blocks"] *= (
        torch.linspace(0.1, 40.0, 8, device="cuda").view(8, 1, 1, 1).to(torch.bfloat16)
    )
    inputs["res_weight"] *= 30
    expected, expected_layer = _run(ONLINE_V2, inputs, 8, True)
    actual, actual_layer = _run(4, inputs, 8, True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_layer, expected_layer, atol=0, rtol=0)


@pytest.mark.parametrize("has_delta", [False, True])
def test_online_v2_repeats_the_token_kernel_bits_at_prefill_rows(
    has_delta: bool,
) -> None:
    """Online v2's persistent CTAs walk many rows each; every run keeps the bits at 12 sources."""
    tokens, num_blocks = 16384, 11
    inputs = _inputs(tokens, num_blocks, has_delta, seed=tokens)
    expected, expected_layer = _run(1, inputs, num_blocks, True)
    bad_rows: set[int] = set()
    for _ in range(ONLINE_V2_REPEATS):
        actual, actual_layer = _run(ONLINE_V2, inputs, num_blocks, True)
        for got, want in ((actual, expected), (actual_layer, expected_layer)):
            bad = (got.view(torch.int16) != want.view(torch.int16)).any(dim=-1)
            bad_rows.update(torch.nonzero(bad.flatten()).flatten().tolist())
    assert not bad_rows, (
        f"{len(bad_rows)} of {tokens} rows differ in some of {ONLINE_V2_REPEATS} runs,"
        f" first {sorted(bad_rows)[:16]}"
    )


def test_plan_picks_token_kernel_for_decode_rows_only() -> None:
    device = torch.cuda.current_device()
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    for tokens in (1, num_sm // 2, num_sm):
        assert attn_res_fwd_plan(tokens, 4, True, True, device) in (1, 2, 4)
    # A prefill's grid cannot be resident at once; online v2 streams it.
    assert attn_res_fwd_plan(16 * num_sm, 4, True, True, device) == ONLINE_V2


def test_plan_rejects_out_of_range_arguments() -> None:
    device = torch.cuda.current_device()
    with pytest.raises(RuntimeError, match="tokens"):
        attn_res_fwd_plan(1 << 31, 4, True, True, device)
    with pytest.raises(RuntimeError, match="num_blocks"):
        attn_res_fwd_plan(64, 12, True, True, device)
    with pytest.raises(RuntimeError, match="device"):
        attn_res_fwd_plan(64, 4, True, True, torch.cuda.device_count())


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_token_kernel_on_a_second_device() -> None:
    """The shared-memory opt-in and the residency cache are per device."""
    # Five sources at one CTA per token stage 70 KB, past the 48 KB default.
    with torch.cuda.device(0):
        inputs = _inputs(64, 4, True, seed=41)
        expected, expected_layer = _run(ONLINE_V2, inputs, 4, True)
        first, _ = _run(1, inputs, 4, True)
        torch.testing.assert_close(first, expected, atol=0, rtol=0)
    with torch.cuda.device(1):
        moved = {k: None if v is None else v.to("cuda:1") for k, v in inputs.items()}
        actual, actual_layer = _run(1, moved, 4, True)
        assert attn_res_fwd_plan(64, 4, True, True, 1) in (1, 2, 4)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(actual_layer.cpu(), expected_layer.cpu(), atol=0, rtol=0)


def test_dispatch_matches_online_v2_at_decode_rows() -> None:
    inputs = _inputs(96, 6, True, seed=9)
    expected, expected_layer = _run(ONLINE_V2, inputs, 6, True)
    layer = inputs["layer"].clone()
    actual = attn_res_fwd_packed(
        layer,
        inputs["blocks"],
        inputs["res_weight"],
        inputs["rms_weight"],
        1e-6,
        inputs["out_norm_weight"],
        delta=inputs["delta"],
        num_blocks=6,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(layer, expected_layer, atol=0, rtol=0)


@pytest.mark.parametrize("token_cluster", [1, 4])
def test_token_kernel_cuda_graph_replay(token_cluster: int) -> None:
    inputs = _inputs(32, 3, False, seed=23)
    expected, _ = _run(ONLINE_V2, inputs, 3, True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, _ = _run(token_cluster, inputs, 3, True)
    graph.replay()
    torch.testing.assert_close(captured, expected, atol=0, rtol=0)


def test_token_kernel_offsets_past_int32() -> None:
    """At T=65536, source 5 makes source * (T * H) exceed int32."""
    tokens, num_blocks = 65_536, 6
    layer = torch.zeros(tokens, 1, HIDDEN, device="cuda", dtype=torch.bfloat16)
    blocks = torch.zeros(
        num_blocks, tokens, 1, HIDDEN, device="cuda", dtype=torch.bfloat16
    )
    blocks[5, -2:].fill_(1)
    ones = torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16)
    tail = blocks[:, -2:].contiguous()
    expected = attn_res_fwd_packed_on(
        ONLINE_V2, layer[-2:], tail, ones, ones, 1e-5, None, None, num_blocks
    )
    actual = attn_res_fwd_packed_on(
        1, layer, blocks, ones, ones, 1e-5, None, None, num_blocks
    )
    torch.testing.assert_close(actual[-2:], expected, atol=0, rtol=0)
