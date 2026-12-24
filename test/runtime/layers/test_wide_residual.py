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

"""Unit tests for the wide residual runtime layers."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from torch import nn

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm, RMSNorm  # noqa: E402
from tokenspeed.runtime.layers.wide_residual import (  # noqa: E402
    WideResidualConnection,
    WideResidualReader,
    WideResidualReadout,
    WideResidualReadSpec,
    init_wide_residual,
    read_wide_residual,
)

EPS = 1e-5
MAX_FORGET = 0.1
NUM_STREAMS = 3


def _ref_read(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm: RMSNorm | None = None,
) -> torch.Tensor:
    num_streams = read_logit.shape[0]
    x = streams.unflatten(-1, (num_streams, -1)).float()
    factors = torch.sigmoid(read_logit.float()).view(1, num_streams, 1)
    mix = (factors * x).sum(dim=1)
    if norm is None:
        return mix.to(streams.dtype)
    x_norm = mix.to(norm.weight.dtype).float()
    inv_rms = torch.rsqrt(
        x_norm.pow(2).mean(dim=-1, keepdim=True) + norm.variance_epsilon
    )
    return (x_norm * inv_rms * norm.weight.float()).to(norm.weight.dtype)


def _ref_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    extra_update: torch.Tensor | None = None,
) -> torch.Tensor:
    num_streams = write_logit.shape[0]
    x = streams.unflatten(-1, (num_streams, -1)).float()
    u = update.float() + (0.0 if extra_update is None else extra_update.float())
    w = (2.0 * torch.sigmoid(write_logit.float())).view(1, num_streams, 1)
    r = (1.0 - max_forget * torch.sigmoid(-retention_logit.float())).view(
        1, num_streams, 1
    )
    # Match the kernel's fused multiply-add. Rounding the update product
    # separately can change a BF16 tie and compound across successive writes.
    return torch.addcmul(x * r, u.unsqueeze(1), w).to(streams.dtype).flatten(-2)


class _SampleBlock(nn.Module):
    """Minimal decoder block matching NemoChonk checkpoint parameter names."""

    def __init__(self, hidden_size: int, *, has_shortcut_moe: bool) -> None:
        super().__init__()
        self.attention_connection = WideResidualConnection(
            NUM_STREAMS, MAX_FORGET, prefix="attention_connection"
        )
        self.ffn_connection = WideResidualConnection(
            NUM_STREAMS, MAX_FORGET, prefix="ffn_connection"
        )
        self.shortcut_moe_reader = (
            WideResidualReader(NUM_STREAMS, prefix="shortcut_moe_reader")
            if has_shortcut_moe
            else None
        )
        self.attention_norm = RMSNorm(hidden_size, eps=EPS)
        self.ffn_norm = RMSNorm(hidden_size, eps=EPS)
        self.shortcut_moe_pre_norm = (
            RMSNorm(hidden_size, eps=EPS) if has_shortcut_moe else None
        )


class _SampleTrunk(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                _SampleBlock(hidden_size, has_shortcut_moe=False),
                _SampleBlock(hidden_size, has_shortcut_moe=True),
            ]
        )
        self.wide_residual_readout = WideResidualReadout(
            NUM_STREAMS, prefix="wide_residual_readout"
        )
        self.norm = RMSNorm(hidden_size, eps=EPS)


def test_checkpoint_parameter_names_and_bf16_loading():
    trunk = _SampleTrunk(hidden_size=128)
    wide_keys = sorted(
        k
        for k in trunk.state_dict()
        if any(
            part in k
            for part in (
                "attention_connection",
                "ffn_connection",
                "shortcut_moe_reader",
                "wide_residual_readout",
            )
        )
    )
    assert wide_keys == [
        "layers.0.attention_connection.reader.read_logit",
        "layers.0.attention_connection.writer.discount.retention_logit",
        "layers.0.attention_connection.writer.write_logit",
        "layers.0.ffn_connection.reader.read_logit",
        "layers.0.ffn_connection.writer.discount.retention_logit",
        "layers.0.ffn_connection.writer.write_logit",
        "layers.1.attention_connection.reader.read_logit",
        "layers.1.attention_connection.writer.discount.retention_logit",
        "layers.1.attention_connection.writer.write_logit",
        "layers.1.ffn_connection.reader.read_logit",
        "layers.1.ffn_connection.writer.discount.retention_logit",
        "layers.1.ffn_connection.writer.write_logit",
        "layers.1.shortcut_moe_reader.read_logit",
        "wide_residual_readout.read_logit",
    ]

    # Simulate loading BF16 checkpoint tensors into FP32 logit parameters.
    g = torch.Generator().manual_seed(7)
    checkpoint = {
        k: (
            torch.randn(v.shape, generator=g, dtype=torch.bfloat16)
            if k in wide_keys
            else v
        )
        for k, v in trunk.state_dict().items()
    }
    trunk.load_state_dict(checkpoint, strict=True)
    for k in wide_keys:
        param = trunk.state_dict()[k]
        assert param.dtype == torch.float32
        assert torch.equal(param, checkpoint[k].float())


def test_constructor_and_call_validation():
    with pytest.raises(ValueError, match="num_streams"):
        WideResidualReader(0)
    with pytest.raises(ValueError, match="max_forget"):
        WideResidualConnection(3, -0.1)
    with pytest.raises(ValueError, match="max_forget"):
        WideResidualConnection(3, 1.5)
    conn = WideResidualConnection(3, 0.1)
    dummy = torch.empty((1, 12))
    with pytest.raises(ValueError, match="1 or 2 reads"):
        conn.write_and_read(dummy, torch.empty((1, 4)), ())
    with pytest.raises(ValueError, match="1 or 2 reads"):
        spec = WideResidualReadSpec(conn, None)
        conn.write_and_read(dummy, torch.empty((1, 4)), (spec, spec, spec))
    with pytest.raises(ValueError, match="at least one read"):
        read_wide_residual(dummy, ())


def test_fused_reads_refuse_norms_they_cannot_apply():
    dummy = torch.empty((1, 12))
    reader = WideResidualReader(3)
    readout = WideResidualReadout(3)
    conn = WideResidualConnection(3, 0.1)
    custom = RMSNorm(4, kernel=lambda *args, **kwargs: None)
    gemma = GemmaRMSNorm(4)
    for norm, match in ((custom, "selected kernel"), (gemma, "weight \\+ 1.0")):
        with pytest.raises(ValueError, match=match):
            reader.read_normed(dummy, norm)
        with pytest.raises(ValueError, match=match):
            readout.readout(dummy, norm)
        with pytest.raises(ValueError, match=match):
            conn.write_and_read(
                dummy, torch.empty((1, 4)), (WideResidualReadSpec(reader, norm),)
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("hidden_size", [3072, 5632])
@pytest.mark.parametrize("num_tokens", [1, 17, 64])
def test_multi_block_wide_residual_flow_matches_reference(hidden_size, num_tokens):
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(101 + hidden_size + num_tokens)

    trunk = _SampleTrunk(hidden_size).to(device=device)
    with torch.no_grad():
        for name, param in trunk.named_parameters():
            if name.endswith("_logit"):
                param.copy_(
                    torch.randn(
                        param.shape, device=device, generator=g, dtype=torch.bfloat16
                    ).float()
                )
            else:
                param.data = (
                    0.5
                    + torch.rand(
                        param.shape, device=device, generator=g, dtype=torch.float32
                    )
                ).to(torch.bfloat16)

    embeds = torch.randn(
        (num_tokens, hidden_size), device=device, generator=g, dtype=torch.float32
    ).to(torch.bfloat16)
    mixer0_out = torch.randn_like(embeds)
    dense0_out = torch.randn_like(embeds)
    mixer1_out = torch.randn_like(embeds)
    routed1_out = torch.randn_like(embeds)
    shared1_out = torch.randn_like(embeds)

    b0 = trunk.layers[0]
    b1 = trunk.layers[1]
    assert isinstance(b0, _SampleBlock) and isinstance(b1, _SampleBlock)
    assert b1.shortcut_moe_reader is not None and b1.shortcut_moe_pre_norm is not None

    # --- Runtime fused flow ---
    streams = init_wide_residual(embeds, NUM_STREAMS)
    (b0_mixer_in,) = read_wide_residual(
        streams, (WideResidualReadSpec(b0.attention_connection, b0.attention_norm),)
    )
    streams, (b0_ffn_in,) = b0.attention_connection.write_and_read(
        streams,
        mixer0_out,
        (WideResidualReadSpec(b0.ffn_connection, b0.ffn_norm),),
    )
    # Cross-block boundary into shortcut-MoE block: 1 write + 2 reads in one launch.
    streams, (b1_mixer_in, b1_routed_in) = b0.ffn_connection.write_and_read(
        streams,
        dense0_out,
        (
            WideResidualReadSpec(b1.attention_connection, b1.attention_norm),
            WideResidualReadSpec(b1.shortcut_moe_reader, b1.shortcut_moe_pre_norm),
        ),
    )
    streams, (b1_shared_in,) = b1.attention_connection.write_and_read(
        streams,
        mixer1_out,
        (WideResidualReadSpec(b1.ffn_connection, b1.ffn_norm),),
    )
    # Final block write (routed + shared via extra_update) fused with final readout.
    streams_after, (final_fused,) = b1.ffn_connection.write_and_read(
        streams,
        routed1_out,
        (WideResidualReadSpec(trunk.wide_residual_readout, trunk.norm),),
        extra_update=shared1_out,
    )
    # Standalone readout on streams_after must match fused readout bit-for-bit.
    final_standalone = trunk.wide_residual_readout(streams_after, trunk.norm)
    assert torch.equal(final_fused, final_standalone)

    # --- Plain-PyTorch reference ---
    ref_s = embeds.repeat(1, NUM_STREAMS)
    ref_b0_mixer_in = _ref_read(
        ref_s, b0.attention_connection.read_logit, b0.attention_norm
    )
    ref_s = _ref_write(
        ref_s,
        mixer0_out,
        b0.attention_connection.write_logit,
        b0.attention_connection.retention_logit,
        MAX_FORGET,
    )
    ref_b0_ffn_in = _ref_read(ref_s, b0.ffn_connection.read_logit, b0.ffn_norm)
    ref_s = _ref_write(
        ref_s,
        dense0_out,
        b0.ffn_connection.write_logit,
        b0.ffn_connection.retention_logit,
        MAX_FORGET,
    )
    ref_b1_mixer_in = _ref_read(
        ref_s, b1.attention_connection.read_logit, b1.attention_norm
    )
    ref_b1_routed_in = _ref_read(
        ref_s, b1.shortcut_moe_reader.read_logit, b1.shortcut_moe_pre_norm
    )
    ref_s = _ref_write(
        ref_s,
        mixer1_out,
        b1.attention_connection.write_logit,
        b1.attention_connection.retention_logit,
        MAX_FORGET,
    )
    ref_b1_shared_in = _ref_read(ref_s, b1.ffn_connection.read_logit, b1.ffn_norm)
    ref_s = _ref_write(
        ref_s,
        routed1_out,
        b1.ffn_connection.write_logit,
        b1.ffn_connection.retention_logit,
        MAX_FORGET,
        extra_update=shared1_out,
    )
    ref_final = _ref_read(ref_s, trunk.wide_residual_readout.read_logit, trunk.norm)

    atol, rtol = 1.6e-2, 1.6e-2
    torch.testing.assert_close(b0_mixer_in, ref_b0_mixer_in, atol=atol, rtol=rtol)
    torch.testing.assert_close(b0_ffn_in, ref_b0_ffn_in, atol=atol, rtol=rtol)
    torch.testing.assert_close(b1_mixer_in, ref_b1_mixer_in, atol=atol, rtol=rtol)
    torch.testing.assert_close(b1_routed_in, ref_b1_routed_in, atol=atol, rtol=rtol)
    torch.testing.assert_close(b1_shared_in, ref_b1_shared_in, atol=atol, rtol=rtol)
    torch.testing.assert_close(streams_after, ref_s, atol=atol, rtol=rtol)
    torch.testing.assert_close(final_fused, ref_final, atol=atol, rtol=rtol)
