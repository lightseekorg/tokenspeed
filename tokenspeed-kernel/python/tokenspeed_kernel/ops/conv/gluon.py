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

"""Registration shim for the AMD Gluon chain causal conv1d update."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.conv.replay import BankedConvReplayPayload
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# One wave of 64 lanes a program; the launch's size picks the channels a lane.
_NUM_WARPS = 1

if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_update import (
        causal_conv1d_update_lane_channels as _lane_channels_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.conv.causal_conv1d_update import (
        launch_gluon_causal_conv1d_update_gfx950 as _update_gfx950_impl,
    )

    @register_kernel(
        "conv",
        "causal_conv1d_update",
        name="gluon_causal_conv1d_update_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures("x", "dense", {torch.bfloat16}),
        traits={
            "width": frozenset({4}),
            "tree": frozenset({False}),
            "state_layout": frozenset({"channel_major"}),
            "window_states": frozenset({True}),
            "dense_rows": frozenset({True}),
            "weight_dtype": frozenset({torch.bfloat16}),
            "bias_dtype": frozenset({None, torch.bfloat16}),
            "state_dtype": frozenset({torch.bfloat16}),
            # The kernel does not check the indices; validating calls run
            # the portable leaf.
            "validate_data": frozenset({False}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_causal_conv1d_update_gfx950(
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: bool | str | None,
        cache_seqlens: torch.Tensor | None,
        conv_state_indices: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
        intermediate_conv_window: torch.Tensor | None,
        output_state_indices: torch.Tensor | None,
        pad_slot_id: int,
        validate_data: bool,
        *,
        parent_indices: torch.Tensor | None,
        out: torch.Tensor | None,
        replay_payload: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            | BankedConvReplayPayload
            | None
        ),
    ) -> torch.Tensor:
        """Chain update writing each token's state window to its own pool row.

        Same contract as ``triton_causal_conv1d_update`` for a width-4 BF16
        chain (``parent_indices`` None) with ``conv_state_indices`` and
        ``output_state_indices`` (``[batch, seqlen]``), a dense
        ``[rows, dim, 3]`` state pool and channel-contiguous ``x`` / ``out``
        whose channel count is a multiple of 8 and whose strides are even;
        the output and the state rows are bit-identical to it. Calls outside
        that set are served by the portable leaf through ranked selection.
        """
        if (
            validate_data
            or parent_indices is not None
            or cache_seqlens is not None
            or num_accepted_tokens is not None
            or intermediate_conv_window is not None
            or conv_state_indices is None
            or output_state_indices is None
        ):
            raise ValueError(
                "gluon_causal_conv1d_update_gfx950 needs an unvalidated chain "
                "update with conv_state_indices and output_state_indices only"
            )
        if isinstance(activation, bool):
            activation = "silu" if activation else None
        elif activation not in (None, "silu", "swish"):
            raise ValueError(f"unsupported activation {activation!r}")
        unsqueeze = x.dim() == 2
        if unsqueeze:
            x = x.unsqueeze(-1)
        if out is None:
            out = x
        elif out.dim() == 2:
            out = out.unsqueeze(-1)
        if out.shape != x.shape or out.dtype != x.dtype:
            raise ValueError(
                f"out {out.dtype} {tuple(out.shape)} must match x {x.dtype} {x.shape}"
            )
        replay_bank = None
        replay_bank_stride = 0
        payload = gate_a = gate_b = None
        replay_first_channel = 0
        if isinstance(replay_payload, BankedConvReplayPayload):
            replay_bank = replay_payload.bank
            replay_bank_stride = replay_payload.bank_stride
            if (
                replay_bank.shape != (1,)
                or replay_bank.dtype != torch.int32
                or replay_bank.device != x.device
            ):
                raise ValueError("replay bank must be a device int32 scalar")
            payload = replay_payload.payload
            bank_end = (
                payload.storage_offset()
                + replay_bank_stride
                + sum(
                    (size - 1) * stride
                    for size, stride in zip(payload.shape, payload.stride())
                )
                + 1
            )
            if (
                replay_bank_stride < payload.numel()
                or bank_end * payload.element_size()
                > payload.untyped_storage().nbytes()
            ):
                raise ValueError(
                    "replay payload storage must contain both non-overlapping banks"
                )
            gate_a, gate_b = replay_payload.a, replay_payload.b
        elif replay_payload is not None:
            payload, gate_a, gate_b = replay_payload
        if payload is not None:
            batch, dim, seqlen = x.shape
            gate_heads = gate_a.shape[-1]
            rows = batch * seqlen
            # The payload saves the channels from this one on.
            replay_first_channel = dim + 2 * gate_heads - payload.shape[-1]
            if (
                payload.shape[0] != rows
                or payload.stride(-1) != 1
                or gate_a.shape != (rows, gate_heads)
                or gate_b.shape != (rows, gate_heads)
                or gate_a.stride(-1) != 1
                or gate_b.stride(-1) != 1
                or not 0 <= replay_first_channel < dim
                or any(t.dtype != x.dtype for t in (payload, gate_a, gate_b))
                or any(t.device != x.device for t in (payload, gate_a, gate_b))
            ):
                raise ValueError(
                    "replay_payload needs a [batch * seqlen, width] payload saving "
                    "1 to dim channels plus two [batch * seqlen, heads] gates, all of "
                    "x's dtype with unit inner strides"
                )
        _update_gfx950_impl(
            x,
            conv_state,
            weight,
            bias,
            activation is not None,
            conv_state_indices,
            output_state_indices,
            out,
            payload,
            gate_a,
            gate_b,
            replay_bank,
            replay_bank_stride,
            replay_first_channel,
            pad_slot_id,
            num_warps=_NUM_WARPS,
            vec=_lane_channels_gfx950(x.shape[0], x.shape[1]),
            warm_variants=is_warming_up(),
        )
        if unsqueeze:
            out = out.squeeze(-1)
        return out


__all__ = ["gluon_causal_conv1d_update_gfx950"] if current_platform().is_amd else []
