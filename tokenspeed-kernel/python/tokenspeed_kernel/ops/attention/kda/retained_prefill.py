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


"""Prepare a retained KDA extension when the gather and update can share a launch."""

import torch
from tokenspeed_kernel.ops.attention.kda import KdaRetainedHistory
from tokenspeed_kernel.ops.attention.kda._retained import _check_retained_slot_state
from tokenspeed_kernel.platform import current_platform


def try_prepare_retained(
    conv_pool: torch.Tensor,
    recurrent_pool: torch.Tensor,
    source_indices: torch.Tensor,
    *,
    history: KdaRetainedHistory,
    recurrent_layout: str,
    qkv_ring: torch.Tensor,
    retained_slot_state: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the initial state and history flag, or None without any mutation.

    A single extension has no other request reading its destination. Apply
    accepted updates during the gather and write the last three ring inputs
    directly when present. The caller resets lengths after the final layer.
    """
    if (
        dtype != torch.float32
        or source_indices.shape != (1,)
        or recurrent_layout != "v_major"
        or recurrent_pool.shape[1:] != (12, 128, 128)
        or recurrent_pool.dtype not in (torch.float32, torch.bfloat16)
        or conv_pool.shape[1:] != (4608, 3)
        or conv_pool.dtype != torch.bfloat16
        or not current_platform().is_cdna5
    ):
        return None

    live = history.live_state_indices
    record = history.record_slots
    correction = history.correction
    slots = correction.size(0)
    if (
        correction.shape != (slots, 12, 16, 128)
        or history.key.shape != correction.shape
        or history.decay.shape != correction.shape
        or correction.dtype != history.key.dtype
        or history.key.dtype != history.decay.dtype
        or correction.dtype != torch.float32
        or qkv_ring.shape not in ((slots, 9, 4608), (slots, 11, 4608))
        or qkv_ring.stride(2) != 1
        or qkv_ring.dtype != conv_pool.dtype
        or live.shape != (1,)
        or record.shape != (1,)
        or source_indices.dtype not in (torch.int32, torch.int64)
    ):
        return None

    device = recurrent_pool.device
    if device.type != "cuda" or any(
        t.device != device
        for t in (
            source_indices,
            live,
            record,
            conv_pool,
            qkv_ring,
            correction,
            history.key,
            history.decay,
        )
    ):
        return None
    _check_retained_slot_state(retained_slot_state, slots=slots, device=device)
    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.retained_prefill import (
        gluon_kda_retained_prefill_gfx1250,
    )

    recurrent = torch.empty((1, 12, 128, 128), device=device, dtype=dtype)
    initial = torch.empty((1,), device=device, dtype=torch.bool)
    gluon_kda_retained_prefill_gfx1250[(1, 12, 64)](
        recurrent_pool,
        initial,
        recurrent_pool.stride(),
        recurrent_pool.shape[0],
        recurrent,
        correction,
        history.key,
        history.decay,
        retained_slot_state,
        source_indices,
        live,
        record,
        conv_pool,
        qkv_ring,
        recurrent.stride(),
        correction.stride(),
        history.key.stride(),
        history.decay.stride(),
        conv_pool.stride(),
        qkv_ring.stride()[:2],
        (
            retained_slot_state.stride(0),
            source_indices.stride(0),
            live.stride(0),
            record.stride(0),
        ),
        slots,
        conv_pool.shape[0],
        K=128,
        V=128,
        CAPACITY=16,
        V_MAJOR=True,
        CHANNELS=4608,
        WINDOW=qkv_ring.shape[1] - 3,
        BLOCK=256,
        WAVE=32,
        num_warps=4,
    )
    return recurrent, initial
