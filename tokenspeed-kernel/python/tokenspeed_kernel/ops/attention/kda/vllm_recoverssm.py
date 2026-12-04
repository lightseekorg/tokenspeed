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

"""TokenSpeed adapters for the vendored vLLM KDA RecoverSSM kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.attention.kda import KdaRetainedHistory
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.vllm_recoverssm.kda import kda_recoverssm_verify

_DENSE_HALF_SIGNATURES = format_signatures(
    ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
)


def _validate_retained_request(
    history: KdaRetainedHistory,
    checkpoint_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    spec_query_len: int,
) -> None:
    """Check request inputs against validated storage without reading GPU values."""
    _, heads, _, values = history.correction.shape
    if (
        checkpoint_state.ndim != 4
        or checkpoint_state.shape[1:]
        != (
            heads,
            values,
            history.key.shape[3],
        )
        or checkpoint_state.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "retained FP32/BF16 checkpoint must match the history geometry"
        )
    if history.live_state_indices.shape != state_indices.shape:
        raise ValueError(
            "retained source and live indices must have one entry per request"
        )
    if query_start_loc.shape != (state_indices.numel() + 1,):
        raise ValueError("retained query offsets must contain one boundary per request")
    if any(
        x.dtype not in (torch.int32, torch.int64)
        for x in (state_indices, query_start_loc)
    ):
        raise ValueError("retained indices and query offsets must use integer storage")
    if any(
        x.device != checkpoint_state.device
        for x in (history.correction, state_indices, query_start_loc)
    ):
        raise ValueError("retained history must be on the checkpoint device")
    if spec_query_len <= 0:
        raise ValueError("retained speculative window must be positive")


@register_kernel(
    "attention",
    "kda_recoverssm_verify",
    name="vllm_triton_kda_recoverssm_verify",
    solution="vllm_triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=_DENSE_HALF_SIGNATURES,
    priority=Priority.REFERENCE,
    traits={
        "paged_state": frozenset({True}),
        "recurrent_layout": frozenset({"v_major"}),
    },
)
def vllm_triton_kda_recoverssm_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    retained_history: KdaRetainedHistory,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    lower_bound: float | None,
    out: torch.Tensor,
) -> torch.Tensor:
    """Verify packed candidates into private retained pages; return out."""
    _validate_retained_request(
        retained_history,
        checkpoint_state,
        state_indices,
        query_start_loc,
        spec_query_len,
    )
    return kda_recoverssm_verify(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        query_start_loc,
        state_indices,
        spec_query_len,
        out=out,
        retained_history=retained_history,
    )


__all__ = ["vllm_triton_kda_recoverssm_verify"]
