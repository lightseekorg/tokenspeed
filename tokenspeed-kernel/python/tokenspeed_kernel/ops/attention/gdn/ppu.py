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

"""Native PPU deferred GDN verification."""

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@register_kernel(
    "attention",
    "gdn_decode_mtp",
    name="ppu_hgcc_gdn_deferred_mtp",
    solution="ppu",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    priority=Priority.SPECIALIZED + 3,
    traits={
        "problem_filter": frozenset({lambda traits: traits.get("hgcc_ready", False)}),
        "head_dim": frozenset({64, 128}),
        "value_head_dim": frozenset({64, 128}),
        "verify_tokens": frozenset({4}),
        "num_householder": frozenset({1}),
        "decay_lower_bound": frozenset({False}),
        "output_only": frozenset({True}),
        "tree": frozenset({False}),
        "varlen": frozenset({False}),
        "pending_replay": frozenset({True}),
        "replay_payload": frozenset({False}),
        "output_norm": frozenset({False}),
        "strided_qkv": frozenset({False, True}),
        "strided_state": frozenset({False, True}),
    },
)
def ppu_hgcc_gdn_deferred_mtp(
    q,
    k,
    v,
    *,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    initial_state_indices,
    scale,
    disable_state_update,
    use_qk_l2norm,
    intermediate_states_buffer,
    output_state_indices,
    output_state,
    tree_ancestors,
    replay_payload,
    num_householder: int,
    decay_lower_bound: float | None,
    pending_replay=None,
):
    """A named override bypasses registry filters. Reject it before any write."""
    platform = current_platform()
    if (
        not platform.is_ppu
        or pending_replay is None
        or num_householder != 1
        or decay_lower_bound is not None
        or not disable_state_update
        or not use_qk_l2norm
        or intermediate_states_buffer is not None
        or output_state_indices is not None
        or output_state is not None
        or tree_ancestors is not None
        or replay_payload is not None
    ):
        raise ValueError(
            "HGCC deferred replay requires a normalized output-only PPU chain"
        )
    from tokenspeed_kernel_ppu.ops.attention.gdn.hgcc_verify import launch_hgcc_verify

    return launch_hgcc_verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        initial_state_indices,
        pending_replay,
        scale,
        platform,
    )
