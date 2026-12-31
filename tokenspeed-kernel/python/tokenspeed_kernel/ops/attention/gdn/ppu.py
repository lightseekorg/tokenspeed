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
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.signature import format_signatures


def probe_hgcc_verify(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    state,
    indices,
    pending_replay,
    *,
    use_qk_l2norm,
    solution,
    override,
) -> bool | None:
    """Leave the trait unset when the request bypasses automatic HGCC selection."""
    if (
        q.shape[1] != 4
        or not use_qk_l2norm
        or solution not in (None, "ppu")
        or resolve_kernel_override("attention", "gdn_decode_mtp", override) is not None
    ):
        return None
    from tokenspeed_kernel_ppu.ops.attention.gdn.hgcc_verify import hgcc_library_for

    return (
        hgcc_library_for(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state,
            indices,
            pending_replay,
            current_platform(),
            force=solution == "ppu",
            warming=is_warming_up(),
        )
        is not None
    )


_PPU = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)
_BF16_QKV = format_signatures(("q", "k", "v"), "dense", {torch.bfloat16})
_DEFERRED_TRAITS = {
    "head_dim": frozenset({64, 128}),
    "value_head_dim": frozenset({64, 128}),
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
}


def _check_deferred_chain(
    pending,
    *,
    num_householder,
    decay_lower_bound,
    disable_state_update,
    intermediate_states_buffer,
    output_state_indices,
    output_state,
    tree_ancestors,
    replay_payload,
):
    # Named overrides bypass the registry's platform and trait checks.
    if (
        not current_platform().is_ppu
        or pending is None
        or num_householder != 1
        or decay_lower_bound is not None
        or not disable_state_update
        or intermediate_states_buffer is not None
        or output_state_indices is not None
        or output_state is not None
        or tree_ancestors is not None
        or replay_payload is not None
    ):
        raise ValueError("deferred replay requires an output-only PPU chain")


@register_kernel(
    "attention",
    "gdn_decode_mtp",
    name="triton_gdn_deferred_mtp",
    solution="triton",
    capability=_PPU,
    signatures=_BF16_QKV,
    # Keep the ordinary chain first for a solution-wide Triton override.
    priority=Priority.SPECIALIZED,
    traits={**_DEFERRED_TRAITS, "verify_tokens": frozenset(range(2, 9))},
)
def triton_gdn_deferred_mtp(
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
    use_qk_l2norm,
    pending_replay=None,
    **controls,
):
    _check_deferred_chain(pending_replay, **controls)
    from tokenspeed_kernel_ppu.ops.attention.gdn.deferred_verify import (
        launch_gdn_deferred_verify,
    )

    return launch_gdn_deferred_verify(
        q,
        k,
        v,
        pending=pending_replay,
        sm_count=current_platform().sm_count,
        warmup=is_warming_up(),
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )


@register_kernel(
    "attention",
    "gdn_decode_mtp",
    name="ppu_hgcc_gdn_deferred_mtp",
    solution="ppu",
    capability=_PPU,
    signatures=_BF16_QKV,
    priority=Priority.SPECIALIZED + 3,
    traits={
        **_DEFERRED_TRAITS,
        "problem_filter": frozenset({lambda traits: traits.get("hgcc_ready", False)}),
        "verify_tokens": frozenset({4}),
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
    use_qk_l2norm,
    pending_replay=None,
    **controls,
):
    _check_deferred_chain(pending_replay, **controls)
    if not use_qk_l2norm:
        raise ValueError("HGCC deferred replay requires QK normalization")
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
        current_platform(),
    )
