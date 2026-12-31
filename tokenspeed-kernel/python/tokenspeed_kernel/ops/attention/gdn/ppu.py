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

from functools import partial

import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import resolve_kernel_override
from tokenspeed_kernel.signature import format_signatures


def deferred_traits(inputs, state, *, use_qk_l2norm, solution, override):
    """Keep storage eligibility in the selection cache key, except for named overrides."""
    if (
        inputs[0].shape[1] != 4
        or not use_qk_l2norm
        or solution not in (None, "ppu")
        or resolve_kernel_override("attention", "gdn_decode_mtp", override) is not None
    ):
        return {}
    from tokenspeed_kernel_ppu.ops.attention.gdn.hgcc_verify import hgcc_library_for

    library = hgcc_library_for(
        *inputs,
        *state,
        current_platform(),
        force=solution == "ppu",
        warming=is_warming_up(),
    )
    return {"hgcc_ready": library is not None}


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


_verify = partial(
    ImportRef("tokenspeed_kernel_ppu.ops.attention.gdn", "verify_deferred_chain"),
    current_platform=current_platform,
    is_warming_up=is_warming_up,
)
_register = partial(
    register_kernel,
    "attention",
    "gdn_decode_mtp",
    capability=_PPU,
    signatures=_BF16_QKV,
)

triton_gdn_deferred_mtp = _register(
    name="triton_gdn_deferred_mtp",
    solution="triton",
    # Keep the ordinary chain first for a solution-wide Triton override.
    priority=Priority.SPECIALIZED,
    traits={**_DEFERRED_TRAITS, "verify_tokens": frozenset(range(2, 9))},
)(partial(_verify, hgcc=False))

ppu_hgcc_gdn_deferred_mtp = _register(
    name="ppu_hgcc_gdn_deferred_mtp",
    solution="ppu",
    priority=Priority.SPECIALIZED + 3,
    traits={
        **_DEFERRED_TRAITS,
        "problem_filter": frozenset({lambda traits: traits.get("hgcc_ready", False)}),
        "verify_tokens": frozenset({4}),
    },
)(partial(_verify, hgcc=True))
