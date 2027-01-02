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

"""Registration shims for AMD Gluon MHA attention kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.workspace import add_state_region_setter

if current_platform().is_amd:
    from tokenspeed_kernel_amd._scratch import set_scratch_region
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_balanced_gfx950 as _decode_balanced_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_gfx950 as _decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        launch_gluon_mha_decode_schedule_gfx950 as _decode_schedule_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (
        launch_gluon_mha_extend_gfx950 as _extend_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (
        warmup_gluon_mha_extend_gfx950 as _extend_warmup_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.prefill import (
        launch_gluon_mha_prefill_gfx950 as _prefill_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.decode import (
        launch_gluon_mha_decode_gfx1250 as _decode_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mha.prefill import (
        launch_gluon_mha_prefill_gfx1250 as _prefill_gfx1250_impl,
    )

    # The sliding-window decode's cached counters follow the zeroed-state region.
    add_state_region_setter(set_scratch_region)

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_gfx950",
        solution="gluon",
        features={"rmsnorm_output_gate", "uniform_row_groups"},
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        # Above the balanced-schedule decode, which only calls with a
        # schedule select.
        priority=Priority.SPECIALIZED + 1,
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "page_size": frozenset({64}),
            # A plain sliding mask cannot keep leading tokens visible outside the
            # window; an undeclared trait would serve every value and hand this
            # leaf a window_sink it does not take.
            "window_sink": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_decode_gfx950(*args, enable_pdl: bool = False, **kwargs):
        return _decode_impl(*args, **kwargs)

    # The balanced-schedule decode: full attention split by a schedule that
    # mha_decode_schedule computes from the lengths once per step. It reads
    # one (the split_schedule feature); the split grid ranks above it, so
    # calls without a schedule keep that.
    _BALANCED_GFX950 = dict(
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_balanced_gfx950",
        features={"split_schedule", "rmsnorm_output_gate"},
        priority=Priority.SPECIALIZED,
        **_BALANCED_GFX950,
    )
    def gluon_mha_decode_balanced_gfx950(*args, enable_pdl: bool = False, **kwargs):
        return _decode_balanced_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_decode_schedule",
        name="gluon_mha_decode_schedule_gfx950",
        priority=Priority.SPECIALIZED,
        **_BALANCED_GFX950,
    )
    def gluon_mha_decode_schedule_gfx950(**kwargs):
        return _decode_schedule_impl(**kwargs)

    @register_kernel(
        "attention",
        "mha_decode_with_kvcache",
        name="gluon_mha_decode_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "head_dim": frozenset({64, 128}),
            "page_size": frozenset({64, 128}),
            # A plain sliding mask cannot keep leading tokens visible outside the
            # window; an undeclared trait would serve every value and hand this
            # leaf a window_sink it does not take.
            "window_sink": frozenset({False}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
            "sinks": frozenset({False}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mha_decode_gfx1250(*args, enable_pdl: bool = False, **kwargs):
        return _decode_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_prefill",
        name="gluon_mha_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sinks": frozenset({False, True}),
            "skip_softmax": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_prefill_gfx950(*args, **kwargs):
        return _prefill_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_prefill",
        name="gluon_mha_prefill_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sinks": frozenset({False, True}),
            "skip_softmax": frozenset({False}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_prefill_gfx1250(*args, **kwargs):
        return _prefill_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mha_extend_with_kvcache",
        name="gluon_mha_extend_gfx950",
        features={"owner_heads"},
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({64, 128, 256}),
            "page_size": frozenset({64}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sinks": frozenset({False, True}),
            "sliding_window": frozenset({False, True}),
        },
    )
    def gluon_mha_extend_gfx950(*args, enable_pdl: bool = False, **kwargs):
        if is_warming_up():
            # The tile, pipeline depth and grid follow the batch; compile
            # every choice at startup rather than on a later request's forward.
            _extend_warmup_impl(*args, **kwargs)
        return _extend_impl(*args, **kwargs)
