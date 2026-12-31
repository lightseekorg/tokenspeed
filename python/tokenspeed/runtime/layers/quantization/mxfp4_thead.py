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


"""Checkpoint naming and layer precision for T-HEAD MXFP4 exports."""

from tokenspeed.runtime.layers.quantization.utils import (
    check_equal_or_regex_match,
    should_ignore_quant_layer,
)

# Fused runtime projections in MXFP4 checkpoints with channelwise FP8 weights.
_CHANNELWISE_FUSED_PROJECTIONS = {
    "gate_up_proj": ["gate_proj", "up_proj"],
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
    "in_proj_qkvzba": ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"],
}


def expand_expert_ignores(ignored: list[str] | None) -> list[str]:
    """MoE looks up its parent block even when the export names the experts."""
    names = list(ignored or [])
    return names + [
        name.removesuffix(".experts")
        for name in names
        if isinstance(name, str)
        and name.endswith(".experts")
        and not name.startswith("re:")
    ]


def matches_channelwise(prefix: str, ignored_layers: list[str]) -> bool:
    """An explicit match on a fused projection takes precedence over its shards."""
    return check_equal_or_regex_match(
        prefix, ignored_layers
    ) or should_ignore_quant_layer(
        prefix=prefix,
        ignored_layers=ignored_layers,
        fused_mapping=_CHANNELWISE_FUSED_PROJECTIONS,
    )
