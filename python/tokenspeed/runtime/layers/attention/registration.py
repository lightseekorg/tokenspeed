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

"""Attention implementation declarations; name validation stays import-free while capability queries resolve on demand."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.attention import AttentionArch

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend


MHA_KERNEL_SOLUTIONS = {
    "mha": None,
    "fa3": "fa3",
    "fa4": "fa4",
    "triton": "triton",
    "flashinfer": "flashinfer",
}

_BACKEND_REGISTRY: dict[
    str, tuple[set[AttentionArch], type[AttentionBackend] | ImportRef]
] = {
    name: (
        {AttentionArch.MHA},
        ImportRef(
            "tokenspeed.runtime.layers.attention.backends.paged.mha", "MHAAttnBackend"
        ),
    )
    for name in MHA_KERNEL_SOLUTIONS
}
_BACKEND_REGISTRY.update(
    {
        name: (
            {AttentionArch.MLA},
            ImportRef(
                "tokenspeed.runtime.layers.attention.backends.paged.mla",
                "MLAAttnBackend",
            ),
        )
        for name in ("mla", "gluon")
    }
)
_BACKEND_REGISTRY.update(
    {
        "qsa": (
            {AttentionArch.MHA},
            ImportRef(
                "tokenspeed.runtime.layers.attention.backends.paged.qsa",
                "QSAAttnBackend",
            ),
        ),
        "msa_leaf": (
            {AttentionArch.MSA},
            ImportRef(
                "tokenspeed.runtime.layers.attention.backends.paged.msa",
                "MSAAttnBackend",
            ),
        ),
        "msa": (
            {AttentionArch.MSA},
            ImportRef(
                "tokenspeed.runtime.layers.attention.backends.paged.msa",
                "MSAHybridAttnBackend",
            ),
        ),
        "deepseek_v41": (
            {AttentionArch.MLA},
            ImportRef(
                "tokenspeed.runtime.layers.attention.backends.specific.deepseek_v41",
                "DeepseekV41AttentionBackend",
            ),
        ),
    }
)

_ASCEND_DSA_BACKEND = ImportRef(
    "tokenspeed.runtime.layers.attention.backends.paged.ascend_dsa",
    "AscendDSABackend",
)

platform = current_platform()
if platform.is_npu:
    _BACKEND_REGISTRY["dsa"] = ({AttentionArch.DSA}, _ASCEND_DSA_BACKEND)
    _BACKEND_REGISTRY["tokenspeed_mla"] = (
        {AttentionArch.MLA},
        ImportRef(
            "tokenspeed.runtime.layers.attention.backends.paged.ascend_mla",
            "AscendMLABackend",
        ),
    )
else:
    _BACKEND_REGISTRY["dsa"] = (
        {AttentionArch.DSA},
        ImportRef(
            "tokenspeed.runtime.layers.attention.backends.paged.dsa", "DSABackend"
        ),
    )
if platform.is_nvidia:
    for name, cls in (
        ("trtllm", "TRTLLMMHAAttnBackend"),
        ("trtllm_mla", "TRTLLMMLABackend"),
        ("tokenspeed_mla", "CuteDSLMLABackend"),
    ):
        _BACKEND_REGISTRY[name] = (
            {AttentionArch.MHA if name == "trtllm" else AttentionArch.MLA},
            ImportRef(
                f"tokenspeed.runtime.layers.attention.backends.paged.{name}", cls
            ),
        )
if platform.is_hopper_plus:
    _BACKEND_REGISTRY["flashmla"] = (
        {AttentionArch.MLA},
        ImportRef(
            "tokenspeed.runtime.layers.attention.backends.paged.flashmla",
            "FlashMLABackend",
        ),
    )

_LINEAR_ATTN_BACKENDS: dict[str, Callable] = {
    name: ImportRef(
        "tokenspeed.runtime.layers.attention.registry", f"_{name}_linear_attn_backend"
    )
    for name in ("kda", "gdn", "mamba2")
}

HYBRID_LINEAR_ATTN_BACKEND = "hybrid_linear_attn"


def validate_attention_backend_name(name: str | None, *, flag: str) -> None:
    """Validate a declared name without importing a backend implementation."""
    if (
        name is not None
        and name != HYBRID_LINEAR_ATTN_BACKEND
        and name not in _BACKEND_REGISTRY
    ):
        raise ValueError(
            f"Unknown {flag} {name!r}; available: {sorted([*_BACKEND_REGISTRY, HYBRID_LINEAR_ATTN_BACKEND])}"
        )


def resolve_registered_backend(
    name: str,
) -> tuple[set[AttentionArch], type[AttentionBackend]] | None:
    """Resolve and cache a registered backend entry."""
    entry = _BACKEND_REGISTRY.get(name)
    if entry is not None and isinstance(entry[1], ImportRef):
        archs, reference = entry
        cls = reference.resolve()
        if not isinstance(cls, type):
            raise TypeError(
                f"Attention backend {name!r} implementation {reference} is not a class"
            )
        entry = _BACKEND_REGISTRY[name] = (archs, cls)
    return entry


def backend_uses_attention_local_qcp(
    device: str | None,
    attention_backend: str | None,
    *,
    paged_backend_cls: type[AttentionBackend] | None = None,
) -> bool:
    """Return True when the backend shards queries locally inside attention
    prefill rather than through model-wide QueryShardPlan."""
    cls = paged_backend_cls
    if cls is None and attention_backend is not None:
        if (
            attention_backend == "dsa"
            and device is not None
            and str(device).split(":", 1)[0] == "npu"
        ):
            cls = _ASCEND_DSA_BACKEND.resolve()
        else:
            entry = resolve_registered_backend(attention_backend)
            cls = None if entry is None else entry[1]
    return bool(getattr(cls, "uses_attention_local_qcp", False))
