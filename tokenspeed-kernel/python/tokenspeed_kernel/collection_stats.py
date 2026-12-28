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

"""Post-processing report generator for CUPTI utilization and timeline traces.

Combines ``*.cupti-utilization.json`` and ``*.cupti.trace.json.gz`` produced by
``tokenspeed_kernel.profile_cupti`` into an interactive, zero-CDN standalone
HTML report (or local multi-run web viewer) with progressive drill-down:

    Model E2E & Roofline -> Layerwise Breakdown -> Sorted Layer Ops -> CUDA Kernels

Model plugins may optionally register custom semantic naming and layer-type
classifiers via :func:`register_report_semantics` without modifying this module.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import heapq
import html
import importlib
import json
import logging
import math
import re
import sys
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from tokenspeed_kernel._profile_report_assets import REPORT_ASSETS

logger = logging.getLogger(__name__)

MODULE_META: dict[str, dict[str, str]] = {
    "MoE": {"label": "MoE", "color": "#D97706", "bg": "#FFFBEB"},
    "MLP / FFN": {"label": "MLP / FFN", "color": "#16A34A", "bg": "#F0FDF4"},
    "Attention": {"label": "Attention", "color": "#2563EB", "bg": "#EFF6FF"},
    "Indexer / Sparse": {
        "label": "Indexer / Sparse",
        "color": "#7C3AED",
        "bg": "#F5F3FF",
    },
    "Comm": {"label": "Comm", "color": "#DC2626", "bg": "#FEF2F2"},
    "Linear / GEMM": {"label": "Linear / GEMM", "color": "#0284C7", "bg": "#F0F9FF"},
    "Norm / Quant": {"label": "Norm / Quant", "color": "#475569", "bg": "#F1F5F9"},
    "LM Head / Emb": {"label": "LM Head / Emb", "color": "#059669", "bg": "#ECFDF5"},
    "Draft": {"label": "Draft", "color": "#0891B2", "bg": "#ECFEFF"},
    "Unresolved": {"label": "Unresolved", "color": "#94A3B8", "bg": "#F1F5F9"},
    "Other": {"label": "Other", "color": "#64748B", "bg": "#F8FAFC"},
}

_DYNAMIC_MODULE_PALETTE: tuple[tuple[str, str], ...] = (
    ("#0EA5E9", "#F0F9FF"),
    ("#9333EA", "#FAF5FF"),
    ("#0D9488", "#F0FDFA"),
    ("#EA580C", "#FFF7ED"),
    ("#4F46E5", "#EEF2FF"),
    ("#BE185D", "#FDF2F8"),
)

_GENERIC_CONTAINER_NAMES = frozenset(
    {"model", "layers", "blocks", "module", "modules", "forward", "net", "body"}
)
_INFRA_MODULES = frozenset(
    {
        "Comm",
        "Norm / Quant",
        "LM Head / Emb",
        "Linear / GEMM",
        "Other",
        "Draft",
        "Unresolved",
    }
)
_GENERIC_PROJECTION_FAMILIES = frozenset(
    {"gemm", "linear", "layernorm", "quant", "activation", "residual"}
)
_ATTENTION_PROJ_NAMES = frozenset(
    {
        "qkv_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj",
        "kv_b_proj",
        "kv_a_proj_with_mqa",
        "out_proj",
        "c_attn",
        "c_proj",
    }
)
_MOE_CLASS_RE = re.compile(
    r"(?:MoE|Moe)(?:Block|Layer|Experts|FFN|Router)?$"
    r"|(?:Sparse|Fused|Routed|Shared|Latent)Experts?(?:MLP|Block|Layer)?$"
    r"|Router(?:Block|Gate)?$"
)


def _is_moe_class_name(cls_name: str) -> bool:
    return bool(_MOE_CLASS_RE.search(cls_name))


def _is_single_linear_module(module_path: str, class_chain: list[str]) -> bool:
    leaf = module_path.rsplit(".", 1)[-1].lower()
    if "." not in module_path and leaf.endswith(("_proj", "_linear", "_gemm")):
        return True
    if len(class_chain) == 1 and class_chain[0].lower().endswith(
        ("linear", "projection", "proj")
    ):
        return True
    return False


def _format_dynamic_module_name(raw_segment: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", " ", raw_segment).strip("_ ")
    if not clean:
        return "Other"
    if "_" not in clean and " " not in clean and len(clean) <= 4:
        return clean.upper()
    parts = [p for p in re.split(r"[_\s]+", clean) if p]
    return " ".join(p.capitalize() for p in parts)


def _ensure_module_meta(
    module_name: str, module_meta: dict[str, dict[str, str]]
) -> None:
    if module_name in module_meta:
        return
    idx = sum(1 for k in module_meta if k not in MODULE_META)
    color, bg = _DYNAMIC_MODULE_PALETTE[idx % len(_DYNAMIC_MODULE_PALETTE)]
    module_meta[module_name] = {"label": module_name, "color": color, "bg": bg}


LAYER_TYPE_PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#7C3AED",
    "#0891B2",
    "#059669",
    "#D97706",
    "#475569",
)

# ---------------------------------------------------------------------------
# Pluggable Semantics Registry (for optional external model plugins)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportSemantics:
    """Optional model-specific layer and operator semantic classifier.

    ``classify_layer(ops, module_name, is_draft)`` returns ``(layer_type, label, color)``.
    ``label_layer_ops(ops, layer_type, is_draft)`` mutates ``module``,
    ``friendly_name``, and ``semantic_key`` on each op dict in execution order.
    ``module_meta`` may extend or override colors in :data:`MODULE_META`.
    """

    name: str
    classify_layer: (
        Callable[[list[dict[str, Any]], str, bool], tuple[str, str, str] | None] | None
    ) = None
    label_layer_ops: Callable[[list[dict[str, Any]], str, bool], None] | None = None
    module_meta: dict[str, dict[str, str]] | None = None


_REGISTERED_SEMANTICS: dict[str, ReportSemantics] = {}


def register_report_semantics(semantics: ReportSemantics) -> None:
    """Register an optional model-specific report semantics plugin."""
    if not semantics.name:
        raise ValueError("ReportSemantics.name must be non-empty")
    _REGISTERED_SEMANTICS[semantics.name] = semantics


def unregister_report_semantics(name: str) -> None:
    """Remove a previously registered report semantics plugin if present."""
    _REGISTERED_SEMANTICS.pop(name, None)


def list_report_semantics() -> tuple[str, ...]:
    """Return registered report semantics plugin names."""
    return tuple(_REGISTERED_SEMANTICS.keys())


def _resolve_semantics(spec: str | ReportSemantics | None) -> list[ReportSemantics]:
    if spec is None:
        return list(_REGISTERED_SEMANTICS.values())
    if isinstance(spec, ReportSemantics):
        return [spec]
    if spec in _REGISTERED_SEMANTICS:
        return [_REGISTERED_SEMANTICS[spec]]
    if ":" not in spec:
        raise KeyError(
            f"Unknown report semantics {spec!r}; register it or pass 'module.path:attr'"
        )
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr_name)
    if not isinstance(obj, ReportSemantics):
        raise TypeError(
            f"{spec!r} resolved to {type(obj).__name__}, expected ReportSemantics"
        )
    return [obj]


# ---------------------------------------------------------------------------
# Generic Parsing & Classification
# ---------------------------------------------------------------------------


def parse_trace_label(trace_label: str) -> dict[str, Any]:
    """Extract human-readable scope fields from a ``cupti-utilization`` trace label."""
    head = trace_label.split(" | ts.profile")[0]
    parts = [p.strip() for p in head.split("|")]
    info: dict[str, Any] = {
        "layer_token": None,
        "op_name": None,
        "module_name": None,
        "call_idx": None,
    }
    for part in parts:
        if part.startswith("layer="):
            info["layer_token"] = part[6:]
        elif part.startswith("op="):
            info["op_name"] = part[3:]
        elif part.startswith("rank="):
            match = re.search(r"call=(\d+)", part)
            if match:
                info["call_idx"] = int(match.group(1))
        elif info["module_name"] is None:
            info["module_name"] = part
    return info


def shorten_kernel_name(raw: str) -> str:
    """Shorten mangled or heavily templated CUDA kernel names for display."""
    if not raw:
        return "unknown_kernel"
    name = raw.strip()
    if name.startswith("_Z"):
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", name)
        skip = {
            "void",
            "at",
            "native",
            "cuda",
            "detail",
            "cub",
            "std",
            "c10",
            "cutlass",
            "gemm",
            "kernel",
            "device",
            "torch",
            "internal",
            "GLOBAL",
            "array",
            "BFloat16",
            "Half",
            "Float",
            "TensorInfo",
        }
        interesting = [t for t in tokens if t not in skip and not t.startswith("Li")]
        if interesting:
            keywords = (
                "kernel",
                "gemm",
                "mla",
                "attn",
                "moe",
                "norm",
                "quant",
                "topk",
                "scan",
                "reduce",
                "copy",
                "fill",
                "scatter",
                "gather",
                "index",
                "lamport",
                "alltoall",
                "allreduce",
            )
            for tok in interesting:
                low = tok.lower()
                if any(k in low for k in keywords):
                    return tok[:72]
            return "::".join(interesting[:2])[:72]
    base = re.sub(r"<[^<>]*>", "<...>", name)
    while "<...>" in base and re.search(r"<[^<>]*<\.\.\.>[^<>]*>", base):
        base = re.sub(r"<[^<>]*<\.\.\.>[^<>]*>", "<...>", base)
    base = re.sub(r"\(.*\)$", "", base).strip()
    base = re.sub(r"^(?:void|int|__global__\s+void)\s+", "", base)
    if len(base) > 76:
        base = f"{base[:73]}..."
    return base or name[:76]


def classify_op_module_generic(
    op_name: str,
    is_draft: bool = False,
    *,
    module_path: str | None = None,
    module_type: str | None = None,
    layer_id: int | None = None,
) -> str:
    """Classify an operator into a model-agnostic functional module.

    Uses cross-cutting op semantics first (communication, embeddings/sampling,
    explicit norms/quants), then PyTorch ``module_path`` / ``module_type``
    hierarchy when captured, and finally generic ``op_name`` patterns.
    """
    if is_draft:
        return "Draft"
    low = op_name.lower()
    # 1. Cross-cutting communication collectives always stay Comm.
    if any(
        tok in low
        for tok in (
            "communication.",
            "all_to_all",
            "alltoall",
            "allreduce",
            "all_reduce",
            "all_gather",
            "reduce_scatter",
            "lamport",
        )
    ):
        return "Comm"
    # 2. Explicit LM Head / Embedding / Sampling ops (evaluated before generic "topk").
    if any(
        tok in low for tok in ("embedding.", "sampling.", "lm_head", "logits", "vocab_")
    ):
        return "LM Head / Emb"
    # 3. Explicit norm / quant / activation / residual families (keeps gemm.mv_* out).
    if low.startswith(("layernorm.", "quant.", "activation.", "residual.")):
        return "Norm / Quant"
    # 4. Explicit op-level MoE & sparse indexer overrides.
    if any(
        tok in low for tok in ("moe.", "moe_", "_moe", "expert", "router", "route_gemm")
    ):
        return "MoE"
    if any(
        tok in low
        for tok in ("indexer", "topk", "sparse_mla", "sparse_attn", "sparse_attention")
    ):
        return "Indexer / Sparse"
    # 5. Structural PyTorch submodule hierarchy (path-first so model-name class
    # prefixes such as GlmMoeDsaAttention or Qwen3_5MoeMLP never hijack roles).
    if module_path or module_type:
        path_low = (module_path or "").lower()
        path_segs = [s for s in path_low.split(".") if s]
        class_chain = [c for c in (module_type or "").split("/") if c]
        cls_low = " ".join(class_chain).lower()

        # 5a. Match explicit submodule path roles first.
        if path_low:
            if any(
                tok in path_low
                for tok in (
                    "lm_head",
                    "embed",
                    "vocab",
                    "logits",
                    "sampler",
                    "sampling",
                )
            ):
                return "LM Head / Emb"
            if any(
                tok in path_low
                for tok in ("indexer", "sparse_attn", "sparse_mla", "selector")
            ):
                return "Indexer / Sparse"
            if any(tok in path_low for tok in ("moe", "expert", "router")):
                return "MoE"
            if (len(path_segs) == 1 and path_segs[0] in _ATTENTION_PROJ_NAMES) or any(
                tok in path_low
                for tok in (
                    "attn",
                    "attention",
                    "mla",
                    "mha",
                    "gqa",
                    "mamba",
                    "ssm",
                    "deltanet",
                    "gdn",
                    "conv",
                    "kv_cache",
                    "kvcache",
                    "rotary",
                    "rope",
                )
            ):
                return "Attention"
            if any(
                tok in path_low
                for tok in (
                    "mlp",
                    "ffn",
                    "feed_forward",
                    "feedforward",
                    "swiglu",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                    "gate_up_proj",
                )
            ):
                # Ambiguous FFN attribute names (e.g. self.mlp) may hold an MoE block.
                if any(_is_moe_class_name(c) for c in class_chain):
                    return "MoE"
                return "MLP / FFN"
            if any(
                tok in path_low
                for tok in (
                    "layernorm",
                    "rmsnorm",
                    "norm",
                    "quant",
                    "residual",
                    "act_fn",
                )
            ):
                return "Norm / Quant"

        # 5b. Fall back to module class names when the path itself is unrecognized/absent.
        if class_chain:
            if any(
                tok in cls_low for tok in ("lmhead", "embedding", "sampler", "logits")
            ):
                return "LM Head / Emb"
            if any(tok in cls_low for tok in ("indexer", "selector")):
                return "Indexer / Sparse"
            if any(_is_moe_class_name(c) for c in class_chain):
                return "MoE"
            if any(
                tok in cls_low
                for tok in (
                    "attention",
                    "attn",
                    "mla",
                    "mha",
                    "gqa",
                    "mamba",
                    "ssm",
                    "deltanet",
                    "gdn",
                    "conv",
                    "rotary",
                    "rope",
                )
            ):
                return "Attention"
            if any(tok in cls_low for tok in ("mlp", "ffn", "feedforward")):
                return "MLP / FFN"
            if any(tok in cls_low for tok in ("layernorm", "rmsnorm", "norm", "quant")):
                return "Norm / Quant"

        # 5c. Unknown top-level decoder-layer block (e.g. a custom hybrid sequence mixer):
        # derive a readable bucket name, excluding plain standalone linear layers.
        if (
            layer_id is not None
            and module_path
            and not _is_single_linear_module(module_path, class_chain)
        ):
            top_seg = module_path.split(".", 1)[0]
            if (
                top_seg
                and top_seg.lower() not in _GENERIC_CONTAINER_NAMES
                and not top_seg.isdigit()
            ):
                return _format_dynamic_module_name(top_seg)
    # 6. Generic op_name fallbacks when submodule context is absent or unrecognized.
    if any(
        tok in low
        for tok in (
            "attention.",
            "kvcache.",
            "conv.",
            "flash_attn",
            "mla",
            "mamba",
            "recurrent",
            "conv1d",
        )
    ):
        return "Attention"
    if any(tok in low for tok in ("gemm.", "linear.", "matmul", "bmm")):
        return "Linear / GEMM"
    if any(tok in low for tok in ("rmsnorm", "fp8_quant", "silu", "gelu", "swiglu")):
        return "Norm / Quant"
    return "Other"


def _short_module_path(module_path: str) -> str:
    parts = [p for p in module_path.split(".") if p]
    while len(parts) > 1 and parts[0].lower() in _GENERIC_CONTAINER_NAMES:
        parts = parts[1:]
    if len(parts) >= 2 and parts[0].lower() in (
        "self_attn",
        "attn",
        "attention",
        "mlp",
        "ffn",
        "moe",
    ):
        parts = parts[1:]
    return ".".join(parts[-2:]) if len(parts) > 2 else ".".join(parts)


def friendly_op_name_generic(op_name: str, *, module_path: str | None = None) -> str:
    """Create a concise readable label from ``family.op`` and optional ``module_path``."""
    family = op_name.split(".", 1)[0].lower() if "." in op_name else ""
    if "." in op_name:
        _, leaf = op_name.split(".", 1)
        base = (
            leaf.replace("_", " ")
            if family
            in (
                "communication",
                "moe",
                "attention",
                "layernorm",
                "quant",
                "embedding",
            )
            else leaf
        )
    else:
        base = op_name
    if module_path and family in _GENERIC_PROJECTION_FAMILIES:
        short_path = _short_module_path(module_path)
        if short_path:
            if family in ("layernorm", "quant", "activation", "residual"):
                return short_path
            return f"{short_path} ({base})"
    return base


def _generic_classify_layer(
    lops: list[dict[str, Any]],
    is_draft: bool,
    module_meta: dict[str, dict[str, str]] | None = None,
) -> tuple[str, str, str]:
    if is_draft:
        return ("Draft", "Draft Layer", "#0891B2")
    mods = {o["module"] for o in lops}
    has_moe = "MoE" in mods
    has_mlp = "MLP / FFN" in mods
    has_sparse = "Indexer / Sparse" in mods
    has_attn = "Attention" in mods
    custom_mixers = sorted(
        m
        for m in mods
        if m not in _INFRA_MODULES
        and m not in ("MoE", "MLP / FFN", "Indexer / Sparse", "Attention")
    )
    if custom_mixers:
        mixer = custom_mixers[0]
        color = (
            (module_meta or {}).get(mixer, {}).get("color")
            or MODULE_META.get(mixer, {}).get("color")
            or LAYER_TYPE_PALETTE[0]
        )
        if has_moe:
            return (f"{mixer} + MoE", f"{mixer} + MoE Layer", color)
        if has_mlp:
            return (f"{mixer} + MLP", f"{mixer} + MLP Layer", color)
        return (mixer, f"{mixer} Layer", color)
    if has_sparse and has_moe:
        return ("Sparse + MoE", "Sparse Attn + MoE Layer", "#7C3AED")
    if has_attn and has_moe:
        return ("Attn + MoE", "Attention + MoE Layer", "#2563EB")
    if has_sparse and has_mlp:
        return ("Sparse + MLP", "Sparse Attn + MLP Layer", "#7C3AED")
    if has_attn and has_mlp:
        return ("Attn + MLP", "Attention + MLP Layer", "#2563EB")
    if has_sparse:
        return ("Sparse Attn", "Sparse Attention Layer", "#7C3AED")
    if has_moe:
        return ("MoE", "MoE Layer", "#D97706")
    if has_mlp:
        return ("MLP", "MLP Layer", "#16A34A")
    if has_attn:
        return ("Attention", "Attention Layer", "#2563EB")
    return ("Transformer", "Transformer Layer", "#2563EB")


def _generic_semantic_key(
    module: str,
    friendly_name: str,
    op_name: str,
    module_path: str | None = None,
) -> str:
    if module_path:
        return f"{module}::{friendly_name}::{op_name}::{module_path}"
    return f"{module}::{friendly_name}::{op_name}"


def _generic_label_layer_ops(
    lops: list[dict[str, Any]],
    is_draft: bool,
    module_meta: dict[str, dict[str, str]] | None = None,
) -> None:
    moe_idx = next(
        (i for i, o in enumerate(lops) if "moe.experts" in o["op_name"]), None
    )
    for i, o in enumerate(lops):
        raw = o["op_name"]
        mpath = o.get("module_path")
        mtype = o.get("module_type")
        mod = classify_op_module_generic(
            raw,
            is_draft=is_draft,
            module_path=mpath,
            module_type=mtype,
            layer_id=o.get("layer_id"),
        )
        if module_meta is not None:
            _ensure_module_meta(mod, module_meta)
        fname = friendly_op_name_generic(raw, module_path=mpath)
        if not is_draft and mod == "Comm" and moe_idx is not None:
            if i < moe_idx:
                fname = f"{fname} (Dispatch)"
            elif i > moe_idx:
                fname = f"{fname} (Combine)"
        elif is_draft and not fname.lower().startswith("draft"):
            fname = f"Draft {fname}"
        o["module"] = mod
        o["friendly_name"] = fname
        o["semantic_key"] = _generic_semantic_key(mod, fname, raw, mpath)


def diagnose_bottleneck(
    mfu: float | None,
    mbu: float | None,
    comm_util: float | None,
    ai: float | None,
    ridge_ai: float | None,
    is_comm: bool,
    no_compute: bool,
    covered_ratio: float,
) -> dict[str, str]:
    """Classify an operator's dominant performance regime."""
    if covered_ratio < 0.01:
        return {"code": "uncovered", "label": "Uncovered", "tone": "slate"}
    if is_comm or (
        comm_util is not None
        and comm_util > 0
        and (mfu or 0.0) == 0.0
        and (mbu or 0.0) == 0.0
    ):
        return {"code": "comm", "label": "Comm-Bound", "tone": "red"}
    if no_compute or (ai is not None and ai < 1.0):
        if mbu is None:
            return {"code": "unknown", "label": "Unknown", "tone": "slate"}
        if mbu >= 0.45:
            return {"code": "memory", "label": "Memory-Bound", "tone": "blue"}
        return {"code": "latency", "label": "Latency / Launch", "tone": "amber"}
    if ridge_ai is None:
        return {"code": "unknown", "label": "Unknown", "tone": "slate"}
    if ai is not None and ai >= ridge_ai:
        if mfu is None:
            return {"code": "unknown", "label": "Unknown", "tone": "slate"}
        if mfu >= 0.40:
            return {"code": "compute", "label": "Compute-Bound", "tone": "emerald"}
        return {"code": "compute_under", "label": "Compute-Underutil", "tone": "amber"}
    if mbu is not None and mbu >= 0.45:
        return {"code": "memory", "label": "Memory-Bound", "tone": "blue"}
    if mfu is not None and mfu >= 0.40:
        return {"code": "compute", "label": "Compute-Bound", "tone": "emerald"}
    if mbu is None or ai is None:
        return {"code": "unknown", "label": "Unknown", "tone": "slate"}
    return {"code": "latency", "label": "Latency / Overhead", "tone": "amber"}


def _find_exact_trace(util_path: Path) -> Path | None:
    util_dir = util_path.parent
    prefix = util_path.name.removesuffix(".cupti-utilization.json")
    for name in (f"{prefix}.cupti.trace.json.gz", f"{prefix}.cupti.trace.json"):
        candidate = util_dir / name
        if candidate.is_file():
            return candidate
    return None


def _detect_run_files_for_util(util_path: Path) -> dict[str, Path | None]:
    util_dir = util_path.parent
    prefix = util_path.name.removesuffix(".cupti-utilization.json")
    trace_path = _find_exact_trace(util_path)
    win_exact = util_dir / f"{prefix}.window.json"
    cfg_exact = util_dir / f"{prefix}.config.json"
    win_candidates = (
        [win_exact] if win_exact.is_file() else sorted(util_dir.glob("*.window.json"))
    )
    cfg_candidates = (
        [cfg_exact] if cfg_exact.is_file() else sorted(util_dir.glob("*.config.json"))
    )
    return {
        "util": util_path,
        "trace": trace_path,
        "window": win_candidates[0] if win_candidates else None,
        "config": cfg_candidates[0] if cfg_candidates else None,
    }


def _list_util_files(run_dir: Path) -> list[Path]:
    if run_dir.is_file() and run_dir.name.endswith(".cupti-utilization.json"):
        return [run_dir]
    util_dir = (
        run_dir / "utilization" if (run_dir / "utilization").is_dir() else run_dir
    )
    if not util_dir.is_dir():
        return []
    return sorted(util_dir.glob("*.cupti-utilization.json"))


def detect_run_files(run_dir: Path) -> dict[str, Path | None]:
    """Locate ``*.cupti-utilization.json`` and its matching trace file."""
    util_files = _list_util_files(run_dir)
    if not util_files:
        return {"util": None, "trace": None, "window": None, "config": None}
    return _detect_run_files_for_util(util_files[0])


def _make_run_id(dir_name: str, summary_prefix: str) -> str:
    """Build an injective ``<dir>:<summary_prefix>`` run ID."""
    esc_dir = dir_name.replace("%", "%25").replace(":", "%3A")
    esc_prefix = summary_prefix.replace("%", "%25").replace(":", "%3A")
    return f"{esc_dir}:{esc_prefix}"


def discover_runs(root_dir: Path) -> list[dict[str, Any]]:
    """Discover profiling runs under ``root_dir``, exposing every rank/window summary."""
    runs: list[dict[str, Any]] = []
    if not root_dir.exists():
        return runs
    direct_utils = _list_util_files(root_dir)
    candidates = (
        [root_dir]
        if direct_utils
        else sorted(p for p in root_dir.iterdir() if p.is_dir())
    )
    for cand in candidates:
        util_files = _list_util_files(cand)
        if not util_files:
            continue
        multi = len(util_files) > 1
        for util_path in util_files:
            trace_path = _find_exact_trace(util_path)
            prefix = util_path.name.removesuffix(".cupti-utilization.json")
            stat = util_path.stat()
            run_entry_id = _make_run_id(cand.name, prefix)
            run_entry_name = f"{cand.name} ({prefix})" if multi else cand.name
            runs.append(
                {
                    "id": run_entry_id,
                    "name": run_entry_name,
                    "summary_prefix": prefix,
                    "dir": str(cand),
                    "util_path": str(util_path),
                    "trace_path": str(trace_path) if trace_path else None,
                    "mtime": stat.st_mtime,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                }
            )
    runs.sort(key=lambda r: (r["mtime"], r["id"]), reverse=True)
    return runs


def _parse_finite_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(f"Invalid numeric value for {field_name}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite numeric value for {field_name}: {val!r}")
    return f


def _validate_id_key(val: Any, field_name: str) -> str | int | float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (str, int, float)):
        raise ValueError(
            f"Invalid ownership ID for {field_name}: expected string or number, "
            f"got {type(val).__name__}"
        )
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"Non-finite ownership ID for {field_name}: {val!r}")
    return val


def _validate_id_list(val: Any, field_name: str) -> list[str | int | float]:
    if val is None:
        return []
    if not isinstance(val, list):
        raise ValueError(
            f"Invalid ownership ID list for {field_name}: expected list, "
            f"got {type(val).__name__}"
        )
    out: list[str | int | float] = []
    for item in val:
        checked = _validate_id_key(item, f"{field_name}[]")
        if checked is not None:
            out.append(checked)
    return out


def _load_trace(trace_path: Path | None) -> list[dict[str, Any]]:
    if trace_path is None or not trace_path.is_file():
        return []
    if trace_path.suffix == ".gz":
        with gzip.open(trace_path, "rt", encoding="utf-8") as fp:
            data = json.load(fp)
    else:
        with trace_path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
    if isinstance(data, dict):
        events = data.get("traceEvents", [])
        if not isinstance(events, list):
            raise ValueError(
                f"Invalid trace JSON in {trace_path}: 'traceEvents' must be a list"
            )
    elif isinstance(data, list):
        events = data
    else:
        raise ValueError(
            f"Invalid trace JSON in {trace_path}: expected object or event list"
        )
    for ev in events:
        if not isinstance(ev, dict):
            raise ValueError(
                f"Invalid trace event in {trace_path}: expected JSON object"
            )
        ev_args = ev.get("args")
        if ev_args is not None and not isinstance(ev_args, dict):
            raise ValueError(
                f"Invalid trace event 'args' in {trace_path}: expected JSON object"
            )
        ev_name = ev.get("name")
        if ev_name is not None and not isinstance(ev_name, str):
            raise ValueError(
                f"Invalid trace event 'name' in {trace_path}: expected string"
            )
        if "ts" in ev:
            _parse_finite_float(ev["ts"], "traceEvents[].ts")
        if "dur" in ev:
            _parse_finite_float(ev["dur"], "traceEvents[].dur")
    return events


def _weighted_avg(items: list[tuple[float, float]]) -> float:
    tot_w = sum(w for _, w in items)
    if tot_w <= 0:
        return 0.0
    return sum(v * w for v, w in items) / tot_w


def _safe_div(a: float, b: float) -> float | None:
    if b <= 0:
        return None
    return a / b


def _opt_float(val: Any) -> float | None:
    return _parse_finite_float(val, "float") if val is not None else None


def _opt_pos_float(val: Any) -> float | None:
    if val is None:
        return None
    f = _parse_finite_float(val, "positive_float")
    return f if f > 0 else None


def _collect_unavailable_reasons(
    scope: dict[str, Any], targs: dict[str, Any] | None = None
) -> list[str]:
    reasons: list[str] = []
    for src in (scope, targs or {}):
        for key in (
            "unavailable_reason",
            "mfu_missing_reason",
            "mfu_total_missing_reason",
            "mbu_missing_reason",
            "coverage_warning",
        ):
            val = src.get(key)
            if isinstance(val, str) and val and val not in reasons:
                reasons.append(val)
    return reasons


def _valid_duration_ns(
    scope: dict[str, Any], targs: dict[str, Any] | None = None
) -> float | None:
    """Return GPU duration in ns, or None when timing is missing/unavailable."""
    raw = scope.get("gpu_duration_ns")
    if raw is None:
        return None
    val = _parse_finite_float(raw, "gpu_duration_ns")
    if val <= 0.0 and _collect_unavailable_reasons(scope, targs):
        return None
    return val


def _valid_active_ns(scope: dict[str, Any], dur_ns: float | None) -> float | None:
    if dur_ns is None:
        return None
    raw = scope.get("gpu_active_ns")
    if raw is None:
        return dur_ns
    val = _parse_finite_float(raw, "gpu_active_ns")
    return val if val > 0.0 else dur_ns


def _merge_reasons(dst: list[str], src: list[str], limit: int = 8) -> None:
    for r in src:
        if r and r not in dst:
            dst.append(r)
            if len(dst) >= limit:
                return


def _is_draft_module_name(mod_name: str) -> bool:
    low = mod_name.lower()
    return low.startswith("draft.") or ".draft." in low or "draft" in low


def _to_kernel_record(rk: dict[str, Any]) -> dict[str, Any]:
    raw_name = rk.get("name") or ""
    kargs = rk.get("args") or {}
    return {
        "name": raw_name,
        "full_name": raw_name,
        "short_name": shorten_kernel_name(raw_name),
        "cat": rk.get("cat", "kernel"),
        "stream": kargs.get("stream"),
        "ts_us": float(rk.get("ts", 0.0)),
        "dur_us": float(rk.get("dur", 0.0)),
        "grid": kargs.get("grid"),
        "block": kargs.get("block"),
        "regs": kargs.get("registers per thread"),
        "smem": kargs.get("shared memory"),
        "bytes": kargs.get("bytes"),
    }


def _avg_count_value(total: int, divisor: int) -> int | float:
    if divisor <= 0:
        return 0
    if total % divisor == 0:
        return total // divisor
    return round(total / divisor, 2)


def _new_kernel_acc() -> defaultdict[str, dict[str, Any]]:
    return defaultdict(
        lambda: {
            "name": "",
            "full_name": "",
            "short_name": "",
            "cat": "kernel",
            "count": 0.0,
            "dur_us": 0.0,
            "stream": None,
            "grid": None,
            "block": None,
            "regs": None,
            "smem": None,
        }
    )


def _add_kernel_record(
    kernel_acc: dict[str, dict[str, Any]],
    k: dict[str, Any],
    *,
    calls_inc: float = 1.0,
) -> None:
    kkey = k.get("full_name") or k["name"]
    kk = kernel_acc[kkey]
    kk["name"] = kkey
    kk["full_name"] = kkey
    kk["short_name"] = k["short_name"]
    kk["cat"] = k["cat"]
    kk["count"] += calls_inc
    kk["dur_us"] += k["dur_us"]
    if kk["stream"] is None:
        kk["stream"] = k["stream"]
        kk["grid"] = k["grid"]
        kk["block"] = k["block"]
        kk["regs"] = k["regs"]
        kk["smem"] = k["smem"]


def _finalize_kernels(
    kernel_acc: dict[str, dict[str, Any]],
    divisor: int,
    op_dur_us: float | None,
    *,
    limit: int,
    calls_digits: int = 2,
    dur_digits: int = 3,
) -> tuple[list[dict[str, Any]], float]:
    klist: list[dict[str, Any]] = []
    total_k_us = 0.0
    for idx, kk in enumerate(sorted(kernel_acc.values(), key=lambda z: -z["dur_us"])):
        kd = kk["dur_us"] / divisor
        total_k_us += kd
        if idx < limit:
            klist.append(
                {
                    "name": kk["name"],
                    "full_name": kk["full_name"],
                    "short_name": kk["short_name"],
                    "cat": kk["cat"],
                    "calls": round(kk["count"] / divisor, calls_digits),
                    "dur_us": round(kd, dur_digits),
                    "pct_of_op": (
                        round((kd / op_dur_us * 100.0), 2)
                        if op_dur_us is not None and op_dur_us > 0
                        else None
                    ),
                    "stream": kk["stream"],
                    "grid": kk["grid"],
                    "block": kk["block"],
                    "regs": kk["regs"],
                    "smem": kk["smem"],
                }
            )
    return klist, total_k_us


def _new_op_metric_acc() -> dict[str, Any]:
    return {
        "flops_valid_sum": 0.0,
        "flops_rate_sum": 0.0,
        "flops_valid_dur": 0.0,
        "flops_valid_count": 0,
        "flops_missing_count": 0,
        "hbm_valid_sum": 0.0,
        "hbm_rate_sum": 0.0,
        "hbm_valid_dur": 0.0,
        "hbm_valid_count": 0,
        "hbm_missing_count": 0,
        "ai_flops_sum": 0.0,
        "ai_hbm_sum": 0.0,
        "any_unavail": False,
        "unavailable_reasons": [],
        "mfu_w": [],
        "mbu_w": [],
        "comm_w": [],
        "ctypes": Counter(),
        "kernel_acc": _new_kernel_acc(),
    }


def _add_op_metric_sample(
    acc: dict[str, Any],
    *,
    dur: float | None,
    flops: float | None,
    hbm_bytes: float | None,
    mfu: float | None,
    mbu: float | None,
    comm_util: float | None,
    unavailable_reasons: list[str] | None,
    has_unavailable_cost: bool = False,
    mfu_by_compute_type: dict[str, Any] | None = None,
    compute_type: str | None = None,
    kernels: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    use_kernel_calls: bool = False,
) -> None:
    valid_dur = dur if (dur is not None and dur > 0.0) else None
    if flops is not None:
        acc["flops_valid_sum"] += flops
        acc["flops_valid_count"] += 1
        if valid_dur is not None:
            acc["flops_rate_sum"] += flops
            acc["flops_valid_dur"] += valid_dur
    else:
        acc["flops_missing_count"] += 1
    if hbm_bytes is not None:
        acc["hbm_valid_sum"] += hbm_bytes
        acc["hbm_valid_count"] += 1
        if valid_dur is not None:
            acc["hbm_rate_sum"] += hbm_bytes
            acc["hbm_valid_dur"] += valid_dur
    else:
        acc["hbm_missing_count"] += 1
    if flops is not None and hbm_bytes is not None:
        acc["ai_flops_sum"] += flops
        acc["ai_hbm_sum"] += hbm_bytes
    if has_unavailable_cost:
        acc["any_unavail"] = True
    _merge_reasons(acc["unavailable_reasons"], unavailable_reasons or [])
    if valid_dur is not None:
        if mfu is not None:
            acc["mfu_w"].append((float(mfu), valid_dur))
        if mbu is not None:
            acc["mbu_w"].append((float(mbu), valid_dur))
        if comm_util is not None:
            acc["comm_w"].append((float(comm_util), valid_dur))
        if mfu_by_compute_type:
            for ct, v in mfu_by_compute_type.items():
                if v:
                    acc["ctypes"][ct] += float(v) * valid_dur
        elif compute_type:
            acc["ctypes"][compute_type] += valid_dur
    for k in kernels:
        _add_kernel_record(
            acc["kernel_acc"],
            k,
            calls_inc=k["calls"] if use_kernel_calls else 1.0,
        )


def _compute_op_metrics(
    acc: dict[str, Any],
    *,
    dur_unit_to_sec: float,
    compute_peaks: dict[str, float],
    per_unit_divisor: float = 1.0,
) -> dict[str, Any]:
    fl: float | None = (
        (acc["flops_valid_sum"] / per_unit_divisor)
        if acc["flops_valid_count"] > 0 and per_unit_divisor > 0
        else None
    )
    hb: float | None = (
        (acc["hbm_valid_sum"] / per_unit_divisor)
        if acc["hbm_valid_count"] > 0 and per_unit_divisor > 0
        else None
    )
    ai = (acc["ai_flops_sum"] / acc["ai_hbm_sum"]) if acc["ai_hbm_sum"] > 0 else None
    tflops: float | None = (
        (acc["flops_rate_sum"] / (acc["flops_valid_dur"] * dur_unit_to_sec) / 1e12)
        if acc["flops_valid_count"] > 0 and acc["flops_valid_dur"] > 0
        else None
    )
    bw_tbs: float | None = (
        (acc["hbm_rate_sum"] / (acc["hbm_valid_dur"] * dur_unit_to_sec) / 1e12)
        if acc["hbm_valid_count"] > 0 and acc["hbm_valid_dur"] > 0
        else None
    )
    has_unavail = (
        acc["flops_missing_count"] > 0
        or acc["hbm_missing_count"] > 0
        or acc["any_unavail"]
    )
    partial = has_unavail and (
        acc["flops_valid_count"] > 0 or acc["hbm_valid_count"] > 0
    )
    mfu_v = _weighted_avg(acc["mfu_w"]) if acc["mfu_w"] else None
    mbu_v = _weighted_avg(acc["mbu_w"]) if acc["mbu_w"] else None
    comm_v = _weighted_avg(acc["comm_w"]) if acc["comm_w"] else None
    dom_ct = acc["ctypes"].most_common(1)[0][0] if acc["ctypes"] else None
    peak_for_op = compute_peaks.get(dom_ct) if dom_ct else None
    return {
        "flops": fl,
        "hbm_bytes": hb,
        "ai": ai,
        "tflops": tflops,
        "bw_tbs": bw_tbs,
        "has_unavail": has_unavail,
        "partial": partial,
        "mfu_v": mfu_v,
        "mbu_v": mbu_v,
        "comm_v": comm_v,
        "dom_ct": dom_ct,
        "peak_for_op": peak_for_op,
    }


# ---------------------------------------------------------------------------
# Core Report Aggregation
# ---------------------------------------------------------------------------


def build_collection_stats(
    run_dir: str | Path,
    *,
    semantics: str | ReportSemantics | None = None,
) -> dict[str, Any]:
    """Parse ``cupti-utilization.json`` and optional trace into a structured report."""
    run_path = Path(run_dir)
    all_util_files = _list_util_files(run_path)
    if not all_util_files:
        raise FileNotFoundError(f"No *.cupti-utilization.json found in {run_path}")
    files = _detect_run_files_for_util(all_util_files[0])
    omitted_summaries = [p.name for p in all_util_files[1:]]

    active_semantics = _resolve_semantics(semantics)
    merged_module_meta = dict(MODULE_META)
    for plugin in active_semantics:
        if plugin.module_meta:
            merged_module_meta.update(plugin.module_meta)

    with files["util"].open("r", encoding="utf-8") as fp:
        util = json.load(fp)
    if not isinstance(util, dict) or not isinstance(util.get("scopes"), list):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {files['util']}: missing 'scopes' list"
        )
    if any(not isinstance(s, dict) for s in util["scopes"]):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {files['util']}: scope entries must be JSON objects"
        )
    for s in util["scopes"]:
        if not isinstance(s.get("trace_label"), str) or not s["trace_label"]:
            raise ValueError(
                f"Invalid cupti-utilization JSON in {files['util']}: scope missing string 'trace_label'"
            )
        _validate_id_key(s.get("step_id"), "scopes[].step_id")
        _validate_id_key(s.get("iter_id"), "scopes[].iter_id")
        _validate_id_key(s.get("layer_id"), "scopes[].layer_id")

    raw_hw = util.get("hardware")
    if raw_hw is not None and not isinstance(raw_hw, dict):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {files['util']}: 'hardware' must be a JSON object"
        )
    hw = raw_hw or {}
    raw_peaks = hw.get("compute_flops_per_second")
    if raw_peaks is not None and not isinstance(raw_peaks, dict):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {files['util']}: 'compute_flops_per_second' must be a JSON object"
        )
    compute_peaks: dict[str, float] = {}
    for k, v in (raw_peaks or {}).items():
        pv = _opt_pos_float(v)
        if pv is not None:
            compute_peaks[k] = pv
    hbm_peak: float | None = _opt_pos_float(hw.get("hbm_bytes_per_second"))
    bf16_peak: float | None = compute_peaks.get("bf16_tensor")
    fp8_peak: float | None = compute_peaks.get("fp8_e4m3_tensor")
    fp32_peak: float | None = compute_peaks.get("fp32_simt")
    tf32_peak: float | None = compute_peaks.get("tf32_tensor")
    ridge_bf16: float | None = (
        bf16_peak / hbm_peak if bf16_peak is not None and hbm_peak is not None else None
    )
    ridge_fp8: float | None = (
        fp8_peak / hbm_peak if fp8_peak is not None and hbm_peak is not None else None
    )

    # Load timeline events for exact Op <-> GPU kernel attribution
    trace_events = _load_trace(files["trace"])
    ts_event_by_key: dict[tuple[str, Any], dict[str, Any]] = {}
    gpu_events: list[dict[str, Any]] = []
    for ev in trace_events:
        cat = ev.get("cat")
        if cat == "tokenspeed":
            args = ev.get("args") or {}
            scope_label = _validate_id_key(
                args.get("scope"), "traceEvents[].args.scope"
            )
            ev_step_id = _validate_id_key(
                args.get("step_id"), "traceEvents[].args.step_id"
            )
            for id_field in (
                "scope_id",
                "op_id",
                "external_id",
                "ext_id",
                "correlation",
                "corr_id",
                "stream",
                "device",
            ):
                _validate_id_key(args.get(id_field), f"traceEvents[].args.{id_field}")
            for list_field in ("correlations", "graph_node_ids", "streams"):
                _validate_id_list(
                    args.get(list_field), f"traceEvents[].args.{list_field}"
                )
            if scope_label:
                ts_event_by_key[(str(scope_label), ev_step_id)] = ev
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_events.append(ev)

    gpu_events.sort(key=lambda e: float(e.get("ts", 0.0)))
    gpu_ts = [float(e.get("ts", 0.0)) for e in gpu_events]
    gpu_max_end: list[float] = []
    cur_max = -1.0
    gpu_by_step_id: dict[Any, list[int]] = defaultdict(list)
    # Fallback ownership indices queried ONLY when a step has no trace spans
    # (eff_span is None), keeping timed multi-replay traces strictly O(M log M).
    # Unstepped indices avoid cross-step scans when step_id is known; full
    # indices recover unique owners when a summary has neither step_id nor spans.
    gpu_unstepped_by_scope_label: dict[Any, list[int]] = defaultdict(list)
    gpu_unstepped_by_scope_id: dict[Any, list[int]] = defaultdict(list)
    gpu_unstepped_by_ext_id: dict[Any, list[int]] = defaultdict(list)
    gpu_unstepped_by_corr_id: dict[Any, list[int]] = defaultdict(list)
    gpu_unstepped_by_graph_node_id: dict[Any, list[int]] = defaultdict(list)
    gpu_all_by_scope_label: dict[Any, list[int]] = defaultdict(list)
    gpu_all_by_scope_id: dict[Any, list[int]] = defaultdict(list)
    gpu_all_by_ext_id: dict[Any, list[int]] = defaultdict(list)
    gpu_all_by_corr_id: dict[Any, list[int]] = defaultdict(list)
    gpu_all_by_graph_node_id: dict[Any, list[int]] = defaultdict(list)
    for g_idx, ev in enumerate(gpu_events):
        end = float(ev.get("ts", 0.0)) + float(ev.get("dur", 0.0))
        if end > cur_max:
            cur_max = end
        gpu_max_end.append(cur_max)
        kargs = ev.get("args") or {}
        _validate_id_key(kargs.get("stream"), "traceEvents[].args.stream")
        _validate_id_key(kargs.get("device"), "traceEvents[].args.device")
        kstep = _validate_id_key(kargs.get("step_id"), "traceEvents[].args.step_id")
        if kstep is not None:
            gpu_by_step_id[kstep].append(g_idx)
        ks_primary = _validate_id_key(kargs.get("scope"), "traceEvents[].args.scope")
        ks_alt = _validate_id_key(kargs.get("op_scope"), "traceEvents[].args.op_scope")
        ks = ks_primary or ks_alt
        if ks is not None:
            gpu_all_by_scope_label[ks].append(g_idx)
            if kstep is None:
                gpu_unstepped_by_scope_label[ks].append(g_idx)
        ksid = _validate_id_key(kargs.get("scope_id"), "traceEvents[].args.scope_id")
        ksid_alt = _validate_id_key(kargs.get("op_id"), "traceEvents[].args.op_id")
        if ksid is None:
            ksid = ksid_alt
        if ksid is not None:
            gpu_all_by_scope_id[ksid].append(g_idx)
            if kstep is None:
                gpu_unstepped_by_scope_id[ksid].append(g_idx)
        kext = _validate_id_key(
            kargs.get("external_id"), "traceEvents[].args.external_id"
        )
        kext_alt = _validate_id_key(kargs.get("ext_id"), "traceEvents[].args.ext_id")
        if kext is None:
            kext = kext_alt
        if kext is not None:
            gpu_all_by_ext_id[kext].append(g_idx)
            if kstep is None:
                gpu_unstepped_by_ext_id[kext].append(g_idx)
        kcorr = _validate_id_key(
            kargs.get("correlation"), "traceEvents[].args.correlation"
        )
        kcorr_alt = _validate_id_key(kargs.get("corr_id"), "traceEvents[].args.corr_id")
        if kcorr is None:
            kcorr = kcorr_alt
        if kcorr is not None:
            gpu_all_by_corr_id[kcorr].append(g_idx)
            if kstep is None:
                gpu_unstepped_by_corr_id[kcorr].append(g_idx)
        kgnid = _validate_id_key(
            kargs.get("orig_graph_node_id"), "traceEvents[].args.orig_graph_node_id"
        )
        kgnid_alt = _validate_id_key(
            kargs.get("graph_node_id"), "traceEvents[].args.graph_node_id"
        )
        if kgnid is None:
            kgnid = kgnid_alt
        if kgnid is not None:
            gpu_all_by_graph_node_id[kgnid].append(g_idx)
            if kstep is None:
                gpu_unstepped_by_graph_node_id[kgnid].append(g_idx)

    # Track how many distinct steps/iterations across the whole summary own
    # each explicit key, so spanless steps can narrow multiple ops within one
    # step via correlation/graph_node_id while still rejecting keys repeated
    # across steps without a time window or matching step_id.
    global_op_key_steps: dict[tuple[str, Any], set[Any]] = defaultdict(set)
    for sc in util["scopes"]:
        if sc.get("kind") != "op":
            continue
        lbl = sc["trace_label"]
        sc_sid = sc.get("step_id")
        sc_skey = sc_sid if sc_sid is not None else f"iter-{sc.get('iter_id')}"
        tev_sc = ts_event_by_key.get((lbl, sc_sid))
        targs_sc = (tev_sc or {}).get("args") or {}
        global_op_key_steps[("scope", lbl)].add(sc_skey)
        for sid_key in ("scope_id", "op_id"):
            val = _validate_id_key(sc.get(sid_key), f"scopes[].{sid_key}")
            tval = _validate_id_key(
                targs_sc.get(sid_key), f"traceEvents[].args.{sid_key}"
            )
            if val is None:
                val = tval
            if val is not None:
                global_op_key_steps[("scope_id", val)].add(sc_skey)
        for ext_key in ("external_id", "ext_id"):
            val = _validate_id_key(sc.get(ext_key), f"scopes[].{ext_key}")
            tval = _validate_id_key(
                targs_sc.get(ext_key), f"traceEvents[].args.{ext_key}"
            )
            if val is None:
                val = tval
            if val is not None:
                global_op_key_steps[("ext_id", val)].add(sc_skey)
        for corr_key in ("correlation", "corr_id"):
            val = _validate_id_key(sc.get(corr_key), f"scopes[].{corr_key}")
            tval = _validate_id_key(
                targs_sc.get(corr_key), f"traceEvents[].args.{corr_key}"
            )
            if val is None:
                val = tval
            if val is not None:
                global_op_key_steps[("corr_id", val)].add(sc_skey)
        sc_corrs = _validate_id_list(sc.get("correlations"), "scopes[].correlations")
        ta_corrs = _validate_id_list(
            targs_sc.get("correlations"), "traceEvents[].args.correlations"
        )
        for val in ta_corrs or sc_corrs:
            global_op_key_steps[("corr_id", val)].add(sc_skey)
        sc_gnids = _validate_id_list(
            sc.get("graph_node_ids"), "scopes[].graph_node_ids"
        )
        ta_gnids = _validate_id_list(
            targs_sc.get("graph_node_ids"), "traceEvents[].args.graph_node_ids"
        )
        for val in ta_gnids or sc_gnids:
            global_op_key_steps[("graph_node_id", val)].add(sc_skey)

    global_assigned_gpu: set[int] = set()

    def find_gpu_event_indices_in_span(t0: float, t1: float) -> list[int]:
        if not gpu_events or t1 < t0:
            return []
        eps = 0.1
        lo = bisect.bisect_left(gpu_max_end, t0 - eps)
        hi = bisect.bisect_right(gpu_ts, t1 + eps)
        matched: list[int] = []
        for idx in range(lo, hi):
            ev = gpu_events[idx]
            ets = float(ev.get("ts", 0.0))
            edur = float(ev.get("dur", 0.0))
            mid = ets + 0.5 * edur
            if (t0 - eps) <= mid <= (t1 + eps):
                matched.append(idx)
        return matched

    def find_gpu_events_in_span(t0: float, t1: float) -> list[dict[str, Any]]:
        return [gpu_events[i] for i in find_gpu_event_indices_in_span(t0, t1)]

    def attribute_step_kernels(
        op_infos: list[dict[str, Any]],
        step_id: str | None,
        step_span: tuple[float, float] | None,
    ) -> dict[int, list[dict[str, Any]]]:
        """Attribute GPU kernel/memory events to ops in one step without double-charging.

        Two-pass attribution:

        1. Optional explicit-ownership join (for Kineto or custom exporters that
           emit ``scope``/``scope_id``/``external_id``/``graph_node_ids``/
           ``correlation`` on op scopes or trace args), bounded strictly to the
           step/replay interval or matching ``step_id``.
        2. O((N + M) log N) time-ordered interval sweep used for standard
           ``tokenspeed.cupti_utilization/v1`` traces (where GPU events carry
           ``device``, ``stream``, ``correlation``, ``graph_id``,
           ``graph_node_id``, ``orig_graph_node_id`` and op spans carry
           ``scope`` and ``step_id``). Unambiguous single-op and exact-boundary
           anchor events infer each op's GPU stream(s) before resolving
           concurrent multi-stream overlaps.
        """
        assigned_by_op: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if not gpu_events or not op_infos:
            return assigned_by_op

        by_scope_label: dict[str, list[int]] = defaultdict(list)
        by_scope_id: dict[Any, list[int]] = defaultdict(list)
        by_ext_id: dict[Any, list[int]] = defaultdict(list)
        by_corr_id: dict[Any, list[int]] = defaultdict(list)
        by_graph_node_id: dict[Any, list[int]] = defaultdict(list)
        op_span_info: dict[int, tuple[float, float, set[Any], Any, Any]] = {}
        span_ops: list[tuple[int, float, float, set[Any], Any, Any]] = []
        inferred_op_streams: dict[int, set[Any]] = defaultdict(set)
        min_ts = float("inf")
        max_end = float("-inf")

        def _add_index(mapping: dict[Any, list[int]], key: Any, op_idx: int) -> None:
            # op_idx is added monotonically, so checking the last entry is O(1).
            bucket = mapping[key]
            if not bucket or bucket[-1] != op_idx:
                bucket.append(op_idx)

        for op_idx, info in enumerate(op_infos):
            oscope = info["scope"]
            targs = info["trace_args"]
            tev = info["trace_event"]
            lbl = oscope["trace_label"]
            _add_index(by_scope_label, lbl, op_idx)

            # Optional explicit ownership keys (when emitted by custom/Kineto exporters).
            for sid_key in ("scope_id", "op_id"):
                sid_val = oscope.get(sid_key)
                if sid_val is None:
                    sid_val = targs.get(sid_key)
                if sid_val is not None:
                    _add_index(by_scope_id, sid_val, op_idx)

            for ext_key in ("external_id", "ext_id"):
                ext_val = oscope.get(ext_key)
                if ext_val is None:
                    ext_val = targs.get(ext_key)
                if ext_val is not None:
                    _add_index(by_ext_id, ext_val, op_idx)

            for corr_key in ("correlation", "corr_id"):
                cval = oscope.get(corr_key)
                if cval is None:
                    cval = targs.get(corr_key)
                if cval is not None:
                    _add_index(by_corr_id, cval, op_idx)
            for cval in targs.get("correlations") or oscope.get("correlations") or ():
                if cval is not None:
                    _add_index(by_corr_id, cval, op_idx)

            for gnid in (
                targs.get("graph_node_ids") or oscope.get("graph_node_ids") or ()
            ):
                if gnid is not None:
                    _add_index(by_graph_node_id, gnid, op_idx)

            ts_us = info["ts_us"]
            dur_us = info["dur_us_trace"]
            if ts_us is not None and dur_us is not None:
                end_us = ts_us + dur_us
                if ts_us < min_ts:
                    min_ts = ts_us
                if end_us > max_end:
                    max_end = end_us
                op_streams: set[Any] = set()
                if targs.get("stream") is not None:
                    op_streams.add(targs["stream"])
                for st in targs.get("streams") or ():
                    if st is not None:
                        op_streams.add(st)
                op_dev = targs.get("device")
                op_pid = tev.get("pid") if tev else None
                span_entry = (ts_us, end_us, op_streams, op_dev, op_pid)
                op_span_info[op_idx] = span_entry
                span_ops.append((op_idx, ts_us, end_us, op_streams, op_dev, op_pid))

        eff_span: tuple[float, float] | None = None
        if min_ts <= max_end:
            eff_span = (min_ts, max_end)
            if step_span is not None:
                eff_span = (
                    min(eff_span[0], step_span[0]),
                    max(eff_span[1], step_span[1]),
                )
        elif step_span is not None:
            eff_span = step_span

        candidate_indices: set[int] = set()
        if eff_span is not None:
            candidate_indices.update(
                find_gpu_event_indices_in_span(eff_span[0] - 1.0, eff_span[1] + 1.0)
            )
            if step_id is not None:
                candidate_indices.update(gpu_by_step_id.get(step_id, ()))
        elif step_id is not None:
            candidate_indices.update(gpu_by_step_id.get(step_id, ()))
            for lbl in by_scope_label:
                if len(global_op_key_steps[("scope", lbl)]) == 1:
                    candidate_indices.update(gpu_unstepped_by_scope_label.get(lbl, ()))
            for sid_val in by_scope_id:
                if len(global_op_key_steps[("scope_id", sid_val)]) == 1:
                    candidate_indices.update(gpu_unstepped_by_scope_id.get(sid_val, ()))
            for ext_val in by_ext_id:
                if len(global_op_key_steps[("ext_id", ext_val)]) == 1:
                    candidate_indices.update(gpu_unstepped_by_ext_id.get(ext_val, ()))
            for cval in by_corr_id:
                if len(global_op_key_steps[("corr_id", cval)]) == 1:
                    candidate_indices.update(gpu_unstepped_by_corr_id.get(cval, ()))
            for gnid in by_graph_node_id:
                if len(global_op_key_steps[("graph_node_id", gnid)]) == 1:
                    candidate_indices.update(
                        gpu_unstepped_by_graph_node_id.get(gnid, ())
                    )
        else:
            for lbl in by_scope_label:
                if len(global_op_key_steps[("scope", lbl)]) == 1:
                    candidate_indices.update(gpu_all_by_scope_label.get(lbl, ()))
            for sid_val in by_scope_id:
                if len(global_op_key_steps[("scope_id", sid_val)]) == 1:
                    candidate_indices.update(gpu_all_by_scope_id.get(sid_val, ()))
            for ext_val in by_ext_id:
                if len(global_op_key_steps[("ext_id", ext_val)]) == 1:
                    candidate_indices.update(gpu_all_by_ext_id.get(ext_val, ()))
            for cval in by_corr_id:
                if len(global_op_key_steps[("corr_id", cval)]) == 1:
                    candidate_indices.update(gpu_all_by_corr_id.get(cval, ()))
            for gnid in by_graph_node_id:
                if len(global_op_key_steps[("graph_node_id", gnid)]) == 1:
                    candidate_indices.update(gpu_all_by_graph_node_id.get(gnid, ()))

        eps = 0.1
        bucket_sets: dict[int, set[int]] = {}
        intersect_cache: dict[tuple[int, int], list[int]] = {}
        bucket_spans: dict[int, tuple[list[int], list[float], list[float]]] = {}

        def _get_bucket_set(bucket: list[int]) -> set[int]:
            bid = id(bucket)
            cached = bucket_sets.get(bid)
            if cached is None:
                cached = set(bucket)
                bucket_sets[bid] = cached
            return cached

        def _intersect_buckets(primary: list[int], secondary: list[int]) -> list[int]:
            ckey = (id(primary), id(secondary))
            cached = intersect_cache.get(ckey)
            if cached is not None:
                return cached
            if len(primary) <= len(secondary):
                sec_set = _get_bucket_set(secondary)
                out = [i for i in primary if i in sec_set]
            else:
                pri_set = _get_bucket_set(primary)
                out = [i for i in secondary if i in pri_set]
            intersect_cache[ckey] = out
            return out

        def _get_span_index(
            bucket: list[int],
        ) -> tuple[list[int], list[float], list[float]]:
            bid = id(bucket)
            cached = bucket_spans.get(bid)
            if cached is not None:
                return cached
            with_spans = [
                (op_span_info[i][0], op_span_info[i][1], i)
                for i in bucket
                if i in op_span_info
            ]
            with_spans.sort(key=lambda item: (item[0], item[2]))
            op_ids: list[int] = []
            starts: list[float] = []
            max_ends: list[float] = []
            cur_max_end = float("-inf")
            for t0, t1, op_idx in with_spans:
                op_ids.append(op_idx)
                starts.append(t0)
                if t1 > cur_max_end:
                    cur_max_end = t1
                max_ends.append(cur_max_end)
            cached = (op_ids, starts, max_ends)
            bucket_spans[bid] = cached
            return cached

        def _pick_best_owner(
            cands: list[int],
            ev: dict[str, Any],
            kargs: dict[str, Any],
            ets: float,
            eend: float,
            mid: float,
        ) -> int | None:
            if not cands:
                return None
            if len(cands) == 1:
                return cands[0]
            narrowed = cands
            k_gnid = kargs.get("orig_graph_node_id")
            if k_gnid is None:
                k_gnid = kargs.get("graph_node_id")
            if k_gnid is not None:
                gn_bucket = by_graph_node_id.get(k_gnid)
                if gn_bucket and gn_bucket is not narrowed:
                    gn_matches = _intersect_buckets(narrowed, gn_bucket)
                    if len(gn_matches) == 1:
                        return gn_matches[0]
                    if gn_matches:
                        narrowed = gn_matches
            k_corr = kargs.get("correlation")
            if k_corr is None:
                k_corr = kargs.get("corr_id")
            if k_corr is not None:
                corr_bucket = by_corr_id.get(k_corr)
                if corr_bucket and corr_bucket is not narrowed:
                    corr_matches = _intersect_buckets(narrowed, corr_bucket)
                    if len(corr_matches) == 1:
                        return corr_matches[0]
                    if corr_matches:
                        narrowed = corr_matches

            span_ids, span_starts, span_max_ends = _get_span_index(narrowed)
            if not span_ids:
                return None
            lo = bisect.bisect_left(span_max_ends, mid - eps)
            hi = bisect.bisect_right(span_starts, mid + eps)
            if lo >= hi:
                return None

            k_stream = kargs.get("stream")
            k_dev = kargs.get("device")
            k_pid = ev.get("pid")
            best_key: tuple[int, int, int, float, float, int] | None = None
            best_op: int | None = None
            for pos in range(lo, hi):
                op_idx = span_ids[pos]
                t0, t1, op_streams, op_dev, op_pid = op_span_info[op_idx]
                if not ((t0 - eps) <= mid <= (t1 + eps)):
                    continue
                stream_rank = (
                    0 if (k_stream is not None and k_stream in op_streams) else 1
                )
                dev_rank = (
                    0
                    if (
                        (k_dev is not None and op_dev is not None and k_dev == op_dev)
                        or (
                            k_pid is not None and op_pid is not None and k_pid == op_pid
                        )
                    )
                    else 1
                )
                contained_rank = 0 if ((t0 - eps) <= ets and eend <= (t1 + eps)) else 1
                span_dur = max(0.0, t1 - t0)
                mid_dist = abs((0.5 * (t0 + t1)) - mid)
                cand_key = (
                    contained_rank,
                    stream_rank,
                    dev_rank,
                    span_dur,
                    mid_dist,
                    op_idx,
                )
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_op = op_idx
            return best_op

        # Pass 1: explicit ownership join bounded to this step/replay interval
        for g_idx in sorted(candidate_indices):
            if g_idx in global_assigned_gpu:
                continue
            ev = gpu_events[g_idx]
            kargs = ev.get("args") or {}
            k_step = kargs.get("step_id")
            if step_id is not None and k_step is not None and k_step != step_id:
                continue

            ets = float(ev.get("ts", 0.0))
            edur = float(ev.get("dur", 0.0))
            eend = ets + edur
            mid = ets + 0.5 * edur
            in_step_span = eff_span is None or (eff_span[0] - 1.0) <= mid <= (
                eff_span[1] + 1.0
            )
            # Without a matching step_id, repeated scope/ID keys must fall inside
            # this step's replay interval so kernels from other steps are never stolen.
            step_confirmed = (step_id is not None and k_step == step_id) or in_step_span
            if not step_confirmed:
                continue

            # Without a time window, require a globally unique owner key unless
            # both step and GPU event carry a matching step_id.
            require_unique_global = eff_span is None and (
                step_id is None or k_step is None
            )

            def _key_allowed(kind: str, val: Any) -> bool:
                return (not require_unique_global) or (
                    len(global_op_key_steps[(kind, val)]) == 1
                )

            owner: int | None = None
            k_scope = kargs.get("scope") or kargs.get("op_scope")
            if (
                k_scope is not None
                and k_scope in by_scope_label
                and _key_allowed("scope", k_scope)
            ):
                owner = _pick_best_owner(
                    by_scope_label[k_scope], ev, kargs, ets, eend, mid
                )
            k_sid = kargs.get("scope_id")
            if k_sid is None:
                k_sid = kargs.get("op_id")
            if (
                owner is None
                and k_sid is not None
                and k_sid in by_scope_id
                and _key_allowed("scope_id", k_sid)
            ):
                owner = _pick_best_owner(by_scope_id[k_sid], ev, kargs, ets, eend, mid)
            # Do not let external/graph/correlation IDs override an explicit foreign scope.
            has_explicit_scope = k_scope is not None or k_sid is not None
            if owner is None and not has_explicit_scope:
                k_ext = kargs.get("external_id")
                if k_ext is None:
                    k_ext = kargs.get("ext_id")
                if (
                    k_ext is not None
                    and k_ext in by_ext_id
                    and _key_allowed("ext_id", k_ext)
                ):
                    owner = _pick_best_owner(
                        by_ext_id[k_ext], ev, kargs, ets, eend, mid
                    )
            if (
                owner is None
                and not has_explicit_scope
                and by_graph_node_id
                and (
                    (step_id is not None and k_step == step_id)
                    or (in_step_span and eff_span is not None)
                    or require_unique_global
                )
            ):
                k_gnid = kargs.get("orig_graph_node_id")
                if k_gnid is None:
                    k_gnid = kargs.get("graph_node_id")
                if (
                    k_gnid is not None
                    and k_gnid in by_graph_node_id
                    and _key_allowed("graph_node_id", k_gnid)
                ):
                    owner = _pick_best_owner(
                        by_graph_node_id[k_gnid], ev, kargs, ets, eend, mid
                    )
            if owner is None and not has_explicit_scope:
                k_corr = kargs.get("correlation")
                if k_corr is None:
                    k_corr = kargs.get("corr_id")
                if (
                    k_corr is not None
                    and k_corr in by_corr_id
                    and _key_allowed("corr_id", k_corr)
                ):
                    owner = _pick_best_owner(
                        by_corr_id[k_corr], ev, kargs, ets, eend, mid
                    )

            if owner is not None:
                assigned_by_op[owner].append(_to_kernel_record(ev))
                global_assigned_gpu.add(g_idx)
                k_stream = kargs.get("stream")
                if k_stream is not None:
                    inferred_op_streams[owner].add(k_stream)

        # Pass 2: time-ordered interval sweep — at most one owning op per GPU event
        if not span_ops:
            return assigned_by_op

        span_ops.sort(key=lambda item: (item[1], item[0]))
        fallback_events: list[tuple[float, int, dict[str, Any]]] = []
        for g_idx in candidate_indices:
            if g_idx in global_assigned_gpu:
                continue
            ev = gpu_events[g_idx]
            kargs = ev.get("args") or {}
            # Do not steal a kernel explicitly owned by another scope or step
            if (
                kargs.get("scope") is not None
                or kargs.get("op_scope") is not None
                or kargs.get("scope_id") is not None
                or kargs.get("op_id") is not None
            ):
                continue
            k_step = kargs.get("step_id")
            if step_id is not None and k_step is not None and k_step != step_id:
                continue
            ets = float(ev.get("ts", 0.0))
            edur = float(ev.get("dur", 0.0))
            fallback_events.append((ets + 0.5 * edur, g_idx, ev))

        fallback_events.sort(key=lambda item: (item[0], item[1]))
        n_spans = len(span_ops)

        def _iter_active_spans(events: list[tuple[float, int, dict[str, Any]]]):
            heap: list[tuple[float, int, float, float, set[Any], Any, Any]] = []
            ptr = 0
            for mid, g_idx, ev in events:
                if g_idx in global_assigned_gpu:
                    continue
                while ptr < n_spans and (span_ops[ptr][1] - eps) <= mid:
                    op_idx, t0, t1, op_streams, op_dev, op_pid = span_ops[ptr]
                    if (t1 + eps) >= mid:
                        heapq.heappush(
                            heap,
                            (t1 + eps, op_idx, t0, t1, op_streams, op_dev, op_pid),
                        )
                    ptr += 1
                while heap and heap[0][0] < mid:
                    heapq.heappop(heap)
                if heap:
                    yield mid, g_idx, ev, heap

        def _explicit_stream_dev_match(
            op_streams: set[Any],
            op_dev: Any,
            k_stream: Any,
            k_dev: Any,
        ) -> bool:
            if k_stream is None or k_stream not in op_streams:
                return False
            if k_dev is not None and op_dev is not None and k_dev != op_dev:
                return False
            return True

        def _span_contains(t0: float, t1: float, ets: float, eend: float) -> bool:
            return (t0 - eps) <= ets and eend <= (t1 + eps)

        # Micro-pass 2a: unambiguous single-enclosing events (keeps O(active) memory)
        ambiguous_events: list[tuple[float, int, dict[str, Any]]] = []
        for mid, g_idx, ev, active_heap in _iter_active_spans(fallback_events):
            if len(active_heap) == 1:
                _, op_idx, t0, t1, _, _, _ = active_heap[0]
                ets = float(ev.get("ts", 0.0))
                eend = ets + float(ev.get("dur", 0.0))
                if not _span_contains(t0, t1, ets, eend):
                    continue
                assigned_by_op[op_idx].append(_to_kernel_record(ev))
                global_assigned_gpu.add(g_idx)
                k_stream = (ev.get("args") or {}).get("stream")
                if k_stream is not None:
                    inferred_op_streams[op_idx].add(k_stream)
            else:
                ambiguous_events.append((mid, g_idx, ev))

        if not ambiguous_events:
            return assigned_by_op

        # Micro-pass 2b-1: exact both-boundary anchors (single-kernel overlapped ops)
        for _mid, g_idx, ev, active_heap in _iter_active_spans(ambiguous_events):
            kargs = ev.get("args") or {}
            k_stream = kargs.get("stream")
            k_dev = kargs.get("device")
            ets = float(ev.get("ts", 0.0))
            eend = ets + float(ev.get("dur", 0.0))
            explicit_matches = [
                cand[1]
                for cand in active_heap
                if _span_contains(cand[2], cand[3], ets, eend)
                and _explicit_stream_dev_match(cand[4], cand[5], k_stream, k_dev)
            ]
            if len(explicit_matches) == 1:
                cand_op = explicit_matches[0]
                assigned_by_op[cand_op].append(_to_kernel_record(ev))
                global_assigned_gpu.add(g_idx)
                if k_stream is not None:
                    inferred_op_streams[cand_op].add(k_stream)
                continue
            exact_ops = [
                cand
                for cand in active_heap
                if abs(ets - cand[2]) <= eps and abs(eend - cand[3]) <= eps
            ]
            if len(exact_ops) == 1:
                cand_op = exact_ops[0][1]
                cand_explicit = exact_ops[0][4]
                if explicit_matches and cand_op not in explicit_matches:
                    continue
                if not (
                    cand_explicit
                    and k_stream is not None
                    and k_stream not in cand_explicit
                ):
                    assigned_by_op[cand_op].append(_to_kernel_record(ev))
                    global_assigned_gpu.add(g_idx)
                    if k_stream is not None:
                        inferred_op_streams[cand_op].add(k_stream)

        # Micro-pass 2b-2: unique single-boundary anchors (multi-kernel overlapped ops)
        for _mid, g_idx, ev, active_heap in _iter_active_spans(ambiguous_events):
            kargs = ev.get("args") or {}
            k_stream = kargs.get("stream")
            k_dev = kargs.get("device")
            ets = float(ev.get("ts", 0.0))
            eend = ets + float(ev.get("dur", 0.0))
            explicit_matches = [
                cand[1]
                for cand in active_heap
                if _span_contains(cand[2], cand[3], ets, eend)
                and _explicit_stream_dev_match(cand[4], cand[5], k_stream, k_dev)
            ]
            edge_ops = [
                cand
                for cand in active_heap
                if _span_contains(cand[2], cand[3], ets, eend)
                and (abs(ets - cand[2]) <= eps or abs(eend - cand[3]) <= eps)
            ]
            if len(edge_ops) == 1:
                cand_op = edge_ops[0][1]
                cand_explicit = edge_ops[0][4]
                if explicit_matches and cand_op not in explicit_matches:
                    continue
                explicit_conflict = (
                    cand_explicit
                    and k_stream is not None
                    and k_stream not in cand_explicit
                )
                claimed_by_other = k_stream is not None and any(
                    other[1] != cand_op
                    and _span_contains(other[2], other[3], ets, eend)
                    and k_stream in (other[4] | inferred_op_streams[other[1]])
                    for other in active_heap
                )
                if not explicit_conflict and not claimed_by_other:
                    assigned_by_op[cand_op].append(_to_kernel_record(ev))
                    global_assigned_gpu.add(g_idx)
                    if k_stream is not None:
                        inferred_op_streams[cand_op].add(k_stream)

        # Micro-pass 2c: disambiguate remaining overlapped kernels.
        # Only spans that fully contain the kernel are eligible because each op
        # span covers its own GPU events (an untimed op's kernel extending past
        # a neighbor stays unattributed); among containing spans, explicit stream
        # matches and non-conflicting inferred streams resolve concurrent overlaps
        # while neutral unknown-stream ops fall back to shorter span length.
        for mid, g_idx, ev, active_heap in _iter_active_spans(ambiguous_events):
            kargs = ev.get("args") or {}
            k_stream = kargs.get("stream")
            k_dev = kargs.get("device")
            k_pid = ev.get("pid")
            ets = float(ev.get("ts", 0.0))
            eend = ets + float(ev.get("dur", 0.0))

            best_key: tuple[int, int, int, float, float, int] | None = None
            best_op: int | None = None
            for _, op_idx, t0, t1, op_streams, op_dev, op_pid in active_heap:
                if not _span_contains(t0, t1, ets, eend):
                    continue
                explicit_stream_rank = (
                    0
                    if _explicit_stream_dev_match(op_streams, op_dev, k_stream, k_dev)
                    else 1
                )
                eff_streams = op_streams | inferred_op_streams[op_idx]
                inferred_stream_mismatch = (
                    1
                    if (
                        k_stream is not None
                        and eff_streams
                        and k_stream not in eff_streams
                    )
                    else 0
                )
                dev_rank = (
                    0
                    if (
                        (k_dev is not None and op_dev is not None and k_dev == op_dev)
                        or (
                            k_pid is not None and op_pid is not None and k_pid == op_pid
                        )
                    )
                    else 1
                )
                span_dur = max(0.0, t1 - t0)
                mid_dist = abs((0.5 * (t0 + t1)) - mid)
                cand_key = (
                    explicit_stream_rank,
                    inferred_stream_mismatch,
                    dev_rank,
                    span_dur,
                    mid_dist,
                    op_idx,
                )
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_op = op_idx

            if best_op is not None:
                assigned_by_op[best_op].append(_to_kernel_record(ev))
                global_assigned_gpu.add(g_idx)

        return assigned_by_op

    raw_scopes = util.get("scopes") or []
    step_keys_order: list[str] = []
    step_meta: dict[str, dict[str, Any]] = {}
    scopes_by_step: dict[str, list[dict[str, Any]]] = defaultdict(list)
    draft_model_names: set[str] = set()

    for scope in raw_scopes:
        sid = scope.get("step_id")
        iid = scope.get("iter_id")
        skey = sid if sid is not None else f"iter-{iid}"
        if skey not in step_meta:
            step_keys_order.append(skey)
            step_meta[skey] = {
                "key": skey,
                "label": f"Step {iid}" if iid is not None else skey,
                "iter_id": iid,
                "step_id": sid,
                "execution_mode": scope.get("execution_mode"),
            }
        scopes_by_step[skey].append(scope)

        if scope.get("kind") == "layer":
            parsed_pre = parse_trace_label(scope["trace_label"])
            tev_pre = ts_event_by_key.get((scope["trace_label"], sid))
            targs_pre = (tev_pre or {}).get("args") or {}
            mod_pre = parsed_pre["module_name"] or ""
            mname_pre = scope.get("model_name") or targs_pre.get("model_name")
            mrole_pre = scope.get("model_role") or targs_pre.get("model_role")
            if (
                mrole_pre == "draft"
                or mod_pre.lower().startswith("draft.")
                or ".draft." in mod_pre.lower()
                or "draft" in mod_pre.lower()
            ):
                if isinstance(mname_pre, str) and mname_pre:
                    draft_model_names.add(mname_pre)

    # Pre-scan layer keys across steps to detect cross-model collisions and
    # repeated per-step layer calls (e.g., multi-step speculative drafting).
    models_by_base_key: dict[str, set[str]] = defaultdict(set)
    per_step_layer_base_counts: dict[str, Counter[tuple[str, str]]] = {}
    for skey in step_keys_order:
        step_counts: Counter[tuple[str, str]] = Counter()
        for scope in scopes_by_step[skey]:
            if scope.get("kind") != "layer" or scope.get("layer_id") is None:
                continue
            parsed_pre = parse_trace_label(scope["trace_label"])
            tev_pre = ts_event_by_key.get((scope["trace_label"], scope.get("step_id")))
            targs_pre = (tev_pre or {}).get("args") or {}
            mod_pre = parsed_pre["module_name"] or f"layer.{scope.get('layer_id')}"
            mname_pre = scope.get("model_name") or targs_pre.get("model_name") or ""
            if mname_pre:
                models_by_base_key[mod_pre].add(str(mname_pre))
            step_counts[(str(mname_pre), mod_pre)] += 1
        per_step_layer_base_counts[skey] = step_counts

    colliding_base_keys: set[str] = {
        bk for bk, mset in models_by_base_key.items() if len(mset) > 1
    }
    repeated_layer_keys: set[tuple[str, str]] = set()
    for step_counts in per_step_layer_base_counts.values():
        for pair, cnt in step_counts.items():
            if cnt > 1:
                repeated_layer_keys.add(pair)

    num_steps = max(1, len(step_keys_order))
    rep_step_key = step_keys_order[0] if step_keys_order else None
    layer_type_meta: dict[str, dict[str, str]] = {}

    per_step_data: dict[str, dict[str, Any]] = {}
    for skey in step_keys_order:
        step_scopes = scopes_by_step[skey]
        layer_scopes = [s for s in step_scopes if s.get("kind") == "layer"]
        op_scopes = [s for s in step_scopes if s.get("kind") == "op"]

        raw_layer_recs: list[dict[str, Any]] = []
        draft_layer_occs: set[int] = set()
        main_layer_occs: set[int] = set()
        for lscope in layer_scopes:
            parsed = parse_trace_label(lscope["trace_label"])
            tev = ts_event_by_key.get((lscope["trace_label"], lscope.get("step_id")))
            targs = (tev or {}).get("args") or {}
            mod_name = parsed["module_name"] or ""
            model_name = lscope.get("model_name") or targs.get("model_name")
            model_role = lscope.get("model_role") or targs.get("model_role")
            occ = int(lscope.get("occurrence") or 0)
            lid = lscope.get("layer_id")
            direct_draft = (
                model_role == "draft"
                or _is_draft_module_name(mod_name)
                or (isinstance(model_name, str) and model_name in draft_model_names)
                or (lid is None and mod_name.split(".", 1)[0] in draft_model_names)
            )
            if lid is not None:
                if direct_draft:
                    draft_layer_occs.add(occ)
                else:
                    main_layer_occs.add(occ)
            raw_layer_recs.append(
                {
                    "scope": lscope,
                    "trace_label": lscope["trace_label"],
                    "module_name": mod_name,
                    "model_name": str(model_name) if model_name else None,
                    "layer_id": lid,
                    "occurrence": occ,
                    "is_draft": direct_draft,
                    "ts_us": float(tev["ts"]) if tev else None,
                    "dur_us_trace": float(tev["dur"]) if tev else None,
                    "trace_args": targs,
                }
            )

        model_scopes = []
        actual_layers = []
        draft_only_occs = draft_layer_occs - main_layer_occs
        for rec in raw_layer_recs:
            if rec["layer_id"] is None:
                if not rec["is_draft"] and rec["occurrence"] in draft_only_occs:
                    rec["is_draft"] = True
                model_scopes.append(rec)
            else:
                actual_layers.append(rec)

        op_infos: list[dict[str, Any]] = []
        for idx, oscope in enumerate(op_scopes):
            parsed = parse_trace_label(oscope["trace_label"])
            tev = ts_event_by_key.get((oscope["trace_label"], oscope.get("step_id")))
            targs = (tev or {}).get("args") or {}
            op_infos.append(
                {
                    "idx": idx,
                    "scope": oscope,
                    "parsed": parsed,
                    "trace_event": tev,
                    "trace_args": targs,
                    "ts_us": float(tev["ts"]) if tev else None,
                    "dur_us_trace": float(tev["dur"]) if tev else None,
                }
            )

        step_span_min = float("inf")
        step_span_max = float("-inf")
        for rec in raw_layer_recs:
            if rec["ts_us"] is not None and rec["dur_us_trace"] is not None:
                step_span_min = min(step_span_min, rec["ts_us"])
                step_span_max = max(step_span_max, rec["ts_us"] + rec["dur_us_trace"])
        for info in op_infos:
            if info["ts_us"] is not None and info["dur_us_trace"] is not None:
                step_span_min = min(step_span_min, info["ts_us"])
                step_span_max = max(step_span_max, info["ts_us"] + info["dur_us_trace"])
        step_span = (
            (step_span_min, step_span_max) if step_span_min <= step_span_max else None
        )

        step_kernels_by_op = attribute_step_kernels(
            op_infos, step_meta[skey]["step_id"], step_span
        )

        all_op_records: list[dict[str, Any]] = []
        for info in op_infos:
            idx = info["idx"]
            oscope = info["scope"]
            parsed = info["parsed"]
            targs = info["trace_args"]
            op_name = parsed["op_name"] or parsed["module_name"] or "unknown_op"
            occ = int(oscope.get("occurrence") or 0)
            lid = oscope.get("layer_id")
            ts_us = info["ts_us"]
            dur_trace_us = info["dur_us_trace"]
            op_model_name = oscope.get("model_name") or targs.get("model_name")
            op_module_path = oscope.get("module_path") or targs.get("module_path")
            op_module_type = oscope.get("module_type") or targs.get("module_type")
            op_dur_ns = _valid_duration_ns(oscope, targs)
            op_active_ns = _valid_active_ns(oscope, op_dur_ns)
            all_op_records.append(
                {
                    "seq_idx": idx,
                    "call_idx": (
                        parsed["call_idx"] if parsed["call_idx"] is not None else idx
                    ),
                    "op_name": op_name,
                    "friendly_name": friendly_op_name_generic(
                        op_name,
                        module_path=str(op_module_path) if op_module_path else None,
                    ),
                    "trace_label": oscope["trace_label"],
                    "model_name": str(op_model_name) if op_model_name else None,
                    "module_path": str(op_module_path) if op_module_path else None,
                    "module_type": str(op_module_type) if op_module_type else None,
                    "layer_id": lid,
                    "occurrence": occ,
                    "gpu_duration_ns": op_dur_ns,
                    "gpu_active_ns": op_active_ns,
                    "useful_flops": _opt_float(oscope.get("useful_flops")),
                    "estimated_hbm_bytes": _opt_float(
                        oscope.get("estimated_hbm_bytes")
                    ),
                    "mfu_total": oscope.get("mfu_total"),
                    "mfu_by_compute_type": oscope.get("mfu_by_compute_type") or {},
                    "estimated_mbu": oscope.get("estimated_mbu"),
                    "estimated_comm_utilization": oscope.get(
                        "estimated_comm_utilization"
                    ),
                    "collective_count": int(oscope.get("collective_count") or 0),
                    "bus_bytes": float(oscope.get("bus_bytes") or 0.0),
                    "no_model_float_compute": bool(
                        oscope.get("no_model_float_compute", False)
                    ),
                    "op_count": int(oscope.get("op_count") or 1),
                    "covered_op_count": int(oscope.get("covered_op_count") or 0),
                    "unavailable_reasons": _collect_unavailable_reasons(oscope, targs),
                    "ts_us": ts_us,
                    "dur_us_trace": dur_trace_us,
                    "roofline": targs.get("roofline"),
                    "kernels": step_kernels_by_op.get(idx, []),
                }
            )

        main_models = [m for m in model_scopes if not m["is_draft"]]
        draft_models = [m for m in model_scopes if m["is_draft"]]
        main_model = main_models[0] if main_models else None
        draft_model = draft_models[0] if draft_models else None
        step_unavail_reasons: list[str] = []

        main_e2e_ns: float | None
        main_active_ns: float | None
        if main_model is not None:
            ms = main_model["scope"]
            main_e2e_ns = _valid_duration_ns(ms, main_model["trace_args"])
            main_active_ns = _valid_active_ns(ms, main_e2e_ns)
            main_mfu = ms.get("mfu_total") if main_e2e_ns is not None else None
            main_mbu = ms.get("estimated_mbu") if main_e2e_ns is not None else None
            main_comm = (
                ms.get("estimated_comm_utilization")
                if main_e2e_ns is not None
                else None
            )
            main_flops: float | None = _opt_float(ms.get("useful_flops"))
            main_hbm: float | None = _opt_float(ms.get("estimated_hbm_bytes"))
            main_op_count = int(ms.get("op_count") or 0)
            main_cov_count = int(ms.get("covered_op_count") or 0)
            _merge_reasons(
                step_unavail_reasons,
                _collect_unavailable_reasons(ms, main_model["trace_args"]),
            )
        else:
            main_only = [layer for layer in actual_layers if not layer["is_draft"]]
            valid_main_durs = [
                d
                for layer in main_only
                if (d := _valid_duration_ns(layer["scope"], layer["trace_args"]))
                is not None
            ]
            main_e2e_ns = (
                sum(valid_main_durs)
                if main_only and len(valid_main_durs) == len(main_only)
                else None
            )
            valid_main_actives = [
                a
                for layer in main_only
                if (
                    a := _valid_active_ns(
                        layer["scope"],
                        _valid_duration_ns(layer["scope"], layer["trace_args"]),
                    )
                )
                is not None
            ]
            main_active_ns = (
                sum(valid_main_actives)
                if main_e2e_ns is not None and len(valid_main_actives) == len(main_only)
                else main_e2e_ns
            )
            if main_only and all(
                layer["scope"].get("useful_flops") is not None for layer in main_only
            ):
                main_flops = sum(
                    float(layer["scope"]["useful_flops"]) for layer in main_only
                )
            else:
                main_flops = None
            if main_only and all(
                layer["scope"].get("estimated_hbm_bytes") is not None
                for layer in main_only
            ):
                main_hbm = sum(
                    float(layer["scope"]["estimated_hbm_bytes"]) for layer in main_only
                )
            else:
                main_hbm = None
            main_mfu = None
            main_mbu = (
                _safe_div(main_hbm / (main_e2e_ns * 1e-9), hbm_peak)
                if main_e2e_ns is not None
                and main_e2e_ns > 0
                and main_hbm is not None
                and hbm_peak is not None
                else None
            )
            main_comm = None
            main_op_count = sum(
                int(layer["scope"].get("op_count") or 0) for layer in main_only
            )
            main_cov_count = sum(
                int(layer["scope"].get("covered_op_count") or 0) for layer in main_only
            )
            for layer in main_only:
                _merge_reasons(
                    step_unavail_reasons,
                    _collect_unavailable_reasons(layer["scope"], layer["trace_args"]),
                )

        draft_e2e_ns: float | None
        if draft_models:
            draft_durs = [
                d
                for dm in draft_models
                if (d := _valid_duration_ns(dm["scope"], dm["trace_args"])) is not None
            ]
            draft_e2e_ns = (
                sum(draft_durs) if len(draft_durs) == len(draft_models) else None
            )
            for dm in draft_models:
                _merge_reasons(
                    step_unavail_reasons,
                    _collect_unavailable_reasons(dm["scope"], dm["trace_args"]),
                )
        else:
            draft_layers = [layer for layer in actual_layers if layer["is_draft"]]
            if draft_layers:
                draft_durs = [
                    d
                    for layer in draft_layers
                    if (d := _valid_duration_ns(layer["scope"], layer["trace_args"]))
                    is not None
                ]
                draft_e2e_ns = (
                    sum(draft_durs) if len(draft_durs) == len(draft_layers) else None
                )
                for layer in draft_layers:
                    _merge_reasons(
                        step_unavail_reasons,
                        _collect_unavailable_reasons(
                            layer["scope"], layer["trace_args"]
                        ),
                    )
            else:
                draft_e2e_ns = 0.0

        # Assign each op to at most one layer using model identity + occurrence,
        # falling back to trace spans for remaining ties, and keeping unresolved
        # ambiguous ops separate instead of duplicating across layers.
        layer_indices_by_pair: dict[tuple[int | None, int], list[int]] = defaultdict(
            list
        )
        for l_idx, lr in enumerate(actual_layers):
            layer_indices_by_pair[(lr["layer_id"], lr["occurrence"])].append(l_idx)

        ops_for_layer_idx: dict[int, list[dict[str, Any]]] = defaultdict(list)
        unassigned_non_layer_ops: list[dict[str, Any]] = []
        for o in all_op_records:
            lid = o["layer_id"]
            occ = o["occurrence"]
            if lid is None:
                unassigned_non_layer_ops.append(o)
                continue
            cands = layer_indices_by_pair.get((lid, occ), [])
            if len(cands) == 1:
                ops_for_layer_idx[cands[0]].append(o)
                continue
            if len(cands) > 1:
                op_mname = o.get("model_name")
                if op_mname:
                    by_model = [
                        i for i in cands if actual_layers[i]["model_name"] == op_mname
                    ]
                    if by_model:
                        cands = by_model
                if len(cands) > 1 and o["ts_us"] is not None:
                    ots = o["ts_us"]
                    spanning = []
                    for i in cands:
                        lr = actual_layers[i]
                        if lr["ts_us"] is not None and lr["dur_us_trace"] is not None:
                            lt0 = lr["ts_us"] - 1.0
                            lt1 = lr["ts_us"] + lr["dur_us_trace"] + 1.0
                            if lt0 <= ots <= lt1:
                                spanning.append(
                                    (
                                        lr["dur_us_trace"],
                                        abs(
                                            (lr["ts_us"] + 0.5 * lr["dur_us_trace"])
                                            - ots
                                        ),
                                        i,
                                    )
                                )
                    if spanning:
                        spanning.sort()
                        cands = [spanning[0][2]]
                if len(cands) == 1:
                    ops_for_layer_idx[cands[0]].append(o)
                    continue
            # Unmatched or still-ambiguous op: keep separate (counted once, never duplicated)
            o["is_ambiguous_layer_op"] = lid is not None and len(cands) > 1
            unassigned_non_layer_ops.append(o)

        step_base_occ_counter: Counter[tuple[str, str]] = Counter()
        layers_parsed = []
        for l_idx, lrec in enumerate(actual_layers):
            sc = lrec["scope"]
            lid = lrec["layer_id"]
            occ = lrec["occurrence"]
            mod_key = lrec["module_name"] or f"layer.{lid}"
            mname_str = lrec["model_name"] or ""
            pair_id = (mname_str, mod_key)
            step_base_occ_counter[pair_id] += 1
            call_in_step = step_base_occ_counter[pair_id]

            base_key = (
                f"{mname_str}::{mod_key}"
                if (mod_key in colliding_base_keys and mname_str)
                else mod_key
            )
            if pair_id in repeated_layer_keys:
                lkey = f"{base_key}#{call_in_step}"
                l_label = (
                    f"Draft L{lid} #{call_in_step}"
                    if lrec["is_draft"]
                    else f"L{lid} #{call_in_step}"
                )
            else:
                lkey = base_key
                l_label = f"Draft L{lid}" if lrec["is_draft"] else f"L{lid}"

            lops = sorted(
                ops_for_layer_idx.get(l_idx, []),
                key=lambda x: (
                    x["ts_us"] if x["ts_us"] is not None else 1e18,
                    x["call_idx"],
                ),
            )
            # First run generic labeling so plugins have baseline module fields
            _generic_label_layer_ops(
                lops, is_draft=lrec["is_draft"], module_meta=merged_module_meta
            )

            # Layer classification (plugins first, else generic)
            ltype_res = None
            for plugin in active_semantics:
                if plugin.classify_layer is not None:
                    ltype_res = plugin.classify_layer(
                        lops, lrec["module_name"], lrec["is_draft"]
                    )
                    if ltype_res is not None:
                        break
            if ltype_res is None:
                ltype_res = _generic_classify_layer(
                    lops, lrec["is_draft"], module_meta=merged_module_meta
                )
            ltype, ltype_label, ltype_color = ltype_res
            if ltype not in layer_type_meta:
                layer_type_meta[ltype] = {
                    "label": ltype_label,
                    "short": ltype,
                    "color": ltype_color,
                }

            # Optional plugin op-level semantic refinement
            for plugin in active_semantics:
                if plugin.label_layer_ops is not None:
                    plugin.label_layer_ops(lops, ltype, lrec["is_draft"])

            mod_dur_ns: dict[str, float] = defaultdict(float)
            for o in lops:
                if o["gpu_duration_ns"] is not None:
                    mod_dur_ns[o["module"]] += o["gpu_duration_ns"]

            targs = lrec["trace_args"]
            dur_ns = _valid_duration_ns(sc, targs)
            active_ns = _valid_active_ns(sc, dur_ns)
            bubble_ns = (
                max(0.0, dur_ns - active_ns)
                if dur_ns is not None and active_ns is not None
                else None
            )

            layer_timeline = None
            if (
                skey == rep_step_key
                and lrec["ts_us"] is not None
                and lrec["dur_us_trace"] is not None
            ):
                t0 = lrec["ts_us"]
                t1 = t0 + lrec["dur_us_trace"]
                span_kernels = find_gpu_events_in_span(t0, t1)
                layer_timeline = {
                    "t0_us": t0,
                    "dur_us": lrec["dur_us_trace"],
                    "ops": [
                        {
                            "op_name": o["op_name"],
                            "friendly_name": o["friendly_name"],
                            "module": o["module"],
                            "call_idx": o["call_idx"],
                            "rel_ts_us": round(o["ts_us"] - t0, 3),
                            "dur_us": round(o["dur_us_trace"], 3),
                            "mfu": o["mfu_total"],
                            "mbu": o["estimated_mbu"],
                            "comm": o["estimated_comm_utilization"],
                            "flops": o["useful_flops"],
                            "hbm_bytes": o["estimated_hbm_bytes"],
                        }
                        for o in lops
                        if o["ts_us"] is not None and o["dur_us_trace"] is not None
                    ],
                    "kernels": [
                        {
                            "name": k.get("name") or "",
                            "full_name": k.get("name") or "",
                            "short_name": shorten_kernel_name(k.get("name", "")),
                            "cat": k.get("cat", "kernel"),
                            "stream": (k.get("args") or {}).get("stream", 0),
                            "rel_ts_us": round(float(k.get("ts", 0.0)) - t0, 3),
                            "dur_us": round(float(k.get("dur", 0.0)), 3),
                            "grid": (k.get("args") or {}).get("grid"),
                            "block": (k.get("args") or {}).get("block"),
                            "regs": (k.get("args") or {}).get("registers per thread"),
                            "smem": (k.get("args") or {}).get("shared memory"),
                        }
                        for k in span_kernels
                    ],
                }

            layers_parsed.append(
                {
                    "key": lkey,
                    "label": l_label,
                    "module_name": lrec["module_name"] or lkey,
                    "model_name": lrec["model_name"],
                    "layer_id": lid,
                    "occurrence": occ,
                    "is_draft": lrec["is_draft"],
                    "layer_type": ltype,
                    "gpu_duration_ns": dur_ns,
                    "gpu_active_ns": active_ns,
                    "bubble_ns": bubble_ns,
                    "useful_flops": _opt_float(sc.get("useful_flops")),
                    "estimated_hbm_bytes": _opt_float(sc.get("estimated_hbm_bytes")),
                    "mfu_total": sc.get("mfu_total"),
                    "mfu_by_compute_type": sc.get("mfu_by_compute_type") or {},
                    "estimated_mbu": sc.get("estimated_mbu"),
                    "estimated_comm_utilization": sc.get("estimated_comm_utilization"),
                    "op_count": int(sc.get("op_count") or len(lops)),
                    "covered_op_count": int(sc.get("covered_op_count") or 0),
                    "unavailable_reasons": _collect_unavailable_reasons(sc, targs),
                    "bottleneck_resource": targs.get("bottleneck_resource"),
                    "roofline_efficiency": targs.get("roofline_efficiency"),
                    "io_amplification": targs.get("io_amplification"),
                    "layer_min_mbu": targs.get("layer_min_mbu"),
                    "comm_duration_ns": targs.get("comm_duration_ns"),
                    "comm_exposed_ns": targs.get("comm_exposed_ns"),
                    "comm_time_fraction": targs.get("comm_time_fraction"),
                    "compute_only_mfu": targs.get("compute_only_mfu"),
                    "compute_only_mbu": targs.get("compute_only_mbu"),
                    "module_dur_ns": dict(mod_dur_ns),
                    "ops": lops,
                    "timeline": layer_timeline,
                }
            )

        main_span = None
        if (
            main_model
            and main_model["ts_us"] is not None
            and main_model["dur_us_trace"] is not None
        ):
            main_span = (
                main_model["ts_us"] - 1.0,
                main_model["ts_us"] + main_model["dur_us_trace"] + 1.0,
            )

        draft_spans: list[tuple[float, float]] = []
        for dm in draft_models:
            if dm["ts_us"] is not None and dm["dur_us_trace"] is not None:
                draft_spans.append(
                    (dm["ts_us"] - 1.0, dm["ts_us"] + dm["dur_us_trace"] + 1.0)
                )
        if not draft_spans:
            for lr in actual_layers:
                if (
                    lr["is_draft"]
                    and lr["ts_us"] is not None
                    and lr["dur_us_trace"] is not None
                ):
                    draft_spans.append(
                        (lr["ts_us"] - 1.0, lr["ts_us"] + lr["dur_us_trace"] + 1.0)
                    )

        main_model_occs = {m["occurrence"] for m in main_models} | main_layer_occs
        draft_model_occs = {m["occurrence"] for m in draft_models} | draft_layer_occs
        draft_exclusive_occs = draft_model_occs - main_model_occs

        non_layer_ops = []
        for o in unassigned_non_layer_ops:
            occ = o["occurrence"]
            in_draft = False
            if o.get("model_name") and o["model_name"] in draft_model_names:
                in_draft = True
            elif draft_spans and o["ts_us"] is not None:
                in_draft = any(s0 <= o["ts_us"] <= s1 for s0, s1 in draft_spans)
            elif not o.get("is_ambiguous_layer_op") and occ in draft_exclusive_occs:
                in_draft = True
            elif not o.get("is_ambiguous_layer_op") and occ > 0 and bool(draft_models):
                in_draft = True
            o["is_draft_non_layer"] = in_draft
            o["module"] = classify_op_module_generic(
                o["op_name"],
                is_draft=in_draft,
                module_path=o.get("module_path"),
                module_type=o.get("module_type"),
                layer_id=o.get("layer_id"),
            )
            _ensure_module_meta(o["module"], merged_module_meta)
            if in_draft:
                if not o["friendly_name"].lower().startswith("draft"):
                    o["friendly_name"] = f"Draft {o['friendly_name']}"
            elif (
                o.get("layer_id") is None
                and o["module"] == "Linear / GEMM"
                and main_span is not None
                and o["ts_us"] is not None
                and o["ts_us"] > main_span[0] + 0.5 * (main_span[1] - main_span[0])
            ):
                o["friendly_name"] = "LM Head"
                o["module"] = "LM Head / Emb"
            o["semantic_key"] = _generic_semantic_key(
                o["module"],
                o["friendly_name"],
                o["op_name"],
                o.get("module_path"),
            )
            non_layer_ops.append(o)
        non_layer_ops.sort(
            key=lambda x: (
                x["ts_us"] if x["ts_us"] is not None else 1e18,
                x["call_idx"],
            )
        )

        total_step_e2e_ns = (
            (main_e2e_ns + draft_e2e_ns)
            if main_e2e_ns is not None and draft_e2e_ns is not None
            else None
        )
        per_step_data[skey] = {
            "meta": step_meta[skey],
            "main_model_name": main_model["module_name"] if main_model else "Model",
            "draft_model_name": draft_model["module_name"] if draft_model else None,
            "main_e2e_ns": main_e2e_ns,
            "main_active_ns": main_active_ns,
            "draft_e2e_ns": draft_e2e_ns,
            "total_step_e2e_ns": total_step_e2e_ns,
            "main_mfu": main_mfu,
            "main_mbu": main_mbu,
            "main_comm": main_comm,
            "main_flops": main_flops,
            "main_hbm": main_hbm,
            "main_op_count": main_op_count,
            "main_cov_count": main_cov_count,
            "unavailable_reasons": step_unavail_reasons,
            "layers": layers_parsed,
            "non_layer_ops": non_layer_ops,
        }

    def summarize_view(selected_step_keys: list[str]) -> dict[str, Any]:
        if not selected_step_keys:
            return {
                "step_count": 0,
                "summary": {
                    "main_model_name": "Model",
                    "draft_model_name": None,
                    "main_e2e_ms": 0.0,
                    "main_active_ms": 0.0,
                    "main_bubble_ms": 0.0,
                    "main_bubble_pct": 0.0,
                    "draft_e2e_ms": 0.0,
                    "total_step_e2e_ms": 0.0,
                    "mfu_total": None,
                    "estimated_mbu": None,
                    "estimated_comm_util": None,
                    "useful_tflops": None,
                    "hbm_bw_tbs": None,
                    "ai": None,
                    "op_count": 0,
                    "covered_op_count": 0,
                    "total_ops": 0,
                    "total_covered_ops": 0,
                    "coverage_pct": 0.0,
                    "has_unavailable_cost": False,
                    "cost_coverage_partial": False,
                    "unavailable_reasons": [],
                },
                "module_composition": [],
                "composition": [],
                "roofline_e2e_cutoff_unavailable": False,
                "layer_types": [],
                "layers": [],
                "global_ops": [],
            }

        n_s = len(selected_step_keys)
        steps_sel = [per_step_data[k] for k in selected_step_keys]

        valid_e2e_steps = [s for s in steps_sel if s["main_e2e_ns"] is not None]
        valid_active_steps = [s for s in steps_sel if s["main_active_ns"] is not None]
        avg_main_e2e_ns: float | None = (
            sum(s["main_e2e_ns"] for s in valid_e2e_steps) / len(valid_e2e_steps)
            if valid_e2e_steps
            else None
        )
        avg_main_active_ns: float | None = (
            sum(s["main_active_ns"] for s in valid_active_steps)
            / len(valid_active_steps)
            if valid_active_steps
            else avg_main_e2e_ns
        )
        valid_draft_steps = [s for s in steps_sel if s["draft_e2e_ns"] is not None]
        avg_draft_e2e_ns: float | None = (
            sum(s["draft_e2e_ns"] for s in valid_draft_steps) / len(valid_draft_steps)
            if valid_draft_steps
            else None
        )
        valid_total_steps = [s for s in steps_sel if s["total_step_e2e_ns"] is not None]
        avg_total_e2e_ns: float | None = (
            sum(s["total_step_e2e_ns"] for s in valid_total_steps)
            / len(valid_total_steps)
            if valid_total_steps
            else None
        )
        # When model-level timing is unavailable across all selected steps, fall
        # back to the per-step sum of valid main-layer durations for ratio denominators.
        fallback_layer_e2e_ns = 0.0
        for s in steps_sel:
            fallback_layer_e2e_ns += sum(
                lr["gpu_duration_ns"]
                for lr in s["layers"]
                if not lr["is_draft"] and lr["gpu_duration_ns"] is not None
            )
        fallback_layer_e2e_ns /= n_s
        e2e_denom_ns: float | None = (
            avg_main_e2e_ns
            if avg_main_e2e_ns is not None and avg_main_e2e_ns > 0
            else (
                fallback_layer_e2e_ns
                if fallback_layer_e2e_ns > 0
                else (
                    avg_draft_e2e_ns
                    if avg_draft_e2e_ns is not None and avg_draft_e2e_ns > 0
                    else None
                )
            )
        )

        valid_flops_steps = [
            s
            for s in steps_sel
            if s["main_flops"] is not None and s["main_e2e_ns"] is not None
        ]
        valid_hbm_steps = [
            s
            for s in steps_sel
            if s["main_hbm"] is not None and s["main_e2e_ns"] is not None
        ]
        paired_ai_steps = [
            s
            for s in steps_sel
            if s["main_flops"] is not None and s["main_hbm"] is not None
        ]
        summary_flops_sum = sum(s["main_flops"] for s in valid_flops_steps)
        summary_flops_dur_ns = sum(s["main_e2e_ns"] for s in valid_flops_steps)
        summary_hbm_sum = sum(s["main_hbm"] for s in valid_hbm_steps)
        summary_hbm_dur_ns = sum(s["main_e2e_ns"] for s in valid_hbm_steps)
        summary_ai_flops = sum(s["main_flops"] for s in paired_ai_steps)
        summary_ai_hbm = sum(s["main_hbm"] for s in paired_ai_steps)
        summary_useful_tflops = (
            round((summary_flops_sum / (summary_flops_dur_ns * 1e-9) / 1e12), 2)
            if valid_flops_steps and summary_flops_dur_ns > 0
            else None
        )
        summary_hbm_bw_tbs = (
            round((summary_hbm_sum / (summary_hbm_dur_ns * 1e-9) / 1e12), 3)
            if valid_hbm_steps and summary_hbm_dur_ns > 0
            else None
        )
        summary_ai = (
            round(summary_ai_flops / summary_ai_hbm, 2) if summary_ai_hbm > 0 else None
        )
        summary_has_unavail = (
            (len(valid_flops_steps) < n_s)
            or (len(valid_hbm_steps) < n_s)
            or (len(valid_e2e_steps) < n_s)
            or (len(valid_draft_steps) < n_s)
        )
        summary_partial = summary_has_unavail and (
            len(valid_flops_steps) > 0 or len(valid_hbm_steps) > 0
        )
        summary_reasons: list[str] = []
        for s in steps_sel:
            _merge_reasons(summary_reasons, s.get("unavailable_reasons") or [])

        mfus = [
            (s["main_mfu"], s["main_e2e_ns"])
            for s in steps_sel
            if s["main_mfu"] is not None and s["main_e2e_ns"] is not None
        ]
        mbus = [
            (s["main_mbu"], s["main_e2e_ns"])
            for s in steps_sel
            if s["main_mbu"] is not None and s["main_e2e_ns"] is not None
        ]
        comms = [
            (s["main_comm"], s["main_e2e_ns"])
            for s in steps_sel
            if s["main_comm"] is not None and s["main_e2e_ns"] is not None
        ]

        avg_mfu = _weighted_avg(mfus) if mfus else None
        avg_mbu = _weighted_avg(mbus) if mbus else None
        avg_comm = _weighted_avg(comms) if comms else None
        total_op_count = sum(s["main_op_count"] for s in steps_sel)
        total_cov_count = sum(s["main_cov_count"] for s in steps_sel)
        avg_op_count = _avg_count_value(total_op_count, n_s)
        avg_cov_count = _avg_count_value(total_cov_count, n_s)
        coverage_pct = (
            round((total_cov_count / total_op_count * 100.0), 2)
            if total_op_count > 0
            else 100.0
        )

        layer_order: list[str] = []
        layer_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for step_rec in steps_sel:
            for lrec in step_rec["layers"]:
                if lrec["key"] not in layer_buckets:
                    layer_order.append(lrec["key"])
                layer_buckets[lrec["key"]].append(lrec)

        layers_out: list[dict[str, Any]] = []
        for lkey in layer_order:
            blist = layer_buckets[lkey]
            bn = len(blist)
            freq = bn / n_s
            first = blist[0]
            valid_dur_blist = [x for x in blist if x["gpu_duration_ns"] is not None]
            valid_act_blist = [x for x in blist if x["gpu_active_ns"] is not None]
            valid_bub_blist = [x for x in blist if x["bubble_ns"] is not None]
            dur_ns: float | None = (
                sum(x["gpu_duration_ns"] for x in valid_dur_blist)
                / len(valid_dur_blist)
                if valid_dur_blist
                else None
            )
            active_ns: float | None = (
                sum(x["gpu_active_ns"] for x in valid_act_blist) / len(valid_act_blist)
                if valid_act_blist
                else dur_ns
            )
            bubble_ns: float | None = (
                sum(x["bubble_ns"] for x in valid_bub_blist) / len(valid_bub_blist)
                if valid_bub_blist
                else None
            )
            step_dur_ns: float | None = (dur_ns * freq) if dur_ns is not None else None

            l_valid_flops = [x for x in blist if x["useful_flops"] is not None]
            l_valid_hbm = [x for x in blist if x["estimated_hbm_bytes"] is not None]
            l_rate_flops = [
                x
                for x in l_valid_flops
                if x["gpu_duration_ns"] is not None and x["gpu_duration_ns"] > 0
            ]
            l_rate_hbm = [
                x
                for x in l_valid_hbm
                if x["gpu_duration_ns"] is not None and x["gpu_duration_ns"] > 0
            ]
            l_paired_ai = [
                x
                for x in blist
                if x["useful_flops"] is not None
                and x["estimated_hbm_bytes"] is not None
            ]
            flops: float | None = (
                sum(x["useful_flops"] for x in l_valid_flops) / bn
                if l_valid_flops
                else None
            )
            hbm: float | None = (
                sum(x["estimated_hbm_bytes"] for x in l_valid_hbm) / bn
                if l_valid_hbm
                else None
            )
            l_flops_dur_ns = sum(x["gpu_duration_ns"] for x in l_rate_flops)
            l_hbm_dur_ns = sum(x["gpu_duration_ns"] for x in l_rate_hbm)
            l_achieved_tflops = (
                round(
                    (
                        sum(x["useful_flops"] for x in l_rate_flops)
                        / (l_flops_dur_ns * 1e-9)
                        / 1e12
                    ),
                    2,
                )
                if l_rate_flops and l_flops_dur_ns > 0
                else None
            )
            l_achieved_bw = (
                round(
                    (
                        sum(x["estimated_hbm_bytes"] for x in l_rate_hbm)
                        / (l_hbm_dur_ns * 1e-9)
                        / 1e12
                    ),
                    3,
                )
                if l_rate_hbm and l_hbm_dur_ns > 0
                else None
            )
            l_ai_flops = sum(x["useful_flops"] for x in l_paired_ai)
            l_ai_hbm = sum(x["estimated_hbm_bytes"] for x in l_paired_ai)
            l_ai = round(l_ai_flops / l_ai_hbm, 2) if l_ai_hbm > 0 else None
            l_has_unavail = (
                (len(l_valid_flops) < bn)
                or (len(l_valid_hbm) < bn)
                or (len(valid_dur_blist) < bn)
            )
            l_partial = l_has_unavail and (
                len(l_valid_flops) > 0 or len(l_valid_hbm) > 0
            )
            l_reasons: list[str] = []
            for x in blist:
                _merge_reasons(l_reasons, x.get("unavailable_reasons") or [])

            lmfus = [
                (x["mfu_total"], x["gpu_duration_ns"])
                for x in blist
                if x["mfu_total"] is not None and x["gpu_duration_ns"] is not None
            ]
            lmbus = [
                (x["estimated_mbu"], x["gpu_duration_ns"])
                for x in blist
                if x["estimated_mbu"] is not None and x["gpu_duration_ns"] is not None
            ]
            lcomms = [
                (x["estimated_comm_utilization"], x["gpu_duration_ns"])
                for x in blist
                if x["estimated_comm_utilization"] is not None
                and x["gpu_duration_ns"] is not None
            ]
            l_mfu = _weighted_avg(lmfus) if lmfus else None
            l_mbu = _weighted_avg(lmbus) if lmbus else None
            l_comm = _weighted_avg(lcomms) if lcomms else None

            mod_acc: dict[str, float] = defaultdict(float)
            mod_source = valid_dur_blist if valid_dur_blist else blist
            mod_denom = len(mod_source)
            for x in mod_source:
                for m, v in x["module_dur_ns"].items():
                    mod_acc[m] += v / mod_denom

            op_group_acc: dict[str, dict[str, Any]] = {}
            op_call_acc: dict[tuple[str, int], dict[str, Any]] = {}

            for b_idx, x in enumerate(blist):
                name_occ: Counter[str] = Counter()
                for o in x["ops"]:
                    oname = o["op_name"]
                    skey_op = o.get("semantic_key") or _generic_semantic_key(
                        o["module"],
                        o["friendly_name"],
                        oname,
                        o.get("module_path"),
                    )
                    idx_in_name = name_occ[skey_op]
                    name_occ[skey_op] += 1

                    g = op_group_acc.get(skey_op)
                    if g is None:
                        g = {
                            **_new_op_metric_acc(),
                            "semantic_key": skey_op,
                            "op_name": oname,
                            "friendly_name": o["friendly_name"],
                            "module": o["module"],
                            "calls_total": 0,
                            "dur_ns": 0.0,
                            "dur_valid_count": 0,
                            "dur_by_unit": defaultdict(float),
                            "timed_kernels_by_unit": defaultdict(list),
                            "dur_valid_invocations": set(),
                            "dur_unavail_invocations": set(),
                            "active_ns": 0.0,
                            "no_compute": o["no_model_float_compute"],
                            "is_comm": o["collective_count"] > 0
                            or o["module"] == "Comm",
                            "bus_bytes": 0.0,
                            "op_count": 0,
                            "cov_count": 0,
                            "first_call_idx": o["call_idx"],
                        }
                        op_group_acc[skey_op] = g
                    g["calls_total"] += 1
                    if o["gpu_duration_ns"] is not None:
                        g["dur_ns"] += o["gpu_duration_ns"]
                        g["dur_valid_count"] += 1
                        g["dur_by_unit"][b_idx] += o["gpu_duration_ns"]
                        g["dur_valid_invocations"].add(b_idx)
                        if o["kernels"]:
                            g["timed_kernels_by_unit"][b_idx].extend(o["kernels"])
                    else:
                        g["dur_unavail_invocations"].add(b_idx)
                    if o["gpu_active_ns"] is not None:
                        g["active_ns"] += o["gpu_active_ns"]
                    g["bus_bytes"] += o["bus_bytes"]
                    g["op_count"] += o["op_count"]
                    g["cov_count"] += o["covered_op_count"]
                    g["first_call_idx"] = min(g["first_call_idx"], o["call_idx"])
                    _add_op_metric_sample(
                        g,
                        dur=o["gpu_duration_ns"],
                        flops=o["useful_flops"],
                        hbm_bytes=o["estimated_hbm_bytes"],
                        mfu=o["mfu_total"],
                        mbu=o["estimated_mbu"],
                        comm_util=o["estimated_comm_utilization"],
                        unavailable_reasons=o.get("unavailable_reasons"),
                        mfu_by_compute_type=o["mfu_by_compute_type"],
                        kernels=o["kernels"],
                    )

                    ckey = (skey_op, idx_in_name)
                    c = op_call_acc.get(ckey)
                    if c is None:
                        c = {
                            **_new_op_metric_acc(),
                            "semantic_key": skey_op,
                            "op_name": oname,
                            "friendly_name": o["friendly_name"],
                            "slot": idx_in_name,
                            "call_idx": o["call_idx"],
                            "module": o["module"],
                            "dur_ns": 0.0,
                            "dur_valid_count": 0,
                            "dur_unavail_count": 0,
                            "timed_kernel_acc": _new_kernel_acc(),
                            "no_compute": o["no_model_float_compute"],
                            "is_comm": o["collective_count"] > 0
                            or o["module"] == "Comm",
                            "op_count": 0,
                            "cov_count": 0,
                            "n": 0,
                        }
                        op_call_acc[ckey] = c
                    c["n"] += 1
                    if o["gpu_duration_ns"] is not None:
                        c["dur_ns"] += o["gpu_duration_ns"]
                        c["dur_valid_count"] += 1
                        for k in o["kernels"]:
                            _add_kernel_record(c["timed_kernel_acc"], k)
                    else:
                        c["dur_unavail_count"] += 1
                    c["op_count"] += o["op_count"]
                    c["cov_count"] += o["covered_op_count"]
                    _add_op_metric_sample(
                        c,
                        dur=o["gpu_duration_ns"],
                        flops=o["useful_flops"],
                        hbm_bytes=o["estimated_hbm_bytes"],
                        mfu=o["mfu_total"],
                        mbu=o["estimated_mbu"],
                        comm_util=o["estimated_comm_utilization"],
                        unavailable_reasons=o.get("unavailable_reasons"),
                        mfu_by_compute_type=o["mfu_by_compute_type"],
                        kernels=o["kernels"],
                    )

            def finalize_op_row(
                acc: dict[str, Any], divisor: int, is_grouped: bool
            ) -> dict[str, Any]:
                if is_grouped:
                    complete_valid = (
                        acc["dur_valid_invocations"] - acc["dur_unavail_invocations"]
                    )
                    complete_denom = divisor - len(acc["dur_unavail_invocations"])
                    if complete_valid and complete_denom > 0:
                        d_ns: float | None = (
                            sum(acc["dur_by_unit"][u] for u in complete_valid)
                            / complete_denom
                        )
                        k_acc = _new_kernel_acc()
                        for u in complete_valid:
                            for k in acc["timed_kernels_by_unit"].get(u, ()):
                                _add_kernel_record(k_acc, k)
                        k_denom = complete_denom
                        timing_partial = False
                    elif acc["dur_valid_invocations"]:
                        fully_untimed = (
                            acc["dur_unavail_invocations"]
                            - acc["dur_valid_invocations"]
                        )
                        partial_denom = divisor - len(fully_untimed)
                        d_ns = (
                            sum(
                                acc["dur_by_unit"][u]
                                for u in acc["dur_valid_invocations"]
                            )
                            / partial_denom
                            if partial_denom > 0
                            else None
                        )
                        k_acc = _new_kernel_acc()
                        for u in acc["dur_valid_invocations"]:
                            for k in acc["timed_kernels_by_unit"].get(u, ()):
                                _add_kernel_record(k_acc, k)
                        k_denom = partial_denom if partial_denom > 0 else divisor
                        timing_partial = d_ns is not None
                    else:
                        d_ns = None
                        k_acc = acc["kernel_acc"]
                        k_denom = divisor
                        timing_partial = False
                    timing_unavail = bool(acc["dur_unavail_invocations"])
                else:
                    if acc["dur_valid_count"] > 0:
                        d_ns = acc["dur_ns"] / acc["dur_valid_count"]
                        k_acc = acc["timed_kernel_acc"]
                        k_denom = acc["dur_valid_count"]
                    else:
                        d_ns = None
                        k_acc = acc["kernel_acc"]
                        k_denom = divisor
                    timing_unavail = acc["dur_unavail_count"] > 0
                    timing_partial = False
                m = _compute_op_metrics(
                    acc,
                    dur_unit_to_sec=1e-9,
                    compute_peaks=compute_peaks,
                    per_unit_divisor=float(divisor),
                )
                cov_r = (
                    (acc["cov_count"] / acc["op_count"]) if acc["op_count"] > 0 else 1.0
                )
                peak_for_op = m["peak_for_op"]
                ridge_for_op: float | None = (
                    peak_for_op / hbm_peak
                    if peak_for_op is not None and hbm_peak is not None
                    else None
                )
                diag = diagnose_bottleneck(
                    m["mfu_v"],
                    m["mbu_v"],
                    m["comm_v"],
                    m["ai"],
                    ridge_for_op,
                    acc["is_comm"],
                    acc["no_compute"],
                    cov_r,
                )
                klist, total_k_us = _finalize_kernels(
                    k_acc,
                    k_denom,
                    (d_ns / 1e3) if d_ns is not None else None,
                    limit=16,
                )
                step_op_dur_ns = (d_ns * freq) if d_ns is not None else None
                return {
                    "semantic_key": acc.get("semantic_key")
                    or f"{acc['friendly_name']}::{acc['op_name']}",
                    "op_name": acc["op_name"],
                    "friendly_name": acc["friendly_name"],
                    "module": acc["module"],
                    "calls": (
                        round(acc["calls_total"] / divisor, 2) if is_grouped else 1
                    ),
                    "call_idx": acc.get("first_call_idx", acc.get("call_idx", 0)),
                    "slot": acc.get("slot", 0),
                    "dur_us": round(d_ns / 1e3, 3) if d_ns is not None else None,
                    "layer_ratio_pct": (
                        round((d_ns / dur_ns * 100.0), 2)
                        if d_ns is not None and dur_ns is not None and dur_ns > 0
                        else None
                    ),
                    "e2e_ratio_pct": (
                        round((step_op_dur_ns / e2e_denom_ns * 100.0), 3)
                        if step_op_dur_ns is not None and e2e_denom_ns is not None
                        else None
                    ),
                    "flops": m["flops"],
                    "hbm_bytes": m["hbm_bytes"],
                    "ai": round(m["ai"], 2) if m["ai"] is not None else None,
                    "achieved_tflops": (
                        round(m["tflops"], 2) if m["tflops"] is not None else None
                    ),
                    "achieved_bw_tbs": (
                        round(m["bw_tbs"], 3) if m["bw_tbs"] is not None else None
                    ),
                    "has_unavailable_cost": m["has_unavail"],
                    "cost_coverage_partial": m["partial"],
                    "has_unavailable_timing": timing_unavail,
                    "timing_coverage_partial": timing_partial,
                    "unavailable_reasons": list(acc["unavailable_reasons"]),
                    "mfu": (
                        round(m["mfu_v"] * 100.0, 2) if m["mfu_v"] is not None else None
                    ),
                    "mbu": (
                        round(m["mbu_v"] * 100.0, 2) if m["mbu_v"] is not None else None
                    ),
                    "comm_util": (
                        round(m["comm_v"] * 100.0, 2)
                        if m["comm_v"] is not None
                        else None
                    ),
                    "compute_type": m["dom_ct"],
                    "peak_tflops": (
                        round(peak_for_op / 1e12, 1)
                        if peak_for_op is not None
                        else None
                    ),
                    "bottleneck": diag,
                    "kernel_sum_us": round(total_k_us, 3),
                    "kernels": klist,
                }

            ops_grouped = [finalize_op_row(g, bn, True) for g in op_group_acc.values()]
            ops_grouped.sort(
                key=lambda r: -(r["dur_us"] if r["dur_us"] is not None else -1.0)
            )
            cum = 0.0
            for r in ops_grouped:
                if r["layer_ratio_pct"] is not None:
                    cum += r["layer_ratio_pct"]
                    r["cum_layer_pct"] = round(min(cum, 100.0), 2)
                else:
                    r["cum_layer_pct"] = None

            ops_ordered = [
                finalize_op_row(c, c["n"], False) for c in op_call_acc.values()
            ]
            ops_ordered.sort(key=lambda r: r["call_idx"])

            tl = next((x["timeline"] for x in blist if x["timeline"] is not None), None)
            layers_out.append(
                {
                    "key": lkey,
                    "label": first["label"],
                    "module_name": first["module_name"],
                    "layer_id": first["layer_id"],
                    "occurrence": first["occurrence"],
                    "is_draft": first["is_draft"],
                    "layer_type": first["layer_type"],
                    "dur_us": round(dur_ns / 1e3, 2) if dur_ns is not None else None,
                    "step_dur_us": (
                        round(step_dur_ns / 1e3, 2) if step_dur_ns is not None else None
                    ),
                    "step_frequency": round(freq, 4),
                    "active_us": (
                        round(active_ns / 1e3, 2) if active_ns is not None else None
                    ),
                    "bubble_us": (
                        round(bubble_ns / 1e3, 2) if bubble_ns is not None else None
                    ),
                    "bubble_pct": (
                        round((bubble_ns / dur_ns * 100.0), 2)
                        if bubble_ns is not None and dur_ns is not None and dur_ns > 0
                        else 0.0
                    ),
                    "e2e_ratio_pct": (
                        round((step_dur_ns / e2e_denom_ns * 100.0), 3)
                        if step_dur_ns is not None and e2e_denom_ns is not None
                        else None
                    ),
                    "mfu": round(l_mfu * 100.0, 2) if l_mfu is not None else None,
                    "mbu": round(l_mbu * 100.0, 2) if l_mbu is not None else None,
                    "comm_util": (
                        round(l_comm * 100.0, 2) if l_comm is not None else None
                    ),
                    "flops": flops,
                    "hbm_bytes": hbm,
                    "ai": l_ai,
                    "achieved_tflops": l_achieved_tflops,
                    "achieved_bw_tbs": l_achieved_bw,
                    "has_unavailable_cost": l_has_unavail,
                    "cost_coverage_partial": l_partial,
                    "unavailable_reasons": l_reasons,
                    "op_count": first["op_count"],
                    "covered_op_count": first["covered_op_count"],
                    "bottleneck_resource": first["bottleneck_resource"],
                    "roofline_efficiency": (
                        round(first["roofline_efficiency"] * 100.0, 2)
                        if first["roofline_efficiency"] is not None
                        else None
                    ),
                    "io_amplification": (
                        round(first["io_amplification"], 2)
                        if first["io_amplification"] is not None
                        else None
                    ),
                    "layer_min_mbu": (
                        round(first["layer_min_mbu"] * 100.0, 2)
                        if first["layer_min_mbu"] is not None
                        else None
                    ),
                    "comm_time_fraction": (
                        round(first["comm_time_fraction"] * 100.0, 2)
                        if first["comm_time_fraction"] is not None
                        else None
                    ),
                    "module_breakdown_us": {
                        k: round(v / 1e3, 2) for k, v in mod_acc.items()
                    },
                    "ops_grouped": ops_grouped,
                    "ops_ordered": ops_ordered,
                    "timeline": tl,
                }
            )

        # Layer-type aggregates (weighted by per-step frequency and merging raw
        # per-step op samples so valid durations and paired AI are preserved).
        ltype_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for lrec in layers_out:
            ltype_groups[lrec["layer_type"]].append(lrec)

        layer_types_out: list[dict[str, Any]] = []
        ordered_ltypes = sorted(
            ltype_groups.keys(),
            key=lambda lt: (
                1 if lt == "Draft" else 0,
                -sum(
                    x["step_dur_us"]
                    for x in ltype_groups[lt]
                    if x["step_dur_us"] is not None
                ),
            ),
        )
        for ltype in ordered_ltypes:
            grp = ltype_groups[ltype]
            cnt = len(grp)
            raw_ltype_instances = [
                inst for lrec in grp for inst in layer_buckets[lrec["key"]]
            ]
            total_invocations = len(raw_ltype_instances)
            valid_raw_dur = [
                inst
                for inst in raw_ltype_instances
                if inst["gpu_duration_ns"] is not None
            ]
            valid_raw_act = [
                inst
                for inst in raw_ltype_instances
                if inst["gpu_active_ns"] is not None
            ]
            valid_raw_bub = [
                inst for inst in raw_ltype_instances if inst["bubble_ns"] is not None
            ]
            # Per-step total duration weights each layer by its appearance frequency.
            total_dur_us = sum(
                x["step_dur_us"] for x in grp if x["step_dur_us"] is not None
            )
            avg_dur_us: float | None = (
                sum(inst["gpu_duration_ns"] for inst in valid_raw_dur)
                / len(valid_raw_dur)
                / 1e3
                if valid_raw_dur
                else None
            )
            avg_active_us: float | None = (
                sum(inst["gpu_active_ns"] for inst in valid_raw_act)
                / len(valid_raw_act)
                / 1e3
                if valid_raw_act
                else avg_dur_us
            )
            avg_bubble_us: float | None = (
                sum(inst["bubble_ns"] for inst in valid_raw_bub)
                / len(valid_raw_bub)
                / 1e3
                if valid_raw_bub
                else None
            )
            mfus_g = [
                (inst["mfu_total"], inst["gpu_duration_ns"])
                for inst in raw_ltype_instances
                if inst["mfu_total"] is not None and inst["gpu_duration_ns"] is not None
            ]
            mbus_g = [
                (inst["estimated_mbu"], inst["gpu_duration_ns"])
                for inst in raw_ltype_instances
                if inst["estimated_mbu"] is not None
                and inst["gpu_duration_ns"] is not None
            ]
            comms_g = [
                (inst["estimated_comm_utilization"], inst["gpu_duration_ns"])
                for inst in raw_ltype_instances
                if inst["estimated_comm_utilization"] is not None
                and inst["gpu_duration_ns"] is not None
            ]
            valid_grp_for_minmax = [x for x in grp if x["dur_us"] is not None]
            if valid_grp_for_minmax:
                min_l = min(valid_grp_for_minmax, key=lambda x: x["dur_us"])
                max_l = max(valid_grp_for_minmax, key=lambda x: x["dur_us"])
                sorted_grp = sorted(valid_grp_for_minmax, key=lambda x: x["dur_us"])
            else:
                min_l = max_l = grp[0]
                sorted_grp = grp

            op_type_acc: dict[str, dict[str, Any]] = {}
            for inst_idx, inst in enumerate(raw_ltype_instances):
                for o in inst["ops"]:
                    on = o.get("semantic_key") or _generic_semantic_key(
                        o["module"],
                        o["friendly_name"],
                        o["op_name"],
                        o.get("module_path"),
                    )
                    a = op_type_acc.get(on)
                    if a is None:
                        a = {
                            **_new_op_metric_acc(),
                            "semantic_key": on,
                            "op_name": o["op_name"],
                            "friendly_name": o["friendly_name"],
                            "module": o["module"],
                            "dur_ns_sum": 0.0,
                            "dur_by_inst": defaultdict(float),
                            "timed_kernels_by_inst": defaultdict(list),
                            "dur_valid_insts": set(),
                            "dur_unavail_insts": set(),
                            "calls_total": 0,
                            "no_compute": o["no_model_float_compute"],
                            "is_comm": o["collective_count"] > 0
                            or o["module"] == "Comm",
                            "op_count": 0,
                            "cov_count": 0,
                        }
                        op_type_acc[on] = a
                    a["calls_total"] += 1
                    a["op_count"] += o["op_count"]
                    a["cov_count"] += o["covered_op_count"]
                    if o["gpu_duration_ns"] is not None:
                        a["dur_ns_sum"] += o["gpu_duration_ns"]
                        a["dur_by_inst"][inst_idx] += o["gpu_duration_ns"]
                        a["dur_valid_insts"].add(inst_idx)
                        if o["kernels"]:
                            a["timed_kernels_by_inst"][inst_idx].extend(o["kernels"])
                    else:
                        a["dur_unavail_insts"].add(inst_idx)
                    _add_op_metric_sample(
                        a,
                        dur=o["gpu_duration_ns"],
                        flops=o["useful_flops"],
                        hbm_bytes=o["estimated_hbm_bytes"],
                        mfu=o["mfu_total"],
                        mbu=o["estimated_mbu"],
                        comm_util=o["estimated_comm_utilization"],
                        unavailable_reasons=o.get("unavailable_reasons"),
                        mfu_by_compute_type=o["mfu_by_compute_type"],
                        kernels=o["kernels"],
                    )

            typical_ops = []
            for a in op_type_acc.values():
                complete_valid_insts = a["dur_valid_insts"] - a["dur_unavail_insts"]
                complete_denom = total_invocations - len(a["dur_unavail_insts"])
                if complete_valid_insts and complete_denom > 0:
                    d_avg_ns: float | None = (
                        sum(a["dur_by_inst"][u] for u in complete_valid_insts)
                        / complete_denom
                    )
                    k_acc = _new_kernel_acc()
                    for u in complete_valid_insts:
                        for k in a["timed_kernels_by_inst"].get(u, ()):
                            _add_kernel_record(k_acc, k)
                    k_denom = complete_denom
                    timing_partial = False
                elif a["dur_valid_insts"]:
                    fully_untimed_insts = a["dur_unavail_insts"] - a["dur_valid_insts"]
                    partial_denom = total_invocations - len(fully_untimed_insts)
                    d_avg_ns = (
                        sum(a["dur_by_inst"][u] for u in a["dur_valid_insts"])
                        / partial_denom
                        if partial_denom > 0
                        else None
                    )
                    k_acc = _new_kernel_acc()
                    for u in a["dur_valid_insts"]:
                        for k in a["timed_kernels_by_inst"].get(u, ()):
                            _add_kernel_record(k_acc, k)
                    k_denom = (
                        partial_denom
                        if partial_denom > 0
                        else max(1, total_invocations)
                    )
                    timing_partial = d_avg_ns is not None
                else:
                    d_avg_ns = None
                    k_acc = a["kernel_acc"]
                    k_denom = max(1, total_invocations)
                    timing_partial = False
                d_avg = (d_avg_ns / 1e3) if d_avg_ns is not None else None
                # Frequency-weighted group per-step duration
                d_total = (
                    (d_avg_ns * (total_invocations / n_s) / 1e3)
                    if d_avg_ns is not None
                    else None
                )
                m = _compute_op_metrics(
                    a,
                    dur_unit_to_sec=1e-9,
                    compute_peaks=compute_peaks,
                    per_unit_divisor=float(max(1, total_invocations)),
                )
                timing_unavail = bool(a["dur_unavail_insts"])
                cov_r = (a["cov_count"] / a["op_count"]) if a["op_count"] > 0 else 1.0
                peak_for_op = m["peak_for_op"]
                ridge_for_op: float | None = (
                    peak_for_op / hbm_peak
                    if peak_for_op is not None and hbm_peak is not None
                    else None
                )
                diag = diagnose_bottleneck(
                    m["mfu_v"],
                    m["mbu_v"],
                    m["comm_v"],
                    m["ai"],
                    ridge_for_op,
                    a["is_comm"],
                    a["no_compute"],
                    cov_r,
                )
                klist, _ = _finalize_kernels(
                    k_acc,
                    k_denom,
                    d_avg,
                    limit=12,
                    calls_digits=2,
                    dur_digits=3,
                )
                typical_ops.append(
                    {
                        "semantic_key": a["semantic_key"],
                        "op_name": a["op_name"],
                        "friendly_name": a["friendly_name"],
                        "module": a["module"],
                        "calls": round(a["calls_total"] / max(1, total_invocations), 2),
                        "dur_us": round(d_avg, 3) if d_avg is not None else None,
                        "total_group_dur_us": (
                            round(d_total, 2) if d_total is not None else None
                        ),
                        "layer_ratio_pct": (
                            round((d_avg / avg_dur_us * 100.0), 2)
                            if d_avg is not None
                            and avg_dur_us is not None
                            and avg_dur_us > 0
                            else None
                        ),
                        "e2e_ratio_pct": (
                            round((d_avg * 1e3 / e2e_denom_ns * 100.0), 3)
                            if d_avg is not None and e2e_denom_ns is not None
                            else None
                        ),
                        "group_e2e_ratio_pct": (
                            round((d_total * 1e3 / e2e_denom_ns * 100.0), 2)
                            if d_total is not None and e2e_denom_ns is not None
                            else None
                        ),
                        "flops": m["flops"],
                        "hbm_bytes": m["hbm_bytes"],
                        "ai": round(m["ai"], 2) if m["ai"] is not None else None,
                        "achieved_tflops": (
                            round(m["tflops"], 2) if m["tflops"] is not None else None
                        ),
                        "achieved_bw_tbs": (
                            round(m["bw_tbs"], 3) if m["bw_tbs"] is not None else None
                        ),
                        "has_unavailable_cost": m["has_unavail"],
                        "cost_coverage_partial": m["partial"],
                        "has_unavailable_timing": timing_unavail,
                        "timing_coverage_partial": timing_partial,
                        "unavailable_reasons": list(a["unavailable_reasons"]),
                        "mfu": (
                            round(m["mfu_v"] * 100.0, 2)
                            if m["mfu_v"] is not None
                            else None
                        ),
                        "mbu": (
                            round(m["mbu_v"] * 100.0, 2)
                            if m["mbu_v"] is not None
                            else None
                        ),
                        "comm_util": (
                            round(m["comm_v"] * 100.0, 2)
                            if m["comm_v"] is not None
                            else None
                        ),
                        "compute_type": m["dom_ct"],
                        "peak_tflops": (
                            round(peak_for_op / 1e12, 1)
                            if peak_for_op is not None
                            else None
                        ),
                        "bottleneck": diag,
                        "kernels": klist,
                    }
                )
            typical_ops.sort(
                key=lambda r: -(r["dur_us"] if r["dur_us"] is not None else -1.0)
            )
            cum = 0.0
            for r in typical_ops:
                if r["layer_ratio_pct"] is not None:
                    cum += r["layer_ratio_pct"]
                    r["cum_layer_pct"] = round(min(cum, 100.0), 2)
                else:
                    r["cum_layer_pct"] = None

            median_layer = sorted_grp[len(sorted_grp) // 2]
            lt_mod_sum: dict[str, float] = defaultdict(float)
            lt_mod_source = valid_raw_dur if valid_raw_dur else raw_ltype_instances
            lt_mod_denom = max(1, len(lt_mod_source))
            for inst in lt_mod_source:
                for m, v in inst["module_dur_ns"].items():
                    lt_mod_sum[m] += (v / 1e3) / lt_mod_denom
            lt_mod_breakdown = [
                {
                    "module": m,
                    "color": merged_module_meta.get(m, {"color": "#64748B"})["color"],
                    "dur_us": round(us, 2),
                    "pct": (
                        round((us / avg_dur_us * 100.0), 1)
                        if avg_dur_us is not None and avg_dur_us > 0
                        else 0.0
                    ),
                }
                for m, us in sorted(lt_mod_sum.items(), key=lambda z: -z[1])
                if us > 0.01
            ]
            lt_meta = layer_type_meta.get(ltype, {"label": ltype, "color": "#475569"})
            layer_types_out.append(
                {
                    "key": f"type::{ltype}",
                    "layer_type": ltype,
                    "label": lt_meta["label"],
                    "color": lt_meta["color"],
                    "count": cnt,
                    "avg_calls_per_step": round(total_invocations / n_s, 2),
                    "avg_dur_us": (
                        round(avg_dur_us, 2) if avg_dur_us is not None else None
                    ),
                    "total_dur_ms": round(total_dur_us / 1e3, 3),
                    "avg_active_us": (
                        round(avg_active_us, 2) if avg_active_us is not None else None
                    ),
                    "avg_bubble_us": (
                        round(avg_bubble_us, 2) if avg_bubble_us is not None else None
                    ),
                    "bubble_pct": (
                        round((avg_bubble_us / avg_dur_us * 100.0), 2)
                        if avg_bubble_us is not None
                        and avg_dur_us is not None
                        and avg_dur_us > 0
                        else 0.0
                    ),
                    "single_e2e_ratio_pct": (
                        round((avg_dur_us * 1e3 / e2e_denom_ns * 100.0), 2)
                        if avg_dur_us is not None and e2e_denom_ns is not None
                        else None
                    ),
                    "total_e2e_ratio_pct": (
                        round((total_dur_us * 1e3 / e2e_denom_ns * 100.0), 2)
                        if valid_raw_dur and e2e_denom_ns is not None
                        else None
                    ),
                    "mfu": (
                        round(_weighted_avg(mfus_g) * 100.0, 2) if mfus_g else None
                    ),
                    "mbu": (
                        round(_weighted_avg(mbus_g) * 100.0, 2) if mbus_g else None
                    ),
                    "comm_util": (
                        round(_weighted_avg(comms_g) * 100.0, 2) if comms_g else None
                    ),
                    "min_layer": {
                        "key": min_l["key"],
                        "label": min_l["label"],
                        "dur_us": min_l["dur_us"],
                    },
                    "max_layer": {
                        "key": max_l["key"],
                        "label": max_l["label"],
                        "dur_us": max_l["dur_us"],
                    },
                    "median_layer_key": median_layer["key"],
                    "layer_keys": [x["key"] for x in grp],
                    "module_breakdown": lt_mod_breakdown,
                    "ops_grouped": typical_ops,
                }
            )

        # Global Top Ops
        global_op_acc: dict[tuple[str, str], dict[str, Any]] = {}
        for s_idx, step_rec in enumerate(steps_sel):
            all_step_ops: list[tuple[dict[str, Any], str, str | None]] = []
            for lrec in step_rec["layers"]:
                for o in lrec["ops"]:
                    all_step_ops.append((o, lrec["layer_type"], lrec["key"]))
            for o in step_rec["non_layer_ops"]:
                all_step_ops.append(
                    (
                        o,
                        (
                            "Draft"
                            if o.get("is_draft_non_layer")
                            else (
                                "Ambiguous"
                                if o.get("is_ambiguous_layer_op")
                                else "Non-Layer"
                            )
                        ),
                        None,
                    )
                )

            for o, ltype, lkey in all_step_ops:
                is_unresolved = ltype == "Ambiguous"
                if ltype == "Draft":
                    bucket_group = "Draft"
                elif is_unresolved:
                    bucket_group = "Unresolved"
                else:
                    bucket_group = o["module"]
                fname = o["friendly_name"]
                if ltype == "Draft" and not fname.lower().startswith("draft"):
                    fname = f"Draft {fname}"
                elif is_unresolved and not fname.lower().startswith("unresolved"):
                    fname = f"Unresolved {fname}"
                base_skey = o.get("semantic_key") or _generic_semantic_key(
                    bucket_group, fname, o["op_name"], o.get("module_path")
                )
                skey_global = f"Unresolved::{base_skey}" if is_unresolved else base_skey
                gkey = (skey_global, bucket_group)
                a = global_op_acc.get(gkey)
                if a is None:
                    a = {
                        **_new_op_metric_acc(),
                        "semantic_key": skey_global,
                        "op_name": o["op_name"],
                        "friendly_name": fname,
                        "module": bucket_group,
                        "layer_types": Counter(),
                        "layer_keys": set(),
                        "calls": 0,
                        "dur_ns": 0.0,
                        "dur_valid_count": 0,
                        "dur_by_step": defaultdict(float),
                        "timed_kernels_by_step": defaultdict(list),
                        "dur_valid_steps": set(),
                        "dur_unavail_steps": set(),
                        "no_compute": o["no_model_float_compute"],
                        "is_comm": o["collective_count"] > 0 or o["module"] == "Comm",
                        "op_count": 0,
                        "cov_count": 0,
                    }
                    global_op_acc[gkey] = a
                a["calls"] += 1
                if o["gpu_duration_ns"] is not None:
                    a["dur_ns"] += o["gpu_duration_ns"]
                    a["dur_valid_count"] += 1
                    a["dur_by_step"][s_idx] += o["gpu_duration_ns"]
                    a["dur_valid_steps"].add(s_idx)
                    if o["kernels"]:
                        a["timed_kernels_by_step"][s_idx].extend(o["kernels"])
                else:
                    a["dur_unavail_steps"].add(s_idx)
                a["op_count"] += o["op_count"]
                a["cov_count"] += o["covered_op_count"]
                a["layer_types"][ltype] += 1
                if lkey:
                    a["layer_keys"].add(lkey)
                _add_op_metric_sample(
                    a,
                    dur=o["gpu_duration_ns"],
                    flops=o["useful_flops"],
                    hbm_bytes=o["estimated_hbm_bytes"],
                    mfu=o["mfu_total"],
                    mbu=o["estimated_mbu"],
                    comm_util=o["estimated_comm_utilization"],
                    unavailable_reasons=o.get("unavailable_reasons"),
                    mfu_by_compute_type=o["mfu_by_compute_type"],
                    kernels=o["kernels"],
                )

        global_ops_out: list[dict[str, Any]] = []
        for a in global_op_acc.values():
            complete_valid_steps = a["dur_valid_steps"] - a["dur_unavail_steps"]
            complete_denom = n_s - len(a["dur_unavail_steps"])
            if complete_valid_steps and complete_denom > 0:
                d_ns: float | None = (
                    sum(a["dur_by_step"][u] for u in complete_valid_steps)
                    / complete_denom
                )
                k_acc = _new_kernel_acc()
                for u in complete_valid_steps:
                    for k in a["timed_kernels_by_step"].get(u, ()):
                        _add_kernel_record(k_acc, k)
                k_denom = complete_denom
                timing_partial = False
            elif a["dur_valid_steps"]:
                fully_untimed_steps = a["dur_unavail_steps"] - a["dur_valid_steps"]
                partial_denom = n_s - len(fully_untimed_steps)
                d_ns = (
                    sum(a["dur_by_step"][u] for u in a["dur_valid_steps"])
                    / partial_denom
                    if partial_denom > 0
                    else None
                )
                k_acc = _new_kernel_acc()
                for u in a["dur_valid_steps"]:
                    for k in a["timed_kernels_by_step"].get(u, ()):
                        _add_kernel_record(k_acc, k)
                k_denom = partial_denom if partial_denom > 0 else n_s
                timing_partial = d_ns is not None
            else:
                d_ns = None
                k_acc = a["kernel_acc"]
                k_denom = n_s
                timing_partial = False
            calls_per_step = a["calls"] / n_s
            avg_call_ns: float | None = (
                (a["dur_ns"] / a["dur_valid_count"])
                if a["dur_valid_count"] > 0
                else None
            )
            m = _compute_op_metrics(
                a,
                dur_unit_to_sec=1e-9,
                compute_peaks=compute_peaks,
                per_unit_divisor=float(n_s),
            )
            timing_unavail = bool(a["dur_unavail_steps"])
            cov_r = (a["cov_count"] / a["op_count"]) if a["op_count"] > 0 else 1.0
            peak_for_op = m["peak_for_op"]
            ridge_for_op: float | None = (
                peak_for_op / hbm_peak
                if peak_for_op is not None and hbm_peak is not None
                else None
            )
            diag = diagnose_bottleneck(
                m["mfu_v"],
                m["mbu_v"],
                m["comm_v"],
                m["ai"],
                ridge_for_op,
                a["is_comm"],
                a["no_compute"],
                cov_r,
            )
            primary_ltype = (
                a["layer_types"].most_common(1)[0][0] if a["layer_types"] else "Other"
            )
            klist, _ = _finalize_kernels(
                k_acc,
                k_denom,
                (d_ns / 1e3) if d_ns is not None else None,
                limit=10,
                calls_digits=1,
                dur_digits=2,
            )
            total_dur_us = round(d_ns / 1e3, 2) if d_ns is not None else None
            e2e_ratio_pct = (
                round((d_ns / e2e_denom_ns * 100.0), 2)
                if d_ns is not None and e2e_denom_ns is not None
                else None
            )
            ai_val = round(m["ai"], 2) if m["ai"] is not None else None
            achieved_tflops = round(m["tflops"], 2) if m["tflops"] is not None else None
            is_roofline_core = bool(
                ai_val is not None
                and ai_val >= 2.0
                and achieved_tflops is not None
                and achieved_tflops > 0.0
                and total_dur_us is not None
                and total_dur_us > 0.0
                and a["module"] != "Norm / Quant"
                and (e2e_ratio_pct is None or e2e_ratio_pct >= 0.25)
            )
            global_ops_out.append(
                {
                    "semantic_key": a["semantic_key"],
                    "op_name": a["op_name"],
                    "friendly_name": a["friendly_name"],
                    "module": a["module"],
                    "primary_layer_type": primary_ltype,
                    "layer_count": len(a["layer_keys"]),
                    "sample_layer_key": (
                        sorted(a["layer_keys"])[0] if a["layer_keys"] else None
                    ),
                    "calls_per_step": round(calls_per_step, 1),
                    "total_dur_us": total_dur_us,
                    "avg_call_dur_us": (
                        round(avg_call_ns / 1e3, 2) if avg_call_ns is not None else None
                    ),
                    "e2e_ratio_pct": e2e_ratio_pct,
                    "flops": m["flops"],
                    "hbm_bytes": m["hbm_bytes"],
                    "ai": ai_val,
                    "achieved_tflops": achieved_tflops,
                    "achieved_bw_tbs": (
                        round(m["bw_tbs"], 3) if m["bw_tbs"] is not None else None
                    ),
                    "is_roofline_core": is_roofline_core,
                    "has_unavailable_cost": m["has_unavail"],
                    "cost_coverage_partial": m["partial"],
                    "has_unavailable_timing": timing_unavail,
                    "timing_coverage_partial": timing_partial,
                    "unavailable_reasons": list(a["unavailable_reasons"]),
                    "mfu": (
                        round(m["mfu_v"] * 100.0, 2) if m["mfu_v"] is not None else None
                    ),
                    "mbu": (
                        round(m["mbu_v"] * 100.0, 2) if m["mbu_v"] is not None else None
                    ),
                    "comm_util": (
                        round(m["comm_v"] * 100.0, 2)
                        if m["comm_v"] is not None
                        else None
                    ),
                    "compute_type": m["dom_ct"],
                    "peak_tflops": (
                        round(peak_for_op / 1e12, 1)
                        if peak_for_op is not None
                        else None
                    ),
                    "bottleneck": diag,
                    "kernels": klist,
                }
            )
        global_ops_out.sort(
            key=lambda r: -(
                r["total_dur_us"] if r["total_dur_us"] is not None else -1.0
            )
        )
        cum_e2e = 0.0
        for r in global_ops_out:
            if r["e2e_ratio_pct"] is not None:
                cum_e2e += r["e2e_ratio_pct"]
                r["cum_e2e_pct"] = round(min(cum_e2e, 100.0), 2)
            else:
                r["cum_e2e_pct"] = None

        # Functional Module E2E Composition (omitted when no measured E2E denominator exists)
        module_comp: list[dict[str, Any]] = []
        comp: list[dict[str, Any]] = []
        if e2e_denom_ns is not None:
            mod_e2e_acc: dict[str, float] = defaultdict(float)
            mod_layer_cnt: dict[str, set[str]] = defaultdict(set)
            for o in global_ops_out:
                if (
                    o["module"] in ("Draft", "Unresolved")
                    or o["primary_layer_type"] == "Ambiguous"
                    or o["total_dur_us"] is None
                ):
                    continue
                mod_e2e_acc[o["module"]] += o["total_dur_us"]
            for lrec in layers_out:
                if lrec["is_draft"]:
                    continue
                for m in (lrec.get("module_breakdown_us") or {}).keys():
                    mod_layer_cnt[m].add(lrec["key"])

            total_mod_e2e_us = 0.0
            for m, us in sorted(mod_e2e_acc.items(), key=lambda z: -z[1]):
                if us <= 0:
                    continue
                total_mod_e2e_us += us
                lcnt = len(mod_layer_cnt.get(m, set()))
                m_label = f"{m} (×{lcnt} layers)" if lcnt > 0 else m
                module_comp.append(
                    {
                        "key": f"mod::{m}",
                        "module": m,
                        "label": m_label,
                        "color": merged_module_meta.get(m, {"color": "#64748B"})[
                            "color"
                        ],
                        "dur_ms": round(us / 1e3, 3),
                        "pct": round(us * 1e3 / e2e_denom_ns * 100.0, 2),
                        "filter_module": m,
                    }
                )
            has_untimed_main_op = any(
                o["module"] not in ("Draft", "Unresolved")
                and o["primary_layer_type"] != "Ambiguous"
                and (o["total_dur_us"] is None or o.get("timing_coverage_partial"))
                for o in global_ops_out
            )
            ref_e2e_us = (
                (avg_main_e2e_ns / 1e3)
                if avg_main_e2e_ns is not None
                else (e2e_denom_ns / 1e3)
            )
            mod_gap_us = max(0.0, ref_e2e_us - total_mod_e2e_us)
            if mod_gap_us > ref_e2e_us * 0.008:
                module_comp.append(
                    {
                        "key": "mod::gap",
                        "module": (
                            "Untimed / Unscoped"
                            if has_untimed_main_op
                            else "Bubble / Unscoped"
                        ),
                        "label": (
                            "Untimed / Unclassified"
                            if has_untimed_main_op
                            else "Bubble / Unclassified"
                        ),
                        "color": "#CBD5E1",
                        "dur_ms": round(mod_gap_us / 1e3, 3),
                        "pct": round(mod_gap_us * 1e3 / e2e_denom_ns * 100.0, 2),
                        "filter_module": None,
                    }
                )

            # Layer-Type E2E Composition
            main_layers_sum_us = 0.0
            for lt in layer_types_out:
                if lt["layer_type"] == "Draft":
                    continue
                seg_us = lt["total_dur_ms"] * 1e3
                main_layers_sum_us += seg_us
                comp.append(
                    {
                        "key": lt["key"],
                        "label": f"{lt['label']} (×{lt['count']})",
                        "color": lt["color"],
                        "dur_ms": lt["total_dur_ms"],
                        "pct": round(seg_us * 1e3 / e2e_denom_ns * 100.0, 2),
                        "drill_key": lt["key"],
                    }
                )
            non_layer_main_us = sum(
                o["total_dur_us"]
                for o in global_ops_out
                if o["primary_layer_type"] == "Non-Layer"
                and o["module"] != "Draft"
                and o["total_dur_us"] is not None
            )
            if non_layer_main_us > 0:
                comp.append(
                    {
                        "key": "non_layer",
                        "label": "Non-Layer (LM Head / Emb)",
                        "color": "#059669",
                        "dur_ms": round(non_layer_main_us / 1e3, 3),
                        "pct": round(non_layer_main_us * 1e3 / e2e_denom_ns * 100.0, 2),
                        "drill_key": None,
                    }
                )
            residual_us = max(0.0, ref_e2e_us - main_layers_sum_us - non_layer_main_us)
            if residual_us > ref_e2e_us * 0.005:
                comp.append(
                    {
                        "key": "other_gap",
                        "label": "Inter-Layer Gap / Unscoped",
                        "color": "#CBD5E1",
                        "dur_ms": round(residual_us / 1e3, 3),
                        "pct": round(residual_us * 1e3 / e2e_denom_ns * 100.0, 2),
                        "drill_key": None,
                    }
                )

        roofline_e2e_cutoff_unavailable = any(
            o["is_roofline_core"] and o["e2e_ratio_pct"] is None for o in global_ops_out
        )
        main_bubble_ns = (
            max(0.0, avg_main_e2e_ns - avg_main_active_ns)
            if avg_main_e2e_ns is not None and avg_main_active_ns is not None
            else None
        )
        return {
            "step_count": n_s,
            "summary": {
                "main_model_name": steps_sel[0]["main_model_name"],
                "draft_model_name": steps_sel[0]["draft_model_name"],
                "main_e2e_ms": (
                    round(avg_main_e2e_ns / 1e6, 3)
                    if avg_main_e2e_ns is not None
                    else None
                ),
                "main_active_ms": (
                    round(avg_main_active_ns / 1e6, 3)
                    if avg_main_active_ns is not None
                    else None
                ),
                "main_bubble_ms": (
                    round(main_bubble_ns / 1e6, 3)
                    if main_bubble_ns is not None
                    else None
                ),
                "main_bubble_pct": (
                    round(main_bubble_ns / e2e_denom_ns * 100.0, 2)
                    if main_bubble_ns is not None and e2e_denom_ns is not None
                    else None
                ),
                "draft_e2e_ms": (
                    round(avg_draft_e2e_ns / 1e6, 3)
                    if avg_draft_e2e_ns is not None
                    else None
                ),
                "total_step_e2e_ms": (
                    round(avg_total_e2e_ns / 1e6, 3)
                    if avg_total_e2e_ns is not None
                    else None
                ),
                "mfu_total": round(avg_mfu * 100.0, 2) if avg_mfu is not None else None,
                "estimated_mbu": (
                    round(avg_mbu * 100.0, 2) if avg_mbu is not None else None
                ),
                "estimated_comm_util": (
                    round(avg_comm * 100.0, 3) if avg_comm is not None else None
                ),
                "useful_tflops": summary_useful_tflops,
                "hbm_bw_tbs": summary_hbm_bw_tbs,
                "ai": summary_ai,
                "op_count": avg_op_count,
                "covered_op_count": avg_cov_count,
                "total_ops": total_op_count,
                "total_covered_ops": total_cov_count,
                "coverage_pct": coverage_pct,
                "has_unavailable_cost": summary_has_unavail,
                "cost_coverage_partial": summary_partial,
                "unavailable_reasons": summary_reasons,
            },
            "module_composition": module_comp,
            "composition": comp,
            "roofline_e2e_cutoff_unavailable": roofline_e2e_cutoff_unavailable,
            "layer_types": layer_types_out,
            "layers": layers_out,
            "global_ops": global_ops_out,
        }

    step_timeline_bars = [
        {
            "key": skey,
            "label": per_step_data[skey]["meta"]["label"],
            "iter_id": per_step_data[skey]["meta"]["iter_id"],
            "main_e2e_ms": (
                round(per_step_data[skey]["main_e2e_ns"] / 1e6, 3)
                if per_step_data[skey]["main_e2e_ns"] is not None
                else None
            ),
            "draft_e2e_ms": (
                round(per_step_data[skey]["draft_e2e_ns"] / 1e6, 3)
                if per_step_data[skey]["draft_e2e_ns"] is not None
                else None
            ),
            "mfu": (
                round(per_step_data[skey]["main_mfu"] * 100.0, 2)
                if per_step_data[skey]["main_mfu"] is not None
                else None
            ),
            "mbu": (
                round(per_step_data[skey]["main_mbu"] * 100.0, 2)
                if per_step_data[skey]["main_mbu"] is not None
                else None
            ),
        }
        for skey in step_keys_order
    ]

    views: dict[str, Any] = {"all": summarize_view(step_keys_order)}
    for skey in step_keys_order:
        sv = summarize_view([skey])
        for lrec in sv["layers"]:
            lrec["timeline"] = None
            for o in lrec["ops_ordered"]:
                o["kernels"] = o["kernels"][:4]
            for o in lrec["ops_grouped"]:
                o["kernels"] = o["kernels"][:6]
        for lt in sv["layer_types"]:
            for o in lt["ops_grouped"]:
                o["kernels"] = o["kernels"][:6]
        for o in sv["global_ops"]:
            o["kernels"] = o["kernels"][:6]
        views[skey] = sv

    uncov_acc: dict[str, dict[str, Any]] = {}
    for uk in util.get("uncovered_kernels") or []:
        name = uk.get("name", "unknown")
        a = uncov_acc.get(name)
        if a is None:
            a = {
                "name": name,
                "short_name": shorten_kernel_name(name),
                "count": 0,
                "dur_ns": 0.0,
            }
            uncov_acc[name] = a
        a["count"] += 1
        a["dur_ns"] += float(uk.get("gpu_duration_ns") or 0.0)
    uncovered_top = [
        {
            "name": a["name"],
            "short_name": a["short_name"],
            "calls_per_step": round(a["count"] / num_steps, 1),
            "dur_us_per_step": round((a["dur_ns"] / num_steps) / 1e3, 2),
        }
        for a in sorted(uncov_acc.values(), key=lambda z: -z["dur_ns"])[:20]
    ]

    run_id = util.get("run_id") or run_path.name
    phase = (
        "Prefill"
        if "prefill" in run_id.lower()
        else ("Decode / Verify" if "decode" in run_id.lower() else "Inference")
    )

    return {
        "schema": "tokenspeed.collection_stats/v1",
        "run_id": run_id,
        "run_dir_name": run_path.name,
        "selected_summary": files["util"].name,
        "omitted_summaries": omitted_summaries,
        "phase": phase,
        "rank": util.get("rank", 0),
        "replays": util.get("replays", 0),
        "dropped_records": util.get("dropped_records", 0),
        "parse_errors": util.get("parse_errors", 0),
        "observer_overhead_us_per_step": round(
            float(util.get("observer_overhead_ns") or 0.0) / num_steps / 1e3, 2
        ),
        "uncovered_gpu_ms_per_step": round(
            float(util.get("uncovered_gpu_duration_ns") or 0.0) / num_steps / 1e6, 3
        ),
        "has_trace": bool(trace_events),
        "hardware": {
            "name": hw.get("name", "GPU"),
            "hbm_tbs": round(hbm_peak / 1e12, 2) if hbm_peak is not None else None,
            "bf16_tflops": (
                round(bf16_peak / 1e12, 1) if bf16_peak is not None else None
            ),
            "fp8_tflops": round(fp8_peak / 1e12, 1) if fp8_peak is not None else None,
            "tf32_tflops": (
                round(tf32_peak / 1e12, 1) if tf32_peak is not None else None
            ),
            "fp32_tflops": (
                round(fp32_peak / 1e12, 1) if fp32_peak is not None else None
            ),
            "ridge_bf16": round(ridge_bf16, 2) if ridge_bf16 is not None else None,
            "ridge_fp8": round(ridge_fp8, 2) if ridge_fp8 is not None else None,
            "compute_peaks_tflops": {
                k: round(v / 1e12, 1) for k, v in compute_peaks.items()
            },
        },
        "module_meta": merged_module_meta,
        "layer_type_meta": layer_type_meta,
        "steps": step_timeline_bars,
        "views": views,
        "uncovered_top": uncovered_top,
    }


# ---------------------------------------------------------------------------
# Standalone HTML Renderer & Multi-Run Server
# ---------------------------------------------------------------------------


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_html_report(
    report: dict[str, Any] | None = None,
    *,
    available_runs: list[dict[str, Any]] | None = None,
    inline_assets: bool = True,
    initial_run_id: str | None = None,
    initial_error: str | None = None,
) -> str:
    """Render the interactive report HTML (zero external CDN dependencies)."""
    title = (
        f"{report['run_dir_name']} · TokenSpeed CUPTI Profiler"
        if report
        else "TokenSpeed CUPTI Profiler"
    )
    if inline_assets:
        css = REPORT_ASSETS["style.css"][1]
        js_roof = REPORT_ASSETS["roofline.js"][1]
        js_tl = REPORT_ASSETS["timeline.js"][1]
        js_app = REPORT_ASSETS["app.js"][1]
        head_assets = f"<style>\n{css}\n</style>"
        body_scripts = (
            f"<script>\n{js_roof}\n</script>\n"
            f"<script>\n{js_tl}\n</script>\n"
            f"<script>\n{js_app}\n</script>"
        )
    else:
        head_assets = '<link rel="stylesheet" href="/static/style.css">'
        body_scripts = (
            '<script src="/static/roofline.js"></script>\n'
            '<script src="/static/timeline.js"></script>\n'
            '<script src="/static/app.js"></script>'
        )

    init_report_js = _safe_json_for_script(report) if report is not None else "null"
    runs_js = _safe_json_for_script(available_runs or [])
    resolved_init_id = (
        initial_run_id
        if initial_run_id is not None
        else (report.get("server_run_id") if report is not None else None)
    )
    init_run_id_js = (
        _safe_json_for_script(resolved_init_id)
        if resolved_init_id is not None
        else "null"
    )
    init_error_js = (
        _safe_json_for_script(initial_error) if initial_error is not None else "null"
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{html.escape(title)}</title>\n"
        f"  {head_assets}\n"
        "</head>\n"
        "<body>\n"
        '  <header id="app-topbar" class="topbar"></header>\n'
        '  <main id="app-main" class="container"></main>\n'
        "  <script>\n"
        f"    window.__AVAILABLE_RUNS__ = {runs_js};\n"
        f"    window.__INITIAL_RUN_ID__ = {init_run_id_js};\n"
        f"    window.__INITIAL_REPORT__ = {init_report_js};\n"
        f"    window.__INITIAL_ERROR__ = {init_error_js};\n"
        "  </script>\n"
        f"  {body_scripts}\n"
        "</body>\n"
        "</html>\n"
    )


def export_html_report(
    run_dir: str | Path,
    output_path: str | Path | None = None,
    *,
    semantics: str | ReportSemantics | None = None,
    report: dict[str, Any] | None = None,
) -> Path:
    """Build stats from ``run_dir`` and write a standalone offline HTML report."""
    run_path = Path(run_dir)
    if report is None:
        report = build_collection_stats(run_path, semantics=semantics)
    out = (
        Path(output_path)
        if output_path is not None
        else (
            run_path.parent / f"{run_path.stem}.report.html"
            if run_path.is_file()
            else run_path / "cupti_report.html"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_html_report(report, available_runs=[], inline_assets=True),
        encoding="utf-8",
    )
    return out


class ReportLoadError(RuntimeError):
    """Raised when a discovered profiling run fails to load or parse."""


class _ReportCache:
    def __init__(
        self, root_dir: Path, semantics: str | ReportSemantics | None = None
    ) -> None:
        self.root_dir = root_dir
        self.semantics = semantics
        self._by_util: dict[
            Path, tuple[tuple[float, str | None, float | None], dict[str, Any]]
        ] = {}
        self._canonical_meta: dict[str, dict[str, Any]] = {}
        self._dir_by_name: dict[str, Path] = {}
        self._ambiguous_ids: set[str] = set()

    @staticmethod
    def _fingerprint(
        util_path: Path, util_mtime: float
    ) -> tuple[float, str | None, float | None]:
        trace_path = _find_exact_trace(util_path)
        if trace_path is None:
            return (util_mtime, None, None)
        try:
            trace_mtime = trace_path.stat().st_mtime
        except OSError:
            return (util_mtime, None, None)
        return (util_mtime, str(trace_path), trace_mtime)

    def list_runs(self) -> list[dict[str, Any]]:
        runs = discover_runs(self.root_dir)
        dir_names = {Path(r["dir"]).name for r in runs}
        canonical_ids = {r["id"] for r in runs}
        ambiguous = canonical_ids & dir_names
        canonical: dict[str, dict[str, Any]] = {}
        dirs: dict[str, Path] = {}
        for r in runs:
            rid = r["id"]
            dpath = Path(r["dir"])
            if (
                ":" not in dpath.name
                and dpath.name not in dirs
                and dpath.name not in ambiguous
            ):
                dirs[dpath.name] = dpath
            # Keep first match in discovery order; skip caching any ID that also
            # names a bare run directory so ambiguous IDs always revalidate.
            if rid not in canonical and rid not in ambiguous:
                canonical[rid] = r
        self._canonical_meta = canonical
        self._dir_by_name = dirs
        self._ambiguous_ids = ambiguous
        return runs

    def _resolve_meta(
        self,
        run_id: str,
        runs_list: list[dict[str, Any]],
        *,
        allow_raw: bool = False,
    ) -> dict[str, Any]:
        for meta in runs_list:
            if meta["id"] == run_id:
                return meta
        # Backward-compatible bare directory name lookup (e.g. --default-run myrun).
        dir_matches = [meta for meta in runs_list if Path(meta["dir"]).name == run_id]
        if dir_matches:
            dir_matches.sort(key=lambda m: Path(m["util_path"]).name)
            return dir_matches[0]
        # Backward-compatible raw '<dir>:<summary_prefix>' lookup for --default-run
        # (e.g. --default-run 2026-12-28T05:12:rank-1) when unambiguous.
        if allow_raw:
            raw_matches = [
                meta
                for meta in runs_list
                if f"{Path(meta['dir']).name}:{meta['summary_prefix']}" == run_id
            ]
            if len(raw_matches) == 1:
                return raw_matches[0]
        raise KeyError(f"Unknown run: {run_id}")

    def get_report(
        self,
        run_id: str,
        *,
        runs: list[dict[str, Any]] | None = None,
        allow_raw: bool = False,
    ) -> dict[str, Any]:
        meta: dict[str, Any] | None = None
        if runs is not None:
            meta = self._resolve_meta(run_id, runs, allow_raw=allow_raw)
        elif run_id in self._ambiguous_ids:
            meta = self._resolve_meta(run_id, self.list_runs(), allow_raw=allow_raw)
        elif run_id in self._canonical_meta:
            cand = self._canonical_meta[run_id]
            util_path = Path(cand["util_path"])
            try:
                cur_mtime = util_path.stat().st_mtime
            except OSError:
                self._canonical_meta.pop(run_id, None)
            else:
                meta = {**cand, "mtime": cur_mtime}
        elif run_id in self._dir_by_name:
            # Recheck only this single directory's sorted utilization files on cache hit.
            cand_dir = self._dir_by_name[run_id]
            util_files = _list_util_files(cand_dir)
            if util_files:
                first_util = util_files[0]
                try:
                    cur_mtime = first_util.stat().st_mtime
                except OSError:
                    self._dir_by_name.pop(run_id, None)
                else:
                    prefix = first_util.name.removesuffix(".cupti-utilization.json")
                    meta = {
                        "id": _make_run_id(cand_dir.name, prefix),
                        "dir": str(cand_dir),
                        "util_path": str(first_util),
                        "mtime": cur_mtime,
                    }
            else:
                self._dir_by_name.pop(run_id, None)
        if meta is None:
            meta = self._resolve_meta(run_id, self.list_runs(), allow_raw=allow_raw)

        canonical_id = meta["id"]
        util_path = Path(meta["util_path"])
        fingerprint = self._fingerprint(util_path, meta["mtime"])
        cached = self._by_util.get(util_path)
        if cached is not None and cached[0] == fingerprint:
            base_rep = cached[1]
        else:
            try:
                base_rep = build_collection_stats(util_path, semantics=self.semantics)
            except (OSError, EOFError, zlib.error, ValueError, KeyError) as exc:
                logger.warning(
                    f"Failed to load report from {util_path}: {exc}",
                    exc_info=True,
                )
                raise ReportLoadError(str(exc) or exc.__class__.__name__) from exc
            self._by_util[util_path] = (fingerprint, base_rep)
        return {
            **base_rep,
            "server_run_id": canonical_id,
            "run_dir_name": Path(meta["dir"]).name,
        }


def make_http_server(
    root_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    default_run: str | None = None,
    semantics: str | ReportSemantics | None = None,
) -> ThreadingHTTPServer:
    """Create a multi-run local web server for browsing CUPTI profiling reports."""
    cache = _ReportCache(Path(root_dir), semantics=semantics)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(
                f"[collection_stats] {self.address_string()} - {fmt % args}", flush=True
            )

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                runs = cache.list_runs()
                initial = None
                initial_error: str | None = None
                query_run = (qs.get("run") or [None])[0]
                chosen_id = (
                    query_run or default_run or (runs[0]["id"] if runs else None)
                )
                allow_raw = query_run is None and default_run is not None
                if chosen_id:
                    try:
                        initial = cache.get_report(
                            chosen_id, runs=runs, allow_raw=allow_raw
                        )
                    except KeyError as exc:
                        self._send_bytes(
                            f"Not Found: {exc}".encode("utf-8"),
                            "text/plain; charset=utf-8",
                            HTTPStatus.NOT_FOUND,
                        )
                        return
                    except ReportLoadError as exc:
                        if query_run is not None:
                            self._send_bytes(
                                f"Failed to load run '{chosen_id}': {exc}".encode(
                                    "utf-8"
                                ),
                                "text/plain; charset=utf-8",
                                HTTPStatus.UNPROCESSABLE_ENTITY,
                            )
                            return
                        initial_error = f"Failed to load run '{chosen_id}': {exc}"
                html_doc = render_html_report(
                    initial,
                    available_runs=runs,
                    inline_assets=False,
                    initial_run_id=(
                        initial.get("server_run_id")
                        if initial is not None
                        else chosen_id
                    ),
                    initial_error=initial_error,
                )
                self._send_bytes(html_doc.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/runs":
                payload = json.dumps(cache.list_runs(), ensure_ascii=False).encode(
                    "utf-8"
                )
                self._send_bytes(payload, "application/json; charset=utf-8")
                return

            if path == "/api/report":
                run_id = (qs.get("run") or [None])[0]
                if not run_id:
                    self._send_bytes(
                        b'{"error":"missing run parameter"}',
                        "application/json",
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                try:
                    rep = cache.get_report(run_id)
                except KeyError as exc:
                    self._send_bytes(
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                        "application/json",
                        HTTPStatus.NOT_FOUND,
                    )
                    return
                except ReportLoadError as exc:
                    self._send_bytes(
                        json.dumps({"error": str(exc)}).encode("utf-8"),
                        "application/json",
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                    )
                    return
                payload = json.dumps(
                    rep, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                self._send_bytes(payload, "application/json; charset=utf-8")
                return

            if path == "/api/export":
                run_id = (qs.get("run") or [None])[0]
                if not run_id:
                    self._send_bytes(
                        b"missing run parameter", "text/plain", HTTPStatus.BAD_REQUEST
                    )
                    return
                try:
                    rep = cache.get_report(run_id)
                except KeyError as exc:
                    self._send_bytes(
                        str(exc).encode("utf-8"), "text/plain", HTTPStatus.NOT_FOUND
                    )
                    return
                except ReportLoadError as exc:
                    self._send_bytes(
                        f"Failed to export run '{run_id}': {exc}".encode("utf-8"),
                        "text/plain; charset=utf-8",
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                    )
                    return
                html_doc = render_html_report(
                    rep, available_runs=[], inline_assets=True
                )
                safe_run_id = re.sub(r"[^A-Za-z0-9._-]+", "_", run_id)
                fname = f"{safe_run_id}.cupti-report.html"
                self._send_bytes(
                    html_doc.encode("utf-8"),
                    "text/html; charset=utf-8",
                    extra_headers={
                        "Content-Disposition": f'attachment; filename="{fname}"'
                    },
                )
                return

            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                if ".." in rel or rel.startswith("/") or "/" in rel:
                    self._send_bytes(b"forbidden", "text/plain", HTTPStatus.FORBIDDEN)
                    return
                asset = REPORT_ASSETS.get(rel)
                if asset is None:
                    self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                ctype, content = asset
                self._send_bytes(content.encode("utf-8"), ctype)
                return

            self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating HTML reports or serving the local UI."""
    ap = argparse.ArgumentParser(
        description="Post-process TokenSpeed CUPTI utilization & timeline traces into an interactive HTML report."
    )
    ap.add_argument(
        "target",
        type=Path,
        help="Profiling run directory (or root directory of runs when --serve is set).",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output standalone HTML path (default: <target>/cupti_report.html).",
    )
    ap.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to also write aggregated collection_stats JSON.",
    )
    ap.add_argument(
        "--semantics",
        type=str,
        default=None,
        help="Optional registered semantics name or 'module.path:attr' for model-specific naming.",
    )
    ap.add_argument(
        "--serve",
        action="store_true",
        help="Start a local HTTP web UI server over all runs discovered under target.",
    )
    ap.add_argument(
        "--host", type=str, default="127.0.0.1", help="Bind host for --serve."
    )
    ap.add_argument("--port", type=int, default=8765, help="Bind port for --serve.")
    ap.add_argument(
        "--default-run",
        type=str,
        default=None,
        help="Default run ID ('<dir>' or '<dir>:<summary_prefix>') to open when --serve is used.",
    )
    args = ap.parse_args(argv)

    if args.serve:
        server = make_http_server(
            args.target,
            host=args.host,
            port=args.port,
            default_run=args.default_run,
            semantics=args.semantics,
        )
        print(
            f"[collection_stats] Serving {args.target} at http://{args.host}:{args.port}/",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[collection_stats] Shutting down.", flush=True)
        return

    rep = build_collection_stats(args.target, semantics=args.semantics)
    omitted = rep.get("omitted_summaries") or []
    if omitted:
        print(
            f"[collection_stats] Selected {rep.get('selected_summary')}; "
            f"omitted {len(omitted)} additional summary file(s): {', '.join(omitted)} "
            "(pass a specific *.cupti-utilization.json path or use --serve to view all).",
            flush=True,
        )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    out = export_html_report(
        args.target, args.output, semantics=args.semantics, report=rep
    )
    size_kb = out.stat().st_size / 1024.0
    print(f"Generated standalone report: {out} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    if __spec__ is not None and __spec__.name:
        existing = sys.modules.get(__spec__.name)
        if existing is not None and existing is not sys.modules[__name__]:
            existing.main()
        else:
            mod = sys.modules[__name__]
            sys.modules[__spec__.name] = mod
            if __package__ and __package__ in sys.modules:
                setattr(
                    sys.modules[__package__],
                    __spec__.name.rsplit(".", 1)[-1],
                    mod,
                )
            main()
    else:
        main()
