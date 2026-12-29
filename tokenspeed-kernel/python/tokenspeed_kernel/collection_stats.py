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

"""Post-processing report generator for CUPTI utilization summaries.

Aggregates ``*.cupti-utilization.json`` produced by
``tokenspeed_kernel.profile_cupti`` (with exact hardware-attributed per-op
CUDA kernels) into an interactive, zero-CDN standalone HTML report or local
multi-run web viewer with progressive drill-down:

    Model E2E & Roofline -> Layerwise Breakdown -> Sorted Layer Ops -> CUDA Kernels

Model plugins may optionally register custom semantic naming and layer-type
classifiers via :func:`register_report_semantics` without modifying this module.
"""

from __future__ import annotations

import argparse
import html
import importlib
import json
import logging
import math
import re
import sys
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
LAYER_TYPE_PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#7C3AED",
    "#0891B2",
    "#059669",
    "#D97706",
    "#475569",
)


def _is_moe_class_name(cls_name: str) -> bool:
    return bool(_MOE_CLASS_RE.search(cls_name))


def _is_single_linear_module(module_path: str, class_chain: list[str]) -> bool:
    leaf = module_path.rsplit(".", 1)[-1].lower()
    if "." not in module_path and leaf.endswith(("_proj", "_linear", "_gemm")):
        return True
    return len(class_chain) == 1 and class_chain[0].lower().endswith(
        ("linear", "projection", "proj")
    )


def _format_dynamic_module_name(raw_segment: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", " ", raw_segment).strip("_ ")
    if not clean:
        return "Other"
    if "_" not in clean and " " not in clean and len(clean) <= 4:
        return clean.upper()
    return " ".join(p.capitalize() for p in re.split(r"[_\s]+", clean) if p)


def _ensure_module_meta(
    module_name: str, module_meta: dict[str, dict[str, str]]
) -> None:
    if module_name in module_meta:
        return
    idx = sum(1 for k in module_meta if k not in MODULE_META)
    color, bg = _DYNAMIC_MODULE_PALETTE[idx % len(_DYNAMIC_MODULE_PALETTE)]
    module_meta[module_name] = {"label": module_name, "color": color, "bg": bg}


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
    info: dict[str, Any] = {
        "layer_token": None,
        "op_name": None,
        "module_name": None,
        "call_idx": None,
    }
    for part in (p.strip() for p in head.split("|")):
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
    return f"{base[:73]}..." if len(base) > 76 else (base or name[:76])


def classify_op_module_generic(
    op_name: str,
    is_draft: bool = False,
    *,
    module_path: str | None = None,
    module_type: str | None = None,
    layer_id: int | None = None,
) -> str:
    """Classify an operator into a model-agnostic functional module."""
    if is_draft:
        return "Draft"
    low = op_name.lower()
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
    if any(
        tok in low for tok in ("embedding.", "sampling.", "lm_head", "logits", "vocab_")
    ):
        return "LM Head / Emb"
    if low.startswith(("layernorm.", "quant.", "activation.", "residual.")):
        return "Norm / Quant"
    if any(
        tok in low for tok in ("moe.", "moe_", "_moe", "expert", "router", "route_gemm")
    ):
        return "MoE"
    if any(
        tok in low
        for tok in ("indexer", "topk", "sparse_mla", "sparse_attn", "sparse_attention")
    ):
        return "Indexer / Sparse"
    if module_path or module_type:
        path_low = (module_path or "").lower()
        path_segs = [s for s in path_low.split(".") if s]
        class_chain = [c for c in (module_type or "").split("/") if c]
        cls_low = " ".join(class_chain).lower()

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
                return (
                    "MoE"
                    if any(_is_moe_class_name(c) for c in class_chain)
                    else "MLP / FFN"
                )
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
    has_moe, has_mlp = "MoE" in mods, "MLP / FFN" in mods
    has_sparse, has_attn = "Indexer / Sparse" in mods, "Attention" in mods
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
    for cond, res in (
        (
            has_sparse and has_moe,
            ("Sparse + MoE", "Sparse Attn + MoE Layer", "#7C3AED"),
        ),
        (has_attn and has_moe, ("Attn + MoE", "Attention + MoE Layer", "#2563EB")),
        (
            has_sparse and has_mlp,
            ("Sparse + MLP", "Sparse Attn + MLP Layer", "#7C3AED"),
        ),
        (has_attn and has_mlp, ("Attn + MLP", "Attention + MLP Layer", "#2563EB")),
        (has_sparse, ("Sparse Attn", "Sparse Attention Layer", "#7C3AED")),
        (has_moe, ("MoE", "MoE Layer", "#D97706")),
        (has_mlp, ("MLP", "MLP Layer", "#16A34A")),
        (has_attn, ("Attention", "Attention Layer", "#2563EB")),
    ):
        if cond:
            return res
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
        mod = classify_op_module_generic(
            raw,
            is_draft=is_draft,
            module_path=mpath,
            module_type=o.get("module_type"),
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


# ---------------------------------------------------------------------------
# Run Discovery & Validation Helpers
# ---------------------------------------------------------------------------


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
    win_exact = util_dir / f"{prefix}.window.json"
    cfg_exact = util_dir / f"{prefix}.config.json"
    win_cands = (
        [win_exact] if win_exact.is_file() else sorted(util_dir.glob("*.window.json"))
    )
    cfg_cands = (
        [cfg_exact] if cfg_exact.is_file() else sorted(util_dir.glob("*.config.json"))
    )
    return {
        "util": util_path,
        "trace": _find_exact_trace(util_path),
        "window": win_cands[0] if win_cands else None,
        "config": cfg_cands[0] if cfg_cands else None,
    }


def _list_util_files(run_dir: Path) -> list[Path]:
    if run_dir.is_file() and run_dir.name.endswith(".cupti-utilization.json"):
        return [run_dir]
    util_dir = (
        run_dir / "utilization" if (run_dir / "utilization").is_dir() else run_dir
    )
    return (
        sorted(util_dir.glob("*.cupti-utilization.json")) if util_dir.is_dir() else []
    )


def detect_run_files(run_dir: Path) -> dict[str, Path | None]:
    """Locate ``*.cupti-utilization.json`` and its matching Perfetto trace file."""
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
    candidates = (
        [root_dir]
        if _list_util_files(root_dir)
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
            runs.append(
                {
                    "id": _make_run_id(cand.name, prefix),
                    "name": f"{cand.name} ({prefix})" if multi else cand.name,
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
            f"Invalid ID for {field_name}: expected string or number, "
            f"got {type(val).__name__}"
        )
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"Non-finite ID for {field_name}: {val!r}")
    return val


def _weighted_avg(items: list[tuple[float, float]]) -> float:
    tot_w = sum(w for _, w in items)
    return (sum(v * w for v, w in items) / tot_w) if tot_w > 0 else 0.0


def _safe_div(a: float, b: float) -> float | None:
    return (a / b) if b > 0 else None


def _opt_float(val: Any) -> float | None:
    return _parse_finite_float(val, "float") if val is not None else None


def _opt_pos_float(val: Any) -> float | None:
    if val is None:
        return None
    f = _parse_finite_float(val, "positive_float")
    return f if f > 0 else None


def _avg_count_value(total: int, divisor: int) -> int | float:
    if divisor <= 0:
        return 0
    return total // divisor if total % divisor == 0 else round(total / divisor, 2)


def _merge_reasons(dst: list[str], src: list[str], limit: int = 8) -> None:
    for r in src:
        if r and r not in dst:
            dst.append(r)
            if len(dst) >= limit:
                return


def _collect_unavailable_reasons(scope: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    for key in (
        "unavailable_reason",
        "mfu_missing_reason",
        "mfu_total_missing_reason",
        "mbu_missing_reason",
        "coverage_warning",
    ):
        val = scope.get(key)
        if isinstance(val, str) and val and val not in reasons:
            reasons.append(val)
    return reasons


def _valid_duration_ns(scope: dict[str, Any]) -> float | None:
    raw = scope.get("gpu_duration_ns")
    if raw is None:
        return None
    val = _parse_finite_float(raw, "gpu_duration_ns")
    if val <= 0.0 and _collect_unavailable_reasons(scope):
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


def _scope_span_us(scope: dict[str, Any]) -> tuple[float | None, float | None]:
    raw_start = scope.get("gpu_start_ns")
    raw_end = scope.get("gpu_end_ns")
    if raw_start is None:
        return None, None
    start_ns = _parse_finite_float(raw_start, "scopes[].gpu_start_ns")
    if raw_end is None:
        return start_ns / 1e3, None
    end_ns = _parse_finite_float(raw_end, "scopes[].gpu_end_ns")
    return start_ns / 1e3, max(0.0, (end_ns - start_ns) / 1e3)


def _is_draft_module_name(mod_name: str) -> bool:
    return "draft" in mod_name.lower()


def _parse_scope_kernels(scope: dict[str, Any]) -> list[dict[str, Any]]:
    raw_kernels = scope.get("kernels")
    if raw_kernels is None:
        return []
    if not isinstance(raw_kernels, list):
        raise ValueError(
            f"Invalid scopes[].kernels: expected list, got {type(raw_kernels).__name__}"
        )
    out: list[dict[str, Any]] = []
    for k in raw_kernels:
        if not isinstance(k, dict):
            raise ValueError("Invalid scopes[].kernels[] entry: expected JSON object")
        raw_name = k.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError("Invalid scopes[].kernels[].name: expected non-empty str")
        if "dur_ns" in k and k["dur_ns"] is not None:
            dur_us = _parse_finite_float(k["dur_ns"], "kernels[].dur_ns") / 1e3
        elif "dur_us" in k and k["dur_us"] is not None:
            dur_us = _parse_finite_float(k["dur_us"], "kernels[].dur_us")
        else:
            dur_us = 0.0
        out.append(
            {
                "name": raw_name,
                "full_name": raw_name,
                "short_name": shorten_kernel_name(raw_name),
                "cat": str(k.get("cat") or "kernel"),
                "stream": k.get("stream"),
                "dur_us": max(0.0, dur_us),
                "grid": k.get("grid"),
                "block": k.get("block"),
                "regs": k.get("regs"),
                "smem": k.get("smem"),
                "bytes": k.get("bytes"),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Shared Kernel & Unit-Based Operator Aggregation Engine
# ---------------------------------------------------------------------------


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


def _new_unit_op_acc(
    *,
    semantic_key: str,
    op_name: str,
    friendly_name: str,
    module: str,
    no_compute: bool,
    is_comm: bool,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "semantic_key": semantic_key,
        "op_name": op_name,
        "friendly_name": friendly_name,
        "module": module,
        "no_compute": no_compute,
        "is_comm": is_comm,
        "calls_total": 0,
        "dur_ns": 0.0,
        "dur_valid_count": 0,
        "dur_by_unit": defaultdict(float),
        "timed_kernels_by_unit": defaultdict(list),
        "dur_valid_units": set(),
        "dur_unavail_units": set(),
        "op_count": 0,
        "cov_count": 0,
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
        "unavailable_reasons": [],
        "mfu_w": [],
        "mbu_w": [],
        "comm_w": [],
        "ctypes": Counter(),
        "kernel_acc": _new_kernel_acc(),
        **extra,
    }


def _record_op_sample(acc: dict[str, Any], o: dict[str, Any], unit_id: int) -> None:
    acc["calls_total"] += 1
    acc["op_count"] += o["op_count"]
    acc["cov_count"] += o["covered_op_count"]
    dur = o["gpu_duration_ns"]
    if dur is not None:
        acc["dur_ns"] += dur
        acc["dur_valid_count"] += 1
        acc["dur_by_unit"][unit_id] += dur
        acc["dur_valid_units"].add(unit_id)
        if o["kernels"]:
            acc["timed_kernels_by_unit"][unit_id].extend(o["kernels"])
    else:
        acc["dur_unavail_units"].add(unit_id)

    valid_dur = dur if (dur is not None and dur > 0.0) else None
    flops = o["useful_flops"]
    hbm = o["estimated_hbm_bytes"]
    if flops is not None:
        acc["flops_valid_sum"] += flops
        acc["flops_valid_count"] += 1
        if valid_dur is not None:
            acc["flops_rate_sum"] += flops
            acc["flops_valid_dur"] += valid_dur
    else:
        acc["flops_missing_count"] += 1
    if hbm is not None:
        acc["hbm_valid_sum"] += hbm
        acc["hbm_valid_count"] += 1
        if valid_dur is not None:
            acc["hbm_rate_sum"] += hbm
            acc["hbm_valid_dur"] += valid_dur
    else:
        acc["hbm_missing_count"] += 1
    if flops is not None and hbm is not None:
        acc["ai_flops_sum"] += flops
        acc["ai_hbm_sum"] += hbm

    _merge_reasons(acc["unavailable_reasons"], o.get("unavailable_reasons") or [])
    if valid_dur is not None:
        if o["mfu_total"] is not None:
            acc["mfu_w"].append((float(o["mfu_total"]), valid_dur))
        if o["estimated_mbu"] is not None:
            acc["mbu_w"].append((float(o["estimated_mbu"]), valid_dur))
        if o["estimated_comm_utilization"] is not None:
            acc["comm_w"].append((float(o["estimated_comm_utilization"]), valid_dur))
        for ct, v in (o["mfu_by_compute_type"] or {}).items():
            if v:
                acc["ctypes"][ct] += float(v) * valid_dur
    for k in o["kernels"]:
        _add_kernel_record(acc["kernel_acc"], k)


def _resolve_unit_timing(
    acc: dict[str, Any], total_units: int
) -> tuple[float | None, dict[str, dict[str, Any]], int, bool, bool]:
    """Compute per-unit average duration and matched kernel denominator.

    Excludes units with any missing op timing when complete units exist; falls
    back to a partial lower bound only when every unit with valid samples also
    had an untimed call.
    """
    valid_units = acc["dur_valid_units"]
    unavail_units = acc["dur_unavail_units"]
    complete_valid = valid_units - unavail_units
    complete_denom = total_units - len(unavail_units)
    if complete_valid and complete_denom > 0:
        d_ns: float | None = (
            sum(acc["dur_by_unit"][u] for u in complete_valid) / complete_denom
        )
        k_acc = _new_kernel_acc()
        for u in complete_valid:
            for k in acc["timed_kernels_by_unit"].get(u, ()):
                _add_kernel_record(k_acc, k)
        return d_ns, k_acc, complete_denom, bool(unavail_units), False
    if valid_units:
        fully_untimed = unavail_units - valid_units
        partial_denom = total_units - len(fully_untimed)
        d_ns = (
            sum(acc["dur_by_unit"][u] for u in valid_units) / partial_denom
            if partial_denom > 0
            else None
        )
        k_acc = _new_kernel_acc()
        for u in valid_units:
            for k in acc["timed_kernels_by_unit"].get(u, ()):
                _add_kernel_record(k_acc, k)
        k_denom = partial_denom if partial_denom > 0 else max(1, total_units)
        return d_ns, k_acc, k_denom, bool(unavail_units), d_ns is not None
    return (
        None,
        acc["kernel_acc"],
        max(1, total_units),
        bool(unavail_units),
        False,
    )


def _finalize_common_op_metrics(
    acc: dict[str, Any],
    *,
    total_units: int,
    compute_peaks: dict[str, float],
    hbm_peak: float | None,
    kernel_limit: int,
    kernel_calls_digits: int = 2,
    kernel_dur_digits: int = 3,
) -> tuple[float | None, float, dict[str, Any]]:
    d_ns, k_acc, k_denom, timing_unavail, timing_partial = _resolve_unit_timing(
        acc, total_units
    )
    unit_div = float(max(1, total_units))
    flops = (
        (acc["flops_valid_sum"] / unit_div) if acc["flops_valid_count"] > 0 else None
    )
    hbm = (acc["hbm_valid_sum"] / unit_div) if acc["hbm_valid_count"] > 0 else None
    ai = (acc["ai_flops_sum"] / acc["ai_hbm_sum"]) if acc["ai_hbm_sum"] > 0 else None
    tflops = (
        (acc["flops_rate_sum"] / (acc["flops_valid_dur"] * 1e-9) / 1e12)
        if acc["flops_valid_count"] > 0 and acc["flops_valid_dur"] > 0
        else None
    )
    bw_tbs = (
        (acc["hbm_rate_sum"] / (acc["hbm_valid_dur"] * 1e-9) / 1e12)
        if acc["hbm_valid_count"] > 0 and acc["hbm_valid_dur"] > 0
        else None
    )
    has_unavail = acc["flops_missing_count"] > 0 or acc["hbm_missing_count"] > 0
    partial = has_unavail and (
        acc["flops_valid_count"] > 0 or acc["hbm_valid_count"] > 0
    )
    mfu_v = _weighted_avg(acc["mfu_w"]) if acc["mfu_w"] else None
    mbu_v = _weighted_avg(acc["mbu_w"]) if acc["mbu_w"] else None
    comm_v = _weighted_avg(acc["comm_w"]) if acc["comm_w"] else None
    dom_ct = acc["ctypes"].most_common(1)[0][0] if acc["ctypes"] else None
    peak_for_op = compute_peaks.get(dom_ct) if dom_ct else None
    ridge_for_op = (
        peak_for_op / hbm_peak
        if peak_for_op is not None and hbm_peak is not None
        else None
    )
    cov_r = (acc["cov_count"] / acc["op_count"]) if acc["op_count"] > 0 else 1.0
    diag = diagnose_bottleneck(
        mfu_v,
        mbu_v,
        comm_v,
        ai,
        ridge_for_op,
        acc["is_comm"],
        acc["no_compute"],
        cov_r,
    )
    klist, total_k_us = _finalize_kernels(
        k_acc,
        k_denom,
        (d_ns / 1e3) if d_ns is not None else None,
        limit=kernel_limit,
        calls_digits=kernel_calls_digits,
        dur_digits=kernel_dur_digits,
    )
    common = {
        "semantic_key": acc["semantic_key"],
        "op_name": acc["op_name"],
        "friendly_name": acc["friendly_name"],
        "module": acc["module"],
        "flops": flops,
        "hbm_bytes": hbm,
        "ai": round(ai, 2) if ai is not None else None,
        "achieved_tflops": round(tflops, 2) if tflops is not None else None,
        "achieved_bw_tbs": round(bw_tbs, 3) if bw_tbs is not None else None,
        "has_unavailable_cost": has_unavail,
        "cost_coverage_partial": partial,
        "has_unavailable_timing": timing_unavail,
        "timing_coverage_partial": timing_partial,
        "unavailable_reasons": list(acc["unavailable_reasons"]),
        "mfu": round(mfu_v * 100.0, 2) if mfu_v is not None else None,
        "mbu": round(mbu_v * 100.0, 2) if mbu_v is not None else None,
        "comm_util": round(comm_v * 100.0, 2) if comm_v is not None else None,
        "compute_type": dom_ct,
        "peak_tflops": (
            round(peak_for_op / 1e12, 1) if peak_for_op is not None else None
        ),
        "bottleneck": diag,
        "kernels": klist,
    }
    return d_ns, total_k_us, common


# ---------------------------------------------------------------------------
# Core Report Construction
# ---------------------------------------------------------------------------


def _load_util_json(util_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with util_path.open("r", encoding="utf-8") as fp:
        util = json.load(fp)
    if not isinstance(util, dict) or not isinstance(util.get("scopes"), list):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {util_path}: missing 'scopes' list"
        )
    for s in util["scopes"]:
        if not isinstance(s, dict):
            raise ValueError(
                f"Invalid cupti-utilization JSON in {util_path}: scope entries must be JSON objects"
            )
        if not isinstance(s.get("trace_label"), str) or not s["trace_label"]:
            raise ValueError(
                f"Invalid cupti-utilization JSON in {util_path}: scope missing string 'trace_label'"
            )
        _validate_id_key(s.get("step_id"), "scopes[].step_id")
        _validate_id_key(s.get("iter_id"), "scopes[].iter_id")
        _validate_id_key(s.get("layer_id"), "scopes[].layer_id")

    raw_hw = util.get("hardware")
    if raw_hw is not None and not isinstance(raw_hw, dict):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {util_path}: 'hardware' must be a JSON object"
        )
    hw = raw_hw or {}
    raw_peaks = hw.get("compute_flops_per_second")
    if raw_peaks is not None and not isinstance(raw_peaks, dict):
        raise ValueError(
            f"Invalid cupti-utilization JSON in {util_path}: 'compute_flops_per_second' must be a JSON object"
        )
    compute_peaks: dict[str, float] = {}
    for k, v in (raw_peaks or {}).items():
        pv = _opt_pos_float(v)
        if pv is not None:
            compute_peaks[k] = pv
    hbm_peak = _opt_pos_float(hw.get("hbm_bytes_per_second"))
    bf16_peak = compute_peaks.get("bf16_tensor")
    fp8_peak = compute_peaks.get("fp8_e4m3_tensor")
    hw_parsed = {
        "name": hw.get("name", "GPU"),
        "compute_peaks": compute_peaks,
        "hbm_peak": hbm_peak,
        "bf16_peak": bf16_peak,
        "fp8_peak": fp8_peak,
        "tf32_peak": compute_peaks.get("tf32_tensor"),
        "fp32_peak": compute_peaks.get("fp32_simt"),
        "ridge_bf16": (
            bf16_peak / hbm_peak
            if bf16_peak is not None and hbm_peak is not None
            else None
        ),
        "ridge_fp8": (
            fp8_peak / hbm_peak
            if fp8_peak is not None and hbm_peak is not None
            else None
        ),
    }
    return util, hw_parsed


def _compute_step_model_totals(
    main_models: list[dict[str, Any]],
    draft_models: list[dict[str, Any]],
    actual_layers: list[dict[str, Any]],
    hbm_peak: float | None,
) -> dict[str, Any]:
    main_model = main_models[0] if main_models else None
    draft_model = draft_models[0] if draft_models else None
    step_unavail_reasons: list[str] = []

    if main_model is not None:
        ms = main_model["scope"]
        main_e2e_ns = _valid_duration_ns(ms)
        main_active_ns = _valid_active_ns(ms, main_e2e_ns)
        main_mfu = ms.get("mfu_total") if main_e2e_ns is not None else None
        main_mbu = ms.get("estimated_mbu") if main_e2e_ns is not None else None
        main_comm = (
            ms.get("estimated_comm_utilization") if main_e2e_ns is not None else None
        )
        main_flops = _opt_float(ms.get("useful_flops"))
        main_hbm = _opt_float(ms.get("estimated_hbm_bytes"))
        main_op_count = int(ms.get("op_count") or 0)
        main_cov_count = int(ms.get("covered_op_count") or 0)
        _merge_reasons(step_unavail_reasons, _collect_unavailable_reasons(ms))
    else:
        main_only = [layer for layer in actual_layers if not layer["is_draft"]]
        valid_durs = [
            d
            for layer in main_only
            if (d := _valid_duration_ns(layer["scope"])) is not None
        ]
        main_e2e_ns = (
            sum(valid_durs) if main_only and len(valid_durs) == len(main_only) else None
        )
        valid_acts = [
            a
            for layer in main_only
            if (
                a := _valid_active_ns(
                    layer["scope"], _valid_duration_ns(layer["scope"])
                )
            )
            is not None
        ]
        main_active_ns = (
            sum(valid_acts)
            if main_e2e_ns is not None and len(valid_acts) == len(main_only)
            else main_e2e_ns
        )
        main_flops = (
            sum(float(layer["scope"]["useful_flops"]) for layer in main_only)
            if main_only
            and all(
                layer["scope"].get("useful_flops") is not None for layer in main_only
            )
            else None
        )
        main_hbm = (
            sum(float(layer["scope"]["estimated_hbm_bytes"]) for layer in main_only)
            if main_only
            and all(
                layer["scope"].get("estimated_hbm_bytes") is not None
                for layer in main_only
            )
            else None
        )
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
                step_unavail_reasons, _collect_unavailable_reasons(layer["scope"])
            )

    draft_src = draft_models or [layer for layer in actual_layers if layer["is_draft"]]
    if draft_src:
        draft_durs = [
            d
            for item in draft_src
            if (d := _valid_duration_ns(item["scope"])) is not None
        ]
        draft_e2e_ns: float | None = (
            sum(draft_durs) if len(draft_durs) == len(draft_src) else None
        )
        for item in draft_src:
            _merge_reasons(
                step_unavail_reasons, _collect_unavailable_reasons(item["scope"])
            )
    else:
        draft_e2e_ns = 0.0

    total_step_e2e_ns = (
        main_e2e_ns + draft_e2e_ns
        if main_e2e_ns is not None and draft_e2e_ns is not None
        else None
    )
    return {
        "main_model": main_model,
        "draft_model": draft_model,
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
    }


def _assign_ops_to_layers(
    all_op_records: list[dict[str, Any]], actual_layers: list[dict[str, Any]]
) -> tuple[dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    layer_indices_by_pair: dict[tuple[int | None, int], list[int]] = defaultdict(list)
    for l_idx, lr in enumerate(actual_layers):
        layer_indices_by_pair[(lr["layer_id"], lr["occurrence"])].append(l_idx)

    ops_for_layer_idx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    unassigned: list[dict[str, Any]] = []
    for o in all_op_records:
        lid, occ = o["layer_id"], o["occurrence"]
        if lid is None:
            unassigned.append(o)
            continue
        cands = layer_indices_by_pair.get((lid, occ), [])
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
                    if lr["ts_us"] is not None and lr["span_dur_us"] is not None:
                        lt0 = lr["ts_us"] - 1.0
                        lt1 = lr["ts_us"] + lr["span_dur_us"] + 1.0
                        if lt0 <= ots <= lt1:
                            spanning.append(
                                (
                                    lr["span_dur_us"],
                                    abs((lr["ts_us"] + 0.5 * lr["span_dur_us"]) - ots),
                                    i,
                                )
                            )
                if spanning:
                    spanning.sort()
                    cands = [spanning[0][2]]
        if len(cands) == 1:
            ops_for_layer_idx[cands[0]].append(o)
        else:
            o["is_ambiguous_layer_op"] = len(cands) > 1
            unassigned.append(o)
    return ops_for_layer_idx, unassigned


def _build_per_step_data(
    raw_scopes: list[dict[str, Any]],
    active_semantics: list[ReportSemantics],
    merged_module_meta: dict[str, dict[str, str]],
    hbm_peak: float | None,
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    step_keys_order: list[str] = []
    step_meta: dict[str, dict[str, Any]] = {}
    scopes_by_step: dict[str, list[dict[str, Any]]] = defaultdict(list)
    draft_model_names: set[str] = set()

    for scope in raw_scopes:
        sid, iid = scope.get("step_id"), scope.get("iter_id")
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
            mod_pre = parse_trace_label(scope["trace_label"])["module_name"] or ""
            mname_pre = scope.get("model_name")
            if (
                (scope.get("model_role") == "draft" or _is_draft_module_name(mod_pre))
                and isinstance(mname_pre, str)
                and mname_pre
            ):
                draft_model_names.add(mname_pre)

    # Detect cross-model module-name collisions and repeated per-step layer calls.
    models_by_base_key: dict[str, set[str]] = defaultdict(set)
    repeated_layer_keys: set[tuple[str, str]] = set()
    for skey in step_keys_order:
        step_counts: Counter[tuple[str, str]] = Counter()
        for scope in scopes_by_step[skey]:
            if scope.get("kind") != "layer" or scope.get("layer_id") is None:
                continue
            mod_pre = (
                parse_trace_label(scope["trace_label"])["module_name"]
                or f"layer.{scope.get('layer_id')}"
            )
            mname_pre = str(scope.get("model_name") or "")
            if mname_pre:
                models_by_base_key[mod_pre].add(mname_pre)
            step_counts[(mname_pre, mod_pre)] += 1
        for pair, cnt in step_counts.items():
            if cnt > 1:
                repeated_layer_keys.add(pair)
    colliding_base_keys = {
        bk for bk, mset in models_by_base_key.items() if len(mset) > 1
    }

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
            mod_name = parsed["module_name"] or ""
            model_name = lscope.get("model_name")
            occ = int(lscope.get("occurrence") or 0)
            lid = lscope.get("layer_id")
            direct_draft = (
                lscope.get("model_role") == "draft"
                or _is_draft_module_name(mod_name)
                or (isinstance(model_name, str) and model_name in draft_model_names)
                or (lid is None and mod_name.split(".", 1)[0] in draft_model_names)
            )
            if lid is not None:
                (draft_layer_occs if direct_draft else main_layer_occs).add(occ)
            ts_us, span_dur_us = _scope_span_us(lscope)
            raw_layer_recs.append(
                {
                    "scope": lscope,
                    "trace_label": lscope["trace_label"],
                    "module_name": mod_name,
                    "model_name": str(model_name) if model_name else None,
                    "layer_id": lid,
                    "occurrence": occ,
                    "is_draft": direct_draft,
                    "ts_us": ts_us,
                    "span_dur_us": span_dur_us,
                }
            )

        draft_only_occs = draft_layer_occs - main_layer_occs
        model_scopes: list[dict[str, Any]] = []
        actual_layers: list[dict[str, Any]] = []
        for rec in raw_layer_recs:
            if rec["layer_id"] is None:
                if not rec["is_draft"] and rec["occurrence"] in draft_only_occs:
                    rec["is_draft"] = True
                model_scopes.append(rec)
            else:
                actual_layers.append(rec)

        all_op_records: list[dict[str, Any]] = []
        for idx, oscope in enumerate(op_scopes):
            parsed = parse_trace_label(oscope["trace_label"])
            op_name = parsed["op_name"] or parsed["module_name"] or "unknown_op"
            op_mpath = oscope.get("module_path")
            op_mtype = oscope.get("module_type")
            op_mname = oscope.get("model_name")
            op_dur_ns = _valid_duration_ns(oscope)
            ts_us, span_dur_us = _scope_span_us(oscope)
            all_op_records.append(
                {
                    "seq_idx": idx,
                    "call_idx": (
                        parsed["call_idx"] if parsed["call_idx"] is not None else idx
                    ),
                    "op_name": op_name,
                    "friendly_name": friendly_op_name_generic(
                        op_name, module_path=str(op_mpath) if op_mpath else None
                    ),
                    "trace_label": oscope["trace_label"],
                    "model_name": str(op_mname) if op_mname else None,
                    "module_path": str(op_mpath) if op_mpath else None,
                    "module_type": str(op_mtype) if op_mtype else None,
                    "layer_id": oscope.get("layer_id"),
                    "occurrence": int(oscope.get("occurrence") or 0),
                    "gpu_duration_ns": op_dur_ns,
                    "gpu_active_ns": _valid_active_ns(oscope, op_dur_ns),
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
                    "unavailable_reasons": _collect_unavailable_reasons(oscope),
                    "ts_us": ts_us,
                    "span_dur_us": span_dur_us,
                    "kernels": _parse_scope_kernels(oscope),
                }
            )

        main_models = [m for m in model_scopes if not m["is_draft"]]
        draft_models = [m for m in model_scopes if m["is_draft"]]
        totals = _compute_step_model_totals(
            main_models, draft_models, actual_layers, hbm_peak
        )
        ops_for_layer_idx, unassigned_ops = _assign_ops_to_layers(
            all_op_records, actual_layers
        )

        step_base_occ_counter: Counter[tuple[str, str]] = Counter()
        layers_parsed: list[dict[str, Any]] = []
        for l_idx, lrec in enumerate(actual_layers):
            sc = lrec["scope"]
            lid, occ = lrec["layer_id"], lrec["occurrence"]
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
                    x["seq_idx"],
                ),
            )
            _generic_label_layer_ops(
                lops, is_draft=lrec["is_draft"], module_meta=merged_module_meta
            )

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
            for plugin in active_semantics:
                if plugin.label_layer_ops is not None:
                    plugin.label_layer_ops(lops, ltype, lrec["is_draft"])

            mod_dur_ns: dict[str, float] = defaultdict(float)
            for o in lops:
                if o["gpu_duration_ns"] is not None:
                    mod_dur_ns[o["module"]] += o["gpu_duration_ns"]

            dur_ns = _valid_duration_ns(sc)
            active_ns = _valid_active_ns(sc, dur_ns)
            bubble_ns = (
                max(0.0, dur_ns - active_ns)
                if dur_ns is not None and active_ns is not None
                else None
            )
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
                    "unavailable_reasons": _collect_unavailable_reasons(sc),
                    "bottleneck_resource": sc.get("bottleneck_resource"),
                    "roofline_efficiency": sc.get("roofline_efficiency"),
                    "io_amplification": sc.get("io_amplification"),
                    "layer_min_mbu": sc.get("layer_min_mbu"),
                    "comm_duration_ns": sc.get("comm_duration_ns"),
                    "comm_exposed_ns": sc.get("comm_exposed_ns"),
                    "comm_time_fraction": sc.get("comm_time_fraction"),
                    "compute_only_mfu": sc.get("compute_only_mfu"),
                    "compute_only_mbu": sc.get("compute_only_mbu"),
                    "module_dur_ns": dict(mod_dur_ns),
                    "ops": lops,
                }
            )

        main_model = totals["main_model"]
        main_span = (
            (
                main_model["ts_us"] - 1.0,
                main_model["ts_us"] + main_model["span_dur_us"] + 1.0,
            )
            if main_model
            and main_model["ts_us"] is not None
            and main_model["span_dur_us"] is not None
            else None
        )
        draft_spans = [
            (r["ts_us"] - 1.0, r["ts_us"] + r["span_dur_us"] + 1.0)
            for r in (draft_models or [lr for lr in actual_layers if lr["is_draft"]])
            if r["ts_us"] is not None and r["span_dur_us"] is not None
        ]
        draft_exclusive_occs = (
            {m["occurrence"] for m in draft_models} | draft_layer_occs
        ) - ({m["occurrence"] for m in main_models} | main_layer_occs)

        non_layer_ops: list[dict[str, Any]] = []
        for o in unassigned_ops:
            occ = o["occurrence"]
            in_draft = False
            if o.get("model_name") and o["model_name"] in draft_model_names:
                in_draft = True
            elif draft_spans and o["ts_us"] is not None:
                in_draft = any(s0 <= o["ts_us"] <= s1 for s0, s1 in draft_spans)
            elif not o.get("is_ambiguous_layer_op") and (
                occ in draft_exclusive_occs or (occ > 0 and bool(draft_models))
            ):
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
                o["module"], o["friendly_name"], o["op_name"], o.get("module_path")
            )
            non_layer_ops.append(o)
        non_layer_ops.sort(
            key=lambda x: (
                x["ts_us"] if x["ts_us"] is not None else 1e18,
                x["call_idx"],
                x["seq_idx"],
            )
        )

        per_step_data[skey] = {
            "meta": step_meta[skey],
            **{
                k: v
                for k, v in totals.items()
                if k not in ("main_model", "draft_model")
            },
            "layers": layers_parsed,
            "non_layer_ops": non_layer_ops,
        }

    return step_keys_order, per_step_data, layer_type_meta


def _summarize_layers(
    layer_order: list[str],
    layer_buckets: dict[str, list[dict[str, Any]]],
    *,
    n_s: int,
    e2e_denom_ns: float | None,
    compute_peaks: dict[str, float],
    hbm_peak: float | None,
) -> list[dict[str, Any]]:
    layers_out: list[dict[str, Any]] = []
    for lkey in layer_order:
        blist = layer_buckets[lkey]
        bn = len(blist)
        freq = bn / n_s
        first = blist[0]

        valid_dur = [x for x in blist if x["gpu_duration_ns"] is not None]
        valid_act = [x for x in blist if x["gpu_active_ns"] is not None]
        valid_bub = [x for x in blist if x["bubble_ns"] is not None]
        dur_ns = (
            sum(x["gpu_duration_ns"] for x in valid_dur) / len(valid_dur)
            if valid_dur
            else None
        )
        active_ns = (
            sum(x["gpu_active_ns"] for x in valid_act) / len(valid_act)
            if valid_act
            else dur_ns
        )
        bubble_ns = (
            sum(x["bubble_ns"] for x in valid_bub) / len(valid_bub)
            if valid_bub
            else None
        )
        step_dur_ns = (dur_ns * freq) if dur_ns is not None else None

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
            if x["useful_flops"] is not None and x["estimated_hbm_bytes"] is not None
        ]
        flops = (
            sum(x["useful_flops"] for x in l_valid_flops) / bn
            if l_valid_flops
            else None
        )
        hbm = (
            sum(x["estimated_hbm_bytes"] for x in l_valid_hbm) / bn
            if l_valid_hbm
            else None
        )
        fl_dur = sum(x["gpu_duration_ns"] for x in l_rate_flops)
        hb_dur = sum(x["gpu_duration_ns"] for x in l_rate_hbm)
        l_tflops = (
            round(
                sum(x["useful_flops"] for x in l_rate_flops) / (fl_dur * 1e-9) / 1e12, 2
            )
            if l_rate_flops and fl_dur > 0
            else None
        )
        l_bw = (
            round(
                sum(x["estimated_hbm_bytes"] for x in l_rate_hbm)
                / (hb_dur * 1e-9)
                / 1e12,
                3,
            )
            if l_rate_hbm and hb_dur > 0
            else None
        )
        ai_hbm = sum(x["estimated_hbm_bytes"] for x in l_paired_ai)
        l_ai = (
            round(sum(x["useful_flops"] for x in l_paired_ai) / ai_hbm, 2)
            if ai_hbm > 0
            else None
        )
        l_has_unavail = (
            len(l_valid_flops) < bn or len(l_valid_hbm) < bn or len(valid_dur) < bn
        )
        l_partial = l_has_unavail and (bool(l_valid_flops) or bool(l_valid_hbm))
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
        mod_source = valid_dur if valid_dur else blist
        mod_denom = len(mod_source)
        for x in mod_source:
            for m, v in x["module_dur_ns"].items():
                mod_acc[m] += v / mod_denom

        op_group_acc: dict[str, dict[str, Any]] = {}
        op_call_acc: dict[tuple[str, int], dict[str, Any]] = {}
        for b_idx, x in enumerate(blist):
            name_occ: Counter[str] = Counter()
            for o in x["ops"]:
                skey_op = o.get("semantic_key") or _generic_semantic_key(
                    o["module"], o["friendly_name"], o["op_name"], o.get("module_path")
                )
                slot = name_occ[skey_op]
                name_occ[skey_op] += 1
                is_comm = o["collective_count"] > 0 or o["module"] == "Comm"

                g = op_group_acc.get(skey_op)
                if g is None:
                    g = _new_unit_op_acc(
                        semantic_key=skey_op,
                        op_name=o["op_name"],
                        friendly_name=o["friendly_name"],
                        module=o["module"],
                        no_compute=o["no_model_float_compute"],
                        is_comm=is_comm,
                        first_call_idx=o["call_idx"],
                    )
                    op_group_acc[skey_op] = g
                g["first_call_idx"] = min(g["first_call_idx"], o["call_idx"])
                _record_op_sample(g, o, b_idx)

                ckey = (skey_op, slot)
                c = op_call_acc.get(ckey)
                if c is None:
                    c = _new_unit_op_acc(
                        semantic_key=skey_op,
                        op_name=o["op_name"],
                        friendly_name=o["friendly_name"],
                        module=o["module"],
                        no_compute=o["no_model_float_compute"],
                        is_comm=is_comm,
                        slot=slot,
                        call_idx=o["call_idx"],
                    )
                    op_call_acc[ckey] = c
                _record_op_sample(c, o, b_idx)

        def _make_layer_op_row(
            acc: dict[str, Any], total_units: int, is_grouped: bool
        ) -> dict[str, Any]:
            d_ns, total_k_us, common = _finalize_common_op_metrics(
                acc,
                total_units=total_units,
                compute_peaks=compute_peaks,
                hbm_peak=hbm_peak,
                kernel_limit=16,
            )
            step_op_dur_ns = (d_ns * freq) if d_ns is not None else None
            return {
                **common,
                "calls": (
                    round(acc["calls_total"] / total_units, 2) if is_grouped else 1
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
                "kernel_sum_us": round(total_k_us, 3),
            }

        ops_grouped = [_make_layer_op_row(g, bn, True) for g in op_group_acc.values()]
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
            _make_layer_op_row(c, c["calls_total"], False) for c in op_call_acc.values()
        ]
        ops_ordered.sort(key=lambda r: r["call_idx"])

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
                "comm_util": round(l_comm * 100.0, 2) if l_comm is not None else None,
                "flops": flops,
                "hbm_bytes": hbm,
                "ai": l_ai,
                "achieved_tflops": l_tflops,
                "achieved_bw_tbs": l_bw,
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
            }
        )
    return layers_out


def _summarize_layer_types(
    layers_out: list[dict[str, Any]],
    layer_buckets: dict[str, list[dict[str, Any]]],
    *,
    n_s: int,
    e2e_denom_ns: float | None,
    compute_peaks: dict[str, float],
    hbm_peak: float | None,
    merged_module_meta: dict[str, dict[str, str]],
    layer_type_meta: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    ltype_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for lrec in layers_out:
        ltype_groups[lrec["layer_type"]].append(lrec)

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

    layer_types_out: list[dict[str, Any]] = []
    for ltype in ordered_ltypes:
        grp = ltype_groups[ltype]
        raw_insts = [inst for lrec in grp for inst in layer_buckets[lrec["key"]]]
        total_invocations = len(raw_insts)
        valid_dur = [x for x in raw_insts if x["gpu_duration_ns"] is not None]
        valid_act = [x for x in raw_insts if x["gpu_active_ns"] is not None]
        valid_bub = [x for x in raw_insts if x["bubble_ns"] is not None]
        total_dur_us = sum(
            x["step_dur_us"] for x in grp if x["step_dur_us"] is not None
        )
        avg_dur_us = (
            sum(x["gpu_duration_ns"] for x in valid_dur) / len(valid_dur) / 1e3
            if valid_dur
            else None
        )
        avg_active_us = (
            sum(x["gpu_active_ns"] for x in valid_act) / len(valid_act) / 1e3
            if valid_act
            else avg_dur_us
        )
        avg_bubble_us = (
            sum(x["bubble_ns"] for x in valid_bub) / len(valid_bub) / 1e3
            if valid_bub
            else None
        )
        mfus_g = [
            (x["mfu_total"], x["gpu_duration_ns"])
            for x in raw_insts
            if x["mfu_total"] is not None and x["gpu_duration_ns"] is not None
        ]
        mbus_g = [
            (x["estimated_mbu"], x["gpu_duration_ns"])
            for x in raw_insts
            if x["estimated_mbu"] is not None and x["gpu_duration_ns"] is not None
        ]
        comms_g = [
            (x["estimated_comm_utilization"], x["gpu_duration_ns"])
            for x in raw_insts
            if x["estimated_comm_utilization"] is not None
            and x["gpu_duration_ns"] is not None
        ]
        valid_minmax = [x for x in grp if x["dur_us"] is not None]
        if valid_minmax:
            sorted_grp = sorted(valid_minmax, key=lambda x: x["dur_us"])
            min_l, max_l = sorted_grp[0], sorted_grp[-1]
        else:
            sorted_grp = grp
            min_l = max_l = grp[0]

        op_type_acc: dict[str, dict[str, Any]] = {}
        for inst_idx, inst in enumerate(raw_insts):
            for o in inst["ops"]:
                on = o.get("semantic_key") or _generic_semantic_key(
                    o["module"], o["friendly_name"], o["op_name"], o.get("module_path")
                )
                a = op_type_acc.get(on)
                if a is None:
                    a = _new_unit_op_acc(
                        semantic_key=on,
                        op_name=o["op_name"],
                        friendly_name=o["friendly_name"],
                        module=o["module"],
                        no_compute=o["no_model_float_compute"],
                        is_comm=o["collective_count"] > 0 or o["module"] == "Comm",
                    )
                    op_type_acc[on] = a
                _record_op_sample(a, o, inst_idx)

        typical_ops: list[dict[str, Any]] = []
        for a in op_type_acc.values():
            d_avg_ns, _, common = _finalize_common_op_metrics(
                a,
                total_units=max(1, total_invocations),
                compute_peaks=compute_peaks,
                hbm_peak=hbm_peak,
                kernel_limit=12,
            )
            d_avg = (d_avg_ns / 1e3) if d_avg_ns is not None else None
            d_total = (
                d_avg_ns * (total_invocations / n_s) / 1e3
                if d_avg_ns is not None
                else None
            )
            typical_ops.append(
                {
                    **common,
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

        lt_mod_sum: dict[str, float] = defaultdict(float)
        lt_mod_src = valid_dur if valid_dur else raw_insts
        lt_mod_denom = max(1, len(lt_mod_src))
        for inst in lt_mod_src:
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
                "count": len(grp),
                "avg_calls_per_step": round(total_invocations / n_s, 2),
                "avg_dur_us": round(avg_dur_us, 2) if avg_dur_us is not None else None,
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
                    if valid_dur and e2e_denom_ns is not None
                    else None
                ),
                "mfu": round(_weighted_avg(mfus_g) * 100.0, 2) if mfus_g else None,
                "mbu": round(_weighted_avg(mbus_g) * 100.0, 2) if mbus_g else None,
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
                "median_layer_key": sorted_grp[len(sorted_grp) // 2]["key"],
                "layer_keys": [x["key"] for x in grp],
                "module_breakdown": lt_mod_breakdown,
                "ops_grouped": typical_ops,
            }
        )
    return layer_types_out


def _summarize_global_ops(
    steps_sel: list[dict[str, Any]],
    *,
    n_s: int,
    e2e_denom_ns: float | None,
    compute_peaks: dict[str, float],
    hbm_peak: float | None,
) -> list[dict[str, Any]]:
    global_op_acc: dict[tuple[str, str], dict[str, Any]] = {}
    for s_idx, step_rec in enumerate(steps_sel):
        all_step_ops: list[tuple[dict[str, Any], str, str | None]] = [
            (o, lrec["layer_type"], lrec["key"])
            for lrec in step_rec["layers"]
            for o in lrec["ops"]
        ]
        for o in step_rec["non_layer_ops"]:
            nl_type = (
                "Draft"
                if o.get("is_draft_non_layer")
                else ("Ambiguous" if o.get("is_ambiguous_layer_op") else "Non-Layer")
            )
            all_step_ops.append((o, nl_type, None))

        for o, ltype, lkey in all_step_ops:
            is_unresolved = ltype == "Ambiguous"
            bucket_group = (
                "Draft"
                if ltype == "Draft"
                else ("Unresolved" if is_unresolved else o["module"])
            )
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
                a = _new_unit_op_acc(
                    semantic_key=skey_global,
                    op_name=o["op_name"],
                    friendly_name=fname,
                    module=bucket_group,
                    no_compute=o["no_model_float_compute"],
                    is_comm=o["collective_count"] > 0 or o["module"] == "Comm",
                    layer_types=Counter(),
                    layer_keys=set(),
                )
                global_op_acc[gkey] = a
            a["layer_types"][ltype] += 1
            if lkey:
                a["layer_keys"].add(lkey)
            _record_op_sample(a, o, s_idx)

    global_ops_out: list[dict[str, Any]] = []
    for a in global_op_acc.values():
        d_ns, _, common = _finalize_common_op_metrics(
            a,
            total_units=n_s,
            compute_peaks=compute_peaks,
            hbm_peak=hbm_peak,
            kernel_limit=10,
            kernel_calls_digits=1,
            kernel_dur_digits=2,
        )
        avg_call_ns = (
            a["dur_ns"] / a["dur_valid_count"] if a["dur_valid_count"] > 0 else None
        )
        total_dur_us = round(d_ns / 1e3, 2) if d_ns is not None else None
        e2e_ratio_pct = (
            round((d_ns / e2e_denom_ns * 100.0), 2)
            if d_ns is not None and e2e_denom_ns is not None
            else None
        )
        ai_val = common["ai"]
        achieved_tflops = common["achieved_tflops"]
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
                **common,
                "primary_layer_type": (
                    a["layer_types"].most_common(1)[0][0]
                    if a["layer_types"]
                    else "Other"
                ),
                "layer_count": len(a["layer_keys"]),
                "sample_layer_key": (
                    sorted(a["layer_keys"])[0] if a["layer_keys"] else None
                ),
                "calls_per_step": round(a["calls_total"] / n_s, 1),
                "total_dur_us": total_dur_us,
                "avg_call_dur_us": (
                    round(avg_call_ns / 1e3, 2) if avg_call_ns is not None else None
                ),
                "e2e_ratio_pct": e2e_ratio_pct,
                "is_roofline_core": is_roofline_core,
            }
        )
    global_ops_out.sort(
        key=lambda r: -(r["total_dur_us"] if r["total_dur_us"] is not None else -1.0)
    )
    cum_e2e = 0.0
    for r in global_ops_out:
        if r["e2e_ratio_pct"] is not None:
            cum_e2e += r["e2e_ratio_pct"]
            r["cum_e2e_pct"] = round(min(cum_e2e, 100.0), 2)
        else:
            r["cum_e2e_pct"] = None
    return global_ops_out


def _build_e2e_compositions(
    layers_out: list[dict[str, Any]],
    layer_types_out: list[dict[str, Any]],
    global_ops_out: list[dict[str, Any]],
    *,
    e2e_denom_ns: float | None,
    avg_main_e2e_ns: float | None,
    merged_module_meta: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if e2e_denom_ns is None:
        return [], []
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
        if not lrec["is_draft"]:
            for m in (lrec.get("module_breakdown_us") or {}).keys():
                mod_layer_cnt[m].add(lrec["key"])

    module_comp: list[dict[str, Any]] = []
    total_mod_e2e_us = 0.0
    for m, us in sorted(mod_e2e_acc.items(), key=lambda z: -z[1]):
        if us <= 0:
            continue
        total_mod_e2e_us += us
        lcnt = len(mod_layer_cnt.get(m, set()))
        module_comp.append(
            {
                "key": f"mod::{m}",
                "module": m,
                "label": f"{m} (×{lcnt} layers)" if lcnt > 0 else m,
                "color": merged_module_meta.get(m, {"color": "#64748B"})["color"],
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
        avg_main_e2e_ns / 1e3 if avg_main_e2e_ns is not None else e2e_denom_ns / 1e3
    )
    mod_gap_us = max(0.0, ref_e2e_us - total_mod_e2e_us)
    if mod_gap_us > ref_e2e_us * 0.008:
        module_comp.append(
            {
                "key": "mod::gap",
                "module": (
                    "Untimed / Unscoped" if has_untimed_main_op else "Bubble / Unscoped"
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

    comp: list[dict[str, Any]] = []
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
    return module_comp, comp


def _summarize_view(
    selected_step_keys: list[str],
    per_step_data: dict[str, dict[str, Any]],
    *,
    compute_peaks: dict[str, float],
    hbm_peak: float | None,
    merged_module_meta: dict[str, dict[str, str]],
    layer_type_meta: dict[str, dict[str, str]],
) -> dict[str, Any]:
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

    valid_e2e = [s for s in steps_sel if s["main_e2e_ns"] is not None]
    valid_act = [s for s in steps_sel if s["main_active_ns"] is not None]
    valid_draft = [s for s in steps_sel if s["draft_e2e_ns"] is not None]
    valid_total = [s for s in steps_sel if s["total_step_e2e_ns"] is not None]
    avg_main_e2e_ns = (
        sum(s["main_e2e_ns"] for s in valid_e2e) / len(valid_e2e) if valid_e2e else None
    )
    avg_main_active_ns = (
        sum(s["main_active_ns"] for s in valid_act) / len(valid_act)
        if valid_act
        else avg_main_e2e_ns
    )
    avg_draft_e2e_ns = (
        sum(s["draft_e2e_ns"] for s in valid_draft) / len(valid_draft)
        if valid_draft
        else None
    )
    avg_total_e2e_ns = (
        sum(s["total_step_e2e_ns"] for s in valid_total) / len(valid_total)
        if valid_total
        else None
    )

    fallback_layer_e2e_ns = (
        sum(
            lr["gpu_duration_ns"]
            for s in steps_sel
            for lr in s["layers"]
            if not lr["is_draft"] and lr["gpu_duration_ns"] is not None
        )
        / n_s
    )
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

    valid_fl = [
        s
        for s in steps_sel
        if s["main_flops"] is not None and s["main_e2e_ns"] is not None
    ]
    valid_hb = [
        s
        for s in steps_sel
        if s["main_hbm"] is not None and s["main_e2e_ns"] is not None
    ]
    paired_ai = [
        s
        for s in steps_sel
        if s["main_flops"] is not None and s["main_hbm"] is not None
    ]
    fl_dur = sum(s["main_e2e_ns"] for s in valid_fl)
    hb_dur = sum(s["main_e2e_ns"] for s in valid_hb)
    ai_hb = sum(s["main_hbm"] for s in paired_ai)
    summary_has_unavail = (
        len(valid_fl) < n_s
        or len(valid_hb) < n_s
        or len(valid_e2e) < n_s
        or len(valid_draft) < n_s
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

    layer_order: list[str] = []
    layer_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for step_rec in steps_sel:
        for lrec in step_rec["layers"]:
            if lrec["key"] not in layer_buckets:
                layer_order.append(lrec["key"])
            layer_buckets[lrec["key"]].append(lrec)

    layers_out = _summarize_layers(
        layer_order,
        layer_buckets,
        n_s=n_s,
        e2e_denom_ns=e2e_denom_ns,
        compute_peaks=compute_peaks,
        hbm_peak=hbm_peak,
    )
    layer_types_out = _summarize_layer_types(
        layers_out,
        layer_buckets,
        n_s=n_s,
        e2e_denom_ns=e2e_denom_ns,
        compute_peaks=compute_peaks,
        hbm_peak=hbm_peak,
        merged_module_meta=merged_module_meta,
        layer_type_meta=layer_type_meta,
    )
    global_ops_out = _summarize_global_ops(
        steps_sel,
        n_s=n_s,
        e2e_denom_ns=e2e_denom_ns,
        compute_peaks=compute_peaks,
        hbm_peak=hbm_peak,
    )
    module_comp, comp = _build_e2e_compositions(
        layers_out,
        layer_types_out,
        global_ops_out,
        e2e_denom_ns=e2e_denom_ns,
        avg_main_e2e_ns=avg_main_e2e_ns,
        merged_module_meta=merged_module_meta,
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
                round(avg_main_e2e_ns / 1e6, 3) if avg_main_e2e_ns is not None else None
            ),
            "main_active_ms": (
                round(avg_main_active_ns / 1e6, 3)
                if avg_main_active_ns is not None
                else None
            ),
            "main_bubble_ms": (
                round(main_bubble_ns / 1e6, 3) if main_bubble_ns is not None else None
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
            "estimated_mbu": round(avg_mbu * 100.0, 2) if avg_mbu is not None else None,
            "estimated_comm_util": (
                round(avg_comm * 100.0, 3) if avg_comm is not None else None
            ),
            "useful_tflops": (
                round(
                    sum(s["main_flops"] for s in valid_fl) / (fl_dur * 1e-9) / 1e12, 2
                )
                if valid_fl and fl_dur > 0
                else None
            ),
            "hbm_bw_tbs": (
                round(sum(s["main_hbm"] for s in valid_hb) / (hb_dur * 1e-9) / 1e12, 3)
                if valid_hb and hb_dur > 0
                else None
            ),
            "ai": (
                round(sum(s["main_flops"] for s in paired_ai) / ai_hb, 2)
                if ai_hb > 0
                else None
            ),
            "op_count": _avg_count_value(total_op_count, n_s),
            "covered_op_count": _avg_count_value(total_cov_count, n_s),
            "total_ops": total_op_count,
            "total_covered_ops": total_cov_count,
            "coverage_pct": (
                round((total_cov_count / total_op_count * 100.0), 2)
                if total_op_count > 0
                else 100.0
            ),
            "has_unavailable_cost": summary_has_unavail,
            "cost_coverage_partial": summary_has_unavail
            and (bool(valid_fl) or bool(valid_hb)),
            "unavailable_reasons": summary_reasons,
        },
        "module_composition": module_comp,
        "composition": comp,
        "roofline_e2e_cutoff_unavailable": any(
            o["is_roofline_core"] and o["e2e_ratio_pct"] is None for o in global_ops_out
        ),
        "layer_types": layer_types_out,
        "layers": layers_out,
        "global_ops": global_ops_out,
    }


def build_collection_stats(
    run_dir: str | Path,
    *,
    semantics: str | ReportSemantics | None = None,
) -> dict[str, Any]:
    """Parse ``*.cupti-utilization.json`` into a structured multi-level report."""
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

    util, hw = _load_util_json(files["util"])
    step_keys_order, per_step_data, layer_type_meta = _build_per_step_data(
        util.get("scopes") or [],
        active_semantics,
        merged_module_meta,
        hw["hbm_peak"],
    )
    num_steps = max(1, len(step_keys_order))

    step_bars = [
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

    view_kwargs = {
        "compute_peaks": hw["compute_peaks"],
        "hbm_peak": hw["hbm_peak"],
        "merged_module_meta": merged_module_meta,
        "layer_type_meta": layer_type_meta,
    }
    views: dict[str, Any] = {
        "all": _summarize_view(step_keys_order, per_step_data, **view_kwargs)
    }
    for skey in step_keys_order:
        sv = _summarize_view([skey], per_step_data, **view_kwargs)
        for lrec in sv["layers"]:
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
        a = uncov_acc.setdefault(
            name,
            {
                "name": name,
                "short_name": shorten_kernel_name(name),
                "count": 0,
                "dur_ns": 0.0,
            },
        )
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
    hbm_peak = hw["hbm_peak"]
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
        "has_trace": files["trace"] is not None,
        "trace_file": files["trace"].name if files["trace"] is not None else None,
        "hardware": {
            "name": hw["name"],
            "hbm_tbs": round(hbm_peak / 1e12, 2) if hbm_peak is not None else None,
            "bf16_tflops": (
                round(hw["bf16_peak"] / 1e12, 1)
                if hw["bf16_peak"] is not None
                else None
            ),
            "fp8_tflops": (
                round(hw["fp8_peak"] / 1e12, 1) if hw["fp8_peak"] is not None else None
            ),
            "tf32_tflops": (
                round(hw["tf32_peak"] / 1e12, 1)
                if hw["tf32_peak"] is not None
                else None
            ),
            "fp32_tflops": (
                round(hw["fp32_peak"] / 1e12, 1)
                if hw["fp32_peak"] is not None
                else None
            ),
            "ridge_bf16": (
                round(hw["ridge_bf16"], 2) if hw["ridge_bf16"] is not None else None
            ),
            "ridge_fp8": (
                round(hw["ridge_fp8"], 2) if hw["ridge_fp8"] is not None else None
            ),
            "compute_peaks_tflops": {
                k: round(v / 1e12, 1) for k, v in hw["compute_peaks"].items()
            },
        },
        "module_meta": merged_module_meta,
        "layer_type_meta": layer_type_meta,
        "steps": step_bars,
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
        head_assets = f"<style>\n{REPORT_ASSETS['style.css'][1]}\n</style>"
        body_scripts = (
            f"<script>\n{REPORT_ASSETS['roofline.js'][1]}\n</script>\n"
            f"<script>\n{REPORT_ASSETS['app.js'][1]}\n</script>"
        )
    else:
        head_assets = '<link rel="stylesheet" href="/static/style.css">'
        body_scripts = (
            '<script src="/static/roofline.js"></script>\n'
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
        ambiguous = {r["id"] for r in runs} & dir_names
        canonical: dict[str, dict[str, Any]] = {}
        dirs: dict[str, Path] = {}
        for r in runs:
            rid, dpath = r["id"], Path(r["dir"])
            if (
                ":" not in dpath.name
                and dpath.name not in dirs
                and dpath.name not in ambiguous
            ):
                dirs[dpath.name] = dpath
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
        dir_matches = [m for m in runs_list if Path(m["dir"]).name == run_id]
        if dir_matches:
            dir_matches.sort(key=lambda m: Path(m["util_path"]).name)
            return dir_matches[0]
        if allow_raw:
            raw_matches = [
                m
                for m in runs_list
                if f"{Path(m['dir']).name}:{m['summary_prefix']}" == run_id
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
            try:
                cur_mtime = Path(cand["util_path"]).stat().st_mtime
            except OSError:
                self._canonical_meta.pop(run_id, None)
            else:
                meta = {**cand, "mtime": cur_mtime}
        elif run_id in self._dir_by_name:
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

        util_path = Path(meta["util_path"])
        fingerprint = self._fingerprint(util_path, meta["mtime"])
        cached = self._by_util.get(util_path)
        if cached is not None and cached[0] == fingerprint:
            base_rep = cached[1]
        else:
            try:
                base_rep = build_collection_stats(util_path, semantics=self.semantics)
            except (OSError, EOFError, ValueError, KeyError) as exc:
                logger.warning(
                    f"Failed to load report from {util_path}: {exc}", exc_info=True
                )
                raise ReportLoadError(str(exc) or exc.__class__.__name__) from exc
            self._by_util[util_path] = (fingerprint, base_rep)
        return {
            **base_rep,
            "server_run_id": meta["id"],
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
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path, qs = parsed.path, parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                runs = cache.list_runs()
                initial, initial_error = None, None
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
                self._send_bytes(
                    json.dumps(cache.list_runs(), ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
                return

            if path in ("/api/report", "/api/export"):
                run_id = (qs.get("run") or [None])[0]
                is_json = path == "/api/report"
                if not run_id:
                    body = (
                        b'{"error":"missing run parameter"}'
                        if is_json
                        else b"missing run parameter"
                    )
                    self._send_bytes(
                        body,
                        "application/json" if is_json else "text/plain",
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                try:
                    rep = cache.get_report(run_id)
                except KeyError as exc:
                    body = (
                        json.dumps({"error": str(exc)}) if is_json else str(exc)
                    ).encode("utf-8")
                    self._send_bytes(
                        body,
                        "application/json" if is_json else "text/plain",
                        HTTPStatus.NOT_FOUND,
                    )
                    return
                except ReportLoadError as exc:
                    body = (
                        json.dumps({"error": str(exc)})
                        if is_json
                        else f"Failed to export run '{run_id}': {exc}"
                    ).encode("utf-8")
                    self._send_bytes(
                        body,
                        "application/json" if is_json else "text/plain; charset=utf-8",
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                    )
                    return
                if is_json:
                    self._send_bytes(
                        json.dumps(
                            rep, ensure_ascii=False, separators=(",", ":")
                        ).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                else:
                    html_doc = render_html_report(
                        rep, available_runs=[], inline_assets=True
                    )
                    fname = (
                        f"{re.sub(r'[^A-Za-z0-9._-]+', '_', run_id)}.cupti-report.html"
                    )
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
                self._send_bytes(asset[1].encode("utf-8"), asset[0])
                return

            self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating HTML reports or serving the local UI."""
    ap = argparse.ArgumentParser(
        description="Post-process TokenSpeed CUPTI utilization summaries into an interactive HTML report."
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
    print(f"Generated standalone report: {out} ({out.stat().st_size / 1024.0:.1f} KB)")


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
