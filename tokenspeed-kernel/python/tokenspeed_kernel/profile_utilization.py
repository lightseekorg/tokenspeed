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

"""Cost and timing aggregation shared by Torch and CUPTI utilization timelines."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import threading
import uuid
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tokenspeed_kernel.profile_costs import CollectiveTraffic


def roofline_label(metrics: dict) -> str:
    """Compare ideal compute, IO and communication times over a common GPU span."""
    flops, size = metrics.get("useful_flops"), metrics.get("estimated_hbm_bytes")
    intensity = (
        f"{flops / size:.4g}"
        if size is not None and size > 0 and flops is not None
        else "N/A"
    )
    fractions = {
        "compute": metrics.get("mfu_total"),
        "HBM": metrics.get("estimated_mbu"),
    }
    if metrics.get("collective_count") or metrics.get("comm_unavailable_reason"):
        fractions["communication"] = metrics.get("estimated_comm_utilization")
    limit = "N/A"
    if (
        metrics.get("collective_count")
        and metrics.get("useful_flops") == 0
        and metrics.get("estimated_mbu") is None
    ):
        comm_util = metrics.get("estimated_comm_utilization")
        if comm_util is not None and comm_util > 0:
            limit = "communication"
    elif None not in fractions.values() and max(fractions.values()) > 0:
        peak = max(fractions.values())
        limit = "+".join(k for k, v in fractions.items() if v == peak)
    return f"AI={intensity} FLOP/B | roofline={limit}"


def communication_utilization_label(metrics: dict) -> str:
    value = metrics.get("estimated_comm_utilization")
    return "Est.CommBWUtil=" + ("N/A" if value is None else f"{value * 100:.3g}%")


def communication_rates(row: dict, *, directional: bool):
    """Format the collective rates shared by timeline exporters."""
    rates = (
        ("algbw_bytes_per_second", "commAlgBW"),
        ("busbw_bytes_per_second", "commBusBW"),
    )
    directional_rates = (
        ("estimated_comm_tx_payload_bytes_per_second", "Est.TXPayloadBW"),
        ("estimated_comm_rx_payload_bytes_per_second", "Est.RemoteRXPayloadBW"),
    )
    if directional and (
        row.get("communication_payload_model")
        or any(row.get(key) is not None for key, _ in directional_rates)
    ):
        rates += directional_rates
    for key, title in rates:
        value = row.get(key)
        yield f"{title}={'N/A' if value is None else f'{value / 1e9:.3g}GB/s'}"


def communication_diagnostics(row, *, native):
    if row.get("busbw_missing_reason"):
        yield f"comm N/A: {row['busbw_missing_reason']}"
    reason = row.get("estimated_comm_utilization_missing_reason")
    if reason or (native and row.get("estimated_comm_utilization") is None):
        yield "comm util N/A: " + (
            reason or "communication normalization metadata unavailable"
        )
    if row.get("estimated_comm_utilization_warning"):
        yield row["estimated_comm_utilization_warning"]
    if native and row.get("estimated_comm_reference_efficiency_warning"):
        yield row["estimated_comm_reference_efficiency_warning"]


_ROUTE = ("transport", "topology", "backend", "algorithm", "protocol")
_ONE_SHOT = "trtllm_mnnvl_oneshot_remote_payload"
_TWO_SHOT = "trtllm_mnnvl_twoshot_remote_payload"
_LAMPORT_A2A = "tokenspeed_lamport_a2a_remote_payload"
_NCCL_A2A = "nccl_all_to_all_remote_payload"
_NVLINK_VERSIONS = (None, "1.0", "2.0", "2.2", "3.0", "3.1", "4.0", "5.0", "6.0")
_PLACEHOLDER_TEXT = frozenset(
    ("", "unknown", "unavailable", "n/a", "auto", "not_recorded", "*")
)
_EXCEEDED_CAP_WARN = (
    "modeled directional payload bandwidth exceeds reference capacity; "
    "review timing/model/peak; not measured physical saturation"
)
_PCI_RE = re.compile(r"(?:[0-9a-f]{4}){1,2}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def integer(value, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def scope_records(report):
    for kind, records in (("op", report["ops"]), ("layer", report["layers"])):
        for record in records:
            yield kind, record


def _positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _positive_int(value) -> bool:
    return integer(value, minimum=1)


def _matches_peak(value, expected) -> bool:
    return math.isclose(value, expected, rel_tol=1e-12)


def _nonempty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _communication_text(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() not in _PLACEHOLDER_TEXT


def _rank_vector(values, size: int) -> bool:
    return isinstance(values, (tuple, list)) and len(values) == size


def _directional_fields(*suffixes: str) -> tuple[str, ...]:
    return tuple(f"estimated_comm_{d}_{s}" for s in suffixes for d in ("tx", "rx"))


_DIRECTIONAL_BYTES = _directional_fields("payload_bytes", "capacity_bytes_per_second")
_DIRECTIONAL_RATES = _directional_fields("payload_bytes_per_second", "utilization")


def _read_hardware(content: str, suffix: str) -> dict[str, Any]:
    if suffix.lower() in {".yaml", ".yml"}:
        try:
            from yaml import safe_load
        except ImportError as exc:
            raise ImportError(
                "YAML hardware profiles require tokenspeed-kernel[profiling]"
            ) from exc
        data = safe_load(content)
    else:
        data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("Hardware profile must be a mapping")
    return data


def _partition_from_inventory(cuda_uuid: str, inventory: str) -> dict[str, Any]:
    """Match CUDA's UUID to a full GPU or MIG UUID; absence is not proof."""

    def norm(v: str) -> str:
        return v.removeprefix("GPU-").removeprefix("MIG-").lower()

    target = norm(cuda_uuid)
    matches = []
    for line in inventory.splitlines():
        ident = re.search(r"\(UUID:\s*([^\s)]+)\)", line)
        if ident is None or norm(ident.group(1)) != target:
            continue
        if line.lstrip().startswith("MIG "):
            shape = re.match(
                r"\s*MIG\s+((?:\d+c\.)?\d+g\.\d+gb)\s+Device\s+\d+\s*:", line
            )
            matches.append(
                {"partition": "mig", "mig_profile": shape.group(1) if shape else None}
            )
        elif line.startswith("GPU "):
            matches.append({"partition": "full_device"})
    if len(matches) != 1:
        raise ValueError(
            "CUDA UUID does not uniquely establish full-device/MIG identity"
        )
    return {
        **matches[0],
        "partition_evidence": {
            "method": "CUDA UUID matched to nvidia-smi -L",
            "inventory": inventory,
        },
    }


@dataclass(frozen=True)
class HardwareProfile:
    """Per-rank dense peaks with immutable source evidence for version 2."""

    name: str
    compute_flops_per_second: dict[str, float]
    hbm_bytes_per_second: float | None
    source: str
    schema_version: int = 1
    device: dict[str, Any] | None = None
    units: dict[str, str] | None = None
    compute_metadata: dict[str, dict[str, Any]] | None = None
    sources: list[dict[str, Any]] | None = None
    bandwidth_source_id: str | None = None
    communication_capacities: list[dict[str, Any]] | None = None
    input_snapshot: dict[str, Any] | None = field(default=None, compare=False)
    selection: dict[str, Any] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not _nonempty_text(self.name) or not _nonempty_text(self.source):
            raise ValueError("Hardware name and peak source must be recorded")
        if not isinstance(self.compute_flops_per_second, dict) or any(
            not _nonempty_text(k) for k in self.compute_flops_per_second
        ):
            raise ValueError("Compute peaks must have explicit compute type keys")
        values = list(self.compute_flops_per_second.values()) + (
            [self.hbm_bytes_per_second] if self.hbm_bytes_per_second is not None else []
        )
        if not all(_positive(v) for v in values):
            raise ValueError("Hardware peaks must be finite and positive")
        if type(self.schema_version) is not int or self.schema_version not in (1, 2, 3):
            raise ValueError("Unsupported hardware schema_version")
        if self.schema_version == 2:
            self._validate_v2()
        elif self.schema_version == 3:
            self._validate_v3()
        elif any(
            v is not None
            for v in (
                self.device,
                self.units,
                self.compute_metadata,
                self.sources,
                self.bandwidth_source_id,
                self.communication_capacities,
            )
        ):
            raise ValueError(
                "Structured hardware identity requires schema_version: 2 or 3"
            )
        if self.input_snapshot is not None:
            snap = self.input_snapshot
            if not isinstance(snap, dict) or not isinstance(snap.get("content"), str):
                raise ValueError("Invalid hardware input snapshot")
            if hashlib.sha256(snap["content"].encode()).hexdigest() != snap.get(
                "sha256"
            ):
                raise ValueError("Hardware input snapshot SHA256 mismatch")
            original = _read_hardware(snap["content"], snap["suffix"])
            original.pop("input_snapshot", None)
            original.pop("selection", None)
            if self != HardwareProfile(**original):
                raise ValueError(
                    "Hardware capacities differ from the saved input snapshot"
                )

    def _validate_v2(self) -> None:
        dev = self.device
        if not isinstance(dev, dict) or dev.get("vendor") != "NVIDIA":
            raise ValueError("Version 2 requires an explicit NVIDIA device identity")
        for key in ("sku", "form_factor"):
            if not _nonempty_text(dev.get(key)):
                raise ValueError(f"Missing device {key}")
        if not all(_positive(dev.get(k)) for k in ("memory_gb", "power_watts")):
            raise ValueError(
                "Device memory_gb and nominal power_watts must be positive"
            )
        if dev.get("partition") not in {"full_device", "mig"}:
            raise ValueError("Device partition must be full_device or mig")
        if dev["partition"] == "mig":
            if not _nonempty_text(dev.get("mig_profile")):
                raise ValueError("MIG profiles require the exact mig_profile")
        elif dev.get("mig_profile") is not None:
            raise ValueError("Full-device profiles cannot carry a MIG profile")
        names = dev.get("match_names")
        if (
            not isinstance(names, list)
            or not names
            or any(not _nonempty_text(n) for n in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("match_names must contain unique exact device names")
        if self.units != {"compute": "FLOP/s", "hbm": "byte/s"}:
            raise ValueError("Hardware units must be FLOP/s and byte/s")
        if not isinstance(self.sources, list) or not self.sources:
            raise ValueError("Structured official sources are required")
        ids = []
        for src in self.sources:
            if not isinstance(src, dict) or any(
                not _nonempty_text(src.get(k))
                for k in ("id", "title", "url", "accessed")
            ):
                raise ValueError("Sources require id, title, url and accessed")
            if not src["url"].startswith("https://"):
                raise ValueError("Hardware sources must use HTTPS URLs")
            ids.append(src["id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Hardware source IDs must be unique")
        id_set = set(ids)
        self._validate_communication_capacities(id_set)
        if (
            self.hbm_bytes_per_second is not None
            and self.bandwidth_source_id not in id_set
        ):
            raise ValueError("Bandwidth needs an explicit source ID")
        self._validate_communication_capacities(id_set)
        peaks, info = self.compute_flops_per_second, self.compute_metadata
        if not isinstance(info, dict) or info.keys() != peaks.keys():
            raise ValueError("Every compute peak needs matching explicit metadata")
        for key, meta in info.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid compute metadata for {key}")
            precision, engine = meta.get("precision"), meta.get("engine")
            if (
                not isinstance(precision, str)
                or re.fullmatch(r"[a-z][a-z0-9_]*", precision) is None
                or engine not in {"tensor", "simt"}
                or key != f"{precision}_{engine}"
            ):
                raise ValueError(
                    f"Compute key {key} must identify precision and engine"
                )
            if meta.get("sparsity") != "dense" or meta.get("source_id") not in id_set:
                raise ValueError(
                    "Compute peaks require dense semantics and a source ID"
                )
            if meta.get("kind") == "derived":
                deriv = meta.get("derivation")
                if not isinstance(deriv, dict):
                    raise ValueError("Derived peaks require an explicit derivation")
                base, ratio = (
                    deriv.get("base_compute_type"),
                    deriv.get("throughput_ratio"),
                )
                if (
                    key != "bf16_simt"
                    or base != "fp32_simt"
                    or ratio != 2
                    or deriv.get("compute_capability") != "9.0"
                    or dev.get("compute_capability") != "9.0"
                    or deriv.get("source_id") not in id_set
                    or deriv.get("reference") != "cc9_scalar_fma_throughput_ratio"
                    or info.get(base, {}).get("kind") == "derived"
                    or not _positive(peaks.get(base))
                ):
                    raise ValueError("Unsupported derived scalar throughput contract")
                if not _matches_peak(peaks[key], peaks[base] * ratio):
                    raise ValueError(
                        "Derived peak disagrees with source throughput ratio"
                    )
                continue
            pub_sparsity, factor = (
                meta.get("published_sparsity"),
                meta.get("dense_conversion_factor"),
            )
            if (
                pub_sparsity not in {"dense", "sparse"}
                or type(factor) not in (int, float)
                or factor != (0.5 if pub_sparsity == "sparse" else 1)
            ):
                raise ValueError(
                    "Published sparsity requires an explicit dense conversion (1 or 0.5)"
                )
            if engine == "simt" and pub_sparsity != "dense":
                raise ValueError(
                    "SIMT peaks cannot use Tensor Core sparsity conversion"
                )
            unit, value = meta.get("published_unit"), meta.get("published_value")
            if unit not in {"FLOP/s", "TFLOP/s"} or not _positive(value):
                raise ValueError(
                    "Published compute peaks need explicit values and units"
                )
            if not _matches_peak(
                peaks[key], value * (1e12 if unit == "TFLOP/s" else 1) * factor
            ):
                raise ValueError(
                    f"Dense peak for {key} disagrees with its published conversion"
                )

    def _validate_v3(self) -> None:
        """Multi-vendor schema v3 supporting NVIDIA GPU, Ascend NPU, AMD, and TPU."""
        dev = self.device
        supported_vendors = {"NVIDIA", "Huawei", "Ascend", "Google", "AMD"}
        if not isinstance(dev, dict) or dev.get("vendor") not in supported_vendors:
            raise ValueError(
                f"Version 3 requires device.vendor in {sorted(supported_vendors)}"
            )
        for key in ("sku", "form_factor"):
            if not _nonempty_text(dev.get(key)):
                raise ValueError(f"Missing device {key}")
        if not all(_positive(dev.get(k)) for k in ("memory_gb", "power_watts")):
            raise ValueError(
                "Device memory_gb and nominal power_watts must be positive"
            )
        if dev.get("partition") not in {"full_device", "mig", "vnpu", "chip"}:
            raise ValueError(
                "Version 3 device partition must be full_device, mig, vnpu, or chip"
            )
        if dev["partition"] == "mig" and not _nonempty_text(dev.get("mig_profile")):
            raise ValueError("MIG profiles require the exact mig_profile")
        names = dev.get("match_names")
        if (
            not isinstance(names, list)
            or not names
            or any(not _nonempty_text(n) for n in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("match_names must contain unique exact device names")
        if self.units != {"compute": "FLOP/s", "hbm": "byte/s"}:
            raise ValueError("Hardware units must be FLOP/s and byte/s")
        if not isinstance(self.sources, list) or not self.sources:
            raise ValueError("Structured official sources are required")
        ids = []
        for src in self.sources:
            if not isinstance(src, dict) or any(
                not _nonempty_text(src.get(k))
                for k in ("id", "title", "url", "accessed")
            ):
                raise ValueError("Sources require id, title, url and accessed")
            if not src["url"].startswith("https://"):
                raise ValueError("Hardware sources must use HTTPS URLs")
            ids.append(src["id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Hardware source IDs must be unique")
        id_set = set(ids)
        if (
            self.hbm_bytes_per_second is not None
            and self.bandwidth_source_id not in id_set
        ):
            raise ValueError("Bandwidth needs an explicit source ID")
        self._validate_communication_capacities(id_set)
        peaks, info = self.compute_flops_per_second, self.compute_metadata
        if not isinstance(info, dict) or info.keys() != peaks.keys():
            raise ValueError("Every compute peak needs matching explicit metadata")
        allowed_engines = {"tensor", "simt", "cube", "vector", "mxu"}
        for key, meta in info.items():
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid compute metadata for {key}")
            precision, engine = meta.get("precision"), meta.get("engine")
            if (
                not isinstance(precision, str)
                or re.fullmatch(r"[a-z][a-z0-9_]*", precision) is None
                or engine not in allowed_engines
                or key != f"{precision}_{engine}"
            ):
                raise ValueError(
                    f"Compute key {key} must identify precision and engine ({sorted(allowed_engines)})"
                )
            if meta.get("sparsity") != "dense" or meta.get("source_id") not in id_set:
                raise ValueError(
                    "Compute peaks require dense semantics and a source ID"
                )
            pub_sparsity = meta.get("published_sparsity", "dense")
            factor = meta.get("dense_conversion_factor", 1)
            if (
                pub_sparsity not in {"dense", "sparse"}
                or type(factor) not in (int, float)
                or factor != (0.5 if pub_sparsity == "sparse" else 1)
            ):
                raise ValueError(
                    "Published sparsity requires an explicit dense conversion (1 or 0.5)"
                )
            unit, value = meta.get("published_unit"), meta.get("published_value")
            if unit not in {"FLOP/s", "TFLOP/s", "TOP/s"} or not _positive(value):
                raise ValueError(
                    "Published compute peaks need explicit values and units"
                )
            scale = 1e12 if unit in {"TFLOP/s", "TOP/s"} else 1
            if not _matches_peak(peaks[key], value * scale * factor):
                raise ValueError(
                    f"Dense peak for {key} disagrees with its published conversion"
                )

    def _validate_communication_capacities(self, source_ids: set[str]) -> None:
        capacities = self.communication_capacities
        if capacities is None:
            return
        if not isinstance(capacities, list):
            raise ValueError("communication_capacities must be a list")
        identities: set[str] = set()
        for cap in capacities:
            if not isinstance(cap, dict):
                raise ValueError("Communication capacity must be a mapping")
            for key in ("id", *_ROUTE, "normalization_reason", "conversion_reason"):
                if not _communication_text(cap.get(key)):
                    raise ValueError(f"Communication capacity requires {key}")
            if cap["id"] in identities:
                raise ValueError("Communication capacity IDs must be unique")
            identities.add(cap["id"])
            if (
                cap.get("scope") != "per_rank"
                or cap.get("direction") != "one_direction"
                or cap.get("normalization")
                not in {"nccl_tests_bus_bytes", _ONE_SHOT, _LAMPORT_A2A, _NCCL_A2A}
                or self.device["partition"] != "full_device"
            ):
                raise ValueError(
                    "Communication capacity requires full-device per-rank one-direction bandwidth and a supported traffic model"
                )
            if cap["normalization"] == _LAMPORT_A2A and (
                (
                    cap["backend"],
                    cap["algorithm"],
                    cap["protocol"],
                    cap["transport"],
                    cap.get("placement"),
                )
                != ("tokenspeed", "all_to_all", "lamport", "nvlink", "single_node")
            ):
                raise ValueError(
                    "Lamport all-to-all directional payload model requires a single-node NVLink tokenspeed lamport route"
                )
            if cap["normalization"] == _NCCL_A2A and (
                (
                    cap["backend"],
                    cap["algorithm"],
                    cap["protocol"],
                    cap["transport"],
                    cap.get("placement"),
                )
                != ("nccl", "all_to_all", "sendrecv", "nvlink", "single_node")
            ):
                raise ValueError(
                    "NCCL all-to-all directional payload model requires a single-node NVLink nccl sendrecv route"
                )
            if cap["normalization"] == _ONE_SHOT and (
                (
                    cap["backend"],
                    cap["algorithm"],
                    cap["protocol"],
                    cap["transport"],
                    cap.get("placement"),
                )
                != ("trtllm", "oneshot", "mnnvl", "nvlink", "single_node")
                or cap.get("addressing_source_id") not in source_ids
            ):
                raise ValueError(
                    "MNNVL directional payload model requires a sourced single-node NVLink one-shot multicast route"
                )
            if cap.get("placement") not in {"single_node", "multi_node"}:
                raise ValueError("Communication capacity requires explicit placement")
            if not integer(cap.get("world_size"), minimum=2):
                raise ValueError("Communication capacity requires world_size >= 2")
            for key in ("source_id", "conversion_source_id", "normalization_source_id"):
                if cap.get(key) not in source_ids:
                    raise ValueError(f"Communication capacity requires a valid {key}")
            value, factor, unit = (
                cap.get("published_value"),
                cap.get("conversion_factor"),
                cap.get("published_unit"),
            )
            direction, pub_scope, board = (
                cap.get("published_direction"),
                cap.get("published_scope"),
                cap.get("nvlink_board"),
            )
            if "nvlink_board" in cap and (
                not isinstance(board, dict)
                or (pub_scope, cap["placement"], cap["topology"])
                != ("per_link", "single_node", "single_node_nvswitch")
                or "link_version" in cap
                or "link_version_source_id" in cap
                or not _communication_text(cap.get("link_generation"))
                or any(
                    type(board.get(k)) is not int or not 0 < board[k] <= 0xFFFFFFFF
                    for k in ("pci_device_id", "pci_subsystem_id")
                )
                or not _positive_int(board.get("switch_count"))
                or any(
                    not _communication_text(board.get(k)) or board[k] not in source_ids
                    for k in (
                        "pci_source_id",
                        "generation_source_id",
                        "switch_source_id",
                    )
                )
            ):
                raise ValueError(
                    "NVLink board evidence requires sourced PCI IDs, generation and switch count for a single-node per-link capacity"
                )
            links = 1
            if pub_scope == "per_link":
                links = cap.get("active_link_count")
                if (
                    not _positive_int(links)
                    or cap["transport"] != "nvlink"
                    or not _positive(cap.get("required_link_rate_bytes_per_second"))
                ):
                    raise ValueError(
                        "Per-link capacity requires an active NVLink count and observed full-rate predicate"
                    )
                if board is None:
                    ver, src_id = (
                        cap.get("link_version"),
                        cap.get("link_version_source_id"),
                    )
                    if (
                        type(ver) is not int
                        or not 0 < ver < len(_NVLINK_VERSIONS)
                        or _NVLINK_VERSIONS[ver] != cap.get("link_generation")
                        or not _communication_text(src_id)
                        or src_id not in source_ids
                    ):
                        raise ValueError(
                            "NVML link_version enum does not match its sourced link_generation"
                        )
            peak = cap.get("bytes_per_second")
            scale = 1e9 if unit == "GB/s" else 1
            if (
                not _positive(value)
                or not _positive(factor)
                or unit not in {"byte/s", "GB/s"}
                or direction not in {"one_direction", "bidirectional_sum"}
                or pub_scope not in {"per_rank", "per_link"}
                or factor != (0.5 if direction == "bidirectional_sum" else 1)
                or not _positive(peak)
                or not _matches_peak(peak, value * scale * factor * links)
            ):
                raise ValueError(
                    "Communication capacity needs an explicit supported directional conversion"
                )
            duplex = cap.get("bidirectional_bytes_per_second")
            if "bidirectional_bytes_per_second" in cap and (
                not _positive(duplex) or not _matches_peak(duplex, 2 * peak)
            ):
                raise ValueError(
                    "Symmetric bidirectional capacity must equal twice the directional reference"
                )

    @classmethod
    def from_file(cls, path: str | Path) -> HardwareProfile:
        path = Path(path).resolve()
        raw = path.read_bytes()
        content = raw.decode("utf-8")
        return replace(
            cls(**_read_hardware(content, path.suffix)),
            input_snapshot={
                "path": str(path),
                "suffix": path.suffix,
                "content": content,
                "sha256": hashlib.sha256(raw).hexdigest(),
            },
        )

    @classmethod
    def from_json(cls, path: str | Path) -> HardwareProfile:
        return cls.from_file(path)

    @classmethod
    def from_selection(cls, path: str | Path | None) -> HardwareProfile:
        env_path = os.environ.get("TOKENSPEED_PROFILE_HARDWARE")
        selected = env_path if path is None else path
        if not selected:
            raise ValueError("Supply --hardware or TOKENSPEED_PROFILE_HARDWARE")
        profile = cls.from_file(selected)
        expected = os.environ.get("TOKENSPEED_PROFILE_HARDWARE_SHA256")
        if (
            expected is not None
            and env_path is not None
            and Path(env_path).resolve() == Path(selected).resolve()
            and profile.input_snapshot["sha256"] != expected
        ):
            raise ValueError(
                "Worker hardware profile SHA256 differs from launcher selection"
            )
        return profile

    def validate_device(self, observed: dict[str, Any]) -> HardwareProfile:
        board_fields = ("sku", "form_factor", "memory_gb", "power_watts")
        if self.schema_version == 1:
            return replace(
                self,
                selection={
                    "status": "legacy_unverified",
                    "observed": observed,
                    "unverified_fields": [*board_fields, "partition"],
                },
            )
        dev = self.device
        name = observed.get("name")
        if dev["sku"] == "H20" and dev["memory_gb"] == 141 and isinstance(name, str):
            name = name.removesuffix("-3e")
        if name not in dev["match_names"]:
            raise ValueError(
                f"Selected hardware {self.name} does not match observed device {observed.get('name')}"
            )
        if observed.get("partition") != dev["partition"]:
            raise ValueError(
                "Selected full-device/MIG scope does not match observed device"
            )
        if (
            dev["partition"] == "mig"
            and observed.get("mig_profile") != dev["mig_profile"]
        ):
            raise ValueError("Selected MIG profile does not match observed device")
        verified = ["name", "partition"]
        for key in board_fields:
            if key in observed:
                if observed[key] != dev[key]:
                    raise ValueError(
                        f"Selected hardware {key} does not match observed device"
                    )
                verified.append(key)
        return replace(
            self,
            selection={
                "status": "explicit_selection_checked",
                "observed": observed,
                "verified_fields": verified,
                "unverified_fields": [k for k in board_fields if k not in verified],
            },
        )

    def matches_validated_cuda_device(self, device: Any) -> bool:
        """Return True if this schema v2/v3 profile already proved identity for device."""
        if self.schema_version not in (2, 3) or not isinstance(self.selection, dict):
            return False
        if self.selection.get("status") != "explicit_selection_checked":
            return False
        observed = self.selection.get("observed")
        if not isinstance(observed, dict):
            return False
        evidence = observed.get("partition_evidence")
        if (
            not isinstance(evidence, dict)
            or evidence.get("method") != "CUDA UUID matched to nvidia-smi -L"
        ):
            return False
        import torch

        props = torch.cuda.get_device_properties(device)
        raw_uuid = getattr(props, "uuid", None)
        cuda_uuid = (
            str(uuid.UUID(bytes=raw_uuid))
            if isinstance(raw_uuid, bytes) and len(raw_uuid) == 16
            else (str(raw_uuid) if raw_uuid is not None else None)
        )
        return (
            cuda_uuid is not None
            and observed.get("uuid") == cuda_uuid
            and observed.get("name") == props.name
            and observed.get("total_memory_bytes") == props.total_memory
        )

    def validate_cuda_device(self, device: Any) -> HardwareProfile:
        import torch

        props = torch.cuda.get_device_properties(device)
        raw_uuid = getattr(props, "uuid", None)
        cuda_uuid = (
            str(uuid.UUID(bytes=raw_uuid))
            if isinstance(raw_uuid, bytes) and len(raw_uuid) == 16
            else (str(raw_uuid) if raw_uuid is not None else None)
        )
        observed: dict[str, Any] = {
            "name": props.name,
            "total_memory_bytes": props.total_memory,
            "uuid": cuda_uuid,
            "partition": "unknown",
        }
        if self.schema_version in (2, 3):
            if cuda_uuid is None:
                raise ValueError(
                    "CUDA device UUID unavailable; supply an independently verified device identity"
                )
            try:
                inv = subprocess.run(
                    ["nvidia-smi", "-L"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError(
                    "Cannot verify full-device/MIG identity with nvidia-smi -L"
                ) from exc
            observed.update(_partition_from_inventory(cuda_uuid, inv))
            expected_gb = self.device["memory_gb"]
            if not expected_gb * 0.9 <= props.total_memory / 1e9 <= expected_gb * 1.1:
                raise ValueError(
                    "Selected hardware memory capacity does not match CUDA device"
                )
        return self.validate_device(observed)

    def validate_npu_device(self, device: Any) -> HardwareProfile:
        """Validate a schema v3 Ascend NPU hardware profile against torch.npu."""
        import torch

        npu_mod = getattr(torch, "npu", None)
        if npu_mod is None or not npu_mod.is_available():
            raise ValueError("torch.npu is unavailable for NPU hardware validation")
        props = npu_mod.get_device_properties(device)
        name = getattr(props, "name", None) or npu_mod.get_device_name(device)
        total_mem = getattr(props, "total_memory", None)
        observed: dict[str, Any] = {
            "name": str(name),
            "partition": (self.device or {}).get("partition", "full_device"),
            "partition_evidence": {"method": "torch.npu.get_device_properties"},
        }
        if total_mem is not None:
            observed["total_memory_bytes"] = int(total_mem)
            if self.schema_version == 3 and self.device is not None:
                expected_gb = self.device["memory_gb"]
                if not expected_gb * 0.85 <= total_mem / 1e9 <= expected_gb * 1.15:
                    raise ValueError(
                        "Selected hardware memory capacity does not match NPU device"
                    )
        return self.validate_device(observed)

    def validate_runtime_device(self, device: Any) -> HardwareProfile:
        """Dispatch device identity verification by runtime device type / vendor."""
        import torch

        dev = torch.device(device) if not isinstance(device, int) else None
        dev_type = dev.type if dev is not None else "cuda"
        if dev_type == "npu":
            return self.validate_npu_device(device)
        if dev_type == "cuda":
            return self.validate_cuda_device(device)
        raise ValueError(
            f"Runtime hardware validation is unsupported for device type {dev_type!r}; "
            "supply an independently verified observation to validate_device()"
        )


def hardware_for_analysis(
    recorded: dict[str, Any], path: str | Path | None
) -> HardwareProfile:
    profile = HardwareProfile(**recorded)
    if profile.schema_version == 1 and profile.selection is None:
        profile = profile.validate_device({})
    if path is not None:
        selected = HardwareProfile.from_file(path)
        if profile != selected:
            raise ValueError("Offline hardware selection differs from the capture")
        if (
            profile.input_snapshot is not None
            and profile.input_snapshot["sha256"] != selected.input_snapshot["sha256"]
        ):
            raise ValueError("Offline hardware input SHA256 differs from the capture")
        if profile.input_snapshot is None:
            profile = replace(selected, selection=profile.selection)
    return profile


@dataclass(frozen=True)
class ScopeTiming:
    trace_label: str
    start_timestamp: int
    end_timestamp: int
    gpu_duration_ns: float
    unavailable_reason: str | None = None
    pdl_wait_ns: float = 0.0
    exclusive_gpu_duration_ns: float | None = None
    concurrent_overlap_ns: float = 0.0
    observer_overhead_ns: float = 0.0
    gpu_events: tuple[dict[str, Any], ...] = ()
    attribution_granularity: str = "op_and_layer"
    hardware_pmu: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.start_timestamp < 0 or self.end_timestamp < self.start_timestamp:
            raise ValueError("Invalid native scope timestamps")


def _merge_intervals(
    intervals: list[tuple[int | float, int | float]],
) -> list[tuple[int | float, int | float]]:
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    ordered = sorted(valid)
    merged: list[tuple[int | float, int | float]] = [ordered[0]]
    for s, e in ordered[1:]:
        lo, hi = merged[-1]
        if s <= hi:
            if e > hi:
                merged[-1] = (lo, e)
        else:
            merged.append((s, e))
    return merged


def subtract_observer_overhead_ns(
    model_intervals: list[tuple[float, float]],
    observer_intervals: list[tuple[float, float]],
    span_start: float,
    span_end: float,
) -> float:
    """Return observer GPU time inside [span_start, span_end] not overlapped by model work."""
    if not observer_intervals or span_end <= span_start:
        return 0.0
    clipped_obs = [
        (max(s, span_start), min(e, span_end))
        for s, e in observer_intervals
        if e > span_start and s < span_end
    ]
    obs_merged = _merge_intervals(clipped_obs)
    if not obs_merged:
        return 0.0
    mod_merged = _merge_intervals(model_intervals)
    if not mod_merged:
        return float(sum(e - s for s, e in obs_merged))
    obs_only = 0.0
    j = 0
    for os_, oe in obs_merged:
        cur = os_
        while j < len(mod_merged) and mod_merged[j][1] <= cur:
            j += 1
        k = j
        while k < len(mod_merged) and mod_merged[k][0] < oe:
            ms, me = mod_merged[k]
            if ms > cur:
                obs_only += ms - cur
            cur = max(cur, me)
            if cur >= oe:
                break
            k += 1
        if cur < oe:
            obs_only += oe - cur
    return obs_only


def compute_pdl_event_attribution(
    gpu_events: list[dict[str, Any]],
) -> dict[int, tuple[float, float]]:
    """Detect Hopper PDL same-stream overlap and compute (pdl_wait_ns, exclusive_ns) per event."""
    by_stream: dict[tuple[Any, Any], list[dict[str, Any]]] = defaultdict(list)
    for ev in gpu_events:
        by_stream[(ev["device"], ev["stream"])].append(ev)
    out: dict[int, tuple[float, float]] = {}
    for evs in by_stream.values():
        evs.sort(key=lambda e: (e["start_ns"], e["end_ns"]))
        prev_end: int | float | None = None
        for ev in evs:
            s, e = ev["start_ns"], ev["end_ns"]
            if prev_end is not None and s < prev_end:
                pdl_wait = float(max(0, min(e, prev_end) - s))
                exclusive = float(max(0, e - max(s, prev_end)))
            else:
                pdl_wait = 0.0
                exclusive = float(max(0, e - s))
            out[id(ev)] = (pdl_wait, exclusive)
            prev_end = e if prev_end is None else max(prev_end, e)
    return out


def compute_concurrent_overlap_ns(gpu_events: list[dict[str, Any]]) -> float:
    """Compute multi-stream concurrent overlap = sum(per-stream busy) - union(all busy)."""
    if len(gpu_events) < 2:
        return 0.0
    by_stream: dict[tuple[Any, Any], list[tuple[int | float, int | float]]] = (
        defaultdict(list)
    )
    all_ivs: list[tuple[int | float, int | float]] = []
    for ev in gpu_events:
        iv = (ev["start_ns"], ev["end_ns"])
        if iv[1] > iv[0]:
            by_stream[(ev["device"], ev["stream"])].append(iv)
            all_ivs.append(iv)
    if len(by_stream) <= 1:
        return 0.0
    per_stream_sum = sum(
        sum(e - s for s, e in _merge_intervals(ivs)) for ivs in by_stream.values()
    )
    union_active = sum(e - s for s, e in _merge_intervals(all_ivs))
    return float(max(0, per_stream_sum - union_active))


MOE_SUBSTAGE_NAMES = (
    "gemm",
    "quant",
    "prefix_sum",
    "activation",
    "expand",
    "finalize",
    "other",
)

_MOE_STAGE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "activation",
        (
            "swiglu",
            "silu_and_mul",
            "geglu",
            "act_and_mul",
            "doactivationkernel",
            "activation_kernel",
            "gated_act",
            "moe_act",
        ),
    ),
    (
        "finalize",
        (
            "finalize",
            "unpermute",
            "moe_sum",
            "moe_reduce",
            "combine_tokens",
            "weighted_sum",
        ),
    ),
    (
        "expand",
        (
            "expand",
            "permute",
            "scatter_tokens",
            "gather_tokens",
            "moe_gather",
            "moe_scatter",
        ),
    ),
    (
        "prefix_sum",
        (
            "prefix_sum",
            "cumsum",
            "devicescan",
            "deviceradixsort",
            "radix_sort",
            "compute_strides",
            "computestrides",
            "expert_offset",
            "expertoffset",
            "moe_align",
            "sort_indices",
            "count_and_sort",
            "histogram",
            "compute_total_rows",
            "build_expert_maps",
            "init_expert_offsets",
        ),
    ),
)

_MOE_QUANT_PATTERNS = (
    "scale_1x128",
    "1x128",
    "quantize",
    "per_token_group_quant",
    "group_quant",
    "act_quant",
    "fp8_quant",
    "block_quant",
    "cvt_fp8",
    "cast_fp8",
    "dequant",
    "mxfp8_quant",
)

_MOE_GEMM_PATTERNS = (
    "gemm",
    "wgmma",
    "nvjet",
    "cublas",
    "cutlass::device_kernel",
    "cutlass_80_",
    "cutlass_90_",
    "grouped_mm",
    "bmm",
)


def classify_moe_kernel_substage(name: str) -> str:
    """Classify a CUDA kernel name launched inside moe.experts into a sub-stage."""
    lower = name.lower()
    is_gemm = any(tok in lower for tok in _MOE_GEMM_PATTERNS)
    if is_gemm:
        return "gemm"
    for stage, tokens in _MOE_STAGE_PATTERNS:
        if any(tok in lower for tok in tokens):
            return stage
    if any(tok in lower for tok in _MOE_QUANT_PATTERNS):
        return "quant"
    return "other"


def _dtype_elem_bytes(dtype: str | None) -> int | None:
    return {
        "torch.float32": 4,
        "torch.bfloat16": 2,
        "torch.float16": 2,
        "torch.float8_e4m3fn": 1,
        "torch.float8_e4m3fnuz": 1,
        "torch.uint8": 1,
    }.get(dtype)


def analyze_moe_substages(
    op_record: dict[str, Any],
    row: dict[str, Any],
    gpu_events: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    hardware: HardwareProfile,
) -> dict[str, Any]:
    """Offline sub-stage classification and intermediate HBM diagnostics for moe.experts."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in gpu_events:
        grouped[classify_moe_kernel_substage(ev["name"])].append(ev)

    op_dur_ns = row.get("gpu_duration_ns")
    substages: dict[str, Any] = {}
    stage_durs: dict[str, float] = {}
    for stage in MOE_SUBSTAGE_NAMES:
        evs = grouped.get(stage)
        if not evs:
            continue
        merged = _merge_intervals([(ev["start_ns"], ev["end_ns"]) for ev in evs])
        dur_ns = float(sum(e - s for s, e in merged))
        stage_durs[stage] = dur_ns
        substages[stage] = {
            "gpu_duration_ns": dur_ns,
            "kernel_count": len(evs),
            "fraction_of_op_gpu_duration": (
                dur_ns / op_dur_ns if _positive(op_dur_ns) else None
            ),
        }

    gemm_dur_ns = stage_durs.get("gemm", 0.0)
    mfu_total = row.get("mfu_total")
    if gemm_dur_ns > 0 and mfu_total is not None and _positive(op_dur_ns):
        gemm_only_mfu: float | None = mfu_total * (op_dur_ns / gemm_dur_ns)
    else:
        gemm_only_mfu = None
    substages["gemm_only_mfu"] = gemm_only_mfu

    # Estimate intermediate HBM round-trips for multi-stage grouped MoE pipelines
    # (e.g., FlashInfer CUTLASS FP8 where expand/quant/swiglu/finalize materialize
    # intermediate buffers in HBM).
    sa = op_record.get("scalar_args") or {}
    inputs = op_record.get("inputs") or {}
    hidden = sa.get("self.hidden_size", sa.get("hidden_dim"))
    useful_inter = sa.get(
        "self.profile_useful_intermediate_size", sa.get("useful_intermediate")
    )
    weight_format = sa.get("self._quant_kind", sa.get("weight_format"))
    x_desc = inputs.get("hidden_states") or {}
    act_elem_bytes = _dtype_elem_bytes(
        x_desc.get("dtype")
        if isinstance(x_desc, dict)
        else getattr(x_desc, "dtype", None)
    )
    useful_flops = row.get("useful_flops")
    intermediate_hbm_bytes: int | None = None
    if (
        _positive_int(hidden)
        and _positive_int(useful_inter)
        and _positive_int(act_elem_bytes)
        and integer(useful_flops, minimum=0)
    ):
        denom = 6 * hidden * useful_inter
        if denom > 0 and useful_flops % denom == 0:
            a_local = useful_flops // denom
            inter_bytes = 0
            is_fp8 = weight_format == "fp8"
            if "expand" in grouped:
                # Expanded/permuted input rows [A_local, hidden] written and read.
                inter_bytes += 2 * a_local * hidden * act_elem_bytes
            if "quant" in grouped and is_fp8:
                # Quantized FP8 input [A_local, hidden] + 1x128 FP32 scales written and read.
                inter_bytes += 2 * a_local * (hidden + ((hidden + 127) // 128) * 4)
            if "activation" in grouped or len(grouped.get("gemm", ())) >= 2:
                # GEMM1 (gate+up) output [A_local, 2 * intermediate] written and read.
                inter_bytes += 2 * a_local * (2 * useful_inter) * act_elem_bytes
            if "activation" in grouped:
                if is_fp8 and "quant" in grouped:
                    if len(grouped["quant"]) >= 2:
                        # Separate SwiGLU BF16 output + second FP8 quant round-trip.
                        inter_bytes += 2 * a_local * useful_inter * act_elem_bytes
                    inter_bytes += (
                        2 * a_local * (useful_inter + ((useful_inter + 127) // 128) * 4)
                    )
                else:
                    inter_bytes += 2 * a_local * useful_inter * act_elem_bytes
            if "finalize" in grouped:
                # GEMM2 (down) output [A_local, hidden] written and read by finalize.
                inter_bytes += 2 * a_local * hidden * act_elem_bytes
            intermediate_hbm_bytes = inter_bytes

    substages["intermediate_hbm_bytes"] = intermediate_hbm_bytes
    base_hbm = row.get("estimated_hbm_bytes")
    if (
        base_hbm is not None
        and intermediate_hbm_bytes is not None
        and hardware.hbm_bytes_per_second is not None
        and _positive(op_dur_ns)
    ):
        total_bytes = base_hbm + intermediate_hbm_bytes
        substages["total_estimated_mbu"] = (
            total_bytes / (op_dur_ns * 1e-9)
        ) / hardware.hbm_bytes_per_second
    else:
        substages["total_estimated_mbu"] = None
    return substages


def _bus_metrics(
    costs: list[dict[str, Any]], op_count: int, duration_ns: float
) -> dict[str, Any]:
    traffic = [
        CollectiveTraffic(**c["communication"])
        for c in costs
        if c.get("communication") is not None
    ]
    prefix = "comm_unavailable_reason: "
    unmodeled = {
        t[len(prefix) :]
        for c in costs
        for t in c.get("assumptions", ())
        if t.startswith(prefix) and len(t) > len(prefix)
    }
    result: dict[str, Any] = {
        "comm_unavailable_reason": "; ".join(sorted(unmodeled)) or None,
        "collective_count": len(traffic),
        "communication_collectives": [i.collective for i in traffic],
        "communication_group": None,
        "communication_world_size": None,
        "collective_total_bytes": None,
        "bus_bytes": None,
        "algbw_bytes_per_second": None,
        "busbw_bytes_per_second": None,
        "busbw_missing_reason": None,
        "busbw_definition": "nccl_tests_normalized_bytes_over_scope_window",
    }
    if len(costs) != op_count:
        result["busbw_missing_reason"] = "incomplete cost coverage"
    elif not traffic:
        result["busbw_missing_reason"] = "no recorded collective traffic"
    elif len({(i.group, i.world_size) for i in traffic}) != 1:
        result["busbw_missing_reason"] = (
            "mixed communication groups; no aggregate busbw"
        )
    else:
        payload = sum(i.total_bytes for i in traffic)
        bus = sum(i.bus_bytes for i in traffic)
        result.update(
            communication_group=traffic[0].group,
            communication_world_size=traffic[0].world_size,
            collective_total_bytes=payload,
            bus_bytes=bus,
        )
        if not math.isfinite(duration_ns) or duration_ns <= 0:
            result["busbw_missing_reason"] = "positive finite GPU duration unavailable"
        else:
            seconds = duration_ns * 1e-9
            result["algbw_bytes_per_second"] = payload / seconds
            result["busbw_bytes_per_second"] = bus / seconds
    return result


def scope_metrics(
    entries: list[dict[str, Any]],
    duration_ns: float,
    hardware: HardwareProfile,
    *,
    scope_kind: str | None = None,
    communication_observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize one GPU span. Only Op observations can establish a route."""
    costs = [e["cost"] for e in entries if e["cost"] is not None]
    result: dict[str, Any] = {
        "op_count": len(entries),
        "covered_op_count": len(costs),
        "useful_flops": None,
        "useful_flops_per_second": None,
        "estimated_hbm_bytes": None,
        "estimated_hbm_bytes_per_second": None,
        "recorded_host_mapped_read_bytes": None,
        "no_model_float_compute": None,
        "mfu": None,
        "mfu_total": None,
        "mfu_total_known": None,
        "mfu_total_missing_reason": None,
        "mfu_total_definition": "sum(useful_flops[compute_type]/peak_flops_per_second[compute_type])/selected_gpu_duration_seconds",
        "mfu_by_compute_type": {},
        "estimated_mbu": None,
        "mfu_missing_reason": None,
        "mbu_missing_reason": None,
        **_bus_metrics(costs, len(entries), duration_ns),
    }
    result.update(
        _communication_utilization(
            result, hardware, scope_kind, communication_observation
        )
    )
    reason = None
    if not entries:
        reason = "no opted-in operations"
    elif len(costs) != len(entries):
        reason = "incomplete cost coverage: " + "; ".join(
            sorted({e["missing_reason"] for e in entries if e["cost"] is None})
        )
    elif not math.isfinite(duration_ns) or duration_ns <= 0:
        reason = "positive finite GPU duration unavailable"
    elif any(
        v is not None and (not math.isfinite(v) or v < 0)
        for c in costs
        for v in (c["useful_flops"], c["estimated_hbm_bytes"])
    ):
        reason = "costs must be finite and nonnegative"
    if reason is not None:
        result["mfu_missing_reason"] = result["mbu_missing_reason"] = result[
            "mfu_total_missing_reason"
        ] = reason
        return result

    seconds = duration_ns * 1e-9
    result["recorded_host_mapped_read_bytes"] = sum(
        c.get("host_mapped_read_bytes") or 0 for c in costs
    )
    result["useful_flops"] = sum(c["useful_flops"] for c in costs)
    result["useful_flops_per_second"] = result["useful_flops"] / seconds
    flops: dict[str, int] = {}
    unresolved = []
    for cost in costs:
        components = cost.get("compute_components")
        components = (cost,) if components is None else components
        if (
            not all(integer(i.get("useful_flops")) for i in components)
            or sum(i["useful_flops"] for i in components) != cost["useful_flops"]
        ):
            result["mfu_missing_reason"] = result["mfu_total_missing_reason"] = (
                "invalid compute component partition"
            )
            return result
        for item in components:
            amount, ct = item["useful_flops"], item.get("compute_type")
            if not amount:
                continue
            if ct is None:
                unresolved.append(
                    item.get("missing_reason")
                    or "positive FLOPs have no proven compute type"
                )
            else:
                flops[ct] = flops.get(ct, 0) + amount
    for ct, amount in flops.items():
        peak = hardware.compute_flops_per_second.get(ct)
        if peak is None:
            unresolved.append(f"peak unavailable for {ct}")
        else:
            result["mfu_by_compute_type"][ct] = amount / (peak * seconds)
    result["no_model_float_compute"] = result["useful_flops"] == 0
    result["mfu_total_known"] = sum(result["mfu_by_compute_type"].values())
    if unresolved:
        result["mfu_missing_reason"] = result["mfu_total_missing_reason"] = "; ".join(
            sorted(set(unresolved))
        )
    else:
        result["mfu"] = result["mfu_total"] = result["mfu_total_known"]

    def _is_comm_only_no_hbm(cost: dict[str, Any]) -> bool:
        return (
            cost.get("communication") is not None
            and cost.get("useful_flops") == 0
            and cost.get("estimated_hbm_bytes") is None
        )

    hbm_costs = (
        [c for c in costs if not _is_comm_only_no_hbm(c)]
        if scope_kind == "layer"
        else costs
    )
    if not hbm_costs:
        result["mbu_missing_reason"] = (
            "communication op evaluated by communication bandwidth, not HBM MBU"
            if all(_is_comm_only_no_hbm(c) for c in costs)
            else "HBM traffic estimate unavailable"
        )
    elif any(c["estimated_hbm_bytes"] is None for c in hbm_costs):
        result["mbu_missing_reason"] = (
            "communication op evaluated by communication bandwidth, not HBM MBU"
            if scope_kind == "op" and len(costs) == 1 and _is_comm_only_no_hbm(costs[0])
            else "HBM traffic estimate unavailable"
        )
    else:
        total = sum(c["estimated_hbm_bytes"] for c in hbm_costs)
        rate = total / seconds
        result.update(estimated_hbm_bytes=total, estimated_hbm_bytes_per_second=rate)
        if hardware.hbm_bytes_per_second is None:
            result["mbu_missing_reason"] = "HBM bandwidth peak unavailable"
        else:
            result["estimated_mbu"] = rate / hardware.hbm_bytes_per_second

    if any(
        c.get("compute_components") is not None and len(c["compute_components"]) > 1
        for c in costs
    ):
        ideal_by_res: dict[str, float] = {}
        for ct, amount in flops.items():
            peak = hardware.compute_flops_per_second.get(ct)
            if amount > 0 and peak is not None:
                ideal_by_res[ct] = (amount / peak) * 1e9
        if (
            result["estimated_hbm_bytes"] is not None
            and hardware.hbm_bytes_per_second is not None
        ):
            ideal_by_res["hbm"] = (
                result["estimated_hbm_bytes"] / hardware.hbm_bytes_per_second
            ) * 1e9
        bottleneck: str | None = None
        roofline_eff: float | None = None
        if not unresolved and ideal_by_res and max(ideal_by_res.values()) > 0:
            max_ideal = max(ideal_by_res.values())
            bottleneck = "+".join(
                k
                for k, v in ideal_by_res.items()
                if math.isclose(v, max_ideal, rel_tol=1e-12)
            )
            roofline_eff = max_ideal / duration_ns
        result["ideal_time_ns_by_resource"] = ideal_by_res
        result["bottleneck_resource"] = bottleneck
        result["roofline_efficiency"] = roofline_eff
    return result


def _nvlink_capacity_missing_reason(
    capacity: dict[str, Any], obs: dict[str, Any], size: int
) -> str | None:
    link_count = capacity["active_link_count"]
    exact_fields: list[tuple[str, str, Any]] = [
        ("active link count", "comm_rank_active_link_counts", link_count)
    ]
    rate_fields: list[str] = ["comm_rank_min_link_rate_bytes_per_second"]
    board = capacity.get("nvlink_board")
    if board is None:
        exact_fields.append(
            ("link version", "comm_rank_link_versions", capacity["link_version"])
        )
    else:
        exact_fields.extend(
            (
                (
                    "GPU PCI device ID",
                    "comm_rank_pci_device_ids",
                    board["pci_device_id"],
                ),
                (
                    "GPU PCI subsystem ID",
                    "comm_rank_pci_subsystem_ids",
                    board["pci_subsystem_id"],
                ),
                ("full GPU device", "comm_rank_full_devices", True),
            )
        )
        switches = obs.get("comm_switch_pci_addresses")
        if (
            not isinstance(switches, (list, tuple))
            or len(switches) != board["switch_count"]
            or any(
                not isinstance(a, str) or _PCI_RE.fullmatch(a.lower()) is None
                for a in switches
            )
            or len({a.lower() for a in switches}) != len(switches)
        ):
            return "observed NVLink switch endpoints do not match capacity"
        rate_fields.append("comm_rank_max_link_rate_bytes_per_second")

    for label, key, expected in exact_fields:
        vals = obs.get(key)
        if not _rank_vector(vals, size) or any(
            type(v) is not type(expected) or v != expected for v in vals
        ):
            return f"observed rank NVLink {label} does not match capacity"
    req_rate = capacity["required_link_rate_bytes_per_second"]
    for key in rate_fields:
        rates = obs.get(key)
        if not _rank_vector(rates, size) or any(
            not _positive(r) or not math.isclose(r, req_rate, rel_tol=1e-6)
            for r in rates
        ):
            return "observed rank NVLink rates do not match required full-rate state"
    return None


def _directional_metrics(metrics, capacity, tx, rx, tx_rate, rx_rate):
    peak = capacity["bytes_per_second"]
    for direction, amount, rate in (("tx", tx, tx_rate), ("rx", rx, rx_rate)):
        p = f"estimated_comm_{direction}_"
        metrics[p + "payload_bytes"] = amount
        metrics[p + "payload_bytes_per_second"] = rate
        metrics[p + "capacity_bytes_per_second"] = peak
        metrics[p + "utilization"] = rate / peak
    metrics.update(
        communication_capacity=capacity,
        communication_bottleneck_direction=(
            "tx_and_rx" if tx == rx else "tx" if tx > rx else "rx"
        ),
        estimated_comm_utilization=max(tx_rate, rx_rate) / peak,
    )


def _communication_utilization(
    metrics: dict[str, Any],
    hardware: HardwareProfile,
    scope_kind: str | None,
    obs: dict[str, Any] | None,
) -> dict[str, Any]:
    """Match the selected route's traffic model to a directional reference."""
    result: dict[str, Any] = {
        "estimated_comm_utilization": None,
        "estimated_comm_utilization_missing_reason": None,
        "estimated_comm_utilization_warning": None,
        "estimated_comm_utilization_definition": "max(modeled_tx_payload_rate, modeled_remote_rx_payload_rate) / matching_per_rank_one_direction_capacity; whole_Op_GPU_span; excludes unmodeled wire/protocol overhead; not physical saturation",
        "estimated_comm_reference_efficiency": None,
        "estimated_comm_reference_efficiency_definition": "nccl_tests_normalized_busbw / matching_one_direction_reference; not directional payload utilization",
        "estimated_comm_reference_efficiency_warning": None,
        "communication_payload_model": None,
        **dict.fromkeys(_DIRECTIONAL_BYTES + _DIRECTIONAL_RATES),
        "communication_bottleneck_direction": None,
        "communication_capacity": None,
        "communication_observation": obs,
    }

    def unavailable(reason: str) -> dict[str, Any]:
        result["estimated_comm_utilization_missing_reason"] = reason
        return result

    for cond, reason in (
        (
            scope_kind != "op",
            "directional payloads for all member operations are required",
        ),
        (
            metrics["op_count"] != 1,
            "communication utilization requires exactly one Op cost entry",
        ),
        (metrics["busbw_missing_reason"] is not None, metrics["busbw_missing_reason"]),
        (
            metrics["communication_world_size"] == 1,
            "single-rank collective has no inter-rank bandwidth denominator",
        ),
        (
            not hardware.communication_capacities,
            "no sourced communication capacity in selected hardware profile",
        ),
        (
            not isinstance(obs, dict),
            "selected communication route and placement evidence unavailable",
        ),
    ):
        if cond:
            return unavailable(reason)
    for key in ("group", *_ROUTE):
        if not _communication_text(obs.get(f"comm_{key}")):
            return unavailable(f"communication evidence unavailable: comm_{key}")

    size = metrics["communication_world_size"]
    ranks, hosts, devices, rank = (
        obs.get("comm_ranks"),
        obs.get("comm_rank_hosts"),
        obs.get("comm_rank_device_uuids"),
        obs.get("comm_rank"),
    )
    if (
        obs["comm_group"] != metrics["communication_group"]
        or not integer(obs.get("comm_world_size"))
        or obs["comm_world_size"] != size
        or not _rank_vector(ranks, size)
        or not all(map(integer, ranks))
        or len(set(ranks)) != size
        or type(rank) is not int
        or rank not in ranks
    ):
        return unavailable("communication group/rank identity does not match cost")
    if "ranks" in obs and (
        not isinstance(obs["ranks"], (tuple, list))
        or tuple(obs["ranks"]) != tuple(ranks)
    ):
        return unavailable(
            "communication evidence ranks differ from recorded collective ranks"
        )
    for name, values in (("hosts", hosts), ("device UUIDs", devices)):
        if not _rank_vector(values, size) or any(
            not _communication_text(i) for i in values
        ):
            return unavailable(f"ordered communication rank {name} unavailable")
    norm_devs = [d.removeprefix("GPU-").lower() for d in devices]
    if len(set(zip(hosts, norm_devs, strict=True))) != size:
        return unavailable("communication ranks do not map to distinct devices")
    sel_uuid = (hardware.selection or {}).get("observed", {}).get("uuid")
    if (
        sel_uuid is not None
        and norm_devs[ranks.index(rank)] != sel_uuid.removeprefix("GPU-").lower()
    ):
        return unavailable("communication rank device differs from selected hardware")
    if obs.get("comm_placement") != (
        "single_node" if len(set(hosts)) == 1 else "multi_node"
    ):
        return unavailable("communication placement disagrees with ordered rank hosts")

    twoshot = obs.get("comm_normalization") == _TWO_SHOT
    if twoshot and obs.get("comm_algorithm") != "twoshot":
        return unavailable("MNNVL two-shot normalization requires twoshot algorithm")

    match_fields = (
        "scope",
        "direction",
        "placement",
        "world_size",
        *(k for k in _ROUTE if k != "algorithm"),
    )
    ref_contract = (
        ("oneshot", _ONE_SHOT)
        if twoshot
        else (obs.get("comm_algorithm"), obs.get("comm_normalization"))
    )
    matches = [
        cap
        for cap in hardware.communication_capacities
        if (cap["algorithm"], cap["normalization"]) == ref_contract
        and all(obs.get(f"comm_{k}") == cap[k] for k in match_fields)
    ]
    if len(matches) != 1:
        return unavailable(
            "selected route/scope/direction/topology does not uniquely match a sourced communication capacity"
        )
    capacity = matches[0]
    if twoshot:
        capacity = {
            **capacity,
            "id": f"{capacity['id']}/two-shot-endpoint-reference",
            "algorithm": "twoshot",
            "normalization": _TWO_SHOT,
            "endpoint_reference_profile_entry_id": capacity["id"],
            "normalization_reason": "reviewed two-shot peer-unicast scatter and reduced multicast payloads divided by the whole Op GPU span",
        }
    result["communication_capacity"] = capacity
    if capacity["published_scope"] == "per_link":
        if reason := _nvlink_capacity_missing_reason(capacity, obs, size):
            return unavailable(reason)
    if capacity["normalization"] == "nccl_tests_bus_bytes":
        value = metrics["busbw_bytes_per_second"] / capacity["bytes_per_second"]
        if not math.isfinite(value) or value < 0:
            return unavailable(
                "communication reference efficiency is not finite and nonnegative"
            )
        result["estimated_comm_reference_efficiency"] = value
        if value > 1:
            result["estimated_comm_reference_efficiency_warning"] = (
                "equivalent bus bandwidth exceeds reference capacity; not physical directional utilization"
            )
        return unavailable(
            "only NCCL-equivalent reference efficiency is available; selected route has no reviewed directional payload model"
        )

    if capacity["normalization"] in (_LAMPORT_A2A, _NCCL_A2A):
        is_nccl = capacity["normalization"] == _NCCL_A2A
        expected_addr = (
            "nvlink_peer_unicast_sendrecv" if is_nccl else "nvlink_peer_unicast_lamport"
        )
        expected_ws = "nccl" if is_nccl else "symm_mem"
        if (
            obs.get("comm_payload_model") != capacity["normalization"]
            or obs.get("comm_addressing") != expected_addr
            or obs.get("comm_workspace") != expected_ws
            or metrics["communication_collectives"] != ["all_to_all"]
        ):
            return unavailable(
                "selected all-to-all directional payload contract is incomplete or differs from collective cost"
            )
        remote_bytes = metrics["bus_bytes"]
        remote_rate = metrics["busbw_bytes_per_second"]
        if not _positive(remote_bytes) or not _positive(remote_rate):
            return unavailable("all-to-all payload traffic unavailable")
        result["communication_payload_model"] = (
            {
                "id": _NCCL_A2A,
                "tx_definition": "(P-1)/P * S remote useful payload bytes sent to peer ranks via NCCL NVLink SendRecv",
                "rx_definition": "(P-1)/P * S remote useful payload bytes received from peer ranks via NCCL NVLink SendRecv",
                "unmodeled": [
                    "cross-rank arrival skew / barrier wait",
                    "NCCL channel control headers",
                ],
                "source": "nccl_all_to_all",
            }
            if is_nccl
            else {
                "id": _LAMPORT_A2A,
                "tx_definition": "(P-1)/P * S remote useful payload bytes sent to peer ranks via NVLink P2P",
                "rx_definition": "(P-1)/P * S remote useful payload bytes received from peer ranks via NVLink P2P",
                "unmodeled": [
                    "64-bit Lamport packet framing (32-bit epoch per 32-bit payload, 2x physical wire bytes)",
                    "epoch polling and protocol control traffic",
                ],
                "source": "tokenspeed_lamport_a2a",
            }
        )
        _directional_metrics(
            result,
            capacity,
            remote_bytes,
            remote_bytes,
            remote_rate,
            remote_rate,
        )
        value = result["estimated_comm_utilization"]
        if not math.isfinite(value) or value < 0:
            result["estimated_comm_utilization"] = None
            return unavailable(
                "communication utilization ratio is not finite and nonnegative"
            )
        if value > 1:
            result["estimated_comm_utilization_warning"] = _EXCEEDED_CAP_WARN
        return result

    payload = obs.get("comm_payload_bytes")
    if (
        obs.get("comm_payload_model") != capacity["normalization"]
        or obs.get("comm_addressing")
        != ("nvlink_peer_unicast_then_nvls_multicast" if twoshot else "nvls_multicast")
        or obs.get("comm_allocator_backend") != "CUDA"
        or type(obs.get("comm_pattern")) is not int
        or obs["comm_pattern"] not in (0, 1)
        or obs.get("comm_use_oneshot") is not (not twoshot)
        or obs.get("comm_workspace") != "mnnvl"
        or type(obs.get("comm_payload_element_size")) is not int
        or obs["comm_payload_element_size"] != 2
        or not _positive_int(payload)
        or payload != metrics["collective_total_bytes"]
        or payload % 16
        or metrics["communication_collectives"] != ["all_reduce_sum"]
    ):
        return unavailable(
            f"selected MNNVL {'two-shot' if twoshot else 'one-shot'} directional payload contract is incomplete or differs from collective cost"
        )
    if twoshot:
        tokens, row_bytes = (
            obs.get("comm_payload_tokens"),
            obs.get("comm_payload_bytes_per_token"),
        )
        if (
            not _positive_int(tokens)
            or not _positive_int(row_bytes)
            or row_bytes % 16
            or tokens * row_bytes != payload
        ):
            return unavailable("MNNVL two-shot payload geometry unavailable")
        owned = (tokens + size - 1 - ranks.index(rank)) // size
        scatter_tx, scatter_rx = (
            (tokens - owned) * row_bytes,
            (size - 1) * owned * row_bytes,
        )
        multicast_tx, multicast_rx = owned * row_bytes, (tokens - owned) * row_bytes
        rx_payload = scatter_rx + multicast_rx
        model_details = {
            "tx_definition": "remote owner scatter plus one multicast injection per owned reduced token",
            "rx_definition": "peer contributions to owned tokens plus multicast deliveries for nonowned tokens",
            "owned_tokens": owned,
            "scatter_tx_payload_bytes": scatter_tx,
            "scatter_rx_payload_bytes": scatter_rx,
            "multicast_tx_payload_bytes": multicast_tx,
            "multicast_rx_payload_bytes": multicast_rx,
        }
    else:
        rx_payload = (size - 1) * payload
        model_details = {
            "tx_definition": "one complete S-byte input stored once to the NVLS multicast mapping",
            "rx_definition": "(P-1)*S useful bytes from the other ranks delivered to this rank's local replica",
        }
    tx_rate = metrics["algbw_bytes_per_second"]
    result["communication_payload_model"] = {
        "id": capacity["normalization"],
        **model_details,
        "unmodeled": [
            "self-replica physical switch loopback",
            "packet/encoding overhead",
            "retries and protocol control traffic",
        ],
        "local_only": [
            "Lamport polling of local replicas",
            "buffer_flags and dirty-buffer clear",
            "local register reduction and fused epilogue",
        ],
        "source": obs.get("comm_payload_model_source")
        or "trtllm_mnnvl_allreduce_fusion",
    }
    _directional_metrics(
        result, capacity, payload, rx_payload, tx_rate, tx_rate * (rx_payload / payload)
    )
    value = result["estimated_comm_utilization"]
    if not math.isfinite(value) or value < 0:
        result["estimated_comm_utilization"] = None
        return unavailable(
            "communication utilization ratio is not finite and nonnegative"
        )
    if value > 1:
        result["estimated_comm_utilization_warning"] = _EXCEEDED_CAP_WARN
    return result


def _aggregate_communication(metrics, members, duration_ns):
    traffic = [op for op in members if op["collective_count"]]
    if (
        not traffic
        or metrics["busbw_missing_reason"]
        or metrics["comm_unavailable_reason"]
    ):
        return
    first = traffic[0]
    if any(
        op["estimated_comm_utilization"] is None
        or op["communication_capacity"] != first["communication_capacity"]
        or tuple(op["communication_observation"]["comm_ranks"])
        != tuple(first["communication_observation"]["comm_ranks"])
        for op in traffic
    ):
        return
    tx = sum(op["estimated_comm_tx_payload_bytes"] for op in traffic)
    rx = sum(op["estimated_comm_rx_payload_bytes"] for op in traffic)
    seconds = duration_ns * 1e-9
    _directional_metrics(
        metrics, first["communication_capacity"], tx, rx, tx / seconds, rx / seconds
    )
    metrics.update(
        estimated_comm_utilization_missing_reason=None,
        estimated_comm_utilization_definition="max(sum(TX),sum(RX)) / per-rank one-way capacity / scope GPU duration",
    )
    if metrics["estimated_comm_utilization"] > 1:
        metrics["estimated_comm_utilization_warning"] = _EXCEEDED_CAP_WARN


def _gpu_duration_label(duration_ns) -> str:
    return f"GPU={duration_ns / 1000:.5g}us" if _positive(duration_ns) else "GPU=N/A"


def _communication_details(metrics: dict[str, Any]) -> str:
    parts = []
    if metrics.get("comm_unavailable_reason"):
        parts.append(f"Comm=N/A: {metrics['comm_unavailable_reason']}")
        if not metrics.get("collective_count"):
            return " | ".join(parts)
    parts.extend(communication_rates(metrics, directional=False))
    if metrics.get("collective_count"):
        parts.append("comm BW denominator=whole Op GPU span")
    if metrics.get("communication_bottleneck_direction"):
        parts.append(
            f"modeled payload direction={metrics['communication_bottleneck_direction']}"
        )
    parts.extend(communication_diagnostics(metrics, native=False))
    return " | ".join(parts)


def communication_label(metrics: dict[str, Any]) -> str:
    label, details = (
        communication_utilization_label(metrics),
        _communication_details(metrics),
    )
    return f"{label} | {details}" if details else label


def invalidate_metrics(metrics: dict, reason: str, *, partial: bool) -> None:
    if partial:
        for key in ("mfu", "mfu_total", "estimated_mbu"):
            if metrics.get(key) is not None:
                metrics[f"{key}_known"] = metrics[key]
    else:
        metrics.update(
            useful_flops_per_second=None,
            estimated_hbm_bytes_per_second=None,
            mfu_total_known=None,
            mfu_by_compute_type={},
        )
    for key in (
        "mfu",
        "mfu_total",
        "estimated_mbu",
        "algbw_bytes_per_second",
        "busbw_bytes_per_second",
        "estimated_comm_utilization",
        "estimated_comm_reference_efficiency",
        *_DIRECTIONAL_RATES,
    ):
        metrics[key] = None
    for key in (
        "mfu_missing_reason",
        "mfu_total_missing_reason",
        "mbu_missing_reason",
        "busbw_missing_reason",
        "estimated_comm_utilization_missing_reason",
    ):
        metrics[key] = (
            f"{metrics[key]}; {reason}" if partial and metrics.get(key) else reason
        )
    metrics["estimated_comm_utilization_warning"] = None
    metrics["estimated_comm_reference_efficiency_warning"] = None
    for opt_key in (
        "exclusive_mfu",
        "exclusive_mbu",
        "bottleneck_resource",
        "roofline_efficiency",
    ):
        if opt_key in metrics:
            metrics[opt_key] = None


def costs_by_label(report: dict) -> dict:
    return {
        op["trace_label"]: entry
        for op, entry in zip(report["ops"], report["analysis"]["ops"], strict=True)
    }


def _percentage(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.2f}%"


def scope_row(kind, record, entries, duration, hardware):
    return {
        "kind": kind,
        "trace_label": record["trace_label"],
        "layer_id": record["layer_id"],
        "occurrence": record["occurrence"],
        "gpu_duration_ns": duration,
        "coverage_scope": "opted_in_registered_calls",
        **scope_metrics(
            entries,
            duration,
            hardware,
            scope_kind=kind,
            communication_observation=(
                record.get("scalar_args") if kind == "op" else None
            ),
        ),
    }


def format_scope_nvtx_label(
    metrics: dict[str, Any],
    *,
    prefix: str,
    duration_ns: float,
    collective_only: bool,
) -> str:
    label = prefix
    comm = metrics["collective_count"] or metrics["comm_unavailable_reason"]
    if comm:
        label += f" | {communication_utilization_label(metrics)} | {_gpu_duration_label(duration_ns)}"
    label += " | "
    if not collective_only:
        label += f"MFU={_percentage(metrics['mfu'])} "
    label += (
        f"Est.MBU(HBM)={_percentage(metrics['estimated_mbu'])} | "
        f"{roofline_label(metrics)}"
    )
    cov = metrics.get("gpu_time_coverage")
    if metrics.get("kind") == "layer" and cov is not None and cov < 0.90:
        label += f" | Cov={100 * cov:.1f}%"
    if comm and metrics.get("kind") == "op":
        label += f" | {_communication_details(metrics)}"
    return label


def _resolve_layer_model_name(record: dict[str, Any], report: dict[str, Any]) -> str:
    explicit = record.get("model_name")
    if isinstance(explicit, str) and explicit:
        return explicit
    parts = record["trace_label"].split(" | ")
    mod_name = parts[1] if len(parts) > 1 else ""
    if mod_name.startswith("draft."):
        return "draft"
    if record.get("layer_id") is None and mod_name:
        return mod_name.split(".", 1)[0]
    model_id = report.get("model_id")
    return str(model_id) if model_id else "model"


def analyze_utilization(
    report: dict[str, Any],
    timings: list[ScopeTiming],
    hardware: HardwareProfile,
    *,
    descendant_ops: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    by_label = {t.trace_label: t for t in timings}
    if len(by_label) != len(timings):
        raise ValueError("Duplicate scope timing")
    records = list(scope_records(report))
    if set(by_label) != {rec["trace_label"] for _, rec in records}:
        raise ValueError("Every recorded op/layer needs exactly one timing")
    op_costs = costs_by_label(report)
    for label, entry in op_costs.items():
        if (reason := by_label[label].unavailable_reason) is not None:
            op_costs[label] = {**entry, "cost": None, "missing_reason": reason}
    rows, op_metrics = [], {}
    for kind, record in records:
        timing = by_label[record["trace_label"]]
        if kind == "op":
            entries = [op_costs[record["trace_label"]]]
        else:
            if descendant_ops is not None and record["trace_label"] in descendant_ops:
                children = [
                    lbl
                    for lbl in descendant_ops[record["trace_label"]]
                    if lbl in op_costs
                ]
            else:
                children = [
                    lbl
                    for lbl in op_costs
                    if timing.start_timestamp <= by_label[lbl].start_timestamp
                    and by_label[lbl].end_timestamp <= timing.end_timestamp
                ]
            entries = [op_costs[lbl] for lbl in children]
        metrics = scope_row(kind, record, entries, timing.gpu_duration_ns, hardware)
        if kind == "layer":
            metrics["model_name"] = _resolve_layer_model_name(record, report)
            metrics["concurrent_overlap_ns"] = timing.concurrent_overlap_ns
            # Layer GPU time coverage gate: measure fraction of layer active GPU time
            # accounted for by registered child ops (prevents misleading low MFU/MBU).
            if timing.gpu_events:
                layer_merged = _merge_intervals(
                    [(ev["start_ns"], ev["end_ns"]) for ev in timing.gpu_events]
                )
                layer_active_ns = float(sum(e - s for s, e in layer_merged))
                child_ivs = [
                    (ev["start_ns"], ev["end_ns"])
                    for lbl in children
                    for ev in by_label[lbl].gpu_events
                ]
                child_merged = _merge_intervals(child_ivs)
                covered_active_ns = float(sum(e - s for s, e in child_merged))
                if layer_active_ns > 0:
                    cov = min(1.0, max(0.0, covered_active_ns / layer_active_ns))
                    metrics["layer_gpu_active_ns"] = layer_active_ns
                    metrics["covered_gpu_time_ns"] = covered_active_ns
                    metrics["gpu_time_coverage"] = cov
                    metrics["coverage_status"] = (
                        "complete" if cov >= 0.90 else "partial"
                    )
                    if cov < 0.90:
                        metrics["coverage_warning"] = (
                            f"op GPU time coverage is {cov * 100:.1f}% (< 90%); "
                            "layer MFU/MBU reflects registered ops only"
                        )
            # Layer-wise dual MBU: algorithmic lower bound (layer_min_mbu) excluding
            # redundant intermediate activation round-trips between consecutive ops,
            # alongside realized op-sum MBU (estimated_mbu) and io_amplification.
            op_sum_hbm = metrics.get("estimated_hbm_bytes")
            if (
                op_sum_hbm is not None
                and op_sum_hbm > 0
                and len(entries) >= 2
                and _positive(timing.gpu_duration_ns)
                and hardware.hbm_bytes_per_second is not None
            ):
                child_costs = [
                    e["cost"]
                    for e in entries
                    if e["cost"] is not None
                    and e["cost"].get("estimated_hbm_bytes") is not None
                ]
                if len(child_costs) >= 2:
                    # Intermediate activation writes from ops 0..N-2 that are consumed by
                    # subsequent ops inside the same layer represent fusible HBM hops (W+R).
                    inter_writes = sum(
                        max(0, int(c.get("logical_write_bytes") or 0))
                        for c in child_costs[:-1]
                    )
                    layer_min_bytes = max(
                        1,
                        op_sum_hbm - min(op_sum_hbm // 2, 2 * inter_writes),
                    )
                    # Floor at sum of pure read excess (weights + KV) across child ops.
                    net_weight_kv = sum(
                        max(
                            0,
                            int(c.get("logical_read_bytes") or 0)
                            - int(c.get("logical_write_bytes") or 0),
                        )
                        for c in child_costs
                    )
                    layer_min_bytes = min(
                        op_sum_hbm, max(layer_min_bytes, net_weight_kv)
                    )
                    metrics["layer_min_hbm_bytes"] = layer_min_bytes
                    metrics["layer_min_mbu"] = (
                        layer_min_bytes / (timing.gpu_duration_ns * 1e-9)
                    ) / hardware.hbm_bytes_per_second
                    metrics["io_amplification"] = (
                        op_sum_hbm / layer_min_bytes if layer_min_bytes > 0 else 1.0
                    )
        if timing.attribution_granularity != "op_and_layer":
            metrics["attribution_granularity"] = timing.attribution_granularity
        if timing.hardware_pmu is not None:
            metrics["hardware_pmu"] = timing.hardware_pmu
        if timing.observer_overhead_ns > 0:
            metrics["observer_overhead_ns"] = timing.observer_overhead_ns
        if kind == "op" and timing.pdl_wait_ns > 0:
            excl_dur = (
                timing.exclusive_gpu_duration_ns
                if timing.exclusive_gpu_duration_ns is not None
                else max(0.0, timing.gpu_duration_ns - timing.pdl_wait_ns)
            )
            metrics["pdl_wait_ns"] = timing.pdl_wait_ns
            metrics["exclusive_gpu_duration_ns"] = excl_dur
            if excl_dur > 0 and _positive(timing.gpu_duration_ns):
                scale = timing.gpu_duration_ns / excl_dur
                metrics["exclusive_mfu"] = (
                    metrics["mfu"] * scale if metrics["mfu"] is not None else None
                )
                metrics["exclusive_mbu"] = (
                    metrics["estimated_mbu"] * scale
                    if metrics["estimated_mbu"] is not None
                    else None
                )
            else:
                metrics["exclusive_mfu"] = None
                metrics["exclusive_mbu"] = None
        if kind == "op":
            op_metrics[record["trace_label"]] = metrics
        elif metrics["collective_count"]:
            _aggregate_communication(
                metrics, [op_metrics[lbl] for lbl in children], timing.gpu_duration_ns
            )
            comm_only_ivs = [
                (ev["start_ns"], ev["end_ns"])
                for lbl in children
                if op_metrics[lbl].get("collective_count")
                and op_metrics[lbl].get("useful_flops") == 0
                for ev in by_label[lbl].gpu_events
            ]
            if comm_only_ivs and _positive(timing.gpu_duration_ns):
                non_comm_ivs = [
                    (ev["start_ns"], ev["end_ns"])
                    for lbl in children
                    if not (
                        op_metrics[lbl].get("collective_count")
                        and op_metrics[lbl].get("useful_flops") == 0
                    )
                    for ev in by_label[lbl].gpu_events
                ]
                comm_merged = _merge_intervals(comm_only_ivs)
                comm_dur_ns = float(sum(e - s for s, e in comm_merged))
                compute_active_ns = float(
                    sum(e - s for s, e in _merge_intervals(non_comm_ivs))
                )
                all_active_ns = float(
                    sum(
                        e - s for s, e in _merge_intervals(non_comm_ivs + comm_only_ivs)
                    )
                )
                comm_exposed_ns = max(0.0, all_active_ns - compute_active_ns)
                metrics["comm_duration_ns"] = comm_dur_ns
                metrics["comm_exposed_ns"] = comm_exposed_ns
                metrics["comm_time_fraction"] = min(
                    1.0, comm_exposed_ns / timing.gpu_duration_ns
                )
                compute_dur_ns = max(0.0, timing.gpu_duration_ns - comm_exposed_ns)
                if compute_dur_ns > 0:
                    scale = timing.gpu_duration_ns / compute_dur_ns
                    if metrics.get("mfu") is not None:
                        metrics["compute_only_mfu"] = metrics["mfu"] * scale
                    if metrics.get("estimated_mbu") is not None:
                        metrics["compute_only_mbu"] = metrics["estimated_mbu"] * scale
        invalid_reason = (
            f"{kind} failed: {record['error']}"
            if record["error"] is not None
            else timing.unavailable_reason
        )
        if invalid_reason is not None:
            invalidate_metrics(metrics, invalid_reason, partial=False)
        if (
            kind == "op"
            and invalid_reason is None
            and (
                record.get("op_name") == "moe.experts"
                or record.get("cost_rule") == "grouped_experts.v2"
            )
            and timing.gpu_events
        ):
            metrics["substages"] = analyze_moe_substages(
                record, metrics, timing.gpu_events, hardware
            )

        if kind == "op":
            prefix = record["op_name"]
        else:
            parts = record["trace_label"].split(" | ")
            mod_name = parts[1] if len(parts) > 1 else ""
            if record["layer_id"] is None:
                prefix = (
                    mod_name
                    if record.get("occurrence", 0) > 0 and mod_name
                    else "Model"
                )
            elif mod_name.startswith("draft.layers."):
                prefix = f"Draft.L{mod_name.split('.')[-1]}"
            else:
                prefix = f"L{record['layer_id']}"
        collective_only = (
            metrics["collective_count"] > 0
            and metrics["collective_count"] == metrics["op_count"]
            and all(e["cost"]["useful_flops"] == 0 for e in entries)
        )
        label = format_scope_nvtx_label(
            metrics,
            prefix=prefix,
            duration_ns=timing.gpu_duration_ns,
            collective_only=collective_only,
        )
        metrics.update(iter_id=record["iter_id"], nvtx_label=label)
        rows.append(metrics)
    return rows


def _torch_trace_args(row: dict[str, Any]) -> dict[str, Any]:
    flops, hbm = row.get("useful_flops"), row.get("estimated_hbm_bytes")
    args: dict[str, Any] = {
        "scope": row["trace_label"],
        "iteration": row["iter_id"],
        **{
            k: row[k]
            for k in (
                "kind",
                "layer_id",
                "gpu_duration_ns",
                "mfu",
                "mfu_total",
                "estimated_mbu",
                "useful_flops_per_second",
                "estimated_hbm_bytes_per_second",
                "op_count",
                "covered_op_count",
                "mfu_missing_reason",
                "mbu_missing_reason",
                "estimated_comm_utilization",
                "comm_unavailable_reason",
            )
        },
        "useful_flops": flops,
        "estimated_hbm_bytes": hbm,
        "arithmetic_intensity_flops_per_byte": (
            flops / hbm if flops is not None and hbm is not None and hbm > 0 else None
        ),
        "roofline": roofline_label(row),
    }
    for key in (
        "model_name",
        "pdl_wait_ns",
        "exclusive_gpu_duration_ns",
        "exclusive_mfu",
        "exclusive_mbu",
        "substages",
        "ideal_time_ns_by_resource",
        "bottleneck_resource",
        "roofline_efficiency",
        "gpu_time_coverage",
        "coverage_status",
        "coverage_warning",
        "layer_min_hbm_bytes",
        "layer_min_mbu",
        "io_amplification",
        "comm_duration_ns",
        "comm_exposed_ns",
        "comm_time_fraction",
        "compute_only_mfu",
        "compute_only_mbu",
        "attribution_granularity",
        "hardware_pmu",
    ):
        if key in row:
            args[key] = row[key]
    for key in ("concurrent_overlap_ns", "observer_overhead_ns"):
        if row.get(key):
            args[key] = row[key]
    return args


def annotate_torch_trace(report: dict, trace: dict, hardware: HardwareProfile) -> dict:
    """Add rank-local projected GPU ranges to a Kineto Chrome trace."""
    from tokenspeed_kernel.op_profile import PROFILE_METADATA_COPY_LABEL

    labels = {r["trace_label"] for r in report["ops"] + report["layers"]}
    scopes, launches, copies, activity = {}, [], [], defaultdict(list)
    for event in trace["traceEvents"]:
        if event["ph"] != "X":
            continue
        cat, ident = event.get("cat"), event.get("args", {}).get("correlation")
        if cat == "user_annotation" and event["name"] in labels:
            if event["name"] in scopes:
                raise ValueError("Duplicate TokenSpeed scope in Torch trace")
            scopes[event["name"]] = event
        elif cat == "user_annotation" and event["name"] == PROFILE_METADATA_COPY_LABEL:
            copies.append(event)
        elif ident is not None:
            if cat in ("cuda_runtime", "cuda_driver"):
                launches.append(event)
            elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
                activity[ident].append(event)
    if not labels or scopes.keys() != labels:
        raise ValueError("Torch trace does not match the recorded scopes")
    threads = {(e["pid"], e["tid"]) for e in scopes.values()}
    if len(threads) != 1:
        raise ValueError("Expected a single eager recording thread")
    launches = sorted(
        (e["ts"], e["args"]["correlation"])
        for e in launches
        if (e["pid"], e["tid"]) in threads
    )
    times = [ts for ts, _ in launches]
    excluded = {
        key
        for copy in copies
        if (copy["pid"], copy["tid"]) in threads
        for _, key in launches[
            bisect_left(times, copy["ts"]) : bisect_left(
                times, copy["ts"] + copy["dur"]
            )
        ]
    }
    norm_by_corr: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    all_non_observer_evs: list[dict[str, Any]] = []
    observer_ivs_ns: list[tuple[float, float]] = []
    for _, key in launches:
        for e in activity[key]:
            if e["dur"] <= 0:
                continue
            s_ns = e["ts"] * 1000.0
            e_ns = (e["ts"] + e["dur"]) * 1000.0
            if key in excluded:
                observer_ivs_ns.append((s_ns, e_ns))
            else:
                rec = {
                    "name": e["name"],
                    "device": e["pid"],
                    "stream": e["tid"],
                    "start_ns": s_ns,
                    "end_ns": e_ns,
                }
                norm_by_corr[key].append(rec)
                all_non_observer_evs.append(rec)
    pdl_by_event = compute_pdl_event_attribution(all_non_observer_evs)

    timings, spans, devices = [], {}, set()
    for label, event in scopes.items():
        start, end = event["ts"], event["ts"] + event["dur"]
        gpu = [
            e
            for _, key in launches[bisect_left(times, start) : bisect_left(times, end)]
            if key not in excluded
            for e in activity[key]
            if e["dur"] > 0
        ]
        norm_gpu = [
            rec
            for _, key in launches[bisect_left(times, start) : bisect_left(times, end)]
            if key not in excluded
            for rec in norm_by_corr[key]
        ]
        duration_ns = 0.0
        pdl_wait_ns = 0.0
        excl_ns: float | None = None
        concurrent_ns = 0.0
        obs_overhead_ns = 0.0
        if gpu:
            devices.update(e["pid"] for e in gpu)
            first = min(e["ts"] for e in gpu)
            raw_dur = max(e["ts"] + e["dur"] for e in gpu) - first
            spans[label] = (first, raw_dur)
            raw_dur_ns = raw_dur * 1000.0
            obs_overhead_ns = subtract_observer_overhead_ns(
                [(rec["start_ns"], rec["end_ns"]) for rec in norm_gpu],
                observer_ivs_ns,
                first * 1000.0,
                (first + raw_dur) * 1000.0,
            )
            duration_ns = (
                max(1.0, raw_dur_ns - obs_overhead_ns) if raw_dur_ns > 0 else 0.0
            )
            pdl_wait_ns = sum(pdl_by_event[id(rec)][0] for rec in norm_gpu)
            if pdl_wait_ns > 0:
                excl_ns = sum(pdl_by_event[id(rec)][1] for rec in norm_gpu)
            concurrent_ns = compute_concurrent_overlap_ns(norm_gpu)
        timings.append(
            ScopeTiming(
                label,
                round(start * 1000),
                round(end * 1000),
                duration_ns,
                None if gpu else "no correlated CUDA activity",
                pdl_wait_ns=pdl_wait_ns,
                exclusive_gpu_duration_ns=excl_ns,
                concurrent_overlap_ns=concurrent_ns,
                observer_overhead_ns=obs_overhead_ns,
                gpu_events=tuple(norm_gpu),
            )
        )
    if len(devices) > 1:
        raise ValueError("A rank-local trace requires one CUDA device")
    rows = analyze_utilization(report, timings, hardware)
    events = [
        {
            "name": row["nvtx_label"],
            "cat": "tokenspeed",
            "ph": "X",
            "pid": f"TokenSpeed rank {report['rank']}",
            "tid": (
                "Op"
                if row["kind"] == "op"
                else ("Model" if row["layer_id"] is None else "Layer")
            ),
            "ts": spans[row["trace_label"]][0],
            "dur": spans[row["trace_label"]][1],
            "args": _torch_trace_args(row),
        }
        for row in rows
        if row["trace_label"] in spans
    ]
    return {
        **trace,
        "traceEvents": [*trace["traceEvents"], *events],
        "tokenspeed": {"scopes": rows},
    }


class ProfileWindow:
    """Bounded serving-step selection window (supports repeatable start/stop cycles)."""

    def __init__(self, *, start_step: int, num_steps: int, repeatable: bool = True):
        self.start_step, self.num_steps = start_step, num_steps
        self.repeatable = repeatable
        self.active = self._started = False
        self.observed = self.selected = 0
        self.window_count = 0

    def start(self) -> None:
        if self.active:
            raise ValueError("A utilization window is already active")
        if self._started and not self.repeatable:
            raise ValueError(
                "A utilization run has one window; choose a new run/output to profile again"
            )
        self.observed = 0
        self.selected = 0
        self._started = self.active = True
        self.window_count += 1

    def select(self) -> bool:
        if not self.active:
            return False
        self.observed += 1
        if self.start_step <= self.observed < self.start_step + self.num_steps:
            self.selected += 1
            return True
        return False

    def stop(self) -> None:
        self.active = False


class ProfileStep:
    """Per-step serving identity bound to one forward execution and its copy event."""

    def __init__(
        self,
        *,
        owner: GraphReplayCollector,
        run_id: str,
        rank: int,
        serving_step: int,
        request_ids: tuple[str, ...],
        pool_indices: tuple[int, ...],
        on_ready: Any | None = None,
    ):
        self.owner, self.run_id, self.rank, self.serving_step = (
            owner,
            run_id,
            rank,
            serving_step,
        )
        self.step_id = f"{run_id}:r{rank}:s{serving_step}"
        self.request_ids, self.pool_indices = request_ids, pool_indices
        self._on_ready = on_ready
        self.capture = self.shared_eager_backend = self.unavailable_reason = None
        self._event = self.device_ready_sequence = None
        self._ready, self.geometry = False, {}
        self.owner.record_selected_step()

    def identity(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "rank": self.rank,
            "step_id": self.step_id,
            "serving_step": self.serving_step,
            "request_ids": self.request_ids,
            "request_pool_indices": self.pool_indices,
        }

    def unavailable(self, reason: str) -> None:
        self.unavailable_reason = reason

    def bind_shared_eager(self, backend: str) -> None:
        if self.capture is not None:
            raise ValueError("A serving step must have one execution path")
        self.shared_eager_backend = backend

    def bind_result_event(self, event: Any) -> None:
        if self._event is not None:
            raise ValueError("Bind the result-copy event exactly once")
        self._event = event
        if (
            self.shared_eager_backend is None
            and self.capture is None
            and self.unavailable_reason is None
        ):
            self.unavailable("no_graph_metadata_for_step")

    def device_results_ready(self, event: Any) -> None:
        if self._ready or self._event is not event or event is None:
            raise ValueError(
                "Profile metadata requires its exact result synchronization"
            )
        self._ready = True
        self.owner.persist_ready(self)
        if self._on_ready is not None:
            self._on_ready(self)

    def ready_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            **self.identity(),
            "event": "device_results_ready",
            "device_ready_sequence": self.device_ready_sequence,
            "process_id": os.getpid(),
            "capture_id": self.capture.capture_id if self.capture is not None else None,
            "unavailable_reason": self.unavailable_reason,
            "geometry": self.geometry,
        }
        if self.shared_eager_backend is not None:
            record["execution_mode"] = "shared_eager"
            record["shared_eager_backend"] = self.shared_eager_backend
        return record


class GraphReplayCollector:
    """In-memory step state tracker for a rank's profiling window."""

    def __init__(self, *, profile_config_sha256: str | None = None):
        self._profile_config_sha256 = profile_config_sha256
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []
        self.selected_steps = self.device_ready_steps = self.shared_eager_steps = (
            self.dropped_metadata
        ) = 0

    def record_selected_step(self) -> None:
        with self._lock:
            self.selected_steps += 1

    def persist_ready(self, step: ProfileStep) -> None:
        with self._lock:
            self.device_ready_steps += 1
            step.device_ready_sequence = self.device_ready_steps
            row = step.ready_record()
            self._emit_locked(row)
            if (
                step.shared_eager_backend is not None
                and row.get("unavailable_reason") is None
            ):
                self.shared_eager_steps += 1

    def flush_ready(self) -> dict[str, Any]:
        with self._lock:
            return {
                "selected_steps": self.selected_steps,
                "device_results_ready": self.device_ready_steps,
                "shared_eager_steps": self.shared_eager_steps,
                "profile_config_sha256": self._profile_config_sha256,
                "dropped_metadata": self.dropped_metadata,
                "unresolved_result_metadata": self.selected_steps
                - self.device_ready_steps,
                "writer_flushed": True,
                "writer_error": None,
            }

    def drain_records(self) -> list[dict[str, Any]]:
        with self._lock:
            drained = list(self.records)
            self.records.clear()
            return drained

    def close(self) -> None:
        with self._lock:
            self.records.clear()

    def _emit_locked(self, row: dict[str, Any]) -> None:
        self.records.append(row)
        if (
            row.get("event") == "device_results_ready"
            and row.get("unavailable_reason") is not None
        ):
            self.dropped_metadata += 1

    def emit(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._emit_locked(row)
