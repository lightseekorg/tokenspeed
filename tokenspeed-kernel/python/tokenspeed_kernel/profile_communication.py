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

"""Bind rank/link evidence once at profile startup; annotate selected Op routes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import time
import uuid
from pathlib import Path

import torch
import torch.distributed as dist

from tokenspeed_kernel.op_profile import (
    OpProfile,
    current_op_metadata,
    profile_function,
)

_binding: dict | None = None
_group_observations: dict[tuple, dict] = {}
_workspace_allocations: list[dict] = []

_MAX_RECEIPT_BYTES = 16 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}")
_RECEIPT = re.compile(
    r"rank-(\d+)\.(communication|mnnvl-allocation-([0-9a-f]{64}))\.json"
)
_COMM_SCHEMA = "tokenspeed.communication_evidence/v1"
_ALLOC_SCHEMA = "tokenspeed.mnnvl_allocation_evidence/v1"

_MNNVL_FUSION_HEADER = (
    "thirdparty/cuda/csrc/include/flashinfer/comm/trtllm_mnnvl_allreduce_fusion.cuh"
)
_MNNVL_TWOSHOT_SOURCE_SHA256 = (
    "d71b43216bb08f28522fa260b8e0633fe44a8d3df4fcddf72a3c8f01da75ca01"
)
_MNNVL_ROUTE_SOURCES = (
    "thirdparty/cuda/trtllm.py",
    "thirdparty/cuda/csrc/trtllm_mnnvl_allreduce_fusion.cu",
    _MNNVL_FUSION_HEADER,
    "thirdparty/cuda/csrc/include/flashinfer/vec_dtypes.cuh",
)
_ROUTE_SOURCES = ("ops/communication/trtllm.py", *_MNNVL_ROUTE_SOURCES)
_MNNVL_MODES = {
    False: (
        "trtllm_mnnvl_oneshot_remote_payload",
        "nvls_multicast",
        "one complete input MC store; other-rank replica payload delivery; local poll/reduce",
    ),
    True: (
        "trtllm_mnnvl_twoshot_remote_payload",
        "nvlink_peer_unicast_then_nvls_multicast",
        "native two-shot kernel; unicast scatter to token owner; owner multicasts reduced vector",
    ),
}
_TWOSHOT_SPECS = {
    0: ("communication.all_reduce", "trtllm_all_reduce", "tensor"),
    1: (
        "communication.all_reduce_residual_rmsnorm",
        "trtllm_allreduce_residual_rmsnorm",
        "input_tensor",
    ),
}
_COMM_CLEAR_KEYS = (
    "comm_addressing",
    "comm_allocator_backend",
    "comm_allocation_source",
    "comm_payload_model",
    "comm_payload_model_source",
)


def profile_all_reduce(implementation: str):
    """Account for an all-reduce once, including any nested backend fallback."""
    return profile_function(
        "communication",
        "all_reduce",
        implementation=implementation,
        profile=OpProfile("nccl_all_reduce_sum.v1"),
    )


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _is_sha(value) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _cuda_uuid(device) -> str:
    raw = torch.cuda.get_device_properties(device).uuid
    text = (
        str(uuid.UUID(bytes=raw))
        if isinstance(raw, bytes) and len(raw) == 16
        else _text(raw)
    )
    return text if text.startswith("GPU-") else f"GPU-{text}"


def _receipt_identity(reference: str, error: str) -> tuple[str, str]:
    original, sep, suffix = reference.partition("#sha256=")
    digest = suffix[:64]
    _require(bool(sep) and _is_sha(digest), error)
    return original, digest


def _read_receipt(
    path: Path,
    *,
    expected_sha: str | None = None,
    sealed: dict[str, dict] | None = None,
    budget_error: str = "communication receipt byte budget exceeded",
) -> tuple[dict, str, int]:
    _require(path.stat().st_size <= _MAX_RECEIPT_BYTES, budget_error)
    raw = path.read_bytes()
    digest = _sha(raw)
    if sealed is not None:
        src = sealed.get(str(path.resolve()))
        _require(
            src is not None and src["bytes"] == len(raw) and src["sha256"] == digest,
            "Communication source differs from sealed run inventory",
        )
    _require(
        expected_sha is None or digest == expected_sha,
        "communication receipt SHA256 mismatch",
    )
    return json.loads(raw), digest, len(raw)


def _probe(device) -> dict:
    """Capture raw state on this rank, before any profiling capture/replay."""
    result: dict = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "time_ns": time.time_ns(),
        "uuid": _cuda_uuid(device),
    }
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(result["uuid"])
        nvml_uuid = _text(pynvml.nvmlDeviceGetUUID(handle))
        _require(
            nvml_uuid.lower() == result["uuid"].lower(), "CUDA and NVML UUID differ"
        )
        result.update(
            nvml_uuid=nvml_uuid,
            physical_index=pynvml.nvmlDeviceGetIndex(handle),
            driver=_text(pynvml.nvmlSystemGetDriverVersion()),
            nvml=_text(pynvml.nvmlSystemGetNVMLVersion()),
            switch_device_type=int(pynvml.NVML_NVLINK_DEVICE_TYPE_SWITCH),
            links=[],
        )
        try:
            pci = pynvml.nvmlDeviceGetPciInfo(handle)
            cur_mig, pend_mig = pynvml.nvmlDeviceGetMigMode(handle)
            result.update(
                pci_device_id=int(pci.pciDeviceId),
                pci_subsystem_id=int(pci.pciSubSystemId),
                mig_mode=int(cur_mig),
                pending_mig_mode=int(pend_mig),
                full_device=nvml_uuid.startswith("GPU-")
                and cur_mig == pynvml.NVML_DEVICE_MIG_DISABLE,
            )
        except (AttributeError, pynvml.NVMLError) as error:
            result["board_identity_unavailable"] = f"{type(error).__name__}: {error}"
        for link in range(pynvml.NVML_NVLINK_MAX_LINKS):
            try:
                active = bool(pynvml.nvmlDeviceGetNvLinkState(handle, link))
            except pynvml.NVMLError as error:
                result["links"].append({"link": link, "unavailable": str(error)})
                continue
            row: dict = {"link": link, "active": active}
            result["links"].append(row)
            if active:
                try:
                    row["version"] = int(
                        pynvml.nvmlDeviceGetNvLinkVersion(handle, link)
                    )
                except pynvml.NVMLError as error:
                    row["version_unavailable"] = str(error)
                row.update(
                    remote_device_type=int(
                        pynvml.nvmlDeviceGetNvLinkRemoteDeviceType(handle, link)
                    ),
                    remote_pci=_text(
                        pynvml.nvmlDeviceGetNvLinkRemotePciInfo(handle, link).busId
                    ),
                )
        for key, argv in (
            ("link_status", ["nvidia-smi", "nvlink", "-s", "-i", result["uuid"]]),
            ("topology", ["nvidia-smi", "topo", "-m"]),
        ):
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=20, check=False
            )
            result[key] = {
                "argv": argv,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        rates = (
            {
                int(link_idx): float(rate) * 1e9
                for link_idx, rate in re.findall(
                    r"Link\s+(\d+):\s+([0-9.]+)\s+GB/s", result["link_status"]["stdout"]
                )
            }
            if result["link_status"]["returncode"] == 0
            else {}
        )
        for row in result["links"]:
            if row.get("active"):
                row["raw_status_bytes_per_second"] = rates.get(row["link"])
    finally:
        pynvml.nvmlShutdown()
    return result


def bind_communication_profile(
    *, run_id: str, config: dict, rank: int, device, cpu_group
) -> None:
    """All runtime ranks call once, including ranks excluded from collection."""
    global _binding
    config_sha = _sha(_json(config))
    if _binding is not None:
        _require(
            (_binding["run_id"], _binding["config_sha256"], _binding["rank"])
            == (run_id, config_sha, rank),
            "Communication profiling already bound to another run/config/rank",
        )
        return
    local = {"run_id": run_id, "config_sha256": config_sha, "rank": rank}
    try:
        local.update(_probe(device))
    except Exception as error:
        local["unavailable"] = f"{type(error).__name__}: {error}"
    gathered = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(gathered, local, group=cpu_group)
    ranks = tuple(dist.get_process_group_ranks(cpu_group))
    _require(
        all(
            isinstance(i, dict)
            and (i.get("run_id"), i.get("config_sha256"), i.get("rank"))
            == (run_id, config_sha, exp)
            for exp, i in zip(ranks, gathered, strict=True)
        ),
        "Communication evidence run/config/rank mismatch",
    )
    kernel = Path(__file__).parent
    snapshot = {
        "link_version_definition": {
            "api": "nvmlDeviceGetNvLinkVersion",
            "value_kind": "driver_api_raw",
        },
        "schema": _COMM_SCHEMA,
        "run_id": run_id,
        "config_sha256": config_sha,
        "rank": rank,
        "rank_evidence": gathered,
        "route_sources": {
            n: _sha((kernel / n).read_bytes()) if (kernel / n).is_file() else None
            for n in (Path(__file__).name, *_ROUTE_SOURCES)
        },
    }
    contents = _json(snapshot)
    path = Path(config["output_dir"]) / f"rank-{rank}.communication.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(contents)
    _binding = {**snapshot, "sha256": _sha(contents), "path": str(path.resolve())}
    for allocation in _workspace_allocations:
        _freeze_workspace_allocation(allocation)


def bind_mnnvl_workspace(workspace, *, group) -> dict | None:
    """Record the actual symmetric allocator/mapping once, outside capture."""
    if _binding is None and not os.environ.get("TOKENSPEED_TIMELINE_CONFIG"):
        return None
    alloc: dict = {
        "workspace_identity": id(workspace),
        "ranks": tuple(dist.get_process_group_ranks(group)),
        "group_name": group.group_name,
        "mapping_verified": False,
    }
    try:
        import torch.distributed._symmetric_memory as symm_mem

        buf, handle = workspace._refs
        peers = tuple(int(p) for p in handle.buffer_ptrs)
        local_rank, mcast_ptr = dist.get_rank(group), int(handle.multicast_ptr or 0)
        alloc.update(
            allocator_backend=symm_mem.get_backend(buf.device),
            torch_version=torch.__version__,
            torch_git_version=torch.version.git_version,
            allocator_python_path=symm_mem.__file__,
            allocator_python_sha256=_sha(Path(symm_mem.__file__).read_bytes()),
            device=str(buf.device),
            uuid=_cuda_uuid(buf.device),
            rank=local_rank,
            world_size=handle.world_size,
            multicast_ptr=mcast_ptr,
            local_ptr=int(workspace.local_ptr),
            peer_count=len(peers),
            buffer_size=handle.buffer_size,
        )
        alloc["mapping_verified"] = (
            alloc["allocator_backend"] == "CUDA"
            and buf.is_cuda
            and handle.device == buf.device == workspace.peer_ptrs.device
            and handle.rank == local_rank == workspace.tp_rank
            and handle.world_size == len(alloc["ranks"]) == workspace.tp_size
            and 0 < mcast_ptr == workspace.multicast_ptr
            and len(peers) == len(set(peers)) == handle.world_size
            and all(p > 0 for p in peers)
            and peers[local_rank] == workspace.local_ptr
            and workspace.peer_ptrs.numel() == handle.world_size
            and 0 < 3 * workspace.buffer_size_bytes <= handle.buffer_size
        )
        if not alloc["mapping_verified"]:
            alloc["unavailable"] = (
                "symmetric allocator/mapping/rank/geometry predicate mismatch"
            )
    except Exception as error:
        alloc["unavailable"] = f"{type(error).__name__}: {error}"
    _workspace_allocations.append(alloc)
    if _binding is not None:
        _freeze_workspace_allocation(alloc)
    return alloc


def _freeze_workspace_allocation(alloc: dict) -> None:
    if "source" in alloc:
        return
    local = next(r for r in _binding["rank_evidence"] if r["rank"] == _binding["rank"])
    if alloc.get("uuid", "").lower() != local.get("uuid", "").lower():
        alloc["mapping_verified"] = False
        alloc["unavailable"] = (
            "workspace device UUID differs from communication evidence"
        )
    contents = _json(
        {
            "schema": _ALLOC_SCHEMA,
            "run_id": _binding["run_id"],
            "rank": _binding["rank"],
            "config_sha256": _binding["config_sha256"],
            "communication_snapshot_sha256": _binding["sha256"],
            "allocation": alloc.copy(),
        }
    )
    digest = _sha(contents)
    path = Path(_binding["path"]).with_name(
        f"rank-{_binding['rank']}.mnnvl-allocation-{digest}.json"
    )
    with path.open("xb") as stream:
        stream.write(contents)
    alloc["source"] = f"{path}#sha256={digest}"
    alloc["communication_snapshot_sha256"] = _binding["sha256"]


def _active_links(row: dict) -> list[dict]:
    return [link for link in row.get("links", ()) if link.get("active")]


def _nvlink_group(
    rows: list[dict], topology_evidence: dict
) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
    host, topo = topology_evidence.get("host"), topology_evidence.get("topology", {})
    indices = [r.get("physical_index") for r in rows]
    if (
        not host
        or topo.get("returncode") != 0
        or any(r.get("host") != host or r.get("unavailable") for r in rows)
        or any(type(i) is not int or i < 0 for i in indices)
        or len(set(indices)) != len(indices)
    ):
        return None
    lines = [
        ln.split() for ln in re.sub(r"\x1b\[[0-9;]*m", "", topo["stdout"]).splitlines()
    ]
    header = next((ln for ln in lines if ln and ln[0] == "GPU0"), None)
    if header is None:
        return None
    table = {
        ln[0]: ln[1:]
        for ln in lines
        if ln and re.fullmatch(r"GPU\d+", ln[0]) and ln is not header
    }
    switches, peer_counts = [], set()
    for row in rows:
        active, sw_type, own = (
            _active_links(row),
            row.get("switch_device_type"),
            table.get(f"GPU{row['physical_index']}"),
        )
        if (
            not active
            or own is None
            or type(sw_type) is not int
            or any(
                link.get("remote_device_type") != sw_type
                or not isinstance(link.get("remote_pci"), str)
                or not link["remote_pci"]
                for link in active
            )
        ):
            return None
        switches.append({link["remote_pci"] for link in active})
        for idx in indices:
            if idx == row["physical_index"]:
                continue
            label = f"GPU{idx}"
            if header.count(label) != 1:
                return None
            col = header.index(label)
            if col >= len(own) or not re.fullmatch(r"NV[1-9]\d*", own[col]):
                return None
            peer_counts.add(int(own[col][2:]))
    if not switches or any(ports != switches[0] for ports in switches):
        return None
    return tuple(sorted(switches[0])), tuple(sorted(peer_counts))


def _group_observation(ranks: tuple[int, ...], group_name) -> dict:
    if _binding is None:
        return {}
    key = (ranks, group_name)
    if key not in _group_observations:
        _group_observations[key] = _group_observation_from_snapshot(
            _binding, ranks, group_name
        )
    return _group_observations[key]


def _group_observation_from_snapshot(
    binding: dict, ranks: tuple[int, ...], group_name
) -> dict:
    evidence = {r["rank"]: r for r in binding["rank_evidence"]}
    if not ranks or any(r not in evidence for r in ranks):
        return {}
    rows = [evidence[r] for r in ranks]
    src = f"{binding['path']}#sha256={binding['sha256']}"
    result: dict = {
        "comm_group": f"nccl:{group_name!r}:{ranks}",
        "comm_world_size": len(ranks),
        "comm_ranks": ranks,
        "comm_rank": binding["rank"],
        "comm_scope": "per_rank",
        "comm_direction": "one_direction",
        "comm_normalization": "nccl_tests_bus_bytes",
        "comm_placement_source": f"{src}#rank_evidence",
        "comm_route_source": f"{src}#route_sources; selected decision in this Op scalar_args",
    }
    if all(r.get("host") and r.get("uuid") for r in rows):
        hosts = tuple(r["host"] for r in rows)
        result.update(
            comm_rank_hosts=hosts,
            comm_rank_device_uuids=tuple(r["uuid"] for r in rows),
            comm_placement="single_node" if len(set(hosts)) == 1 else "multi_node",
        )
    active = [_active_links(r) for r in rows]
    rates = [[link.get("raw_status_bytes_per_second") for link in ls] for ls in active]
    if all(rates) and all(type(v) in (int, float) for row in rates for v in row):
        result.update(
            comm_rank_active_link_counts=tuple(len(ls) for ls in active),
            comm_rank_min_link_rate_bytes_per_second=tuple(map(min, rates)),
            comm_link_source=f"{src}#rank_evidence.links+link_status",
        )
        if all(
            all(type(link.get("version")) is int for link in ls)
            and len({link["version"] for link in ls}) == 1
            for ls in active
        ):
            result["comm_rank_link_versions"] = tuple(ls[0]["version"] for ls in active)
    local = next(
        (
            r
            for r in evidence.values()
            if r.get("host") == rows[0].get("host") and "topology" in r
        ),
        {},
    )
    if (topology := _nvlink_group(rows, local)) is not None:
        result.update(
            comm_topology="single_node_nvswitch",
            comm_topology_source=f"{src}#rank_evidence.links+topology",
        )
        if "comm_link_source" in result and all(
            type(r.get("pci_device_id")) is int
            and type(r.get("pci_subsystem_id")) is int
            and type(r.get("full_device")) is bool
            and isinstance(r.get("nvml_uuid"), str)
            and r["nvml_uuid"].lower() == r.get("uuid", "").lower()
            and all(type(link.get("link")) is int and link["link"] >= 0 for link in ls)
            and len({link["link"] for link in ls}) == len(ls)
            for r, ls in zip(rows, active, strict=True)
        ):
            result.update(
                comm_rank_pci_device_ids=tuple(r["pci_device_id"] for r in rows),
                comm_rank_pci_subsystem_ids=tuple(r["pci_subsystem_id"] for r in rows),
                comm_rank_full_devices=tuple(r["full_device"] for r in rows),
                comm_switch_pci_addresses=topology[0],
                comm_peer_nvlink_counts=topology[1],
                comm_rank_max_link_rate_bytes_per_second=tuple(map(max, rates)),
                comm_nvlink_board_source=f"{src}#rank_evidence.pci+mig+links+topology",
            )
    return result


def _mnnvl_route_observation(
    metadata: dict,
    binding: dict | None,
    alloc: dict | None,
    ranks: tuple[int, ...],
    group_name,
    *,
    twoshot_geometry: dict | None = None,
) -> dict:
    alg = metadata.get("comm_algorithm")
    if not (
        (
            metadata.get("comm_backend"),
            metadata.get("comm_workspace"),
            metadata.get("comm_protocol"),
        )
        == ("trtllm", "mnnvl", "mnnvl")
        and (alg == "oneshot" or (alg == "twoshot" and twoshot_geometry))
        and metadata.get("comm_pattern") in (0, 1)
        and (metadata.get("comm_topology"), metadata.get("comm_placement"))
        == ("single_node_nvswitch", "single_node")
        and binding is not None
        and alloc is not None
        and alloc.get("mapping_verified") is True
        and alloc.get("source")
        and alloc.get("communication_snapshot_sha256") == binding["sha256"]
        and tuple(alloc["ranks"]) == ranks
        and alloc["group_name"] == group_name
        and ranks[alloc["rank"]] == binding["rank"]
        and all(binding["route_sources"].get(p) for p in _MNNVL_ROUTE_SOURCES)
    ):
        return {}
    model, addressing, desc = _MNNVL_MODES[twoshot_geometry is not None]
    return {
        "comm_transport": "nvlink",
        "comm_addressing": addressing,
        "comm_allocator_backend": "CUDA",
        "comm_allocation_source": alloc["source"],
        "comm_normalization": model,
        "comm_payload_model": model,
        "comm_payload_model_source": f"{metadata['comm_route_source']}#trtllm_mnnvl_allreduce_fusion.cuh: {desc}",
        "comm_transport_source": f"{alloc['source']}; {metadata['comm_route_source']}; {metadata['comm_topology_source']}",
        **(twoshot_geometry or {}),
    }


def _mnnvl_twoshot_geometry(
    op: dict, activities, binding: dict, ranks: tuple[int, ...]
) -> dict:
    obs, pattern = op["scalar_args"], op["scalar_args"].get("comm_pattern")
    _require(
        type(pattern) is int
        and pattern in _TWOSHOT_SPECS
        and obs.get("comm_use_oneshot") is False
        and len(ranks) in (2, 4, 8, 16)
        and binding["route_sources"].get(_MNNVL_FUSION_HEADER)
        == _MNNVL_TWOSHOT_SOURCE_SHA256
        and type(obs.get("comm_payload_element_size")) is int
        and obs["comm_payload_element_size"] == 2
        and len(activities) == 1,
        "reviewed MNNVL two-shot source/selection/activity unavailable",
    )
    op_name, impl, input_name = _TWOSHOT_SPECS[pattern]
    tensor = op["inputs"][input_name]
    shape, native_type = tensor["shape"], {
        "torch.bfloat16": "__nv_bfloat16",
        "torch.float16": "__half",
    }.get(tensor["dtype"])
    _require(
        (op.get("op_name"), op.get("implementation")) == (op_name, impl)
        and native_type is not None
        and isinstance(shape, (list, tuple))
        and len(shape) == 2
        and all(type(d) is int and d > 0 for d in shape)
        and shape[0] <= 2048
        and shape[1] % 8 == 0
        and tuple(tensor["stride"]) == (shape[1], 1)
        and tensor["logical_bytes"]
        == shape[0] * shape[1] * 2
        == obs.get("comm_payload_bytes"),
        "MNNVL two-shot payload geometry differs from the Op input",
    )
    act = activities[0]
    k = act.get("kernel") or {}
    kname = "mnnvl_allreduce_fusion_kernel_twoshot"
    prefix = f"void flashinfer::trtllm_mnnvl_allreduce_fusion::{kname}<(flashinfer::trtllm_allreduce_fusion::AllReduceFusionPattern){pattern}, {native_type}, (int){len(ranks)}, "
    grid, block, cluster = (k.get(x) for x in ("grid", "block", "cluster"))
    _require(
        (act.get("kind"), act.get("table")) == ("kernel", "CUPTI_ACTIVITY_KIND_KERNEL")
        and type(act.get("source_rowid")) is int
        and act["source_rowid"] > 0
        and k.get("short_name") == kname
        and isinstance(k.get("name"), str)
        and bool(k["name"])
        and (k.get("demangled_name") or "").startswith(prefix)
        and all(
            isinstance(d, (list, tuple))
            and len(d) == 3
            and all(type(x) is int and x > 0 for x in d)
            for d in (grid, block, cluster)
        )
        and tuple(grid) == (shape[0], cluster[1], 1)
        and tuple(cluster) == (1, cluster[1], 1)
        and tuple(block[1:]) == (1, 1)
        and block[0] * cluster[1] * 8 == shape[1],
        "MNNVL two-shot native kernel/launch geometry differs",
    )
    return {
        "comm_payload_tokens": shape[0],
        "comm_payload_bytes_per_token": shape[1] * 2,
        "comm_native_kernel": k["name"],
        "comm_native_kernel_rowid": act["source_rowid"],
    }


def record_communication_route(
    *,
    ranks: tuple[int, ...],
    group_name,
    backend: str,
    workspace: str | None,
    algorithm: str | None,
    protocol: str | None,
    mnnvl_allocation: dict | None = None,
) -> None:
    """Copy cached evidence and this call's selected host decision; no probes."""
    if (metadata := current_op_metadata()) is None:
        return
    metadata.update(
        ranks=ranks,
        group_name=group_name,
        **_group_observation(ranks, group_name),
        comm_backend=backend,
        comm_workspace=workspace,
    )
    for k in _COMM_CLEAR_KEYS:
        metadata.pop(k, None)
    for k, v in (("comm_algorithm", algorithm), ("comm_protocol", protocol)):
        if v is None:
            metadata.pop(k, None)
        else:
            metadata[k] = v
    if (backend, workspace, protocol, metadata.get("comm_topology")) in (
        ("trtllm", "ipc", "lamport", "single_node_nvswitch"),
        ("triton", "symm_mem", "multimem", "single_node_nvswitch"),
    ):
        metadata.update(
            comm_transport="nvlink",
            comm_transport_source=f"{metadata['comm_route_source']}; {metadata['comm_topology_source']}",
        )
        return
    if route := _mnnvl_route_observation(
        metadata, _binding, mnnvl_allocation, ranks, group_name
    ):
        metadata.update(route)
    else:
        metadata.pop("comm_transport", None)
        metadata.pop("comm_transport_source", None)


def _bind_peer_allocations(
    capture: dict,
    directory: Path,
    original: str,
    digest: str,
    ranks: tuple[int, ...],
    group,
    sealed: dict[str, dict] | None,
) -> tuple[dict, dict, dict, tuple[str, ...]]:
    snap, _, _ = _read_receipt(
        directory / Path(original).name, expected_sha=digest, sealed=sealed
    )
    cfg, _, _ = _read_receipt(
        directory / f"rank-{capture['rank']}.config.json", sealed=sealed
    )
    _require(
        snap.get("schema") == _COMM_SCHEMA
        and all(
            item.get(k) == capture[k]
            for item in (snap, cfg)
            for k in ("run_id", "rank")
        )
        and snap.get("config_sha256") == cfg.get("sha256")
        and _sha(_json(cfg["config"])) == cfg["sha256"],
        "communication run/rank/config identity mismatch",
    )
    peers = {r["rank"]: r for r in snap["rank_evidence"]}
    _require(
        len(peers) == len(snap["rank_evidence"]) and all(r in peers for r in ranks),
        "ordered communication peer identity unavailable",
    )
    _require(
        peers[capture["rank"]].get("pid") == capture["process_id"],
        "communication worker process differs from capture",
    )
    trusted = {
        p: _sha((Path(__file__).parent / p).read_bytes()) for p in _ROUTE_SOURCES
    }
    allocations = {}
    for rank in ranks:
        peer, peer_sha, _ = _read_receipt(
            directory / f"rank-{rank}.communication.json", sealed=sealed
        )
        _require(
            (
                peer.get("schema"),
                peer.get("run_id"),
                peer.get("rank"),
                peer.get("config_sha256"),
            )
            == (_COMM_SCHEMA, capture["run_id"], rank, snap["config_sha256"])
            and peer.get("rank_evidence") == snap["rank_evidence"]
            and all(
                peer.get("route_sources", {}).get(p) == s for p, s in trusted.items()
            ),
            "communication peer/source contract differs",
        )
        matches = []
        for path in directory.glob(f"rank-{rank}.mnnvl-allocation-*.json"):
            if sealed is not None and str(path.resolve()) not in sealed:
                continue
            item, item_sha, _ = _read_receipt(path, sealed=sealed)
            alloc = item.get("allocation", {})
            if (
                item.get("run_id"),
                item.get("rank"),
                alloc.get("group_name"),
                tuple(alloc.get("ranks", ())),
            ) != (capture["run_id"], rank, group, ranks):
                continue
            _require(
                path.stem.rsplit("-", 1)[-1] == item_sha
                and (
                    item.get("schema"),
                    item.get("config_sha256"),
                    item.get("communication_snapshot_sha256"),
                )
                == (_ALLOC_SCHEMA, snap["config_sha256"], peer_sha)
                and alloc.get("mapping_verified") is True
                and alloc.get("allocator_backend") == "CUDA"
                and alloc.get("world_size") == alloc.get("peer_count") == len(ranks)
                and alloc.get("rank") == ranks.index(rank)
                and alloc.get("uuid", "").lower() == peers[rank].get("uuid", "").lower()
                and all(
                    type(alloc.get(f)) is int and alloc[f] > 0
                    for f in ("local_ptr", "multicast_ptr", "buffer_size")
                ),
                "CUDA multicast allocation identity/mapping unavailable",
            )
            matches.append(
                {
                    **alloc,
                    "source": f"{Path(original).parent / path.name}#sha256={item_sha}",
                    "communication_snapshot_sha256": peer_sha,
                }
            )
        _require(
            len(matches) == 1,
            "CUDA multicast allocation missing or ambiguous for peer group",
        )
        allocations[rank] = matches[0]
    binding = {**snap, "path": original, "sha256": digest}
    return (
        binding,
        _group_observation_from_snapshot(binding, ranks, group),
        allocations[capture["rank"]],
        tuple(allocations[r]["source"] for r in ranks),
    )


def bind_capture_communication(
    capture: dict,
    directory: Path,
    *,
    sealed_artifacts: dict[str, dict] | None = None,
    native_op_activities: dict[str, list[dict]] | None = None,
) -> dict[str, dict]:
    """Rebind missing static route evidence from same-run hashed receipts."""
    if sealed_artifacts is not None:
        verified = set()
        for op in capture["ops"]:
            obs = op["scalar_args"]
            if obs.get("comm_addressing") != "nvls_multicast":
                continue
            for field in ("comm_placement_source", "comm_allocation_source"):
                orig, dig = _receipt_identity(
                    obs[field], "Recorded multicast route lacks sealed receipt identity"
                )
                path = directory / Path(orig).name
                if (path, dig) not in verified:
                    _read_receipt(path, expected_sha=dig, sealed=sealed_artifacts)
                    verified.add((path, dig))
    result, cache = {}, {}
    for op in capture["ops"]:
        obs = op["scalar_args"]
        if (obs.get("comm_backend"), obs.get("comm_workspace")) != (
            "trtllm",
            "mnnvl",
        ) or obs.get("comm_transport"):
            continue
        obs = obs.copy()
        try:
            ranks, group = tuple(obs["ranks"]), obs["group_name"]
            orig, dig = _receipt_identity(
                obs["comm_placement_source"],
                "hashed communication snapshot reference unavailable",
            )
            key = (orig, dig, ranks, group)
            if key not in cache:
                cache[key] = _bind_peer_allocations(
                    capture, directory, orig, dig, ranks, group, sealed_artifacts
                )
            binding, base, alloc, sources = cache[key]
            _require(
                all(_json(obs[f]) == _json(v) for f, v in base.items() if f in obs),
                "recorded communication placement differs from receipt",
            )
            obs.update(base)
            twoshot = None
            if obs.get("comm_algorithm") == "twoshot":
                _require(
                    sealed_artifacts is not None and native_op_activities is not None,
                    "MNNVL two-shot requires sealed routes and native Op activities",
                )
                twoshot = _mnnvl_twoshot_geometry(
                    op, native_op_activities.get(op["trace_label"], ()), binding, ranks
                )
            route = _mnnvl_route_observation(
                obs, binding, alloc, ranks, group, twoshot_geometry=twoshot
            )
            _require(
                bool(route),
                "selected branch/topology does not prove the multicast route",
            )
            result[op["trace_label"]] = {
                **base,
                **route,
                "comm_all_rank_allocation_sources": sources,
                "comm_all_rank_mapping_verified": True,
                "comm_offline_binding_verified": True,
            }
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            result[op["trace_label"]] = {
                "comm_offline_binding_missing_reason": f"{type(error).__name__}: {error}"
            }
    return result


def communication_inventory(paths: list[Path], *, run_id: str) -> dict[str, dict]:
    """Fingerprint the exact same-run receipts and verify allocation ancestry."""
    receipts, snapshots, allocations = {}, {}, []
    for path in paths:
        resolved, match = path.resolve(strict=True), _RECEIPT.fullmatch(path.name)
        _require(
            match is not None and resolved == path and str(path) not in receipts,
            "Invalid or duplicate communication receipt path",
        )
        rank, alloc_sha = int(match.group(1)), match.group(3)
        body, sha, size = _read_receipt(
            path, budget_error="Communication receipt byte budget exceeded"
        )
        cfg_sha = body.get("config_sha256")
        _require(
            body.get("schema") == (_COMM_SCHEMA if alloc_sha is None else _ALLOC_SCHEMA)
            and body.get("run_id") == run_id
            and type(body.get("rank")) is int
            and body["rank"] == rank
            and _is_sha(cfg_sha),
            "Communication receipt run/rank/config identity mismatch",
        )
        if alloc_sha is None:
            snapshots[(path.parent, rank)] = (sha, cfg_sha)
        else:
            _require(alloc_sha == sha, "Allocation receipt filename SHA256 mismatch")
            snap_sha = body.get("communication_snapshot_sha256")
            _require(
                _is_sha(snap_sha),
                "Allocation receipt lacks a valid communication snapshot SHA256",
            )
            allocations.append((path, rank, snap_sha, cfg_sha))
        receipts[str(path)] = {"path": str(path), "bytes": size, "sha256": sha}
    for path, rank, snap_sha, cfg_sha in allocations:
        _require(
            snapshots.get((path.parent, rank)) == (snap_sha, cfg_sha),
            "Allocation receipt lacks its sealed communication snapshot",
        )
    return receipts


def capture_inventory(directory: Path, *, run_id: str) -> dict[str, dict] | None:
    """Freeze peer receipts once before resolving routes across replays."""
    root = directory.resolve(strict=True)
    paths = [
        p.resolve(strict=True)
        for pat in ("rank-*.communication.json", "rank-*.mnnvl-allocation-*.json")
        for p in sorted(root.glob(pat))
    ]
    if not paths:
        return None
    sources = communication_inventory(paths, run_id=run_id)
    for path in sorted(p.resolve(strict=True) for p in root.glob("rank-*.config.json")):
        raw = path.read_bytes()
        sources[str(path)] = {"path": str(path), "bytes": len(raw), "sha256": _sha(raw)}
    return sources
