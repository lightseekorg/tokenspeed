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

"""In-memory rank/NVLink binding and communication route tagging for profiling."""

from __future__ import annotations

import socket
import uuid

import torch
import torch.distributed as dist
from tokenspeed_kernel.op_profile import (
    OpProfile,
    current_op_metadata,
    profile_function,
)

_binding: dict | None = None
_group_observations: dict[tuple, dict] = {}
_MNNVL_MODES = {
    "oneshot": ("trtllm_mnnvl_oneshot_remote_payload", "nvls_multicast"),
    "twoshot": (
        "trtllm_mnnvl_twoshot_remote_payload",
        "nvlink_peer_unicast_then_nvls_multicast",
    ),
}
_COMM_CLEAR_KEYS = ("comm_addressing", "comm_allocator_backend", "comm_payload_model")


def profile_all_reduce(implementation: str):
    """Account for an all-reduce once, including any nested backend fallback."""
    return profile_function(
        "communication",
        "all_reduce",
        implementation=implementation,
        profile=OpProfile("nccl_all_reduce_sum.v1"),
    )


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _cuda_uuid(device) -> str:
    raw = torch.cuda.get_device_properties(device).uuid
    text = (
        str(uuid.UUID(bytes=raw))
        if isinstance(raw, bytes) and len(raw) == 16
        else _text(raw)
    )
    return text if text.startswith("GPU-") else f"GPU-{text}"


def _probe(device) -> dict:
    """Capture lightweight in-memory rank and NVML link info once at startup."""
    result: dict = {"host": socket.gethostname(), "uuid": _cuda_uuid(device)}
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(result["uuid"])
        sw_type = int(pynvml.NVML_NVLINK_DEVICE_TYPE_SWITCH)
        links: list[dict] = []
        result.update(switch_device_type=sw_type, links=links)
        for link in range(pynvml.NVML_NVLINK_MAX_LINKS):
            try:
                if not pynvml.nvmlDeviceGetNvLinkState(handle, link):
                    continue
                row: dict = {
                    "active": True,
                    "version": int(pynvml.nvmlDeviceGetNvLinkVersion(handle, link)),
                    "remote_device_type": int(
                        pynvml.nvmlDeviceGetNvLinkRemoteDeviceType(handle, link)
                    ),
                    "remote_pci": _text(
                        pynvml.nvmlDeviceGetNvLinkRemotePciInfo(handle, link).busId
                    ),
                }
                links.append(row)
            except pynvml.NVMLError:
                continue
    finally:
        pynvml.nvmlShutdown()
    return result


def bind_communication_profile(
    *, run_id: str, config: dict | None = None, rank: int, device, cpu_group
) -> None:
    """Gather lightweight per-rank host/device/NVLink metadata in memory once."""
    del config
    global _binding
    if _binding is not None:
        if (_binding["run_id"], _binding["rank"]) != (run_id, rank):
            raise ValueError(
                "Communication profiling already bound to another run/rank"
            )
        return
    local: dict = {"run_id": run_id, "rank": rank}
    try:
        local.update(_probe(device))
    except Exception as error:
        local["unavailable"] = f"{type(error).__name__}: {error}"
    gathered = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(gathered, local, group=cpu_group)
    _binding = {"run_id": run_id, "rank": rank, "rank_evidence": gathered}
    _group_observations.clear()


def _group_observation(ranks: tuple[int, ...], group_name) -> dict:
    if _binding is None:
        return {}
    key = (ranks, group_name)
    if key in _group_observations:
        return _group_observations[key]
    evidence = {r["rank"]: r for r in _binding["rank_evidence"] if isinstance(r, dict)}
    if not ranks or any(r not in evidence for r in ranks):
        return {}
    rows = [evidence[r] for r in ranks]
    obs: dict = {
        "comm_group": f"nccl:{group_name!r}:{ranks}",
        "comm_world_size": len(ranks),
        "comm_ranks": ranks,
        "comm_rank": _binding["rank"],
        "comm_scope": "per_rank",
        "comm_direction": "one_direction",
        "comm_normalization": "nccl_tests_bus_bytes",
    }
    if all(r.get("host") and r.get("uuid") for r in rows):
        hosts = tuple(r["host"] for r in rows)
        obs.update(
            comm_rank_hosts=hosts,
            comm_rank_device_uuids=tuple(r["uuid"] for r in rows),
            comm_placement="single_node" if len(set(hosts)) == 1 else "multi_node",
        )
    active = [[lnk for lnk in r.get("links", ()) if lnk.get("active")] for r in rows]
    if all(active):
        obs["comm_rank_active_link_counts"] = tuple(len(ls) for ls in active)
        if all(
            len({lnk.get("version") for lnk in ls}) == 1
            and type(ls[0].get("version")) is int
            for ls in active
        ):
            obs["comm_rank_link_versions"] = tuple(ls[0]["version"] for ls in active)
        switches = [
            {lnk["remote_pci"] for lnk in ls}
            for r, ls in zip(rows, active, strict=True)
            if not r.get("unavailable")
            and type(r.get("switch_device_type")) is int
            and all(
                lnk.get("remote_device_type") == r["switch_device_type"]
                and isinstance(lnk.get("remote_pci"), str)
                and lnk["remote_pci"]
                for lnk in ls
            )
        ]
        if (
            obs.get("comm_placement") == "single_node"
            and len(switches) == len(rows)
            and all(ports == switches[0] for ports in switches)
        ):
            obs["comm_topology"] = "single_node_nvswitch"
            obs["comm_switch_pci_addresses"] = tuple(sorted(switches[0]))
    _group_observations[key] = obs
    return obs


def record_communication_route(
    *,
    ranks: tuple[int, ...],
    group_name,
    backend: str,
    workspace: str | None,
    algorithm: str | None,
    protocol: str | None,
) -> None:
    """Attach cached in-memory rank/topology info and this op's selected route."""
    if (metadata := current_op_metadata()) is None:
        return
    metadata.update(
        ranks=ranks,
        group_name=group_name,
        **_group_observation(ranks, group_name),
        comm_backend=backend,
        comm_workspace=workspace,
    )
    for key in _COMM_CLEAR_KEYS:
        metadata.pop(key, None)
    for key, val in (("comm_algorithm", algorithm), ("comm_protocol", protocol)):
        if val is None:
            metadata.pop(key, None)
        else:
            metadata[key] = val
    topo = metadata.get("comm_topology")
    if (backend, workspace, protocol, topo) in (
        ("trtllm", "ipc", "lamport", "single_node_nvswitch"),
        ("triton", "symm_mem", "multimem", "single_node_nvswitch"),
    ):
        metadata["comm_transport"] = "nvlink"
    elif (
        (backend, workspace, protocol) == ("trtllm", "mnnvl", "mnnvl")
        and algorithm in _MNNVL_MODES
        and metadata.get("comm_pattern") in (0, 1)
        and (topo, metadata.get("comm_placement"))
        == ("single_node_nvswitch", "single_node")
    ):
        model, addressing = _MNNVL_MODES[algorithm]
        metadata.update(
            comm_transport="nvlink",
            comm_addressing=addressing,
            comm_allocator_backend="CUDA",
            comm_normalization=model,
            comm_payload_model=model,
        )
    else:
        metadata.pop("comm_transport", None)
