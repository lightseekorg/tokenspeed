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

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from tokenspeed_kernel import profile_communication as communication
from tokenspeed_kernel.op_profile import OpCost, OpRecord, TensorDescription
from tokenspeed_kernel.profile_communication import (
    capture_inventory,
    communication_inventory,
)
from tokenspeed_kernel.profile_costs import CollectiveTraffic, DenseMatmulCost
from tokenspeed_kernel.profile_native_report import _mfu_display, _scope_message
from tokenspeed_kernel.profile_utilization import (
    HardwareProfile,
    _partition_from_inventory,
    hardware_for_analysis,
    scope_metrics,
)

PROFILES = Path(__file__).resolve().parents[2] / "docs" / "hardware-profiles"


@pytest.mark.parametrize("path", sorted(PROFILES.glob("*.yaml")), ids=lambda p: p.stem)
def test_published_profiles_roundtrip_with_input_provenance(path):
    profile = HardwareProfile.from_file(path)
    assert profile.schema_version == 2
    assert (
        profile.input_snapshot["sha256"]
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert profile.input_snapshot["content"] == path.read_text()
    report = json.loads(json.dumps(asdict(profile)))
    assert hardware_for_analysis(report, path) == profile
    assert hardware_for_analysis(report, None).input_snapshot == profile.input_snapshot


@pytest.fixture
def hardware():
    return HardwareProfile.from_file(PROFILES / "nvidia-h800-pcie-80gb.yaml")


@pytest.mark.parametrize(
    "change", ["units", "engine", "conversion", "sparse", "source", "scope", "names"]
)
def test_invalid_structured_profiles_rejected(hardware, change):
    data = asdict(replace(hardware, input_snapshot=None))
    metadata = data["compute_metadata"]["bf16_tensor"]
    if change == "names":
        data["device"]["match_names"] *= 2
    else:
        section, key, value = {
            "units": (data["units"], "compute", "TFLOP/s"),
            "scope": (data["device"], "partition", "mig"),
            "engine": (metadata, "engine", "simt"),
            "conversion": (metadata, "dense_conversion_factor", 1),
            "sparse": (metadata, "sparsity", "sparse"),
            "source": (metadata, "source_id", "missing"),
        }[change]
        section[key] = value
    with pytest.raises(ValueError):
        HardwareProfile(**data)


def _mig_profile(hardware, label, **overrides):
    # Synthetic capacities test identity only. No MIG peaks are derived.
    device = dict(hardware.device, partition="mig", mig_profile=label, **overrides)
    return replace(hardware, device=device, input_snapshot=None)


def test_explicit_selection_identity_and_mig_checks(hardware):
    observed = {"name": hardware.device["match_names"][0], "partition": "full_device"}
    selected = hardware.validate_device(observed)
    assert selected.selection["status"] == "explicit_selection_checked"
    assert "form_factor" in selected.selection["unverified_fields"]
    assert selected.input_snapshot == hardware.input_snapshot
    for mismatch in (
        {"name": "NVIDIA H20"},
        {"partition": "mig"},
        {"memory_gb": 94},
        {"form_factor": "SXM"},
    ):
        with pytest.raises(ValueError, match="match"):
            hardware.validate_device({**observed, **mismatch})
    mig = _mig_profile(hardware, "1g.10gb", memory_gb=10)
    with pytest.raises(ValueError, match="MIG profile"):
        mig.validate_device({**observed, "partition": "mig", "mig_profile": "2g.20gb"})


def test_snapshot_tampering_and_offline_override_rejected(hardware, tmp_path):
    changed = asdict(hardware)
    changed["input_snapshot"]["content"] += "\n"
    with pytest.raises(ValueError, match="SHA256"):
        HardwareProfile(**changed)
    changed = asdict(hardware)
    changed["hbm_bytes_per_second"] *= 2
    with pytest.raises(ValueError, match="saved input"):
        HardwareProfile(**changed)
    alternate = tmp_path / "hardware.yaml"
    alternate.write_text(hardware.input_snapshot["content"] + "\n")
    with pytest.raises(ValueError, match="SHA256"):
        hardware_for_analysis(asdict(hardware), alternate)
    changed = asdict(replace(hardware, input_snapshot=None))
    changed["hbm_bytes_per_second"] *= 2
    alternate.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="differs"):
        hardware_for_analysis(asdict(hardware), alternate)


def test_explicit_environment_selection_has_no_default(hardware, monkeypatch):
    monkeypatch.delenv("TOKENSPEED_PROFILE_HARDWARE", raising=False)
    monkeypatch.delenv("TOKENSPEED_PROFILE_HARDWARE_SHA256", raising=False)
    with pytest.raises(ValueError, match="Supply --hardware"):
        HardwareProfile.from_selection(None)
    path = hardware.input_snapshot["path"]
    monkeypatch.setenv("TOKENSPEED_PROFILE_HARDWARE", path)
    assert HardwareProfile.from_selection(None) == hardware
    monkeypatch.setenv("TOKENSPEED_PROFILE_HARDWARE_SHA256", "0" * 64)
    # An explicit downstream path must also honor the launcher's frozen hash.
    for selection in (None, path):
        with pytest.raises(ValueError, match="launcher"):
            HardwareProfile.from_selection(selection)


def test_legacy_four_fields_remain_readable_and_identity_unverified(tmp_path):
    path = tmp_path / "legacy.json"
    data = dict(
        name="fixture",
        compute_flops_per_second={"bf16_tensor": 1000},
        hbm_bytes_per_second=None,
        source="analytical fixture",
    )
    path.write_text(json.dumps(data))
    profile = HardwareProfile.from_json(path)
    assert profile.schema_version == 1
    assert profile.compute_flops_per_second == data["compute_flops_per_second"]
    assert (
        profile.validate_device({"name": "arbitrary"}).selection["status"]
        == "legacy_unverified"
    )
    assert hardware_for_analysis(data, path).input_snapshot == profile.input_snapshot


def test_matmul_engine_requires_explicit_contract_not_storage_dtype():
    a = TensorDescription((2, 3), "torch.bfloat16", (3, 1), "cuda:0", 12)
    b = replace(a, shape=(3, 4), stride=(4, 1), logical_bytes=24)
    out = replace(a, shape=(2, 4), stride=(4, 1), logical_bytes=16)
    op = OpRecord(
        iter_id=0,
        layer_id=0,
        occurrence=0,
        inner_id=0,
        op_name="gemm",
        implementation="fixture",
        cost_rule="dense",
        inputs={"a": a, "b": b},
        outputs={"out": out},
        cpu_start_ns=0,
        cpu_duration_ns=0,
        error=None,
        trace_label="fixture",
    )
    rule = DenseMatmulCost("a", "b", "out")
    cost = rule(op)
    assert cost.compute_type is None
    assert cost.useful_flops == 48
    declared = replace(op, static_traits={"compute_type": "bf16_tensor"})
    explicit = rule(declared)
    assert explicit.compute_type == "bf16_tensor"
    assert explicit.useful_flops == cost.useful_flops
    dynamic = rule(replace(declared, scalar_args={"compute_type": "bf16_simt"}))
    assert dynamic.compute_type == "bf16_simt"


def test_partition_matching_requires_exact_uuid_evidence():
    inventory = (
        "GPU 0: NVIDIA H800 (UUID: GPU-aaa)\n  MIG 1g.10gb Device 0: (UUID: MIG-bbb)\n"
    )
    assert _partition_from_inventory("aaa", inventory)["partition"] == "full_device"
    assert _partition_from_inventory("bbb", inventory)["partition"] == "mig"
    assert _partition_from_inventory("MIG-bbb", inventory)["mig_profile"] == "1g.10gb"
    with pytest.raises(ValueError, match="uniquely"):
        _partition_from_inventory("ccc", inventory)
    with pytest.raises(ValueError, match="uniquely"):
        _partition_from_inventory("aaa", inventory + inventory)


def test_cuda_uuid_mig_partition_cannot_masquerade_as_full_gpu(hardware, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    import torch

    # A full-size MIG instance can have the full board's nominal memory.
    properties = SimpleNamespace(
        name=hardware.device["match_names"][0], total_memory=80_000_000_000, uuid="bbb"
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)
    inventory = (
        "GPU 0: NVIDIA H800 (UUID: GPU-aaa)\n  MIG 7g.80gb Device 0: (UUID: MIG-bbb)\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout=inventory
        ),
    )
    with pytest.raises(ValueError, match="full-device/MIG"):
        hardware.validate_cuda_device(0)
    properties.uuid = "aaa"
    selected = hardware.validate_cuda_device(0)
    assert selected.selection["observed"]["partition"] == "full_device"
    assert (
        selected.selection["observed"]["partition_evidence"]["inventory"] == inventory
    )


def test_future_explicit_precision_can_be_described_without_schema_code_changes(
    hardware,
):
    data = asdict(replace(hardware, input_snapshot=None))
    value = data["compute_flops_per_second"].pop("fp8_e4m3_tensor")
    metadata = data["compute_metadata"].pop("fp8_e4m3_tensor")
    metadata["precision"] = "fp4_e2m1"
    data["compute_flops_per_second"]["fp4_e2m1_tensor"] = value
    data["compute_metadata"]["fp4_e2m1_tensor"] = metadata
    # Synthetic schema exercise; this does not publish an FP4 peak for H800.
    assert (
        HardwareProfile(**data).compute_metadata["fp4_e2m1_tensor"]["precision"]
        == "fp4_e2m1"
    )


@pytest.mark.parametrize("label", ["1c.3g.40gb", "2c.3g.40gb", "1g.10gb"])
def test_mig_compute_instance_label_matches_exact_selected_profile(hardware, label):
    inventory = f"GPU 0: NVIDIA H800 (UUID: GPU-parent)\n  MIG {label}  Device  0: (UUID: MIG-child)\n"
    observed = _partition_from_inventory("MIG-child", inventory)
    assert observed["mig_profile"] == label
    mig = _mig_profile(hardware, label)
    observed["name"] = hardware.device["match_names"][0]
    assert mig.validate_device(observed).selection["observed"]["mig_profile"] == label
    if "c." in label:
        full_gi = _mig_profile(hardware, label.split("c.", 1)[1])
        with pytest.raises(ValueError, match="MIG profile"):
            full_gi.validate_device(observed)


@pytest.mark.parametrize("label", ["unknown", "prefix.3g.40gb", "1c.3g.40gb.unknown"])
def test_unknown_mig_label_does_not_supply_partial_profile_identity(hardware, label):
    inventory = f"GPU 0: NVIDIA H800 (UUID: GPU-parent)\n  MIG {label} Device 0: (UUID: MIG-child)\n"
    observed = _partition_from_inventory("MIG-child", inventory)
    assert observed["mig_profile"] is None
    mig = _mig_profile(hardware, "3g.40gb")
    with pytest.raises(ValueError, match="MIG profile"):
        mig.validate_device({**observed, "name": hardware.device["match_names"][0]})


@pytest.mark.parametrize("memory_gb", [96, 141])
def test_h20_capacity_selects_bandwidth_and_rejects_other_board(memory_gb):
    profile = HardwareProfile.from_file(PROFILES / f"nvidia-h20-{memory_gb}gb.yaml")
    observed = dict(name="NVIDIA H20", partition="full_device", memory_gb=memory_gb)
    assert profile.validate_device(observed).device["sku"] == "H20"
    assert profile.compute_flops_per_second["bf16_tensor"] == 148e12
    assert profile.hbm_bytes_per_second == (
        4e12 if memory_gb == 96 else 6144 / 8 * 3201e6 * 2
    )
    with pytest.raises(ValueError, match="memory_gb"):
        profile.validate_device(
            {**observed, "memory_gb": 141 if memory_gb == 96 else 96}
        )


# Communication topology and bandwidth.
def _rank_row(rank, links, **device):
    return dict(
        rank=rank,
        pid=100 + rank,
        host="fixture-host",
        uuid=f"GPU-fixture-{rank}",
        physical_index=rank,
        switch_device_type=1,
        links=links,
        **device,
    )


def _switch_link(address, version, bandwidth, **fields):
    return dict(
        active=True,
        remote_device_type=1,
        remote_pci=address,
        version=version,
        raw_status_bytes_per_second=bandwidth,
        **fields,
    )


def communication_receipts(directory, *, rows=None, pattern=0):
    """CPU-authored rank receipts with real installed source identities."""

    def write(name, value):
        contents = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(contents).hexdigest()
        path = directory / name.format(sha=digest)
        path.write_bytes(contents)
        return path, digest

    source_root = Path(communication.__file__).parent
    source_paths = ("ops/communication/trtllm.py", *communication._MNNVL_ROUTE_SOURCES)
    sources = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
        for name in source_paths
    }
    if rows is None:
        rows = [
            _rank_row(rank, [_switch_link("switch:0", 4, 25e9)]) for rank in range(2)
        ]
        rows[0]["topology"] = {
            "returncode": 0,
            "stdout": "\x1b[4mGPU0 GPU1 CPU Affinity\x1b[0m\nGPU0 X NV18 0-7\nGPU1 NV18 X 0-7\n",
        }
    ranks = list(range(len(rows)))
    config = {"world_size": len(ranks)}
    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    allocation_paths = []
    snapshot_sha = None
    for rank in ranks:
        identity = dict(run_id="fixture", rank=rank, config_sha256=config_sha)
        write(
            f"rank-{rank}.config.json",
            dict(run_id="fixture", rank=rank, config=config, sha256=config_sha),
        )
        _, peer_sha = write(
            f"rank-{rank}.communication.json",
            dict(
                schema="tokenspeed.communication_evidence/v1",
                **identity,
                rank_evidence=rows,
                route_sources=sources,
            ),
        )
        if rank == 0:
            snapshot_sha = peer_sha
        allocation = dict(
            mapping_verified=True,
            allocator_backend="CUDA",
            world_size=len(ranks),
            peer_count=len(ranks),
            rank=rank,
            ranks=ranks,
            group_name=None,
            uuid=f"GPU-fixture-{rank}",
            local_ptr=4096 + rank * 4096,
            multicast_ptr=16384,
            buffer_size=8192,
        )
        path, _ = write(
            f"rank-{rank}.mnnvl-allocation-{{sha}}.json",
            dict(
                schema="tokenspeed.mnnvl_allocation_evidence/v1",
                **identity,
                communication_snapshot_sha256=peer_sha,
                allocation=allocation,
            ),
        )
        allocation_paths.append(path)
    scalars = dict(
        ranks=ranks,
        group_name=None,
        comm_backend="trtllm",
        comm_workspace="mnnvl",
        comm_protocol="mnnvl",
        comm_algorithm="oneshot",
        comm_pattern=pattern,
        comm_use_oneshot=True,
        comm_payload_element_size=2,
        comm_placement_source=f"{directory / 'rank-0.communication.json'}#sha256={snapshot_sha}#rank_evidence",
        logical_batch=1,
        query_width=1,
        profile_argument_num_global_tokens=1,
        comm_payload_bytes=8192,
    )
    op = dict(trace_label="fixture-op", scalar_args=scalars)
    capture = dict(run_id="fixture", rank=0, process_id=100, ops=[op])
    return capture, rows, allocation_paths


def test_ansi_nvswitch_evidence_requires_real_peer_links(tmp_path):
    _, rows, _ = communication_receipts(tmp_path)
    assert communication._nvlink_group(rows, rows[0])
    # Formatting is harmless; a PCIe-only peer route is contrary evidence.
    contrary = deepcopy(rows[0])
    contrary["topology"]["stdout"] = contrary["topology"]["stdout"].replace(
        "NV18", "PIX"
    )
    assert not communication._nvlink_group(rows, contrary)


def test_cached_communication_binding_preserves_each_replays_live_scalars(tmp_path):
    capture, _, allocations = communication_receipts(tmp_path)
    original = deepcopy(capture)
    bindings = communication.bind_capture_communication(capture, tmp_path)
    delta = bindings["fixture-op"]
    assert delta["comm_transport"] == "nvlink"
    assert delta["comm_addressing"] == "nvls_multicast"
    assert delta["comm_offline_binding_verified"] is True
    live = dict(
        logical_batch=7,
        query_width=3,
        profile_argument_num_global_tokens=99,
        comm_payload_bytes=123456,
    )
    expected = live.copy()
    assert set(delta).isdisjoint(live)
    live.update(delta)
    assert {key: live[key] for key in expected} == expected
    assert capture == original

    # Incomplete evidence yields a diagnostic delta, never captured scalars.
    allocations[1].unlink()
    missing = communication.bind_capture_communication(capture, tmp_path)["fixture-op"]
    assert set(missing) == {"comm_offline_binding_missing_reason"}
    live.update(missing)
    assert {key: live[key] for key in expected} == expected
    assert capture == original


def board_profile():
    """Synthetic board evidence exercises the PCI path independently of published SKUs."""
    profile = HardwareProfile.from_file(PROFILES / "nvidia-h800-sxm-80gb.yaml")
    capacities = deepcopy(profile.communication_capacities)
    for capacity in capacities:
        del capacity["link_version"], capacity["link_version_source_id"]
        capacity.update(
            bidirectional_bytes_per_second=400e9,
            nvlink_board=dict(
                pci_device_id=0x123410DE,
                pci_subsystem_id=0x123510DE,
                switch_count=4,
                pci_source_id="fixture",
                generation_source_id="fixture",
                switch_source_id="fixture",
            ),
        )
    return replace(
        profile,
        input_snapshot=None,
        sources=[
            *profile.sources,
            dict(
                id="fixture",
                title="Synthetic topology",
                url="https://example.org/fixture",
                accessed="2026-12-13",
            ),
        ],
        communication_capacities=capacities,
    )


@pytest.fixture
def board_rows():
    ranks = range(8)
    switches = [f"00000000:{bus:02x}:00.0" for bus in range(5, 9) for _ in range(2)]
    rows = []
    for rank in ranks:
        links = [
            _switch_link(address, 7, 26.562e9, link=i)
            for i, address in enumerate(switches)
        ]
        rows.append(
            _rank_row(
                rank,
                links,
                nvml_uuid=f"GPU-fixture-{rank}",
                pci_device_id=0x123410DE,
                pci_subsystem_id=0x123510DE,
                mig_mode=0,
                full_device=True,
            )
        )
    header = " ".join(f"GPU{rank}" for rank in ranks)
    topology = [f"\x1b[4m{header} CPU Affinity\x1b[0m"]
    for rank in ranks:
        widths = " ".join("X" if peer == rank else "NV8" for peer in ranks)
        topology.append(f"GPU{rank} {widths} 0-7")
    rows[0]["topology"] = {"returncode": 0, "stdout": "\n".join(topology)}
    return rows


def board_metrics(directory, rows, *, pattern=0, remove_allocation=False):
    capture, _, allocations = communication_receipts(
        directory, rows=rows, pattern=pattern
    )
    if remove_allocation:
        allocations[-1].unlink()
    observation = capture["ops"][0]["scalar_args"] | (
        communication.bind_capture_communication(capture, directory)["fixture-op"]
    )
    return _board_row(rows, pattern, observation, 8192)


def _board_row(rows, pattern, observation, payload):
    hardware = board_profile().validate_device(
        {"name": "NVIDIA H800", "partition": "full_device", "uuid": rows[0]["uuid"]}
    )
    group = f"nccl:None:{tuple(range(len(rows)))}"
    cost = OpCost(
        useful_flops=4096 if pattern == 1 else 0,
        executed_flops=None,
        logical_read_bytes=payload,
        logical_write_bytes=payload,
        estimated_hbm_bytes=2 * payload,
        rule="fixture",
        assumptions=(),
        compute_type="fp32_simt" if pattern == 1 else None,
        communication=CollectiveTraffic("all_reduce_sum", payload, len(rows), group),
    )
    return scope_metrics(
        [{"cost": asdict(cost)}],
        8000,
        hardware,
        scope_kind="op",
        communication_observation=observation,
    )


def _check_missing_bandwidth(row, reason):
    assert row["estimated_comm_utilization"] is None
    assert reason in row["estimated_comm_utilization_missing_reason"]


@pytest.mark.parametrize("pattern", [0, 1])
def test_board_selects_directional_capacity(tmp_path, board_rows, pattern):
    row = board_metrics(tmp_path, board_rows, pattern=pattern)
    assert row["communication_observation"]["comm_rank_link_versions"] == (7,) * 8
    assert row["communication_capacity"]["link_generation"] == "4.0"
    assert row["communication_capacity"]["bidirectional_bytes_per_second"] == 400e9
    assert row["estimated_comm_tx_capacity_bytes_per_second"] == 200e9
    assert row["estimated_comm_rx_capacity_bytes_per_second"] == 200e9
    assert row["estimated_comm_tx_payload_bytes"] == 8192
    assert row["estimated_comm_rx_payload_bytes"] == 7 * 8192
    assert row["algbw_bytes_per_second"] == pytest.approx(8192 / 8e-6)
    assert row["busbw_bytes_per_second"] == pytest.approx(14336 / 8e-6)
    assert row["estimated_comm_utilization"] == pytest.approx(7 * 8192 / 8e-6 / 200e9)


@pytest.mark.parametrize(
    "pattern, failure",
    [(0, None), (1, None), (1, "native"), (0, "unsealed")],
)
def test_board_twoshot_uses_owned_token_payload(tmp_path, board_rows, pattern, failure):
    capture, _, _ = communication_receipts(tmp_path, rows=board_rows, pattern=pattern)
    op = capture["ops"][0]
    if pattern:
        name = "communication.all_reduce_residual_rmsnorm"
        implementation, arg = "trtllm_allreduce_residual_rmsnorm", "input_tensor"
    else:
        name, implementation, arg = (
            "communication.all_reduce",
            "trtllm_all_reduce",
            "tensor",
        )
    payload = 59 * 8192
    op.update(
        op_name=name,
        implementation=implementation,
        inputs={
            arg: dict(
                shape=[59, 4096],
                stride=[4096, 1],
                dtype="torch.bfloat16",
                logical_bytes=payload,
            )
        },
    )
    op["scalar_args"].update(
        comm_algorithm="twoshot", comm_use_oneshot=False, comm_payload_bytes=payload
    )
    native_name = "mnnvl_allreduce_fusion_kernel_twoshot"
    kernel = dict(
        short_name=native_name,
        name=f"fixture_{native_name}",
        demangled_name=(
            f"void flashinfer::trtllm_mnnvl_allreduce_fusion::{native_name}"
            "<(flashinfer::trtllm_allreduce_fusion::AllReduceFusionPattern)"
            f"{pattern}, __nv_bfloat16, (int)8, (bool)0, (bool)0>"
        ),
        grid=[58 if failure == "native" else 59, 2, 1],
        block=[256, 1, 1],
        cluster=[1, 2, 1],
    )
    activity = dict(
        kind="kernel", table="CUPTI_ACTIVITY_KIND_KERNEL", source_rowid=5, kernel=kernel
    )
    sealed = capture_inventory(tmp_path, run_id="fixture")
    observation = (
        op["scalar_args"]
        | communication.bind_capture_communication(
            capture,
            tmp_path,
            sealed_artifacts=None if failure == "unsealed" else sealed,
            native_op_activities={"fixture-op": [activity]},
        )["fixture-op"]
    )
    row = _board_row(board_rows, pattern, observation, payload)
    assert row["algbw_bytes_per_second"] == pytest.approx(payload / 8e-6)
    assert row["busbw_bytes_per_second"] == pytest.approx(payload * 1.75 / 8e-6)
    if failure:
        reason = "native kernel/launch" if failure == "native" else "sealed routes"
        _check_missing_bandwidth(row, reason)
        return
    assert row["communication_capacity"]["algorithm"] == "twoshot"
    assert row["estimated_comm_tx_payload_bytes"] == payload
    assert row["estimated_comm_rx_payload_bytes"] == (7 * 8 + 51) * 8192
    assert row["communication_payload_model"]["owned_tokens"] == 8
    assert row["estimated_comm_utilization"] == pytest.approx(
        (7 * 8 + 51) * 8192 / 8e-6 / 200e9
    )


@pytest.mark.parametrize(
    "mismatch, reason",
    [
        ("missing_pci", "board evidence unavailable"),
        ("device", "GPU PCI device ID"),
        ("subsystem", "GPU PCI subsystem ID"),
        ("mig", "full GPU device"),
        ("uuid", "board evidence unavailable"),
        ("link_count", "active link count"),
        ("link_rate", "rates do not match"),
        ("peer_width", "peer matrix does not match"),
        ("switch_count", "switch endpoints do not match"),
        ("allocation", "communication evidence unavailable: comm_group"),
    ],
)
def test_board_requires_all_rank_evidence(tmp_path, board_rows, mismatch, reason):
    peer = board_rows[-1]
    overrides = {
        "device": dict(pci_device_id=0x233010DE),
        "subsystem": dict(pci_subsystem_id=0x18BF10DE),
        "mig": dict(mig_mode=1, full_device=False),
        "uuid": dict(nvml_uuid="GPU-another-device"),
    }
    if mismatch in overrides:
        peer.update(overrides[mismatch])
    elif mismatch == "missing_pci":
        del peer["pci_device_id"]
    elif mismatch == "link_count":
        peer["links"][0]["active"] = False
    elif mismatch == "link_rate":
        peer["links"][0]["raw_status_bytes_per_second"] = 53.124e9
    elif mismatch == "peer_width":
        topology = board_rows[0]["topology"]
        topology["stdout"] = topology["stdout"].replace("NV8", "NV16", 1)
    elif mismatch == "switch_count":
        for rank in board_rows:
            for link in rank["links"]:
                if link["remote_pci"] == "00000000:08:00.0":
                    link["remote_pci"] = "00000000:07:00.0"
    row = board_metrics(
        tmp_path, board_rows, remove_allocation=mismatch == "allocation"
    )
    _check_missing_bandwidth(row, reason)
    if mismatch == "allocation":
        assert (
            "allocation missing or ambiguous"
            in row["communication_observation"]["comm_offline_binding_missing_reason"]
        )
    assert row["busbw_bytes_per_second"] == pytest.approx(14336 / 8e-6)


def test_manifest_inventory_binds_exact_communication_inputs(tmp_path):
    capture, _, allocations = communication_receipts(tmp_path)
    snapshots = sorted(tmp_path.glob("rank-*.communication.json"))
    sealed = capture_inventory(tmp_path, run_id="fixture")

    # A different allocation outside the inventory cannot participate.
    body = json.loads(allocations[0].read_text())
    body["allocation"]["local_ptr"] += 1024
    raw = json.dumps(body).encode()
    extra = tmp_path / f"rank-0.mnnvl-allocation-{hashlib.sha256(raw).hexdigest()}.json"
    extra.write_bytes(raw)

    def bind():
        return communication.bind_capture_communication(
            capture, tmp_path, sealed_artifacts=sealed
        )

    result = bind()
    assert result["fixture-op"]["comm_offline_binding_verified"]
    capture["ops"][0]["scalar_args"].update(result["fixture-op"])
    assert not bind()
    snapshots[0].write_bytes(snapshots[0].read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from sealed run inventory"):
        bind()
    with pytest.raises(ValueError, match="lacks its sealed communication snapshot"):
        communication_inventory([*snapshots, *allocations], run_id="fixture")


def test_nonzero_host_uses_its_own_topology(board_rows):
    for row in board_rows:
        row["rank"] += 8
    binding = dict(
        rank=8,
        path="fixture",
        sha256="abc",
        rank_evidence=[dict(rank=0, host="other-host"), *board_rows],
    )
    observation = communication._group_observation_from_snapshot(
        binding, tuple(range(8, 16)), None
    )
    assert observation["comm_topology"] == "single_node_nvswitch"
    board_rows[0]["host"] = "other-host"
    assert "comm_topology" not in communication._group_observation_from_snapshot(
        binding, tuple(range(8, 16)), None
    )


# Native timeline labels.
def test_native_display_prefers_explicit_total_and_labels_partial():
    old = dict(mfu=None, mfu_known=0.2, mfu_missing_reason="unknown peak")
    assert _mfu_display(old) == ("20% (partial)", "unknown peak")
    complete = {
        **old,
        "mfu_total": 0.36,
        "mfu_total_known": 0.36,
        "mfu_total_missing_reason": None,
    }
    assert _mfu_display(complete) == ("36%", None)
    partial = {
        **complete,
        "mfu_total": None,
        "mfu_total_missing_reason": "peak unavailable",
    }
    assert _mfu_display(partial) == ("36% (partial)", "peak unavailable")


@pytest.mark.parametrize("flops", [0, 48])
def test_native_communication_label_prioritizes_bandwidth(flops):
    row = dict(
        kind="op",
        native_nvtx_label=(
            "communication.all_reduce_residual_rmsnorm"
            if flops
            else "communication.all_reduce"
        ),
        iter_id=100,
        layer_id=2,
        step_id="fixture:r0:s100",
        forward_id=100,
        gpu_duration_ns=3488,
        collective_count=1,
        useful_flops=flops,
        estimated_mbu=0.0014021634944543337,
        mbu_missing_reason=None,
        mfu=0.1 if flops else 0,
        mfu_total=0.1 if flops else 0,
        mfu_total_missing_reason=None,
        mfu_by_compute_type={},
        estimated_comm_utilization=0.08220183486238532,
        algbw_bytes_per_second=2348623853.211009,
        busbw_bytes_per_second=4110091743.1192656,
        estimated_comm_tx_payload_bytes_per_second=2348623853.211009,
        estimated_comm_rx_payload_bytes_per_second=16440366972.477064,
        estimated_comm_reference_efficiency=0.011,
        communication_bottleneck_direction="rx",
        communication_payload_model={"id": "fixture_directional_payload"},
    )
    original = deepcopy(row)
    message = _scope_message(row)
    assert message.startswith(
        f"{row['native_nvtx_label']} | Est.CommBWUtil=8.22% | "
        "commAlgBW=2.35GB/s | commBusBW=4.11GB/s | "
        "Est.TXPayloadBW=2.35GB/s | Est.RemoteRXPayloadBW=16.4GB/s | GPU=3.488us | "
    )
    assert message.index("GPU=3.488us") < message.index("Est.MBU(HBM)=0.14%")
    assert message.count(" | commAlgBW=") == message.count(" | commBusBW=") == 1
    assert "CommRefEff=1.1%" in message and "bottleneck=rx" in message
    assert "whole Op GPU span" in message
    assert "commAlgBW/commBusBW=NCCL-tests reference" in message
    if flops:
        assert message.index("GPU=3.488us") < message.index("MFU_total=")
    else:
        assert "MFU_total=" not in message
    assert row == original
    row["estimated_comm_utilization"] = None
    row["busbw_bytes_per_second"] = None
    row["estimated_comm_rx_payload_bytes_per_second"] = None
    row["estimated_comm_utilization_missing_reason"] = "fixture missing mapping"
    unavailable = _scope_message(row)
    assert unavailable.startswith(
        f"{row['native_nvtx_label']} | Est.CommBWUtil=N/A | "
        "commAlgBW=2.35GB/s | commBusBW=N/A | "
        "Est.TXPayloadBW=2.35GB/s | Est.RemoteRXPayloadBW=N/A | GPU=3.488us | "
    )
    assert "fixture missing mapping" in unavailable
    assert "Est.MBU(HBM)=0.14%" in unavailable

    row.pop("communication_payload_model")
    row.pop("estimated_comm_tx_payload_bytes_per_second")
    row.pop("estimated_comm_rx_payload_bytes_per_second")
    historical = _scope_message(row)
    assert "Est.TXPayloadBW=" not in historical
    assert "Est.RemoteRXPayloadBW=" not in historical
    assert historical.index("commAlgBW=") < historical.index("GPU=")


def test_native_label_reader_remains_independent_of_torch():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import tokenspeed_kernel.profile_native_report; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_aggregate_communication_handles_mixed_rank_types_and_over_unity_warning():
    from tokenspeed_kernel.profile_utilization import _aggregate_communication

    capacity = {"bytes_per_second": 1e9, "normalization": "fixture"}
    members = [
        {
            "collective_count": 1,
            "estimated_comm_utilization": 0.6,
            "communication_capacity": capacity,
            "communication_observation": {"comm_ranks": [0, 1]},
            "estimated_comm_tx_payload_bytes": 800,
            "estimated_comm_rx_payload_bytes": 800,
        },
        {
            "collective_count": 1,
            "estimated_comm_utilization": 0.6,
            "communication_capacity": capacity,
            "communication_observation": {"comm_ranks": (0, 1)},
            "estimated_comm_tx_payload_bytes": 800,
            "estimated_comm_rx_payload_bytes": 800,
        },
    ]
    metrics = {
        "busbw_missing_reason": None,
        "comm_unavailable_reason": None,
        "estimated_comm_utilization": None,
    }
    _aggregate_communication(metrics, members, duration_ns=1000)
    assert metrics["estimated_comm_utilization"] == pytest.approx(1.6)
    assert "exceeds reference capacity" in metrics["estimated_comm_utilization_warning"]


def test_capture_inventory_resolves_relative_directory_and_validates_allocation_sha(
    tmp_path, monkeypatch
):
    import hashlib

    from tokenspeed_kernel.profile_communication import (
        capture_inventory,
        communication_inventory,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    config_sha = "a" * 64
    (run_dir / "rank-0.config.json").write_text("{}")
    comm_path = run_dir / "rank-0.communication.json"
    comm_path.write_text(
        json.dumps(
            {
                "schema": "tokenspeed.communication_evidence/v1",
                "run_id": "rel-run",
                "rank": 0,
                "config_sha256": config_sha,
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    inventory = capture_inventory(Path("run"), run_id="rel-run")
    assert str(comm_path.resolve()) in inventory
    assert str((run_dir / "rank-0.config.json").resolve()) in inventory

    bad_payload = json.dumps(
        {
            "schema": "tokenspeed.mnnvl_allocation_evidence/v1",
            "run_id": "rel-run",
            "rank": 0,
            "config_sha256": config_sha,
        }
    ).encode()
    bad_sha = hashlib.sha256(bad_payload).hexdigest()
    bad_alloc = run_dir / f"rank-0.mnnvl-allocation-{bad_sha}.json"
    bad_alloc.write_bytes(bad_payload)
    with pytest.raises(ValueError, match="communication snapshot SHA256"):
        communication_inventory(
            [comm_path.resolve(), bad_alloc.resolve()], run_id="rel-run"
        )
