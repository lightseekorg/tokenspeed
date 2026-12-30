"""Command construction for the Mooncake Store setup helper."""

import sys

import pytest

from futuretensor import mooncake_store


def parse(*args):
    return mooncake_store.build_parser().parse_args(args)


def test_master_command_launches_the_bundled_master(tmp_path):
    args = parse("master", "--rpc-port", "50052", "--metrics-port", "9001", "--log-dir", str(tmp_path))
    assert mooncake_store.master_command(args) == [
        sys.executable,
        "-m",
        "mooncake.cli",
        "--rpc_port=50052",
        "--metrics_port=9001",
        f"--log_dir={tmp_path}",
    ]


def test_provider_command_builds_store_environment():
    args = parse(
        "provider",
        "--master",
        "10.0.0.1",
        "--host",
        "10.0.0.2",
        "--device-name",
        "mlx5_0,mlx5_1",
        "--segment-gb",
        "12",
        "--buffer-mb",
        "3",
    )
    command, environment = mooncake_store.provider_command(args)
    assert command == [sys.executable, "-m", "mooncake.mooncake_store_service", "--port", "8080"]
    assert {
        key: environment[key] for key in (
            "MC_MS_AUTO_DISC",
            "MOONCAKE_LOCAL_HOSTNAME",
            "MOONCAKE_TE_META_DATA_SERVER",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE",
            "MOONCAKE_LOCAL_BUFFER_SIZE",
            "MOONCAKE_PROTOCOL",
            "MOONCAKE_DEVICE",
            "MOONCAKE_MASTER",
        )
    } == {
        "MC_MS_AUTO_DISC": "0",
        "MOONCAKE_LOCAL_HOSTNAME": "10.0.0.2",
        "MOONCAKE_TE_META_DATA_SERVER": "P2PHANDSHAKE",
        "MOONCAKE_GLOBAL_SEGMENT_SIZE": str(12 << 30),
        "MOONCAKE_LOCAL_BUFFER_SIZE": str(3 << 20),
        "MOONCAKE_PROTOCOL": "rdma",
        "MOONCAKE_DEVICE": "mlx5_0,mlx5_1",
        "MOONCAKE_MASTER": "10.0.0.1:50051",
    }


def test_provider_command_discovers_host_and_rdma_devices(monkeypatch):
    monkeypatch.delenv("FUTURETENSOR_MOONCAKE_DEVICES", raising=False)
    monkeypatch.setattr(mooncake_store, "_local_host", lambda master: "10.9.0.2")
    monkeypatch.setattr(mooncake_store, "_rdma_devices", lambda: "mlx5_0,mlx5_1")
    args = parse("provider", "--master", "10.9.0.1:50051")
    _, environment = mooncake_store.provider_command(args)
    assert environment["MOONCAKE_LOCAL_HOSTNAME"] == "10.9.0.2"
    assert environment["MOONCAKE_DEVICE"] == "mlx5_0,mlx5_1"


def test_provider_command_tcp_has_no_rdma_devices(monkeypatch):
    monkeypatch.setattr(mooncake_store, "_rdma_devices", lambda: pytest.fail("should not query RDMA devices"))
    args = parse("provider", "--master", "10.9.0.1:50051", "--host", "10.9.0.2", "--protocol", "tcp")
    _, environment = mooncake_store.provider_command(args)
    assert environment["MOONCAKE_PROTOCOL"] == "tcp"
    assert environment["MOONCAKE_DEVICE"] == ""


def test_provider_command_rejects_missing_rdma_devices(monkeypatch):
    monkeypatch.delenv("FUTURETENSOR_MOONCAKE_DEVICES", raising=False)
    monkeypatch.setattr(mooncake_store, "_local_host", lambda master: "10.9.0.2")
    monkeypatch.setattr(mooncake_store, "_rdma_devices", lambda: "")
    args = parse("provider", "--master", "10.9.0.1:50051")
    with pytest.raises(ValueError, match="Fail to select RDMA devices"):
        mooncake_store.provider_command(args)


def test_provider_command_clears_config_file_override(monkeypatch):
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", "/tmp/other.json")
    args = parse("provider", "--master", "10.9.0.1:50051", "--host", "10.9.0.2", "--protocol", "tcp")
    _, environment = mooncake_store.provider_command(args)
    assert "MOONCAKE_CONFIG_PATH" not in environment
