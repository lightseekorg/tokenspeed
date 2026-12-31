"""Command construction for the Mooncake preload CLI."""

import sys

import pytest

from futuretensor import mooncake as preload


def parse(*args):
    return preload.build_parser().parse_args(args)


def test_single_host_workers_use_standalone(tmp_path):
    args = parse(str(tmp_path), "--master", "10.0.0.1:50051", "--workers", "4")
    assert preload.torchrun_command(args) == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=4",
        "--module",
        "futuretensor.mooncake",
        str(tmp_path),
        "--master",
        "10.0.0.1:50051",
        "--protocol",
        "rdma",
    ]


def test_multi_host_preload_uses_rendezvous_address(tmp_path):
    manifest = tmp_path / "manifest.json"
    args = parse(
        str(tmp_path),
        "--master",
        "10.0.0.1:50051",
        "--nodes",
        "2",
        "--node-rank",
        "1",
        "--workers",
        "4",
        "--rendezvous-addr",
        "10.0.0.1",
        "--rendezvous-port",
        "29501",
        "--manifest",
        str(manifest),
    )
    assert preload.torchrun_command(args) == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=2",
        "--node-rank=1",
        "--master-addr=10.0.0.1",
        "--master-port=29501",
        "--nproc-per-node=4",
        "--module",
        "futuretensor.mooncake",
        str(tmp_path),
        "--master",
        "10.0.0.1:50051",
        "--protocol",
        "rdma",
        "--manifest",
        str(manifest),
    ]


def test_multi_host_preload_requires_rendezvous_address(tmp_path):
    args = parse(str(tmp_path), "--master", "10.0.0.1:50051", "--nodes", "2")
    with pytest.raises(ValueError, match="--rendezvous-addr"):
        preload.torchrun_command(args)


def test_multi_host_preload_accepts_rank_zero(tmp_path):
    args = parse(
        str(tmp_path),
        "--master",
        "10.0.0.1:50051",
        "--nodes",
        "2",
        "--node-rank",
        "0",
        "--rendezvous-addr",
        "10.0.0.1",
    )
    command = preload.torchrun_command(args)
    assert "--node-rank=0" in command
    assert "--nproc-per-node=1" in command


class Replaced(Exception):
    """Ends main where torchrun replaces the process: os.execvpe does not return."""


def test_main_launches_torchrun_for_workers(monkeypatch, tmp_path):
    monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)
    captured = {}

    def capture(executable, command, environment):
        captured["executable"] = executable
        captured["command"] = command
        captured["environment"] = environment
        raise Replaced

    monkeypatch.setattr(preload.os, "execvpe", capture)
    with pytest.raises(Replaced):
        preload.main([str(tmp_path), "--master", "10.0.0.1:50051", "--workers", "2"])
    assert captured["executable"] == sys.executable
    assert captured["command"][:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert "--standalone" in captured["command"]
    assert captured["environment"] is not None
