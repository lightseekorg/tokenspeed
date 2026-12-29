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

"""Engram group startup store: admission over TCP and directory stores (CPU)."""

import multiprocessing
import socket
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest
import torch

from tokenspeed.runtime.models.engram_group_store import (
    join_engram_group,
    open_engram_group_store,
    serve_engram_group_store,
    tcp_store_address,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=30, suite="runtime-1gpu", exclusive_group="process-groups")

_TIMEOUT = timedelta(seconds=60)


def _join(store: str, size: int) -> int:
    """Join as an HBM member and return the rank; runs in worker processes."""
    _, rank = join_engram_group(store, size, False, _TIMEOUT)
    return rank


def _join_namespaced(store: str, size: int, namespace: str) -> int:
    """Join a namespaced HBM subgroup and return its rank in a worker."""
    _, rank = join_engram_group(store, size, False, _TIMEOUT, namespace=namespace)
    return rank


def _join_in_processes(store: str, size: int) -> list[int]:
    """Join ``size`` members from spawned processes; return the sorted ranks."""
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=size, mp_context=spawn) as members:
        return sorted(members.map(_join, [store] * size, [size] * size))


@pytest.mark.parametrize(
    ("store", "address"),
    [
        ("tcp://10.0.0.1:29600", ("10.0.0.1", 29600)),
        ("tcp://node-0.cluster.local:1", ("node-0.cluster.local", 1)),
        ("tcp://[fd00::1]:65535", ("fd00::1", 65535)),
        ("/shared/run-42/engram", None),
    ],
)
def test_store_value_selects_tcp_or_directory(store, address):
    """tcp:// values parse to (hostname, port); other values are directories."""
    assert tcp_store_address(store) == address


@pytest.mark.parametrize(
    "store",
    [
        "tcp://10.0.0.1",
        "tcp://:29600",
        "tcp://fd00::1:29600",
        "tcp://[fd00::1]",
        "tcp://10.0.0.1:0",
        "tcp://10.0.0.1:65536",
        "tcp://10.0.0.1:29600/run-42",
    ],
)
def test_malformed_tcp_store_is_rejected(store):
    """A tcp:// value needs a hostname, a port in 1..65535 and nothing else."""
    with pytest.raises(ValueError, match=r"HOST:PORT"):
        tcp_store_address(store)


def test_tcp_members_take_distinct_ranks_and_a_later_launch_is_rejected():
    """Ranks 0-2 go to three processes; late joiners don't fail the group."""
    server = serve_engram_group_store("127.0.0.1", 0)
    store = f"tcp://127.0.0.1:{server.port}"
    assert _join_in_processes(store, 3) == [0, 1, 2]
    # Members of another launch find the group full, whatever their settings,
    # and must not fail the group that already formed.
    with pytest.raises(RuntimeError, match="full or stale"):
        _join(store, 3)
    with pytest.raises(ValueError, match="settings differ"):
        _join(store, 4)
    assert not server.check(["failure"])


def test_member_with_other_settings_fails_a_filling_tcp_group():
    """A member with other settings records a failure for the waiting rank 0."""
    server = serve_engram_group_store("127.0.0.1", 0)
    store = f"tcp://127.0.0.1:{server.port}"
    assert _join(store, 3) == 0
    with pytest.raises(ValueError, match="settings differ"):
        join_engram_group(store, 3, True, _TIMEOUT)
    # The waiting member's next exchange reports this failure.
    assert server.get("failure") == (
        b"Engram settings differ between peers (size or placement)"
    )


def test_tcp_store_not_served_for_an_engram_group_is_refused():
    """Members refuse a TCPStore without the server key and write nothing."""
    other = torch.distributed.TCPStore(
        "127.0.0.1", 0, is_master=True, wait_for_workers=False
    )
    with pytest.raises(ValueError, match="not an Engram group store"):
        open_engram_group_store(f"tcp://127.0.0.1:{other.port}", _TIMEOUT)
    with pytest.raises(ValueError, match="not an Engram group store"):
        _join(f"tcp://127.0.0.1:{other.port}", 2)
    assert not other.check(["spec"])


def test_store_server_listens_on_the_given_address_only():
    """A server on 127.0.0.1 refuses connections to another local address."""
    server = serve_engram_group_store("127.0.0.1", 0)
    socket.create_connection(("127.0.0.1", server.port), timeout=10).close()
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.2", server.port), timeout=10)


def test_directory_members_take_distinct_ranks_and_need_a_fresh_directory(
    tmp_path,
):
    """The directory form admits like the TCP form and needs an empty dir."""
    store = str(tmp_path / "engram")
    assert _join_in_processes(store, 2) == [0, 1]
    with pytest.raises(RuntimeError, match="full or stale"):
        _join(store, 2)
    used = tmp_path / "used"
    used.mkdir()
    (used / "notes.txt").write_text("not a store")
    with pytest.raises(ValueError, match="fresh, empty directory"):
        _join(str(used), 2)


def test_store_server_entry_point_admits_members_until_terminated():
    """The documented command serves a member and exits 0 on SIGTERM."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tokenspeed.runtime.models.engram_group_store",
            "--serve",
            f"127.0.0.1:{port}",
        ]
    )
    try:
        # A member started before the server retries until it listens.
        rank = _join(f"tcp://127.0.0.1:{port}", 2)
    finally:
        server.terminate()
        returncode = server.wait(timeout=60)
    assert (rank, returncode) == (0, 0)


@pytest.mark.parametrize("tcp_store", [False, True], ids=["directory", "tcp"])
def test_namespaced_subgroups_share_one_store(tmp_path, tcp_store):
    """Disjoint namespaces form independent groups over a single store."""
    if tcp_store:
        server = serve_engram_group_store("127.0.0.1", 0)
        store = f"tcp://127.0.0.1:{server.port}"
    else:
        store = str(tmp_path / "engram-subgroups")

    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=spawn) as pool:
        results = list(
            pool.map(
                _join_namespaced,
                [store] * 4,
                [2] * 4,
                ["group-0", "group-0", "group-1", "group-1"],
            )
        )
    assert sorted(results[:2]) == [0, 1]
    assert sorted(results[2:]) == [0, 1]

    # Each full subgroup rejects an extra joiner independently.
    for namespace in ("group-0", "group-1"):
        with pytest.raises(RuntimeError, match="full or stale"):
            _join_namespaced(store, 2, namespace)

    # A settings failure in a new subgroup does not poison filled subgroups.
    assert _join_namespaced(store, 2, "group-2") == 0
    with pytest.raises(ValueError, match="settings differ"):
        join_engram_group(store, 2, True, _TIMEOUT, namespace="group-2")
    group0_store = open_engram_group_store(store, _TIMEOUT)
    assert not group0_store.check(["group-0/failure"])
    assert not group0_store.check(["group-1/failure"])
    assert group0_store.check(["group-2/failure"])
