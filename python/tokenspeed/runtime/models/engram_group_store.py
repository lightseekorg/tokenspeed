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

"""Startup store where the members of a V4.1 Engram group meet.

``--engram-group-store`` takes one of two forms; ``EngramGroup`` runs the same
admission and exchanges over either:

* ``tcp://HOST:PORT``: a ``torch.distributed.TCPStore`` served by
  ``python -m tokenspeed.runtime.models.engram_group_store --serve HOST:PORT``,
  started before the engines. Members connect as clients, so a group can span
  hosts that share no filesystem.
* Any other value: a directory visible to every member, holding one
  ``torch.distributed.FileStore``.

Use one store per group and a fresh one for each launch. The first member
records the group's settings and every member takes the next free rank, so a
store that already admitted a full group rejects later members as stale.
"""

from __future__ import annotations

import argparse
import errno
import json
import logging
import os
import re
import signal
import socket
import threading
from datetime import timedelta
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

TCP_STORE_SCHEME = "tcp://"
# Set by serve_engram_group_store. Members refuse a TCP store without it, as
# they refuse a directory holding anything besides the group's store file.
_SERVER_KEY = "engram_group_store_server"
# Bounded wait so a member racing between listener.listen() and server.set()
# succeeds, while a foreign TCPStore still fails promptly.
_SERVER_KEY_WAIT_TIMEOUT = timedelta(seconds=5)
_ADDRESS = re.compile(r"(?:\[([^\[\]]+)\]|([^:\[\]/]+)):([0-9]{1,5})")


def parse_store_address(address: str) -> tuple[str, int]:
    """Split ``HOST:PORT`` or ``[IPV6]:PORT`` into a hostname and a port.

    Args:
        address: Hostname or bracketed IPv6 address and TCP port in 1..65535.

    Returns:
        The ``(hostname, port)`` tuple with brackets stripped for IPv6.

    Raises:
        ValueError: ``address`` is not ``HOST:PORT`` or ``[IPV6]:PORT`` with a
            port in 1..65535.
    """
    match = _ADDRESS.fullmatch(address)
    if match is None or not 0 < int(match[3]) < 65536:
        raise ValueError(
            "Expected an Engram group store address HOST:PORT or [IPV6]:PORT "
            f"with a port in 1..65535, got {address!r}"
        )
    return match[1] or match[2], int(match[3])


def tcp_store_address(store: str) -> tuple[str, int] | None:
    """Return (hostname, port) for a ``tcp://`` store or None for a directory.

    Args:
        store: ``--engram-group-store`` value, either ``tcp://HOST:PORT`` (or
            ``tcp://[IPV6]:PORT``) for a TCP store or a directory path.

    Returns:
        The ``(hostname, port)`` tuple with brackets stripped for IPv6 when
        ``store`` starts with ``tcp://``, or ``None`` for a directory value.

    Raises:
        ValueError: ``store`` starts with ``tcp://`` and its remainder is not
            a valid ``HOST:PORT`` or bracketed IPv6 address with a port from 1
            through 65535.
    """
    if not store.startswith(TCP_STORE_SCHEME):
        return None
    return parse_store_address(store.removeprefix(TCP_STORE_SCHEME))


def open_engram_group_store(store: str, timeout: timedelta) -> torch.distributed.Store:
    """Open the store an ``--engram-group-store`` value names.

    Args:
        store: ``tcp://HOST:PORT`` (or ``tcp://[IPV6]:PORT``) of a running
            store server, or a fresh directory visible to every member.
        timeout: How long a TCP member retries reaching the server, and the
            limit of its blocking store operations. A directory store keeps
            the FileStore default.

    Returns:
        The store, shared with every other member of the group.

    Raises:
        ValueError: ``store`` is a malformed ``tcp://`` address, the TCP
            server was not started by ``serve_engram_group_store``, or the
            directory holds files other than the group's store.
    """
    address = tcp_store_address(store)
    if address is not None:
        hostname, port = address
        client = torch.distributed.TCPStore(
            host_name=hostname,
            port=port,
            is_master=False,
            timeout=timeout,
            wait_for_workers=False,
        )
        try:
            client.wait([_SERVER_KEY], min(timeout, _SERVER_KEY_WAIT_TIMEOUT))
        except RuntimeError:
            raise ValueError(
                f"{store} is not an Engram group store. Start one with "
                "`python -m tokenspeed.runtime.models.engram_group_store "
                "--serve HOST:PORT`"
            ) from None
        return client
    directory = Path(store)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    store_file = directory / "store"
    if any(entry != store_file for entry in directory.iterdir()):
        raise ValueError("Use a fresh, empty directory for each Engram group")
    return torch.distributed.FileStore(str(store_file), -1)


def join_engram_group(
    store: str,
    size: int,
    host: bool,
    timeout: timedelta,
    *,
    namespace: str | None = None,
) -> tuple[torch.distributed.Store, int]:
    """Open the group's store and take this member's rank.

    The first member records the group settings. A member with other settings
    is rejected; while ranks are still free it also records a failure, which
    stops the members waiting for the group to fill. Ranks follow arrival
    order, and a member arriving after every rank is taken finds the store
    full: it belongs to another launch or is stale.

    Args:
        store: ``--engram-group-store`` value (see ``open_engram_group_store``).
        size: Total GPU processes in the group.
        host: Whether the shards live in host NUMA memory rather than HBM.
        timeout: Passed to ``open_engram_group_store``.
        namespace: Optional key prefix isolating disjoint subgroups that share
            one store (for example, per-node groups inside a multi-node engine).
            ``None`` uses the store's root namespace.

    Returns:
        The open store and this member's rank in [0, size).

    Raises:
        ValueError: Another member already registered different group settings
            (size or placement), or ``open_engram_group_store`` rejected the
            store.
        RuntimeError: Every rank in ``[0, size)`` has already been assigned
            because the group is full or the store is stale from an earlier
            launch.
    """
    group_store = open_engram_group_store(store, timeout)
    if namespace is not None:
        group_store = torch.distributed.PrefixStore(namespace, group_store)
    spec = json.dumps([size, host]).encode()
    registered = group_store.compare_set("spec", b"", spec)
    if registered != spec:
        message = "Engram settings differ between peers (size or placement)"
        # Wake members still waiting for a slot. An extra caller arriving
        # after the group filled must not abort that group's weight load.
        if group_store.add("next_rank", 0) < json.loads(registered)[0]:
            group_store.compare_set("failure", b"", message.encode())
        raise ValueError(message)
    rank = group_store.add("next_rank", 1) - 1
    if rank >= size:
        raise RuntimeError(
            "Engram group is full or stale. Use a fresh store for each launch"
        )
    return group_store, rank


def serve_engram_group_store(hostname: str, port: int) -> torch.distributed.TCPStore:
    """Serve an Engram group store on exactly ``hostname:port``.

    Args:
        hostname: Interface to listen on, e.g. this host's private address
            (``0.0.0.0`` listens on all IPv4 interfaces).
        port: TCP port; 0 picks a free one, readable as the result's ``port``.

    Returns:
        The server's own store. The server stops when it is destroyed.
    """
    family, kind, protocol, _, sockaddr = socket.getaddrinfo(
        hostname, port, type=socket.SOCK_STREAM
    )[0]
    listener = socket.socket(family, kind, protocol)
    listen_fd: int | None = None
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(sockaddr)
        listener.listen()
        bound_port = listener.getsockname()[1]
        # A TCPStore given only a port listens on every interface. Hand it the
        # socket bound above instead; it takes ownership of the descriptor.
        listen_fd = listener.detach()
        server = torch.distributed.TCPStore(
            host_name=hostname,
            port=bound_port,
            is_master=True,
            wait_for_workers=False,
            master_listen_fd=listen_fd,
        )
    except BaseException:
        if listen_fd is not None:
            try:
                os.close(listen_fd)
            except OSError as close_err:
                # TCPStore may already have closed the fd before raising.
                if close_err.errno != errno.EBADF:
                    raise
        else:
            listener.close()
        raise
    server.set(_SERVER_KEY, b"1")
    return server


def main(argv: list[str] | None = None) -> None:
    """Serve a group store at ``--serve HOST:PORT`` until SIGINT or SIGTERM.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Raises:
        ValueError: The ``--serve`` value is not a valid ``HOST:PORT`` or
            bracketed IPv6 address with a port from 1 through 65535.
    """
    parser = argparse.ArgumentParser(
        prog="python -m tokenspeed.runtime.models.engram_group_store",
        description="Serve the startup store of one V4.1 Engram group, which "
        "every member then names as --engram-group-store tcp://HOST:PORT. "
        "Start a fresh server for each launch of the group.",
    )
    parser.add_argument(
        "--serve",
        required=True,
        metavar="HOST:PORT",
        help="Address to listen on, reachable from every member of the group.",
    )
    args = parser.parse_args(argv)
    hostname, port = parse_store_address(args.serve)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    server = serve_engram_group_store(hostname, port)
    logger.info(f"Serving the Engram group store at {args.serve} until stopped")
    # Members use the store until every one of them has loaded its shards.
    stop.wait()
    del server


if __name__ == "__main__":
    main()
