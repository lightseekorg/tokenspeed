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

"""Opt-in two-node synchronous verify exchange; OFF never constructs this path."""

import bisect
import errno
import hashlib
import ipaddress
import json
import os
import socket
import struct
import sys
import time
from dataclasses import asdict
from functools import partial

from tokenspeed.runtime.execution.drafter.adaptive_verify import (
    LocalVerifyBudgetTransport,
    TimedGlooVerifyBudgetTransport,
    VerifyBudgetTransport,
)


class HierarchicalVerifyBudgetTransport(LocalVerifyBudgetTransport):
    """Reuse local Unix connections; exchange contiguous rank blocks between leaders.

    Exactly two equally sized nodes, contiguous rank numbering, TP1. No runtime
    fallback: any broken stream fails this transport and closes local sockets.
    """

    def __init__(self, *, group, local_group, max_bs, draft_width):
        import torch.distributed as dist

        self.connections = []
        self.leader_socket = None
        self.failed = False
        self.world_rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.local_size = dist.get_world_size(local_group)
        self.node = self.world_rank // self.local_size
        if self.world_size != 2 * self.local_size:
            raise ValueError("hierarchical verify requires exactly two equal nodes")
        if dist.get_rank(local_group) != self.world_rank % self.local_size:
            raise ValueError("hierarchical verify requires contiguous node ranks")
        self.timeout = float(os.environ.get("TOKENSPEED_VERIFY_TIMEOUT_S", "10"))
        if not 0 < self.timeout <= 300:
            raise ValueError("verify timeout must be in (0, 300]")
        addresses = os.environ.get("TOKENSPEED_VERIFY_NODE_IPS", "").split(",")
        if len(addresses) != 2:
            raise ValueError("set TOKENSPEED_VERIFY_NODE_IPS=privateIPv4,privateIPv4")
        for address in addresses:
            ip = ipaddress.ip_address(address)
            if ip.version != 4 or not (ip.is_private or ip.is_loopback):
                raise ValueError("verify endpoints must be private IPv4 addresses")
        self.addresses = addresses
        self.port = int(os.environ.get("TOKENSPEED_VERIFY_PORT", "0"))
        if not 1024 <= self.port <= 65535:
            raise ValueError("set an explicit nonprivileged TOKENSPEED_VERIFY_PORT")
        session = os.environ.get("TOKENSPEED_VERIFY_SESSION", "")
        if not session:
            raise ValueError("set TOKENSPEED_VERIFY_SESSION to a unique run identifier")
        interface = os.environ.get("GLOO_SOCKET_IFNAME", "")
        if not interface or "," in interface:
            raise ValueError(
                "hierarchical verify needs one explicit GLOO_SOCKET_IFNAME"
            )
        socket.if_nametoindex(interface)  # Refuse nonexistent interfaces.
        local_ip = addresses[self.node]
        if sys.platform.startswith("linux"):
            import fcntl

            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                raw = fcntl.ioctl(
                    probe.fileno(), 0x8915, struct.pack("256s", interface.encode()[:15])
                )
                if socket.inet_ntoa(raw[20:24]) != local_ip:
                    raise ValueError(
                        "verify node IP does not belong to GLOO_SOCKET_IFNAME"
                    )
        elif not (interface == "lo0" and ipaddress.ip_address(local_ip).is_loopback):
            raise ValueError("non-Linux CPU tests support loopback only")
        try:
            super().__init__(group=local_group, max_bs=max_bs, draft_width=draft_width)
            # Keep the inherited Unix topology/identity handshake. Rebuild only
            # packet views to hold world-rank rows, retaining the local rank.
            VerifyBudgetTransport.__init__(
                self, group=group, max_bs=max_bs, draft_width=draft_width
            )
            self.send_view = memoryview(self.packet_view).cast("B")
            self.receive_view = memoryview(self.peers_view).cast("B")
            self.row_views = [memoryview(row).cast("B") for row in self.peers_view]
            for conn in self.connections:
                conn.settimeout(self.timeout)
            if self.rank == 0:
                self.leader_socket = self._connect_leaders(local_ip)
                signature = hashlib.sha256(
                    json.dumps(
                        [
                            session,
                            self.world_size,
                            self.local_size,
                            max_bs,
                            draft_width,
                        ],
                        separators=(",", ":"),
                    ).encode()
                ).digest()
                self.leader_socket.sendall(signature)
                peer = bytearray(len(signature))
                self._receive(self.leader_socket, memoryview(peer))
                if peer != signature:
                    raise ValueError("verify leader session/shape mismatch")
        except BaseException:
            self.close()
            raise

    def _connect_leaders(self, local_ip):
        deadline = time.monotonic() + self.timeout
        if self.node == 0:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((local_ip, self.port))
                listener.listen(1)
                listener.settimeout(max(0.001, deadline - time.monotonic()))
                conn, address = listener.accept()
                if address[0] != self.addresses[1]:
                    conn.close()
                    raise ConnectionError("unexpected verify leader source address")
        else:
            while True:
                conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    conn.bind((local_ip, 0))
                    conn.settimeout(max(0.001, deadline - time.monotonic()))
                    conn.connect((self.addresses[0], self.port))
                    break
                except OSError as error:
                    conn.close()
                    if (
                        error.errno not in (errno.ECONNREFUSED, errno.ETIMEDOUT)
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(min(0.02, max(0, deadline - time.monotonic())))
        conn.settimeout(self.timeout)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return conn

    def _gather(self):
        if self.failed:
            raise ConnectionError("hierarchical verify transport is closed")
        try:
            if self.rank == 0:
                first = self.node * self.local_size
                self.peers_view[first] = self.packet_view
                for index, conn in enumerate(self.connections, 1):
                    self._receive(conn, self.row_views[first + index])
                rows = self.peers_view[first : first + self.local_size]
                other = self.peers_view[
                    (1 - self.node)
                    * self.local_size : (2 - self.node)
                    * self.local_size
                ]
                local = memoryview(rows).cast("B")
                remote = memoryview(other).cast("B")
                # Opposite ordering avoids send-buffer deadlocks at any shape.
                if self.node == 0:
                    self.leader_socket.sendall(local)
                    self._receive(self.leader_socket, remote)
                else:
                    self._receive(self.leader_socket, remote)
                    self.leader_socket.sendall(local)
                for conn in self.connections:
                    conn.sendall(self.receive_view)
            else:
                conn = self.connections[0]
                conn.sendall(self.send_view)
                self._receive(conn, self.receive_view)
        except BaseException:
            self.close()
            raise

    def _arrival_wait_ns(self, arrival):
        # Remote clocks are not aligned. Keep Gloo's startup-policy sentinel.
        return 0

    def close(self):
        self.failed = True
        for conn in [
            *self.connections,
            self.leader_socket,
        ]:
            if conn is not None:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()
        self.connections = []
        self.leader_socket = None


def select_verify_transport(mapping):
    if mapping.nnodes == 1:
        return LocalVerifyBudgetTransport
    mode = os.environ.get("TOKENSPEED_VERIFY_TRANSPORT", "gloo")
    if mode == "gloo":
        return TimedGlooVerifyBudgetTransport
    if mode != "hierarchical":
        raise ValueError("TOKENSPEED_VERIFY_TRANSPORT must be gloo or hierarchical")
    if mapping.nnodes != 2 or mapping.world_size % 2 or mapping.attn.tp_size != 1:
        raise ValueError("hierarchical verify supports two equal nodes with TP1 only")
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as manager,
    )

    local_size = mapping.world_size // 2
    first = mapping.rank // local_size * local_size
    ranks = tuple(range(first, first + local_size))
    # The manager enumerates every same-shaped node group in identical order;
    # each rank retains only its own group's handle.
    manager.init_process_group(ranks, backend="gloo", name="dflash_verify_local")
    local_group = manager.get_process_group("gloo", ranks, name="dflash_verify_local")
    return partial(HierarchicalVerifyBudgetTransport, local_group=local_group)


def native_short_circuit_batches(controller, variants):
    """Conservative equal-reward bound over every context AND sampling variant."""
    sets = [{p.batch_size for p in controller.costs.profiles(v)} for v in variants]
    if not sets or any(not sizes for sizes in sets):
        return frozenset()
    result = set.intersection(*sets)
    for variant in variants:
        overhead = controller.costs.policy_ms(variant)
        if overhead is None:
            return frozenset()
        for profile in controller.costs.profiles(variant):
            full = profile.batch_size * controller.policy.verify_width
            if any(
                q < full
                and (step + overhead) * (1 + controller.policy.min_gain)
                < profile.native_step_ms
                for q, step in profile.adaptive_step_ms
            ):
                result.discard(profile.batch_size)
    # A global BS1 graph uses the native W8 sampler even when a noisy
    # startup measurement makes four rows look profitable.
    if controller.policy.verify_width == 8 and any(1 in sizes for sizes in sets):
        if os.environ.get("TOKENSPEED_VERIFY_DIAG_T4") == "1":
            result.discard(1)
        else:
            result.add(1)
    return frozenset(result)


def configure_early_native(provider, controller, runner):
    import torch.distributed as dist

    enabled = os.environ.get("TOKENSPEED_VERIFY_EARLY_NATIVE", "0") == "1"
    scope_ok = (
        not runner.disable
        and not runner.dp_local_graph
        and runner.dp_size == provider.world_size
        and provider.world_size > 1
    )
    batches = (
        native_short_circuit_batches(controller, provider.variants)
        if scope_ok
        else frozenset()
    )
    if not enabled:
        batches = batches & {1}
    capture = tuple(runner.capture_bs)
    if scope_ok:
        for small_bs in capture:
            if small_bs <= 2 and provider.query_capacities(small_bs) == (
                small_bs * runner.max_tokens_per_req,
            ):
                batches = batches | {small_bs}
    if (
        scope_ok
        and 1 in capture
        and runner.max_tokens_per_req == 8
        and os.environ.get("TOKENSPEED_VERIFY_DIAG_T4") != "1"
    ):
        batches = batches | {1}
    # Profiles are rank-MAX reduced, but verify the branch contract explicitly
    # once at startup so no per-step scalar agreement is introduced.
    identity = [
        (
            v,
            controller.costs.policy_ms(v),
            [asdict(p) for p in controller.costs.profiles(v)],
        )
        for v in provider.variants
    ]
    signature = (
        enabled,
        scope_ok,
        provider.partial_feedback,
        tuple(sorted(batches)),
        capture,
        hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
    )
    if provider.host_group is not None:
        peers = [None] * provider.world_size
        dist.all_gather_object(peers, signature, group=provider.host_group)
        if any(peer != signature for peer in peers):
            raise ValueError("early native startup contracts disagree")
    provider._early_native_batches = batches
    provider._global_graph_scope = (
        (capture, runner.max_tokens_per_req)
        if scope_ok and (enabled or batches)
        else None
    )


def global_graph_batch(scope, ctx, graph_bs):
    if scope is None or ctx.global_num_tokens is None or not ctx.all_decode_or_idle:
        return False
    capture, width = scope
    target = (max(ctx.global_num_tokens) + width - 1) // width
    index = bisect.bisect_left(capture, target)
    return target > 0 and index < len(capture) and graph_bs == capture[index]
