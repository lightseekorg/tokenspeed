"""Let the ranks of a process group find one another's TCP listeners for the native loader."""

import ipaddress
import os
import re
import socket
import struct
from typing import NamedTuple
import uuid
import warnings

import psutil
import torch.distributed as dist

from futuretensor._runtime.budget_plan import collect_records
from futuretensor._runtime.budget_plan import current_boot_uuid
from futuretensor._runtime.devices import device_module

_FAMILY_TO_IPVERSION = {"AF_INET": 4, "AF_INET6": 6}


def active_ip_interfaces():
    """List (interface, address text) for the IP addresses of the interfaces that are up."""
    up = {name for name, state in psutil.net_if_stats().items() if state.isup}
    return [(name, entry.address) for name, entries in psutil.net_if_addrs().items() if name in up for entry in entries
            if entry.family in (socket.AF_INET, socket.AF_INET6)]


def _interface_filter(setting):
    """NCCL_SOCKET_IFNAME names interface prefixes, separated by commas; `=` first makes them exact names, `^`
    before that excludes them. Empty allows every interface."""
    if not setting:
        return lambda name: True
    exclude, exact, names = re.fullmatch(r"(\^?)(=?)(.*)", setting, re.DOTALL).groups()
    names = tuple(names.split(","))
    return lambda name: (name in names if exact else name.startswith(names)) != bool(exclude)


def allowed_addresses():
    """List the (interface, address) pairs that the NCCL socket settings allow."""
    interface_setting = os.environ.get("NCCL_SOCKET_IFNAME", "")
    allowed = _interface_filter(interface_setting)
    only_version = _FAMILY_TO_IPVERSION.get(os.environ.get("NCCL_SOCKET_FAMILY"))
    pairs = []
    for name, text in active_ip_interfaces():
        if allowed(name):
            ip = ipaddress.ip_address(text)
            # IPv6 link-local scope IDs have no meaning on another host.
            usable = not ip.is_link_local or (ip.version == 4 and interface_setting)
            if usable and only_version in (None, ip.version):
                pairs.append((name, ip))
    return pairs


def hostname_ips():
    try:
        resolved = socket.getaddrinfo(socket.gethostname(), None, type=socket.SOCK_STREAM)
    except OSError:
        return []
    return [ipaddress.ip_address(address[0]) for *_, address in resolved]


def has_net_device(name):
    # Bridges, veth pairs, tunnels and other virtual interfaces have no device.
    return os.path.exists(f"/sys/class/net/{name}/device")


def choose_listener_address(addresses, resolve_hostname, is_physical):
    """Return the address to listen on, or None, and how many interfaces were equally good.

    The count is zero for a sure choice. A guess still reaches ranks of the same host.
    """
    # Keep virtual interfaces as a fallback for containers with no physical interfaces.
    preference = {(name, ip): (ip.is_loopback, not is_physical(name)) for name, ip in addresses}
    best = [pair for pair in addresses if preference[pair] == min(preference.values())]
    interface_count = len({name for name, _ in best})
    if interface_count <= 1:
        return (best[0][1] if best else None), 0
    candidates = [ip for _, ip in best]
    named = next((ip for ip in resolve_hostname() if ip in candidates), None)
    return (candidates[0], interface_count) if named is None else (named, 0)


def netns_inode():
    return os.stat("/proc/self/ns/net").st_ino


def _listen(ip, backlog):
    """Return a non-blocking listener on a free port of `ip`."""
    listener = socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind((str(ip), 0))
        listener.listen(backlog)
        listener.setblocking(False)
        return listener
    except BaseException:
        listener.close()
        raise


class Peer(NamedTuple):
    """Where one rank listens. The port is zero if it does not, and the address is empty if it has none."""

    session_token: int = 0  # Rank 0 chooses it for all.
    boot_id: bytes = bytes(16)
    network_namespace: int = 0
    guessed_among: int = 0  # Number of tied interfaces, zero for an unambiguous choice.
    port: int = 0
    address: bytes = b""

    def pack(self):
        return _PEER_LAYOUT.pack(*self[:-1], len(self.address), self.address)

    @classmethod
    def unpack(cls, record):
        *fields, address_length, address = _PEER_LAYOUT.unpack(record)
        return cls(*fields, address[:address_length])

    @property
    def place(self):
        # Containers can share a boot ID while having separate interfaces.
        return self.boot_id, self.network_namespace

    @property
    def ip(self):
        return ipaddress.ip_address(self.address)


_PEER_LAYOUT = struct.Struct("!q 16s q I H B 16s")


def _start_listening(rank, world_size):
    """Return what to tell the other ranks, the listener, and the error if there is none."""
    peer = Peer()
    try:
        ip, guessed_among = choose_listener_address(allowed_addresses(), hostname_ips, has_net_device)
        if ip is None:
            return peer, None, None
        token = int.from_bytes(os.urandom(8), "big", signed=True) if rank == 0 else 0
        peer = Peer(token, uuid.UUID(current_boot_uuid()).bytes, netns_inode(), guessed_among, 0, ip.packed)
        listener = _listen(ip, world_size)
        return peer._replace(port=listener.getsockname()[1]), listener, None
    except (ValueError, RuntimeError, OSError) as error:
        return peer, None, error


def _check_peers(peers):
    """Raise what every rank concludes from the same records if the ranks cannot connect to one another."""
    several_places = len({peer.place for peer in peers}) > 1
    for rank, peer in enumerate(peers):
        if not peer.address:
            raise RuntimeError(f"Fail to find a usable TCP address for rank={rank}. "
                               "Check NCCL_SOCKET_IFNAME and NCCL_SOCKET_FAMILY")
        if peer.guessed_among and several_places:
            raise RuntimeError(f"Fail to select a TCP address for rank={rank}: none of {peer.guessed_among} "
                               "interfaces match the host name. Set NCCL_SOCKET_IFNAME")
        if not peer.port:
            raise RuntimeError(f"Fail to listen on {peer.ip} for rank={rank}")
    # Within one network namespace each outgoing socket can use its peer's address family.
    if several_places and len({len(peer.address) for peer in peers}) > 1:
        raise RuntimeError("Rank TCP addresses use different IP families. Check NCCL_SOCKET_FAMILY")
    # An address must identify a single network namespace.
    if len({(peer.place, peer.address) for peer in peers}) > len({peer.address for peer in peers}):
        raise RuntimeError("Two hosts chose the same TCP address. Check NCCL_SOCKET_IFNAME")


def bind_control_listener(group, device, rank, world_size):
    """Return the session token, this rank's listener and every rank's (address, port)."""
    own, listener, listen_error = _start_listening(rank, world_size)
    try:
        # Participate even on failure so peers can exit.
        peers = [Peer.unpack(record) for record in collect_records(own.pack(), group, device)]
        try:
            _check_peers(peers)
        except RuntimeError as error:
            raise error from listen_error
        return peers[0].session_token, listener, [(str(peer.ip), peer.port) for peer in peers]
    except BaseException:
        if listener is not None:
            listener.close()
        raise


def communicator_address(process_group, device):
    """Return the address that names the group's communicator to the native loader and keys its kept window.

    Call after a collective on ``device``, which creates the communicator.
    """
    if device.type == "npu":
        # torch_npu's ProcessGroupHCCL has no _comm_ptr(). The ACLSHMEM transport never dereferences the address,
        # so the identity of the group stands in: non-zero, and the same for as long as the group exists, which
        # the Python wrapper of its backend need not be.
        return id(process_group)
    # pylint: disable-next=protected-access
    return process_group._get_backend(device)._comm_ptr()


def _abort_hccl(backend):
    """Abort the HCCL communicators of torch_npu's process group, which has no abort() of NCCL's signature.

    Warns and raises RuntimeError if the backend has no abort. The native loader keeps only the first failure of
    a load, so the warning is what reports this one. Whether the abort raises does not decide what is freed: after
    any failed multi-rank load on NPU, the native loader retains the ACLSHMEM device buffers, which peers may
    still write.
    """
    if hasattr(backend, "abort_hccl_comm"):
        backend.abort_hccl_comm("FutureTensor load failed")
    elif hasattr(backend, "abort"):
        backend.abort()
    else:
        message = (f"Fail to abort the HCCL communicator: {type(backend).__name__} has neither abort_hccl_comm nor "
                   "abort")
        warnings.warn(message, RuntimeWarning)
        raise RuntimeError(message)


class ControlChannel:
    """The listener the native loader accepts on, and the process group's communicator, borrowed until close.

    The communicator is NCCL's or RCCL's, or on NPU the token that stands for the HCCL group.
    """

    def __init__(self, process_group, device):
        self._device = device
        self.session_token, self.listener, self.endpoints = bind_control_listener(process_group, device,
                                                                                  dist.get_rank(process_group),
                                                                                  dist.get_world_size(process_group))
        try:
            # The address collective initialized the process group's communicator.
            self.nccl_backend = process_group._get_backend(device)
            stream = device_module(device).current_stream(device)
            stream.synchronize()
            self.communicator = communicator_address(process_group, device)
        except BaseException:
            self.close()
            raise

    def abort(self):
        if self._device.type == "npu":
            _abort_hccl(self.nccl_backend)
        else:
            self.nccl_backend.abort()

    def start(self, native_loader):
        native_loader.start_control_transport(self.listener.fileno(), self.session_token, self.endpoints, self.abort)

    def close(self):
        """Call after the native loader is closed, or was never started."""
        self.listener.close()
