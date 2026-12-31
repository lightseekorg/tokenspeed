"""Interface selection and exchange of peer addresses and ports."""

from ipaddress import ip_address
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from futuretensor._runtime import control_link as transport

LOOPBACK, CARD, FABRIC = ("lo", "127.0.0.1"), ("enp1s0", "192.0.2.10"), ("ibp2s0", "198.51.100.10")


def parsed(interfaces):
    return [(name, ip_address(address)) for name, address in interfaces]


@pytest.mark.parametrize("ifname, family, addresses", [
    ("", "", ["127.0.0.1", "172.17.0.1", "192.0.2.10", "192.0.2.11", "2001:db8::10", "198.51.100.10"]),
    ("enp", "AF_INET", ["192.0.2.10", "192.0.2.11"]),
    ("=enp1s0", "AF_INET6", ["2001:db8::10"]),
    ("=enp", "", []),
    ("^lo,docker", "", ["192.0.2.10", "192.0.2.11", "2001:db8::10", "198.51.100.10"]),
    ("^=lo,docker0,ibp2s0", "AF_INET", ["192.0.2.10", "192.0.2.11"]),
])
def test_nccl_socket_settings_choose_the_candidates(monkeypatch, ifname, family, addresses):
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", ifname)
    monkeypatch.setenv("NCCL_SOCKET_FAMILY", family)
    monkeypatch.setattr(
        transport, "active_ip_interfaces", lambda: [
            LOOPBACK, ("docker0", "172.17.0.1"), CARD, ("enp1s0", "192.0.2.11"), ("enp1s0", "2001:db8::10"),
            ("enp1s0", "fe80::10%enp1s0"), FABRIC
        ])
    assert [str(address) for _, address in transport.allowed_addresses()] == addresses


def test_interfaces_are_those_that_are_up_and_have_an_ip_address(monkeypatch):

    def address(family, text=None):
        return SimpleNamespace(family=family, address=text)

    monkeypatch.setattr(transport.psutil, "net_if_stats", lambda: {
        "wired": SimpleNamespace(isup=True),
        "unplugged": SimpleNamespace(isup=False)
    })
    monkeypatch.setattr(
        transport.psutil, "net_if_addrs", lambda: {
            "wired": [
                address(socket.AF_PACKET, "02:00:00:00:00:01"),
                address(socket.AF_INET, "192.0.2.10"),
                address(socket.AF_INET6, "2001:db8::10")
            ],
            "unplugged": [address(socket.AF_INET, "192.0.2.20")],
            "appeared-since": [address(socket.AF_INET, "192.0.2.30")]
        })
    assert transport.active_ip_interfaces() == [("wired", "192.0.2.10"), ("wired", "2001:db8::10")]


CONTAINER_HOST = [
    LOOPBACK, CARD, ("docker0", "172.17.0.1"), ("cni0", "10.42.0.1"), ("flannel.1", "10.42.0.0"), ("wg0", "100.64.0.7"),
    ("wg0", "fd7a::7")
]


@pytest.mark.parametrize("interfaces, physical, host_name, selected, guessed_among", [
    ([LOOPBACK, CARD, ("enp1s0", "2001:db8::10")], {"enp1s0"}, None, "192.0.2.10", 0),
    (CONTAINER_HOST, {"enp1s0"}, None, "192.0.2.10", 0),
    ([LOOPBACK, CARD], set(), None, "192.0.2.10", 0),
    ([LOOPBACK, CARD, FABRIC], {"enp1s0", "ibp2s0"}, ["127.0.1.1", "198.51.100.10"], "198.51.100.10", 0),
    ([LOOPBACK, CARD, FABRIC], {"enp1s0", "ibp2s0"}, ["127.0.0.1", "203.0.113.5"], "192.0.2.10", 2),
    ([LOOPBACK, CARD, FABRIC], set(), ["198.51.100.10"], "198.51.100.10", 0),
    ([LOOPBACK], set(), None, "127.0.0.1", 0),
    ([], set(), None, None, 0),
])
def test_address_other_hosts_reach_a_rank_at(interfaces, physical, host_name, selected, guessed_among):

    def resolve_host_name():
        assert host_name is not None, "the host name is resolved only to choose between interfaces"
        return [ip_address(address) for address in host_name]

    address, count = transport.choose_listener_address(parsed(interfaces), resolve_host_name, physical.__contains__)
    assert (address, count) == (selected and ip_address(selected), guessed_among)


def test_any_peer_survives_the_exchange(rng):
    for _ in range(500):
        peer = transport.Peer(session_token=rng.randint(-(1 << 63), (1 << 63) - 1),
                              boot_id=rng.randbytes(16),
                              network_namespace=rng.randrange(1 << 63),
                              guessed_among=rng.randrange(1 << 32),
                              port=rng.randrange(1 << 16),
                              address=rng.randbytes(rng.choice((0, 4, 16))))
        record = peer.pack()
        # The exchange gathers records of one length from all ranks.
        assert len(record) == len(transport.Peer().pack())
        assert transport.Peer.unpack(record) == peer
        assert not peer.address or peer.ip.packed == peer.address


class Recorded(Exception):
    """Ends an exchange once the rank's own record is known."""


LOCAL_BOND = ("bond0", "192.0.2.1")
PEER_BOND = ("bond0", "192.0.2.2")
SAME_HOST = dict(other_host="a" * 32)
OTHER_CONTAINER = dict(other_host="a" * 32, other_namespace=2)
TOKEN = (0x7f << 56) + (1 << 56) - 1


@pytest.fixture(name="exchange")
def exchange_fixture(monkeypatch):
    """Runs the exchange of rank 0 against the record a second rank would send. Rank r listens on port 40000 + r."""
    monkeypatch.delenv("NCCL_SOCKET_FAMILY", raising=False)
    monkeypatch.setattr(transport.os, "urandom", lambda count: b"\x7f" + b"\xff" * (count - 1))
    monkeypatch.setattr(transport, "hostname_ips", lambda: [])
    monkeypatch.setattr(transport, "has_net_device", lambda name: False)
    listeners = []

    def become(rank, boot_id, namespace, interfaces, ifname, listen_error):
        listener = Mock()
        listener.getsockname.return_value = ("", 40000 + rank)
        listener.bind.side_effect = listen_error
        listeners.append(listener)
        monkeypatch.setattr(transport.socket, "socket", lambda family, kind: listener)
        monkeypatch.setenv("NCCL_SOCKET_IFNAME", ifname)
        monkeypatch.setattr(transport, "current_boot_uuid", lambda: boot_id)
        monkeypatch.setattr(transport, "netns_inode", lambda: namespace)
        monkeypatch.setattr(transport, "active_ip_interfaces", lambda: interfaces)

    def exchange(other_interfaces,
                 *,
                 other_ifname="",
                 other_host="b" * 32,
                 other_namespace=1,
                 other_listen_error=None,
                 listen_error=None):
        records = []

        def record_only(record, unused_group, unused_device):
            records.append(record)
            raise Recorded

        become(1, other_host, other_namespace, other_interfaces, other_ifname, other_listen_error)
        monkeypatch.setattr(transport, "collect_records", record_only)
        with pytest.raises(Recorded):
            transport.bind_control_listener(None, None, 1, 2)
        become(0, "a" * 32, 1, [LOOPBACK, LOCAL_BOND], "", listen_error)
        monkeypatch.setattr(transport, "collect_records", lambda record, group, device: [record] + records)
        return transport.bind_control_listener(None, None, 0, 2)

    exchange.listeners = listeners
    return exchange


@pytest.mark.parametrize(
    "other_rank, other_address",
    [
        (dict(other_interfaces=[PEER_BOND], other_ifname="bond0"), "192.0.2.2"),
        (dict(other_interfaces=[LOOPBACK, PEER_BOND]), "192.0.2.2"),
        (dict(other_interfaces=[LOOPBACK, PEER_BOND], other_ifname="^lo"), "192.0.2.2"),
        # Any local interface works within one network namespace.
        (dict(other_interfaces=[LOOPBACK, LOCAL_BOND, ("bond1", "192.0.2.3")], **SAME_HOST), "192.0.2.1"),
        (dict(other_interfaces=[LOOPBACK, ("bond0", "2001:db8::2")], **SAME_HOST), "2001:db8::2"),
        (dict(other_interfaces=[LOCAL_BOND], other_ifname="=bond0", **SAME_HOST), "192.0.2.1"),
        (dict(other_interfaces=[LOOPBACK, PEER_BOND], **OTHER_CONTAINER), "192.0.2.2"),
    ])
def test_ranks_agree_on_an_endpoint_for_each(exchange, other_rank, other_address):
    token, listener, endpoints = exchange(**other_rank)
    assert (token, endpoints) == (TOKEN, [("192.0.2.1", 40000), (other_address, 40001)])
    assert listener is exchange.listeners[1]
    listener.bind.assert_called_once_with(("192.0.2.1", 0))
    listener.listen.assert_called_once_with(2)
    listener.setblocking.assert_called_once_with(False)
    listener.close.assert_not_called()


@pytest.mark.parametrize("other_rank, reason", [
    (dict(other_interfaces=[LOCAL_BOND], other_ifname="bond0"), "Two hosts chose the same TCP address"),
    (dict(other_interfaces=[LOOPBACK, LOCAL_BOND], **OTHER_CONTAINER), "Two hosts chose the same TCP address"),
    (dict(other_interfaces=[("bond0", "2001:db8::2")], other_ifname="bond0"), "different IP families"),
    (dict(other_interfaces=[LOOPBACK, ("bond0", "2001:db8::2")], **OTHER_CONTAINER), "different IP families"),
    (dict(other_interfaces=[PEER_BOND, ("bond1", "192.0.2.3")]),
     r"Fail to select a TCP address for rank=1: none of 2 interfaces match the host name\. Set NCCL_SOCKET_IFNAME"),
    (dict(other_interfaces=[]), "Fail to find a usable TCP address for rank=1"),
    (dict(other_interfaces=[PEER_BOND],
          other_listen_error=OSError("in use")), r"Fail to listen on 192\.0\.2\.2 for rank=1"),
    (dict(other_interfaces=[PEER_BOND], listen_error=OSError("in use")), r"Fail to listen on 192\.0\.2\.1 for rank=0"),
])
def test_ranks_that_cannot_connect_all_refuse(exchange, other_rank, reason):
    with pytest.raises(RuntimeError, match=reason) as raised:
        exchange(**other_rank)
    assert raised.value.__cause__ is other_rank.get("listen_error")
    for listener in exchange.listeners:
        assert listener.close.call_count == listener.bind.call_count


def test_rank_that_cannot_list_its_addresses_still_joins_the_exchange(monkeypatch):

    def unlistable():
        raise OSError("no netlink")

    sent = []
    monkeypatch.setattr(transport, "allowed_addresses", unlistable)
    monkeypatch.setattr(transport, "collect_records", lambda record, group, device: sent.append(record) or [record])
    with pytest.raises(RuntimeError, match="Fail to find a usable TCP address for rank=0"):
        transport.bind_control_listener(None, None, 0, 1)
    assert len(sent) == 1
