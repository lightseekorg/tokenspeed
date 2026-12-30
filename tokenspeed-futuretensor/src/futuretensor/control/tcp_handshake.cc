// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <absl/time/time.h>
#include <fmt/format.h>
#include <sys/socket.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/control/tcp_transport.h"
#include "futuretensor/control/timeout.h"
#include "futuretensor/fiber/future.h"

namespace futuretensor {

namespace {

// A single connection should finish sooner than all ranks can start and reach the root.
constexpr absl::Duration kHandshakeTimeout = absl::Seconds(10);
constexpr absl::Duration kInitialConnectionsTimeout = absl::Seconds(30);

}  // namespace

Future<> TcpTransport::HandshakeOutgoing(Outgoing& outgoing, const TcpSocketAddress& remote) {
  const std::int64_t started_ns = MonotonicNanoseconds();
  co_await outgoing.socket.Connect(reinterpret_cast<const sockaddr*>(&remote.storage), remote.length);
  co_await outgoing.socket.WriteAll(std::as_bytes(std::span{&hello_, 1}));
  Hello peer{};
  const std::size_t hello_bytes = co_await outgoing.socket.ReadExactly(std::as_writable_bytes(std::span{&peer, 1}));
  if (hello_bytes != sizeof(peer)) {
    co_return outgoing.Disconnected();
  }
  if (!IsValidHello(peer) || peer.rank != outgoing.peer_rank) {
    co_return Unavailable("Invalid TCP hello from rank={}: check version, session and reported rank={}",
                          outgoing.peer_rank, peer.rank);
  }
  stats_.handshake.Record(MonotonicNanoseconds() - started_ns);
  stats_.outgoing_connections << 1;
  co_return OkStatus();
}

Future<> TcpTransport::HandshakeIncoming(Connection& incoming) {
  const std::int64_t started_ns = MonotonicNanoseconds();
  Hello peer{};
  const std::size_t hello_bytes = co_await incoming.socket.ReadExactly(std::as_writable_bytes(std::span{&peer, 1}));
  if (hello_bytes != sizeof(peer)) {
    co_return incoming.Disconnected();
  }
  if (!IsValidHello(peer)) {
    co_return Unavailable("Invalid incoming TCP hello: check version, session and reported rank={}", peer.rank);
  }
  if (!admitted_peers_.insert(peer.rank).second) {
    co_return Unavailable("Duplicate incoming TCP connection from rank={}", peer.rank);
  }
  incoming.peer_rank = peer.rank;
  incoming.socket.SetName(fmt::format("TCP peer rank={}", peer.rank));
  admitted_.Broadcast();
  co_await incoming.socket.WriteAll(std::as_bytes(std::span{&hello_, 1}));
  stats_.handshake.Record(MonotonicNanoseconds() - started_ns);
  stats_.incoming_connections << 1;
  co_return OkStatus();
}

// The root has no socket to time out for peers that never connect.
Future<> TcpTransport::AwaitInitialConnections(int root_rank) {
  if (rank_ != root_rank) {
    return OkStatus();
  }
  return WithTimeout(MonotonicNow() + kInitialConnectionsTimeout, AllPeersAdmitted(), [root_rank] {
    return Unavailable("Fail to accept all initial TCP connections on root rank={}: timeout={}ms", root_rank,
                       absl::ToInt64Milliseconds(kInitialConnectionsTimeout));
  });
}

Future<> TcpTransport::AllPeersAdmitted() {
  while (!closing_ && admitted_peers_.size() + 1 < endpoints_->size()) {
    co_await admitted_.Wait();
  }
  co_return OkStatus();
}

Future<> TcpTransport::WithHandshakeDeadline(Connection& connection, Future<> handshake) {
  return WithTimeout(MonotonicNow() + kHandshakeTimeout, std::move(handshake), [&connection] {
    Status late = Unavailable("Fail to complete TCP handshake with rank={}: timeout={}ms", connection.peer_rank,
                              absl::ToInt64Milliseconds(kHandshakeTimeout));
    connection.socket.Abort(late);
    return late;
  });
}

bool TcpTransport::IsValidHello(const Hello& peer) const {
  return peer.version == Hello::kVersion && peer.session_token == hello_.session_token && peer.rank >= 0 &&
         std::cmp_less(peer.rank, endpoints_->size()) && peer.rank != rank_;
}

}  // namespace futuretensor
