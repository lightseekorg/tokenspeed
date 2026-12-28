// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/tcp_transport.h"

#include <absl/cleanup/cleanup.h>
#include <fmt/format.h>
#include <sys/socket.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/control/tcp_transport_stats.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

namespace {

bool IsTerminal(ControlKind kind) { return kind == ControlKind::kShutdown || kind == ControlKind::kFailed; }

}  // namespace

TcpTransport::Connection::Connection(UniqueFd socket_fd, int peer_rank, AbortSource& abort)
    // NOLINTNEXTLINE(whitespace/indent_namespace)
    : socket{std::move(socket_fd), peer_rank < 0 ? "TCP connection" : fmt::format("TCP peer rank={}", peer_rank),
             &abort},          // NOLINT(whitespace/indent_namespace)
      peer_rank{peer_rank} {}  // NOLINT(whitespace/indent_namespace)

Status TcpTransport::Connection::Disconnected() const {
  return Unavailable("TCP connection with rank={} closed before SHUTDOWN", peer_rank);
}

TcpTransport::TcpTransport(int rank, std::size_t max_tail_words, TcpTransportStats& stats)
    : rank_(rank), max_tail_words_(max_tail_words), stats_(stats) {}

void TcpTransport::Submit(ControlFrame frame) {
  submitted_frames_.push_back(QueuedFrame{std::move(frame), MonotonicNanoseconds()});
  submitted_queue_peak_ << static_cast<std::int64_t>(submitted_frames_.size());
  frame_submitted_.Broadcast();
}

Future<> TcpTransport::Run(int listener_fd, std::int64_t session_token, const std::vector<TcpEndpoint>& endpoints,
                           const Events& events, int root_rank) {
  endpoints_ = &endpoints;
  hello_ = {session_token, rank_};
  events_ = &events;
  root_rank_ = root_rank;
  listener_fd_ = listener_fd;
  listener_ = PollableFd::Borrow(listener_fd, "TCP listener", &abort_);
  Status ended =
      co_await RunFibers(abort_, RouteSubmittedFrames(), AcceptConnections(), AwaitInitialConnections(root_rank))
          .AsStatus();
  // Join all directions before the caller can destroy the borrowed state.
  abort_.Request(Status{StatusCode::kCancelled, "TCP transport has ended"});
  static_cast<void>(co_await outgoing_fibers_.Join().AsStatus());
  static_cast<void>(co_await incoming_fibers_.Join().AsStatus());
  stats_.submitted_queue_peak << submitted_queue_peak_.value();
  co_return ended;
}

Future<> TcpTransport::RouteSubmittedFrames() {
  Status closing;
  for (;;) {
    while (submitted_frames_.empty()) {
      co_await frame_submitted_.Wait();
    }
    QueuedFrame queued = std::move(submitted_frames_.front());
    submitted_frames_.pop_front();
    const ControlFrame& frame = queued.frame;
    if (IsTerminal(frame.kind)) {
      // A setup error for one peer must not abort terminal writes to the others.
      closing = StartClosing(frame);
      break;
    }
    voted_ = voted_ || (frame.kind == ControlKind::kRankDrained && !frame.is_reply);
    co_await Send(std::move(queued.frame), queued.enqueued_ns);
  }
  co_await outgoing_fibers_.Join();
  if (!rank_failed_) {
    co_await incoming_fibers_.Join();
    co_return OkStatus();
  }
  // A commit reply may already be in flight when a voter fails locally.
  while (voted_ && root_direction_open_) {
    co_await root_direction_ended_.Wait();
  }
  co_return closing;
}

Status TcpTransport::Send(ControlFrame frame, std::int64_t enqueued_ns) {
  const int peer = static_cast<int>(frame.destination_rank);
  const auto outgoing = outgoing_by_peer_.find(peer);
  if (outgoing == outgoing_by_peer_.end()) {
    return OpenOutgoing(peer, std::move(frame), enqueued_ns);
  }
  Enqueue(outgoing->second, std::move(frame), enqueued_ns);
  return OkStatus();
}

// Enqueue may resume a fiber that destroys `outgoing`.
void TcpTransport::Enqueue(Outgoing& outgoing, ControlFrame frame, std::int64_t enqueued_ns) {
  outgoing.unwritten_frames.push_back(QueuedFrame{std::move(frame), enqueued_ns});
  stats_.outgoing_queue_peak << static_cast<std::int64_t>(outgoing.unwritten_frames.size());
  outgoing.queued.Broadcast();
}

Status TcpTransport::StartClosing(const ControlFrame& terminal) {
  closing_ = true;
  rank_failed_ = terminal.kind == ControlKind::kFailed;
  listener_.Close();
  // On Linux, shutdown rejects new connections and resets queued ones without closing the caller's fd.
  ::shutdown(listener_fd_, SHUT_RDWR);
  admitted_.Broadcast();
  // Notify even unconnected peers on local failure. A received failure needs no new connections.
  Status opened;
  const std::int64_t enqueued_ns = MonotonicNanoseconds();
  for (int peer = 0; std::cmp_less(peer, endpoints_->size()); ++peer) {
    if (const auto outgoing = outgoing_by_peer_.find(peer); outgoing != outgoing_by_peer_.end()) {
      Enqueue(outgoing->second, terminal, enqueued_ns);
    } else if (rank_failed_ && !peer_failed_ && peer != rank_) {
      opened.Update(OpenOutgoing(peer, terminal, enqueued_ns));
    }
  }
  if (rank_failed_) {
    events_->on_failed();
  }
  return opened;
}

Result<> TcpTransport::OpenOutgoing(int peer, ControlFrame first_frame, std::int64_t enqueued_ns) {
  if (peer < 0 || std::cmp_greater_equal(peer, endpoints_->size())) {
    co_return Internal("Unknown destination rank={} for control frame", peer);
  }
  const TcpSocketAddress remote = co_await ParseTcpEndpoint((*endpoints_)[static_cast<std::size_t>(peer)]);
  UniqueFd socket{::socket(remote.storage.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)};
  if (!socket) {
    co_return ErrnoStatus("Fail to create TCP socket", errno);
  }
  co_await PrepareTcpSocket(socket);
  Outgoing& outgoing = outgoing_by_peer_.try_emplace(peer, std::move(socket), peer, abort_).first->second;
  outgoing.unwritten_frames.push_back(QueuedFrame{std::move(first_frame), enqueued_ns});
  stats_.outgoing_queue_peak << static_cast<std::int64_t>(outgoing.unwritten_frames.size());
  // An immediate failure can destroy `outgoing`.
  outgoing_fibers_.Add(ServeOutgoing(outgoing, remote));
  co_return OkStatus();
}

Future<> TcpTransport::ServeOutgoing(Outgoing& outgoing, TcpSocketAddress remote) {
  const int peer = outgoing.peer_rank;
  const absl::Cleanup close = [this, peer] { outgoing_by_peer_.erase(peer); };
  Status ended = co_await WriteFrames(outgoing, remote).AsStatus();
  co_return DirectionEnded(peer, std::move(ended));
}

Status TcpTransport::DirectionEnded(int peer, Status ended) {
  if (ended.ok() || abort_.Requested()) {
    return ended;
  }
  // One unreachable peer must not prevent delivery of kFailed to the others.
  if (rank_failed_ || !events_->on_peer_failure(peer, ended)) {
    return OkStatus();
  }
  return ended;
}

Future<> TcpTransport::WriteFrames(Outgoing& outgoing, TcpSocketAddress remote) {
  co_await WithHandshakeDeadline(outgoing, HandshakeOutgoing(outgoing, remote));
  // Closing the socket cancels this detached wait.
  Detach(abort_, ReceiverGone(outgoing));
  for (;;) {
    while (outgoing.unwritten_frames.empty()) {
      co_await outgoing.queued.Wait();
    }
    const QueuedFrame& queued = outgoing.unwritten_frames.front();
    const ControlFrame& being_written = queued.frame;
    stats_.frame_queue.Record(MonotonicNanoseconds() - queued.enqueued_ns);
    const ControlFrameHeader header = being_written.Header();
    co_await outgoing.socket.WriteAll(std::as_bytes(std::span{&header, 1}),
                                      std::as_bytes(std::span{being_written.tail}));
    stats_.sent.Record(being_written);
    if (IsTerminal(being_written.kind)) {
      co_return OkStatus();
    }
    outgoing.unwritten_frames.pop_front();
  }
}

Future<> TcpTransport::ReceiverGone(Outgoing& outgoing) {
  const int peer = outgoing.peer_rank;
  co_await outgoing.socket.Readable();
  co_return DirectionEnded(peer, Unavailable("Receiver rank={} closed the TCP connection", peer));
}

Future<> TcpTransport::AcceptConnections() {
  for (;;) {
    StatusOr<UniqueFd> socket = co_await listener_.Accept().AsStatusOr();
    if (!socket.ok()) {
      co_return closing_ ? OkStatus() : socket.status();
    }
    co_await PrepareTcpSocket(*socket);
    incoming_fibers_.Add(ServeIncoming(std::move(*socket)));
  }
}

Future<> TcpTransport::ServeIncoming(UniqueFd socket) {
  Connection incoming{std::move(socket), -1, abort_};
  // Drop failures before a valid hello without blaming a peer.
  const Status handshake = co_await WithHandshakeDeadline(incoming, HandshakeIncoming(incoming)).AsStatus();
  if (!handshake.ok()) {
    co_return incoming.peer_rank < 0 ? OkStatus() : DirectionEnded(incoming.peer_rank, handshake);
  }
  root_direction_open_ = root_direction_open_ || incoming.peer_rank == root_rank_;
  Status ended = co_await ReadFrames(incoming).AsStatus();
  if (incoming.peer_rank == root_rank_) {
    root_direction_open_ = false;
    root_direction_ended_.Broadcast();
  }
  co_return DirectionEnded(incoming.peer_rank, std::move(ended));
}

Future<> TcpTransport::ReadFrames(Connection& incoming) {
  for (;;) {
    ControlFrameHeader header{};
    const std::size_t header_bytes =
        co_await incoming.socket.ReadExactly(std::as_writable_bytes(std::span{&header, 1}));
    if (header_bytes != sizeof(header)) {
      co_return incoming.Disconnected();
    }
    ControlFrame frame = co_await ControlFrame::FromHeader(header, max_tail_words_, incoming.peer_rank, rank_);
    const std::span<std::byte> tail = std::as_writable_bytes(std::span{frame.tail});
    const std::size_t tail_bytes = co_await incoming.socket.ReadExactly(tail);
    if (tail_bytes != tail.size()) {
      co_return incoming.Disconnected();
    }
    stats_.received.Record(frame);
    if (IsTerminal(frame.kind)) {
      if (frame.kind == ControlKind::kFailed &&
          events_->on_peer_failure(incoming.peer_rank,
                                   Unavailable("Fail to load tensors on rank={}", incoming.peer_rank))) {
        peer_failed_ = true;
      }
      co_return OkStatus();
    }
    events_->Deliver(std::move(frame));
  }
}

}  // namespace futuretensor
