// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <babylon/concurrent/counter.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/control/tcp_transport_stats.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/fiber_group.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/pollable_fd.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

// Each direction opens on demand and ends with kShutdown or kFailed. Earlier EOF or socket errors
// signal peer failure. The transport owns the data sockets and runs on the caller's reactor.
// The caller retains the listener until Run() finishes.
class TcpTransport {
 public:
  TcpTransport(int rank, std::size_t max_tail_words, TcpTransportStats& stats);
  TcpTransport(const TcpTransport&) = delete;
  TcpTransport& operator=(const TcpTransport&) = delete;

  struct Events {
    // Return false to end only the affected direction.
    std::function<bool(int peer, Status failure)> on_peer_failure;
    std::function<void()> on_commit;
    std::function<void()> on_failed;
    std::function<void(ControlFrame)> on_frame;

    void Deliver(ControlFrame&& frame) const {
      // Delivery can resume the caller inline.
      if (frame.kind == ControlKind::kRankDrained && frame.is_reply) {
        on_commit();
      }
      on_frame(std::move(frame));
    }
  };

  // Frames may be queued before Run().
  void Submit(ControlFrame frame);

  // Call once. The endpoint list and callbacks must outlive the returned operation.
  Future<> Run(int listener_fd, std::int64_t session_token, const std::vector<TcpEndpoint>& endpoints,
               const Events& events, int root_rank);

 private:
  struct Connection {
    Connection(UniqueFd socket_fd, int peer_rank, AbortSource& abort);

    Status Disconnected() const;

    PollableFd socket;
    // -1 for an incoming connection until its hello is validated.
    int peer_rank;
  };

  struct QueuedFrame {
    ControlFrame frame;
    std::int64_t enqueued_ns{0};
  };

  struct Outgoing : Connection {
    Outgoing(UniqueFd socket_fd, int peer_rank, AbortSource& abort)
        : Connection{std::move(socket_fd), peer_rank, abort}, queued{&abort} {}

    std::deque<QueuedFrame> unwritten_frames{};
    Condition queued;
  };

  Future<> RouteSubmittedFrames();
  Future<> AcceptConnections();
  Future<> AwaitInitialConnections(int root_rank);
  Future<> AllPeersAdmitted();

  Status Send(ControlFrame frame, std::int64_t enqueued_ns);
  void Enqueue(Outgoing& outgoing, ControlFrame frame, std::int64_t enqueued_ns);
  Status StartClosing(const ControlFrame& terminal);

  Result<> OpenOutgoing(int peer, ControlFrame first_frame, std::int64_t enqueued_ns);
  Future<> ServeOutgoing(Outgoing& outgoing, TcpSocketAddress remote);
  Future<> WriteFrames(Outgoing& outgoing, TcpSocketAddress remote);
  Future<> HandshakeOutgoing(Outgoing& outgoing, const TcpSocketAddress& remote);
  Future<> ReceiverGone(Outgoing& outgoing);

  Future<> ServeIncoming(UniqueFd socket);
  Future<> ReadFrames(Connection& incoming);
  Status DirectionEnded(int peer, Status ended);
  Future<> HandshakeIncoming(Connection& incoming);

  static Future<> WithHandshakeDeadline(Connection& connection, Future<> handshake);
  // A nonzero version in the old rank's high word rejects mismatched frame sizes at handshake.
  struct Hello {
    static constexpr std::uint32_t kVersion = 1;
    std::int64_t session_token;
    std::int32_t rank;
    std::uint32_t version{kVersion};
  };
  static_assert(sizeof(Hello) == 16);
  bool IsValidHello(const Hello& peer) const;

  int rank_;
  std::size_t max_tail_words_;

  const std::vector<TcpEndpoint>* endpoints_{nullptr};
  Hello hello_{};
  const Events* events_{nullptr};
  int root_rank_{0};

  // Must outlive all subscriptions.
  AbortSource abort_;
  int listener_fd_{-1};
  PollableFd listener_;
  std::deque<QueuedFrame> submitted_frames_;
  Condition frame_submitted_{&abort_};
  Condition admitted_{&abort_};
  Condition root_direction_ended_{&abort_};
  FiberGroup outgoing_fibers_{abort_};
  FiberGroup incoming_fibers_{abort_};
  std::unordered_map<int, Outgoing> outgoing_by_peer_;
  std::unordered_set<int> admitted_peers_;
  bool closing_{false};
  bool rank_failed_{false};
  bool peer_failed_{false};
  bool voted_{false};
  bool root_direction_open_{false};
  TcpTransportStats& stats_;
  babylon::ConcurrentMaxer submitted_queue_peak_;
};

}  // namespace futuretensor
