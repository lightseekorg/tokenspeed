// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/tcp_transport.h"

#include <absl/cleanup/cleanup.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "control/loopback_listener.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/control/tcp_transport_stats.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/channel.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor::test {

namespace {

constexpr std::size_t kMaxTailWords = 4096;

struct Hello {
  std::int64_t session;
  std::int32_t rank;
  std::uint32_t version{1};
};

class RankTransport {
 public:
  ~RankTransport() { Join(); }

  TcpEndpoint Endpoint() const { return listener_.Endpoint(); }

  void Start(int rank, std::int64_t session_token, const std::vector<TcpEndpoint>& endpoints) {
    thread_ = std::jthread([this, rank, session_token, &endpoints] {
      const TcpTransport::Events events{
          .on_peer_failure =
              [this](int failed_rank, const Status&) {
                if (!heeds_peers_) {
                  ignored_peer_ = failed_rank;
                  return false;
                }
                std::lock_guard lock{mutex_};
                failures_.push_back(failed_rank);
                return true;
              },
          .on_commit = [this] { ++commits_; },
          .on_failed =
              [this, rank] {
                std::lock_guard lock{mutex_};
                failures_.push_back(rank);
              },
          .on_frame = [this](ControlFrame frame) { inbox_.Push(std::move(frame)); },
      };
      Reactor reactor;
      TcpTransportStats stats;
      TcpTransport transport{rank, kMaxTailWords, stats};
      AbortSource transport_ended;
      Receiver<ControlFrame> submitted{outbox_, transport_ended};
      const auto submit = [&]() -> Future<> {
        for (;;) {
          transport.Submit(co_await submitted.Pop());
        }
      };
      const auto run = [&]() -> Future<> {
        Future<> submitting = submit();
        Status ended =
            co_await transport.Run(listener_.Fd(), session_token, endpoints, events, /*root_rank=*/0).AsStatus();
        transport_ended.Request(Status{StatusCode::kCancelled, "Transport has ended"});
        static_cast<void>(co_await std::move(submitting).AsStatus());
        co_return ended;
      };
      run_status_ = reactor.Run(run());
    });
  }

  void Send(int peer, ControlFrame frame) {
    frame.destination_rank = peer;
    outbox_.Push(std::move(frame));
  }
  void PushTerminal(ControlKind kind = ControlKind::kShutdown) { outbox_.Push(ControlFrame{.kind = kind}); }

  static bool Eventually(auto done) {
    const auto deadline = MonotonicNow() + absl::Seconds(20);
    while (!done()) {
      if (MonotonicNow() > deadline) {
        return false;
      }
      std::this_thread::yield();
    }
    return true;
  }

  ControlFrame Receive() {
    std::optional<ControlFrame> frame;
    if (!Eventually([&] { return (frame = inbox_.TryPop()).has_value(); })) {
      CATCH_FAIL_CHECK("no control record arrived");
      return {};
    }
    return std::move(*frame);
  }

  bool HearsFailureOf(int rank) {
    return Eventually([&] {
      std::lock_guard lock{mutex_};
      return std::ranges::count(failures_, rank) != 0;
    });
  }

  bool IgnoresFailureOf(int rank) {
    return Eventually([&] { return ignored_peer_ == rank; });
  }
  std::optional<ControlFrame> TryReceive() { return inbox_.TryPop(); }

  void Join() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }

  const std::vector<int>& Failures() const { return failures_; }
  int Commits() const { return commits_; }
  void HeedNoPeer() { heeds_peers_ = false; }
  const Status& RunStatus() const { return run_status_; }

 private:
  LoopbackListener listener_;
  Channel<ControlFrame> outbox_;
  Channel<ControlFrame> inbox_;
  std::jthread thread_;
  std::mutex mutex_;
  std::vector<int> failures_;
  std::atomic<bool> heeds_peers_{true};
  std::atomic<int> ignored_peer_{-1};
  std::atomic<int> commits_{0};
  Status run_status_;
};

std::vector<TcpEndpoint> Endpoints(const std::vector<std::unique_ptr<RankTransport>>& ranks) {
  std::vector<TcpEndpoint> endpoints;
  std::ranges::transform(ranks, std::back_inserter(endpoints), &RankTransport::Endpoint);
  return endpoints;
}

std::vector<std::unique_ptr<RankTransport>> MakeRanks(std::size_t count) {
  std::vector<std::unique_ptr<RankTransport>> ranks;
  std::generate_n(std::back_inserter(ranks), count, [] { return std::make_unique<RankTransport>(); });
  return ranks;
}

std::pair<int, int> ConnectedSocketsAndThoseThatDetectADeadPeer() {
  int connected = 0;
  int detecting = 0;
  for (int fd = 0; fd < 1024; ++fd) {
    sockaddr_storage peer{};
    socklen_t length = sizeof(peer);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &length) != 0 || peer.ss_family != AF_INET) {
      continue;
    }
    ++connected;
    int keepalive = 0;
    int idle_seconds = 0;
    unsigned user_timeout_ms = 0;
    length = sizeof(int);
    ::getsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &keepalive, &length);
    ::getsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle_seconds, &length);
    ::getsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_timeout_ms, &length);
    if (keepalive == 1 && idle_seconds <= 60 && user_timeout_ms != 0 && user_timeout_ms <= 60000) {
      ++detecting;
    }
  }
  return {connected, detecting};
}

}  // namespace

CATCH_TEST_CASE("TcpSocketTest.ParsesAnIPv6Endpoint") {
  const StatusOr<TcpSocketAddress> remote = ParseTcpEndpoint({"::1", 12345});
  CATCH_REQUIRE(remote.ok());
  CATCH_CHECK(remote->length == sizeof(sockaddr_in6));
  const auto* ipv6 = reinterpret_cast<const sockaddr_in6*>(&remote->storage);
  CATCH_CHECK(ipv6->sin6_family == AF_INET6);
  CATCH_CHECK(ntohs(ipv6->sin6_port) == 12345);
  CATCH_CHECK(IN6_IS_ADDR_LOOPBACK(&ipv6->sin6_addr));
}

CATCH_TEST_CASE("ControlFrameStatsTest.CountsReplyTailsAndUnknownKinds") {
  ControlFrameStats stats;
  stats.Record({.kind = ControlKind::kClaim, .is_reply = true, .tail = {7, 9}});
  stats.Record({.kind = static_cast<ControlKind>(255)});

  CATCH_CHECK(stats.frames.value() == 2);
  CATCH_CHECK(stats.bytes.value() == 80);  // Two 32-byte headers and two tail words.
  CATCH_CHECK(stats.replies.value() == 1);
  CATCH_CHECK(stats.Count(ControlKind::kClaim) == 1);
  CATCH_CHECK(stats.Count(ControlKind{}) == 1);
}

CATCH_TEST_CASE("TcpTransportTest.CommitsBeforeDeliveringTheDrainReply") {
  const auto ordinary_reply = GENERATE(ControlKind::kClaim, ControlKind::kPut);
  CATCH_CAPTURE(ordinary_reply);
  int commits = 0;
  std::vector<int> commits_at_delivery;
  const TcpTransport::Events events{
      .on_peer_failure = {},
      .on_commit = [&] { ++commits; },
      .on_failed = {},
      .on_frame = [&](ControlFrame) { commits_at_delivery.push_back(commits); },
  };
  events.Deliver(ControlFrame{.kind = ordinary_reply, .is_reply = true});
  events.Deliver(ControlFrame{.kind = ControlKind::kRankDrained});
  events.Deliver(ControlFrame{.kind = ControlKind::kRankDrained, .is_reply = true});
  CATCH_CHECK(commits_at_delivery == (std::vector<int>{0, 0, 1}));
  CATCH_CHECK(commits == 1);
}

CATCH_TEST_CASE("TcpTransportTest.ExchangesRecordsInBothDirections") {
  auto ranks = MakeRanks(2);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  ranks[0]->Start(0, 42, endpoints);
  ranks[1]->Start(1, 42, endpoints);

  ranks[1]->Send(0, ControlFrame{.kind = ControlKind::kClaim, .call_id = 5, .body = {1 << 20, -5}});
  const ControlFrame request = ranks[0]->Receive();
  CATCH_CHECK(request.kind == ControlKind::kClaim);
  CATCH_CHECK_FALSE(request.is_reply);
  CATCH_CHECK(request.call_id == 5);
  CATCH_CHECK(request.source_rank == 1);
  CATCH_CHECK(request.body == (ControlBody{1 << 20, -5}));
  CATCH_CHECK(request.tail.empty());

  std::vector<std::int64_t> entry_indices(kMaxTailWords);
  std::iota(entry_indices.begin(), entry_indices.end(), 100);
  ranks[0]->Send(1, ControlFrame{.kind = ControlKind::kClaim, .is_reply = true, .call_id = 5, .tail = entry_indices});
  ranks[0]->Send(1, ControlFrame{.kind = ControlKind::kClaim, .is_reply = true, .call_id = 6});
  const ControlFrame batch = ranks[1]->Receive();
  CATCH_CHECK(batch.is_reply);
  CATCH_CHECK(batch.destination_rank == 1);
  CATCH_CHECK(batch.call_id == 5);
  CATCH_CHECK(batch.tail == entry_indices);
  const ControlFrame exhausted = ranks[1]->Receive();
  CATCH_CHECK(exhausted.call_id == 6);
  CATCH_CHECK(exhausted.tail.empty());

  // Both ends of each direction must detect a silent peer.
  CATCH_CHECK(ConnectedSocketsAndThoseThatDetectADeadPeer() == (std::pair{4, 4}));

  ranks[0]->PushTerminal();
  ranks[1]->PushTerminal();
  ranks[0]->Join();
  ranks[1]->Join();
  CATCH_CHECK(ranks[0]->RunStatus().ok());
  CATCH_CHECK(ranks[1]->RunStatus().ok());
  CATCH_CHECK(ranks[0]->Failures().empty());
}

CATCH_TEST_CASE("TcpTransportTest.KeepsPerPeerOrderAcrossManyRecords") {
  auto ranks = MakeRanks(3);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  for (int rank = 0; rank < 3; ++rank) {
    ranks[static_cast<std::size_t>(rank)]->Start(rank, 7, endpoints);
  }
  constexpr std::int64_t kRecordsPerSource = 2000;
  for (std::int64_t i = 0; i < kRecordsPerSource; ++i) {
    for (int source : {1, 2}) {
      ranks[static_cast<std::size_t>(source)]->Send(
          0, ControlFrame{.kind = ControlKind::kTransferOffer, .source_rank = source, .body = {i}});
    }
  }
  std::vector<std::int64_t> next_expected_by_source(3, 0);
  for (std::int64_t i = 0; i < 2 * kRecordsPerSource; ++i) {
    const ControlFrame frame = ranks[0]->Receive();
    CATCH_REQUIRE(frame.body[0] == next_expected_by_source[static_cast<std::size_t>(frame.source_rank)]++);
  }
  for (auto& rank : ranks) {
    rank->PushTerminal();
  }
  for (auto& rank : ranks) {
    rank->Join();
    CATCH_CHECK(rank->RunStatus().ok());
  }
}

CATCH_TEST_CASE("TcpTransportTest.AFailedRankIsReportedOnBothSides") {
  auto ranks = MakeRanks(2);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  ranks[0]->Start(0, 42, endpoints);
  ranks[1]->Start(1, 42, endpoints);
  ranks[1]->Send(0, ControlFrame{.kind = ControlKind::kRankDrained, .source_rank = 1});
  CATCH_CHECK(ranks[0]->Receive().kind == ControlKind::kRankDrained);
  ranks[1]->PushTerminal(ControlKind::kFailed);
  ranks[1]->Join();
  CATCH_CHECK(ranks[1]->Failures() == std::vector<int>{1});
  ranks[0]->PushTerminal(ControlKind::kFailed);
  ranks[0]->Join();
  CATCH_CHECK(ranks[0]->RunStatus().ok());
  CATCH_CHECK(std::ranges::count(ranks[0]->Failures(), 1) == 1);
}

CATCH_TEST_CASE("TcpTransportTest.AFailureBeforeAnyRecordReachesEveryPeer") {
  auto ranks = MakeRanks(3);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  for (int rank = 0; rank < 3; ++rank) {
    ranks[static_cast<std::size_t>(rank)]->Start(rank, 42, endpoints);
  }
  ranks[1]->PushTerminal(ControlKind::kFailed);
  for (const int peer : {0, 2}) {
    RankTransport& rank = *ranks[static_cast<std::size_t>(peer)];
    CATCH_CHECK(rank.HearsFailureOf(1));
    rank.PushTerminal(ControlKind::kFailed);
  }
  for (auto& rank : ranks) {
    rank->Join();
    CATCH_CHECK(rank->RunStatus().ok());
  }
}

CATCH_TEST_CASE("TcpTransportTest.AFailedRankStillTellsPeersAfterAnInvalidEndpoint") {
  RankTransport sender;
  RankTransport receiver;
  const std::vector<TcpEndpoint> endpoints{sender.Endpoint(), {"invalid", 1}, receiver.Endpoint()};
  receiver.Start(2, 42, endpoints);
  sender.Start(0, 42, endpoints);
  sender.PushTerminal(ControlKind::kFailed);
  sender.Join();
  receiver.PushTerminal();
  receiver.Join();

  CATCH_CHECK(sender.RunStatus().code() == StatusCode::kInvalidArgument);
  CATCH_CHECK(receiver.RunStatus().ok());
  CATCH_CHECK(receiver.Failures() == std::vector<int>{0});
}

CATCH_TEST_CASE("TcpTransportTest.AFailureThatIsNotHeededOnlyEndsItsDirection") {
  auto ranks = MakeRanks(3);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  for (int rank = 0; rank < 3; ++rank) {
    ranks[static_cast<std::size_t>(rank)]->Start(rank, 42, endpoints);
  }
  ranks[1]->HeedNoPeer();
  ranks[2]->Send(1, ControlFrame{.kind = ControlKind::kClaim, .source_rank = 2});
  CATCH_CHECK(ranks[1]->Receive().kind == ControlKind::kClaim);
  ranks[2]->PushTerminal(ControlKind::kFailed);
  CATCH_CHECK(ranks[0]->HearsFailureOf(2));
  CATCH_CHECK(ranks[1]->IgnoresFailureOf(2));
  ranks[2]->Join();
  ranks[0]->Send(1, ControlFrame{.kind = ControlKind::kRankDrained, .is_reply = true, .source_rank = 0});
  CATCH_CHECK(ranks[1]->Receive().kind == ControlKind::kRankDrained);
  CATCH_CHECK(ranks[1]->Commits() == 1);
  ranks[0]->PushTerminal(ControlKind::kFailed);
  ranks[1]->PushTerminal();
  for (auto& rank : ranks) {
    rank->Join();
    CATCH_CHECK(rank->RunStatus().ok());
  }
  CATCH_CHECK(ranks[1]->Failures().empty());
}

CATCH_TEST_CASE("TcpTransportTest.AFailedRankThatHasVotedWaitsForWhatTheRootRankSent") {
  auto ranks = MakeRanks(2);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  ranks[0]->Start(0, 42, endpoints);
  ranks[1]->Start(1, 42, endpoints);
  ranks[0]->HeedNoPeer();
  ranks[0]->Send(1, ControlFrame{.kind = ControlKind::kClaim, .is_reply = true, .source_rank = 0});
  CATCH_CHECK(ranks[1]->Receive().kind == ControlKind::kClaim);
  ranks[1]->Send(0, ControlFrame{.kind = ControlKind::kRankDrained, .source_rank = 1});
  CATCH_CHECK(ranks[0]->Receive().kind == ControlKind::kRankDrained);
  ranks[1]->PushTerminal(ControlKind::kFailed);
  // The vote direction has ended, but the reply direction must still carry the commit.
  CATCH_CHECK(ranks[0]->IgnoresFailureOf(1));
  ranks[0]->Send(1, ControlFrame{.kind = ControlKind::kRankDrained, .is_reply = true, .source_rank = 0});
  ranks[0]->PushTerminal();
  for (auto& rank : ranks) {
    rank->Join();
    CATCH_CHECK(rank->RunStatus().ok());
  }
  CATCH_CHECK(ranks[1]->Commits() == 1);
}

CATCH_TEST_CASE("TcpTransportTest.EofInAClaimReplyFailsThePeerWithoutDeliveringAPartialBatch") {
  auto ranks = MakeRanks(2);
  const auto endpoints = Endpoints(ranks);
  const StatusOr<TcpSocketAddress> remote = ParseTcpEndpoint(endpoints[1]);
  CATCH_REQUIRE(remote.ok());
  UniqueFd sender{::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0)};
  CATCH_REQUIRE(sender);
  CATCH_REQUIRE(::connect(sender.Get(), reinterpret_cast<const sockaddr*>(&remote->storage), remote->length) == 0);

  struct PartialReply {
    Hello hello;
    ControlFrameHeader header;
    std::int64_t first_word;
  };
  const ControlFrame reply{.kind = ControlKind::kClaim, .is_reply = true, .tail = {7, 9}};
  const PartialReply prefix{{42, 0}, reply.Header(), reply.tail.front()};
  CATCH_REQUIRE(::send(sender.Get(), &prefix, sizeof(prefix), MSG_NOSIGNAL) == sizeof(prefix));
  CATCH_REQUIRE(::shutdown(sender.Get(), SHUT_WR) == 0);

  RankTransport& receiver = *ranks[1];
  receiver.Start(1, prefix.hello.session, endpoints);
  CATCH_CHECK(receiver.HearsFailureOf(0));
  receiver.PushTerminal();
  receiver.Join();
  CATCH_CHECK(receiver.RunStatus() == Unavailable("TCP connection with rank=0 closed before SHUTDOWN"));
  CATCH_CHECK_FALSE(receiver.TryReceive().has_value());
}

CATCH_TEST_CASE("TcpTransportTest.AnIdleSenderDetectsAReceiverDisconnectWithoutAnotherWrite") {
  LoopbackListener root;
  RankTransport sender;
  const std::vector<TcpEndpoint> endpoints{root.Endpoint(), sender.Endpoint()};
  const Hello hello{42, 0};
  sender.Start(1, hello.session, endpoints);
  absl::Cleanup stop = [&] {
    sender.PushTerminal();
    sender.Join();
  };
  sender.Send(0, ControlFrame{.kind = ControlKind::kClaim, .source_rank = 1});
  UniqueFd receiver;
  CATCH_REQUIRE(RankTransport::Eventually([&] {
    receiver = UniqueFd{::accept4(root.Fd(), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK)};
    return static_cast<bool>(receiver);
  }));
  CATCH_REQUIRE(::send(receiver.Get(), &hello, sizeof(hello), MSG_NOSIGNAL) == sizeof(hello));
  struct {
    Hello hello;
    ControlFrameHeader frame;
  } request{};
  CATCH_REQUIRE(RankTransport::Eventually(
      [&] { return ::recv(receiver.Get(), &request, sizeof(request), MSG_PEEK) == sizeof(request); }));
  CATCH_CHECK(request.frame.kind == ControlKind::kClaim);
  CATCH_REQUIRE(::shutdown(receiver.Get(), SHUT_WR) == 0);
  CATCH_CHECK(sender.HearsFailureOf(0));
  std::move(stop).Invoke();
  CATCH_CHECK(sender.RunStatus() == Unavailable("Receiver rank=0 closed the TCP connection"));
}

bool ConnectionIsRefused(const TcpEndpoint& endpoint) {
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(static_cast<std::uint16_t>(endpoint.second));
  ::inet_pton(AF_INET, endpoint.first.c_str(), &address.sin_addr);
  for (int attempt = 0; attempt < 500; ++attempt) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    const int connected = ::connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address));
    const int error = errno;
    ::close(fd);
    // Connections racing shutdown may succeed or reset before later attempts are refused.
    if (connected != 0 && error == ECONNREFUSED) {
      return true;
    }
    absl::SleepFor(absl::Milliseconds(10));
  }
  return false;
}

CATCH_TEST_CASE("TcpTransportTest.ARankThatIsClosingRefusesConnections") {
  auto ranks = MakeRanks(2);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  ranks[0]->Start(0, 42, endpoints);
  ranks[1]->Start(1, 42, endpoints);
  ranks[0]->HeedNoPeer();
  ranks[0]->Send(1, ControlFrame{.kind = ControlKind::kClaim, .is_reply = true, .source_rank = 0});
  CATCH_CHECK(ranks[1]->Receive().kind == ControlKind::kClaim);
  ranks[1]->Send(0, ControlFrame{.kind = ControlKind::kRankDrained, .source_rank = 1});
  CATCH_CHECK(ranks[0]->Receive().kind == ControlKind::kRankDrained);
  // Rank 1 stays in shutdown while waiting for the root.
  ranks[1]->PushTerminal(ControlKind::kFailed);
  CATCH_CHECK(ConnectionIsRefused(endpoints[1]));
  ranks[0]->PushTerminal();
  for (auto& rank : ranks) {
    rank->Join();
  }
}

CATCH_TEST_CASE("TcpTransportTest.APeerOfAnotherSessionIsTurnedAway") {
  auto ranks = MakeRanks(2);
  const std::vector<TcpEndpoint> endpoints = Endpoints(ranks);
  ranks[0]->Start(0, 42, endpoints);
  ranks[1]->Start(1, 43, endpoints);
  ranks[1]->Send(0, ControlFrame{.kind = ControlKind::kRankDrained, .source_rank = 1});
  ranks[1]->Join();
  CATCH_CHECK(ranks[1]->RunStatus().code() == StatusCode::kUnavailable);
  ranks[0]->PushTerminal();
  ranks[0]->Join();
  CATCH_CHECK(ranks[0]->RunStatus().ok());
  CATCH_CHECK(ranks[0]->Failures().empty());
}

}  // namespace futuretensor::test
