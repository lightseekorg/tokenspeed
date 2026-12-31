// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <absl/time/time.h>

#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "control/loopback_listener.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/control/tcp_transport.h"
#include "futuretensor/control/tcp_transport_stats.h"
#include "futuretensor/fiber/reactor.h"
#include "support/fake_clock.h"

namespace futuretensor::test {

CATCH_TEST_CASE("TcpTransportTest.TimesOutWhenAPeerNeverJoinsOrAnswers") {
  LoopbackListener root;
  LoopbackListener peer;
  const std::vector<TcpEndpoint> endpoints{root.Endpoint(), peer.Endpoint()};
  Reactor reactor;
  TcpTransportStats stats;
  int failed_peer = -1;
  const TcpTransport::Events events{
      .on_peer_failure =
          [&](int rank, Status) {
            failed_peer = rank;
            return true;
          },
      .on_commit = [] { CATCH_FAIL_CHECK("unexpected commit"); },
      .on_failed = [] { CATCH_FAIL_CHECK("unexpected local failure"); },
      .on_frame = [](ControlFrame) { CATCH_FAIL_CHECK("unexpected frame"); },
  };
  const auto expire = [&](TcpTransport& transport, int listener) {
    auto running = transport.Run(listener, 42, endpoints, events, /*root_rank=*/0);
    CATCH_REQUIRE_FALSE(running.Available());
    // Advance past both the handshake and initial admission deadlines.
    FakeClock clock;
    clock.Advance(absl::Seconds(60));
    return reactor.Run(std::move(running));
  };
  CATCH_SECTION("no initial connection to root") {
    TcpTransport transport{0, 1, stats};
    const Status ended = expire(transport, root.Fd());
    CATCH_CHECK(ended.code() == StatusCode::kUnavailable);
    CATCH_CHECK(ended.message().contains("initial TCP connections"));
    CATCH_CHECK(failed_peer == -1);
  }
  CATCH_SECTION("root listens but never completes the handshake") {
    TcpTransport transport{1, 1, stats};
    transport.Submit(ControlFrame{.kind = ControlKind::kClaim, .source_rank = 1, .destination_rank = 0});
    const Status ended = expire(transport, peer.Fd());
    CATCH_CHECK(ended.code() == StatusCode::kUnavailable);
    CATCH_CHECK(ended.message().contains("TCP handshake"));
    CATCH_CHECK(failed_peer == 0);
  }
}

}  // namespace futuretensor::test
