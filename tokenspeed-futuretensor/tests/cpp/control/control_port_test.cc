// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/control_port.h"

#include <absl/time/time.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/tcp_transport.h"
#include "futuretensor/control/timeout.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/channel.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/loader/load_outcome.h"

namespace futuretensor::test {

namespace {

struct Sum {
  static constexpr ControlKind kKind = ControlKind::kPut;
  struct Reply {
    std::int64_t sum{0};
    std::int64_t caller_rank{0};
  };
  std::int64_t left;
  std::int64_t right;
};

struct Count {
  static constexpr ControlKind kKind = ControlKind::kClaim;
  using Reply = std::vector<std::int64_t>;
  std::int64_t word_count;
};

struct Ranks {
  Status Send(ControlFrame frame) {
    (frame.destination_rank == 0 ? to_first_port : to_second_port).Push(std::move(frame));
    return OkStatus();
  }

  Reactor reactor;
  AbortSource abort;
  Channel<ControlFrame> to_first_port;
  Channel<ControlFrame> to_second_port;
  Receiver<ControlFrame> first_port_frames{to_first_port, abort};
  Receiver<ControlFrame> second_port_frames{to_second_port, abort};
  ControlPort first_port{0, 1, [this](ControlFrame frame) { return Send(std::move(frame)); }, abort};
  ControlPort second_port{1, 2, [this](ControlFrame frame) { return Send(std::move(frame)); }, abort};
  ~Ranks() { abort.Request(Status{StatusCode::kCancelled, "the test has ended"}); }

  Status Run(Future<> caller_fiber) {
    Detach(abort, first_port.Serve(first_port_frames));
    Detach(abort, second_port.Serve(second_port_frames));
    return reactor.Run(std::move(caller_fiber));
  }
};

}  // namespace

CATCH_TEST_CASE("ControlPortTest.ACallResolvesWithTheReplyOfThePeersHandler") {
  Ranks ranks;
  ranks.second_port.Handle<Sum>([](int caller_rank, Sum sum) -> Future<Sum::Reply> {
    return Sum::Reply{.sum = sum.left + sum.right, .caller_rank = caller_rank};
  });
  ranks.second_port.Handle<Count>([](int, Count count) -> Future<Count::Reply> {
    Count::Reply words;
    for (std::int64_t word = 0; word < count.word_count; ++word) {
      words.push_back(word);
    }
    return words;
  });
  const auto caller_fiber = [&]() -> Future<> {
    const Sum::Reply sum = co_await ranks.first_port.Call(1, Sum{2, 3});
    CATCH_CHECK(sum.sum == 5);
    CATCH_CHECK(sum.caller_rank == 0);
    const Count::Reply words = co_await ranks.first_port.Call(1, Count{3});
    CATCH_CHECK(words == (std::vector<std::int64_t>{0, 1, 2}));
    const Count::Reply none = co_await ranks.first_port.Call(1, Count{0});
    CATCH_CHECK(none.empty());
    co_return OkStatus();
  };
  CATCH_CHECK(ranks.Run(caller_fiber()).ok());
}

CATCH_TEST_CASE("ControlPortTest.AReplyFindsItsCallWhenAHandlerWaits") {
  Ranks ranks;
  Condition released{&ranks.abort};
  bool is_first_call = true;
  const auto answer = [&](int, Sum sum) -> Future<Sum::Reply> {
    if (std::exchange(is_first_call, false)) {
      co_await released.Wait();
    }
    co_return Sum::Reply{.sum = sum.left + sum.right};
  };
  ranks.second_port.Handle<Sum>(std::cref(answer));
  const auto caller_fiber = [&]() -> Future<> {
    Future<Sum::Reply> held = ranks.first_port.Call(1, Sum{1, 1});
    const Sum::Reply later = co_await ranks.first_port.Call(1, Sum{2, 2});
    CATCH_CHECK(later.sum == 4);
    CATCH_CHECK_FALSE(held.Available());
    released.Broadcast();
    const Sum::Reply earlier = co_await std::move(held);
    CATCH_CHECK(earlier.sum == 2);
    co_return OkStatus();
  };
  CATCH_CHECK(ranks.Run(caller_fiber()).ok());
}

CATCH_TEST_CASE("ControlPortTest.ASendMayDeliverTheReplyBeforeItReturns") {
  AbortSource abort;
  ControlPort* self = nullptr;
  ControlPort port{0, 1, [&](ControlFrame frame) { return self->Deliver(std::move(frame)); }, abort};
  self = &port;
  port.Handle<Sum>([](int caller_rank, Sum sum) -> Future<Sum::Reply> {
    return Sum::Reply{.sum = sum.left + sum.right, .caller_rank = caller_rank};
  });
  Future<Sum::Reply> reply = port.Call(0, Sum{4, 5});
  CATCH_REQUIRE(reply.Available());
  CATCH_CHECK(std::move(reply).Get()->sum == 9);
}

CATCH_TEST_CASE("ControlPortTest.AFailedSendLeavesNoCallForALateReply") {
  AbortSource abort;
  const Status failure = Unavailable("send failed");
  std::int64_t call_id = 0;
  ControlPort port{0, 1,
                   [&](ControlFrame frame) {
                     call_id = frame.call_id;
                     return failure;
                   },
                   abort};
  Future<Sum::Reply> call = port.Call(1, Sum{1, 2});
  CATCH_REQUIRE(call.Available());
  CATCH_CHECK(std::move(call).Get().status() == failure);
  const Status late = port.Deliver(ControlFrame{.kind = Sum::kKind, .is_reply = true, .call_id = call_id});
  CATCH_CHECK(late.code() == StatusCode::kInternal);
}

CATCH_TEST_CASE("ControlPortTest.AnAbortFailsPendingAndLaterCalls") {
  const Status failure = Unavailable("rank 1 failed");
  constexpr std::array<std::int64_t, 3> sums{3, 7, 11};
  constexpr std::size_t kAbort = sums.size();
  std::array<std::size_t, 4> order{0, 1, 2, kAbort};
  do {
    CATCH_CAPTURE(order);
    Ranks ranks;
    std::array calls{ranks.first_port.Call(1, Sum{1, 2}), ranks.first_port.Call(1, Sum{3, 4}),
                     ranks.first_port.Call(1, Sum{5, 6})};
    std::array<std::int64_t, sums.size()> ids{};
    for (auto& id : ids) {
      const auto request = ranks.to_second_port.TryPop();
      CATCH_REQUIRE(request);
      id = request->call_id;
    }

    std::array<bool, sums.size()> answered{};
    bool aborted = false;
    for (const auto event : order) {
      CATCH_CAPTURE(event);
      if (event == kAbort) {
        ranks.abort.Request(failure);
        aborted = true;
      } else {
        const ControlFrame reply{
            .kind = Sum::kKind, .is_reply = true, .call_id = ids[event], .source_rank = 1, .body = {sums[event], 0}};
        if (!aborted) {
          CATCH_REQUIRE(ranks.first_port.Deliver(reply).ok());
          CATCH_REQUIRE(calls[event].Available());
          answered[event] = true;
        }
        // The reply is either a duplicate or too late.
        CATCH_CHECK(ranks.first_port.Deliver(reply).code() == StatusCode::kInternal);
      }
      for (std::size_t i = 0; i < calls.size(); ++i) {
        CATCH_REQUIRE(calls[i].Available() == (answered[i] || aborted));
      }
    }
    for (std::size_t i = 0; i < calls.size(); ++i) {
      const auto result = std::move(calls[i]).Get();
      if (answered[i]) {
        CATCH_REQUIRE(result.ok());
        CATCH_CHECK(result->sum == sums[i]);
      } else {
        CATCH_CHECK(result.status() == failure);
      }
    }
    auto later = ranks.first_port.Call(1, Sum{1, 2});
    CATCH_REQUIRE(later.Available());
    CATCH_CHECK(std::move(later).Get().status() == failure);
    CATCH_CHECK_FALSE(ranks.to_second_port.TryPop());
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("ControlPortTest.AHandlerThatFailsRequestsTheAbort") {
  Ranks ranks;
  ranks.second_port.Handle<Sum>([](int, Sum) -> Future<Sum::Reply> { return Unavailable("the pool is gone"); });
  const auto caller_fiber = [&]() -> Future<> {
    const StatusOr<Sum::Reply> called = co_await ranks.first_port.Call(1, Sum{1, 2}).AsStatusOr();
    CATCH_CHECK(called.status().message() == "the pool is gone");
    co_return OkStatus();
  };
  CATCH_CHECK(ranks.Run(caller_fiber()).ok());
  CATCH_CHECK(ranks.abort.Reason().message() == "the pool is gone");
}

CATCH_TEST_CASE("ControlPortTest.TheDrainCallerSeesCommitOrRootFailureWhenItResumes") {
  Reactor reactor;
  AbortSource root_abort;
  AbortSource caller_abort;
  LoadOutcome root{kRootRank};
  LoadOutcome outcome{1};
  LoadOutcome last{2};
  Condition all_drained{&root_abort};
  Channel<ControlFrame> replies;
  ControlPort coordinator{kRootRank, 1,
                          [&](ControlFrame frame) {
                            replies.Push(std::move(frame));
                            return OkStatus();
                          },
                          root_abort};
  ControlPort caller{1, 1, [&](ControlFrame frame) { return coordinator.Deliver(std::move(frame)); }, caller_abort};
  coordinator.Handle<RankDrained>([&](int, RankDrained) -> Future<RankDrained::Reply> {
    co_await all_drained.Wait();
    co_return RankDrained::Reply{};
  });
  CATCH_REQUIRE(root.Vote().ok());
  CATCH_REQUIRE(outcome.Vote().ok());
  const auto report = [&]() -> Future<> {
    co_await caller.Call(kRootRank, RankDrained{});
    CATCH_CHECK(outcome.Committed());
    co_return OkStatus();
  };
  auto drained = report();
  CATCH_REQUIRE_FALSE(drained.Available());
  const TcpTransport::Events events{
      .on_peer_failure = [&](int peer, Status reason) { return outcome.PeerFailed(peer, std::move(reason)); },
      .on_commit = [&] { outcome.Commit(); },
      .on_failed = {},
      .on_frame = [&](ControlFrame frame) { CATCH_CHECK(caller.Deliver(std::move(frame)).ok()); },
  };

  Condition connected{&root_abort};
  const Status timeout = Unavailable("last rank did not connect");
  auto admission = WithTimeout(absl::ZeroDuration(), connected.Wait(), [&] {
    connected.Abort(timeout);
    return timeout;
  });
  const Status disconnected = Unavailable("rank 2 disconnected");
  bool root_committed = false;
  bool reply_delivered = false;
  CATCH_SECTION("the last rank misses admission while the first caller waits") {
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_REQUIRE(admission.Available());
    const Status failed = std::move(admission).Get();
    CATCH_REQUIRE(failed == timeout);
    root.Fail(failed);
    root_abort.Request(failed);
  }
  CATCH_SECTION("the last rank cancels before voting") {
    last.Fail(Status{StatusCode::kCancelled, "load cancelled"});
    CATCH_REQUIRE_FALSE(last.Vote().ok());
    CATCH_REQUIRE(root.PeerFailed(2, disconnected));
    root_abort.Request(root.CheckError());
    CATCH_REQUIRE(admission.Available());
    CATCH_CHECK(std::move(admission).Get() == disconnected);
  }
  CATCH_SECTION("the last rank disconnects with the commit reply in flight") {
    connected.Broadcast();
    CATCH_REQUIRE(admission.Available());
    CATCH_REQUIRE(std::move(admission).Get().ok());
    CATCH_REQUIRE(last.Vote().ok());
    CATCH_REQUIRE(root.Commit());
    root_committed = true;
    reply_delivered = GENERATE(false, true);
    all_drained.Broadcast();
    CATCH_REQUIRE_FALSE(root.PeerFailed(2, disconnected));
  }

  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK_FALSE(events.on_peer_failure(2, disconnected));
  CATCH_REQUIRE_FALSE(drained.Available());
  auto reply = replies.TryPop();
  CATCH_CAPTURE(root_committed, reply_delivered);
  CATCH_CHECK(root.Committed() == root_committed);
  CATCH_CHECK(root.ShouldAbort() == !root_committed);
  CATCH_REQUIRE(reply.has_value() == root_committed);
  if (reply_delivered) {
    events.Deliver(std::move(*reply));
  } else if (!reply) {
    all_drained.Broadcast();
    CATCH_CHECK_FALSE(replies.TryPop());
  }
  CATCH_CHECK(drained.Available() == reply_delivered);
  CATCH_CHECK(outcome.Committed() == reply_delivered);
  CATCH_CHECK_FALSE(outcome.ShouldAbort());
  const Status failure = Unavailable("root disconnected");
  const bool abort = events.on_peer_failure(kRootRank, failure);
  CATCH_REQUIRE(abort == !reply_delivered);
  if (abort) {
    caller_abort.Request(outcome.CheckError());
  }
  CATCH_REQUIRE(drained.Available());
  CATCH_CHECK(std::move(drained).Get() == (reply_delivered ? OkStatus() : failure));
  CATCH_CHECK(outcome.ShouldAbort() == !reply_delivered);
  CATCH_CHECK(outcome.Committed() == reply_delivered);
}

CATCH_TEST_CASE("ControlPortTest.RejectsFramesNobodyWaitsFor") {
  Ranks ranks;
  const Status stray_reply =
      ranks.first_port.Deliver(ControlFrame{.kind = Sum::kKind, .is_reply = true, .call_id = 99});
  CATCH_CHECK(stray_reply.code() == StatusCode::kInternal);
  const Status unhandled = ranks.first_port.Deliver(ControlFrame{.kind = Sum::kKind, .call_id = 1});
  CATCH_CHECK(unhandled.code() == StatusCode::kInternal);
}

}  // namespace futuretensor::test
