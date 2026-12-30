// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/channel.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/fiber/receiver.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ChannelTest.CarriesMoveOnlyValuesAndFreesUnconsumedOnes") {
  Channel<std::unique_ptr<int>> channel;
  channel.Push(std::make_unique<int>(7));
  channel.Push(std::make_unique<int>(8));
  const auto value = channel.TryPop();
  CATCH_REQUIRE(value);
  CATCH_CHECK(**value == 7);
}

CATCH_TEST_CASE("ChannelTest.OneProducerOneConsumer") {
  constexpr std::int64_t kCount = 200000;
  Channel<std::int64_t> channel;
  std::jthread producer([&channel] {
    for (std::int64_t i = 0; i < kCount; ++i) {
      channel.Push(i);
    }
  });
  std::int64_t expected = 0;
  while (expected < kCount) {
    if (const auto value = channel.TryPop()) {
      CATCH_REQUIRE(*value == expected);
      ++expected;
    } else {
      std::this_thread::yield();
    }
  }
  producer.join();
  CATCH_CHECK(channel.TryPop() == std::nullopt);
}

CATCH_TEST_CASE("ReceiverTest.AbortFailsTheNextWaitAndLeavesQueuedValuesForDraining") {
  Reactor reactor;
  AbortSource abort;
  Channel<int> channel;
  Receiver<int> receiver{channel, abort};
  int first = 0;
  const auto receive = [&]() -> Future<> {
    first = co_await receiver.Pop();
    co_await receiver.Pop();
    co_return OkStatus();
  };
  Future<> done = receive();
  channel.Push(1);
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_REQUIRE(first == 1);
  CATCH_REQUIRE_FALSE(done.Available());

  channel.Push(2);
  const Status failure = Unavailable("peer disconnected");
  abort.Request(failure);
  CATCH_REQUIRE(done.Available());
  CATCH_CHECK(std::move(done).Get() == failure);
  Future<int> next = receiver.Pop();
  CATCH_REQUIRE(next.Available());
  CATCH_CHECK(std::move(next).Get().status() == failure);
  CATCH_CHECK(receiver.TryPop() == 2);
  CATCH_CHECK(receiver.TryPop() == std::nullopt);
}

}  // namespace futuretensor::test
