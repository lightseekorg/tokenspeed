// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/pollable_fd.h"

#include <sys/socket.h>

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <utility>

#include "base/test_macros.h"
#include "fiber/fiber_test_helpers.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/reactor.h"

namespace futuretensor::test {

CATCH_TEST_CASE("PollableFdTest.TransfersBytesAndReportsTheEndOfTheStream") {
  Reactor reactor;
  SocketPair pair;
  std::string sent(4 << 20, 'x');
  const std::size_t split = sent.size() / 2;
  sent[split] = 'z';
  sent.back() = 'y';
  std::string received(sent.size() + 1, '\0');
  std::size_t count = 0;
  const auto write = [&]() -> Future<> {
    const auto bytes = std::as_bytes(std::span{sent});
    co_await pair.left.WriteAll(bytes.first(split), bytes.subspan(split));
    pair.left.Close();
    co_return OkStatus();
  };
  const auto read = [&]() -> Future<> {
    count = co_await pair.right.ReadExactly(std::as_writable_bytes(std::span{received}));
    co_return OkStatus();
  };
  AbortSource abort;
  CATCH_CHECK(reactor.Run(RunFibers(abort, write(), read())).ok());
  CATCH_CHECK(count == sent.size());
  received.pop_back();
  CATCH_CHECK(received == sent);

  const Status broken = reactor.Run(pair.right.WriteAll(std::as_bytes(std::span{sent})));
  CATCH_CHECK(broken.code() == StatusCode::kUnavailable);
  CATCH_INFO(broken.message());
  CATCH_CHECK(broken.message().starts_with("Fail to send to right: "));
}

CATCH_TEST_CASE("PollableFdTest.ClosingFailsTheWaitInProgress") {
  Reactor reactor;
  SocketPair pair;
  Future<> waiting = pair.left.Readable();
  const auto close_registered_wait = [&]() -> Future<> {
    // The reactor hands the wait to epoll between its first two passes.
    co_await reactor.Yield();
    co_await reactor.Yield();
    pair.left.Close();
    co_return OkStatus();
  };
  AbortSource abort;
  const Status ended = reactor.Run(RunFibers(abort, std::move(waiting), close_registered_wait()));
  CATCH_CHECK(ended.code() == StatusCode::kCancelled);
  CATCH_CHECK(reactor.Run(pair.left.Readable()).code() == StatusCode::kCancelled);
}

CATCH_TEST_CASE("PollableFdTest.AnAbortFailsTheWaitWithItsReason") {
  Reactor reactor;
  AbortSource abort;
  std::array<int, 2> descriptors{};
  CATCH_REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, descriptors.data()) == 0);
  PollableFd left{UniqueFd{descriptors[0]}, "left", &abort};
  const UniqueFd right{descriptors[1]};
  Future<> failing = FailAfter(reactor.Yield(), Unavailable("disk gone"));
  const Status ended = reactor.Run(RunFibers(abort, left.Readable(), std::move(failing)));
  CATCH_CHECK(ended.message() == "disk gone");
}

}  // namespace futuretensor::test
