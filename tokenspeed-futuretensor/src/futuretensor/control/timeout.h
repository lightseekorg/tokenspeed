// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <absl/time/time.h>

#include <memory>
#include <utility>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/reactor.h"

namespace futuretensor {

// The operation retains its captures until it resolves. On timeout, `on_timeout` must abort the pending
// wait with the same failure it returns.
template <typename F>
Future<> WithTimeout(absl::Duration deadline, Future<> operation, F on_timeout) {
  struct Race {
    Promise<> done;
    Timer timer;
  };
  if (operation.Available()) {
    return operation;
  }
  const auto race = std::make_shared<Race>();
  Future<> result = race->done.GetFuture();
  race->timer.Arm(deadline, [race, on_timeout = std::move(on_timeout)]() mutable {
    Status failure = on_timeout();
    // Aborting the operation may already have resolved the promise.
    race->done.SetError(std::move(failure));
  });
  std::move(operation)
      .ThenWrapped([race](Status&& outcome) {
        race->timer.Cancel();
        race->done.SetOutcome(std::move(outcome));
      })
      .Ignore();
  return result;
}

}  // namespace futuretensor
