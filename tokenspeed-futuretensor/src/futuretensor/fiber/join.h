// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <utility>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/fiber_group.h"
#include "futuretensor/fiber/future.h"

namespace futuretensor {

// `abort` must outlive the operation. Ignore kCancelled during teardown.
inline void Detach(AbortSource& abort, Future<> operation) {
  std::move(operation)
      .ThenWrapped([&abort](Status&& ended) {
        if (!ended.ok() && ended.code() != StatusCode::kCancelled) {
          abort.Request(std::move(ended));
        }
      })
      .Ignore();
}

// Wait for every fiber, even after the first failure aborts the group.
template <typename... Fibers>
Future<> RunFibers(AbortSource& abort, Fibers... fibers) {
  FiberGroup group{abort};
  (group.Add(std::move(fibers)), ...);
  co_return co_await group.Join().AsStatus();
}

}  // namespace futuretensor
