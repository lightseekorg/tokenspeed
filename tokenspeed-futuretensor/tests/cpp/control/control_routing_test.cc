// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/control_routing.h"

#include <utility>

#include "base/test_macros.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_port.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/fiber/abort_source.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ControlRoutingTest.AClaimGoesToTheCoordinatorAndItsReplyGoesBackToStorage") {
  AbortSource abort;
  ControlFrame request;
  ControlPort storage{1, kStorageIoPort,
                      [&](ControlFrame frame) {
                        request = std::move(frame);
                        return OkStatus();
                      },
                      abort};
  auto claim = storage.Call(0, ClaimRequest{});
  CATCH_CHECK(RecipientPort(request) == kCoordinatorPort);
  ControlFrame reply{.kind = request.kind, .is_reply = true, .call_id = request.call_id};
  CATCH_CHECK(RecipientPort(reply) == kStorageIoPort);
  CATCH_CHECK(storage.Deliver(std::move(reply)).ok());
  CATCH_CHECK(claim.Available());
}

}  // namespace futuretensor::test
