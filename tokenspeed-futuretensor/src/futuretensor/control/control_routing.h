// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include "futuretensor/control/control_port.h"
#include "futuretensor/control/control_protocol.h"

namespace futuretensor {

inline constexpr int kCoordinatorPort = 1;
inline constexpr int kStorageIoPort = 2;
inline constexpr int kDeviceManagerPort = 3;

// Reply routing follows the call ID because requests and replies share a kind.
inline int RecipientPort(const ControlFrame& frame) {
  if (frame.is_reply) {
    return ControlPort::CallerPortOf(frame);
  }
  switch (frame.kind) {
    case ControlKind::kClaim:
    case ControlKind::kRankDrained:
      return kCoordinatorPort;
    case ControlKind::kTransferOffer:
    case ControlKind::kPut:
      return kDeviceManagerPort;
    default:
      return 0;
  }
}

}  // namespace futuretensor
