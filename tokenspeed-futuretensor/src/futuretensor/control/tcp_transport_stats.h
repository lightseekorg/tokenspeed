// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <babylon/concurrent/counter.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "futuretensor/base/stats.h"
#include "futuretensor/control/control_protocol.h"

namespace futuretensor {

struct ControlFrameStats {
  babylon::ConcurrentAdder frames;
  babylon::ConcurrentAdder bytes;
  babylon::ConcurrentAdder replies;

  void Record(const ControlFrame& frame) {
    frames << 1;
    bytes << static_cast<std::int64_t>(sizeof(ControlFrameHeader) + frame.tail.size() * sizeof(std::int64_t));
    if (frame.is_reply) {
      replies << 1;
    }
    by_kind_[Slot(frame.kind)] << 1;
  }

  std::int64_t Count(ControlKind kind) const { return by_kind_[Slot(kind)].value(); }

 private:
  // Unknown wire kinds share slot zero.
  std::size_t Slot(ControlKind kind) const {
    const auto slot = static_cast<std::size_t>(kind);
    return slot < by_kind_.size() ? slot : 0;
  }

  std::array<babylon::ConcurrentAdder, static_cast<std::size_t>(ControlKind::kPut) + 1> by_kind_;
};

struct TcpTransportStats {
  DurationStat handshake;
  DurationStat frame_queue;
  ControlFrameStats sent;
  ControlFrameStats received;
  babylon::ConcurrentAdder outgoing_connections;
  babylon::ConcurrentAdder incoming_connections;
  babylon::ConcurrentMaxer outgoing_queue_peak;
  babylon::ConcurrentMaxer submitted_queue_peak;
};

}  // namespace futuretensor
