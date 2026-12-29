// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#include "futuretensor/control/control_protocol.h"

namespace futuretensor {

template <typename Payload>
void PackControlPayload(Payload payload, ControlFrame& frame) {
  if constexpr (std::same_as<Payload, std::vector<std::int64_t>>) {
    frame.tail = std::move(payload);
  } else if constexpr (!std::is_empty_v<Payload>) {
    static_assert(std::is_trivially_copyable_v<Payload> && sizeof(Payload) <= sizeof(frame.body));
    std::memcpy(frame.body.data(), &payload, sizeof(Payload));
  }
}

template <typename Payload>
Payload UnpackControlPayload(ControlFrame& frame) {
  if constexpr (std::same_as<Payload, std::vector<std::int64_t>>) {
    return std::move(frame.tail);
  } else {
    Payload payload{};
    if constexpr (!std::is_empty_v<Payload>) {
      static_assert(std::is_trivially_copyable_v<Payload> && sizeof(Payload) <= sizeof(frame.body));
      std::memcpy(static_cast<void*>(&payload), frame.body.data(), sizeof(Payload));
    }
    return payload;
  }
}

}  // namespace futuretensor
