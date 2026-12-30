// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "futuretensor/base/status.h"

namespace futuretensor {

enum class ControlKind : std::uint16_t {
  kClaim = 1,
  kTransferOffer,
  kRankDrained,
  kFailed,
  kShutdown,
  kPut,
};

// A transfer offer or put needs two words. Claim replies use a variable-length tail.
using ControlBody = std::array<std::int64_t, 2>;

// Native byte order. The TCP handshake identifies both ranks.
struct ControlFrameHeader {
  ControlKind kind;
  std::uint16_t is_reply;
  std::int32_t tail_words;
  std::int64_t call_id;
  ControlBody body;
};
static_assert(sizeof(ControlFrameHeader) == 32);

struct ControlFrame {
  ControlKind kind{};
  bool is_reply{false};
  std::int64_t call_id{0};
  std::int64_t source_rank{0};
  std::int64_t destination_rank{0};
  ControlBody body{};
  std::vector<std::int64_t> tail{};

  ControlFrameHeader Header() const;
  // The tail is sized but not filled.
  static Result<ControlFrame> FromHeader(const ControlFrameHeader& header, std::size_t max_tail_words, int source_rank,
                                         int destination_rank);
};

// An empty reply ends the rank's claims.
struct ClaimRequest {
  static constexpr ControlKind kKind = ControlKind::kClaim;
  using Reply = std::vector<std::int64_t>;

  std::int64_t free_staging_bytes{0};
};

// The reply commits the load after every rank drains.
struct RankDrained {
  static constexpr ControlKind kKind = ControlKind::kRankDrained;
  struct Reply {};
};

struct TransferOffer {
  static constexpr ControlKind kKind = ControlKind::kTransferOffer;
  using Reply = void;

  std::int64_t entry_index{0};
  std::int32_t origin_rank{0};
  // Only offers that have crossed the ring boundary may use the escape region.
  std::int32_t ring_phase{0};
};

// Wait for each peer's GPU signals in put_sequence order.
struct PutRequest {
  static constexpr ControlKind kKind = ControlKind::kPut;
  struct Reply {
    std::int64_t entry_index{0};
    std::int64_t put_sequence{0};
  };

  std::int64_t entry_index{0};
  std::int64_t destination_offset{0};
};

}  // namespace futuretensor
