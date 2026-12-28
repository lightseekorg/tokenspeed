// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/control_protocol.h"

#include <cstddef>
#include <cstdint>
#include <utility>

#include "futuretensor/base/status.h"

namespace futuretensor {

ControlFrameHeader ControlFrame::Header() const {
  return {kind, is_reply, static_cast<std::int32_t>(tail.size()), call_id, body};
}

Result<ControlFrame> ControlFrame::FromHeader(const ControlFrameHeader& header, std::size_t max_tail_words,
                                              int source_rank, int destination_rank) {
  if (header.tail_words < 0 || std::cmp_greater(header.tail_words, max_tail_words)) {
    return Unavailable("Invalid tail_words={} in control frame header, must be in [0, {}]", header.tail_words,
                       max_tail_words);
  }
  ControlFrame frame{
      .kind = header.kind,
      .is_reply = header.is_reply != 0,
      .call_id = header.call_id,
      .source_rank = source_rank,
      .destination_rank = destination_rank,
      .body = header.body,
  };
  frame.tail.resize(static_cast<std::size_t>(header.tail_words));
  return frame;
}

}  // namespace futuretensor
