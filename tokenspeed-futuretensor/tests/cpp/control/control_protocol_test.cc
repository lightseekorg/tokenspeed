// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/control/control_protocol.h"

#include <cstdint>
#include <vector>

#include "base/test_macros.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ControlFrameTest.HeaderCarriesFlagsCallAndBody") {
  const ControlFrame frame{.kind = ControlKind::kPut,
                           .is_reply = true,
                           .call_id = (std::int64_t{2} << 48) | 7,
                           .source_rank = 3,
                           .destination_rank = 1,
                           .body = {-20, std::int64_t{1} << 40},
                           .tail = {7, 9, 11}};
  const ControlFrameHeader header = frame.Header();
  CATCH_CHECK(header.kind == ControlKind::kPut);
  CATCH_CHECK(header.is_reply == 1);
  CATCH_CHECK(header.tail_words == 3);
  CATCH_CHECK(header.call_id == frame.call_id);

  const ControlFrame decoded = *ControlFrame::FromHeader(header, 3, 3, 1);
  CATCH_CHECK(decoded.kind == ControlKind::kPut);
  CATCH_CHECK(decoded.is_reply);
  CATCH_CHECK(decoded.call_id == frame.call_id);
  CATCH_CHECK(decoded.source_rank == 3);
  CATCH_CHECK(decoded.destination_rank == 1);
  CATCH_CHECK(decoded.body == frame.body);
  CATCH_CHECK(decoded.tail == std::vector<std::int64_t>(3));

  const ControlFrame plain =
      *ControlFrame::FromHeader(ControlFrame{.kind = ControlKind::kRankDrained}.Header(), 0, 1, 0);
  CATCH_CHECK(plain.kind == ControlKind::kRankDrained);
  CATCH_CHECK_FALSE(plain.is_reply);
  CATCH_CHECK(plain.tail.empty());
}

CATCH_TEST_CASE("ControlFrameTest.RejectsMalformedTailCounts") {
  ControlFrameHeader header = ControlFrame{.kind = ControlKind::kClaim, .is_reply = true, .tail = {4, 5}}.Header();
  CATCH_CHECK(ControlFrame::FromHeader(header, 2, 0, 1).ok());
  CATCH_CHECK_FALSE(ControlFrame::FromHeader(header, 1, 0, 1).ok());
  header.tail_words = -1;
  CATCH_CHECK_FALSE(ControlFrame::FromHeader(header, 8, 0, 1).ok());
}

}  // namespace futuretensor::test
