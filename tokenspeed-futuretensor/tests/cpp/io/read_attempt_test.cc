// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/read_attempt.h"

#include <sys/types.h>

#include <cerrno>
#include <cstddef>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ReadAttemptTest.RetriesFromThePartialPageWithoutCountingItsPrefixTwice") {
  const std::size_t page = PageSize();
  ReadRequest request{.aligned_size = 3 * page, .readable_size = 3 * page};
  CATCH_REQUIRE(FinishReadAttempt(request, page + 512) == ReadAttempt::kRetry);
  CATCH_CHECK(FirstUnreadPageOffset(request) == page);
  CATCH_CHECK(FinishReadAttempt(request, -EINTR) == ReadAttempt::kRetry);
  CATCH_CHECK(request.bytes_completed == page + 512);

  CATCH_REQUIRE(FinishReadAttempt(request, page) == ReadAttempt::kRetry);
  CATCH_CHECK(request.bytes_completed == 2 * page);
  CATCH_CHECK(FinishReadAttempt(request, page) == ReadAttempt::kComplete);
  CATCH_CHECK(request.bytes_completed == 3 * page);
}

CATCH_TEST_CASE("ReadAttemptTest.DoesNotRetryAPermanentError") {
  ReadRequest request{.aligned_size = PageSize(), .readable_size = PageSize()};
  CATCH_CHECK(FinishReadAttempt(request, -EIO) == ReadAttempt::kError);
}

CATCH_TEST_CASE("ReadAttemptTest.RetriesOnlyAdvanceTheReadablePrefixOfTheLastPage") {
  const std::size_t page = PageSize();
  ReadRequest request{.aligned_size = 2 * page, .readable_size = page + 1536};
  const auto attempt = [&](ssize_t bytes, ReadAttempt result, std::size_t tail) {
    CATCH_CAPTURE(bytes, tail);
    CATCH_REQUIRE(FinishReadAttempt(request, bytes) == result);
    CATCH_CHECK(request.bytes_completed == page + tail);
    CATCH_CHECK(FirstUnreadPageOffset(request) == page);
  };
  attempt(page + 512, ReadAttempt::kRetry, 512);
  attempt(-EAGAIN, ReadAttempt::kRetry, 512);
  attempt(1024, ReadAttempt::kRetry, 1024);
  CATCH_SECTION("a shorter reread cannot move the cursor back") { attempt(512, ReadAttempt::kNoProgress, 1024); }
  CATCH_SECTION("a permanent error preserves the failure offset") { attempt(-EIO, ReadAttempt::kError, 1024); }
  CATCH_SECTION("a full page cannot extend the readable range") { attempt(page, ReadAttempt::kComplete, 1536); }
}

}  // namespace futuretensor::test
