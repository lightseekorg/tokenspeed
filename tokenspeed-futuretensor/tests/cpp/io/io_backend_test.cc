// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/io_backend.h"

#include <absl/synchronization/notification.h>
#include <absl/time/time.h>
#include <fcntl.h>
#include <fmt/format.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/base/monotonic_clock.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/io/mooncake_backend.h"
#include "futuretensor/io/uring_submission.h"

namespace futuretensor::test {

namespace {

// Use the working directory to avoid tmpfs and the process ID to isolate parallel tests.
class PatternFile {
 public:
  explicit PatternFile(std::size_t size)
      : path_{std::filesystem::current_path() / fmt::format("io_backend_test.{}.bin", ::getpid())} {
    content_.resize(size);
    for (std::size_t i = 0; i < size; ++i) {
      content_[i] = static_cast<char>((i * 2654435761U) >> 13U);
    }
    std::ofstream output{path_, std::ios::binary | std::ios::trunc};
    output.write(content_.data(), static_cast<std::streamsize>(size));
  }
  ~PatternFile() { std::filesystem::remove(path_); }

  const std::string& Content() const { return content_; }
  std::string Path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
  std::string content_;
};

bool SupportsDirectIo(const std::string& path) {
  const int file_fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
  if (file_fd < 0) {
    return false;
  }
  ::close(file_fd);
  return true;
}

// A host that must cover io_uring sets FUTURETENSOR_REQUIRE_URING=1 so that its tests fail instead of skipping.
bool UringIsRequired() {
  const char* const value = std::getenv("FUTURETENSOR_REQUIRE_URING");
  const std::string_view required{value == nullptr ? "" : value};
  if (!required.empty() && required != "0" && required != "1") {
    CATCH_FAIL("Invalid FUTURETENSOR_REQUIRE_URING='" << required << "', must be 0 or 1");
  }
  return required == "1";
}

// Ends the test when `file` cannot be read with O_DIRECT through io_uring.
void SkipWithoutUring(const PatternFile& file) {
  std::string reason;
  if (!SupportsDirectIo(file.Path())) {
    reason = "the working directory does not support O_DIRECT";
  } else if (const std::string unavailable = UringUnavailableReason(); !unavailable.empty()) {
    reason = fmt::format("io_uring is unavailable: {}", unavailable);
  } else {
    return;
  }
  if (UringIsRequired()) {
    CATCH_FAIL("FUTURETENSOR_REQUIRE_URING=1 but " << reason);
  }
  CATCH_SKIP(reason);
}

struct OpenedBackend {
  OpenedBackend(Backend backend, const PatternFile& file, std::size_t io_depth)
      : padded_size{RoundUp(file.Content().size(), PageSize())} {
    context.files.push_back(SourceFile{.filename = file.Path()});
    context.read_requests.resize(static_cast<std::size_t>(io_depth));
    context.staging_buffer = *HostStagingBuffer::Allocate(padded_size);
    std::memset(context.staging_buffer.Data(), 0, padded_size);
    io_backend = MakeIoBackend(backend, context);
    CATCH_CHECK(io_backend->OpenFiles().ok());
    CATCH_CHECK(context.files[0].size == file.Content().size());
    io_backend->Start();
  }
  ~OpenedBackend() {
    io_backend->Stop();
    io_backend->CloseFiles();
    CATCH_CHECK_FALSE(context.files[0].fd);
  }

  std::size_t padded_size;
  babylon::ConcurrentAdder read_retries;
  IoContext context{.read_retries = read_retries};
  std::unique_ptr<IoBackend> io_backend;
};

std::string ReadWholeFile(Backend backend, const PatternFile& file, std::size_t chunk_size, std::size_t io_depth) {
  const std::size_t file_size = file.Content().size();
  OpenedBackend opened{backend, file, io_depth};
  IoContext& context = opened.context;

  Reactor reactor;
  Condition slot_freed;
  std::vector<int> free_slots(io_depth);
  std::iota(free_slots.rbegin(), free_slots.rend(), 0);
  opened.io_backend->Attach([&](int slot_id, Status ended) {
    CATCH_INFO(ended.message());
    CATCH_CHECK(ended.ok());
    const ReadRequest& request = context.read_requests[static_cast<std::size_t>(slot_id)];
    CATCH_CHECK((request.bytes_completed == 0 || request.bytes_completed == request.readable_size));
    free_slots.push_back(slot_id);
    slot_freed.Broadcast();
  });
  const auto read_file = [&]() -> Future<> {
    for (std::size_t offset = 0; offset != opened.padded_size;) {
      while (free_slots.empty()) {
        co_await slot_freed.Wait();
      }
      const int slot_id = free_slots.back();
      free_slots.pop_back();
      const std::size_t aligned_size = std::min(chunk_size, opened.padded_size - offset);
      context.read_requests[static_cast<std::size_t>(slot_id)] = ReadRequest{
          .aligned_size = aligned_size,
          .readable_size = std::min(aligned_size, file_size - offset),
          .file_index = 0,
          .file_offset = offset,
          .staging_offset = offset,
      };
      offset += aligned_size;
      opened.io_backend->ReadChunk(slot_id);
      co_await reactor.Yield();
    }
    while (free_slots.size() != io_depth) {
      co_await slot_freed.Wait();
    }
    co_return OkStatus();
  };
  const Status read = reactor.Run(read_file());
  CATCH_INFO(read.message());
  CATCH_CHECK(read.ok());
  std::string staged_content(context.staging_buffer.Data(), file_size);
  CATCH_CHECK(opened.io_backend->Abort().ok());
  return staged_content;
}

CATCH_TEST_CASE("IoBackendReadTest.ReadsAFileThatEndsInsideAPage") {
  const Backend backend = GENERATE(Backend::kUring, Backend::kMmap);
  CATCH_INFO((backend == Backend::kUring ? "io_uring" : "mmap"));
  const PatternFile file(3 * 1024 * 1024 + 777);
  if (backend == Backend::kUring) {
    SkipWithoutUring(file);
  }
  CATCH_CHECK(ReadWholeFile(backend, file, 16 * PageSize(), 4) == file.Content());
  CATCH_CHECK(ReadWholeFile(backend, file, 1024 * PageSize(), 1) == file.Content());
  UnmapDeferredMappings();
}

CATCH_TEST_CASE("IoBackendTest.MooncakeReportsSecondBatchFailureBeforeDrainingFirst") {
  absl::Notification started;
  absl::Notification release;
  absl::Notification finished;
  bool drained = false;
  std::vector<std::pair<int, StatusCode>> ended;
  babylon::ConcurrentAdder retries;
  IoContext context{.read_retries = retries};
  context.read_requests = {{.staging_offset = 0}, {.staging_offset = 1}, {.staging_offset = 2}};
  context.on_read_ended = [&](int slot, Status status) { ended.emplace_back(slot, status.code()); };
  context.mooncake_reader = [&](char*, std::span<const ReadRequest> requests) {
    if (requests.empty()) {
      drained = finished.HasBeenNotified();
      return OkStatus();
    }
    if (requests.front().staging_offset != 0) {
      return Unavailable("Store read failed");
    }
    started.Notify();
    release.WaitForNotification();
    finished.Notify();
    return OkStatus();
  };

  MooncakeBackend backend{context};
  backend.Start();
  backend.ReadChunk(0);
  backend.Poll();
  CATCH_CHECK(started.WaitForNotificationWithTimeout(absl::Seconds(5)));
  backend.ReadChunk(1);
  backend.Poll();
  backend.ReadChunk(2);
  const auto deadline = MonotonicNow() + absl::Seconds(5);
  while (ended.empty() && MonotonicNow() < deadline) {
    backend.Poll();
  }
  const bool resubmitted = backend.Poll();
  release.Notify();
  CATCH_CHECK_FALSE(resubmitted);
  CATCH_CHECK(backend.AbandonReads().ok());
  CATCH_CHECK(drained);
  const std::vector<std::pair<int, StatusCode>> expected{
      {1, StatusCode::kUnavailable}, {0, StatusCode::kCancelled}, {2, StatusCode::kCancelled}};
  CATCH_CHECK(ended == expected);
}

CATCH_TEST_CASE("IoBackendTest.AbortingMmapCancelsOnlyUnreportedReads") {
  const PatternFile file(PageSize());
  Reactor reactor;
  std::vector<std::pair<int, StatusCode>> ended;
  {
    OpenedBackend opened{Backend::kMmap, file, 3};
    opened.context.read_requests[0] = ReadRequest{.aligned_size = PageSize(), .readable_size = PageSize()};
    opened.io_backend->Attach([&](int slot_id, Status status) { ended.emplace_back(slot_id, status.code()); });

    // Leave slot 0 unpolled, complete slot 1 inline and keep slot 2 idle.
    opened.io_backend->ReadChunk(0);
    opened.io_backend->ReadChunk(1);
    CATCH_CHECK(opened.io_backend->Abort().ok());
  }
  UnmapDeferredMappings();
  const std::vector<std::pair<int, StatusCode>> expected{{1, StatusCode::kOk}, {0, StatusCode::kCancelled}};
  CATCH_CHECK(ended == expected);
}

bool IsMapped(const std::string& path) {
  std::ifstream maps{"/proc/self/maps"};
  for (std::string line; std::getline(maps, line);) {
    if (line.ends_with(path)) {
      return true;
    }
  }
  return false;
}

// A loader whose buffers could not be released drops its backend without CloseFiles().
CATCH_TEST_CASE("IoBackendTest.AMmapBackendDestroyedWithItsFilesOpenUnmapsThem") {
  const PatternFile file(PageSize());
  {
    babylon::ConcurrentAdder read_retries;
    IoContext context{.read_retries = read_retries};
    context.files.push_back(SourceFile{.filename = file.Path()});
    context.read_requests.resize(static_cast<std::size_t>(1));
    const std::unique_ptr<IoBackend> io_backend = MakeIoBackend(Backend::kMmap, context);
    CATCH_CHECK(io_backend->OpenFiles().ok());
    CATCH_CHECK(IsMapped(file.Path()));
  }
  CATCH_CHECK_FALSE(IsMapped(file.Path()));
}

std::size_t ThreadCount() {
  return static_cast<std::size_t>(std::ranges::distance(std::filesystem::directory_iterator{"/proc/self/task"}));
}

// Background unmapping can block the next load's page faults on the address space lock.
CATCH_TEST_CASE("IoBackendTest.ClosingMmapFilesLeavesNoWorkForTheNextLoadToWaitFor") {
  const PatternFile file(PageSize());
  babylon::ConcurrentAdder read_retries;
  IoContext context{.read_retries = read_retries};
  context.files.push_back(SourceFile{.filename = file.Path()});
  const std::unique_ptr<IoBackend> io_backend = MakeIoBackend(Backend::kMmap, context);
  CATCH_REQUIRE(io_backend->OpenFiles().ok());
  const std::size_t threads = ThreadCount();
  io_backend->CloseFiles();
  // Count threads first so an unmap that finishes between checks cannot escape detection.
  CATCH_CHECK(ThreadCount() == threads);
  CATCH_CHECK(IsMapped(file.Path()));
  UnmapDeferredMappings();
  CATCH_CHECK_FALSE(IsMapped(file.Path()));
}

CATCH_TEST_CASE("IoBackendTest.AUringReadThatCannotFinishEndsWithTheFailure") {
  const PatternFile file(2 * PageSize());
  SkipWithoutUring(file);
  OpenedBackend opened{Backend::kUring, file, 2};
  opened.context.read_requests[0] =
      ReadRequest{.aligned_size = PageSize(), .readable_size = PageSize(), .file_offset = 4 * PageSize()};
  opened.context.read_requests[1] = ReadRequest{.aligned_size = PageSize(), .readable_size = PageSize()};

  Reactor reactor;
  std::array<std::optional<Status>, 2> read_statuses;
  Condition read_ended;
  opened.io_backend->Attach([&](int slot_id, Status status) {
    read_statuses[static_cast<std::size_t>(slot_id)] = std::move(status);
    read_ended.Broadcast();
  });
  const auto wait_for_first = [&]() -> Future<> {
    while (!read_statuses[0]) {
      co_await read_ended.Wait();
    }
    co_return OkStatus();
  };
  opened.io_backend->ReadChunk(0);
  CATCH_CHECK(reactor.Run(wait_for_first()).ok());
  CATCH_REQUIRE(read_statuses[0].has_value());
  CATCH_CHECK(read_statuses[0]->code() == StatusCode::kUnavailable);
  CATCH_INFO(read_statuses[0]->message());
  CATCH_CHECK(read_statuses[0]->message().find("no progress at offset=") != std::string_view::npos);

  opened.io_backend->ReadChunk(1);
  CATCH_CHECK_FALSE(read_statuses[1].has_value());
  CATCH_CHECK(opened.io_backend->Abort().ok());
  CATCH_REQUIRE(read_statuses[1].has_value());
  CATCH_CHECK(read_statuses[1]->code() == StatusCode::kCancelled);
}

// Simulate truncation after open. Both the ring and the tail helper can only reread the last page's first 512 bytes.
CATCH_TEST_CASE("IoBackendTest.AUringReadCutShortAtTheSameByteEveryTimeEndsWithTheFailure") {
  const PatternFile file(PageSize() + 512);
  SkipWithoutUring(file);
  OpenedBackend opened{Backend::kUring, file, 2};
  opened.context.read_requests[0] =
      ReadRequest{.aligned_size = PageSize(), .readable_size = PageSize(), .file_offset = PageSize()};
  opened.context.read_requests[1] = ReadRequest{
      .aligned_size = PageSize(), .readable_size = 1024, .file_offset = PageSize(), .staging_offset = PageSize()};

  Reactor reactor;
  std::array<std::optional<Status>, 2> read_statuses;
  Condition read_ended;
  bool timed_out = false;
  opened.io_backend->Attach([&](int slot_id, Status status) {
    read_statuses[static_cast<std::size_t>(slot_id)] = std::move(status);
    read_ended.Broadcast();
  });
  Timer deadline;
  deadline.Arm(MonotonicNow() + absl::Seconds(3), [&] {
    timed_out = true;
    read_ended.Broadcast();
  });
  const auto wait_for_both = [&]() -> Future<> {
    while (!timed_out && !(read_statuses[0] && read_statuses[1])) {
      co_await read_ended.Wait();
    }
    co_return OkStatus();
  };
  opened.io_backend->ReadChunk(0);
  opened.io_backend->ReadChunk(1);
  CATCH_CHECK(reactor.Run(wait_for_both()).ok());
  deadline.Cancel();
  CATCH_INFO("the reads were still being retried after 3 s");
  CATCH_CHECK_FALSE(timed_out);
  CATCH_CHECK(opened.io_backend->Abort().ok());
  for (const std::optional<Status>& status : read_statuses) {
    CATCH_REQUIRE(status.has_value());
    CATCH_CHECK(status->code() == StatusCode::kUnavailable);
    CATCH_INFO(status->message());
    CATCH_CHECK(status->message().find("no progress at offset=") != std::string_view::npos);
  }
  CATCH_CHECK(std::string_view(opened.context.staging_buffer.Data(), 512) == file.Content().substr(PageSize(), 512));
}

CATCH_TEST_CASE("UringSubmissionTest.TransientErrorsKeepTheSameEntryPendingUntilAccepted") {
  uring::Submissions submissions;
  const auto fail = [](int, const Status&) { CATCH_FAIL("ended a retryable submission"); };
  submissions.Queue(7);
  CATCH_CHECK_FALSE(submissions.RecordSubmit(-EAGAIN, fail));
  CATCH_CHECK_FALSE(submissions.RecordSubmit(-EINTR, fail));
  CATCH_REQUIRE(submissions.Pending());
  CATCH_CHECK_FALSE(submissions.InFlight());
  CATCH_CHECK(submissions.RecordSubmit(1, fail));
  CATCH_CHECK_FALSE(submissions.Pending());
  CATCH_CHECK(submissions.InFlight());
  submissions.Queue(8);
  int refused = -1;
  CATCH_CHECK(submissions.RecordSubmit(-EIO, [&](int slot, const Status&) { refused = slot; }));
  CATCH_CHECK(refused == 8);
  CATCH_CHECK_FALSE(submissions.Pending());
  CATCH_CHECK(submissions.InFlight());
  submissions.Reap(1);
  CATCH_CHECK_FALSE(submissions.InFlight());
}

// Temporarily replace the ring descriptor to force a refused submission. Resubmitting its queued
// entry with a later read could leave Abort() unaware of writes to staging.
CATCH_TEST_CASE("IoBackendTest.AUringSubmitThatFailsEndsEveryLaterRead") {
  const PatternFile file(2 * PageSize());
  SkipWithoutUring(file);
  OpenedBackend opened{Backend::kUring, file, 2};
  opened.context.read_requests[0] = ReadRequest{.aligned_size = PageSize(), .readable_size = PageSize()};
  opened.context.read_requests[1] =
      ReadRequest{.aligned_size = PageSize(), .readable_size = PageSize(), .file_offset = PageSize()};
  int ring_fd = -1;
  for (const auto& entry : std::filesystem::directory_iterator{"/proc/self/fd"}) {
    std::error_code ignored;
    if (std::filesystem::read_symlink(entry.path(), ignored) == "anon_inode:[io_uring]") {
      CATCH_INFO("more than one ring is open");
      CATCH_REQUIRE(ring_fd == -1);
      ring_fd = std::stoi(entry.path().filename());
    }
  }
  CATCH_REQUIRE(ring_fd >= 0);
  const UniqueFd ring{::dup(ring_fd)};
  const UniqueFd not_a_ring{::open("/dev/null", O_RDONLY)};

  Reactor reactor;
  std::array<std::optional<Status>, 2> read_statuses;
  opened.io_backend->Attach(
      [&](int slot_id, Status status) { read_statuses[static_cast<std::size_t>(slot_id)] = std::move(status); });
  CATCH_REQUIRE(::dup2(not_a_ring.Get(), ring_fd) == ring_fd);
  opened.io_backend->ReadChunk(0);
  CATCH_REQUIRE(::dup2(ring.Get(), ring_fd) == ring_fd);
  opened.io_backend->ReadChunk(1);
  for (const std::optional<Status>& status : read_statuses) {
    CATCH_REQUIRE(status.has_value());
    CATCH_INFO(status->message());
    CATCH_CHECK(status->message().find("Fail to submit to io_uring") != std::string_view::npos);
  }
  CATCH_CHECK(opened.io_backend->Abort().ok());
  CATCH_CHECK(std::string_view(opened.context.staging_buffer.Data(), opened.padded_size) ==
              std::string(opened.padded_size, '\0'));
}

}  // namespace

}  // namespace futuretensor::test
