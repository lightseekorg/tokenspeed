// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/stream_queue.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/base/result.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/loader/device_tensors.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/load_outcome.h"
#include "futuretensor/loader/read_assigner.h"
#include "futuretensor/loader/read_scheduler.h"
#include "futuretensor/loader/staging_copy.h"

namespace futuretensor::cuda {

// Each event records its position on the stream. Tests advance completion explicitly.
struct TestStream {
  std::size_t recorded = 0;
  std::size_t completed = 0;
  Status record_error;
  Status query_error;
  std::vector<std::size_t> synchronized;
};

struct TestEvent {
  TestStream* stream;
  std::size_t position;
};

Result<Stream> Stream::Create() {
  Stream stream;
  stream.handle_.reset(new TestStream{});
  return stream;
}

void Stream::Destroy::operator()(StreamHandle stream) const { delete static_cast<TestStream*>(stream); }

Result<Event> Event::Create(unsigned) {
  Event event;
  event.handle_.reset(new TestEvent{});
  return event;
}

void Event::Destroy::operator()(EventHandle event) const { delete static_cast<TestEvent*>(event); }

Result<> Event::Record(StreamHandle stream) {
  auto* state = static_cast<TestStream*>(stream);
  if (!state->record_error.ok()) {
    return state->record_error;
  }
  *static_cast<TestEvent*>(handle_.get()) = {state, ++state->recorded};
  return OkStatus();
}

Result<bool> Event::IsComplete() const {
  const auto& event = *static_cast<TestEvent*>(handle_.get());
  if (!event.stream->query_error.ok()) {
    return event.stream->query_error;
  }
  return event.position <= event.stream->completed;
}

Result<> Event::Synchronize() {
  const auto& event = *static_cast<TestEvent*>(handle_.get());
  event.stream->synchronized.push_back(event.position);
  return OkStatus();
}

}  // namespace futuretensor::cuda

namespace futuretensor::test {

CATCH_TEST_CASE("StreamQueueTest.AContinuationCanRefillTheSlotBeforeWaitersResume") {
  Reactor reactor;
  AbortSource abort;
  auto opened = StreamQueue::Create(1, abort);
  CATCH_REQUIRE(opened.ok());
  StreamQueue& queue = **opened;
  auto& stream = *static_cast<cuda::TestStream*>(queue.Stream());
  const auto submit = [&]() -> Future<> {
    co_await queue.Mark();
    co_await queue.WaitForRoom();
    co_await queue.Mark();
    co_return OkStatus();
  };
  auto done = submit();
  auto room = queue.WaitForRoom();
  auto idle = queue.WaitUntilIdle();
  CATCH_CHECK_FALSE(room.Available());
  CATCH_CHECK_FALSE(idle.Available());

  stream.completed = 1;
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(queue.SubmittedCount() == 2);
  CATCH_CHECK(queue.CompletedCount() == 1);
  CATCH_CHECK_FALSE(done.Available());
  CATCH_CHECK_FALSE(room.Available());
  CATCH_CHECK_FALSE(idle.Available());

  stream.completed = 2;
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_CHECK(queue.Empty());
  for (auto* waiter : {&done, &room, &idle}) {
    CATCH_REQUIRE(waiter->Available());
    CATCH_CHECK(std::move(*waiter).Get().ok());
  }
}

CATCH_TEST_CASE("StreamQueueTest.FailedRecordAbortsWithoutSubmittingAnotherEvent") {
  Reactor reactor;
  AbortSource abort;
  auto opened = StreamQueue::Create(2, abort);
  CATCH_REQUIRE(opened.ok());
  StreamQueue& queue = **opened;
  auto& stream = *static_cast<cuda::TestStream*>(queue.Stream());
  auto first = queue.Mark();
  auto idle = queue.WaitUntilIdle();
  CATCH_REQUIRE_FALSE(idle.Available());

  const Status failure = Unavailable("event record failed");
  stream.record_error = failure;
  Detach(abort, queue.Mark());

  CATCH_CHECK(abort.Reason() == failure);
  CATCH_REQUIRE(idle.Available());
  CATCH_CHECK(std::move(idle).Get() == failure);
  CATCH_CHECK(queue.SubmittedCount() == 1);
  CATCH_CHECK(queue.CompletedCount() == 0);
  CATCH_CHECK_FALSE(first.Available());
}

CATCH_TEST_CASE("StreamQueueTest.ClosingWakesWaitersButDrainStillWaitsForOutstandingWork") {
  const bool query_failed = GENERATE(false, true);
  CATCH_CAPTURE(query_failed);
  Reactor reactor;
  AbortSource abort;
  constexpr std::size_t kDepth = 2;
  auto opened = StreamQueue::Create(kDepth, abort);
  CATCH_REQUIRE(opened.ok());
  auto queue = *std::move(opened);
  auto& stream = *static_cast<cuda::TestStream*>(queue->Stream());
  std::vector<Future<>> operations;
  // Refill one slot, then complete a batch across the wrap in one poll.
  for (const std::size_t completed : {1U, 3U, 4U, 5U}) {
    CATCH_CAPTURE(completed);
    while (operations.size() < stream.completed + kDepth) {
      operations.push_back(queue->Mark());
    }
    auto room = queue->WaitForRoom();
    auto idle = queue->WaitUntilIdle();
    CATCH_REQUIRE_FALSE(room.Available());
    CATCH_REQUIRE_FALSE(idle.Available());
    stream.completed = completed;
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_CHECK(std::cmp_equal(queue->SubmittedCount(), operations.size()));
    CATCH_CHECK(std::cmp_equal(queue->CompletedCount(), completed));
    CATCH_CHECK(queue->Empty() == (completed == operations.size()));
    CATCH_REQUIRE(room.Available());
    CATCH_CHECK(std::move(room).Get().ok());
    CATCH_REQUIRE(idle.Available() == (completed == operations.size()));
    if (idle.Available()) {
      CATCH_CHECK(std::move(idle).Get().ok());
    }
    for (std::size_t i = 0; i < operations.size(); ++i) {
      CATCH_REQUIRE(operations[i].Available() == (i < completed));
    }
  }
  for (std::size_t i = 0; i < stream.completed; ++i) {
    CATCH_REQUIRE(std::move(operations[i]).Get().ok());
  }
  auto& first = operations.back();
  CATCH_REQUIRE_FALSE(first.Available());
  auto second = queue->Mark();
  auto room = queue->WaitForRoom();
  auto idle = queue->WaitUntilIdle();
  const Status failure = Unavailable("stream failed");
  if (query_failed) {
    stream.query_error = failure;
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  } else {
    abort.Request(failure);
  }
  for (auto* waiter : {&room, &idle}) {
    CATCH_REQUIRE(waiter->Available());
    CATCH_CHECK(std::move(*waiter).Get() == failure);
  }
  CATCH_CHECK(first.Available() == query_failed);
  CATCH_CHECK(second.Available() == query_failed);
  CATCH_REQUIRE(queue->Drain().ok());
  CATCH_CHECK(stream.synchronized == (std::vector<std::size_t>{stream.completed + 1, stream.completed + 2}));
  queue.reset();
  for (auto* operation : {&first, &second}) {
    CATCH_REQUIRE(operation->Available());
    CATCH_CHECK(std::move(*operation).Get().code() == (query_failed ? failure.code() : StatusCode::kCancelled));
  }
}

namespace {

Future<> MarkLastSlice(StreamQueue& queue, ReadScheduler& scheduler, std::size_t index) {
  co_await queue.Mark();
  scheduler.Release(index);
  co_return OkStatus();
}

}  // namespace

CATCH_TEST_CASE("StreamQueueTest.StagingCanRefillWhileTheUserHoldsTheOnlyDeviceSlot") {
  // Seed 19 holds the first read until every later read completes. Seed 17 reuses both slots.
  const unsigned seed = GENERATE(17U, 19U);
  std::minstd_rand random{seed};
  constexpr std::size_t kBytes = 32U << 20;
  constexpr std::size_t kStaging = 2 * kBytes;
  std::vector<LoadEntry> entries;
  for (std::size_t i = 0; i < 6; ++i) {
    entries.push_back({.file_offset = i * kBytes, .size = kBytes, .target_ranks = {0}});
  }
  std::vector<SourceFile> files(1);
  files.front().size = entries.size() * kBytes;
  ReadAssigner assigner{entries, 1};
  ReadScheduler scheduler{entries, files, kStaging, kBytes, 2};
  DeviceTensors device{2 * kBytes + 16, kBytes, 16, [](std::size_t) {}};
  Reactor reactor;
  AbortSource abort;
  auto opened = StreamQueue::Create(2, abort);
  CATCH_REQUIRE(opened.ok());
  StreamQueue& queue = **opened;
  auto& stream = *static_cast<cuda::TestStream*>(queue.Stream());
  std::vector<ReadScheduler::ChunkRead> pending;
  std::optional<std::size_t> held;
  std::set<std::size_t> seen;
  for (std::size_t step = 0; step < entries.size(); ++step) {
    CATCH_CAPTURE(seed, step);
    for (;;) {
      if (!scheduler.HasUnreservedClaim() && !scheduler.ClaimsExhausted()) {
        auto batch = assigner.ClaimBatch(0, static_cast<std::int64_t>(scheduler.FreeStagingBytes()), kStaging);
        CATCH_REQUIRE(batch.ok());
        CATCH_REQUIRE(scheduler.AddClaims(*std::move(batch)).ok());
      }
      const auto read = scheduler.Next(false).read;
      if (!read) {
        break;
      }
      CATCH_REQUIRE(seen.insert(read->request.file_offset).second);
      if (!pending.empty()) {
        CATCH_REQUIRE(read->request.staging_offset != pending.front().request.staging_offset);
      }
      pending.push_back(*read);
    }
    CATCH_REQUIRE(pending.size() == (step + 1 == entries.size() ? 1U : 2U));
    std::swap(pending.back(), pending[random() % pending.size()]);
    const auto read = pending.back();
    pending.pop_back();
    const auto task = scheduler.FinishRead(read.slot_id, true);
    CATCH_REQUIRE(task);
    const auto index = task->entry_index;
    CATCH_CAPTURE(index);
    CATCH_REQUIRE(index == read.request.file_offset / kBytes);
    if (held) {
      auto blocked = device.TryAllocate(index, kBytes, 0, 0);
      CATCH_REQUIRE(blocked.ok());
      CATCH_REQUIRE_FALSE(*blocked);
      CATCH_REQUIRE(device.ReleaseByUser(*held).ok());
    }
    auto allocated = device.TryAllocate(index, kBytes, 0, 0);
    CATCH_REQUIRE(allocated.ok());
    CATCH_REQUIRE(*allocated);
    CATCH_REQUIRE(CopySliceSize(task->tensor_staging_offset, kBytes, false) == kBytes / 2);
    auto first = queue.Mark();
    auto last = MarkLastSlice(queue, scheduler, index);
    ++stream.completed;
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_REQUIRE(first.Available());
    CATCH_REQUIRE(std::move(first).Get().ok());
    CATCH_REQUIRE_FALSE(last.Available());
    CATCH_REQUIRE_FALSE(scheduler.Next(false).read);
    ++stream.completed;
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_REQUIRE(last.Available());
    CATCH_REQUIRE(std::move(last).Get().ok());
    CATCH_REQUIRE(device.FinishForwarding(index).ok());
    held = index;
  }
  CATCH_REQUIRE(device.ReleaseByUser(*held).ok());
  CATCH_CHECK(device.Empty());
  CATCH_CHECK(scheduler.AllSubmitted());
  CATCH_CHECK(scheduler.FreeStagingBytes() == kStaging);
}

CATCH_TEST_CASE("StreamQueueTest.OnlyTheCopiedPageCanBeReusedWhenReadsFinishInReverse") {
  const std::size_t page = PageSize();
  const std::vector<LoadEntry> entries{{.size = page, .target_ranks = {0}},
                                       {.file_offset = page, .size = page, .target_ranks = {0}},
                                       {.file_offset = 2 * page, .size = page, .target_ranks = {0}}};
  std::vector<SourceFile> files(1);
  files.front().size = 3 * page;
  ReadScheduler scheduler{entries, files, 2 * page, page, 2};
  CATCH_REQUIRE(scheduler.AddClaims({0, 1}).ok());
  const auto first = scheduler.Next(false).read;
  const auto second = scheduler.Next(false).read;
  CATCH_REQUIRE(first);
  CATCH_REQUIRE(second);
  CATCH_REQUIRE(scheduler.AddClaims({2}).ok());

  Reactor reactor;
  AbortSource abort;
  auto opened = StreamQueue::Create(2, abort);
  CATCH_REQUIRE(opened.ok());
  auto queue = *std::move(opened);
  auto& stream = *static_cast<cuda::TestStream*>(queue->Stream());
  const auto submit_copy = [&](int slot) {
    const auto task = scheduler.FinishRead(slot, true);
    CATCH_REQUIRE(task);
    return MarkLastSlice(*queue, scheduler, task->entry_index);
  };
  auto earlier = submit_copy(second->slot_id);
  auto later = submit_copy(first->slot_id);
  CATCH_REQUIRE_FALSE(scheduler.Next(false).read);
  stream.completed = 1;
  CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
  CATCH_REQUIRE(earlier.Available());
  CATCH_REQUIRE(std::move(earlier).Get().ok());
  CATCH_REQUIRE_FALSE(later.Available());
  const auto next = scheduler.Next(false).read;
  CATCH_REQUIRE(next);
  CATCH_CHECK(next->request.staging_offset == second->request.staging_offset);
  CATCH_CHECK(next->request.staging_offset != first->request.staging_offset);

  const bool read_failed = GENERATE(false, true);
  CATCH_CAPTURE(read_failed);
  if (read_failed) {
    LoadOutcome outcome{0};
    const Status read_error = Unavailable("read failed");
    CATCH_REQUIRE_FALSE(scheduler.FinishRead(next->slot_id, false));
    outcome.Fail(read_error);
    stream.query_error = Internal("event query failed");
    CATCH_REQUIRE(reactor.Run(reactor.Yield()).ok());
    CATCH_REQUIRE(later.Available());
    const Status copy_error = std::move(later).Get();
    CATCH_REQUIRE(copy_error == stream.query_error);
    outcome.Fail(copy_error);
    CATCH_CHECK(outcome.Vote() == read_error);
    CATCH_REQUIRE(queue->Drain().ok());
    CATCH_CHECK(scheduler.FreeStagingBytes() == 0);
    return;
  }
  abort.Request(Status{StatusCode::kCancelled, "closing"});
  CATCH_REQUIRE(queue->Drain().ok());
  queue.reset();
  CATCH_REQUIRE(later.Available());
  CATCH_CHECK(std::move(later).Get().code() == StatusCode::kCancelled);
  CATCH_CHECK(scheduler.FreeStagingBytes() == 0);
}

}  // namespace futuretensor::test
