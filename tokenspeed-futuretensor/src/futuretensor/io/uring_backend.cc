// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/uring_backend.h"

#include <fcntl.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "futuretensor/base/assert.h"
#include "futuretensor/io/io_backend.h"
#include "futuretensor/io/read_attempt.h"
#include "futuretensor/io/read_completions.h"

namespace futuretensor {

UringBackend::UringBackend(IoContext& context)
    : context_(context), read_open_(context.read_requests.size()), tail_attempts_(context.read_requests.size()) {}

UringBackend::~UringBackend() = default;

Result<> UringBackend::OpenFiles() {
  if (const int result = ring_.Init(static_cast<unsigned>(context_.read_requests.size())); result < 0) {
    co_return ErrnoStatus("Fail to init io_uring", -result);
  }
  co_await OpenFilesWithFlags(context_, O_RDONLY | O_DIRECT);
  std::vector<int> fds;
  fds.reserve(context_.files.size());
  std::ranges::transform(context_.files, std::back_inserter(fds), [](const SourceFile& file) { return file.fd.Get(); });
  const int result = ring_.RegisterFiles(fds);
  co_return result < 0 ? ErrnoStatus(fmt::format("Fail to register {} files in io_uring", fds.size()), -result)
                       : OkStatus();
}

void UringBackend::CloseFiles() {
  std::ranges::for_each(context_.files, &UniqueFd::Reset, &SourceFile::fd);
  ring_.Close();
}

void UringBackend::Start() {
  tail_reader_.set_worker_number(1);
  tail_reader_.set_global_capacity(context_.read_requests.size());
  if (tail_reader_.start() != 0) {
    Fatal("Fail to start io_uring tail reader");
  }
}

void UringBackend::Stop() { tail_reader_.stop(); }

void UringBackend::ReadChunk(int slot_id) {
  const ReadRequest& request = context_.read_requests[static_cast<std::size_t>(slot_id)];
  if (request.bytes_completed >= request.readable_size) {
    context_.on_read_ended(slot_id, OkStatus());
    return;
  }
  read_open_[static_cast<std::size_t>(slot_id)] = true;
  StartAttempt(slot_id);
}

void UringBackend::StartAttempt(int slot_id) {
  const ReadRequest& request = context_.read_requests[static_cast<std::size_t>(slot_id)];
  if (request.readable_size != request.aligned_size) {
    // Use pread because Lustre can reject asynchronous direct reads across EOF with EINVAL.
    StartTailAttempt(slot_id);
  } else {
    SubmitAttempt(slot_id);
  }
}

void UringBackend::StartTailAttempt(int slot_id) {
  // The IO thread keeps the slot stable until the helper finishes.
  tail_attempts_[static_cast<std::size_t>(slot_id)] = tail_reader_.execute([this, slot_id]() -> ssize_t {
    const ReadRequest& request = context_.read_requests[static_cast<std::size_t>(slot_id)];
    const std::size_t offset = FirstUnreadPageOffset(request);
    const ssize_t bytes = ::pread(context_.files[request.file_index].fd.Get(),
                                  context_.staging_buffer.Data() + request.staging_offset + offset,
                                  request.aligned_size - offset, static_cast<off_t>(request.file_offset + offset));
    const ssize_t bytes_or_negative_errno = bytes < 0 ? -errno : bytes;
    finished_tail_attempts_.fetch_add(1, std::memory_order_release);
    return bytes_or_negative_errno;
  });
}

bool UringBackend::CompleteTailAttempts() {
  return PollReadCompletions(finished_tail_attempts_, tail_attempts_, [this](int slot_id, auto& attempt) {
    if (!attempt.valid() || !attempt.ready()) {
      return false;
    }
    const ssize_t bytes_or_negative_errno = std::exchange(attempt, {}).get();
    CompleteAttempt(slot_id, bytes_or_negative_errno);
    return true;
  });
}

bool UringBackend::Poll() {
  bool made_progress = CompleteTailAttempts();
  if (submissions_.Pending()) {
    made_progress = SubmitRingEntry() || made_progress;
  }
  // Retry once per pass so short reads cannot starve completions.
  if (!submissions_.Pending() && !to_resubmit_.empty()) {
    const int slot_id = to_resubmit_.front();
    to_resubmit_.pop_front();
    StartAttempt(slot_id);
    made_progress = true;
  }
  return ReapAttempts() || made_progress;
}

void UringBackend::CompleteAttempt(int slot_id, ssize_t bytes_or_negative_errno) {
  if (!read_open_[static_cast<std::size_t>(slot_id)]) {
    return;
  }
  ReadRequest& request = context_.read_requests[static_cast<std::size_t>(slot_id)];
  switch (FinishReadAttempt(request, bytes_or_negative_errno)) {
    case ReadAttempt::kComplete:
      EndRead(slot_id, OkStatus());
      return;
    case ReadAttempt::kRetry:
      to_resubmit_.push_back(slot_id);
      context_.read_retries << 1;
      return;
    case ReadAttempt::kNoProgress:
      EndRead(slot_id,
              Unavailable("Fail to read '{}': no progress at offset={} before the end of the tensor",
                          context_.files[request.file_index].filename, request.file_offset + request.bytes_completed));
      return;
    case ReadAttempt::kError:
      EndRead(slot_id, ErrnoStatus(fmt::format("Fail to read '{}' at offset={}, slot_id={}",
                                               context_.files[request.file_index].filename,
                                               request.file_offset + request.bytes_completed, slot_id),
                                   static_cast<int>(-bytes_or_negative_errno)));
      return;
  }
}

void UringBackend::EndRead(int slot_id, Status status) {
  if (!read_open_[static_cast<std::size_t>(slot_id)]) {
    return;
  }
  read_open_[static_cast<std::size_t>(slot_id)] = false;
  context_.on_read_ended(slot_id, std::move(status));
}

Result<> UringBackend::AbandonReads() {
  Stop();
  Status drained;
  // Drain accepted reads before releasing staging. Closing the ring can leave kernel writes in flight.
  std::array<uring::Cqe, 64> cqes{};
  while (submissions_.InFlight()) {
    const int result = ring_.WaitCqe();
    if (result == -EINTR || result == -EAGAIN) {
      continue;
    }
    if (result < 0) {
      drained = ErrnoStatus("Fail to drain io_uring", -result);
      break;
    }
    const unsigned count = ring_.PeekCqes(cqes);
    ring_.AdvanceCq(count);
    submissions_.Reap(count);
  }
  ring_.Close();
  submissions_.DiscardPending();
  to_resubmit_.clear();
  for (std::size_t slot_id = 0; slot_id < read_open_.size(); ++slot_id) {
    EndRead(static_cast<int>(slot_id), Status{StatusCode::kCancelled, "Read was aborted"});
  }
  return drained;
}

void UringBackend::SubmitAttempt(int slot_id) {
  if (!submissions_.Failure().ok()) {
    EndRead(slot_id, submissions_.Failure());
    return;
  }
  if (submissions_.Pending()) {
    to_resubmit_.push_back(slot_id);
    return;
  }
  const ReadRequest& request = context_.read_requests[static_cast<std::size_t>(slot_id)];
  const std::size_t offset = FirstUnreadPageOffset(request);
  uring::Sqe* sqe = ring_.GetSqe();
  if (sqe == nullptr) {
    EndRead(slot_id, Internal("Fail to queue io_uring read: submission queue is full"));
    return;
  }
  sqe->opcode = uring::kOpRead;
  sqe->fd = static_cast<std::int32_t>(request.file_index);
  sqe->flags = uring::kSqeFixedFile;
  sqe->addr = reinterpret_cast<std::uint64_t>(context_.staging_buffer.Data() + request.staging_offset + offset);
  sqe->len = static_cast<std::uint32_t>(request.aligned_size - offset);
  sqe->off = request.file_offset + offset;
  sqe->user_data = static_cast<std::uint64_t>(slot_id);
  submissions_.Queue(slot_id);
  SubmitRingEntry();
}

bool UringBackend::SubmitRingEntry() {
  return submissions_.RecordSubmit(ring_.Submit(),
                                   [this](int slot_id, const Status& failure) { EndRead(slot_id, failure); });
}

bool UringBackend::ReapAttempts() {
  // Batches of 64 keep the completion buffer at 1 KiB regardless of ring depth.
  std::array<uring::Cqe, 64> cqes{};
  bool reaped = false;
  for (;;) {
    const unsigned count = ring_.PeekCqes(cqes);
    ring_.AdvanceCq(count);
    submissions_.Reap(count);
    for (unsigned index = 0; index < count; ++index) {
      CompleteAttempt(static_cast<int>(cqes[index].user_data), cqes[index].res);
    }
    reaped = reaped || count != 0;
    if (count < cqes.size()) {
      return reaped;
    }
  }
}

std::string UringUnavailableReason() {
  uring::Ring ring;
  const int result = ring.Init(2);
  return result < 0 ? std::string{ErrnoStatus("Fail to init io_uring", -result).message()} : std::string{};
}

}  // namespace futuretensor
