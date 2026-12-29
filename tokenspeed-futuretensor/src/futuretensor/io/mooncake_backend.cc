// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/mooncake_backend.h"

#include <fcntl.h>

#include <algorithm>
#include <cstddef>

#include "futuretensor/base/assert.h"
#include "futuretensor/io/io_backend.h"

namespace futuretensor {

Result<> MooncakeBackend::OpenFiles() {
  if (!context_.mooncake_reader) {
    return InvalidArgument("Missing Mooncake reader");
  }
  return OpenFilesWithFlags(context_, O_RDONLY);
}

void MooncakeBackend::CloseFiles() { std::ranges::for_each(context_.files, &UniqueFd::Reset, &SourceFile::fd); }

void MooncakeBackend::Start() {
  workers_.set_worker_number(std::min(batches_.size(), context_.read_requests.size()));
  workers_.set_global_capacity(batches_.size());
  if (workers_.start() != 0) {
    Fatal("Fail to start Mooncake workers");
  }
}

void MooncakeBackend::Stop() { workers_.stop(); }

bool MooncakeBackend::Poll() {
  if (failed_) {
    return false;
  }
  bool progressed = false;
  for (Batch& batch : batches_) {
    if (!batch.read.valid() || !batch.read.ready()) {
      continue;
    }
    const Status status = batch.read.get();
    batch.read = {};
    for (int slot : batch.slots) {
      context_.on_read_ended(slot, status);
    }
    batch.slots.clear();
    if (!status.ok()) {
      failed_ = true;
      return true;
    }
    progressed = true;
  }
  if (pending_.empty()) {
    return progressed;
  }

  // Keep the entire queue from landing on one worker when both finish together.
  const std::size_t limit = (context_.read_requests.size() + batches_.size() - 1) / batches_.size();
  for (Batch& batch : batches_) {
    if (batch.read.valid()) {
      continue;
    }
    batch.slots.swap(pending_);
    if (batch.slots.size() > limit) {
      pending_.assign(batch.slots.begin() + limit, batch.slots.end());
      batch.slots.resize(limit);
    }
    batch.read = workers_.execute([this, &batch] {
      batch.requests.clear();
      for (int slot : batch.slots) {
        batch.requests.push_back(context_.read_requests[static_cast<std::size_t>(slot)]);
      }
      return context_.mooncake_reader(context_.staging_buffer.Data(), batch.requests);
    });
    progressed = true;
    if (pending_.empty()) {
      break;
    }
  }
  return progressed;
}

Result<> MooncakeBackend::AbandonReads() {
  Stop();
  const Status cancelled{StatusCode::kCancelled, "Read was aborted"};
  for (const Batch& batch : batches_) {
    for (int slot : batch.slots) {
      context_.on_read_ended(slot, cancelled);
    }
  }
  for (int slot : pending_) {
    context_.on_read_ended(slot, cancelled);
  }
  return context_.mooncake_reader(context_.staging_buffer.Data(), {});
}

}  // namespace futuretensor
