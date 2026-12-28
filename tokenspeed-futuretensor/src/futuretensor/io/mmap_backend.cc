// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/mmap_backend.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/vfs.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iterator>
#include <mutex>
#include <utility>
#include <vector>

#include "futuretensor/base/assert.h"
#include "futuretensor/io/io_backend.h"
#include "futuretensor/io/memory_filesystem.h"
#include "futuretensor/io/read_completions.h"

namespace futuretensor {

namespace {

// Defer munmap past Close(), which would otherwise wait for every populated page to be unmapped. A background thread is
// no substitute: munmap holds the address space lock that the page faults of the next load need.
struct ParkedMappings {
  std::mutex mutex;
  std::vector<UniqueMapping> mappings;
};

ParkedMappings& GetParkedMappings() {
  static ParkedMappings parked;
  return parked;
}

}  // namespace

MmapBackend::MmapBackend(IoContext& context) : context_{context}, reads_(context.read_requests.size()) {}

MmapBackend::~MmapBackend() = default;

Result<> MmapBackend::OpenFiles() {
  mappings_.clear();
  mappings_.resize(context_.files.size());
  co_await OpenFilesWithFlags(context_, O_RDONLY);
  for (std::size_t i = 0; i < context_.files.size(); ++i) {
    const SourceFile& file = context_.files[i];
    if (file.size == 0) {
      continue;
    }
    void* mapping = ::mmap(nullptr, file.size, PROT_READ, MAP_SHARED, file.fd.Get(), 0);
    if (mapping == MAP_FAILED) {
      co_return ErrnoStatus(fmt::format("Fail to mmap '{}'", file.filename), errno);
    }
    mappings_[i] = UniqueMapping{mapping, file.size};
  }
  co_return OkStatus();
}

std::vector<const char*> MmapBackend::InMemoryMappings() const {
  for (const SourceFile& file : context_.files) {
    struct statfs info {};
    if (::fstatfs(file.fd.Get(), &info) != 0 || !IsMemoryFilesystem(info)) {
      return {};
    }
  }
  std::vector<const char*> mappings;
  std::ranges::transform(mappings_, std::back_inserter(mappings),
                         [](const UniqueMapping& mapping) { return mapping.Data(); });
  return mappings;
}

void MmapBackend::AbandonMappings() {
  std::ranges::for_each(mappings_, &UniqueMapping::Release);
  mappings_.clear();
}

void MmapBackend::CloseFiles() {
  {
    ParkedMappings& parked = GetParkedMappings();
    std::lock_guard lock{parked.mutex};
    std::ranges::move(mappings_, std::back_inserter(parked.mappings));
  }
  mappings_.clear();
  std::ranges::for_each(context_.files, &UniqueFd::Reset, &SourceFile::fd);
}

void MmapBackend::ReadChunk(int slot_id) {
  const auto slot = static_cast<std::size_t>(slot_id);
  const ReadRequest& request = context_.read_requests[slot];
  if (request.readable_size == 0) {
    context_.on_read_ended(slot_id, OkStatus());
    return;
  }
  const char* source = mappings_[request.file_index].Data() + request.file_offset;
  char* destination = context_.staging_buffer.Data() + request.staging_offset;
  reads_[slot] = workers_.execute([this, source, destination, size = request.readable_size] {
    std::memcpy(destination, source, size);
    finished_reads_.fetch_add(1, std::memory_order_release);
  });
}

void MmapBackend::Start() {
  workers_.set_worker_number(context_.read_requests.size());
  workers_.set_global_capacity(context_.read_requests.size());
  if (workers_.start() != 0) {
    Fatal("Fail to start MMAP worker pool");
  }
}

void MmapBackend::Stop() { workers_.stop(); }

bool MmapBackend::Poll() {
  return PollReadCompletions(finished_reads_, reads_, [this](int slot_id, auto& read) {
    if (!read.ready()) {
      return false;
    }
    read = {};
    context_.on_read_ended(slot_id, OkStatus());
    return true;
  });
}

Result<> MmapBackend::AbandonReads() {
  Stop();
  for (std::size_t slot_id = 0; slot_id < reads_.size(); ++slot_id) {
    if (std::exchange(reads_[slot_id], {}).valid()) {
      context_.on_read_ended(static_cast<int>(slot_id), Status{StatusCode::kCancelled, "Read was aborted"});
    }
  }
  return OkStatus();
}

void UnmapDeferredMappings() {
  std::vector<UniqueMapping> unmapping;
  {
    ParkedMappings& parked = GetParkedMappings();
    std::lock_guard lock{parked.mutex};
    unmapping.swap(parked.mappings);
  }
}

}  // namespace futuretensor
