// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/staging_copy.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "futuretensor/base/alignment.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/condition.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/reactor.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/loader/stream_queue.h"

namespace futuretensor {

Status Loader::RunStagingCopy() {
  const cuda::Api& api = cuda::GetApi();
  const std::vector<LoadEntry>& entries = config_.entries;
  HostStagingBuffer& staging_buffer = io_context_.staging_buffer;
  const char* staging_base = staging_buffer.Data();
  const std::size_t segment_size = HostStagingBuffer::kRegistrationSegmentSize;
  MappingPins mapping_pins{mapping_pin_limit_};
  Reactor reactor;
  AbortSource abort;
  const Reactor::Registration stop_poller_registration = AbortWithPipeline(abort);
  // Poll submissions before testing the stream for idle time.
  Receiver<StagingCopyTask> submissions{copy_submissions_, abort};
  Receiver<std::size_t> registrations{registration_requests_, abort};
  StatusOr<std::unique_ptr<StreamQueue>> opened = StreamQueue::Create(kCopyDepth, abort);
  if (!opened.ok()) {
    return opened.status();
  }
  const std::unique_ptr<StreamQueue> slices = *std::move(opened);
  Condition pinned{&abort};

  const auto complete = [this](Future<> copied, StagingCopyTask task) -> Future<> {
    co_await std::move(copied);
    staging_releases_.Push(task.entry_index);
    copy_completions_.Push(task);
    co_return OkStatus();
  };
  // Queued copies can use unpinned mappings. Subsequent reads fall back to staging.
  const auto pin_segment = [&, this](std::size_t file_index, std::size_t file_offset) -> Status {
    const std::size_t offset = RoundDown(file_offset, segment_size);
    char* data = const_cast<char*>(file_mappings_[file_index]) + offset;
    const std::int64_t copy = slices->SubmittedCount() + 1;
    if (mapping_pins.Reuse(data, copy) || mapping_pin_failed_) {
      return OkStatus();
    }
    const std::size_t size = std::min(segment_size, RoundUp(io_context_.files[file_index].size, PageSize()) - offset);
    Status unpinned = mapping_pins.MakeRoom(size, slices->CompletedCount(), [&](char* segment) -> Status {
      return cuda::Check(api.host_unregister(segment), "cudaHostUnregister");
    });
    if (!unpinned.ok()) {
      return unpinned;
    }
    if (api.host_register(data, size, mapping_register_flags_) != cuda::kSuccess) {
      api.get_last_error();
      mapping_pin_failed_ = true;
      return OkStatus();
    }
    mapping_pins.Add(data, size, copy);
    return OkStatus();
  };
  const auto copy = [&, this]() -> Future<> {
    for (;;) {
      const StagingCopyTask task = co_await submissions.Pop();
      const LoadEntry& entry = entries[task.entry_index];
      const std::size_t tensor_size = entry.size;
      const char* source_base = task.from_mapping ? file_mappings_[entry.file_index] : staging_base;
      std::size_t source_offset = task.from_mapping ? entry.file_offset : task.tensor_staging_offset;
      std::size_t submitted_bytes = 0;
      // Even an empty tensor needs a completion event.
      do {
        while (!task.from_mapping && tensor_size != 0 && source_offset >= staging_buffer.RegisteredBytes()) {
          co_await pinned.Wait();
        }
        co_await slices->WaitForRoom();

        const std::size_t slice_size = CopySliceSize(source_offset, tensor_size - submitted_bytes, task.from_mapping);
        if (task.from_mapping && slice_size != 0) {
          co_await pin_segment(entry.file_index, source_offset);
        }
        if (slice_size != 0) {
          co_await cuda::Check(
              api.memcpy_async(DeviceBuffer() + task.device_offset + submitted_bytes, source_base + source_offset,
                               slice_size, cuda::kMemcpyHostToDevice, slices->Stream()),
              "cudaMemcpyAsync");
        }
        source_offset += slice_size;
        submitted_bytes += slice_size;

        Detach(abort, submitted_bytes == tensor_size ? complete(slices->Mark(), task) : slices->Mark());
      } while (submitted_bytes != tensor_size);
    }
  };
  const auto pin = [&]() -> Future<> {
    for (;;) {
      const std::size_t registration_end = co_await registrations.Pop();
      while (staging_buffer.RegisteredBytes() < registration_end) {
        // Registration stalls the device. Let pending copies run before pinning another segment.
        co_await reactor.Yield();
        co_await slices->WaitUntilIdle();
        co_await staging_buffer.RegisterNextSegment();
        pinned.Broadcast();
      }
    }
  };

  Status ended = reactor.Run(RunFibers(abort, copy(), pin()));
  pinned_mapping_segments_ = mapping_pins.Remaining();
  if (ended.ok() || ended.code() == StatusCode::kCancelled) {
    Status drained = slices->Drain();
    if (drained.ok()) {
      return ended;
    }
    ended = std::move(drained);
  }
  // An event can fail after its copy was queued. Synchronize the stream and preserve the original error.
  staging_drained_ = api.stream_synchronize(slices->Stream()) == cuda::kSuccess;
  return ended;
}

}  // namespace futuretensor
