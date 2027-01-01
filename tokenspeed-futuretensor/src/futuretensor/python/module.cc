// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "futuretensor/io/io_backend.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/io/mooncake_backend.h"
#include "futuretensor/io/page_cache.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/python/bindings.h"

namespace nb = nanobind;

namespace futuretensor {

namespace {

using Range = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>;
using StoreRead = std::function<void(std::uintptr_t, std::size_t, const std::vector<Range>&)>;

MooncakeReader MakeMooncakeReader(StoreRead read, std::size_t size) {
  if (!read) {
    return {};
  }
  return [read = std::move(read), size](char* staging, std::span<const ReadRequest> requests) -> Status {
    try {
      std::vector<Range> ranges;
      ranges.reserve(requests.size());
      for (const ReadRequest& request : requests) {
        ranges.emplace_back(request.file_index, request.file_offset, request.readable_size, request.staging_offset);
      }
      read(reinterpret_cast<std::uintptr_t>(staging), size, ranges);
      return OkStatus();
    } catch (nb::python_error& error) {
      const nb::gil_scoped_acquire gil;
      Status failed = Unavailable("Fail to read Mooncake Store: {}", error.what());
      error.restore();
      PyErr_Clear();
      return failed;
    } catch (const std::exception& error) {
      return Unavailable("Fail to read Mooncake Store: {}", error.what());
    }
  };
}

std::unique_ptr<Loader> MakeLoader(const IndexedLoadPlan& plan, int device, int rank, int world_size,
                                   std::size_t communicator_address, std::size_t staging_buffer_size,
                                   std::size_t device_buffer_size, std::size_t aligned_maximum_tensor_size,
                                   std::size_t chunk_size, std::size_t io_depth, int backend, cuda::Runtime runtime,
                                   std::optional<std::pair<std::uintptr_t, std::uintptr_t>> shmem,
                                   futuretensor::TransferWindow* adopted_window, bool keep_window,
                                   StoreRead mooncake_reader) {
  std::vector<std::string> filenames = plan.index->paths;
  std::vector<LoadEntry> entries = plan.plan.entries;
  nb::gil_scoped_release release;
  LoaderConfig config{
      .filenames = std::move(filenames),
      .runtime = runtime,
      .device = device,
      .rank = rank,
      .world_size = world_size,
      .communicator = reinterpret_cast<nccl::Communicator>(communicator_address),  // NOLINT(performance-no-int-to-ptr)
      .staging_buffer_size = staging_buffer_size,
      .device_buffer_size = device_buffer_size,
      .aligned_maximum_tensor_size = aligned_maximum_tensor_size,
      .chunk_size = chunk_size,
      .io_depth = io_depth,
      .backend = static_cast<Backend>(backend),
      .entries = std::move(entries),
      .keep_window = keep_window,
      .mooncake_reader = MakeMooncakeReader(std::move(mooncake_reader), staging_buffer_size),
  };
  if (shmem) {
    config.symmetric_window = {
        .buffer = reinterpret_cast<void*>(shmem->first),            // NOLINT(performance-no-int-to-ptr)
        .signals = reinterpret_cast<std::int32_t*>(shmem->second),  // NOLINT(performance-no-int-to-ptr)
    };
  }
  if (adopted_window != nullptr) {
    config.adopted_window = *adopted_window;
  }
  std::unique_ptr<Loader> loader = Unwrap(Core([&] { return Loader::Create(std::move(config)); }));
  // Only a loader that opened owns the window; a failed open leaves it with the caller.
  if (adopted_window != nullptr) {
    *adopted_window = futuretensor::TransferWindow{};
  }
  return loader;
}

ReadyEntry WaitForEntry(Loader& loader) {
  std::optional<ReadyEntry> entry;
  for (;;) {
    {
      nb::gil_scoped_release release;
      entry = Unwrap(Core([&] { return loader.Next(); }));
    }
    if (entry) {
      return *entry;
    }
    if (PyErr_CheckSignals() != 0) {
      Core([&] { loader.Interrupt(); });
      throw nb::python_error();
    }
  }
}

nb::tuple EntryTuple(const ReadyEntry& entry, int device, const IndexedLoadPlan& plan) {
  return nb::make_tuple(entry.entry_index, MakeDlpackCapsule(entry.data, entry.size, device),
                        PartsOfEntry(plan, entry.entry_index));
}

nb::tuple NextEntry(Loader& loader, const IndexedLoadPlan& plan) {
  return EntryTuple(WaitForEntry(loader), loader.Device(), plan);
}

nb::list NextBatch(Loader& loader, const IndexedLoadPlan& plan, std::size_t max_entries, std::size_t byte_target) {
  const ReadyEntry first = WaitForEntry(loader);
  nb::list batch;
  batch.append(EntryTuple(first, loader.Device(), plan));
  // Waiting for another entry here could deadlock a full transfer window.
  std::size_t bytes = first.size;
  for (std::size_t i = 1; i < max_entries && bytes < byte_target; ++i) {
    const auto entry = Core([&] { return loader.TryNextReady(); });
    if (!entry) {
      break;
    }
    batch.append(EntryTuple(*entry, loader.Device(), plan));
    bytes += entry->size;
  }
  return batch;
}

void CloseLoader(Loader& loader) {
  const auto close = [&loader] {
    nb::gil_scoped_release release;
    return Core([&] { return loader.Close(); });
  };
  loader.RequestClose();
  // Ctrl-C must interrupt a stalled distributed drain.
  for (;;) {
    {
      nb::gil_scoped_release release;
      if (Core([&] { return loader.AwaitEveryRank(); })) {
        break;
      }
    }
    if (PyErr_CheckSignals() != 0) {
      nb::python_error interrupt;
      Core([&] { loader.Interrupt(); });
      static_cast<void>(close());
      throw interrupt;
    }
  }
  const Result<> closed = close();
  // Preserve the pending KeyboardInterrupt.
  if (!closed.ok() && closed.status().code() != StatusCode::kCancelled) {
    Raise(closed.status());
  }
}

// Convert Python errors to Status before returning through the exception-free core.
void StartControlTransport(Loader& loader, int listener_fd, std::int64_t session_token,
                           std::vector<TcpEndpoint> endpoints, std::function<void()> abort_communicator) {
  auto abort = [abort_communicator = std::move(abort_communicator)]() -> Status {
    try {
      abort_communicator();
      return OkStatus();
    } catch (nb::python_error& error) {
      const nb::gil_scoped_acquire gil;
      Status failed = Unavailable("Fail to abort communicator: {}", error.what());
      error.restore();
      PyErr_Clear();
      return failed;
    } catch (const std::exception& error) {
      return Unavailable("Fail to abort communicator: {}", error.what());
    }
  };
  nb::gil_scoped_release release;
  Unwrap(Core([&] {
    return loader.StartControlTransport(listener_fd, session_token, std::move(endpoints), std::move(abort));
  }));
}

}  // namespace

}  // namespace futuretensor

NB_MODULE(_C, module) {
  using futuretensor::Backend;
  using futuretensor::Core;
  using futuretensor::Loader;
  using futuretensor::Unwrap;

  module.doc() = "FutureTensor native loader";
  module.attr("MAX_IO_DEPTH") = futuretensor::kMaxIoDepth;
  module.attr("MAX_CHUNK_SIZE") = futuretensor::kMaxChunkSize;
  module.attr("TENSOR_ALIGNMENT") = futuretensor::kTensorAlignment;

  using futuretensor::cuda::Runtime;
  nb::enum_<Runtime>(module, "Runtime")
      .value("CUDA", Runtime::kCuda)
      .value("HIP", Runtime::kHip)
      .value("ASCEND", Runtime::kAscend);
  futuretensor::RegisterIndexedLoadPlan(module);

  nb::class_<futuretensor::TransferWindow>(module, "TransferWindow")
      .def_prop_ro("size", [](const futuretensor::TransferWindow& window) { return window.size; })
      .def(
          "release",
          [](futuretensor::TransferWindow& window) {
            Unwrap(Core([&] { return futuretensor::ReleaseTransferWindow(window); }));
          },
          nb::call_guard<nb::gil_scoped_release>(), "Deregister and free, on every rank at the same point");

  nb::class_<Loader>(module, "Loader")
      .def(nb::new_(&futuretensor::MakeLoader), nb::arg("plan"), nb::arg("device"), nb::arg("rank"),
           nb::arg("world_size"), nb::arg("communicator"), nb::arg("staging_buffer_size"),
           nb::arg("device_buffer_size"), nb::arg("aligned_maximum_tensor_size"), nb::arg("chunk_size"),
           nb::arg("io_depth"), nb::arg("backend"), nb::arg("runtime"), nb::arg("shmem").none(),
           nb::arg("adopted_window").none() = nb::none(), nb::arg("keep_window") = false,
           nb::arg("mooncake_reader").none() = nb::none())
      .def("next_batch", &futuretensor::NextBatch, nb::arg("plan"), nb::arg("max_entries"), nb::arg("byte_target"))
      .def("next", &futuretensor::NextEntry, nb::arg("plan"),
           "The next entry of the plan the loader was made with that is ready: its index, its bytes as a DLPack "
           "capsule, and its parts as (tensor index, first row, begin, end, shape, strides)")
      .def("start_transfers", &Loader::StartTransfers)
      .def("take_kept_window", &Loader::TakeKeptWindow)
      .def(
          "cancel_open", [](Loader& loader) { Unwrap(Core([&] { return loader.CancelOpen(); })); },
          nb::call_guard<nb::gil_scoped_release>())
      .def("release", [](Loader& loader, std::size_t entry_index) { Core([&] { loader.Release(entry_index); }); })
      .def("close", &futuretensor::CloseLoader)
      .def("load_stats",
           [](const Loader& loader) {
             nb::dict stats;
             for (const auto& [name, value] : loader.Summary()) {
               stats[name.c_str()] = value;
             }
             return stats;
           })
      .def("fail",
           [](Loader& loader, const std::string& message) {
             Core([&] { loader.Fail(futuretensor::Unavailable("{}", message)); });
           })
      .def("start_control_transport", &futuretensor::StartControlTransport);

  module.def("is_file_in_memory", &futuretensor::IsFileInMemory, nb::arg("filename"),
             "Whether the file lives on tmpfs or ramfs");
  module.def("page_cache_bytes", &futuretensor::PageCacheBytes, nb::arg("filenames"),
             "Bytes of the files in the page cache, their total size, and whether all are on a block device; "
             "(0, 0, False) when unknown, as it is before Linux 6.5");
  module.def(
      "release_process_resources", [] { Unwrap(Core([] { return futuretensor::ReleaseProcessResources(); })); },
      "Release process-wide CUDA resources before the interpreter tears the runtime down");
  module.def("uring_unavailable_reason", [] { return Core([] { return futuretensor::UringUnavailableReason(); }); });
}
