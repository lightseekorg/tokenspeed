// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/loader.h"

#include <absl/time/time.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "control/loopback_listener.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/tcp_socket.h"
#include "futuretensor/gpu/cuda.h"
#include "futuretensor/io/io_types.h"
#include "loader/fake_gpu.h"
#include "loader/load_plan_test_helpers.h"

namespace futuretensor::test {
namespace {

LoaderConfig Config(Files& files) {
  return {.filenames = {files.WriteBytes("weights", "_data")},
          .runtime = cuda::Runtime::kCuda,
          .staging_buffer_size = PageSize(),
          .device_buffer_size = 3 * kTensorAlignment,
          .aligned_maximum_tensor_size = kTensorAlignment,
          .chunk_size = PageSize(),
          .io_depth = 1,
          .backend = Backend::kMmap,
          .entries = {{.file_offset = 1, .size = 4, .target_ranks = {0}}}};
}

StatusOr<ReadyEntry> Next(Loader& loader) {
  for (;;) {
    auto entry = loader.Next();
    if (!entry.ok()) {
      return entry.status();
    }
    if (*entry) {
      return **entry;
    }
  }
}

void CheckData(Loader& loader, std::string_view expected = "data") {
  const auto entry = Next(loader);
  CATCH_INFO(entry.status().message());
  CATCH_REQUIRE(entry.ok());
  CATCH_CHECK(entry->entry_index == 0);
  CATCH_REQUIRE(entry->size == expected.size());
  CATCH_CHECK(std::string_view(static_cast<const char*>(entry->data), entry->size) == expected);
}

CATCH_TEST_CASE("LoaderTest.CancelsHostWorkersWhenDeviceAllocationFails") {
  Files files;
  FakeGpu gpu;
  gpu.fail_alloc = true;
  auto opened = Loader::Create(Config(files));
  CATCH_REQUIRE_FALSE(opened.ok());
  CATCH_CHECK(opened.status().message().contains("cudaMalloc"));
  CATCH_CHECK(ReleaseProcessResources().ok());
}

CATCH_TEST_CASE("LoaderTest.APendingCopyCannotBeDeliveredOrDiscarded") {
  Files files;
  FakeGpu gpu;
  gpu.query_result = cuda::kErrorNotReady;
  auto opened = Loader::Create(Config(files));
  CATCH_REQUIRE(opened.ok());
  Loader& loader = **opened;
  CATCH_REQUIRE(gpu.queried.WaitForNotificationWithTimeout(absl::Seconds(5)));

  CATCH_SECTION("completion makes the tensor visible") {
    auto pending = loader.Next();
    CATCH_REQUIRE(pending.ok());
    CATCH_CHECK_FALSE((*pending).has_value());
    gpu.query_result = cuda::kSuccess;
    CheckData(loader);
    loader.Release(0);
    CATCH_CHECK(Next(loader).status().code() == StatusCode::kOutOfRange);
    gpu.fail_free = true;
    CATCH_CHECK(loader.Close().status().message().contains("cudaFree"));
    CATCH_CHECK(gpu.frees.load() == 0);
    CATCH_CHECK(loader.Close().ok());
  }
  CATCH_SECTION("early close drains the outstanding event") {
    CATCH_CHECK(loader.Close().ok());
    CATCH_CHECK(gpu.event_synchronizations.load() == 1);
  }
  CATCH_SECTION("a failed event forces stream synchronization and survives close") {
    gpu.query_result = 1;
    const Status failure = Next(loader).status();
    CATCH_REQUIRE(failure.message().contains("cudaEventQuery"));
    CATCH_CHECK(loader.Close().status() == failure);
    CATCH_CHECK(gpu.stream_synchronizations.load() == 1);
  }
  CATCH_CHECK(gpu.frees.load() == 1);
  CATCH_CHECK(ReleaseProcessResources().ok());
}

struct DistributedLoad {
  explicit DistributedLoad(FakeGpu& gpu)
      : gpu{gpu}, listeners(gpu.ranks.size()), aborts(listeners.size()), ranks(listeners.size()) {}

  ~DistributedLoad() {
    if (gpu.fail_second_put) {
      gpu.Resume();
    }
    // If an assertion stopped the load, wake every peer before joining the first coordinator.
    for (auto& rank : ranks) {
      if (rank) {
        rank->Interrupt();
      }
    }
    for (auto& rank : ranks) {
      if (rank) {
        static_cast<void>(rank->CancelOpen());
      }
    }
  }

  void Open(LoaderConfig config, std::span<TransferWindow> windows = {}) {
    config.world_size = static_cast<int>(ranks.size());
    auto& targets = config.entries.front().target_ranks;
    targets.resize(ranks.size());
    std::iota(targets.begin(), targets.end(), 0);
    for (int i = 0; i < config.world_size; ++i) {
      config.rank = i;
      config.communicator = gpu.Communicator(i);
      if (!windows.empty()) {
        config.adopted_window = std::exchange(windows[i], TransferWindow{});
      }
      auto opened = Loader::Create(config);
      CATCH_INFO(opened.status().message());
      CATCH_REQUIRE(opened.ok());
      ranks[i] = *std::move(opened);
    }
  }

  void Start() {
    std::vector<TcpEndpoint> endpoints;
    for (const auto& listener : listeners) {
      endpoints.push_back(listener.Endpoint());
    }
    for (auto& rank : ranks) {
      rank->StartTransfers();
    }
    CATCH_REQUIRE(gpu.registered.WaitForNotificationWithTimeout(absl::Seconds(5)));
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      const auto abort = [this, i] {
        ++aborts[i];
        gpu.Abort(i);
        return OkStatus();
      };
      CATCH_REQUIRE(ranks[i]->StartControlTransport(listeners[i].Fd(), 42, endpoints, abort).ok());
    }
  }

  std::map<std::string, std::int64_t> Totals() const {
    std::map<std::string, std::int64_t> totals;
    for (const auto& rank : ranks) {
      for (const auto& [key, value] : rank->Summary()) {
        totals[key] += value;
      }
    }
    return totals;
  }

  FakeGpu& gpu;
  std::vector<LoopbackListener> listeners;
  std::vector<int> aborts;
  std::vector<std::unique_ptr<Loader>> ranks;
};

CATCH_TEST_CASE("LoaderTest.TwoRanksShareOneMooncakeRead") {
  Files files;
  FakeGpu gpu{2};
  std::atomic<std::size_t> bytes{0};
  DistributedLoad load{gpu};
  LoaderConfig config = Config(files);
  config.backend = Backend::kMooncake;
  config.mooncake_reader = [&](char* staging, std::span<const ReadRequest> requests) {
    for (const ReadRequest& request : requests) {
      std::memcpy(staging + request.staging_offset, &"_warm"[request.file_offset], request.readable_size);
      bytes += request.readable_size;
    }
    return OkStatus();
  };
  load.Open(std::move(config));
  load.Start();
  for (auto& rank : load.ranks) {
    CheckData(*rank, "warm");
    rank->Release(0);
    rank->RequestClose();
  }
  for (auto& rank : load.ranks) {
    CATCH_REQUIRE(rank->Close().ok());
  }
  CATCH_CHECK(bytes.load() == 5);
  CATCH_CHECK(load.Totals().at("put_bytes") == 4);
}

CATCH_TEST_CASE("LoaderTest.TwoRanksShareOneReadAndFinishTogether") {
  Files files;
  FakeGpu gpu{2};
  DistributedLoad load{gpu};
  load.Open(Config(files));
  auto& ranks = load.ranks;
  CATCH_SECTION("another rank cancels open before collective registration") {
    for (auto& rank : ranks) {
      CATCH_CHECK(rank->CancelOpen().ok());
    }
  }
  CATCH_SECTION("the last user release gates commit") {
    load.Start();
    for (auto& rank : ranks) {
      CheckData(*rank);
    }
    ranks[1]->RequestClose();
    CATCH_CHECK_FALSE(ranks[1]->AwaitEveryRank());
    CATCH_SECTION("release lets both ranks commit") {
      ranks[0]->Release(0);
      CATCH_CHECK(Next(*ranks[0]).status().code() == StatusCode::kOutOfRange);
      // Each failure is injected once. A retry must resume at the resource still owned.
      void* const registered = gpu.ranks[0].buffer;
      CATCH_REQUIRE(registered != nullptr);
      gpu.fail_deregister = true;
      gpu.fail_free = true;
      struct CloseStep {
        std::string_view error;
        void* registered_buffer;
        int deregistrations;
        int frees;
      };
      const std::array steps{
          CloseStep{"ncclCommWindowDeregister", registered, 1, 0},
          CloseStep{"ncclMemFree", nullptr, 2, 0},
          CloseStep{"", nullptr, 2, 1},
          CloseStep{"", nullptr, 2, 1},
      };
      for (const auto& [error, buffer, deregistrations, frees] : steps) {
        CATCH_CAPTURE(error, deregistrations, frees);
        const Status closed = ranks[0]->Close();
        CATCH_REQUIRE(closed.code() == (error.empty() ? StatusCode::kOk : StatusCode::kUnavailable));
        CATCH_CHECK(closed.message().contains(error));
        CATCH_CHECK(gpu.deregistrations == deregistrations);
        CATCH_CHECK(gpu.frees.load() == frees);
        CATCH_CHECK(gpu.ranks[0].buffer == buffer);
        CATCH_CHECK_FALSE(ranks[0]->TakeKeptWindow());
      }
      CATCH_CHECK(ranks[1]->Close().ok());
      CATCH_CHECK(load.aborts == std::vector{0, 0});
      const auto totals = load.Totals();
      CATCH_CHECK(totals.at("read_bytes") == 5);
      CATCH_CHECK(totals.at("put_bytes") == 4);
      CATCH_CHECK(totals.at("received_bytes") == 4);
    }
    CATCH_SECTION("interrupt aborts both communicators once") {
      ranks[0]->Interrupt();
      CATCH_CHECK(ranks[0]->Close().status().code() == StatusCode::kCancelled);
      CATCH_CHECK(ranks[1]->Close().status().code() == StatusCode::kUnavailable);
      CATCH_CHECK(load.aborts == std::vector{1, 1});
    }
  }
  CATCH_CHECK(gpu.frees.load() == 2);
  CATCH_CHECK(ReleaseProcessResources().ok());
}

CATCH_TEST_CASE("LoaderTest.ThreeRanksReuseWindowsAndRetryOnlyUnfinishedReleases") {
  Files files;
  FakeGpu gpu{3};
  LoaderConfig config = Config(files);
  config.keep_window = true;
  std::array<TransferWindow, 3> windows{};
  const auto run = [&](std::string_view expected, std::span<TransferWindow> adopted) {
    DistributedLoad load{gpu};
    load.Open(config, adopted);
    load.Start();
    for (auto& rank : load.ranks) {
      CheckData(*rank, expected);
      rank->Release(0);
    }
    for (std::size_t i = 0; i < load.ranks.size(); ++i) {
      auto& rank = *load.ranks[i];
      CATCH_REQUIRE(rank.Close().ok());
      const auto kept = rank.TakeKeptWindow();
      CATCH_REQUIRE(kept);
      CATCH_CHECK_FALSE(rank.TakeKeptWindow());
      CATCH_CHECK(kept->buffer == gpu.ranks[i].buffer);
      CATCH_CHECK(kept->communicator == gpu.Communicator(i));
      windows[i] = *kept;
    }
    CATCH_CHECK(load.Totals().at("read_bytes") == 5);
    CATCH_CHECK(gpu.registrations == 3);
    CATCH_CHECK(gpu.deregistrations == 0);
    CATCH_CHECK(gpu.frees.load() == 0);
    CATCH_REQUIRE(gpu.puts.size() == 2);
    const int reader = gpu.puts.front().first;
    const int relay = (reader + 1) % 3;
    CATCH_CHECK(gpu.puts == std::vector{std::pair{reader, relay}, std::pair{relay, (relay + 1) % 3}});
    CATCH_CHECK(gpu.waits == gpu.puts);
    gpu.puts.clear();
    gpu.waits.clear();
  };
  run("data", {});
  config.filenames = {files.WriteBytes("next", "_next")};
  run("next", windows);

  for (auto& window : windows) {
    const TransferWindow original = window;
    gpu.fail_deregister = true;
    CATCH_REQUIRE(ReleaseTransferWindow(window).status().message().contains("ncclCommWindowDeregister"));
    CATCH_CHECK(window.window == original.window);
    CATCH_CHECK(window.buffer == original.buffer);
  }
  CATCH_CHECK(gpu.frees.load() == 0);

  for (auto& window : windows) {
    void* buffer = window.buffer;
    gpu.fail_free = true;
    CATCH_REQUIRE(ReleaseTransferWindow(window).status().message().contains("ncclMemFree"));
    CATCH_CHECK(window.window == nullptr);
    CATCH_CHECK(window.buffer == buffer);
  }
  CATCH_CHECK(gpu.frees.load() == 0);
  const int deregistrations = gpu.deregistrations;
  for (auto& window : windows) {
    CATCH_REQUIRE(ReleaseTransferWindow(window).ok());
    CATCH_CHECK(window.buffer == nullptr);
    CATCH_CHECK(window.window == nullptr);
  }
  CATCH_CHECK(gpu.deregistrations == deregistrations);
  CATCH_CHECK(gpu.frees.load() == 3);
  CATCH_CHECK(ReleaseProcessResources().ok());
}

CATCH_TEST_CASE("LoaderTest.AnOpenCancelledBeforeTransfersGivesTheAdoptedWindowBack") {
  Files files;
  FakeGpu gpu{2};
  LoaderConfig config = Config(files);
  config.keep_window = true;
  std::array<TransferWindow, 2> windows{};
  {
    DistributedLoad load{gpu};
    load.Open(config);
    load.Start();
    for (auto& rank : load.ranks) {
      CheckData(*rank);
      rank->Release(0);
    }
    for (std::size_t i = 0; i < load.ranks.size(); ++i) {
      CATCH_REQUIRE(load.ranks[i]->Close().ok());
      const auto kept = load.ranks[i]->TakeKeptWindow();
      CATCH_REQUIRE(kept);
      windows[i] = *kept;
    }
  }
  config.keep_window = false;
  DistributedLoad load{gpu};
  load.Open(config, windows);
  for (std::size_t i = 0; i < load.ranks.size(); ++i) {
    CATCH_REQUIRE(load.ranks[i]->CancelOpen().ok());
    const auto kept = load.ranks[i]->TakeKeptWindow();
    CATCH_REQUIRE(kept);
    CATCH_CHECK(kept->buffer == gpu.ranks[i].buffer);
    windows[i] = *kept;
  }
  CATCH_CHECK(gpu.registrations == 2);
  CATCH_CHECK(gpu.deregistrations == 0);
  CATCH_CHECK(gpu.frees.load() == 0);
  for (auto& window : windows) {
    CATCH_REQUIRE(ReleaseTransferWindow(window).ok());
  }
  CATCH_CHECK(gpu.deregistrations == 2);
  CATCH_CHECK(gpu.frees.load() == 2);
  CATCH_CHECK(ReleaseProcessResources().ok());
}

CATCH_TEST_CASE("LoaderTest.AFailedSecondHopAbortsAllThreeRanks") {
  Files files;
  FakeGpu gpu{3};
  gpu.fail_second_put = true;
  DistributedLoad load{gpu};
  load.Open(Config(files));
  load.Start();
  CATCH_REQUIRE(gpu.forwarding.WaitForNotificationWithTimeout(absl::Seconds(5)));
  const auto [reader, relay] = gpu.puts.at(0);
  const int last = gpu.puts.at(1).second;
  CATCH_REQUIRE(gpu.puts.at(1).first == relay);
  CATCH_REQUIRE(last != reader);
  CheckData(*load.ranks[reader]);
  CheckData(*load.ranks[relay]);
  gpu.Resume();
  CATCH_CHECK(Next(*load.ranks[last]).status().code() == StatusCode::kUnavailable);
  for (int i = 0; i < 3; ++i) {
    const Status closed = load.ranks[i]->Close();
    CATCH_CHECK(closed.code() == StatusCode::kUnavailable);
    if (i == relay) {
      CATCH_CHECK(closed.message().contains("ncclPutSignal"));
    }
  }
  CATCH_CHECK(load.aborts == std::vector{1, 1, 1});
  CATCH_CHECK(gpu.deregistrations == 0);
  CATCH_CHECK(gpu.frees.load() == 3);
  CATCH_CHECK(ReleaseProcessResources().ok());
}

CATCH_TEST_CASE("LoaderTest.AscendTransferLoadsGuardAndRetainTheirSymmetricWindow") {
  Files files;

  const auto start_ascend = [](DistributedLoad& load) {
    std::vector<TcpEndpoint> endpoints;
    for (const auto& listener : load.listeners) {
      endpoints.push_back(listener.Endpoint());
    }
    for (auto& rank : load.ranks) {
      rank->StartTransfers();
    }
    for (std::size_t i = 0; i < load.ranks.size(); ++i) {
      const auto abort = [&load, i] {
        ++load.aborts[i];
        load.gpu.Resume();
        return OkStatus();
      };
      CATCH_REQUIRE(load.ranks[i]->StartControlTransport(load.listeners[i].Fd(), 42, endpoints, abort).ok());
    }
  };

  CATCH_SECTION("disjoint entries skip ACLSHMEM and free local buffers") {
    FakeGpu gpu{2};
    DistributedLoad load{gpu};
    LoaderConfig config = Config(files);
    config.runtime = cuda::Runtime::kAscend;
    config.world_size = 2;
    config.entries = {{.file_offset = 1, .size = 4, .target_ranks = {0}},
                      {.file_offset = 1, .size = 4, .target_ranks = {1}}};
    for (int i = 0; i < 2; ++i) {
      config.device = i;
      config.rank = i;
      auto opened = Loader::Create(config);
      CATCH_REQUIRE(opened.ok());
      load.ranks[i] = *std::move(opened);
    }
    start_ascend(load);
    for (int i = 0; i < 2; ++i) {
      const auto entry = Next(*load.ranks[i]);
      CATCH_REQUIRE(entry.ok());
      load.ranks[i]->Release(entry->entry_index);
      load.ranks[i]->RequestClose();
    }
    for (auto& rank : load.ranks) {
      CATCH_REQUIRE(rank->Close().ok());
    }
    CATCH_CHECK(gpu.shmem_acquires == 0);
    CATCH_CHECK(gpu.shmem_releases == 0);
    CATCH_CHECK(gpu.shmem_poisoned == 0);
    CATCH_CHECK(gpu.registrations == 0);
    CATCH_CHECK(gpu.frees.load() == 2);
  }

  CATCH_SECTION("successful transfer, cancelled open, and rejected acquire balance the guard without freeing") {
    FakeGpu gpu{2};
    LoaderConfig config = Config(files);
    config.runtime = cuda::Runtime::kAscend;
    config.world_size = 2;
    config.entries.front().target_ranks = {0, 1};
    gpu.shmem_buffer_size = config.device_buffer_size;
    std::array<std::vector<char>, 2> buffers{std::vector<char>(config.device_buffer_size),
                                             std::vector<char>(config.device_buffer_size)};
    std::array<std::array<std::int32_t, 2>, 2> signals{};

    {
      DistributedLoad load{gpu};
      for (int i = 0; i < 2; ++i) {
        config.device = i;
        config.rank = i;
        config.symmetric_window = {.buffer = buffers[i].data(), .signals = signals[i].data()};
        auto opened = Loader::Create(config);
        CATCH_REQUIRE(opened.ok());
        load.ranks[i] = *std::move(opened);
      }
      start_ascend(load);
      for (auto& rank : load.ranks) {
        CheckData(*rank);
        rank->Release(0);
        rank->RequestClose();
      }
      for (auto& rank : load.ranks) {
        CATCH_REQUIRE(rank->Close().ok());
      }
      CATCH_CHECK(gpu.shmem_acquires == 2);
      CATCH_CHECK(gpu.shmem_releases == 2);
      CATCH_CHECK(gpu.shmem_poisoned == 0);
      CATCH_CHECK(gpu.registrations == 0);
      CATCH_CHECK(gpu.frees.load() == 0);
      CATCH_CHECK(gpu.puts.size() == 1);
      CATCH_CHECK(gpu.waits == gpu.puts);
    }

    {
      DistributedLoad load{gpu};
      for (int i = 0; i < 2; ++i) {
        config.device = i;
        config.rank = i;
        config.symmetric_window = {.buffer = buffers[i].data(), .signals = signals[i].data()};
        auto opened = Loader::Create(config);
        CATCH_REQUIRE(opened.ok());
        load.ranks[i] = *std::move(opened);
      }
      for (auto& rank : load.ranks) {
        CATCH_REQUIRE(rank->CancelOpen().ok());
      }
      CATCH_CHECK(gpu.shmem_acquires == 4);
      CATCH_CHECK(gpu.shmem_releases == 4);
      CATCH_CHECK(gpu.shmem_poisoned == 0);
      CATCH_CHECK(gpu.frees.load() == 0);
    }

    gpu.fail_shmem_acquire = true;
    config.device = 0;
    config.rank = 0;
    config.symmetric_window = {.buffer = buffers[0].data(), .signals = signals[0].data()};
    auto rejected = Loader::Create(config);
    CATCH_REQUIRE_FALSE(rejected.ok());
    CATCH_CHECK(rejected.status().code() == StatusCode::kFailedPrecondition);
    CATCH_CHECK(gpu.shmem_acquires == 4);
    CATCH_CHECK(gpu.shmem_releases == 4);
    CATCH_CHECK(gpu.shmem_poisoned == 0);
    CATCH_CHECK(gpu.frees.load() == 0);
  }

  CATCH_SECTION("a failed transfer poisons ACLSHMEM and retains the symmetric buffers") {
    FakeGpu gpu{3};
    gpu.fail_second_put = true;
    LoaderConfig config = Config(files);
    config.runtime = cuda::Runtime::kAscend;
    config.world_size = 3;
    config.entries.front().target_ranks = {0, 1, 2};
    gpu.shmem_buffer_size = config.device_buffer_size;
    std::array<std::vector<char>, 3> buffers{std::vector<char>(config.device_buffer_size),
                                             std::vector<char>(config.device_buffer_size),
                                             std::vector<char>(config.device_buffer_size)};
    std::array<std::array<std::int32_t, 3>, 3> signals{};

    DistributedLoad load{gpu};
    for (int i = 0; i < 3; ++i) {
      config.device = i;
      config.rank = i;
      config.symmetric_window = {.buffer = buffers[i].data(), .signals = signals[i].data()};
      auto opened = Loader::Create(config);
      CATCH_REQUIRE(opened.ok());
      load.ranks[i] = *std::move(opened);
    }
    start_ascend(load);
    CATCH_REQUIRE(gpu.forwarding.WaitForNotificationWithTimeout(absl::Seconds(5)));
    const auto [reader, relay] = gpu.puts.at(0);
    const int last = gpu.puts.at(1).second;
    CheckData(*load.ranks[reader]);
    CheckData(*load.ranks[relay]);
    gpu.Resume();
    CATCH_CHECK(Next(*load.ranks[last]).status().code() == StatusCode::kUnavailable);
    for (int i = 0; i < 3; ++i) {
      const Status closed = load.ranks[i]->Close();
      CATCH_CHECK(closed.code() == StatusCode::kUnavailable);
      if (i == relay) {
        CATCH_CHECK(closed.message().contains("aclshmemx_putmem_on_stream"));
      }
    }
    CATCH_CHECK(load.aborts == std::vector{1, 1, 1});
    CATCH_CHECK(gpu.shmem_acquires == 3);
    CATCH_CHECK(gpu.shmem_releases == 3);
    CATCH_CHECK(gpu.shmem_poisoned == 3);
    CATCH_CHECK(gpu.deregistrations == 0);
    CATCH_CHECK(gpu.frees.load() == 0);
  }

  CATCH_CHECK(ReleaseProcessResources().ok());
}

}  // namespace
}  // namespace futuretensor::test
