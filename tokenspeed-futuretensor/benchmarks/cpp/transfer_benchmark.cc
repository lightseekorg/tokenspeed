// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/control/control_port.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/control/control_routing.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/channel.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/loader/device_tensors.h"
#include "futuretensor/loader/loader.h"
#include "futuretensor/loader/put_sequences.h"
#include "futuretensor/loader/room_queue.h"
#include "futuretensor/loader/transfer_ring.h"

namespace futuretensor {
namespace {

void BM_RoomQueue(benchmark::State& state) {
  constexpr std::size_t kRequests = 64;
  for (auto _ : state) {
    RoomQueue<std::size_t> queue;
    for (std::size_t i = 0; i < kRequests; ++i) {
      queue.Push(i % 2 == 0 ? 2 : 1, i);
    }
    // Only the smaller requests fit on the first pass.
    std::size_t admitted = 0;
    const auto admit = [&](std::size_t index) {
      benchmark::DoNotOptimize(index);
      ++admitted;
    };
    const auto small = [](std::size_t i) { return i % 2 == 1; };
    const auto all = [](std::size_t) { return true; };
    if (!queue.AdmitAvailable(small, admit).ok() || admitted != kRequests / 2 ||
        !queue.AdmitAvailable(all, admit).ok() || admitted != kRequests) {
      state.SkipWithError("Unexpected admission count");
      return;
    }
  }
}
BENCHMARK(BM_RoomQueue);

void BM_DeviceTensors(benchmark::State& state) {
  constexpr std::size_t kInFlight = 16;
  constexpr std::size_t kTensorBytes = 1 << 20;
  std::size_t reclaimed = 0;
  DeviceTensors tensors{kInFlight * kTensorBytes, kTensorBytes, kTensorAlignment, [&](std::size_t) { ++reclaimed; }};
  for (auto _ : state) {
    reclaimed = 0;
    for (std::size_t i = 0; i < kInFlight; ++i) {
      const int phase = static_cast<int>(i % 2);
      auto allocated = tensors.TryAllocate(i, kTensorBytes, phase, phase);
      if (!allocated.ok() || !*allocated) {
        state.SkipWithError("Fail to allocate an in-flight tensor");
        return;
      }
    }
    for (std::size_t i = 0; i < kInFlight; ++i) {
      if (!tensors.ReleaseByUser(i).ok() || !tensors.FinishForwarding(i).ok()) {
        state.SkipWithError("Fail to release an in-flight tensor");
        return;
      }
    }
    benchmark::DoNotOptimize(reclaimed);
    if (reclaimed != kInFlight || !tensors.Empty()) {
      state.SkipWithError("Incomplete tensor reclamation");
      return;
    }
  }
  state.SetItemsProcessed(state.iterations() * kInFlight);
}
BENCHMARK(BM_DeviceTensors);

void BM_NextTransferHop(benchmark::State& state) {
  std::vector<int> targets(static_cast<std::size_t>(state.range(0)));
  std::iota(targets.begin(), targets.end(), 0);
  for (auto _ : state) {
    int origin = targets[targets.size() / 2];
    benchmark::DoNotOptimize(origin);
    TransferHop current{.rank = origin, .ring_phase = 0};
    for (std::size_t i = 1; i < targets.size(); ++i) {
      const auto next = NextTransferHop(0, targets, origin, current);
      if (!next.ok() || !*next) {
        state.SkipWithError("Transfer ring ended early");
        return;
      }
      current = **next;
    }
    const auto last = NextTransferHop(0, targets, origin, current);
    benchmark::DoNotOptimize(current);
    if (!last.ok() || *last || current.rank != origin - 1 || current.ring_phase != 1) {
      state.SkipWithError("Unexpected end of transfer ring");
      return;
    }
  }
  state.SetItemsProcessed(state.iterations() * state.range(0));
}
BENCHMARK(BM_NextTransferHop)->Arg(8)->Arg(64);

void BM_ControlFrameHeader(benchmark::State& state) {
  const auto words = static_cast<std::size_t>(state.range(0));
  ControlFrame frame{.kind = ControlKind::kPut, .call_id = 1};
  if (words == 0) {
    frame.body = {42, 1 << 20};
  } else {
    frame.kind = ControlKind::kClaim;
    frame.is_reply = true;
    frame.tail.resize(words);
    std::iota(frame.tail.begin(), frame.tail.end(), 0);
  }
  for (auto _ : state) {
    auto decoded = ControlFrame::FromHeader(frame.Header(), words, 0, 1);
    if (!decoded.ok() || (*decoded).kind != frame.kind || (*decoded).tail.size() != words) {
      state.SkipWithError("Invalid control frame header round trip");
      return;
    }
    benchmark::DoNotOptimize(*decoded);
  }
}
BENCHMARK(BM_ControlFrameHeader)->Arg(0)->Arg(64);

void BM_ControlPortPut(benchmark::State& state) {
  AbortSource abort;
  Channel<ControlFrame> requests;
  Channel<ControlFrame> replies;
  const auto enqueue = [](Channel<ControlFrame>& frames) {
    return [&frames](ControlFrame frame) {
      frames.Push(std::move(frame));
      return OkStatus();
    };
  };
  ControlPort caller{0, kDeviceManagerPort, enqueue(requests), abort};
  ControlPort peer{1, kDeviceManagerPort, enqueue(replies), abort};
  PutSequences sequences{2};
  std::optional<Promise<>> transferred;
  peer.Handle<PutRequest>([&](int rank, PutRequest request) -> Future<PutRequest::Reply> {
    const auto sequence = sequences.NextPut(rank);
    co_await transferred.emplace().GetFuture();
    co_return PutRequest::Reply{.entry_index = request.entry_index, .put_sequence = sequence};
  });

  std::int64_t entry = 0;
  for (auto _ : state) {
    auto result = caller.Call(1, PutRequest{.entry_index = entry, .destination_offset = 1 << 20});
    auto request = requests.TryPop();
    if (!request || !peer.Deliver(std::move(*request)).ok() || !transferred) {
      state.SkipWithError("Fail to dispatch put request");
      return;
    }
    transferred->SetValue();
    transferred.reset();
    auto response = replies.TryPop();
    if (!response || !caller.Deliver(std::move(*response)).ok() || !result.Available()) {
      state.SkipWithError("Fail to deliver put reply");
      return;
    }
    auto reply = std::move(result).Get();
    if (!reply.ok() || !sequences.CheckReply(1, entry, *reply).ok()) {
      state.SkipWithError("Unexpected put reply");
      return;
    }
    benchmark::DoNotOptimize(*reply);
    ++entry;
  }
}
BENCHMARK(BM_ControlPortPut);

}  // namespace
}  // namespace futuretensor
