// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/base/result.h"
#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/loader/device_tensors.h"
#include "futuretensor/loader/offer_admissions.h"
#include "futuretensor/loader/room_queue.h"
#include "futuretensor/loader/transfer_ring.h"
#include "model/model_random.h"

namespace futuretensor::test {

namespace {

constexpr std::size_t kAlignment = 16;

struct RingEntry {
  std::size_t size;
  // Sorted and unique, like LoadEntry::target_ranks.
  std::vector<int> targets;
  // The target that reads the entry from storage.
  int origin_rank;
};

struct RingConfig {
  int rank_count;
  // Device buffer of every rank. The last `escape_size` bytes are the escape region.
  std::size_t capacity;
  std::size_t escape_size;
  std::vector<RingEntry> entries;
};

enum class Stage : std::uint8_t {
  kAbsent,
  // Waiting for device room: an offer from the previous target, or the reader's own copy.
  kOffered,
  kAllocated,
  kDelivered,
  kReclaimed,
};

// One entry at one rank. A delivered tensor is reclaimed once its user released it and it was forwarded, in
// either order.
struct Cell {
  Stage stage{Stage::kAbsent};
  bool user_released{false};
  bool forwarded{false};
  // The target that offered the entry, or -1 at its reader.
  int sender_rank{-1};
  int delivery_count{0};
  int reclaim_count{0};
};

enum class Action : std::uint8_t {
  // The reader finishes reading the entry and asks for device room.
  kStart,
  // The copy or put into an allocation completes: the user gets the tensor, the sender's forward ends, and the
  // next target is offered the entry.
  kDeliver,
  kReleaseByUser,
};

struct Transition {
  Action action;
  std::size_t entry_index;
  int rank;
};

std::string Describe(const std::vector<Transition>& path) {
  std::string text;
  for (const Transition& transition : path) {
    text += transition.action == Action::kStart     ? "start"
            : transition.action == Action::kDeliver ? "deliver"
                                                    : "release";
    text += " entry=" + std::to_string(transition.entry_index) + " rank=" + std::to_string(transition.rank) + "; ";
  }
  return text;
}

// The real DeviceTensors, OfferAdmissions and RoomQueue of every rank, wired like the device manager wires them,
// next to a model of what each transition must do. A broken expectation is recorded instead of asserted, so that
// replaying a path costs no assertions.
class RingWorld {
 public:
  explicit RingWorld(const RingConfig& config) : config_{config}, started_(config.entries.size(), false) {
    for (const RingEntry& entry : config.entries) {
      // The targets in ring order from the reader: upward first, then the ranks below it.
      std::vector<int> route;
      std::ranges::copy_if(entry.targets, std::back_inserter(route),
                           [&entry](int rank) { return rank >= entry.origin_rank; });
      std::ranges::copy_if(entry.targets, std::back_inserter(route),
                           [&entry](int rank) { return rank < entry.origin_rank; });
      routes_.push_back(std::move(route));
    }
    for (int rank = 0; rank < config.rank_count; ++rank) {
      ranks_.push_back(std::make_unique<Rank>(*this, rank));
    }
  }
  RingWorld(const RingWorld&) = delete;
  RingWorld& operator=(const RingWorld&) = delete;

  std::vector<Transition> Enabled() const {
    std::vector<Transition> enabled;
    for (std::size_t entry_index = 0; entry_index < config_.entries.size(); ++entry_index) {
      const RingEntry& entry = config_.entries[entry_index];
      if (!started_[entry_index]) {
        enabled.push_back(Transition{Action::kStart, entry_index, entry.origin_rank});
      }
      for (const int rank : entry.targets) {
        const Cell& cell = RankAt(rank).cells[entry_index];
        if (cell.stage == Stage::kAllocated) {
          enabled.push_back(Transition{Action::kDeliver, entry_index, rank});
        }
        if (cell.stage == Stage::kDelivered && !cell.user_released) {
          enabled.push_back(Transition{Action::kReleaseByUser, entry_index, rank});
        }
      }
    }
    return enabled;
  }

  void Apply(const Transition& transition) {
    switch (transition.action) {
      case Action::kStart:
        Start(transition.entry_index);
        break;
      case Action::kDeliver:
        Deliver(transition.entry_index, transition.rank);
        break;
      case Action::kReleaseByUser:
        ReleaseByUser(transition.entry_index, transition.rank);
        break;
    }
  }

  void Replay(const std::vector<Transition>& path) {
    for (const Transition& transition : path) {
      Apply(transition);
    }
  }

  // What holds between any two transitions.
  void CheckInvariants() {
    for (int rank = 0; rank < config_.rank_count; ++rank) {
      const Rank& state = RankAt(rank);
      std::vector<std::pair<std::size_t, std::size_t>> device_ranges;
      for (std::size_t entry_index = 0; entry_index < config_.entries.size(); ++entry_index) {
        const RingEntry& entry = config_.entries[entry_index];
        const Cell& cell = state.cells[entry_index];
        const DeviceTensors::Tensor* tensor = state.tensors.Find(entry_index);
        const bool holds_memory = cell.stage == Stage::kAllocated || cell.stage == Stage::kDelivered;
        Expect((tensor != nullptr) == holds_memory, "Device memory is not held exactly from allocation to reclaim");
        if (!std::ranges::binary_search(entry.targets, rank)) {
          Expect(cell.stage == Stage::kAbsent, "Entry reached a rank that is not its target");
        }
        if (cell.sender_rank >= 0) {
          Expect(RankAt(cell.sender_rank).cells[entry_index].delivery_count == 1,
                 "Entry was offered by a rank that had not received it");
        }
        if (tensor == nullptr) {
          continue;
        }
        // Ranks below the reader come after the single wrap.
        const int ring_phase = rank < entry.origin_rank ? 1 : 0;
        Expect(tensor->origin_rank == entry.origin_rank && tensor->ring_phase == ring_phase,
               "Device tensor has the wrong origin or ring phase");
        Expect(tensor->user_released == cell.user_released && tensor->forwarded == cell.forwarded,
               "Device tensor disagrees with the model on its user or its forward");
        const std::size_t end = tensor->device_offset + RoundUp(std::max<std::size_t>(entry.size, 1), kAlignment);
        const std::size_t limit = ring_phase == 0 ? config_.capacity - config_.escape_size : config_.capacity;
        Expect(end <= limit, "Device tensor leaves the region its ring phase may use");
        device_ranges.emplace_back(tensor->device_offset, end);
      }
      std::ranges::sort(device_ranges);
      for (std::size_t i = 1; i < device_ranges.size(); ++i) {
        Expect(device_ranges[i - 1].second <= device_ranges[i].first, "Two device tensors overlap");
      }
    }
  }

  // What holds once no transition is enabled: every target got each of its entries once and holds nothing.
  void CheckDrained() {
    for (int rank = 0; rank < config_.rank_count; ++rank) {
      const Rank& state = RankAt(rank);
      Expect(state.tensors.Empty(), "Device tensors remain although nothing can move");
      Expect(state.offer_waits.empty() && state.waiting_offers[0].empty() && state.waiting_offers[1].empty(),
             "Offers still wait for room although nothing can move");
      Expect(state.waiting_copy_entries.empty(), "Copies still wait for room although nothing can move");
      for (std::size_t entry_index = 0; entry_index < config_.entries.size(); ++entry_index) {
        const int expected = std::ranges::binary_search(config_.entries[entry_index].targets, rank) ? 1 : 0;
        Expect(state.cells[entry_index].delivery_count == expected, "Entry was not delivered once to each target");
        Expect(state.cells[entry_index].reclaim_count == expected, "Entry was not reclaimed once at each target");
      }
    }
  }

  // Everything that decides what the world does next, to recognize a state reached along another path.
  std::string Key() const {
    std::string key;
    for (const bool started : started_) {
      key.push_back(started ? '1' : '0');
    }
    for (const std::unique_ptr<Rank>& rank : ranks_) {
      for (std::size_t entry_index = 0; entry_index < config_.entries.size(); ++entry_index) {
        const Cell& cell = rank->cells[entry_index];
        const DeviceTensors::Tensor* tensor = rank->tensors.Find(entry_index);
        key.push_back(static_cast<char>('a' + static_cast<int>(cell.stage)));
        key.push_back(static_cast<char>('0' + (cell.user_released ? 1 : 0) + (cell.forwarded ? 2 : 0)));
        key.push_back(static_cast<char>('A' + (tensor != nullptr ? 1 + tensor->device_offset / kAlignment : 0)));
      }
      for (const std::vector<std::size_t>* waiting :
           {&rank->waiting_offers[0], &rank->waiting_offers[1], &rank->waiting_copy_entries}) {
        key.push_back('|');
        for (const std::size_t entry_index : *waiting) {
          key.push_back(static_cast<char>('0' + entry_index));
        }
      }
      key.push_back('/');
    }
    return key;
  }

  // Empty while every expectation held.
  std::string FirstFailure() const { return failures_.empty() ? std::string{} : failures_.front(); }

 private:
  struct Attempt {
    std::size_t entry_index;
    bool admitted;
  };

  struct Rank {
    Rank(RingWorld& world, int rank)
        : cells(world.config_.entries.size()),
          offers{abort},
          tensors{world.config_.capacity, world.config_.escape_size, kAlignment,
                  [&world, rank](std::size_t entry_index) { world.reclaims_.emplace_back(rank, entry_index); }} {}

    std::vector<Cell> cells;
    AbortSource abort;
    OfferAdmissions offers;
    // The reader's copies that found no room, like the device manager's waiting copies.
    RoomQueue<std::size_t> waiting_copies;
    DeviceTensors tensors;

    // The model's view of the queues above: entry indices in arrival order, offers by ring phase.
    std::array<std::vector<std::size_t>, 2> waiting_offers;
    std::vector<std::size_t> waiting_copy_entries;
    // The pending OfferAdmissions wait of each offered entry.
    std::map<std::size_t, Future<>> offer_waits;
  };

  Rank& RankAt(int rank) { return *ranks_[static_cast<std::size_t>(rank)]; }
  const Rank& RankAt(int rank) const { return *ranks_[static_cast<std::size_t>(rank)]; }

  bool Expect(bool holds, const char* failure) {
    if (!holds) {
      failures_.emplace_back(failure);
    }
    return holds;
  }

  void Start(std::size_t entry_index) {
    const RingEntry& entry = config_.entries[entry_index];
    started_[entry_index] = true;
    Rank& reader = RankAt(entry.origin_rank);
    Result<bool> allocated = reader.tensors.TryAllocate(entry_index, entry.size, 0, entry.origin_rank);
    if (!Expect(allocated.ok(), "Fail to allocate the reader's copy")) {
      return;
    }
    if (*allocated) {
      reader.cells[entry_index].stage = Stage::kAllocated;
      return;
    }
    reader.waiting_copies.Push(entry.size, entry_index);
    reader.waiting_copy_entries.push_back(entry_index);
    reader.cells[entry_index].stage = Stage::kOffered;
  }

  void Deliver(std::size_t entry_index, int rank) {
    const RingEntry& entry = config_.entries[entry_index];
    Rank& receiver = RankAt(rank);
    Cell& cell = receiver.cells[entry_index];
    cell.stage = Stage::kDelivered;
    ++cell.delivery_count;
    if (cell.sender_rank >= 0) {
      // The put that filled this allocation ends the sender's forward.
      FinishForwarding(entry_index, cell.sender_rank);
    }

    const DeviceTensors::Tensor& tensor = receiver.tensors.At(entry_index);
    const auto next = NextTransferHop(entry_index, entry.targets, tensor.origin_rank,
                                      {.rank = rank, .ring_phase = tensor.ring_phase});
    if (!Expect(next.ok(), "Fail to find the next hop")) {
      return;
    }
    const std::vector<int>& route = routes_[entry_index];
    const auto position = static_cast<std::size_t>(std::ranges::find(route, rank) - route.begin());
    if (position + 1 == route.size()) {
      if (Expect(!next->has_value(), "Entry was forwarded past its last target")) {
        // The last target has nothing to forward.
        FinishForwarding(entry_index, rank);
      }
      return;
    }
    if (!Expect(next->has_value(), "Entry stopped before its last target")) {
      return;
    }
    const TransferHop hop = **next;
    const int next_rank = route[position + 1];
    const int ring_phase = next_rank < entry.origin_rank ? 1 : 0;
    if (Expect(hop.rank == next_rank && hop.ring_phase == ring_phase, "Hop leaves the sorted ring of targets")) {
      Offer(entry_index, rank, hop);
    }
  }

  void Offer(std::size_t entry_index, int sender_rank, TransferHop hop) {
    const RingEntry& entry = config_.entries[entry_index];
    Rank& peer = RankAt(hop.rank);
    Cell& cell = peer.cells[entry_index];
    if (!Expect(cell.stage == Stage::kAbsent, "Entry was offered to a target twice")) {
      return;
    }
    cell.sender_rank = sender_rank;
    Result<bool> allocated = peer.tensors.TryAllocate(entry_index, entry.size, hop.ring_phase, entry.origin_rank);
    if (!Expect(allocated.ok(), "Fail to allocate an offered tensor")) {
      return;
    }
    if (*allocated) {
      cell.stage = Stage::kAllocated;
      return;
    }
    peer.offer_waits.emplace(entry_index, peer.offers.Wait(entry.size, entry_index, hop.ring_phase, entry.origin_rank));
    peer.waiting_offers[static_cast<std::size_t>(hop.ring_phase)].push_back(entry_index);
    cell.stage = Stage::kOffered;
  }

  void FinishForwarding(std::size_t entry_index, int rank) {
    Rank& holder = RankAt(rank);
    Expect(holder.tensors.FinishForwarding(entry_index).ok(), "Fail to finish forwarding");
    holder.cells[entry_index].forwarded = true;
    SettleReclaim(entry_index, rank);
  }

  void ReleaseByUser(std::size_t entry_index, int rank) {
    Rank& holder = RankAt(rank);
    Expect(holder.tensors.ReleaseByUser(entry_index).ok(), "Fail to release a tensor by its user");
    holder.cells[entry_index].user_released = true;
    SettleReclaim(entry_index, rank);
  }

  void SettleReclaim(std::size_t entry_index, int rank) {
    Cell& cell = RankAt(rank).cells[entry_index];
    std::vector<std::pair<int, std::size_t>> expected;
    if (cell.user_released && cell.forwarded) {
      expected.emplace_back(rank, entry_index);
    }
    Expect(reclaims_ == expected, "A tensor is not reclaimed exactly when its user and its forward are done");
    reclaims_.clear();
    if (expected.empty()) {
      return;
    }
    cell.stage = Stage::kReclaimed;
    ++cell.reclaim_count;
    ServeRoom(rank);
  }

  // Freed room goes to waiting peers first and then to the rank's own copies, like the device manager.
  void ServeRoom(int rank) {
    Rank& state = RankAt(rank);
    std::vector<Attempt> attempts;
    const auto try_allocate = [&](std::size_t entry_index, int ring_phase, int origin_rank) -> Result<bool> {
      Result<bool> allocated =
          state.tensors.TryAllocate(entry_index, config_.entries[entry_index].size, ring_phase, origin_rank);
      attempts.push_back(Attempt{entry_index, allocated.ok() && *allocated});
      return allocated;
    };

    Expect(state.offers.AdmitAvailable(try_allocate).ok(), "Fail to admit waiting offers");
    std::size_t next_attempt = 0;
    for (std::vector<std::size_t>& waiting : state.waiting_offers) {
      for (const std::size_t entry_index : NaiveScan(waiting, attempts, next_attempt)) {
        const auto wait = state.offer_waits.find(entry_index);
        if (Expect(wait != state.offer_waits.end() && wait->second.Available(), "An admitted offer was not resumed")) {
          Expect(std::move(wait->second).Get().ok(), "An admitted offer was resumed with a failure");
          state.offer_waits.erase(wait);
        }
        state.cells[entry_index].stage = Stage::kAllocated;
      }
    }
    Expect(next_attempt == attempts.size(), "The offer queues tried a request that a naive scan skips");
    for (const auto& [entry_index, wait] : state.offer_waits) {
      Expect(!wait.Available(), "An offer was resumed without an allocation");
    }

    attempts.clear();
    next_attempt = 0;
    std::vector<std::size_t> admitted_copies;
    const Status copies_admitted =
        state.waiting_copies.AdmitAvailable([&](std::size_t entry_index) { return try_allocate(entry_index, 0, rank); },
                                            [&](std::size_t entry_index) { admitted_copies.push_back(entry_index); });
    Expect(copies_admitted.ok(), "Fail to admit waiting copies");
    const std::vector<std::size_t> expected_copies = NaiveScan(state.waiting_copy_entries, attempts, next_attempt);
    Expect(admitted_copies == expected_copies, "RoomQueue admitted other copies than a naive scan");
    Expect(next_attempt == attempts.size(), "The copy queue tried a request that a naive scan skips");
    for (const std::size_t entry_index : expected_copies) {
      state.cells[entry_index].stage = Stage::kAllocated;
    }
  }

  // What RoomQueue promises for one pass: try each request in arrival order, skip any that is not smaller than
  // one already refused, and leave the others waiting in their order. `attempts` are the allocations the real
  // pass tried, so the scan needs no allocator of its own. Returns the admitted entries.
  std::vector<std::size_t> NaiveScan(std::vector<std::size_t>& waiting, const std::vector<Attempt>& attempts,
                                     std::size_t& next_attempt) {
    std::vector<std::size_t> admitted;
    std::vector<std::size_t> still_waiting;
    std::size_t smallest_refused = std::numeric_limits<std::size_t>::max();
    for (const std::size_t entry_index : waiting) {
      const std::size_t size = config_.entries[entry_index].size;
      bool admit = false;
      if (size < smallest_refused) {
        const bool tried = next_attempt < attempts.size() && attempts[next_attempt].entry_index == entry_index;
        if (Expect(tried, "RoomQueue did not try the request that a naive scan tries next")) {
          admit = attempts[next_attempt++].admitted;
        }
        if (!admit) {
          smallest_refused = size;
        }
      }
      (admit ? admitted : still_waiting).push_back(entry_index);
    }
    waiting = std::move(still_waiting);
    return admitted;
  }

  const RingConfig& config_;
  std::vector<bool> started_;
  // The ranks each entry visits, in order.
  std::vector<std::vector<int>> routes_;
  // Rank and entry of each reclaim callback since the last check.
  std::vector<std::pair<int, std::size_t>> reclaims_;
  std::vector<std::string> failures_;
  // A rank's callback refers to its world, and its waits to its queues, so ranks never move.
  std::vector<std::unique_ptr<Rank>> ranks_;
};

void RequireNoFailure(const RingWorld& world, const std::vector<Transition>& path) {
  if (!world.FirstFailure().empty()) {
    CATCH_INFO("After: " << Describe(path));
    CATCH_FAIL(world.FirstFailure());
  }
}

// Visit every state that some order of the enabled transitions reaches. The real objects cannot be copied, so
// each state is rebuilt by replaying the transitions that lead to it. Returns the number of final states.
std::size_t ExploreEveryInterleaving(const RingConfig& config) {
  struct Unexplored {
    std::vector<Transition> path;
    std::vector<Transition> enabled;
  };
  std::set<std::string> visited;
  std::vector<Unexplored> unexplored;
  unexplored.push_back(Unexplored{.path = {}, .enabled = RingWorld{config}.Enabled()});
  std::size_t final_state_count = 0;
  while (!unexplored.empty()) {
    const Unexplored state = std::move(unexplored.back());
    unexplored.pop_back();
    for (const Transition& transition : state.enabled) {
      std::vector<Transition> path = state.path;
      path.push_back(transition);
      RingWorld world{config};
      world.Replay(path);
      world.CheckInvariants();
      RequireNoFailure(world, path);
      if (!visited.insert(world.Key()).second) {
        continue;
      }
      std::vector<Transition> enabled = world.Enabled();
      if (enabled.empty()) {
        world.CheckDrained();
        RequireNoFailure(world, path);
        ++final_state_count;
      } else {
        unexplored.push_back(Unexplored{.path = std::move(path), .enabled = std::move(enabled)});
      }
    }
  }
  return final_state_count;
}

RingConfig MakeRandomRing(ModelRandom& random) {
  RingConfig config{
      .rank_count = 2 + static_cast<int>(random.Below(5)), .capacity = 0, .escape_size = 0, .entries = {}};
  const std::vector<std::size_t> size_classes{1, 16, 17, 40, 64};
  const std::vector<std::size_t> sizes{random.Pick(size_classes), random.Pick(size_classes), random.Pick(size_classes)};
  const std::size_t entry_count = 1 + random.Below(12);
  std::size_t largest = 0;
  for (std::size_t i = 0; i < entry_count; ++i) {
    std::vector<int> targets;
    for (int rank = 0; rank < config.rank_count; ++rank) {
      if (random.Chance(1, 2)) {
        targets.push_back(rank);
      }
    }
    if (targets.empty()) {
      targets.push_back(static_cast<int>(random.Below(static_cast<std::size_t>(config.rank_count))));
    }
    const int origin_rank = random.Pick(targets);
    const std::size_t size = random.Pick(sizes);
    largest = std::max(largest, RoundUp(size, kAlignment));
    config.entries.push_back(RingEntry{.size = size, .targets = std::move(targets), .origin_rank = origin_rank});
  }
  // Each region fits the largest tensor, sometimes with room to spare.
  config.escape_size = largest + kAlignment * random.Below(2);
  config.capacity = config.escape_size + largest + kAlignment * random.Below(3);
  return config;
}

}  // namespace

CATCH_TEST_CASE("TransferRingModelTest.EveryInterleavingOfATinyRingDrains") {
  constexpr std::size_t kSmall = 16;
  constexpr std::size_t kLarge = 32;
  // Three ranks whose buffers hold twice the largest tensor: one large tensor before the wrap and one after.
  const std::vector<RingConfig> configs{
      RingConfig{.rank_count = 3,
                 .capacity = 2 * kLarge,
                 .escape_size = kLarge,
                 .entries = {RingEntry{.size = kLarge, .targets = {0, 1, 2}, .origin_rank = 0},
                             RingEntry{.size = kLarge, .targets = {0, 1, 2}, .origin_rank = 2},
                             RingEntry{.size = kSmall, .targets = {1, 2}, .origin_rank = 1}}},
      RingConfig{.rank_count = 3,
                 .capacity = 2 * kLarge,
                 .escape_size = kLarge,
                 .entries = {RingEntry{.size = kLarge, .targets = {0, 1}, .origin_rank = 0},
                             RingEntry{.size = kSmall, .targets = {1, 2}, .origin_rank = 2},
                             RingEntry{.size = kLarge, .targets = {0, 2}, .origin_rank = 2},
                             RingEntry{.size = kSmall, .targets = {0, 1}, .origin_rank = 1}}},
  };
  for (std::size_t config_index = 0; config_index < configs.size(); ++config_index) {
    CATCH_CAPTURE(config_index);
    // Every order ends in the one state where each target received its entries and holds nothing.
    CATCH_CHECK(ExploreEveryInterleaving(configs[config_index]) == 1);
  }
}

CATCH_TEST_CASE("TransferRingModelTest.RandomWalksDeliverEveryEntryToEachTargetOnce") {
  for (const std::uint64_t seed : ModelTestSeeds(100)) {
    ModelRandom random{seed};
    const RingConfig config = MakeRandomRing(random);
    RingWorld world{config};
    std::size_t step = 0;
    for (;; ++step) {
      CATCH_CAPTURE(seed, step);
      const std::vector<Transition> enabled = world.Enabled();
      if (enabled.empty()) {
        break;
      }
      world.Apply(random.Pick(enabled));
      world.CheckInvariants();
      CATCH_REQUIRE(world.FirstFailure() == "");
    }
    CATCH_CAPTURE(seed, step);
    world.CheckDrained();
    CATCH_REQUIRE(world.FirstFailure() == "");
  }
}

}  // namespace futuretensor::test
