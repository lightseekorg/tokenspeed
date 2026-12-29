// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <optional>
#include <utility>

namespace futuretensor {

// Single producer and consumer. The queue is unbounded so a stalled consumer cannot block releases
// or close requests. Both sides must stop before destruction.
template <typename T>
class Channel {
 public:
  Channel() = default;
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;

  ~Channel() {
    while (read_block_ != nullptr) {
      delete std::exchange(read_block_, read_block_->next.load(std::memory_order_relaxed));
    }
  }

  void Push(T value) {
    if (write_slot_ == kBlockSlots) {
      Block* block = new Block;
      write_block_->next.store(block, std::memory_order_release);
      write_block_ = block;
      write_slot_ = 0;
    }
    write_block_->slots[write_slot_].emplace(std::move(value));
    write_block_->filled.store(++write_slot_, std::memory_order_release);
  }

  std::optional<T> TryPop() {
    if (read_slot_ == kBlockSlots) {
      // The producer links a block only after it has finished with the previous one.
      Block* next = read_block_->next.load(std::memory_order_acquire);
      if (next == nullptr) {
        return std::nullopt;
      }
      delete std::exchange(read_block_, next);
      read_slot_ = 0;
    }
    if (read_slot_ == read_block_->filled.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    std::optional<T>& slot = read_block_->slots[read_slot_++];
    // Construct in place to avoid a spurious GCC uninitialized warning.
    std::optional<T> value{std::in_place, *std::move(slot)};
    slot.reset();
    return value;
  }

 private:
  static constexpr std::size_t kBlockSlots = 32;

  struct Block {
    std::atomic<std::size_t> filled{0};
    std::atomic<Block*> next{nullptr};
    std::array<std::optional<T>, kBlockSlots> slots{};
  };

  // Keep each side's cursor on its own cache line.
  alignas(64) Block* read_block_{new Block};
  std::size_t read_slot_{0};
  alignas(64) Block* write_block_{read_block_};
  std::size_t write_slot_{0};
};

}  // namespace futuretensor
