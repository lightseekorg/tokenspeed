// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace futuretensor::uring {

// Mirror the kernel ABI to build without liburing or recent Linux headers.

struct Sqe {
  std::uint8_t opcode;
  std::uint8_t flags;
  std::uint16_t ioprio;
  std::int32_t fd;
  std::uint64_t off;
  std::uint64_t addr;
  std::uint32_t len;
  std::uint32_t rw_flags;
  std::uint64_t user_data;
  std::uint16_t buf_index;
  std::uint16_t personality;
  std::int32_t splice_fd_in;
  std::uint64_t pad[2];
};
static_assert(sizeof(Sqe) == 64);

struct Cqe {
  std::uint64_t user_data;
  std::int32_t res;
  std::uint32_t flags;
};
static_assert(sizeof(Cqe) == 16);

inline constexpr std::uint8_t kOpRead = 22;
inline constexpr std::uint8_t kSqeFixedFile = 1U << 0U;

class Ring {
 public:
  Ring() = default;
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  ~Ring() { Close(); }

  // System call failures return -errno.
  int Init(unsigned entries);
  void Close();

  int RegisterFiles(std::span<const int> fds);

  // Null when the ring is full.
  Sqe* GetSqe();
  int Submit();
  unsigned PeekCqes(std::span<Cqe> cqes) const;
  void AdvanceCq(unsigned count);
  int WaitCqe();

 private:
  struct Mapping {
    void* base{nullptr};
    std::size_t size{0};
  };

  int ring_fd_{-1};
  Mapping sq_mapping_;
  Mapping sqe_mapping_;

  std::atomic<unsigned>* sq_head_{nullptr};
  std::atomic<unsigned>* sq_tail_{nullptr};
  unsigned sq_mask_{0};
  unsigned sq_entries_{0};
  Sqe* sqes_{nullptr};
  unsigned sqe_tail_{0};

  std::atomic<unsigned>* cq_head_{nullptr};
  std::atomic<unsigned>* cq_tail_{nullptr};
  unsigned cq_mask_{0};
  Cqe* cqes_{nullptr};
};

static_assert(sizeof(std::atomic<unsigned>) == sizeof(unsigned) && std::atomic<unsigned>::is_always_lock_free);

}  // namespace futuretensor::uring
