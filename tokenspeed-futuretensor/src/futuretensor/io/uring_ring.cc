// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/uring_ring.h"

#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <numeric>

namespace futuretensor::uring {

namespace {

// Linux io_uring syscall numbers, flags and mmap offsets for builds with older kernel headers.
constexpr int kSysSetup = 425;
constexpr int kSysEnter = 426;
constexpr int kSysRegister = 427;

constexpr unsigned kEnterGetEvents = 1U << 0U;
// This feature arrived alongside IORING_OP_READ in Linux 5.6, after shared ring mappings in 5.4.
constexpr unsigned kFeatRwCurPos = 1U << 3U;

constexpr unsigned kRegisterFiles = 2;

constexpr off_t kOffSqRing = 0;
constexpr off_t kOffSqes = 0x10000000;

struct SqOffsets {
  std::uint32_t head;
  std::uint32_t tail;
  std::uint32_t ring_mask;
  std::uint32_t ring_entries;
  std::uint32_t flags;
  std::uint32_t dropped;
  std::uint32_t array;
  std::uint32_t resv1;
  std::uint64_t user_addr;
};

struct CqOffsets {
  std::uint32_t head;
  std::uint32_t tail;
  std::uint32_t ring_mask;
  std::uint32_t ring_entries;
  std::uint32_t overflow;
  std::uint32_t cqes;
  std::uint32_t flags;
  std::uint32_t resv1;
  std::uint64_t user_addr;
};

struct Params {
  std::uint32_t sq_entries;
  std::uint32_t cq_entries;
  std::uint32_t flags;
  std::uint32_t sq_thread_cpu;
  std::uint32_t sq_thread_idle;
  std::uint32_t features;
  std::uint32_t wq_fd;
  std::uint32_t resv[3];
  SqOffsets sq_off;
  CqOffsets cq_off;
};
static_assert(sizeof(Params) == 120);

template <typename T>
T* At(void* base, std::uint32_t offset) {
  return reinterpret_cast<T*>(static_cast<char*>(base) + offset);
}

void* MapRing(int ring_fd, std::size_t size, off_t offset) {
  return ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, offset);
}

}  // namespace

int Ring::Init(unsigned entries) {
  Params params{};
  const auto ring_fd = ::syscall(kSysSetup, entries, &params);
  if (ring_fd < 0) {
    return -errno;
  }
  ring_fd_ = static_cast<int>(ring_fd);

  if ((params.features & kFeatRwCurPos) == 0) {
    Close();
    return -ENOSYS;
  }
  sq_mapping_.size = std::max<std::size_t>(params.sq_off.array + params.sq_entries * sizeof(std::uint32_t),
                                           params.cq_off.cqes + params.cq_entries * sizeof(Cqe));
  sqe_mapping_.size = params.sq_entries * sizeof(Sqe);

  sq_mapping_.base = MapRing(ring_fd_, sq_mapping_.size, kOffSqRing);
  if (sq_mapping_.base != MAP_FAILED) {
    sqe_mapping_.base = MapRing(ring_fd_, sqe_mapping_.size, kOffSqes);
  }
  if (sq_mapping_.base == MAP_FAILED || sqe_mapping_.base == MAP_FAILED) {
    const int error = errno;
    Close();
    return -error;
  }

  void* rings = sq_mapping_.base;
  sq_head_ = At<std::atomic<unsigned>>(rings, params.sq_off.head);
  sq_tail_ = At<std::atomic<unsigned>>(rings, params.sq_off.tail);
  sq_mask_ = *At<unsigned>(rings, params.sq_off.ring_mask);
  sq_entries_ = *At<unsigned>(rings, params.sq_off.ring_entries);
  sqes_ = static_cast<Sqe*>(sqe_mapping_.base);
  sqe_tail_ = sq_tail_->load(std::memory_order_relaxed);
  unsigned* const sqe_index_by_ring_slot = At<unsigned>(rings, params.sq_off.array);
  std::iota(sqe_index_by_ring_slot, sqe_index_by_ring_slot + sq_entries_, 0U);

  cq_head_ = At<std::atomic<unsigned>>(rings, params.cq_off.head);
  cq_tail_ = At<std::atomic<unsigned>>(rings, params.cq_off.tail);
  cq_mask_ = *At<unsigned>(rings, params.cq_off.ring_mask);
  cqes_ = At<Cqe>(rings, params.cq_off.cqes);
  return 0;
}

void Ring::Close() {
  for (Mapping* mapping : {&sqe_mapping_, &sq_mapping_}) {
    if (mapping->base != nullptr && mapping->base != MAP_FAILED) {
      ::munmap(mapping->base, mapping->size);
    }
    *mapping = Mapping{};
  }
  if (ring_fd_ >= 0) {
    ::close(ring_fd_);
    ring_fd_ = -1;
  }
}

int Ring::RegisterFiles(std::span<const int> fds) {
  return ::syscall(kSysRegister, ring_fd_, kRegisterFiles, fds.data(), static_cast<unsigned>(fds.size())) < 0 ? -errno
                                                                                                              : 0;
}

Sqe* Ring::GetSqe() {
  const unsigned head = sq_head_->load(std::memory_order_acquire);
  if (sqe_tail_ - head >= sq_entries_) {
    return nullptr;
  }
  Sqe* sqe = &sqes_[sqe_tail_ & sq_mask_];
  ++sqe_tail_;
  std::memset(sqe, 0, sizeof(Sqe));
  return sqe;
}

int Ring::Submit() {
  sq_tail_->store(sqe_tail_, std::memory_order_release);
  const unsigned to_submit = sqe_tail_ - sq_head_->load(std::memory_order_acquire);
  if (to_submit == 0) {
    return 0;
  }
  const auto submitted = ::syscall(kSysEnter, ring_fd_, to_submit, 0U, 0U, nullptr, 0UL);
  return submitted < 0 ? -errno : static_cast<int>(submitted);
}

unsigned Ring::PeekCqes(std::span<Cqe> cqes) const {
  const unsigned head = cq_head_->load(std::memory_order_relaxed);
  const unsigned tail = cq_tail_->load(std::memory_order_acquire);
  const unsigned count = std::min(tail - head, static_cast<unsigned>(cqes.size()));
  for (unsigned index = 0; index < count; ++index) {
    cqes[index] = cqes_[(head + index) & cq_mask_];
  }
  return count;
}

void Ring::AdvanceCq(unsigned count) {
  cq_head_->store(cq_head_->load(std::memory_order_relaxed) + count, std::memory_order_release);
}

int Ring::WaitCqe() {
  if (cq_head_->load(std::memory_order_relaxed) != cq_tail_->load(std::memory_order_acquire)) {
    return 0;
  }
  return ::syscall(kSysEnter, ring_fd_, 0U, 1U, kEnterGetEvents, nullptr, 0UL) < 0 ? -errno : 0;
}

}  // namespace futuretensor::uring
