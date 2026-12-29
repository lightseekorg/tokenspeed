// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <sys/socket.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string>

#include "futuretensor/base/status.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/io/io_types.h"

namespace futuretensor {

// The creating reactor must outlive the descriptor. Only one fiber may wait per direction.
// Buffers must outlive their operations. Closing or aborting fails current and future waits.
class PollableFd {
 public:
  PollableFd();
  explicit PollableFd(UniqueFd descriptor, std::string name, AbortSource* abort = nullptr);
  static PollableFd Borrow(int descriptor, std::string name, AbortSource* abort);
  PollableFd(PollableFd&&) noexcept;
  PollableFd& operator=(PollableFd&&) noexcept;
  ~PollableFd();

  void SetName(std::string name);

  // Readability includes errors and hang-ups.
  Future<> Readable();

  void Abort(Status reason);
  // Cancels waits with kCancelled and leaves borrowed descriptors open.
  void Close();

  Future<UniqueFd> Accept();
  Future<> Connect(const sockaddr* address, socklen_t length);
  // A short read means EOF.
  Future<std::size_t> ReadExactly(std::span<std::byte> bytes);
  Future<> WriteAll(std::span<const std::byte> first, std::span<const std::byte> second = {});

 private:
  struct State;

  PollableFd(int descriptor, UniqueFd owned_descriptor, std::string name, AbortSource* abort);

  std::unique_ptr<State> state_;
};

}  // namespace futuretensor
