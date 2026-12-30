// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/fiber/pollable_fd.h"

#include <fmt/format.h>
#include <sys/uio.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <optional>
#include <string>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/fiber/epoll.h"
#include "futuretensor/fiber/reactor.h"

namespace futuretensor {

namespace {

// Only the spans and offset survive suspension.
struct WriteBuffers {
  std::span<const std::byte> first;
  std::span<const std::byte> second;
  std::size_t offset{0};

  bool HasRemaining() const { return offset < first.size() + second.size(); }

  std::array<iovec, 2> Remaining() const {
    const std::size_t sent_of_first = std::min(offset, first.size());
    const auto head = first.subspan(sent_of_first);
    const auto tail = second.subspan(offset - sent_of_first);
    return {
        iovec{const_cast<std::byte*>(head.data()), head.size()},
        iovec{const_cast<std::byte*>(tail.data()), tail.size()},
    };
  }
};

}  // namespace

struct PollableFd::State {
  ~State() { Close(); }

  Status SystemCallFailure(std::string_view call, int errno_value) const {
    return ErrnoStatus(fmt::format("Fail to {} {}", call, name), errno_value);
  }

  Future<> Wait(std::optional<Promise<>>& waiter) {
    if (!failure.ok()) {
      return failure;
    }
    Assert(!waiter.has_value(), "Another fiber is already waiting on this descriptor in the same direction");
    Future<> ready = waiter.emplace().GetFuture();
    epoll->MarkChanged(watch);
    return ready;
  }

  void Abort(Status reason) {
    if (failure.ok()) {
      failure = std::move(reason);
    }
    if (epoll != nullptr) {
      epoll->MarkChanged(watch);
    }
    FailWaiters();
  }

  void Close() {
    if (failure.ok()) {
      failure = Status{StatusCode::kCancelled, fmt::format("{} was closed", name)};
    }
    if (epoll != nullptr) {
      epoll->Remove(watch);
    }
    owned_descriptor.Reset();
    FailWaiters();
  }

  // Call last because a continuation may destroy the owner.
  void FailWaiters() { Epoll::FailWaiters(watch, failure); }

  Future<UniqueFd> Accept();
  Future<> Connect(const sockaddr* address, socklen_t length);
  enum class Attempt { kDone, kWouldBlock };
  Result<Attempt> TryRead(std::span<std::byte> bytes, std::size_t& offset);
  Result<Attempt> TryWrite(WriteBuffers& buffers);
  Future<std::size_t> ReadOnceReadable(std::span<std::byte> bytes, std::size_t offset);
  Future<> WriteOnceWritable(WriteBuffers buffers);

  Epoll::Watch watch;
  Epoll* epoll{nullptr};
  UniqueFd owned_descriptor;
  std::string name;
  Status failure;
  AbortSource::Subscription abort_subscription;
};

PollableFd::PollableFd() = default;
PollableFd::PollableFd(PollableFd&&) noexcept = default;
PollableFd& PollableFd::operator=(PollableFd&&) noexcept = default;
PollableFd::~PollableFd() = default;

PollableFd::PollableFd(UniqueFd descriptor, std::string name, AbortSource* abort)
    // NOLINTNEXTLINE(whitespace/indent_namespace)
    : PollableFd{descriptor.Get(), std::move(descriptor), std::move(name), abort} {}

PollableFd PollableFd::Borrow(int descriptor, std::string name, AbortSource* abort) {
  return PollableFd{descriptor, UniqueFd{}, std::move(name), abort};
}

PollableFd::PollableFd(int descriptor, UniqueFd owned_descriptor, std::string name, AbortSource* abort)
    : state_{std::make_unique<State>()} {
  State* const state = state_.get();
  state->watch.descriptor = descriptor;
  state->owned_descriptor = std::move(owned_descriptor);
  state->name = std::move(name);
  if (Result<Epoll*> epoll = Reactor::Local().EnsureEpoll(); epoll.ok()) {
    state->epoll = *epoll;
  } else {
    state->failure = epoll.status();
  }
  state->abort_subscription = AbortOnRequest(abort, state);
}

void PollableFd::SetName(std::string name) { state_->name = std::move(name); }

Future<> PollableFd::Readable() { return state_->Wait(state_->watch.readable_waiter); }

void PollableFd::Abort(Status reason) { state_->Abort(std::move(reason)); }

void PollableFd::Close() { state_->Close(); }

// Suspended operations can borrow State because its destructor fails their waits.

Future<UniqueFd> PollableFd::Accept() { return state_->Accept(); }

Future<UniqueFd> PollableFd::State::Accept() {
  for (;;) {
    if (!failure.ok()) {
      co_return failure;
    }
    UniqueFd accepted{::accept4(watch.descriptor, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)};
    if (accepted) {
      co_return accepted;
    }
    // Linux accept(2) recommends retrying pending network errors on the new connection.
    if (errno == EINTR || errno == ECONNABORTED || errno == ENETDOWN || errno == EPROTO || errno == ENOPROTOOPT ||
        errno == EHOSTDOWN || errno == ENONET || errno == EHOSTUNREACH || errno == EOPNOTSUPP || errno == ENETUNREACH) {
      continue;
    }
    if (errno != EAGAIN && errno != EWOULDBLOCK) {
      co_return SystemCallFailure("accept on", errno);
    }
    co_await Wait(watch.readable_waiter);
  }
}

Future<> PollableFd::Connect(const sockaddr* address, socklen_t length) { return state_->Connect(address, length); }

Future<> PollableFd::State::Connect(const sockaddr* address, socklen_t length) {
  if (!failure.ok()) {
    co_return failure;
  }
  if (::connect(watch.descriptor, address, length) == 0) {
    co_return OkStatus();
  }
  if (errno != EINPROGRESS && errno != EINTR) {
    co_return SystemCallFailure("connect to", errno);
  }
  co_await Wait(watch.writable_waiter);
  int error = 0;
  socklen_t size = sizeof(error);
  if (::getsockopt(watch.descriptor, SOL_SOCKET, SO_ERROR, &error, &size) < 0) {
    error = errno;
  }
  co_return error == 0 ? OkStatus() : SystemCallFailure("connect to", error);
}

Future<std::size_t> PollableFd::ReadExactly(std::span<std::byte> bytes) {
  std::size_t offset = 0;
  Result<State::Attempt> first_attempt = state_->TryRead(bytes, offset);
  if (!first_attempt.ok()) {
    return first_attempt.status();
  }
  return *first_attempt == State::Attempt::kDone ? Future<std::size_t>{offset}
                                                 : state_->ReadOnceReadable(bytes, offset);
}

Future<std::size_t> PollableFd::State::ReadOnceReadable(std::span<std::byte> bytes, std::size_t offset) {
  do {
    co_await Wait(watch.readable_waiter);
  } while (co_await TryRead(bytes, offset) == Attempt::kWouldBlock);
  co_return offset;
}

Result<PollableFd::State::Attempt> PollableFd::State::TryRead(std::span<std::byte> bytes, std::size_t& offset) {
  while (offset < bytes.size()) {
    if (!failure.ok()) {
      return failure;
    }
    const ssize_t count = ::recv(watch.descriptor, bytes.data() + offset, bytes.size() - offset, 0);
    if (count > 0) {
      offset += static_cast<std::size_t>(count);
    } else if (count == 0) {
      break;
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return Attempt::kWouldBlock;
    } else if (errno != EINTR) {
      return SystemCallFailure("receive from", errno);
    }
  }
  return Attempt::kDone;
}

Future<> PollableFd::WriteAll(std::span<const std::byte> first, std::span<const std::byte> second) {
  WriteBuffers buffers{first, second};
  Result<State::Attempt> first_attempt = state_->TryWrite(buffers);
  if (!first_attempt.ok()) {
    return first_attempt.status();
  }
  return *first_attempt == State::Attempt::kDone ? Future<>{OkStatus()} : state_->WriteOnceWritable(buffers);
}

Future<> PollableFd::State::WriteOnceWritable(WriteBuffers buffers) {
  do {
    co_await Wait(watch.writable_waiter);
  } while (co_await TryWrite(buffers) == Attempt::kWouldBlock);
  co_return OkStatus();
}

Result<PollableFd::State::Attempt> PollableFd::State::TryWrite(WriteBuffers& buffers) {
  while (buffers.HasRemaining()) {
    if (!failure.ok()) {
      return failure;
    }
    auto parts = buffers.Remaining();
    msghdr message{};
    message.msg_iov = parts.data();
    message.msg_iovlen = parts.size();
    const ssize_t count = ::sendmsg(watch.descriptor, &message, MSG_NOSIGNAL);
    if (count >= 0) {
      buffers.offset += static_cast<std::size_t>(count);
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return Attempt::kWouldBlock;
    } else if (errno != EINTR) {
      return SystemCallFailure("send to", errno);
    }
  }
  return Attempt::kDone;
}

}  // namespace futuretensor
