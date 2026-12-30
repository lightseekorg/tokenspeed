// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <coroutine>
#include <exception>
#include <type_traits>
#include <utility>

#include "futuretensor/base/status.h"

namespace futuretensor {

template <typename T = void>
class Result;

namespace detail {

// `P::Fail` may destroy the coroutine, and this awaiter with it.
template <typename T>
struct OutcomeAwaiter {
  Outcome<T> outcome;

  bool await_ready() const { return outcome.ok(); }
  template <typename P>
  void await_suspend(std::coroutine_handle<P> coroutine) {
    P::Fail(coroutine, TakeStatus(std::move(outcome)));
  }
  T await_resume() {
    if constexpr (!std::is_void_v<T>) {
      return *std::move(outcome);
    }
  }
};

struct AwaitsOutcomes {
  OutcomeAwaiter<void> await_transform(Status status) { return {std::move(status)}; }
  template <typename U>
  OutcomeAwaiter<U> await_transform(StatusOr<U> result) {
    return {std::move(result)};
  }
  template <typename U>
  OutcomeAwaiter<U> await_transform(Result<U> result) {
    return {static_cast<Outcome<U>>(std::move(result))};
  }
};

}  // namespace detail

// A synchronous co_await returns the first failure to the caller.
template <typename T>
class [[nodiscard]] Result {
 public:
  using OutcomeType = detail::Outcome<T>;
  struct promise_type;

  Result(OutcomeType outcome) : outcome_{std::move(outcome)} {}  // NOLINT(google-explicit-constructor)

  template <typename U = T>
    requires(!std::is_void_v<U>)
  Result(Status failure) : outcome_{std::move(failure)} {}  // NOLINT(google-explicit-constructor)

  template <typename U>
    requires(!std::is_void_v<T>) && std::constructible_from<StatusOr<T>, U&&> &&
            (!std::same_as<std::remove_cvref_t<U>, Status>) && (!std::same_as<std::remove_cvref_t<U>, StatusOr<T>>) &&
            (!std::same_as<std::remove_cvref_t<U>, Result>)
  Result(U&& value) : outcome_{std::forward<U>(value)} {}  // NOLINT(google-explicit-constructor)

  Result(Result&& other) noexcept : outcome_{std::move(other.outcome_)}, frame_{std::exchange(other.frame_, nullptr)} {}
  Result(const Result&) = delete;
  Result& operator=(const Result&) = delete;
  ~Result() { DestroyFrame(); }

  bool ok() const { return SettledOutcome().ok(); }
  const Status& status() const { return detail::StatusOf(SettledOutcome()); }

  template <typename U = T>
    requires(!std::is_void_v<U>)
  U& operator*() & {
    return *SettledOutcome();
  }
  template <typename U = T>
    requires(!std::is_void_v<U>)
  U&& operator*() && {
    return *std::move(SettledOutcome());
  }

  operator OutcomeType() && { return std::move(SettledOutcome()); }  // NOLINT(google-explicit-constructor)

 private:
  using CoroutineHandle = std::coroutine_handle<promise_type>;

  explicit Result(CoroutineHandle frame) : frame_{frame} {}

  OutcomeType& SettledOutcome() const {
    if (frame_) {
      outcome_ = std::move(frame_.promise().outcome);
      frame_.destroy();
      frame_ = nullptr;
    }
    return outcome_;
  }

  void DestroyFrame() {
    if (frame_) {
      frame_.destroy();
      frame_ = nullptr;
    }
  }

  mutable OutcomeType outcome_{};
  mutable CoroutineHandle frame_{};
};

template <typename T>
struct Result<T>::promise_type : detail::AwaitsOutcomes {
  OutcomeType outcome{};

  Result get_return_object() { return Result{CoroutineHandle::from_promise(*this)}; }
  std::suspend_never initial_suspend() { return {}; }
  std::suspend_always final_suspend() noexcept { return {}; }
  template <typename U>
    requires std::constructible_from<OutcomeType, U&&>
  void return_value(U&& value) {
    outcome = OutcomeType{std::forward<U>(value)};
  }
  void unhandled_exception() { std::terminate(); }

  static void Fail(CoroutineHandle coroutine, Status failure) { coroutine.promise().outcome = std::move(failure); }
};

}  // namespace futuretensor
