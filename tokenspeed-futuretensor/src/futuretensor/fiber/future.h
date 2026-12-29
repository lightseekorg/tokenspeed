// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>
#include <coroutine>
#include <exception>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

#include "futuretensor/base/result.h"
#include "futuretensor/base/status.h"

namespace futuretensor {

template <typename T = void>
class Future;
template <typename T = void>
class Promise;

namespace detail {

template <typename ContinuationResult>
struct FutureOfContinuation {
  using type = Future<ContinuationResult>;
};
template <>
struct FutureOfContinuation<Status> {
  using type = Future<void>;
};
template <typename U>
struct FutureOfContinuation<StatusOr<U>> {
  using type = Future<U>;
};

template <typename T>
struct FutureState {
  std::optional<Outcome<T>> outcome;
  std::move_only_function<void(Outcome<T>&&)> continuation;
  int references{1};
};

template <typename T>
class CoroutinePromise;
template <typename T>
struct FutureAwaiter;
template <typename T>
struct SettledAwaiter;

template <typename T>
struct SettledFuture {
  Future<T> future;
};

}  // namespace detail

// A future and its promise share one thread. Continuations run inline on attachment or resolution.
// Awaiting a failure ends the coroutine. Borrowed arguments and lambda closures must outlive it.
template <typename T>
class [[nodiscard]] Future {
 public:
  using ValueType = T;
  using OutcomeType = detail::Outcome<T>;
  using promise_type = detail::CoroutinePromise<T>;

  Future(Status status) : ready_outcome_{OutcomeType{std::move(status)}} {}  // NOLINT(google-explicit-constructor)

  template <typename U>
    requires std::same_as<U, T>
  Future(StatusOr<U> result) : ready_outcome_{std::move(result)} {}  // NOLINT(google-explicit-constructor)

  template <typename U>
    requires(!std::is_void_v<T>) && std::constructible_from<StatusOr<T>, U&&> &&
            (!std::same_as<std::remove_cvref_t<U>, Status>) && (!std::same_as<std::remove_cvref_t<U>, StatusOr<T>>) &&
            (!std::same_as<std::remove_cvref_t<U>, Future>)
  Future(U&& value) : ready_outcome_{OutcomeType{std::forward<U>(value)}} {}  // NOLINT(google-explicit-constructor)

  Future(Future&& other) noexcept
      : ready_outcome_{std::move(other.ready_outcome_)}, state_{std::exchange(other.state_, nullptr)} {
    other.ready_outcome_.reset();
  }
  Future& operator=(Future&& other) noexcept {
    if (this != &other) {
      Release();
      ready_outcome_ = std::move(other.ready_outcome_);
      other.ready_outcome_.reset();
      state_ = std::exchange(other.state_, nullptr);
    }
    return *this;
  }
  Future(const Future&) = delete;
  Future& operator=(const Future&) = delete;
  ~Future() { Release(); }

  bool Available() const { return ready_outcome_.has_value() || (state_ != nullptr && state_->outcome.has_value()); }

  OutcomeType Get() && { return Take(); }

  // Captured references must remain valid until the continuation runs.
  template <typename F>
  auto ThenWrapped(F&& next) && -> typename detail::FutureOfContinuation<std::invoke_result_t<F, OutcomeType&&>>::type {
    using Next = typename detail::FutureOfContinuation<std::invoke_result_t<F, OutcomeType&&>>::type;
    if (Available()) {
      return InvokeContinuation<Next>(next, Take());
    }
    Promise<typename Next::ValueType> promise;
    Next future = promise.GetFuture();
    Attach([promise = std::move(promise), next = std::forward<F>(next)](OutcomeType&& outcome) mutable {
      promise.SetOutcome(InvokeContinuation<Next>(next, std::move(outcome)).Take());
    });
    return future;
  }

  detail::SettledFuture<T> AsStatus() &&
    requires std::is_void_v<T>
  {  // NOLINT(whitespace/braces)
    return {std::move(*this)};
  }
  detail::SettledFuture<T> AsStatusOr() &&
    requires(!std::is_void_v<T>)
  {  // NOLINT(whitespace/braces)
    return {std::move(*this)};
  }

  void Ignore() && { Release(); }

 private:
  friend class Promise<T>;
  template <typename U>
  friend class Future;
  friend struct detail::FutureAwaiter<T>;
  friend struct detail::SettledAwaiter<T>;

  using State = detail::FutureState<T>;

  explicit Future(State* state) : state_{state} { ++state_->references; }

  const OutcomeType& Peek() const { return ready_outcome_ ? *ready_outcome_ : *state_->outcome; }

  OutcomeType Take() {
    if (ready_outcome_) {
      OutcomeType outcome = std::move(*ready_outcome_);
      ready_outcome_.reset();
      return outcome;
    }
    OutcomeType outcome = std::move(*state_->outcome);
    Release();
    return outcome;
  }

  template <typename C>
  void Attach(C&& continuation) {
    state_->continuation = std::forward<C>(continuation);
    Release();
  }

  void Release() {
    ready_outcome_.reset();
    if (state_ != nullptr && --state_->references == 0) {
      delete state_;
    }
    state_ = nullptr;
  }

  template <typename Next, typename F>
  static Next InvokeContinuation(F& function, OutcomeType&& outcome) {
    if constexpr (std::is_void_v<std::invoke_result_t<F&, OutcomeType&&>>) {
      std::invoke(function, std::move(outcome));
      return Next{OkStatus()};
    } else {
      return Next{std::invoke(function, std::move(outcome))};
    }
  }

  std::optional<OutcomeType> ready_outcome_;
  State* state_{nullptr};
};

// Destroying an unresolved promise cancels its future with kCancelled.
template <typename T>
class Promise {
 public:
  using OutcomeType = detail::Outcome<T>;

  Promise() : state_{new State} {}
  Promise(Promise&& other) noexcept : state_{std::exchange(other.state_, nullptr)} {}
  Promise& operator=(Promise&& other) noexcept {
    if (this != &other) {
      Abandon();
      state_ = std::exchange(other.state_, nullptr);
    }
    return *this;
  }
  Promise(const Promise&) = delete;
  Promise& operator=(const Promise&) = delete;
  ~Promise() { Abandon(); }

  Future<T> GetFuture() { return Future<T>{state_}; }

  void SetValue()
    requires std::is_void_v<T>
  {  // NOLINT(whitespace/braces)
    SetOutcome(OkStatus());
  }
  template <typename U = T>
    requires(!std::is_void_v<U>)
  void SetValue(U value) {
    SetOutcome(OutcomeType{std::move(value)});
  }
  void SetError(Status status) { SetOutcome(OutcomeType{std::move(status)}); }

  void SetOutcome(OutcomeType outcome) {
    State* state = std::exchange(state_, nullptr);
    if (state == nullptr) {
      return;
    }
    if (state->continuation) {
      auto continuation = std::move(state->continuation);
      DropReference(state);
      continuation(std::move(outcome));
      return;
    }
    state->outcome = std::move(outcome);
    DropReference(state);
  }

 private:
  using State = detail::FutureState<T>;

  static void DropReference(State* state) {
    if (--state->references == 0) {
      delete state;
    }
  }

  void Abandon() {
    if (state_ != nullptr) {
      SetOutcome(OutcomeType{Status{StatusCode::kCancelled, "Operation was abandoned"}});
    }
  }

  State* state_;
};

namespace detail {

template <typename T>
struct FutureAwaiter {
  Future<T> future;
  std::optional<Outcome<T>> arrived_outcome{};

  bool await_ready() const { return future.Available() && StatusOf(future.Peek()).ok(); }
  template <typename P>
  void await_suspend(std::coroutine_handle<P> coroutine) {
    // Fail() may destroy the coroutine, and this awaiter with it.
    if (future.Available()) {
      P::Fail(coroutine, TakeStatus(future.Take()));
      return;
    }
    future.Attach([this, coroutine](Outcome<T>&& outcome) {
      if (!StatusOf(outcome).ok()) {
        P::Fail(coroutine, TakeStatus(std::move(outcome)));
        return;
      }
      arrived_outcome = std::move(outcome);
      coroutine.resume();
    });
  }
  T await_resume() {
    Outcome<T> outcome = arrived_outcome ? std::move(*arrived_outcome) : future.Take();
    if constexpr (!std::is_void_v<T>) {
      return *std::move(outcome);
    }
  }
};

template <typename T>
struct SettledAwaiter {
  Future<T> future;
  std::optional<Outcome<T>> arrived_outcome{};

  bool await_ready() const { return future.Available(); }
  void await_suspend(std::coroutine_handle<> coroutine) {
    future.Attach([this, coroutine](Outcome<T>&& outcome) {
      arrived_outcome = std::move(outcome);
      coroutine.resume();
    });
  }
  Outcome<T> await_resume() { return arrived_outcome ? std::move(*arrived_outcome) : future.Take(); }
};

// Destroy the coroutine frame before resolving its future so continuations see cleanup complete.
template <typename T>
class CoroutinePromise : public AwaitsOutcomes {
 public:
  using CoroutineHandle = std::coroutine_handle<CoroutinePromise>;

  struct FinalAwaiter {
    bool await_ready() const noexcept { return false; }
    void await_suspend(CoroutineHandle coroutine) const noexcept {
      DestroyThenResolve(coroutine, std::move(coroutine.promise().outcome_));
    }
    void await_resume() const noexcept {}
  };

  Future<T> get_return_object() { return promise_.GetFuture(); }
  std::suspend_never initial_suspend() { return {}; }
  FinalAwaiter final_suspend() noexcept { return {}; }
  template <typename U>
    requires std::constructible_from<Outcome<T>, U&&>
  void return_value(U&& value) {
    outcome_ = Outcome<T>{std::forward<U>(value)};
  }
  void unhandled_exception() { std::terminate(); }

  using AwaitsOutcomes::await_transform;
  template <typename U>
  FutureAwaiter<U> await_transform(Future<U> future) {
    return {std::move(future)};
  }
  template <typename U>
  SettledAwaiter<U> await_transform(SettledFuture<U> settled) {
    return {std::move(settled.future)};
  }

  static void Fail(CoroutineHandle coroutine, Status failure) {
    DestroyThenResolve(coroutine, Outcome<T>{std::move(failure)});
  }

 private:
  static void DestroyThenResolve(CoroutineHandle coroutine, Outcome<T> outcome) {
    Promise<T> promise = std::move(coroutine.promise().promise_);
    coroutine.destroy();
    promise.SetOutcome(std::move(outcome));
  }

  Promise<T> promise_;
  Outcome<T> outcome_{};
};

}  // namespace detail

}  // namespace futuretensor
