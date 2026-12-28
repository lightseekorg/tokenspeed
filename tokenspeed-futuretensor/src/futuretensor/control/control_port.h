// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "futuretensor/base/assert.h"
#include "futuretensor/base/status.h"
#include "futuretensor/control/control_payload.h"
#include "futuretensor/control/control_protocol.h"
#include "futuretensor/fiber/abort_source.h"
#include "futuretensor/fiber/future.h"
#include "futuretensor/fiber/join.h"
#include "futuretensor/fiber/receiver.h"
#include "futuretensor/fiber/waiters.h"

namespace futuretensor {

// Handler failures request an abort on this thread.
class ControlPort {
 public:
  using FrameSender = std::move_only_function<Status(ControlFrame)>;

  // Replies use the upper 16 bits of the call ID to find this port. The low 48 bits count calls.
  ControlPort(int rank, int port_id, FrameSender send, AbortSource& abort)
      : rank_{rank}, port_id_{port_id}, send_{std::move(send)}, abort_{abort} {}
  ControlPort(const ControlPort&) = delete;
  ControlPort& operator=(const ControlPort&) = delete;

  static int CallerPortOf(const ControlFrame& reply) { return static_cast<int>(reply.call_id >> kPortIdShift); }

  template <typename Message>
    requires(!std::is_void_v<typename Message::Reply>)
  Future<typename Message::Reply> Call(int destination_rank, const Message& request) {
    if (abort_.Requested()) {
      return abort_.Reason();
    }
    const std::int64_t call_id = (std::int64_t{port_id_} << kPortIdShift) | ++call_count_;
    // Register first because the send may deliver its own reply inline.
    Future<ControlFrame> reply = replies_.Wait(call_id);
    if (Status sent = send_(MakeFrame(Message::kKind, false, call_id, destination_rank, request)); !sent.ok()) {
      replies_.Forget(call_id);
      return sent;
    }
    return std::move(reply).ThenWrapped([](StatusOr<ControlFrame>&& frame) -> StatusOr<typename Message::Reply> {
      if (!frame.ok()) {
        return frame.status();
      }
      return UnpackControlPayload<typename Message::Reply>(*frame);
    });
  }

  template <typename Message>
    requires std::is_void_v<typename Message::Reply>
  Status Notify(int destination_rank, const Message& message) {
    return send_(MakeFrame(Message::kKind, false, 0, destination_rank, message));
  }

  template <typename Message, typename Handler>
  void Handle(Handler handler) {
    auto answer_request = [this, handler = std::move(handler)](ControlFrame request) mutable {
      return Answer<Message>(handler, std::move(request));
    };
    const bool added = handlers_.try_emplace(Message::kKind, std::move(answer_request)).second;
    Assert(added, "Duplicate handler for this control kind");
  }

  // Replies resume callers inline. Request handlers may suspend before replying.
  Status Deliver(ControlFrame frame) {
    if (frame.is_reply) {
      const std::int64_t call_id = frame.call_id;
      return replies_.Resolve(call_id, std::move(frame)) ? OkStatus()
                                                         : Internal("Unknown call_id={} in control reply", call_id);
    }
    const auto handler = handlers_.find(frame.kind);
    if (handler == handlers_.end()) {
      return Internal("No handler for control kind={} from rank={}", std::to_underlying(frame.kind), frame.source_rank);
    }
    Detach(abort_, handler->second(std::move(frame)));
    return OkStatus();
  }

  Future<> Serve(Receiver<ControlFrame>& frames) {
    for (;;) {
      ControlFrame frame = co_await frames.Pop();
      co_await Deliver(std::move(frame));
    }
  }

 private:
  static constexpr int kPortIdShift = 48;

  template <typename Message, typename Handler>
  Future<> Answer(Handler& handler, ControlFrame request) {
    const int caller_rank = static_cast<int>(request.source_rank);
    if constexpr (std::is_void_v<typename Message::Reply>) {
      return handler(caller_rank, UnpackControlPayload<Message>(request));
    } else {
      const std::int64_t call_id = request.call_id;
      return handler(caller_rank, UnpackControlPayload<Message>(request))
          .ThenWrapped([this, caller_rank, call_id](StatusOr<typename Message::Reply>&& reply) -> Status {
            if (!reply.ok()) {
              return reply.status();
            }
            return send_(MakeFrame(Message::kKind, true, call_id, caller_rank, std::move(*reply)));
          });
    }
  }

  template <typename Payload>
  ControlFrame MakeFrame(ControlKind kind, bool is_reply, std::int64_t call_id, int destination_rank,
                         Payload payload) const {
    ControlFrame frame{.kind = kind,
                       .is_reply = is_reply,
                       .call_id = call_id,
                       .source_rank = rank_,
                       .destination_rank = destination_rank};
    PackControlPayload(std::move(payload), frame);
    return frame;
  }

  int rank_;
  int port_id_;
  FrameSender send_;
  AbortSource& abort_;
  std::int64_t call_count_{0};
  Waiters<std::int64_t, ControlFrame> replies_{abort_};
  std::unordered_map<ControlKind, std::move_only_function<Future<>(ControlFrame)>> handlers_;
};

}  // namespace futuretensor
