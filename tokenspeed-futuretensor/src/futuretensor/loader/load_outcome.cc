// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_outcome.h"

#include <memory>
#include <utility>

namespace futuretensor {

LoadOutcome::~LoadOutcome() { delete pipeline_error_.load(); }

void LoadOutcome::Fail(Status failure) {
  auto published = std::make_unique<const Status>(std::move(failure));
  const Status* first = nullptr;
  if (pipeline_error_.compare_exchange_strong(first, published.get())) {
    static_cast<void>(published.release());
  }
  pipeline_failed_ = true;
  CommitState open = CommitState::kOpen;
  commit_state_.compare_exchange_strong(open, CommitState::kFailed);
}

Status LoadOutcome::CheckError() const {
  if (!PipelineFailed()) {
    return OkStatus();
  }
  const Status& failure = *pipeline_error_.load();
  if (Committed()) {
    return Status{failure.code(),
                  fmt::format("Load committed, but this rank reported an error: {}", failure.message())};
  }
  return failure;
}

Status LoadOutcome::Vote() {
  if (PipelineFailed()) {
    return *pipeline_error_.load();
  }
  voted_ = true;
  return OkStatus();
}

bool LoadOutcome::Commit() {
  if (rank_ != kRootRank) {
    commit_state_ = CommitState::kCommitted;
    return true;
  }
  CommitState open = CommitState::kOpen;
  return commit_state_.compare_exchange_strong(open, CommitState::kCommitted);
}

bool LoadOutcome::PeerFailed(int peer, Status failure) {
  if (voted_ && rank_ != kRootRank && peer != kRootRank) {
    return false;
  }
  CommitState open = CommitState::kOpen;
  if (!commit_state_.compare_exchange_strong(open, CommitState::kFailed) && open == CommitState::kCommitted) {
    return false;
  }
  Fail(std::move(failure));
  return true;
}

}  // namespace futuretensor
