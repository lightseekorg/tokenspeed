// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>

#include "futuretensor/base/status.h"

namespace futuretensor {

inline constexpr int kRootRank = 0;

// After voting, non-root ranks ignore peer failures unless the root fails. A peer may already have the commit.
class LoadOutcome {
 public:
  explicit LoadOutcome(int rank) : rank_{rank} {}
  ~LoadOutcome();

  void Fail(Status failure);
  // Returns true if this rank must act on the peer's failure.
  bool PeerFailed(int peer, Status failure);
  Status Vote();
  bool Commit();

  // A local failure after commit must still let the root send its replies.
  bool PipelineFailed() const { return pipeline_failed_; }
  Status CheckError() const;
  bool ShouldAbort() const { return commit_state_ == CommitState::kFailed; }
  bool Committed() const { return commit_state_ == CommitState::kCommitted; }

 private:
  enum class CommitState { kOpen, kCommitted, kFailed };

  const int rank_;
  std::atomic<bool> pipeline_failed_{false};
  std::atomic<bool> voted_{false};
  // Only a commit received from the root can override kFailed.
  std::atomic<CommitState> commit_state_{CommitState::kOpen};
  // Owned by this outcome. The first failure is published before pipeline_failed_ becomes true.
  std::atomic<const Status*> pipeline_error_{nullptr};
};

}  // namespace futuretensor
