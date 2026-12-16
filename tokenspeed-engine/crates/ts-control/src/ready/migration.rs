// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Per-claim observations emitted by the replica that committed each transition.

use serde::{Deserialize, Serialize};
use ts_pd::ready::HandoffId;
use ts_wire::{ReadyMigration, ReadyMigrationStage, ReadyNotice};

use super::{notice, unix_ms};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Outcome {
    Failed,
    Cancelled,
    DeadlineExceeded,
}

impl Outcome {
    fn name(self) -> &'static str {
        match self {
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::DeadlineExceeded => "deadline_exceeded",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) enum Phase {
    Transfer,
    Import,
    Acceptance,
    Decode,
    Handoff,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Transfer => "Transfer",
            Self::Import => "Import",
            Self::Acceptance => "Acceptance",
            Self::Decode => "Decode",
            Self::Handoff => "Handoff",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct Failure {
    outcome: Outcome,
    phase: Phase,
}

impl Failure {
    pub(super) fn failed(phase: Phase) -> Self {
        Self {
            outcome: Outcome::Failed,
            phase,
        }
    }

    pub(super) fn cancelled(phase: Phase) -> Self {
        Self {
            outcome: Outcome::Cancelled,
            phase,
        }
    }

    pub(super) fn deadline(phase: Phase) -> Self {
        Self {
            outcome: Outcome::DeadlineExceeded,
            phase,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Milestone {
    ClaimConfirmed,
    Imported,
    Accepted,
    Released,
    HandoffFailed(Failure),
    Finished(Result<(), Failure>),
}

impl Milestone {
    pub(super) fn notice(
        self,
        id: &HandoffId,
        route: &str,
        kind: &str,
        observer: &str,
        retirement_nonce: Option<&str>,
    ) -> ReadyNotice {
        let (version, stage, outcome, failure_stage) = match self {
            Self::ClaimConfirmed => (1, "ClaimConfirmed", None, None),
            Self::Imported => (2, "Imported", None, None),
            Self::Accepted => (3, "ExecutorAccepted", None, None),
            Self::Released => (4, "LandingReleased", None, None),
            Self::HandoffFailed(f) => (
                5,
                "HandoffFailed",
                Some(f.outcome.name()),
                Some(f.phase.name()),
            ),
            Self::Finished(Ok(())) => (6, "Completed", Some("success"), None),
            Self::Finished(Err(f)) => (6, "Failed", Some(f.outcome.name()), Some(f.phase.name())),
        };
        let mut notice = notice(id, kind, route, retirement_nonce);
        let stage = ReadyMigrationStage {
            version,
            stage: stage.into(),
            observer_id: observer.into(),
            observed_at_unix_ms: unix_ms(),
            outcome: outcome.map(String::from),
            failure_stage: failure_stage.map(String::from),
        };
        debug_assert!(stage.is_valid_for(&notice.claim));
        notice.migration = Some(ReadyMigration {
            version: 1,
            stages: vec![stage],
        });
        notice
    }
}
