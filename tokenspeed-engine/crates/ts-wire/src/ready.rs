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

//! Decode Ready control messages carried by the engine's frontend connection.

wire_struct! {
    /// The immutable source-to-destination binding confirmed by the landing engine.
    #[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
    pub struct ReadyClaim: array("ReadyClaim") {
        /// External request ID, bound to the frontend attempt below.
        pub rid: String,
        /// Immutable frontend attempt identity, including across request ID reuse.
        pub request_generation: u64,
        /// Incarnation of the replica holding the landed request.
        pub landing_id: String,
        /// Native admission of the request on the landing replica.
        pub residency_id: u64,
        /// Landing replica's Ready revision for this residency.
        pub ready_generation: u64,
        /// Unique token of the exclusive execution claim.
        pub claim_id: String,
        /// Incarnation of the replica selected to execute the request.
        pub executor_id: String,
        /// Native capacity reservation on the executor replica.
        pub reservation_id: u64,
    }
}

wire_struct! {
    /// Cancellation always names the frontend attempt. Once the client knows
    /// which claim owns it, the message also carries that exact binding.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ReadyCancel: array("ReadyCancel") {
        /// External request ID of the attempt being cancelled.
        pub rid: String,
        /// Exact frontend attempt; a reused request ID is a different attempt.
        pub request_generation: u64,
        /// Exact execution binding, when the frontend has accepted a claim.
        pub claim: Option<ReadyClaim> = None,
    }
}

wire_struct! {
    /// An output belongs to one frontend attempt. Before executor acceptance
    /// the landing may end that attempt without acquiring an executor.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ReadyOutputIdentity: array("ReadyOutputIdentity") {
        /// Exact frontend attempt receiving this output.
        pub request_generation: u64,
        /// Execution binding, absent before the landing accepts an executor.
        pub claim: Option<ReadyClaim> = None,
    }
}

wire_struct! {
    /// One immutable milestone of a remote claim, timed on its observing replica.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ReadyMigrationStage: array("ReadyMigrationStage") {
        /// Native transition observed by this replica.
        pub stage: String,
        /// Stable slot for this transition in the per-claim record.
        pub version: u64,
        /// Incarnation of the replica that committed the transition.
        pub observer_id: String,
        /// Wall clock of the observer at the transition, in milliseconds.
        pub observed_at_unix_ms: u64,
        /// Terminal outcome, when known.
        pub outcome: Option<String> = None,
        /// Operation in progress when the observer learned of the failure.
        pub failure_stage: Option<String> = None,
    }
}

wire_struct! {
    /// Versioned observations of the same claim. The frontend can merge disjoint
    /// milestones from the landing and executor in any arrival order.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ReadyMigration: array("ReadyMigration") {
        /// Migration observation schema version.
        pub version: u16,
        /// Immutable milestones, each identified by its stage version.
        pub stages: Vec<ReadyMigrationStage>,
    }
}

impl ReadyMigrationStage {
    /// Check the milestone's position, observing replica and outcome against its claim.
    pub fn is_valid_for(&self, claim: &ReadyClaim) -> bool {
        if self.observed_at_unix_ms == 0 || claim.landing_id == claim.executor_id {
            return false;
        }
        let (observer, terminal, success) = match (self.version, self.stage.as_str()) {
            (1, "ClaimConfirmed") | (4, "LandingReleased") => (&claim.landing_id, false, false),
            (2, "Imported") | (3, "ExecutorAccepted") => (&claim.executor_id, false, false),
            (5, "HandoffFailed") => (&claim.landing_id, true, false),
            (6, "Completed") => (&claim.executor_id, true, true),
            (6, "Failed") => (&claim.executor_id, true, false),
            _ => return false,
        };
        let outcome = self.outcome.as_deref();
        let failure = self.failure_stage.as_deref();
        self.observer_id == *observer
            && if !terminal {
                outcome.is_none() && failure.is_none()
            } else if success {
                outcome == Some("success") && failure.is_none()
            } else {
                matches!(outcome, Some("failed" | "cancelled" | "deadline_exceeded"))
                    && matches!(
                        failure,
                        Some("Transfer" | "Import" | "Acceptance" | "Decode" | "Handoff")
                    )
            }
    }
}

wire_struct! {
    /// A stage notification. Only an explicit ExecutorAccepted permits the first decode.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct ReadyNotice: array("ReadyNotice") {
        /// Native stage reported by this notification.
        pub kind: String,
        /// Immutable request, landing and executor binding for this stage.
        pub claim: ReadyClaim,
        /// Opaque, single-use route to the original frontend output stream.
        pub reply_route: String,
        /// Exclusive sequence bound of the prefix published before handoff.
        pub prefix_end_seq: u64,
        /// Per-claim observations, present for a remote handoff.
        pub migration: Option<ReadyMigration> = None,
        /// Output socket owner, stamped by the sending host transport.
        pub producer_engine_index: Option<u16> = None,
        /// A requested native retirement receipt follows this exact inherited attempt.
        pub retirement_nonce: Option<String> = None,
    }
}
