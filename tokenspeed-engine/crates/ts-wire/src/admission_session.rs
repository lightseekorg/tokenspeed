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

//! Positive native evidence for a closed admission session that never acquired resources.

use crate::RetirementResources;

wire_struct! {
    /// Identity shared by retries of one frontend attempt; its execution deadline never changes.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct RequestAdmissionSession: array("RequestAdmissionSession") {
        /// The frontend request identity.
        pub rid: String,
        /// The original Ready request generation.
        pub request_generation: u64,
        /// The exact role-bound resource-observation nonce.
        pub retirement_nonce: String,
        /// Original execution deadline; sealing does not renew it.
        pub deadline_unix_ms: u64,
    }
}

wire_struct! {
    /// Every native replica member closed this session without installing an admission.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct RequestNotSubmitted: array("RequestNotSubmitted") {
        /// Exact session that can no longer acquire bootstrap or import resources.
        pub session: RequestAdmissionSession,
        /// Issuing native replica incarnation.
        pub observer_id: String,
        /// Engine route stamped by the actual frontend transport.
        pub producer_engine_index: u16,
        /// Complete sorted physical-rank roster of the native agreement.
        pub replica_ranks: Vec<u32>,
        /// Native publication time; the FE still measures its own monotonic budget.
        pub closed_at_unix_ms: u64,
        /// No resource class may remain owned by this session.
        pub remaining: RetirementResources,
    }
}

wire_struct! {
    /// Close admission after all previously sent attempts on this native route.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct AdmissionSealRequest: array("AdmissionSealRequest") {
        /// Independent control exchange identity, including after caller cancellation.
        pub seal_id: String,
        /// Session to close permanently through its original lifetime.
        pub session: RequestAdmissionSession,
    }
}

wire_struct! {
    /// A sealed empty session, an actual admission, or an explicit error; never interchangeable.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct AdmissionSealReply: array("AdmissionSealReply") {
        /// Unchanged control exchange identity.
        pub seal_id: String,
        /// Unchanged original session.
        pub session: RequestAdmissionSession,
        /// Producing input route, verified against the selected engine by the client.
        pub producer_engine_index: u16,
        /// Present only after the complete native replica certified no submission.
        pub not_submitted: Option<RequestNotSubmitted>,
        /// One actual admission history witness; ordinary RequestRetired remains required for every owner.
        pub native_admission_id: Option<u64>,
        /// Explicit failure; neither timeout nor error certifies absence.
        pub error: Option<String>,
    }
}

impl RequestAdmissionSession {
    /// Validate identity before retaining session metadata or accepting a proof.
    pub fn is_valid(&self) -> bool {
        !self.rid.is_empty()
            && self.request_generation != 0
            && !self.retirement_nonce.is_empty()
            && self.retirement_nonce.len() <= 128
            && self.deadline_unix_ms != 0
    }
}

impl RequestNotSubmitted {
    /// Check the immutable identity, full canonical rank roster, and all five resource classes.
    pub fn is_valid(&self) -> bool {
        self.session.is_valid()
            && !self.observer_id.is_empty()
            && !self.replica_ranks.is_empty()
            && self
                .replica_ranks
                .windows(2)
                .all(|ranks| ranks[0] < ranks[1])
            && self.closed_at_unix_ms != 0
            && self.remaining.is_zero()
    }
}

impl AdmissionSealReply {
    /// Accept exactly one result and bind its proof to this exchange's session and engine.
    pub fn is_valid(&self) -> bool {
        if self.seal_id.is_empty() || self.seal_id.len() > 128 || !self.session.is_valid() {
            return false;
        }
        match (&self.not_submitted, self.native_admission_id, &self.error) {
            (Some(proof), None, None) => {
                proof.is_valid()
                    && proof.session == self.session
                    && proof.producer_engine_index == self.producer_engine_index
            }
            (None, Some(admission), None) => admission != 0,
            (None, None, Some(error)) => !error.is_empty(),
            _ => false,
        }
    }
}
