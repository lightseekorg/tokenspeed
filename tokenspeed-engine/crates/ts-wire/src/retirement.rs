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

//! Per-admission native retirement receipts on the ordinary engine output wire.

use crate::ReadyClaim;

wire_struct! {
    /// Resources still owned by this request admission, excluding shared cache entries.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct RetirementResources: array("RetirementResources") {
        /// Native request and request-owned cache-operation references.
        pub requests: u64,
        /// Request-pool and decode-slot owners.
        pub slots: u64,
        /// Unsubmitted physical reservations and grants.
        pub reservations: u64,
        /// Request-owned native writer jobs and permits.
        pub writes: u64,
        /// Transfers whose source or destination lifetime has not fenced.
        pub transfers: u64,
    }
}

impl RetirementResources {
    /// All request-owned references and operation leases have retired.
    pub fn is_zero(&self) -> bool {
        self.requests == 0
            && self.slots == 0
            && self.reservations == 0
            && self.writes == 0
            && self.transfers == 0
    }
}

wire_struct! {
    /// A native replica's certificate after every member crossed the actual release fences.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct RequestRetired: array("RequestRetired") {
        /// External request ID, bound to the native admission below.
        pub rid: String,
        /// The unchanged optional receipt identity supplied by the frontend.
        pub retirement_nonce: String,
        /// Exact positive native admission; RID reuse receives another value.
        pub admission_id: u64,
        /// Fresh incarnation of the native replica issuing this proof.
        pub observer_id: String,
        /// Output route stamped by the producing native frontend transport.
        pub producer_engine_index: u16,
        /// Complete sorted global-rank roster joined by the native proof.
        pub replica_ranks: Vec<u32>,
        /// Native stage completion: completed, cancelled or failed.
        pub outcome: String,
        /// Every request-owned resource class must be zero.
        pub remaining: RetirementResources,
        /// Full Ready source/executor identity when this admission participates in a claim.
        pub claim: Option<ReadyClaim>,
        /// Native publication time, for audit; caller deadlines use its own monotonic clock.
        pub observed_at_unix_ms: u64,
        /// Every potential target described by this source is positively closed.
        pub retired_preparations: Vec<PreparationRetiredProof>,
    }
}

impl RequestRetired {
    /// Check the identity and zero-resource contract before accepting a native certificate.
    pub fn is_valid(&self) -> bool {
        let proof = InternalResourceProof {
            rid: self.rid.clone(),
            admission_id: self.admission_id,
            observer_id: self.observer_id.clone(),
            replica_ranks: self.replica_ranks.clone(),
            outcome: self.outcome.clone(),
            remaining: self.remaining,
            claim: self.claim.clone(),
            observed_at_unix_ms: self.observed_at_unix_ms,
        };
        !self.retirement_nonce.is_empty()
            && self.retirement_nonce.len() <= 128
            && proof.is_valid()
            && self.retired_preparations.iter().all(|entry| {
                entry.is_valid()
                    && entry.lease.rid == self.rid
                    && entry.lease.landing_id == self.observer_id
                    && entry.lease.residency_id == self.admission_id
            })
            && self
                .retired_preparations
                .iter()
                .map(|entry| &entry.lease)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                == self.retired_preparations.len()
    }
}

wire_struct! {
    /// A source's potential preparation, registered before its Description is sent.
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
    pub struct PreparationLeaseId: array("PreparationLeaseId") {
        /// External request ID, bound to the native admission below.
        pub rid: String,
        /// Frontend attempt generation of the source request.
        pub request_generation: u64,
        /// Fresh source replica incarnation.
        pub landing_id: String,
        /// Exact native admission of the source residency.
        pub residency_id: u64,
        /// Native Ready generation advertised by the source.
        pub ready_generation: u64,
        /// Fresh potential target replica incarnation.
        pub target_id: String,
        /// Target query epoch binding this preparation.
        pub query_epoch: u64,
        /// The original source deadline; expiry never proves resource retirement.
        pub deadline_unix_ms: u64,
    }
}

wire_struct! {
    /// Actual replica resource proof, including preparations without a frontend nonce.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct InternalResourceProof: array("InternalResourceProof") {
        /// External request ID, bound to the native admission below.
        pub rid: String,
        /// Exact positive native admission; RID reuse receives another value.
        pub admission_id: u64,
        /// Fresh incarnation of the native replica issuing this proof.
        pub observer_id: String,
        /// Complete sorted global-rank roster joined by the native proof.
        pub replica_ranks: Vec<u32>,
        /// Native stage completion: completed, cancelled or failed.
        pub outcome: String,
        /// Every request-owned resource class must be zero.
        pub remaining: RetirementResources,
        /// Full Ready source/executor identity when this admission participates in a claim.
        pub claim: Option<ReadyClaim>,
        /// Wall clock of this replica's observation, in Unix milliseconds.
        pub observed_at_unix_ms: u64,
    }
}

wire_struct! {
    /// This target sealed a preparation without crossing the allocation boundary.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct PreparationNoAllocation: array("PreparationNoAllocation") {
        /// Fresh incarnation of the native replica issuing this proof.
        pub observer_id: String,
        /// Complete sorted global-rank roster joined by the native proof.
        pub replica_ranks: Vec<u32>,
        /// Wall clock of this replica's observation, in Unix milliseconds.
        pub observed_at_unix_ms: u64,
    }
}

wire_struct! {
    /// No owner exists and this sealed query epoch cannot install another one.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct PreparationQuiescent: array("PreparationQuiescent") {
        /// Fresh target replica incarnation sealing this epoch.
        pub observer_id: String,
        /// Complete sorted native rank roster joining the seal.
        pub replica_ranks: Vec<u32>,
        /// Every query at or below this watermark is sealed against allocation.
        pub closed_query_epoch: u64,
        /// Every request-owned resource class is zero at the seal.
        pub remaining: RetirementResources,
        /// Native audit time; caller SLOs use one local monotonic clock.
        pub observed_at_unix_ms: u64,
    }
}

/// No-allocation is distinct from a real allocation that later retired.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", content = "proof")]
pub enum PreparationDisposition {
    /// The target sealed the lease before any native allocation.
    NoAllocation(PreparationNoAllocation),
    /// Every actual owner of the target admission crossed its native fences.
    NativeRetired(InternalResourceProof),
    /// Current zero owners and a closed epoch, without claiming never allocated.
    Quiescent(PreparationQuiescent),
}

impl crate::Wire for PreparationDisposition {
    fn encode(&self, encoder: &mut crate::msgpack::Encoder) {
        match self {
            Self::NoAllocation(proof) => crate::Wire::encode(proof, encoder),
            Self::NativeRetired(proof) => crate::Wire::encode(proof, encoder),
            Self::Quiescent(proof) => crate::Wire::encode(proof, encoder),
        }
    }
    fn decode(decoder: &mut crate::msgpack::Decoder<'_>) -> crate::Result<Self> {
        match decoder.peek_tag()? {
            "PreparationNoAllocation" => Ok(Self::NoAllocation(crate::Wire::decode(decoder)?)),
            "InternalResourceProof" => Ok(Self::NativeRetired(crate::Wire::decode(decoder)?)),
            "PreparationQuiescent" => Ok(Self::Quiescent(crate::Wire::decode(decoder)?)),
            _ => Err(crate::Error::Invalid(
                "unknown preparation retirement proof".into(),
            )),
        }
    }
}

wire_struct! {
    /// A source's complete evidence for one Description it published.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub struct PreparationRetiredProof: array("PreparationRetiredProof") {
        /// Exact Description lease positively sealed by the target.
        pub lease: PreparationLeaseId,
        /// Separate no-allocation and actual native-release evidence.
        pub disposition: PreparationDisposition,
    }
}

fn valid_roster(ranks: &[u32]) -> bool {
    !ranks.is_empty() && ranks.windows(2).all(|pair| pair[0] < pair[1])
}

impl InternalResourceProof {
    /// The physical native identity and every resource fence must be explicit.
    pub fn is_valid(&self) -> bool {
        !self.rid.is_empty()
            && self.admission_id != 0
            && !self.observer_id.is_empty()
            && valid_roster(&self.replica_ranks)
            && self.observed_at_unix_ms != 0
            && matches!(self.outcome.as_str(), "completed" | "cancelled" | "failed")
            && self.remaining.is_zero()
            && self.claim.as_ref().is_none_or(|claim| {
                claim.rid == self.rid
                    && claim.request_generation != 0
                    && claim.residency_id != 0
                    && claim.ready_generation != 0
                    && claim.reservation_id != 0
                    && !claim.landing_id.is_empty()
                    && !claim.executor_id.is_empty()
                    && !claim.claim_id.is_empty()
                    && if self.observer_id == claim.landing_id {
                        self.admission_id == claim.residency_id
                            && (claim.landing_id != claim.executor_id
                                || self.admission_id == claim.reservation_id)
                    } else {
                        self.observer_id == claim.executor_id
                            && self.admission_id == claim.reservation_id
                    }
            })
    }
}

impl PreparationLeaseId {
    /// An incarnation, native admission and query epoch cannot be replaced by a RID alone.
    pub fn is_valid(&self) -> bool {
        !self.rid.is_empty()
            && self.request_generation != 0
            && self.residency_id != 0
            && self.ready_generation != 0
            && self.query_epoch != 0
            && self.deadline_unix_ms != 0
            && !self.landing_id.is_empty()
            && !self.target_id.is_empty()
            && self.landing_id != self.target_id
    }
}

impl PreparationRetiredProof {
    /// Match the sealed lease to this exact target's non-allocation or native retirement.
    pub fn is_valid(&self) -> bool {
        self.lease.is_valid()
            && match &self.disposition {
                PreparationDisposition::NoAllocation(proof) => {
                    proof.observer_id == self.lease.target_id
                        && valid_roster(&proof.replica_ranks)
                        && proof.observed_at_unix_ms != 0
                }
                PreparationDisposition::Quiescent(proof) => {
                    proof.observer_id == self.lease.target_id
                        && valid_roster(&proof.replica_ranks)
                        && proof.observed_at_unix_ms != 0
                        && proof.closed_query_epoch >= self.lease.query_epoch
                        && proof.remaining.is_zero()
                }
                PreparationDisposition::NativeRetired(proof) => {
                    proof.is_valid()
                        && proof.rid == self.lease.rid
                        && proof.observer_id == self.lease.target_id
                        && proof.claim.as_ref().is_none_or(|claim| {
                            claim.request_generation == self.lease.request_generation
                                && claim.landing_id == self.lease.landing_id
                                && claim.residency_id == self.lease.residency_id
                                && claim.ready_generation == self.lease.ready_generation
                                && claim.executor_id == self.lease.target_id
                        })
                }
            }
    }
}
