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

//! Positive retirement for every published Description.
//! Retry clocks are monotonic milliseconds; lease deadlines are diagnostic only.

use std::collections::BTreeMap;

use super::Node;
use crate::retirement::NativeRetirement;
use ts_wire::{
    PreparationDisposition, PreparationLeaseId, PreparationNoAllocation, PreparationQuiescent,
    PreparationRetiredProof,
};

const RETRY_MS: u64 = 250;
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Debug)]
pub(super) struct Action {
    pub(super) to: Node,
    pub(super) kind: ActionKind,
}

#[derive(Debug)]
pub(super) enum ActionKind {
    Revoke(PreparationLeaseId),
    Released(PreparationRetiredProof),
    Confirmed(PreparationLeaseId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CloseReason {
    Completed,
    Cancelled,
    Failed,
}

impl CloseReason {
    fn revokes_winner(self) -> bool {
        self != Self::Completed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DescriptionDecision {
    New,
    /// Resume the same operation; never reserve another admission.
    Existing {
        admission: Option<u64>,
        revoked: bool,
        released: bool,
    },
    /// No exact active binding exists. Caller must agree Quiescent on all ranks.
    ClosedNeedsQuiescent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Revocation {
    pub(super) admission: Option<u64>,
    pub(super) released: bool,
    /// The caller must agree no allocation on every rank before supplying proof.
    pub(super) needs_no_allocation: bool,
    pub(super) needs_quiescent: bool,
}

struct SourceLease {
    target: Node,
    target_ranks: Vec<u32>,
    winner_admission: Option<u64>,
    revoke: bool,
    proof: Option<PreparationRetiredProof>,
    retry_after_ms: u64,
}

struct TargetLease {
    source: Node,
    admission: Option<u64>,
    revoked: bool,
    proof: Option<PreparationRetiredProof>,
    retry_after_ms: u64,
}

// One bounded watermark per fixed peer incarnation and endpoint, never per RID.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct PeerKey {
    instance: String,
    address: (String, u16),
}

impl PeerKey {
    fn new(peer: &Node) -> Self {
        Self {
            instance: peer.instance.clone(),
            address: peer.address.clone(),
        }
    }
}

struct SourcePeer {
    ranks: Vec<u32>,
    // New registrations must increase. Exact active replay is checked first.
    admitted_through: u64,
    // Only GC of a fully proven source admission advances this watermark.
    // It is a duplicate-response gate, NEVER a completion test for active leases.
    receipt_through: u64,
}

/// Independent of local/import records: removing those cannot erase a lease.
pub(super) struct PreparationBook {
    local: Node,
    local_ranks: Vec<u32>,
    sources: BTreeMap<PreparationLeaseId, SourceLease>,
    source_closed: BTreeMap<(String, u64), CloseReason>,
    targets: BTreeMap<PreparationLeaseId, TargetLease>,
    assigned_admission_through: u64,
    source_peers: BTreeMap<PeerKey, SourcePeer>,
    closed: BTreeMap<PeerKey, u64>,
}

fn same_peer(left: &Node, right: &Node) -> bool {
    left.instance == right.instance
        && left.address == right.address
        && left.replica_ranks == right.replica_ranks
}

fn valid_ranks(ranks: &[u32]) -> bool {
    !ranks.is_empty() && ranks.windows(2).all(|pair| pair[0] < pair[1])
}

fn source_key(lease: &PreparationLeaseId) -> (String, u64) {
    (lease.rid.clone(), lease.residency_id)
}

impl PreparationBook {
    pub(super) fn new(local: Node, local_ranks: Vec<u32>) -> Result<Self> {
        if local.instance.is_empty()
            || !valid_ranks(&local_ranks)
            || local.replica_ranks != local_ranks
        {
            return Err("invalid preparation observer identity or rank roster");
        }
        Ok(Self {
            local,
            local_ranks,
            sources: BTreeMap::new(),
            source_closed: BTreeMap::new(),
            targets: BTreeMap::new(),
            assigned_admission_through: 0,
            source_peers: BTreeMap::new(),
            closed: BTreeMap::new(),
        })
    }

    /// Caller first checks that the exact local admission still exists and is
    /// eligible to offer. Register BEFORE Description, even if send later fails.
    /// False means this exact registration already exists; do not create a new lease.
    pub(super) fn register(
        &mut self,
        lease: PreparationLeaseId,
        target: Node,
        target_ranks: Vec<u32>,
    ) -> Result<bool> {
        if !lease.is_valid()
            || lease.landing_id != self.local.instance
            || lease.target_id != target.instance
            || !valid_ranks(&target_ranks)
            || target.replica_ranks != target_ranks
        {
            return Err("invalid source preparation registration");
        }
        if let Some(previous) = self.sources.get(&lease) {
            if !same_peer(&previous.target, &target) || previous.target_ranks != target_ranks {
                return Err("preparation registration changed its target");
            }
            return Ok(false);
        }
        if self.source_closed.contains_key(&source_key(&lease)) {
            return Err("cannot describe a closed source admission");
        }
        let peer = self
            .source_peers
            .entry(PeerKey::new(&target))
            .or_insert_with(|| SourcePeer {
                ranks: target_ranks.clone(),
                admitted_through: 0,
                receipt_through: 0,
            });
        if peer.ranks != target_ranks || lease.query_epoch <= peer.admitted_through {
            return Err("changed target roster or non-monotonic Description registration");
        }
        peer.admitted_through = lease.query_epoch;
        self.sources.insert(
            lease,
            SourceLease {
                target,
                target_ranks,
                winner_admission: None,
                revoke: false,
                proof: None,
                retry_after_ms: 0,
            },
        );
        Ok(true)
    }

    /// A grant never substitutes for retirement; the winner remains pending.
    pub(super) fn mark_winner(
        &mut self,
        lease: &PreparationLeaseId,
        target: &Node,
        target_admission: u64,
    ) -> Result<()> {
        if target_admission == 0 || self.source_closed.contains_key(&source_key(lease)) {
            return Err("cannot select a winner for a closed source");
        }
        if self.sources.iter().any(|(other, state)| {
            source_key(other) == source_key(lease)
                && other != lease
                && state.winner_admission.is_some()
        }) {
            return Err("source already has a different winner");
        }
        let state = self
            .sources
            .get_mut(lease)
            .ok_or("unregistered winning lease")?;
        if !same_peer(&state.target, target)
            || state.revoke
            || state.proof.is_some()
            || state
                .winner_admission
                .is_some_and(|id| id != target_admission)
        {
            return Err("winning lease identity or admission changed");
        }
        state.winner_admission = Some(target_admission);
        Ok(())
    }

    /// Normal local retirement revokes non-winners only. Cancellation/failure also
    /// revokes the winner; either path still waits for every positive proof.
    pub(super) fn close(
        &mut self,
        rid: &str,
        admission: u64,
        reason: CloseReason,
        now_ms: u64,
    ) -> Result<Vec<Action>> {
        if rid.is_empty() || admission == 0 {
            return Err("invalid source close identity");
        }
        let key = (rid.to_owned(), admission);
        let effective = self.source_closed.entry(key).or_insert(reason);
        if reason.revokes_winner() {
            *effective = reason;
        }
        let revoke_winner = effective.revokes_winner();
        let mut actions = Vec::new();
        for (lease, state) in &mut self.sources {
            if lease.rid == rid
                && lease.residency_id == admission
                && state.proof.is_none()
                && (state.winner_admission.is_none() || revoke_winner)
            {
                if state.revoke {
                    continue;
                }
                state.revoke = true;
                state.retry_after_ms = now_ms.saturating_add(RETRY_MS);
                actions.push(Action {
                    to: state.target.clone(),
                    kind: ActionKind::Revoke(lease.clone()),
                });
            }
        }
        Ok(actions)
    }

    pub(super) fn has_request_resources(&self, rid: &str) -> bool {
        self.sources
            .iter()
            .any(|(lease, state)| lease.rid == rid && state.proof.is_none())
            || self.targets.iter().any(|(lease, state)| {
                lease.rid == rid && state.admission.is_some() && state.proof.is_none()
            })
    }

    pub(super) fn pending(&self, rid: &str, admission: u64) -> bool {
        self.sources.iter().any(|(lease, state)| {
            lease.rid == rid && lease.residency_id == admission && state.proof.is_none()
        })
    }

    pub(super) fn receive_released(
        &mut self,
        target: &Node,
        proof: PreparationRetiredProof,
    ) -> Result<Action> {
        if !proof.is_valid()
            || proof.lease.landing_id != self.local.instance
            || proof.lease.target_id != target.instance
        {
            return Err("invalid preparation retirement proof");
        }
        let ranks = match &proof.disposition {
            PreparationDisposition::NoAllocation(value) => &value.replica_ranks,
            PreparationDisposition::NativeRetired(value) => &value.replica_ranks,
            PreparationDisposition::Quiescent(value) => &value.replica_ranks,
        };
        // Exact active state wins over the receipt watermark, including a lower
        // epoch still pending while a later unrelated source admission was GC'd.
        if let Some(state) = self.sources.get_mut(&proof.lease) {
            if !same_peer(&state.target, target) || ranks != &state.target_ranks {
                return Err("preparation proof peer or rank roster mismatch");
            }
            if let Some(previous) = &state.proof {
                // A late Quiescent can follow a GC'd NativeRetired on the target.
                // Confirm it without replacing the original certificate evidence.
                if previous != &proof
                    && !matches!(&proof.disposition, PreparationDisposition::Quiescent(_))
                {
                    return Err("preparation retirement proof changed");
                }
            } else {
                if let Some(admission) = state.winner_admission {
                    match &proof.disposition {
                        PreparationDisposition::NativeRetired(value)
                            if value.admission_id == admission => {}
                        _ => return Err("winner needs its actual native admission retirement"),
                    }
                }
                state.proof = Some(proof.clone());
            }
        } else {
            let peer = self
                .source_peers
                .get(&PeerKey::new(target))
                .ok_or("proof for an unknown target incarnation")?;
            if ranks != &peer.ranks
                || proof.lease.query_epoch > peer.receipt_through
                || proof.lease.query_epoch > peer.admitted_through
            {
                return Err("proof for an unregistered or not-yet-collected preparation");
            }
            // This is only an idempotent response. It cannot add evidence to a
            // new request certificate or resolve another active lower-epoch lease.
        }
        Ok(Action {
            to: target.clone(),
            kind: ActionKind::Confirmed(proof.lease),
        })
    }

    /// Atomic take: pending yields Err without removing anything. On success,
    /// move all proofs to the caller, drop source records and its close marker.
    /// Peer watermarks retain only bounded duplicate-response routing state.
    pub(super) fn take_source_proofs(
        &mut self,
        rid: &str,
        admission: u64,
    ) -> Result<Vec<PreparationRetiredProof>> {
        let key = (rid.to_owned(), admission);
        if !self.source_closed.contains_key(&key) {
            if self
                .sources
                .keys()
                .any(|lease| lease.rid == rid && lease.residency_id == admission)
            {
                return Err("source must close before collecting preparation proofs");
            }
            return Ok(Vec::new());
        }
        let leases: Vec<_> = self
            .sources
            .iter()
            .filter(|(lease, _)| lease.rid == rid && lease.residency_id == admission)
            .map(|(lease, _)| lease.clone())
            .collect();
        if leases.iter().any(|lease| {
            self.sources
                .get(lease)
                .is_none_or(|state| state.proof.is_none())
        }) {
            return Err("source preparations are still pending");
        }
        // All fallible validation precedes mutation; no partial take is returned.
        let mut proofs = Vec::with_capacity(leases.len());
        for lease in leases {
            let state = self
                .sources
                .remove(&lease)
                .expect("validated exact source lease");
            let proof = state.proof.expect("validated complete source proof");
            let peer = self
                .source_peers
                .get_mut(&PeerKey::new(&state.target))
                .expect("registered source peer");
            peer.receipt_through = peer.receipt_through.max(lease.query_epoch);
            proofs.push(proof);
        }
        self.source_closed.remove(&key);
        Ok(proofs)
    }

    fn validate_source(&self, source: &Node, lease: &PreparationLeaseId) -> Result<()> {
        if !lease.is_valid()
            || lease.landing_id != source.instance
            || lease.target_id != self.local.instance
        {
            return Err("invalid target preparation identity");
        }
        Ok(())
    }

    fn seal(&mut self, source: &Node, lease: &PreparationLeaseId) {
        let high_water = self.closed.entry(PeerKey::new(source)).or_insert(0);
        *high_water = (*high_water).max(lease.query_epoch);
    }

    pub(super) fn closed_query_epoch(&self, source: &Node) -> u64 {
        self.closed.get(&PeerKey::new(source)).copied().unwrap_or(0)
    }

    /// Active exact lookup MUST precede closed/query gates. Existing never means
    /// allocate again, even if query expired or a different lease closed later.
    pub(super) fn description(
        &mut self,
        source: &Node,
        lease: PreparationLeaseId,
        query_matches: bool,
    ) -> Result<DescriptionDecision> {
        self.validate_source(source, &lease)?;
        if let Some(state) = self.targets.get(&lease) {
            if !same_peer(&state.source, source) {
                return Err("target lease source endpoint changed");
            }
            return Ok(DescriptionDecision::Existing {
                admission: state.admission,
                revoked: state.revoked,
                released: state.proof.is_some(),
            });
        }
        if self.targets.iter().any(|(other, state)| {
            same_peer(&state.source, source)
                && other.query_epoch == lease.query_epoch
                && other != &lease
        }) {
            return Err("query epoch already names a different target lease");
        }
        if self
            .closed
            .get(&PeerKey::new(source))
            .is_some_and(|epoch| lease.query_epoch <= *epoch)
            || !query_matches
        {
            // Seal before the all-rank Quiescent agreement. No resource owner is
            // removed, and a delayed exact active operation would have won above.
            self.seal(source, &lease);
            return Ok(DescriptionDecision::ClosedNeedsQuiescent);
        }
        self.targets.insert(
            lease,
            TargetLease {
                source: source.clone(),
                admission: None,
                revoked: false,
                proof: None,
                retry_after_ms: 0,
            },
        );
        Ok(DescriptionDecision::New)
    }

    /// Call before crossing the reservation boundary and enroll this actual
    /// admission with NativeRetirement even if reservation subsequently fails.
    pub(super) fn assign_admission(
        &mut self,
        lease: &PreparationLeaseId,
        admission: u64,
    ) -> Result<()> {
        if admission == 0
            || self
                .targets
                .iter()
                .any(|(other, state)| other != lease && state.admission == Some(admission))
        {
            return Err("target admission is zero or already belongs to another lease");
        }
        let state = self
            .targets
            .get_mut(lease)
            .ok_or("assigning an unknown target preparation")?;
        if state.revoked
            || state.proof.is_some()
            || state.admission.is_some_and(|id| id != admission)
        {
            return Err("target preparation cannot change or acquire an admission");
        }
        if state.admission == Some(admission) {
            return Ok(());
        }
        if admission <= self.assigned_admission_through {
            return Err("target native admission identities must increase");
        }
        state.admission = Some(admission);
        self.assigned_admission_through = admission;
        Ok(())
    }

    /// Caller cancels the returned exact admission, or obtains an all-rank
    /// no-allocation proof. A duplicate never downgrades an assigned admission.
    pub(super) fn revoke(
        &mut self,
        source: &Node,
        lease: PreparationLeaseId,
        now_ms: u64,
    ) -> Result<(Revocation, Vec<Action>)> {
        self.validate_source(source, &lease)?;
        if let Some(state) = self.targets.get(&lease) {
            if !same_peer(&state.source, source) {
                return Err("revocation source endpoint changed");
            }
        } else {
            if self.targets.iter().any(|(other, state)| {
                same_peer(&state.source, source)
                    && other.query_epoch == lease.query_epoch
                    && other != &lease
            }) {
                return Err("revocation epoch names a different target lease");
            }
            if self
                .closed
                .get(&PeerKey::new(source))
                .is_some_and(|epoch| lease.query_epoch <= *epoch)
            {
                // Could be never allocated OR previously retired and confirmed.
                // Neither history is guessed: all ranks must prove Quiescent.
                return Ok((
                    Revocation {
                        admission: None,
                        released: false,
                        needs_no_allocation: false,
                        needs_quiescent: true,
                    },
                    Vec::new(),
                ));
            }
            self.targets.insert(
                lease.clone(),
                TargetLease {
                    source: source.clone(),
                    admission: None,
                    revoked: true,
                    proof: None,
                    retry_after_ms: 0,
                },
            );
        }
        self.seal(source, &lease);
        let state = self
            .targets
            .get_mut(&lease)
            .ok_or("missing revoked preparation")?;
        state.revoked = true;
        let actions = if let Some(proof) = &state.proof {
            state.retry_after_ms = now_ms.saturating_add(RETRY_MS);
            vec![Action {
                to: source.clone(),
                kind: ActionKind::Released(proof.clone()),
            }]
        } else {
            Vec::new()
        };
        Ok((
            Revocation {
                admission: state.admission,
                released: state.proof.is_some(),
                needs_no_allocation: state.admission.is_none() && state.proof.is_none(),
                needs_quiescent: false,
            },
            actions,
        ))
    }

    /// This entry only consumes a caller-supplied all-rank proof. It cannot
    /// construct one and can never certify a lease that acquired an admission.
    pub(super) fn no_allocation(
        &mut self,
        source: &Node,
        lease: &PreparationLeaseId,
        proof: PreparationNoAllocation,
        now_ms: u64,
    ) -> Result<Action> {
        self.validate_source(source, lease)?;
        let state = self
            .targets
            .get_mut(lease)
            .ok_or("unknown unallocated preparation")?;
        if !same_peer(&state.source, source)
            || !state.revoked
            || state.admission.is_some()
            || proof.replica_ranks != self.local_ranks
        {
            return Err("no-allocation proof cannot cover this preparation");
        }
        let proof = PreparationRetiredProof {
            lease: lease.clone(),
            disposition: PreparationDisposition::NoAllocation(proof),
        };
        if !proof.is_valid()
            || state
                .proof
                .as_ref()
                .is_some_and(|previous| previous != &proof)
        {
            return Err("invalid or changed no-allocation proof");
        }
        state.proof = Some(proof.clone());
        state.retry_after_ms = now_ms.saturating_add(RETRY_MS);
        Ok(Action {
            to: source.clone(),
            kind: ActionKind::Released(proof),
        })
    }

    /// Consume a caller's all-rank sealed, zero-current-ownership proof. It says
    /// nothing about historical allocation, unlike NoAllocation. Exact resource
    /// bindings and retained NativeRetired proofs may never be replaced by it.
    pub(super) fn quiescent(
        &mut self,
        source: &Node,
        lease: &PreparationLeaseId,
        proof: PreparationQuiescent,
        now_ms: u64,
    ) -> Result<Action> {
        self.validate_source(source, lease)?;
        if self.targets.contains_key(lease)
            || self.targets.iter().any(|(other, state)| {
                same_peer(&state.source, source) && other.query_epoch == lease.query_epoch
            })
        {
            return Err("Quiescent cannot replace an exact target operation or admission binding");
        }
        let sealed = self.closed.get(&PeerKey::new(source)).copied().unwrap_or(0);
        if proof.observer_id != self.local.instance
            || proof.replica_ranks != self.local_ranks
            || !proof.remaining.is_zero()
            || proof.observed_at_unix_ms == 0
            || proof.closed_query_epoch < lease.query_epoch
            || proof.closed_query_epoch > sealed
        {
            return Err("invalid all-rank Quiescent proof or unsealed query epoch");
        }
        let proof = PreparationRetiredProof {
            lease: lease.clone(),
            disposition: PreparationDisposition::Quiescent(proof),
        };
        if !proof.is_valid() {
            return Err("invalid Quiescent lease proof");
        }
        self.targets.insert(
            lease.clone(),
            TargetLease {
                source: source.clone(),
                admission: None,
                revoked: true,
                proof: Some(proof.clone()),
                retry_after_ms: now_ms.saturating_add(RETRY_MS),
            },
        );
        Ok(Action {
            to: source.clone(),
            kind: ActionKind::Released(proof),
        })
    }

    /// The ONLY producer of NativeRetired dispositions consumes the real native
    /// observer result, matched to the assigned admission and configured roster.
    pub(super) fn native_retired(
        &mut self,
        retirement: &NativeRetirement,
        now_ms: u64,
    ) -> Result<Vec<Action>> {
        let native = retirement.resource_proof();
        if !native.is_valid()
            || native.observer_id != self.local.instance
            || native.replica_ranks != self.local_ranks
        {
            return Err("invalid local native retirement");
        }
        let mut actions = Vec::new();
        let mut seals = Vec::new();
        for (lease, state) in &mut self.targets {
            if lease.rid != native.rid || state.admission != Some(native.admission_id) {
                continue;
            }
            let proof = PreparationRetiredProof {
                lease: lease.clone(),
                disposition: PreparationDisposition::NativeRetired(native.clone()),
            };
            if !proof.is_valid()
                || state
                    .proof
                    .as_ref()
                    .is_some_and(|previous| previous != &proof)
            {
                return Err("native retirement does not match the preparation lease");
            }
            state.proof = Some(proof.clone());
            state.revoked = true;
            state.retry_after_ms = now_ms.saturating_add(RETRY_MS);
            seals.push((state.source.clone(), lease.clone()));
            actions.push(Action {
                to: state.source.clone(),
                kind: ActionKind::Released(proof),
            });
        }
        for (source, lease) in seals {
            self.seal(&source, &lease);
        }
        Ok(actions)
    }

    /// Confirm cannot erase an active resource owner, even when high water is closed.
    pub(super) fn confirm(&mut self, source: &Node, lease: &PreparationLeaseId) -> Result<()> {
        self.validate_source(source, lease)?;
        if let Some(state) = self.targets.get(lease) {
            if !same_peer(&state.source, source) || state.proof.is_none() {
                return Err("confirmation cannot retire an active preparation");
            }
            self.targets.remove(lease);
            return Ok(());
        }
        if self
            .closed
            .get(&PeerKey::new(source))
            .is_some_and(|epoch| lease.query_epoch <= *epoch)
        {
            return Ok(());
        }
        Err("confirmation for an unknown preparation")
    }

    /// Delivery failures do not remove leases. The caller retries these actions
    /// on the ordinary poll path; no request deadline clears active ownership.
    pub(super) fn poll(&mut self, now_ms: u64) -> Vec<Action> {
        let mut actions = Vec::new();
        for (lease, state) in &mut self.sources {
            if state.revoke && state.proof.is_none() && now_ms >= state.retry_after_ms {
                state.retry_after_ms = now_ms.saturating_add(RETRY_MS);
                actions.push(Action {
                    to: state.target.clone(),
                    kind: ActionKind::Revoke(lease.clone()),
                });
            }
        }
        for state in self.targets.values_mut() {
            if now_ms >= state.retry_after_ms {
                if let Some(proof) = &state.proof {
                    state.retry_after_ms = now_ms.saturating_add(RETRY_MS);
                    actions.push(Action {
                        to: state.source.clone(),
                        kind: ActionKind::Released(proof.clone()),
                    });
                }
            }
        }
        actions
    }

    pub(super) fn overdue(&self, now_unix_ms: u64) -> Vec<PreparationLeaseId> {
        self.sources
            .iter()
            .filter(|(lease, state)| state.proof.is_none() && now_unix_ms >= lease.deadline_unix_ms)
            .map(|(lease, _)| lease.clone())
            .chain(
                self.targets
                    .iter()
                    .filter(|(lease, state)| {
                        state.proof.is_none() && now_unix_ms >= lease.deadline_unix_ms
                    })
                    .map(|(lease, _)| lease.clone()),
            )
            .collect()
    }

    /// Include current records and fixed-peer watermark entries in admission bounds.
    pub(super) fn source_admissions(&self, rid: &str) -> Vec<u64> {
        self.sources
            .keys()
            .filter(|lease| lease.rid == rid)
            .map(|lease| lease.residency_id)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub(super) fn has_source(&self, lease: &PreparationLeaseId, peer: &Node) -> bool {
        self.sources
            .get(lease)
            .is_some_and(|state| same_peer(&state.target, peer))
    }

    pub(super) fn contains_source(&self, lease: &PreparationLeaseId, peer: &Node) -> bool {
        self.sources.get(lease).is_some_and(|state| {
            same_peer(&state.target, peer) && state.proof.is_none() && !state.revoke
        })
    }

    pub(super) fn source_epoch_closed(&self, peer: &Node, epoch: u64) -> bool {
        self.source_peers
            .get(&PeerKey::new(peer))
            .is_some_and(|state| epoch <= state.admitted_through)
            && !self
                .sources
                .keys()
                .any(|lease| lease.target_id == peer.instance && lease.query_epoch == epoch)
    }

    pub(super) fn is_idle(&self) -> bool {
        self.sources.is_empty() && self.targets.is_empty()
    }

    pub(super) fn physical_idle(&self) -> bool {
        self.sources.values().all(|source| source.proof.is_some())
            && self.targets.values().all(|target| target.proof.is_some())
    }

    pub(super) fn peer_pending(&self, peer: &Node) -> bool {
        self.sources
            .values()
            .any(|source| same_peer(&source.target, peer))
            || self
                .targets
                .values()
                .any(|target| same_peer(&target.source, peer))
    }

    pub(super) fn record_count(&self) -> usize {
        self.sources
            .len()
            .saturating_add(self.source_closed.len())
            .saturating_add(self.targets.len())
            .saturating_add(self.source_peers.len())
            .saturating_add(self.closed.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retirement::Enrollment;
    use ts_wire::{ReadyClaim, RetirementResources};

    fn node(instance: &str) -> Node {
        Node {
            instance: instance.into(),
            address: ("worker".into(), if instance == "source" { 1 } else { 2 }),
            replica_ranks: vec![0, 1],
        }
    }

    fn lease(epoch: u64, rid: &str, residency: u64) -> PreparationLeaseId {
        PreparationLeaseId {
            rid: rid.into(),
            request_generation: 1,
            landing_id: "source".into(),
            residency_id: residency,
            ready_generation: 1,
            target_id: "target".into(),
            query_epoch: epoch,
            deadline_unix_ms: 20_000,
        }
    }

    fn no_allocation_proof(lease: &PreparationLeaseId) -> PreparationRetiredProof {
        PreparationRetiredProof {
            lease: lease.clone(),
            disposition: PreparationDisposition::NoAllocation(PreparationNoAllocation {
                observer_id: "target".into(),
                replica_ranks: vec![0, 1],
                observed_at_unix_ms: 10,
            }),
        }
    }

    fn native(lease: &PreparationLeaseId, admission: u64) -> NativeRetirement {
        NativeRetirement {
            enrollment: Enrollment {
                rid: lease.rid.clone(),
                admission,
                retirement_nonce: None,
                claim: Some(ReadyClaim {
                    rid: lease.rid.clone(),
                    request_generation: lease.request_generation,
                    landing_id: lease.landing_id.clone(),
                    residency_id: lease.residency_id,
                    ready_generation: lease.ready_generation,
                    claim_id: format!("target/{admission}"),
                    executor_id: "target".into(),
                    reservation_id: admission,
                }),
            },
            observer_id: "target".into(),
            replica_ranks: vec![0, 1],
            outcome: "completed".into(),
            remaining: RetirementResources::default(),
            observed_at_unix_ms: 11,
        }
    }

    fn released(action: Action) -> PreparationRetiredProof {
        match action.kind {
            ActionKind::Released(proof) => proof,
            _ => panic!("expected Released action"),
        }
    }

    #[test]
    fn active_description_replay_keeps_its_admission_after_query_expiry() {
        let source = node("source");
        let lease = lease(1, "r1", 1);
        let mut book = PreparationBook::new(node("target"), vec![0, 1]).unwrap();
        assert_eq!(
            book.description(&source, lease.clone(), true).unwrap(),
            DescriptionDecision::New
        );
        book.assign_admission(&lease, 7).unwrap();
        assert_eq!(
            book.description(&source, lease.clone(), false).unwrap(),
            DescriptionDecision::Existing {
                admission: Some(7),
                revoked: false,
                released: false
            }
        );
        let (revoked, actions) = book.revoke(&source, lease.clone(), 100).unwrap();
        assert_eq!(revoked.admission, Some(7));
        assert!(!revoked.needs_no_allocation && !revoked.needs_quiescent);
        assert!(actions.is_empty());
        let PreparationDisposition::NoAllocation(proof) = no_allocation_proof(&lease).disposition
        else {
            unreachable!()
        };
        assert!(book.no_allocation(&source, &lease, proof, 101).is_err());
        let actions = book.native_retired(&native(&lease, 7), 102).unwrap();
        assert_eq!(actions.len(), 1);
        assert!(matches!(
            &actions[0].kind,
            ActionKind::Released(PreparationRetiredProof {
                disposition: PreparationDisposition::NativeRetired(_),
                ..
            })
        ));
    }

    #[test]
    fn completed_source_keeps_winner_pending_until_actual_native_retirement() {
        let source = node("source");
        let target = node("target");
        let lease = lease(1, "r1", 1);
        let mut source_book = PreparationBook::new(source.clone(), vec![0, 1]).unwrap();
        let mut target_book = PreparationBook::new(target.clone(), vec![0, 1]).unwrap();
        source_book
            .register(lease.clone(), target.clone(), vec![0, 1])
            .unwrap();
        target_book
            .description(&source, lease.clone(), true)
            .unwrap();
        target_book.assign_admission(&lease, 7).unwrap();
        source_book.mark_winner(&lease, &target, 7).unwrap();
        assert!(source_book
            .close("r1", 1, CloseReason::Completed, 100)
            .unwrap()
            .is_empty());
        assert!(source_book.pending("r1", 1));
        assert!(source_book.take_source_proofs("r1", 1).is_err());
        assert!(source_book
            .receive_released(&target, no_allocation_proof(&lease))
            .is_err());
        let quiescent = PreparationRetiredProof {
            lease: lease.clone(),
            disposition: PreparationDisposition::Quiescent(PreparationQuiescent {
                observer_id: "target".into(),
                replica_ranks: vec![0, 1],
                closed_query_epoch: 1,
                remaining: RetirementResources::default(),
                observed_at_unix_ms: 12,
            }),
        };
        assert!(source_book.receive_released(&target, quiescent).is_err());
        let mut actions = target_book.native_retired(&native(&lease, 7), 101).unwrap();
        let proof = released(actions.remove(0));
        assert!(matches!(
            source_book.receive_released(&target, proof).unwrap().kind,
            ActionKind::Confirmed(_)
        ));
        assert!(!source_book.pending("r1", 1));
        let proofs = source_book.take_source_proofs("r1", 1).unwrap();
        assert_eq!(proofs.len(), 1);
        assert!(
            matches!(&proofs[0].disposition, PreparationDisposition::NativeRetired(value) if value.admission_id == 7)
        );
        assert!(source_book.take_source_proofs("r1", 1).unwrap().is_empty());
    }

    #[test]
    fn closed_unknown_query_requires_quiescent_not_historical_no_allocation() {
        let source = node("source");
        let mut book = PreparationBook::new(node("target"), vec![0, 1]).unwrap();
        let later = lease(2, "later", 2);
        book.description(&source, later.clone(), true).unwrap();
        book.assign_admission(&later, 7).unwrap();
        book.native_retired(&native(&later, 7), 100).unwrap();
        book.confirm(&source, &later).unwrap();
        let (old, _) = book.revoke(&source, later.clone(), 101).unwrap();
        assert!(old.needs_quiescent && !old.needs_no_allocation);
        let earlier = lease(1, "earlier", 1);
        assert_eq!(
            book.description(&source, earlier.clone(), true).unwrap(),
            DescriptionDecision::ClosedNeedsQuiescent
        );
        let PreparationDisposition::NoAllocation(proof) = no_allocation_proof(&earlier).disposition
        else {
            unreachable!()
        };
        assert!(book.no_allocation(&source, &earlier, proof, 102).is_err());
        let proof = PreparationQuiescent {
            observer_id: "target".into(),
            replica_ranks: vec![0, 1],
            closed_query_epoch: book.closed_query_epoch(&source),
            remaining: RetirementResources::default(),
            observed_at_unix_ms: 12,
        };
        let action = book.quiescent(&source, &earlier, proof, 103).unwrap();
        assert!(matches!(
            action.kind,
            ActionKind::Released(PreparationRetiredProof {
                disposition: PreparationDisposition::Quiescent(_),
                ..
            })
        ));
    }

    #[test]
    fn collected_source_proofs_gc_without_completing_an_older_pending_epoch() {
        let target = node("target");
        let mut book = PreparationBook::new(node("source"), vec![0, 1]).unwrap();
        let earlier = lease(1, "earlier", 1);
        let later = lease(2, "later", 2);
        book.register(earlier.clone(), target.clone(), vec![0, 1])
            .unwrap();
        book.register(later.clone(), target.clone(), vec![0, 1])
            .unwrap();
        let proof = no_allocation_proof(&later);
        book.receive_released(&target, proof.clone()).unwrap();
        book.close("later", 2, CloseReason::Completed, 100).unwrap();
        assert_eq!(
            book.take_source_proofs("later", 2).unwrap(),
            vec![proof.clone()]
        );
        assert!(matches!(
            book.receive_released(&target, proof).unwrap().kind,
            ActionKind::Confirmed(_)
        ));
        assert!(book.take_source_proofs("later", 2).unwrap().is_empty());
        book.close("earlier", 1, CloseReason::Completed, 101)
            .unwrap();
        assert!(book.pending("earlier", 1));
        assert!(book.take_source_proofs("earlier", 1).is_err());
        book.receive_released(&target, no_allocation_proof(&earlier))
            .unwrap();
        assert!(!book.pending("earlier", 1));
        assert_eq!(book.take_source_proofs("earlier", 1).unwrap().len(), 1);
    }
}
