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

//! Bounded request-retirement tickets, independent of output-stream cancellation.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::Mutex,
    time::Duration,
};
use tokio::sync::{watch, Notify};
use ts_wire::{
    EngineCoreReadyResponse, ReadyClaim, RequestAdmissionSession, RequestNotSubmitted,
    RequestRetired,
};

use crate::{EngineInfo, Error, Result, StreamError};

type Key = (u16, String, String);
type Certificate = std::result::Result<RequestRetired, StreamError>;

/// One immutable native attempt. A timeout or dropped handle does not discard its registry owner.
#[derive(Clone)]
pub struct RequestRetirement {
    key: Key,
    completion: watch::Receiver<Option<Certificate>>,
}

impl RequestRetirement {
    /// The exact requested nonce, preserved on the native input and receipt.
    pub fn retirement_nonce(&self) -> &str {
        &self.key.2
    }
    /// External request identity.
    pub fn rid(&self) -> &str {
        &self.key.1
    }
    /// Producing native engine selected before submission.
    pub fn engine_index(&self) -> u16 {
        self.key.0
    }

    /// Wait for the actual native receipt within an explicit caller budget.
    /// Timing out neither releases resources nor allows this pending identity to be reused.
    pub async fn wait(&self, timeout: Duration) -> Result<RequestRetired> {
        let mut completion = self.completion.clone();
        let wait = async {
            loop {
                if let Some(result) = completion.borrow_and_update().clone() {
                    return result.map_err(Error::Unavailable);
                }
                completion
                    .changed()
                    .await
                    .map_err(|_| Error::Unavailable(StreamError::ClientClosed))?;
            }
        };
        tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| Error::RetirementTimeout {
                rid: self.key.1.clone(),
                engine_index: self.key.0,
                retirement_nonce: self.key.2.clone(),
                timeout,
            })?
    }
}

struct Pending {
    ticket: RequestRetirement,
    done: watch::Sender<Option<Certificate>>,
    observer_id: String,
    ranks: Vec<u32>,
    // Captured at registration, never changed when another request retires out of order.
    lower_bound: u64,
    admission: Option<u64>,
    claim: Option<ReadyClaim>,
    installed: bool,
    observed: bool,
    atomic_nonce: Option<String>,
    session: Option<RequestAdmissionSession>,
}

#[derive(Default)]
struct State {
    capacity: Option<usize>,
    pending: BTreeMap<Key, Pending>,
    notices: VecDeque<(RequestRetired, RequestRetirement)>,
    notice_keys: BTreeSet<Key>,
    // An import may retire before its Ready handler receives the enrolled notice.
    // Its completed watch stays bounded until that handler takes the ticket.
    unclaimed: BTreeMap<Key, RequestRetirement>,
    high_water: BTreeMap<u16, u64>,
    closed: Option<StreamError>,
}

/// Both in-flight tickets and not-yet-consumed certificates count toward one explicit bound.
#[derive(Default)]
pub(crate) struct Registry {
    state: Mutex<State>,
    changed: Notify,
}

fn lock<T>(value: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    value
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn compatible(ready: &EngineCoreReadyResponse) -> bool {
    ready.retirement_version == 1
        && !ready.retirement_instance_id.is_empty()
        && ready.takes("request_retirement_v1")
        && !ready.retirement_ranks.is_empty()
        && ready
            .retirement_ranks
            .windows(2)
            .all(|ranks| ranks[0] < ranks[1])
        && (!ready.takes_ready_requests() || ready.retirement_instance_id == ready.instance_id)
        && [
            (
                "TokenizedGenerateReqInput",
                ts_wire::TokenizedGenerateReqInput::FIELDS,
            ),
            ("RequestRetired", RequestRetired::FIELDS),
            ("RetirementResources", ts_wire::RetirementResources::FIELDS),
            (
                "InternalResourceProof",
                ts_wire::InternalResourceProof::FIELDS,
            ),
            ("PreparationLeaseId", ts_wire::PreparationLeaseId::FIELDS),
            (
                "PreparationRetiredProof",
                ts_wire::PreparationRetiredProof::FIELDS,
            ),
            (
                "PreparationNoAllocation",
                ts_wire::PreparationNoAllocation::FIELDS,
            ),
            (
                "PreparationQuiescent",
                ts_wire::PreparationQuiescent::FIELDS,
            ),
        ]
        .into_iter()
        .all(|(name, expected)| {
            ready.positional_layouts.get(name).is_some_and(|actual| {
                actual
                    .iter()
                    .map(String::as_str)
                    .eq(expected.iter().copied())
            })
        })
}

impl Registry {
    pub(crate) fn enable(&self, capacity: usize) -> Result<()> {
        if capacity == 0 {
            return Err(Error::InvalidRequest(
                "retirement capacity must be positive".into(),
            ));
        }
        let mut state = lock(&self.state);
        if let Some(existing) = state.capacity {
            return if existing == capacity {
                Ok(())
            } else {
                Err(Error::InvalidRequest(
                    "retirement capacity cannot change on a live client".into(),
                ))
            };
        }
        state.capacity = Some(capacity);
        Ok(())
    }

    pub(crate) fn register(
        &self,
        engine: &EngineInfo,
        rid: &str,
        nonce: &str,
        claim: Option<&ReadyClaim>,
        session: Option<&RequestAdmissionSession>,
    ) -> Result<RequestRetirement> {
        if !compatible(&engine.ready) || rid.is_empty() || nonce.is_empty() || nonce.len() > 128 {
            return Err(Error::InvalidRequest(
                "retirement requires compatible native v1 identity and a bounded nonce".into(),
            ));
        }
        if session.is_some_and(|session| {
            !session.is_valid()
                || session.rid != rid
                || session.retirement_nonce != nonce
                || claim.is_some_and(|claim| claim.request_generation != session.request_generation)
        }) {
            return Err(Error::InvalidRequest(
                "retirement session does not match its request".into(),
            ));
        }
        if let Some(claim) = claim {
            if !engine.ready.takes_ready_requests()
                || claim.rid != rid
                || claim.executor_id != engine.ready.retirement_instance_id
                || claim.reservation_id == 0
            {
                return Err(Error::InvalidRequest(
                    "retirement executor claim does not match its engine".into(),
                ));
            }
        }
        let mut state = lock(&self.state);
        if let Some(reason) = &state.closed {
            return Err(Error::Unavailable(reason.clone()));
        }
        let capacity = state.capacity.ok_or_else(|| {
            Error::InvalidRequest(
                "enable_request_retirement must precede a requested receipt".into(),
            )
        })?;
        let key = (engine.index, rid.to_owned(), nonce.to_owned());
        if let Some(ticket) = state.unclaimed.get(&key) {
            let completion = ticket.completion.borrow();
            return if claim.is_some()
                && completion.as_ref().is_some_and(|result| {
                    result
                        .as_ref()
                        .is_ok_and(|receipt| receipt.claim.as_ref() == claim)
                }) {
                Ok(ticket.clone())
            } else {
                Err(Error::DuplicateRequestId(rid.to_owned()))
            };
        }
        if let Some((receipt, ticket)) = state.notices.iter().find(|(receipt, _)| {
            (
                receipt.producer_engine_index,
                receipt.rid.as_str(),
                receipt.retirement_nonce.as_str(),
            ) == (engine.index, rid, nonce)
        }) {
            return if claim.is_some() && receipt.claim.as_ref() == claim {
                Ok(ticket.clone())
            } else {
                Err(Error::DuplicateRequestId(rid.to_owned()))
            };
        }
        if let Some(pending) = state.pending.get(&key) {
            return if claim.is_some() && pending.claim.as_ref() == claim {
                Ok(pending.ticket.clone())
            } else {
                Err(Error::DuplicateRequestId(rid.to_owned()))
            };
        }
        if state
            .pending
            .keys()
            .any(|(index, pending_rid, pending_nonce)| {
                *index == engine.index && (pending_rid == rid || pending_nonce == nonce)
            })
        {
            return Err(Error::DuplicateRequestId(rid.to_owned()));
        }
        let retained = state
            .unclaimed
            .keys()
            .filter(|key| !state.notice_keys.contains(*key))
            .count();
        if state
            .pending
            .len()
            .checked_add(state.notice_keys.len())
            .and_then(|count| count.checked_add(retained))
            .is_none_or(|count| count >= capacity)
        {
            return Err(Error::InvalidRequest("native retirement tracking capacity is full; consume receipts before submitting more".into()));
        }
        let (done, completion) = watch::channel(None);
        let ticket = RequestRetirement {
            key: key.clone(),
            completion,
        };
        let lower_bound = state.high_water.get(&engine.index).copied().unwrap_or(0);
        state.pending.insert(
            key,
            Pending {
                ticket: ticket.clone(),
                done,
                observer_id: engine.ready.retirement_instance_id.clone(),
                ranks: engine.ready.retirement_ranks.clone(),
                lower_bound,
                admission: claim.map(|claim| claim.reservation_id),
                claim: claim.cloned(),
                installed: claim.is_some(),
                observed: claim.is_none(),
                atomic_nonce: None,
                session: session.cloned(),
            },
        );
        Ok(ticket)
    }

    pub(crate) fn bind_atomic(
        &self,
        ticket: &RequestRetirement,
        attempt_nonce: &str,
    ) -> Result<()> {
        let mut state = lock(&self.state);
        let pending = state.pending.get_mut(&ticket.key).ok_or_else(|| {
            Error::InvalidRequest("atomic retirement binding has no pending ticket".into())
        })?;
        if attempt_nonce.is_empty()
            || pending
                .atomic_nonce
                .as_ref()
                .is_some_and(|nonce| nonce != attempt_nonce)
        {
            return Err(Error::InvalidRequest(
                "atomic retirement attempt changed its nonce".into(),
            ));
        }
        pending.atomic_nonce = Some(attempt_nonce.to_owned());
        Ok(())
    }

    pub(crate) fn atomic_retirement_nonce(
        &self,
        engine: u16,
        rid: &str,
        attempt_nonce: &str,
    ) -> Option<String> {
        lock(&self.state)
            .pending
            .iter()
            .find(|((index, pending_rid, _), pending)| {
                *index == engine
                    && pending_rid == rid
                    && pending.atomic_nonce.as_deref() == Some(attempt_nonce)
            })
            .map(|((_, _, nonce), _)| nonce.clone())
    }

    /// Take only an import already enrolled by the native producer's ordered notice.
    pub(crate) fn observe_executor(
        &self,
        engine: &EngineInfo,
        claim: &ReadyClaim,
        nonce: &str,
    ) -> Result<RequestRetirement> {
        if !compatible(&engine.ready)
            || !engine.ready.takes_ready_requests()
            || claim.executor_id != engine.ready.retirement_instance_id
        {
            return Err(Error::InvalidRequest(
                "executor retirement producer is incompatible".into(),
            ));
        }
        let key = (engine.index, claim.rid.clone(), nonce.to_owned());
        let mut state = lock(&self.state);
        if let Some(pending) = state.pending.get_mut(&key) {
            if pending.claim.as_ref() != Some(claim) {
                return Err(Error::InvalidRequest(
                    "executor retirement claim changed".into(),
                ));
            }
            pending.observed = true;
            return Ok(pending.ticket.clone());
        }
        if let Some(ticket) = state.unclaimed.get(&key) {
            if ticket.completion.borrow().as_ref().is_some_and(|result| {
                result
                    .as_ref()
                    .is_ok_and(|receipt| receipt.claim.as_ref() == Some(claim))
            }) {
                return Ok(state
                    .unclaimed
                    .remove(&key)
                    .expect("matched enrolled import"));
            }
            return Err(Error::InvalidRequest(
                "completed executor retirement claim changed".into(),
            ));
        }
        if let Some((receipt, ticket)) = state.notices.iter().find(|(_, ticket)| ticket.key == key)
        {
            if receipt.claim.as_ref() == Some(claim) {
                return Ok(ticket.clone());
            }
        }
        Err(Error::InvalidRequest(
            "executor has no enrolled native retirement ticket".into(),
        ))
    }

    pub(crate) fn contains(&self, engine: u16, rid: &str, nonce: &str) -> bool {
        lock(&self.state)
            .pending
            .contains_key(&(engine, rid.to_owned(), nonce.to_owned()))
    }

    pub(crate) fn installed(
        &self,
        engine: u16,
        rid: &str,
        nonce: &str,
        admission: u64,
    ) -> Result<bool> {
        let mut state = lock(&self.state);
        let key = (engine, rid.to_owned(), nonce.to_owned());
        let Some(pending) = state.pending.get_mut(&key) else {
            return Ok(false);
        };
        if admission == 0
            || (pending.admission.is_none() && admission <= pending.lower_bound)
            || pending.admission.is_some_and(|old| old != admission)
        {
            return Err(Error::InvalidRequest(
                "native retirement enrollment changed its admission identity".into(),
            ));
        }
        pending.admission = Some(admission);
        pending.installed = true;
        Ok(true)
    }

    pub(crate) fn bind_claim(&self, ticket: &RequestRetirement, claim: &ReadyClaim) -> Result<()> {
        let mut state = lock(&self.state);
        let Some(pending) = state.pending.get_mut(&ticket.key) else {
            return Ok(());
        };
        let admission = if pending.observer_id == claim.landing_id {
            claim.residency_id
        } else {
            claim.reservation_id
        };
        if claim.rid != ticket.rid()
            || (pending.observer_id != claim.landing_id && pending.observer_id != claim.executor_id)
            || pending.admission.is_some_and(|known| known != admission)
            || pending.claim.as_ref().is_some_and(|known| known != claim)
        {
            return Err(Error::InvalidRequest(
                "native retirement claim differs from the registered owner".into(),
            ));
        }
        pending.claim = Some(claim.clone());
        Ok(())
    }

    /// Only the positive enrollment creates an import ticket. A late Hello
    /// cannot recreate a completed owner after its verified receipt was consumed.
    /// False means a stale notice was ignored, never that a claim was validated.
    pub(crate) fn observe_ready(
        &self,
        engine: &EngineInfo,
        notice: &ts_wire::ReadyNotice,
    ) -> Result<bool> {
        if !matches!(
            notice.kind.as_str(),
            "ClaimConfirmed" | "RetirementEnrolled" | "ExecutorHello"
        ) {
            return Ok(true);
        }
        let Some(nonce) = notice.retirement_nonce.as_deref() else {
            let state = lock(&self.state);
            if state
                .pending
                .keys()
                .any(|(index, rid, _)| *index == engine.index && rid == &notice.claim.rid)
            {
                return Err(Error::InvalidRequest(
                    "Ready notice discarded the requested retirement nonce".into(),
                ));
            }
            return Ok(true);
        };
        if notice.kind == "ClaimConfirmed" {
            let state = lock(&self.state);
            let key = (engine.index, notice.claim.rid.clone(), nonce.to_owned());
            let admission = notice.claim.residency_id;
            let Some(pending) = state.pending.get(&key) else {
                if admission != 0
                    && state
                        .high_water
                        .get(&engine.index)
                        .is_some_and(|high| admission <= *high)
                {
                    return Ok(false);
                }
                return Err(Error::InvalidRequest(
                    "Ready source nonce has no submitted retirement attempt".into(),
                ));
            };
            // Reusing a nonce must not let an already retired admission bind
            // the next request. Keep the registration's own retirement bound.
            if admission != 0
                && admission <= pending.lower_bound
                && pending.admission != Some(admission)
            {
                return Ok(false);
            }
            let ticket = pending.ticket.clone();
            drop(state);
            self.bind_claim(&ticket, &notice.claim).map(|_| true)
        } else if notice.kind == "RetirementEnrolled" {
            // Admission allocation order can differ from exclusive grant order.
            // This positive producer event, not a global admission high water,
            // permits a previously unseen lower reservation to enroll.
            self.register(engine, &notice.claim.rid, nonce, Some(&notice.claim), None)
                .map(|_| true)
        } else {
            let state = lock(&self.state);
            let key = (engine.index, notice.claim.rid.clone(), nonce.to_owned());
            if let Some(pending) = state.pending.get(&key).filter(|pending| {
                pending.installed
                    && pending.observer_id == notice.claim.landing_id
                    && notice.claim.landing_id == notice.claim.executor_id
                    && notice.claim.residency_id == notice.claim.reservation_id
                    && pending.admission == Some(notice.claim.residency_id)
            }) {
                // A local executor already has a positively installed source
                // ticket; Hello may bind it before source confirmation arrives.
                let ticket = pending.ticket.clone();
                drop(state);
                return self.bind_claim(&ticket, &notice.claim).map(|_| true);
            }
            let known = state
                .pending
                .get(&key)
                .is_some_and(|pending| pending.claim.as_ref() == Some(&notice.claim))
                || state.notices.iter().any(|(receipt, ticket)| {
                    ticket.key == key && receipt.claim.as_ref() == Some(&notice.claim)
                })
                || state.unclaimed.get(&key).is_some_and(|ticket| {
                    ticket.completion.borrow().as_ref().is_some_and(|result| {
                        result
                            .as_ref()
                            .is_ok_and(|receipt| receipt.claim.as_ref() == Some(&notice.claim))
                    })
                });
            if known {
                return Ok(true);
            }
            if state
                .high_water
                .get(&engine.index)
                .is_some_and(|high| notice.claim.reservation_id <= *high)
            {
                return Ok(false);
            }
            Err(Error::InvalidRequest(
                "executor hello has no positive native retirement enrollment".into(),
            ))
        }
    }

    pub(crate) fn refuse(
        &self,
        engine: u16,
        rid: &str,
        nonce: &str,
        message: String,
    ) -> Result<bool> {
        let mut state = lock(&self.state);
        let key = (engine, rid.to_owned(), nonce.to_owned());
        let Some(pending) = state.pending.get(&key) else {
            return Ok(false);
        };
        if pending.installed {
            return Err(Error::InvalidRequest(
                "native refusal cannot discard an installed retirement owner".into(),
            ));
        }
        let pending = state.pending.remove(&key).expect("matched ticket");
        let _ = pending
            .done
            .send(Some(Err(StreamError::RetirementRefused(message))));
        Ok(true)
    }

    /// A verified empty session settles only its exact, still-uninstalled ticket.
    /// It is not an admitted-resource receipt and cannot retire a different generation.
    pub(crate) fn refuse_unsubmitted(&self, proof: &RequestNotSubmitted) -> Result<bool> {
        if !proof.is_valid() {
            return Err(Error::InvalidRequest(
                "invalid unsubmitted retirement proof".into(),
            ));
        }
        let mut state = lock(&self.state);
        let key = (
            proof.producer_engine_index,
            proof.session.rid.clone(),
            proof.session.retirement_nonce.clone(),
        );
        let Some(pending) = state.pending.get(&key) else {
            return Ok(false);
        };
        if pending.session.as_ref() != Some(&proof.session) {
            // This valid closure says nothing about another session sharing the RID.
            return Ok(false);
        }
        if pending.observer_id != proof.observer_id
            || pending.ranks != proof.replica_ranks
            || pending.installed
            || pending.admission.is_some()
            || pending.claim.is_some()
        {
            return Err(Error::InvalidRequest(
                "empty session proof contradicts its retirement owner".into(),
            ));
        }
        let pending = state
            .pending
            .remove(&key)
            .expect("matched uninstalled session");
        let _ = pending.done.send(Some(Err(StreamError::RetirementRefused(
            "native admission session closed without allocation".into(),
        ))));
        Ok(true)
    }

    /// Return false for an already-seen delayed duplicate; it cannot complete a new ticket.
    pub(crate) fn receive(&self, receipt: RequestRetired) -> Result<bool> {
        if !receipt.is_valid() {
            return Err(Error::InvalidRequest(
                "invalid native retirement certificate".into(),
            ));
        }
        let mut state = lock(&self.state);
        let key = (
            receipt.producer_engine_index,
            receipt.rid.clone(),
            receipt.retirement_nonce.clone(),
        );
        let Some(pending) = state.pending.get(&key) else {
            return if state
                .high_water
                .get(&receipt.producer_engine_index)
                .is_some_and(|high| receipt.admission_id <= *high)
            {
                Ok(false)
            } else {
                Err(Error::InvalidRequest(
                    "native retirement certificate has no registered attempt".into(),
                ))
            };
        };
        if receipt.admission_id <= pending.lower_bound
            && pending.admission != Some(receipt.admission_id)
        {
            return Ok(false);
        }
        if pending.observer_id != receipt.observer_id
            || pending.ranks != receipt.replica_ranks
            || !pending.installed
            || pending.admission != Some(receipt.admission_id)
            || pending.claim != receipt.claim
        {
            return Err(Error::InvalidRequest(
                "native retirement certificate differs from its enrolled attempt".into(),
            ));
        }
        let pending = state.pending.remove(&key).expect("matched ticket");
        let high = state
            .high_water
            .entry(receipt.producer_engine_index)
            .or_default();
        *high = (*high).max(receipt.admission_id);
        let _ = pending.done.send(Some(Ok(receipt.clone())));
        if !pending.observed {
            state.unclaimed.insert(key.clone(), pending.ticket.clone());
        }
        state.notice_keys.insert(key);
        state.notices.push_back((receipt, pending.ticket));
        drop(state);
        self.changed.notify_one();
        Ok(true)
    }

    pub(crate) async fn next(&self) -> Result<RequestRetired> {
        loop {
            let changed = self.changed.notified();
            {
                let mut state = lock(&self.state);
                if let Some((receipt, ticket)) = state.notices.pop_front() {
                    state.notice_keys.remove(&ticket.key);
                    return Ok(receipt);
                }
                if let Some(reason) = &state.closed {
                    return Err(Error::Unavailable(reason.clone()));
                }
                if state.capacity.is_none() {
                    return Err(Error::InvalidRequest(
                        "request retirement is not enabled".into(),
                    ));
                }
            }
            changed.await;
        }
    }

    pub(crate) fn close(&self, reason: StreamError) {
        let mut state = lock(&self.state);
        state.closed = Some(reason.clone());
        state.unclaimed.clear();
        for (_, pending) in std::mem::take(&mut state.pending) {
            let _ = pending.done.send(Some(Err(reason.clone())));
        }
        drop(state);
        self.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> EngineInfo {
        let mut ready = EngineCoreReadyResponse::default();
        ready.declare_scheduler();
        ready.request_types.push("request_retirement_v1".into());
        ready.retirement_version = 1;
        ready.retirement_instance_id = "native-a".into();
        ready.retirement_ranks = vec![0, 1];
        EngineInfo { index: 7, ready }
    }

    fn receipt(rid: &str, nonce: &str, admission: u64) -> RequestRetired {
        RequestRetired {
            rid: rid.into(),
            retirement_nonce: nonce.into(),
            admission_id: admission,
            observer_id: "native-a".into(),
            producer_engine_index: 7,
            replica_ranks: vec![0, 1],
            outcome: "cancelled".into(),
            remaining: Default::default(),
            claim: None,
            observed_at_unix_ms: 123,
            retired_preparations: Vec::new(),
        }
    }

    #[tokio::test]
    async fn timeout_and_dropped_handles_preserve_pending_identity_until_the_real_receipt() {
        let registry = Registry::default();
        registry.enable(2).unwrap();
        let ticket = registry
            .register(&engine(), "r", "nonce", None, None)
            .unwrap();
        registry.installed(7, "r", "nonce", 1).unwrap();
        assert!(matches!(
            ticket.wait(Duration::ZERO).await,
            Err(Error::RetirementTimeout { .. })
        ));
        drop(ticket);
        assert!(registry
            .register(&engine(), "r", "nonce", None, None)
            .is_err());
        assert!(registry
            .register(&engine(), "r", "other", None, None)
            .is_err());
        assert!(registry.receive(receipt("r", "nonce", 1)).unwrap());
        assert_eq!(registry.next().await.unwrap().admission_id, 1);
        let next = registry
            .register(&engine(), "r", "nonce", None, None)
            .unwrap();
        registry.installed(7, "r", "nonce", 2).unwrap();
        assert!(!registry.receive(receipt("r", "nonce", 1)).unwrap());
        assert!(matches!(
            next.wait(Duration::ZERO).await,
            Err(Error::RetirementTimeout { .. })
        ));
        assert!(registry.receive(receipt("r", "nonce", 2)).unwrap());
        assert_eq!(
            next.wait(Duration::from_secs(1))
                .await
                .unwrap()
                .admission_id,
            2
        );
    }

    #[tokio::test]
    async fn out_of_order_admissions_keep_their_registration_lower_bound() {
        let registry = Registry::default();
        registry.enable(3).unwrap();
        let slow = registry
            .register(&engine(), "slow", "n1", None, None)
            .unwrap();
        let fast = registry
            .register(&engine(), "fast", "n2", None, None)
            .unwrap();
        registry.installed(7, "slow", "n1", 1).unwrap();
        registry.installed(7, "fast", "n2", 2).unwrap();
        assert!(registry.receive(receipt("fast", "n2", 2)).unwrap());
        assert!(registry.receive(receipt("slow", "n1", 1)).unwrap());
        assert_eq!(
            slow.wait(Duration::from_secs(1))
                .await
                .unwrap()
                .admission_id,
            1
        );
        assert_eq!(
            fast.wait(Duration::from_secs(1))
                .await
                .unwrap()
                .admission_id,
            2
        );
    }

    #[tokio::test]
    async fn refusal_never_becomes_a_success_receipt_or_discards_an_installed_owner() {
        let registry = Registry::default();
        registry.enable(2).unwrap();
        let refused = registry
            .register(&engine(), "refused", "n1", None, None)
            .unwrap();
        assert!(registry
            .refuse(7, "refused", "n1", "capacity busy".into())
            .unwrap());
        assert!(matches!(
            refused.wait(Duration::from_secs(1)).await,
            Err(Error::Unavailable(StreamError::RetirementRefused(_)))
        ));
        let running = registry
            .register(&engine(), "running", "n2", None, None)
            .unwrap();
        registry.installed(7, "running", "n2", 3).unwrap();
        assert!(registry
            .refuse(7, "running", "n2", "late incorrect refusal".into())
            .is_err());
        assert!(matches!(
            running.wait(Duration::ZERO).await,
            Err(Error::RetirementTimeout { .. })
        ));
        assert!(registry.receive(receipt("running", "n2", 3)).unwrap());
    }

    #[tokio::test]
    async fn unconsumed_certificates_share_the_bound_without_blocking_receive() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        registry.register(&engine(), "a", "n1", None, None).unwrap();
        registry.installed(7, "a", "n1", 1).unwrap();
        registry.receive(receipt("a", "n1", 1)).unwrap();
        assert!(registry.register(&engine(), "b", "n2", None, None).is_err());
        registry.next().await.unwrap();
        registry.register(&engine(), "b", "n2", None, None).unwrap();
    }

    fn ready_engine() -> EngineInfo {
        let mut engine = engine();
        engine.ready.instance_id = engine.ready.retirement_instance_id.clone();
        engine.ready.request_types.extend([
            ts_wire::frames::REQUEST_EXECUTOR_ACCEPTED.to_owned(),
            ts_wire::frames::REQUEST_READY_CANCEL.to_owned(),
        ]);
        engine
    }

    fn imported_claim(admission: u64) -> ReadyClaim {
        ReadyClaim {
            rid: "imported".into(),
            request_generation: 11,
            landing_id: "source-native".into(),
            residency_id: 3,
            ready_generation: 2,
            claim_id: format!("native-a/{admission}"),
            executor_id: "native-a".into(),
            reservation_id: admission,
        }
    }

    #[tokio::test]
    async fn early_executor_enrollment_survives_retirement_before_the_adapter_accepts() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        let claim = imported_claim(7);
        registry
            .observe_ready(
                &ready_engine(),
                &ts_wire::ReadyNotice {
                    kind: "RetirementEnrolled".into(),
                    claim: claim.clone(),
                    reply_route: "route".into(),
                    prefix_end_seq: 1,
                    migration: None,
                    producer_engine_index: Some(7),
                    retirement_nonce: Some("n".into()),
                },
            )
            .unwrap();
        let mut proof = receipt("imported", "n", 7);
        proof.claim = Some(claim.clone());
        assert!(registry.receive(proof).unwrap());
        assert_eq!(registry.next().await.unwrap().admission_id, 7);
        assert!(
            registry
                .register(&ready_engine(), "other", "other-n", None, None)
                .is_err(),
            "a completed but unclaimed import ticket remains bounded after notice consumption"
        );
        let ticket = registry
            .observe_executor(&ready_engine(), &claim, "n")
            .unwrap();
        assert_eq!(
            ticket.wait(Duration::from_secs(1)).await.unwrap().claim,
            Some(claim)
        );
        registry
            .register(&ready_engine(), "other", "other-n", None, None)
            .unwrap();
    }

    #[tokio::test]
    async fn a_late_exclusive_import_can_have_an_earlier_native_admission_than_another_receipt() {
        let registry = Registry::default();
        registry.enable(2).unwrap();
        registry
            .register(&ready_engine(), "fast", "fast-n", None, None)
            .unwrap();
        registry.installed(7, "fast", "fast-n", 9).unwrap();
        registry.receive(receipt("fast", "fast-n", 9)).unwrap();
        registry.next().await.unwrap();
        let claim = imported_claim(5);
        let ticket = registry
            .register(&ready_engine(), "imported", "slow-n", Some(&claim), None)
            .unwrap();
        let mut proof = receipt("imported", "slow-n", 5);
        proof.claim = Some(claim);
        assert!(registry.receive(proof).unwrap());
        assert_eq!(
            ticket
                .wait(Duration::from_secs(1))
                .await
                .unwrap()
                .admission_id,
            5
        );
    }

    #[test]
    fn certificates_require_a_known_admission_exact_rank_roster_and_incarnation() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        registry.register(&engine(), "r", "n", None, None).unwrap();
        assert!(registry.receive(receipt("r", "n", 1)).is_err());
        registry.installed(7, "r", "n", 1).unwrap();
        let mut wrong = receipt("r", "n", 1);
        wrong.observer_id = "old-incarnation".into();
        assert!(registry.receive(wrong).is_err());
        let mut wrong = receipt("r", "n", 1);
        wrong.replica_ranks = vec![0];
        assert!(registry.receive(wrong).is_err());
        let mut wrong = receipt("r", "n", 1);
        wrong.remaining.transfers = 1;
        assert!(registry.receive(wrong).is_err());
        assert!(registry.receive(receipt("r", "n", 1)).unwrap());
    }

    #[tokio::test]
    async fn completed_executor_hello_cannot_recreate_an_already_consumed_retirement_ticket() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        let claim = imported_claim(7);
        let mut notice = ts_wire::ReadyNotice {
            kind: "RetirementEnrolled".into(),
            claim: claim.clone(),
            reply_route: "route".into(),
            prefix_end_seq: 1,
            migration: None,
            producer_engine_index: Some(7),
            retirement_nonce: Some("n".into()),
        };
        registry.observe_ready(&ready_engine(), &notice).unwrap();
        let ticket = registry
            .observe_executor(&ready_engine(), &claim, "n")
            .unwrap();
        let mut proof = receipt("imported", "n", 7);
        proof.claim = Some(claim);
        registry.receive(proof).unwrap();
        ticket.wait(Duration::from_secs(1)).await.unwrap();
        registry.next().await.unwrap();
        notice.kind = "ExecutorHello".into();
        registry.observe_ready(&ready_engine(), &notice).unwrap();
        assert!(registry.register(&ready_engine(), "new", "new-n", None, None).is_ok(),
            "a late executor hello must not retain a second ticket for an already retired admission");
    }

    #[test]
    fn executor_hello_without_a_native_enrollment_cannot_invent_a_retirement_owner() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        let notice = ts_wire::ReadyNotice {
            kind: "ExecutorHello".into(),
            claim: imported_claim(7),
            reply_route: "route".into(),
            prefix_end_seq: 1,
            migration: None,
            producer_engine_index: Some(7),
            retirement_nonce: Some("n".into()),
        };
        assert!(
            registry.observe_ready(&ready_engine(), &notice).is_err(),
            "the requested native receipt path requires positive ordered enrollment before hello"
        );
        assert!(registry
            .register(&ready_engine(), "new", "new-n", None, None)
            .is_ok());
    }

    fn local_claim(admission: u64) -> ReadyClaim {
        let mut claim = imported_claim(admission);
        claim.rid = "local".into();
        claim.landing_id = claim.executor_id.clone();
        claim.residency_id = admission;
        claim
    }

    fn local_notice(kind: &str, claim: ReadyClaim, nonce: &str) -> ts_wire::ReadyNotice {
        ts_wire::ReadyNotice {
            kind: kind.into(),
            claim,
            reply_route: "route".into(),
            prefix_end_seq: 1,
            migration: None,
            producer_engine_index: Some(7),
            retirement_nonce: Some(nonce.into()),
        }
    }

    #[tokio::test]
    async fn local_executor_hello_before_claim_confirmation_uses_the_installed_ticket() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        let ticket = registry
            .register(&ready_engine(), "local", "n", None, None)
            .unwrap();
        registry.installed(7, "local", "n", 7).unwrap();
        let claim = local_claim(7);
        let hello = local_notice("ExecutorHello", claim.clone(), "n");
        assert!(registry.observe_ready(&ready_engine(), &hello).unwrap());
        assert!(registry.observe_ready(&ready_engine(), &hello).unwrap());
        let executor = registry
            .observe_executor(&ready_engine(), &claim, "n")
            .unwrap();
        assert!(matches!(
            executor.wait(Duration::ZERO).await,
            Err(Error::RetirementTimeout { .. })
        ));
        assert!(registry
            .observe_ready(
                &ready_engine(),
                &local_notice("ClaimConfirmed", claim.clone(), "n")
            )
            .unwrap());
        let mut proof = receipt("local", "n", 7);
        proof.claim = Some(claim);
        assert!(registry.receive(proof.clone()).unwrap());
        assert_eq!(ticket.wait(Duration::from_secs(1)).await.unwrap(), proof);
        assert_eq!(executor.wait(Duration::from_secs(1)).await.unwrap(), proof);
        assert_eq!(registry.next().await.unwrap(), proof);
        registry
            .register(&ready_engine(), "next", "next-n", None, None)
            .unwrap();
    }

    #[tokio::test]
    async fn local_hello_cannot_replace_positive_admission_or_change_the_reservation() {
        let registry = Registry::default();
        registry.enable(1).unwrap();
        let ticket = registry
            .register(&ready_engine(), "local", "n", None, None)
            .unwrap();
        let claim = local_claim(7);
        assert!(registry
            .observe_ready(
                &ready_engine(),
                &local_notice("ExecutorHello", claim.clone(), "n")
            )
            .is_err());
        registry.installed(7, "local", "n", 7).unwrap();
        let mut wrong = claim.clone();
        wrong.reservation_id = 8;
        assert!(registry
            .observe_ready(&ready_engine(), &local_notice("ExecutorHello", wrong, "n"))
            .is_err());
        assert!(matches!(
            ticket.wait(Duration::ZERO).await,
            Err(Error::RetirementTimeout { .. })
        ));
    }

    #[tokio::test]
    async fn retired_local_notices_cannot_disturb_a_reused_rid() {
        for reuse_nonce in [false, true] {
            let registry = Registry::default();
            registry.enable(1).unwrap();
            registry
                .register(&ready_engine(), "local", "old-n", None, None)
                .unwrap();
            registry.installed(7, "local", "old-n", 7).unwrap();
            let old_claim = local_claim(7);
            let old_notice = local_notice("ClaimConfirmed", old_claim.clone(), "old-n");
            assert!(registry
                .observe_ready(&ready_engine(), &old_notice)
                .unwrap());
            let mut proof = receipt("local", "old-n", 7);
            proof.claim = Some(old_claim.clone());
            assert!(registry.receive(proof).unwrap());
            registry.next().await.unwrap();

            let nonce = if reuse_nonce { "old-n" } else { "new-n" };
            let ticket = registry
                .register(&ready_engine(), "local", nonce, None, None)
                .unwrap();
            registry.installed(7, "local", nonce, 8).unwrap();
            assert!(!registry
                .observe_ready(&ready_engine(), &old_notice)
                .unwrap());
            assert!(!registry
                .observe_ready(
                    &ready_engine(),
                    &local_notice("ExecutorHello", old_claim, "old-n")
                )
                .unwrap());
            assert!(matches!(
                ticket.wait(Duration::ZERO).await,
                Err(Error::RetirementTimeout { .. })
            ));
            let mut claim = local_claim(8);
            claim.request_generation += 1;
            assert!(registry
                .observe_ready(
                    &ready_engine(),
                    &local_notice("ClaimConfirmed", claim.clone(), nonce)
                )
                .unwrap());
            let mut proof = receipt("local", nonce, 8);
            proof.claim = Some(claim);
            assert!(registry.receive(proof.clone()).unwrap());
            assert_eq!(ticket.wait(Duration::from_secs(1)).await.unwrap(), proof);
        }
    }
}
