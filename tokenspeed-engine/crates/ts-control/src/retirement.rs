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

//! Admission identities retained independently of output completion.

/// A native admission, including preparations that never entered the data plane.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Enrollment {
    pub rid: String,
    pub admission: u64,
    pub retirement_nonce: Option<String>,
    pub claim: Option<ts_wire::ReadyClaim>,
}

/// The internal proof is also used for an unselected preparation with no frontend ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeRetirement {
    pub enrollment: Enrollment,
    pub observer_id: String,
    pub replica_ranks: Vec<u32>,
    pub outcome: String,
    pub remaining: ts_wire::RetirementResources,
    pub observed_at_unix_ms: u64,
}

impl NativeRetirement {
    /// The preparation protocol reuses the physical native proof without a frontend nonce.
    pub(crate) fn resource_proof(&self) -> ts_wire::InternalResourceProof {
        ts_wire::InternalResourceProof {
            rid: self.enrollment.rid.clone(),
            admission_id: self.enrollment.admission,
            observer_id: self.observer_id.clone(),
            replica_ranks: self.replica_ranks.clone(),
            outcome: self.outcome.clone(),
            remaining: self.remaining,
            claim: self.enrollment.claim.clone(),
            observed_at_unix_ms: self.observed_at_unix_ms,
        }
    }
}

use crate::event_loop::DataPlaneError;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::mpsc,
    time::Instant,
};

pub(crate) type Key = (String, u64);

pub(crate) struct Pending {
    pub enrollment: Enrollment,
    pub registered: bool,
    pub release_complete: bool,
    pub outcome: String,
    pub pending_since: Option<Instant>,
    pub diagnostic_at: Option<Instant>,
}

struct Release {
    keys: Vec<Key>,
    completion: mpsc::Receiver<Result<(), String>>,
    replay_retirement: Option<u64>,
    python_released: bool,
}

pub(crate) struct ReleasePlan {
    pub data_plane: Vec<Key>,
    pub native_only: Vec<Key>,
}

/// This registry holds identity and actual release completions, never device memory.
#[derive(Default)]
pub(crate) struct Tracker {
    entries: BTreeMap<Key, Pending>,
    releases: Vec<Release>,
}

impl Tracker {
    pub(crate) fn physical_release_pending(&self) -> bool {
        self.entries
            .values()
            .any(|pending| pending.registered && !pending.release_complete)
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub(crate) fn contains_rid(&self, rid: &str) -> bool {
        self.entries.keys().any(|(id, _)| id == rid)
    }
    pub(crate) fn entries(&self) -> &BTreeMap<Key, Pending> {
        &self.entries
    }
    pub(crate) fn entries_mut(&mut self) -> &mut BTreeMap<Key, Pending> {
        &mut self.entries
    }

    pub(crate) fn enroll(
        &mut self,
        enrollment: Enrollment,
        registered: bool,
    ) -> Result<(), String> {
        if enrollment.rid.is_empty()
            || enrollment.admission == 0
            || enrollment
                .retirement_nonce
                .as_ref()
                .is_some_and(|nonce| nonce.is_empty() || nonce.len() > 128)
        {
            return Err(
                "native retirement requires a positive admission and a bounded nonce".into(),
            );
        }
        let key = (enrollment.rid.clone(), enrollment.admission);
        if let Some(pending) = self.entries.get_mut(&key) {
            if (pending.enrollment.retirement_nonce.is_some()
                && enrollment.retirement_nonce.is_some()
                && pending.enrollment.retirement_nonce != enrollment.retirement_nonce)
                || (pending.enrollment.claim.is_some()
                    && enrollment.claim.is_some()
                    && pending.enrollment.claim != enrollment.claim)
            {
                return Err("native retirement enrollment changed its immutable identity".into());
            }
            if enrollment.retirement_nonce.is_some() {
                pending.enrollment.retirement_nonce = enrollment.retirement_nonce;
            }
            if enrollment.claim.is_some() {
                pending.enrollment.claim = enrollment.claim;
            }
            if registered && !pending.registered {
                pending.registered = true;
                pending.release_complete = false;
                pending.outcome = "completed".into();
            }
            return Ok(());
        }
        if self.contains_rid(&enrollment.rid) {
            return Err("request id still has an unretired native admission".into());
        }
        self.entries.insert(
            key,
            Pending {
                enrollment,
                registered,
                release_complete: !registered,
                outcome: if registered { "completed" } else { "cancelled" }.into(),
                pending_since: None,
                diagnostic_at: None,
            },
        );
        Ok(())
    }

    pub(crate) fn ended(&mut self, enrollment: Enrollment, outcome: String) -> Result<(), String> {
        let key = (enrollment.rid.clone(), enrollment.admission);
        // Refusals can have an allocated identity without ever installing a native
        // request. They resolve their admission ticket with Err, never Retired.
        if !self.entries.contains_key(&key) {
            return Ok(());
        }
        self.enroll(enrollment, false)?;
        self.entries.get_mut(&key).expect("enrolled").outcome = outcome;
        Ok(())
    }

    pub(crate) fn bind_claim(
        &mut self,
        rid: &str,
        claim: ts_wire::ReadyClaim,
    ) -> Result<(), String> {
        let Some(pending) = self
            .entries
            .values_mut()
            .find(|pending| pending.enrollment.rid == rid)
        else {
            return Err("a retiring Ready residency has no enrolled native admission".into());
        };
        if pending
            .enrollment
            .claim
            .as_ref()
            .is_some_and(|old| old != &claim)
        {
            return Err("native retirement changed its Ready claim".into());
        }
        pending.enrollment.claim = Some(claim);
        Ok(())
    }

    /// A native preparation may end before its Python admission was queued.
    /// Its reservation still retires through the ordinary native fences.
    pub(crate) fn plan_releases(&self, rids: &[String]) -> Result<ReleasePlan, String> {
        let mut plan = ReleasePlan {
            data_plane: Vec::new(),
            native_only: Vec::new(),
        };
        let mut seen = BTreeSet::new();
        for rid in rids {
            if !seen.insert(rid) {
                return Err(format!("duplicate request in release batch: {rid}"));
            }
            let (key, pending) = self
                .entries
                .iter()
                .find(|((id, _), _)| id == rid)
                .ok_or_else(|| {
                    format!("released request has no native admission enrollment: {rid}")
                })?;
            if pending.registered {
                plan.data_plane.push(key.clone());
            } else {
                plan.native_only.push(key.clone());
            }
        }
        self.validate_data_plane_releases(&plan.data_plane)?;
        Ok(plan)
    }

    fn validate_data_plane_releases(&self, keys: &[Key]) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        for key in keys {
            if !seen.insert(key) {
                return Err("duplicate native admission in release batch".into());
            }
            let pending = self
                .entries
                .get(key)
                .ok_or_else(|| "data-plane release has no matching native admission".to_owned())?;
            if !pending.registered {
                return Err("unregistered preparation was sent to data-plane release".into());
            }
            if pending.release_complete
                || self
                    .releases
                    .iter()
                    .any(|release| release.keys.contains(key))
            {
                return Err(format!(
                    "native admission already entered data-plane release: {}/{}",
                    key.0, key.1
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn releasing(
        &mut self,
        keys: Vec<Key>,
        completion: mpsc::Receiver<Result<(), String>>,
        replay_retirement: Option<u64>,
    ) -> Result<(), String> {
        self.validate_data_plane_releases(&keys)?;
        self.releases.push(Release {
            keys,
            completion,
            replay_retirement,
            python_released: false,
        });
        Ok(())
    }

    pub(crate) fn poll_releases(
        &mut self,
        replay_completed: Option<u64>,
    ) -> Result<(), DataPlaneError> {
        let releases = std::mem::take(&mut self.releases);
        for mut release in releases {
            let completion = if release.python_released {
                Ok(Ok(()))
            } else {
                release.completion.try_recv()
            };
            match completion {
                Ok(Ok(())) => {
                    release.python_released = true;
                    if release.replay_retirement.is_some_and(|issued| {
                        replay_completed.is_none_or(|completed| completed < issued)
                    }) {
                        self.releases.push(release);
                        continue;
                    }
                    for key in release.keys {
                        self.entries
                            .get_mut(&key)
                            .ok_or_else(|| {
                                DataPlaneError("data-plane release lost its admission owner".into())
                            })?
                            .release_complete = true;
                    }
                }
                Ok(Err(error)) => return Err(DataPlaneError(error)),
                Err(mpsc::TryRecvError::Empty) => self.releases.push(release),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(DataPlaneError(
                        "data-plane release exited without a resource completion".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn retired(&mut self, key: &Key) -> Pending {
        self.entries
            .remove(key)
            .expect("replica agreed the enrolled native admission")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker(registered: bool) -> Tracker {
        let mut tracker = Tracker::default();
        tracker
            .enroll(
                Enrollment {
                    rid: "request".into(),
                    admission: 1,
                    retirement_nonce: Some("attempt".into()),
                    claim: None,
                },
                registered,
            )
            .unwrap();
        tracker
    }

    #[test]
    fn physical_drain_waits_for_the_actual_release_completion_channel() {
        let mut tracker = tracker(true);
        let (send, receive) = mpsc::channel();
        tracker
            .releasing(vec![("request".into(), 1)], receive, None)
            .unwrap();
        tracker.poll_releases(None).unwrap();
        assert!(
            tracker.physical_release_pending(),
            "a local pause must retain the asynchronous cleanup owner"
        );
        send.send(Ok(())).unwrap();
        tracker.poll_releases(None).unwrap();
        assert!(!tracker.physical_release_pending());
        assert!(
            !tracker.is_empty(),
            "physical release alone is not the full request certificate"
        );
    }

    #[test]
    fn a_failed_release_keeps_its_physical_drain_fence() {
        let mut tracker = tracker(true);
        let (send, receive) = mpsc::channel();
        tracker
            .releasing(vec![("request".into(), 1)], receive, None)
            .unwrap();
        send.send(Err("cleanup failed".into())).unwrap();
        assert!(tracker.poll_releases(None).is_err());
        assert!(
            tracker.physical_release_pending(),
            "an error must not permit local GPU memory release"
        );
    }

    #[test]
    fn an_unregistered_preparation_has_no_data_plane_release_owner() {
        assert!(!tracker(false).physical_release_pending());
    }

    #[test]
    fn a_native_only_release_keeps_its_admission_until_the_native_fences_retire() {
        let mut tracker = tracker(false);
        let plan = tracker.plan_releases(&["request".into()]).unwrap();
        assert!(plan.data_plane.is_empty());
        assert_eq!(plan.native_only, [("request".into(), 1)]);
        assert!(tracker.contains_rid("request"));
        assert!(tracker
            .enroll(
                Enrollment {
                    rid: "request".into(),
                    admission: 2,
                    retirement_nonce: None,
                    claim: None
                },
                false
            )
            .is_err());
    }

    #[test]
    fn an_admitted_preparation_uses_the_exact_data_plane_admission() {
        let mut tracker = tracker(false);
        tracker
            .enroll(
                Enrollment {
                    rid: "request".into(),
                    admission: 1,
                    retirement_nonce: None,
                    claim: None,
                },
                true,
            )
            .unwrap();
        let plan = tracker.plan_releases(&["request".into()]).unwrap();
        assert_eq!(plan.data_plane, [("request".into(), 1)]);
        assert!(plan.native_only.is_empty());
        assert!(tracker.physical_release_pending());
    }

    #[test]
    fn one_release_batch_separates_native_preparations_from_python_owners() {
        let mut tracker = tracker(true);
        tracker
            .enroll(
                Enrollment {
                    rid: "preparation".into(),
                    admission: 2,
                    retirement_nonce: None,
                    claim: None,
                },
                false,
            )
            .unwrap();
        let plan = tracker
            .plan_releases(&["preparation".into(), "request".into()])
            .unwrap();
        assert_eq!(plan.data_plane, [("request".into(), 1)]);
        assert_eq!(plan.native_only, [("preparation".into(), 2)]);
    }

    #[test]
    fn unknown_and_duplicate_releases_fail_before_an_owner_is_changed() {
        let tracker = tracker(true);
        assert!(tracker
            .plan_releases(&["request".into(), "unknown".into()])
            .is_err());
        assert!(tracker
            .plan_releases(&["request".into(), "request".into()])
            .is_err());
        assert_eq!(
            tracker
                .plan_releases(&["request".into()])
                .unwrap()
                .data_plane,
            [("request".into(), 1)]
        );
        assert!(tracker.physical_release_pending());
    }

    #[test]
    fn pending_and_completed_physical_releases_cannot_be_queued_again() {
        let mut tracker = tracker(true);
        let plan = tracker.plan_releases(&["request".into()]).unwrap();
        let (send, receive) = mpsc::channel();
        tracker.releasing(plan.data_plane, receive, None).unwrap();
        assert!(tracker.plan_releases(&["request".into()]).is_err());
        send.send(Ok(())).unwrap();
        tracker.poll_releases(None).unwrap();
        assert!(tracker.plan_releases(&["request".into()]).is_err());
        assert!(tracker.contains_rid("request"));
    }

    #[test]
    fn python_release_waits_for_its_replay_fence_without_waiting_for_later_work() {
        let mut tracker = tracker(true);
        let (send, receive) = mpsc::channel();
        tracker
            .releasing(vec![("request".into(), 1)], receive, Some(7))
            .unwrap();
        send.send(Ok(())).unwrap();
        drop(send);
        tracker.poll_releases(Some(6)).unwrap();
        assert!(tracker.physical_release_pending());
        tracker.poll_releases(Some(7)).unwrap();
        assert!(!tracker.physical_release_pending());
        assert!(tracker.entries()[&("request".into(), 1)].release_complete);
    }

    #[test]
    fn a_release_completion_cannot_be_bound_to_another_admission() {
        let mut tracker = tracker(true);
        let (_, receive) = mpsc::channel();
        assert!(tracker
            .releasing(vec![("request".into(), 2)], receive, None)
            .is_err());
        assert_eq!(
            tracker
                .plan_releases(&["request".into()])
                .unwrap()
                .data_plane,
            [("request".into(), 1)]
        );
        assert!(tracker.physical_release_pending());
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct Vote {
    pub enrollment: Enrollment,
    pub outcome: String,
    pub output: bool,
    pub publication_pending: bool,
    pub scheduler: bool,
    pub forward: bool,
    pub transfer: bool,
    pub native_ready: bool,
    pub ready: bool,
    pub release_complete: bool,
}

impl Vote {
    pub fn eligible(&self) -> bool {
        self.release_complete
            && !self.output
            && !self.publication_pending
            && !self.scheduler
            && !self.forward
            && !self.transfer
            && !self.native_ready
            && !self.ready
    }
}
