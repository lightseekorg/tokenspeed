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

//! Bounded history of independently observed source and executor milestones.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use ts_wire::{ReadyClaim, ReadyMigration, ReadyNotice};

use crate::{Error, Result};

const MAX_CLAIMS: usize = 1024;
// Ready control messages also carry opaque routes and request IDs. Bound their
// retained string storage independently of the number of observations.
const MAX_IDENTITY_BYTES: usize = 8 << 20;

#[derive(Default)]
pub(crate) struct MigrationHistory {
    records: HashMap<Arc<ReadyClaim>, ReadyNotice>,
    order: VecDeque<(Arc<ReadyClaim>, usize)>,
    identity_bytes: usize,
}

impl MigrationHistory {
    pub(crate) fn observe(&mut self, notice: &ReadyNotice) {
        if let Some(record) = self.records.get_mut(&notice.claim) {
            if let Err(error) = merge(record, notice) {
                tracing::warn!(%error, "ignoring inconsistent migration observation");
            }
            return;
        }
        let claim = &notice.claim;
        // The map key, envelope and up to six observer IDs may hold copies.
        let bytes = (claim.rid.len()
            + claim.landing_id.len()
            + claim.executor_id.len()
            + claim.claim_id.len())
        .saturating_mul(8)
        .saturating_add(notice.reply_route.len());
        if bytes > MAX_IDENTITY_BYTES {
            return;
        }
        let mut record = ReadyNotice {
            kind: "Migration".to_owned(),
            producer_engine_index: None,
            retirement_nonce: notice.retirement_nonce.clone(),
            claim: claim.clone(),
            reply_route: notice.reply_route.clone(),
            prefix_end_seq: notice.prefix_end_seq,
            migration: Some(ReadyMigration {
                version: 1,
                stages: Vec::new(),
            }),
        };
        if merge(&mut record, notice).is_err() {
            return;
        }
        while self.order.len() >= MAX_CLAIMS || self.identity_bytes + bytes > MAX_IDENTITY_BYTES {
            let (key, size) = self
                .order
                .pop_front()
                .expect("an existing record exceeds the bounds");
            self.records.remove(&key);
            self.identity_bytes -= size;
        }
        let key = Arc::new(claim.clone());
        self.order.push_back((key.clone(), bytes));
        self.records.insert(key, record);
        self.identity_bytes += bytes;
    }

    pub(crate) fn get(&self, claim: &ReadyClaim) -> Option<ReadyNotice> {
        self.records.get(claim).cloned()
    }
}

/// Validate the full delta before updating. A replay cannot change an observed
/// milestone, and a late source release can fill the gap after executor completion.
pub(crate) fn merge(record: &mut ReadyNotice, delta: &ReadyNotice) -> Result<()> {
    if record.claim != delta.claim
        || record.reply_route != delta.reply_route
        || record.prefix_end_seq != delta.prefix_end_seq
        || record.retirement_nonce != delta.retirement_nonce
    {
        return Err(Error::InvalidRequest(
            "conflicting Ready migration route or claim".into(),
        ));
    }
    let stages = &mut record.migration.as_mut().expect("journal record").stages;
    let mut merged = stages.clone();
    for stage in &delta.migration.as_ref().expect("journal record").stages {
        match merged.binary_search_by_key(&stage.version, |s| s.version) {
            Ok(index) if merged[index] != *stage => {
                return Err(Error::InvalidRequest(
                    "conflicting Ready migration milestone".into(),
                ))
            }
            Ok(_) => {}
            Err(index) => merged.insert(index, stage.clone()),
        }
    }
    *stages = merged;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ts_wire::ReadyMigrationStage;

    fn confirmed(generation: u64) -> ReadyNotice {
        ReadyNotice {
            kind: "ClaimConfirmed".into(),
            claim: ReadyClaim {
                rid: "request".into(),
                request_generation: generation,
                landing_id: "source".into(),
                residency_id: 1,
                ready_generation: 1,
                claim_id: "c".into(),
                executor_id: "target".into(),
                reservation_id: 1,
            },
            reply_route: "frontend".into(),
            prefix_end_seq: 1,
            producer_engine_index: Some(0),
            retirement_nonce: None,
            migration: Some(ReadyMigration {
                version: 1,
                stages: vec![ReadyMigrationStage {
                    stage: "ClaimConfirmed".into(),
                    version: 1,
                    observer_id: "source".into(),
                    observed_at_unix_ms: 99,
                    outcome: None,
                    failure_stage: None,
                }],
            }),
        }
    }

    #[test]
    fn bounded_history_evicts_old_claims_and_retains_immutable_replays() {
        let mut history = MigrationHistory::default();
        for generation in 0..MAX_CLAIMS as u64 {
            let event = confirmed(generation);
            history.observe(&event);
            history.observe(&event);
        }
        let first = confirmed(0);
        assert!(history.get(&first.claim).is_some());
        let fresh = confirmed(MAX_CLAIMS as u64);
        history.observe(&fresh);
        assert!(history.get(&first.claim).is_none());
        assert_eq!(
            history.get(&fresh.claim).unwrap().migration,
            fresh.migration
        );
        let mut too_large = confirmed(7000);
        too_large.reply_route = "x".repeat(MAX_IDENTITY_BYTES + 1);
        history.observe(&too_large);
        assert!(history.get(&too_large.claim).is_none());
        assert!(history.get(&fresh.claim).is_some());
    }
}
