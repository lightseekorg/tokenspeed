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

//! Bounded immutable identities for closing a Ready admission session.

use std::collections::BTreeMap;
use ts_wire::AdmissionSealRequest;

/// Retain closure metadata for the independent, fixed two-second retirement tail.
pub(crate) const RETIREMENT_TAIL_MS: u64 = 2000;

type Key = (String, u64);

struct Session {
    retirement_nonce: Option<String>,
    deadline_unix_ms: u64,
    expires_at_unix_ms: u64,
    native_admission_id: Option<u64>,
    closed_at_unix_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct SealPlan {
    pub request: AdmissionSealRequest,
    pub native_admission_id: Option<u64>,
    pub closed_at_unix_ms: u64,
}

/// CPU identity metadata only; entries never own a slot, cache page, or DMA permit.
pub(crate) struct SessionBook {
    max_requests: usize,
    max_bytes: usize,
    max_lifetime_ms: u64,
    retained_bytes: usize,
    clock_floor_ms: u64,
    sessions: BTreeMap<Key, Session>,
}

impl SessionBook {
    pub(crate) fn new(
        max_requests: usize,
        max_bytes: usize,
        max_lifetime_ms: u64,
    ) -> Result<Self, String> {
        if max_requests == 0 || max_bytes == 0 || max_lifetime_ms == 0 {
            return Err("admission sessions require explicit positive bounds".into());
        }
        Ok(Self {
            max_requests,
            max_bytes,
            max_lifetime_ms,
            retained_bytes: 0,
            clock_floor_ms: 0,
            sessions: BTreeMap::new(),
        })
    }

    fn advance_clock(&mut self, agreed_now_ms: u64) -> Result<(), String> {
        if agreed_now_ms == 0 {
            return Err("admission session clock is missing".into());
        }
        // The caller supplies the replica leader's agreed clock. A rollback must
        // not reopen a session whose deadline already passed on this process.
        self.clock_floor_ms = self.clock_floor_ms.max(agreed_now_ms);
        let mut bytes = self.retained_bytes;
        self.sessions.retain(|(rid, _), session| {
            if session.expires_at_unix_ms > self.clock_floor_ms {
                return true;
            }
            bytes -= rid.len() + session.retirement_nonce.as_ref().map_or(0, String::len);
            false
        });
        self.retained_bytes = bytes;
        Ok(())
    }

    fn validate_deadline(&self, deadline_unix_ms: u64) -> Result<u64, String> {
        let expiry = deadline_unix_ms
            .checked_add(RETIREMENT_TAIL_MS)
            .ok_or("admission session retirement tail exceeds u64")?;
        let latest = self
            .clock_floor_ms
            .checked_add(self.max_lifetime_ms)
            .ok_or("admission session lifetime exceeds u64")?;
        if deadline_unix_ms == 0 || deadline_unix_ms > latest {
            return Err("Decode Ready deadline expired or exceeds the configured limit".into());
        }
        Ok(expiry)
    }

    fn retain_identity(
        &mut self,
        rid: &str,
        generation: u64,
        nonce: Option<&str>,
        deadline_unix_ms: u64,
        expiry: u64,
    ) -> Result<&mut Session, String> {
        if rid.is_empty() || generation == 0 || nonce.is_some_and(|n| n.is_empty() || n.len() > 128)
        {
            return Err("invalid admission session identity".into());
        }
        let key = (rid.to_owned(), generation);
        if let Some(existing) = self.sessions.get(&key) {
            if existing.deadline_unix_ms != deadline_unix_ms {
                return Err("admission session changed its original deadline".into());
            }
            match (&existing.retirement_nonce, nonce) {
                (Some(previous), Some(nonce)) if previous == nonce => {}
                (None, None) => {}
                (None, Some(_)) if existing.native_admission_id.is_none() => {}
                _ => return Err("admission session changed its retirement nonce".into()),
            }
            let extra = if existing.retirement_nonce.is_none() {
                nonce.map_or(0, str::len)
            } else {
                0
            };
            let total = self
                .retained_bytes
                .checked_add(extra)
                .ok_or("session byte count overflow")?;
            if total > self.max_bytes {
                return Err("native admission session bytes are full".into());
            }
            let existing = self
                .sessions
                .get_mut(&key)
                .expect("validated retained identity");
            if existing.retirement_nonce.is_none() {
                existing.retirement_nonce = nonce.map(str::to_owned);
            }
            self.retained_bytes = total;
            return Ok(existing);
        }
        let payload = rid
            .len()
            .checked_add(nonce.map_or(0, str::len))
            .ok_or("session byte count overflow")?;
        let total = self
            .retained_bytes
            .checked_add(payload)
            .ok_or("session byte count overflow")?;
        if self.sessions.len() >= self.max_requests || total > self.max_bytes {
            return Err("native admission session capacity is full".into());
        }
        self.retained_bytes = total;
        Ok(self.sessions.entry(key).or_insert(Session {
            retirement_nonce: nonce.map(str::to_owned),
            deadline_unix_ms,
            expires_at_unix_ms: expiry,
            native_admission_id: None,
            closed_at_unix_ms: None,
        }))
    }

    pub(crate) fn observe_input(
        &mut self,
        rid: &str,
        generation: u64,
        nonce: Option<&str>,
        deadline_unix_ms: u64,
        agreed_now_ms: u64,
    ) -> Result<(), String> {
        self.advance_clock(agreed_now_ms)?;
        let expiry = self.validate_deadline(deadline_unix_ms)?;
        if deadline_unix_ms <= self.clock_floor_ms {
            return Err("Decode Ready deadline expired or exceeds the configured limit".into());
        }
        if self.is_closed(rid, generation) {
            return Err("native admission session is permanently closed".into());
        }
        self.retain_identity(rid, generation, nonce, deadline_unix_ms, expiry)?;
        Ok(())
    }

    pub(crate) fn mark_admitted(
        &mut self,
        rid: &str,
        generation: u64,
        admission: u64,
    ) -> Result<(), String> {
        if admission == 0 {
            return Err("an installed native admission must be positive".into());
        }
        let session = self
            .sessions
            .get_mut(&(rid.to_owned(), generation))
            .ok_or("native admission has no observed session")?;
        if session.closed_at_unix_ms.is_some() {
            return Err("a closed session cannot acquire another admission".into());
        }
        // A rejected preparation may retry under a later query. One real
        // admission is enough to forbid NotSubmitted forever in this session;
        // the ordinary tracker separately owns every physical attempt.
        session.native_admission_id.get_or_insert(admission);
        Ok(())
    }

    pub(crate) fn seal(
        &mut self,
        request: &AdmissionSealRequest,
        agreed_now_ms: u64,
    ) -> Result<SealPlan, String> {
        if request.seal_id.is_empty() || request.seal_id.len() > 128 || !request.session.is_valid()
        {
            return Err("invalid admission seal request".into());
        }
        self.advance_clock(agreed_now_ms)?;
        let scope = &request.session;
        let expiry = self.validate_deadline(scope.deadline_unix_ms)?;
        if expiry <= self.clock_floor_ms {
            return Err("admission session history has expired".into());
        }
        let closed_now = self.clock_floor_ms;
        let session = self.retain_identity(
            &scope.rid,
            scope.request_generation,
            Some(&scope.retirement_nonce),
            scope.deadline_unix_ms,
            expiry,
        )?;
        let closed = *session.closed_at_unix_ms.get_or_insert(closed_now);
        Ok(SealPlan {
            request: request.clone(),
            native_admission_id: session.native_admission_id,
            closed_at_unix_ms: closed,
        })
    }

    pub(crate) fn is_closed(&self, rid: &str, generation: u64) -> bool {
        self.sessions
            .get(&(rid.to_owned(), generation))
            .is_some_and(|s| s.closed_at_unix_ms.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ts_wire::AdmissionSealRequest;
    use ts_wire::RequestAdmissionSession;

    fn session() -> RequestAdmissionSession {
        RequestAdmissionSession {
            rid: "r".into(),
            request_generation: 37,
            retirement_nonce: "nonce:decode".into(),
            deadline_unix_ms: 1000,
        }
    }
    fn seal(session: RequestAdmissionSession) -> AdmissionSealRequest {
        AdmissionSealRequest {
            seal_id: "seal".into(),
            session,
        }
    }
    fn observe(
        book: &mut SessionBook,
        s: &RequestAdmissionSession,
        now: u64,
    ) -> Result<(), String> {
        book.observe_input(
            &s.rid,
            s.request_generation,
            Some(&s.retirement_nonce),
            s.deadline_unix_ms,
            now,
        )
    }

    #[test]
    fn a_seal_closes_a_never_submitted_session_and_all_later_inputs() {
        let mut book = SessionBook::new(2, 1024, 1000).unwrap();
        let plan = book.seal(&seal(session()), 100).unwrap();
        assert_eq!(plan.native_admission_id, None);
        assert!(book.is_closed("r", 37));
        assert!(observe(&mut book, &session(), 101).is_err());
        assert!(book.observe_input("r", 37, None, 1000, 101).is_err());
    }

    #[test]
    fn retrying_a_retired_preparation_keeps_actual_admission_history() {
        let mut book = SessionBook::new(2, 1024, 1000).unwrap();
        observe(&mut book, &session(), 100).unwrap();
        book.mark_admitted("r", 37, 7).unwrap();
        // A rejected grammar preparation can be attempted again by a later query.
        // Every physical attempt is still retired by the ordinary native tracker.
        book.mark_admitted("r", 37, 8).unwrap();
        assert_eq!(
            book.seal(&seal(session()), 200)
                .unwrap()
                .native_admission_id,
            Some(7)
        );
        assert!(book.mark_admitted("r", 37, 9).is_err());
    }

    #[test]
    fn a_real_admission_cannot_be_relabelled_as_no_submission() {
        let mut book = SessionBook::new(2, 1024, 1000).unwrap();
        observe(&mut book, &session(), 100).unwrap();
        book.mark_admitted("r", 37, 7).unwrap();
        assert_eq!(
            book.seal(&seal(session()), 200)
                .unwrap()
                .native_admission_id,
            Some(7)
        );
        assert!(book.mark_admitted("r", 37, 8).is_err());
    }

    #[test]
    fn a_sealed_generation_does_not_alias_a_new_generation_or_nonce() {
        let mut book = SessionBook::new(3, 1024, 1000).unwrap();
        book.seal(&seal(session()), 100).unwrap();
        let next = RequestAdmissionSession {
            request_generation: 38,
            retirement_nonce: "next".into(),
            ..session()
        };
        observe(&mut book, &next, 101).unwrap();
        assert!(!book.is_closed("r", 38));
        let wrong = RequestAdmissionSession {
            retirement_nonce: "different".into(),
            ..session()
        };
        assert!(book.seal(&seal(wrong), 101).is_err());
        let changed = RequestAdmissionSession {
            deadline_unix_ms: 1001,
            ..session()
        };
        assert!(book.seal(&seal(changed), 101).is_err());
    }

    #[test]
    fn repeated_seals_preserve_the_original_closure_and_actual_admission() {
        let mut book = SessionBook::new(2, 1024, 1000).unwrap();
        let first = book.seal(&seal(session()), 100).unwrap();
        let mut repeated = seal(session());
        repeated.seal_id = "second-exchange".into();
        let second = book.seal(&repeated, 200).unwrap();
        assert_eq!(second.closed_at_unix_ms, first.closed_at_unix_ms);
        assert_eq!(second.native_admission_id, first.native_admission_id);
        assert!(observe(&mut book, &session(), 201).is_err());
    }

    #[test]
    fn full_storage_never_evicts_a_live_closure_to_admit_another_session() {
        let mut book = SessionBook::new(1, 1024, 1000).unwrap();
        book.seal(&seal(session()), 100).unwrap();
        let next = RequestAdmissionSession {
            rid: "next".into(),
            ..session()
        };
        assert!(observe(&mut book, &next, 101).is_err());
        assert!(book.is_closed("r", 37));
        let fresh = RequestAdmissionSession {
            rid: "fresh".into(),
            deadline_unix_ms: 4000,
            ..session()
        };
        observe(&mut book, &fresh, 3001).unwrap();
        assert!(
            observe(&mut book, &session(), 102).is_err(),
            "clock rollback cannot reopen an expired session"
        );
        assert!(
            book.seal(&seal(session()), 102).is_err(),
            "an expired history cannot invent a no-admission proof"
        );
    }

    #[test]
    fn retained_payload_and_count_limits_fail_before_mutating_another_identity() {
        assert!(SessionBook::new(0, 1024, 1000).is_err());
        assert!(SessionBook::new(1, 0, 1000).is_err());
        let mut book = SessionBook::new(2, 32, 1000).unwrap();
        observe(&mut book, &session(), 100).unwrap();
        let oversized = RequestAdmissionSession {
            rid: "long".repeat(20),
            ..session()
        };
        assert!(observe(&mut book, &oversized, 101).is_err());
        assert_eq!(
            book.seal(&seal(session()), 102)
                .unwrap()
                .native_admission_id,
            None
        );
    }

    #[test]
    fn an_unticketed_older_request_is_still_an_actual_native_owner() {
        let mut book = SessionBook::new(2, 1024, 1000).unwrap();
        book.observe_input("r", 37, None, 1000, 100).unwrap();
        book.mark_admitted("r", 37, 7).unwrap();
        assert!(
            book.seal(&seal(session()), 101).is_err(),
            "a different nonce cannot claim absence of that owner"
        );
        assert!(book.mark_admitted("missing", 37, 7).is_err());
    }

    #[test]
    fn expired_overlong_or_overflowing_deadlines_cannot_create_a_proof() {
        let mut book = SessionBook::new(2, 1024, 1000).unwrap();
        let past = RequestAdmissionSession {
            deadline_unix_ms: 100,
            ..session()
        };
        assert!(observe(&mut book, &past, 100).is_err());
        let long = RequestAdmissionSession {
            deadline_unix_ms: 1101,
            ..session()
        };
        assert!(observe(&mut book, &long, 100).is_err());
        let overflow = RequestAdmissionSession {
            deadline_unix_ms: u64::MAX,
            ..session()
        };
        assert!(book.seal(&seal(overflow), u64::MAX - 10).is_err());
        assert!(book.mark_admitted("r", 37, 0).is_err());
    }
}
