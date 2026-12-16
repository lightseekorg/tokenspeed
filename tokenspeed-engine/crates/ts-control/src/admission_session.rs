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

//! Bounded immutable admission identities shared by ordinary Add and Ready.

use std::collections::BTreeMap;
use ts_wire::{AdmissionSealRequest, StrOrList, TokenizedGenerateReqInput};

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

pub(crate) struct ObservedSession {
    pub(crate) rid: String,
    pub(crate) generation: u64,
}

struct InputIdentity<'a> {
    rid: &'a str,
    generation: u64,
    nonce: Option<&'a str>,
    deadline: u64,
}

/// CPU identity metadata only; entries never own a slot, cache page, or DMA permit.
pub struct SessionBook {
    max_requests: usize,
    max_bytes: usize,
    max_lifetime_ms: u64,
    retained_bytes: usize,
    clock_floor_ms: u64,
    sessions: BTreeMap<Key, Session>,
}

impl SessionBook {
    /// Construct CPU-only history with explicit positive count, payload-byte,
    /// and maximum remaining lifetime bounds. Invalid bounds are rejected.
    pub fn new(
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

    pub(crate) fn advance_clock(&mut self, agreed_now_ms: u64) -> Result<(), String> {
        if agreed_now_ms == 0 || agreed_now_ms < self.clock_floor_ms {
            return Err("admission session clock is missing or moved backwards".into());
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

    fn input_identity(
        input: &TokenizedGenerateReqInput,
    ) -> Result<Option<InputIdentity<'_>>, String> {
        if let Some(scope) = &input.admission_session {
            if !scope.is_valid()
                || !matches!(input.rid.as_ref(), Some(StrOrList::One(rid)) if rid == &scope.rid)
                || input.retirement_nonce.as_deref() != Some(scope.retirement_nonce.as_str())
                || input
                    .ready_generation
                    .is_some_and(|value| value != scope.request_generation)
                || input
                    .ready_deadline_unix_ms
                    .is_some_and(|value| value != scope.deadline_unix_ms)
                || input.ready_generation.is_some() != input.ready_deadline_unix_ms.is_some()
            {
                return Err(
                    "ordinary admission session disagrees with its request identity".into(),
                );
            }
            return Ok(Some(InputIdentity {
                rid: &scope.rid,
                generation: scope.request_generation,
                nonce: Some(&scope.retirement_nonce),
                deadline: scope.deadline_unix_ms,
            }));
        }
        match (
            &input.rid,
            input.ready_generation,
            input.ready_deadline_unix_ms,
        ) {
            (Some(StrOrList::One(rid)), Some(generation), Some(deadline)) => {
                Ok(Some(InputIdentity {
                    rid,
                    generation,
                    nonce: input.retirement_nonce.as_deref(),
                    deadline,
                }))
            }
            (_, None, None) => Ok(None),
            _ => Err("native admission session is missing its original identity".into()),
        }
    }

    /// Capture identity before ingress can refuse, register, or allocate the request.
    pub(crate) fn observe_request(
        &mut self,
        input: &TokenizedGenerateReqInput,
    ) -> Result<Option<ObservedSession>, String> {
        let Some(identity) = Self::input_identity(input)? else {
            // Removing session fields must not bypass retained closure/history.
            // The book is ordered by RID then generation: an unscoped client
            // needs one bounded lookup, not a scan of every retained request.
            let retained = |rid: &str| {
                self.sessions
                    .range((rid.to_owned(), 0)..)
                    .next()
                    .is_some_and(|((previous, _), _)| previous == rid)
            };
            let conflict = match &input.rid {
                Some(StrOrList::One(rid)) => retained(rid),
                Some(StrOrList::Many(rids)) => rids.iter().any(|rid| retained(rid)),
                None => false,
            };
            if conflict {
                return Err("a retained admission session requires its complete identity".into());
            }
            return Ok(None);
        };
        self.observe_input(
            identity.rid,
            identity.generation,
            identity.nonce,
            identity.deadline,
            self.clock_floor_ms,
        )?;
        Ok(Some(ObservedSession {
            rid: identity.rid.to_owned(),
            generation: identity.generation,
        }))
    }

    pub(crate) fn mark_request_admitted(
        &mut self,
        input: &TokenizedGenerateReqInput,
        admission: u64,
    ) -> Result<(), String> {
        let identity =
            Self::input_identity(input)?.ok_or("native admission has no session identity")?;
        self.mark_admitted(identity.rid, identity.generation, admission)
    }

    pub(crate) fn observe_ingress_clock(
        &mut self,
        ranks: &mut crate::event_loop::Ranks,
    ) -> Result<u64, crate::event_loop::LoopError> {
        use crate::event_loop::LoopError;
        let observed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| LoopError::Control(error.to_string()))?
            .as_millis();
        let observed = u64::try_from(observed)
            .map_err(|_| LoopError::Control("admission timestamp exceeds u64".into()))?;
        let bytes = ranks
            .mesh
            .broadcast(&ranks.replica, 0, observed.to_le_bytes().to_vec())?;
        let now = u64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| LoopError::Control("invalid admission clock".into()))?,
        );
        self.advance_clock(now).map_err(LoopError::Control)?;
        Ok(self.clock_floor_ms)
    }

    pub(crate) fn seal_current(
        &mut self,
        request: &AdmissionSealRequest,
    ) -> Result<SealPlan, String> {
        self.seal(request, self.clock_floor_ms)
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
    use ts_wire::RequestAdmissionSession;
    use ts_wire::{AdmissionSealRequest, StrOrList, TokenizedGenerateReqInput};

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

    fn prefill_input() -> TokenizedGenerateReqInput {
        let mut input = TokenizedGenerateReqInput::new("r", Default::default());
        let scope = RequestAdmissionSession {
            retirement_nonce: "nonce:prefill".into(),
            ..session()
        };
        input.retirement_nonce = Some(scope.retirement_nonce.clone());
        input.admission_session = Some(scope);
        input
    }

    #[test]
    fn ordinary_prefill_identity_closes_without_a_ready_generation() {
        let mut book = SessionBook::new(4, 1024, 1000).unwrap();
        book.advance_clock(100).unwrap();
        let input = prefill_input();
        assert!(input.ready_generation.is_none());
        assert!(book.observe_request(&input).unwrap().is_some());
        let scope = input.admission_session.clone().unwrap();
        assert_eq!(
            book.seal_current(&seal(scope)).unwrap().native_admission_id,
            None
        );
        assert!(book.observe_request(&input).is_err());
        let mut stripped = input.clone();
        stripped.admission_session = None;
        assert!(book.observe_request(&stripped).is_err());
        stripped.retirement_nonce = None;
        assert!(book.observe_request(&stripped).is_err());
        let mut next = input;
        next.admission_session.as_mut().unwrap().request_generation += 1;
        assert!(book.observe_request(&next).unwrap().is_some());
    }

    #[test]
    fn ordinary_prefill_rejects_mismatched_outer_identity_before_admission() {
        let mut book = SessionBook::new(8, 4096, 1000).unwrap();
        book.advance_clock(100).unwrap();
        for case in 0..5 {
            let mut input = prefill_input();
            match case {
                0 => input.rid = Some(StrOrList::One("wrong".into())),
                1 => input.retirement_nonce = Some("wrong".into()),
                2 => {
                    input.ready_generation = Some(38);
                    input.ready_deadline_unix_ms = Some(1000);
                }
                3 => {
                    input.ready_generation = Some(37);
                    input.ready_deadline_unix_ms = Some(1001);
                }
                4 => input.ready_generation = Some(37),
                _ => unreachable!(),
            }
            assert!(book.observe_request(&input).is_err(), "mismatch {case}");
        }
    }

    #[test]
    fn ordinary_prefill_real_history_never_becomes_no_allocation() {
        let mut book = SessionBook::new(4, 1024, 1000).unwrap();
        book.advance_clock(100).unwrap();
        let input = prefill_input();
        let identity = book.observe_request(&input).unwrap().unwrap();
        book.mark_admitted(&identity.rid, identity.generation, 17)
            .unwrap();
        let plan = book
            .seal_current(&seal(input.admission_session.unwrap()))
            .unwrap();
        assert_eq!(plan.native_admission_id, Some(17));
    }

    #[test]
    fn a_clock_rollback_is_explicit_and_cannot_reopen_retained_metadata() {
        let mut book = SessionBook::new(4, 1024, 1000).unwrap();
        book.advance_clock(100).unwrap();
        let scope = prefill_input().admission_session.unwrap();
        book.seal_current(&seal(scope)).unwrap();
        assert!(book.advance_clock(99).is_err());
        assert!(book.is_closed("r", 37));
        book.advance_clock(101).unwrap();
        assert!(book.observe_request(&prefill_input()).is_err());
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
