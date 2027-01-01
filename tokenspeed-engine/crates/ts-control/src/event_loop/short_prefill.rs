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

//! Optional early prefill window for a sole short prompt on an idle replica.
//! After an early prefill, further early votes wait until the carried ANY
//! deadline passes; the next closed ALL point or release window can vote
//! again. The only local state is the admission or lease just voted for;
//! timing uses the gathered rows.
use super::PrefillDelay;
use std::num::NonZeroU64;

// Both counters may reuse the same numbers. Keep their namespaces distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Candidate {
    Local(NonZeroU64),
    Peer(NonZeroU64),
}

#[derive(Clone, Copy)]
pub(super) struct Policy {
    pub(super) gate: PrefillDelay,
    pub(super) max_early_tokens: i32,
    pub(super) release_window: u64,
}

impl Policy {
    pub(super) fn candidate(
        self,
        scheduler: &ts_scheduler::Scheduler,
        recheck: bool,
    ) -> Option<Candidate> {
        if let Some(id) = scheduler.sole_local_prefill(self.max_early_tokens, recheck) {
            return Some(Candidate::Local(id));
        }
        scheduler
            .sole_peer_prefill(self.max_early_tokens)
            .map(Candidate::Peer)
    }
}

#[derive(Default)]
pub(super) struct Window {
    replica_size: usize,
    empty_any_age: Option<u64>,
    early: bool,
    local: Option<Candidate>,
    // A supplemental prefill resets rounds_since_prefill. Carry the old
    // deadline across that reset, counting the supplemental round itself.
    until_any: Option<u64>,
}

impl Window {
    pub(super) fn new(replica_size: usize) -> Self {
        Self {
            replica_size,
            ..Self::default()
        }
    }

    pub(super) fn due(&self, wants: &[bool]) -> bool {
        self.until_any == Some(0) && wants.iter().any(|&vote| vote)
    }

    pub(super) fn permits(&self, probe: impl FnOnce() -> Option<Candidate>) -> bool {
        self.local.is_some_and(|id| probe() == Some(id))
    }

    pub(super) fn advance(
        &mut self,
        policy: Policy,
        previous_age: u64,
        age: u64,
        rows: &[Vec<i64>],
        candidate: Option<Candidate>,
        normal_open: bool,
    ) {
        let delay = policy.gate;
        self.local = None;
        let was_early = std::mem::take(&mut self.early);
        if age == 0 {
            // A normal prefill already gave every rank a fresh opportunity.
            let until_any = (was_early && rows.iter().any(|r| r[2] > 0))
                .then(|| delay.any_interval - previous_age % delay.any_interval - 1);
            // The carried ANY deadline can expire on the same round that a
            // supplemental prefill resets the age counter. Preserve that
            // empty point so the release window starts at age zero.
            self.empty_any_age =
                (until_any == Some(0) && rows.iter().all(|r| r[4] == 0)).then_some(0);
            self.until_any = until_any;
            return;
        }
        self.until_any = self.until_any.and_then(|n| n.checked_sub(1));
        let offset = age % delay.any_interval;
        if offset == 0 {
            self.empty_any_age = rows.iter().all(|r| r[4] == 0).then_some(age);
            return;
        }
        // A supplemental prefill carries the original ANY deadline through
        // the age reset. If that deadline expires without gathered demand,
        // treat it as an empty ANY point so the release window starts there.
        if self.until_any == Some(0) && rows.iter().all(|r| r[4] == 0) {
            self.empty_any_age = Some(age);
            return;
        }
        if normal_open || self.until_any.is_some() || rows.len() <= self.replica_size {
            return;
        }
        // Don't schedule back-to-back prefill via a saved deadline.
        if delay.single_round && offset == delay.any_interval - 1 {
            return;
        }
        let late = self
            .empty_any_age
            .is_some_and(|empty_age| age.saturating_sub(empty_age) <= policy.release_window);
        if !late && age % delay.attempt_interval != 0 {
            return;
        }
        let mut owner = None;
        let mut votes = 0;
        for r in rows.iter().filter(|r| r[4] != 0) {
            if r[4] < 2 || r[5] != 0 || owner.is_some_and(|id| id != r[4]) {
                return;
            }
            owner = Some(r[4]);
            votes += 1;
        }
        if votes != self.replica_size || !rows.iter().any(|r| r[5] != 0) {
            return;
        }
        self.early = true;
        self.local = candidate;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const POLICY: Policy = Policy {
        gate: PrefillDelay {
            attempt_interval: 4,
            any_interval: 8,
            single_round: false,
        },
        max_early_tokens: 512,
        release_window: 2,
    };
    const DECODING: [i64; 7] = [1, 1, 0, 0, 0, 1, 0];
    const CANDIDATE: [i64; 7] = [0, 0, 0, 0, 2, 0, 0];
    const ID: Option<Candidate> = Some(Candidate::Peer(NonZeroU64::new(42).unwrap()));

    #[test]
    fn local_and_landed_requests_cannot_inherit_each_others_votes() {
        let policy = POLICY;
        let local = Some(Candidate::Local(NonZeroU64::new(42).unwrap()));
        let mut w = Window::new(1);
        let rows = [CANDIDATE.to_vec(), DECODING.to_vec()];
        w.advance(policy, 3, 4, &rows, local, false);
        assert!(w.permits(|| local));
        assert!(!w.permits(|| ID));
        assert!(!w.permits(|| None));
        w.advance(policy, 7, 8, &[vec![0; 7], DECODING.to_vec()], None, false);
        for age in 9..=11 {
            w.advance(policy, age - 1, age, &rows, local, false);
            assert_eq!(w.permits(|| local), age <= 10);
        }
    }

    #[test]
    fn only_the_identical_lease_can_use_a_closed_all_point() {
        for size in [2, 3, 4, 8, 16] {
            let mut rows = vec![DECODING.to_vec(); size];
            rows[1] = CANDIDATE.to_vec();
            for rank in 0..size {
                let mut w = Window::new(1);
                w.advance(
                    POLICY,
                    19,
                    20,
                    &rows,
                    if rank == 1 { ID } else { None },
                    false,
                );
                assert_eq!(w.permits(|| ID), rank == 1);
                assert!(!w.permits(|| NonZeroU64::new(43).map(Candidate::Peer)));
                assert!(!w.permits(|| None));
                assert!(w.early);
            }
        }
    }

    #[test]
    fn competing_work_and_normal_windows_keep_precedence() {
        for (a, b, normal) in [(1, 0, false), (2, 1, false), (2, 2, false), (2, 0, true)] {
            let mut rows = vec![CANDIDATE.to_vec(), DECODING.to_vec()];
            rows[0][4] = a;
            rows[1][4] = b;
            let mut w = Window::new(1);
            w.advance(POLICY, 3, 4, &rows, ID, normal);
            assert!(!w.early);
        }
    }

    #[test]
    fn release_window_requires_an_empty_any_and_expires() {
        for offset in 1..=3 {
            for empty in [true, false] {
                let mut w = Window::new(1);
                let idle = vec![DECODING.to_vec(); 2];
                let pending = vec![CANDIDATE.to_vec(), DECODING.to_vec()];
                w.advance(
                    POLICY,
                    7,
                    8,
                    if empty { &idle } else { &pending },
                    None,
                    !empty,
                );
                for tick in 1..offset {
                    w.advance(POLICY, 7 + tick, 8 + tick, &idle, None, false);
                }
                w.advance(POLICY, 7 + offset, 8 + offset, &pending, ID, false);
                assert_eq!(w.early, empty && offset <= 2);
            }
        }
    }

    #[test]
    fn successful_extra_preserves_next_any_on_every_rank() {
        for local in [ID, None] {
            let mut w = Window::new(1);
            let mut rows = vec![CANDIDATE.to_vec(), DECODING.to_vec()];
            w.advance(POLICY, 19, 20, &rows, local, false);
            rows[0] = vec![279, 1, 1, 0, 0, 0, 0];
            w.advance(POLICY, 20, 0, &rows, None, false);
            rows[0] = CANDIDATE.to_vec();
            for age in 1..=4 {
                w.advance(POLICY, age - 1, age, &rows, local, false);
                assert_eq!(w.due(&[true, false]), age == 3);
                assert!(!w.due(&[false, false]));
                assert_eq!(w.early, age == 4);
            }
        }
    }

    #[test]
    fn unspent_permission_does_not_shift_the_clock() {
        let mut w = Window::new(1);
        let rows = vec![CANDIDATE.to_vec(), DECODING.to_vec()];
        w.advance(POLICY, 3, 4, &rows, ID, false);
        w.advance(POLICY, 4, 5, &rows, ID, false);
        assert!(!w.permits(|| ID));
        assert_eq!(w.until_any, None);
        w.advance(POLICY, 5, 0, &[vec![0; 7]], None, false);
        assert!(!w.due(&[true]));
    }

    #[test]
    fn mirrored_votes_must_cover_one_entire_replica() {
        for width in [2, 4, 8] {
            let mut rows = (0..width)
                .flat_map(|_| [CANDIDATE.to_vec(), DECODING.to_vec()])
                .collect::<Vec<_>>();
            let mut w = Window::new(width);
            w.advance(POLICY, 3, 4, &rows, ID, false);
            assert!(w.permits(|| ID));
            rows[0][4] = 3;
            w.advance(POLICY, 3, 4, &rows, ID, false);
            assert!(!w.early);
            rows[0][4] = 0;
            w.advance(POLICY, 3, 4, &rows, ID, false);
            assert!(!w.early);
            rows[0][4] = 1;
            w.advance(POLICY, 3, 4, &rows, ID, false);
            assert!(!w.early);
        }
    }

    #[test]
    fn ordinary_prefill_restarts_the_any_interval() {
        let mut w = Window::new(1);
        let demand = [CANDIDATE.to_vec(), DECODING.to_vec()];
        let prompt = [vec![32, 1, 1, 0, 0, 0, 0], DECODING.to_vec()];
        w.advance(POLICY, 3, 4, &demand, ID, false);
        w.advance(POLICY, 4, 0, &prompt, None, true);
        assert_eq!(w.until_any, Some(3));
        w.advance(POLICY, 0, 0, &prompt, None, true);
        assert_eq!(w.until_any, None);
        for age in 1..=4 {
            w.advance(POLICY, age - 1, age, &demand, ID, false);
            assert!(!w.due(&[true]));
        }
        assert!(w.early);
    }

    #[test]
    fn release_window_starts_after_an_empty_carried_any() {
        let mut w = Window::new(1);
        let demand = [CANDIDATE.to_vec(), DECODING.to_vec()];
        let prompt = [vec![32, 1, 1, 0, 0, 0, 0], DECODING.to_vec()];
        let idle = [DECODING.to_vec(), DECODING.to_vec()];
        w.advance(POLICY, 3, 4, &demand, ID, false);
        w.advance(POLICY, 4, 0, &prompt, None, true);
        assert_eq!(w.until_any, Some(3));
        w.advance(POLICY, 0, 1, &idle, None, false);
        w.advance(POLICY, 1, 2, &idle, None, false);
        w.advance(POLICY, 2, 3, &idle, None, false);
        assert_eq!(w.empty_any_age, Some(3));
        assert_eq!(w.until_any, Some(0));
        w.advance(POLICY, 3, 4, &idle, None, false);
        assert!(!w.early);
        w.advance(POLICY, 4, 5, &demand, ID, false);
        assert!(w.early);
        assert!(w.permits(|| ID));
    }

    #[test]
    fn age_zero_carried_any_records_only_an_empty_release_point() {
        let policy = Policy {
            gate: PrefillDelay {
                attempt_interval: 7,
                any_interval: 8,
                single_round: false,
            },
            ..POLICY
        };
        let demand = [CANDIDATE.to_vec(), DECODING.to_vec()];
        let prefill_without_demand = [vec![32, 1, 1, 0, 0, 0, 0], DECODING.to_vec()];

        let mut empty = Window::new(1);
        empty.advance(policy, 6, 7, &demand, ID, false);
        assert!(empty.early);
        empty.advance(policy, 7, 0, &prefill_without_demand, None, false);
        assert_eq!(empty.until_any, Some(0));
        assert_eq!(empty.empty_any_age, Some(0));
        empty.advance(policy, 0, 1, &demand, ID, false);
        assert!(empty.early);

        let mut carried_demand = Window::new(1);
        carried_demand.advance(policy, 6, 7, &demand, ID, false);
        let prefill_with_demand = [vec![32, 1, 1, 0, 1, 0, 0], DECODING.to_vec()];
        carried_demand.advance(policy, 7, 0, &prefill_with_demand, None, false);
        assert_eq!(carried_demand.until_any, Some(0));
        assert_eq!(carried_demand.empty_any_age, None);
        assert!(carried_demand.due(&[true]));
        carried_demand.advance(policy, 0, 1, &demand, ID, false);
        assert!(!carried_demand.early);
    }

    #[test]
    fn single_round_does_not_admit_immediately_before_any() {
        for single_round in [true, false] {
            let policy = Policy {
                gate: PrefillDelay {
                    any_interval: 5,
                    single_round,
                    ..POLICY.gate
                },
                ..POLICY
            };
            let mut w = Window::new(1);
            w.advance(
                policy,
                3,
                4,
                &[CANDIDATE.to_vec(), DECODING.to_vec()],
                ID,
                false,
            );
            assert_eq!(w.early, !single_round);
        }
    }
}
