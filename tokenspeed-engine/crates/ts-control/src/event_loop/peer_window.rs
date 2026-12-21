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

//! One optional early prefill per ordinary ANY interval. The only local state
//! is the lease we just voted for. All timing decisions use gathered rows.
use super::PrefillDelay;
use std::num::NonZeroU64;

#[derive(Default)]
pub(super) struct Window {
    empty_any: bool,
    early: bool,
    local: Option<(NonZeroU64, i32)>,
    // A supplemental prefill resets rounds_since_prefill. Carry the old
    // deadline across that reset, counting the supplemental round itself.
    until_any: Option<u64>,
}

impl Window {
    pub(super) fn due(&self) -> bool {
        self.until_any == Some(0)
    }

    pub(super) fn permits(&self, probe: impl FnOnce(i32) -> Option<NonZeroU64>) -> bool {
        self.local
            .is_some_and(|(id, limit)| probe(limit) == Some(id))
    }

    pub(super) fn advance(
        &mut self,
        delay: PrefillDelay,
        previous_age: u64,
        age: u64,
        rows: &[Vec<i64>],
        lease: Option<NonZeroU64>,
        normal_open: bool,
    ) {
        self.local = None;
        let was_early = std::mem::take(&mut self.early);
        if age == 0 {
            self.empty_any = false;
            if !rows.iter().any(|r| r[1] > 0) {
                self.until_any = None;
                return;
            }
        }
        self.until_any = if was_early && rows.iter().any(|r| r[2] > 0) {
            Some(delay.any_interval - previous_age % delay.any_interval - 1)
        } else {
            self.until_any.and_then(|n| n.checked_sub(1))
        };
        let offset = age % delay.any_interval;
        if offset == 0 {
            self.empty_any = age > 0 && rows.iter().all(|r| r[4] == 0);
            return;
        }
        if normal_open || self.until_any.is_some() || rows.len() < 2 || delay.peer_max_tokens <= 0 {
            return;
        }
        let late = self.empty_any && offset <= delay.peer_grace_rounds;
        if !late && age % delay.attempt_interval != 0 {
            return;
        }
        let mut wants = rows.iter().filter(|r| r[4] != 0);
        let Some(only) = wants.next() else { return };
        if only[4] != 2 || only[5] != 0 || wants.next().is_some() || !rows.iter().any(|r| r[5] != 0)
        {
            return;
        }
        self.early = true;
        self.local = lease.map(|id| (id, delay.peer_max_tokens));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const POLICY: PrefillDelay = PrefillDelay {
        attempt_interval: 4,
        any_interval: 8,
        single_round: false,
        peer_max_tokens: 512,
        peer_grace_rounds: 2,
    };
    const DECODING: [i64; 7] = [1, 1, 0, 0, 0, 1, 0];
    const LANDING: [i64; 7] = [0, 0, 0, 0, 2, 0, 0];
    const ID: Option<NonZeroU64> = NonZeroU64::new(42);

    #[test]
    fn only_the_identical_lease_can_use_a_closed_all_point() {
        for size in [2, 3, 4, 8, 16] {
            let mut rows = vec![DECODING.to_vec(); size];
            rows[1] = LANDING.to_vec();
            for rank in 0..size {
                let mut w = Window::default();
                w.advance(
                    POLICY,
                    19,
                    20,
                    &rows,
                    if rank == 1 { ID } else { None },
                    false,
                );
                assert_eq!(
                    w.permits(|cap| {
                        assert_eq!(cap, 512);
                        ID
                    }),
                    rank == 1
                );
                assert!(!w.permits(|_| NonZeroU64::new(43)));
                assert!(!w.permits(|_| None));
                assert!(w.early);
            }
        }
    }

    #[test]
    fn competing_work_and_normal_windows_keep_precedence() {
        for (a, b, normal) in [(1, 0, false), (2, 1, false), (2, 2, false), (2, 0, true)] {
            let mut rows = vec![LANDING.to_vec(), DECODING.to_vec()];
            rows[0][4] = a;
            rows[1][4] = b;
            let mut w = Window::default();
            w.advance(POLICY, 3, 4, &rows, ID, normal);
            assert!(!w.early);
        }
    }

    #[test]
    fn grace_requires_an_empty_any_and_expires() {
        for offset in 1..=3 {
            for empty in [true, false] {
                let mut w = Window::default();
                let idle = vec![DECODING.to_vec(); 2];
                let pending = vec![LANDING.to_vec(), DECODING.to_vec()];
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
            let mut w = Window::default();
            let mut rows = vec![LANDING.to_vec(), DECODING.to_vec()];
            w.advance(POLICY, 19, 20, &rows, local, false);
            rows[0] = vec![279, 1, 1, 0, 0, 0, 0];
            w.advance(POLICY, 20, 0, &rows, None, false);
            rows[0] = LANDING.to_vec();
            for age in 1..=4 {
                w.advance(POLICY, age - 1, age, &rows, local, false);
                assert_eq!(w.due(), age == 3);
                assert_eq!(w.early, age == 4);
            }
        }
    }

    #[test]
    fn unspent_permission_does_not_shift_the_clock() {
        let mut w = Window::default();
        let rows = vec![LANDING.to_vec(), DECODING.to_vec()];
        w.advance(POLICY, 3, 4, &rows, ID, false);
        w.advance(POLICY, 4, 5, &rows, ID, false);
        assert!(!w.permits(|_| ID));
        assert_eq!(w.until_any, None);
        w.advance(POLICY, 5, 0, &[vec![0; 7]], None, false);
        assert!(!w.due());
    }
}
