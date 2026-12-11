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

//! Write tasks that do not return.
//!
//! A Prefill rank sends a room's KV on a transfer worker (one per destination,
//! or per layerwise interval) through synchronous native calls that have no
//! timeout of their own. A transport that never completes one (a dead peer, a
//! wedged device connection) loses that worker, and everything the worker's
//! destination shard queues behind it. The room's retirement count never falls
//! either, so it never acknowledges the Decode rank's cancellation and its
//! pages stay pinned. This records every task in flight so the scheduling loop
//! can tell a slow task from one that will never return.

use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};

/// One write task a transfer worker is running.
#[derive(Debug, Clone)]
pub(crate) struct InFlightWrite {
    /// The request whose KV it moves.
    pub(crate) room: u64,
    /// The Decode endpoint it addresses, in the parts the native calls name:
    /// joined into `host:port` only when a stall is reported.
    pub(crate) endpoint: String,
    pub(crate) port: u16,
    /// The Decode cache's session, as the native calls name it.
    pub(crate) session: String,
    /// When the task last made progress: its start, or the return of its
    /// latest copy call.
    pub(crate) started: Instant,
}

/// One snapshot of the write tasks on one rank.
#[derive(Default)]
pub(crate) struct WriteSnapshot {
    /// How many writes outlived the budget.
    pub(crate) count: usize,
    /// The record id of the write in flight longest, with its age, for the
    /// report: the record itself is cloned only when a report is due.
    pub(crate) oldest: Option<(u64, Duration)>,
    /// Every write task in flight when the snapshot was taken.
    pub(crate) in_flight: usize,
}

/// The write tasks in flight on one rank.
#[derive(Default)]
pub(crate) struct WriteWatch {
    writes: Mutex<BTreeMap<u64, InFlightWrite>>,
    next_id: AtomicU64,
}

impl WriteWatch {
    /// Record `write` until the returned guard drops after a normal return.
    /// The write path's own catch calls [`Writing::keep_record`] before
    /// re-raising, which keeps the record for a native call that never
    /// returned; any other unwind drops it, since a Rust panic cannot run
    /// while a native call executes.
    pub(crate) fn begin(&self, write: InFlightWrite) -> Writing<'_> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut writes = self
            .writes
            .lock()
            .expect("the write watch lock is poisoned");
        writes.insert(id, write);
        Writing {
            watch: self,
            id,
            keep: false,
        }
    }

    /// The writes that outlived `budget`.
    pub(crate) fn snapshot(&self, now: Instant, budget: Duration) -> WriteSnapshot {
        let writes = self
            .writes
            .lock()
            .expect("the write watch lock is poisoned");
        let mut stalled = WriteSnapshot {
            in_flight: writes.len(),
            ..WriteSnapshot::default()
        };
        for (&id, write) in writes.iter() {
            let age = now.saturating_duration_since(write.started);
            if age < budget {
                continue;
            }
            stalled.count += 1;
            if stalled
                .oldest
                .as_ref()
                .is_none_or(|&(_, longest)| age > longest)
            {
                stalled.oldest = Some((id, age));
            }
        }
        stalled
    }

    /// One write record, cloned, for a report that names it. `None` when the
    /// write returned since the snapshot was taken.
    pub(crate) fn record(&self, id: u64) -> Option<InFlightWrite> {
        self.writes
            .lock()
            .expect("the write watch lock is poisoned")
            .get(&id)
            .cloned()
    }

    /// How many write tasks are running. Tests only: the diagnostics take
    /// the count from the same [`Self::snapshot`] as the scan.
    #[cfg(test)]
    pub(crate) fn in_flight(&self) -> usize {
        self.writes
            .lock()
            .expect("the write watch lock is poisoned")
            .len()
    }
}

/// A write task in flight. Dropping it after its write path returned clears
/// it, as does any panic outside the write call (a Rust panic cannot run while
/// a native call executes); the write path's own catch calls
/// [`Writing::keep_record`] before re-raising, so the report shows a write
/// whose native effect is unknown.
pub(crate) struct Writing<'a> {
    watch: &'a WriteWatch,
    id: u64,
    keep: bool,
}

impl Writing<'_> {
    /// One native call of the guarded write returned: the next call's budget
    /// starts now. A batch of short calls therefore never looks stalled, while
    /// a single call that does not return keeps its age.
    pub(crate) fn touch(&self) {
        let mut writes = self
            .watch
            .writes
            .lock()
            .expect("the write watch lock is poisoned");
        if let Some(write) = writes.get_mut(&self.id) {
            write.started = Instant::now();
        }
    }

    /// The write call unwound: the last native call may not have returned, so
    /// its remote effect is unknown. Keep the record for the life of the
    /// process, like the room's uncertainty.
    pub(crate) fn keep_record(&mut self) {
        self.keep = true;
    }
}

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        if self.keep {
            return;
        }
        // A Drop may run while its worker unwinds: never panic on a poisoned
        // lock.
        self.watch
            .writes
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(&self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(room: u64, started: Instant) -> InFlightWrite {
        InFlightWrite {
            room,
            endpoint: "10.0.0.1".to_owned(),
            port: 4000,
            session: "10.0.0.1:4004".to_owned(),
            started,
        }
    }

    #[test]
    fn a_write_is_reported_only_after_its_budget() {
        let watch = WriteWatch::default();
        let started = Instant::now();
        let guard = watch.begin(write(7, started));
        assert_eq!(watch.in_flight(), 1);
        let stalled = watch.snapshot(started + Duration::from_secs(1), Duration::from_secs(5));
        assert_eq!(stalled.count, 0);
        assert!(stalled.oldest.is_none());
        let stalled = watch.snapshot(started + Duration::from_secs(6), Duration::from_secs(5));
        assert_eq!(stalled.count, 1);
        let (id, age) = stalled.oldest.expect("past the budget");
        assert_eq!(watch.record(id).expect("the record").room, 7);
        assert_eq!(age, Duration::from_secs(6));
        drop(guard);
        assert_eq!(watch.in_flight(), 0);
        assert_eq!(
            watch
                .snapshot(started + Duration::from_secs(6), Duration::from_secs(5))
                .count,
            0
        );
    }

    #[test]
    fn a_worker_that_unwinds_in_the_write_path_keeps_its_record() {
        let watch = WriteWatch::default();
        let started = Instant::now();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guard = watch.begin(write(3, started));
            guard.keep_record();
            panic!("the write path unwound");
        }));
        assert!(unwound.is_err());
        // The native effect is unknown and the worker may continue: report
        // the write rather than clearing it as if it had returned.
        assert_eq!(watch.in_flight(), 1);
        assert_eq!(
            watch
                .snapshot(started + Duration::from_secs(5), Duration::from_secs(1))
                .count,
            1
        );
    }

    #[test]
    fn a_panic_outside_the_write_call_clears_its_record() {
        let watch = WriteWatch::default();
        let started = Instant::now();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = watch.begin(write(4, started));
            // A Rust panic cannot run while a native call executes: the
            // record is not in flight's evidence.
            panic!("the planning path unwound");
        }));
        assert!(unwound.is_err());
        assert_eq!(watch.in_flight(), 0);
    }

    #[test]
    fn the_oldest_write_is_the_one_reported() {
        let watch = WriteWatch::default();
        let started = Instant::now();
        let _young = watch.begin(write(1, started));
        let _old = watch.begin(write(2, started - Duration::from_secs(30)));
        let stalled = watch.snapshot(started + Duration::from_secs(10), Duration::from_secs(5));
        assert_eq!(stalled.count, 2);
        let (id, age) = stalled.oldest.expect("both are past the budget");
        assert_eq!(watch.record(id).expect("the record").room, 2);
        assert_eq!(age, Duration::from_secs(40));
        assert_eq!(watch.in_flight(), 2);
    }
}
