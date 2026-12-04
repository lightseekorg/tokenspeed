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

//! What the backends share: the jobs in flight, their chunks waiting to be
//! issued, and the pacing of writes.
//!
//! One lock covers it all. A chunk is one request to the kernel; a job
//! reports once its last chunk retired. Reads are issued ahead of writes;
//! writes first wait in a backlog until the byte budget lets them through,
//! then take at most `write_depth` of the `depth` requests in flight.

use std::{
    collections::{BTreeMap, VecDeque},
    os::fd::{AsRawFd, OwnedFd},
    panic::{self, AssertUnwindSafe},
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

use crate::executor::{Direction, IoError, JobReport, Pressure, Stats};

/// What a job runs once it ended: its report.
pub(crate) type Done = Box<dyn FnOnce(JobReport) + Send>;

struct IsolatedGate {
    func: Option<Box<dyn Fn() -> bool + Send + Sync>>,
}

impl Drop for IsolatedGate {
    fn drop(&mut self) {
        if let Some(func) = self.func.take() {
            if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(move || drop(func))) {
                if let Err(log_payload) = panic::catch_unwind(AssertUnwindSafe(|| {
                    tracing::error!("disk job issue gate destructor panicked");
                })) {
                    drop_panic_payload(log_payload);
                }
                drop_panic_payload(payload);
            }
        }
    }
}

/// Optional predicate evaluated under the queue lock at admission and when
/// claiming each queued chunk for issue. Returning `false` cancels the job's
/// remaining queued chunks without issuing them to the kernel.
///
/// Panic isolation lives in the final-owner destructor so a panicking gate
/// capture cannot unwind normal retirement, unadmitted batch exits, or
/// abandoned `JobEntry` teardown after a fatal backend breakdown.
#[derive(Clone)]
pub(crate) struct IssueGate(Arc<IsolatedGate>);

impl IssueGate {
    pub(crate) fn new(f: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Self(Arc::new(IsolatedGate {
            func: Some(Box::new(f)),
        }))
    }

    fn call(&self) -> bool {
        (self.0.func.as_ref().expect("gate live until drop"))()
    }
}

/// Retired job handed out of the queue lock so its callback and any attached
/// issue gate always run and drop outside the lock.
pub(crate) struct RetiredJob {
    pub(crate) done: Done,
    pub(crate) report: JobReport,
    gate: Option<IssueGate>,
}

/// Jobs that ended under the lock, reported after it is released.
pub(crate) type Finished = Vec<RetiredJob>;

fn forget_opaque_panic(payload: Box<dyn std::any::Any + Send>) {
    match payload.downcast::<String>() {
        Ok(msg) => drop(msg),
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(msg) => drop(msg),
            Err(payload) => std::mem::forget(payload),
        },
    }
}

/// Drop a caught panic payload outside locks while isolating any secondary
/// panic thrown by the payload's own destructor.
pub(crate) fn drop_panic_payload(payload: Box<dyn std::any::Any + Send>) {
    if let Err(secondary) = panic::catch_unwind(AssertUnwindSafe(move || drop(payload))) {
        forget_opaque_panic(secondary);
    }
}

/// Log and drop a caught gate-predicate panic payload outside locks.
pub(crate) fn drop_gate_panic(payload: Box<dyn std::any::Any + Send>) {
    if let Err(log_payload) = panic::catch_unwind(AssertUnwindSafe(|| {
        tracing::error!("disk job issue gate predicate panicked");
    })) {
        drop_panic_payload(log_payload);
    }
    drop_panic_payload(payload);
}

pub(crate) fn drop_panic_payloads(payloads: Vec<Box<dyn std::any::Any + Send>>) {
    for payload in payloads {
        drop_gate_panic(payload);
    }
}

/// Evaluate a user-supplied issue gate while isolating panics so a panicking
/// predicate never strands queue accounting or poisons the executor mutex.
/// Returns any caught panic payload so the caller can drop it after unlocking.
pub(crate) fn eval_gate_catching(gate: &IssueGate) -> Result<bool, Box<dyn std::any::Any + Send>> {
    panic::catch_unwind(AssertUnwindSafe(|| gate.call()))
}

/// Deliver every callback and drop every retired issue gate outside the queue
/// lock, isolating panics per job so a failing cancellation or completion
/// callback never drops later reports or strands already-claimed live work.
pub(crate) fn report(finished: Finished) {
    for retired in finished {
        let RetiredJob { done, report, gate } = retired;
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| done(report))) {
            if let Err(log_payload) = panic::catch_unwind(AssertUnwindSafe(|| {
                tracing::error!("disk completion callback panicked");
            })) {
                drop_panic_payload(log_payload);
            }
            drop_panic_payload(payload);
        }
        drop(gate);
    }
}

/// One request to the kernel: `len` bytes between `file_offset` and
/// `address`, all inside the fixed buffer `buffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub job: u64,
    pub direction: Direction,
    pub file_offset: u64,
    pub address: usize,
    pub len: usize,
    pub buffer: u16,
}

struct JobEntry {
    direction: Direction,
    bytes: u64,
    submitted_at: Instant,
    /// When its first chunk went to the kernel.
    issued_at: Option<Instant>,
    queued: usize,
    inflight: usize,
    error: Option<IoError>,
    cancelled: bool,
    should_issue: Option<IssueGate>,
    done: Option<Done>,
}

impl JobEntry {
    /// The job's outcome once nothing of it is queued or in flight.
    fn outcome(&mut self) -> Result<(), IoError> {
        match self.error.take() {
            Some(error) => Err(error),
            None if self.cancelled => Err(IoError::Cancelled),
            None => Ok(()),
        }
    }
}

/// The requests in flight at once.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub depth: usize,
    pub write_depth: usize,
}

#[derive(Default)]
pub(crate) struct Queues {
    jobs: BTreeMap<u64, JobEntry>,
    reads: VecDeque<Chunk>,
    writes: VecDeque<Chunk>,
    backlog: VecDeque<Chunk>,
    inflight_reads: usize,
    inflight_writes: usize,
    inflight_bytes: u64,
    refunded_write_bytes: u64,
    deferred_panics: Vec<Box<dyn std::any::Any + Send>>,
    next_job: u64,
    closing: bool,
    broken: bool,
    stats: Stats,
}

impl Queues {
    /// Queue a job's chunks; returns its id.
    pub(crate) fn admit(
        &mut self,
        direction: Direction,
        chunks: impl IntoIterator<Item = Chunk>,
        done: Done,
        now: Instant,
    ) -> u64 {
        self.admit_gated(direction, chunks, done, None, now)
    }

    /// Queue a job's chunks with an optional issue-time gate; returns its id.
    pub(crate) fn admit_gated(
        &mut self,
        direction: Direction,
        chunks: impl IntoIterator<Item = Chunk>,
        done: Done,
        should_issue: Option<IssueGate>,
        now: Instant,
    ) -> u64 {
        self.next_job += 1;
        let job = self.next_job;
        let mut queued = 0;
        let mut bytes = 0;
        for chunk in chunks {
            let chunk = Chunk { job, ..chunk };
            queued += 1;
            bytes += chunk.len as u64;
            match direction {
                Direction::Read => self.reads.push_back(chunk),
                Direction::Write => self.backlog.push_back(chunk),
            }
        }
        self.jobs.insert(
            job,
            JobEntry {
                direction,
                bytes,
                submitted_at: now,
                issued_at: None,
                queued,
                inflight: 0,
                error: None,
                cancelled: false,
                should_issue,
                done: Some(done),
            },
        );
        job
    }

    /// The next chunk to issue within `limits`, now counted in flight.
    #[cfg(test)]
    pub(crate) fn next(&mut self, limits: Limits) -> Option<Chunk> {
        let mut cancelled = Vec::new();
        let chunk = self.next_or_cancel(limits, &mut cancelled);
        debug_assert!(cancelled.is_empty());
        chunk
    }

    /// The next chunk to issue within `limits`, discarding queued chunks of
    /// any job whose `should_issue` gate has stopped and appending retired
    /// stopped jobs to `cancelled`.
    pub(crate) fn next_or_cancel(
        &mut self,
        limits: Limits,
        cancelled: &mut Finished,
    ) -> Option<Chunk> {
        if self.broken || self.inflight_reads + self.inflight_writes >= limits.depth {
            return None;
        }
        loop {
            let (from_reads, chunk) = if let Some(&chunk) = self.reads.front() {
                (true, chunk)
            } else if self.inflight_writes < limits.write_depth {
                (false, *self.writes.front()?)
            } else {
                return None;
            };
            let stopped = match self
                .jobs
                .get(&chunk.job)
                .expect("a queued chunk's job")
                .should_issue
                .as_ref()
            {
                Some(gate) => match eval_gate_catching(gate) {
                    Ok(keep) => !keep,
                    Err(payload) => {
                        self.deferred_panics.push(payload);
                        true
                    }
                },
                None => false,
            };
            if stopped {
                if from_reads {
                    self.reads.pop_front();
                } else {
                    self.writes.pop_front();
                    self.refunded_write_bytes =
                        self.refunded_write_bytes.saturating_add(chunk.len as u64);
                }
                let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
                let remaining = entry.queued;
                entry.cancelled = true;
                entry.queued = 0;
                if remaining > 1 {
                    self.drop_queued(chunk.job);
                }
                if let Some(done) = self.end_if_retired(chunk.job) {
                    cancelled.push(done);
                }
                continue;
            }
            if from_reads {
                self.reads.pop_front();
            } else {
                self.writes.pop_front();
            }
            match chunk.direction {
                Direction::Read => self.inflight_reads += 1,
                Direction::Write => self.inflight_writes += 1,
            }
            self.inflight_bytes += chunk.len as u64;
            let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
            entry.queued -= 1;
            entry.inflight += 1;
            entry.issued_at.get_or_insert_with(Instant::now);
            return Some(chunk);
        }
    }

    /// Whether an in-flight job has already been cancelled or its issue gate
    /// has expired, so pending short/transient retries should not be re-issued.
    /// When the gate rejects or panics, marks the job cancelled and drops any
    /// remaining queued sibling chunks under the same lock so no other worker
    /// can claim them later.
    pub(crate) fn job_stopped(&mut self, job: u64) -> bool {
        let Some(entry) = self.jobs.get(&job) else {
            return false;
        };
        if entry.cancelled || entry.error.is_some() {
            return true;
        }
        let stopped = match entry.should_issue.as_ref() {
            Some(gate) => match eval_gate_catching(gate) {
                Ok(keep) => !keep,
                Err(payload) => {
                    self.deferred_panics.push(payload);
                    true
                }
            },
            None => false,
        };
        if stopped {
            let entry = self.jobs.get_mut(&job).expect("checked job exists");
            entry.cancelled = true;
            if entry.queued > 0 {
                entry.queued = 0;
                self.drop_queued(job);
            }
        }
        stopped
    }

    pub(crate) fn drain_deferred_panics(&mut self) -> Vec<Box<dyn std::any::Any + Send>> {
        std::mem::take(&mut self.deferred_panics)
    }

    /// A chunk retired with `result`; returns its job if that ended.
    pub(crate) fn finish(
        &mut self,
        chunk: Chunk,
        result: Result<(), IoError>,
    ) -> Option<RetiredJob> {
        match chunk.direction {
            Direction::Read => self.inflight_reads -= 1,
            Direction::Write => self.inflight_writes -= 1,
        }
        self.inflight_bytes -= chunk.len as u64;
        let entry = self
            .jobs
            .get_mut(&chunk.job)
            .expect("an issued chunk's job");
        entry.inflight -= 1;
        if let Err(error) = result {
            match error {
                IoError::Cancelled => entry.cancelled = true,
                error => {
                    entry.error.get_or_insert(error);
                }
            }
            // Its other chunks are not issued: the job failed or cancelled already.
            if entry.queued > 0 {
                entry.queued = 0;
                self.drop_queued(chunk.job);
            }
        }
        self.end_if_retired(chunk.job)
    }

    /// Stop issuing `job`'s chunks; returns it if nothing of it is in flight.
    pub(crate) fn cancel(&mut self, job: u64) -> Option<RetiredJob> {
        let entry = self.jobs.get_mut(&job)?;
        entry.cancelled = true;
        if entry.queued > 0 {
            entry.queued = 0;
            self.drop_queued(job);
        }
        self.end_if_retired(job)
    }

    /// Refuse new jobs and cancel every queued chunk; what is in flight
    /// still retires.
    pub(crate) fn close(&mut self) -> Finished {
        self.closing = true;
        let jobs: Vec<u64> = self.jobs.keys().copied().collect();
        let finished = jobs
            .into_iter()
            .filter_map(|job| self.cancel(job))
            .collect();
        // The pacer exits immediately once closing is set, so no consumer will
        // drain write refunds afterward.
        self.refunded_write_bytes = 0;
        finished
    }

    /// The backend can no longer reap what it issued: issue nothing more.
    /// The jobs in flight never report, so whatever they name stays held.
    pub(crate) fn break_down(&mut self) -> Finished {
        self.broken = true;
        self.close()
    }

    pub(crate) fn closing(&self) -> bool {
        self.closing
    }

    pub(crate) fn broken(&self) -> bool {
        self.broken
    }

    /// No chunk waits to be issued.
    pub(crate) fn drained(&self) -> bool {
        self.reads.is_empty() && self.writes.is_empty() && self.backlog.is_empty()
    }

    /// The size and gated status of the next live write waiting for the byte
    /// budget, discarding any stopped gated writes at the backlog head without
    /// charging the pacer.
    pub(crate) fn backlog_front_or_cancel(
        &mut self,
        cancelled: &mut Finished,
    ) -> Option<(usize, bool)> {
        loop {
            let chunk = *self.backlog.front()?;
            let (has_gate, stopped) = match self
                .jobs
                .get(&chunk.job)
                .expect("a queued chunk's job")
                .should_issue
                .as_ref()
            {
                Some(gate) => match eval_gate_catching(gate) {
                    Ok(keep) => (true, !keep),
                    Err(payload) => {
                        self.deferred_panics.push(payload);
                        (true, true)
                    }
                },
                None => (false, false),
            };
            if !stopped {
                return Some((chunk.len, has_gate));
            }
            self.backlog.pop_front();
            let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
            let remaining = entry.queued;
            entry.cancelled = true;
            entry.queued = 0;
            if remaining > 1 {
                self.drop_queued(chunk.job);
            }
            if let Some(done) = self.end_if_retired(chunk.job) {
                cancelled.push(done);
            }
        }
    }

    pub(crate) fn refunded_write_bytes(&self) -> u64 {
        self.refunded_write_bytes
    }

    #[cfg(test)]
    pub(crate) fn writes_len(&self) -> usize {
        self.writes.len()
    }

    pub(crate) fn take_refunded_write_bytes(&mut self) -> u64 {
        std::mem::take(&mut self.refunded_write_bytes)
    }

    /// Let the next write through the budget.
    pub(crate) fn release_write(&mut self) {
        if let Some(chunk) = self.backlog.pop_front() {
            self.writes.push_back(chunk);
        }
    }

    pub(crate) fn pressure(&self, now: Instant) -> Pressure {
        let bytes = |queue: &VecDeque<Chunk>| queue.iter().map(|chunk| chunk.len as u64).sum();
        Pressure {
            queued_read_bytes: bytes(&self.reads),
            queued_write_bytes: bytes(&self.writes) + bytes(&self.backlog),
            inflight_bytes: self.inflight_bytes,
            jobs: self.jobs.len(),
            oldest_job: self
                .jobs
                .values()
                .next()
                .map_or(Duration::ZERO, |entry| now - entry.submitted_at),
        }
    }

    pub(crate) fn stats(&self) -> Stats {
        self.stats
    }

    fn drop_queued(&mut self, job: u64) {
        self.reads.retain(|chunk| chunk.job != job);
        self.writes.retain(|chunk| {
            if chunk.job == job {
                self.refunded_write_bytes =
                    self.refunded_write_bytes.saturating_add(chunk.len as u64);
                false
            } else {
                true
            }
        });
        self.backlog.retain(|chunk| chunk.job != job);
    }

    fn end_if_retired(&mut self, job: u64) -> Option<RetiredJob> {
        let entry = self.jobs.get(&job)?;
        if entry.queued > 0 || entry.inflight > 0 {
            return None;
        }
        let mut entry = self.jobs.remove(&job).expect("the job just found");
        let gate = entry.should_issue.take();
        let outcome = entry.outcome();
        match &outcome {
            Ok(()) => match entry.direction {
                Direction::Read => {
                    self.stats.read_jobs += 1;
                    self.stats.read_bytes += entry.bytes;
                }
                Direction::Write => {
                    self.stats.write_jobs += 1;
                    self.stats.write_bytes += entry.bytes;
                }
            },
            Err(IoError::Cancelled) => self.stats.cancelled_jobs += 1,
            Err(_) => self.stats.failed_jobs += 1,
        }
        let report = JobReport {
            outcome,
            queued: entry
                .issued_at
                .map(|issued| issued.duration_since(entry.submitted_at)),
            elapsed: entry.submitted_at.elapsed(),
        };
        Some(RetiredJob {
            done: entry.done.take().expect("a job reports once"),
            report,
            gate,
        })
    }
}

/// What the executor, the pacer and the backend threads share.
pub(crate) struct Shared {
    pub(crate) queues: Mutex<Queues>,
    /// Signalled whenever work arrives or a request retires.
    pub(crate) work: Condvar,
    pub(crate) limits: Limits,
    /// The io_uring thread's wake-up: it waits in the kernel, not on `work`.
    pub(crate) eventfd: Option<OwnedFd>,
}

impl Shared {
    pub(crate) fn new(limits: Limits, eventfd: Option<OwnedFd>) -> Self {
        Self {
            queues: Mutex::new(Queues::default()),
            work: Condvar::new(),
            limits,
            eventfd,
        }
    }

    /// Tell every thread the queues changed.
    pub(crate) fn wake(&self) {
        self.work.notify_all();
        if let Some(eventfd) = &self.eventfd {
            let one = 1u64;
            // SAFETY: writes eight bytes from a local into an eventfd this
            // value owns. A failure only means the counter is saturated, so
            // a wake-up is pending anyway.
            unsafe {
                libc::write(
                    eventfd.as_raw_fd(),
                    (&one as *const u64).cast(),
                    std::mem::size_of::<u64>(),
                );
            }
        }
    }
}

/// Bytes per second, with a burst of at least one chunk.
struct TokenBucket {
    rate: f64,
    burst: f64,
    tokens: f64,
    last: Instant,
}

impl TokenBucket {
    fn new(rate: u64, max_chunk: usize, now: Instant) -> Self {
        // A twentieth of a second of budget smooths the stream without
        // letting a backlog burst past the rate.
        let burst = (rate as f64 / 20.0).max(max_chunk as f64);
        Self {
            rate: rate as f64,
            burst,
            tokens: burst,
            last: now,
        }
    }

    /// Spend `bytes`, or say how long until they are available.
    fn take(&mut self, bytes: usize, now: Instant) -> Result<(), Duration> {
        let elapsed = now.saturating_duration_since(self.last).as_secs_f64();
        self.tokens = (self.tokens + elapsed * self.rate).min(self.burst);
        self.last = now;
        let bytes = bytes as f64;
        if self.tokens >= bytes {
            self.tokens -= bytes;
            return Ok(());
        }
        Err(Duration::from_secs_f64((bytes - self.tokens) / self.rate))
    }

    /// Return budget reserved for a write chunk cancelled before entering the kernel.
    fn refund(&mut self, bytes: u64) {
        self.tokens = (self.tokens + bytes as f64).min(self.burst);
    }
}

/// Upper bound on a single pacer wait when the backlog head is gated, so an
/// expired deadline or cancelled gate does not stall a smaller live write behind
/// a long token-bucket refill wait even without external queue activity.
const GATED_BACKLOG_RECHECK_CAP: Duration = Duration::from_millis(25);

/// The pacer thread: moves writes from the backlog to the issue queue at
/// `rate` bytes per second until the queues close.
pub(crate) fn pace(shared: &Shared, rate: u64, max_chunk: usize) {
    let mut bucket = TokenBucket::new(rate, max_chunk, Instant::now());
    let mut queues = shared.queues.lock();
    loop {
        if queues.closing() {
            let panics = queues.drain_deferred_panics();
            drop(queues);
            drop_panic_payloads(panics);
            return;
        }
        let mut cancelled = Vec::new();
        let next = queues.backlog_front_or_cancel(&mut cancelled);
        // Drain refunds after backlog_front_or_cancel so any already-released
        // sibling chunks dropped from `writes` are credited immediately before
        // `bucket.take` or waiting.
        let refund = queues.take_refunded_write_bytes();
        if refund > 0 {
            bucket.refund(refund);
        }
        let panics = queues.drain_deferred_panics();
        if !cancelled.is_empty() || !panics.is_empty() {
            drop(queues);
            if !cancelled.is_empty() {
                shared.wake();
                report(cancelled);
            }
            drop_panic_payloads(panics);
            queues = shared.queues.lock();
            continue;
        }
        let Some((bytes, gated)) = next else {
            shared.work.wait(&mut queues);
            continue;
        };
        match bucket.take(bytes, Instant::now()) {
            Ok(()) => {
                queues.release_write();
                drop(queues);
                shared.wake();
                queues = shared.queues.lock();
            }
            Err(wait) => {
                let wait = if gated {
                    wait.min(GATED_BACKLOG_RECHECK_CAP)
                } else {
                    wait
                };
                shared.work.wait_for(&mut queues, wait);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(direction: Direction, len: usize) -> Chunk {
        Chunk {
            job: 0,
            direction,
            file_offset: 0,
            address: 0,
            len,
            buffer: 0,
        }
    }

    fn admit_chunks(
        queues: &mut Queues,
        direction: Direction,
        chunks: impl IntoIterator<Item = Chunk>,
        done: Done,
        now: Instant,
    ) -> u64 {
        queues.admit(direction, chunks, done, now)
    }

    type Outcomes = std::sync::Arc<Mutex<Vec<Result<(), IoError>>>>;

    fn recorder() -> (Done, Outcomes) {
        let seen = std::sync::Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        (
            Box::new(move |report: JobReport| sink.lock().push(report.outcome)),
            seen,
        )
    }

    const LIMITS: Limits = Limits {
        depth: 3,
        write_depth: 1,
    };

    #[test]
    fn reads_go_first_and_writes_keep_to_their_share() {
        let mut queues = Queues::default();
        let now = Instant::now();
        let (done, _) = recorder();
        admit_chunks(
            &mut queues,
            Direction::Write,
            [chunk(Direction::Write, 1), chunk(Direction::Write, 1)],
            done,
            now,
        );
        queues.release_write();
        queues.release_write();
        let (done, _) = recorder();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 1)],
            done,
            now,
        );
        assert_eq!(queues.next(LIMITS).unwrap().direction, Direction::Read);
        assert_eq!(queues.next(LIMITS).unwrap().direction, Direction::Write);
        // One write in flight is the share, though a slot is free.
        assert_eq!(queues.next(LIMITS), None);
    }

    #[test]
    fn a_job_reports_once_after_its_last_chunk_and_keeps_the_first_error() {
        let mut queues = Queues::default();
        let (done, seen) = recorder();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [
                chunk(Direction::Read, 1),
                chunk(Direction::Read, 1),
                chunk(Direction::Read, 1),
            ],
            done,
            Instant::now(),
        );
        let first = queues.next(LIMITS).unwrap();
        let second = queues.next(LIMITS).unwrap();
        assert!(queues.finish(first, Err(IoError::Os(libc::EIO))).is_none());
        // The third chunk is no longer issued: the job failed.
        assert_eq!(queues.next(LIMITS), None);
        let retired = queues
            .finish(second, Err(IoError::Os(libc::ENOSPC)))
            .unwrap();
        report(vec![retired]);
        assert_eq!(*seen.lock(), vec![Err(IoError::Os(libc::EIO))]);
        assert_eq!(queues.stats().failed_jobs, 1);
    }

    #[test]
    fn a_cancelled_job_waits_for_its_chunks_in_flight() {
        let mut queues = Queues::default();
        let (done, _) = recorder();
        let job = admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 1), chunk(Direction::Read, 1)],
            done,
            Instant::now(),
        );
        let issued = queues.next(LIMITS).unwrap();
        assert!(queues.cancel(job).is_none());
        assert!(queues.drained());
        let retired = queues.finish(issued, Ok(())).unwrap();
        assert_eq!(retired.report.outcome, Err(IoError::Cancelled));
        assert!(retired
            .report
            .queued
            .is_some_and(|queued| queued <= retired.report.elapsed));
    }

    #[test]
    fn closing_cancels_what_is_queued() {
        let mut queues = Queues::default();
        let (done, _) = recorder();
        admit_chunks(
            &mut queues,
            Direction::Write,
            [chunk(Direction::Write, 1)],
            done,
            Instant::now(),
        );
        let finished = queues.close();
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].report.outcome, Err(IoError::Cancelled));
        // Nothing of it reached the kernel.
        assert_eq!(finished[0].report.queued, None);
        assert!(queues.closing() && queues.drained());
    }

    #[test]
    fn the_bucket_paces_bytes_to_its_rate() {
        let start = Instant::now();
        let mut bucket = TokenBucket::new(1000, 100, start);
        // The burst is one chunk: the first passes, the next waits 0.1 s.
        assert_eq!(bucket.take(100, start), Ok(()));
        let wait = bucket.take(100, start).unwrap_err();
        assert!((wait.as_secs_f64() - 0.1).abs() < 1e-9);
        assert_eq!(bucket.take(100, start + Duration::from_millis(100)), Ok(()));
        bucket.refund(100);
        assert_eq!(bucket.take(100, start + Duration::from_millis(100)), Ok(()));
    }

    #[test]
    fn stopped_gated_write_in_backlog_and_after_release_preserves_budget() {
        let mut queues = Queues::default();
        let now = Instant::now();
        let gate_expired = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let g = gate_expired.clone();
        let (done1, seen1) = recorder();
        queues.admit_gated(
            Direction::Write,
            [chunk(Direction::Write, 4096)],
            done1,
            Some(IssueGate::new(move || {
                !g.load(std::sync::atomic::Ordering::Acquire)
            })),
            now,
        );
        let (done2, seen2) = recorder();
        queues.admit(
            Direction::Write,
            [chunk(Direction::Write, 4096)],
            done2,
            now,
        );

        // Backlog head is expired: cancelled without debiting the pacer.
        let mut cancelled = Vec::new();
        assert_eq!(
            queues.backlog_front_or_cancel(&mut cancelled),
            Some((4096, false))
        );
        assert_eq!(cancelled.len(), 1);
        report(cancelled);
        assert_eq!(*seen1.lock(), vec![Err(IoError::Cancelled)]);

        // Now test post-release expiry refunding the debited bytes.
        let gate_live = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let g2 = gate_live.clone();
        let (done3, seen3) = recorder();
        queues.admit_gated(
            Direction::Write,
            [chunk(Direction::Write, 4096)],
            done3,
            Some(IssueGate::new(move || {
                g2.load(std::sync::atomic::Ordering::Acquire)
            })),
            now,
        );
        queues.release_write(); // releases job 2
        queues.release_write(); // releases job 3
        let j2 = queues.next(LIMITS).unwrap();
        report(queues.finish(j2, Ok(())).into_iter().collect());
        assert_eq!(*seen2.lock(), vec![Ok(())]);
        // Job 3 expires after release_write() before worker claims it.
        gate_live.store(false, std::sync::atomic::Ordering::Release);
        let mut cancelled2 = Vec::new();
        assert_eq!(queues.next_or_cancel(LIMITS, &mut cancelled2), None);
        assert_eq!(cancelled2.len(), 1);
        assert_eq!(queues.take_refunded_write_bytes(), 4096);
        report(cancelled2);
        assert_eq!(*seen3.lock(), vec![Err(IoError::Cancelled)]);
    }

    #[test]
    fn pace_credits_refund_generated_by_backlog_cancel_while_sibling_is_inflight() {
        let shared = Arc::new(Shared::new(
            Limits {
                depth: 2,
                write_depth: 1,
            },
            None,
        ));
        let now = Instant::now();
        let gate_open = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let g = gate_open.clone();
        let (done1, _seen1) = recorder();
        let (done2, _seen2) = recorder();
        // Job 1 has 3 chunks of 4096 bytes: chunk 0 in flight, chunk 1 released
        // into `writes` (spending the entire 4096-byte burst), chunk 2 still in
        // `backlog`, followed by live Job 2 in `backlog`.
        let job2 = {
            let mut queues = shared.queues.lock();
            queues.admit_gated(
                Direction::Write,
                [
                    chunk(Direction::Write, 4096),
                    chunk(Direction::Write, 4096),
                    chunk(Direction::Write, 4096),
                ],
                done1,
                Some(IssueGate::new(move || {
                    g.load(std::sync::atomic::Ordering::Acquire)
                })),
                now,
            );
            let job2 = queues.admit(
                Direction::Write,
                [chunk(Direction::Write, 4096)],
                done2,
                now,
            );
            // Release chunk 0 and claim it in flight, leaving chunk 1 and chunk 2 in backlog.
            queues.release_write();
            let _inflight = queues.next(shared.limits).unwrap();
            job2
        };
        // Start pacer with burst = 4096 and rate = 1 B/s: it immediately spends
        // the burst releasing chunk 1 into `writes`, leaving chunk 2 in backlog.
        struct CloseQueuesOnDrop<'a>(&'a Shared);
        impl Drop for CloseQueuesOnDrop<'_> {
            fn drop(&mut self) {
                let finished = self.0.queues.lock().close();
                self.0.wake();
                report(finished);
            }
        }
        std::thread::scope(|scope| {
            let pacer_shared = &shared;
            let pacer = scope.spawn(move || pace(pacer_shared, 1, 4096));
            let _cleanup = CloseQueuesOnDrop(&shared);
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let queues = shared.queues.lock();
                if queues.writes.len() == 1 && queues.backlog.len() == 2 {
                    break;
                }
                assert!(Instant::now() < deadline, "pacer did not release chunk 1");
                drop(queues);
                std::thread::yield_now();
            }
            // Expire job 1's gate and wake the pacer: backlog_front_or_cancel drops
            // chunk 2 (backlog) AND chunk 1 (writes -> refunded 4096 bytes) while
            // `cancelled` stays empty because chunk 0 is still in flight. The pacer
            // must credit that refund immediately and release live Job 2 without
            // waiting ~4096 seconds for the 1 B/s token bucket.
            gate_open.store(false, std::sync::atomic::Ordering::Release);
            shared.wake();
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let queues = shared.queues.lock();
                if queues.writes.len() == 1 && queues.backlog.is_empty() {
                    assert_eq!(queues.writes.front().unwrap().job, job2);
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "pacer failed to credit refund from backlog_front_or_cancel"
                );
                drop(queues);
                std::thread::yield_now();
            }
            drop(_cleanup);
            pacer.join().unwrap();
        });
    }

    #[test]
    fn job_stopped_cancels_queued_siblings_and_refunds_writes_atomically() {
        let mut queues = Queues::default();
        let now = Instant::now();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_gate = calls.clone();
        let (done, seen) = recorder();
        let job = queues.admit_gated(
            Direction::Write,
            [
                chunk(Direction::Write, 4096),
                chunk(Direction::Write, 4096),
                chunk(Direction::Write, 4096),
            ],
            done,
            Some(IssueGate::new(move || {
                // Allow chunk 0 claim (call 0), panic on retry check (call 1),
                // then return true afterwards to verify no sibling can be claimed.
                match calls_gate.fetch_add(1, std::sync::atomic::Ordering::SeqCst) {
                    0 => true,
                    1 => panic!("transient gate panic"),
                    _ => true,
                }
            })),
            now,
        );
        queues.release_write();
        queues.release_write();
        let inflight = queues.next(LIMITS).unwrap();
        assert_eq!(inflight.job, job);
        assert_eq!(queues.writes.len(), 1);
        assert_eq!(queues.backlog.len(), 1);

        assert!(queues.job_stopped(job));
        assert_eq!(queues.drain_deferred_panics().len(), 1);
        assert!(queues.writes.is_empty());
        assert!(queues.backlog.is_empty());
        assert_eq!(queues.take_refunded_write_bytes(), 4096);

        let mut cancelled = Vec::new();
        assert_eq!(queues.next_or_cancel(LIMITS, &mut cancelled), None);
        assert!(cancelled.is_empty());

        let retired = queues.finish(inflight, Err(IoError::Cancelled)).unwrap();
        report(vec![retired]);
        assert_eq!(*seen.lock(), vec![Err(IoError::Cancelled)]);
    }

    #[test]
    fn pacer_rechecks_gated_backlog_head_without_external_wake() {
        const BURST: usize = 262_144; // 256 KiB -> 16 s refill at 16 KiB/s
        const SMALL: usize = 4096; // 4 KiB -> 250 ms refill at 16 KiB/s
        const RATE: u64 = 16_384;

        let shared = Arc::new(Shared::new(
            Limits {
                depth: 4,
                write_depth: 4,
            },
            None,
        ));
        let now = Instant::now();
        let (done_burst, _seen_burst) = recorder();
        let (done_gated, seen_gated) = recorder();
        let (done_live, _seen_live) = recorder();
        let gate_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let gate_calls_pacer = gate_calls.clone();

        let live_job = {
            let mut queues = shared.queues.lock();
            // Spend the entire 256 KiB burst immediately.
            queues.admit(
                Direction::Write,
                [chunk(Direction::Write, BURST)],
                done_burst,
                now,
            );
            // Queue a 256 KiB gated write (16 s token deficit) that returns
            // `true` on the pacer's first check—forcing entry into the capped
            // wait—and `false` on the second check with no external wake,
            // followed by a live 4 KiB write (250 ms).
            queues.admit_gated(
                Direction::Write,
                [chunk(Direction::Write, BURST)],
                done_gated,
                Some(IssueGate::new(move || {
                    gate_calls_pacer.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0
                })),
                now,
            );
            queues.admit(
                Direction::Write,
                [chunk(Direction::Write, SMALL)],
                done_live,
                now,
            )
        };

        struct CloseQueuesOnDrop<'a>(&'a Shared);
        impl Drop for CloseQueuesOnDrop<'_> {
            fn drop(&mut self) {
                let finished = self.0.queues.lock().close();
                self.0.wake();
                report(finished);
            }
        }

        std::thread::scope(|scope| {
            let pacer_shared = &shared;
            let pacer = scope.spawn(move || pace(pacer_shared, RATE, BURST));
            let _cleanup = CloseQueuesOnDrop(&shared);

            // Send NO further wakes: the pacer must evaluate the gated head as
            // open, enter the capped 25 ms wait, wake on its own to recheck,
            // cancel the 256 KiB write, and release the 4 KiB live write well
            // before the 16-second deficit would have refilled.
            let deadline = Instant::now() + Duration::from_secs(3);
            loop {
                let queues = shared.queues.lock();
                if queues.writes.iter().any(|c| c.job == live_job) {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "pacer stalled live 4 KiB write behind expired 256 KiB gated head"
                );
                drop(queues);
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(
                gate_calls.load(std::sync::atomic::Ordering::SeqCst) >= 2,
                "pacer must enter the capped wait after seeing an open gated head"
            );
            assert_eq!(*seen_gated.lock(), vec![Err(IoError::Cancelled)]);
            drop(_cleanup);
            pacer.join().unwrap();
        });
    }

    #[test]
    fn abandoned_inflight_job_entry_isolates_panicking_gate_drop_on_teardown() {
        struct PanicOnDrop(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Release);
                panic!("abandoned gate destructor panicked");
            }
        }

        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let guard = PanicOnDrop(dropped.clone());
        let mut queues = Queues::default();
        let (done, _seen) = recorder();
        queues.admit_gated(
            Direction::Read,
            [chunk(Direction::Read, 4096)],
            done,
            Some(IssueGate::new(move || {
                let _ = &guard;
                true
            })),
            Instant::now(),
        );
        // Claim the chunk in flight, then simulate a fatal backend breakdown
        // that leaves the in-flight entry in `queues.jobs` until `Queues` drops.
        let _inflight = queues.next(LIMITS).unwrap();
        let finished = queues.break_down();
        assert!(finished.is_empty());
        assert_eq!(queues.jobs.len(), 1);

        // Dropping `queues` (even during an active unwind) must not unwind or abort.
        let outer = panic::catch_unwind(AssertUnwindSafe(move || {
            let _queues = queues;
            panic!("outer unwind");
        }));
        assert!(outer.is_err());
        assert!(dropped.load(std::sync::atomic::Ordering::Acquire));
    }
}
