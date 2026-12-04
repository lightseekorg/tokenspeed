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
    sync::{
        atomic::{AtomicBool, AtomicI64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

use crate::executor::{Direction, IoError, JobReport, Pressure, Stats};

/// What a job runs once it ended: its report.
pub(crate) type Done = Box<dyn FnOnce(JobReport) + Send>;

/// Lock-free virtual clock for driving [`IssueGate`] deadlines in tests or
/// virtual-time harnesses without user callbacks.
#[derive(Clone, Debug)]
pub struct IssueClock {
    origin: Instant,
    offset_nanos: Arc<AtomicI64>,
}

impl IssueClock {
    /// Creates a virtual clock initialized to `origin`.
    pub fn new(origin: Instant) -> Self {
        Self {
            origin,
            offset_nanos: Arc::new(AtomicI64::new(0)),
        }
    }

    /// Returns the clock's current virtual instant.
    pub fn now(&self) -> Instant {
        let offset = self.offset_nanos.load(Ordering::Acquire);
        if offset >= 0 {
            self.origin + Duration::from_nanos(offset as u64)
        } else {
            self.origin
                .checked_sub(Duration::from_nanos(offset.unsigned_abs()))
                .unwrap_or(self.origin)
        }
    }

    /// Sets the clock to `at`.
    pub fn set(&self, at: Instant) {
        let offset = if at >= self.origin {
            i64::try_from(at.duration_since(self.origin).as_nanos()).unwrap_or(i64::MAX)
        } else {
            let behind = self.origin.duration_since(at).as_nanos();
            match i64::try_from(behind) {
                Ok(v) => -v,
                Err(_) => i64::MIN,
            }
        };
        self.offset_nanos.store(offset, Ordering::Release);
    }

    /// Advances the clock forward by `delta`.
    pub fn advance(&self, delta: Duration) {
        let add = i64::try_from(delta.as_nanos()).unwrap_or(i64::MAX);
        let mut cur = self.offset_nanos.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(add);
            match self.offset_nanos.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[derive(Clone, Debug)]
enum GateDeadline {
    Monotonic(Instant),
    Clock { clock: IssueClock, limit: Instant },
}

/// Structured, executor-owned gate governing whether queued chunks of a
/// submitted batch may still be admitted, released from write pacing, claimed
/// for issue, or retried.
///
/// Contains only executor-owned synchronization primitives (an optional
/// cancellation flag and an optional deadline), so evaluation and teardown run
/// atomically under the queue lock with zero user code, zero user destructors,
/// zero panic risk, and no window between check and claim.
#[derive(Clone, Debug, Default)]
pub struct IssueGate {
    cancelled: Option<Arc<AtomicBool>>,
    deadline: Option<GateDeadline>,
}

impl IssueGate {
    /// Creates an open gate; refine it with [`Self::with_cancel_flag`],
    /// [`Self::with_deadline`], or [`Self::with_clock_deadline`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a gate that closes once `cancelled` is set to `true`.
    pub fn cancel_flag(cancelled: Arc<AtomicBool>) -> Self {
        Self::default().with_cancel_flag(cancelled)
    }

    /// Creates a gate that closes once `Instant::now() >= deadline`.
    pub fn deadline(deadline: Instant) -> Self {
        Self::default().with_deadline(deadline)
    }

    /// Creates a gate that closes once `clock.now() >= deadline`.
    pub fn clock_deadline(clock: IssueClock, deadline: Instant) -> Self {
        Self::default().with_clock_deadline(clock, deadline)
    }

    /// Closes this gate whenever `cancelled` becomes `true`.
    pub fn with_cancel_flag(mut self, cancelled: Arc<AtomicBool>) -> Self {
        self.cancelled = Some(cancelled);
        self
    }

    /// Closes this gate once `Instant::now() >= deadline`.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(GateDeadline::Monotonic(deadline));
        self
    }

    /// Closes this gate once `clock.now() >= deadline`.
    pub fn with_clock_deadline(mut self, clock: IssueClock, deadline: Instant) -> Self {
        self.deadline = Some(GateDeadline::Clock {
            clock,
            limit: deadline,
        });
        self
    }

    /// Returns `true` while neither the cancellation flag nor the deadline has
    /// tripped.
    pub fn is_open(&self) -> bool {
        if let Some(cancelled) = &self.cancelled {
            if cancelled.load(Ordering::Acquire) {
                return false;
            }
        }
        match &self.deadline {
            None => true,
            Some(GateDeadline::Monotonic(limit)) => Instant::now() < *limit,
            Some(GateDeadline::Clock { clock, limit }) => clock.now() < *limit,
        }
    }

    fn backlog_recheck_cap(&self, now: Instant) -> Duration {
        match &self.deadline {
            Some(GateDeadline::Monotonic(limit)) => limit
                .saturating_duration_since(now)
                .min(GATED_BACKLOG_RECHECK_CAP),
            _ => GATED_BACKLOG_RECHECK_CAP,
        }
    }
}

/// Retired job handed out of the queue lock so its callback always runs outside
/// the lock.
pub(crate) struct RetiredJob {
    pub(crate) done: Done,
    pub(crate) report: JobReport,
}

/// Jobs that ended under the lock, reported after it is released.
pub(crate) type Finished = Vec<RetiredJob>;

const MAX_SECONDARY_PANIC_DROPS: usize = 4;

fn forget_opaque_panic(payload: Box<dyn std::any::Any + Send>) {
    match payload.downcast::<String>() {
        Ok(msg) => drop(msg),
        Err(payload) => match payload.downcast::<&'static str>() {
            Ok(msg) => drop(msg),
            Err(payload) => std::mem::forget(payload),
        },
    }
}

/// Drop a caught panic payload outside locks while isolating secondary panics
/// thrown by payload destructors. Disposes ordinary secondary payloads (such as
/// an owned `Arc<Executor>`) in their own unwind boundary up to a small depth
/// bound before forgetting only recursively panicking opaque payloads.
pub(crate) fn drop_panic_payload(mut payload: Box<dyn std::any::Any + Send>) {
    for _ in 0..MAX_SECONDARY_PANIC_DROPS {
        match panic::catch_unwind(AssertUnwindSafe(move || drop(payload))) {
            Ok(()) => return,
            Err(secondary) => payload = secondary,
        }
    }
    forget_opaque_panic(payload);
}

/// Deliver every retired callback outside the queue lock, isolating panics per
/// job so a failing cancellation or completion callback never drops later
/// reports or strands already-claimed live work.
pub(crate) fn report(finished: impl IntoIterator<Item = RetiredJob>) {
    for retired in finished {
        let RetiredJob { done, report } = retired;
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| done(report))) {
            if let Err(log_payload) = panic::catch_unwind(AssertUnwindSafe(|| {
                tracing::error!("disk completion callback panicked");
            })) {
                drop_panic_payload(log_payload);
            }
            drop_panic_payload(payload);
        }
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
        let mut finished = Finished::new();
        let chunk = self.next_or_cancel(limits, &mut finished);
        debug_assert!(finished.is_empty());
        chunk
    }

    /// Atomically claim the next eligible chunk under the queue lock, cancelling
    /// any gated job whose cancellation flag or deadline has already tripped
    /// before moving a chunk into flight.
    pub(crate) fn next_or_cancel(
        &mut self,
        limits: Limits,
        finished: &mut Finished,
    ) -> Option<Chunk> {
        loop {
            if self.broken || self.inflight_reads + self.inflight_writes >= limits.depth {
                return None;
            }
            let (from_reads, chunk) = if let Some(&chunk) = self.reads.front() {
                (true, chunk)
            } else if self.inflight_writes < limits.write_depth {
                let &chunk = self.writes.front()?;
                (false, chunk)
            } else {
                return None;
            };
            let open = self
                .jobs
                .get(&chunk.job)
                .expect("a queued chunk's job")
                .should_issue
                .as_ref()
                .is_none_or(IssueGate::is_open);
            if !open {
                if let Some(retired) = self.cancel(chunk.job) {
                    finished.push(retired);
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

    /// Atomically check under the queue lock whether an in-flight job has
    /// already been cancelled, recorded a fatal sibling error, or tripped its
    /// issue gate. If the gate tripped, marks the job cancelled and drops any
    /// remaining queued sibling chunks (refunding paced write bytes).
    pub(crate) fn is_job_stopped(&mut self, job: u64) -> bool {
        let Some(entry) = self.jobs.get_mut(&job) else {
            return false;
        };
        if entry.cancelled || entry.error.is_some() {
            return true;
        }
        if entry.should_issue.as_ref().is_none_or(IssueGate::is_open) {
            return false;
        }
        entry.cancelled = true;
        if entry.queued > 0 {
            entry.queued = 0;
            self.drop_queued(job);
        }
        true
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
    /// In-flight jobs never report, so whatever they name stays held.
    pub(crate) fn break_down(&mut self) -> Finished {
        self.broken = true;
        let finished = self.close();
        for entry in self.jobs.values_mut() {
            entry.should_issue = None;
        }
        finished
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

    /// Atomically inspect the next write waiting for the byte budget under the
    /// queue lock, cancelling any gated head that has already expired or been
    /// cancelled. Returns `(chunk_len, gated_recheck_cap)`.
    fn backlog_front_or_cancel(
        &mut self,
        now: Instant,
        finished: &mut Finished,
    ) -> Option<(usize, Option<Duration>)> {
        loop {
            let &chunk = self.backlog.front()?;
            let gate = self
                .jobs
                .get(&chunk.job)
                .expect("a queued chunk's job")
                .should_issue
                .as_ref();
            match gate {
                Some(gate) if !gate.is_open() => {
                    if let Some(retired) = self.cancel(chunk.job) {
                        finished.push(retired);
                    }
                }
                Some(gate) => return Some((chunk.len, Some(gate.backlog_recheck_cap(now)))),
                None => return Some((chunk.len, None)),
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
        entry.should_issue = None;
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

    /// Claim the next eligible chunk without blocking, atomically cancelling
    /// any gated job whose cancellation flag or deadline has tripped before
    /// claiming and reporting cancelled jobs outside the queue lock.
    pub(crate) fn claim_nonblocking(&self, limits: Limits) -> Option<Chunk> {
        let mut finished = Finished::new();
        let (chunk, refunded_writes) = {
            let mut queues = self.queues.lock();
            let refunded_before = queues.refunded_write_bytes();
            let chunk = queues.next_or_cancel(limits, &mut finished);
            let refunded = queues.refunded_write_bytes() > refunded_before;
            (chunk, refunded)
        };
        if !finished.is_empty() || refunded_writes {
            self.work.notify_all();
        }
        if !finished.is_empty() {
            report(finished);
        }
        chunk
    }

    /// Block until a chunk is claimed or the queues close and drain, atomically
    /// evaluating structured issue gates under the queue lock and reporting
    /// cancelled jobs outside the lock.
    pub(crate) fn claim_blocking(&self) -> Option<Chunk> {
        let mut finished = Finished::new();
        loop {
            let (chunk, stop, refunded_writes) = {
                let mut queues = self.queues.lock();
                loop {
                    let refunded_before = queues.refunded_write_bytes();
                    if let Some(chunk) = queues.next_or_cancel(self.limits, &mut finished) {
                        let refunded = queues.refunded_write_bytes() > refunded_before;
                        break (Some(chunk), false, refunded);
                    }
                    let refunded = queues.refunded_write_bytes() > refunded_before;
                    if !finished.is_empty() || refunded {
                        let stop = queues.closing() && queues.drained();
                        break (None, stop, refunded);
                    }
                    if queues.closing() && queues.drained() {
                        break (None, true, false);
                    }
                    self.work.wait(&mut queues);
                }
            };
            if !finished.is_empty() || refunded_writes {
                self.work.notify_all();
            }
            if !finished.is_empty() {
                report(std::mem::take(&mut finished));
            }
            if chunk.is_some() || stop {
                return chunk;
            }
        }
    }

    /// Atomically check whether an in-flight job has already been cancelled,
    /// failed, or tripped its issue gate, dropping any remaining queued sibling
    /// chunks and waking the pacer if paced writes were refunded.
    pub(crate) fn is_job_stopped(&self, job: u64) -> bool {
        let (stopped, refunded_writes) = {
            let mut queues = self.queues.lock();
            let refunded_before = queues.refunded_write_bytes();
            let stopped = queues.is_job_stopped(job);
            let refunded = queues.refunded_write_bytes() > refunded_before;
            (stopped, refunded)
        };
        if refunded_writes {
            self.work.notify_all();
        }
        stopped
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
    let mut finished = Finished::new();
    let mut queues = shared.queues.lock();
    loop {
        if queues.closing() {
            return;
        }
        let refund = queues.take_refunded_write_bytes();
        if refund > 0 {
            bucket.refund(refund);
        }
        let now = Instant::now();
        let next = queues.backlog_front_or_cancel(now, &mut finished);
        let cancel_refund = queues.take_refunded_write_bytes();
        if cancel_refund > 0 {
            bucket.refund(cancel_refund);
        }
        if !finished.is_empty() {
            let to_report = std::mem::take(&mut finished);
            drop(queues);
            shared.wake();
            report(to_report);
            queues = shared.queues.lock();
            continue;
        }
        match next {
            None => shared.work.wait(&mut queues),
            Some((len, recheck_cap)) => match bucket.take(len, now) {
                Ok(()) => {
                    queues.release_write();
                    drop(queues);
                    shared.wake();
                    queues = shared.queues.lock();
                }
                Err(wait) => {
                    let wait = match recheck_cap {
                        Some(cap) => wait.min(cap),
                        None => wait,
                    };
                    shared.work.wait_for(&mut queues, wait);
                }
            },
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
        let shared = Arc::new(Shared::new(LIMITS, None));
        let now = Instant::now();
        let cancelled = Arc::new(AtomicBool::new(true));
        let (done1, seen1) = recorder();
        let (done2, seen2) = recorder();
        {
            let mut queues = shared.queues.lock();
            queues.admit_gated(
                Direction::Write,
                [chunk(Direction::Write, 4096)],
                done1,
                Some(IssueGate::cancel_flag(cancelled)),
                now,
            );
            queues.admit(
                Direction::Write,
                [chunk(Direction::Write, 4096)],
                done2,
                now,
            );
        }

        // Pacer cancels expired backlog head without debiting the bucket and
        // releases live job 2 immediately.
        struct CloseOnDrop<'a>(&'a Shared);
        impl Drop for CloseOnDrop<'_> {
            fn drop(&mut self) {
                let finished = self.0.queues.lock().close();
                self.0.wake();
                report(finished);
            }
        }
        std::thread::scope(|scope| {
            let pacer_shared = &shared;
            let pacer = scope.spawn(move || pace(pacer_shared, 1, 4096));
            let _cleanup = CloseOnDrop(&shared);
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if shared.queues.lock().writes.len() == 1 && seen1.lock().len() == 1 {
                    break;
                }
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            assert_eq!(*seen1.lock(), vec![Err(IoError::Cancelled)]);

            let j2 = shared.claim_nonblocking(LIMITS).unwrap();
            let retired = shared.queues.lock().finish(j2, Ok(()));
            report(retired);
            assert_eq!(*seen2.lock(), vec![Ok(())]);
            drop(_cleanup);
            pacer.join().unwrap();
        });

        // Post-release expiry on a fresh single-threaded Shared refunds the
        // debited write bytes deterministically without any concurrent pacer.
        let post_shared = Shared::new(LIMITS, None);
        let clock = IssueClock::new(now);
        let cutoff = now + Duration::from_millis(10);
        let (done3, seen3) = recorder();
        {
            let mut queues = post_shared.queues.lock();
            queues.admit_gated(
                Direction::Write,
                [chunk(Direction::Write, 4096)],
                done3,
                Some(IssueGate::clock_deadline(clock.clone(), cutoff)),
                now,
            );
            queues.release_write();
        }
        // Advance virtual clock right to cutoff before claiming: atomic check
        // under the queue lock must cancel job 3 and refund 4096 bytes.
        clock.set(cutoff);
        assert_eq!(post_shared.claim_nonblocking(LIMITS), None);
        assert_eq!(post_shared.queues.lock().take_refunded_write_bytes(), 4096);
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
        let cancelled = Arc::new(AtomicBool::new(false));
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
                Some(IssueGate::cancel_flag(cancelled.clone())),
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
            // Cancel job 1's gate and wake the pacer: backlog_front_or_cancel drops
            // chunk 2 (backlog) AND chunk 1 (writes -> refunded 4096 bytes) while
            // `finished` stays empty because chunk 0 is still in flight. The pacer
            // must credit that refund immediately and release live Job 2 without
            // waiting ~4096 seconds for the 1 B/s token bucket.
            cancelled.store(true, Ordering::Release);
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
        let shared = Shared::new(LIMITS, None);
        let now = Instant::now();
        let clock = IssueClock::new(now);
        let cutoff = now + Duration::from_millis(50);
        let (done, seen) = recorder();
        let job = {
            let mut queues = shared.queues.lock();
            let job = queues.admit_gated(
                Direction::Write,
                [
                    chunk(Direction::Write, 4096),
                    chunk(Direction::Write, 4096),
                    chunk(Direction::Write, 4096),
                ],
                done,
                Some(IssueGate::clock_deadline(clock.clone(), cutoff)),
                now,
            );
            queues.release_write();
            queues.release_write();
            job
        };
        let inflight = shared.claim_nonblocking(LIMITS).unwrap();
        assert_eq!(inflight.job, job);
        assert!(!shared.is_job_stopped(job));
        assert_eq!(shared.queues.lock().writes.len(), 1);
        assert_eq!(shared.queues.lock().backlog.len(), 1);

        // Expire the deadline: is_job_stopped atomically stops the job, drops
        // queued siblings, and refunds the already-paced write chunk.
        clock.set(cutoff);
        assert!(shared.is_job_stopped(job));
        {
            let mut queues = shared.queues.lock();
            assert!(queues.writes.is_empty());
            assert!(queues.backlog.is_empty());
            assert_eq!(queues.take_refunded_write_bytes(), 4096);
        }
        assert_eq!(shared.claim_nonblocking(LIMITS), None);

        let retired = shared
            .queues
            .lock()
            .finish(inflight, Err(IoError::Cancelled));
        report(retired);
        assert_eq!(*seen.lock(), vec![Err(IoError::Cancelled)]);
    }

    #[test]
    fn is_job_stopped_observes_cancel_and_sibling_error_atomically() {
        let shared = Shared::new(LIMITS, None);
        let now = Instant::now();
        // 1. Committed cancellation stops retry even while gate stays open.
        let (done1, seen1) = recorder();
        let job1 = {
            let mut queues = shared.queues.lock();
            queues.admit_gated(
                Direction::Read,
                [chunk(Direction::Read, 4096)],
                done1,
                Some(IssueGate::new()),
                now,
            )
        };
        let c1 = shared.claim_nonblocking(LIMITS).unwrap();
        assert!(!shared.is_job_stopped(job1));
        assert!(shared.queues.lock().cancel(job1).is_none());
        assert!(shared.is_job_stopped(job1));
        let retired1 = shared.queues.lock().finish(c1, Err(IoError::Cancelled));
        report(retired1);
        assert_eq!(*seen1.lock(), vec![Err(IoError::Cancelled)]);

        // 2. Sibling I/O error stops retry even while gate stays open, and
        //    preserves I/O error precedence over cancellation.
        let (done2, seen2) = recorder();
        let job2 = {
            let mut queues = shared.queues.lock();
            queues.admit_gated(
                Direction::Read,
                [chunk(Direction::Read, 4096), chunk(Direction::Read, 4096)],
                done2,
                Some(IssueGate::new()),
                now,
            )
        };
        let c2a = shared.claim_nonblocking(LIMITS).unwrap();
        let c2b = shared.claim_nonblocking(LIMITS).unwrap();
        assert!(!shared.is_job_stopped(job2));
        assert!(shared
            .queues
            .lock()
            .finish(c2a, Err(IoError::Os(libc::EIO)))
            .is_none());
        assert!(shared.is_job_stopped(job2));
        let retired2 = shared.queues.lock().finish(c2b, Err(IoError::Cancelled));
        report(retired2);
        assert_eq!(*seen2.lock(), vec![Err(IoError::Os(libc::EIO))]);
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

        let live_job = {
            let mut queues = shared.queues.lock();
            // Spend the entire 256 KiB burst immediately.
            queues.admit(
                Direction::Write,
                [chunk(Direction::Write, BURST)],
                done_burst,
                now,
            );
            // Queue a 256 KiB gated write (16 s token deficit) with a 40 ms
            // monotonic deadline, followed by a live 4 KiB write (250 ms).
            queues.admit_gated(
                Direction::Write,
                [chunk(Direction::Write, BURST)],
                done_gated,
                Some(IssueGate::deadline(now + Duration::from_millis(40))),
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

            // Send NO further wakes: the pacer must wake on its bounded wait,
            // observe the expired 40 ms deadline, cancel the 256 KiB write, and
            // release the 4 KiB live write well before the 16-second deficit.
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
            assert_eq!(*seen_gated.lock(), vec![Err(IoError::Cancelled)]);
            drop(_cleanup);
            pacer.join().unwrap();
        });
    }

    #[test]
    fn secondary_owning_panic_payload_is_dropped_by_report() {
        struct OwnedResource(Arc<AtomicBool>);
        impl Drop for OwnedResource {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        struct PanickingPrimaryPayload(Option<OwnedResource>);
        impl Drop for PanickingPrimaryPayload {
            fn drop(&mut self) {
                if let Some(res) = self.0.take() {
                    panic::panic_any(res);
                }
            }
        }

        let secondary_dropped = Arc::new(AtomicBool::new(false));
        let flag = secondary_dropped.clone();
        let retired = RetiredJob {
            done: Box::new(move |_| {
                panic::panic_any(PanickingPrimaryPayload(Some(OwnedResource(flag))));
            }),
            report: JobReport {
                outcome: Ok(()),
                queued: None,
                elapsed: Duration::ZERO,
            },
        };
        report(std::iter::once(retired));
        assert!(
            secondary_dropped.load(Ordering::Acquire),
            "ordinary owning secondary panic payload must be dropped and released"
        );
    }
}
