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
    io,
    os::fd::{AsRawFd, OwnedFd, RawFd},
    panic::{self, AssertUnwindSafe},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

use crate::executor::{Direction, IoError, JobReport, Pressure, RowOutcome, Stats};

/// What a job runs once it ended: its report.
pub(crate) type Done = Box<dyn FnOnce(JobReport) + Send>;

/// Jobs that ended under the lock, reported after it is released.
pub(crate) type Finished = Vec<(Done, JobReport)>;

/// Deliver the whole batch before propagating a callback panic. Returns true
/// if a panic was caught while the reporting thread was already unwinding.
pub(crate) fn report(finished: Finished) -> bool {
    report_with_on_panic(finished, || {})
}

/// Deliver the whole batch before propagating a callback panic, invoking
/// `on_panic` as soon as each panic is caught so callers can record fault
/// state before later callbacks run. Returns true if a panic was caught while
/// the reporting thread was already unwinding.
pub(crate) fn report_with_on_panic(finished: Finished, on_panic: impl FnMut()) -> bool {
    let Some(payload) = report_catching_with_on_panic(finished, on_panic) else {
        return false;
    };
    if !thread::panicking() {
        panic::resume_unwind(payload);
    }
    tracing::error!(
        panic = panic_message(payload.as_ref()),
        "disk completion callback panicked while thread is already unwinding"
    );
    discard_panic(payload);
    true
}

/// Deliver every callback in `finished` without unwinding, returning the first
/// caught panic payload (if any) so callers can drain in-flight kernel I/O
/// before resuming the unwind.
pub(crate) fn report_catching(finished: Finished) -> Option<Box<dyn std::any::Any + Send>> {
    report_catching_with_on_panic(finished, || {})
}

pub(crate) fn report_catching_with_on_panic(
    finished: Finished,
    mut on_panic: impl FnMut(),
) -> Option<Box<dyn std::any::Any + Send>> {
    let mut first_panic = None;
    for (done, report) in finished {
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| done(report))) {
            on_panic();
            if first_panic.is_none() {
                first_panic = Some(payload);
            } else {
                tracing::error!(
                    panic = panic_message(payload.as_ref()),
                    "additional disk completion callback panicked"
                );
                discard_panic(payload);
            }
        }
    }
    first_panic
}

pub(crate) fn discard_panic(payload: Box<dyn std::any::Any + Send>) {
    // A panic payload can have a destructor that panics as well.
    if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| drop(payload))) {
        std::mem::forget(payload);
    }
}

pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        msg
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.as_str()
    } else {
        "<non-string panic payload>"
    }
}

/// One request to the kernel: `len` bytes between `file_offset` and
/// `address`, all inside the registered memory piece indexed by `piece`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub job: u64,
    pub io_index: usize,
    pub direction: Direction,
    pub file_offset: u64,
    pub address: usize,
    pub len: usize,
    pub piece: u16,
}

#[derive(Default)]
struct RowProgress {
    remaining: usize,
    failed: bool,
}

/// Device-fault jobs in one direction without an intervening success.
const DEVICE_FAULT_LIMIT: u8 = 4;

struct JobEntry {
    direction: Direction,
    bytes: u64,
    submitted_at: Instant,
    /// When its first chunk went to the kernel.
    issued_at: Option<Instant>,
    queued: usize,
    inflight: usize,
    unretired: bool,
    error: Option<IoError>,
    rows: Vec<RowProgress>,
    has_device_fault: bool,
    cancelled: bool,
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
    next_job: u64,
    closing: bool,
    broken: bool,
    unretired: bool,
    degraded: bool,
    read_fault_streak: u8,
    write_fault_streak: u8,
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
        self.next_job += 1;
        let job = self.next_job;
        let mut queued = 0;
        let mut bytes = 0;
        let mut rows = Vec::<RowProgress>::new();
        for chunk in chunks {
            let chunk = Chunk { job, ..chunk };
            if chunk.io_index >= rows.len() {
                rows.resize_with(chunk.io_index + 1, RowProgress::default);
            }
            rows[chunk.io_index].remaining += 1;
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
                unretired: false,
                error: None,
                rows,
                has_device_fault: false,
                cancelled: false,
                done: Some(done),
            },
        );
        job
    }

    /// The next chunk to issue within `limits`, now counted in flight.
    pub(crate) fn next(&mut self, limits: Limits) -> Option<Chunk> {
        if self.closing || self.inflight_reads + self.inflight_writes >= limits.depth {
            return None;
        }
        let chunk = match self.reads.pop_front() {
            Some(chunk) => chunk,
            None if self.inflight_writes < limits.write_depth => self.writes.pop_front()?,
            None => return None,
        };
        match chunk.direction {
            Direction::Read => self.inflight_reads += 1,
            Direction::Write => self.inflight_writes += 1,
        }
        self.inflight_bytes += chunk.len as u64;
        let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
        entry.queued -= 1;
        entry.inflight += 1;
        entry.issued_at.get_or_insert_with(Instant::now);
        Some(chunk)
    }

    /// Retire a chunk, reporting its job and any jobs cancelled by the breaker.
    pub(crate) fn finish(
        &mut self,
        chunk: Chunk,
        result: Result<(), IoError>,
        finished: &mut Finished,
    ) {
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
        let row = &mut entry.rows[chunk.io_index];
        if let Err(error) = result {
            match error {
                IoError::Cancelled => entry.cancelled = true,
                error => {
                    row.failed |= error.confirms_row_failure(chunk.direction);
                    entry.has_device_fault |= error.is_device_fault();
                    entry.error.get_or_insert(error);
                }
            }
            // Stop issuing the rest of the failed or cancelled job.
            if entry.queued > 0 {
                entry.queued = 0;
                self.drop_queued(chunk.job);
            }
        } else {
            row.remaining -= 1;
        }
        if let Some(job) = self.end_if_retired(chunk.job) {
            finished.push(job);
            if !self.degraded
                && (self.read_fault_streak == DEVICE_FAULT_LIMIT
                    || self.write_fault_streak == DEVICE_FAULT_LIMIT)
            {
                finished.extend(self.degrade());
            }
        }
    }

    /// A completed short or transient request only needs another SQE while
    /// its job is still active.
    pub(crate) fn can_retry(&self, chunk: Chunk) -> bool {
        let entry = &self.jobs[&chunk.job];
        !self.closing && !entry.cancelled && entry.error.is_none()
    }

    /// Stop issuing `job`'s chunks; returns it if nothing of it is in flight.
    pub(crate) fn cancel(&mut self, job: u64) -> Option<(Done, JobReport)> {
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
        self.cancel_queued()
    }

    /// Cancel chunks still waiting for issuance. Jobs with issued chunks
    /// report once those chunks retire.
    pub(crate) fn cancel_queued(&mut self) -> Finished {
        self.reads.clear();
        self.writes.clear();
        self.backlog.clear();
        let mut retired = Vec::new();
        for (&job, entry) in &mut self.jobs {
            entry.cancelled = true;
            entry.queued = 0;
            if entry.inflight == 0 {
                retired.push(job);
            }
        }
        retired
            .into_iter()
            .filter_map(|job| self.end_if_retired(job))
            .collect()
    }

    /// The backend can no longer reap what it issued: issue nothing more.
    /// Live sibling workers can still retire the chunks they are handling;
    /// unretired jobs never report, so whatever they name stays held.
    pub(crate) fn break_down(&mut self) -> Finished {
        self.mark_broken();
        self.close()
    }

    /// Stop admission and issuance during unwind. Close cancels queued jobs.
    pub(crate) fn mark_broken(&mut self) {
        self.broken = true;
        self.degraded = true;
        self.closing = true;
    }

    /// Keep issued work whose retirement the worker could not establish.
    pub(crate) fn retain_unretired(&mut self, chunk: Chunk) {
        let entry = self
            .jobs
            .get_mut(&chunk.job)
            .expect("an issued chunk's job");
        debug_assert_ne!(entry.inflight, 0);
        entry.unretired = true;
        self.unretired = true;
    }

    pub(crate) fn unretired(&self) -> bool {
        self.unretired
    }

    pub(crate) fn job_unretired(&self, job: u64) -> bool {
        self.jobs.get(&job).is_some_and(|entry| entry.unretired)
    }

    pub(crate) fn degrade(&mut self) -> Finished {
        self.degraded = true;
        self.close()
    }

    pub(crate) fn degraded(&self) -> bool {
        self.degraded
    }

    pub(crate) fn has_inflight(&self) -> bool {
        self.inflight_reads != 0 || self.inflight_writes != 0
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

    /// The size of the next write waiting for the byte budget.
    pub(crate) fn backlog_front(&self) -> Option<usize> {
        self.backlog.front().map(|chunk| chunk.len)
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
        for queue in [&mut self.reads, &mut self.writes, &mut self.backlog] {
            queue.retain(|chunk| chunk.job != job);
        }
    }

    fn end_if_retired(&mut self, job: u64) -> Option<(Done, JobReport)> {
        let entry = self.jobs.get(&job)?;
        if entry.queued > 0 || entry.inflight > 0 {
            return None;
        }
        let mut entry = self.jobs.remove(&job).expect("the job just found");
        let outcome = entry.outcome();
        if !self.degraded {
            let streak = match entry.direction {
                Direction::Read => &mut self.read_fault_streak,
                Direction::Write => &mut self.write_fault_streak,
            };
            if entry.has_device_fault {
                *streak += 1;
            } else if outcome.is_ok() {
                *streak = 0;
            }
        }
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
            rows: entry
                .rows
                .into_iter()
                .map(|row| {
                    if row.failed {
                        RowOutcome::Failed
                    } else if row.remaining == 0 {
                        RowOutcome::Ok
                    } else {
                        RowOutcome::Skipped
                    }
                })
                .collect(),
            queued: entry
                .issued_at
                .map(|issued| issued.duration_since(entry.submitted_at)),
            elapsed: entry.submitted_at.elapsed(),
        };
        Some((entry.done.take().expect("a job reports once"), report))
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
    /// Set once the executor can no longer prove kernel I/O retired.
    unretired: AtomicBool,
}

impl Shared {
    pub(crate) fn new(limits: Limits, eventfd: Option<OwnedFd>) -> Self {
        Self {
            queues: Mutex::new(Queues::default()),
            work: Condvar::new(),
            limits,
            eventfd,
            unretired: AtomicBool::new(false),
        }
    }

    pub(crate) fn break_down(
        &self,
        completed: impl IntoIterator<Item = (Chunk, Result<(), IoError>)>,
        unsubmitted: impl IntoIterator<Item = Chunk>,
    ) -> Finished {
        let mut queues = self.queues.lock();
        let mut finished = Vec::new();
        for (chunk, outcome) in completed {
            queues.finish(chunk, outcome, &mut finished);
        }
        finished.extend(queues.break_down());
        // The worker can still retire chunks that no kernel request owns.
        for chunk in unsubmitted {
            queues.finish(chunk, Err(IoError::Cancelled), &mut finished);
        }
        drop(queues);
        self.wake();
        finished
    }

    pub(crate) fn mark_unretired(&self) {
        self.unretired.store(true, Ordering::Release);
    }

    pub(crate) fn unretired(&self) -> bool {
        self.unretired.load(Ordering::Acquire)
    }

    /// Tell every thread the queues changed, returning any fatal eventfd error.
    pub(crate) fn try_wake(&self) -> io::Result<()> {
        self.work.notify_all();
        if let Some(eventfd) = &self.eventfd {
            notify_eventfd(eventfd.as_raw_fd())?;
        }
        Ok(())
    }

    /// Tell every thread the queues changed.
    pub(crate) fn wake(&self) {
        if let Err(error) = self.try_wake() {
            tracing::error!(%error, "signalling the disk executor eventfd failed");
        }
    }
}

const MAX_EVENTFD_EINTR_RETRIES: usize = 64;

fn notify_eventfd(fd: RawFd) -> io::Result<()> {
    let one = 1u64.to_ne_bytes();
    let mut eintr_retries = 0usize;
    loop {
        // SAFETY: the fd is owned by Shared and the stack array holds eight bytes.
        let written = unsafe { libc::write(fd, one.as_ptr().cast(), one.len()) };
        if written == one.len() as isize {
            return Ok(());
        }
        let error = if written < 0 {
            io::Error::last_os_error()
        } else {
            io::Error::new(io::ErrorKind::InvalidData, "short eventfd transfer")
        };
        match error.kind() {
            io::ErrorKind::Interrupted if eintr_retries < MAX_EVENTFD_EINTR_RETRIES => {
                eintr_retries += 1;
                continue;
            }
            // A saturated counter already has a wake-up pending.
            io::ErrorKind::WouldBlock => return Ok(()),
            _ => return Err(error),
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
}

/// The pacer thread: moves writes from the backlog to the issue queue at
/// `rate` bytes per second until the queues close.
pub(crate) fn pace(shared: &Shared, rate: u64, max_chunk: usize) {
    let mut bucket = TokenBucket::new(rate, max_chunk, Instant::now());
    let mut queues = shared.queues.lock();
    loop {
        if queues.closing() {
            return;
        }
        let Some(bytes) = queues.backlog_front() else {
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
            io_index: 0,
            direction,
            file_offset: 0,
            address: 0,
            len,
            piece: 0,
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
        let mut finished = Vec::new();
        queues.finish(first, Err(IoError::Os(libc::EIO)), &mut finished);
        assert!(finished.is_empty());
        // The third chunk is no longer issued: the job failed.
        assert_eq!(queues.next(LIMITS), None);
        queues.finish(second, Err(IoError::Os(libc::ENOSPC)), &mut finished);
        report(finished);
        assert_eq!(*seen.lock(), vec![Err(IoError::Os(libc::EIO))]);
        assert_eq!(queues.stats().failed_jobs, 1);
    }

    #[test]
    fn callback_batch_delivers_every_report_before_resuming_the_first_panic() {
        let mut queues = Queues::default();
        let (tx, rx) = std::sync::mpsc::channel();
        for index in 0..3 {
            let tx = tx.clone();
            queues.admit(
                Direction::Read,
                [chunk(Direction::Read, 1)],
                Box::new(move |report| {
                    tx.send((index, report)).unwrap();
                    match index {
                        0 => panic!("first callback panic"),
                        1 => panic!("second callback panic"),
                        _ => {}
                    }
                }),
                Instant::now(),
            );
        }
        let mut finished = Vec::new();
        let issued = queues.next(LIMITS).unwrap();
        queues.finish(issued, Ok(()), &mut finished);
        finished.extend(queues.close());
        let expected: Vec<_> = finished
            .iter()
            .map(|(_, report)| report.clone())
            .enumerate()
            .collect();
        assert_eq!(expected[0].1.outcome, Ok(()));
        assert_eq!(expected[1].1.outcome, Err(IoError::Cancelled));
        assert_eq!(expected[2].1.outcome, Err(IoError::Cancelled));

        let panic = panic::catch_unwind(AssertUnwindSafe(|| report(finished))).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"first callback panic"));
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn split_rows_track_success_failure_and_skipped_chunks_independently() {
        let mut queues = Queues::default();
        let (done, _) = recorder();
        let chunks = [0, 0, 1, 1, 2, 3, 3, 4].map(|io_index| Chunk {
            io_index,
            ..chunk(Direction::Read, 1)
        });
        queues.admit(Direction::Read, chunks, done, Instant::now());
        let mut finished = Vec::new();
        // Row 0 finishes, then one chunk of row 1 fails while other rows
        // still have chunks in flight. Row 4 was never issued.
        for _ in 0..3 {
            let issued = queues.next(LIMITS).unwrap();
            queues.finish(issued, Ok(()), &mut finished);
        }
        let failed = queues.next(LIMITS).unwrap();
        let healthy = queues.next(LIMITS).unwrap();
        let partial = queues.next(LIMITS).unwrap();
        queues.finish(failed, Err(IoError::Os(libc::EIO)), &mut finished);
        queues.finish(healthy, Ok(()), &mut finished);
        assert!(finished.is_empty());
        assert!(queues.next(LIMITS).is_none());
        queues.finish(partial, Ok(()), &mut finished);
        assert_eq!(
            finished.pop().unwrap().1.rows,
            [
                RowOutcome::Ok,
                RowOutcome::Failed,
                RowOutcome::Ok,
                RowOutcome::Skipped,
                RowOutcome::Skipped
            ],
        );
    }

    #[test]
    fn a_cancelled_retry_preserves_its_siblings_device_fault_in_either_order() {
        let eio = IoError::Os(libc::EIO);
        for cancel_first in [true, false] {
            let mut queues = Queues::default();
            let (done, _) = recorder();
            let job = queues.admit(
                Direction::Read,
                [chunk(Direction::Read, 1), chunk(Direction::Read, 1)],
                done,
                Instant::now(),
            );
            let retry = queues.next(LIMITS).unwrap();
            let sibling = queues.next(LIMITS).unwrap();
            assert_eq!(retry.io_index, sibling.io_index);
            let mut finished = Vec::new();

            if cancel_first {
                assert!(queues.close().is_empty());
                assert!(!queues.can_retry(retry));
                queues.finish(retry, Err(IoError::Cancelled), &mut finished);
                let entry = &queues.jobs[&job];
                assert!(entry.cancelled);
                assert!(!entry.has_device_fault);
                assert!(!entry.rows[retry.io_index].failed);
                assert_eq!(entry.error, None);
                assert!(finished.is_empty());
                queues.finish(sibling, Err(eio.clone()), &mut finished);
            } else {
                queues.finish(sibling, Err(eio.clone()), &mut finished);
                let entry = &queues.jobs[&job];
                assert!(entry.has_device_fault);
                assert!(entry.rows[sibling.io_index].failed);
                assert_eq!(entry.error.as_ref(), Some(&eio));
                assert!(finished.is_empty());
                assert!(!queues.can_retry(retry));
                queues.finish(retry, Err(IoError::Cancelled), &mut finished);
            }

            assert_eq!(finished.len(), 1);
            assert_eq!(finished[0].1.outcome.as_ref(), Err(&eio));
            assert_eq!(finished[0].1.rows, [RowOutcome::Failed]);
            assert_eq!(queues.read_fault_streak, 1);
        }
    }

    fn finish_job(queues: &mut Queues, direction: Direction, error: Option<i32>) {
        let _ = finish_chunks(queues, direction, &[error]);
    }

    fn finish_chunks(
        queues: &mut Queues,
        direction: Direction,
        errors: &[Option<i32>],
    ) -> JobReport {
        let (tx, rx) = std::sync::mpsc::channel();
        queues.admit(
            direction,
            errors.iter().map(|_| chunk(direction, 1)),
            Box::new(move |report| tx.send(report).unwrap()),
            Instant::now(),
        );
        let limits = Limits {
            depth: errors.len(),
            write_depth: errors.len(),
        };
        let mut issued = Vec::new();
        for _ in errors {
            if direction == Direction::Write {
                queues.release_write();
            }
            issued.push(queues.next(limits).unwrap());
        }
        let mut finished = Vec::new();
        for (chunk, error) in issued.into_iter().zip(errors) {
            queues.finish(
                chunk,
                error.map_or(Ok(()), |errno| Err(IoError::Os(errno))),
                &mut finished,
            );
        }
        report(finished);
        rx.try_recv().unwrap()
    }

    #[test]
    fn soft_and_cancelled_chunks_preserve_a_device_fault_streak() {
        for errors in [
            &[Some(libc::EINVAL)][..],
            &[Some(libc::EAGAIN)],
            &[Some(libc::ECANCELED), Some(libc::EINVAL)],
            &[Some(libc::EINVAL), Some(libc::ECANCELED)],
        ] {
            let mut queues = Queues::default();
            for _ in 1..DEVICE_FAULT_LIMIT {
                finish_job(&mut queues, Direction::Read, Some(libc::EIO));
            }
            let report = finish_chunks(&mut queues, Direction::Read, errors);
            assert_eq!(report.outcome, Err(IoError::Os(errors[0].unwrap())));
            assert_eq!(report.rows, [RowOutcome::Skipped]);
            assert!(!queues.degraded());
            finish_job(&mut queues, Direction::Read, Some(libc::EIO));
            assert!(queues.degraded());
        }
    }

    #[test]
    fn mixed_chunk_errors_trip_the_breaker_in_either_order() {
        for soft in [libc::ECANCELED, libc::EINVAL] {
            for (first, second) in [(soft, libc::EIO), (libc::EIO, soft)] {
                let mut queues = Queues::default();
                for _ in 1..DEVICE_FAULT_LIMIT {
                    finish_job(&mut queues, Direction::Write, Some(libc::EIO));
                }
                assert!(!queues.degraded());
                let report =
                    finish_chunks(&mut queues, Direction::Write, &[Some(first), Some(second)]);
                assert_eq!(report.outcome, Err(IoError::Os(first)));
                assert_eq!(report.rows, [RowOutcome::Failed]);
                assert!(queues.degraded());
            }
        }
    }

    #[test]
    fn device_errnos_confirm_row_failure_and_trip_the_breaker() {
        for errno in [
            libc::EIO,
            libc::ENXIO,
            libc::ENODEV,
            libc::ESTALE,
            libc::EROFS,
            libc::ENOSPC,
            libc::EDQUOT,
            libc::EUCLEAN,
            libc::EBADMSG,
            libc::ENOTCONN,
            libc::EREMOTEIO,
            libc::ENOMEDIUM,
        ] {
            let mut queues = Queues::default();
            let error = IoError::Os(errno);
            assert!(error.confirms_row_failure(Direction::Read));
            assert!(error.is_device_fault());
            for fault_count in 1..=DEVICE_FAULT_LIMIT {
                let report = finish_chunks(&mut queues, Direction::Read, &[Some(errno)]);
                assert_eq!(report.outcome, Err(IoError::Os(errno)));
                assert_eq!(report.rows, [RowOutcome::Failed]);
                assert_eq!(queues.degraded(), fault_count == DEVICE_FAULT_LIMIT);
            }
        }
    }

    #[test]
    fn success_clears_only_its_own_active_fault_streak() {
        let mut queues = Queues::default();
        for direction in [Direction::Read, Direction::Write] {
            for _ in 1..DEVICE_FAULT_LIMIT {
                finish_job(&mut queues, direction, Some(libc::EIO));
            }
        }
        finish_job(&mut queues, Direction::Read, None);
        finish_job(&mut queues, Direction::Read, Some(libc::EIO));
        assert!(!queues.degraded());
        finish_job(&mut queues, Direction::Write, Some(libc::EIO));
        assert!(queues.degraded());
    }

    #[test]
    fn each_direction_trips_independently_and_its_own_success_resets_it() {
        for (faulting, healthy) in [
            (Direction::Read, Direction::Write),
            (Direction::Write, Direction::Read),
        ] {
            let mut queues = Queues::default();
            for _ in 1..DEVICE_FAULT_LIMIT {
                finish_job(&mut queues, faulting, Some(libc::EIO));
                assert!(!queues.degraded());
            }
            finish_job(&mut queues, faulting, None);
            for _ in 1..DEVICE_FAULT_LIMIT {
                finish_job(&mut queues, faulting, Some(libc::ENOSPC));
                finish_job(&mut queues, healthy, None);
                assert!(!queues.degraded());
            }
            finish_job(&mut queues, faulting, Some(libc::ENODEV));
            assert!(queues.degraded());
            assert!(queues.closing());
            assert!(!queues.broken());
        }
    }

    #[test]
    fn caller_errors_fail_the_job_without_confirming_bad_rows() {
        for errno in [libc::EFAULT, libc::EINVAL] {
            let mut queues = Queues::default();
            let reports = std::sync::Arc::new(Mutex::new(Vec::new()));
            let captured = reports.clone();
            let done = Box::new(move |report| captured.lock().push(report));
            queues.admit(
                Direction::Read,
                [chunk(Direction::Read, 1)],
                done,
                Instant::now(),
            );
            let issued = queues.next(LIMITS).unwrap();
            let mut finished = Vec::new();
            queues.finish(issued, Err(IoError::Os(errno)), &mut finished);
            report(finished);
            let reports = reports.lock();
            assert_eq!(reports[0].outcome, Err(IoError::Os(errno)));
            assert_eq!(reports[0].rows, [RowOutcome::Skipped]);
        }
    }

    #[test]
    fn non_media_failures_do_not_trip_the_breaker() {
        let mut queues = Queues::default();
        for errno in [
            libc::EAGAIN,
            libc::EBUSY,
            libc::EINTR,
            libc::ECANCELED,
            libc::EFAULT,
            libc::EINVAL,
        ] {
            for _ in 0..DEVICE_FAULT_LIMIT {
                finish_job(&mut queues, Direction::Read, Some(errno));
            }
            assert!(!queues.degraded());
        }
    }

    #[test]
    fn degradation_reports_queued_jobs_and_retains_inflight_chunks() {
        for broken in [false, true] {
            let mut queues = Queues::default();
            let (done, _) = recorder();
            queues.admit(
                Direction::Read,
                [chunk(Direction::Read, 1)],
                done,
                Instant::now(),
            );
            let issued = queues.next(LIMITS).unwrap();
            let (done, _) = recorder();
            queues.admit(
                Direction::Write,
                [chunk(Direction::Write, 1)],
                done,
                Instant::now(),
            );

            let finished = if broken {
                queues.break_down()
            } else {
                queues.degrade()
            };
            assert!(queues.degraded());
            assert_eq!(queues.broken(), broken);
            assert_eq!(finished.len(), 1);
            assert_eq!(finished[0].1.rows, [RowOutcome::Skipped]);
            assert_eq!(queues.pressure(Instant::now()).inflight_bytes, 1);
            assert!(queues.next(LIMITS).is_none());
            if !broken {
                let mut finished = Vec::new();
                queues.finish(issued, Ok(()), &mut finished);
                assert_eq!(finished.pop().unwrap().1.rows, [RowOutcome::Ok]);
                assert_eq!(queues.pressure(Instant::now()).jobs, 0);
            }
        }
    }

    #[test]
    fn a_chunk_error_takes_precedence_over_a_cancelled_chunk() {
        let cancelled = Err(IoError::Cancelled);
        let failed = Err(IoError::Os(libc::EIO));
        for (first_result, second_result) in [
            (cancelled.clone(), failed.clone()),
            (failed.clone(), cancelled),
        ] {
            let mut queues = Queues::default();
            let (done, seen) = recorder();
            admit_chunks(
                &mut queues,
                Direction::Read,
                [chunk(Direction::Read, 1), chunk(Direction::Read, 1)],
                done,
                Instant::now(),
            );
            let first = queues.next(LIMITS).unwrap();
            let second = queues.next(LIMITS).unwrap();
            let mut finished = Vec::new();
            queues.finish(first, first_result, &mut finished);
            assert!(finished.is_empty());
            queues.finish(second, second_result, &mut finished);
            let (done, report) = finished.pop().unwrap();
            done(report);
            assert_eq!(*seen.lock(), [Err(IoError::Os(libc::EIO))]);
            assert_eq!(queues.stats().failed_jobs, 1);
            assert_eq!(queues.stats().cancelled_jobs, 0);
        }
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
        let mut finished = Vec::new();
        queues.finish(issued, Ok(()), &mut finished);
        let (_, report) = finished.pop().unwrap();
        assert_eq!(report.rows, [RowOutcome::Skipped]);
        assert_eq!(report.outcome, Err(IoError::Cancelled));
        assert!(report.queued.is_some_and(|queued| queued <= report.elapsed));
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
        assert_eq!(finished[0].1.outcome, Err(IoError::Cancelled));
        // Nothing of it reached the kernel.
        assert_eq!(finished[0].1.queued, None);
        assert!(queues.closing() && queues.drained());
    }

    #[test]
    fn report_delivers_the_batch_before_resuming_the_first_panic() {
        let mut queues = Queues::default();
        let (done, seen) = recorder();
        let callbacks: [Done; 3] = [
            Box::new(|_| panic!("first callback")),
            done,
            Box::new(|_| panic!("last callback")),
        ];
        for done in callbacks {
            queues.admit(
                Direction::Read,
                [chunk(Direction::Read, 1)],
                done,
                Instant::now(),
            );
        }
        let finished = queues.close();
        let payload = panic::catch_unwind(AssertUnwindSafe(|| report(finished))).unwrap_err();
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"first callback"));
        assert_eq!(*seen.lock(), vec![Err(IoError::Cancelled)]);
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
    }
}
