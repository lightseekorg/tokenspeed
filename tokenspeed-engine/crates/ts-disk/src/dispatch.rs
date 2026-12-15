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
//! reports once its last chunk retired. Writes first pass the byte-rate
//! pacer. While reads are active, dispatch favors reads 16:1 by bytes and
//! admits at most one 1 MiB write slice to the kernel at a time.

use std::{
    collections::{BTreeMap, VecDeque},
    io,
    os::fd::{AsRawFd, OwnedFd, RawFd},
    panic::{self, AssertUnwindSafe},
    sync::atomic::{fence, AtomicBool, AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

use crate::executor::{Direction, Io, IoError, JobReport, Pressure, RowOutcome, Stats};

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
    /// Single-row retry spawned from a failed coalesced read; preserved across
    /// sibling row faults (unless cancelled/closing) so healthy rows finish.
    fault_isolation: bool,
}

/// Device-fault jobs in one direction without an intervening success.
const DEVICE_FAULT_LIMIT: u8 = 4;

/// Next work item selected for `io_uring`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RingWork {
    /// Issue directly to the kernel SQ (reads, direct writes, or inline fallback).
    Issue {
        chunk: Chunk,
        done: usize,
        retries: u8,
        credit_epoch: Option<u64>,
    },
    /// Copy caller write payload into a bounce slot first; kernel SQ admission
    /// and `issued_at` are deferred until `admit_prepared_write`.
    PrepareBounceWrite {
        chunk: Chunk,
        done: usize,
        retries: u8,
    },
}

#[derive(Debug, Clone, Copy)]
struct QueuedWrite {
    chunk: Chunk,
    done: usize,
    retries: u8,
}

impl QueuedWrite {
    fn remaining(&self) -> usize {
        self.chunk.len - self.done
    }
}

struct JobEntry {
    direction: Direction,
    bytes: u64,
    submitted_at: Instant,
    /// When its first chunk went to the kernel.
    issued_at: Option<Instant>,
    queued: usize,
    /// Bounced write chunks currently copying in user space or waiting in
    /// `ready` prior to kernel SQE submission.
    preparing: usize,
    inflight: usize,
    unretired: bool,
    error: Option<IoError>,
    rows: Vec<RowProgress>,
    /// Original `Job::ios` retained for coalesced jobs to split failed
    /// coalesced reads back into per-row requests and attribute sliced
    /// coalesced write outcomes to the exact overlapped rows.
    coalesced_ios: Vec<Io>,
    /// Starting `io_index -> io_count` (`> 1`) for chunks coalesced across
    /// consecutive `Job::ios` rows. Empty (zero-alloc) for uncoalesced jobs.
    coalesced_spans: BTreeMap<usize, usize>,
    has_device_fault: bool,
    cancelled: bool,
    done: Option<Done>,
}

impl JobEntry {
    /// The job's outcome once nothing of it is queued, preparing, or in flight.
    fn outcome(&mut self) -> Result<(), IoError> {
        match self.error.take() {
            Some(error) => Err(error),
            None if self.cancelled => Err(IoError::Cancelled),
            None => Ok(()),
        }
    }
}

/// Half-open row index range within `span_start..span_start + io_count` whose
/// original `Io` file offsets overlap `[range_start, range_end)`.
fn overlapping_rows(
    coalesced_ios: &[Io],
    span_start: usize,
    io_count: usize,
    range_start: u64,
    range_end: u64,
) -> std::ops::Range<usize> {
    if range_start >= range_end {
        return span_start..span_start;
    }
    if io_count == 1 || coalesced_ios.is_empty() {
        return span_start..span_start + io_count;
    }
    let span = &coalesced_ios[span_start..span_start + io_count];
    let rel_lo = span.partition_point(|io| io.file_offset + io.len as u64 <= range_start);
    let rel_hi = span.partition_point(|io| io.file_offset < range_end);
    (span_start + rel_lo)..(span_start + rel_hi)
}

/// Half-open row index range within `span_start..span_start + io_count` whose
/// original `Io` overlaps `range_start..` and ends at or before `range_end`.
fn completed_rows_in_prefix(
    coalesced_ios: &[Io],
    span_start: usize,
    io_count: usize,
    range_start: u64,
    range_end: u64,
) -> std::ops::Range<usize> {
    if range_start >= range_end || io_count == 1 || coalesced_ios.is_empty() {
        return span_start..span_start;
    }
    let span = &coalesced_ios[span_start..span_start + io_count];
    let rel_lo = span.partition_point(|io| io.file_offset + io.len as u64 <= range_start);
    let rel_hi = span.partition_point(|io| io.file_offset + io.len as u64 <= range_end);
    if rel_lo >= rel_hi {
        span_start..span_start
    } else {
        (span_start + rel_lo)..(span_start + rel_hi)
    }
}

/// The requests in flight at once.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub depth: usize,
    pub write_depth: usize,
}

/// Target foreground-read to background-write byte dispatch ratio under contention.
pub(crate) const READ_WRITE_RATIO: usize = 16;
/// Maximum write request size issued at once while reads are active.
pub(crate) const WRITE_CHUNK_MAX_BYTES: usize = 1 << 20;
/// Cap banked read credit while writes wait in `backlog` so long read-only
/// intervals pre-credit at most one contended `1 MiB` write slice.
const MAX_READ_CREDIT_BYTES: usize = READ_WRITE_RATIO * WRITE_CHUNK_MAX_BYTES;

#[derive(Default)]
pub(crate) struct Queues {
    jobs: BTreeMap<u64, JobEntry>,
    reads: VecDeque<Chunk>,
    writes: VecDeque<QueuedWrite>,
    backlog: VecDeque<Chunk>,
    inflight_reads: usize,
    inflight_writes: usize,
    preparing_writes: usize,
    preparing_write_bytes: u64,
    read_bytes_since_write: usize,
    read_epoch: u64,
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
    pub(crate) fn reads_active(&self) -> bool {
        !self.reads.is_empty() || self.inflight_reads != 0
    }

    fn has_pending_writes(&self) -> bool {
        !self.writes.is_empty() || !self.backlog.is_empty() || self.preparing_writes != 0
    }

    fn check_reads_drained(&mut self) {
        if !self.reads_active() {
            self.read_bytes_since_write = 0;
            self.read_epoch = self.read_epoch.wrapping_add(1);
        }
    }

    fn add_read_credit(&mut self, bytes: usize) {
        if self.has_pending_writes() {
            self.read_bytes_since_write = self
                .read_bytes_since_write
                .saturating_add(bytes)
                .min(MAX_READ_CREDIT_BYTES);
        }
    }

    fn refund_read_credit(&mut self, unwritten_bytes: usize, credit_epoch: Option<u64>) {
        if credit_epoch == Some(self.read_epoch) && self.reads_active() && self.has_pending_writes()
        {
            let refund = READ_WRITE_RATIO.saturating_mul(unwritten_bytes);
            self.read_bytes_since_write = self
                .read_bytes_since_write
                .saturating_add(refund)
                .min(MAX_READ_CREDIT_BYTES);
        }
    }

    /// Queue a job's chunks; returns its id.
    #[cfg(test)]
    pub(crate) fn admit(
        &mut self,
        direction: Direction,
        chunks: impl IntoIterator<Item = Chunk>,
        done: Done,
        now: Instant,
    ) -> u64 {
        self.admit_with_coalescing(direction, chunks, Vec::new(), BTreeMap::new(), done, now)
    }

    /// Queue a job's chunks along with any cross-`Io` coalescing metadata.
    pub(crate) fn admit_with_coalescing(
        &mut self,
        direction: Direction,
        chunks: impl IntoIterator<Item = Chunk>,
        coalesced_ios: Vec<Io>,
        coalesced_spans: BTreeMap<usize, usize>,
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
            let io_count = coalesced_spans.get(&chunk.io_index).copied().unwrap_or(1);
            let row_end = chunk.io_index + io_count;
            if row_end > rows.len() {
                rows.resize_with(row_end, RowProgress::default);
            }
            for row in &mut rows[chunk.io_index..row_end] {
                row.remaining += 1;
            }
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
                preparing: 0,
                inflight: 0,
                unretired: false,
                error: None,
                rows,
                coalesced_ios,
                coalesced_spans,
                has_device_fault: false,
                cancelled: false,
                done: Some(done),
            },
        );
        job
    }

    /// The next chunk to issue immediately to the kernel within `limits`
    /// (`psync` backend and standalone dispatch tests).
    pub(crate) fn next(&mut self, limits: Limits) -> Option<Chunk> {
        match self.next_for_ring(limits, 0, |_| false)? {
            // Contended write slices carry `Some(read_epoch)`, which `psync`
            // ignores because synchronous `pwrite` never calls `requeue_write`.
            RingWork::Issue {
                chunk,
                done,
                retries,
                credit_epoch: _,
            } => {
                debug_assert_eq!(done, 0);
                debug_assert_eq!(retries, 0);
                Some(chunk)
            }
            RingWork::PrepareBounceWrite { .. } => unreachable!("bounce preparation disabled"),
        }
    }

    /// Pop the next read chunk only, if kernel queue depth permits. Used by
    /// `io_uring` to prioritize newly arrived reads ahead of prepared bounce
    /// writes waiting in `ready`.
    pub(crate) fn next_read(&mut self, limits: Limits) -> Option<Chunk> {
        if self.closing || self.inflight_reads + self.inflight_writes >= limits.depth {
            return None;
        }
        let chunk = self.reads.pop_front()?;
        if !self.has_pending_writes() {
            self.read_bytes_since_write = 0;
        } else {
            self.add_read_credit(chunk.len);
        }
        self.inflight_reads += 1;
        self.inflight_bytes += chunk.len as u64;
        let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
        entry.queued -= 1;
        entry.inflight += 1;
        entry.issued_at.get_or_insert_with(Instant::now);
        Some(chunk)
    }

    fn write_gate(&self, rem: usize) -> (usize, usize) {
        if self.reads_active() {
            let len = rem.min(WRITE_CHUNK_MAX_BYTES);
            (len, READ_WRITE_RATIO.saturating_mul(len))
        } else {
            (rem, 0)
        }
    }

    fn consume_write_credit(&mut self, contended: bool, cost: usize) -> Option<u64> {
        contended.then(|| {
            self.read_bytes_since_write -= cost;
            self.read_epoch
        })
    }

    fn pop_write_slice(&mut self, write_len: usize) -> (Chunk, usize, u8) {
        let qw = self.writes.pop_front().expect("write_len > 0");
        let rem = qw.remaining();
        let split = rem > write_len;
        let old_start = qw.chunk.file_offset;
        let old_end = old_start + qw.chunk.len as u64;
        let base_off = old_start + qw.done as u64;
        let split_off = base_off + write_len as u64;
        let (chunk, done) = if split {
            let base_addr = qw.chunk.address + qw.done;
            // The pacer already accounted for the whole original chunk.
            self.writes.push_front(QueuedWrite {
                chunk: Chunk {
                    file_offset: split_off,
                    address: base_addr + write_len,
                    len: rem - write_len,
                    ..qw.chunk
                },
                done: 0,
                retries: 0,
            });
            (
                Chunk {
                    file_offset: base_off,
                    address: base_addr,
                    len: write_len,
                    ..qw.chunk
                },
                0,
            )
        } else {
            (qw.chunk, qw.done)
        };
        let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
        if split {
            let io_count = entry
                .coalesced_spans
                .get(&chunk.io_index)
                .copied()
                .unwrap_or(1);
            // Replace the single active reference for `[old_start, old_end)`
            // with references for `[base_off, split_off)` and `[split_off, old_end)`:
            // rows straddling `split_off` gain +1, already-written prefix rows
            // before `base_off` lose -1, and non-straddling rows stay unchanged.
            let slice1 = overlapping_rows(
                &entry.coalesced_ios,
                chunk.io_index,
                io_count,
                base_off,
                split_off,
            );
            let slice2 = overlapping_rows(
                &entry.coalesced_ios,
                chunk.io_index,
                io_count,
                split_off,
                old_end,
            );
            let old = overlapping_rows(
                &entry.coalesced_ios,
                chunk.io_index,
                io_count,
                old_start,
                old_end,
            );
            for row in &mut entry.rows[slice1] {
                row.remaining += 1;
            }
            for row in &mut entry.rows[slice2] {
                row.remaining += 1;
            }
            for row in &mut entry.rows[old] {
                debug_assert!(row.remaining > 0);
                row.remaining -= 1;
            }
        } else {
            debug_assert!(entry.queued > 0);
            entry.queued -= 1;
        }
        (chunk, done, qw.retries)
    }

    fn release_inflight_write(&mut self, job: u64, bytes: usize) -> bool {
        debug_assert!(self.inflight_writes > 0);
        debug_assert!(self.inflight_bytes >= bytes as u64);
        self.inflight_writes -= 1;
        self.inflight_bytes -= bytes as u64;
        let entry = self.jobs.get_mut(&job).expect("an issued write's job");
        debug_assert!(entry.inflight > 0);
        entry.inflight -= 1;
        self.closing || entry.cancelled || entry.error.is_some()
    }

    /// Select the next `io_uring` item. Bounced writes handled by `CopyPool`
    /// enter the `preparing` state (capped independently to `prepare_cap` slots
    /// so reads retain free slots while uncontended kernel writes can still
    /// reach `limits.write_depth`) and pass the contention gate when entering
    /// the SQ via [`Self::admit_prepared_write`].
    pub(crate) fn next_for_ring(
        &mut self,
        limits: Limits,
        prepare_cap: usize,
        mut bounce_write_async: impl FnMut(u16) -> bool,
    ) -> Option<RingWork> {
        if self.closing {
            return None;
        }
        let contended = self.reads_active();
        if !contended || !self.has_pending_writes() {
            self.read_bytes_since_write = 0;
        }
        let write_depth = if contended { 1 } else { limits.write_depth };
        if let Some(qw) = self.writes.front() {
            let (write_len, write_cost) = self.write_gate(qw.remaining());
            let credit_ok = !contended || self.read_bytes_since_write >= write_cost;
            if prepare_cap > 0 && bounce_write_async(qw.chunk.piece) {
                if self.preparing_writes < prepare_cap
                    && self.inflight_writes + self.preparing_writes < write_depth
                    && credit_ok
                {
                    let (chunk, done, retries) = self.pop_write_slice(write_len);
                    // Credit is spent at actual SQE admission (`admit_prepared_write`)
                    // so newly arriving reads still gate kernel submission.
                    self.grow_preparing_write(chunk.job, 0, write_len);
                    return Some(RingWork::PrepareBounceWrite {
                        chunk,
                        done,
                        retries,
                    });
                }
            } else if self.inflight_reads + self.inflight_writes < limits.depth
                && self.inflight_writes < write_depth
                && credit_ok
            {
                let (chunk, done, retries) = self.pop_write_slice(write_len);
                let credit_epoch = self.consume_write_credit(contended, write_cost);
                self.inflight_writes += 1;
                self.inflight_bytes += write_len as u64;
                let entry = self.jobs.get_mut(&chunk.job).expect("a queued chunk's job");
                entry.inflight += 1;
                entry.issued_at.get_or_insert_with(Instant::now);
                return Some(RingWork::Issue {
                    chunk,
                    done,
                    retries,
                    credit_epoch,
                });
            }
        }
        self.next_read(limits).map(|chunk| RingWork::Issue {
            chunk,
            done: 0,
            retries: 0,
            credit_epoch: None,
        })
    }

    /// Gate a bounce-copied write at kernel SQE admission, enforcing active
    /// read contention (`16:1` byte ratio, `1 MiB` slice cap, `write_depth = 1`).
    /// Records `issued_at`, moves the admitted slice from `preparing` to kernel
    /// `inflight`, and returns `(issue_len, credit_epoch)` so retries only
    /// refund read credit that was actually spent in the active read epoch.
    pub(crate) fn admit_prepared_write(
        &mut self,
        job: u64,
        prepared_rem: usize,
        limits: Limits,
    ) -> Option<(usize, Option<u64>)> {
        debug_assert!(prepared_rem > 0);
        if self.aborted(job) || self.inflight_reads + self.inflight_writes >= limits.depth {
            return None;
        }
        let contended = self.reads_active();
        let write_depth = if contended { 1 } else { limits.write_depth };
        if self.inflight_writes >= write_depth {
            return None;
        }
        let (issue_len, write_cost) = self.write_gate(prepared_rem);
        if contended && self.read_bytes_since_write < write_cost {
            return None;
        }
        let credit_epoch = self.consume_write_credit(contended, write_cost);
        self.shrink_preparing_write(job, prepared_rem, issue_len);
        self.inflight_bytes += issue_len as u64;
        self.inflight_writes += 1;
        let entry = self.jobs.get_mut(&job).expect("a prepared write's job");
        entry.inflight += 1;
        entry.issued_at.get_or_insert_with(Instant::now);
        Some((issue_len, credit_epoch))
    }

    pub(crate) fn can_keep_prepared_slot(&self, prepare_cap: usize) -> bool {
        self.preparing_writes < prepare_cap
    }

    /// Account for `added` bytes entering (or returning to) a bounce-write slot
    /// that already held `prior_rem` unissued bytes for `job`.
    fn grow_preparing_write(&mut self, job: u64, prior_rem: usize, added: usize) {
        debug_assert!(added > 0);
        let entry = self
            .jobs
            .get_mut(&job)
            .expect("a preparing bounce write's job");
        if prior_rem == 0 {
            self.preparing_writes += 1;
            entry.preparing += 1;
        } else {
            debug_assert!(self.preparing_writes > 0);
            debug_assert!(entry.preparing > 0);
            debug_assert!(self.preparing_write_bytes >= prior_rem as u64);
        }
        self.preparing_write_bytes += added as u64;
    }

    /// Account for `taken` bytes leaving a bounce-write slot that held
    /// `prior_rem` unissued bytes for `job`.
    fn shrink_preparing_write(&mut self, job: u64, prior_rem: usize, taken: usize) {
        debug_assert!(taken > 0 && taken <= prior_rem);
        debug_assert!(self.preparing_writes > 0);
        debug_assert!(self.preparing_write_bytes >= prior_rem as u64);
        let entry = self
            .jobs
            .get_mut(&job)
            .expect("a preparing bounce write's job");
        debug_assert!(entry.preparing > 0);
        self.preparing_write_bytes -= taken as u64;
        if taken == prior_rem {
            self.preparing_writes -= 1;
            entry.preparing -= 1;
        }
        debug_assert_eq!(self.preparing_writes == 0, self.preparing_write_bytes == 0);
    }

    /// Requeue the unwritten suffix of a retried write back to the front of
    /// `writes` so it re-enters read contention gating (`write_depth = 1`,
    /// `1 MiB` slicing, `16:1` byte quota) and refunds only read credit that
    /// was actually spent in the current read epoch.
    pub(crate) fn requeue_write(
        &mut self,
        chunk: Chunk,
        issued_bytes: usize,
        done: usize,
        retries: u8,
        credit_epoch: Option<u64>,
        finished: &mut Finished,
    ) {
        debug_assert!(done < chunk.len);
        if self.release_inflight_write(chunk.job, issued_bytes) {
            self.record_outcome_and_retire(
                chunk,
                done,
                chunk.len - done,
                Err(IoError::Cancelled),
                finished,
            );
            return;
        }
        let remaining = chunk.len - done;
        self.jobs
            .get_mut(&chunk.job)
            .expect("an active write's job")
            .queued += 1;
        self.writes.push_front(QueuedWrite {
            chunk,
            done,
            retries,
        });
        self.refund_read_credit(remaining, credit_epoch);
    }

    /// Complete or requeue a non-terminal slice of a bounce-prepared write,
    /// keeping any unwritten bytes in `preparing` inside the reserved bounce
    /// slot and refunding only read credit spent in the active read epoch.
    pub(crate) fn complete_partial_write_slice(
        &mut self,
        job: u64,
        issued_len: usize,
        unwritten_len: usize,
        prior_prepared_rem: usize,
        credit_epoch: Option<u64>,
    ) {
        let aborted = self.release_inflight_write(job, issued_len);
        if unwritten_len > 0 {
            self.grow_preparing_write(job, prior_prepared_rem, unwritten_len);
            if !aborted {
                self.refund_read_credit(unwritten_len, credit_epoch);
            }
        }
    }

    /// Retire the final issued slice of a bounce-prepared write chunk.
    /// `done` is the cumulative number of leading bytes of `chunk` written
    /// (including any partial progress made by this final slice), `issued_len`
    /// is the slice length accounted in `inflight_bytes`, and `failed_len` is
    /// the unwritten suffix of the attempted slice starting at `done`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_write_slice_final(
        &mut self,
        chunk: Chunk,
        done: usize,
        issued_len: usize,
        failed_len: usize,
        result: Result<(), IoError>,
        prior_prepared_rem: usize,
        finished: &mut Finished,
    ) {
        let _ = self.release_inflight_write(chunk.job, issued_len);
        if prior_prepared_rem > 0 {
            self.shrink_preparing_write(chunk.job, prior_prepared_rem, prior_prepared_rem);
        }
        self.record_outcome_and_retire(chunk, done, failed_len, result, finished);
    }

    /// Cancel or fail a bounce write that is still in `preparing` (not in the
    /// kernel SQ). If no earlier chunk of the job entered the kernel,
    /// `issued_at` remains `None`.
    pub(crate) fn retire_prepared_write(
        &mut self,
        chunk: Chunk,
        prepared_rem: usize,
        result: Result<(), IoError>,
        finished: &mut Finished,
    ) {
        self.shrink_preparing_write(chunk.job, prepared_rem, prepared_rem);
        let done = chunk.len.saturating_sub(prepared_rem);
        self.record_outcome_and_retire(chunk, done, prepared_rem, result, finished);
    }

    /// Retire a chunk, reporting its job and any jobs cancelled by the breaker.
    pub(crate) fn finish(
        &mut self,
        chunk: Chunk,
        result: Result<(), IoError>,
        finished: &mut Finished,
    ) {
        self.finish_accounted(chunk, chunk.len, 0, result, finished);
    }

    /// Retire a chunk whose `inflight_bytes` accounting was `accounted_bytes`
    /// and whose leading `done` bytes already succeeded on an earlier attempt.
    pub(crate) fn finish_accounted(
        &mut self,
        chunk: Chunk,
        accounted_bytes: usize,
        done: usize,
        result: Result<(), IoError>,
        finished: &mut Finished,
    ) {
        match chunk.direction {
            Direction::Read => self.inflight_reads -= 1,
            Direction::Write => self.inflight_writes -= 1,
        }
        self.inflight_bytes -= accounted_bytes as u64;
        let entry = self
            .jobs
            .get_mut(&chunk.job)
            .expect("an issued chunk's job");
        entry.inflight -= 1;
        let failed_len = chunk.len.saturating_sub(done);
        self.record_outcome_and_retire(chunk, done, failed_len, result, finished);
        if chunk.direction == Direction::Read {
            self.check_reads_drained();
        }
    }

    fn record_outcome_and_retire(
        &mut self,
        chunk: Chunk,
        done: usize,
        failed_len: usize,
        result: Result<(), IoError>,
        finished: &mut Finished,
    ) {
        let entry = self
            .jobs
            .get_mut(&chunk.job)
            .expect("an active chunk's job");
        let io_count = match chunk.direction {
            Direction::Read => entry.coalesced_spans.remove(&chunk.io_index),
            Direction::Write => entry.coalesced_spans.get(&chunk.io_index).copied(),
        }
        .unwrap_or(1);
        if let Err(error) = result {
            if chunk.direction == Direction::Read
                && io_count > 1
                && !matches!(error, IoError::Cancelled)
                && !self.closing
                && !entry.cancelled
            {
                // Split a failed coalesced read back into single-row requests
                // so only the faulty row(s) fail while healthy siblings finish.
                let start = chunk.io_index;
                let end = start + io_count;
                debug_assert_eq!(entry.coalesced_ios.len(), entry.rows.len());
                for io_index in (start..end).rev() {
                    let io = entry.coalesced_ios[io_index];
                    entry.rows[io_index].fault_isolation = true;
                    self.reads.push_front(Chunk {
                        job: chunk.job,
                        io_index,
                        direction: Direction::Read,
                        file_offset: io.file_offset,
                        address: io.address,
                        len: io.len,
                        piece: chunk.piece,
                    });
                }
                entry.queued += io_count;
                return;
            }
            if chunk.direction == Direction::Write && done > 0 {
                let done_rows = completed_rows_in_prefix(
                    &entry.coalesced_ios,
                    chunk.io_index,
                    io_count,
                    chunk.file_offset,
                    chunk.file_offset + done as u64,
                );
                for row in &mut entry.rows[done_rows] {
                    debug_assert!(row.remaining > 0);
                    row.remaining -= 1;
                }
            }
            match error {
                IoError::Cancelled => {
                    if entry.error.is_none() {
                        entry.cancelled = true;
                    }
                }
                error => {
                    if chunk.direction == Direction::Write || io_count == 1 {
                        let confirms = error.confirms_row_failure(chunk.direction);
                        let fail_start = chunk.file_offset + done as u64;
                        let fail_end = fail_start + failed_len as u64;
                        let failed_rows = overlapping_rows(
                            &entry.coalesced_ios,
                            chunk.io_index,
                            io_count,
                            fail_start,
                            fail_end,
                        );
                        for row in &mut entry.rows[failed_rows] {
                            row.failed |= confirms;
                        }
                    }
                    entry.has_device_fault |= error.is_device_fault();
                    entry.error.get_or_insert(error);
                }
            }
            // Stop issuing the rest of the failed or cancelled job, keeping
            // active fault-isolation rows of an already-issued coalesced read
            // unless cancelled or closing.
            if entry.queued > 0 {
                let keep_isolation = !self.closing && !entry.cancelled;
                let kept = self.drop_queued_chunks(chunk.job, keep_isolation);
                self.jobs
                    .get_mut(&chunk.job)
                    .expect("an active chunk's job")
                    .queued = kept;
            }
        } else {
            let done_rows = overlapping_rows(
                &entry.coalesced_ios,
                chunk.io_index,
                io_count,
                chunk.file_offset,
                chunk.file_offset + chunk.len as u64,
            );
            for row in &mut entry.rows[done_rows] {
                debug_assert!(row.remaining > 0);
                row.remaining -= 1;
            }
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
    /// its job is still active (or while isolating rows of a failed coalesced
    /// read, unless the job was cancelled or the executor is closing).
    pub(crate) fn can_retry(&self, chunk: Chunk) -> bool {
        let entry = self.jobs.get(&chunk.job).expect("an active chunk's job");
        if self.closing || entry.cancelled {
            return false;
        }
        entry.error.is_none()
            || (chunk.direction == Direction::Read && entry.rows[chunk.io_index].fault_isolation)
    }

    /// Stop issuing `job`'s chunks; returns it if nothing of it is preparing or
    /// in flight.
    pub(crate) fn cancel(&mut self, job: u64) -> Option<(Done, JobReport)> {
        let entry = self.jobs.get_mut(&job)?;
        entry.cancelled = true;
        if entry.queued > 0 {
            entry.queued = 0;
            self.drop_queued(job);
        }
        self.end_if_retired(job)
    }

    /// Returns true once admission is closing or `job` was cancelled or
    /// recorded a chunk failure, so sibling prepared bounce writes and pending
    /// retries stop before entering the kernel while preserving the first error.
    pub(crate) fn aborted(&self, job: u64) -> bool {
        let entry = self.jobs.get(&job).expect("an active chunk's job");
        self.closing || entry.cancelled || entry.error.is_some()
    }

    pub(crate) fn has_queued_chunks(&self, job: u64) -> bool {
        self.jobs.get(&job).is_some_and(|entry| entry.queued > 0)
    }

    /// Refuse new jobs and cancel every queued chunk; what is preparing or in
    /// flight still retires once workers finish touching its memory.
    pub(crate) fn close(&mut self) -> Finished {
        self.closing = true;
        self.cancel_queued()
    }

    /// Cancel chunks still waiting for issuance. Jobs with preparing or issued
    /// chunks report once those chunks retire.
    pub(crate) fn cancel_queued(&mut self) -> Finished {
        self.reads.clear();
        self.writes.clear();
        self.backlog.clear();
        self.check_reads_drained();
        let mut retired = Vec::new();
        for (&job, entry) in &mut self.jobs {
            entry.cancelled = true;
            entry.queued = 0;
            if entry.preparing == 0 && entry.inflight == 0 {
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
        self.inflight_reads != 0 || self.inflight_writes != 0 || self.preparing_writes != 0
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
            self.writes.push_back(QueuedWrite {
                chunk,
                done: 0,
                retries: 0,
            });
        }
    }

    pub(crate) fn pressure(&self, now: Instant) -> Pressure {
        let read_bytes: u64 = self.reads.iter().map(|chunk| chunk.len as u64).sum();
        let write_bytes: u64 = self.writes.iter().map(|qw| qw.remaining() as u64).sum();
        let backlog_bytes: u64 = self.backlog.iter().map(|chunk| chunk.len as u64).sum();
        Pressure {
            queued_read_bytes: read_bytes,
            queued_write_bytes: write_bytes + backlog_bytes + self.preparing_write_bytes,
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
        self.drop_queued_chunks(job, false);
    }

    fn drop_queued_chunks(&mut self, job: u64, keep_fault_isolation: bool) -> usize {
        let mut kept = 0;
        let rows = &self.jobs.get(&job).expect("an active chunk's job").rows;
        self.reads.retain(|chunk| {
            if chunk.job != job {
                true
            } else if keep_fault_isolation && rows[chunk.io_index].fault_isolation {
                kept += 1;
                true
            } else {
                false
            }
        });
        self.writes.retain(|qw| qw.chunk.job != job);
        self.backlog.retain(|chunk| chunk.job != job);
        self.check_reads_drained();
        kept
    }

    fn end_if_retired(&mut self, job: u64) -> Option<(Done, JobReport)> {
        let entry = self.jobs.get(&job)?;
        if entry.queued > 0 || entry.preparing > 0 || entry.inflight > 0 {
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

const WAKE_TAG_MASK: u64 = 0b11;
const WAKE_EPOCH_SHIFT: u32 = 2;
const WAKE_IDLE: u64 = 0;
const WAKE_NOTIFYING: u64 = 1;
const WAKE_CONTENDED: u64 = 2;
const WAKE_SIGNALLED: u64 = 3;

#[cfg(test)]
type WakeHook = Box<dyn Fn(RawFd) -> io::Result<()> + Send + Sync>;

/// What the executor, the pacer and the backend threads share.
pub(crate) struct Shared {
    pub(crate) queues: Mutex<Queues>,
    /// Signalled whenever work arrives or a request retires.
    pub(crate) work: Condvar,
    pub(crate) limits: Limits,
    /// The io_uring thread's wake-up: it waits in the kernel, not on `work`.
    pub(crate) eventfd: Option<OwnedFd>,
    pub(crate) bounce_bytes: AtomicU64,
    /// Epoch-tagged state machine (`(epoch << 2) | tag`) coalescing redundant
    /// `eventfd` writes before the io_uring worker checks its producer queues
    /// again without dropping wakeups on transient `eventfd` write errors.
    wake_state: AtomicU64,
    /// Set once the executor can no longer prove kernel I/O retired.
    unretired: AtomicBool,
    #[cfg(test)]
    notify_hook: Option<WakeHook>,
}

impl Shared {
    pub(crate) fn new(limits: Limits, eventfd: Option<OwnedFd>) -> Self {
        Self {
            queues: Mutex::new(Queues::default()),
            work: Condvar::new(),
            limits,
            eventfd,
            bounce_bytes: AtomicU64::new(0),
            wake_state: AtomicU64::new(WAKE_IDLE),
            unretired: AtomicBool::new(false),
            #[cfg(test)]
            notify_hook: None,
        }
    }

    fn update_wake_state(&self, mut next: impl FnMut(u64) -> Option<u64>) {
        let mut state = self.wake_state.load(Ordering::SeqCst);
        while let Some(updated) = next(state) {
            match self.wake_state.compare_exchange_weak(
                state,
                updated,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => state = actual,
            }
        }
    }

    pub(crate) fn clear_wake_pending(&self) {
        self.update_wake_state(|state| {
            let next_epoch = (state >> WAKE_EPOCH_SHIFT).wrapping_add(1);
            Some((next_epoch << WAKE_EPOCH_SHIFT) | WAKE_IDLE)
        });
        fence(Ordering::SeqCst);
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

    /// Tell every thread the queues changed, coalescing duplicate `eventfd`
    /// writes while a wake-up is already pending.
    pub(crate) fn try_wake(&self) -> io::Result<()> {
        self.work.notify_all();
        let Some(eventfd) = &self.eventfd else {
            return Ok(());
        };
        let fd = eventfd.as_raw_fd();
        fence(Ordering::SeqCst);
        let mut state = self.wake_state.load(Ordering::SeqCst);
        loop {
            let epoch = state >> WAKE_EPOCH_SHIFT;
            match state & WAKE_TAG_MASK {
                WAKE_SIGNALLED | WAKE_CONTENDED => return Ok(()),
                WAKE_NOTIFYING => {
                    match self.wake_state.compare_exchange_weak(
                        state,
                        (epoch << WAKE_EPOCH_SHIFT) | WAKE_CONTENDED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => return Ok(()),
                        Err(actual) => state = actual,
                    }
                }
                WAKE_IDLE => {
                    match self.wake_state.compare_exchange_weak(
                        state,
                        (epoch << WAKE_EPOCH_SHIFT) | WAKE_NOTIFYING,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => return self.finish_wake(fd, epoch),
                        Err(actual) => state = actual,
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    fn finish_wake(&self, fd: RawFd, epoch: u64) -> io::Result<()> {
        let mut retried_contended = false;
        loop {
            match self.notify_eventfd(fd) {
                Ok(()) => {
                    self.update_wake_state(|state| {
                        ((state >> WAKE_EPOCH_SHIFT) == epoch
                            && matches!(state & WAKE_TAG_MASK, WAKE_NOTIFYING | WAKE_CONTENDED))
                        .then_some((epoch << WAKE_EPOCH_SHIFT) | WAKE_SIGNALLED)
                    });
                    return Ok(());
                }
                Err(error) => {
                    let mut retry = false;
                    self.update_wake_state(|state| {
                        if (state >> WAKE_EPOCH_SHIFT) != epoch {
                            retry = false;
                            return None;
                        }
                        match state & WAKE_TAG_MASK {
                            WAKE_CONTENDED if !retried_contended => {
                                retry = true;
                                Some((epoch << WAKE_EPOCH_SHIFT) | WAKE_NOTIFYING)
                            }
                            WAKE_NOTIFYING | WAKE_CONTENDED => {
                                retry = false;
                                Some((epoch << WAKE_EPOCH_SHIFT) | WAKE_IDLE)
                            }
                            _ => {
                                retry = false;
                                None
                            }
                        }
                    });
                    if retry {
                        retried_contended = true;
                        continue;
                    }
                    return Err(error);
                }
            }
        }
    }

    /// Unconditionally signal the `eventfd` (used to retire an armed `PollAdd`
    /// during ring teardown even if a wake-up was already signalled).
    pub(crate) fn try_wake_force(&self) -> io::Result<()> {
        self.work.notify_all();
        if let Some(eventfd) = &self.eventfd {
            fence(Ordering::SeqCst);
            let epoch = self.wake_state.load(Ordering::SeqCst) >> WAKE_EPOCH_SHIFT;
            self.notify_eventfd(eventfd.as_raw_fd())?;
            self.update_wake_state(|state| {
                ((state >> WAKE_EPOCH_SHIFT) == epoch)
                    .then_some((epoch << WAKE_EPOCH_SHIFT) | WAKE_SIGNALLED)
            });
        }
        Ok(())
    }

    fn notify_eventfd(&self, fd: RawFd) -> io::Result<()> {
        #[cfg(test)]
        if let Some(hook) = &self.notify_hook {
            return hook(fd);
        }
        notify_eventfd(fd)
    }

    /// Tell every thread the queues changed.
    pub(crate) fn wake(&self) {
        if let Err(error) = self.try_wake() {
            tracing::error!(%error, "signalling the disk executor eventfd failed");
        }
    }
}

fn notify_eventfd(fd: RawFd) -> io::Result<()> {
    let one = 1u64.to_ne_bytes();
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
            io::ErrorKind::Interrupted => continue,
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

    fn finish_and_report(queues: &mut Queues, chunk: Chunk, result: Result<(), IoError>) {
        let mut finished = Vec::new();
        queues.finish(chunk, result, &mut finished);
        report(finished);
    }

    fn capture_report() -> (Done, std::sync::Arc<Mutex<Option<JobReport>>>) {
        let slot = std::sync::Arc::new(Mutex::new(None));
        let sink = slot.clone();
        (Box::new(move |rep| *sink.lock() = Some(rep)), slot)
    }

    fn new_test_eventfd() -> OwnedFd {
        use std::os::fd::FromRawFd;
        // SAFETY: valid flags creating an owned non-blocking eventfd.
        unsafe { OwnedFd::from_raw_fd(libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK)) }
    }

    fn read_eventfd(fd: RawFd) -> Option<u64> {
        let mut count = 0u64;
        // SAFETY: `fd` is a valid non-blocking eventfd and `count` is 8 stack bytes.
        let bytes = unsafe {
            libc::read(
                fd,
                (&mut count as *mut u64).cast(),
                std::mem::size_of::<u64>(),
            )
        };
        if bytes == 8 {
            Some(count)
        } else {
            assert_eq!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock);
            None
        }
    }

    #[test]
    fn reads_go_first_and_writes_keep_to_their_share() {
        const MIB: usize = 1 << 20;
        let limits = Limits {
            depth: 4,
            write_depth: 3,
        };
        let mut queues = Queues::default();
        let now = Instant::now();
        let (write_done, write_rep) = capture_report();
        admit_chunks(
            &mut queues,
            Direction::Write,
            [0, 1, 2, 3].map(|io_index| Chunk {
                io_index,
                ..chunk(Direction::Write, 4 * MIB)
            }),
            write_done,
            now,
        );
        // Banked read credit while writes sit in `backlog` resets once reads drain.
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB); 4],
            recorder().0,
            now,
        );
        for _ in 0..4 {
            let read = queues.next(limits).unwrap();
            assert_eq!(read.direction, Direction::Read);
            finish_and_report(&mut queues, read, Ok(()));
        }
        for _ in 0..4 {
            queues.release_write();
        }

        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 2 * MIB); 17],
            recorder().0,
            now,
        );
        // 8 * 2 MiB = 16 MiB of new contended reads must run before a 1 MiB write.
        let run_reads = |queues: &mut Queues, n: usize| {
            for _ in 0..n {
                let read = queues.next(limits).unwrap();
                assert_eq!(read.direction, Direction::Read);
                finish_and_report(queues, read, Ok(()));
            }
        };
        run_reads(&mut queues, 8);
        let write = queues.next(limits).unwrap();
        assert_eq!((write.direction, write.len), (Direction::Write, MIB));
        // A second write cannot issue while the first is in flight under read contention.
        run_reads(&mut queues, 8);
        let read = queues.next(limits).unwrap();
        assert_eq!(read.direction, Direction::Read);
        assert_eq!(queues.next(limits), None);
        finish_and_report(&mut queues, write, Ok(()));
        let write = queues.next(limits).unwrap();
        assert_eq!(
            (write.direction, write.len, write.file_offset, write.address),
            (Direction::Write, MIB, MIB as u64, MIB)
        );
        assert_eq!(queues.next(limits), None);
        finish_and_report(&mut queues, read, Ok(()));
        finish_and_report(&mut queues, write, Ok(()));
        // Once reads drain completely, writes resume full uncontended slices up to `write_depth`.
        let writes: Vec<_> = (0..3).map(|_| queues.next(limits).unwrap()).collect();
        assert_eq!(
            writes.iter().map(|c| c.len).collect::<Vec<_>>(),
            [2 * MIB, 4 * MIB, 4 * MIB]
        );
        assert_eq!(queues.next(limits), None);
        assert!(write_rep.lock().is_none());
        for write in writes {
            finish_and_report(&mut queues, write, Ok(()));
        }
        let last = queues.next(limits).unwrap();
        finish_and_report(&mut queues, last, Ok(()));
        let rep = write_rep.lock().take().unwrap();
        assert_eq!(rep.outcome, Ok(()));
        assert_eq!(rep.rows, [RowOutcome::Ok; 4]);
        assert_eq!(queues.stats().write_bytes, (16 * MIB) as u64);
    }

    #[test]
    fn prepared_bounce_writes_respect_read_priority_and_defer_issued_at() {
        const MIB: usize = 1 << 20;
        let limits = Limits {
            depth: 4,
            write_depth: 4,
        };
        let mut queues = Queues::default();
        let now = Instant::now();
        let next_prep = |queues: &mut Queues| match queues.next_for_ring(limits, 2, |_| true) {
            Some(RingWork::PrepareBounceWrite { chunk, .. }) => chunk,
            other => panic!("expected PrepareBounceWrite, got {other:?}"),
        };

        // 1. Uncontended bounce prep defers kernel inflight bytes and `issued_at`;
        // arriving reads gate SQE admission at 16:1 and slice to 1 MiB.
        let (done, last_report) = capture_report();
        let write_job = admit_chunks(
            &mut queues,
            Direction::Write,
            [chunk(Direction::Write, 4 * MIB)],
            done,
            now,
        );
        queues.release_write();
        let prepared = next_prep(&mut queues);
        assert_eq!(prepared.len, 4 * MIB);
        assert_eq!(queues.pressure(now).inflight_bytes, 0);
        assert_eq!(queues.pressure(now).queued_write_bytes, (4 * MIB) as u64);

        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 8 * MIB); 3],
            recorder().0,
            now,
        );
        assert_eq!(
            queues.admit_prepared_write(write_job, 4 * MIB, limits),
            None
        );
        let (r1, r2) = (
            queues.next_read(limits).unwrap(),
            queues.next_read(limits).unwrap(),
        );
        let (admitted_len, epoch) = queues
            .admit_prepared_write(write_job, 4 * MIB, limits)
            .unwrap();
        assert_eq!(admitted_len, MIB);
        assert!(epoch.is_some());
        assert_eq!(queues.pressure(now).inflight_bytes, (17 * MIB) as u64);
        assert_eq!(queues.pressure(now).queued_write_bytes, (3 * MIB) as u64);
        let r3 = queues.next_read(limits).unwrap();
        assert_eq!(
            queues.admit_prepared_write(write_job, 3 * MIB, limits),
            None
        );
        queues.complete_partial_write_slice(write_job, MIB, 0, 3 * MIB, epoch);
        for r in [r1, r2, r3] {
            finish_and_report(&mut queues, r, Ok(()));
        }

        // Reads drained: remaining 3 MiB admits in full (`credit_epoch == None`).
        // A short write retry after new reads arrive must not fabricate read credit.
        assert_eq!(
            queues.admit_prepared_write(write_job, 3 * MIB, limits),
            Some((3 * MIB, None))
        );
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 8 * MIB)],
            recorder().0,
            now,
        );
        queues.complete_partial_write_slice(write_job, 3 * MIB, 2 * MIB, 0, None);
        assert_eq!(
            queues.admit_prepared_write(write_job, 2 * MIB, limits),
            None
        );
        let r4 = queues.next_read(limits).unwrap();
        finish_and_report(&mut queues, r4, Ok(()));
        assert_eq!(
            queues.admit_prepared_write(write_job, 2 * MIB, limits),
            Some((2 * MIB, None))
        );
        let mut finished = Vec::new();
        queues.finish_write_slice_final(prepared, 2 * MIB, 2 * MIB, 0, Ok(()), 0, &mut finished);
        report(finished);
        let rep = last_report.lock().take().unwrap();
        assert_eq!(rep.outcome, Ok(()));
        assert_eq!(rep.rows, [RowOutcome::Ok]);
        assert!(rep.queued.is_some());

        // 2. Cancelling a preparing bounce write before SQE admission keeps `queued == None`.
        let (done2, cancelled_report) = capture_report();
        let w2 = admit_chunks(
            &mut queues,
            Direction::Write,
            [chunk(Direction::Write, MIB)],
            done2,
            now,
        );
        queues.release_write();
        let prep2 = next_prep(&mut queues);
        assert!(queues.cancel(w2).is_none());
        let mut finished = Vec::new();
        queues.retire_prepared_write(prep2, MIB, Err(IoError::Cancelled), &mut finished);
        report(finished);
        let rep2 = cancelled_report.lock().take().unwrap();
        assert_eq!(rep2.outcome, Err(IoError::Cancelled));
        assert_eq!(rep2.rows, [RowOutcome::Skipped]);
        assert_eq!(rep2.queued, None);

        // 3. Uncontended bounce writes reach full `write_depth` (4) in two waves with `prepare_cap = 2`.
        admit_chunks(
            &mut queues,
            Direction::Write,
            [chunk(Direction::Write, MIB); 4],
            recorder().0,
            now,
        );
        for _ in 0..4 {
            queues.release_write();
        }
        let mut active = Vec::new();
        for wave in 0..2 {
            let start = active.len();
            for _ in 0..2 {
                active.push(next_prep(&mut queues));
            }
            if wave == 0 {
                assert_eq!(queues.next_for_ring(limits, 2, |_| true), None);
            }
            for c in &active[start..] {
                assert_eq!(
                    queues.admit_prepared_write(c.job, c.len, limits),
                    Some((MIB, None))
                );
            }
        }
        assert_eq!(queues.pressure(now).inflight_bytes, (4 * MIB) as u64);
        let mut finished = Vec::new();
        for c in active {
            queues.finish_write_slice_final(c, 0, MIB, 0, Ok(()), 0, &mut finished);
        }
        report(finished);

        // 4. Sole contended direct write retains its 16:1 credit refund across `requeue_write`.
        admit_chunks(
            &mut queues,
            Direction::Write,
            [chunk(Direction::Write, MIB)],
            recorder().0,
            now,
        );
        queues.release_write();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [
                chunk(Direction::Read, 16 * MIB),
                chunk(Direction::Read, MIB),
            ],
            recorder().0,
            now,
        );
        let r_credit = queues.next_read(limits).unwrap();
        let RingWork::Issue {
            chunk: sole_write,
            credit_epoch: sole_epoch,
            ..
        } = queues.next_for_ring(limits, 0, |_| false).unwrap()
        else {
            panic!("expected contended direct write Issue");
        };
        assert_eq!(sole_write.direction, Direction::Write);
        assert!(sole_epoch.is_some());
        let mut finished = Vec::new();
        queues.requeue_write(sole_write, MIB, 0, 1, sole_epoch, &mut finished);
        assert!(finished.is_empty());
        let RingWork::Issue {
            chunk: reissued_write,
            retries: reissued_retries,
            ..
        } = queues.next_for_ring(limits, 0, |_| false).unwrap()
        else {
            panic!("expected refunded sole write to reissue without extra read credit");
        };
        assert_eq!(
            (reissued_write.direction, reissued_retries),
            (Direction::Write, 1)
        );
        let r_tail = queues.next_read(limits).unwrap();
        for c in [r_credit, r_tail, reissued_write] {
            queues.finish(c, Ok(()), &mut finished);
        }
        report(finished);
    }

    #[test]
    fn concurrent_wakes_coalesce_for_each_queue_check() {
        use std::sync::Barrier;
        let shared = Shared::new(LIMITS, Some(new_test_eventfd()));
        let raw_fd = shared.eventfd.as_ref().unwrap().as_raw_fd();
        let barrier = Barrier::new(17);
        thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    for _ in 0..32 {
                        barrier.wait();
                        shared.queues.lock().admit(
                            Direction::Read,
                            [chunk(Direction::Read, 1)],
                            recorder().0,
                            Instant::now(),
                        );
                        shared.wake();
                        barrier.wait();
                    }
                });
            }
            for _ in 0..32 {
                shared.clear_wake_pending();
                barrier.wait();
                barrier.wait();
                assert_eq!(read_eventfd(raw_fd), Some(1));
                let mut queues = shared.queues.lock();
                let mut finished = Vec::new();
                for _ in 0..16 {
                    let read = queues.next(LIMITS).unwrap();
                    queues.finish(read, Ok(()), &mut finished);
                }
                assert_eq!(queues.next(LIMITS), None);
                drop(queues);
                report(finished);
            }
        });
    }

    #[test]
    fn try_wake_recovers_from_uncontended_and_contended_eventfd_failures() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc, Arc,
        };
        let fd = new_test_eventfd();
        let raw_fd = fd.as_raw_fd();
        let mut shared = Shared::new(LIMITS, Some(fd));

        let step = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        let hook_step = step.clone();
        shared.notify_hook = Some(Box::new(move |fd| {
            match hook_step.fetch_add(1, Ordering::SeqCst) {
                // 0: uncontended failure; 1: subsequent uncontended wake succeeds.
                0 => Err(io::Error::from_raw_os_error(libc::EBADF)),
                1 | 3 => super::notify_eventfd(fd),
                // 2: contended transient failure (retry 3 succeeds);
                // 4..=5: contended persistent failure (initial + retry both fail).
                2 | 4 => {
                    entered_tx.send(()).unwrap();
                    release_rx
                        .lock()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                    Err(io::Error::from_raw_os_error(libc::EIO))
                }
                5 => Err(io::Error::from_raw_os_error(libc::EIO)),
                _ => super::notify_eventfd(fd),
            }
        }));

        // 1. Uncontended failure resets to WAKE_IDLE without bricking future wakes.
        assert_eq!(
            shared.try_wake().unwrap_err().raw_os_error(),
            Some(libc::EBADF)
        );
        assert_eq!(read_eventfd(raw_fd), None);
        shared.try_wake().unwrap();
        assert_eq!(read_eventfd(raw_fd), Some(1));
        shared.try_wake().unwrap();
        assert_eq!(read_eventfd(raw_fd), None);

        // 2. Contended transient failure retries for the coalesced producer;
        // 3. Contended double failure resets to WAKE_IDLE so later wakes still fire.
        for (expect_err, expected_step) in [(false, 4usize), (true, 6)] {
            shared.clear_wake_pending();
            thread::scope(|scope| {
                let winner = scope.spawn(|| shared.try_wake());
                entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                shared.try_wake().unwrap();
                release_tx.send(()).unwrap();
                let res = winner.join().unwrap();
                if expect_err {
                    assert_eq!(res.unwrap_err().raw_os_error(), Some(libc::EIO));
                } else {
                    res.unwrap();
                }
            });
            assert_eq!(step.load(Ordering::SeqCst), expected_step);
            assert_eq!(read_eventfd(raw_fd), (!expect_err).then_some(1));
            shared.try_wake().unwrap();
            assert_eq!(read_eventfd(raw_fd), expect_err.then_some(1));
        }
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

    #[test]
    fn coalesced_write_slicing_and_faults_account_rows_accurately() {
        const MIB: usize = WRITE_CHUNK_MAX_BYTES;
        let limits = Limits {
            depth: 4,
            write_depth: 2,
        };
        let now = Instant::now();

        // 1. Contended 4 MiB coalesced write (256 x 16 KiB rows) sliced to 1 MiB under active reads.
        let block = 16 * 1024;
        let coalesced_256 = || -> Vec<Io> {
            (0..256)
                .map(|i| Io {
                    file_offset: (i * block) as u64,
                    address: i * block,
                    len: block,
                })
                .collect()
        };
        let mut queues = Queues::default();
        let (done, rep) = capture_report();
        queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 4 * MIB)],
            coalesced_256(),
            BTreeMap::from([(0, 256)]),
            done,
            now,
        );
        queues.release_write();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB); 2],
            recorder().0,
            now,
        );
        let r1 = queues.next(limits).unwrap();
        assert_eq!(r1.direction, Direction::Read);
        let w1 = queues.next(limits).unwrap();
        assert_eq!((w1.direction, w1.len), (Direction::Write, MIB));
        let r2 = queues.next(limits).unwrap();
        assert_eq!(r2.direction, Direction::Read);
        finish_and_report(&mut queues, w1, Ok(()));
        assert!(rep.lock().is_none());
        finish_and_report(&mut queues, r1, Ok(()));
        finish_and_report(&mut queues, r2, Ok(()));
        let w_rest = queues.next(limits).unwrap();
        assert_eq!((w_rest.direction, w_rest.len), (Direction::Write, 3 * MIB));
        finish_and_report(&mut queues, w_rest, Ok(()));
        let finished = rep.lock().take().unwrap();
        assert_eq!(finished.outcome, Ok(()));
        assert_eq!(finished.rows, vec![RowOutcome::Ok; 256]);
        assert_eq!(queues.stats().write_bytes, (4 * MIB) as u64);

        // 2. Failing the first 1 MiB slice marks only the 64 overlapped rows Failed
        //    and leaves the 192 rows covered only by the unissued 3 MiB remainder Skipped.
        let (done_err, rep_err) = capture_report();
        queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 4 * MIB)],
            coalesced_256(),
            BTreeMap::from([(0, 256)]),
            done_err,
            now,
        );
        queues.release_write();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB)],
            recorder().0,
            now,
        );
        let r = queues.next(limits).unwrap();
        let w = queues.next(limits).unwrap();
        assert_eq!(w.len, MIB);
        finish_and_report(&mut queues, w, Err(IoError::Os(libc::EIO)));
        let failed = rep_err.lock().take().unwrap();
        assert_eq!(failed.outcome, Err(IoError::Os(libc::EIO)));
        let mut want = vec![RowOutcome::Failed; 64];
        want.extend(vec![RowOutcome::Skipped; 192]);
        assert_eq!(failed.rows, want);
        finish_and_report(&mut queues, r, Ok(()));
        assert!(queues.drained());

        // 3. First 1 MiB slice succeeds, second 1 MiB slice fails with EIO, and the
        //    unissued 2 MiB tail is dropped -> [0..64 Ok, 64..128 Failed, 128..256 Skipped].
        let (done_mid, rep_mid) = capture_report();
        queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 4 * MIB)],
            coalesced_256(),
            BTreeMap::from([(0, 256)]),
            done_mid,
            now,
        );
        queues.release_write();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB); 2],
            recorder().0,
            now,
        );
        let r1 = queues.next(limits).unwrap();
        let w1 = queues.next(limits).unwrap();
        assert_eq!((w1.file_offset, w1.len), (0, MIB));
        finish_and_report(&mut queues, w1, Ok(()));
        let r2 = queues.next(limits).unwrap();
        let w2 = queues.next(limits).unwrap();
        assert_eq!((w2.file_offset, w2.len), (MIB as u64, MIB));
        finish_and_report(&mut queues, w2, Err(IoError::Os(libc::EIO)));
        let mid_failed = rep_mid.lock().take().unwrap();
        assert_eq!(mid_failed.outcome, Err(IoError::Os(libc::EIO)));
        let mut want_mid = vec![RowOutcome::Ok; 64];
        want_mid.extend(vec![RowOutcome::Failed; 64]);
        want_mid.extend(vec![RowOutcome::Skipped; 128]);
        assert_eq!(mid_failed.rows, want_mid);
        finish_and_report(&mut queues, r1, Ok(()));
        finish_and_report(&mut queues, r2, Ok(()));
        assert!(queues.drained());

        // 4. Row straddling the 1 MiB slice boundary: [0..768 KiB), [768 KiB..1536 KiB),
        //    [1536 KiB..2 MiB). Failing slice 1 marks rows 0 and 1 Failed and row 2 Skipped.
        let straddle_ios = vec![
            Io {
                file_offset: 0,
                address: 0,
                len: 768 * 1024,
            },
            Io {
                file_offset: (768 * 1024) as u64,
                address: 768 * 1024,
                len: 768 * 1024,
            },
            Io {
                file_offset: (1536 * 1024) as u64,
                address: 1536 * 1024,
                len: 512 * 1024,
            },
        ];
        let (done_straddle, rep_straddle) = capture_report();
        queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 2 * MIB)],
            straddle_ios,
            BTreeMap::from([(0, 3)]),
            done_straddle,
            now,
        );
        queues.release_write();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB)],
            recorder().0,
            now,
        );
        let r = queues.next(limits).unwrap();
        let w = queues.next(limits).unwrap();
        assert_eq!(w.len, MIB);
        finish_and_report(&mut queues, w, Err(IoError::Os(libc::EIO)));
        let straddle_rep = rep_straddle.lock().take().unwrap();
        assert_eq!(
            straddle_rep.rows,
            vec![RowOutcome::Failed, RowOutcome::Failed, RowOutcome::Skipped]
        );
        finish_and_report(&mut queues, r, Ok(()));
        assert!(queues.drained());

        // 5. Bounce-prepared coalesced 4 MiB write failing on slice 2 (`done = 1 MiB`,
        //    `issued_len = 1 MiB`, `prior_prepared_rem = 2 MiB`): prefix rows are Ok,
        //    failed slice rows are Failed, and unissued remainder rows are Skipped.
        let mut queues = Queues::default();
        let (done_bounce, rep_bounce) = capture_report();
        let bounce_job = queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 4 * MIB)],
            coalesced_256(),
            BTreeMap::from([(0, 256)]),
            done_bounce,
            now,
        );
        queues.release_write();
        let RingWork::PrepareBounceWrite {
            chunk: prepared, ..
        } = queues.next_for_ring(limits, 2, |_| true).unwrap()
        else {
            panic!("expected PrepareBounceWrite");
        };
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB); 2],
            recorder().0,
            now,
        );
        let r1 = queues.next_read(limits).unwrap();
        let (len1, ep1) = queues
            .admit_prepared_write(bounce_job, 4 * MIB, limits)
            .unwrap();
        assert_eq!(len1, MIB);
        queues.complete_partial_write_slice(bounce_job, MIB, 0, 3 * MIB, ep1);
        let r2 = queues.next_read(limits).unwrap();
        let (len2, _ep2) = queues
            .admit_prepared_write(bounce_job, 3 * MIB, limits)
            .unwrap();
        assert_eq!(len2, MIB);
        let mut finished = Vec::new();
        queues.finish_write_slice_final(
            prepared,
            MIB,
            MIB,
            MIB,
            Err(IoError::Os(libc::EIO)),
            2 * MIB,
            &mut finished,
        );
        report(finished);
        let bounce_rep = rep_bounce.lock().take().unwrap();
        assert_eq!(bounce_rep.outcome, Err(IoError::Os(libc::EIO)));
        assert_eq!(bounce_rep.rows, want_mid);
        finish_and_report(&mut queues, r1, Ok(()));
        finish_and_report(&mut queues, r2, Ok(()));
        assert!(queues.drained());
    }

    #[test]
    fn completed_rows_in_prefix_credits_straddling_row_after_split() {
        const MIB: usize = 1 << 20;
        let limits = Limits {
            depth: 4,
            write_depth: 2,
        };
        let now = Instant::now();
        let mut queues = Queues::default();
        // Row 0: [0, 1536 KiB) straddles the 1 MiB dynamic split boundary;
        // Row 1: [1536 KiB, 3584 KiB).
        let ios = vec![
            Io {
                file_offset: 0,
                address: 0,
                len: 1536 * 1024,
            },
            Io {
                file_offset: (1536 * 1024) as u64,
                address: 1536 * 1024,
                len: 2048 * 1024,
            },
        ];
        let (done_cb, rep) = capture_report();
        let job = queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 3584 * 1024)],
            ios,
            BTreeMap::from([(0, 2)]),
            done_cb,
            now,
        );
        queues.release_write();
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB)],
            recorder().0,
            now,
        );
        let r = queues.next(limits).unwrap();
        let w1 = queues.next(limits).unwrap();
        assert_eq!(w1.file_offset, 0);
        assert_eq!(w1.len, MIB);
        finish_and_report(&mut queues, w1, Ok(()));
        // Reads drain so w2 ([1 MiB, 3584 KiB)) enters PrepareBounceWrite whole.
        finish_and_report(&mut queues, r, Ok(()));
        let RingWork::PrepareBounceWrite { chunk: w2, .. } =
            queues.next_for_ring(limits, 2, |_| true).unwrap()
        else {
            panic!("expected PrepareBounceWrite for w2");
        };
        assert_eq!(w2.file_offset, MIB as u64);
        assert_eq!(w2.len, 2560 * 1024);
        // Reads resume, slicing w2: slice 1 [1 MiB, 2 MiB) succeeds (completing
        // straddling Row 0 at 1536 KiB), then slice 2 [2 MiB, 3 MiB) fails EIO.
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB); 2],
            recorder().0,
            now,
        );
        let r1 = queues.next_read(limits).unwrap();
        let (len1, ep1) = queues.admit_prepared_write(job, w2.len, limits).unwrap();
        assert_eq!(len1, MIB);
        queues.complete_partial_write_slice(job, MIB, 0, w2.len - MIB, ep1);
        let r2 = queues.next_read(limits).unwrap();
        let (len2, _ep2) = queues
            .admit_prepared_write(job, w2.len - MIB, limits)
            .unwrap();
        assert_eq!(len2, MIB);
        let mut finished = Vec::new();
        queues.finish_write_slice_final(
            w2,
            MIB,
            MIB,
            MIB,
            Err(IoError::Os(libc::EIO)),
            w2.len - 2 * MIB,
            &mut finished,
        );
        report(finished);
        let report = rep.lock().take().unwrap();
        assert_eq!(report.outcome, Err(IoError::Os(libc::EIO)));
        assert_eq!(report.rows, vec![RowOutcome::Ok, RowOutcome::Failed]);
        finish_and_report(&mut queues, r1, Ok(()));
        finish_and_report(&mut queues, r2, Ok(()));
        assert!(queues.drained());
    }

    #[test]
    fn cancelled_write_after_partial_progress_credits_completed_prefix_rows() {
        const MIB: usize = 1 << 20;
        let limits = Limits {
            depth: 4,
            write_depth: 2,
        };
        let now = Instant::now();
        let ios = |rows: usize, row_len: usize| -> Vec<Io> {
            (0..rows)
                .map(|i| Io {
                    file_offset: (i * row_len) as u64,
                    address: i * row_len,
                    len: row_len,
                })
                .collect()
        };

        // 1. Prepared bounce write cancelled after slice 1 completes.
        let mut queues = Queues::default();
        let (done_cb, rep) = capture_report();
        let job = queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 2 * MIB)],
            ios(4, MIB / 2),
            BTreeMap::from([(0, 4)]),
            done_cb,
            now,
        );
        queues.release_write();
        let RingWork::PrepareBounceWrite {
            chunk: prepared, ..
        } = queues.next_for_ring(limits, 2, |_| true).unwrap()
        else {
            panic!("expected PrepareBounceWrite");
        };
        admit_chunks(
            &mut queues,
            Direction::Read,
            [chunk(Direction::Read, 16 * MIB)],
            recorder().0,
            now,
        );
        let r = queues.next_read(limits).unwrap();
        let (len1, ep1) = queues.admit_prepared_write(job, 2 * MIB, limits).unwrap();
        assert_eq!(len1, MIB);
        queues.complete_partial_write_slice(job, MIB, 0, MIB, ep1);
        assert!(queues.cancel(job).is_none());
        let mut finished = Vec::new();
        queues.retire_prepared_write(prepared, MIB, Err(IoError::Cancelled), &mut finished);
        report(finished);
        let report_val = rep.lock().take().unwrap();
        assert_eq!(report_val.outcome, Err(IoError::Cancelled));
        assert_eq!(
            report_val.rows,
            vec![
                RowOutcome::Ok,
                RowOutcome::Ok,
                RowOutcome::Skipped,
                RowOutcome::Skipped,
            ]
        );
        finish_and_report(&mut queues, r, Ok(()));
        assert!(queues.drained());

        // 2. Direct write requeued after aligned partial progress when cancelled.
        let mut queues = Queues::default();
        let (done_cb, rep) = capture_report();
        let job = queues.admit_with_coalescing(
            Direction::Write,
            [chunk(Direction::Write, 3 * crate::ALIGNMENT)],
            ios(3, crate::ALIGNMENT),
            BTreeMap::from([(0, 3)]),
            done_cb,
            now,
        );
        queues.release_write();
        let w = queues.next(limits).unwrap();
        assert!(queues.cancel(job).is_none());
        let mut finished = Vec::new();
        queues.requeue_write(
            w,
            3 * crate::ALIGNMENT,
            crate::ALIGNMENT,
            0,
            None,
            &mut finished,
        );
        report(finished);
        let report_val = rep.lock().take().unwrap();
        assert_eq!(report_val.outcome, Err(IoError::Cancelled));
        assert_eq!(
            report_val.rows,
            vec![RowOutcome::Ok, RowOutcome::Skipped, RowOutcome::Skipped]
        );
        assert!(queues.drained());
    }
}
