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

//! The executor: validates jobs, splits them into requests and runs them on
//! the chosen backend.

use std::{
    io,
    os::fd::{FromRawFd, OwnedFd},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

use crate::{
    dispatch::{self, Chunk, Limits, Shared},
    file::{DiskFile, ALIGNMENT},
    psync, uring,
};

/// The largest fixed buffer io_uring registers; memory is registered in
/// pieces of at most this size, and no request crosses a piece.
pub(crate) const PIECE_BYTES: usize = 1 << 30;

/// How jobs reach the device. Chosen explicitly: io_uring needs a kernel and
/// a seccomp policy that allow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// io_uring with the file and the memory registered.
    IoUring,
    /// A pool of threads calling `pread`/`pwrite`.
    Psync,
}

/// Which way a job moves bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// File to memory.
    Read,
    /// Memory to file.
    Write,
}

/// One range of a job: `len` bytes between `file_offset` in the file and
/// `address` in registered memory, each a multiple of [`ALIGNMENT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Io {
    /// Where in the file.
    pub file_offset: u64,
    /// Where in memory.
    pub address: usize,
    /// How many bytes.
    pub len: usize,
}

/// A job: ranges moved one way, reported together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    /// The way bytes move.
    pub direction: Direction,
    /// The ranges.
    pub ios: Vec<Io>,
}

/// The result for one original row of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOutcome {
    /// All chunks completed.
    Ok,
    /// At least one chunk reported a confirmed storage failure.
    Failed,
    /// Some chunks did not complete, without a confirmed failure on this row.
    Skipped,
}

/// How a job ended, and how long it took.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobReport {
    /// Whether every range moved.
    pub outcome: Result<(), IoError>,
    /// Outcomes in the order of the original `Job::ios`. Short writes and
    /// reads that reach EOF confirm row failure, independently of device faults.
    pub rows: Vec<RowOutcome>,
    /// From the submission until its first request went to the kernel:
    /// the time it waited behind other jobs, reads before writes, and the
    /// write budget. None if no request of it was issued.
    pub queued: Option<Duration>,
    /// From the submission until the report.
    pub elapsed: Duration,
}

/// A submitted job, to cancel it by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JobId(pub(crate) u64);

/// Why a job did not complete.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum IoError {
    /// A request failed with this errno.
    #[error("disk I/O failed: {}", io::Error::from_raw_os_error(*.0))]
    Os(i32),
    /// A request moved fewer bytes than asked.
    #[error("a short disk I/O: {done} of {expected} bytes")]
    Short {
        /// Bytes asked.
        expected: usize,
        /// Bytes moved.
        done: usize,
        /// The read reached the end of the backing file.
        eof: bool,
    },
    /// The job was cancelled, or the executor closed, before all of it was
    /// issued. What was issued retired.
    #[error("the disk job was cancelled")]
    Cancelled,
}

impl IoError {
    /// Whether this error confirms a hard device, media, or backing-store fault.
    pub fn is_device_fault(&self) -> bool {
        matches!(
            self,
            Self::Os(
                libc::EIO
                    | libc::ENXIO
                    | libc::ENODEV
                    | libc::ESTALE
                    | libc::EROFS
                    | libc::ENOSPC
                    | libc::EDQUOT
                    | libc::EUCLEAN
                    | libc::EBADMSG
                    | libc::ENOTCONN
                    | libc::EREMOTEIO
                    | libc::ENOMEDIUM
                    | libc::ENODATA
            )
        )
    }

    pub(crate) fn confirms_row_failure(&self, direction: Direction) -> bool {
        self.is_device_fault()
            || matches!(self, Self::Short { eof: true, .. })
            || (direction == Direction::Write && matches!(self, Self::Short { .. }))
    }
}

/// Default budget for draining kernel I/O during shutdown.
pub const CLOSE_TIMEOUT: Duration = Duration::from_secs(60);

/// The queues' state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Pressure {
    /// Read bytes waiting to be issued.
    pub queued_read_bytes: u64,
    /// Write bytes waiting for the budget or to be issued.
    pub queued_write_bytes: u64,
    /// Bytes the kernel has.
    pub inflight_bytes: u64,
    /// Jobs not yet reported.
    pub jobs: usize,
    /// The age of the oldest of them.
    pub oldest_job: Duration,
}

/// What the executor did since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Reads completed.
    pub read_jobs: u64,
    /// Their bytes.
    pub read_bytes: u64,
    /// Writes completed.
    pub write_jobs: u64,
    /// Their bytes.
    pub write_bytes: u64,
    /// Jobs that failed.
    pub failed_jobs: u64,
    /// Jobs cancelled.
    pub cancelled_jobs: u64,
}

/// How the executor runs. Every field is explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutorConfig {
    /// The backend.
    pub backend: Backend,
    /// Requests in flight at once; with `Psync`, the number of threads.
    pub queue_depth: usize,
    /// Of those, at most this many writes.
    pub write_queue_depth: usize,
    /// Ranges longer than this are issued as several requests.
    pub max_io_bytes: usize,
    /// The bytes per second writes may reach the file at.
    pub write_bytes_per_second: u64,
}

/// A configuration, file or memory the executor cannot run with.
#[derive(Debug, thiserror::Error)]
pub enum StartError {
    /// A setting out of range.
    #[error("invalid disk executor setting: {0}")]
    Config(&'static str),
    /// Memory that is not aligned, empty or overlapping.
    #[error("invalid registered memory: {0}")]
    Memory(&'static str),
    /// The ring did not set up.
    #[error("setting up io_uring: {0}")]
    Ring(io::Error),
    /// A thread did not start.
    #[error("starting a disk thread: {0}")]
    Thread(io::Error),
}

/// A job the executor refuses.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    /// No ranges.
    #[error("a disk job names no ranges")]
    Empty,
    /// A range not aligned to [`ALIGNMENT`], or empty.
    #[error("disk range {0:?} is empty or not aligned to {ALIGNMENT}")]
    Misaligned(Io),
    /// A range past the file.
    #[error("disk range {0:?} is past the file")]
    PastFile(Io),
    /// A range outside the registered memory.
    #[error("disk range {0:?} is outside the registered memory")]
    Unregistered(Io),
    /// The executor is closing or broke down.
    #[error("the disk executor is closed")]
    Closed,
}

/// The call could not confirm shutdown with all I/O retired. The registered
/// memory must stay mapped until a close call succeeds.
#[derive(Debug, thiserror::Error)]
#[error("disk executor could not confirm I/O retirement; its memory must stay mapped")]
pub struct CloseError;

/// The registered memory, cut into fixed-buffer pieces, by address.
#[derive(Debug, Clone)]
pub(crate) struct Pieces {
    /// (start, end) of each piece, sorted and disjoint.
    pieces: Vec<(usize, usize)>,
}

impl Pieces {
    fn new(memory: &[(usize, usize)]) -> Result<Self, StartError> {
        let mut regions = memory.to_vec();
        regions.sort_unstable();
        let mut pieces = Vec::new();
        let mut previous_end = 0;
        for (address, size) in regions {
            if size == 0 || address % ALIGNMENT != 0 || size % ALIGNMENT != 0 {
                return Err(StartError::Memory(
                    "every region must be non-empty and aligned",
                ));
            }
            let end = address
                .checked_add(size)
                .ok_or(StartError::Memory("a region wraps the address space"))?;
            if address < previous_end {
                return Err(StartError::Memory("regions overlap"));
            }
            previous_end = end;
            let mut start = address;
            while start < end {
                let piece_end = start + (end - start).min(PIECE_BYTES);
                pieces.push((start, piece_end));
                start = piece_end;
            }
        }
        if pieces.len() > usize::from(u16::MAX) {
            return Err(StartError::Memory("too many fixed-buffer pieces"));
        }
        Ok(Self { pieces })
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pieces.iter().copied()
    }

    #[cfg(test)]
    pub(crate) fn from_raw_for_test(pieces: Vec<(usize, usize)>) -> Self {
        Self { pieces }
    }

    /// The piece holding `address`: its index and end.
    fn find(&self, address: usize) -> Option<(usize, usize)> {
        let index = self
            .pieces
            .partition_point(|&(start, _)| start <= address)
            .checked_sub(1)?;
        let (_, end) = self.pieces[index];
        (address < end).then_some((index, end))
    }

    /// Cut `io` into requests of at most `max_io_bytes` that each stay in
    /// one piece; None when part of it is not registered.
    fn split(
        &self,
        io: Io,
        io_index: usize,
        direction: Direction,
        max_io_bytes: usize,
    ) -> Option<Vec<Chunk>> {
        let mut chunks = Vec::new();
        let (mut file_offset, mut address, mut remaining) = (io.file_offset, io.address, io.len);
        while remaining > 0 {
            let (index, end) = self.find(address)?;
            let len = remaining.min(end - address).min(max_io_bytes);
            chunks.push(Chunk {
                job: 0,
                io_index,
                direction,
                file_offset,
                address,
                len,
                buffer: u16::try_from(index).expect("pieces fit u16"),
            });
            file_offset += len as u64;
            address += len;
            remaining -= len;
        }
        Some(chunks)
    }
}

/// Runs disk jobs on one file and the memory it was started with.
pub struct Executor {
    shared: Arc<Shared>,
    pieces: Pieces,
    file_size: u64,
    max_io_bytes: usize,
    lifecycle: Arc<Lifecycle>,
}

#[derive(Default)]
struct Lifecycle {
    state: Mutex<LifecycleState>,
    changed: Condvar,
}

#[derive(Default)]
struct LifecycleState {
    shutdown: Shutdown,
    threads: Vec<thread::JoinHandle<()>>,
    worker_ids: Vec<thread::ThreadId>,
    callbacks_done: bool,
    closer: Option<thread::ThreadId>,
    failure: Option<CloseFailure>,
    #[cfg(test)]
    reaper_spawn_errno: Option<i32>,
    #[cfg(test)]
    close_waiting: Option<std::sync::mpsc::Sender<()>>,
}

#[derive(Default, PartialEq, Eq)]
enum Shutdown {
    #[default]
    Open,
    Closing,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
enum CloseFailure {
    #[error("kernel I/O remains unretired")]
    Unretired,
    #[error("a disk worker panicked")]
    WorkerPanic,
    #[error("a cancellation callback panicked")]
    CallbackPanic,
    #[error("the disk backend stopped after a failure")]
    BackendBreakdown,
    #[error("the disk thread reaper could not start")]
    ReaperStart,
}

impl Executor {
    /// Start running jobs between `file` and `memory`, a list of `(address,
    /// size)` regions. The regions must stay mapped until [`Executor::close`]
    /// returns `Ok`. Jobs may write any of those regions.
    pub fn start(
        file: DiskFile,
        memory: &[(usize, usize)],
        config: ExecutorConfig,
    ) -> Result<Self, StartError> {
        if config.queue_depth == 0 || config.queue_depth > 4096 {
            return Err(StartError::Config("queue_depth must be in [1, 4096]"));
        }
        if config.write_queue_depth == 0 || config.write_queue_depth > config.queue_depth {
            return Err(StartError::Config(
                "write_queue_depth must be in [1, queue_depth]",
            ));
        }
        if config.max_io_bytes == 0
            || config.max_io_bytes % ALIGNMENT != 0
            || config.max_io_bytes > PIECE_BYTES
        {
            return Err(StartError::Config(
                "max_io_bytes must be a positive multiple of 4096 up to 1 GiB",
            ));
        }
        if config.write_bytes_per_second == 0 {
            return Err(StartError::Config(
                "write_bytes_per_second must be positive",
            ));
        }
        let pieces = Pieces::new(memory)?;
        let file = Arc::new(file);
        let limits = Limits {
            depth: config.queue_depth,
            write_depth: config.write_queue_depth,
        };
        let eventfd = match config.backend {
            Backend::IoUring => Some(new_eventfd().map_err(StartError::Ring)?),
            Backend::Psync => None,
        };
        let executor = Self {
            shared: Arc::new(Shared::new(limits, eventfd)),
            pieces,
            file_size: file.size(),
            max_io_bytes: config.max_io_bytes,
            lifecycle: Arc::new(Lifecycle::default()),
        };
        // From here on, a failed start closes what already runs.
        match config.backend {
            Backend::IoUring => {
                let ring = uring::Ring::new(
                    &file,
                    &executor.pieces,
                    config.queue_depth,
                    config.max_io_bytes,
                )
                .map_err(StartError::Ring)?;
                executor.spawn("ts-disk-uring".to_owned(), move |shared| {
                    let _file = RingFile {
                        file: Some(file),
                        shared,
                    };
                    ring.run(shared);
                })?;
            }
            Backend::Psync => {
                let max_io_bytes = config.max_io_bytes;
                for index in 0..config.queue_depth {
                    let file = file.clone();
                    executor.spawn(format!("ts-disk-io-{index}"), move |shared| {
                        psync::run(shared, &file, max_io_bytes);
                    })?;
                }
            }
        }
        let rate = config.write_bytes_per_second;
        let max_io_bytes = config.max_io_bytes;
        executor.spawn("ts-disk-pacer".to_owned(), move |shared| {
            dispatch::pace(shared, rate, max_io_bytes);
        })?;
        Ok(executor)
    }

    pub(crate) fn spawn(
        &self,
        name: String,
        run: impl FnOnce(&Arc<Shared>) + Send + 'static,
    ) -> Result<(), StartError> {
        let shared = self.shared.clone();
        let lifecycle = self.lifecycle.clone();
        let mut state = self.lifecycle.state.lock();
        let worker = thread::Builder::new()
            .name(name)
            .spawn(move || {
                let _notice = ExitNotice {
                    lifecycle: &lifecycle,
                    shared: &shared,
                };
                run(&shared);
            })
            .map_err(StartError::Thread)?;
        state.worker_ids.push(worker.thread().id());
        state.threads.push(worker);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn with_worker_for_test(
        shared: Arc<Shared>,
        run: impl FnOnce(&Arc<Shared>) + Send + 'static,
    ) -> Self {
        let executor = Self {
            shared,
            lifecycle: Arc::new(Lifecycle::default()),
            pieces: Pieces::new(&[]).unwrap(),
            file_size: 0,
            max_io_bytes: ALIGNMENT,
        };
        executor.spawn("ts-disk-test".to_owned(), run).unwrap();
        executor
    }

    /// Queue `job`; `done` runs once with its report, after every request
    /// it issued retired, on an executor thread, so it must be quick.
    pub fn submit(
        &self,
        job: Job,
        done: impl FnOnce(JobReport) + Send + 'static,
    ) -> Result<JobId, SubmitError> {
        if job.ios.is_empty() {
            return Err(SubmitError::Empty);
        }
        let mut chunks = Vec::with_capacity(job.ios.len());
        for (io_index, &io) in job.ios.iter().enumerate() {
            if io.len == 0
                || io.file_offset % ALIGNMENT as u64 != 0
                || io.address % ALIGNMENT != 0
                || io.len % ALIGNMENT != 0
            {
                return Err(SubmitError::Misaligned(io));
            }
            if io
                .file_offset
                .checked_add(io.len as u64)
                .is_none_or(|end| end > self.file_size)
            {
                return Err(SubmitError::PastFile(io));
            }
            let split = self
                .pieces
                .split(io, io_index, job.direction, self.max_io_bytes)
                .ok_or(SubmitError::Unregistered(io))?;
            chunks.extend(split);
        }
        let mut queues = self.shared.queues.lock();
        if queues.closing() {
            return Err(SubmitError::Closed);
        }
        let id = queues.admit(job.direction, chunks, Box::new(done), Instant::now());
        drop(queues);
        self.shared.wake();
        Ok(JobId(id))
    }

    /// Issue no more of `job`. It still reports, with
    /// [`IoError::Cancelled`] unless a request failed, once what it issued
    /// retired. A job that already reported is ignored.
    pub fn cancel(&self, job: JobId) {
        let finished = self.shared.queues.lock().cancel(job.0);
        self.shared.wake();
        dispatch::report(finished.into_iter().collect());
    }

    /// The queues now.
    pub fn pressure(&self) -> Pressure {
        self.shared.queues.lock().pressure(Instant::now())
    }

    /// What the executor did so far.
    pub fn stats(&self) -> Stats {
        self.shared.queues.lock().stats()
    }

    /// Whether the executor stopped accepting I/O due to a Disk fault.
    pub fn degraded(&self) -> bool {
        self.shared.queues.lock().degraded()
    }

    /// Stop accepting I/O after a replica member reports degradation.
    /// Cancel queued work and keep issued chunks until they retire.
    pub fn degrade(&self) {
        let finished = self.shared.queues.lock().degrade();
        self.shared.wake();
        dispatch::report(finished);
    }

    /// Cancel any remaining queued chunks and notify jobs that can report.
    /// Can be called repeatedly, including after a backend breakdown.
    pub fn cancel_queued(&self) {
        let finished = self.shared.queues.lock().cancel_queued();
        self.shared.wake();
        dispatch::report(finished);
    }

    /// Whether the backend closed admission due to a worker failure.
    pub fn broken(&self) -> bool {
        self.shared.queues.lock().broken()
    }

    /// Whether this job has issued I/O whose retirement could not be confirmed.
    pub fn job_unretired(&self, job: JobId) -> bool {
        self.shared.queues.lock().job_unretired(job.0)
    }

    /// Cancel queued work and wait for the threads to stop. The caller runs
    /// callbacks for jobs it cancels and counts their runtime against its
    /// timeout. Other callers wait for those callbacks and for worker joins
    /// within their own timeout. A callback on the closing thread can
    /// re-enter and wait for the workers.
    /// An expired timeout or a call from a worker that would need to join
    /// itself returns [`CloseError`] for that caller. Another caller can wait
    /// for shutdown to finish. A shutdown failure such as unretired I/O, a
    /// panic, or a backend breakdown persists across calls. Keep the
    /// registered memory mapped until a close call succeeds.
    pub fn close(&self, timeout: Duration) -> Result<(), CloseError> {
        let start = Instant::now();
        let current = thread::current().id();
        let mut state = self.lifecycle.state.lock();
        let mut wait_after_callback_panic = false;
        if state.shutdown == Shutdown::Open {
            let finished = self.shared.queues.lock().close();
            let ran_callbacks = !finished.is_empty();
            state.shutdown = Shutdown::Closing;
            state.closer = Some(current);
            self.start_reaper(&mut state);
            drop(state);
            // A cancellation callback may call close while we report it.
            self.shared.wake();
            {
                let mut notice = CancellationNotice {
                    lifecycle: &self.lifecycle,
                    completed: false,
                    callback_panicked: false,
                };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    dispatch::report(finished)
                })) {
                    Ok(callback_panicked) => {
                        notice.completed = true;
                        notice.callback_panicked = callback_panicked;
                        wait_after_callback_panic = callback_panicked;
                    }
                    Err(payload) => {
                        wait_after_callback_panic = true;
                        dispatch::discard_panic(payload);
                    }
                }
            }
            if ran_callbacks && start.elapsed() >= timeout {
                return Err(CloseError);
            }
            state = self.lifecycle.state.lock();
        }
        loop {
            // After a callback panic, give the reaper time to join the workers if it started.
            if state.failure.is_some()
                && (!wait_after_callback_panic
                    || state.failure == Some(CloseFailure::ReaperStart)
                    || state.shutdown == Shutdown::Closed)
            {
                return Err(CloseError);
            }
            if state.shutdown == Shutdown::Closed
                && (state.callbacks_done || state.closer == Some(current))
            {
                return Ok(());
            }
            let remaining = timeout.saturating_sub(start.elapsed());
            if state.worker_ids.contains(&current) || remaining.is_zero() {
                return Err(CloseError);
            }
            #[cfg(test)]
            if let Some(waiting) = state.close_waiting.take() {
                let _ = waiting.send(());
            }
            self.lifecycle.changed.wait_for(&mut state, remaining);
        }
    }

    fn start_reaper(&self, state: &mut LifecycleState) {
        if state.threads.is_empty() {
            state.shutdown = Shutdown::Closed;
            return;
        }
        let lifecycle = self.lifecycle.clone();
        let shared = self.shared.clone();
        // A worker can still be running thread-local destructors after
        // ExitNotice drops. Keep joins off the closing thread.
        let reap = move || {
            let threads = std::mem::take(&mut lifecycle.state.lock().threads);
            for worker in threads {
                if let Err(payload) = worker.join() {
                    lifecycle
                        .state
                        .lock()
                        .failure
                        .get_or_insert(CloseFailure::WorkerPanic);
                    lifecycle.changed.notify_all();
                    dispatch::discard_panic(payload);
                }
            }
            let mut state = lifecycle.state.lock();
            if shared.queues.lock().broken() {
                state.failure.get_or_insert(CloseFailure::BackendBreakdown);
            }
            state.worker_ids.clear();
            state.shutdown = Shutdown::Closed;
            lifecycle.changed.notify_all();
        };
        let spawn = || {
            thread::Builder::new()
                .name("ts-disk-reaper".to_owned())
                .spawn(reap)
        };
        #[cfg(test)]
        let spawn = || match state.reaper_spawn_errno {
            Some(errno) => Err(io::Error::from_raw_os_error(errno)),
            None => spawn(),
        };
        if let Err(error) = spawn() {
            tracing::error!(%error, "starting the disk thread reaper failed");
            state.failure.get_or_insert(CloseFailure::ReaperStart);
        }
    }
}

struct RingFile<'a> {
    file: Option<Arc<DiskFile>>,
    shared: &'a Shared,
}

impl Drop for RingFile<'_> {
    fn drop(&mut self) {
        // The ring worker has already accounted for issued SQEs, even on unwind.
        if self.shared.queues.lock().unretired() {
            let file = self.file.take().expect("the ring file is still owned");
            std::mem::forget(file);
        }
    }
}

struct CancellationNotice<'a> {
    lifecycle: &'a Lifecycle,
    completed: bool,
    callback_panicked: bool,
}

impl Drop for CancellationNotice<'_> {
    fn drop(&mut self) {
        let mut state = self.lifecycle.state.lock();
        if !self.completed || self.callback_panicked {
            state.failure.get_or_insert(CloseFailure::CallbackPanic);
        }
        state.callbacks_done = true;
        state.closer = None;
        self.lifecycle.changed.notify_all();
    }
}

/// Publishes worker exit failures after the backend has handled its resource
/// lifetimes. The ts-disk-reaper thread joins the workers.
struct ExitNotice<'a> {
    lifecycle: &'a Lifecycle,
    shared: &'a Shared,
}

impl Drop for ExitNotice<'_> {
    fn drop(&mut self) {
        let panicking = thread::panicking();
        let unretired = {
            let mut queues = self.shared.queues.lock();
            if panicking {
                let finished = queues.break_down();
                let unretired = queues.unretired();
                drop(queues);
                self.shared.wake();
                dispatch::report(finished);
                unretired
            } else {
                queues.unretired()
            }
        };
        let failure = if unretired {
            CloseFailure::Unretired
        } else if panicking {
            CloseFailure::WorkerPanic
        } else {
            return;
        };
        let mut state = self.lifecycle.state.lock();
        state.failure.get_or_insert(failure);
        self.lifecycle.changed.notify_all();
    }
}

impl Drop for Executor {
    /// Attempt bounded shutdown. Failure leaves any unretired resources
    /// retained and requires the registered memory to stay mapped.
    fn drop(&mut self) {
        if self.close(CLOSE_TIMEOUT).is_err() {
            let reason = self.lifecycle.state.lock().failure;
            if let Some(reason) = reason {
                tracing::error!(%reason, "disk executor shutdown failed and its memory must stay mapped");
            } else {
                tracing::error!(
                    "disk executor could not confirm shutdown and its memory must stay mapped"
                );
            }
        }
    }
}

pub(crate) fn new_eventfd() -> io::Result<OwnedFd> {
    // SAFETY: eventfd returns a fresh descriptor or -1.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a descriptor this function just created.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

#[cfg(test)]
mod tests {
    use std::{
        cell::RefCell,
        panic::{self, AssertUnwindSafe},
        sync::mpsc,
    };

    use super::*;
    use crate::memory::Memory;

    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    fn test_shared() -> Arc<Shared> {
        Arc::new(Shared::new(
            Limits {
                depth: 1,
                write_depth: 1,
            },
            None,
        ))
    }

    fn queue_write(shared: &Shared, done: dispatch::Done) {
        shared.queues.lock().admit(
            Direction::Write,
            [Chunk {
                job: 0,
                io_index: 0,
                direction: Direction::Write,
                file_offset: 0,
                address: 0,
                len: ALIGNMENT,
                buffer: 0,
            }],
            done,
            Instant::now(),
        );
    }

    #[test]
    fn unrecovered_media_read_error_is_a_device_fault() {
        assert!(IoError::Os(libc::ENODATA).is_device_fault());
    }

    #[test]
    fn cancelled_callback_can_close_the_executor() {
        let shared = test_shared();
        let (stop_tx, stop_rx) = mpsc::channel();
        let executor = Arc::new(Executor::with_worker_for_test(shared, move |_| {
            stop_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }));
        let owner = Arc::downgrade(&executor);
        let (callback_tx, callback_rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |report| {
                assert_eq!(report.outcome, Err(IoError::Cancelled));
                stop_tx.send(()).unwrap();
                callback_tx
                    .send(owner.upgrade().unwrap().close(Duration::from_secs(5)))
                    .unwrap();
            }),
        );
        let closer = thread::spawn(move || executor.close(Duration::from_secs(5)));
        assert!(callback_rx
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .is_ok());
        assert!(closer.join().unwrap().is_ok());
    }

    #[test]
    fn drop_during_outer_unwind_completes_cancellation_and_shutdown() {
        let executor = Executor::with_worker_for_test(test_shared(), |shared| {
            let mut queues = shared.queues.lock();
            while !queues.closing() {
                shared.work.wait(&mut queues);
            }
        });
        let lifecycle = executor.lifecycle.clone();
        let (tx, rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |report| {
                tx.send((thread::panicking(), report.outcome)).unwrap();
            }),
        );
        let panic = panic::catch_unwind(AssertUnwindSafe(move || {
            let _executor = executor;
            panic!("outer unwind");
        }))
        .unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"outer unwind"));
        assert_eq!(rx.try_recv().unwrap(), (true, Err(IoError::Cancelled)));
        let state = lifecycle.state.lock();
        assert!(state.shutdown == Shutdown::Closed);
        assert!(state.callbacks_done);
        assert_eq!(state.failure, None);
    }

    #[test]
    fn cancellation_panic_during_outer_unwind_preserves_the_original_panic() {
        let executor = Executor::with_worker_for_test(test_shared(), |_| {});
        let lifecycle = executor.lifecycle.clone();
        queue_write(&executor.shared, Box::new(|_| panic!("cancellation panic")));
        let (tx, rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |report| tx.send(report.outcome).unwrap()),
        );
        let panic = panic::catch_unwind(AssertUnwindSafe(move || {
            let _executor = executor;
            panic!("outer unwind");
        }))
        .unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"outer unwind"));
        assert_eq!(rx.try_recv().unwrap(), Err(IoError::Cancelled));
        assert_eq!(
            lifecycle.state.lock().failure,
            Some(CloseFailure::CallbackPanic)
        );
    }

    #[test]
    fn close_returns_promptly_after_reaper_spawn_failure_and_callback_panic() {
        let executor = Executor::with_worker_for_test(test_shared(), |_| {});
        executor.lifecycle.state.lock().reaper_spawn_errno = Some(libc::EAGAIN);
        let (tx, rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |report| {
                tx.send(report.outcome).unwrap();
                panic!("cancellation panic");
            }),
        );

        let start = Instant::now();
        assert!(matches!(executor.close(TEST_TIMEOUT), Err(CloseError)));
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_millis(250), "{elapsed:?}");
        assert_eq!(rx.try_recv().unwrap(), Err(IoError::Cancelled));
        let state = executor.lifecycle.state.lock();
        assert_eq!(state.failure, Some(CloseFailure::ReaperStart));
        assert!(!state.threads.is_empty());
    }

    #[test]
    fn cancellation_panic_is_sticky_and_close_waits_for_active_io() {
        let shared = test_shared();
        let (finished, completion) = mpsc::channel();
        shared.queues.lock().admit(
            Direction::Read,
            [Chunk {
                job: 0,
                io_index: 0,
                direction: Direction::Read,
                file_offset: 0,
                address: 0,
                len: ALIGNMENT,
                buffer: 0,
            }],
            Box::new(move |report| finished.send(report.outcome).unwrap()),
            Instant::now(),
        );
        let (started, active) = mpsc::channel();
        let (release, resume) = mpsc::channel();
        let executor = Executor::with_worker_for_test(shared, move |shared| {
            let chunk = shared.queues.lock().next(shared.limits).unwrap();
            started.send(()).unwrap();
            resume.recv_timeout(TEST_TIMEOUT).unwrap();
            let mut finished = Vec::new();
            shared.queues.lock().finish(chunk, Ok(()), &mut finished);
            dispatch::report(finished);
        });
        active.recv_timeout(TEST_TIMEOUT).unwrap();
        queue_write(&executor.shared, Box::new(|_| panic!("cancellation panic")));
        let (tx, rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |report| tx.send(report.outcome).unwrap()),
        );
        let timeout = Duration::from_millis(30);
        let start = Instant::now();
        assert!(matches!(executor.close(timeout), Err(CloseError)));
        assert!(start.elapsed() >= timeout);
        assert_eq!(rx.try_recv().unwrap(), Err(IoError::Cancelled));
        assert_eq!(executor.pressure().inflight_bytes, ALIGNMENT as u64);
        release.send(()).unwrap();
        assert_eq!(completion.recv_timeout(TEST_TIMEOUT).unwrap(), Ok(()));
        wait_for_lifecycle(&executor.lifecycle, |state| {
            state.shutdown == Shutdown::Closed
        });
        assert!(matches!(executor.close(TEST_TIMEOUT), Err(CloseError)));
        assert_eq!(
            executor.lifecycle.state.lock().failure,
            Some(CloseFailure::CallbackPanic)
        );
    }

    #[test]
    fn cancelled_callback_can_close_after_workers_exit() {
        let (exited_tx, exited_rx) = mpsc::channel();
        let executor = Arc::new(Executor::with_worker_for_test(test_shared(), move |_| {
            exited_tx.send(()).unwrap();
        }));
        exited_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        let owner = Arc::downgrade(&executor);
        let (tx, rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |_| {
                tx.send(owner.upgrade().unwrap().close(TEST_TIMEOUT))
                    .unwrap();
            }),
        );
        let closer = thread::spawn(move || executor.close(TEST_TIMEOUT));
        assert!(rx.recv_timeout(Duration::from_secs(1)).unwrap().is_ok());
        assert!(closer.join().unwrap().is_ok());
    }

    #[test]
    fn a_close_caller_counts_time_spent_in_its_cancellation_callbacks() {
        let executor = Executor::with_worker_for_test(test_shared(), |_| {});
        let timeout = Duration::from_millis(20);
        let lifecycle = executor.lifecycle.clone();
        queue_write(
            &executor.shared,
            Box::new(move |report| {
                assert_eq!(report.outcome, Err(IoError::Cancelled));
                wait_for_lifecycle(&lifecycle, |state| state.shutdown == Shutdown::Closed);
                thread::sleep(timeout);
            }),
        );

        assert!(matches!(executor.close(timeout), Err(CloseError)));
        executor.close(TEST_TIMEOUT).unwrap();
    }

    #[test]
    fn concurrent_close_waits_for_cancelled_callbacks_with_admission_closed() {
        let memory = Memory::map(ALIGNMENT).unwrap();
        let mut executor = Executor::with_worker_for_test(test_shared(), |_| {});
        executor.pieces = Pieces::new(&[(memory.address(), memory.size())]).unwrap();
        executor.file_size = ALIGNMENT as u64;
        let executor = Arc::new(executor);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        queue_write(
            &executor.shared,
            Box::new(move |report| {
                assert_eq!(report.outcome, Err(IoError::Cancelled));
                entered_tx.send(()).unwrap();
                resume_rx.recv_timeout(TEST_TIMEOUT).unwrap();
            }),
        );
        let owner = executor.clone();
        let first = thread::spawn(move || owner.close(TEST_TIMEOUT));
        entered_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        wait_for_lifecycle(&executor.lifecycle, |state| {
            state.shutdown == Shutdown::Closed
        });

        let job = Job {
            direction: Direction::Read,
            ios: vec![Io {
                file_offset: 0,
                address: memory.address(),
                len: ALIGNMENT,
            }],
        };
        assert_eq!(executor.submit(job, |_| {}), Err(SubmitError::Closed));
        let owner = executor.clone();
        let (waiting_tx, waiting_rx) = mpsc::channel();
        executor.lifecycle.state.lock().close_waiting = Some(waiting_tx);
        let (result_tx, result_rx) = mpsc::channel();
        let second = thread::spawn(move || {
            result_tx.send(owner.close(TEST_TIMEOUT)).unwrap();
        });
        waiting_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert!(matches!(
            result_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        resume_tx.send(()).unwrap();
        assert!(first.join().unwrap().is_ok());
        assert!(result_rx.recv_timeout(TEST_TIMEOUT).unwrap().is_ok());
        second.join().unwrap();
    }

    fn wait_for_lifecycle(lifecycle: &Lifecycle, ready: impl Fn(&LifecycleState) -> bool) {
        let start = Instant::now();
        let mut state = lifecycle.state.lock();
        while !ready(&state) {
            let remaining = TEST_TIMEOUT.saturating_sub(start.elapsed());
            assert!(!remaining.is_zero());
            lifecycle.changed.wait_for(&mut state, remaining);
        }
    }

    #[test]
    fn close_times_out_while_thread_local_destructor_delays_join() {
        struct ExitGate {
            entered: mpsc::Sender<()>,
            resume: mpsc::Receiver<()>,
        }
        impl Drop for ExitGate {
            fn drop(&mut self) {
                self.entered.send(()).unwrap();
                let _ = self.resume.recv_timeout(TEST_TIMEOUT);
            }
        }
        thread_local! {
            static EXIT_GATE: RefCell<Option<ExitGate>> = const { RefCell::new(None) };
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        let executor = Executor::with_worker_for_test(test_shared(), move |_| {
            EXIT_GATE.with(|gate| {
                *gate.borrow_mut() = Some(ExitGate {
                    entered: entered_tx,
                    resume: resume_rx,
                });
            });
        });
        entered_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        let start = Instant::now();
        let timeout = Duration::from_millis(30);
        let result = executor.close(timeout);
        let elapsed = start.elapsed();
        resume_tx.send(()).unwrap();
        assert!(result.is_err());
        assert!(
            elapsed >= timeout && elapsed < Duration::from_millis(500),
            "{elapsed:?}"
        );
        executor.close(TEST_TIMEOUT).unwrap();
    }

    #[test]
    fn cancel_queued_and_degrade_deliver_reports_once_after_admission_breaks() {
        for cancel in [Executor::cancel_queued, Executor::degrade] {
            let executor = Executor::with_worker_for_test(test_shared(), |_| {});
            let (tx, rx) = mpsc::channel();
            queue_write(
                &executor.shared,
                Box::new(move |report| tx.send(report.outcome).unwrap()),
            );
            executor.shared.queues.lock().mark_broken();
            cancel(&executor);
            cancel(&executor);
            assert_eq!(rx.try_iter().collect::<Vec<_>>(), [Err(IoError::Cancelled)]);
            assert_eq!(executor.stats().cancelled_jobs, 1);
        }
    }

    #[test]
    fn concurrent_close_timeout_leaves_other_callers_waiting_for_shutdown() {
        let (stop_tx, stop_rx) = mpsc::channel();
        let executor = Arc::new(Executor::with_worker_for_test(test_shared(), move |_| {
            stop_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        }));
        let (waiting_tx, waiting_rx) = mpsc::channel();
        executor.lifecycle.state.lock().close_waiting = Some(waiting_tx);
        let owner = executor.clone();
        let (result_tx, result_rx) = mpsc::channel();
        let closer = thread::spawn(move || {
            result_tx.send(owner.close(TEST_TIMEOUT)).unwrap();
        });
        waiting_rx.recv_timeout(TEST_TIMEOUT).unwrap();
        assert!(executor.close(Duration::ZERO).is_err());
        assert!(matches!(
            result_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        stop_tx.send(()).unwrap();
        assert!(result_rx.recv_timeout(TEST_TIMEOUT).unwrap().is_ok());
        closer.join().unwrap();
        executor.close(TEST_TIMEOUT).unwrap();
    }

    #[test]
    fn a_worker_can_initiate_close_and_another_caller_can_join_it() {
        let (owner_tx, owner_rx) = mpsc::channel::<std::sync::Weak<Executor>>();
        let (result_tx, result_rx) = mpsc::channel();
        let executor = Arc::new(Executor::with_worker_for_test(test_shared(), move |_| {
            let owner = owner_rx.recv_timeout(TEST_TIMEOUT).unwrap();
            let executor = owner.upgrade().unwrap();
            result_tx.send(executor.close(2 * TEST_TIMEOUT)).unwrap();
        }));
        owner_tx.send(Arc::downgrade(&executor)).unwrap();
        assert!(matches!(
            result_rx.recv_timeout(TEST_TIMEOUT).unwrap(),
            Err(CloseError)
        ));
        executor.close(TEST_TIMEOUT).unwrap();
    }

    #[test]
    fn pieces_cut_regions_and_requests_stay_inside_one() {
        let base = 1 << 40;
        let pieces = Pieces::new(&[(base, PIECE_BYTES + 2 * ALIGNMENT)]).unwrap();
        assert_eq!(pieces.iter().count(), 2);
        let io = Io {
            file_offset: 0,
            address: base + PIECE_BYTES - ALIGNMENT,
            len: 3 * ALIGNMENT,
        };
        let chunks = pieces
            .split(io, 0, Direction::Read, 16 * ALIGNMENT)
            .expect("registered");
        let cut: Vec<_> = chunks
            .iter()
            .map(|chunk| (chunk.buffer, chunk.file_offset, chunk.len))
            .collect();
        assert_eq!(
            cut,
            vec![(0, 0, ALIGNMENT), (1, ALIGNMENT as u64, 2 * ALIGNMENT)]
        );
        // Past the region.
        let outside = Io {
            file_offset: 0,
            address: base + PIECE_BYTES + 2 * ALIGNMENT,
            len: ALIGNMENT,
        };
        assert!(pieces
            .split(outside, 0, Direction::Read, ALIGNMENT)
            .is_none());
    }

    #[test]
    fn long_requests_are_cut_to_the_largest_io() {
        let pieces = Pieces::new(&[(1 << 30, 8 * ALIGNMENT)]).unwrap();
        let io = Io {
            file_offset: 4 * ALIGNMENT as u64,
            address: 1 << 30,
            len: 5 * ALIGNMENT,
        };
        let lens: Vec<_> = pieces
            .split(io, 0, Direction::Write, 2 * ALIGNMENT)
            .unwrap()
            .iter()
            .map(|chunk| chunk.len / ALIGNMENT)
            .collect();
        assert_eq!(lens, vec![2, 2, 1]);
    }

    #[test]
    fn overlapping_or_unaligned_memory_is_refused() {
        assert!(Pieces::new(&[(4096, 8192), (8192, 4096)]).is_err());
        assert!(Pieces::new(&[(4097, 4096)]).is_err());
        assert!(Pieces::new(&[(4096, 0)]).is_err());
    }
}
